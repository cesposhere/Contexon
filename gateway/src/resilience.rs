//! resilience.rs -- The Cloud Bodyguard (Hedged Failover & Circuit Breaker)
//!
//! What it does: Protects calls to external cloud AIs (like Groq or Gemini) in
//! two ways:
//! - Hedged Failover: If the primary cloud AI lags past `hedge_delay_ms`
//!   (120 ms), it races a backup cloud AI using `tokio::select!` and picks
//!   whichever finishes first, cancelling the slower request.
//! - Circuit Breaker: If upstream calls fail 3 times in a row, it flips a
//!   lock-free safety switch Open for 5 seconds and rejects requests
//!   immediately (`HTTP 503`) instead of letting callers hang.
//!
//! Why it matters: Keeps the gateway fast and available even when external AI
//! providers degrade, stall, or go down.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{ProviderConfig, ResilienceConfig};

/// Errors produced by the circuit breaker or upstream HTTP provider clients.
#[derive(Debug, Error)]
pub enum ResilienceError {
    #[error("upstream circuit breaker is open")]
    CircuitOpen,
    #[error("missing API key in env var: {0}")]
    MissingApiKey(String),
    #[error("upstream HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("upstream status {0}: {1}")]
    UpstreamStatus(u16, String),
    #[error("empty upstream response")]
    EmptyResponse,
}

const CLOSED: u8 = 0;
const OPEN: u8 = 1;
const HALF_OPEN: u8 = 2;

/// Returns current Unix epoch time in milliseconds for lock-free timestamp comparisons.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Lock-free 3-state circuit breaker (`CLOSED`, `OPEN`, `HALF_OPEN`) using atomics.
pub struct CircuitBreaker {
    state: AtomicU8,
    consecutive_failures: AtomicU32,
    opened_at_ms: AtomicU64,
    failure_threshold: u32,
    reset_timeout_ms: u64,
    trips_total: AtomicU64,
}

impl CircuitBreaker {
    /// Initializes the breaker in `CLOSED` state with zero failures.
    pub fn new(failure_threshold: u32, reset_timeout_ms: u64) -> Self {
        Self {
            state: AtomicU8::new(CLOSED),
            consecutive_failures: AtomicU32::new(0),
            opened_at_ms: AtomicU64::new(0),
            failure_threshold,
            reset_timeout_ms,
            trips_total: AtomicU64::new(0),
        }
    }

    /// Checks whether an upstream call is permitted under the current breaker state.
    pub fn allow_request(&self) -> bool {
        match self.state.load(Ordering::Acquire) {
            CLOSED => true,
            OPEN => {
                // Once `reset_timeout_ms` elapses, use CAS so only ONE concurrent request
                // transitions `OPEN -> HALF_OPEN` and acts as the recovery probe.
                let opened_at = self.opened_at_ms.load(Ordering::Acquire);
                if now_ms().saturating_sub(opened_at) >= self.reset_timeout_ms {
                    self.state
                        .compare_exchange(OPEN, HALF_OPEN, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                } else {
                    false
                }
            }
            // Reject additional requests while a `HALF_OPEN` probe is already in flight.
            _ => false,
        }
    }

    /// Resets the failure counter and closes the circuit after any successful upstream call.
    pub fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Release);
        self.state.store(CLOSED, Ordering::Release);
    }

    /// Increments failures and opens the circuit when threshold is hit or a probe fails.
    pub fn record_failure(&self) {
        let failures = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        let current = self.state.load(Ordering::Acquire);
        if current == HALF_OPEN || failures >= self.failure_threshold {
            // Store `opened_at_ms` before publishing `OPEN` so readers observing `OPEN`
            // immediately see the updated cooldown timestamp.
            self.opened_at_ms.store(now_ms(), Ordering::Release);
            let prev = self.state.swap(OPEN, Ordering::AcqRel);
            if prev != OPEN {
                self.trips_total.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// Minimal OpenAI-compatible `/v1/chat/completions` request payload.
#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

/// Minimal OpenAI-compatible response structs extracting `choices[0].message.content`.
#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessageOwned,
}

#[derive(Deserialize)]
struct ChatMessageOwned {
    content: String,
}

/// Async HTTP client for a single configured upstream LLM provider.
struct ProviderClient {
    name: String,
    http: Client,
    endpoint: String,
    model: String,
    api_key: Option<String>,
    api_key_env: String,
}

impl ProviderClient {
    /// Builds a pooled `reqwest::Client` with timeout and reads the API key env var once.
    fn new(cfg: &ProviderConfig) -> Result<Self, ResilienceError> {
        let http = Client::builder()
            .timeout(Duration::from_millis(cfg.timeout_ms))
            .build()?;
        let api_key = std::env::var(&cfg.api_key_env)
            .ok()
            .filter(|s| !s.trim().is_empty());

        Ok(Self {
            name: cfg.name.clone(),
            http,
            endpoint: cfg.endpoint.clone(),
            model: cfg.model.clone(),
            api_key,
            api_key_env: cfg.api_key_env.clone(),
        })
    }

    /// Sends a single chat-completion POST request and parses the first choice text.
    async fn call(&self, prompt: &str) -> Result<String, ResilienceError> {
        let key = self
            .api_key
            .as_ref()
            .ok_or_else(|| ResilienceError::MissingApiKey(self.api_key_env.clone()))?;

        let body = ChatRequest {
            model: &self.model,
            messages: vec![ChatMessage {
                role: "user",
                content: prompt,
            }],
        };

        let resp = self
            .http
            .post(&self.endpoint)
            .bearer_auth(key)
            .json(&body)
            .send()
            .await?;

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            return Err(ResilienceError::UpstreamStatus(status.as_u16(), err_body));
        }

        let parsed: ChatResponse = resp.json().await?;
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .ok_or(ResilienceError::EmptyResponse)
    }
}

/// Orchestrates primary/fallback hedged racing guarded by a `CircuitBreaker`.
pub struct HedgedUpstream {
    primary: ProviderClient,
    fallback: Option<ProviderClient>,
    cb: CircuitBreaker,
    hedge_delay: Duration,
    hedged_wins_total: AtomicU64,
}

impl HedgedUpstream {
    /// Initializes primary and optional fallback clients plus the circuit breaker.
    pub fn new(
        primary_cfg: &ProviderConfig,
        resilience_cfg: &ResilienceConfig,
    ) -> Result<Self, ResilienceError> {
        let primary = ProviderClient::new(primary_cfg)?;
        let fallback = resilience_cfg
            .fallback_provider
            .as_ref()
            .map(ProviderClient::new)
            .transpose()?;

        Ok(Self {
            primary,
            fallback,
            cb: CircuitBreaker::new(
                resilience_cfg.failure_threshold,
                resilience_cfg.reset_timeout_ms,
            ),
            hedge_delay: Duration::from_millis(resilience_cfg.hedge_delay_ms),
            hedged_wins_total: AtomicU64::new(0),
        })
    }

    /// Executes an upstream prompt with circuit breaking and hedged fallback racing.
    ///
    /// Returns `(response_text, winning_provider_name)`.
    pub async fn execute(&self, prompt: &str) -> Result<(String, String), ResilienceError> {
        // Fail fast with `CircuitOpen` if the breaker is open or a half-open probe is active.
        if !self.cb.allow_request() {
            return Err(ResilienceError::CircuitOpen);
        }

        // Pin the primary future so it can be polled across two sequential `tokio::select!` blocks
        // without restarting the underlying HTTP request if the hedge timer fires.
        let primary_fut = self.primary.call(prompt);
        tokio::pin!(primary_fut);

        tokio::select! {
            // Case 1: Primary responds (or errors) before `hedge_delay` elapses.
            res = &mut primary_fut => {
                match res {
                    Ok(text) => {
                        self.cb.record_success();
                        Ok((text, self.primary.name.clone()))
                    }
                    Err(e) => {
                        // Primary failed quickly; try fallback sequentially if configured.
                        if let Some(fb) = &self.fallback {
                            match fb.call(prompt).await {
                                Ok(text) => {
                                    self.cb.record_success();
                                    self.hedged_wins_total.fetch_add(1, Ordering::Relaxed);
                                    Ok((text, fb.name.clone()))
                                }
                                Err(e2) => {
                                    self.cb.record_failure();
                                    Err(e2)
                                }
                            }
                        } else {
                            self.cb.record_failure();
                            Err(e)
                        }
                    }
                }
            }
            // Case 2: Primary exceeded `hedge_delay`; launch fallback and race both futures.
            _ = tokio::time::sleep(self.hedge_delay) => {
                if let Some(fb) = &self.fallback {
                    let fb_fut = fb.call(prompt);
                    tokio::pin!(fb_fut);

                    // Race `&mut primary_fut` vs `&mut fb_fut`. Whichever returns `Ok` first wins
                    // and drops the slower future, cancelling its socket I/O immediately.
                    tokio::select! {
                        res = &mut primary_fut => {
                            match res {
                                Ok(text) => {
                                    self.cb.record_success();
                                    Ok((text, self.primary.name.clone()))
                                }
                                // Primary errored; wait for the already in-flight fallback future.
                                Err(_) => match fb_fut.await {
                                    Ok(text) => {
                                        self.cb.record_success();
                                        self.hedged_wins_total.fetch_add(1, Ordering::Relaxed);
                                        Ok((text, fb.name.clone()))
                                    }
                                    Err(e2) => {
                                        self.cb.record_failure();
                                        Err(e2)
                                    }
                                }
                            }
                        }
                        res = &mut fb_fut => {
                            match res {
                                Ok(text) => {
                                    self.cb.record_success();
                                    self.hedged_wins_total.fetch_add(1, Ordering::Relaxed);
                                    Ok((text, fb.name.clone()))
                                }
                                // Fallback errored; fall back to awaiting the in-flight primary future.
                                Err(_) => match primary_fut.await {
                                    Ok(text) => {
                                        self.cb.record_success();
                                        Ok((text, self.primary.name.clone()))
                                    }
                                    Err(e1) => {
                                        self.cb.record_failure();
                                        Err(e1)
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // No fallback configured; continue awaiting the pinned primary future.
                    match primary_fut.await {
                        Ok(text) => {
                            self.cb.record_success();
                            Ok((text, self.primary.name.clone()))
                        }
                        Err(e) => {
                            self.cb.record_failure();
                            Err(e)
                        }
                    }
                }
            }
        }
    }

    /// Returns how many times the circuit breaker has transitioned into `OPEN`.
    pub fn circuit_trips_total(&self) -> u64 {
        self.cb.trips_total.load(Ordering::Relaxed)
    }

    /// Returns total requests fulfilled by the fallback provider after hedging or primary failure.
    pub fn hedged_wins_total(&self) -> u64 {
        self.hedged_wins_total.load(Ordering::Relaxed)
    }
}
