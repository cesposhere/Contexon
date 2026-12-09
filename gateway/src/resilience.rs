use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{ProviderConfig, ResilienceConfig};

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

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub struct CircuitBreaker {
    state: AtomicU8,
    consecutive_failures: AtomicU32,
    opened_at_ms: AtomicU64,
    failure_threshold: u32,
    reset_timeout_ms: u64,
    trips_total: AtomicU64,
}

impl CircuitBreaker {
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

    pub fn allow_request(&self) -> bool {
        match self.state.load(Ordering::Acquire) {
            CLOSED => true,
            OPEN => {
                let opened_at = self.opened_at_ms.load(Ordering::Acquire);
                if now_ms().saturating_sub(opened_at) >= self.reset_timeout_ms {
                    self.state
                        .compare_exchange(OPEN, HALF_OPEN, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    pub fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Release);
        self.state.store(CLOSED, Ordering::Release);
    }

    pub fn record_failure(&self) {
        let failures = self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        let current = self.state.load(Ordering::Acquire);
        if current == HALF_OPEN || failures >= self.failure_threshold {
            self.opened_at_ms.store(now_ms(), Ordering::Release);
            let prev = self.state.swap(OPEN, Ordering::AcqRel);
            if prev != OPEN {
                self.trips_total.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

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

struct ProviderClient {
    name: String,
    http: Client,
    endpoint: String,
    model: String,
    api_key: Option<String>,
    api_key_env: String,
}

impl ProviderClient {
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

pub struct HedgedUpstream {
    primary: ProviderClient,
    fallback: Option<ProviderClient>,
    cb: CircuitBreaker,
    hedge_delay: Duration,
    hedged_wins_total: AtomicU64,
}

impl HedgedUpstream {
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

    pub async fn execute(&self, prompt: &str) -> Result<(String, String), ResilienceError> {
        if !self.cb.allow_request() {
            return Err(ResilienceError::CircuitOpen);
        }

        let primary_fut = self.primary.call(prompt);
        tokio::pin!(primary_fut);

        tokio::select! {
            res = &mut primary_fut => {
                match res {
                    Ok(text) => {
                        self.cb.record_success();
                        Ok((text, self.primary.name.clone()))
                    }
                    Err(e) => {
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
            _ = tokio::time::sleep(self.hedge_delay) => {
                if let Some(fb) = &self.fallback {
                    let fb_fut = fb.call(prompt);
                    tokio::pin!(fb_fut);

                    tokio::select! {
                        res = &mut primary_fut => {
                            match res {
                                Ok(text) => {
                                    self.cb.record_success();
                                    Ok((text, self.primary.name.clone()))
                                }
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

    pub fn circuit_trips_total(&self) -> u64 {
        self.cb.trips_total.load(Ordering::Relaxed)
    }

    pub fn hedged_wins_total(&self) -> u64 {
        self.hedged_wins_total.load(Ordering::Relaxed)
    }
}
