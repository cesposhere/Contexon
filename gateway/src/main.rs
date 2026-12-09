//! main.rs -- The Front Door & Wiring Hub
//!
//! What it does: Starts the Axum web server on the configured host/port
//! (default 8080), wires all 10 specialized modules together, exposes HTTP/SSE
//! routes (`/v1/infer`, `/v1/infer/stream`, `/metrics`, `/health`), and maps
//! internal Rust errors into standard HTTP codes (`403`, `429`, `502`, `503`).
//!
//! Why it matters: Every other file is a specialized station; `main.rs` is the
//! entry point that initializes them and routes live traffic through them.
//!
//! How one request travels through these files:
//!   main.rs (receives request)
//!     -> budget.rs (checks if tenant has enough credits)
//!     -> firewall.rs (blocks prompt injections & scrubs PII/secrets)
//!     -> router.rs (orchestrates the 3 tiers)
//!          |-- Tier 1A: cache.rs (checks exact string match)
//!          |-- coalesce.rs -> batcher.rs -> inference.rs (384-d meaning vector)
//!          |-- Tier 1B: cache.rs (checks semantic similarity match)
//!          |-- Tier 2:  router.rs (checks local FAQ prototype match)
//!          +-- Tier 3:  resilience.rs (calls cloud AI with hedge & breaker)
//!     -> main.rs (sends JSON or SSE reply back to client)

mod batcher;
mod budget;
mod cache;
mod coalesce;
mod config;
mod firewall;
mod inference;
mod resilience;
mod router;
mod stream;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::response::Html;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;

use crate::batcher::{BatchError, DynamicBatcher};
use crate::budget::TokenBucketLimiter;
use crate::cache::SemanticCache;
use crate::coalesce::Coalescer;
use crate::firewall::{EdgeFirewall, FirewallError};
use crate::inference::InferenceEngine;
use crate::resilience::ResilienceError;
use crate::router::{RouteOutcome, RouterError, ThreeTierRouter};

/// Shared, cheaply cloneable application state injected into Axum handlers.
#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) router: Arc<ThreeTierRouter>,
    pub(crate) firewall: Arc<EdgeFirewall>,
    pub(crate) budget: Arc<TokenBucketLimiter>,
    pub(crate) request_count: Arc<AtomicU64>,
    pub(crate) stream_cancelled_total: Arc<AtomicU64>,
}

/// JSON request payload expected by `POST /v1/infer` and `POST /v1/infer/stream`.
#[derive(Deserialize)]
pub(crate) struct InferRequest {
    pub(crate) text: String,
}

/// Liveness probe returning `200 OK` JSON `{"status": "ok"}`.
async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

/// Exposes gateway, firewall, cache, router, resilience, and SSE metrics in Prometheus text format.
async fn metrics(State(state): State<AppState>) -> String {
    let req_count = state.request_count.load(Ordering::Relaxed);
    let coalesced_count = state.router.coalescer().coalesced_count();
    let blocked_count = state.firewall.blocked_count();
    let redacted_count = state.firewall.redacted_count();
    let exact_hits = state.router.cache().exact_hits();
    let semantic_hits = state.router.cache().semantic_hits();
    let tier_cache = state.router.tier_cache_total();
    let tier_local = state.router.tier_local_total();
    let tier_external = state.router.tier_external_total();
    let budget_rejected = state.budget.rejected_total();
    let circuit_trips = state.router.circuit_trips_total();
    let hedged_wins = state.router.hedged_wins_total();
    let stream_cancelled = state.stream_cancelled_total.load(Ordering::Relaxed);
    format!(
        "contexon_requests_total {req_count}\n\
         contexon_coalesced_total {coalesced_count}\n\
         contexon_firewall_blocked_total {blocked_count}\n\
         contexon_firewall_redacted_total {redacted_count}\n\
         contexon_cache_exact_hits_total {exact_hits}\n\
         contexon_cache_semantic_hits_total {semantic_hits}\n\
         contexon_tier_cache_total {tier_cache}\n\
         contexon_tier_local_total {tier_local}\n\
         contexon_tier_external_total {tier_external}\n\
         contexon_budget_rejected_total {budget_rejected}\n\
         contexon_circuit_trips_total {circuit_trips}\n\
         contexon_hedged_fallback_wins_total {hedged_wins}\n\
         contexon_stream_cancelled_total {stream_cancelled}\n"
    )
}

/// Shared edge preflight pipeline executed by both `/v1/infer` and `/v1/infer/stream`.
///
/// 1. Increments `contexon_requests_total`.
/// 2. Extracts tenant ID from `X-API-Key` (falling back to `"anonymous"`) and checks token budget.
/// 3. Runs `EdgeFirewall::inspect` to block prompt injections (403) and redact PII/secrets.
pub(crate) fn preflight_check(
    state: &AppState,
    headers: &HeaderMap,
    text: &str,
) -> Result<(String, bool), Response> {
    state.request_count.fetch_add(1, Ordering::Relaxed);

    let tenant_id = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("anonymous");

    if let Err(retry_after) = state.budget.check_and_consume(tenant_id, text) {
        return Err((
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, retry_after.to_string())],
            Json(serde_json::json!({ "error": "rate limit exceeded" })),
        )
            .into_response());
    }

    match state.firewall.inspect(text) {
        Ok(res) => Ok(res),
        Err(err @ FirewallError::PromptInjection) => Err((
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response()),
        Err(err) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": err.to_string() })),
        )
            .into_response()),
    }
}

/// Handles standard JSON inference requests (`POST /v1/infer`).
async fn infer(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<InferRequest>,
) -> Result<Json<RouteOutcome>, Response> {
    let (sanitized, pii_redacted) = preflight_check(&state, &headers, &payload.text)?;

    // Route through Tiers 1-3 and map domain errors to appropriate HTTP status codes.
    match state.router.route(sanitized, pii_redacted).await {
        Ok(outcome) => Ok(Json(outcome)),
        Err(err) => {
            let status = match &err {
                RouterError::Batch(BatchError::QueueFull) => StatusCode::TOO_MANY_REQUESTS,
                RouterError::Batch(BatchError::EmptyInput) => StatusCode::BAD_REQUEST,
                RouterError::Resilience(ResilienceError::CircuitOpen) => {
                    StatusCode::SERVICE_UNAVAILABLE
                }
                RouterError::Resilience(
                    ResilienceError::Http(_)
                    | ResilienceError::UpstreamStatus(_, _)
                    | ResilienceError::EmptyResponse,
                ) => StatusCode::BAD_GATEWAY,
                RouterError::Resilience(ResilienceError::MissingApiKey(_))
                | RouterError::Batch(_) => StatusCode::INTERNAL_SERVER_ERROR,
            };
            Err((status, Json(serde_json::json!({ "error": err.to_string() }))).into_response())
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load YAML configuration (supporting optional `CONTEXON_CONFIG` path override
    // and `CONTEXON_BUDGET_CAPACITY_TOKENS` override for benchmark runs).
    let cfg_path = std::env::var("CONTEXON_CONFIG").unwrap_or_else(|_| "./config.yaml".to_string());
    let mut cfg = config::load_config(&cfg_path)?;
    if let Ok(cap) = std::env::var("CONTEXON_BUDGET_CAPACITY_TOKENS") {
        if let Ok(val) = cap.parse::<f64>() {
            if val > 0.0 {
                cfg.budget.capacity_tokens = val;
            }
        }
    }

    // Construct the vertical inference pipeline bottom-up:
    // ONNX Engine -> Micro-Batcher -> Singleflight Coalescer -> Cache/Firewall/Budget -> Router.
    let engine = InferenceEngine::new(&cfg.inference)?;
    let batcher = DynamicBatcher::new(engine, cfg.batcher.clone());
    let coalescer = Coalescer::new(batcher);
    let firewall = Arc::new(EdgeFirewall::new(&cfg.firewall)?);
    let cache = Arc::new(SemanticCache::new(&cfg.cache));
    let budget = Arc::new(TokenBucketLimiter::new(&cfg.budget));
    let router = Arc::new(
        ThreeTierRouter::new(&cfg.router, &cfg.resilience, cache, coalescer).await?,
    );

    let state = AppState {
        router,
        firewall,
        budget,
        request_count: Arc::new(AtomicU64::new(0)),
        stream_cancelled_total: Arc::new(AtomicU64::new(0)),
    };

    // Mount HTTP/SSE routes onto the shared `AppState` router.
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/infer", post(infer))
        .route("/v1/infer/stream", post(stream::infer_stream))
        .route("/", get(|| async { Html(include_str!("../static/index.html")) }))
        .with_state(state);

    let addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("Listening on {}", listener.local_addr()?);

    axum::serve(listener, app).await?;
    Ok(())
}
