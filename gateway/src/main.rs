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

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) router: Arc<ThreeTierRouter>,
    pub(crate) firewall: Arc<EdgeFirewall>,
    pub(crate) budget: Arc<TokenBucketLimiter>,
    pub(crate) request_count: Arc<AtomicU64>,
    pub(crate) stream_cancelled_total: Arc<AtomicU64>,
}

#[derive(Deserialize)]
pub(crate) struct InferRequest {
    pub(crate) text: String,
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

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

async fn infer(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<InferRequest>,
) -> Result<Json<RouteOutcome>, Response> {
    let (sanitized, pii_redacted) = preflight_check(&state, &headers, &payload.text)?;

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
    let cfg_path = std::env::var("CONTEXON_CONFIG").unwrap_or_else(|_| "./config.yaml".to_string());
    let mut cfg = config::load_config(&cfg_path)?;
    if let Ok(cap) = std::env::var("CONTEXON_BUDGET_CAPACITY_TOKENS") {
        if let Ok(val) = cap.parse::<f64>() {
            if val > 0.0 {
                cfg.budget.capacity_tokens = val;
            }
        }
    }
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

    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/infer", post(infer))
        .route("/v1/infer/stream", post(stream::infer_stream))
        .with_state(state);

    let addr = format!("{}:{}", cfg.server.host, cfg.server.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("Listening on {}", listener.local_addr()?);

    axum::serve(listener, app).await?;
    Ok(())
}
