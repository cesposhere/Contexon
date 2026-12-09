//! router.rs -- The Decision Maker (3-Tier Cost-Aware Router)
//!
//! What it does: Chooses the cheapest, fastest way to answer a sanitized prompt:
//! - Tier 1A: Exact cache hit in `cache.rs` ($0, 0 ONNX compute).
//! - Tier 1B: Semantic cache hit in `cache.rs` after coalesced ONNX embedding ($0).
//! - Tier 2: Local ONNX intent match against `config.yaml` prototypes ($0).
//! - Tier 3: Escalates to an external cloud LLM via `resilience.rs` only on misses.
//!
//! Why it matters: Cuts cloud AI API bills and tail latency by resolving
//! repeated, rephrased, and FAQ traffic locally.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::Serialize;
use thiserror::Error;

use crate::batcher::BatchError;
use crate::cache::SemanticCache;
use crate::coalesce::Coalescer;
use crate::config::{ResilienceConfig, RouterConfig};
use crate::resilience::{HedgedUpstream, ResilienceError};

/// Unified routing error spanning local batch embedding and Tier 3 upstream calls.
#[derive(Debug, Error)]
pub enum RouterError {
    #[error("batch inference error: {0}")]
    Batch(#[from] BatchError),
    #[error("upstream resilience error: {0}")]
    Resilience(#[from] ResilienceError),
}

/// JSON payload returned by `/v1/infer` describing both the response and routing path.
#[derive(Debug, Clone, Serialize)]
pub struct RouteOutcome {
    pub response: String,
    pub tier: &'static str,
    pub cache_status: &'static str,
    pub pii_redacted: bool,
    pub dim: usize,
    pub provider: Option<String>,
}

/// Startup-embedded Tier 2 intent prototype paired with its static response.
struct EmbeddedRoute {
    embedding: Vec<f32>,
    response: String,
}

/// Coordinates Tier 1 cache, coalesced ONNX embedding, Tier 2 local routes, and Tier 3 upstream.
pub struct ThreeTierRouter {
    cache: Arc<SemanticCache>,
    coalescer: Coalescer,
    local_routes: Vec<EmbeddedRoute>,
    local_route_threshold: f32,
    upstream: HedgedUpstream,
    tier_cache_total: AtomicU64,
    tier_local_total: AtomicU64,
    tier_external_total: AtomicU64,
}

/// Dot product of unit-length embeddings (equal to cosine similarity).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

impl ThreeTierRouter {
    /// Initializes `HedgedUpstream` and pre-computes embeddings for all configured local routes.
    pub async fn new(
        cfg: &RouterConfig,
        resilience_cfg: &ResilienceConfig,
        cache: Arc<SemanticCache>,
        coalescer: Coalescer,
    ) -> Result<Self, RouterError> {
        let upstream = HedgedUpstream::new(&cfg.primary_provider, resilience_cfg)?;

        // Embed each local intent prototype once at startup so Tier 2 routing only needs
        // cheap float dot products at request time.
        let mut local_routes = Vec::with_capacity(cfg.local_routes.len());
        for route in &cfg.local_routes {
            let embedding = coalescer.infer(route.prototype.clone()).await?;
            local_routes.push(EmbeddedRoute {
                embedding,
                response: route.response.clone(),
            });
        }

        Ok(Self {
            cache,
            coalescer,
            local_routes,
            local_route_threshold: cfg.local_route_threshold,
            upstream,
            tier_cache_total: AtomicU64::new(0),
            tier_local_total: AtomicU64::new(0),
            tier_external_total: AtomicU64::new(0),
        })
    }

    /// Routes `sanitized_text` through Tiers 1A -> 1B -> 2 -> 3, populating cache on misses.
    pub async fn route(
        &self,
        sanitized_text: String,
        pii_redacted: bool,
    ) -> Result<RouteOutcome, RouterError> {
        // Tier 1A: Exact string match bypasses tokenization and ONNX runtime entirely.
        if let Some(resp) = self.cache.get_exact(&sanitized_text) {
            self.tier_cache_total.fetch_add(1, Ordering::Relaxed);
            return Ok(RouteOutcome {
                response: resp,
                tier: "cache_exact",
                cache_status: "exact_hit",
                pii_redacted,
                dim: 0,
                provider: None,
            });
        }

        // Compute (or coalesce onto) the 384-d unit embedding for Tier 1B and Tier 2 matching.
        let embedding = self.coalescer.infer(sanitized_text.clone()).await?;
        let dim = embedding.len();

        // Tier 1B: Semantic similarity hit across live cached embeddings.
        if let Some((resp, _score)) = self.cache.get_semantic(&embedding) {
            self.tier_cache_total.fetch_add(1, Ordering::Relaxed);
            return Ok(RouteOutcome {
                response: resp,
                tier: "cache_semantic",
                cache_status: "semantic_hit",
                pii_redacted,
                dim,
                provider: None,
            });
        }

        // Tier 2: Find the highest-scoring local intent prototype >= `local_route_threshold`.
        let mut best_local: Option<(&str, f32)> = None;
        for route in &self.local_routes {
            let score = dot(&embedding, &route.embedding);
            if score >= self.local_route_threshold
                && best_local
                    .as_ref()
                    .is_none_or(|(_, best_score)| score > *best_score)
            {
                best_local = Some((route.response.as_str(), score));
            }
        }

        if let Some((resp, _score)) = best_local {
            let resp = resp.to_string();
            // Cache the local route match under the exact sanitized prompt so future identical
            // requests resolve at Tier 1A without re-running ONNX.
            self.cache
                .insert(sanitized_text, embedding, resp.clone());
            self.tier_local_total.fetch_add(1, Ordering::Relaxed);
            return Ok(RouteOutcome {
                response: resp,
                tier: "local_onnx",
                cache_status: "miss",
                pii_redacted,
                dim,
                provider: None,
            });
        }

        // Tier 3: Escalate to external LLM with circuit breaker + hedged fallback racing.
        let (resp, provider_name) = self.upstream.execute(&sanitized_text).await?;
        self.cache
            .insert(sanitized_text, embedding, resp.clone());
        self.tier_external_total.fetch_add(1, Ordering::Relaxed);

        Ok(RouteOutcome {
            response: resp,
            tier: "external_llm",
            cache_status: "miss",
            pii_redacted,
            dim,
            provider: Some(provider_name),
        })
    }

    /// Returns cumulative responses served from Tier 1A or Tier 1B cache.
    pub fn tier_cache_total(&self) -> u64 {
        self.tier_cache_total.load(Ordering::Relaxed)
    }

    /// Returns cumulative responses served locally via Tier 2 ONNX intent matching.
    pub fn tier_local_total(&self) -> u64 {
        self.tier_local_total.load(Ordering::Relaxed)
    }

    /// Returns cumulative responses served via Tier 3 external LLM providers.
    pub fn tier_external_total(&self) -> u64 {
        self.tier_external_total.load(Ordering::Relaxed)
    }

    /// Delegates circuit trip count from `HedgedUpstream`.
    pub fn circuit_trips_total(&self) -> u64 {
        self.upstream.circuit_trips_total()
    }

    /// Delegates hedged fallback win count from `HedgedUpstream`.
    pub fn hedged_wins_total(&self) -> u64 {
        self.upstream.hedged_wins_total()
    }

    /// Exposes the underlying `Coalescer` for `/metrics` inspection.
    pub fn coalescer(&self) -> &Coalescer {
        &self.coalescer
    }

    /// Exposes the underlying `SemanticCache` for `/metrics` inspection.
    pub fn cache(&self) -> &SemanticCache {
        &self.cache
    }
}
