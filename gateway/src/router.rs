use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::Serialize;
use thiserror::Error;

use crate::batcher::BatchError;
use crate::cache::SemanticCache;
use crate::coalesce::Coalescer;
use crate::config::{ResilienceConfig, RouterConfig};
use crate::resilience::{HedgedUpstream, ResilienceError};

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("batch inference error: {0}")]
    Batch(#[from] BatchError),
    #[error("upstream resilience error: {0}")]
    Resilience(#[from] ResilienceError),
}

#[derive(Debug, Clone, Serialize)]
pub struct RouteOutcome {
    pub response: String,
    pub tier: &'static str,
    pub cache_status: &'static str,
    pub pii_redacted: bool,
    pub dim: usize,
    pub provider: Option<String>,
}

struct EmbeddedRoute {
    embedding: Vec<f32>,
    response: String,
}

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

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

impl ThreeTierRouter {
    pub async fn new(
        cfg: &RouterConfig,
        resilience_cfg: &ResilienceConfig,
        cache: Arc<SemanticCache>,
        coalescer: Coalescer,
    ) -> Result<Self, RouterError> {
        let upstream = HedgedUpstream::new(&cfg.primary_provider, resilience_cfg)?;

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

    pub async fn route(
        &self,
        sanitized_text: String,
        pii_redacted: bool,
    ) -> Result<RouteOutcome, RouterError> {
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

        let embedding = self.coalescer.infer(sanitized_text.clone()).await?;
        let dim = embedding.len();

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

    pub fn tier_cache_total(&self) -> u64 {
        self.tier_cache_total.load(Ordering::Relaxed)
    }

    pub fn tier_local_total(&self) -> u64 {
        self.tier_local_total.load(Ordering::Relaxed)
    }

    pub fn tier_external_total(&self) -> u64 {
        self.tier_external_total.load(Ordering::Relaxed)
    }

    pub fn circuit_trips_total(&self) -> u64 {
        self.upstream.circuit_trips_total()
    }

    pub fn hedged_wins_total(&self) -> u64 {
        self.upstream.hedged_wins_total()
    }

    pub fn coalescer(&self) -> &Coalescer {
        &self.coalescer
    }

    pub fn cache(&self) -> &SemanticCache {
        &self.cache
    }
}
