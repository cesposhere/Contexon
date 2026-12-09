//! budget.rs -- The Credit Jar (Per-Tenant Rate Limiter)
//!
//! What it does: Tracks each user's API key (`X-API-Key`) in a `DashMap`
//! (a thread-safe lock-striped lookup table) and gives each tenant a refillable
//! jar of 500 credits (100 credits refilled per second). Longer prompts cost
//! more credits (`(bytes / 4).max(1)`).
//!
//! Why it matters: If one tenant spams the server, their jar empties and they
//! are shed at the edge with `HTTP 429` (Too Many Requests) + `Retry-After`,
//! while other tenants keep operating normally.
//!
//! Mechanics: Each tenant bucket refills lazily based on elapsed wall-clock
//! time inside a per-tenant `Mutex<BucketState>`, avoiding any global lock or
//! background timer task.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use dashmap::DashMap;

use crate::config::BudgetConfig;

/// Mutable refill state for a single tenant bucket.
struct BucketState {
    tokens: f64,
    last_refill: Instant,
}

/// Concurrent per-tenant token bucket limiter with `Retry-After` calculation.
pub struct TokenBucketLimiter {
    buckets: DashMap<String, Mutex<BucketState>>,
    capacity: f64,
    refill_rate: f64,
    rejected_total: AtomicU64,
}

impl TokenBucketLimiter {
    /// Creates a new limiter configured with `capacity_tokens` and `refill_tokens_per_sec`.
    pub fn new(cfg: &BudgetConfig) -> Self {
        Self {
            buckets: DashMap::new(),
            capacity: cfg.capacity_tokens,
            refill_rate: cfg.refill_tokens_per_sec,
            rejected_total: AtomicU64::new(0),
        }
    }

    /// Estimates token cost for `text` and attempts to consume it from `tenant_id`'s bucket.
    ///
    /// Returns `Ok(())` on success or `Err(retry_after_secs)` when the bucket lacks funds.
    pub fn check_and_consume(&self, tenant_id: &str, text: &str) -> Result<(), u64> {
        // Approximate BPE token count as `ceil_or_floor(bytes / 4)` with a minimum cost of 1.
        let cost = ((text.len() / 4).max(1)) as f64;

        // Fast path: take a shared read reference when the tenant already exists to avoid
        // allocating a `String` key on every request.
        if let Some(bucket) = self.buckets.get(tenant_id) {
            let mut state = bucket.lock().unwrap_or_else(|e| e.into_inner());
            return self.consume_locked(&mut state, cost);
        }

        // Slow path: lazily initialize a full bucket on a tenant's first request.
        let bucket = self
            .buckets
            .entry(tenant_id.to_string())
            .or_insert_with(|| {
                Mutex::new(BucketState {
                    tokens: self.capacity,
                    last_refill: Instant::now(),
                })
            });

        let mut state = bucket.lock().unwrap_or_else(|e| e.into_inner());
        self.consume_locked(&mut state, cost)
    }

    /// Refills `state` lazily by elapsed time and deducts `cost` if sufficient tokens exist.
    fn consume_locked(&self, state: &mut BucketState, cost: f64) -> Result<(), u64> {
        let now = Instant::now();
        let elapsed = now.duration_since(state.last_refill).as_secs_f64();

        // Add accrued tokens capped at `capacity`, then advance the refill timestamp.
        state.tokens = (state.tokens + elapsed * self.refill_rate).min(self.capacity);
        state.last_refill = now;

        if state.tokens >= cost {
            state.tokens -= cost;
            Ok(())
        } else {
            // Insufficient tokens: record rejection and return integer seconds needed to refill.
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            let deficit = cost - state.tokens;
            let retry_after = (deficit / self.refill_rate).ceil().max(1.0) as u64;
            Err(retry_after)
        }
    }

    /// Returns cumulative number of requests rejected with HTTP 429 by the limiter.
    pub fn rejected_total(&self) -> u64 {
        self.rejected_total.load(Ordering::Relaxed)
    }
}
