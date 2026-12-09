use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use dashmap::DashMap;

use crate::config::BudgetConfig;

struct BucketState {
    tokens: f64,
    last_refill: Instant,
}

pub struct TokenBucketLimiter {
    buckets: DashMap<String, Mutex<BucketState>>,
    capacity: f64,
    refill_rate: f64,
    rejected_total: AtomicU64,
}

impl TokenBucketLimiter {
    pub fn new(cfg: &BudgetConfig) -> Self {
        Self {
            buckets: DashMap::new(),
            capacity: cfg.capacity_tokens,
            refill_rate: cfg.refill_tokens_per_sec,
            rejected_total: AtomicU64::new(0),
        }
    }

    pub fn check_and_consume(&self, tenant_id: &str, text: &str) -> Result<(), u64> {
        let cost = ((text.len() / 4).max(1)) as f64;

        if let Some(bucket) = self.buckets.get(tenant_id) {
            let mut state = bucket.lock().unwrap_or_else(|e| e.into_inner());
            return self.consume_locked(&mut state, cost);
        }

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

    fn consume_locked(&self, state: &mut BucketState, cost: f64) -> Result<(), u64> {
        let now = Instant::now();
        let elapsed = now.duration_since(state.last_refill).as_secs_f64();
        state.tokens = (state.tokens + elapsed * self.refill_rate).min(self.capacity);
        state.last_refill = now;

        if state.tokens >= cost {
            state.tokens -= cost;
            Ok(())
        } else {
            self.rejected_total.fetch_add(1, Ordering::Relaxed);
            let deficit = cost - state.tokens;
            let retry_after = (deficit / self.refill_rate).ceil().max(1.0) as u64;
            Err(retry_after)
        }
    }

    pub fn rejected_total(&self) -> u64 {
        self.rejected_total.load(Ordering::Relaxed)
    }
}
