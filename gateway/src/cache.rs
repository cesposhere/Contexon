//! cache.rs -- Short-Term Smart Memory (Tier 1A & Tier 1B Cache)
//!
//! What it does: Remembers answers in RAM for a configured TTL (5 minutes by
//! default). First it checks for an exact match (Tier 1A: word-for-word
//! identical). If that misses, it checks semantic similarity (Tier 1B: comparing
//! the mathematical meaning of the sentence so "Reset password" and "Change my
//! password" match).
//!
//! Why it matters: Repeated or reworded questions are answered in sub-millisecond
//! to ~15 ms without paying for a cloud AI call.
//!
//! Mechanics: Stores sanitized prompt strings alongside L2-normalized 384-d
//! embeddings, cached responses, and expiration timestamps inside a lock-striped
//! `DashMap` with capacity eviction.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::config::CacheConfig;

/// Cached response record paired with its unit-length embedding and TTL deadline.
struct CacheEntry {
    response: String,
    embedding: Vec<f32>,
    expires_at: Instant,
}

/// Concurrent exact and semantic cache with TTL expiration and bounded capacity.
pub struct SemanticCache {
    entries: DashMap<String, CacheEntry>,
    max_entries: usize,
    ttl: Duration,
    similarity_threshold: f32,
    exact_hits: AtomicU64,
    semantic_hits: AtomicU64,
}

/// Computes the dot product of two L2-normalized vectors (equivalent to cosine similarity).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

impl SemanticCache {
    /// Initializes an empty `SemanticCache` from `CacheConfig`.
    pub fn new(cfg: &CacheConfig) -> Self {
        Self {
            entries: DashMap::new(),
            max_entries: cfg.max_entries,
            ttl: Duration::from_secs(cfg.ttl_secs),
            similarity_threshold: cfg.similarity_threshold,
            exact_hits: AtomicU64::new(0),
            semantic_hits: AtomicU64::new(0),
        }
    }

    /// Tier 1A lookup: checks for an unexpired exact match on the sanitized prompt key.
    pub fn get_exact(&self, key: &str) -> Option<String> {
        let now = Instant::now();

        // Scope the `DashMap` read guard (`Ref`) inside `if let` so it is dropped
        // before calling `self.entries.remove(key)` on expired entries (avoids shard deadlock).
        if let Some(entry) = self.entries.get(key) {
            if now < entry.expires_at {
                self.exact_hits.fetch_add(1, Ordering::Relaxed);
                return Some(entry.response.clone());
            }
        } else {
            return None;
        }

        // Lazy eviction: remove expired key only after the read guard above was released.
        self.entries.remove(key);
        None
    }

    /// Tier 1B lookup: scans live entries for the highest dot-product score >= threshold.
    pub fn get_semantic(&self, embedding: &[f32]) -> Option<(String, f32)> {
        let now = Instant::now();
        let mut best: Option<(String, f32)> = None;

        for entry in self.entries.iter() {
            if now >= entry.expires_at {
                continue;
            }
            let score = dot(embedding, &entry.embedding);
            if score >= self.similarity_threshold
                && best.as_ref().is_none_or(|(_, best_score)| score > *best_score)
            {
                best = Some((entry.response.clone(), score));
            }
        }

        if best.is_some() {
            self.semantic_hits.fetch_add(1, Ordering::Relaxed);
        }

        best
    }

    /// Stores a new entry with `ttl` expiration, evicting expired or excess entries if full.
    pub fn insert(&self, key: String, embedding: Vec<f32>, response: String) {
        let now = Instant::now();

        // When at capacity, first purge all expired entries before evicting a live key.
        if self.entries.len() >= self.max_entries {
            self.entries.retain(|_, v| v.expires_at > now);
            if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
                // Capture one key and drop the iterator guard before calling `.remove()`
                // so `DashMap` never attempts a write lock while holding a shard read lock.
                let evict_key = self.entries.iter().next().map(|entry| entry.key().clone());
                if let Some(k) = evict_key {
                    self.entries.remove(&k);
                }
            }
        }

        self.entries.insert(
            key,
            CacheEntry {
                response,
                embedding,
                expires_at: now + self.ttl,
            },
        );
    }

    /// Returns cumulative Tier 1A exact cache hits.
    pub fn exact_hits(&self) -> u64 {
        self.exact_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative Tier 1B semantic cache hits.
    pub fn semantic_hits(&self) -> u64 {
        self.semantic_hits.load(Ordering::Relaxed)
    }
}
