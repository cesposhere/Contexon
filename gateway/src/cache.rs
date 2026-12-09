use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::config::CacheConfig;

struct CacheEntry {
    response: String,
    embedding: Vec<f32>,
    expires_at: Instant,
}

pub struct SemanticCache {
    entries: DashMap<String, CacheEntry>,
    max_entries: usize,
    ttl: Duration,
    similarity_threshold: f32,
    exact_hits: AtomicU64,
    semantic_hits: AtomicU64,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

impl SemanticCache {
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

    pub fn get_exact(&self, key: &str) -> Option<String> {
        let now = Instant::now();
        if let Some(entry) = self.entries.get(key) {
            if now < entry.expires_at {
                self.exact_hits.fetch_add(1, Ordering::Relaxed);
                return Some(entry.response.clone());
            }
        } else {
            return None;
        }

        self.entries.remove(key);
        None
    }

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

    pub fn insert(&self, key: String, embedding: Vec<f32>, response: String) {
        let now = Instant::now();

        if self.entries.len() >= self.max_entries {
            self.entries.retain(|_, v| v.expires_at > now);
            if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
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

    pub fn exact_hits(&self) -> u64 {
        self.exact_hits.load(Ordering::Relaxed)
    }

    pub fn semantic_hits(&self) -> u64 {
        self.semantic_hits.load(Ordering::Relaxed)
    }
}
