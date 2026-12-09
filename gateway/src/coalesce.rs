//! Singleflight in-flight request coalescing for identical concurrent prompts.
//!
//! When multiple requests arrive simultaneously for the same normalized text
//! before an embedding is cached, only the first request ("leader") enters the
//! `DynamicBatcher`. All concurrent duplicates ("followers") subscribe to a
//! `tokio::sync::broadcast` channel and receive the leader's computed embedding.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use dashmap::mapref::entry::Entry;
use dashmap::DashMap;
use tokio::sync::broadcast;

use crate::batcher::{BatchError, DynamicBatcher};

/// RAII cleanup guard ensuring an in-flight key is removed from `DashMap` even if
/// the leader future is dropped/cancelled mid-flight (e.g. client disconnect or panic).
struct InFlightGuard {
    map: Arc<DashMap<String, broadcast::Sender<Result<Vec<f32>, BatchError>>>>,
    key: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.map.remove(&self.key);
    }
}

/// Deduplicates concurrent embedding requests keyed by trimmed input text.
#[derive(Clone)]
pub struct Coalescer {
    in_flight: Arc<DashMap<String, broadcast::Sender<Result<Vec<f32>, BatchError>>>>,
    batcher: DynamicBatcher,
    coalesced_count: Arc<AtomicU64>,
}

impl Coalescer {
    /// Creates a new `Coalescer` backed by the shared `DynamicBatcher`.
    pub fn new(batcher: DynamicBatcher) -> Self {
        Self {
            in_flight: Arc::new(DashMap::new()),
            batcher,
            coalesced_count: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Returns the cumulative number of follower requests coalesced onto leaders.
    pub fn coalesced_count(&self) -> u64 {
        self.coalesced_count.load(Ordering::Relaxed)
    }

    /// Returns the embedding for `text`, coalescing onto an existing leader if in flight.
    pub async fn infer(&self, text: String) -> Result<Vec<f32>, BatchError> {
        let key = text.trim().to_string();
        if key.is_empty() {
            return Err(BatchError::EmptyInput);
        }

        enum Role {
            Follower(broadcast::Receiver<Result<Vec<f32>, BatchError>>),
            Leader(broadcast::Sender<Result<Vec<f32>, BatchError>>),
        }

        // Scope the `DashMap::entry()` match inside a block so the shard write lock
        // (`Entry`) is guaranteed to be released before any `.await` point, preventing deadlocks.
        let role = {
            match self.in_flight.entry(key.clone()) {
                Entry::Occupied(entry) => Role::Follower(entry.get().subscribe()),
                Entry::Vacant(entry) => {
                    let (tx, _) = broadcast::channel(1);
                    entry.insert(tx.clone());
                    Role::Leader(tx)
                }
            }
        };

        match role {
            Role::Follower(mut rx) => {
                // Another task is already computing this key; await its broadcast result.
                self.coalesced_count.fetch_add(1, Ordering::Relaxed);
                rx.recv().await.map_err(|_| BatchError::WorkerClosed)?
            }
            Role::Leader(tx) => {
                // Register RAII guard so the key is cleaned up even if this future is cancelled.
                let guard = InFlightGuard {
                    map: Arc::clone(&self.in_flight),
                    key,
                };
                let res = self.batcher.infer(text).await;

                // Remove the key from `in_flight` BEFORE broadcasting so late arrivals do not
                // subscribe to a finished channel after `tx.send()` has already executed.
                drop(guard);
                let _ = tx.send(res.clone());
                res
            }
        }
    }
}
