//! batcher.rs -- The Elevator (Dynamic Micro-Batcher)
//!
//! What it does: Instead of running the local AI model 16 separate times for 16
//! users, it collects incoming requests in a bounded queue (capped at 256) for
//! up to 8 ms or 16 requests, packs them together, and sends them to
//! `inference.rs` as a single group.
//!
//! Why it matters: CPUs execute matrix math much faster on a batch of sentences
//! at once than one by one -- this alone lifted Rust throughput by ~10x.
//!
//! Mechanics: Incoming embedding requests enter a bounded MPSC queue. A
//! background Tokio coordinator task pulls the first item, waits up to
//! `batch_window_ms` (or until `max_batch_size` is reached) to coalesce
//! concurrent arrivals into a single rectangular batch, runs
//! `InferenceEngine::embed_batch` on a blocking OS thread, and fans results
//! back out over per-request `oneshot` channels.

use std::time::Duration;

use thiserror::Error;
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{sleep_until, Instant};

use crate::config::BatcherConfig;
use crate::inference::InferenceEngine;

/// Errors surfaced by the micro-batcher queue or underlying ONNX inference.
///
/// Derives `Clone` so `Coalescer` can broadcast `Result<Vec<f32>, BatchError>`
/// across multiple waiting subscriber tasks.
#[derive(Debug, Clone, Error)]
pub enum BatchError {
    #[error("batch queue is full")]
    QueueFull,
    #[error("input text cannot be empty")]
    EmptyInput,
    #[error("batch worker closed")]
    WorkerClosed,
    #[error("inference error: {0}")]
    Inference(String),
}

/// Single queued work unit pairing input text with its caller's reply channel.
struct BatchItem {
    text: String,
    resp_tx: oneshot::Sender<Result<Vec<f32>, BatchError>>,
}

/// Thread-safe handle for submitting texts to the background micro-batch worker.
#[derive(Clone)]
pub struct DynamicBatcher {
    tx: mpsc::Sender<BatchItem>,
}

impl DynamicBatcher {
    /// Spawns the background micro-batch collector and blocking inference loop.
    pub fn new(mut engine: InferenceEngine, cfg: BatcherConfig) -> Self {
        // Bounded MPSC channel provides non-blocking backpressure when `max_queue_size` is reached.
        let (tx, mut rx) = mpsc::channel::<BatchItem>(cfg.max_queue_size);

        tokio::spawn(async move {
            loop {
                // Sleep cleanly with zero CPU usage until at least one request arrives.
                let Some(first) = rx.recv().await else {
                    break;
                };

                let mut batch = Vec::with_capacity(cfg.max_batch_size);
                batch.push(first);

                // Open a bounded collection window starting from the arrival of the first item.
                // Pinning the sleep future outside the loop avoids re-registering timers per item.
                let deadline = Instant::now() + Duration::from_millis(cfg.batch_window_ms);
                let sleep = sleep_until(deadline);
                tokio::pin!(sleep);

                while batch.len() < cfg.max_batch_size {
                    tokio::select! {
                        maybe_item = rx.recv() => {
                            match maybe_item {
                                Some(item) => batch.push(item),
                                None => break,
                            }
                        }
                        _ = &mut sleep => {
                            // Window expired; dispatch whatever items were collected so far.
                            break;
                        }
                    }
                }

                let texts: Vec<String> = batch.iter().map(|i| i.text.clone()).collect();

                // Move ownership of `engine` into Tokio's blocking threadpool so CPU-bound ONNX
                // execution never stalls async reactor worker threads, then reclaim `engine`.
                let (returned_engine, res) = tokio::task::spawn_blocking(move || {
                    let r = engine.embed_batch(&texts);
                    (engine, r)
                })
                .await
                .expect("inference worker panicked");
                engine = returned_engine;

                // Fan out each item's embedding (or shared error message) via its `oneshot` sender.
                // Ignore send errors if a client already disconnected and dropped its receiver.
                match res {
                    Ok(vecs) => {
                        for (item, vec) in batch.into_iter().zip(vecs) {
                            let _ = item.resp_tx.send(Ok(vec));
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        for item in batch {
                            let _ = item.resp_tx.send(Err(BatchError::Inference(msg.clone())));
                        }
                    }
                }
            }
        });

        Self { tx }
    }

    /// Enqueues `text` for batched embedding inference without blocking if the queue is full.
    pub async fn infer(&self, text: String) -> Result<Vec<f32>, BatchError> {
        if text.trim().is_empty() {
            return Err(BatchError::EmptyInput);
        }

        let (resp_tx, resp_rx) = oneshot::channel();

        // Use `try_send` instead of `send().await` so saturated queues fail fast with
        // `QueueFull` (HTTP 429) rather than piling up unbounded suspended Tokio tasks.
        self.tx
            .try_send(BatchItem { text, resp_tx })
            .map_err(|err| match err {
                TrySendError::Full(_) => BatchError::QueueFull,
                TrySendError::Closed(_) => BatchError::WorkerClosed,
            })?;

        resp_rx.await.map_err(|_| BatchError::WorkerClosed)?
    }
}
