use std::time::Duration;

use thiserror::Error;
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{sleep_until, Instant};

use crate::config::BatcherConfig;
use crate::inference::InferenceEngine;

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

struct BatchItem {
    text: String,
    resp_tx: oneshot::Sender<Result<Vec<f32>, BatchError>>,
}

#[derive(Clone)]
pub struct DynamicBatcher {
    tx: mpsc::Sender<BatchItem>,
}

impl DynamicBatcher {
    pub fn new(mut engine: InferenceEngine, cfg: BatcherConfig) -> Self {
        let (tx, mut rx) = mpsc::channel::<BatchItem>(cfg.max_queue_size);

        tokio::spawn(async move {
            loop {
                let Some(first) = rx.recv().await else {
                    break;
                };

                let mut batch = Vec::with_capacity(cfg.max_batch_size);
                batch.push(first);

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
                            break;
                        }
                    }
                }

                let texts: Vec<String> = batch.iter().map(|i| i.text.clone()).collect();

                let (returned_engine, res) = tokio::task::spawn_blocking(move || {
                    let r = engine.embed_batch(&texts);
                    (engine, r)
                })
                .await
                .expect("inference worker panicked");
                engine = returned_engine;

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

    pub async fn infer(&self, text: String) -> Result<Vec<f32>, BatchError> {
        if text.trim().is_empty() {
            return Err(BatchError::EmptyInput);
        }

        let (resp_tx, resp_rx) = oneshot::channel();
        self.tx
            .try_send(BatchItem { text, resp_tx })
            .map_err(|err| match err {
                TrySendError::Full(_) => BatchError::QueueFull,
                TrySendError::Closed(_) => BatchError::WorkerClosed,
            })?;

        resp_rx.await.map_err(|_| BatchError::WorkerClosed)?
    }
}
