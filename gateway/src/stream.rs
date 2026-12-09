use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::Response;
use axum::Json;
use futures_util::stream::{self, Stream};

use crate::router::ThreeTierRouter;
use crate::{preflight_check, AppState, InferRequest};

struct StreamCancelGuard {
    completed: bool,
    cancelled_total: Arc<AtomicU64>,
}

impl Drop for StreamCancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.cancelled_total.fetch_add(1, Ordering::Relaxed);
        }
    }
}

enum StreamPhase {
    Pending {
        router: Arc<ThreeTierRouter>,
        sanitized: String,
        pii_redacted: bool,
    },
    Streaming {
        chunks: Vec<String>,
        idx: usize,
        tier: &'static str,
        provider: Option<String>,
    },
    Done,
}

pub(crate) async fn infer_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<InferRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, Response> {
    let (sanitized, pii_redacted) = preflight_check(&state, &headers, &payload.text)?;

    let guard = StreamCancelGuard {
        completed: false,
        cancelled_total: Arc::clone(&state.stream_cancelled_total),
    };

    let initial_phase = StreamPhase::Pending {
        router: Arc::clone(&state.router),
        sanitized,
        pii_redacted,
    };

    let sse_stream = stream::unfold((initial_phase, guard), |(phase, mut guard)| async move {
        match phase {
            StreamPhase::Pending {
                router,
                sanitized,
                pii_redacted,
            } => match router.route(sanitized, pii_redacted).await {
                Ok(outcome) => {
                    let chunks: Vec<String> = outcome
                        .response
                        .split_whitespace()
                        .map(str::to_owned)
                        .collect();
                    if chunks.is_empty() {
                        guard.completed = true;
                        let data = serde_json::json!({
                            "delta": "",
                            "tier": outcome.tier,
                            "done": true,
                        })
                        .to_string();
                        Some((
                            Ok(Event::default().data(data)),
                            (StreamPhase::Done, guard),
                        ))
                    } else {
                        tokio::time::sleep(Duration::from_millis(15)).await;
                        let delta = format!("{} ", chunks[0]);
                        let data = serde_json::json!({
                            "delta": delta,
                            "tier": outcome.tier,
                            "provider": outcome.provider,
                            "done": false,
                        })
                        .to_string();
                        Some((
                            Ok(Event::default().data(data)),
                            (
                                StreamPhase::Streaming {
                                    chunks,
                                    idx: 1,
                                    tier: outcome.tier,
                                    provider: outcome.provider,
                                },
                                guard,
                            ),
                        ))
                    }
                }
                Err(err) => {
                    guard.completed = true;
                    let data = serde_json::json!({
                        "error": err.to_string(),
                        "done": true,
                    })
                    .to_string();
                    Some((
                        Ok(Event::default().data(data)),
                        (StreamPhase::Done, guard),
                    ))
                }
            },
            StreamPhase::Streaming {
                chunks,
                idx,
                tier,
                provider,
            } => {
                if idx < chunks.len() {
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    let delta = format!("{} ", chunks[idx]);
                    let data = serde_json::json!({
                        "delta": delta,
                        "tier": tier,
                        "provider": provider,
                        "done": false,
                    })
                    .to_string();
                    Some((
                        Ok(Event::default().data(data)),
                        (
                            StreamPhase::Streaming {
                                chunks,
                                idx: idx + 1,
                                tier,
                                provider,
                            },
                            guard,
                        ),
                    ))
                } else {
                    guard.completed = true;
                    let data = serde_json::json!({
                        "delta": "",
                        "tier": tier,
                        "done": true,
                    })
                    .to_string();
                    Some((
                        Ok(Event::default().data(data)),
                        (StreamPhase::Done, guard),
                    ))
                }
            }
            StreamPhase::Done => None,
        }
    });

    Ok(Sse::new(sse_stream).keep_alive(KeepAlive::default()))
}
