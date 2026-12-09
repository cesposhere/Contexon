//! stream.rs -- Live Word-by-Word Typing (SSE Streaming)
//!
//! What it does: Powers `POST /v1/infer/stream`, sending the response back
//! token-by-token over Server-Sent Events (SSE). If the client closes their
//! connection mid-stream, Axum drops the `unfold` stream future, cancelling any
//! awaited upstream request and firing `StreamCancelGuard::drop`.
//!
//! Why it matters: Delivers streaming responses to clients and stops wasting
//! upstream compute/metrics when disconnected clients leave early.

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

/// RAII guard stored inside the SSE stream state machine.
///
/// If the stream is dropped before the final `"done": true` event sets
/// `completed = true`, `Drop` increments `contexon_stream_cancelled_total`.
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

/// Explicit state machine driven by `futures_util::stream::unfold`.
enum StreamPhase {
    /// Initial state before routing resolves the response.
    Pending {
        router: Arc<ThreeTierRouter>,
        sanitized: String,
        pii_redacted: bool,
    },
    /// Emits whitespace-delimited token chunks one SSE event at a time.
    Streaming {
        chunks: Vec<String>,
        idx: usize,
        tier: &'static str,
        provider: Option<String>,
    },
    /// Terminal state causing `unfold` to yield `None` and close the SSE stream.
    Done,
}

/// Handles `POST /v1/infer/stream`, validating budget/firewall before opening SSE.
pub(crate) async fn infer_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<InferRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, Response> {
    // Enforce token bucket (429) and edge firewall (403) before upgrading to SSE
    // so rejected requests return standard HTTP error status codes and headers.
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

    // Drive routing and chunked token emission lazily inside `unfold`.
    // If the client disconnects at any `.await` point, Axum drops this stream future,
    // aborting `router.route(...)` / `sleep(...)` and firing `StreamCancelGuard::drop`.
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
                        // Empty response: mark stream complete and emit terminal frame.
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
                        // Brief pacing delay per chunk makes mid-stream disconnects observable
                        // and emits the first token delta before transitioning to `Streaming`.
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
                    // Routing/upstream error after stream opened: report error frame and mark
                    // `completed = true` so upstream errors are not miscounted as disconnects.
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
                    // Emit remaining token deltas sequentially with 15 ms pacing.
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
                    // All chunks emitted; mark guard complete before sending final `done: true`.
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
