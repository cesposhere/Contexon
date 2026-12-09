# Contexon — High-Throughput, Fault-Tolerant AI Inference Gateway in Rust

Contexon is a low-latency, single-binary LLM and embedding inference gateway built in **Rust** (`Tokio`, `Axum`, `ONNX Runtime`). It eliminates async lock contention around local transformer inference, collapses duplicate in-flight requests via singleflight coalescing, enforces edge security and per-tenant token quotas, and routes traffic across a 3-tier cost/latency hierarchy with hedged multi-provider failover.

---

## System Architecture

```text
Client Request (POST /v1/infer | POST /v1/infer/stream)
       |
       v
+-----------------------------------------------------------------------+
| 1. Per-Tenant Token Bucket Limiter (budget.rs)                        |
|    - X-API-Key DashMap quota weighted by estimated prompt tokens      |
|    - Rejects exhausted tenants with HTTP 429 + Retry-After            |
+-----------------------------------------------------------------------+
       |
       v
+-----------------------------------------------------------------------+
| 2. Edge Security Firewall (firewall.rs)                               |
|    - Aho-Corasick DFA prompt-injection filter -> HTTP 403 Forbidden   |
|    - Pre-compiled Regex PII redaction (email, card, API keys)         |
+-----------------------------------------------------------------------+
       |
       v
+-----------------------------------------------------------------------+
| 3. Tier 1A: Exact Cache (cache.rs)                                    |
|    - O(1) DashMap lookup on sanitized prompt -> <0.5 ms ($0)          |
+-----------------------------------------------------------------------+
       | (Exact Miss)
       v
+-----------------------------------------------------------------------+
| 4. Singleflight Coalescer + Dynamic Micro-Batcher                     |
|    - coalesce.rs: DashMap + broadcast channel collapses identical     |
|      in-flight prompts (RAII Drop guard prevents leaked keys)         |
|    - batcher.rs: Bounded mpsc queue (cap 256, 429 backpressure)       |
|      accumulates up to 16 prompts over an 8 ms window                 |
|    - inference.rs: Lock-free spawn_blocking ONNX Runtime forward      |
|      pass ([batch, seq_len]) + L2-normalized mean pooling             |
+-----------------------------------------------------------------------+
       | (384-dim Unit Embedding)
       v
+-----------------------------------------------------------------------+
| 5. Tier 1B: Semantic Cache (cache.rs)                                 |
|    - Cosine similarity (dot product >= 0.82) -> ~15 ms ($0)           |
+-----------------------------------------------------------------------+
       | (Semantic Miss)
       v
+-----------------------------------------------------------------------+
| 6. Tier 2: Local ONNX Zero-Shot Intent Router (router.rs)             |
|    - Matches local intent prototypes (>= 0.56) -> ~15 ms ($0)         |
+-----------------------------------------------------------------------+
       | (Complex Query)
       v
+-----------------------------------------------------------------------+
| 7. Tier 3: Hedged Upstream + Circuit Breaker (resilience.rs)          |
|    - Lock-free atomic state machine (Closed -> Open -> HalfOpen probe) |
|    - Fires fallback provider via tokio::select! if primary > 120 ms   |
|    - SSE stream Drop guard aborts upstream calls on client disconnect |
+-----------------------------------------------------------------------+
```

---

## Benchmarks & Performance Evolution

All inference benchmarks were executed locally using `oha -n 500 -c 20` against `all-MiniLM-L6-v2` (384-dim embeddings) on Linux:

| Architecture / Phase | Status Mix | Throughput | p50 Latency | p99 Latency | RSS Memory | Key Engineering Takeaway |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Python FastAPI Baseline** | 100% `200` | 186.4 req/s | 101.7 ms | 230.5 ms | 196.5 MB | GIL + per-request FFI overhead caps throughput |
| **Rust Phase 1** (`Arc<Mutex<Session>>`) | 100% `200` | 86.4 req/s | 222.6 ms | 310.6 ms | 78.9 MB | Global `Mutex` serializes FFI and starves Tokio workers |
| **Rust Phase 2A** (`DynamicBatcher` only) | 100% `200` | 911.6 req/s | 18.3 ms | 40.5 ms | ~79.0 MB | `[16, seq_len]` SIMD batching yields **10.5x** speedup |
| **Rust Phase 2B** (`+ Coalescer`) | 100% `200` | **1,345.8 req/s** | **14.9 ms** | **18.4 ms** | **74.4 MB** | **7.2x faster than Python**, **95% less ONNX compute** |
| **Rust Phase 4** (Token-Bucket Load Shed) | `429` fast-path | **12,849.8 req/s** | **0.54 ms** | 20.0 ms | **74.4 MB** | Exhausted tenants shed at edge before touching ONNX |

### Key Takeaways
* **Eliminating `Mutex` around FFI:** Moving `ort::Session` into a dedicated `spawn_blocking` worker fed by a bounded `mpsc` micro-batcher (`max_batch_size: 16`, `batch_window_ms: 8`) turned a 2.1x deficit against Python into a **4.9x throughput lead**.
* **Singleflight Thundering-Herd Protection:** Under `c = 20` concurrent identical requests (`n = 500`), `Coalescer` collapsed **475 of 500 requests** onto 25 leader forward passes, cutting p99 latency to **18.4 ms**.
* **Tail-Latency Defense:** When primary upstream latency was injected at `300 ms`, `HedgedUpstream` triggered the `120 ms` hedge timer and resolved via the fallback provider in **~140–205 ms**, while the atomic circuit breaker tripped after 3 consecutive failures and short-circuited subsequent calls in **18 ms** (`503 Service Unavailable`).

---

## Tech Stack

* **Core Runtime & HTTP:** Rust, `tokio`, `axum` (JSON + SSE streaming)
* **Local ML Inference:** `ort` (`2.0.0-rc.15`, ONNX Runtime), `tokenizers` (`0.21`), `all-MiniLM-L6-v2`
* **Concurrency & State:** `dashmap` (sharded lock-free maps), `tokio::sync::{mpsc, oneshot, broadcast}`, `std::sync::atomic`
* **Edge Security & Upstream HTTP:** `aho-corasick` (DFA multi-pattern matching), `regex`, `reqwest` (`rustls-tls`)
* **Observability & Chaos Testing:** Prometheus text metrics (`/metrics`), Python `FastAPI` chaos mock (`scripts/mock_llm.py`), `oha`

---

## Project Structure

```text
contexon/
├── config.yaml                 # Centralized gateway, routing, quota & chaos settings
├── README.md                   # Public portfolio documentation
├── BUILD_REVIEW.md             # Architecture deep dive, debugging log & interview Q&A
├── gateway/
│   ├── Cargo.toml              # Rust dependencies & release profile
│   ├── static/
│   │   └── index.html          # Embedded Control Plane Dashboard (served at GET /)
│   └── src/
│       ├── main.rs             # Axum router, AppState, GET /, /v1/infer, /metrics, /health
│       ├── config.rs           # Strongly-typed YAML config loader & startup validation
│       ├── inference.rs        # Lock-free batched ONNX Runtime engine + mean pooling
│       ├── batcher.rs          # Bounded mpsc micro-batcher + 429 queue backpressure
│       ├── coalesce.rs         # Singleflight request coalescer + RAII Drop guard
│       ├── firewall.rs         # Aho-Corasick injection blocker + Regex PII redactor
│       ├── cache.rs            # Tier 1A exact & Tier 1B cosine-similarity cache
│       ├── router.rs           # 3-Tier cost-aware router (Cache -> Local -> External)
│       ├── budget.rs           # Per-tenant token-bucket rate/cost limiter
│       ├── resilience.rs       # Lock-free atomic circuit breaker + hedged failover
│       └── stream.rs           # SSE endpoint with RAII client-disconnect cancellation
├── baseline_py/                # Python FastAPI + ONNX baseline for A/B benchmarking
└── scripts/
    ├── config.py               # Path-independent YAML loader for Python scripts
    ├── download_model.py       # Quantized all-MiniLM-L6-v2 downloader driven by config.yaml
    ├── fetch_model.sh          # curl-based Hugging Face model & tokenizer downloader
    ├── mock_llm.py             # Chaos-injectable OpenAI-compatible mock upstream
    └── verify_all.sh           # End-to-end functional, chaos, SSE & benchmark harness
```

---

## Quickstart

### 1. Prerequisites
* Rust toolchain (`cargo`, `rustc` 1.78+)
* Python 3.10+ with `fastapi`, `uvicorn`, `pyyaml` (inside `baseline_py/.venv`)
* `oha` HTTP load generator (`cargo install oha`)
* `all-MiniLM-L6-v2` ONNX model and `tokenizer.json` (run `./scripts/fetch_model.sh` or `python3 scripts/download_model.py`)

### 2. Run the Automated End-to-End & Chaos Suite
```bash
chmod +x scripts/verify_all.sh
./scripts/verify_all.sh
```
This script builds the `--release` binary, launches local mock upstreams on ports `8082` and `8083`, verifies all security, caching, 3-tier routing, hedged failover, SSE disconnect cancellation, and token-bucket isolation invariants, runs an `oha` benchmark, and cleans up all child processes on exit.

### 3. Manual Startup
```bash
# Terminal 1: Start local mock upstreams (or configure real Groq/Gemini endpoints in config.yaml)
source baseline_py/.venv/bin/activate
MOCK_NAME=groq MOCK_DELAY_MS=40 uvicorn scripts.mock_llm:app --host 127.0.0.1 --port 8082

# Terminal 2: Export API keys and launch the release gateway
export GROQ_API_KEY="mock-key"
export FALLBACK_API_KEY="mock-fallback-key"
cargo run --release --manifest-path gateway/Cargo.toml
```

### 4. Interactive Control Plane Dashboard
With the gateway running, open `http://127.0.0.1:8080` in your browser to use the embedded Control Plane UI (`gateway/static/index.html`, compiled directly into the Rust binary via `include_str!`). From the dashboard you can run one-click presets (prompt injection, PII redaction, semantic cache, Tier 2 local route, Tier 3 hedged failover), abort an active SSE stream mid-flight to observe `contexon_stream_cancelled_total`, trigger a burst rate-limit flood (`HTTP 429`), and monitor live `/metrics` counters.

---

## API & CLI Usage Examples

### Standard Inference (`POST /v1/infer`)
```bash
# Tier 2 Local ONNX Route + PII Redaction ($0 external call)
curl -s -X POST http://127.0.0.1:8080/v1/infer \
  -H "Content-Type: application/json" \
  -H "X-API-Key: tenant-alpha" \
  -d '{"text": "Reset password for parthiv@example.com"}'
```
```json
{
  "response": "You can reset your password anytime at Settings > Security > Reset Password.",
  "tier": "local_onnx",
  "cache_status": "miss",
  "pii_redacted": true,
  "dim": 384,
  "provider": null
}
```

### SSE Streaming with Disconnect Cancellation (`POST /v1/infer/stream`)
```bash
curl -N -X POST http://127.0.0.1:8080/v1/infer/stream \
  -H "Content-Type: application/json" \
  -d '{"text": "Explain why a Rust Mutex bottlenecks ONNX Runtime under concurrency."}'
```

### Prometheus Telemetry (`GET /metrics`)
```bash
curl -s http://127.0.0.1:8080/metrics
```
Exposes counters for `contexon_requests_total`, `contexon_coalesced_total`, `contexon_firewall_blocked_total`, `contexon_firewall_redacted_total`, `contexon_cache_exact_hits_total`, `contexon_cache_semantic_hits_total`, `contexon_tier_cache_total`, `contexon_tier_local_total`, `contexon_tier_external_total`, `contexon_budget_rejected_total`, `contexon_circuit_trips_total`, `contexon_hedged_fallback_wins_total`, and `contexon_stream_cancelled_total`.

---

## Configuration Notes

* **Secrets via Environment Variables:** `config.yaml` specifies `api_key_env` (`GROQ_API_KEY`, `FALLBACK_API_KEY`) rather than raw credentials. Export them in the server shell before launching `contexon-gateway`.
* **Swapping to Cloud LLMs:** To route Tier 3 to live Groq or Gemini endpoints, update `router.primary_provider.endpoint` to `https://api.groq.com/openai/v1/chat/completions` or `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` and set the corresponding API key.
* **Similarity Threshold Calibration:** Because `EdgeFirewall` replaces sensitive values with `[REDACTED_*]` tokens before embedding, `cache.similarity_threshold` is calibrated to `0.82` and `router.local_route_threshold` to `0.56` to account for subword vector tilt on `all-MiniLM-L6-v2`.
