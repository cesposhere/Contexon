"""
baseline_py/app.py -- The Python Race Opponent (FastAPI + ONNX Baseline)

What it is: The single-item Python FastAPI + ONNX Runtime embedding service
(`~186.4 req/s` under `oha -n 500 -c 20`) from Phase 1.

Why it exists: Serves as the baseline "before" benchmark proving Contexon's
Rust gateway (`1,345.8 req/s` uncached coalesced / `24,000+ req/s` cached at
`~74 MB` RSS) delivers over 7x higher throughput at less than half the memory.

Mechanics: Loads the shared `config.yaml` settings via `scripts/config.py`,
executes synchronous ONNX inference inside FastAPI's worker threadpool (`def`,
not `async def`), and computes attention-masked mean pooling + L2 normalization.
"""

from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel
from tokenizers import Tokenizer

# Ensure repository root is on sys.path so `scripts.config` resolves from any CWD.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.config import INFERENCE_CFG, MODEL_PATH, TOKENIZER_PATH

# Initialize tokenizer and ONNX session once at module import using shared config.
tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
tokenizer.enable_truncation(max_length=INFERENCE_CFG["max_seq_len"])

opts = ort.SessionOptions()
opts.intra_op_num_threads = INFERENCE_CFG["intra_op_threads"]
opts.inter_op_num_threads = INFERENCE_CFG["inter_op_threads"]

session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts)

app = FastAPI()


class InferRequest(BaseModel):
    text: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Plain `def` tells FastAPI to dispatch inference on AnyIO's threadpool rather than
# blocking the asyncio event loop.
@app.post("/v1/infer")
def infer(req: InferRequest) -> dict[str, object]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="input text cannot be empty")

    # Tokenize into [1, seq_len] int64 arrays expected by all-MiniLM-L6-v2.
    encoding = tokenizer.encode(req.text)
    input_ids = np.array([encoding.ids], dtype=np.int64)
    attention_mask = np.array([encoding.attention_mask], dtype=np.int64)
    token_type_ids = np.array([encoding.type_ids], dtype=np.int64)

    outputs = session.run(
        None,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        },
    )

    # Attention-masked mean pooling across sequence tokens, then L2 normalization.
    last_hidden_state = outputs[0][0]
    mask = attention_mask[0].astype(np.float32)[:, np.newaxis]
    mask_sum = float(np.sum(mask))

    if mask_sum > 0.0:
        vec = np.sum(last_hidden_state * mask, axis=0) / mask_sum
    else:
        vec = np.zeros(last_hidden_state.shape[-1], dtype=np.float32)

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm

    return {"embedding": vec.tolist(), "dim": len(vec)}
