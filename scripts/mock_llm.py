"""
scripts/mock_llm.py -- The Fake Cloud AI (Chaos Simulator)

What it is: A lightweight FastAPI web server that mimics an OpenAI-compatible
cloud LLM endpoint (`/v1/chat/completions`) locally on ports 8082 and 8083.

How it works: Instead of calling paid external APIs during local testing and
benchmarks, Contexon routes Tier 3 requests to this local server.

Why it is special: Behavior can be controlled dynamically via env vars:
- MOCK_DELAY_MS=300 forces artificial latency so Contexon's hedged failover
  (racing a faster backup AI after 120 ms) beats the slow primary.
- MOCK_FAIL=1 forces HTTP 500 errors so Contexon's atomic circuit breaker
  trips open after consecutive failures.
- MOCK_NAME identifies the simulated provider in returned responses.
"""

import os
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load shared defaults from root config.yaml regardless of working directory.
try:
    from scripts.config import SCRIPTS_CFG
except ImportError:
    from config import SCRIPTS_CFG

app = FastAPI()

# Runtime chaos knobs read once at process startup.
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", str(SCRIPTS_CFG.get("default_mock_delay_ms", 40))))
FAIL_MODE = os.getenv("MOCK_FAIL", "0") == "1"
NAME = os.getenv("MOCK_NAME", "primary")


class Req(BaseModel):
    model: str
    messages: list[dict]


@app.post("/v1/chat/completions")
def chat(req: Req):
    # Simulate an upstream 500 outage when MOCK_FAIL=1 is set.
    if FAIL_MODE:
        raise HTTPException(status_code=500, detail=f"{NAME} simulated outage")

    # Inject configurable response latency to test hedged failover races.
    time.sleep(DELAY_MS / 1000.0)
    prompt = req.messages[-1]["content"]
    return {
        "choices": [
            {"message": {"content": f"[{NAME}:{req.model}] Answer to: {prompt}"}}
        ]
    }
