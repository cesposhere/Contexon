import os
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    from scripts.config import SCRIPTS_CFG
except ImportError:
    from config import SCRIPTS_CFG

app = FastAPI()
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", str(SCRIPTS_CFG.get("default_mock_delay_ms", 40))))
FAIL_MODE = os.getenv("MOCK_FAIL", "0") == "1"
NAME = os.getenv("MOCK_NAME", "primary")

class Req(BaseModel):
    model: str
    messages: list[dict]

@app.post("/v1/chat/completions")
def chat(req: Req):
    if FAIL_MODE:
        raise HTTPException(status_code=500, detail=f"{NAME} simulated outage")
    time.sleep(DELAY_MS / 1000.0)
    prompt = req.messages[-1]["content"]
    return {
        "choices": [
            {"message": {"content": f"[{NAME}:{req.model}] Answer to: {prompt}"}}
        ]
    }
