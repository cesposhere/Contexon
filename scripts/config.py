"""
scripts/config.py -- The Shared Settings Reader

What it is: A small Python configuration loader that reads the root `config.yaml`
file as a single source of truth shared with the Rust gateway.

How it works: Uses `pathlib.Path(__file__).resolve().parents[1]` to locate
`config.yaml` relative to the repository root (overridable via `CONTEXON_CONFIG`),
so helper scripts find settings regardless of the caller's working directory.

Why it exists: Keeps ports, model/tokenizer paths, and benchmark parameters
centralized in `config.yaml` instead of duplicating hardcoded values.
"""

from pathlib import Path
from typing import Any
import os
import yaml

# Resolve repository root dynamically from this file's location (`scripts/config.py`).
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.getenv("CONTEXON_CONFIG", REPO_ROOT / "config.yaml"))


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Loads and parses YAML configuration from `path`."""
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# Eagerly parse shared sections at import time for scripts and FastAPI baseline.
CFG = load_config()
SERVER_CFG = CFG.get("server", {})
INFERENCE_CFG = CFG.get("inference", {})
BASELINE_PY_CFG = CFG.get("baseline_py", {})
SCRIPTS_CFG = CFG.get("scripts", {})

# Convenience derived constants resolved against REPO_ROOT.
GATEWAY_URL = f"http://{SERVER_CFG.get('host', '127.0.0.1')}:{SERVER_CFG.get('port', 8080)}"
MODEL_PATH = REPO_ROOT / INFERENCE_CFG.get("model_path", "./models/model_quantized.onnx")
TOKENIZER_PATH = REPO_ROOT / INFERENCE_CFG.get("tokenizer_path", "./models/tokenizer.json")
