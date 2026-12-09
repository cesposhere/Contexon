from pathlib import Path
from typing import Any
import os
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.getenv("CONTEXON_CONFIG", REPO_ROOT / "config.yaml"))


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


CFG = load_config()
SERVER_CFG = CFG.get("server", {})
INFERENCE_CFG = CFG.get("inference", {})
BASELINE_PY_CFG = CFG.get("baseline_py", {})
SCRIPTS_CFG = CFG.get("scripts", {})

GATEWAY_URL = f"http://{SERVER_CFG.get('host', '127.0.0.1')}:{SERVER_CFG.get('port', 8080)}"
MODEL_PATH = REPO_ROOT / INFERENCE_CFG.get("model_path", "./models/model_quantized.onnx")
TOKENIZER_PATH = REPO_ROOT / INFERENCE_CFG.get("tokenizer_path", "./models/tokenizer.json")
