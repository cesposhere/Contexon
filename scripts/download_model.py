from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

try:
    from scripts.config import MODEL_PATH, REPO_ROOT, TOKENIZER_PATH
except ImportError:
    from config import MODEL_PATH, REPO_ROOT, TOKENIZER_PATH

REPO_ID = "Xenova/all-MiniLM-L6-v2"


def main() -> None:
    model_dest = Path(MODEL_PATH)
    tokenizer_dest = Path(TOKENIZER_PATH)

    (REPO_ROOT / "models").mkdir(parents=True, exist_ok=True)
    model_dest.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_dest.parent.mkdir(parents=True, exist_ok=True)

    downloads = [
        ("onnx/model_quantized.onnx", model_dest),
        ("tokenizer.json", tokenizer_dest),
    ]

    for filename, dest in downloads:
        cached_path = hf_hub_download(repo_id=REPO_ID, filename=filename)
        shutil.copy2(cached_path, dest)
        size = dest.stat().st_size
        print(f"Saved {dest} ({size} bytes)")


if __name__ == "__main__":
    main()
