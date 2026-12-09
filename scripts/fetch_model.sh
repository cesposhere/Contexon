#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="models/all-MiniLM-L6-v2"
mkdir -p "$MODEL_DIR"

echo "Downloading all-MiniLM-L6-v2 ONNX model and tokenizer..."
curl -fL "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx" \
  -o "$MODEL_DIR/model.onnx"
curl -fL "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json" \
  -o "$MODEL_DIR/tokenizer.json"

echo "Saved to $MODEL_DIR"
