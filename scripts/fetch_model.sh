#!/usr/bin/env bash
# scripts/fetch_model.sh -- The AI Model Downloader (curl edition)
#
# What it is: A lightweight Bash setup script using `curl` to download the
# `all-MiniLM-L6-v2` ONNX model (`model.onnx`) and `tokenizer.json` from
# Hugging Face into `models/all-MiniLM-L6-v2/`.
#
# Why it exists: Model weights are ~90 MB and excluded from Git via `.gitignore`,
# so anyone cloning the repo can run this script once to fetch them locally.
# (Note: See `scripts/download_model.py` for the quantized model downloader
# driven directly by `config.yaml`.)

set -euo pipefail

MODEL_DIR="models/all-MiniLM-L6-v2"
mkdir -p "$MODEL_DIR"

echo "Downloading all-MiniLM-L6-v2 ONNX model and tokenizer..."
curl -fL "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx" \
  -o "$MODEL_DIR/model.onnx"
curl -fL "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json" \
  -o "$MODEL_DIR/tokenizer.json"

echo "Saved to $MODEL_DIR"
