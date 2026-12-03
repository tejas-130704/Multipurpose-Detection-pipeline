#!/usr/bin/env bash
# Usage: ./1_download_models.sh [tiny|small|medium]
# Downloads PaddlePaddle's official PP-OCRv6 ONNX detector + recognizer (and their inference.yml).
# If the Jetson has no internet, run this on a PC and scp the models/ folder over.
set -e
TIER=${1:-small}
for part in det rec; do
  d=models/$TIER/$part
  mkdir -p "$d"
  for f in inference.onnx inference.yml; do
    echo "-> $TIER/$part/$f"
    curl -L --fail -o "$d/$f" \
      "https://huggingface.co/PaddlePaddle/PP-OCRv6_${TIER}_${part}_onnx/resolve/main/$f"
  done
done
ls -lh models/$TIER/*/
