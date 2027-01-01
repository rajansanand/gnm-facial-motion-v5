#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv venv
venv/bin/pip install -r requirements.txt
curl -fL --retry 2 https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_head.npz -o gnm_head.npz
printf '%s  %s\n' 89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44 gnm_head.npz | sha256sum -c
if [[ "${1:-}" == "--with-tracker" ]]; then
  for f in landmarks.onnx params.onnx face_detector.onnx geometry.npz; do
    curl -fL --retry 2 "https://huggingface.co/sayakaaiart/gnm-v4-lite/resolve/main/$f?download=true" -o "lite/$f"
  done
fi
