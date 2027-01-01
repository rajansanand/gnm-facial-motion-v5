#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/v5_demo"
cp ../expanded/gnm_audio_temporal_v5.npz .
cp ../expanded/gnm_viseme_residual_v5.npz .
../venv/bin/python align_phones.py --demo
../venv/bin/python infer_temporal.py
../venv/bin/python resample_rig60.py
../venv/bin/python blink_motion_60.py
../venv/bin/python infer_viseme_60.py
cd ..
bash render_demo.sh
