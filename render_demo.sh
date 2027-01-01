#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/v5_demo"
../venv/bin/python render_viseme_60.py
ffmpeg -hide_banner -loglevel error -y -i GNM-V5-60fps-Silent.mp4 -i demo_audio_temporal.wav -map 0:v:0 -map 1:a:0 -c:v copy -af 'loudnorm=I=-16:TP=-1.5:LRA=7' -c:a aac -b:a 160k -shortest -movflags +faststart GNM-V5-1080p60.mp4
ffmpeg -v error -xerror -i GNM-V5-1080p60.mp4 -f null -
