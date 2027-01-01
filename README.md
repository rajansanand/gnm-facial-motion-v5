# GNM Facial Motion V5

A lightweight CPU-first, audio-driven **3D facial animation** research prototype. It generates expression and head/eye joint motion from audio and a chosen emotion, combines learned visemes with phoneme alignment and anatomical constraints, and renders actual 3D geometry at native 1080×1920 / 60 fps. This is an independent project built on Google GNM v4 and the GNM v4 Lite tracker, not a new GNM head model or a replacement for Google GNM.

[Watch the V5 demo (MP4)](examples/GNM-V5-Expanded-1080p60.mp4)

## What is included

- V5 trained temporal acoustic model and phoneme-conditioned viseme residual (~675 KiB combined, 183,644 learned parameters).
- Reproducible dataset extraction, actor-separated training, and rendering scripts, plus an explicit manifest of 1,092 licensed source clips and SHA-256 hashes.
- Precomputed viseme controls, trained blink direction, GNM mesh-landmark template, original synthetic dialogue and 535-frame V5 motion sequence.
- Evaluation and render QA reports; no earlier checkpoints, raw actor recordings, face identity vectors, or credentials.

## Measured training and evaluation

CREMA-D: 1,092 clips / 91 actors; 912 train clips from 76 actors and 180 held-out clips from 15 actors. 35,616 training and 6,769 held-out valid frames. Actor IDs partition the dataset but are not inputs to the model. No held-out actors are used in fitting. The original experiment ran entirely on CPU.

| Metric (same 180 held-out clips) | V4 benchmark | V5 |
|---|---:|---:|
| Overall motion coefficient RMSE | 0.25162 | 0.24804 |
| Aligned mouth aperture RMSE (mm) | 2.53648 | 2.49081 |
| Mouth aperture correlation | 0.61088 | 0.63418 |
| Eye/brow acceleration RMS | 0.009607 | 0.008073 |

The improvement is modest; eye/brow acceleration is a roughness proxy, not proof of subjective naturalness. Details in [training report](expanded/expanded_training_report.json). Benchmarks are for learned predictions before schematic lip-contact constraints; prior model weights are not included.

Native 1080×1920 at 60fps, 535 independently rendered frames (~8.92s). CPU render time 45.63 seconds on the test machine; fit/report 23.22 seconds excluding extraction. Full audio/video decode verified, original speech retained; four blinks and geometrical contact sampled. No optical-flow frame interpolation or duplicated encoded frames. Underlying acoustic model was learned at 15 Hz; curves sampled and viseme/blink layer evaluated at 60 Hz.

## Quick start

Linux with Python 3.12, FFmpeg, and Mesa EGL/software OpenGL. GPU not required. Python dependencies are listed in requirements.txt. The GNM head asset is downloaded separately from the upstream Apache-2.0 model; a SHA-256 verification is enforced.

```sh
bash setup.sh
bash render_demo.sh
```

The re-render uses the packaged V5 animation coefficients and original generated dialogue. To run inference again from the dialogue WAV files and transcript instead of the stored motion:

```sh
bash generate_demo.sh
```

To supply your own English dialogue, place 16kHz-compatible speech files in v5_demo/voice, set the associated transcript and emotion (ANG, DIS, FEA, HAP, NEU, SAD) in v5_demo/script.json, and optionally supply blink times in seconds in v5_demo/blink_times.json. The demo's layout and 60fps duration follow the dialogue timeline. Forced alignment is approximate; inspect results.

## Reproduce training

```sh
bash setup.sh --with-tracker
cd expanded
../venv/bin/python prepare_dataset.py 120  # resume in batches until all clips complete
../venv/bin/python train_v5.py
```

The source manifest fixes the clips, actor split, source URLs and hashes. The extractor tracks expressions/rotations at 15 Hz, extracts audio features from 16kHz PCM, aligns known transcripts, and deletes downloaded actor videos. Training uses train-only normalization and independent actor targets for evaluation. A separate copy of new weights is written to avoid overwriting the verified release. Extraction is the expensive step and requires network access. The original model's neutral target avatar is fixed in the release weights, which supply the same neutral initialization for retraining. Reproduction may vary with dependency versions and upstream availability. The newly packaged entry points are not a claim of a second full-scale training run.

## Limitations

The model does not create body or finger motion, synthesize voices, or guarantee perfect lip sync. It predicts motions rather than an identity; no face swapping, voice cloning or actor appearance generation is implemented. Training data consists of acted short English sentences, so long-form, spontaneous, multilingual and out-of-domain speech are not validated. Eyelid and consonant contact are approximate. A human sound-on review is necessary before use in production.

## Licensing

Original project code and learned weights: Apache-2.0 (see LICENSE and NOTICE), to the extent rights are held by the publisher. Upstream code and assets retain their own notices and licences. CREMA-D-derived records and reproducibility materials: ODbL 1.0 / DbCL 1.0, with source attribution and the freely available extraction recipe and pinned source manifest as the method for regenerating the derivative database. See [data notice](licenses/CREMA-LICENSE.txt), [ODbL](https://opendatacommons.org/licenses/odbl/1-0/), [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/). Respect performer and personality rights independently. No original actor media is included. The rendered example uses a synthetic identity and original Kokoro dialogue; use of GNM geometry and voices is attributed in NOTICE.

Sources: [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), [GNM Head](https://huggingface.co/google/gnm-v4), [GNM v4 Lite](https://huggingface.co/sayakaaiart/gnm-v4-lite), [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M).

### Release smoke test

The packaged `setup.sh` and `generate_demo.sh` were executed on a fresh CPU cloud environment: phoneme alignment, expression inference, 60 Hz rig sampling, blink and viseme layers, 535 native 1080×1920 frames and successful complete decoding. The re-render took 35.88 seconds; exact package versions are in requirements-lock.txt. The release's original preview remains the original V5 render, not the newly re-encoded smoke-test export.

The dataset preparation entry point was also smoke-tested on one original manifest clip (37 valid tracked frames, SHA-256 verified and phonemes aligned; temporary recording removed). The final full training report is from the original 1,092-clip run; a second full training run was not performed for packaging.
