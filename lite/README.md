---
license: apache-2.0
library_name: onnx
pipeline_tag: image-to-3d
base_model:
  - google/gmr-v4
  - google/glr-v4
base_model_relation: finetune
tags:
  - gnm
  - 3dmm
  - face-tracking
  - head-tracking
  - onnx
  - cpu
---

# Lite parameter estimator for GNM Head v4

Estimates the parameters of Google's [GNM Head v4](https://huggingface.co/google/gnm-v4) from a face image or video, on a CPU at about 30 fps. It returns the same four arrays as Google's [GMR](https://huggingface.co/google/gmr-v4), with a 38 MB download instead of 1.87 GB.

This is an independent project and not a Google release. It was made for [GNM Tracker](https://github.com/sayaka-aiart/GNMTracker). 日本語の説明は [README.ja.md](README.ja.md) にあります。

![Input frames and the estimated heads](preview.jpg)

*Top: frames from Google's synthetic sample videos. Bottom: the returned parameters drawn with Google's GNM mesh. These four videos were also training data.*

## Quick start

```bash
pip install -r requirements.txt
python predict.py example.jpg --preview landmarks.png
python predict.py clip.mp4 --output clip.npz
```

From Python:

```python
import cv2
from predict import Estimator

estimator = Estimator()
result = estimator(cv2.imread("example.jpg"))  # None if no face was found
print(result["expression.coefficients"].shape)  # (383,)
```

Pass the frames of a video in order. The head shape is averaged over time, so call `estimator.reset()` before a different person or video.

| Output | Shape | Meaning |
|---|---|---|
| `expression.coefficients` | 383 | GNM v4 expression |
| `identity.coefficients` | 253 | GNM v4 head shape |
| `rotations.rotmats` | 4 × 3 × 3 | Neck, head, left eye, right eye. The neck is in camera space, the others are relative to their parent joint |
| `translation.camera` | 3 | Root translation in metres. X right, Y down, Z forward |
| `points`, `sigma` | 729 × 2, 729 | Landmarks in image pixels and their uncertainty |

The camera is assumed to have a 60° diagonal field of view. Use `--fov`, or pass a 3 × 3 matrix as `estimator(image, camera)`, if you know the real value. It affects distance and head shape the most.

## How it works

1. `face_detector.onnx` (YuNet) finds the face in the first frame.
2. `landmarks.onnx` (Google's small GLR) finds 729 landmarks.
3. `params.onnx`, the new model, turns those landmarks into GNM parameters.
4. `refine.py` corrects them so that the head matches the landmarks, using `geometry.npz`.

| File | Size | Notes |
|---|---:|---|
| `landmarks.onnx` | 33 MB | FP32, for CPUs. Matches Google's LiteRT model to 0.001 px on a test image |
| `landmarks_fp16.onnx` | 17 MB | Same model for GPUs. Slower on a CPU. `predict.py` does not use it |
| `params.onnx` | 1.9 MB | 729 landmarks to parameters |
| `geometry.npz` | 2.5 MB | GNM Head reduced to the 729 landmark vertices |
| `face_detector.onnx` | 0.2 MB | YuNet 2023mar |

To use `params.onnx` from another language, give it `points` (N × 729 × 2, pixels of the full image, float32) and `camera_to_image` (N × 3 × 3, float32). It returns the first four arrays above and `valid`, which is false for an implausible face. The landmarks must come from GLR v4. Points from MediaPipe or other detectors do not work.

## Accuracy

There is no 3D ground truth here. The tables show how close the result is to other systems.

**Compared with the full pipeline** (GMR, the large GLR and the same refinement) on 31 AI-generated clips, 8,282 frames, none of them used for training. Smaller is better.

| Mean difference | `params.onnx` only | With `refine.py` |
|---|---:|---:|
| 44 expressions, on a scale of 0–100 | 6.3 | 3.0 |
| Head rotation | 0.8° | 0.6° |
| Gaze | 4.9° | 2.1° |
| Mesh to landmarks, % of face size\* | 0.61 | 0.27 |
| Mesh to landmarks at the lips, % of face size\* | 0.57 | 0.10 |

\* Median, 243 frames, including Google's sample videos. The expression values come from Google's [Expression Mapper](https://huggingface.co/google/gnm-expression-mapper-v4), reduced to ARKit-style names without the gaze channels. The reference uses the same refinement, which favours the right column.

**Compared with unrelated trackers**, refinement makes little difference to the expressions:

| Correlation of the motion | `params.onnx` only | With `refine.py` | Full pipeline |
|---|---:|---:|---:|
| MediaPipe, the same 31 clips | 0.70 | 0.67 | 0.64 |
| iPhone ARKit, 9 webcam takes of one person | 0.50 | 0.53 | not measured |

Use the refinement when the mesh has to fit the face. If you only need expressions, `--no-refine` or `Estimator(refine=False)` is simpler and works about as well.

**Speed:** 34 ms per frame (median) on a Ryzen 9 9900X with 4 threads, of which refinement takes about 2 ms. Video decoding is not included.

## Limitations

- Many strong expressions come out weaker than on an iPhone. In the iPhone takes, smiles of 47 were estimated at about 20. Puffed cheeks were not detected at all.
- The tongue extends less than in the full pipeline (45 instead of 65 on frames with the tongue out).
- Large side views, glasses, hands in front of the face and poor light were not evaluated separately.
- Only one real person was tested. The other evaluation faces are AI-generated. Differences between age groups, genders and skin tones were not measured.
- It follows one face and does not smooth the output, apart from a light damping of the expression in the refinement.
- Not intended for identification, surveillance or medical use.

## Training

`params.onnx` holds a rank-64 linear model for the expression and a small neural network (192 and 128 hidden units) for pose, distance, gaze and head shape. Both learned from landmarks only:

- synthetic landmarks projected from GNM Head v4 with random shapes, expressions and poses
- Google's four synthetic GNM sample videos, 400 frames and their mirror images, labelled by the full pipeline

The weights contain no images, and this training added no recordings of real people.

## License

Apache License 2.0. Google's models and sample media, YuNet and the GNM tongue mesh keep their own notices. See [NOTICE](NOTICE) and [licenses](licenses).
