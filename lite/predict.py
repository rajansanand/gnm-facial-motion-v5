"""Estimate GNM Head v4 parameters from a face image or video on the CPU.

    pip install numpy opencv-python onnxruntime
    python predict.py photo.jpg
    python predict.py clip.mp4 --output clip.npz

The arrays in the .npz file use the same names and shapes as Google's GMR.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from refine import Refiner

HERE = Path(__file__).resolve().parent
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SIZE = 448  # Input size of the landmark model.


def session(name, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # Reading the bytes here also works in folders with non-ASCII names.
    data = (HERE / name).read_bytes()
    return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


def camera_matrix(width, height, fov=60.0):
    """Pinhole camera from a diagonal field of view in degrees."""
    f = np.hypot(width, height) / (2 * np.tan(np.deg2rad(fov) / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float32)


class Estimator:
    """Follows one face. Call reset() before an unrelated image."""

    def __init__(self, refine=True, threads=4):
        self.landmarks = session("landmarks.onnx", threads)
        self.params = session("params.onnx", 1)
        self.refiner = Refiner() if refine else None
        model = np.frombuffer((HERE / "face_detector.onnx").read_bytes(), np.uint8)
        self.detector = cv2.FaceDetectorYN.create(
            "onnx", model, np.empty(0, np.uint8), (320, 320), 0.7
        )
        self.reset()

    def reset(self):
        self.points = None
        if self.refiner:
            self.refiner.reset()

    def find_face(self, bgr):
        """Two corners of the largest face, or None."""
        h, w = bgr.shape[:2]
        scale = 320 / max(w, h)
        small = np.zeros((320, 320, 3), np.uint8)
        fit = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))))
        small[: fit.shape[0], : fit.shape[1]] = fit
        faces = self.detector.detect(small)[1]
        if faces is None:
            return None
        x, y, bw, bh = max(faces, key=lambda b: b[2] * b[3] * b[-1])[:4]
        return np.array([[x, y - bh * 0.12], [x + bw, y + bh]], np.float32) / scale

    def find_landmarks(self, bgr, area):
        """729 points in image pixels, and their uncertainty as a share of the crop."""
        low, high = area.min(0), area.max(0)
        side = float((high - low).max()) * 1.2
        x, y = (low + high) / 2 - side / 2
        scale = SIZE / side
        if scale < 0.5:  # Average large faces down first to avoid aliasing.
            bgr = cv2.resize(bgr, None, fx=2 * scale, fy=2 * scale, interpolation=cv2.INTER_AREA)
            matrix = np.array([[0.5, 0, -x * scale], [0, 0.5, -y * scale]])
        else:
            matrix = np.array([[scale, 0, -x * scale], [0, scale, -y * scale]])
        crop = cv2.warpAffine(bgr, matrix, (SIZE, SIZE))  # Black outside the image.
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        points, variance = self.landmarks.run(
            ["landmarks_pixel", "landmarks_variances"], {"image": crop[None]}
        )
        sigma = np.sqrt(np.maximum(variance[0, :, 0], 0)) / SIZE
        return (points[0] / scale + [x, y]).astype(np.float32), sigma

    def __call__(self, bgr, camera=None):
        """Return a dict of arrays for one BGR image, or None without a usable face."""
        area = self.points
        if area is None:
            area = self.find_face(bgr)
            if area is None:
                return None
            # The second pass frames the face by its landmarks, as in a video.
            area, _ = self.find_landmarks(bgr, area)
        points, sigma = self.find_landmarks(bgr, area)
        self.points = None
        inside = ((points >= 0) & (points < bgr.shape[1::-1])).all(axis=1)
        size = np.ptp(points, axis=0).max()
        if not np.isfinite(size) or size < 48 or np.median(sigma) > 0.018 or inside.mean() < 0.35:
            return None  # No face here, too small, or mostly outside the image.
        if camera is None:
            camera = camera_matrix(bgr.shape[1], bgr.shape[0])
        names = [o.name for o in self.params.get_outputs()]
        values = self.params.run(None, {"points": points[None], "camera_to_image": camera[None]})
        result = {k: v[0] for k, v in zip(names, values)}
        if not result.pop("valid"):
            return None
        if self.refiner:
            result = self.refiner(result, points, sigma, inside, camera)
            if result is None:
                return None
        self.points = points
        return dict(result, points=points, sigma=sigma, camera_to_image=camera)


def frames(path):
    if path.suffix.lower() in IMAGES:
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"Cannot read {path}")
        yield image
        return
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise SystemExit(f"Cannot open {path}")
    while True:
        ok, image = video.read()
        if not ok:
            return
        yield image


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="image or video")
    parser.add_argument("--output", type=Path, help="result file (default: <source>.npz)")
    parser.add_argument("--preview", type=Path, help="save the first result as an image")
    parser.add_argument("--fov", type=float, default=60, help="diagonal field of view in degrees")
    parser.add_argument("--no-refine", action="store_true", help="use the network output as it is")
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"file not found: {args.source}")

    estimator, rows, index, total = Estimator(not args.no_refine), [], [], 0
    for total, image in enumerate(frames(args.source), 1):
        h, w = image.shape[:2]
        result = estimator(image, camera_matrix(w, h, args.fov))
        if result is None:
            continue
        if not rows and args.preview:
            for x, y in result["points"]:
                cv2.circle(image, (round(float(x)), round(float(y))), max(1, w // 900), (80, 230, 80), -1)
            cv2.imencode(args.preview.suffix or ".png", image)[1].tofile(args.preview)
        rows.append(result)
        index.append(total - 1)
    if not rows:
        raise SystemExit("No face found.")
    output = args.output or args.source.with_suffix(".npz")
    np.savez_compressed(output, frame=index, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    print(f"{len(rows)} of {total} frames -> {output}")
    for key, value in rows[0].items():
        print(f"  {key:26} {value.shape}")


if __name__ == "__main__":
    main()
