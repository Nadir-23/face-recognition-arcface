"""Face detection: RetinaFace (optional, gives 5 landmarks) or OpenCV Haar (fallback)."""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Face:
    box: tuple                       # (x1, y1, x2, y2)
    landmarks: Optional[np.ndarray]  # (5, 2): left eye, right eye, nose, mouth left, mouth right (image order)
    score: float = 1.0


def _sorted_landmarks(lm: dict) -> np.ndarray:
    """Return landmarks in image-left -> image-right order, independent of naming conventions."""
    eyes = sorted([lm["right_eye"], lm["left_eye"]], key=lambda p: p[0])
    mouth = sorted([lm["mouth_right"], lm["mouth_left"]], key=lambda p: p[0])
    return np.array([eyes[0], eyes[1], lm["nose"], mouth[0], mouth[1]], dtype=np.float32)


def _detect_retinaface(img_bgr: np.ndarray) -> list:
    from retinaface import RetinaFace  # lazy import: optional dependency
    result = RetinaFace.detect_faces(img_bgr)
    faces = []
    if isinstance(result, dict):
        for det in result.values():
            x1, y1, x2, y2 = [int(v) for v in det["facial_area"]]
            faces.append(Face((x1, y1, x2, y2), _sorted_landmarks(det["landmarks"]), float(det["score"])))
    return faces


def _detect_opencv(img_bgr: np.ndarray) -> list:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return [Face((int(x), int(y), int(x + w), int(y + h)), None) for x, y, w, h in rects]


def detect_faces(img_bgr: np.ndarray, backend: str = "retinaface") -> list:
    if backend == "retinaface":
        return _detect_retinaface(img_bgr)
    if backend == "opencv":
        return _detect_opencv(img_bgr)
    raise ValueError(f"Unknown backend: {backend}")


def detect_main_face(img_bgr: np.ndarray, backend: str = "retinaface") -> Optional[Face]:
    """Return the largest detected face, or None."""
    faces = detect_faces(img_bgr, backend)
    if not faces:
        return None
    return max(faces, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]))
