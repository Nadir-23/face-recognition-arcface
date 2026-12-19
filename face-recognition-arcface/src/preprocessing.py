"""Alignment and preprocessing to the 112x112x3 input expected by ArcFace models."""
import cv2
import numpy as np
import torch

# Standard ArcFace 5-point template for 112x112 crops.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def align_face(img_bgr: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """Similarity-transform the face so landmarks match the ArcFace template."""
    M, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), ARCFACE_TEMPLATE, method=cv2.LMEDS)
    return cv2.warpAffine(img_bgr, M, (size, size), borderValue=0.0)


def crop_face(img_bgr: np.ndarray, box: tuple, margin: float = 0.1, size: int = 112) -> np.ndarray:
    """Fallback when no landmarks are available: crop with margin and resize."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(w, x2 + mx), min(h, y2 + my)
    return cv2.resize(img_bgr[y1:y2, x1:x2], (size, size))


def prepare_face(img_bgr: np.ndarray, face) -> np.ndarray:
    """Return an aligned (or cropped) 112x112 BGR image for a detected Face."""
    if face.landmarks is not None:
        return align_face(img_bgr, face.landmarks)
    return crop_face(img_bgr, face.box)


def to_tensor(face_bgr: np.ndarray) -> torch.Tensor:
    """BGR uint8 (112,112,3) -> float tensor (1,3,112,112) normalized to [-1, 1]."""
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rgb = (rgb / 255.0 - 0.5) / 0.5
    return torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
