"""Cosine similarity and threshold decision."""
import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        raise ValueError("Zero-norm embedding.")
    return float(np.dot(a, b) / denom)


def is_match(score: float, threshold: float) -> bool:
    """Threshold must be calibrated on validation data (see evaluation.py)."""
    return score >= threshold
