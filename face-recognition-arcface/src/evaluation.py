"""Verification metrics and threshold calibration.

Pairs CSV format: path_a,path_b,label   (label 1 = same person, 0 = different)
"""
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve

from .detection import detect_main_face
from .preprocessing import prepare_face
from .similarity import cosine_similarity


def compute_scores(pairs_csv, embedder, backend="retinaface"):
    """Return (scores, labels) for all pairs where both faces were detected."""
    df = pd.read_csv(pairs_csv)
    scores, labels, skipped = [], [], 0
    for row in df.itertuples():
        embs = []
        for p in (row.path_a, row.path_b):
            img = cv2.imread(str(p))
            face = detect_main_face(img, backend) if img is not None else None
            embs.append(embedder.embed(prepare_face(img, face)) if face else None)
        if embs[0] is None or embs[1] is None:
            skipped += 1
            continue
        scores.append(cosine_similarity(*embs))
        labels.append(int(row.label))
    print(f"Evaluated {len(scores)} pairs, skipped {skipped} (no face detected).")
    return np.array(scores), np.array(labels)


def calibrate_threshold(scores, labels):
    """Threshold at the Equal Error Rate point (use validation data only)."""
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(thr[idx])


def compute_metrics(scores, labels, threshold):
    preds = (scores >= threshold).astype(int)
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    genuine, impostor = labels == 1, labels == 0
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "FAR": float((preds[impostor] == 1).mean()) if impostor.any() else float("nan"),
        "FRR": float((preds[genuine] == 0).mean()) if genuine.any() else float("nan"),
        "EER": float((fpr[eer_idx] + fnr[eer_idx]) / 2),
        "ROC_AUC": roc_auc_score(labels, scores),
    }


def save_roc_plot(scores, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Acceptance Rate")
    plt.ylabel("True Acceptance Rate")
    plt.title("ROC curve")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import argparse
    import json
    from .embedding import FaceEmbedder

    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--weights", default="models/pretrained_model/backbone.pth")
    ap.add_argument("--arch", default="r50")
    ap.add_argument("--backend", default="retinaface")
    ap.add_argument("--threshold", type=float, default=None, help="If omitted, calibrated at EER on these pairs.")
    a = ap.parse_args()

    s, l = compute_scores(a.pairs, FaceEmbedder(a.weights, a.arch), a.backend)
    t = a.threshold if a.threshold is not None else calibrate_threshold(s, l)
    m = compute_metrics(s, l, t)
    print(json.dumps(m, indent=2))
    with open("results/metrics/metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    save_roc_plot(s, l, "results/visualizations/roc.png")
