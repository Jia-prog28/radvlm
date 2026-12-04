"""Detector metrics (no torch needed)."""
import numpy as np
from sklearn.metrics import roc_auc_score

def per_class_auroc(y_true, y_prob, labels) -> dict:
    """AUROC per label; NaN when a label has only one class in y_true."""
    out = {}
    for i, lab in enumerate(labels):
        yt = y_true[:, i]
        out[lab] = float(roc_auc_score(yt, y_prob[:, i])) if 0 < yt.sum() < len(yt) else float("nan")
    return out

def macro(scores: dict) -> float:
    vals = [v for v in scores.values() if v == v]
    return float(np.mean(vals)) if vals else float("nan")

def pos_weights(label_matrix, max_weight: float = 50.0):
    """neg/pos ratio per class, clipped, for BCEWithLogitsLoss(pos_weight=...)."""
    pos = label_matrix.sum(axis=0); neg = len(label_matrix) - pos
    return np.clip(neg / np.maximum(pos, 1), 1.0, max_weight)
