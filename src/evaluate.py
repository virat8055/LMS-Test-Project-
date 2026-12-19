"""Metrics, confusion matrices and threshold analysis (Week 2)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)

PRIORITY_ORDER = ["Low", "Medium", "High", "Urgent"]
LABEL_ORDER = {"priority": PRIORITY_ORDER}


def labels_for(target: str, y: pd.Series) -> list[str]:
    return LABEL_ORDER.get(target, sorted(pd.Series(y).astype(str).unique()))


def summary_metrics(target: str, y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    m["macro_precision"], m["macro_recall"] = p, r
    if target == "priority":
        rank = {k: i for i, k in enumerate(PRIORITY_ORDER)}
        t = np.array([rank[v] for v in y_true])
        q = np.array([rank[v] for v in y_pred])
        m["quadratic_kappa"] = cohen_kappa_score(t, q, weights="quadratic")
        m["urgent_recall"] = float(((q == 3) & (t == 3)).sum() / max((t == 3).sum(), 1))
        m["under_prioritised_pct"] = float(100 * (q < t).mean())
    if target == "assigned_team":
        sec = y_true == "Security"
        m["security_recall"] = float((y_pred[sec] == "Security").mean()) if sec.any() else np.nan
    return {k: round(float(v), 4) for k, v in m.items()}


def per_class_table(target: str, y_true, y_pred) -> pd.DataFrame:
    labels = labels_for(target, y_true)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    pred_counts = pd.Series(y_pred).value_counts()
    return pd.DataFrame({"class": labels, "precision": p.round(4), "recall": r.round(4),
                         "f1": f.round(4), "support": s,
                         "predicted": [int(pred_counts.get(c, 0)) for c in labels]})


def plot_confusions(target: str, results: dict, path=None, title: str = ""):
    """results: {model_name: (y_true, y_pred)}. Row-normalised confusion matrices side by side."""
    n = len(results)
    first = next(iter(results.values()))[0]
    labels = labels_for(target, first)
    size = max(4.2, 0.5 * len(labels) + 2)
    fig, axes = plt.subplots(1, n, figsize=(size * n, size * 0.9))
    axes = np.atleast_1d(axes)
    for ax, (name, (yt, yp)) in zip(axes, results.items()):
        cm = confusion_matrix(yt, yp, labels=labels)
        cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        short = [lab if len(lab) <= 14 else lab[:13] + "." for lab in labels]
        sns.heatmap(cmn * 100, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=short, yticklabels=short, vmin=0, vmax=100,
                    annot_kws={"size": 7 if len(labels) > 6 else 9})
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true" if ax is axes[0] else "")
        ax.tick_params(axis="x", rotation=60, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)
    fig.suptitle(title or f"{target}: confusion matrix on test (% of true class)")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def predict_with_threshold(proba: np.ndarray, classes: np.ndarray, cls: str, thr: float) -> np.ndarray:
    """Predict `cls` when its probability >= thr, otherwise the best of the other classes."""
    j = int(np.where(classes == cls)[0][0])
    other = proba.copy()
    other[:, j] = -1
    pred = classes[other.argmax(axis=1)].astype(object)
    pred[proba[:, j] >= thr] = cls
    return pred


def threshold_sweep(target: str, y_true, proba, classes, cls: str,
                    grid=np.round(np.arange(0.02, 0.99, 0.01), 2)) -> pd.DataFrame:
    rows = []
    y_true = np.asarray(y_true, dtype=object)
    for thr in grid:
        yp = predict_with_threshold(proba, classes, cls, thr)
        p, r, f, _ = precision_recall_fscore_support(y_true == cls, yp == cls, average="binary", zero_division=0)
        rows.append({"threshold": thr, f"{cls}_precision": round(p, 4), f"{cls}_recall": round(r, 4),
                     f"{cls}_f1": round(f, 4), f"{cls}_flagged_pct": round(100 * (yp == cls).mean(), 2),
                     "macro_f1": round(f1_score(y_true, yp, average="macro", zero_division=0), 4)})
    return pd.DataFrame(rows)
