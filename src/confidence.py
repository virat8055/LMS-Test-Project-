"""Confidence threshold: tickets with low model confidence go to manual triage (Week 3).

Confidence = the highest class probability. A ticket is auto-routed when
confidence >= threshold, otherwise sent to a person. The threshold is chosen on
VALIDATION for a target accuracy on the auto-routed tickets, then applied to test.

Works for any model that gives class probabilities (TF-IDF + LR here, the
embedding and fine-tuned models in notebook 05).

    python -m src.confidence
"""
from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.build_dataset import load_processed
from src.config import ROOT, set_seed

OUT = ROOT / "reports" / "week3"
FIG = ROOT / "reports" / "figures" / "week3"
MODELS = ROOT / "models"
STRESS_FILE = ROOT / "data" / "stress" / "reworded_tickets_v1.csv"
# Target accuracy on auto-routed tickets, per task (agreed starting points, see docs/week3)
TARGET_ACC = {"category": 0.95, "assigned_team": 0.90, "priority": 0.60}


def sweep(y_true, proba, classes, grid=np.round(np.arange(0.0, 1.0001, 0.01), 2)) -> pd.DataFrame:
    y_true = np.asarray(y_true, dtype=object)
    conf = proba.max(axis=1)
    pred = np.asarray(classes, dtype=object)[proba.argmax(axis=1)]
    rows = []
    for t in grid:
        auto = conf >= t
        n = int(auto.sum())
        rows.append({
            "threshold": float(t),
            "auto_share": round(float(auto.mean()), 4),
            "manual_share": round(float(1 - auto.mean()), 4),
            "auto_accuracy": round(float(accuracy_score(y_true[auto], pred[auto])), 4) if n else np.nan,
            "auto_macro_f1": round(float(f1_score(y_true[auto], pred[auto], average="macro", zero_division=0)), 4) if n else np.nan,
            "errors_caught_share": round(float(((~auto) & (pred != y_true)).sum() / max((pred != y_true).sum(), 1)), 4),
        })
    return pd.DataFrame(rows)


def choose_threshold(sweep_valid: pd.DataFrame, target_acc: float) -> float:
    """Lowest threshold whose auto-routed accuracy on validation reaches the target."""
    ok = sweep_valid[(sweep_valid["auto_accuracy"] >= target_acc) & (sweep_valid["auto_share"] > 0)]
    return float(ok["threshold"].min()) if len(ok) else float("nan")


def apply_threshold(y_true, proba, classes, t: float) -> dict:
    s = sweep(y_true, proba, classes, grid=np.array([t]))
    return s.iloc[0].to_dict()


def proba_for(bundle, texts: pd.Series) -> np.ndarray:
    uniq = pd.Series(texts.unique())
    P = bundle["model"].predict_proba(bundle["vectorizer"].transform(uniq))
    return P[pd.Index(uniq).get_indexer(texts)]


def run(save: bool = True) -> dict:
    set_seed()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_processed()
    va, te = df[df["split"] == "valid"], df[df["split"] == "test"]
    from src.preprocess import clean_series
    st = pd.read_csv(STRESS_FILE)
    st["clean_text"], _ = clean_series(st["text"])

    summary, curves = [], []
    for target, cw in [("category", "balanced"), ("priority", "none"), ("assigned_team", "balanced")]:
        b = joblib.load(MODELS / f"{target}__logistic_regression__{cw}.joblib")
        classes = b["model"].classes_
        sv = sweep(va[target].astype(str), proba_for(b, va["clean_text"]), classes).assign(split="valid")
        pt = proba_for(b, te["clean_text"])
        stt = sweep(te[target].astype(str), pt, classes).assign(split="test")
        t = choose_threshold(sv, TARGET_ACC[target])
        no_thr = apply_threshold(te[target].astype(str), pt, classes, 0.0)
        row = {"model": "TF-IDF + Logistic Regression", "class_weight": cw, "target": target,
               "target_auto_accuracy": TARGET_ACC[target], "threshold_from_valid": t,
               "accuracy_without_threshold": no_thr["auto_accuracy"]}
        if not np.isnan(t):
            r = apply_threshold(te[target].astype(str), pt, classes, t)
            row |= {f"test_{k}": v for k, v in r.items() if k != "threshold"}
        else:
            row |= {"test_auto_share": 0.0, "test_manual_share": 1.0}
        summary.append(row)
        curves.append(pd.concat([sv, stt]).assign(target=target, model="TF-IDF + Logistic Regression"))
        if target == "category":
            ps = b["model"].predict_proba(b["vectorizer"].transform(st["clean_text"]))
            stress_curve = sweep(st["category"], ps, classes).assign(split="stress", target="category",
                                                                    model="TF-IDF + Logistic Regression")
            curves.append(stress_curve)
            conf = ps.max(axis=1)
            correct = classes[ps.argmax(axis=1)] == st["category"].to_numpy()
            rs = apply_threshold(st["category"], ps, classes, t)
            summary.append({"model": "TF-IDF + Logistic Regression", "class_weight": cw,
                            "target": "category (reworded stress set)", "target_auto_accuracy": TARGET_ACC[target],
                            "threshold_from_valid": t, "accuracy_without_threshold": round(float(correct.mean()), 4),
                            **{f"test_{k}": v for k, v in rs.items() if k != "threshold"},
                            "mean_conf_correct": round(float(conf[correct].mean()), 3),
                            "mean_conf_wrong": round(float(conf[~correct].mean()), 3),
                            "mean_conf_test_split": round(float(pt.max(axis=1).mean()), 3)})

    summ = pd.DataFrame(summary)
    cur = pd.concat(curves, ignore_index=True)
    if save:
        summ.to_csv(OUT / "confidence_threshold_summary.csv", index=False)
        cur.to_csv(OUT / "confidence_threshold_curves.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
        for ax, target in zip(axes, ["category", "priority", "assigned_team"]):
            for split, ls in [("test", "-"), ("stress", ":")]:
                d = cur[(cur.target == target) & (cur.split == split)]
                if d.empty:
                    continue
                ax.plot(d.threshold, d.auto_accuracy, ls=ls, label=f"auto accuracy ({split})")
                ax.plot(d.threshold, d.manual_share, ls=ls, label=f"share to manual triage ({split})")
            t = summ.loc[summ.target == target, "threshold_from_valid"].iloc[0]
            if not np.isnan(t):
                ax.axvline(t, color="grey", lw=0.8)
            ax.set_title(f"{target}: TF-IDF + LR"); ax.set_xlabel("confidence threshold"); ax.set_ylim(0, 1.02)
            ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(FIG / "confidence_threshold_tfidf.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    return {"summary": summ, "curves": cur}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(run()["summary"].T.to_string())
