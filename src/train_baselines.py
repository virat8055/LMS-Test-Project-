"""TF-IDF baselines for category, priority and department (Week 2).

    python -m src.train_baselines

Models: most-frequent dummy, text lookup (majority label of each cleaned text in train),
Logistic Regression, Multinomial Naive Bayes and Linear SVM, each trained without
and with balanced class weights. TF-IDF is fitted on training texts only.

Training rows that share the same cleaned text and label are collapsed into one
row whose sample weight is the row count. The loss is the same as training on
every row, and training takes seconds instead of minutes.

Outputs go to reports/week2/ and reports/figures/week2/. Models go to models/.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.build_dataset import TARGETS, load_processed
from src.config import ROOT, SEED, set_seed
from src.evaluate import (per_class_table, plot_confusions, predict_with_threshold, summary_metrics,
                          threshold_sweep)

OUT = ROOT / "reports" / "week2"
FIG = ROOT / "reports" / "figures" / "week2"
MODELS = ROOT / "models"
TARGET_NAMES = {"category": "Category", "priority": "Priority", "assigned_team": "Department"}
THRESHOLD_CLASS = {"priority": "Urgent", "assigned_team": "Security"}
META_CAT = ["product", "channel", "region", "subscription_type", "customer_segment", "hour", "weekday"]
META_NUM = ["customer_tenure_months", "previous_tickets"]


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)


def balanced_weights(y: pd.Series, w: np.ndarray) -> dict:
    """Class weights n / (k * n_c), computed from row counts (weights), not unique rows."""
    tot = pd.Series(w, index=y.values).groupby(level=0).sum()
    return (tot.sum() / (len(tot) * tot)).to_dict()


def model_zoo():
    return {
        "Logistic Regression": lambda: LogisticRegression(C=1.0, max_iter=3000, random_state=SEED),
        "Naive Bayes": lambda: MultinomialNB(alpha=0.1),
        "Linear SVM": lambda: LinearSVC(C=1.0, max_iter=50000, random_state=SEED),
    }


def aggregate(train: pd.DataFrame, target: str) -> pd.DataFrame:
    return (train.groupby(["clean_text", target], observed=True).size()
            .reset_index(name="n").query("n > 0").reset_index(drop=True))


def predict_unique(model, vec, texts: pd.Series):
    """Predict once per unique text and map back (texts repeat a lot)."""
    uniq = pd.Series(texts.unique())
    X = vec.transform(uniq)
    pred = dict(zip(uniq, model.predict(X)))
    proba = None
    if hasattr(model, "predict_proba"):
        P = model.predict_proba(X)
        idx = pd.Index(uniq).get_indexer(texts)
        proba = P[idx]
    return texts.map(pred).to_numpy(dtype=object), proba


def run_text_baselines(df: pd.DataFrame, save: bool = True) -> dict:
    set_seed()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    train = df[df["split"] == "train"]
    evals = {"valid": df[df["split"] == "valid"], "test": df[df["split"] == "test"],
             "test_period_incl_seen_text": df[df["period"] == "test"]}

    vec = make_vectorizer().fit(train["clean_text"].unique())
    summary_rows, per_class, confusions, thresholds, store = [], [], {}, [], {}

    for target in TARGETS:
        agg = aggregate(train, target)
        X = vec.transform(agg["clean_text"])
        y = agg[target].astype(str)
        cw = balanced_weights(y, agg["n"].to_numpy())
        confusions[target] = {}

        # reference baselines
        majority = train[target].astype(str).value_counts().idxmax()
        lookup = (train.groupby(["clean_text", target], observed=True).size().reset_index(name="n")
                  .sort_values("n").drop_duplicates("clean_text", keep="last")
                  .set_index("clean_text")[target].astype(str).to_dict())
        for split, e in evals.items():
            yt = e[target].astype(str).to_numpy(dtype=object)
            for name, yp in [("Most frequent class", np.full(len(e), majority, dtype=object)),
                             ("Text lookup (majority label per text)", e["clean_text"].map(lookup).fillna(majority).to_numpy(dtype=object))]:
                summary_rows.append({"target": target, "model": name, "class_weight": "-",
                                     "split": split, **summary_metrics(target, yt, yp)})
                if split == "test":
                    per_class.append(per_class_table(target, yt, yp).assign(target=target, model=name, class_weight="-"))

        for weighting in ["none", "balanced"]:
            w = agg["n"].to_numpy().astype(float)
            if weighting == "balanced":
                w = w * y.map(cw).to_numpy()
            for name, make in model_zoo().items():
                t0 = time.time()
                m = make().fit(X, y, sample_weight=w)
                fit_s = time.time() - t0
                for split, e in evals.items():
                    yt = e[target].astype(str).to_numpy(dtype=object)
                    yp, proba = predict_unique(m, vec, e["clean_text"])
                    summary_rows.append({"target": target, "model": name, "class_weight": weighting,
                                         "split": split, **summary_metrics(target, yt, yp),
                                         "fit_seconds": round(fit_s, 2)})
                    if split == "test":
                        per_class.append(per_class_table(target, yt, yp).assign(
                            target=target, model=name, class_weight=weighting))
                        if weighting == "balanced":
                            confusions[target][name] = (yt, yp)
                    store[(target, name, weighting, split)] = (yt, yp, proba, getattr(m, "classes_", None))
                if save:
                    joblib.dump({"vectorizer": vec, "model": m}, MODELS / f"{target}__{name.replace(' ', '_').lower()}__{weighting}.joblib")

        if save:
            plot_confusions(target, confusions[target], FIG / f"cm_{target}.png",
                            title=f"{TARGET_NAMES[target]}: confusion matrices on test, balanced class weights (% of true class)")
            plt.close("all")

        # Threshold analysis on the minority class, for the unweighted and the balanced
        # Logistic Regression. Operating points are chosen on VALID only, then applied to test.
        if target in THRESHOLD_CLASS:
            cls = THRESHOLD_CLASS[target]
            for weighting in ["none", "balanced"]:
                yv, _, pv, classes = store[(target, "Logistic Regression", weighting, "valid")]
                yt, _, pt, _ = store[(target, "Logistic Regression", weighting, "test")]
                sweep_v = threshold_sweep(target, yv, pv, classes, cls).assign(split="valid")
                sweep_t = threshold_sweep(target, yt, pt, classes, cls).assign(split="test")
                rec_ok = sweep_v[sweep_v[f"{cls}_recall"] >= 0.90]
                points = {
                    f"max {cls} F1": sweep_v.loc[sweep_v[f"{cls}_f1"].idxmax(), "threshold"],
                    "max macro-F1": sweep_v.loc[sweep_v["macro_f1"].idxmax(), "threshold"],
                }
                if len(rec_ok):
                    points[f"{cls} recall >= 0.90"] = rec_ok["threshold"].max()
                chosen = {}
                for k, v in points.items():
                    chosen[v] = (chosen[v] + " / " + k) if v in chosen else k
                thresholds.append(pd.concat([sweep_v, sweep_t]).assign(
                    target=target, cls=cls, class_weight=weighting,
                    operating_point=lambda d: d["threshold"].map(chosen).fillna("")))
                for rule, thr in points.items():
                    yp_thr = predict_with_threshold(pt, classes, cls, thr)
                    summary_rows.append({"target": target,
                                         "model": f"Logistic Regression, {cls} threshold {thr:.2f} ({rule})",
                                         "class_weight": weighting, "split": "test",
                                         **summary_metrics(target, yt, yp_thr)})

    summary = pd.DataFrame(summary_rows)
    pcl = pd.concat(per_class, ignore_index=True)
    thr = pd.concat(thresholds, ignore_index=True) if thresholds else pd.DataFrame()
    if save:
        summary.to_csv(OUT / "metrics_summary.csv", index=False)
        pcl.to_csv(OUT / "per_class_test.csv", index=False)
        thr.to_csv(OUT / "threshold_analysis.csv", index=False)
    return {"summary": summary, "per_class": pcl, "thresholds": thr, "store": store, "vectorizer": vec}


def _meta_matrix(train, frames, vec, extra_cat=(), extra_num=()):
    cats = list(META_CAT) + list(extra_cat)
    nums = list(META_NUM) + list(extra_num)
    ohe = OneHotEncoder(handle_unknown="ignore").fit(train[cats].astype(str))
    sc = StandardScaler().fit(train[nums].astype(float))
    def build(d):
        return sparse.hstack([vec.transform(d["clean_text"]), ohe.transform(d[cats].astype(str)),
                              sparse.csr_matrix(sc.transform(d[nums].astype(float)))]).tocsr()
    return build(train), [build(f) for f in frames]


def run_feature_experiments(df: pd.DataFrame, vec, n_train: int = 300_000, save: bool = True) -> pd.DataFrame:
    """Text + creation-time metadata, and the leakage demonstration. Balanced Logistic Regression."""
    set_seed()
    train = df[df["split"] == "train"].sample(n=n_train, random_state=SEED)
    test = df[df["split"] == "test"].copy()
    for d in (train, test):
        d["agent_team_prefix"] = d["assigned_to"].astype(str).str.split("-").str[0]
    experiments = [
        ("priority", "text only", (), ()),
        ("priority", "text + creation-time metadata", (), ()),
        ("priority", "LEAK: + sla_target_hours", ("sla_target_hours",), ()),
        ("priority", "UNCONFIRMED: + issue_complexity_score", (), ("issue_complexity_score",)),
        ("assigned_team", "text only", (), ()),
        ("assigned_team", "text + creation-time metadata", (), ()),
        ("assigned_team", "LEAK: + assigned_to team prefix", ("agent_team_prefix",), ()),
        ("category", "text only", (), ()),
        ("category", "text + creation-time metadata", (), ()),
    ]
    rows = []
    for target, label, ecat, enum in experiments:
        y = train[target].astype(str)
        cw = y.value_counts()
        w = y.map(len(y) / (len(cw) * cw)).to_numpy()
        if label == "text only":
            Xtr, (Xte,) = vec.transform(train["clean_text"]), [vec.transform(test["clean_text"])]
        else:
            Xtr, (Xte,) = _meta_matrix(train, [test], vec, ecat, enum)
        t0 = time.time()
        m = LogisticRegression(C=1.0, max_iter=3000, random_state=SEED).fit(Xtr, y, sample_weight=w)
        yp = m.predict(Xte).astype(object)
        rows.append({"target": target, "features": label, "train_rows": len(train),
                     **summary_metrics(target, test[target].astype(str).to_numpy(dtype=object), yp),
                     "fit_seconds": round(time.time() - t0, 1)})
        print(target, label, rows[-1]["macro_f1"])
    res = pd.DataFrame(rows)
    if save:
        res.to_csv(OUT / "feature_experiments.csv", index=False)
    return res


def run_department_recency(df: pd.DataFrame, vec, save: bool = True) -> pd.DataFrame:
    """Tier 2 Support only exists from 2023-01; compare training on all train years vs 2023 only."""
    set_seed()
    train_all = df[df["split"] == "train"]
    windows = {"2022-2023 (all train)": train_all,
               "2023 only (after Tier 2 launch)": train_all[train_all["created_at"] >= "2023-01-01"]}
    test = df[df["split"] == "test"]
    yt = test["assigned_team"].astype(str).to_numpy(dtype=object)
    rows, per_class = [], []
    for wname, tr in windows.items():
        agg = aggregate(tr, "assigned_team")
        X = vec.transform(agg["clean_text"])
        y = agg["assigned_team"].astype(str)
        for weighting in ["none", "balanced"]:
            w = agg["n"].to_numpy().astype(float)
            if weighting == "balanced":
                w = w * y.map(balanced_weights(y, agg["n"].to_numpy())).to_numpy()
            m = LogisticRegression(C=1.0, max_iter=3000, random_state=SEED).fit(X, y, sample_weight=w)
            yp, _ = predict_unique(m, vec, test["clean_text"])
            rows.append({"training_window": wname, "train_rows": len(tr), "class_weight": weighting,
                         **summary_metrics("assigned_team", yt, yp)})
            per_class.append(per_class_table("assigned_team", yt, yp).assign(training_window=wname, class_weight=weighting))
    res = pd.DataFrame(rows)
    if save:
        res.to_csv(OUT / "department_training_window.csv", index=False)
        pd.concat(per_class).to_csv(OUT / "department_training_window_per_class.csv", index=False)
    return res


STRESS_FILE = ROOT / "data" / "stress" / "reworded_tickets_v1.csv"


def run_stress_test(save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Category models on hand-reworded tickets (new wording for known issues)."""
    from src.preprocess import clean_series
    st = pd.read_csv(STRESS_FILE)
    st["clean_text"], _ = clean_series(st["text"])
    rows, preds = [], st[["text", "clean_text", "category"]].copy()
    for weighting in ["none", "balanced"]:
        for name in model_zoo():
            b = joblib.load(MODELS / f"category__{name.replace(' ', '_').lower()}__{weighting}.joblib")
            yp = b["model"].predict(b["vectorizer"].transform(st["clean_text"])).astype(object)
            col = f"{name} ({weighting})"
            preds[col] = yp
            rows.append({"model": name, "class_weight": weighting, "tickets": len(st),
                         **summary_metrics("category", st["category"].to_numpy(dtype=object), yp)})
    res = pd.DataFrame(rows)
    if save:
        res.to_csv(OUT / "stress_test_category.csv", index=False)
        preds.to_csv(OUT / "stress_test_predictions.csv", index=False)
    return res, preds


if __name__ == "__main__":
    t0 = time.time()
    df = load_processed()
    out = run_text_baselines(df)
    s = out["summary"]
    print(s[s.split == "test"][["target", "model", "class_weight", "accuracy", "macro_f1"]].to_string(index=False))
    dw = run_department_recency(df, out["vectorizer"])
    print(dw.to_string(index=False))
    st, _ = run_stress_test()
    print(st.to_string(index=False))
    fe = run_feature_experiments(df, out["vectorizer"])
    print(fe.to_string(index=False))
    print(json.dumps({"seconds": round(time.time() - t0)}))
