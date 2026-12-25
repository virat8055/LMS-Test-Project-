"""Week 3: TF-IDF vs Sentence Transformer embeddings + classifier vs fine-tuned BERT-family model.

Runs on a free GPU (Colab / Kaggle) through notebooks/05_transformers_colab.ipynb.
Input is data/week3/text_label_counts.csv (made by src.export_text_counts): the
same train / valid / test split as Week 2, with no personal data.

All three model families use:
  - the same split and the same test set (2024 H2, unseen wording);
  - the class weighting chosen on validation in Week 2
    (category: none, priority: none, department: balanced);
  - the same confidence-threshold rule (src.confidence), chosen on validation;
  - the same reworded stress set (data/stress/reworded_tickets_v1.csv).

Metrics on the count file are computed on rows expanded by their ticket count,
so they equal row-level metrics.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.config import ROOT, SEED, set_seed
from src.confidence import TARGET_ACC, choose_threshold, sweep
from src.evaluate import per_class_table, summary_metrics

COUNTS = ROOT / "data" / "week3" / "text_label_counts.csv"
STRESS = ROOT / "data" / "stress" / "reworded_tickets_v1.csv"
EMB_OUT = ROOT / "data" / "week3" / "text_embeddings_minilm.csv"
OUT = ROOT / "reports" / "week3"
TARGETS = ["category", "priority", "assigned_team"]
WEIGHTING = {"category": "none", "priority": "none", "assigned_team": "balanced"}
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FT_MODEL = "distilbert-base-uncased"
# Category threshold also checked at 0.90: validation never shows unfamiliar wording (see docs/week3)
EXTRA_THRESHOLDS = {"category": 0.90}


# ----------------------------------------------------------------- data
def load_counts() -> pd.DataFrame:
    return pd.read_csv(COUNTS)


def load_stress() -> pd.DataFrame:
    from src.preprocess import clean_series
    st = pd.read_csv(STRESS)
    st["clean_text"], _ = clean_series(st["text"])
    return st


def class_weights(labels: pd.Series, n: np.ndarray) -> dict:
    tot = pd.Series(n, index=labels.values).groupby(level=0).sum()
    return (tot.sum() / (len(tot) * tot)).to_dict()


def train_rows(counts: pd.DataFrame, target: str):
    tr = counts[counts["split"] == "train"].groupby(["clean_text", target])["n"].sum().reset_index()
    w = tr["n"].to_numpy(float)
    if WEIGHTING[target] == "balanced":
        w = w * tr[target].map(class_weights(tr[target], tr["n"].to_numpy())).to_numpy()
    return tr["clean_text"], tr[target].astype(str), w


def expand(counts: pd.DataFrame, split: str, target: str):
    d = counts[counts["split"] == split]
    return (np.repeat(d["clean_text"].to_numpy(), d["n"].to_numpy()),
            np.repeat(d[target].astype(str).to_numpy(), d["n"].to_numpy()).astype(object))


# ----------------------------------------------------------------- model families
class ProbaModel:
    """Common interface: fit on unique texts with weights, predict_proba on texts."""
    name = "base"
    classes_: np.ndarray

    def predict_proba(self, texts) -> np.ndarray:
        raise NotImplementedError


class TfidfLR(ProbaModel):
    name = "TF-IDF + Logistic Regression"

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, texts, y, w):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(pd.Series(texts).unique())
        self.clf = LogisticRegression(C=self.C, max_iter=5000, random_state=SEED).fit(self.vec.transform(texts), y, sample_weight=w)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.vec.transform(texts))


class EmbeddingLR(ProbaModel):
    """Frozen sentence embeddings + Logistic Regression. `embed` maps a list of texts to a 2-D array."""
    name = "Sentence Transformer embeddings + Logistic Regression"

    def __init__(self, embed, C=1.0):
        self.embed, self.C = embed, C

    def fit(self, texts, y, w):
        self.clf = LogisticRegression(C=self.C, max_iter=5000, random_state=SEED).fit(self.embed(list(texts)), y, sample_weight=w)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, texts):
        return self.clf.predict_proba(self.embed(list(texts)))


def make_st_embedder(model_name: str = ST_MODEL, device: str | None = None):
    """Cached Sentence Transformer embedder (unique texts are embedded once)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)
    cache: dict[str, np.ndarray] = {}

    def embed(texts):
        new = [t for t in dict.fromkeys(texts) if t not in cache]
        if new:
            E = model.encode(new, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
            cache.update(zip(new, E))
        return np.vstack([cache[t] for t in texts])

    embed.model = model
    embed.cache = cache
    return embed


class FineTuned(ProbaModel):
    """Fine-tune a BERT-family model for sequence classification with a plain PyTorch loop."""
    name = "Fine-tuned DistilBERT"

    def __init__(self, model_name=FT_MODEL, n_train=30_000, epochs=2, lr=5e-5, batch_size=64, max_len=48):
        self.model_name, self.n_train, self.epochs, self.lr = model_name, n_train, epochs, lr
        self.batch_size, self.max_len = batch_size, max_len
        self.name = f"Fine-tuned {model_name.split('/')[-1]}"
        self._target, self._class_w = None, {}

    def fit(self, texts, y, w):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
        set_seed()
        torch.manual_seed(SEED)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        texts, y = np.asarray(texts, dtype=object), np.asarray(y, dtype=object)
        self.classes_ = np.array(sorted(set(y)), dtype=object)
        cidx = {c: i for i, c in enumerate(self.classes_)}
        # Sample n_train tickets in proportion to how often each (text, label) occurs.
        counts = np.asarray(w, dtype=float)
        rng = np.random.default_rng(SEED)
        cls_y = np.array([cidx[v] for v in y])
        raw = counts.copy()
        if WEIGHTING.get(self._target, "none") == "balanced":
            # w = count x class weight; undo it for sampling, the class weight goes in the loss
            raw = counts / np.array([self._class_w[self.classes_[k]] for k in cls_y])
        idx = rng.choice(len(texts), size=self.n_train, p=raw / raw.sum())
        tx, ty = texts[idx].tolist(), cls_y[idx]
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=len(self.classes_)).to(self.device)
        enc = self.tok(tx, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(ty))
        g = torch.Generator().manual_seed(SEED)
        dl = torch.utils.data.DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=g)
        loss_w = None
        if WEIGHTING.get(self._target, "none") == "balanced":
            loss_w = torch.tensor([self._class_w[c] for c in self.classes_], dtype=torch.float).to(self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=loss_w)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * len(dl)
        sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        use_amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        self.model.train()
        self.history = []
        for ep in range(self.epochs):
            tot = 0.0
            for ids, am, lab in dl:
                ids, am, lab = ids.to(self.device), am.to(self.device), lab.to(self.device)
                opt.zero_grad()
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    loss = loss_fn(self.model(input_ids=ids, attention_mask=am).logits, lab)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sch.step()
                tot += loss.item() * len(lab)
            self.history.append(tot / len(ds))
            print(f"  epoch {ep + 1}/{self.epochs} loss {self.history[-1]:.4f}")
        return self

    def predict_proba(self, texts):
        import torch
        self.model.eval()
        texts = list(texts)
        uniq = list(dict.fromkeys(texts))
        out = []
        with torch.no_grad():
            for i in range(0, len(uniq), 256):
                enc = self.tok(uniq[i:i + 256], truncation=True, max_length=self.max_len, padding=True,
                               return_tensors="pt").to(self.device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    logits = self.model(**enc).logits.float()
                out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        P = np.vstack(out)
        pos = {t: i for i, t in enumerate(uniq)}
        return P[[pos[t] for t in texts]]

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())


# ----------------------------------------------------------------- evaluation
def evaluate_family(make_model, counts: pd.DataFrame, stress: pd.DataFrame, family: str,
                    c_grid=(None,)) -> dict:
    """Fit one family for every target, pick C on validation if a grid is given, evaluate."""
    rows, per_class, conf_rows, stress_rows, curves = [], [], [], [], []
    timing, models = {}, {}
    for target in TARGETS:
        texts, y, w = train_rows(counts, target)
        best, best_f1, fit_s = None, -1.0, 0.0
        vt, vy = expand(counts, "valid", target)
        uniq_v = pd.Series(vt).unique()
        for C in c_grid:
            t0 = time.time()
            m = make_model(C) if C is not None else make_model()
            if isinstance(m, FineTuned):
                m._target = target
                m._class_w = class_weights(*_train_label_counts(counts, target))
            m.fit(texts, y, w)
            fs = time.time() - t0
            Pv = _proba_expanded(m, vt, uniq_v)
            f1 = summary_metrics(target, vy, m.classes_[Pv.argmax(1)].astype(object))["macro_f1"]
            print(f"{family} | {target} | C={C} | valid macro-F1 {f1:.4f} | fit {fs:.1f}s")
            if f1 > best_f1:
                best, best_f1, fit_s, best_C = m, f1, fs, C
        m = best
        models[target] = m
        tt, ty = expand(counts, "test", target)
        uniq_t = pd.Series(tt).unique()
        t0 = time.time()
        Pt = _proba_expanded(m, tt, uniq_t)
        infer_s = time.time() - t0
        Pv = _proba_expanded(m, vt, uniq_v)
        pred_t = m.classes_[Pt.argmax(1)].astype(object)
        rows.append({"family": family, "target": target, "class_weight": WEIGHTING[target], "C": best_C,
                     "valid_macro_f1": round(best_f1, 4), **summary_metrics(target, ty, pred_t),
                     "fit_seconds": round(fit_s, 1)})
        per_class.append(per_class_table(target, ty, pred_t).assign(family=family, target=target))
        timing[target] = {"fit_seconds": round(fit_s, 1), "unique_test_texts": len(uniq_t),
                          "predict_seconds_unique_texts": round(infer_s, 3)}
        # confidence threshold chosen on validation
        sv = sweep(vy, Pv, m.classes_)
        thr = choose_threshold(sv, TARGET_ACC[target])
        st_ = sweep(ty, Pt, m.classes_)
        curves.append(pd.concat([sv.assign(split="valid"), st_.assign(split="test")]).assign(family=family, target=target))
        for label, t in [("chosen on valid", thr)] + ([("fixed 0.90", EXTRA_THRESHOLDS[target])] if target in EXTRA_THRESHOLDS else []):
            r = st_.iloc[(st_["threshold"] - (t if not np.isnan(t) else 2)).abs().argsort()[:1]].iloc[0] if not np.isnan(t) else None
            conf_rows.append({"family": family, "target": target, "rule": label, "target_auto_accuracy": TARGET_ACC[target],
                              "threshold": t,
                              "test_auto_share": r["auto_share"] if r is not None else 0.0,
                              "test_auto_accuracy": r["auto_accuracy"] if r is not None else np.nan,
                              "test_auto_macro_f1": r["auto_macro_f1"] if r is not None else np.nan,
                              "test_errors_caught_share": r["errors_caught_share"] if r is not None else np.nan})
        if target == "category":
            Ps = m.predict_proba(stress["clean_text"].tolist())
            ps = m.classes_[Ps.argmax(1)].astype(object)
            sm = summary_metrics("category", stress["category"].to_numpy(dtype=object), ps)
            ss = sweep(stress["category"].to_numpy(dtype=object), Ps, m.classes_)
            curves.append(ss.assign(split="stress", family=family, target=target))
            for label, t in [("chosen on valid", thr), ("fixed 0.90", 0.90)]:
                r = ss.iloc[(ss["threshold"] - (t if not np.isnan(t) else 2)).abs().argsort()[:1]].iloc[0]
                conf_rows.append({"family": family, "target": "category (reworded stress set)", "rule": label,
                                  "target_auto_accuracy": TARGET_ACC[target], "threshold": t,
                                  "test_auto_share": r["auto_share"], "test_auto_accuracy": r["auto_accuracy"],
                                  "test_auto_macro_f1": r["auto_macro_f1"], "test_errors_caught_share": r["errors_caught_share"]})
            stress_rows.append({"family": family, "tickets": len(stress), "accuracy": sm["accuracy"], "macro_f1": sm["macro_f1"],
                                "mean_confidence": round(float(Ps.max(1).mean()), 3)})
            stress_pred = pd.DataFrame({"text": stress["text"], "category": stress["category"], "predicted": ps,
                                        "confidence": Ps.max(1).round(3), "family": family})
    return {"metrics": pd.DataFrame(rows), "per_class": pd.concat(per_class), "confidence": pd.DataFrame(conf_rows),
            "stress": pd.DataFrame(stress_rows), "stress_predictions": stress_pred, "curves": pd.concat(curves),
            "timing": timing, "models": models}


def _train_label_counts(counts, target):
    tr = counts[counts["split"] == "train"].groupby(target)["n"].sum()
    return pd.Series(tr.index.astype(str)), tr.to_numpy()


def _proba_expanded(m, expanded_texts, uniq):
    P = m.predict_proba(list(uniq))
    return P[pd.Index(uniq).get_indexer(expanded_texts)]


def save_results(results: list[dict], extra: dict | None = None, out: Path = OUT):
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([r["metrics"] for r in results]).to_csv(out / "model_comparison_metrics.csv", index=False)
    pd.concat([r["per_class"] for r in results]).to_csv(out / "model_comparison_per_class.csv", index=False)
    pd.concat([r["confidence"] for r in results]).to_csv(out / "model_comparison_confidence.csv", index=False)
    pd.concat([r["stress"] for r in results]).to_csv(out / "model_comparison_stress.csv", index=False)
    pd.concat([r["stress_predictions"] for r in results]).to_csv(out / "model_comparison_stress_predictions.csv", index=False)
    pd.concat([r["curves"] for r in results]).to_csv(out / "model_comparison_confidence_curves.csv", index=False)
    with open(out / "model_comparison_costs.json", "w", encoding="ascii") as fh:
        json.dump({"timing": {r["metrics"]["family"].iloc[0]: r["timing"] for r in results}, **(extra or {})}, fh, indent=2)


def comparison_table(out: Path = OUT) -> pd.DataFrame:
    """Macro-F1 per target and family, gain vs TF-IDF, stress accuracy."""
    m = pd.read_csv(out / "model_comparison_metrics.csv")
    t = m.pivot_table(index="family", columns="target", values="macro_f1", sort=False)[TARGETS]
    base = t.loc["TF-IDF + Logistic Regression"] if "TF-IDF + Logistic Regression" in t.index else None
    if base is not None:
        for c in TARGETS:
            t[f"{c} gain vs TF-IDF"] = (t[c] - base[c]).round(4)
    s = pd.read_csv(out / "model_comparison_stress.csv").set_index("family")
    t["stress accuracy (category)"] = s["accuracy"]
    return t
