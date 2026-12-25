"""Export a small, PII-free file for GPU work on Colab/Kaggle (Week 3).

    python -m src.export_text_counts   ->  data/week3/text_label_counts.csv

One row per (split, cleaned text, category, priority, department) with the number
of tickets `n`. Because every ticket with the same cleaned text gets the same
prediction, metrics computed on these rows expanded by `n` are exactly the
row-level metrics of Week 2. The file contains no names, e-mails, ids or dates,
and the text is already PII-masked, so it can be committed and uploaded.
"""
from __future__ import annotations

from src.build_dataset import load_processed
from src.config import ROOT

OUT = ROOT / "data" / "week3" / "text_label_counts.csv"


def export():
    df = load_processed()
    d = df[df["split"].isin(["train", "valid", "test"])]
    g = (d.groupby(["split", "clean_text", "category", "priority", "assigned_team"], observed=True)
         .size().reset_index(name="n").query("n > 0"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(OUT, index=False)
    print(f"{len(g):,} rows -> {OUT}")
    print(g.groupby("split")["n"].sum().to_string())
    return g


if __name__ == "__main__":
    export()
