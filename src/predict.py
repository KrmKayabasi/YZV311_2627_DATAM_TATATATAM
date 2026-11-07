"""Build a submission from saved test scores (AGENTS.md 6.4).

    python -m src.predict A_base4b            # reads models/A_base4b_test.parquet + log row
    python -m src.predict --set-lb A_base4b 0.7712

The template is data/raw/users/sample_submission.csv: same users, same row order.
"""
from __future__ import annotations

import argparse
import csv
import math

import numpy as np
import polars as pl

from src.cv import LOG_PATH, update_lb
from src.io import CFG, load, raw_users

SUB_DIR = CFG["paths"]["submissions"]
TARGET = "purchase_next_14d"


def make_submission(exp_id: str, scores: pl.DataFrame, oof_auc: float, oof_mean: float | None = None) -> pl.DataFrame:
    """scores: columns (uid | user_id, score). Returns the validated submission frame and writes it."""
    if "user_id" not in scores.columns:
        scores = scores.join(load("users").select("uid", "user_id"), on="uid", how="left")
    scores = scores.select("user_id", pl.col("score").cast(pl.Float64))
    assert scores["user_id"].is_unique().all(), "duplicate users in scores"

    tmpl = raw_users("sample_submission").select("user_id")
    sub = tmpl.join(scores, on="user_id", how="left", maintain_order="left").rename({"score": TARGET})
    validate(sub, tmpl, oof_mean)

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    path = SUB_DIR / f"{exp_id}_oof{oof_auc:.5f}.csv"
    if path.exists():
        raise FileExistsError(f"{path} exists; submissions are never overwritten")
    sub.write_csv(path, float_precision=8)
    validate(pl.read_csv(path), tmpl, oof_mean)  # re-check what is actually on disk
    print(f"wrote {path}  rows={sub.height}  mean={sub[TARGET].mean():.4f}")
    return sub


def validate(sub: pl.DataFrame, tmpl: pl.DataFrame, oof_mean: float | None) -> None:
    assert sub.columns == ["user_id", TARGET], sub.columns
    assert sub.height == 200_000 == tmpl.height, sub.height
    assert sub["user_id"].equals(tmpl["user_id"]), "row order / users differ from sample_submission"
    assert sub["user_id"].is_unique().all(), "duplicate user_id"
    v = sub[TARGET]
    assert v.null_count() == 0 and not v.is_nan().any(), "missing scores"
    assert v.min() >= 0 and v.max() <= 1, (v.min(), v.max())
    assert v.n_unique() > 1000, "degenerate scores"
    if oof_mean is not None and v.mean() >= oof_mean:
        print(f"WARNING: test mean {v.mean():.4f} >= OOF mean {oof_mean:.4f} (expected lower: lower prevalence)")


def _log_row(exp_id: str) -> dict:
    with open(LOG_PATH) as f:
        for r in csv.DictReader(f):
            if r["exp_id"] == exp_id:
                return r
    raise KeyError(exp_id)


if __name__ == "__main__":
    from src.io import ROOT
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("lb", nargs="?", type=float)
    ap.add_argument("--set-lb", action="store_true")
    a = ap.parse_args()
    if a.set_lb:
        update_lb(a.exp_id, a.lb)
    else:
        row = _log_row(a.exp_id)
        rep = json.loads((ROOT / "reports" / "experiments" / f"{a.exp_id}.json").read_text())
        scores = pl.read_parquet(CFG["paths"]["models"] / f"{a.exp_id}_test.parquet")
        make_submission(a.exp_id, scores, float(row["oof_auc"]), rep["oof_mean"])
