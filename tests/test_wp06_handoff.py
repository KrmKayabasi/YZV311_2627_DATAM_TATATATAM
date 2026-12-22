"""WP-06 hand-off checks: logistic regression and Random Forest outputs used by WP-07 (blend, diagnostics)."""
from __future__ import annotations

import csv
import json

import numpy as np
import polars as pl
import pytest

from src.io import ROOT

P4 = ROOT / "experiments" / "phase4_state.json"
KEYS = {"rf": "A_d_p4_rf_3s", "logreg_l2": "A_d_p4_logreg_l2_3s", "logreg_l1": "A_d_p4_logreg_l1_3s"}


@pytest.mark.parametrize("key,exp", KEYS.items())
def test_wp06_state_and_artifacts(key, exp):
    d = json.loads(P4.read_text())
    assert d[key]["exp"] == exp and d[key]["n_features"] == 40
    assert "lgbm" in d and d[key]["paired_vs_lgbm"]["n"] == 15
    missing = []
    for suffix, rows, col in [("_oof.parquet", 209_660, "oof"), ("_test.parquet", 200_000, "score")]:
        path = ROOT / "models" / f"{exp}{suffix}"
        if not path.exists():
            missing.append(path.name)
            continue
        df = pl.read_parquet(path)
        assert df.height == rows and df["uid"].is_unique().all()
        v = df[col].to_numpy()
        assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()
    if missing:
        pytest.skip(f"Model prediction parquets not packaged ({', '.join(missing)}); regenerate via scripts/")


def test_wp06_rf_base_only_and_log_rows():
    d = json.loads(P4.read_text())
    assert d["rf"]["base_only"]["exp"] == "A_d_p4_rf_base_3s" and d["rf"]["base_only"]["n_features"] == 51
    with open(ROOT / "experiments" / "log.csv", encoding="utf-8") as f:
        ids = [r["exp_id"] for r in csv.DictReader(f)]
    assert len(ids) == len(set(ids))
    for e in [*KEYS.values(), "A_d_p4_rf_base_3s", "A_d_tune_rf_pruned_n20", "A_d_tune_logreg_l2_c4", "A_d_tune_logreg_l1_c4"]:
        assert e in ids, e


def test_logreg_coefficients_cover_all_features():
    c = pl.read_csv(ROOT / "reports" / "logreg_coefficients.csv")
    for pen in ("l2", "l1"):
        sub = c.filter(pl.col("penalty") == pen)
        assert sub.height == 40 and sub["feature"].is_unique().all()
        assert sorted(sub["rank"].to_list()) == list(range(1, 41))
