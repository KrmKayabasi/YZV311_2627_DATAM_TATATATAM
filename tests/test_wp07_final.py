"""WP-07 finalization checks: final_spec, single sealed holdout, diagnostics, and submissions."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import polars as pl

from src.final import _members, _n_rounds
from src.io import ROOT


def test_final_spec_parses_cleanly():
    spec_path = ROOT / "configs" / "final_spec.json"
    assert spec_path.exists()
    spec = json.loads(spec_path.read_text())
    members, weights = _members(spec)
    assert len(members) == 1 and weights == [1.0]
    assert members[0]["model"] == "lgbm"
    assert members[0]["cv_exp"] == "A_d_p4_lgbm_pruned_3s"
    assert len(members[0]["drop"]) == 133
    assert _n_rounds(members[0]) == 869


def test_holdout_scored_exactly_once_not_forced():
    used = json.loads((ROOT / "experiments" / "holdout_used.json").read_text())
    assert len(used) == 1, f"Holdout must be scored exactly once, got {len(used)}"
    assert used[0]["forced"] is False
    assert used[0]["name"] == "A_d_p4_lgbm_pruned_3s"
    assert 0.5 < used[0]["holdout_auc"] < 1.0

    ho = json.loads((ROOT / "reports" / "final_holdout.json").read_text())
    assert ho["holdout_auc"] == used[0]["holdout_auc"]

    with open(ROOT / "experiments" / "log.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r["exp_id"] for r in rows]
    assert len(ids) == len(set(ids)), "Duplicate exp_id in log.csv"
    hit = [r for r in rows if r["exp_id"] == "A_d_p4_lgbm_pruned_3s"]
    assert len(hit) == 1 and hit[0]["holdout_auc"] != ""


def test_diagnostics_blend_and_figures_present():
    diag = json.loads((ROOT / "reports" / "diagnostics.json").read_text())
    assert len(diag["shap_mean_abs_all"]) == 40
    assert diag["final_exp"] == "A_d_p4_lgbm_pruned_3s"
    assert "lgbm" in diag["calibration_oof_s42"] and "blend" in diag["calibration_oof_s42"]
    assert len(diag["segment_progression"]) >= 7
    assert (ROOT / "reports" / "A_d_p4_blend.json").exists()
    assert (ROOT / "reports" / "final_fullfit.json").exists()
    for name in ("shap_summary.png", "shap_dependence_top6.png", "err_calibration.png"):
        assert (ROOT / "reports" / "figures" / name).exists()
    for name in ("shap_summary.png", "err_calibration.png"):  # figures used in the report
        assert (ROOT / "report" / "final" / "figures" / name).exists()


def test_local_fullfit_and_submissions_when_present():
    sample_path = ROOT / "data" / "raw" / "users" / "sample_submission.csv"
    ft_path = ROOT / "models" / "final_test.parquet"
    if ft_path.exists():
        df = pl.read_parquet(ft_path)
        assert df.height == 200_000 and df["uid"].is_unique().all()
        s = df["score"].to_numpy()
        assert np.isfinite(s).all() and (s >= 0.0).all() and (s <= 1.0).all()

    for csv_name in ("final_A_d_p4_lgbm_pruned_3s.csv", "fallback_A_d_p4_blend_dev.csv"):
        sub_path = ROOT / "submissions" / csv_name
        if not sub_path.exists() or not sample_path.exists():
            continue
        sub = pl.read_csv(sub_path)
        sample = pl.read_csv(sample_path)
        assert sub.columns == ["user_id", "purchase_next_14d"]
        assert sub.height == 200_000
        assert sub["user_id"].equals(sample["user_id"])
        vals = sub["purchase_next_14d"].to_numpy()
        assert np.isfinite(vals).all() and (vals >= 0.0).all() and (vals <= 1.0).all()
