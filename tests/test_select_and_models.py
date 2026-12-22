"""Unit and integration tests for WP-02 (src/select.py, logreg factory, phase4 fixes)."""
from __future__ import annotations

import json
import warnings

import numpy as np
import polars as pl
import pytest

from src import models, phase4, select
from src.build_features import load_matrix
from src.cv import dev_mask
from src.io import ROOT


def test_logreg_l2_and_l1_fold_internal_no_warnings():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(240, 6))
    # Inject large positive counts, negatives, NaNs, ±inf, and an all-NaN column.
    X[:, 0] = np.exp(rng.uniform(0, 7, size=240))
    X[:, 1] = -np.abs(rng.normal(scale=10.0, size=240))
    X[:20, 0] = np.nan
    X[20:25, 1] = np.inf
    X[25:30, 1] = -np.inf
    X[:, 5] = np.nan
    y = (rng.normal(size=240) + 0.002 * np.nan_to_num(X[:, 0], nan=0.0) + 0.4 * X[:, 2] > 0).astype(int)

    Xtr, ytr, Xva, yva = X[:180], y[:180], X[180:], y[180:]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # L2 default
        fp_l2 = models.make_fit_predict("logreg", seed=42, params={"C": 0.5})
        pva, poth, info = fp_l2(Xtr, ytr, Xva, yva, [Xva])
        assert pva.shape == (60,) and poth[0].shape == (60,)
        assert np.isfinite(pva).all() and ((pva >= 0) & (pva <= 1)).all()
        assert len(info["coef"]) == 6 and info["gain"].shape == (6,)
        assert info["best_iter"] >= 1

        # Legacy penalty="l1" auto-mapped to l1_ratio=1.0 and liblinear solver
        fp_l1 = models.make_fit_predict("logreg", seed=7, params={"C": 0.5, "penalty": "l1"})
        pva1, poth1, info1 = fp_l1(Xtr, ytr, Xva, yva, [Xva])
        assert pva1.shape == (60,) and np.isfinite(pva1).all()
        assert len(info1["coef"]) == 6

        # Explicit elasticnet with default solver="lbfgs" auto-switches to saga
        fp_en = models.make_fit_predict("logreg", seed=7, params={"C": 0.5, "l1_ratio": 0.5})
        pva2, _, _ = fp_en(Xtr, ytr, Xva, yva, [])
        assert pva2.shape == (60,) and np.isfinite(pva2).all()

    bad = [w for w in caught if issubclass(w.category, (FutureWarning, DeprecationWarning))]
    assert not bad, f"Unexpected deprecation warnings: {[str(w.message) for w in bad]}"


def test_phase4_final_params_rf_and_blend_missing_test_guard(tmp_path, monkeypatch):
    assert phase4.final_params("rf", {"n_estimators": 100})["n_estimators"] == 500
    assert phase4.final_params("rf", {"n_estimators": 800})["n_estimators"] == 800

    # Verify blend() raises FileNotFoundError if _test.parquet is missing even when _oof exists.
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    pl.DataFrame({"uid": [0], "oof": [0.5], "oof_s42": [0.5]}).write_parquet(models_dir / "fake_oof.parquet")
    monkeypatch.setattr(phase4, "MODELS", models_dir)
    monkeypatch.setattr(phase4, "p4", lambda: {"lgbm": {"exp": "fake", "seed_mean": 0.7}})
    with pytest.raises(FileNotFoundError, match="fake_test.parquet"):
        phase4.blend(["lgbm"])

    # Verify tuned() honors optional study name.
    tune_dir = tmp_path / "tuning"
    tune_dir.mkdir()
    (tune_dir / "custom_study.json").write_text(json.dumps({"top": [{"params": {"C": 0.1}}]}))
    monkeypatch.setattr(phase4, "TUNE", tune_dir)
    assert phase4.tuned("logreg", study="custom_study") == {"C": 0.1}


def test_stage1_domain_and_duplicates():
    df = pl.DataFrame({
        "buy_n": [0, 2, 4],
        "buy_n_dd": [0, 1, 2],
        "buy_n_w7": [0, 1, 2],
        "buy_n_dd_w7": [0, 1, 1],
        "buy_n_w28": [0, 2, 2],
        "buy_n_dd_w28": [0, 1, 1],
        "visit_cnt_w7": [1.0, np.nan, 3.0],
        "visit_n_w7": [1.0, np.nan, 3.0],
        "visit_cnt_w28": [2.0, 5.0, 3.0],
        "visit_n_w28": [2.0, 5.0, 3.0],
        "s_n_w7": [0, 1, 2],
        "search_n_w7": [0, 1, 2],
        "s_n_w28": [1, 2, 3],
        "search_n_w28": [1, 2, 3],
        "has_purchase_history": [0, 1, 1],
        "keep_me": [10, 20, 30],
    })
    surv, drops = select.stage1_domain_and_duplicates(df, list(df.columns), strict=True)
    assert len(drops) == 8
    assert len(surv) == 8
    assert "keep_me" in surv and "buy_n_dd" in surv and "buy_n" not in surv

    # Must fail loudly if a supposed exact duplicate differs.
    bad = df.with_columns(pl.Series("visit_cnt_w28", [9.0, 5.0, 3.0]))
    with pytest.raises(AssertionError, match="visit_cnt_w28"):
        select.stage1_domain_and_duplicates(bad, list(bad.columns), strict=True)


def test_stage2_collinearity_clusters():
    rng = np.random.default_rng(0)
    n = 500
    a = rng.normal(size=n)
    b = 2.0 * a + 0.01 * rng.normal(size=n)  # Spearman ~ 1.0, same missingness (0 NaNs)
    c = rng.normal(size=n)
    d = np.where(np.arange(n) < 50, np.nan, a)  # identical when finite, but 10% missingness mismatch
    const = np.full(n, 7.0)
    X = np.column_stack([a, b, c, d, const])
    cols = ["a", "b", "c", "d", "const"]
    scores = {"a": 0.4, "b": 0.9, "c": 0.5, "d": 0.2, "const": 0.1}

    surv, drops, clusters = select.stage2_collinearity_clusters(
        X, cols, scores, rho_thresh=0.95, null_agree_thresh=0.98
    )
    assert "const" not in surv
    assert "b" in surv and "a" not in surv  # higher OOF score kept
    assert "d" in surv  # NOT merged due to missingness mismatch (0.90 < 0.98)
    assert "c" in surv
    assert len(clusters) == 1 and clusters[0]["kept"] == "b" and clusters[0]["dropped"] == ["a"]
    drop_reasons = {r["col"]: r["reason"] for r in drops}
    assert drop_reasons["const"] == "constant_or_all_nan"


def test_frozen_feature_matrix_matches_phase3_state():
    p3 = json.loads((ROOT / "experiments" / "phase3_state.json").read_text())
    drop = p3.get("drop", [])
    assert drop, "phase3_state.json['drop'] should be non-empty after WP-02 freeze"

    specs = [tuple(s) for s in p3["specs"]]
    tr, te, cols = load_matrix(specs, track="A", drop=drop)
    assert len(cols) == 173 - len(drop)
    assert 1 <= len(cols) <= 60
    assert tr.filter(dev_mask(tr)).height == 209_660
    assert te.height == 200_000

    for suffix, expected_rows, req_col in [
        ("_oof.parquet", 209_660, "oof"),
        ("_test.parquet", 200_000, "score"),
    ]:
        path = ROOT / "models" / f"A_d_p4_lgbm_pruned_3s{suffix}"
        if not path.exists():
            continue
        df = pl.read_parquet(path)
        assert df.height == expected_rows
        assert df[req_col].null_count() == 0
        assert not df[req_col].is_nan().any()


def test_phase4_final_model_study_keeps_model_key(tmp_path, monkeypatch):
    """--study xgb_pruned must still write A_d_p4_xgb_3s and phase4_state['xgb']."""
    import sys
    import types

    calls = {}
    fake_train = types.ModuleType("src.train")

    def fake_run_experiment(exp_id, specs, change, **kwargs):
        calls["exp_id"] = exp_id
        calls["model"] = kwargs.get("model")
        return {"oof_auc_seed_mean": 0.78, "train_runtime_sec": 1.0, "n_features": 40}

    fake_train.run_experiment = fake_run_experiment
    monkeypatch.setitem(sys.modules, "src.train", fake_train)
    saved = {}
    monkeypatch.setattr(phase4, "specs_ref", lambda: ([("base", None)], "A_d_p4_lgbm_pruned_3s", ["x"]))
    monkeypatch.setattr(phase4, "tuned", lambda m, rank=0, study=None: {"eta": 0.05})
    monkeypatch.setattr(phase4, "p4", lambda: {"lgbm": {"exp": "A_d_p4_lgbm_pruned_3s"}})
    monkeypatch.setattr(phase4, "rep", lambda exp_id: {"exp_id": exp_id})
    monkeypatch.setattr(phase4, "paired_stats", lambda a, b: {"mean_delta": 0.0, "t": 0.0, "pos": 0, "n": 15, "passed": False})
    monkeypatch.setattr(phase4, "record", lambda *a, **k: None)
    monkeypatch.setattr(phase4, "save_p4", lambda d: saved.update(d))

    phase4.final_model("xgb", study="xgb_pruned")
    assert calls["exp_id"] == "A_d_p4_xgb_3s"
    assert "xgb" in saved and "xgb_pruned" not in saved
    assert saved["xgb"]["study"] == "xgb_pruned" and saved["xgb"]["n_features"] == 40
    assert "lgbm" in saved


def test_wp04_handoff_artifacts_and_phase4_state():
    p4 = json.loads((ROOT / "experiments" / "phase4_state.json").read_text())
    missing = []
    for key in ("lgbm", "xgb", "cat"):
        assert key in p4, f"Missing {key} in phase4_state.json"
        exp = p4[key]["exp"]
        assert p4[key]["n_features"] == 40
        for suffix, expected_rows, req_col in [
            ("_oof.parquet", 209_660, "oof"),
            ("_test.parquet", 200_000, "score"),
        ]:
            path = ROOT / "models" / f"{exp}{suffix}"
            if not path.exists():
                missing.append(path.name)
                continue
            df = pl.read_parquet(path)
            assert df.height == expected_rows
            vals = df[req_col].to_numpy()
            assert np.isfinite(vals).all()
            assert (vals >= 0.0).all() and (vals <= 1.0).all()
    if missing:
        pytest.skip(f"Model prediction parquets not packaged ({len(missing)} missing); regenerate via src.select / src.phase4")
