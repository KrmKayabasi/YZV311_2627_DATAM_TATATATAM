"""Phase 2: id overlap (user- and event-weighted) and adversarial validation with a null reference.

    python -m src.adversarial [--pi 0.058]

Adversarial runs (LightGBM, 5-fold stratified on the combined set, base features):
  real_all : all train users (0)       vs test (1)
  real_neg : train negatives only (0)  vs test (1)
Null reference ("no shift, only prevalence differs"), built entirely from train users:
  pool       = train users in fold_s42 ∈ {0,1};  side = folds {2,3,4}
  pseudo-test = all pool negatives + pool positives subsampled to prevalence pi
  null_all : side (20% pos) vs pseudo-test ;  null_neg : side negatives vs pseudo-test
If real ≈ null, the train/test difference is explained by prevalence alone.
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.cv import load_folds
from src.features import build as build_family
from src.io import ROOT, load

REP = ROOT / "reports"
ADV_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, n_jobs=10, verbose=-1, seed=0)


# ---------------------------------------------------------------- overlap
def overlap(folds: pl.DataFrame) -> dict:
    """Share of each group's events whose id was seen in a reference group of train users."""
    users = load("users").select("uid", "in_test")
    g = (users.join(folds.select("uid", "y", "fold_s42"), on="uid", how="left")
         .with_columns(pl.when(pl.col("in_test")).then(pl.lit("test"))
                       .when((pl.col("y") == 0) & pl.col("fold_s42").is_in([0, 1, 2])).then(pl.lit("ref_neg"))
                       .when(pl.col("y") == 0).then(pl.lit("trainneg_B"))
                       .when(pl.col("fold_s42").is_in([3, 4])).then(pl.lit("trainpos_B"))
                       .otherwise(pl.lit("trainpos_A")).alias("grp"))
         .select("uid", "grp"))
    cats = load("products").select("sku", "cat")
    specs = [("buy", "sku", None), ("add", "sku", None), ("remove", "sku", None), ("visit", "url", None),
             ("visit", "url", "cnt"), ("search", "q_id", None), ("buy", "cat", None), ("add", "cat", None)]
    res = {}
    for tbl, col, wcol in specs:
        df = load(tbl)
        if col == "cat":
            df = df.join(cats, on="sku", how="left")
        df = df.join(g, on="uid").with_columns((pl.col(wcol) if wcol else pl.lit(1)).cast(pl.Float64).alias("_w"))
        w = pl.col("_w")
        key = f"{tbl}_{col}" + (f"_w{wcol}" if wcol else "")
        train_ids = df.filter(pl.col("grp") != "test").select(col).unique()
        ref_ids = df.filter(pl.col("grp") == "ref_neg").select(col).unique()
        d = df.with_columns(pl.col(col).is_in(train_ids[col].implode()).alias("in_train"),
                            pl.col(col).is_in(ref_ids[col].implode()).alias("in_ref"))
        r = {
            # the headline number: share of TEST events whose id appears in any train user's events
            "test_events_seen_in_train": d.filter(pl.col("grp") == "test")
            .select((pl.col("in_train").cast(pl.Float64) * w).sum() / w.sum()).item(),
            "test_distinct_ids_seen_in_train": d.filter(pl.col("grp") == "test").group_by(col)
            .agg(pl.col("in_train").first())["in_train"].mean(),
        }
        # size-matched comparison against the same reference set (ref_neg = 60% of train negatives)
        for grp in ["trainneg_B", "trainpos_B", "test"]:
            r[f"{grp}_events_seen_in_ref"] = d.filter(pl.col("grp") == grp).select(
                (pl.col("in_ref").cast(pl.Float64) * w).sum() / w.sum()).item()
        res[key] = {k: round(float(v), 4) for k, v in r.items()}
    return res


# ---------------------------------------------------------------- adversarial
def adv_cv(X0: np.ndarray, X1: np.ndarray, cols: list[str], seed: int = 0) -> dict:
    X = np.vstack([X0, X1])
    t = np.r_[np.zeros(len(X0)), np.ones(len(X1))]
    oof = np.zeros(len(t))
    gains, aucs = [], []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, t):
        m = lgb.train(ADV_PARAMS, lgb.Dataset(X[tr], t[tr]), 2000, valid_sets=[lgb.Dataset(X[va], t[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(X[va], num_iteration=m.best_iteration)
        aucs.append(roc_auc_score(t[va], oof[va]))
        gains.append(m.feature_importance("gain"))
    g = np.mean(gains, axis=0)
    g = g / g.sum()
    return {"auc": float(roc_auc_score(t, oof)), "fold_std": float(np.std(aucs)),
            "top_gain": sorted(zip(cols, g.round(4).tolist()), key=lambda x: -x[1])[:12]}


def uni_adv(X0: np.ndarray, X1: np.ndarray, cols: list[str]) -> dict:
    """Per-feature adversarial AUC (signed: >0.5 means larger in group 1). NaN -> -1."""
    t = np.r_[np.zeros(len(X0)), np.ones(len(X1))]
    X = np.nan_to_num(np.vstack([X0, X1]), nan=-1.0)
    return {c: float(roc_auc_score(t, X[:, j])) for j, c in enumerate(cols)}


def main(pi: float):
    folds = load_folds()
    feats = build_family("base")
    cols = [c for c in feats.columns if c != "uid"]
    out = {"pi_used_for_null": pi}

    print("overlap ...")
    out["overlap"] = overlap(folds)

    tr = folds.join(feats, on="uid", how="left")
    te = load("users").filter(pl.col("in_test")).select("uid").join(feats, on="uid", how="left")
    M = lambda df: df.select(cols).to_numpy().astype(np.float32)
    X_tr, X_neg, X_te = M(tr), M(tr.filter(pl.col("y") == 0)), M(te)

    print("adversarial real ...")
    out["real_all"] = adv_cv(X_tr, X_te, cols)
    out["real_neg"] = adv_cv(X_neg, X_te, cols)

    print("adversarial null ...")
    pool = tr.filter(pl.col("fold_s42").is_in([0, 1]))
    side = tr.filter(~pl.col("fold_s42").is_in([0, 1]))
    pool_neg, pool_pos = pool.filter(pl.col("y") == 0), pool.filter(pl.col("y") == 1)
    n_pos = int(round(pi / (1 - pi) * pool_neg.height))
    nulls = {"null_all": [], "null_neg": []}
    uni_null = []
    for s in range(3):
        pseudo = pl.concat([pool_neg, pool_pos.sample(n_pos, seed=s)])
        X_ps = M(pseudo)
        nulls["null_all"].append(adv_cv(M(side), X_ps, cols, seed=s))
        nulls["null_neg"].append(adv_cv(M(side.filter(pl.col("y") == 0)), X_ps, cols, seed=s))
        uni_null.append(uni_adv(M(side.filter(pl.col("y") == 0)), X_ps, cols))
    for k, v in nulls.items():
        out[k] = {"auc_mean": float(np.mean([r["auc"] for r in v])), "auc_runs": [r["auc"] for r in v],
                  "top_gain_run0": v[0]["top_gain"]}

    # per-feature: real (train neg vs test) vs null (side neg vs pseudo-test)
    ur = uni_adv(X_neg, X_te, cols)
    un = {c: float(np.mean([u[c] for u in uni_null])) for c in cols}
    un_sd = {c: float(np.std([u[c] for u in uni_null])) for c in cols}
    tab = (pl.DataFrame({"feature": cols, "real_neg_vs_test": [ur[c] for c in cols],
                         "null_neg_vs_pseudo": [un[c] for c in cols], "null_sd": [un_sd[c] for c in cols]})
           .with_columns((pl.col("real_neg_vs_test") - pl.col("null_neg_vs_pseudo")).alias("excess"))
           .sort(pl.col("excess").abs(), descending=True))
    tab.write_csv(REP / "adversarial_univariate.csv", float_precision=4)
    out["univariate_excess_top"] = tab.head(15).to_dicts()

    (REP / "phase2_adversarial.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", type=float, default=0.058)
    main(ap.parse_args().pi)
