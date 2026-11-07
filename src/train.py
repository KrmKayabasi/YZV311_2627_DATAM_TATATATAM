"""Model training on the shared folds, with early stopping on an INNER validation split.

Protocol (AGENTS 4.1):
- The 20% holdout (holdout_val == True) is NEVER used here. CV runs on the dev users only
  (holdout_val == False) with the existing fold_s* assignments.
- For every outer fold k the training part is split once more (stratified, 10%) into
  inner-train / inner-ES. LightGBM is fit on inner-train, early-stopped on inner-ES; the outer
  validation fold is used ONLY for scoring.
- Holdout scoring and the final full refit live in src/final.py.

    res = run_experiment("A_x", specs=[("base", None)], change="...", seeds=SEEDS)
"""
from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.build_features import Spec, load_matrix
from src.cv import SEEDS, dev_mask, log_experiment, run_cv
from src.features import build as build_family
from src.io import CFG, ROOT

MODELS = CFG["paths"]["models"]
REPORTS = ROOT / "reports" / "experiments"

from src.models import INNER_FRAC, LGB_PARAMS, lr_of, make_fit_predict, resolved  # noqa: E402


def lgb_fit_predict(seed: int, params: dict | None = None, inner_frac: float = INNER_FRAC):
    """Backward-compatible LightGBM factory (see src/models.py)."""
    return make_fit_predict("lgbm", seed, params)


# ---------------------------------------------------------------- segments
def segments() -> dict[str, pl.Expr]:
    """Segment definitions on the base family (independent of the model's features)."""
    return {
        "with_hist": pl.col("buy_n") > 0,
        "no_hist": pl.col("buy_n") == 0,
        "cart_active_w28": pl.col("add_n_w28") > 0,
        "no_hist_cart_user": (pl.col("buy_n") == 0) & (pl.col("add_n") > 0),
        "visit_only": (pl.col("buy_n") == 0) & (pl.col("add_n") == 0) & (pl.col("remove_n") == 0)
        & (pl.col("search_n") == 0),
        "inactive_28d": pl.col("any_rec") > 28,
    }


ACT_Q = None


def activity_quartiles() -> list[float]:
    """Quartile cut points of act_days (distinct active days) over the dev users, computed once."""
    global ACT_Q
    if ACT_Q is None:
        from src.cv import load_folds
        f = load_folds()
        b = f.filter(dev_mask(f)).select("uid").join(build_family("base"), on="uid", how="left")["act_days"]
        ACT_Q = [float(b.quantile(q, "lower")) for q in (0.25, 0.5, 0.75)]
    return ACT_Q


def segment_aucs(uids: pl.DataFrame, y: np.ndarray, s: np.ndarray) -> dict:
    b = uids.join(build_family("base"), on="uid", how="left")
    q1, q2, q3 = activity_quartiles()
    segs = dict(segments())
    a = pl.col("act_days")
    segs[f"act_days_Q1(<={q1:g})"] = a <= q1
    segs[f"act_days_Q2({q1:g},{q2:g}]"] = (a > q1) & (a <= q2)
    segs[f"act_days_Q3({q2:g},{q3:g}]"] = (a > q2) & (a <= q3)
    segs[f"act_days_Q4(>{q3:g})"] = a > q3
    out = {}
    for nm, ex in segs.items():
        m = b.select(ex.alias("m"))["m"].to_numpy()
        if m.sum() and len(np.unique(y[m])) == 2:
            out[nm] = {"auc": float(roc_auc_score(y[m], s[m])), "n": int(m.sum()), "pos_rate": float(y[m].mean())}
    return out


# ---------------------------------------------------------------- experiment
def run_experiment(exp_id: str, specs: list[Spec], change: str, track: str | None = None,
                   seeds=(42,), params: dict | None = None, drop: list[str] | None = None,
                   notes: str = "", save: bool = False, log: bool = True, model: str = "lgbm",
                   cat_cols: list[str] | None = None) -> dict:
    t_start = time.time()
    track = track or exp_id.split("_")[0]
    tr, te, cols = load_matrix(specs, track, drop=drop)
    tr = tr.filter(dev_mask(tr))           # holdout users never enter CV
    X = tr.select(cols).to_numpy().astype(np.float32)
    Xt = te.select(cols).to_numpy().astype(np.float32)
    y = tr["y"].to_numpy()
    cat_idx = [cols.index(c) for c in (cat_cols or [])]
    runs, test_pred = {}, np.zeros(len(te))
    for s in seeds:
        r = run_cv(X, y, tr[f"fold_s{s}"].to_numpy(), make_fit_predict(model, s, params, cat_idx), Xt)
        runs[s] = r
        test_pred += r["test"] / len(seeds)
    r0 = runs[seeds[0]]
    seg = segment_aucs(tr.select("uid"), y, r0["oof"])
    gain = np.mean([i["gain"] for i in r0["infos"]], axis=0)
    gain = gain / gain.sum()
    res = {"exp_id": exp_id, "oof_auc": r0["oof_auc"], "fold_std": r0["fold_std"], "fold_aucs": r0["fold_aucs"],
           "oof_auc_seeds": [runs[s]["oof_auc"] for s in seeds],
           "fold_aucs_by_seed": {str(s): runs[s]["fold_aucs"] for s in seeds},
           "fold_std_by_seed": {str(s): runs[s]["fold_std"] for s in seeds},
           "gain_by_seed": {str(s): dict(zip(cols, (lambda g: (g / g.sum()).round(6).tolist())(
               np.mean([i["gain"] for i in runs[s]["infos"]], axis=0)))) for s in seeds}, "oof_auc_seed_mean": float(np.mean([runs[s]["oof_auc"] for s in seeds])),
           "best_iters": [i["best_iter"] for i in r0["infos"]], "segments": seg, "n_features": len(cols),
           "top_gain": sorted(zip(cols, gain.round(5).tolist()), key=lambda t: -t[1])[:30],
           "specs": specs, "model": model, "cat_cols": cat_cols or [], "params": resolved(model, params), "test_mean": float(test_pred.mean()),
           "oof_mean": float(r0["oof"].mean()), "n_dev": int(len(y)), "protocol": "dev-only CV, inner 10% ES",
           "train_runtime_sec": round(time.time() - t_start, 1)}
    if log:
        log_experiment(dict(exp_id=exp_id, track=track, change=change, n_features=len(cols),
                            model=(f"{model} lr{lr_of(model, res['params'])}"
                                   + (f" nl{res['params']['num_leaves']}" if model == "lgbm" else "")
                                   + ("" if model == "rf" else " innerES10%") + (f" cat={cat_cols}" if cat_cols else "")),
                            cv=f"dev-only 5fold seeds {list(seeds)}", oof_auc=res["oof_auc"], fold_std=res["fold_std"],
                            fold_aucs=res["fold_aucs"], oof_auc_seeds=res["oof_auc_seeds"],
                            holdout_auc="", auc_with_hist=seg["with_hist"]["auc"],
                            auc_no_hist=seg["no_hist"]["auc"], train_runtime_sec=res["train_runtime_sec"],
                            notes=(notes + f" best_iters={res['best_iters']} specs={specs}").strip()))
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{exp_id}.json").write_text(json.dumps(res, indent=1, default=str))
    if save:
        MODELS.mkdir(parents=True, exist_ok=True)
        tr.select("uid").with_columns(pl.Series("oof", r0["oof"]),
                                      *[pl.Series(f"oof_s{s}", runs[s]["oof"]) for s in seeds]) \
            .write_parquet(MODELS / f"{exp_id}_oof.parquet")
        te.select("uid").with_columns(pl.Series("score", test_pred)).write_parquet(MODELS / f"{exp_id}_test.parquet")
    res["_oof"], res["_test"] = r0["oof"], test_pred
    res["_oof_by_seed"] = {s: runs[s]["oof"] for s in seeds}
    return res
