"""Phase 4 diagnostics (AGENTS 6.2): SHAP, error analysis, prevalence-adjusted metrics.

- SHAP: the tuned LightGBM (final params) is trained on dev users with fold_s42 != 0 (inner 10%
  early stopping) and explained on fold-0 users (out of sample) with LightGBM's exact TreeSHAP
  (pred_contrib). Summary + dependence plots for the 6 features with the largest mean |SHAP|.
- Error analysis on the final score (blend if present, else tuned LightGBM), dev OOF seed 42:
  segment AUCs; the 1000 positives with the LOWEST scores vs all positives and the 1000 negatives
  with the HIGHEST scores vs all negatives (feature medians, segment composition).
- Prevalence: pi_hat by EM (Saerens 2002) on the tuned LightGBM's test probabilities (calibrated at
  20%); AP, Precision / Recall / Lift at 5% and 10%, raw (20% prevalence) and reweighted to pi_hat.
Outputs: reports/diagnostics.json, reports/figures/shap_*.png. Holdout users are never used.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.build_features import load_matrix
from src.cv import dev_mask
from src.features import build
from src.io import CFG, ROOT
from src.models import make_fit_predict
from src.phase4 import p4, specs_ref
from src.report_metrics import em_prior, report
from src.train import segment_aucs

FIG = CFG["paths"]["figures"]
MODELS = ROOT / "models"


def shap_part(out: dict) -> None:
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    specs, _, drop = specs_ref()
    d = p4()
    params = {**d["lgbm"]["params"], "seed": 42}
    from src.models import resolved
    params = resolved("lgbm", params)
    tr, _, cols = load_matrix(specs, "A", drop=drop)
    tr = tr.filter(dev_mask(tr))
    X = tr.select(cols).to_numpy().astype(np.float32)
    y = tr["y"].to_numpy()
    f = tr["fold_s42"].to_numpy()
    a, b = f != 0, f == 0
    itr, ies = train_test_split(np.flatnonzero(a), test_size=0.1, stratify=y[a], random_state=42)
    m = lgb.train(params, lgb.Dataset(X[itr], y[itr]), 20000, valid_sets=[lgb.Dataset(X[ies], y[ies])],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
    rng = np.random.default_rng(0)
    idx = rng.choice(np.flatnonzero(b), size=min(20000, b.sum()), replace=False)
    Xs = X[idx]
    sv = m.predict(Xs, num_iteration=m.best_iteration, pred_contrib=True)[:, :-1]
    imp = np.abs(sv).mean(0)
    order = np.argsort(-imp)
    out["shap_mean_abs_top20"] = [(cols[i], round(float(imp[i]), 5)) for i in order[:20]]
    import pandas as pd
    import shap
    df = pd.DataFrame(Xs, columns=cols)
    plt.figure()
    shap.summary_plot(sv, df, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(FIG / "shap_summary.png", dpi=110)
    plt.close("all")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, i in zip(axes.ravel(), order[:6]):
        x = Xs[:, i]
        ok = np.isfinite(x)
        ax.scatter(x[ok], sv[ok, i], s=2, alpha=0.3)
        if (~ok).any():
            ax.scatter(np.full((~ok).sum(), np.nanmin(x) - 0.05 * (np.nanmax(x) - np.nanmin(x) + 1)), sv[~ok, i], s=2,
                       alpha=0.3, color="red", label="NaN")
            ax.legend(fontsize=7)
        ax.set_title(cols[i], fontsize=9)
        ax.set_xlabel("feature value")
        ax.set_ylabel("SHAP (log-odds)")
        q = np.nanpercentile(x, [0.5, 99.5]) if ok.any() else None
        if q is not None and q[1] > q[0]:
            ax.set_xlim(q[0] - 0.05 * (q[1] - q[0]) - (0.1 * (q[1] - q[0]) if (~ok).any() else 0), q[1] + 0.05 * (q[1] - q[0]))
    fig.suptitle("SHAP dependence, top-6 features (tuned LightGBM, out-of-sample fold-0 users)")
    fig.tight_layout()
    fig.savefig(FIG / "shap_dependence_top6.png", dpi=110)
    plt.close(fig)


def errors_part(out: dict) -> None:
    d = p4()
    final = "blend" if "blend" in d else "lgbm"
    o = pl.read_parquet(MODELS / f"{d[final]['exp']}_oof.parquet")
    from src.cv import load_folds
    f = load_folds()
    dev = f.filter(dev_mask(f)).select("uid", "y").join(o.select("uid", pl.col("oof_s42").alias("s")), on="uid")
    y, s = dev["y"].to_numpy(), dev["s"].to_numpy()
    out["final_model"] = final
    out["segment_auc_final"] = segment_aucs(dev.select("uid"), y, s)
    base = build("base")
    v = build("visit").select("uid", "visit_url_buyday_max", "visit_url_addday_max", "visit_rec2", "visit_days_w28")
    pr = build("prod").select("uid", "p_cat_entropy", "p_top_cat_share")
    feats = dev.join(base, on="uid", how="left").join(v, on="uid", how="left").join(pr, on="uid", how="left")
    cols = ["any_rec", "act_days", "buy_days", "buy_rec", "visit_rec", "visit_rec2", "visit_days_w28", "add_rec",
            "search_rec", "visit_url_buyday_max", "visit_url_addday_max", "p_cat_entropy", "has_purchase_history"]
    pos = feats.filter(pl.col("y") == 1).sort("s")
    neg = feats.filter(pl.col("y") == 0).sort("s", descending=True)
    groups = {"FN_1000 (lowest-score positives)": pos.head(1000), "all positives": pos,
              "FP_1000 (highest-score negatives)": neg.head(1000), "all negatives": neg}
    tab = {}
    for g, df in groups.items():
        r = {c: (round(float(df[c].median()), 3) if df[c].null_count() < df.height else None) for c in cols}
        r.update({f"share_null_{c}": round(float(df[c].is_null().mean()), 3) for c in ["buy_rec", "add_rec", "search_rec", "visit_rec"]})
        r["share_act_days_1"] = round(float((df["act_days"] == 1).mean()), 3)
        r["share_inactive_28d"] = round(float((df["any_rec"] > 28).mean()), 3)
        r["score_median"] = round(float(df["s"].median()), 4)
        tab[g] = r
    out["error_profiles"] = tab


def prevalence_part(out: dict) -> None:
    d = p4()
    from src.cv import load_folds
    t = pl.read_parquet(MODELS / f"{d['lgbm']['exp']}_test.parquet")["score"].to_numpy()
    pi = em_prior(t, 0.2)
    out["pi_hat_em_tuned_lgbm"] = pi
    final = "blend" if "blend" in d else "lgbm"
    o = pl.read_parquet(MODELS / f"{d[final]['exp']}_oof.parquet")
    f = load_folds()
    dev = f.filter(dev_mask(f)).select("uid", "y").join(o.select("uid", pl.col("oof_s42").alias("s")), on="uid")
    rep = report(dev["y"].to_numpy(), dev["s"].to_numpy(), pi=pi)
    out["metrics_final_oof_s42"] = rep


def main():
    out = {}
    shap_part(out)
    errors_part(out)
    prevalence_part(out)
    (ROOT / "reports" / "diagnostics.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "error_profiles"}, indent=1, default=str)[:4000])
    print(json.dumps(out["error_profiles"], indent=1))
