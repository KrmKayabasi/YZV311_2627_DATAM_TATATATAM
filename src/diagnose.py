"""Phase 4 / WP-07 single-pass diagnostics: SHAP, cross-model agreement, calibration,
error analysis, 7-segment progression, and prevalence-adjusted metrics.

- SHAP: tuned LightGBM (frozen 40-feature params) is trained on dev users with fold_s42 != 0
  (inner 10% early stopping) and explained on fold-0 dev users (out-of-sample) with LightGBM's
  exact TreeSHAP (pred_contrib=True). Exports all 40 feature importances and 300-dpi summary /
  dependence plots (uses `shap` if installed, else a native matplotlib beeswarm fallback).
- Cross-model rank agreement: compares all 40 frozen features across LGBM SHAP, LGBM/XGB/Cat
  3-seed split gain, and L2/L1 logistic regression standardized |coef_mean|.
- Calibration: Brier score, log-loss, 10-bin ECE, and 300-dpi reliability curves on dev OOF s42
  across all calibrated models (plus rank-average blend diagnostic if present).
- Error analysis on the final chosen spec (`configs/final_spec.json` if present, else blend/lgbm),
  dev OOF seed 42: segment AUCs, 7-segment progression ladder, and FN_1000 / FP_1000 profiles.
- Prevalence: pi_hat by EM (Saerens 2002) on tuned LightGBM's test probabilities (calibrated at
  20%); AP, Precision / Recall / Lift at 5% and 10%, raw (20%) and reweighted to pi_hat.

Outputs: reports/diagnostics.json, reports/figures/{shap_summary,shap_dependence_top6,err_calibration}.png.
Holdout users are NEVER used.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import brier_score_loss, log_loss

from src.build_features import load_matrix
from src.cv import SEEDS, dev_mask, load_folds
from src.features import build
from src.io import CFG, ROOT
from src.models import resolved
from src.phase4 import p4, specs_ref
from src.report_metrics import em_prior, report
from src.train import REPORTS, segment_aucs

FIG = CFG["paths"]["figures"]
MODELS = ROOT / "models"
FINAL_SPEC = ROOT / "configs" / "final_spec.json"
SEG_ORDER = (
    "with_hist",
    "no_hist",
    "no_hist_cart_user",
    "visit_only",
    "inactive_28d",
    "act_days_Q1(<=1)",
    "act_days_Q4(>6)",
)


def _final_key(d: dict) -> str:
    if FINAL_SPEC.exists():
        spec = json.loads(FINAL_SPEC.read_text())
        if "members" in spec and "blend" in d:
            return "blend"
        m = spec.get("model")
        if m in d:
            return m
    return "blend" if "blend" in d else "lgbm"


def _plot_beeswarm_fallback(sv: np.ndarray, Xs: np.ndarray, cols: list[str], order: np.ndarray, out_path) -> None:
    """Clean 300-dpi matplotlib TreeSHAP beeswarm (used when `shap` package is not installed)."""
    k = min(20, len(order))
    top_idx = order[:k]
    imp = np.abs(sv).mean(0)
    rng = np.random.default_rng(1)
    n_plot = min(4000, sv.shape[0])
    rows = rng.choice(sv.shape[0], size=n_plot, replace=False) if sv.shape[0] > n_plot else np.arange(sv.shape[0])

    cmap = plt.get_cmap("coolwarm")
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    for pos, fi in enumerate(top_idx[::-1]):
        vals = sv[rows, fi]
        x = Xs[rows, fi]
        fin = np.isfinite(x)
        # Density-aware vertical jitter via fine histogram bins along SHAP axis.
        bins = np.linspace(np.percentile(vals, 0.5), np.percentile(vals, 99.5) + 1e-9, 55)
        b_id = np.clip(np.digitize(vals, bins) - 1, 0, len(bins) - 2)
        jitter = np.zeros(len(vals), dtype=np.float64)
        for bi in np.unique(b_id):
            mask = b_id == bi
            cnt = int(mask.sum())
            if cnt > 1:
                spread = min(0.36, 0.015 * np.sqrt(cnt))
                jitter[mask] = rng.uniform(-spread, spread, size=cnt)
        # Draw NaNs first in neutral gray, then finite points colored by [p2, p98] scaled value.
        if (~fin).any():
            ax.scatter(vals[~fin], pos + jitter[~fin], s=4.5, color="#7f8c8d", alpha=0.45, linewidths=0, zorder=2)
        if fin.any():
            xf = x[fin]
            lo, hi = np.percentile(xf, [2, 98])
            if hi > lo:
                norm = np.clip((xf - lo) / (hi - lo), 0.0, 1.0)
            else:
                norm = np.full_like(xf, 0.5)
            ax.scatter(vals[fin], pos + jitter[fin], s=4.5, c=norm, cmap=cmap, vmin=0.0, vmax=1.0,
                       alpha=0.55, linewidths=0, zorder=3)

    ax.axvline(0.0, color="#333333", lw=0.8, alpha=0.7, zorder=1)
    ax.set_yticks(np.arange(k))
    ax.set_yticklabels([cols[fi] for fi in top_idx[::-1]], fontsize=8.5)
    ax.set_xlabel("SHAP value (impact on log-odds)", fontsize=10)
    ax.set_title("TreeSHAP Summary (Top 20 Features, Out-of-Sample Fold-0 Dev Users)", fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.3)

    # Right-side mean(|SHAP|) annotations cleanly outside plot data.
    xlim = ax.get_xlim()
    x_right = xlim[1] + 0.03 * (xlim[1] - xlim[0])
    for pos, fi in enumerate(top_idx[::-1]):
        ax.text(x_right, pos, f"{imp[fi]:.3f}", va="center", ha="left", fontsize=7.5, color="#444444")
    ax.text(x_right, k - 0.15, "mean|SHAP|", va="bottom", ha="left", fontsize=7.2, fontweight="bold", color="#222222")
    ax.set_xlim(xlim[0], xlim[1] + 0.14 * (xlim[1] - xlim[0]))

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value (gray = NaN)", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def cross_model_part(out: dict, cols: list[str], shap_imp: np.ndarray) -> None:
    """Pairwise Spearman rank agreement and top-10 overlap across all 40 frozen features."""
    d = p4()

    def _gain_mean(exp_id: str) -> dict[str, float]:
        r = json.loads((REPORTS / f"{exp_id}.json").read_text())
        gb = r["gain_by_seed"]
        return {c: float(np.mean([gb[str(s)][c] for s in SEEDS if str(s) in gb])) for c in cols}

    sources: dict[str, np.ndarray] = {
        "lgbm_shap": np.asarray(shap_imp, dtype=np.float64),
    }
    for label, key in [("lgbm_gain", "lgbm"), ("xgb_gain", "xgb"), ("cat_gain", "cat")]:
        if key in d and (REPORTS / f"{d[key]['exp']}.json").exists():
            gm = _gain_mean(d[key]["exp"])
            sources[label] = np.array([gm[c] for c in cols], dtype=np.float64)

    coef_path = ROOT / "reports" / "logreg_coefficients.csv"
    if coef_path.exists():
        cdf = pl.read_csv(coef_path)
        for pen in ("l2", "l1"):
            sub = cdf.filter(pl.col("penalty") == pen)
            cmap = {row["feature"]: abs(float(row["coef_mean"])) for row in sub.iter_rows(named=True)}
            if all(c in cmap for c in cols):
                sources[f"logreg_{pen}"] = np.array([cmap[c] for c in cols], dtype=np.float64)

    names = list(sources.keys())
    ranks = {nm: rankdata(-vals, method="average") for nm, vals in sources.items()}
    top10 = {nm: {cols[i] for i in np.argsort(-vals)[:10]} for nm, vals in sources.items()}

    spearman_mat = {}
    top10_mat = {}
    for a in names:
        spearman_mat[a] = {}
        top10_mat[a] = {}
        for b in names:
            spearman_mat[a][b] = round(float(spearmanr(sources[a], sources[b]).statistic), 4)
            top10_mat[a][b] = int(len(top10[a] & top10[b]))

    table = []
    for i, c in enumerate(cols):
        rk = {nm: round(float(ranks[nm][i]), 1) for nm in names}
        table.append({
            "feature": c,
            "mean_rank": round(float(np.mean(list(rk.values()))), 2),
            "ranks": rk,
        })
    table.sort(key=lambda r: r["mean_rank"])

    out["cross_model_agreement"] = {
        "n_features": len(cols),
        "sources": names,
        "spearman_corr": spearman_mat,
        "top10_overlap": top10_mat,
        "feature_ranks": table,
    }


def shap_part(out: dict) -> None:
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    FIG.mkdir(parents=True, exist_ok=True)
    specs, _, drop = specs_ref()
    d = p4()
    params = resolved("lgbm", {**d["lgbm"]["params"], "seed": 42})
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
    idx = rng.choice(np.flatnonzero(b), size=min(20000, int(b.sum())), replace=False)
    Xs = X[idx]
    sv = m.predict(Xs, num_iteration=m.best_iteration, pred_contrib=True)[:, :-1]
    imp = np.abs(sv).mean(0)
    order = np.argsort(-imp)
    out["shap_n_samples"] = int(Xs.shape[0])
    out["shap_best_iter_f0"] = int(m.best_iteration)
    out["shap_mean_abs_top20"] = [(cols[i], round(float(imp[i]), 5)) for i in order[:20]]
    out["shap_mean_abs_all"] = [(cols[i], round(float(imp[i]), 6)) for i in order]

    try:
        import pandas as pd
        import shap
        df = pd.DataFrame(Xs, columns=cols)
        plt.figure(figsize=(9.5, 7.2))
        shap.summary_plot(sv, df, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(FIG / "shap_summary.png", dpi=300, bbox_inches="tight")
        plt.close("all")
        out["shap_plot_backend"] = "shap"
    except ImportError:
        _plot_beeswarm_fallback(sv, Xs, cols, order, FIG / "shap_summary.png")
        out["shap_plot_backend"] = "matplotlib_beeswarm_fallback"

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    for ax, i in zip(axes.ravel(), order[:6]):
        x = Xs[:, i]
        ok = np.isfinite(x)
        ax.scatter(x[ok], sv[ok, i], s=2.2, alpha=0.28, color="#1f77b4", linewidths=0)
        if ok.any():
            q = np.nanpercentile(x[ok], [0.5, 99.5])
            qspan = float(q[1] - q[0]) if q[1] > q[0] else 1.0
            pad = 0.05 * qspan
        else:
            q, qspan, pad = (0.0, 1.0), 1.0, 0.05
        if (~ok).any():
            x_nan = float(q[0]) - 0.06 * qspan if ok.any() else 0.0
            ax.scatter(np.full(int((~ok).sum()), x_nan), sv[~ok, i], s=2.5,
                       alpha=0.35, color="#d62728", linewidths=0, label=f"NaN ({int((~ok).sum())})")
            ax.legend(fontsize=7.5, loc="best", framealpha=0.9)
        ax.axhline(0.0, color="#444444", lw=0.7, ls="--", alpha=0.5)
        ax.set_title(f"{cols[i]}  (mean|SHAP|={imp[i]:.3f})", fontsize=9.2, fontweight="bold")
        ax.set_xlabel("feature value", fontsize=8.5)
        ax.set_ylabel("SHAP (log-odds)", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.25)
        if ok.any() and q[1] > q[0]:
            left = q[0] - pad - (0.06 * qspan if (~ok).any() else 0.0)
            ax.set_xlim(left, q[1] + pad)
    fig.suptitle("SHAP Dependence — Top 6 Features (Tuned LightGBM-40, Out-of-Sample Fold-0 Dev Users)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "shap_dependence_top6.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    cross_model_part(out, cols, imp)


def _ece_and_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve = []
    n = float(len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        curve.append({"bin_lo": round(float(lo), 2), "bin_hi": round(float(hi), 2),
                      "n": cnt, "mean_pred": round(conf, 5), "true_rate": round(acc, 5)})
    return float(ece), curve


def calibration_part(out: dict) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    d = p4()
    f = load_folds()
    dev = f.filter(dev_mask(f)).select("uid", "y")
    y = dev["y"].to_numpy()
    cal_models = [
        ("lgbm", "LGBM-40", "#1f77b4", "-"),
        ("xgb", "XGB-40", "#ff7f0e", "-"),
        ("cat", "CatBoost-40", "#2ca02c", "-"),
        ("rf", "RF-40", "#9467bd", "--"),
        ("logreg_l2", "L2 LR-40", "#8c564b", ":"),
        ("logreg_l1", "L1 LR-40", "#e377c2", ":"),
    ]
    res = {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax1.plot([0, 1], [0, 1], color="#333333", ls="--", lw=1.1, label="Perfect calibration")

    lgbm_pred = None
    for key, label, color, ls in cal_models:
        if key not in d:
            continue
        oof_path = MODELS / f"{d[key]['exp']}_oof.parquet"
        if not oof_path.exists():
            continue
        p = dev.select("uid").join(pl.read_parquet(oof_path).select("uid", "oof_s42"), on="uid", how="left")["oof_s42"].to_numpy()
        p_clip = np.clip(p, 1e-6, 1 - 1e-6)
        brier = float(brier_score_loss(y, p))
        ll = float(log_loss(y, p_clip))
        ece, curve = _ece_and_curve(y, p, n_bins=10)
        res[key] = {
            "exp": d[key]["exp"],
            "brier": round(brier, 5),
            "log_loss": round(ll, 5),
            "ece_10bin": round(ece, 5),
            "mean_pred": round(float(p.mean()), 5),
            "true_rate": round(float(y.mean()), 5),
            "reliability_10bin": curve,
        }
        if key == "lgbm":
            lgbm_pred = p
        if key != "logreg_l1":  # L1 overlaps L2 visually; keep legend uncluttered while logging both.
            xs = [c["mean_pred"] for c in curve]
            ys = [c["true_rate"] for c in curve]
            ax1.plot(xs, ys, marker="o", ms=4, lw=1.6, ls=ls, color=color,
                     label=f"{label} (Brier={brier:.4f}, ECE={ece:.4f})")

    if "blend" in d and (MODELS / f"{d['blend']['exp']}_oof.parquet").exists():
        pb = dev.select("uid").join(
            pl.read_parquet(MODELS / f"{d['blend']['exp']}_oof.parquet").select("uid", "oof_s42"),
            on="uid", how="left"
        )["oof_s42"].to_numpy()
        pb_clip = np.clip(pb, 1e-6, 1 - 1e-6)
        ece_b, curve_b = _ece_and_curve(y, pb, n_bins=10)
        res["blend"] = {
            "exp": d["blend"]["exp"],
            "brier": round(float(brier_score_loss(y, pb)), 5),
            "log_loss": round(float(log_loss(y, pb_clip)), 5),
            "ece_10bin": round(ece_b, 5),
            "mean_pred": round(float(pb.mean()), 5),
            "true_rate": round(float(y.mean()), 5),
            "note": "Rank-averaged scores are uniform on (0,1] and lose probability calibration.",
            "reliability_10bin": curve_b,
        }

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Mean predicted probability (bin)", fontsize=10)
    ax1.set_ylabel("Observed positive rate (dev OOF s42)", fontsize=10)
    ax1.set_title("A. Reliability Curves (10 Equal-Width Bins)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    if lgbm_pred is not None:
        bins = np.linspace(0.0, 1.0, 41)
        ax2.hist(lgbm_pred[y == 0], bins=bins, density=True, alpha=0.55, color="#4c78a8", label="Negative (y=0, 80%)")
        ax2.hist(lgbm_pred[y == 1], bins=bins, density=True, alpha=0.55, color="#e45756", label="Positive (y=1, 20%)")
        ax2.axvline(0.20, color="#333333", ls="--", lw=1.0, label="Base rate (0.20)")
        ax2.set_xlabel("Predicted probability (LGBM-40)", fontsize=10)
        ax2.set_ylabel("Density", fontsize=10)
        ax2.set_title("B. Predicted Probability Distribution (LGBM-40)", fontsize=11, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG / "err_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    out["calibration_oof_s42"] = res


def errors_part(out: dict) -> None:
    d = p4()
    final = _final_key(d)
    o = pl.read_parquet(MODELS / f"{d[final]['exp']}_oof.parquet")
    f = load_folds()
    dev = f.filter(dev_mask(f)).select("uid", "y").join(o.select("uid", pl.col("oof_s42").alias("s")), on="uid")
    y, s = dev["y"].to_numpy(), dev["s"].to_numpy()
    out["final_model"] = final
    out["final_exp"] = d[final]["exp"]
    out["segment_auc_final"] = segment_aucs(dev.select("uid"), y, s)

    # 7-segment progression ladder across completed models (dev OOF s42).
    ladder = [
        ("B4 (base-51)", "A_d_base4"),
        ("L2 LR-40", d.get("logreg_l2", {}).get("exp")),
        ("RF-base-51", d.get("rf", {}).get("base_only", {}).get("exp")),
        ("RF-40", d.get("rf", {}).get("exp")),
        ("CatBoost-40", d.get("cat", {}).get("exp")),
        ("XGB-40", d.get("xgb", {}).get("exp")),
        ("LGBM-40", d.get("lgbm", {}).get("exp")),
    ]
    prog = {}
    for label, exp_id in ladder:
        if not exp_id:
            continue
        rpath = REPORTS / f"{exp_id}.json"
        if not rpath.exists():
            continue
        rj = json.loads(rpath.read_text())
        segs = rj.get("segments", {})
        prog[label] = {
            "exp_id": exp_id,
            "oof_auc_s42": round(float(rj["oof_auc"]), 5),
            "segments": {k: round(float(segs[k]["auc"]), 5) for k in SEG_ORDER if k in segs},
        }
    if "blend" in d and (MODELS / f"{d['blend']['exp']}_oof.parquet").exists():
        ob = pl.read_parquet(MODELS / f"{d['blend']['exp']}_oof.parquet")
        db = f.filter(dev_mask(f)).select("uid", "y").join(ob.select("uid", pl.col("oof_s42").alias("s")), on="uid")
        bs = segment_aucs(db.select("uid"), db["y"].to_numpy(), db["s"].to_numpy())
        prog["Blend (rank-avg)"] = {
            "exp_id": d["blend"]["exp"],
            "oof_auc_s42": round(float(d["blend"]["result"]["blend_auc_by_seed"]["42"]), 5),
            "segments": {k: round(float(bs[k]["auc"]), 5) for k in SEG_ORDER if k in bs},
        }
    out["segment_progression"] = prog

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
    t = pl.read_parquet(MODELS / f"{d['lgbm']['exp']}_test.parquet")["score"].to_numpy()
    pi = em_prior(t, 0.2)
    out["pi_hat_em_tuned_lgbm"] = round(float(pi), 6)
    final = _final_key(d)
    f = load_folds()
    o = pl.read_parquet(MODELS / f"{d[final]['exp']}_oof.parquet")
    dev = f.filter(dev_mask(f)).select("uid", "y").join(o.select("uid", pl.col("oof_s42").alias("s")), on="uid")
    out["metrics_final_oof_s42"] = report(dev["y"].to_numpy(), dev["s"].to_numpy(), pi=pi)
    if final != "lgbm":
        ol = pl.read_parquet(MODELS / f"{d['lgbm']['exp']}_oof.parquet")
        dl = f.filter(dev_mask(f)).select("uid", "y").join(ol.select("uid", pl.col("oof_s42").alias("s")), on="uid")
        out["metrics_lgbm_oof_s42"] = report(dl["y"].to_numpy(), dl["s"].to_numpy(), pi=pi)


def main():
    out = {}
    shap_part(out)
    calibration_part(out)
    errors_part(out)
    prevalence_part(out)
    (ROOT / "reports" / "diagnostics.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("error_profiles", "cross_model_agreement", "calibration_oof_s42")}, indent=1, default=str)[:4000])
    print("CROSS_MODEL_SPEARMAN:", json.dumps(out["cross_model_agreement"]["spearman_corr"], indent=1))
    print("CALIBRATION_SUMMARY:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "reliability_10bin"} for k, v in out["calibration_oof_s42"].items()}, indent=1))
    print("ERROR_PROFILES:", json.dumps(out["error_profiles"], indent=1))
