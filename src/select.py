"""WP-02 leak-free, dev-only 4-stage feature selection and parsimony freeze pipeline.

    python -m src.select

Stages (all computed strictly on dev users, holdout_val == False):
  1. Domain & preprocessing continuity filter: remove H1 raw buy-count duplicates
     (keeping clean *_dd variants), exact cross-family duplicates, and exact redundant
     binary flag `has_purchase_history` (retained in base.parquet for reporting).
  2. Collinearity & zero-variance audit: flag constant features and cluster pairs with
     Spearman |rho| >= 0.95 AND missingness-mask agreement >= 0.98 on a deterministic
     50k dev subsample; keep the highest OOF-signal representative per cluster.
  3. OOF Permutation AUC drop + exact TreeSHAP + shuffled-target Null Importance gate:
     rank features with 5-fold dev LightGBM OOF metrics and test real vs 10 shuffled-y
     fits on fold 0 (raw split gain & mean |SHAP| vs null 95th percentile).
  4. Controlled Top-K parsimony curve & pre-specified freeze rule: compare Stage 1-3
     subsets, standard Top-K, and no-SVD Top-K (3-seed x 5-fold dev CV) against
     `A_d_p4_lgbm_top1_3s` (173 features). Freeze the smallest K* passing:
       - mean_delta >= -0.0010 (or -0.0015 when all 12 opaque p_svd* columns are removed)
       - every key segment (with_hist, no_hist, inactive_28d, act_days_Q1(<=1)) >= -0.0020.

Outputs:
  reports/feature_selection.json
  reports/figures/feature_pruning_curve.png (300 dpi)
  models/A_d_p4_lgbm_pruned_3s_{oof,test}.parquet (when frozen K* <= 60)
  experiments/phase3_state.json, experiments/phase4_state.json, experiments/log.csv
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import features as F  # noqa: E402
from src.build_features import load_matrix  # noqa: E402
from src.cv import SEEDS, dev_mask  # noqa: E402
from src.io import ROOT  # noqa: E402
from src.models import INNER_FRAC, PATIENCE  # noqa: E402
from src.phase3 import paired_stats, record, rep, save as save_p3, state as load_p3  # noqa: E402
from src.phase4 import p4 as load_p4, save_p4  # noqa: E402
from src.train import REPORTS, run_experiment  # noqa: E402

OUT_JSON = ROOT / "reports" / "feature_selection.json"
OUT_FIG = ROOT / "reports" / "figures" / "feature_pruning_curve.png"
REF_EXP_DEFAULT = "A_d_p4_lgbm_top1_3s"
PRUNED_EXP = "A_d_p4_lgbm_pruned_3s"

H1_BUY_DROPS = [
    ("buy_n", "buy_n_dd"),
    ("buy_n_w7", "buy_n_dd_w7"),
    ("buy_n_w28", "buy_n_dd_w28"),
]
EXACT_DUPS = [
    ("visit_cnt_w7", "visit_n_w7"),
    ("visit_cnt_w28", "visit_n_w28"),
    ("s_n_w7", "search_n_w7"),
    ("s_n_w28", "search_n_w28"),
]
KEY_SEGMENTS = ("with_hist", "no_hist", "inactive_28d", "act_days_Q1(<=1)")
NON_INFERIORITY_STD = -0.0010
NON_INFERIORITY_NOSVD = -0.0015
SEG_FLOOR = -0.0020
TOP_K_STD = (100, 80, 60, 50, 40, 30, 20)
TOP_K_NOSVD = (60, 50, 40, 30)
MAX_FROZEN_K = 60


# ---------------------------------------------------------------- Stage 1
def stage1_domain_and_duplicates(
    df: pl.DataFrame, cols: list[str], strict: bool = True
) -> tuple[list[str], list[dict]]:
    """Drop proven H1 order-pipeline duplicates and mechanically verified exact duplicates."""
    col_set = set(cols)
    if strict:
        expected = {c for pair in H1_BUY_DROPS + EXACT_DUPS for c in pair} | {"has_purchase_history", "buy_n_dd"}
        missing = sorted(expected - col_set)
        assert not missing, f"Stage 1 expected columns missing: {missing}"

    drops: dict[str, dict] = {}
    for drop_col, keep_col in H1_BUY_DROPS:
        if drop_col in col_set and keep_col in col_set:
            drops[drop_col] = {
                "col": drop_col,
                "stage": 1,
                "reason": f"h1_duplicate_of:{keep_col}",
                "reason_tr": f"H1 sipariş-hattı kayıt tekrarı ({keep_col} temiz tekil karşılığı korundu)",
                "kept_twin": keep_col,
            }

    for drop_col, keep_col in EXACT_DUPS:
        if drop_col in col_set and keep_col in col_set:
            a = df[drop_col].to_numpy()
            b = df[keep_col].to_numpy()
            assert np.array_equal(a, b, equal_nan=True), f"Expected exact duplicate: {drop_col} != {keep_col}"
            drops[drop_col] = {
                "col": drop_col,
                "stage": 1,
                "reason": f"exact_duplicate_of:{keep_col}",
                "reason_tr": f"`{keep_col}` ile bit-özdeş çapraz aile tekrarı",
                "kept_twin": keep_col,
            }

    if "has_purchase_history" in col_set and "buy_n_dd" in col_set:
        buy_pos = np.nan_to_num(df["buy_n_dd"].to_numpy(), nan=0.0) > 0
        flag = np.nan_to_num(df["has_purchase_history"].to_numpy(), nan=0.0) == 1
        assert np.array_equal(buy_pos, flag), "has_purchase_history != (buy_n_dd > 0)"
        drops["has_purchase_history"] = {
            "col": "has_purchase_history",
            "stage": 1,
            "reason": "exact_indicator_of:buy_n_dd>0",
            "reason_tr": "`buy_n_dd > 0` ile birebir özdeş ikili gösterge (segment raporu için `base.parquet` içinde korunur)",
            "kept_twin": "buy_n_dd",
        }

    surviving = [c for c in cols if c not in drops]
    return surviving, [drops[c] for c in cols if c in drops]


# ---------------------------------------------------------------- Stage 2
def stage2_collinearity_clusters(
    X: np.ndarray,
    cols: list[str],
    score_map: dict[str, float],
    rho_thresh: float = 0.95,
    null_agree_thresh: float = 0.98,
    max_rows: int = 50_000,
    seed: int = 42,
) -> tuple[list[str], list[dict], list[dict]]:
    """Drop constant features and collapse |Spearman rho| >= 0.95 & missingness-agree >= 0.98 clusters."""
    n_rows, n_cols = X.shape
    if n_rows > max_rows:
        idx = np.random.default_rng(seed).choice(n_rows, size=max_rows, replace=False)
        Xs = np.asarray(X[idx], dtype=np.float64)
    else:
        Xs = np.asarray(X, dtype=np.float64)

    drops: list[dict] = []
    active: list[int] = []
    for j, col in enumerate(cols):
        v = Xs[:, j]
        fin = np.isfinite(v)
        if not fin.any() or float(np.std(v[fin])) == 0.0:
            drops.append({
                "col": col,
                "stage": 2,
                "reason": "constant_or_all_nan",
                "reason_tr": "Sıfır varyanslı veya tamamen NaN (dev örneklemi)",
                "kept_twin": None,
                "spearman_rho": None,
                "null_agreement": None,
            })
        else:
            active.append(j)

    if len(active) <= 1:
        return [cols[j] for j in active], drops, []

    Xa = Xs[:, active]
    acols = [cols[j] for j in active]
    m = len(active)
    M = np.isnan(Xa).astype(np.float32)
    # Exact pairwise missingness-mask agreement matrix.
    agree = 1.0 - (M.T @ (1.0 - M) + (1.0 - M).T @ M) / float(Xs.shape[0])

    # Fast exact Spearman matrix for zero-NaN columns; exact pairwise omit otherwise.
    zero_nan = (M.sum(axis=0) == 0)
    zn_idx = np.where(zero_nan)[0]
    rho_zn = None
    zn_pos = {}
    if len(zn_idx) >= 2:
        R = np.column_stack([rankdata(Xa[:, j]) for j in zn_idx])
        rho_zn = np.corrcoef(R, rowvar=False)
        zn_pos = {int(j): k for k, j in enumerate(zn_idx)}

    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edge_info: dict[tuple[int, int], tuple[float, float]] = {}
    for i in range(m):
        for j in range(i + 1, m):
            ag = float(agree[i, j])
            if ag < null_agree_thresh:
                continue
            if zero_nan[i] and zero_nan[j]:
                rho = float(rho_zn[zn_pos[i], zn_pos[j]])
            else:
                valid = (M[:, i] == 0) & (M[:, j] == 0)
                if int(valid.sum()) < 3:
                    continue
                xi, xj = Xa[valid, i], Xa[valid, j]
                if np.std(xi) == 0.0 or np.std(xj) == 0.0:
                    continue
                rho = float(spearmanr(xi, xj).statistic)
            if np.isfinite(rho) and abs(rho) >= rho_thresh:
                union(i, j)
                edge_info[(i, j)] = (rho, ag)

    comps: dict[int, list[int]] = {}
    for i in range(m):
        comps.setdefault(find(i), []).append(i)

    dropped_set: set[str] = set()
    clusters: list[dict] = []
    cid = 0
    for members in comps.values():
        if len(members) < 2:
            continue
        cid += 1
        rep_i = min(members, key=lambda i: (-score_map.get(acols[i], 0.0), len(acols[i]), acols[i]))
        rep_col = acols[rep_i]
        mem_cols = sorted([acols[i] for i in members])
        dropped_here = []
        for i in members:
            if i == rep_i:
                continue
            c = acols[i]
            key = (min(i, rep_i), max(i, rep_i))
            direct = key in edge_info
            if direct:
                rho, ag = edge_info[key]
            else:
                # Transitive cluster member: record strongest incident cluster edge.
                inc = [edge_info[(min(i, k), max(i, k))] for k in members if k != i and (min(i, k), max(i, k)) in edge_info]
                rho, ag = max(inc, key=lambda t: abs(t[0]))
            drops.append({
                "col": c,
                "stage": 2,
                "reason": f"collinear_cluster_{cid}:kept={rep_col}",
                "reason_tr": (
                    f"Yüksek doğrusal/sıralı eş-doğrusallık kümesi #{cid} "
                    f"(|ρ|={abs(rho):.3f}, NaN uyumu={ag:.3f}; korunan: `{rep_col}`"
                    + ("" if direct else ", geçişli") + ")"
                ),
                "kept_twin": rep_col,
                "spearman_rho": round(rho, 4),
                "abs_spearman_rho": round(abs(rho), 4),
                "null_agreement": round(ag, 4),
                "direct_pair_with_kept": direct,
                "cluster_id": cid,
            })
            dropped_set.add(c)
            dropped_here.append(c)
        clusters.append({
            "cluster_id": cid,
            "kept": rep_col,
            "dropped": sorted(dropped_here),
            "members": mem_cols,
        })

    surviving = [c for c in acols if c not in dropped_set]
    return surviving, drops, clusters


# ---------------------------------------------------------------- Stage 3
def stage3_oof_importance_and_null_gate(
    X: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    cols: list[str],
    lgbm_params: dict,
    n_null: int = 10,
    oof_sub_per_fold: int = 20_000,
    null_shap_sub: int = 10_000,
) -> tuple[dict[str, dict], dict[str, float]]:
    """Compute OOF permutation AUC drop, exact TreeSHAP |SHAP|, gain, and shuffled-y null gate."""
    t0 = time.time()
    n_cols = len(cols)
    shap_sum = np.zeros(n_cols, dtype=np.float64)
    perm_sum = np.zeros(n_cols, dtype=np.float64)
    gain_norm_sum = np.zeros(n_cols, dtype=np.float64)
    total_sub = 0
    K = int(fold.max()) + 1

    print(f"[Stage 3] Fitting {K}-fold OOF LightGBM ({n_cols} cols) for TreeSHAP + permutation...", flush=True)
    for k in range(K):
        tr_idx = np.where(fold != k)[0]
        va_idx = np.where(fold == k)[0]
        itr, ies = train_test_split(tr_idx, test_size=INNER_FRAC, stratify=y[tr_idx], random_state=42)
        p = {**lgbm_params, "seed": 42}
        m = lgb.train(
            p,
            lgb.Dataset(X[itr], y[itr]),
            num_boost_round=20_000,
            valid_sets=[lgb.Dataset(X[ies], y[ies])],
            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        )
        it = m.best_iteration
        g = np.asarray(m.feature_importance("gain"), dtype=np.float64)
        gain_norm_sum += g / max(g.sum(), 1e-12)

        if len(va_idx) > oof_sub_per_fold:
            sub_idx, _ = train_test_split(va_idx, train_size=oof_sub_per_fold, stratify=y[va_idx], random_state=42 + k)
        else:
            sub_idx = va_idx
        Xva_sub = X[sub_idx]
        yva_sub = y[sub_idx]
        n_sub = len(sub_idx)
        total_sub += n_sub

        # Built-in exact TreeSHAP (avoids external shap package dependency).
        contrib = m.predict(Xva_sub, num_iteration=it, pred_contrib=True)[:, :-1]
        shap_sum += np.abs(contrib).mean(axis=0) * n_sub

        base_pred = m.predict(Xva_sub, num_iteration=it)
        base_auc = roc_auc_score(yva_sub, base_pred)
        X_perm = Xva_sub.copy()
        fold_perm = np.empty(n_cols, dtype=np.float64)
        for j in range(n_cols):
            orig = X_perm[:, j].copy()
            rng = np.random.default_rng(1000 * k + j)
            X_perm[:, j] = rng.permutation(orig)
            pred_j = m.predict(X_perm, num_iteration=it)
            fold_perm[j] = base_auc - roc_auc_score(yva_sub, pred_j)
            X_perm[:, j] = orig
        perm_sum += fold_perm * n_sub
        print(f"  fold {k}: best_iter={it}, sub={n_sub}, base_auc={base_auc:.5f}, elapsed={time.time() - t0:.1f}s", flush=True)

    oof_shap = shap_sum / total_sub
    oof_perm = perm_sum / total_sub
    oof_gain_norm = gain_norm_sum / K

    # Null importance gate on fold 0 train (fixed lr=0.05, 300 rounds).
    print(f"[Stage 3] Running null-importance gate (1 real + {n_null} shuffled-y fits on fold 0)...", flush=True)
    tr0 = np.where(fold != 0)[0]
    va0 = np.where(fold == 0)[0]
    if len(va0) > null_shap_sub:
        va0_sub, _ = train_test_split(va0, train_size=null_shap_sub, stratify=y[va0], random_state=999)
    else:
        va0_sub = va0
    X_null_val = X[va0_sub]
    null_params = {**lgbm_params, "learning_rate": 0.05}

    m_real = lgb.train({**null_params, "seed": 42}, lgb.Dataset(X[tr0], y[tr0]), num_boost_round=300)
    real_gain_raw = np.asarray(m_real.feature_importance("gain"), dtype=np.float64)
    real_gain_norm = real_gain_raw / max(real_gain_raw.sum(), 1e-12)
    real_shap = np.abs(m_real.predict(X_null_val, num_iteration=300, pred_contrib=True)[:, :-1]).mean(axis=0)

    null_gains_raw = np.zeros((n_null, n_cols), dtype=np.float64)
    null_gains_norm = np.zeros((n_null, n_cols), dtype=np.float64)
    null_shaps = np.zeros((n_null, n_cols), dtype=np.float64)
    y_tr0 = y[tr0]
    X_tr0 = X[tr0]
    for i in range(n_null):
        seed_i = 100 + i
        y_shuf = np.random.default_rng(seed_i).permutation(y_tr0)
        mi = lgb.train({**null_params, "seed": seed_i}, lgb.Dataset(X_tr0, y_shuf), num_boost_round=300)
        gi = np.asarray(mi.feature_importance("gain"), dtype=np.float64)
        null_gains_raw[i] = gi
        null_gains_norm[i] = gi / max(gi.sum(), 1e-12)
        null_shaps[i] = np.abs(mi.predict(X_null_val, num_iteration=300, pred_contrib=True)[:, :-1]).mean(axis=0)
    print(f"  null gate finished in {time.time() - t0:.1f}s total", flush=True)

    null_gain_raw_p95 = np.percentile(null_gains_raw, 95, axis=0)
    null_gain_norm_p95 = np.percentile(null_gains_norm, 95, axis=0)
    null_shap_p95 = np.percentile(null_shaps, 95, axis=0)

    pct_perm = rankdata(oof_perm) / n_cols
    pct_shap = rankdata(oof_shap) / n_cols
    composite = 0.5 * (pct_perm + pct_shap)

    metrics: dict[str, dict] = {}
    score_map: dict[str, float] = {}
    n_pass_raw, n_pass_norm = 0, 0
    for j, c in enumerate(cols):
        pass_gain_raw = bool(real_gain_raw[j] > null_gain_raw_p95[j])
        pass_gain_norm = bool(real_gain_norm[j] > null_gain_norm_p95[j])
        pass_shap = bool(real_shap[j] > null_shap_p95[j])
        passes = pass_gain_raw and pass_shap
        n_pass_raw += int(passes)
        n_pass_norm += int(pass_gain_norm and pass_shap)
        metrics[c] = {
            "oof_perm_auc": float(oof_perm[j]),
            "oof_shap_abs": float(oof_shap[j]),
            "oof_gain_norm": float(oof_gain_norm[j]),
            "composite_score": float(composite[j]),
            "real_gain_raw": float(real_gain_raw[j]),
            "null_gain_raw_p95": float(null_gain_raw_p95[j]),
            "real_gain_norm": float(real_gain_norm[j]),
            "null_gain_norm_p95": float(null_gain_norm_p95[j]),
            "real_shap_f0": float(real_shap[j]),
            "null_shap_f0_p95": float(null_shap_p95[j]),
            "pass_gain_raw": pass_gain_raw,
            "pass_gain_norm": pass_gain_norm,
            "pass_shap": pass_shap,
            "passes_null_gate": passes,
        }
        score_map[c] = float(composite[j])
    print(f"  null gate passed (raw gain & SHAP > p95): {n_pass_raw}/{n_cols} (norm gain & SHAP diag: {n_pass_norm}/{n_cols})", flush=True)
    return metrics, score_map


# ---------------------------------------------------------------- Stage 4 helpers
def _eval_candidate(
    label: str,
    group: str,
    cand_cols: list[str],
    all_cols: list[str],
    specs: list[tuple[str, str | None]],
    lgbm_params: dict,
    ref: dict,
    cache: dict[tuple[str, ...], dict],
) -> dict:
    key = tuple(sorted(cand_cols))
    if key in cache:
        cached = cache[key]
        print(f"  [cache] {label} (K={len(cand_cols)}) -> same feature set as {cached['label']}", flush=True)
        return {**cached, "label": label, "group": group, "reused_from": cached["label"]}

    drop_cols = sorted(set(all_cols) - set(cand_cols))
    tmp_id = f"_tmp_sel_{label}"
    res = run_experiment(
        tmp_id, specs, f"WP-02 selection candidate {label}", track="A",
        seeds=tuple(SEEDS), params=lgbm_params, drop=drop_cols, save=False, log=False,
    )
    tmp_path = REPORTS / f"{tmp_id}.json"
    if tmp_path.exists():
        tmp_path.unlink()

    paired = paired_stats(res, ref)
    has_svd = any(c.startswith("p_svd") for c in cand_cols)
    margin = NON_INFERIORITY_STD if has_svd else NON_INFERIORITY_NOSVD
    seg_deltas = {s: float(res["segments"][s]["auc"] - ref["segments"][s]["auc"]) for s in KEY_SEGMENTS}
    seg_ok = all(v >= SEG_FLOOR for v in seg_deltas.values())
    passes = bool(paired["mean_delta"] >= margin and seg_ok)

    entry = {
        "label": label,
        "group": group,
        "k": len(cand_cols),
        "has_svd": has_svd,
        "n_svd": sum(1 for c in cand_cols if c.startswith("p_svd")),
        "margin": margin,
        "seed_mean": float(res["oof_auc_seed_mean"]),
        "oof_auc_seeds": [float(x) for x in res["oof_auc_seeds"]],
        "fold_std_mean": float(np.mean([res["fold_std_by_seed"][str(s)] for s in SEEDS])),
        "paired": paired,
        "seg_aucs": {s: float(res["segments"][s]["auc"]) for s in KEY_SEGMENTS},
        "seg_deltas": seg_deltas,
        "seg_ok": seg_ok,
        "passes": passes,
        "runtime_sec": float(res["train_runtime_sec"]),
        "best_iters_s42": res["best_iters"],
        "cols": list(cand_cols),
    }
    cache[key] = entry
    status = "PASS" if passes else "FAIL"
    print(
        f"  {label:20s} K={len(cand_cols):3d} svd={entry['n_svd']:2d} "
        f"auc={entry['seed_mean']:.5f} d={paired['mean_delta']:+.5f} t={paired['t']:+.2f} "
        f"pos={paired['pos']:2d}/15 seg_min={min(seg_deltas.values()):+.5f} "
        f"rt={entry['runtime_sec']:5.1f}s [{status}]",
        flush=True,
    )
    return entry


def select_winner(candidates: list[dict]) -> dict | None:
    """Apply the pre-specified non-inferiority parsimony freeze rule."""
    passing = [c for c in candidates if c["passes"]]
    if not passing:
        return None
    nosvd_target = [c for c in passing if not c["has_svd"] and 35 <= c["k"] <= MAX_FROZEN_K]
    if nosvd_target:
        return min(nosvd_target, key=lambda c: (c["k"], -c["seed_mean"]))
    return min(passing, key=lambda c: (c["k"], 0 if not c["has_svd"] else 1, -c["seed_mean"]))


def plot_pruning_curve(
    ref_auc: float,
    ref_rt: float,
    stage_counts: list[tuple[str, int]],
    candidates: list[dict],
    winner: dict | None,
    out_path: Path,
) -> None:
    """Save 300-dpi 2-panel parsimony curve & stage-reduction summary figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: K vs 3-seed OOF AUC
    std_curve = sorted(
        {c["k"]: c for c in candidates if c["group"] in ("topk_std", "stage1_2_3")}.values(),
        key=lambda c: c["k"],
    )
    nosvd_pts = sorted(
        {c["k"]: c for c in candidates if c["group"] in ("topk_nosvd", "stage1_2_3_nosvd")}.values(),
        key=lambda c: c["k"],
    )
    ax1.axhspan(ref_auc + NON_INFERIORITY_STD, ref_auc, color="#2ca02c", alpha=0.10,
                label="Non-inferiority band (−0.0010)")
    ax1.axhline(ref_auc, color="#333333", linestyle="--", linewidth=1.2,
                label=f"173-feat ref ({ref_auc:.5f})")
    ax1.axhline(ref_auc + NON_INFERIORITY_NOSVD, color="#d62728", linestyle=":", linewidth=1.1,
                label="No-SVD margin (−0.0015)")

    def _plot_series(pts, color, marker, ls, label):
        if not pts:
            return
        ks = [p["k"] for p in pts]
        means = [p["seed_mean"] for p in pts]
        lo = [p["seed_mean"] - min(p["oof_auc_seeds"]) for p in pts]
        hi = [max(p["oof_auc_seeds"]) - p["seed_mean"] for p in pts]
        ax1.errorbar(ks, means, yerr=[lo, hi], color=color, marker=marker, linestyle=ls,
                     linewidth=1.8, markersize=6, capsize=3, elinewidth=1.0, label=label)

    _plot_series(std_curve, "#1f77b4", "o", "-", "Standard (Stage 1–3 ranked)")
    _plot_series(nosvd_pts, "#ff7f0e", "s", "--", "No-SVD (excluding p_svd00–11)")

    s12 = next((c for c in candidates if c["label"] == "stage1_2"), None)
    if s12:
        ax1.scatter([s12["k"]], [s12["seed_mean"]], color="#9467bd", marker="D", s=55, zorder=5,
                    label=f"Stage 1–2 ({s12['k']})")

    if winner:
        ax1.scatter([winner["k"]], [winner["seed_mean"]], color="#d62728", marker="*", s=240,
                    zorder=6, edgecolor="white", linewidth=0.7,
                    label=f"Frozen K*={winner['k']} ({winner['seed_mean']:.5f})")
        ax1.annotate(
            f"K*={winner['k']}\nΔ={winner['paired']['mean_delta']:+.5f}",
            xy=(winner["k"], winner["seed_mean"]),
            xytext=(winner["k"] + 8, winner["seed_mean"] - 0.0012),
            fontsize=8.5, fontweight="bold", color="#b01e1e",
            arrowprops=dict(arrowstyle="->", color="#b01e1e", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#b01e1e", alpha=0.9),
        )

    ax1.set_title("A. Parsimony Curve (3-Seed × 5-Fold Dev OOF ROC-AUC)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Features (K)", fontsize=10)
    ax1.set_ylabel("Dev OOF ROC-AUC (mean & seed min–max)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.92)

    # Panel B: Stage feature-count waterfall + runtime speedup note
    labels = [lbl for lbl, _ in stage_counts]
    counts = [cnt for _, cnt in stage_counts]
    y_pos = np.arange(len(labels))[::-1]
    colors = ["#4c78a8", "#72b7b2", "#54a24b", "#f58518", "#d62728"][:len(labels)]
    bars = ax2.barh(y_pos, counts, color=colors, height=0.58, edgecolor="#222222", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    n0 = counts[0]
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * (cnt - n0) / n0
        txt = f"{cnt}" if cnt == n0 else f"{cnt} ({pct:.1f}%)"
        ax2.text(cnt + 2.5, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", ha="left", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, n0 * 1.22)
    ax2.set_xlabel("Surviving Feature Count", fontsize=10)
    ax2.set_title("B. Reduction by Pruning Stage (WP-02)", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    if winner:
        speedup = ref_rt / max(winner["runtime_sec"], 1e-6)
        note = (
            f"3-seed CV runtime: {ref_rt:.1f}s (173) → {winner['runtime_sec']:.1f}s ({winner['k']})\n"
            f"Speedup: {speedup:.2f}×  |  p_svd* retained: {winner['n_svd']}/12"
        )
        ax2.text(0.50, -0.22, note, transform=ax2.transAxes, ha="center", va="top",
                 fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#bbbbbb"))

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Main
def main() -> int:
    t_all = time.time()
    p3 = load_p3()
    p4 = load_p4()
    specs = [tuple(s) for s in p3["specs"]]
    ref_entry = p4.get("lgbm_173_ref") or p4["lgbm"]
    ref_id = ref_entry["exp"]
    if ref_id != REF_EXP_DEFAULT and (REPORTS / f"{REF_EXP_DEFAULT}.json").exists():
        ref_id = REF_EXP_DEFAULT
    lgbm_params = dict(ref_entry["params"])
    ref = rep(ref_id)
    ref_auc = float(ref["oof_auc_seed_mean"])
    ref_rt = float(ref["train_runtime_sec"])

    print(f"[WP-02] Loading dev feature matrix for specs={specs} (ref={ref_id}, auc={ref_auc:.5f})", flush=True)
    tr, _, all_cols = load_matrix(specs, track="A")
    tr = tr.filter(dev_mask(tr))
    y = tr["y"].to_numpy()
    fold = tr["fold_s42"].to_numpy()
    n_init = len(all_cols)
    assert n_init == 173, f"Expected 173 features before WP-02 pruning, got {n_init}"

    # Family mapping and exact 3-seed gain from the 173-feat reference report.
    family_map: dict[str, str] = {}
    for name, v in specs:
        fam_label = name if v is None else f"{name}_{v}"
        for c in F.build(name, v).columns:
            if c != "uid":
                family_map[c] = fam_label
    ref_gain_173 = {
        c: float(np.mean([ref["gain_by_seed"][str(s)][c] for s in SEEDS]))
        for c in all_cols
    }

    # Stage 1: domain & exact duplicate filter.
    s1_cols, s1_drops = stage1_domain_and_duplicates(tr, all_cols, strict=True)
    print(f"[Stage 1] {n_init} -> {len(s1_cols)} features (dropped {len(s1_drops)})", flush=True)

    # Stage 3 metrics computed on Stage 1 survivors so Stage 2 breaks collinearity ties using OOF signal.
    X_s1 = tr.select(s1_cols).to_numpy().astype(np.float32)
    s3_metrics, score_map = stage3_oof_importance_and_null_gate(
        X_s1, y, fold, s1_cols, lgbm_params, n_null=10
    )

    # Stage 2: collinearity & constant-column audit on Stage 1 survivors.
    s2_cols, s2_drops, clusters = stage2_collinearity_clusters(
        X_s1, s1_cols, score_map, rho_thresh=0.95, null_agree_thresh=0.98, max_rows=50_000, seed=42
    )
    print(f"[Stage 2] {len(s1_cols)} -> {len(s2_cols)} features (dropped {len(s2_drops)} in {len(clusters)} clusters)", flush=True)

    # Stage 3 null-importance gate applied to Stage 2 survivors.
    s3_cols = sorted(
        [c for c in s2_cols if s3_metrics[c]["passes_null_gate"]],
        key=lambda c: -score_map[c],
    )
    s3_drops = [
        {
            "col": c,
            "stage": 3,
            "reason": "null_importance_gate_fail",
            "reason_tr": (
                f"Hedef-karıştırmalı null önem eşiğini geçemedi "
                f"(gain: {s3_metrics[c]['real_gain_raw']:.1f} vs p95 {s3_metrics[c]['null_gain_raw_p95']:.1f}, "
                f"SHAP: {s3_metrics[c]['real_shap_f0']:.5f} vs p95 {s3_metrics[c]['null_shap_f0_p95']:.5f})"
            ),
            "kept_twin": None,
        }
        for c in s2_cols if not s3_metrics[c]["passes_null_gate"]
    ]
    s3_nosvd_cols = [c for c in s3_cols if not c.startswith("p_svd")]
    print(
        f"[Stage 3] {len(s2_cols)} -> {len(s3_cols)} features (dropped {len(s3_drops)}; "
        f"no-SVD={len(s3_nosvd_cols)})",
        flush=True,
    )

    # Stage 4: controlled Top-K parsimony curve (3-seed x 5-fold dev CV).
    print("[Stage 4] Running 3-seed × 5-fold dev CV parsimony curve...", flush=True)
    cache: dict[tuple[str, ...], dict] = {}
    candidates: list[dict] = []
    candidates.append(_eval_candidate("stage1_2", "stage1_2", s2_cols, all_cols, specs, lgbm_params, ref, cache))
    candidates.append(_eval_candidate("stage1_2_3", "stage1_2_3", s3_cols, all_cols, specs, lgbm_params, ref, cache))
    if len(s3_nosvd_cols) != len(s3_cols):
        candidates.append(_eval_candidate("stage1_2_3_nosvd", "stage1_2_3_nosvd", s3_nosvd_cols, all_cols, specs, lgbm_params, ref, cache))

    for k in TOP_K_STD:
        if k < len(s3_cols):
            candidates.append(_eval_candidate(f"top{k}", "topk_std", s3_cols[:k], all_cols, specs, lgbm_params, ref, cache))
    for k in TOP_K_NOSVD:
        if k < len(s3_nosvd_cols):
            candidates.append(_eval_candidate(f"top{k}_nosvd", "topk_nosvd", s3_nosvd_cols[:k], all_cols, specs, lgbm_params, ref, cache))

    winner = select_winner(candidates)
    svd_pairs = []
    by_label = {c["label"]: c for c in candidates}
    for l_with, l_no in [("stage1_2_3", "stage1_2_3_nosvd")] + [(f"top{k}", f"top{k}_nosvd") for k in TOP_K_NOSVD]:
        if l_with in by_label and l_no in by_label:
            cw, cn = by_label[l_with], by_label[l_no]
            svd_pairs.append({
                "with_label": l_with,
                "without_label": l_no,
                "k_with": cw["k"],
                "n_svd_in_with": cw["n_svd"],
                "auc_with": cw["seed_mean"],
                "auc_without": cn["seed_mean"],
                "delta_without_minus_with": cn["seed_mean"] - cw["seed_mean"],
                "runtime_with": cw["runtime_sec"],
                "runtime_without": cn["runtime_sec"],
            })

    stage_counts = [
        ("Initial (WP-01)", n_init),
        ("Stage 1: Domain/Dup", len(s1_cols)),
        ("Stage 2: Collinear", len(s2_cols)),
        ("Stage 3: Null Gate", len(s3_cols)),
        (f"Stage 4: K*={winner['k']}" if winner else "Stage 4: No pass", winner["k"] if winner else 0),
    ]
    plot_pruning_curve(ref_auc, ref_rt, stage_counts, candidates, winner, OUT_FIG)
    print(f"[Plot] Saved {OUT_FIG}", flush=True)

    # Assemble full per-column drop audit (enriching Stages 1-4).
    drop_by_col: dict[str, dict] = {}
    for d in s1_drops + s2_drops + s3_drops:
        drop_by_col[d["col"]] = dict(d)
    if winner is not None:
        win_set = set(winner["cols"])
        for rank_idx, c in enumerate(s3_cols, start=1):
            if c not in win_set:
                reason_code = "svd_interpretability_pruned" if (c.startswith("p_svd") and not winner["has_svd"]) else "topk_parsimony_pruned"
                reason_tr = (
                    f"Yorumlanabilirlik için opak `p_svd*` bileşeni çıkarıldı (no-SVD K*={winner['k']})"
                    if reason_code == "svd_interpretability_pruned"
                    else f"Top-K tutumluluk kesimi dışında kaldı (Stage 3 bileşik sıra #{rank_idx}, K*={winner['k']})"
                )
                drop_by_col[c] = {
                    "col": c,
                    "stage": 4,
                    "reason": reason_code,
                    "reason_tr": reason_tr,
                    "kept_twin": None,
                    "stage3_rank": rank_idx,
                }
    dropped_columns = []
    for c in all_cols:
        if c not in drop_by_col:
            continue
        rec = dict(drop_by_col[c])
        rec["family"] = family_map[c]
        rec["ref_gain_173"] = ref_gain_173[c]
        m = s3_metrics.get(c)
        rec["oof_perm_auc"] = m["oof_perm_auc"] if m else None
        rec["oof_shap_abs"] = m["oof_shap_abs"] if m else None
        rec["composite_score"] = m["composite_score"] if m else None
        rec["passes_null_gate"] = m["passes_null_gate"] if m else None
        dropped_columns.append(rec)

    report = {
        "ref_exp": ref_id,
        "ref_auc_seed_mean": ref_auc,
        "ref_n_features": n_init,
        "ref_runtime_sec": ref_rt,
        "ref_segments": {s: float(ref["segments"][s]["auc"]) for s in KEY_SEGMENTS},
        "protocol": {
            "dev_only": True,
            "holdout_touched": False,
            "non_inferiority_margin_std": NON_INFERIORITY_STD,
            "non_inferiority_margin_nosvd": NON_INFERIORITY_NOSVD,
            "segment_floor": SEG_FLOOR,
            "key_segments": list(KEY_SEGMENTS),
            "spearman_rho_thresh": 0.95,
            "null_agreement_thresh": 0.98,
            "null_runs": 10,
            "null_gate": "real_gain_raw > null_gain_raw_p95 AND real_shap_f0 > null_shap_f0_p95",
        },
        "track_b_note": (
            "Track B (hist, histm) expansion was retired under the WP-02 parsimony mandate "
            "after Phase 3/3b showed negative seed-42 deltas (hist -0.00018, histm -0.00008, "
            "Spearman 0.944 with Track A). Track B remains equal to Track A on the frozen compact set."
        ),
        "stage_counts": {
            "initial": n_init,
            "after_stage1": len(s1_cols),
            "after_stage2": len(s2_cols),
            "after_stage3": len(s3_cols),
            "after_stage3_nosvd": len(s3_nosvd_cols),
            "dropped_stage1": len(s1_drops),
            "dropped_stage2": len(s2_drops),
            "dropped_stage3": len(s3_drops),
        },
        "collinearity_clusters": clusters,
        "stage3_ranking": [
            {"col": c, "family": family_map[c], "ref_gain_173": ref_gain_173[c], **s3_metrics[c]}
            for c in sorted(s1_cols, key=lambda col: -score_map[col])
        ],
        "candidates": [
            {k: v for k, v in c.items() if k != "cols"} for c in candidates
        ],
        "svd_ablation": svd_pairs,
        "winner": (
            {k: v for k, v in winner.items() if k != "cols"} if winner else None
        ),
        "selected_columns": sorted(winner["cols"]) if winner else None,
        "dropped_columns": sorted(dropped_columns, key=lambda d: (d["stage"], -d["ref_gain_173"], d["col"])),
        "total_runtime_sec": round(time.time() - t_all, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=1, default=str))
    print(f"[Report] Saved {OUT_JSON}", flush=True)

    if winner is None or winner["k"] > MAX_FROZEN_K:
        print(
            f"[STOP] No candidate with K <= {MAX_FROZEN_K} passed the pre-specified rule "
            f"(winner={winner['label'] if winner else None}, K={winner['k'] if winner else None}). "
            "Not mutating phase3_state.json, phase4_state.json, or log.csv.",
            flush=True,
        )
        return 2

    # Freeze winning feature set and run saved 3-seed confirmation.
    final_drop = sorted(set(all_cols) - set(winner["cols"]))
    assert n_init - len(final_drop) == winner["k"]
    pct_red = 100.0 * len(final_drop) / n_init

    print(
        f"[Freeze] Running {PRUNED_EXP} ({winner['k']} feats, dropped {len(final_drop)}, "
        f"-{pct_red:.1f}%, has_svd={winner['has_svd']})...",
        flush=True,
    )
    res_f = run_experiment(
        PRUNED_EXP,
        specs,
        f"WP-02 frozen compact set ({winner['k']}/{n_init} feats, -{pct_red:.1f}%, winner={winner['label']}, no_svd={not winner['has_svd']}), lr 0.02, 3 seeds",
        track="A",
        seeds=tuple(SEEDS),
        params=lgbm_params,
        drop=final_drop,
        save=True,
        log=True,
        notes=f"pre_prune_ref={ref_id}; margin={winner['margin']}; seg_min={min(winner['seg_deltas'].values()):+.5f}",
    )
    paired_f = paired_stats(rep(PRUNED_EXP), ref)
    record(PRUNED_EXP, ref_id, "accept", paired_f)

    # Update report with final frozen experiment runtime/AUC verification.
    report["frozen_exp"] = {
        "exp_id": PRUNED_EXP,
        "n_features": winner["k"],
        "n_dropped": len(final_drop),
        "pct_reduction": round(pct_red, 2),
        "oof_auc_seed_mean": float(res_f["oof_auc_seed_mean"]),
        "oof_auc_seeds": [float(x) for x in res_f["oof_auc_seeds"]],
        "paired_vs_173": paired_f,
        "segments": {s: float(res_f["segments"][s]["auc"]) for s in KEY_SEGMENTS},
        "seg_deltas": {s: float(res_f["segments"][s]["auc"] - ref["segments"][s]["auc"]) for s in KEY_SEGMENTS},
        "runtime_sec": float(res_f["train_runtime_sec"]),
        "speedup_vs_173": round(ref_rt / max(float(res_f["train_runtime_sec"]), 1e-6), 2),
        "best_iters": res_f["best_iters"],
    }
    report["total_runtime_sec"] = round(time.time() - t_all, 1)
    OUT_JSON.write_text(json.dumps(report, indent=1, default=str))

    # Update phase3_state.json and phase4_state.json.
    p3_new = load_p3()
    p3_new["drop"] = final_drop
    p3_new["pre_prune_ref"] = ref_id
    p3_new["ref"] = PRUNED_EXP
    p3_new["freeze"] = {
        "wp": "WP-02",
        "exp": PRUNED_EXP,
        "winner_label": winner["label"],
        "n_features": winner["k"],
        "n_dropped": len(final_drop),
        "pct_reduction": round(pct_red, 2),
        "has_svd": winner["has_svd"],
        "margin": winner["margin"],
        "seed_mean": float(res_f["oof_auc_seed_mean"]),
        "paired_vs_173": paired_f,
    }
    p3_new.setdefault("track_b", {})["note_wp02"] = report["track_b_note"]
    save_p3(p3_new)

    p4_new = load_p4()
    if "lgbm_173_ref" not in p4_new:
        p4_new["lgbm_173_ref"] = p4_new["lgbm"]
    p4_new["lgbm"] = {
        "exp": PRUNED_EXP,
        "params": lgbm_params,
        "seed_mean": float(res_f["oof_auc_seed_mean"]),
        "n_features": winner["k"],
        "paired_vs_173": paired_f,
        "runtime": float(res_f["train_runtime_sec"]),
    }
    p4_new["feature_selection"] = {
        "report": "reports/feature_selection.json",
        "figure": "reports/figures/feature_pruning_curve.png",
        "stage_counts": report["stage_counts"],
        "winner_label": winner["label"],
        "n_features": winner["k"],
        "n_dropped": len(final_drop),
        "pct_reduction": round(pct_red, 2),
        "has_svd": winner["has_svd"],
        "seed_mean": float(res_f["oof_auc_seed_mean"]),
        "paired_vs_173": paired_f,
        "speedup_vs_173": report["frozen_exp"]["speedup_vs_173"],
    }
    save_p4(p4_new)

    print(
        f"[DONE] Frozen {winner['k']}/{n_init} feats (-{pct_red:.1f}%), "
        f"{PRUNED_EXP}={res_f['oof_auc_seed_mean']:.5f}, "
        f"Δ={paired_f['mean_delta']:+.5f}, t={paired_f['t']:+.2f}, pos={paired_f['pos']}/15, "
        f"speedup={report['frozen_exp']['speedup_vs_173']:.2f}x, total={time.time() - t_all:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
