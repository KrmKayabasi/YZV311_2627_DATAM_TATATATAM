"""Phase 2: univariate AUC table, baselines 1–4 on the shared folds, EM prior estimate.

    python -m src.baselines
Outputs: reports/univariate_auc.csv, reports/phase2_baselines.json, experiments/log.csv rows,
models/base4_test_pred.parquet (fold-averaged test scores of baseline 4, for the prior estimate).
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.cv import SEEDS, load_folds, log_experiment, run_cv, run_holdout
from src.features import build as build_family
from src.io import CFG, ROOT, load
from src.report_metrics import em_prior, report

REP = ROOT / "reports"
MODELS = CFG["paths"]["models"]


def matrices():
    feats = build_family("base")
    folds = load_folds()
    test_uids = load("users").filter(pl.col("in_test")).select("uid")
    tr = folds.join(feats, on="uid", how="left")
    te = test_uids.join(feats, on="uid", how="left")
    assert tr.height == folds.height and te.height == 200_000
    return tr, te, [c for c in feats.columns if c != "uid"]


# ---------------------------------------------------------------- univariate AUC
def univariate(tr: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    y = tr["y"].to_numpy()
    seg = tr["has_purchase_history"].to_numpy()
    fold = tr["fold_s42"].to_numpy()
    rows = []
    for c in cols:
        if c == "has_purchase_history":
            fill = 0
        elif c.endswith("_rec"):
            fill = 999.0      # never -> farthest
        elif c.endswith("_first"):
            fill = 0.0        # never -> shortest tenure
        else:
            fill = None
        x = tr[c].cast(pl.Float64)
        cov = float(x.is_not_null().mean())
        if fill is None and x.null_count():   # price: no natural fill -> rank NaN lowest
            x = x.fill_null(x.min() - 1)
        elif fill is not None:
            x = x.fill_null(fill)
        x = x.to_numpy()
        a = roc_auc_score(y, x)
        sign = 1 if a >= .5 else -1
        xs = sign * x
        fa = [roc_auc_score(y[fold == k], xs[fold == k]) for k in range(5)]
        sa = {}
        for v, nm in [(1, "auc_with_hist"), (0, "auc_no_hist")]:
            m = seg == v
            sa[nm] = roc_auc_score(y[m], xs[m]) if np.ptp(xs[m]) > 0 else .5
        rows.append({"feature": c, "direction": "+" if sign > 0 else "-", "auc": max(a, 1 - a),
                     "fold_std": float(np.std(fa)), **sa, "coverage": cov})
    return pl.DataFrame(rows).sort("auc", descending=True)


# ---------------------------------------------------------------- models
LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_jobs=10, verbose=-1)


def lgb_fit_predict(seed: int):
    def fp(Xtr, ytr, Xva, yva, others):
        m = lgb.train({**LGB_PARAMS, "seed": seed}, lgb.Dataset(Xtr, ytr), num_boost_round=5000,
                      valid_sets=[lgb.Dataset(Xva, yva)],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
        return (m.predict(Xva, num_iteration=m.best_iteration),
                [m.predict(o, num_iteration=m.best_iteration) for o in others],
                {"best_iter": m.best_iteration, "gain": m.feature_importance("gain").tolist()})
    return fp


def lr_fit_predict(Xtr, ytr, Xva, yva, others):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)[:, 1], [m.predict_proba(o)[:, 1] for o in others], {}


LR_COLS = ["buy_n", "buy_days", "buy_skus", "add_n", "remove_n", "search_n", "visit_n", "visit_days",
           "visit_urls", "act_days", "buy_n_w7", "buy_n_w28", "add_n_w7", "add_n_w28", "visit_n_w7",
           "visit_n_w28", "any_n_w7"]
REC_COLS = ["buy_rec", "add_rec", "remove_rec", "search_rec", "visit_rec", "any_rec"]


def lr_matrix(df: pl.DataFrame) -> np.ndarray:
    ex = [pl.col(c).cast(pl.Float64).log1p().alias(c) for c in LR_COLS]
    ex += [pl.col(c).fill_null(141).log1p().alias(c) for c in REC_COLS]
    ex += [pl.col(c).is_null().cast(pl.Float64).alias(f"{c}_na") for c in REC_COLS[:-1]]
    return df.select(ex).to_numpy()


def seg_aucs(y, s, seg):
    return {"auc_with_hist": roc_auc_score(y[seg == 1], s[seg == 1]),
            "auc_no_hist": roc_auc_score(y[seg == 0], s[seg == 0])}


def main():
    tr, te, cols = matrices()
    y = tr["y"].to_numpy()
    seg = tr["has_purchase_history"].to_numpy()
    out = {}

    # 0. univariate table
    uni = univariate(tr, cols)
    uni.write_csv(REP / "univariate_auc.csv", float_precision=4)
    out["univariate_top"] = uni.head(25).to_dicts()

    def rule_baseline(exp_id, change, score):
        res = {}
        for s in SEEDS:
            f = tr[f"fold_s{s}"].to_numpy()
            res[s] = [roc_auc_score(y[f == k], score[f == k]) for k in range(5)]
        auc = roc_auc_score(y, score)
        hv = tr["holdout_val"].to_numpy()
        row = dict(exp_id=exp_id, track="A", change=change, n_features=1, model="rule", cv="5fold_s42 (+s7,s2024)",
                   oof_auc=auc, fold_std=float(np.std(res[42])), fold_aucs=res[42],
                   oof_auc_seeds=[auc] * len(SEEDS), holdout_auc=roc_auc_score(y[hv], score[hv]),
                   **seg_aucs(y, score, seg), notes="no fitting; shared baseline for Track A and B")
        log_experiment(row)
        return row

    # 1. -days since last purchase (no purchase -> last)
    s1 = -tr["buy_rec"].fill_null(1e6).to_numpy()
    out["base1"] = rule_baseline("A_base1", "baseline 1: -days_since_last_purchase", s1)
    # 2. -days since last any event
    s2 = -tr["any_rec"].fill_null(1e6).to_numpy()
    out["base2"] = rule_baseline("A_base2", "baseline 2: -days_since_last_any_event", s2)

    hv = tr["holdout_val"].to_numpy()
    # 3. logistic regression
    X3 = lr_matrix(tr)
    seeds_auc, r42 = [], None
    for s in SEEDS:
        r = run_cv(X3, y, tr[f"fold_s{s}"].to_numpy(), lr_fit_predict)
        seeds_auc.append(r["oof_auc"])
        r42 = r42 or r
    ho = run_holdout(X3, y, hv, lr_fit_predict)
    out["base3"] = dict(exp_id="A_base3", oof_auc=r42["oof_auc"], fold_std=r42["fold_std"], fold_aucs=r42["fold_aucs"],
                        oof_auc_seeds=seeds_auc, holdout_auc=ho["holdout_auc"], **seg_aucs(y, r42["oof"], seg))
    log_experiment(dict(track="A", change="baseline 3: logistic regression on log RFM + cart/visit counts",
                        n_features=X3.shape[1], model="logreg C=1", cv="5fold x3 seeds",
                        notes="shared baseline for Track A and B", **out["base3"]))

    # 4. LightGBM on RFM + basic counts (all base features)
    X4, Xt4 = tr.select(cols).to_numpy().astype(np.float32), te.select(cols).to_numpy().astype(np.float32)
    seeds_auc, r42 = [], None
    test_pred = np.zeros(len(te))
    for s in SEEDS:
        r = run_cv(X4, y, tr[f"fold_s{s}"].to_numpy(), lgb_fit_predict(s), Xt4)
        seeds_auc.append(r["oof_auc"])
        test_pred += r["test"] / len(SEEDS)
        if s == 42:
            r42 = r
    ho = run_holdout(X4, y, hv, lgb_fit_predict(42))
    gain = np.mean([i["gain"] for i in r42["infos"]], axis=0)
    out["base4"] = dict(exp_id="A_base4", oof_auc=r42["oof_auc"], fold_std=r42["fold_std"], fold_aucs=r42["fold_aucs"],
                        oof_auc_seeds=seeds_auc, holdout_auc=ho["holdout_auc"], **seg_aucs(y, r42["oof"], seg))
    out["base4_best_iters"] = [i["best_iter"] for i in r42["infos"]]
    out["base4_top_gain"] = sorted(zip(cols, (gain / gain.sum()).round(4).tolist()), key=lambda t: -t[1])[:15]
    log_experiment(dict(track="A", change="baseline 4: LightGBM on RFM + basic counts (base family, raw+dedup)",
                        n_features=len(cols), model="lgbm lr0.05 nl63 es200", cv="5fold x3 seeds",
                        notes=f"best_iters={out['base4_best_iters']}; shared baseline for Track A and B",
                        **out["base4"]))

    # prior estimate (EM on fold-averaged test scores; OOF calibration check)
    out["oof_mean_pred"] = float(r42["oof"].mean())
    out["test_mean_pred"] = float(test_pred.mean())
    pi = em_prior(test_pred, 0.2)
    out["pi_hat_em"] = pi
    out["base4_report"] = report(y, r42["oof"], pi=pi, seg=seg)
    MODELS.mkdir(parents=True, exist_ok=True)
    te.select("uid").with_columns(pl.Series("score", test_pred)).write_parquet(MODELS / "base4_test_pred.parquet")
    tr.select("uid").with_columns(pl.Series("oof", r42["oof"])).write_parquet(MODELS / "base4_oof_s42.parquet")

    (REP / "phase2_baselines.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "univariate_top"}, indent=1, default=float))


if __name__ == "__main__":
    main()
