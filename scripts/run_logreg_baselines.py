"""WP-06: regularized logistic regression (L2 and L1) on the frozen pruned feature set.

    python scripts/run_logreg_baselines.py            # both penalties
    python scripts/run_logreg_baselines.py l2         # one penalty

Protocol (same as the GBDTs):
1. Choose C from {0.01, 0.1, 1, 10} by 5-fold OOF AUC on the dev users of fold_s42
   -> reports/tuning/logreg_{l2,l1}.json and one log row A_d_tune_logreg_{l2,l1}_c4.
2. Run the chosen C on all 3 seeds (save=True) -> A_d_p4_logreg_{l2,l1}_3s, paired against the
   pruned LightGBM, key logreg_{l2,l1} in experiments/phase4_state.json.
3. Standardized coefficients (mean and sd over the 5 fold_s42 models) -> reports/logreg_coefficients.csv.

Imputation, signed log1p and scaling are fitted inside each training fold (src/models.py, "logreg").
Holdout users never enter (dev_mask).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.build_features import load_matrix  # noqa: E402
from src.cv import dev_mask, log_experiment  # noqa: E402
from src.models import make_fit_predict, resolved  # noqa: E402
from src.phase3 import SEEDS, paired_stats, record, rep, state  # noqa: E402
from src.phase4 import p4, save_p4  # noqa: E402
from src.train import run_experiment  # noqa: E402

C_GRID = [0.01, 0.1, 1.0, 10.0]
L1_RATIO = {"l2": 0.0, "l1": 1.0}
TUNE = ROOT / "reports" / "tuning"
COEF_CSV = ROOT / "reports" / "logreg_coefficients.csv"


def dev_matrix():
    st = state()
    specs = [tuple(s) for s in st["specs"]]
    tr, _, cols = load_matrix(specs, "A", drop=st.get("drop"))
    tr = tr.filter(dev_mask(tr))
    return tr.select(cols).to_numpy().astype(np.float64), tr["y"].to_numpy(), tr["fold_s42"].to_numpy(), cols, specs, st


def cv42(X, y, fold, params):
    """5-fold OOF on fold_s42 with fold-internal preprocessing; returns AUC, fold AUCs, per-fold coefficients."""
    oof, aucs, coefs = np.zeros(len(y)), [], []
    for k in range(5):
        tr, va = fold != k, fold == k
        p, _, info = make_fit_predict("logreg", 42, params)(X[tr], y[tr], X[va], y[va], [])
        oof[va] = p
        aucs.append(float(roc_auc_score(y[va], p)))
        coefs.append(info["coef"])
    return float(roc_auc_score(y, oof)), aucs, np.array(coefs)


def run(pen: str, X, y, fold, cols, specs, st) -> pl.DataFrame:
    t0 = time.time()
    grid = []
    for C in C_GRID:
        params = {"C": C, "l1_ratio": L1_RATIO[pen]}
        auc, aucs, coefs = cv42(X, y, fold, params)
        grid.append({"C": C, "oof_auc": auc, "fold_aucs": aucs, "coefs": coefs,
                     "n_nonzero": int((np.abs(coefs.mean(0)) > 1e-8).sum())})
        print(f"[{pen}] C={C:<5} OOF AUC {auc:.5f}  non-zero {grid[-1]['n_nonzero']}/{len(cols)}", flush=True)
    best = max(grid, key=lambda g: g["oof_auc"])
    params = {"C": best["C"], "l1_ratio": L1_RATIO[pen]}
    tune_sec = time.time() - t0

    TUNE.mkdir(parents=True, exist_ok=True)
    (TUNE / f"logreg_{pen}.json").write_text(json.dumps({
        "model": "logreg", "study": f"logreg_{pen}", "penalty": pen, "search": "grid over C on dev fold_s42",
        "n_trials": len(grid), "n_features": len(cols), "specs": specs, "total_sec": round(tune_sec, 1),
        "grid": [{k: v for k, v in g.items() if k != "coefs"} for g in grid],
        "top": [{"number": i, "value": g["oof_auc"], "params": resolved("logreg", {"C": g["C"], "l1_ratio": L1_RATIO[pen]})}
                for i, g in sorted(enumerate(grid), key=lambda t: -t[1]["oof_auc"])]}, indent=1))
    log_experiment(dict(exp_id=f"A_d_tune_logreg_{pen}_c{len(grid)}", track="A",
                        change=f"grid search of C {C_GRID} for {pen.upper()} logistic regression on dev fold_s42",
                        n_features=len(cols), model=f"logreg {pen} tuning", cv="dev fold_s42 (search)",
                        oof_auc=best["oof_auc"], fold_aucs=best["fold_aucs"], train_runtime_sec=round(tune_sec, 1),
                        notes="grid=" + json.dumps({str(g["C"]): round(g["oof_auc"], 5) for g in grid})))

    exp = f"A_d_p4_logreg_{pen}_3s"
    r = run_experiment(exp, specs, f"{pen.upper()} logistic regression (C={best['C']}, fold-internal median impute + "
                       "signed log1p + standardize) on the frozen pruned set, 3 seeds",
                       track="A", seeds=tuple(SEEDS), params=params, drop=st.get("drop"), save=True, model="logreg")
    d = p4()
    ref = d["lgbm"]["exp"]
    p = paired_stats(rep(exp), rep(ref))
    record(exp, ref, "report_only", p)
    d[f"logreg_{pen}"] = {"exp": exp, "study": f"logreg_{pen}", "n_features": len(cols), "params": resolved("logreg", params),
                          "seed_mean": r["oof_auc_seed_mean"], "paired_vs_lgbm": p, "runtime": r["train_runtime_sec"],
                          "n_nonzero": best["n_nonzero"]}
    save_p4(d)
    print(exp, round(r["oof_auc_seed_mean"], 5), json.dumps(p), flush=True)

    c = best["coefs"]
    return pl.DataFrame({"penalty": [pen] * len(cols), "C": [best["C"]] * len(cols), "feature": cols,
                         "coef_mean": c.mean(0), "coef_sd": c.std(0), "abs_mean": np.abs(c.mean(0))})


def main(pens: list[str]) -> None:
    X, y, fold, cols, specs, st = dev_matrix()
    tabs = [run(p, X, y, fold, cols, specs, st) for p in pens]
    if COEF_CSV.exists():
        old = pl.read_csv(COEF_CSV).filter(~pl.col("penalty").is_in(pens))
        tabs = [old] + tabs
    out = pl.concat(tabs).sort(["penalty", "abs_mean"], descending=[False, True]) \
        .with_columns(pl.col("abs_mean").rank("ordinal", descending=True).over("penalty").cast(pl.Int32).alias("rank"))
    out.select("penalty", "rank", "feature", "coef_mean", "coef_sd", "C").write_csv(COEF_CSV, float_precision=6)
    print(f"wrote {COEF_CSV}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["l2", "l1"])
