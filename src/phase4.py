"""Phase 4 driver: tuned-model confirmation, family re-tests, final model versions, blend, diagnostics.

    python -m src.phase4 confirm_lgbm            # top-3 Optuna configs at lr 0.02, 3 seeds, paired vs reference
    python -m src.phase4 retest                  # rejected families re-screened with the tuned LightGBM
    python -m src.phase4 final xgb|rf            # best config, final (lower) lr, 3 seeds, save
    .venv-cb/bin/python -m src.phase4 final cat  # CatBoost (Python 3.14 env)
    .venv-cb/bin/python -m src.phase4 final cat --catid   # + low-cardinality categorical ids
    python -m src.phase4 blend                   # rank-average (+ LR stacking check)
    python -m src.phase4 diagnose                # SHAP, error analysis, prevalence-adjusted metrics
State: experiments/phase4_state.json. Holdout users are never used (dev_mask everywhere).
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from src.cv import SEEDS, dev_mask, load_folds, log_experiment
from src.io import ROOT
from src.phase3 import evaluate, paired_stats, record, rep, state
from src.train import REPORTS

P4 = ROOT / "experiments" / "phase4_state.json"
TUNE = ROOT / "reports" / "tuning"
MODELS = ROOT / "models"
FINAL_LR = {"lgbm": 0.02, "xgb": 0.02}   # CatBoost: 0.4 x its tuned learning rate


def p4() -> dict:
    return json.loads(P4.read_text()) if P4.exists() else {}


def save_p4(d: dict) -> None:
    P4.write_text(json.dumps(d, indent=1, default=str))


def specs_ref():
    st = state()
    return [tuple(s) for s in st["specs"]], st["ref"], st.get("drop")


def tuned(model: str, rank: int = 0, study: str | None = None) -> dict:
    f = TUNE / f"{study or model}.json"
    if model == "rf" and not f.exists():      # RF is an untuned, low-priority reference (fixed params)
        return dict(n_estimators=500, max_features=0.3, min_samples_leaf=50)
    t = json.loads(f.read_text())
    return dict(t["top"][rank]["params"])


def final_params(model: str, p: dict) -> dict:
    p = dict(p)
    if model == "lgbm":
        p["learning_rate"] = FINAL_LR["lgbm"]
    elif model == "xgb":
        p["eta"] = FINAL_LR["xgb"]
    elif model == "cat":
        p["learning_rate"] = round(0.4 * p["learning_rate"], 5)
    elif model == "rf":
        p["n_estimators"] = max(int(p.get("n_estimators", 500)), 500)
    return p


# ---------------------------------------------------------------- 2.1 LightGBM
def confirm_lgbm():
    from src.train import run_experiment
    specs, ref_id, drop = specs_ref()
    ref = rep(ref_id)
    out = {"ref": ref_id, "configs": []}
    for i in range(3):
        params = final_params("lgbm", tuned("lgbm", i))
        exp = f"A_d_p4_lgbm_top{i + 1}_3s"
        done = (REPORTS / f"{exp}.json").exists()   # resume: the log is append-only, reuse a finished config
        if done:
            r = rep(exp)
            print(exp, "already done, reusing its report", flush=True)
        else:
            r = run_experiment(exp, specs, f"tuned LightGBM config #{i + 1} (Optuna), lr 0.02, 3 seeds", track="A",
                               seeds=tuple(SEEDS), params=params, drop=drop, save=True)
        p = paired_stats(rep(exp), ref)
        if not done:   # a finished config already has its paired fields in the log
            record(exp, ref_id, "report_only", p)
        out["configs"].append({"exp": exp, "seed_mean": r["oof_auc_seed_mean"], "paired_vs_ref": p, "params": params,
                               "best_iters": r["best_iters"], "runtime": r["train_runtime_sec"]})
        print(exp, round(r["oof_auc_seed_mean"], 5), json.dumps(p), flush=True)
    best = max(out["configs"], key=lambda c: c["seed_mean"])
    out["best"] = best["exp"]
    d = p4()
    d["lgbm"] = {"exp": best["exp"], "params": best["params"], "seed_mean": best["seed_mean"]}
    d["confirm_lgbm"] = out
    save_p4(d)


def retest():
    """Re-screen rejected families on top of the tuned LightGBM (same rule)."""
    specs, _, drop = specs_ref()
    d = p4()
    ref_id, params = d["lgbm"]["exp"], d["lgbm"]["params"]
    cands = [("act_dd", [("act", "dd")], "A"), ("buy_dd", [("buy", "dd")], "A"), ("cart_raw", [("cart", "raw")], "A"),
             ("btyd", [("btyd", None)], "A"), ("promo", [("promo", None)], "A"),
             ("cluster_k100", [("cluster", "k100")], "A"), ("cluster_k300", [("cluster", "k300")], "A"),
             ("hist", [("hist", None)], "B"), ("histm", [("histm", None)], "B"),
             ("hist_histm", [("hist", None), ("histm", None)], "B")]
    res = {}
    for name, extra, track in cands:
        o = evaluate(name, extra, ref_id=ref_id, base_specs=specs, drop=drop, track=track, params=params, prefix="p4t")
        res[name] = o
        print(name, track, o["decision"], json.dumps(o.get("screen")), json.dumps(o.get("paired")), flush=True)
    d["retest"] = res
    save_p4(d)
    (ROOT / "reports" / "phase4_retest.json").write_text(json.dumps(res, indent=1, default=str))


# ---------------------------------------------------------------- 2.2 other models
def final_model(model: str, catid: bool = False, study: str | None = None, tag: str | None = None):
    from src.train import run_experiment
    specs, _, drop = specs_ref()
    d = p4()
    params = final_params(model, tuned(model, study=study))
    cat_cols = None
    out_tag = tag or model
    exp = f"A_d_p4_{out_tag}_3s"
    if catid:
        specs = specs + [("catid", None)]
        cat_cols = ["catid_main_ccl", "catid_main_ucl", "catid_main_qcl"]
        exp = f"A_d_p4_{out_tag}_catid_3s"
    r = run_experiment(exp, specs, f"final {out_tag} (tuned, study={study or model}, lr {params.get('learning_rate', params.get('eta'))}), 3 seeds"
                       + (" + catid categoricals (CatBoost ordered target statistics, fold-internal)" if catid else ""),
                       track="A", seeds=tuple(SEEDS), params=params, drop=drop, save=True, model=model, cat_cols=cat_cols)
    lg = rep(d["lgbm"]["exp"])
    p = paired_stats(rep(exp), lg)
    record(exp, d["lgbm"]["exp"], "report_only", p)
    key = out_tag + ("_catid" if catid else "")
    d[key] = {"exp": exp, "study": study or model, "n_features": int(r["n_features"]), "params": params,
              "seed_mean": r["oof_auc_seed_mean"], "paired_vs_lgbm": p, "runtime": r["train_runtime_sec"]}
    save_p4(d)
    print(exp, round(r["oof_auc_seed_mean"], 5), json.dumps(p))


# ---------------------------------------------------------------- 2.3 blend
def _rank(x):
    from scipy.stats import rankdata
    return rankdata(x) / len(x)


def fold_aucs(y, s, fold):
    return [roc_auc_score(y[fold == k], s[fold == k]) for k in range(5)]


def blend(models: list[str] | None = None):
    d = p4()
    if models is None:
        cats = [m for m in ["cat", "cat_catid"] if m in d]
        best_cat = max(cats, key=lambda m: d[m]["seed_mean"]) if cats else None
        models = [m for m in ["lgbm", "xgb", best_cat, "rf"] if m and m in d]
    missing = [str(MODELS / f"{d[m]['exp']}{suf}") for m in models for suf in ("_oof.parquet", "_test.parquet")
               if not (MODELS / f"{d[m]['exp']}{suf}").exists()]
    if missing:
        raise FileNotFoundError(f"Missing model artifacts for blend: {missing}")
    folds = load_folds()
    dev = folds.filter(dev_mask(folds)).select("uid", "y", *[f"fold_s{s}" for s in SEEDS])
    oof = {m: dev.select("uid").join(pl.read_parquet(MODELS / f"{d[m]['exp']}_oof.parquet"), on="uid", how="left") for m in models}
    y = dev["y"].to_numpy()
    R = {s: {m: _rank(oof[m][f"oof_s{s}"].to_numpy()) for m in models} for s in SEEDS}
    single = {m: [roc_auc_score(y, R[s][m]) for s in SEEDS] for m in models}
    best_single = max(models, key=lambda m: single[m][0])          # chosen on seed 42 only
    # grid over weights (step 0.1, sum 1), selected on seed 42
    grid = [w for w in itertools.product(range(11), repeat=len(models)) if sum(w) == 10]
    score = lambda w, s: roc_auc_score(y, sum(wi / 10 * R[s][m] for wi, m in zip(w, models)))
    s42 = sorted(((score(w, 42), w) for w in grid), reverse=True)
    w_best = s42[0][1]
    weights = {m: wi / 10 for wi, m in zip(w_best, models)}
    blend_s = {s: sum(weights[m] * R[s][m] for m in models) for s in SEEDS}
    res = {"models": models, "exps": {m: d[m]["exp"] for m in models}, "single_auc_by_seed": single,
           "best_single": best_single, "weights": weights, "top5_s42": [(round(a, 6), w) for a, w in s42[:5]],
           "blend_auc_by_seed": {str(s): roc_auc_score(y, blend_s[s]) for s in SEEDS}}
    # paired test: blend vs best single, 15 fold deltas
    diffs = []
    for s in SEEDS:
        f = dev[f"fold_s{s}"].to_numpy()
        diffs += list(np.array(fold_aucs(y, blend_s[s], f)) - np.array(fold_aucs(y, R[s][best_single], f)))
    diffs = np.array(diffs)
    t = float(diffs.mean() / (diffs.std(ddof=1) / np.sqrt(len(diffs))))
    res["paired_vs_best_single"] = {"mean_delta": float(diffs.mean()), "t": t, "pos": int((diffs > 0).sum()), "n": 15,
                                    "delta_s7_s2024_only": float(diffs[5:].mean()),
                                    "passed": bool(diffs.mean() > 0 and t > 2 and (diffs > 0).sum() >= 11)}
    # LR stacking on logits of the base OOFs, CV over the same folds
    from sklearn.linear_model import LogisticRegression
    stack = {}
    for s in SEEDS:
        f = dev[f"fold_s{s}"].to_numpy()
        Z = np.column_stack([np.log(np.clip(oof[m][f"oof_s{s}"].to_numpy(), 1e-6, 1 - 1e-6) /
                                    (1 - np.clip(oof[m][f"oof_s{s}"].to_numpy(), 1e-6, 1 - 1e-6))) for m in models])
        o = np.zeros(len(y))
        for k in range(5):
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z[f != k], y[f != k])
            o[f == k] = lr.predict_proba(Z[f == k])[:, 1]
        stack[str(s)] = roc_auc_score(y, o)
    res["lr_stacking_auc_by_seed"] = stack
    res["lr_stacking_beats_rank_avg"] = bool(np.mean(list(stack.values())) > np.mean(list(res["blend_auc_by_seed"].values())))
    # test predictions: rank-average of each model's (3-seed x 5-fold averaged) test scores
    test = None
    for m in models:
        t_ = pl.read_parquet(MODELS / f"{d[m]['exp']}_test.parquet").sort("uid")
        test = t_.select("uid").with_columns(pl.lit(0.0).alias("score")) if test is None else test
        test = test.with_columns((pl.col("score") + weights[m] * pl.Series(_rank(t_["score"].to_numpy()))).alias("score"))
    test = test.with_columns(pl.Series("score", _rank(test["score"].to_numpy())))
    exp = "A_d_p4_blend"
    test.write_parquet(MODELS / f"{exp}_test.parquet")
    dev.select("uid").with_columns(*[pl.Series(f"oof_s{s}", blend_s[s]) for s in SEEDS],
                                   pl.Series("oof", blend_s[42])).write_parquet(MODELS / f"{exp}_oof.parquet")
    fa = fold_aucs(y, blend_s[42], dev["fold_s42"].to_numpy())
    log_experiment(dict(exp_id=exp, track="A", change=f"rank-average blend of {models}, weights {weights} (chosen on s42 OOF)",
                        model="rank-average blend", cv="dev-only 5fold seeds [42, 7, 2024]",
                        oof_auc=res["blend_auc_by_seed"]["42"], fold_std=float(np.std(fa)), fold_aucs=fa,
                        oof_auc_seeds=[res["blend_auc_by_seed"][str(s)] for s in SEEDS],
                        decision="accept" if res["paired_vs_best_single"]["passed"] else "reject_paired",
                        paired_ref=d[best_single]["exp"], paired_mean_delta=res["paired_vs_best_single"]["mean_delta"],
                        paired_t=t, paired_pos=f"{res['paired_vs_best_single']['pos']}/15",
                        notes=f"weights={weights}; LR stacking AUC by seed={stack}"))
    (ROOT / "reports" / f"{exp}.json").write_text(json.dumps(res, indent=1, default=str))
    (ROOT / "reports" / "experiments" / f"{exp}.json").write_text(json.dumps(
        {"exp_id": exp, "oof_auc": res["blend_auc_by_seed"]["42"], "oof_mean": float(blend_s[42].mean()),
         "oof_auc_seeds": [res["blend_auc_by_seed"][str(s)] for s in SEEDS], "weights": weights}, indent=1))
    d["blend"] = {"exp": exp, "weights": weights, "result": res}
    save_p4(d)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "confirm_lgbm":
        confirm_lgbm()
    elif cmd == "retest":
        retest()
    elif cmd == "final":
        study = None
        if "--study" in sys.argv:
            idx = sys.argv.index("--study")
            if idx + 1 >= len(sys.argv):
                raise ValueError("--study requires a study name")
            study = sys.argv[idx + 1]
        tag = None
        if "--tag" in sys.argv:
            idx = sys.argv.index("--tag")
            if idx + 1 >= len(sys.argv):
                raise ValueError("--tag requires a tag name")
            tag = sys.argv[idx + 1]
        final_model(sys.argv[2], catid="--catid" in sys.argv, study=study, tag=tag)
    elif cmd == "blend":
        blend(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    elif cmd == "diagnose":
        from src.diagnose import main
        main()
