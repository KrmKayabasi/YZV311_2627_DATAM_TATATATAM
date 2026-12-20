"""Optuna tuning on the dev users, fold_s42, inner 10% early stopping (same protocol as CV).

    python -m src.tune lgbm --trials 80
    .venv-cb/bin/python -m src.tune cat --trials 80      # CatBoost needs the Python 3.14 env

Objective = dev OOF AUC over the 5 folds of fold_s42. TPE sampler (seed 42). A MedianPruner
(identical for every model) sees the running mean fold AUC after each fold and stops clearly
worse trials early; this saves time, not trials. Studies are stored in experiments/optuna/{name}.db
and resumed if interrupted. Search learning rate: LightGBM / XGBoost fixed at 0.05; CatBoost
searches its learning rate (as requested).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

from src.build_features import load_matrix
from src.cv import dev_mask, log_experiment
from src.io import ROOT
from src.models import make_fit_predict, resolved
from src.phase3 import state

OUT = ROOT / "experiments" / "optuna"          # tracked snapshot, updated when a run finishes
LIVE = ROOT / "experiments" / "optuna_live"    # git-ignored live storage (a checkout cannot replace it mid-run)
REP = ROOT / "reports" / "tuning"


def space(model: str, t: optuna.Trial) -> dict:
    if model == "lgbm":
        return dict(
            learning_rate=0.05,
            num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=t.suggest_int("min_child_samples", 20, 500, log=True),
            min_sum_hessian_in_leaf=t.suggest_float("min_sum_hessian_in_leaf", 1e-3, 10, log=True),
            feature_fraction=t.suggest_float("feature_fraction", 0.3, 1.0),
            bagging_fraction=t.suggest_float("bagging_fraction", 0.5, 1.0),
            lambda_l1=t.suggest_float("lambda_l1", 1e-3, 10, log=True),
            lambda_l2=t.suggest_float("lambda_l2", 1e-3, 10, log=True),
            max_depth=t.suggest_categorical("max_depth", [-1, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
            extra_trees=t.suggest_categorical("extra_trees", [False, True]),
            max_bin=t.suggest_categorical("max_bin", [63, 255]))
    if model == "xgb":
        grow = t.suggest_categorical("grow_policy", ["depthwise", "lossguide"])
        p = dict(eta=0.05, grow_policy=grow,
                 min_child_weight=t.suggest_float("min_child_weight", 1e-2, 100, log=True),
                 subsample=t.suggest_float("subsample", 0.5, 1.0),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
                 reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True),
                 gamma=t.suggest_float("gamma", 1e-4, 5, log=True),
                 max_bin=t.suggest_categorical("max_bin", [63, 255]))
        if grow == "depthwise":
            p["max_depth"] = t.suggest_int("max_depth", 3, 12)
        else:
            p["max_depth"] = 0
            p["max_leaves"] = t.suggest_int("max_leaves", 15, 255, log=True)
        return p
    if model == "cat":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.03, 0.15, log=True),
                    depth=t.suggest_int("depth", 4, 10),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 30, log=True),
                    border_count=t.suggest_categorical("border_count", [64, 128, 254]),
                    random_strength=t.suggest_float("random_strength", 1e-2, 10, log=True),
                    bagging_temperature=t.suggest_float("bagging_temperature", 0.0, 5.0))
    if model == "rf":
        return dict(n_estimators=300,
                    max_features=t.suggest_float("max_features", 0.05, 0.6),
                    min_samples_leaf=t.suggest_int("min_samples_leaf", 5, 500, log=True),
                    max_depth=t.suggest_categorical("max_depth", [None, 12, 16, 24]))
    raise ValueError(model)


def data(cat_cols=None):
    st = state()
    specs = [tuple(s) for s in st["specs"]]
    tr, _, cols = load_matrix(specs, "A", drop=st.get("drop"))
    tr = tr.filter(dev_mask(tr))
    X = tr.select(cols).to_numpy().astype(np.float32)
    return X, tr["y"].to_numpy(), tr["fold_s42"].to_numpy(), cols, specs


def tune(model: str, trials: int, name: str | None = None) -> dict:
    import shutil
    name = name or f"{model}"
    OUT.mkdir(parents=True, exist_ok=True)
    LIVE.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    if not (LIVE / f"{name}.db").exists() and (OUT / f"{name}.db").exists():
        shutil.copy(OUT / f"{name}.db", LIVE / f"{name}.db")
    X, y, fold, cols, specs = data()

    def objective(t: optuna.Trial) -> float:
        params = space(model, t)
        oof, aucs, iters = np.zeros(len(y)), [], []
        t0 = time.time()
        for k in range(5):
            tr, va = fold != k, fold == k
            p, _, info = make_fit_predict(model, 42, params)(X[tr], y[tr], X[va], y[va], [])
            oof[va] = p
            aucs.append(roc_auc_score(y[va], p))
            iters.append(int(info["best_iter"]))
            t.report(float(np.mean(aucs)), k)
            if k < 4 and t.should_prune():
                t.set_user_attr("sec", time.time() - t0)
                raise optuna.TrialPruned()
        t.set_user_attr("best_iters", iters)
        t.set_user_attr("fold_aucs", aucs)
        t.set_user_attr("sec", time.time() - t0)
        return float(roc_auc_score(y, oof))

    study = optuna.create_study(direction="maximize", study_name=name, storage=f"sqlite:///{LIVE / name}.db",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=42),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1))
    t0 = time.time()
    done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
    for t in study.trials:                     # trials interrupted by an external kill stay RUNNING
        if t.state == optuna.trial.TrialState.RUNNING:
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    if trials > done:
        study.optimize(objective, n_trials=trials - done)
    shutil.copy(LIVE / f"{name}.db", OUT / f"{name}.db")
    comp = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: -t.value)
    res = {"model": model, "study": name, "n_trials": len(study.trials),
           "n_complete": len(comp), "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
           "total_sec": float(sum(t.user_attrs.get("sec", 0) for t in study.trials)),
           "this_run_sec": time.time() - t0, "n_features": len(cols), "specs": specs,
           "top": [{"number": t.number, "value": t.value, "params": resolved(model, space(model, optuna.trial.FixedTrial(t.params))),
                    "best_iters": t.user_attrs.get("best_iters"), "sec": t.user_attrs.get("sec")} for t in comp[:5]]}
    (REP / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
    log_experiment(dict(exp_id=f"A_d_tune_{name}_n{len(study.trials)}", track="A",
                        change=f"Optuna TPE ({len(study.trials)} trials, {res['n_pruned']} pruned) for {model} on dev fold_s42",
                        n_features=len(cols), model=f"{model} tuning", cv="dev fold_s42 (search)", oof_auc=comp[0].value,
                        fold_aucs=comp[0].user_attrs.get("fold_aucs"), train_runtime_sec=round(res["total_sec"], 1),
                        notes=f"best params={json.dumps(comp[0].params)}"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--trials", type=int, default=80)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    r = tune(a.model, a.trials, a.name)
    print(json.dumps({k: v for k, v in r.items() if k != "top"}, indent=1), json.dumps(r["top"][:3], indent=1, default=str))
