"""Fold assignments, CV runner and the experiment log.

`data/folds.parquet` is generated ONCE and shared by every experiment (Track A and B):
    user_id, uid, y, fold_s42, fold_s7, fold_s2024 (0..4), holdout_val (bool, 20% stratified)
"""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.io import CFG, ROOT

FOLDS_PATH = ROOT / "data" / "folds.parquet"
LOG_PATH = CFG["paths"]["experiments"] / "log.csv"
SEEDS = CFG["cv"]["seeds"]
LOG_COLS = ["exp_id", "date", "track", "change", "n_features", "model", "cv", "oof_auc", "fold_std",
            "fold_aucs", "oof_auc_seeds", "holdout_auc", "auc_with_hist", "auc_no_hist", "lb_auc",
            "train_runtime_sec", "decision", "paired_ref", "paired_mean_delta", "paired_t", "paired_pos",
            "fold_std_delta", "notes"]


def make_folds(force: bool = False) -> pl.DataFrame:
    if FOLDS_PATH.exists() and not force:
        raise FileExistsError(f"{FOLDS_PATH} exists; folds are generated once. Use force=True deliberately.")
    from src.labels import load_labels
    lab = load_labels()  # train_labels.csv order
    y = lab["y"].to_numpy()
    out = lab.select("user_id", "uid", "y")
    for s in SEEDS:
        f = np.full(len(y), -1, dtype=np.int8)
        for k, (_, va) in enumerate(StratifiedKFold(CFG["cv"]["n_splits"], shuffle=True, random_state=s)
                                    .split(np.zeros(len(y)), y)):
            f[va] = k
        out = out.with_columns(pl.Series(f"fold_s{s}", f))
    _, va = train_test_split(np.arange(len(y)), test_size=CFG["cv"]["holdout_frac"], stratify=y,
                             random_state=CFG["cv"]["holdout_seed"])
    hv = np.zeros(len(y), dtype=bool)
    hv[va] = True
    out = out.with_columns(pl.Series("holdout_val", hv))
    FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(FOLDS_PATH)
    return out


def load_folds() -> pl.DataFrame:
    """All labelled users (dev + holdout). Only src.final may touch holdout rows."""
    return pl.read_parquet(FOLDS_PATH)


def dev_mask(folds: pl.DataFrame) -> pl.Series:
    """Development users = holdout_val == False. ALL CV, feature selection, tuning and early
    stopping happen on these users only, with the existing fold_s* assignments."""
    return ~folds["holdout_val"]


# ---------------------------------------------------------------- CV runner
FitPredict = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list], tuple[np.ndarray, list, dict]]
# fit_predict(X_tr, y_tr, X_va, y_va, [X_other, ...]) -> (pred_va, [pred_other, ...], info)


def run_cv(X: np.ndarray, y: np.ndarray, fold: np.ndarray, fit_predict: FitPredict,
           X_test: np.ndarray | None = None) -> dict:
    oof = np.zeros(len(y))
    test = np.zeros(len(X_test)) if X_test is not None else None
    aucs, infos = [], []
    K = int(fold.max()) + 1
    for k in range(K):
        tr, va = fold != k, fold == k
        others = [X_test] if X_test is not None else []
        p_va, p_oth, info = fit_predict(X[tr], y[tr], X[va], y[va], others)
        oof[va] = p_va
        aucs.append(roc_auc_score(y[va], p_va))
        infos.append(info)
        if X_test is not None:
            test += p_oth[0] / K
    return {"oof": oof, "test": test, "fold_aucs": aucs, "oof_auc": roc_auc_score(y, oof),
            "fold_std": float(np.std(aucs)), "infos": infos}


def run_holdout(X, y, holdout_val: np.ndarray, fit_predict: FitPredict) -> dict:
    tr, va = ~holdout_val, holdout_val
    p_va, _, info = fit_predict(X[tr], y[tr], X[va], y[va], [])
    return {"holdout_auc": roc_auc_score(y[va], p_va), "info": info}


# ---------------------------------------------------------------- log
def update_lb(exp_id: str, lb_auc: float) -> None:
    """Fill lb_auc of an existing row (the only in-place edit the log allows; AGENTS 6.4).
    Refuses to change an lb_auc that is already set."""
    with open(LOG_PATH) as f:
        rows = list(csv.DictReader(f))
    hit = [r for r in rows if r["exp_id"] == exp_id]
    if len(hit) != 1:
        raise KeyError(f"{exp_id}: {len(hit)} rows")
    if hit[0]["lb_auc"] not in ("", None):
        raise ValueError(f"{exp_id} already has lb_auc={hit[0]['lb_auc']}")
    hit[0]["lb_auc"] = f"{lb_auc:.5f}"
    tmp = LOG_PATH.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LOG_PATH)


def update_fields(exp_id: str, **fields) -> None:
    """Fill EMPTY fields of an existing row (decision bookkeeping). Never overwrites a value."""
    with open(LOG_PATH) as f:
        rows = list(csv.DictReader(f))
    hit = [r for r in rows if r["exp_id"] == exp_id]
    if len(hit) != 1:
        raise KeyError(f"{exp_id}: {len(hit)} rows")
    for k, v in fields.items():
        if hit[0].get(k) not in ("", None):
            raise ValueError(f"{exp_id}.{k} already set to {hit[0][k]}")
        hit[0][k] = v if isinstance(v, str) else f"{v:.6g}" if isinstance(v, float) else str(v)
    tmp = LOG_PATH.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(LOG_PATH)


def log_experiment(row: dict) -> None:
    """Append-only. Refuses to overwrite an existing exp_id."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = LOG_PATH.exists()
    if exists:
        with open(LOG_PATH) as f:
            ids = {r["exp_id"] for r in csv.DictReader(f)}
        if row["exp_id"] in ids:
            raise ValueError(f"exp_id {row['exp_id']} already logged")
    row = {**{c: "" for c in LOG_COLS}, "date": str(date.today()), **row}
    for c in ("fold_aucs", "oof_auc_seeds"):
        if isinstance(row[c], (list, tuple)):
            row[c] = json.dumps([round(float(a), 5) for a in row[c]])
    for c in ("oof_auc", "fold_std", "holdout_auc", "auc_with_hist", "auc_no_hist"):
        if isinstance(row[c], float):
            row[c] = round(row[c], 5)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if not exists:
            w.writeheader()
        w.writerow({c: row[c] for c in LOG_COLS})
