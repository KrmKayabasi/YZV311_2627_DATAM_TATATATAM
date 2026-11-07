"""Final evaluation and refit (AGENTS 4.1 / 6.3). The ONLY module allowed to touch holdout users.

1. holdout_eval(exp_id, ...): train the chosen configuration on ALL dev users (inner 10% split for
   early stopping), score the 20% holdout ONCE. A second call for any configuration is refused
   unless force=True is passed deliberately (and is then recorded as such).
2. fit_full_predict(...): retrain the chosen configuration on ALL labelled users (dev + holdout)
   with a fixed number of rounds = mean CV best iteration x 1.1 (no early stopping possible),
   averaged over seeds, and return test scores for the submission.
"""
from __future__ import annotations

import json
from datetime import datetime

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from src.build_features import Spec, load_matrix
from src.cv import SEEDS, dev_mask
from src.io import ROOT
from src.train import LGB_PARAMS, lgb_fit_predict, segment_aucs

USED = ROOT / "experiments" / "holdout_used.json"


def holdout_eval(exp_id: str, specs: list[Spec], track: str, params: dict | None = None,
                 drop: list[str] | None = None, seed: int = 42, force: bool = False) -> dict:
    used = json.loads(USED.read_text()) if USED.exists() else []
    if used and not force:
        raise RuntimeError(f"holdout already scored ({[u['exp_id'] for u in used]}); it is scored once, at the end")
    tr, _, cols = load_matrix(specs, track, drop=drop)
    dev, ho = tr.filter(dev_mask(tr)), tr.filter(~dev_mask(tr))
    X, y = dev.select(cols).to_numpy().astype(np.float32), dev["y"].to_numpy()
    Xh, yh = ho.select(cols).to_numpy().astype(np.float32), ho["y"].to_numpy()
    p, _, info = lgb_fit_predict(seed, params)(X, y, Xh, yh, [])
    res = {"exp_id": exp_id, "holdout_auc": float(roc_auc_score(yh, p)), "best_iter": info["best_iter"],
           "segments": segment_aucs(ho.select("uid"), yh, p), "time": datetime.now().isoformat(timespec="seconds"),
           "forced": force, "specs": specs}
    used.append(res)
    USED.write_text(json.dumps(used, indent=1, default=str))
    return res


def fit_full_predict(specs: list[Spec], track: str, n_rounds: int, params: dict | None = None,
                     drop: list[str] | None = None, seeds=tuple(SEEDS)) -> pl.DataFrame:
    tr, te, cols = load_matrix(specs, track, drop=drop)   # all labelled users
    X, y = tr.select(cols).to_numpy().astype(np.float32), tr["y"].to_numpy()
    Xt = te.select(cols).to_numpy().astype(np.float32)
    pred = np.zeros(len(te))
    for s in seeds:
        m = lgb.train({**LGB_PARAMS, **(params or {}), "seed": s}, lgb.Dataset(X, y), num_boost_round=n_rounds)
        pred += m.predict(Xt) / len(seeds)
    return te.select("uid").with_columns(pl.Series("score", pred))
