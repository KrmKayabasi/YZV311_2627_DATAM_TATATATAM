"""Historical stacking score (`hist_model_score`) — TRACK B ONLY.

Self-supervised "generic 14-day purchase propensity": for snapshot cutoffs
c_k = cutoff - 14 - 7k (k = 0..N_SNAP-1) the core families in DEPENDS are recomputed AS OF c_k
(same code, Source(c_k)), labelled with ">= 1 purchase day in [c_k, c_k + 14)" (always before
the cutoff), stacked over all users with an event before c_k, and a LightGBM is trained on them.
It is then applied to the same families as of the cutoff. No competition label is used.
"""
from __future__ import annotations

from datetime import timedelta

import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.common import finish
from src.io import Source

VARIANTS = (None,)
DEPENDS = ["base", "visit"]      # core families recomputed at each snapshot
N_SNAP = 6
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, n_jobs=10, verbose=-1, seed=0,
              deterministic=True, force_row_wise=True)
N_ROUNDS = 400


def _features(s: Source) -> pl.DataFrame:
    from src.features import module
    out = None
    for name in DEPENDS:
        f = module(name).compute(s, None)
        out = f if out is None else out.join(f, on="uid", how="left")
    return out


def compute(src: Source, variant=None) -> pl.DataFrame:
    buy = src.load("buy_dd").select("uid", "date").unique()
    stack = []
    for k in range(N_SNAP):
        c = src.cutoff - timedelta(days=14 + 7 * k)
        f = _features(Source(c, src.interim)).filter(pl.col("any_rec").is_not_null())
        pos = buy.filter((pl.col("date") >= c) & (pl.col("date") < c + timedelta(days=14)))["uid"].unique()
        stack.append(f.with_columns(pl.col("uid").is_in(pos.implode()).cast(pl.Int8).alias("_y")))
    st = pl.concat(stack, how="vertical_relaxed")
    cols = [c for c in st.columns if c not in ("uid", "_y")]
    m = lgb.train(PARAMS, lgb.Dataset(st.select(cols).to_numpy().astype(np.float32), st["_y"].to_numpy()), N_ROUNDS)
    now = _features(src)
    score = m.predict(now.select(cols).to_numpy().astype(np.float32))
    out = now.select("uid").with_columns(pl.Series("hist_model_score", np.round(score, 7)).cast(pl.Float32))
    return finish(src.users(), [out])
