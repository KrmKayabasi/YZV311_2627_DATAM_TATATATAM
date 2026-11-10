"""Probabilistic customer model (`btyd_*`): BG/NBD (Fader, Hardie & Lee 2005), fit by MLE.

Fit at the cutoff on ALL buyers (train ∪ test, label-free), time unit = days, on distinct
purchase days (dedup; same-day repeats are not separate transactions):
    x   = # repeat purchase days (distinct days - 1)
    t_x = days between first and last purchase day
    T   = days between first purchase day and the cutoff
Features (NaN for users without purchases): P(alive), E[# purchase days in next 7 / 14 days],
plus the fitted conditional expectation scaled by the 14-day horizon.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import optimize, special

from src.features.common import finish
from src.io import Source

VARIANTS = (None,)
P = "btyd"


def _ll(params, x, tx, T, w):
    r, alpha, a, b = np.exp(params)
    lb = special.betaln(a, b)
    A1 = special.gammaln(r + x) - special.gammaln(r) + r * np.log(alpha)
    t1 = special.betaln(a, b + x) - lb - (r + x) * np.log(alpha + T)
    xm = np.maximum(x, 1)
    t2 = np.where(x > 0, special.betaln(a + 1, b + xm - 1) - lb - (r + x) * np.log(alpha + tx), -np.inf)
    return -(w * (A1 + np.logaddexp(t1, t2))).sum()


def fit(x, tx, T, w) -> np.ndarray:
    res = optimize.minimize(_ll, np.log([0.5, 10.0, 1.5, 3.0]), args=(x, tx, T, w), method="L-BFGS-B",
                            bounds=[(-8, 6), (-8, 10), (np.log(1.0001), 6), (-8, 8)],
                            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-9})
    return np.exp(res.x)


def p_alive(p, x, tx, T):
    r, alpha, a, b = p
    xm = np.maximum(x, 1)
    odds = np.where(x > 0, a / (b + xm - 1) * ((alpha + T) / (alpha + tx)) ** (r + x), 0.0)
    return 1 / (1 + odds)


def expected(p, t, x, tx, T):
    r, alpha, a, b = p
    xm = np.maximum(x, 1)
    z = t / (alpha + T + t)
    hyp = special.hyp2f1(r + x, b + x, a + b + x - 1, z)
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)
    den = 1 + np.where(x > 0, a / (b + xm - 1) * ((alpha + T) / (alpha + tx)) ** (r + x), 0.0)
    return num / den


def compute(src: Source, variant=None) -> pl.DataFrame:
    d = src.load("buy_dd").group_by("uid").agg(
        pl.col("date").n_unique().alias("n"), pl.col("dbt").max().alias("f"), pl.col("dbt").min().alias("l"))
    d = d.with_columns((pl.col("n") - 1).alias("x"), (pl.col("f") - pl.col("l")).alias("tx"),
                       pl.col("f").alias("T")).sort("uid")
    g = d.group_by("x", "tx", "T").agg(pl.len().alias("w")).sort("x", "tx", "T")
    to = lambda c, df: df[c].to_numpy().astype(np.float64)
    p = fit(to("x", g), to("tx", g), to("T", g), to("w", g))
    x, tx, T = to("x", d), to("tx", d), to("T", d)
    out = d.select("uid").with_columns(
        pl.Series(f"{P}_palive", p_alive(p, x, tx, T)).cast(pl.Float32),
        pl.Series(f"{P}_exp7", expected(p, 7.0, x, tx, T)).cast(pl.Float32),
        pl.Series(f"{P}_exp14", expected(p, 14.0, x, tx, T)).cast(pl.Float32))
    return finish(src.users(), [out])
