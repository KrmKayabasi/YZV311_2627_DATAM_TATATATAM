"""Shared helpers for feature families.

Leave-one-user-out (LOO) global statistics
------------------------------------------
Every id-level statistic (sku / url / category / query) is computed over ALL users in the
events (train ∪ test, label-free) and then, for each (user, id) pair, the user's OWN
contribution is subtracted, so a user's feature never contains their own behaviour echoed back
through the id statistic. Rates are smoothed towards a global prior with m pseudo-observations:

    rate_loo(u, id) = (K_id - k_u,id + m * p0) / (N_id - n_u,id + m)

where K/N are the global numerator/denominator and k/n the user's own counts for that id.
"""
from __future__ import annotations

import polars as pl

from src.io import CFG

WINS: list[int] = CFG["windows"]                     # [1, 2, 3, 4, 7, 14, 28, 56, 140]
SHORT_WINS = [w for w in WINS if w < 140]            # 140 = everything (often already in base)
EPS = 1e-6


def loo_count(pairs: pl.DataFrame, key: str, name: str) -> pl.DataFrame:
    """pairs: distinct (uid, key). Returns (uid, key, name) = #OTHER users with that key."""
    pairs = pairs.select("uid", key).unique()
    n = pairs.group_by(key).agg(pl.len().alias("_n"))
    return pairs.join(n, on=key).select("uid", key, (pl.col("_n") - 1).cast(pl.Int32).alias(name))


def loo_rate(df: pl.DataFrame, key: str, num: str, den: str, name: str, m: float = 20.0,
             prior: float | None = None) -> pl.DataFrame:
    """df: per (uid, key) user-level numerator/denominator. Returns (uid, key, name) LOO-smoothed rate."""
    tot = df.group_by(key).agg(pl.col(num).sum().alias("_K"), pl.col(den).sum().alias("_N"))
    p0 = prior if prior is not None else float(df[num].sum() / max(df[den].sum(), 1))
    return (df.join(tot, on=key)
            .select("uid", key, ((pl.col("_K") - pl.col(num) + m * p0) / (pl.col("_N") - pl.col(den) + m))
                    .cast(pl.Float32).alias(name),
                    (pl.col("_N") - pl.col(den)).cast(pl.Int32).alias(f"{name}_n")))


def win_counts(df: pl.DataFrame, prefix: str, wins: list[int], what: dict[str, pl.Expr]) -> list[pl.Expr]:
    """For each window w and each (suffix -> expr evaluated on rows with dbt <= w)."""
    out = []
    for w in wins:
        sel = pl.col("dbt") <= w
        for suf, ex in what.items():
            out.append(ex(sel).alias(f"{prefix}_{suf}_w{w}"))
    return out


def decay(half_life: float) -> pl.Expr:
    """Weight of an event dbt days before the cutoff (dbt = 1 -> 1.0)."""
    return (0.5 ** ((pl.col("dbt") - 1) / half_life)).cast(pl.Float64)


def rate_ratio(a: pl.Expr, da: int, b: pl.Expr, db: int) -> pl.Expr:
    """Daily rate in a window of da days vs daily rate in a window of db days (smoothed)."""
    return ((a / da + 0.01) / (b / db + 0.01)).cast(pl.Float32)


def gap_stats(days: pl.DataFrame, prefix: str, rec_col: str | None = None) -> pl.DataFrame:
    """days: distinct (uid, dbt) active days. Gap statistics between consecutive days."""
    g = (days.select("uid", "dbt").unique().sort(["uid", "dbt"], descending=[False, True])
         .with_columns((pl.col("dbt").shift(1).over("uid") - pl.col("dbt")).alias("gap")))
    agg = g.group_by("uid").agg(
        pl.col("gap").drop_nulls().mean().cast(pl.Float32).alias(f"{prefix}_gap_mean"),
        pl.col("gap").drop_nulls().median().cast(pl.Float32).alias(f"{prefix}_gap_med"),
        pl.col("gap").drop_nulls().std().cast(pl.Float32).alias(f"{prefix}_gap_std"),
        pl.col("gap").drop_nulls().min().cast(pl.Float32).alias(f"{prefix}_gap_min"),
        pl.col("gap").drop_nulls().max().cast(pl.Float32).alias(f"{prefix}_gap_max"),
        pl.col("gap").drop_nulls().last().cast(pl.Float32).alias(f"{prefix}_gap_last"),
        pl.col("dbt").min().alias("_rec"),
        pl.col("dbt").sort().get(1, null_on_oob=True).cast(pl.Float32).alias(f"{prefix}_rec2"),
    )
    return agg.with_columns(
        (pl.col(f"{prefix}_gap_std") / pl.col(f"{prefix}_gap_mean")).cast(pl.Float32).alias(f"{prefix}_gap_cv"),
        (pl.col("_rec") / pl.col(f"{prefix}_gap_med")).cast(pl.Float32).alias(f"{prefix}_overdue_med"),
        (pl.col("_rec") / pl.col(f"{prefix}_gap_mean")).cast(pl.Float32).alias(f"{prefix}_overdue_mean"),
        (pl.col("_rec") - pl.col(f"{prefix}_gap_med")).cast(pl.Float32).alias(f"{prefix}_rec_minus_gap"),
    ).drop("_rec")


def finish(users: pl.DataFrame, parts: list[pl.DataFrame], zero_fill: list[str] | None = None) -> pl.DataFrame:
    """Left-join parts onto the user list; fill listed count columns with 0; sort by uid."""
    out = users
    for p in parts:
        out = out.join(p, on="uid", how="left")
    if zero_fill:
        out = out.with_columns([pl.col(c).fill_null(0) for c in zero_fill if c in out.columns])
    floats = [c for c, t in out.schema.items() if t == pl.Float64]
    out = out.with_columns([pl.col(c).cast(pl.Float32) for c in floats])
    return out.sort("uid")
