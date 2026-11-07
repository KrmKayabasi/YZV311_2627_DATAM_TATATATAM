"""Purchase RFM (`buy_*` -> prefixed `b_` to avoid clashing with base) as of the cutoff.

Variants: "raw" (all rows) or "dd" (same-day repeats removed). Gap statistics use distinct
purchase days and are identical in both variants.
"""
from __future__ import annotations

import polars as pl

from src.features.common import SHORT_WINS, finish, gap_stats
from src.io import Source

VARIANTS = ("raw", "dd")
P = "b"


def compute(src: Source, variant: str = "raw") -> pl.DataFrame:
    b = src.load("buy_dd" if variant == "dd" else "buy").join(
        src.load("products").select("sku", "cat", "price"), on="sku", how="left")
    users = src.users()
    win = b.group_by("uid").agg(
        [(pl.col("dbt") <= w).sum().alias(f"{P}_n_w{w}") for w in SHORT_WINS]
        + [pl.col("date").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_days_w{w}") for w in SHORT_WINS if w >= 7]
        + [pl.col("sku").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_skus_w{w}") for w in [7, 28]]
        + [pl.col("cat").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_cats_w{w}") for w in [7, 28, 140]]
        + [pl.col("price").filter(pl.col("dbt") <= w).sum().alias(f"{P}_price_sum_w{w}") for w in [7, 28, 140]]
        + [pl.col("price").filter(pl.col("dbt") <= w).max().alias(f"{P}_price_max_w{w}") for w in [28, 140]]
        + [pl.col("price").std().alias(f"{P}_price_std"), pl.col("price").min().alias(f"{P}_price_min")])
    day = b.group_by("uid", "dbt").agg(pl.len().alias("n"), pl.col("price").sum().alias("ps"))
    d = day.group_by("uid").agg(
        pl.col("n").mean().alias(f"{P}_items_per_day"), pl.col("n").max().alias(f"{P}_items_max_day"),
        pl.col("n").sort_by("dbt").first().alias(f"{P}_items_last_day"),
        pl.col("ps").sort_by("dbt").first().alias(f"{P}_price_last_day"),
        pl.len().alias("_days"), pl.col("dbt").max().alias("_first"), pl.col("dbt").min().alias("_last"))
    d = d.with_columns(
        (pl.col("_first") - pl.col("_last")).alias(f"{P}_span"),
        (pl.col("_days") / pl.col("_first") * 30).alias(f"{P}_days_per_30d"),
    ).drop("_days", "_first", "_last")
    gaps = gap_stats(day.select("uid", "dbt"), P)
    # repeat purchases: rows on skus already bought on an EARLIER day
    first_day = b.group_by("uid", "sku").agg(pl.col("dbt").max().alias("fd"))
    rep = (b.join(first_day, on=["uid", "sku"]).group_by("uid").agg(
        (pl.col("dbt") < pl.col("fd")).mean().alias(f"{P}_repeat_sku_share"),
        pl.col("sku").filter(pl.col("dbt") < pl.col("fd")).n_unique().alias(f"{P}_repeat_skus")))
    rec = b.group_by("cat", "uid").agg(pl.len().alias("n")).sort("uid", "n", "cat", descending=[False, True, False]) \
        .group_by("uid", maintain_order=True).agg((pl.col("n").first() / pl.col("n").sum()).alias(f"{P}_top_cat_share"))
    zero = [c for c in win.columns if c.startswith(f"{P}_n_") or c.startswith(f"{P}_days_") or "_skus_" in c
            or "_cats_" in c or "_price_sum_" in c] + [f"{P}_repeat_skus"]
    return finish(users, [win, d, gaps, rep, rec], zero_fill=zero)
