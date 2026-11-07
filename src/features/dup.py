"""Same-day repeat features (`dup_*`): how often a user's (key, day) triples repeat.

Because event_date is truncated to the day, an "exact duplicate row" is a same-day repeat of the
same sku (buy/add/remove) or the same query code (search). Per table and user:
    dup_{t}_n      = rows - distinct (uid, key, day)          (extra rows)
    dup_{t}_share  = dup_n / rows                              (NaN if the user has no rows)
    dup_{t}_trip2  = share of the user's triples with multiplicity >= 2
"""
from __future__ import annotations

import polars as pl

from src.features.common import finish
from src.io import Source

VARIANTS = (None,)
KEYS = {"buy": "sku", "add": "sku", "remove": "sku", "search": "q_id"}


def compute(src: Source, variant=None) -> pl.DataFrame:
    parts, zero = [], []
    for t, key in KEYS.items():
        df = src.load(t)
        trip = df.group_by("uid", key, "date").agg(pl.len().alias("k"))
        a = trip.group_by("uid").agg(
            pl.col("k").sum().alias("_rows"), pl.len().alias("_trip"),
            (pl.col("k") >= 2).mean().cast(pl.Float32).alias(f"dup_{t}_trip2"))
        a = a.with_columns((pl.col("_rows") - pl.col("_trip")).alias(f"dup_{t}_n")).with_columns(
            (pl.col(f"dup_{t}_n") / pl.col("_rows")).cast(pl.Float32).alias(f"dup_{t}_share")).drop("_rows", "_trip")
        parts.append(a)
        zero.append(f"dup_{t}_n")
    out = finish(src.users(), parts, zero_fill=zero)
    tot = pl.sum_horizontal([pl.col(f"dup_{t}_n") for t in KEYS])
    return out.with_columns(tot.alias("dup_all_n"))
