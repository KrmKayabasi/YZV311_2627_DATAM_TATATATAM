"""Historical self-supervised targets (`hist_*`) — TRACK B ONLY.

Everything is built inside the historical period, relative to the Source cutoff (T0 in
production, earlier in leakage tests). Historical cutoffs c_k = cutoff - 14 - 7k (k = 0..14;
at T0: 2022-10-27 ... 2022-07-21); the self-supervised label of (user, c) = >= 1 purchase day
(dedup) in [c, c+14), which always ends before the cutoff.

- hist_user_*: per user, over the cutoffs at which the user already had an event (< c): the share
  followed by a purchase, its count, a recency-weighted rate, and the most recent window's result.
- hist_url_*: per url, among OTHER users' visit-days d, the share followed by a purchase in
  (d, d+14] (d+14 < cutoff); LOO + smoothed; aggregated over the user's urls of the last 7/28 days.
- hist_q_*: the same for search codes (non-default).
"""
from __future__ import annotations

from datetime import timedelta

import polars as pl

from src.features.common import finish, loo_rate
from src.io import Source

VARIANTS = (None,)
P = "hist"
N_CUTS = 15


def cutoffs(src: Source) -> list:
    return [src.cutoff - timedelta(days=14 + 7 * k) for k in range(N_CUTS)]


def _fwd_rate(ev: pl.DataFrame, key: str, buy_dates: pl.DataFrame, cutoff, name: str) -> pl.DataFrame:
    """ev: (uid, key, date) distinct. Label of a (uid, key, d): user buys in (d, d+14]; only d+14 < cutoff."""
    e = ev.filter(pl.col("date") + pl.duration(days=14) < pl.lit(cutoff))
    # next purchase date strictly after d, via asof join on sorted dates
    bd = buy_dates.sort("uid", "date").rename({"date": "bdate"})
    e = e.sort("uid", "date").join_asof(bd, left_on="date", right_on="bdate", by="uid", strategy="forward",
                                         allow_exact_matches=False)
    e = e.with_columns(((pl.col("bdate") - pl.col("date")).dt.total_days() <= 14).fill_null(False).cast(pl.Int32).alias("k"))
    per = e.group_by("uid", key).agg(pl.col("k").sum().alias("k"), pl.len().alias("n"))
    return loo_rate(per, key, "k", "n", name, m=20.0)


def compute(src: Source, variant=None) -> pl.DataFrame:
    users = src.users()
    buy = src.load("buy_dd").select("uid", "date").unique()
    first = pl.concat([src.load(t).select("uid", "date") for t in ["buy", "add", "remove", "search", "visit"]]) \
        .group_by("uid").agg(pl.col("date").min().alias("first"))

    # --- user historical rate
    rows = []
    for k, c in enumerate(cutoffs(src)):
        elig = first.filter(pl.col("first") < c).select("uid")
        pos = buy.filter((pl.col("date") >= c) & (pl.col("date") < c + timedelta(days=14)))["uid"].unique()
        rows.append(elig.with_columns(pl.col("uid").is_in(pos.implode()).cast(pl.Int32).alias("y"), pl.lit(k).alias("k")))
    h = pl.concat(rows).sort("uid", "k")
    uf = h.group_by("uid").agg(
        pl.col("y").mean().alias(f"{P}_user_rate"), pl.len().alias(f"{P}_user_windows"), pl.col("y").sum().alias(f"{P}_user_pos"),
        ((pl.col("y") * 0.8 ** pl.col("k")).sum() / (0.8 ** pl.col("k")).sum()).alias(f"{P}_user_rate_decay"),
        pl.col("y").filter(pl.col("k") == 0).first().alias(f"{P}_user_last_window"),
        pl.col("y").filter(pl.col("k") <= 3).mean().alias(f"{P}_user_rate_last4"))

    # --- url forward-purchase rate
    v = src.load("visit")
    vu = v.select("uid", "url", "date").unique()
    ru = _fwd_rate(vu, "url", buy, src.cutoff, "r")
    last = v.group_by("uid", "url").agg(pl.col("dbt").min().alias("last"))
    u = last.join(ru.select("uid", "url", "r"), on=["uid", "url"], how="left").sort("uid", "url")
    urlf = u.group_by("uid").agg(
        pl.col("r").filter(pl.col("last") <= 7).max().alias(f"{P}_url_max_w7"),
        pl.col("r").filter(pl.col("last") <= 7).mean().alias(f"{P}_url_mean_w7"),
        pl.col("r").filter(pl.col("last") <= 28).max().alias(f"{P}_url_max_w28"),
        pl.col("r").filter(pl.col("last") <= 28).mean().alias(f"{P}_url_mean_w28"),
        pl.col("r").mean().alias(f"{P}_url_mean"))

    # --- query-code forward-purchase rate (non-default codes)
    s = src.load("search")
    default = s["q_id"].value_counts().sort(["count", "q_id"], descending=[True, False])["q_id"][0]
    s = s.filter(pl.col("q_id") != default)
    rq = _fwd_rate(s.select("uid", "q_id", "date").unique(), "q_id", buy, src.cutoff, "r")
    ql = s.group_by("uid", "q_id").agg(pl.col("dbt").min().alias("last")).join(
        rq.select("uid", "q_id", "r"), on=["uid", "q_id"], how="left").sort("uid", "q_id")
    qf = ql.group_by("uid").agg(pl.col("r").filter(pl.col("last") <= 28).max().alias(f"{P}_q_max_w28"),
                                pl.col("r").mean().alias(f"{P}_q_mean"))
    return finish(users, [uf, urlf, qf], zero_fill=[f"{P}_user_windows", f"{P}_user_pos"])
