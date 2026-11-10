"""Campaign sensitivity (`promo_*`), label-free, relative to the Source cutoff.

Spike days (global): see spike_days(): weekday-adjusted log-volume residuals vs a centred
15-day rolling median (only days < cutoff), robust z >= Z. Distinct users (not rows) are used so
that duplicated purchase rows (logging artifact) do not create spikes. Consecutive spike days
form a spike period.

User features: shares of activity on spike days, activity in the last two spike periods,
first-seen-on-spike flag, spike vs non-spike intensity ratio, and — for users with exactly one
active day — the context of that day (spike, weekday, events, urls, url same-day buy/add rates).
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.features.common import finish
from src.features.visit import url_rates
from src.io import Source

VARIANTS = (None,)
DEPENDS = ["visit"]
P = "promo"
Z = 1.5
WIN = 15


def spike_days(src: Source) -> pl.DataFrame:
    """date, score, z, spike (bool), period (id of consecutive spike runs, null if not spike).

    For each series (distinct buyers / visitors / add-to-cart users per day, days < cutoff):
    residual = log(volume) - centred 15-day rolling median of log(volume) (window truncated at
    the cutoff), minus the series' mean residual for that weekday. score = mean residual of the
    three series; spike if the robust z-score (median / 1.4826 MAD) >= Z.
    """
    series = [src.load(t).group_by("date").agg(pl.col("uid").n_unique().alias(t)) for t in ["buy_dd", "visit", "add_dd"]]
    g = series[0].join(series[1], on="date", how="full", coalesce=True).join(series[2], on="date", how="full", coalesce=True) \
        .sort("date").fill_null(0)
    wd = g["date"].dt.weekday().to_numpy()
    res = []
    for t in ["buy_dd", "visit", "add_dd"]:
        lv = np.log(g[t].to_numpy().astype(np.float64) + 1.0)
        med = pl.Series(lv).rolling_median(WIN, center=True, min_samples=5).to_numpy()
        r = lv - med
        wmean = np.array([np.nanmean(r[wd == w]) if np.isfinite(r[wd == w]).any() else 0.0 for w in range(1, 8)])
        res.append(r - wmean[wd - 1])
    score = np.nanmean(np.vstack(res), axis=0)
    m = np.nanmedian(score)
    z = (score - m) / (1.4826 * np.nanmedian(np.abs(score - m)))
    g = g.with_columns(pl.Series("score", score), pl.Series("z", z), pl.Series("spike", np.nan_to_num(z) >= Z))
    run = (g["spike"].cast(pl.Int32).diff().fill_null(g["spike"].cast(pl.Int32)[0]) == 1).cum_sum()
    return g.with_columns(pl.when(pl.col("spike")).then(run).otherwise(None).alias("period"))


def compute(src: Source, variant=None) -> pl.DataFrame:
    users = src.users()
    sp = spike_days(src).select("date", "spike", "period")
    n_periods = sp["period"].max() or 0
    last2 = [n_periods, n_periods - 1]
    parts = []
    for t in ["buy_dd", "add", "remove", "search", "visit"]:
        df = src.load(t)
        w = pl.col("cnt") if t == "visit" else pl.lit(1)
        parts.append(df.select("uid", "date", w.cast(pl.Int64).alias("n"), pl.lit(t).alias("t")))
    ev = pl.concat(parts).join(sp, on="date", how="left").with_columns(pl.col("spike").fill_null(False))
    day = ev.group_by("uid", "date").agg(pl.col("n").sum().alias("n"), pl.col("spike").first(),
                                         pl.col("period").first(), (pl.col("t") == "buy_dd").any().alias("buy"))
    first = day.sort("uid", "date").group_by("uid", maintain_order=True).first()
    n_sp_total = int(sp["spike"].sum())
    n_days_total = sp.height
    sh = ev.group_by("uid").agg(
        (pl.col("n").filter((pl.col("t") == "visit") & pl.col("spike")).sum() /
         pl.col("n").filter(pl.col("t") == "visit").sum()).alias(f"{P}_visit_share"),
        (pl.col("n").filter((pl.col("t") == "add") & pl.col("spike")).sum() /
         pl.col("n").filter(pl.col("t") == "add").sum()).alias(f"{P}_add_share"),
        *[pl.col("n").filter(pl.col("period") == k).sum().alias(f"{P}_ev_last{i + 1}") for i, k in enumerate(last2)],
        *[pl.col("n").filter((pl.col("period") == k) & (pl.col("t") == "buy_dd")).sum().alias(f"{P}_buy_last{i + 1}")
          for i, k in enumerate(last2)],
        *[pl.col("n").filter((pl.col("period") == k) & (pl.col("t") == "add")).sum().alias(f"{P}_add_last{i + 1}")
          for i, k in enumerate(last2)])
    dd = day.group_by("uid").agg(
        pl.col("spike").mean().alias(f"{P}_day_share"),
        pl.col("spike").filter(pl.col("buy")).mean().alias(f"{P}_buyday_share"),
        pl.col("n").filter(pl.col("spike")).sum().alias("_ns"), pl.col("n").filter(~pl.col("spike")).sum().alias("_nn"))
    # intensity ratio: events per spike day vs per non-spike day, over the user's lifetime (since first seen)
    life = first.select("uid", pl.col("date").alias("f"), pl.col("spike").cast(pl.Int8).alias(f"{P}_first_seen_spike"))
    cum = sp.sort("date").with_columns(pl.col("spike").cast(pl.Int32).cum_sum().alias("csp"),
                                       pl.int_range(1, pl.len() + 1).alias("cday"))
    life = life.join(cum.select(pl.col("date").alias("f"), "csp", "cday"), on="f", how="left").with_columns(
        (n_sp_total - pl.col("csp") + pl.col(f"{P}_first_seen_spike")).alias("_sp_days"),
        (n_days_total - pl.col("cday") + 1).alias("_life"))
    dd = dd.join(life.select("uid", f"{P}_first_seen_spike", "_sp_days", "_life"), on="uid", how="left").with_columns(
        (((pl.col("_ns") + 0.5) / (pl.col("_sp_days") + 1)) /
         ((pl.col("_nn") + 0.5) / (pl.col("_life") - pl.col("_sp_days") + 1))).alias(f"{P}_intensity_ratio")
    ).drop("_ns", "_nn", "_sp_days", "_life")

    # single-active-day users: context of that day
    nd = day.group_by("uid").agg(pl.len().alias("_nd"), pl.col("date").first().alias("d"),
                                 pl.col("spike").first().alias("sp"), pl.col("n").first().alias("ev"))
    one = nd.filter(pl.col("_nd") == 1)
    v = src.load("visit").select("uid", "url", "date")
    ur = url_rates(src).select("uid", "url", "buyday", "addday")
    vday = v.join(one.select("uid", "d"), on="uid").filter(pl.col("date") == pl.col("d")).join(ur, on=["uid", "url"], how="left") \
        .sort("uid", "url").group_by("uid").agg(pl.col("url").n_unique().alias(f"{P}_one_urls"),
                                                 pl.col("buyday").max().alias(f"{P}_one_url_buyday_max"),
                                                 pl.col("buyday").mean().alias(f"{P}_one_url_buyday_mean"),
                                                 pl.col("addday").max().alias(f"{P}_one_url_addday_max"),
                                                 pl.col("addday").mean().alias(f"{P}_one_url_addday_mean"))
    one = one.select("uid", pl.col("sp").cast(pl.Int8).alias(f"{P}_one_spike"),
                     pl.col("d").dt.weekday().alias(f"{P}_one_weekday"), pl.col("ev").alias(f"{P}_one_events"),
                     (pl.col("d") - pl.lit(src.cutoff)).dt.total_days().neg().alias(f"{P}_one_dbt")).join(vday, on="uid", how="left")
    zero = [f"{P}_{k}_last{i}" for k in ("ev", "buy", "add") for i in (1, 2)]
    return finish(users, [sh, dd, one], zero_fill=zero)
