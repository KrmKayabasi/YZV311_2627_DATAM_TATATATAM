"""Page visits (`visit_*`) as of the cutoff. page_visit is pre-aggregated per (user, day, url), no duplicates.

URL-level global statistics (LOO + smoothing, all users, label-free):
- popularity: number of OTHER users who visited the url;
- same-day buy rate: among OTHER users' visit-days on the url, the share on which that user
  also bought something the same day (contemporaneous, no future window -> core, not hist_);
- same-day add rate: same with add-to-cart.
"""
from __future__ import annotations

import polars as pl

from src.features.common import SHORT_WINS, finish, gap_stats, loo_count, loo_rate, rate_ratio
from src.io import Source

VARIANTS = (None,)
P = "visit"


def compute(src: Source, variant=None) -> pl.DataFrame:
    v = src.load("visit")
    users = src.users()

    win = v.group_by("uid").agg(
        [pl.col("cnt").filter(pl.col("dbt") <= w).sum().alias(f"{P}_cnt_w{w}") for w in SHORT_WINS]
        + [pl.col("date").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_days_w{w}") for w in SHORT_WINS if w > 1]
        + [pl.col("url").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_urls_w{w}") for w in SHORT_WINS]
        + [pl.col("cnt").filter(pl.col("dbt").is_between(3, 30)).sum().alias("_c3_30"),
           pl.col("cnt").filter(pl.col("dbt").is_between(5, 32)).sum().alias("_c5_32"),
           pl.col("cnt").filter(pl.col("dbt").is_between(8, 35)).sum().alias("_c8_35"),
           pl.col("cnt").filter(pl.col("dbt").is_between(15, 56)).sum().alias("_c15_56")])
    win = win.with_columns(
        rate_ratio(pl.col(f"{P}_cnt_w2"), 2, pl.col("_c3_30"), 28).alias(f"{P}_mom_2v28"),
        rate_ratio(pl.col(f"{P}_cnt_w4"), 4, pl.col("_c5_32"), 28).alias(f"{P}_mom_4v28"),
        rate_ratio(pl.col(f"{P}_cnt_w7"), 7, pl.col("_c8_35"), 28).alias(f"{P}_mom_7v28"),
        rate_ratio(pl.col(f"{P}_cnt_w14"), 14, pl.col("_c15_56"), 42).alias(f"{P}_mom_14v42"),
    ).drop("_c3_30", "_c5_32", "_c8_35", "_c15_56")

    day = v.group_by("uid", "dbt").agg(pl.col("cnt").sum().alias("c"), pl.len().alias("u"))
    inten = day.group_by("uid").agg(
        pl.col("c").mean().alias(f"{P}_cnt_per_day"), pl.col("c").max().alias(f"{P}_cnt_max_day"),
        pl.col("u").mean().alias(f"{P}_urls_per_day"),
        pl.col("c").sort_by("dbt").first().alias(f"{P}_cnt_last_day"))
    gaps = gap_stats(day.select("uid", "dbt"), P)

    # --- URL statistics (LOO)
    pu = url_rates(src)
    r7 = pl.col("last") <= 7
    urlf = pu.group_by("uid").agg(
        pl.col("lpop").mean().alias(f"{P}_url_lpop_mean"),
        pl.col("lpop").filter(r7).mean().alias(f"{P}_url_lpop_mean_w7"),
        (pl.col("pop") == 0).mean().alias(f"{P}_url_personal_share"),
        (pl.col("pop") >= 1000).mean().alias(f"{P}_url_popular_share"),
        pl.col("buyday").max().alias(f"{P}_url_buyday_max"),
        pl.col("buyday").mean().alias(f"{P}_url_buyday_mean"),
        ((pl.col("buyday") * pl.col("c")).sum() / pl.col("c").sum()).alias(f"{P}_url_buyday_wmean"),
        pl.col("buyday").filter(r7).max().alias(f"{P}_url_buyday_max_w7"),
        pl.col("buyday").filter(r7).mean().alias(f"{P}_url_buyday_mean_w7"),
        pl.col("buyday").filter(pl.col("last") <= 28).max().alias(f"{P}_url_buyday_max_w28"),
        pl.col("addday").max().alias(f"{P}_url_addday_max"),
        pl.col("addday").mean().alias(f"{P}_url_addday_mean"),
        pl.col("addday").filter(r7).max().alias(f"{P}_url_addday_max_w7"),
        # most recent "high-intent" url visit: url with buy-day rate in the top band
        pl.col("last").filter(pl.col("buyday") >= 0.5).min().alias(f"{P}_url_hi_buyday_rec"),
        pl.col("last").filter(pl.col("addday") >= 0.5).min().alias(f"{P}_url_hi_addday_rec"),
    )
    zero = [c for c in win.columns if c != "uid"]
    return finish(users, [win, inten, gaps, urlf], zero_fill=zero)


def url_rates(src: Source) -> pl.DataFrame:
    """Per (uid, url): last visit dbt, visit-days, page count, and the url's LOO statistics
    (pop = # other visitors, buyday / addday = smoothed same-day buy / add rate of other users)."""
    v = src.load("visit")
    pairs = v.group_by("uid", "url").agg(pl.col("dbt").min().alias("last"), pl.len().alias("vd"),
                                         pl.col("cnt").sum().alias("c"))
    pop = loo_count(pairs, "url", "pop")
    buy_days = src.load("buy_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("b"))
    add_days = src.load("add_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("a"))
    vd = (v.select("uid", "url", "date").join(buy_days, on=["uid", "date"], how="left")
          .join(add_days, on=["uid", "date"], how="left")
          .group_by("uid", "url").agg(pl.len().alias("n"), pl.col("b").sum().alias("kb"), pl.col("a").sum().alias("ka")))
    rb = loo_rate(vd, "url", "kb", "n", "buyday", m=20.0)
    ra = loo_rate(vd, "url", "ka", "n", "addday", m=20.0)
    return (pairs.join(pop, on=["uid", "url"]).join(rb.select("uid", "url", "buyday"), on=["uid", "url"])
            .join(ra.select("uid", "url", "addday"), on=["uid", "url"]).sort("uid", "url")
            .with_columns(pl.col("pop").log1p().alias("lpop")))
