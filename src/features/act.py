"""Overall engagement (`act_*`) across all event types, as of the cutoff.

Variants: "raw" or "dd" (same-day repeats removed from buy/add/remove/search; visit has none).
Event counts use rows (visit: page_visit_count). Day-level features are variant-independent.
"""
from __future__ import annotations

import polars as pl

from src.features.common import SHORT_WINS, decay, finish, gap_stats, rate_ratio
from src.io import Source

VARIANTS = ("raw", "dd")
P = "act"
TYPES = ["buy", "add", "remove", "search", "visit"]


def compute(src: Source, variant: str = "raw") -> pl.DataFrame:
    sfx = "_dd" if variant == "dd" else ""
    parts = []
    for t in TYPES:
        df = src.load(t if t == "visit" else f"{t}{sfx}")
        w = pl.col("cnt") if t == "visit" else pl.lit(1)
        parts.append(df.select("uid", "date", "dbt", w.cast(pl.Int64).alias("n"), pl.lit(t).alias("t")))
    ev = pl.concat(parts)
    users = src.users()
    daily = ev.group_by("uid", "dbt", "date").agg(pl.col("n").sum().alias("n"))

    win = daily.group_by("uid").agg(
        [(pl.col("dbt") <= w).sum().alias(f"{P}_days_w{w}") for w in SHORT_WINS if w > 1]
        + [pl.col("n").filter(pl.col("dbt") <= w).sum().alias(f"{P}_ev_w{w}") for w in SHORT_WINS]
        + [pl.col("n").filter(pl.col("dbt").is_between(3, 30)).sum().alias("_e3_30"),
           pl.col("n").filter(pl.col("dbt").is_between(5, 32)).sum().alias("_e5_32"),
           pl.col("n").filter(pl.col("dbt").is_between(8, 35)).sum().alias("_e8_35"),
           pl.col("n").filter(pl.col("dbt").is_between(15, 56)).sum().alias("_e15_56"),
           pl.col("dbt").is_between(8, 35).sum().alias("_d8_35"),
           pl.col("n").sum().alias("_ev"), pl.len().alias("_days"), pl.col("dbt").max().alias("_first"),
           (pl.col("date").dt.weekday() >= 6).mean().alias(f"{P}_weekend_share"),
           (pl.col("date").dt.weekday() == 7).mean().alias(f"{P}_sunday_share")])
    win = win.with_columns(
        rate_ratio(pl.col(f"{P}_ev_w2"), 2, pl.col("_e3_30"), 28).alias(f"{P}_mom_2v28"),
        rate_ratio(pl.col(f"{P}_ev_w4"), 4, pl.col("_e5_32"), 28).alias(f"{P}_mom_4v28"),
        rate_ratio(pl.col(f"{P}_ev_w7"), 7, pl.col("_e8_35"), 28).alias(f"{P}_mom_7v28"),
        rate_ratio(pl.col(f"{P}_ev_w14"), 14, pl.col("_e15_56"), 42).alias(f"{P}_mom_14v42"),
        rate_ratio(pl.col(f"{P}_days_w7"), 7, pl.col("_d8_35"), 28).alias(f"{P}_mom_days_7v28"),
        (pl.col("_ev") / pl.col("_days")).alias(f"{P}_ev_per_day"),
        (pl.col("_days") / pl.col("_first")).alias(f"{P}_day_density"),
    ).drop("_e3_30", "_e5_32", "_e8_35", "_e15_56", "_d8_35", "_ev", "_days", "_first")

    # streaks: consecutive active days (run id = dbt - rank within user)
    runs = (daily.select("uid", "dbt").sort("uid", "dbt")
            .with_columns((pl.col("dbt") - pl.int_range(pl.len()).over("uid")).alias("run"))
            .group_by("uid", "run").agg(pl.len().alias("L"), pl.col("dbt").min().alias("end")))
    streak = runs.group_by("uid").agg(
        pl.col("L").sort_by("end").first().alias(f"{P}_streak_cur"),
        pl.col("L").max().alias(f"{P}_streak_max"),
        (pl.col("end").min() == 1).cast(pl.Int8).alias(f"{P}_active_last_day"))

    gaps = gap_stats(daily.select("uid", "dbt"), P)

    ev = ev.sort("uid", "t", "dbt", "n")  # deterministic float sums (decayed counts)
    mix = ev.group_by("uid").agg(
        [(pl.col("n").filter(pl.col("t") == t).sum() / pl.col("n").sum()).alias(f"{P}_mix_{t}") for t in TYPES]
        + [(pl.col("n").filter((pl.col("t") == t) & (pl.col("dbt") <= 28)).sum()
            / pl.col("n").filter(pl.col("dbt") <= 28).sum()).alias(f"{P}_mix_{t}_w28") for t in TYPES if t != "visit"]
        + [pl.col("t").n_unique().alias(f"{P}_breadth"),
           pl.col("t").filter(pl.col("dbt") <= 7).n_unique().alias(f"{P}_breadth_w7"),
           pl.col("t").filter(pl.col("dbt") <= 28).n_unique().alias(f"{P}_breadth_w28")]
        + [(pl.col("n").filter(pl.col("t") == t) * decay(h).filter(pl.col("t") == t)).sum().alias(f"{P}_dec{h}_{t}")
           for t in TYPES for h in (3, 7, 28)])
    zero = [c for c in win.columns if c.startswith((f"{P}_days_w", f"{P}_ev_w"))]
    return finish(users, [win, streak, gaps, mix], zero_fill=zero)
