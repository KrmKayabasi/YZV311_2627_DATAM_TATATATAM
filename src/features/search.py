"""Search (`search_*` -> prefix `s_`) as of the cutoff.

Query codes are product-quantization codes (notebooks/03_pq_codes.py): treated as categorical
ids (q_id = the full 16-code string) and compared only by Hamming similarity (# equal positions).
Never averaged. The default/empty query (the most frequent code, ~30% of rows) is separated.

Global query statistics (LOO + smoothing, all users, label-free):
- popularity: # OTHER users who issued the same code;
- same-day buy / add rate: among OTHER users' search-days with the code, the share on which that
  user also bought / added to cart the same day (contemporaneous, core).
Variants: "raw" / "dd" (same-day repeats removed) for the count features.
"""
from __future__ import annotations

import polars as pl

from src.features.common import finish, loo_count, loo_rate
from src.io import Source

VARIANTS = ("raw", "dd")
P = "s"
W = [1, 2, 4, 7, 14, 28, 56]
K = 5  # last K distinct non-default queries for Hamming coherence


def compute(src: Source, variant: str = "raw") -> pl.DataFrame:
    s = src.load("search_dd" if variant == "dd" else "search")
    s_all = src.load("search")  # default-query id from the full table (variant-independent)
    default = s_all["q_id"].value_counts().sort(["count", "q_id"], descending=[True, False])["q_id"][0]
    qv = src.load("query_vectors")
    users = src.users()
    nd = pl.col("q_id") != default

    win = s.group_by("uid").agg(
        [(pl.col("dbt") <= w).sum().alias(f"{P}_n_w{w}") for w in W]
        + [(nd & (pl.col("dbt") <= w)).sum().alias(f"{P}_nd_n_w{w}") for w in [7, 28]]
        + [pl.col("q_id").filter(nd & (pl.col("dbt") <= w)).n_unique().alias(f"{P}_nd_distinct_w{w}") for w in [7, 28, 140]]
        + [pl.col("date").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_days_w{w}") for w in [7, 28]]
        + [(~nd).sum().alias(f"{P}_default_n"), (~nd).mean().alias(f"{P}_default_share"),
           pl.col("dbt").filter(nd).min().alias(f"{P}_nd_rec"), pl.col("dbt").filter(~nd).min().alias(f"{P}_default_rec"),
           pl.col("dbt").filter(nd).max().alias(f"{P}_nd_first"),
           (pl.col("q_id").filter(nd).n_unique() / nd.sum()).alias(f"{P}_nd_diversity")])

    # repetition of the same query across days
    qd = s.filter(nd).group_by("uid", "q_id").agg(pl.col("date").n_unique().alias("d"), pl.len().alias("n"),
                                                  pl.col("dbt").min().alias("last"))
    rep = qd.group_by("uid").agg((pl.col("d") >= 2).mean().alias(f"{P}_requery_share"),
                                 pl.col("n").max().alias(f"{P}_max_repeat"))

    # global query-code statistics (LOO), on non-default codes
    pop = loo_count(qd.select("uid", "q_id"), "q_id", "pop")
    buy_days = src.load("buy_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("b"))
    add_days = src.load("add_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("a"))
    sd = (s_all.filter(nd).select("uid", "q_id", "date").unique()
          .join(buy_days, on=["uid", "date"], how="left").join(add_days, on=["uid", "date"], how="left")
          .group_by("uid", "q_id").agg(pl.len().alias("n"), pl.col("b").sum().alias("kb"), pl.col("a").sum().alias("ka")))
    rb = loo_rate(sd, "q_id", "kb", "n", "buyday", m=20.0)
    ra = loo_rate(sd, "q_id", "ka", "n", "addday", m=20.0)
    q = (qd.join(pop, on=["uid", "q_id"]).join(rb.select("uid", "q_id", "buyday"), on=["uid", "q_id"])
         .join(ra.select("uid", "q_id", "addday"), on=["uid", "q_id"]).sort("uid", "q_id")
         .with_columns(pl.col("pop").log1p().alias("lpop")))
    r7 = pl.col("last") <= 7
    qf = q.group_by("uid").agg(
        pl.col("lpop").mean().alias(f"{P}_q_lpop_mean"), (pl.col("pop") == 0).mean().alias(f"{P}_q_personal_share"),
        pl.col("lpop").sort_by(["last", "q_id"]).first().alias(f"{P}_q_lpop_last"),
        pl.col("buyday").max().alias(f"{P}_q_buyday_max"), pl.col("buyday").mean().alias(f"{P}_q_buyday_mean"),
        pl.col("buyday").filter(r7).max().alias(f"{P}_q_buyday_max_w7"),
        pl.col("addday").max().alias(f"{P}_q_addday_max"), pl.col("addday").mean().alias(f"{P}_q_addday_mean"),
        pl.col("addday").filter(r7).max().alias(f"{P}_q_addday_max_w7"))

    # Hamming coherence among the last K distinct non-default queries
    lastk = (qd.sort(["uid", "last", "q_id"]).group_by("uid", maintain_order=True).head(K)
             .with_columns(pl.int_range(pl.len()).over("uid").alias("r")).select("uid", "q_id", "r")
             .join(qv, on="q_id"))
    codes = [f"q{i:02d}" for i in range(16)]
    pairs = lastk.join(lastk, on="uid", suffix="_b").filter(pl.col("r") < pl.col("r_b"))
    pairs = pairs.with_columns(pl.sum_horizontal([(pl.col(c) == pl.col(f"{c}_b")).cast(pl.Int8) for c in codes]).alias("h"))
    ham = pairs.group_by("uid").agg(
        pl.col("h").mean().alias(f"{P}_ham_mean_last{K}"), pl.col("h").max().alias(f"{P}_ham_max_last{K}"),
        pl.col("h").filter((pl.col("r") == 0) & (pl.col("r_b") == 1)).first().alias(f"{P}_ham_last2"))

    zero = [c for c in win.columns if c.startswith((f"{P}_n_w", f"{P}_nd_n_w", f"{P}_nd_distinct", f"{P}_days_w"))] \
        + [f"{P}_default_n"]
    return finish(users, [win, rep, qf, ham], zero_fill=zero)
