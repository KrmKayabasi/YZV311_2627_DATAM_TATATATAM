"""Cart dynamics (`cart_*`): add / remove / buy interplay as of the cutoff.

Variants: "raw" (all add/remove/buy rows) or "dd" (exact duplicates removed).

Open cart (day granularity): a sku is open if the user's most recent add is STRICTLY more
recent than their most recent remove and most recent purchase of that sku (same-day add+buy or
add+remove counts as closed).

Global sku statistic (LOO, smoothed): add→buy conversion = share of OTHER users who, having
added the sku, bought it on/after their first add.
"""
from __future__ import annotations

import polars as pl

from src.features.common import SHORT_WINS, finish, loo_rate
from src.io import Source

VARIANTS = ("raw", "dd")
P = "cart"


def compute(src: Source, variant: str = "raw") -> pl.DataFrame:
    sfx = "_dd" if variant == "dd" else ""
    add, rem, buy = src.load(f"add{sfx}"), src.load(f"remove{sfx}"), src.load(f"buy{sfx}")
    price = src.load("products").select("sku", "cat", "price")
    users = src.users()

    # --- window counts
    w_add = add.group_by("uid").agg(
        [(pl.col("dbt") <= w).sum().alias(f"{P}_add_n_w{w}") for w in SHORT_WINS]
        + [pl.col("sku").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_add_skus_w{w}") for w in [7, 28, 140]]
        + [pl.col("date").filter(pl.col("dbt") <= w).n_unique().alias(f"{P}_add_days_w{w}") for w in [7, 28]])
    w_rem = rem.group_by("uid").agg(
        [(pl.col("dbt") <= w).sum().alias(f"{P}_rem_n_w{w}") for w in SHORT_WINS])

    # --- per (uid, sku) state
    a = add.group_by("uid", "sku").agg(pl.col("dbt").min().alias("a_last"), pl.col("dbt").max().alias("a_first"),
                                       pl.len().alias("a_n"))
    r = rem.group_by("uid", "sku").agg(pl.col("dbt").min().alias("r_last"), pl.len().alias("r_n"))
    b = buy.group_by("uid", "sku").agg(pl.col("dbt").min().alias("b_last"), pl.len().alias("b_n"))
    # last purchase on/after the first add (dbt <= a_first)
    b_after = (buy.join(a.select("uid", "sku", "a_first"), on=["uid", "sku"])
               .filter(pl.col("dbt") <= pl.col("a_first"))
               .group_by("uid", "sku").agg(pl.col("dbt").max().alias("b_first_after")))
    s = (a.join(r, on=["uid", "sku"], how="left").join(b, on=["uid", "sku"], how="left")
         .join(b_after, on=["uid", "sku"], how="left").join(price, on="sku", how="left")
         .with_columns(
             ((pl.col("a_last") < pl.col("r_last").fill_null(10_000))
              & (pl.col("a_last") < pl.col("b_last").fill_null(10_000))).alias("open"),
             pl.col("b_first_after").is_not_null().alias("conv"),
             (pl.col("a_first") - pl.col("b_first_after")).alias("add_to_buy_days")))

    # global LOO add->buy conversion per sku
    conv = loo_rate(s.select("uid", "sku", pl.col("conv").cast(pl.Int32).alias("k"), pl.lit(1).alias("n")),
                    "sku", "k", "n", "sku_conv", m=10.0)
    # sort: joins do not preserve row order and float sums must be bit-reproducible
    s = s.join(conv.select("uid", "sku", "sku_conv"), on=["uid", "sku"], how="left").sort("uid", "sku")

    o = pl.col("open")
    st = s.group_by("uid").agg(
        o.sum().alias(f"{P}_open_n"),
        *[(o & (pl.col("a_last") <= w)).sum().alias(f"{P}_open_n_w{w}") for w in [1, 2, 4, 7, 14, 28]],
        pl.col("price").filter(o).sum().alias(f"{P}_open_price_sum"),
        pl.col("price").filter(o).mean().alias(f"{P}_open_price_mean"),
        pl.col("a_last").filter(o).min().alias(f"{P}_open_newest_age"),
        pl.col("a_last").filter(o).max().alias(f"{P}_open_oldest_age"),
        pl.col("cat").filter(o).n_unique().alias(f"{P}_open_cats"),
        pl.col("a_n").filter(o).sum().alias(f"{P}_open_adds"),
        pl.len().alias(f"{P}_skus"),
        pl.col("conv").mean().alias(f"{P}_conv_rate"),
        pl.col("conv").sum().alias(f"{P}_conv_n"),
        pl.col("add_to_buy_days").median().alias(f"{P}_add_to_buy_med"),
        pl.col("a_last").filter(~pl.col("conv")).min().alias(f"{P}_last_unbought_add_rec"),
        pl.col("r_n").fill_null(0).sum().alias("_r"), pl.col("a_n").sum().alias("_a"),
        pl.col("price").mean().alias(f"{P}_add_price_mean"),
        pl.col("price").filter(pl.col("a_last") <= 28).mean().alias(f"{P}_add_price_mean_w28"),
        pl.col("sku_conv").mean().alias(f"{P}_sku_conv_mean"),
        pl.col("sku_conv").max().alias(f"{P}_sku_conv_max"),
        pl.col("sku_conv").filter(o).mean().alias(f"{P}_open_sku_conv_mean"),
        pl.col("sku_conv").filter(o).max().alias(f"{P}_open_sku_conv_max"),
        pl.col("sku_conv").filter(pl.col("a_last") <= 7).mean().alias(f"{P}_sku_conv_mean_w7"),
        # expected purchases from the open cart under global conversion rates
        pl.col("sku_conv").filter(o).sum().alias(f"{P}_open_exp_conv"),
    ).with_columns(
        (pl.col("_r") / pl.col("_a")).alias(f"{P}_rem_add_ratio"),
    ).drop("_r", "_a")

    bp = buy.join(price, on="sku", how="left").group_by("uid").agg(pl.col("price").mean().alias("_bp"))
    st = st.join(bp, on="uid", how="left").with_columns(
        (pl.col(f"{P}_add_price_mean") - pl.col("_bp")).alias(f"{P}_add_minus_buy_price")).drop("_bp")

    zero = [c for c in (w_add.columns + w_rem.columns) if c != "uid"] + \
        [f"{P}_open_n", f"{P}_skus", f"{P}_conv_n"] + [f"{P}_open_n_w{w}" for w in [1, 2, 4, 7, 14, 28]]
    return finish(users, [w_add, w_rem, st], zero_fill=zero)
