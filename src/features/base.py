"""Baseline feature set (`base_*`): RFM + basic counts per event type, as of T0.

Used by baselines 3–4, the univariate AUC table and adversarial validation. One row per
train ∪ test user (uid). Label-free, Track A-safe. Raw and dedup (`_dd`) counts side by side.
NaN = "no event of this type" (recency / first-seen / price); counts are 0.
"""
from __future__ import annotations

import polars as pl

from src.io import CFG, load

OUT = CFG["paths"]["features"] / "base.parquet"
TYPES = ["buy", "add", "remove", "search", "visit"]
WINS = [7, 28]


def _agg(df: pl.DataFrame, k: str, count_expr: pl.Expr, suffix: str = "") -> pl.DataFrame:
    exprs = [count_expr.alias(f"{k}_n{suffix}")]
    if not suffix:
        exprs += [pl.col("date").n_unique().alias(f"{k}_days"),
                  pl.col("dbt").min().cast(pl.Float32).alias(f"{k}_rec"),
                  pl.col("dbt").max().cast(pl.Float32).alias(f"{k}_first")]
    for w in WINS:
        sel = pl.col("dbt") <= w
        if k == "visit":
            exprs.append(pl.col("cnt").filter(sel).sum().alias(f"{k}_n{suffix}_w{w}"))
        else:
            exprs.append(sel.sum().alias(f"{k}_n{suffix}_w{w}"))
    return df.group_by("uid").agg(exprs)


def build(force: bool = False) -> pl.DataFrame:
    if OUT.exists() and not force:
        return pl.read_parquet(OUT)
    users = load("users").filter(pl.col("in_train") | pl.col("in_test")).select("uid")
    out = users
    for k in TYPES:
        df = load(k)
        cnt = pl.col("cnt").sum() if k == "visit" else pl.len()
        out = out.join(_agg(df, k, cnt), on="uid", how="left")
        if k != "visit":
            out = out.join(_agg(load(f"{k}_dd"), k, pl.len(), "_dd"), on="uid", how="left")
    v = load("visit")
    out = out.join(v.group_by("uid").agg(pl.len().alias("visit_rows"), pl.col("url").n_unique().alias("visit_urls")),
                   on="uid", how="left")
    products = load("products").select("sku", "price")
    b = load("buy").join(products, on="sku", how="left")
    out = out.join(b.group_by("uid").agg(pl.col("sku").n_unique().alias("buy_skus"),
                                         pl.col("price").mean().cast(pl.Float32).alias("buy_price_mean")),
                   on="uid", how="left")
    allev = pl.concat([load(k).select("uid", "date", "dbt") for k in TYPES])
    out = out.join(allev.group_by("uid").agg(pl.col("dbt").min().cast(pl.Float32).alias("any_rec"),
                                             pl.col("dbt").max().cast(pl.Float32).alias("any_first"),
                                             pl.col("date").n_unique().alias("act_days"),
                                             (pl.col("dbt") <= 7).sum().alias("any_n_w7")),
                   on="uid", how="left")
    cnt_cols = [c for c in out.columns if c.endswith(("_n", "_dd", "_days", "_rows", "_urls", "_skus"))
                or "_n_" in c or c == "act_days"]
    out = out.with_columns([pl.col(c).fill_null(0).cast(pl.Int32) for c in cnt_cols])
    out = out.with_columns((pl.col("buy_n") > 0).cast(pl.Int8).alias("has_purchase_history"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.sort("uid").write_parquet(OUT)
    return out
