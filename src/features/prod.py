"""Product & category context (`prod_*` -> prefix `p_`) as of the cutoff.

Uses deduplicated buy/add/remove (same-day buy repeats are a logging artifact, see
PROJECT_STATE "Same-day repeated rows"). Global statistics are LOO + smoothed over all users:
- category repurchase cycle: mean gap (days) between a buyer's consecutive purchase days in the
  category; category repeat rate: share of buyers with >= 2 purchase days in it;
- sku / category popularity and trend (distinct users last 7 days vs previous 28).
Name codes are PQ codes: compared only by Hamming similarity (# equal positions).
"""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from src.features.common import finish, loo_count
from src.io import Source

VARIANTS = (None,)
P = "p"
N_SVD = 12
K = 5


def _svd(inter: pl.DataFrame, users: pl.DataFrame) -> pl.DataFrame:
    """TF-IDF(user x category counts) -> TruncatedSVD. Deterministic: sorted ids, 1 BLAS thread."""
    uc = inter.group_by("uid", "cat").agg(pl.len().alias("n")).sort("uid", "cat")
    uidx = users.with_row_index("ui")
    cidx = uc.select("cat").unique().sort("cat").with_row_index("ci")
    m = uc.join(uidx, on="uid").join(cidx, on="cat")
    X = sparse.csr_matrix((np.log1p(m["n"].to_numpy().astype(np.float64)),
                           (m["ui"].to_numpy(), m["ci"].to_numpy())), shape=(users.height, cidx.height))
    df = np.asarray((X > 0).sum(0)).ravel()
    X = X.multiply(np.log((1 + users.height) / (1 + df)) + 1).tocsr()
    norms = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    norms[norms == 0] = 1
    X = sparse.diags(1 / norms) @ X
    with threadpool_limits(1):
        Z = TruncatedSVD(N_SVD, algorithm="randomized", n_iter=7, random_state=0).fit_transform(X)
    Z = np.round(Z, 5).astype(np.float32)
    has = np.asarray((X != 0).sum(1)).ravel() > 0
    Z[~has] = np.nan
    return users.with_columns([pl.Series(f"{P}_svd{i:02d}", Z[:, i]) for i in range(N_SVD)])


def compute(src: Source, variant=None) -> pl.DataFrame:
    users = src.users()
    prod = src.load("products").select("sku", "cat", "price")
    names = src.load("products").select(["sku"] + [f"n{i:02d}" for i in range(16)])
    b = src.load("buy_dd").join(prod, on="sku", how="left")
    a = src.load("add_dd").join(prod, on="sku", how="left")
    r = src.load("remove_dd").join(prod, on="sku", how="left")
    inter = pl.concat([x.select("uid", "sku", "cat", "dbt", pl.lit(t).alias("t")) for x, t in [(b, "b"), (a, "a"), (r, "r")]])

    # --- diversity
    cc = inter.group_by("uid", "cat").agg(pl.len().alias("n"))
    div = cc.with_columns((pl.col("n") / pl.col("n").sum().over("uid")).alias("p")).sort("uid", "cat").group_by("uid").agg(
        pl.len().alias(f"{P}_cats"), (-(pl.col("p") * pl.col("p").log())).sum().alias(f"{P}_cat_entropy"),
        pl.col("p").max().alias(f"{P}_top_cat_share"))

    # --- category repurchase cycle & repeat rate (LOO)
    bd = b.select("uid", "cat", "dbt").unique().sort("uid", "cat", "dbt", descending=[False, False, True])
    bd = bd.with_columns((pl.col("dbt").shift(1).over("uid", "cat") - pl.col("dbt")).alias("gap"))
    uc = bd.group_by("uid", "cat").agg(pl.col("gap").sum().alias("sg"), pl.col("gap").count().alias("ng"),
                                       pl.col("dbt").min().alias("last"), pl.len().alias("days"))
    tot = uc.group_by("cat").agg(pl.col("sg").sum().alias("SG"), pl.col("ng").sum().alias("NG"),
                                 (pl.col("days") >= 2).sum().alias("R"), pl.len().alias("B"))
    g0 = float(uc["sg"].sum() / max(uc["ng"].sum(), 1))
    r0 = float((uc["days"] >= 2).mean())
    uc = uc.join(tot, on="cat").sort("uid", "cat").with_columns(
        ((pl.col("SG") - pl.col("sg") + 10 * g0) / (pl.col("NG") - pl.col("ng") + 10)).alias("cycle"),
        ((pl.col("R") - (pl.col("days") >= 2).cast(pl.Int64) + 20 * r0) / (pl.col("B") - 1 + 20)).alias("crep"))
    uc = uc.with_columns((pl.col("last") / pl.col("cycle")).alias("ratio"))
    main = uc.sort(["uid", "days", "last", "cat"], descending=[False, True, False, False]).group_by("uid", maintain_order=True).first()
    cyc = uc.group_by("uid").agg(
        pl.col("ratio").min().alias(f"{P}_cat_overdue_min"),
        (pl.col("ratio") - 1).abs().min().alias(f"{P}_cat_overdue_closest1"),
        ((pl.col("cycle") <= 21).cast(pl.Float64) * pl.col("days")).sum().truediv(pl.col("days").sum()).alias(f"{P}_fast_cat_share"),
        pl.col("crep").mean().alias(f"{P}_cat_repeat_rate_mean"), pl.col("crep").max().alias(f"{P}_cat_repeat_rate_max"),
        pl.col("cycle").min().alias(f"{P}_cat_cycle_min"))
    main = main.select("uid", pl.col("cycle").alias(f"{P}_main_cat_cycle"), pl.col("ratio").alias(f"{P}_main_cat_overdue"),
                       pl.col("crep").alias(f"{P}_main_cat_repeat_rate"))

    # --- sku / category popularity and trend (LOO), on buy+add
    ba = inter.filter(pl.col("t") != "r")
    us = ba.group_by("uid", "sku").agg(pl.col("dbt").min().alias("last"), (pl.col("dbt") <= 7).any().alias("i7"),
                                       pl.col("dbt").is_between(8, 35).any().alias("i28"), pl.col("cat").first())
    st = us.group_by("sku").agg(pl.len().alias("U"), pl.col("i7").sum().alias("U7"), pl.col("i28").sum().alias("U28"))
    us = us.join(st, on="sku").with_columns(
        (pl.col("U") - 1).alias("pop"), (pl.col("U7") - pl.col("i7").cast(pl.Int64)).alias("p7"),
        (pl.col("U28") - pl.col("i28").cast(pl.Int64)).alias("p28")).with_columns(
        ((pl.col("p7") + 1) / (pl.col("p28") / 4 + 1)).alias("trend"), pl.col("pop").log1p().alias("lpop")).sort("uid", "sku")
    ucat = us.group_by("uid", "cat").agg(pl.col("i7").any(), pl.col("i28").any(), pl.col("last").min())
    ct = ucat.group_by("cat").agg(pl.col("i7").sum().alias("C7"), pl.col("i28").sum().alias("C28"))
    ucat = ucat.join(ct, on="cat").with_columns(
        ((pl.col("C7") - pl.col("i7").cast(pl.Int64) + 1) / ((pl.col("C28") - pl.col("i28").cast(pl.Int64)) / 4 + 1)).alias("ctrend")).sort("uid", "cat")
    r14 = pl.col("last") <= 14
    popf = us.group_by("uid").agg(
        pl.col("lpop").mean().alias(f"{P}_sku_lpop_mean"), (pl.col("pop") == 0).mean().alias(f"{P}_sku_personal_share"),
        pl.col("trend").filter(r14).mean().alias(f"{P}_sku_trend_mean_w14"), pl.col("trend").filter(r14).max().alias(f"{P}_sku_trend_max_w14"))
    catf = ucat.group_by("uid").agg(pl.col("ctrend").filter(r14).mean().alias(f"{P}_cat_trend_mean_w14"))

    # --- name-code Hamming coherence among the last K distinct skus (buy/add)
    lastk = (us.sort(["uid", "last", "sku"]).group_by("uid", maintain_order=True).head(K)
             .with_columns(pl.int_range(pl.len()).over("uid").alias("r")).select("uid", "sku", "r").join(names, on="sku"))
    codes = [f"n{i:02d}" for i in range(16)]
    pr = lastk.join(lastk, on="uid", suffix="_b").filter(pl.col("r") < pl.col("r_b"))
    pr = pr.with_columns(pl.sum_horizontal([(pl.col(c) == pl.col(f"{c}_b")).cast(pl.Int8) for c in codes]).alias("h"))
    ham = pr.group_by("uid").agg(pl.col("h").mean().alias(f"{P}_name_ham_mean_last{K}"),
                                 pl.col("h").max().alias(f"{P}_name_ham_max_last{K}"))

    svd = _svd(inter.select("uid", "cat"), users)
    return finish(users, [div, cyc, main, popf, catf, ham, svd], zero_fill=[f"{P}_cats"])
