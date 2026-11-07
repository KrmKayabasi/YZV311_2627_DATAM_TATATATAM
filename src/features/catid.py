"""Low-cardinality categorical ids (`catid_*`) for CatBoost's categorical handling, label-free.

    catid_main_ccl : user's most frequent category cluster in buy/add (dedup)   (k = 100, catalog)
    catid_main_ucl : user's most visited url cluster (page_visit_count)          (k = 100)
    catid_main_qcl : user's most frequent query cluster (non-default searches)   (k = 300)
-1 = no such interaction. Clusters are fitted at the Source cutoff (src/features/cluster.py).
Only meant for models that treat them as categorical (CatBoost computes ordered target statistics
INSIDE each training fold; the report must state this). As numbers they are meaningless.
"""
from __future__ import annotations

import polars as pl

from src.features import cluster as C
from src.features.common import finish
from src.io import Source

VARIANTS = (None,)
DEPENDS = ["cluster"]


def _main(df: pl.DataFrame, key: str, w: str, name: str) -> pl.DataFrame:
    c = df.group_by("uid", key).agg(pl.col(w).sum().alias("w"))
    return (c.sort(["uid", "w", key], descending=[False, True, False]).group_by("uid", maintain_order=True).first()
            .select("uid", pl.col(key).cast(pl.Int32).alias(name)))


def compute(src: Source, variant=None) -> pl.DataFrame:
    cc = C.category_clusters(src)
    prod = src.load("products").select("sku", "cat").join(cc, on="cat", how="left")
    inter = pl.concat([src.load(t).select("uid", "sku") for t in ["buy_dd", "add_dd"]]).join(prod, on="sku", how="left") \
        .with_columns(pl.lit(1).alias("one"))
    uc = C.url_clusters(src, 100)
    v = src.load("visit").join(uc.select("url", "ucl"), on="url", how="left")
    s = src.load("search")
    default = s["q_id"].value_counts().sort(["count", "q_id"], descending=[True, False])["q_id"][0]
    qc = C.query_clusters(src, 300, default)
    q = s.filter(pl.col("q_id") != default).join(qc, on="q_id", how="left").with_columns(pl.lit(1).alias("one"))
    parts = [_main(inter, "ccl", "one", "catid_main_ccl"), _main(v, "ucl", "cnt", "catid_main_ucl"),
             _main(q, "qcl", "one", "catid_main_qcl")]
    out = finish(src.users(), parts)
    return out.with_columns([pl.col(c).fill_null(-1) for c in ["catid_main_ccl", "catid_main_ucl", "catid_main_qcl"]])
