"""Cluster features (`cl_*`), label-free, fitted at the Source cutoff.

a) Category clusters (catalog only): every product -> 4096-dim one-hot of (position, code) of its
   PQ name code (inner product = # equal positions). Category profile = mean one-hot of its
   products -> TF-IDF -> TruncatedSVD(32) -> KMeans(K_CAT).
b) URL clusters (co-visitation): user x url matrix (log1p page count, TF-IDF) on urls visited by
   >= MIN_URL_USERS users -> SVD(32) -> KMeans(k_url). Rare urls are folded into the SVD space
   (v = Σ^-1 U^T x) and assigned to the nearest centroid.
c) Query clusters: distinct non-default query codes -> one-hot (position, code) -> TF-IDF ->
   SVD(32) -> KMeans(k_q). (Query and name codebooks are different, see notebooks/03.)
Cluster-level statistics are LOO + smoothed over all users (same definitions as the id-level
ones: same-day buy / add rate, popularity, category repeat-purchase rate).
Variants: "k100" (k_url = k_q = 100) and "k300" (= 300); K_CAT is fixed by the co-occurrence
validation in notebooks/05_clusters.py.
Determinism: sorted ids, 1 BLAS thread, fixed seeds.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from src.features.common import finish, loo_count, loo_rate
from src.io import Source

VARIANTS = ("k100", "k300")
P = "cl"
K_CAT = 100
DIM = 32
MIN_URL_USERS = 5
SEED = 0


# ---------------------------------------------------------------- generic helpers
def onehot_codes(codes: np.ndarray) -> sparse.csr_matrix:
    """(n, 16) uint8 codes -> (n, 4096) one-hot of (position, code)."""
    n = codes.shape[0]
    cols = (np.arange(16)[None, :] * 256 + codes.astype(np.int64)).ravel()
    rows = np.repeat(np.arange(n), 16)
    return sparse.csr_matrix((np.ones(n * 16, dtype=np.float32), (rows, cols)), shape=(n, 4096))


def tfidf_l2(X: sparse.csr_matrix) -> sparse.csr_matrix:
    df = np.asarray((X > 0).sum(0)).ravel()
    X = X.multiply(np.log((1 + X.shape[0]) / (1 + df)) + 1).tocsr().astype(np.float64)
    nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    nrm[nrm == 0] = 1
    return sparse.diags(1 / nrm) @ X


def svd_kmeans(X, k: int, dim: int = DIM):
    with threadpool_limits(1):
        svd = TruncatedSVD(dim, algorithm="randomized", n_iter=5, random_state=SEED)
        Z = svd.fit_transform(X)
        Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
        km = MiniBatchKMeans(k, batch_size=4096, n_init=3, max_iter=200, random_state=SEED).fit(Zn)
    return svd, km, Zn


def entropy_share(df: pl.DataFrame, key: str, w: str, name: str, filt: pl.Expr | None = None) -> pl.DataFrame:
    d = df if filt is None else df.filter(filt)
    c = d.group_by("uid", key).agg(pl.col(w).sum().alias("w")).sort("uid", key)
    c = c.with_columns((pl.col("w") / pl.col("w").sum().over("uid")).alias("p"))
    return c.group_by("uid").agg((-(pl.col("p") * pl.col("p").log())).sum().alias(f"{name}_entropy"),
                                 pl.col("p").max().alias(f"{name}_main_share"))


# ---------------------------------------------------------------- a) categories
def category_clusters(src: Source, k: int = K_CAT) -> pl.DataFrame:
    prod = src.load("products").sort("sku")
    codes = prod.select([f"n{i:02d}" for i in range(16)]).to_numpy()
    cats = prod["cat"].to_numpy()
    ucat, inv = np.unique(cats, return_inverse=True)
    H = onehot_codes(codes)
    A = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(len(ucat), len(inv)))
    cnt = np.asarray(A.sum(1)).ravel()
    prof = sparse.diags(1 / cnt) @ A @ H
    _, km, _ = svd_kmeans(tfidf_l2(prof.tocsr()), k)
    return pl.DataFrame({"cat": ucat, "ccl": km.labels_.astype(np.int32)})


# ---------------------------------------------------------------- b) urls
def url_clusters(src: Source, k: int) -> pl.DataFrame:
    v = src.load("visit")
    uc = v.group_by("uid", "url").agg(pl.col("cnt").sum().alias("c")).sort("uid", "url")
    nu = uc.group_by("url").agg(pl.len().alias("nu"))
    uidx = uc.select("uid").unique().sort("uid").with_row_index("ui")
    lidx = nu.sort("url").with_row_index("li")
    m = uc.join(uidx, on="uid").join(lidx, on="url")
    X = sparse.csr_matrix((np.log1p(m["c"].to_numpy().astype(np.float64)), (m["ui"].to_numpy(), m["li"].to_numpy())),
                          shape=(uidx.height, lidx.height))
    # TF-IDF over the user x url matrix, columns = urls; cluster urls by their (user-space) profiles
    Xt = tfidf_l2(X.T.tocsr())                    # url x user, idf over urls' users
    frequent = (lidx["nu"].to_numpy() >= MIN_URL_USERS)
    svd, km, Zn = svd_kmeans(Xt[frequent], k)
    lab = np.full(lidx.height, -1, dtype=np.int32)
    lab[frequent] = km.labels_
    if (~frequent).any():                         # fold-in rare urls, nearest centroid
        Zr = svd.transform(Xt[~frequent])
        Zr = Zr / np.maximum(np.linalg.norm(Zr, axis=1, keepdims=True), 1e-12)
        lab[~frequent] = km.predict(Zr)
    return lidx.select("url", "nu").with_columns(pl.Series("ucl", lab))


# ---------------------------------------------------------------- c) queries
def query_clusters(src: Source, k: int, default) -> pl.DataFrame:
    s = src.load("search").filter(pl.col("q_id") != default)
    qs = s.select("q_id").unique().sort("q_id").join(src.load("query_vectors"), on="q_id", how="left")
    H = onehot_codes(qs.select([f"q{i:02d}" for i in range(16)]).to_numpy())
    _, km, _ = svd_kmeans(tfidf_l2(H), k)
    return qs.select("q_id").with_columns(pl.Series("qcl", km.labels_.astype(np.int32)))


def same_day_flags(src: Source) -> tuple[pl.DataFrame, pl.DataFrame]:
    b = src.load("buy_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("b"))
    a = src.load("add_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("a"))
    return b, a


def cluster_rates(ev_days: pl.DataFrame, key: str, b, a, name: str) -> pl.DataFrame:
    """ev_days: distinct (uid, key, date). LOO same-day buy/add rate and popularity per (uid, key)."""
    d = (ev_days.join(b, on=["uid", "date"], how="left").join(a, on=["uid", "date"], how="left")
         .group_by("uid", key).agg(pl.len().alias("n"), pl.col("b").sum().alias("kb"), pl.col("a").sum().alias("ka")))
    rb = loo_rate(d, key, "kb", "n", "buyday", m=20.0).select("uid", key, "buyday")
    ra = loo_rate(d, key, "ka", "n", "addday", m=20.0).select("uid", key, "addday")
    pop = loo_count(d.select("uid", key), key, "pop")
    return d.select("uid", key).join(rb, on=["uid", key]).join(ra, on=["uid", key]).join(pop, on=["uid", key]) \
        .rename({"buyday": f"{name}_buyday", "addday": f"{name}_addday", "pop": f"{name}_pop"})


# ---------------------------------------------------------------- user features
def compute(src: Source, variant: str = "k100") -> pl.DataFrame:
    k = {"k100": 100, "k300": 300}[variant]
    users = src.users()
    b, a = same_day_flags(src)
    parts = []

    # a) category clusters: distribution over the user's buy/add (dedup), repeat-purchase rate
    cc = category_clusters(src)
    prod = src.load("products").select("sku", "cat").join(cc, on="cat", how="left")
    inter = pl.concat([src.load(t).select("uid", "sku", "dbt", "date") for t in ["buy_dd", "add_dd"]]).join(prod, on="sku", how="left") \
        .with_columns(pl.lit(1).alias("one"))
    for w, f in [("all", None), ("w28", pl.col("dbt") <= 28), ("w7", pl.col("dbt") <= 7)]:
        parts.append(entropy_share(inter, "ccl", "one", f"{P}_cat_{w}", f))
    bd = src.load("buy_dd").join(prod, on="sku", how="left").select("uid", "ccl", "cat", "date").unique()
    for key, nm in [("ccl", "cc"), ("cat", "cat")]:
        per = bd.group_by("uid", key).agg(pl.col("date").n_unique().alias("d")).with_columns(
            (pl.col("d") >= 2).cast(pl.Int32).alias("k"), pl.lit(1).alias("n"))
        r = loo_rate(per, key, "k", "n", f"{nm}_rep", m=20.0).select("uid", key, f"{nm}_rep")
        if key == "ccl":
            ccr = r
        else:
            catr = r
    rr = bd.select("uid", "ccl", "cat").unique().join(ccr, on=["uid", "ccl"], how="left").join(catr, on=["uid", "cat"], how="left") \
        .sort("uid", "cat")
    parts.append(rr.group_by("uid").agg(pl.col("cc_rep").max().alias(f"{P}_cat_rep_max"),
                                        pl.col("cc_rep").mean().alias(f"{P}_cat_rep_mean"),
                                        (pl.col("cc_rep") - pl.col("cat_rep")).mean().alias(f"{P}_cat_rep_minus_id")))

    # b) url clusters
    ucl = url_clusters(src, k)
    v = src.load("visit").join(ucl, on="url", how="left")
    for w, f in [("all", None), ("w28", pl.col("dbt") <= 28), ("w7", pl.col("dbt") <= 7)]:
        parts.append(entropy_share(v, "ucl", "cnt", f"{P}_url_{w}", f))
    ur = cluster_rates(v.select("uid", "ucl", "date").unique(), "ucl", b, a, "uc")
    idr = cluster_rates(src.load("visit").select("uid", "url", "date").unique(), "url", b, a, "id")
    last = v.group_by("uid", "url", "ucl", "nu").agg(pl.col("dbt").min().alias("last"))
    j = last.join(ur, on=["uid", "ucl"], how="left").join(idr, on=["uid", "url"], how="left").sort("uid", "url")
    r7 = pl.col("last") <= 7
    rare = pl.col("nu") < MIN_URL_USERS
    parts.append(j.group_by("uid").agg(
        pl.col("uc_buyday").max().alias(f"{P}_url_buyday_max"), pl.col("uc_buyday").mean().alias(f"{P}_url_buyday_mean"),
        pl.col("uc_buyday").filter(r7).max().alias(f"{P}_url_buyday_max_w7"),
        pl.col("uc_addday").max().alias(f"{P}_url_addday_max"), pl.col("uc_addday").mean().alias(f"{P}_url_addday_mean"),
        pl.col("uc_addday").filter(r7).max().alias(f"{P}_url_addday_max_w7"),
        pl.col("uc_pop").log1p().mean().alias(f"{P}_url_lpop_mean"),
        (pl.col("uc_buyday") - pl.col("id_buyday")).filter(rare).mean().alias(f"{P}_url_rare_buyday_minus_id"),
        (pl.col("uc_addday") - pl.col("id_addday")).filter(rare).mean().alias(f"{P}_url_rare_addday_minus_id"),
        pl.col("uc_buyday").filter(rare).max().alias(f"{P}_url_rare_buyday_max"),
        rare.mean().alias(f"{P}_url_rare_share")))

    # c) query clusters
    s_all = src.load("search")
    default = s_all["q_id"].value_counts().sort(["count", "q_id"], descending=[True, False])["q_id"][0]
    qcl = query_clusters(src, k, default)
    s = s_all.filter(pl.col("q_id") != default).join(qcl, on="q_id", how="left").with_columns(pl.lit(1).alias("one"))
    for w, f in [("all", None), ("w28", pl.col("dbt") <= 28)]:
        parts.append(entropy_share(s, "qcl", "one", f"{P}_q_{w}", f))
    qr = cluster_rates(s.select("uid", "qcl", "date").unique(), "qcl", b, a, "qc")
    ql = s.group_by("uid", "qcl").agg(pl.col("dbt").min().alias("last")).join(qr, on=["uid", "qcl"], how="left").sort("uid", "qcl")
    parts.append(ql.group_by("uid").agg(
        pl.col("qc_buyday").max().alias(f"{P}_q_buyday_max"), pl.col("qc_buyday").mean().alias(f"{P}_q_buyday_mean"),
        pl.col("qc_addday").max().alias(f"{P}_q_addday_max"), pl.col("qc_addday").mean().alias(f"{P}_q_addday_mean"),
        pl.col("qc_buyday").filter(pl.col("last") <= 7).max().alias(f"{P}_q_buyday_max_w7")))
    return finish(users, parts)
