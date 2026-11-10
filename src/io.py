"""Loading, typing and caching of the raw data.

Raw files under data/raw are read-only. `build_interim()` writes typed parquet
files to data/interim:

- ``users.parquet``      user_id (str) -> uid (Int32), plus in_train / in_test / in_events flags
- ``skus.parquet``       sku_id (str) -> sku (Int32)  (product_properties + any sku seen in events)
- ``urls.parquet``       url_id (str) -> url (Int32)
- ``categories.parquet`` category_id (str) -> cat (Int32)
- ``buy / add / remove``  uid, sku, date, dbt   (dbt = days before T0, 1 = 2022-11-09)
- ``search``             uid, date, dbt, q_id (Int32 id of the distinct query vector)
- ``query_vectors``      q_id, q00..q15 (UInt8)
- ``visit``              uid, url, date, dbt, cnt
- ``products``           sku, cat, price, n00..n15 (UInt8)

Integer IDs are assigned by sorting the original string ids, so they carry no
information about labels or train/test membership. They must never be used as features.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
EVENT_FILES = ["product_buy", "add_to_cart", "remove_from_cart", "search_query", "page_visit"]
SHORT = {"product_buy": "buy", "add_to_cart": "add", "remove_from_cart": "remove",
         "search_query": "search", "page_visit": "visit"}
VEC_DIM = 16


def load_config(path: str | Path = ROOT / "configs/base.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    cfg["T0"] = date.fromisoformat(cfg["dates"]["t0"])
    return cfg


CFG = load_config()
RAW = CFG["paths"]["raw"]
INTERIM = CFG["paths"]["interim"]
T0: date = CFG["T0"]


# ---------------------------------------------------------------- raw readers
def raw_users(name: str) -> pl.DataFrame:
    """name in {train_users, train_labels, test_users, sample_submission}."""
    return pl.read_csv(RAW / "users" / f"{name}.csv")


def raw_events(name: str) -> pl.LazyFrame:
    return pl.scan_parquet(RAW / "events" / f"{name}.parquet")


def parse_vec(col: str, prefix: str) -> list[pl.Expr]:
    """'[ 12 255 3 ...]' -> 16 UInt8 columns prefix00..prefix15."""
    toks = pl.col(col).str.extract_all(r"\d+")
    return [toks.list.get(i).cast(pl.UInt8).alias(f"{prefix}{i:02d}") for i in range(VEC_DIM)]


# ---------------------------------------------------------------- build
def _id_map(values: pl.Series, src: str, dst: str) -> pl.DataFrame:
    return (pl.DataFrame({src: values.unique().sort()})
            .with_row_index(dst).with_columns(pl.col(dst).cast(pl.Int32)))


def _with_dates(lf: pl.LazyFrame) -> pl.LazyFrame:
    d = pl.col("event_date").str.to_date("%Y-%m-%d")
    return lf.with_columns(d.alias("date")).with_columns(
        (pl.lit(T0) - pl.col("date")).dt.total_days().cast(pl.Int16).alias("dbt"))


def build_interim(force: bool = False) -> dict:
    """Type and cache all raw tables. Returns a small report dict."""
    from src.clean import enforce_before_t0

    INTERIM.mkdir(parents=True, exist_ok=True)
    if (INTERIM / "visit.parquet").exists() and not force:
        return {"cached": True}

    report: dict = {}
    tr = raw_users("train_users")["user_id"]
    te = raw_users("test_users")["user_id"]

    # --- collect all string ids
    ev_users, ev_skus = [], []
    for f in EVENT_FILES:
        ev_users.append(raw_events(f).select("user_id").unique().collect()["user_id"])
    for f in ["product_buy", "add_to_cart", "remove_from_cart"]:
        ev_skus.append(raw_events(f).select("sku_id").unique().collect()["sku_id"])
    ev_user_all = pl.concat(ev_users).unique()
    users = _id_map(pl.concat([tr, te, ev_user_all]), "user_id", "uid").with_columns(
        pl.col("user_id").is_in(tr.implode()).alias("in_train"),
        pl.col("user_id").is_in(te.implode()).alias("in_test"),
        pl.col("user_id").is_in(ev_user_all.implode()).alias("in_events"),
    )
    users.write_parquet(INTERIM / "users.parquet")

    props = raw_events("product_properties").collect()
    skus = _id_map(pl.concat([props["sku_id"], *ev_skus]), "sku_id", "sku")
    skus.write_parquet(INTERIM / "skus.parquet")
    cats = _id_map(props["category_id"], "category_id", "cat")
    cats.write_parquet(INTERIM / "categories.parquet")

    products = (props.join(skus, on="sku_id").join(cats, on="category_id")
                .select("sku", "cat", pl.col("price").cast(pl.Int16), *parse_vec("name", "n")))
    products.write_parquet(INTERIM / "products.parquet")
    report["products_dupe_sku"] = props.height - props["sku_id"].n_unique()

    umap = users.lazy().select("user_id", "uid")
    smap = skus.lazy()

    for f in ["product_buy", "add_to_cart", "remove_from_cart"]:
        lf = _with_dates(raw_events(f)).join(umap, on="user_id").join(smap, on="sku_id")
        df = lf.select("uid", "sku", "date", "dbt").collect()
        df, rep = enforce_before_t0(df, SHORT[f])
        report[SHORT[f]] = rep
        df.sort("uid", "date").write_parquet(INTERIM / f"{SHORT[f]}.parquet")

    # search: dedupe query strings -> q_id
    sq = raw_events("search_query")
    qmap = _id_map(sq.select("query").unique().collect()["query"], "query", "q_id")
    qmap.select("q_id", *parse_vec("query", "q")).write_parquet(INTERIM / "query_vectors.parquet")
    df = (_with_dates(sq).join(umap, on="user_id").join(qmap.lazy(), on="query")
          .select("uid", "date", "dbt", "q_id").collect())
    df, rep = enforce_before_t0(df, "search")
    report["search"] = rep
    df.sort("uid", "date").write_parquet(INTERIM / "search.parquet")

    pv = raw_events("page_visit")
    urls = _id_map(pv.select("url_id").unique().collect()["url_id"], "url_id", "url")
    urls.write_parquet(INTERIM / "urls.parquet")
    df = (_with_dates(pv).join(umap, on="user_id").join(urls.lazy(), on="url_id")
          .select("uid", "url", "date", "dbt", pl.col("page_visit_count").cast(pl.Int32).alias("cnt"))
          .collect())
    df, rep = enforce_before_t0(df, "visit")
    report["visit"] = rep
    df.sort("uid", "date").write_parquet(INTERIM / "visit.parquet")
    return report


DEDUP_TABLES = ["buy", "add", "remove", "search"]  # visit is already unique per (uid, date, url)


def build_dedup(force: bool = False) -> dict:
    """Write `{name}_dd.parquet`: exact-duplicate rows removed (day granularity).
    The raw tables are kept; the raw-vs-dedup choice is made per feature by CV (Phase 3)."""
    rep = {}
    for k in DEDUP_TABLES:
        out = INTERIM / f"{k}_dd.parquet"
        if out.exists() and not force:
            continue
        df = pl.read_parquet(INTERIM / f"{k}.parquet")
        dd = df.unique(maintain_order=True)
        dd.write_parquet(out)
        rep[k] = {"raw": df.height, "dedup": dd.height}
    return rep


# ---------------------------------------------------------------- cached readers
def load(name: str, lazy: bool = False) -> pl.DataFrame | pl.LazyFrame:
    """Load an interim table and re-assert the T0 rule on event tables."""
    p = INTERIM / f"{name}.parquet"
    if lazy:
        return pl.scan_parquet(p)
    df = pl.read_parquet(p)
    if "date" in df.columns:
        from src.clean import assert_before_t0
        assert_before_t0(df, name)
    return df


class Source:
    """The ONLY way feature families read data.

    Every event table is filtered to ``date < cutoff`` and ``dbt`` is recomputed relative to
    the cutoff (dbt = 1 is the day before the cutoff). With the default cutoff = T0 this is the
    production view; an earlier cutoff gives the historical snapshot used by Track B, using
    exactly the same feature code. ``interim`` can point to another directory (leakage tests).
    """

    def __init__(self, cutoff: date = T0, interim: Path = INTERIM):
        assert cutoff <= T0, "cutoff after T0 is never allowed"
        self.cutoff = cutoff
        self.interim = Path(interim)
        self.dropped: dict[str, int] = {}
        self._cache: dict[str, pl.DataFrame] = {}

    def load(self, name: str) -> pl.DataFrame:
        if name in self._cache:
            return self._cache[name]
        df = pl.read_parquet(self.interim / f"{name}.parquet")
        if "date" in df.columns:
            n = df.height
            df = df.filter(pl.col("date").is_not_null() & (pl.col("date") < self.cutoff))
            self.dropped[name] = n - df.height
            df = df.with_columns((pl.lit(self.cutoff) - pl.col("date")).dt.total_days().cast(pl.Int16).alias("dbt"))
            mx = df["date"].max()
            assert mx is None or mx < self.cutoff, f"{name}: max(date)={mx} >= cutoff {self.cutoff}"
        self._cache[name] = df
        return df

    def users(self) -> pl.DataFrame:
        """Train ∪ test users (uid only). Membership flags are deliberately NOT exposed."""
        u = self.load("users")
        return u.filter(pl.col("in_train") | pl.col("in_test")).select("uid").sort("uid")
