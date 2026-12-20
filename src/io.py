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
    """Type, validate, clean, and cache all raw tables. Returns a report dict."""
    from src.clean import (
        clean_page_visit,
        clean_strings,
        enforce_before_t0,
        parse_event_dates,
        validate_product_properties,
        validate_vectors,
    )

    INTERIM.mkdir(parents=True, exist_ok=True)
    if (INTERIM / "visit.parquet").exists() and not force:
        return {"cached": True}

    report: dict = {}
    tr_s = raw_users("train_users")["user_id"].str.strip_chars()
    tr = tr_s.filter(tr_s.is_not_null() & (tr_s != ""))
    te_s = raw_users("test_users")["user_id"].str.strip_chars()
    te = te_s.filter(te_s.is_not_null() & (te_s != ""))

    # --- collect all string ids
    ev_users, ev_skus = [], []
    for f in EVENT_FILES:
        s = raw_events(f).select(pl.col("user_id").str.strip_chars().alias("user_id")).unique().collect()["user_id"]
        ev_users.append(s.filter(s.is_not_null() & (s != "")))
    for f in ["product_buy", "add_to_cart", "remove_from_cart"]:
        s = raw_events(f).select(pl.col("sku_id").str.strip_chars().alias("sku_id")).unique().collect()["sku_id"]
        ev_skus.append(s.filter(s.is_not_null() & (s != "")))
    ev_user_all = pl.concat(ev_users).unique()
    users = _id_map(pl.concat([tr, te, ev_user_all]), "user_id", "uid").with_columns(
        pl.col("user_id").is_in(tr.implode()).alias("in_train"),
        pl.col("user_id").is_in(te.implode()).alias("in_test"),
        pl.col("user_id").is_in(ev_user_all.implode()).alias("in_events"),
    )
    users.write_parquet(INTERIM / "users.parquet")

    props = raw_events("product_properties").collect()
    props, rep_pstr = clean_strings(props, ["sku_id", "category_id", "name"], "product_properties")
    rep_prop = validate_product_properties(props, "product_properties")
    rep_pvec = validate_vectors(props, "name", "product_properties", dim=VEC_DIM)

    skus = _id_map(pl.concat([props["sku_id"], *ev_skus]), "sku_id", "sku")
    skus.write_parquet(INTERIM / "skus.parquet")
    cats = _id_map(props["category_id"], "category_id", "cat")
    cats.write_parquet(INTERIM / "categories.parquet")

    products = (props.join(skus, on="sku_id").join(cats, on="category_id")
                .select("sku", "cat", pl.col("price").cast(pl.Int16), *parse_vec("name", "n")))
    products.write_parquet(INTERIM / "products.parquet")
    report["products_dupe_sku"] = rep_prop["dupe_sku"]
    report["product_properties"] = {**rep_prop, "strings": rep_pstr, "vectors": rep_pvec}

    umap = users.select("user_id", "uid")

    for f in ["product_buy", "add_to_cart", "remove_from_cart"]:
        raw_df = raw_events(f).collect()
        raw_df, rep_str = clean_strings(raw_df, ["user_id", "sku_id", "event_date"], SHORT[f])
        raw_df, rep_dt = parse_event_dates(raw_df, SHORT[f])
        df = (raw_df.join(umap, on="user_id").join(skus, on="sku_id")
              .select("uid", "sku", "date", "dbt"))
        df, rep = enforce_before_t0(df, SHORT[f])
        report[SHORT[f]] = {**rep, "strings": rep_str, "dates": rep_dt}
        df.sort("uid", "date").write_parquet(INTERIM / f"{SHORT[f]}.parquet")

    # search: dedupe query strings -> q_id
    sq_df = raw_events("search_query").collect()
    sq_df, rep_str = clean_strings(sq_df, ["user_id", "query", "event_date"], "search")
    qmap = _id_map(sq_df["query"], "query", "q_id")
    rep_qvec = validate_vectors(qmap, "query", "search_query", dim=VEC_DIM)
    qmap.select("q_id", *parse_vec("query", "q")).write_parquet(INTERIM / "query_vectors.parquet")
    sq_df, rep_dt = parse_event_dates(sq_df, "search")
    df = (sq_df.join(umap, on="user_id").join(qmap, on="query")
          .select("uid", "date", "dbt", "q_id"))
    df, rep = enforce_before_t0(df, "search")
    report["search"] = {**rep, "strings": rep_str, "dates": rep_dt, "vectors": rep_qvec}
    df.sort("uid", "date").write_parquet(INTERIM / "search.parquet")

    pv_df = raw_events("page_visit").collect()
    pv_df, rep_str = clean_strings(pv_df, ["user_id", "url_id", "event_date"], "visit")
    urls = _id_map(pv_df["url_id"], "url_id", "url")
    urls.write_parquet(INTERIM / "urls.parquet")
    pv_df, rep_dt = parse_event_dates(pv_df, "visit")
    df = (pv_df.join(umap, on="user_id").join(urls, on="url_id")
          .select("uid", "url", "date", "dbt", pl.col("page_visit_count").cast(pl.Int32).alias("cnt")))
    df, rep = enforce_before_t0(df, "visit")
    df, rep_pv = clean_page_visit(df, "visit")
    report["visit"] = {**rep, "strings": rep_str, "dates": rep_dt, "page_visit": rep_pv}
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
