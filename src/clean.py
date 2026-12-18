"""Data cleaning, schema validation, and leakage guards (raw files stay read-only)."""
from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import polars as pl

from src.io import CFG, T0

FEATURE_START = date.fromisoformat(CFG["dates"]["feature_start"])
_VEC_RE = r"^\[\s*-?\d+(?:\s+-?\d+)*\s*\]$"


def clean_strings(df: pl.DataFrame, cols: list[str], name: str) -> tuple[pl.DataFrame, dict]:
    """Strip whitespace, map blank strings to null, and drop rows with nulls in ``cols``."""
    rows_in = df.height
    if rows_in == 0 or not cols:
        return df, {
            "rows_in": rows_in,
            "rows_out": rows_in,
            "dropped_null_or_blank": 0,
            "stripped_values": 0,
            "empty_to_null": 0,
            "per_col_nulls": {c: 0 for c in cols},
        }

    stats_exprs = []
    cleaned_exprs = []
    for c in cols:
        col_expr = pl.col(c).cast(pl.String) if df.schema[c] == pl.Null else pl.col(c)
        stripped = col_expr.str.strip_chars()
        stats_exprs.append((col_expr.is_not_null() & (col_expr != stripped)).sum().alias(f"__s_{c}"))
        stats_exprs.append((col_expr.is_not_null() & (stripped == "")).sum().alias(f"__e_{c}"))
        cleaned_exprs.append(pl.when(stripped == "").then(None).otherwise(stripped).alias(c))

    stats = df.select(stats_exprs)
    stripped_values = sum(int(stats[f"__s_{c}"][0]) for c in cols)
    empty_to_null = sum(int(stats[f"__e_{c}"][0]) for c in cols)

    cleaned = df.with_columns(cleaned_exprs)
    per_col_nulls = {c: int(cleaned[c].null_count()) for c in cols}
    out = cleaned.drop_nulls(subset=cols) if any(per_col_nulls.values()) else cleaned
    n_drop = rows_in - out.height
    if n_drop:
        print(f"[clean] {name}: dropping {n_drop} rows with null/blank string in {cols}")
    rep = {
        "rows_in": rows_in,
        "rows_out": out.height,
        "dropped_null_or_blank": n_drop,
        "stripped_values": stripped_values,
        "empty_to_null": empty_to_null,
        "per_col_nulls": per_col_nulls,
    }
    return out, rep


def parse_event_dates(
    df: pl.DataFrame, name: str, col: str = "event_date"
) -> tuple[pl.DataFrame, dict]:
    """Parse strict YYYY-MM-DD strings into ``date`` and integer ``dbt`` (days before T0)."""
    n_null = int(df[col].null_count())
    str_col = pl.col(col).cast(pl.String) if df.schema[col] == pl.Null else pl.col(col)
    parsed = df.with_columns(str_col.str.to_date("%Y-%m-%d", strict=False).alias("date"))
    n_invalid = int(parsed.filter(pl.col(col).is_not_null() & pl.col("date").is_null()).height)
    if n_invalid:
        print(f"[clean] {name}: {n_invalid} invalid date strings in {col!r} (parsed as null)")
    out = parsed.with_columns(
        (pl.lit(T0) - pl.col("date")).dt.total_days().cast(pl.Int16).alias("dbt")
    )
    rep = {
        "rows": df.height,
        "null_date_strings": n_null,
        "invalid_date_strings": n_invalid,
    }
    return out, rep


def validate_vectors(
    df: pl.DataFrame, col: str, name: str, dim: int = 16, vmin: int = 0, vmax: int = 255
) -> dict:
    """Assert bracketed PQ code strings have ``dim`` integer entries in ``[vmin, vmax]``."""
    rows = df.height
    null_count = int(df[col].null_count())
    bad_format = 0
    wrong_length = 0
    out_of_range = 0

    if rows > null_count:
        non_null = df.filter(pl.col(col).is_not_null())
        fmt_mask = pl.col(col).str.contains(_VEC_RE)
        fmt_ok = non_null.filter(fmt_mask)
        bad_format = non_null.height - fmt_ok.height
        if fmt_ok.height > 0:
            nums = fmt_ok.select(
                pl.col(col).str.extract_all(r"-?\d+").cast(pl.List(pl.Int64), strict=False).alias("nums")
            )
            chk = nums.select(
                (pl.col("nums").list.len() != dim).sum().alias("wrong_len"),
                (
                    (pl.col("nums").list.min() < vmin)
                    | (pl.col("nums").list.max() > vmax)
                    | pl.col("nums").list.eval(pl.element().is_null()).list.any()
                )
                .fill_null(False)
                .sum()
                .alias("oor"),
            )
            wrong_length = int(chk["wrong_len"][0])
            out_of_range = int(chk["oor"][0])

    assert (
        null_count == 0 and bad_format == 0 and wrong_length == 0 and out_of_range == 0
    ), (
        f"{name}.{col}: invalid vectors (null={null_count}, bad_format={bad_format}, "
        f"wrong_length={wrong_length}, out_of_range={out_of_range})"
    )
    return {
        "rows": rows,
        "null_count": null_count,
        "bad_format": bad_format,
        "wrong_length": wrong_length,
        "out_of_range": out_of_range,
        "dim": dim,
        "vmin": vmin,
        "vmax": vmax,
    }


def clean_page_visit(df: pl.DataFrame, name: str = "visit") -> tuple[pl.DataFrame, dict]:
    """Ensure positive visit counts and aggregate any duplicate (uid, date, url) triples."""
    rows_in = df.height
    valid = df.filter(pl.col("cnt").is_not_null() & (pl.col("cnt") > 0))
    dropped_invalid_cnt = rows_in - valid.height
    if dropped_invalid_cnt:
        print(f"[clean] {name}: dropping {dropped_invalid_cnt} rows with null or <= 0 visit count")

    n_dupes = valid.height - valid.select("uid", "date", "url").n_unique()
    if n_dupes > 0:
        print(f"[clean] {name}: aggregating {n_dupes} duplicate (uid, date, url) rows")
        out = valid.group_by("uid", "url", "date", "dbt", maintain_order=True).agg(
            pl.col("cnt").sum().cast(pl.Int32).alias("cnt")
        )
    else:
        out = valid

    assert out["cnt"].null_count() == 0, f"{name}: null cnt after cleaning"
    assert out.height == 0 or int(out["cnt"].min()) >= 1, f"{name}: non-positive cnt after cleaning"
    rep = {
        "rows_in": rows_in,
        "rows_out": out.height,
        "dropped_invalid_cnt": dropped_invalid_cnt,
        "aggregated_duplicate_rows": n_dupes,
        "cnt_min": int(out["cnt"].min()) if out.height else None,
        "cnt_max": int(out["cnt"].max()) if out.height else None,
    }
    return out, rep


def validate_product_properties(
    df: pl.DataFrame, name: str = "product_properties"
) -> dict:
    """Validate product catalog schema, uniqueness, and 2-digit price bucket bounds."""
    req = {"sku_id", "category_id", "price", "name"}
    missing = req - set(df.columns)
    assert not missing, f"{name}: missing columns {sorted(missing)}"

    null_counts = {c: int(df[c].null_count()) for c in ("sku_id", "category_id", "price", "name")}
    assert all(v == 0 for v in null_counts.values()), f"{name}: null values {null_counts}"
    assert df.schema["price"].is_integer(), f"{name}: price dtype must be integer, got {df.schema['price']}"

    if df.height:
        chk = df.select(
            (pl.col("price") < 0).sum().alias("neg"),
            ((pl.col("price") < 0) | (pl.col("price") > 99)).sum().alias("oor"),
            pl.col("price").min().alias("pmin"),
            pl.col("price").max().alias("pmax"),
        )
        negative_price = int(chk["neg"][0])
        outside_0_99 = int(chk["oor"][0])
        price_min: int | None = int(chk["pmin"][0])
        price_max: int | None = int(chk["pmax"][0])
    else:
        negative_price = outside_0_99 = 0
        price_min = price_max = None

    dupe_sku = df.height - df["sku_id"].n_unique()
    dupe_sku_cat_name = df.height - df.select("sku_id", "category_id", "name").n_unique()

    assert negative_price == 0, f"{name}: {negative_price} negative prices"
    assert outside_0_99 == 0, f"{name}: {outside_0_99} prices outside [0, 99]"
    assert dupe_sku == 0, f"{name}: {dupe_sku} duplicate sku_id rows"
    assert dupe_sku_cat_name == 0, f"{name}: {dupe_sku_cat_name} duplicate (sku_id, category_id, name) rows"

    return {
        "rows": df.height,
        "null_counts": null_counts,
        "dupe_sku": dupe_sku,
        "dupe_sku_cat_name": dupe_sku_cat_name,
        "negative_price": negative_price,
        "outside_0_99": outside_0_99,
        "price_min": price_min,
        "price_max": price_max,
        "n_categories": int(df["category_id"].n_unique()),
    }


def raw_file_hashes(raw_dir: Path | None = None) -> dict[str, str]:
    """Return sorted {relative_posix_path: sha256} for all non-hidden files under ``raw_dir``."""
    root = Path(raw_dir) if raw_dir is not None else CFG["paths"]["raw"]
    assert root.is_dir(), f"raw_dir not found: {root}"
    hashes: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == ".DS_Store":
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        hashes[p.relative_to(root).as_posix()] = h.hexdigest()
    return hashes


def assert_raw_unchanged(before: dict[str, str], raw_dir: Path | None = None) -> None:
    """Assert that every file under ``raw_dir`` matches ``before`` SHA-256 hashes."""
    after = raw_file_hashes(raw_dir)
    if after == before:
        return
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    raise AssertionError(
        f"data/raw changed: added={added}, removed={removed}, modified={modified}"
    )


def enforce_before_t0(df: pl.DataFrame, name: str) -> tuple[pl.DataFrame, dict]:
    """Drop (and report) rows with date >= T0 or null date; flag rows before the feature start."""
    n = df.height
    bad = df.filter(pl.col("date").is_null() | (pl.col("date") >= T0))
    rep = {
        "rows": n,
        "dropped_ge_t0_or_null": bad.height,
        "before_feature_start": df.filter(pl.col("date") < FEATURE_START).height,
        "min_date": str(df["date"].min()),
        "max_date": str(df["date"].max()),
    }
    if bad.height:
        print(f"[clean] {name}: dropping {bad.height} rows with date >= {T0} or null")
    out = df.filter(pl.col("date").is_not_null() & (pl.col("date") < T0))
    assert_before_t0(out, name)
    return out, rep


def assert_before_t0(df: pl.DataFrame, name: str = "") -> None:
    mx = df["date"].max()
    assert mx is None or mx < T0, f"{name}: max(date)={mx} violates < {T0}"
    assert df["date"].null_count() == 0, f"{name}: null dates"
