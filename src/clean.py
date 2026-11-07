"""Leakage rule 1: every event used for features must satisfy event_date < T0."""
from __future__ import annotations

from datetime import date

import polars as pl

from src.io import CFG, T0

FEATURE_START = date.fromisoformat(CFG["dates"]["feature_start"])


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
