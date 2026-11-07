"""Leakage tests (AGENTS.md Section 2). Run: ``pytest -q tests/test_leakage.py``

For every feature family (and variant) in src.features.FAMILIES whose module exists:

1. Future events: a copy of data/interim gets fake events dated T0 … 2022-12-01 appended to
   every event table (raw and dedup), on real train AND test users, real skus/urls/queries.
   The family recomputed on that copy must be bit-identical to the clean build (rules 1, 3).
2. Sealing: during that recomputation, reading labels, user CSVs or ANY real file under
   data/raw, data/interim, data/features raises, so a family cannot bypass Source (rule 2).
3. Membership: in the copy, the in_train / in_test flags are swapped. Output must not change
   (rule 2: no feature may use train/test membership).
4. Historical cutoff c = 2022-10-26: the family computed at c on a copy with extra events in
   [c, 2022-12-01] must equal the family computed at c on clean data (Track B snapshot rule).

A family that passes gets a code-hash stamp; src.build_features refuses unstamped families.
"""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import src.io as sio
import src.labels as slabels
from src import features as F
from src.clean import enforce_before_t0
from src.io import INTERIM, T0, Source

EVENT_TABLES = ["buy", "add", "remove", "search", "visit", "buy_dd", "add_dd", "remove_dd", "search_dd"]
CUT = date(2022, 10, 26)
N_FAKE = 50_000


def _available():
    out = []
    for name, mod in F.FAMILIES.items():
        if importlib.util.find_spec(mod) is None:
            continue
        for v in F.variants(name):
            out.append((name, v))
    return out


def _fake_rows(df: pl.DataFrame, start: date, end: date, rng: np.random.Generator) -> pl.DataFrame:
    """Rows shaped like df, with real ids, dated uniformly in [start, end]."""
    idx = rng.integers(0, df.height, N_FAKE)
    fake = df[idx]
    days = rng.integers(0, (end - start).days + 1, N_FAKE)
    dates = pl.Series("date", [start + timedelta(days=int(d)) for d in days])
    # shuffle user ids independently, so fake events hit users with other histories too
    uids = df["uid"].sample(N_FAKE, with_replacement=True, seed=int(rng.integers(1e9)))
    fake = fake.with_columns(dates, uids.alias("uid"))
    if "cnt" in fake.columns:
        fake = fake.with_columns(pl.lit(50, dtype=fake.schema["cnt"]).alias("cnt"))
    fake = fake.with_columns((pl.lit(T0) - pl.col("date")).dt.total_days().cast(pl.Int16).alias("dbt"))
    return pl.concat([df, fake.select(df.columns)])


def _tampered_copy(dst, start: date, end: date, seed: int):
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for p in INTERIM.glob("*.parquet"):
        name = p.stem
        if name in EVENT_TABLES:
            _fake_rows(pl.read_parquet(p), start, end, rng).write_parquet(dst / p.name)
        elif name == "users":
            u = pl.read_parquet(p)
            u.with_columns(pl.col("in_test").alias("in_train"), pl.col("in_train").alias("in_test")) \
             .write_parquet(dst / p.name)
        else:
            shutil.copy(p, dst / p.name)
    return dst


@pytest.fixture(scope="session")
def future_dir(tmp_path_factory):
    return _tampered_copy(tmp_path_factory.mktemp("future"), T0, date(2022, 12, 1), 0)


@pytest.fixture(scope="session")
def cut_dir(tmp_path_factory):
    return _tampered_copy(tmp_path_factory.mktemp("cut"), CUT, date(2022, 12, 1), 1)


SEALED = [sio.ROOT / "data" / d for d in ("raw", "interim", "features")] + [sio.ROOT / "data" / "folds.parquet"]


def seal(monkeypatch):
    """From now on: reading labels, user files, or ANY real data file raises.
    The tampered computation may only see data through Source(interim=<tampered copy>)."""
    def boom(*a, **k):
        raise AssertionError("labels / user files must not be read while computing features")
    monkeypatch.setattr(slabels, "load_labels", boom)
    monkeypatch.setattr(slabels, "raw_users", boom)
    monkeypatch.setattr(sio, "raw_users", boom)
    for fn in ("read_parquet", "scan_parquet", "read_csv", "scan_csv"):
        real = getattr(pl, fn)

        def guarded(path, *a, _real=real, _fn=fn, **k):
            rp = pathlib.Path(str(path)).resolve()
            if any(rp == s or s in rp.parents for s in SEALED):
                raise AssertionError(f"{_fn}({rp}) bypasses Source / reads sealed data")
            return _real(path, *a, **k)
        monkeypatch.setattr(pl, fn, guarded)


# ---------------------------------------------------------------- loader-level
def test_enforce_before_t0_drops_future_rows():
    df = pl.DataFrame({"date": [date(2022, 11, 9), T0, date(2022, 11, 23), None]})
    out, rep = enforce_before_t0(df, "t")
    assert out.height == 1 and rep["dropped_ge_t0_or_null"] == 3


def test_interim_tables_before_t0():
    for t in EVENT_TABLES:
        mx = pl.read_parquet(INTERIM / f"{t}.parquet", columns=["date"])["date"].max()
        assert mx < T0, t


def test_source_rejects_cutoff_after_t0():
    with pytest.raises(AssertionError):
        Source(cutoff=T0 + timedelta(days=1))


# ---------------------------------------------------------------- family-level
def _check(compute, variant, future_dir, cut_dir, monkeypatch):
    clean = compute(Source(), variant)
    clean_c = compute(Source(CUT), variant)

    seal(monkeypatch)
    src_f = Source(T0, future_dir)
    tampered = compute(src_f, variant)
    touched = {k: v for k, v in src_f.dropped.items() if k in EVENT_TABLES}
    assert touched and all(v > 0 for v in touched.values()), f"fake rows not seen/dropped: {touched}"
    assert_frame_equal(clean, tampered, check_exact=True)

    tampered_c = compute(Source(CUT, cut_dir), variant)
    assert_frame_equal(clean_c, tampered_c, check_exact=True)
    # the snapshot at CUT must actually differ from T0 (sanity: cutoff is honoured)
    assert not clean_c.equals(clean)


@pytest.mark.parametrize("name,variant", _available())
def test_family_leak_free(name, variant, future_dir, cut_dir, monkeypatch):
    _check(F.module(name).compute, variant, future_dir, cut_dir, monkeypatch)
    F.write_stamp(name, variant)


# ---------------------------------------------------------------- the harness itself must catch leaks
def _leaky_bypass(src, v):          # reads the interim file directly, ignoring Source
    b = src.load("buy")
    raw = pl.read_parquet(sio.INTERIM / "add.parquet")
    return src.users().join(b.group_by("uid").len(), on="uid", how="left") \
        .join(raw.group_by("uid").agg(pl.len().alias("a")), on="uid", how="left")


def _leaky_membership(src, v):      # uses the train/test flag
    src.load("buy")
    u = src.load("users").select("uid", pl.col("in_train").cast(pl.Int8).alias("is_train"))
    return src.users().join(u, on="uid", how="left")


def _leaky_labels(src, v):          # reads labels
    src.load("buy")
    lab = slabels.load_labels()
    return src.users().join(lab.select("uid", "y"), on="uid", how="left")


@pytest.mark.parametrize("fn", [_leaky_bypass, _leaky_membership, _leaky_labels])
def test_harness_detects_leaks(fn, future_dir, cut_dir, monkeypatch):
    with pytest.raises(AssertionError):
        _check(fn, None, future_dir, cut_dir, monkeypatch)
