"""Unit and raw-immutability tests for ``src.clean`` and ``src.io.build_interim``."""
from __future__ import annotations

from datetime import date

import polars as pl
import pytest

import src.io as sio
import src.labels as slabels
from src.clean import (
    FEATURE_START,
    assert_before_t0,
    assert_raw_unchanged,
    clean_page_visit,
    clean_strings,
    enforce_before_t0,
    parse_event_dates,
    raw_file_hashes,
    validate_product_properties,
    validate_vectors,
)
from src.io import T0


def _vec_str(vals: list[int | str]) -> str:
    return "[" + " ".join(str(v) for v in vals) + "]"


def test_clean_strings_strips_and_drops_blanks_and_nulls():
    df = pl.DataFrame(
        {
            "user_id": [" u1 ", "u2", "   ", None, "u5"],
            "sku_id": ["s1", "", "s3", "s4", " s5"],
            "val": [1, 2, 3, 4, 5],
        }
    )
    out, rep = clean_strings(df, ["user_id", "sku_id"], "test")
    assert out["user_id"].to_list() == ["u1", "u5"]
    assert out["sku_id"].to_list() == ["s1", "s5"]
    assert out["val"].to_list() == [1, 5]
    assert rep == {
        "rows_in": 5,
        "rows_out": 2,
        "dropped_null_or_blank": 3,
        "stripped_values": 3,
        "empty_to_null": 2,
        "per_col_nulls": {"user_id": 2, "sku_id": 1},
    }


def test_clean_strings_empty_dataframe():
    df = pl.DataFrame({"user_id": pl.Series([], dtype=pl.String), "x": pl.Series([], dtype=pl.Int32)})
    out, rep = clean_strings(df, ["user_id"], "empty")
    assert out.height == 0
    assert rep == {
        "rows_in": 0,
        "rows_out": 0,
        "dropped_null_or_blank": 0,
        "stripped_values": 0,
        "empty_to_null": 0,
        "per_col_nulls": {"user_id": 0},
    }


def test_parse_event_dates_valid_and_invalid():
    df = pl.DataFrame(
        {
            "event_date": ["2022-11-09", "2022-06-23", "2022-13-01", "bad", "2022/11/01", None]
        }
    )
    parsed, rep = parse_event_dates(df, "dt_test")
    assert rep == {"rows": 6, "null_date_strings": 1, "invalid_date_strings": 3}
    assert parsed["date"].to_list()[:2] == [date(2022, 11, 9), date(2022, 6, 23)]
    assert parsed["dbt"].to_list()[:2] == [1, 140]
    assert parsed["date"].null_count() == 4

    cleaned, erep = enforce_before_t0(parsed, "dt_test")
    assert cleaned.height == 2
    assert erep["dropped_ge_t0_or_null"] == 4


def test_enforce_before_t0_and_feature_start_reporting():
    df = pl.DataFrame(
        {
            "date": [date(2022, 6, 22), FEATURE_START, date(2022, 11, 9), T0, None],
        }
    )
    out, rep = enforce_before_t0(df, "win")
    assert out.height == 3
    assert rep["dropped_ge_t0_or_null"] == 2
    assert rep["before_feature_start"] == 1
    assert rep["min_date"] == "2022-06-22"
    assert rep["max_date"] == "2022-11-10"

    with pytest.raises(AssertionError):
        assert_before_t0(df, "win")


def test_validate_vectors_valid():
    df = pl.DataFrame(
        {
            "vec": [
                _vec_str(list(range(16))),
                "[  0  12 255   3   4   5   6   7   8   9  10  11  12  13  14 255 ]",
            ]
        }
    )
    rep = validate_vectors(df, "vec", "test", dim=16, vmin=0, vmax=255)
    assert rep == {
        "rows": 2,
        "null_count": 0,
        "bad_format": 0,
        "wrong_length": 0,
        "out_of_range": 0,
        "dim": 16,
        "vmin": 0,
        "vmax": 255,
    }


@pytest.mark.parametrize(
    "bad_vec",
    [
        _vec_str(list(range(15))),
        _vec_str(list(range(17))),
        _vec_str([-1] + [0] * 15),
        _vec_str([256] + [0] * 15),
        _vec_str(["1.5"] + [0] * 15),
        _vec_str(["abc"] + [0] * 15),
        "[]",
        "1 " * 15 + "1",
        "[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]",
        "[" + " ".join(["99999999999999999999999"] + ["0"] * 15) + "]",
        None,
    ],
)
def test_validate_vectors_rejects_invalid(bad_vec):
    df = pl.DataFrame({"vec": [bad_vec]}, schema={"vec": pl.String})
    with pytest.raises(AssertionError):
        validate_vectors(df, "vec", "bad", dim=16, vmin=0, vmax=255)


def test_clean_page_visit_invalid_counts_and_duplicates():
    d1, d2 = date(2022, 11, 1), date(2022, 11, 2)
    df = pl.DataFrame(
        {
            "uid": pl.Series([1, 1, 2, 3, 4, 5], dtype=pl.Int32),
            "url": pl.Series([10, 10, 20, 30, 40, 50], dtype=pl.Int32),
            "date": [d1, d1, d2, d1, d1, d1],
            "dbt": pl.Series([9, 9, 8, 9, 9, 9], dtype=pl.Int16),
            "cnt": pl.Series([2, 3, 4, 0, -5, None], dtype=pl.Int32),
        }
    )
    out, rep = clean_page_visit(df, "visit_test")
    assert rep == {
        "rows_in": 6,
        "rows_out": 2,
        "dropped_invalid_cnt": 3,
        "aggregated_duplicate_rows": 1,
        "cnt_min": 4,
        "cnt_max": 5,
    }
    assert out.schema["cnt"] == pl.Int32
    assert out.sort("uid")["cnt"].to_list() == [5, 4]

    # Already-unique positive frame is returned untouched
    uniq_out, uniq_rep = clean_page_visit(out, "visit_uniq")
    assert uniq_rep["dropped_invalid_cnt"] == 0
    assert uniq_rep["aggregated_duplicate_rows"] == 0
    assert uniq_out.equals(out)


def test_validate_product_properties_valid_and_invalid():
    valid = pl.DataFrame(
        {
            "sku_id": ["s1", "s2"],
            "category_id": ["c1", "c2"],
            "price": pl.Series([0, 99], dtype=pl.Int64),
            "name": [_vec_str([1] * 16), _vec_str([2] * 16)],
        }
    )
    rep = validate_product_properties(valid, "props_ok")
    assert rep == {
        "rows": 2,
        "null_counts": {"sku_id": 0, "category_id": 0, "price": 0, "name": 0},
        "dupe_sku": 0,
        "dupe_sku_cat_name": 0,
        "negative_price": 0,
        "outside_0_99": 0,
        "price_min": 0,
        "price_max": 99,
        "n_categories": 2,
    }

    bad_cases = [
        # duplicate sku_id
        pl.DataFrame(
            {
                "sku_id": ["s1", "s1"],
                "category_id": ["c1", "c2"],
                "price": [10, 20],
                "name": ["a", "b"],
            }
        ),
        # negative price
        pl.DataFrame(
            {
                "sku_id": ["s1"],
                "category_id": ["c1"],
                "price": [-1],
                "name": ["a"],
            }
        ),
        # price > 99
        pl.DataFrame(
            {
                "sku_id": ["s1"],
                "category_id": ["c1"],
                "price": [100],
                "name": ["a"],
            }
        ),
        # null price
        pl.DataFrame(
            {
                "sku_id": ["s1"],
                "category_id": ["c1"],
                "price": pl.Series([None], dtype=pl.Int64),
                "name": ["a"],
            }
        ),
        # float price
        pl.DataFrame(
            {
                "sku_id": ["s1"],
                "category_id": ["c1"],
                "price": [10.5],
                "name": ["a"],
            }
        ),
        # null sku_id
        pl.DataFrame(
            {
                "sku_id": pl.Series([None], dtype=pl.String),
                "category_id": ["c1"],
                "price": [10],
                "name": ["a"],
            }
        ),
    ]
    for bad in bad_cases:
        with pytest.raises(AssertionError):
            validate_product_properties(bad, "props_bad")


def test_clean_module_never_reads_labels_or_membership(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("cleaning functions must never read labels or user membership files")

    monkeypatch.setattr(slabels, "load_labels", boom)
    monkeypatch.setattr(slabels, "raw_users", boom)
    monkeypatch.setattr(sio, "raw_users", boom)

    props = pl.DataFrame(
        {
            "sku_id": ["s1"],
            "category_id": ["c1"],
            "price": [42],
            "name": [_vec_str([7] * 16)],
        }
    )
    props, _ = clean_strings(props, ["sku_id", "category_id", "name"], "props")
    validate_product_properties(props, "props")
    validate_vectors(props, "name", "props")

    ev = pl.DataFrame(
        {
            "uid": pl.Series([0], dtype=pl.Int32),
            "url": pl.Series([0], dtype=pl.Int32),
            "event_date": ["2022-11-09"],
            "cnt": pl.Series([1], dtype=pl.Int32),
        }
    )
    ev, _ = clean_strings(ev, ["event_date"], "ev")
    ev, _ = parse_event_dates(ev, "ev")
    ev, _ = enforce_before_t0(ev, "ev")
    clean_page_visit(ev.select("uid", "url", "date", "dbt", "cnt"), "ev")


def test_raw_file_hashes_detects_modification(tmp_path):
    f1 = tmp_path / "a.txt"
    f1.write_text("hello")
    before = raw_file_hashes(tmp_path)
    assert_raw_unchanged(before, tmp_path)

    f1.write_text("tampered")
    with pytest.raises(AssertionError, match="modified=\\['a.txt'\\]"):
        assert_raw_unchanged(before, tmp_path)

    f1.write_text("hello")
    (tmp_path / "extra.txt").write_text("new")
    with pytest.raises(AssertionError, match="added=\\['extra.txt'\\]"):
        assert_raw_unchanged(before, tmp_path)


def test_raw_files_unchanged_after_build_interim(tmp_path, monkeypatch):
    before = raw_file_hashes()
    monkeypatch.setattr(sio, "INTERIM", tmp_path)
    rep = sio.build_interim(force=True)
    assert_raw_unchanged(before)

    expected_heights = {
        "users": 462_075,
        "products": 1_260_365,
        "categories": 6_774,
        "query_vectors": 594_926,
        "buy": 676_770,
        "add": 1_464_916,
        "remove": 653_778,
        "search": 2_376_506,
        "visit": 8_988_616,
    }
    for name, n in expected_heights.items():
        df = pl.read_parquet(tmp_path / f"{name}.parquet")
        assert df.height == n, f"{name}: got {df.height}, expected {n}"
        if "date" in df.columns:
            assert df["date"].max() < T0, f"{name}: max date >= {T0}"

    assert rep["products_dupe_sku"] == 0
    for k in ("buy", "add", "remove", "search", "visit"):
        assert rep[k]["dropped_ge_t0_or_null"] == 0
        assert rep[k]["strings"]["dropped_null_or_blank"] == 0
        assert rep[k]["dates"]["invalid_date_strings"] == 0
