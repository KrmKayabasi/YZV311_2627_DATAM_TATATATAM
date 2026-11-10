"""Labels and user files. train_labels.csv is the ONLY label source and is used only as y."""
from __future__ import annotations

import polars as pl

from src.io import CFG, raw_users

EXP = CFG["expected_counts"]
TARGET = "purchase_next_14d"


def check_user_files() -> dict:
    """Assert the Section 0 facts; return a report dict."""
    tr = raw_users("train_users")
    lab = raw_users("train_labels")
    te = raw_users("test_users")
    sub = raw_users("sample_submission")

    assert tr.columns == ["user_id"], tr.columns
    assert lab.columns == ["user_id", TARGET], lab.columns
    assert te.columns == ["user_id"], te.columns
    assert sub.columns == ["user_id", TARGET], sub.columns

    assert tr.height == EXP["train_users"] and tr["user_id"].n_unique() == tr.height
    assert lab.height == EXP["train_users"], lab.height
    assert lab["user_id"].n_unique() == lab.height, "duplicate user_id in labels"
    assert set(lab[TARGET].unique().to_list()) == {0, 1}
    assert lab[TARGET].null_count() == 0
    assert int(lab[TARGET].sum()) == EXP["train_pos"]
    assert lab.height - int(lab[TARGET].sum()) == EXP["train_neg"]
    assert set(lab["user_id"]) == set(tr["user_id"]), "labels vs train_users mismatch"

    assert te.height == EXP["test_users"] and te["user_id"].n_unique() == te.height
    assert not set(te["user_id"]) & set(tr["user_id"]), "train/test overlap"
    assert sub.height == te.height and sub["user_id"].n_unique() == sub.height
    assert set(sub["user_id"]) == set(te["user_id"]), "sample_submission vs test_users mismatch"

    return {
        "train_users": tr.height,
        "train_pos": int(lab[TARGET].sum()),
        "train_pos_rate": float(lab[TARGET].mean()),
        "test_users": te.height,
        "train_test_overlap": 0,
        "labels_same_order_as_train_users": lab["user_id"].equals(tr["user_id"]),
        "sample_sub_same_order_as_test_users": sub["user_id"].equals(te["user_id"]),
        "sample_sub_values": sub[TARGET].unique().to_list()[:5],
    }


def load_labels() -> pl.DataFrame:
    """user_id, uid, y for the training users."""
    from src.io import load
    users = load("users").select("user_id", "uid")
    lab = raw_users("train_labels").rename({TARGET: "y"})
    out = lab.join(users, on="user_id", how="left")
    assert out["uid"].null_count() == 0
    return out.select("user_id", "uid", pl.col("y").cast(pl.Int8))
