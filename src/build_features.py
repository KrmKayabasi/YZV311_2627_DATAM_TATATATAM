"""Join feature families into train / test matrices.

    specs = [("base", None), ("act", None), ("cart", "dd"), ...]
    tr, te, cols = load_matrix(specs, track="A")

`tr` = data/folds.parquet (user_id, uid, y, fold_*, holdout_val) + features, in train_labels order.
`te` = test users (uid) + features. Refuses: hist_* families in Track A, and any family whose
leakage stamp is missing or stale (tests/test_leakage.py must pass first).
"""
from __future__ import annotations

import polars as pl

from src import features as F
from src.cv import load_folds
from src.io import load

Spec = tuple[str, str | None]


def check_specs(specs: list[Spec], track: str) -> None:
    assert track in ("A", "B")
    for name, v in specs:
        if track == "A" and name in F.TRACK_B_ONLY:
            raise ValueError(f"{name} is Track B only")
        if not F.stamp_ok(name, v):
            raise RuntimeError(f"family {F.fname(name, v)} has no valid leakage stamp: run pytest tests/test_leakage.py")


def load_matrix(specs: list[Spec], track: str = "A", drop: list[str] | None = None):
    check_specs(specs, track)
    folds = load_folds()
    test = load("users").filter(pl.col("in_test")).select("uid").sort("uid")
    tr, te, cols = folds, test, []
    for name, v in specs:
        f = F.build(name, v)
        if drop:
            f = f.drop([c for c in drop if c in f.columns])
        new = [c for c in f.columns if c != "uid"]
        dup = set(new) & set(cols)
        assert not dup, f"duplicate columns from {name}: {sorted(dup)[:5]}"
        if track == "A":
            assert not any(c.startswith("hist_") for c in new), f"hist_ column in Track A from {name}"
        cols += new
        tr = tr.join(f, on="uid", how="left")
        te = te.join(f, on="uid", how="left")
    assert tr.height == folds.height and te.height == 200_000
    return tr, te, cols
