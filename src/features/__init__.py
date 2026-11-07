"""Feature family registry.

Each family module defines ``compute(src: Source, variant) -> pl.DataFrame`` (one row per
train ∪ test uid, keyed by ``uid``) and ``VARIANTS`` (``(None,)`` or ``("raw", "dd")``).
Families read data ONLY through ``Source`` (so ``date < cutoff`` is enforced in one place) and
never read labels or train/test membership.

Leakage gate: ``tests/test_leakage.py`` writes a stamp ``data/features/_leak_ok/{name}[_{variant}].json``
holding a hash of the family's code (+ shared code) when the family passes. ``src.build_features``
refuses any family whose stamp is missing or stale, so an untested or edited family cannot
enter a model.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import polars as pl

from src.io import CFG, Source

FEATURES_DIR: Path = CFG["paths"]["features"]

# family name -> module. hist is Track B only.
FAMILIES = {
    "base": "src.features.base",
    "act": "src.features.act",
    "visit": "src.features.visit",
    "buy": "src.features.buy",
    "cart": "src.features.cart",
    "search": "src.features.search",
    "prod": "src.features.prod",
    "btyd": "src.features.btyd",
    "dup": "src.features.dup",
    "promo": "src.features.promo",
    "cluster": "src.features.cluster",
    "catid": "src.features.catid",
    "hist": "src.features.hist",
    "histm": "src.features.histm",
}
TRACK_B_ONLY = {"hist", "histm"}


def module(name: str):
    return importlib.import_module(FAMILIES[name])


def variants(name: str) -> tuple:
    return module(name).VARIANTS


def fname(name: str, variant=None) -> str:
    return name if variant is None else f"{name}_{variant}"


def compute(name: str, variant=None, src: Source | None = None) -> pl.DataFrame:
    src = src or Source()
    df = module(name).compute(src, variant)
    assert df["uid"].is_unique().all() and df.height == src.users().height, f"{name}: one row per user"
    assert df.columns[0] == "uid"
    return df


STAMP_DIR = FEATURES_DIR / "_leak_ok"
_SHARED = [Path(__file__).with_name("common.py"), Path(__file__), Path(__file__).parents[1] / "io.py"]


def code_hash(name: str) -> str:
    """Hash of the family's module, the modules it DEPENDS on, and the shared code."""
    deps = [Path(module(d).__file__) for d in getattr(module(name), "DEPENDS", [])]
    files = [Path(module(name).__file__)] + deps + [p for p in _SHARED if p.exists()]
    h = hashlib.sha256()
    for p in files:
        h.update(p.read_bytes())
    return h.hexdigest()


def write_stamp(name: str, variant=None) -> None:
    STAMP_DIR.mkdir(parents=True, exist_ok=True)
    (STAMP_DIR / f"{fname(name, variant)}.json").write_text(
        json.dumps({"family": name, "variant": variant, "code_hash": code_hash(name)}))


def stamp_ok(name: str, variant=None) -> bool:
    p = STAMP_DIR / f"{fname(name, variant)}.json"
    return p.exists() and json.loads(p.read_text())["code_hash"] == code_hash(name)


def build(name: str, variant=None, force: bool = False) -> pl.DataFrame:
    """Production build (cutoff = T0), cached in data/features/{name}[_{variant}].parquet.
    The cache is invalidated automatically when the family's code hash changes."""
    out = FEATURES_DIR / f"{fname(name, variant)}.parquet"
    hfile = out.with_suffix(".hash")
    h = code_hash(name)
    if out.exists() and hfile.exists() and hfile.read_text() == h and not force:
        return pl.read_parquet(out)
    df = compute(name, variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    hfile.write_text(h)
    return df
