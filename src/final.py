"""Final evaluation and refit. The ONLY module allowed to touch holdout users.
NOTHING here runs without the human's explicit go-ahead.

Model spec (dict / JSON):
    {"model": "lgbm"|"xgb"|"cat"|"rf", "params": {...}, "specs": [[fam, variant], ...], "drop": [...],
     "cat_cols": [...], "cv_exp": "<exp id of its 3-seed CV run>", "track": "A"}
Blend spec:  {"members": [model spec, ...], "weights": [w, ...]}     (rank-average)

1. holdout_eval(spec): train every member on ALL dev users (inner 10% early stopping), predict the
   sealed holdout, rank-average with the blend weights, score ONCE. Any second call is refused
   unless force=True (recorded). CatBoost members run in `.venv-cb` via a sub-process that only
   produces holdout predictions when the orchestrator authorises it (HOLDOUT_AUTH token).
2. fit_full_predict(spec): retrain every member on ALL labelled users (dev + holdout) with a fixed
   number of rounds = mean CV best iteration (seed 42 folds) x 1.1, averaged over 3 seeds, and
   rank-average the members' test scores.

CLI:
    python -m src.final holdout  --spec blend.json        # only with the human's approval
    python -m src.final fullfit  --spec blend.json --out models/final_test.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from src.build_features import load_matrix
from src.cv import SEEDS, dev_mask
from src.io import ROOT
from src.models import make_fit_predict, resolved

USED = ROOT / "experiments" / "holdout_used.json"
CB_PY = ROOT / ".venv-cb" / "bin" / "python"


def _members(spec: dict) -> tuple[list[dict], list[float]]:
    if "members" in spec:
        return spec["members"], spec["weights"]
    return [spec], [1.0]


def _rank(x):
    return rankdata(x) / len(x)


def _matrix(m: dict):
    specs = [tuple(s) for s in m["specs"]]
    return load_matrix(specs, m.get("track", "A"), drop=m.get("drop"))


def _n_rounds(m: dict) -> int | None:
    if m["model"] == "rf":
        return None
    r = json.loads((ROOT / "reports" / "experiments" / f"{m['cv_exp']}.json").read_text())
    return int(round(np.mean(r["best_iters"]) * 1.1))


# ---------------------------------------------------------------- member-level (any env)
def member_holdout_pred(m: dict) -> pl.DataFrame:
    """Train on all dev users (inner ES), predict the holdout users. No scoring here."""
    if os.environ.get("HOLDOUT_AUTH") is None:
        raise RuntimeError("member holdout predictions are only produced inside holdout_eval()")
    tr, _, cols = _matrix(m)
    dev, ho = tr.filter(dev_mask(tr)), tr.filter(~dev_mask(tr))
    X, y = dev.select(cols).to_numpy().astype(np.float32), dev["y"].to_numpy()
    Xh = ho.select(cols).to_numpy().astype(np.float32)
    cat_idx = [cols.index(c) for c in m.get("cat_cols", [])]
    p, _, info = make_fit_predict(m["model"], 42, m["params"], cat_idx)(X, y, Xh, None, [])
    return ho.select("uid").with_columns(pl.Series("p", p), pl.lit(info["best_iter"]).alias("best_iter"))


def member_full_pred(m: dict, seeds=tuple(SEEDS)) -> pl.DataFrame:
    """Train on ALL labelled users with fixed rounds; average test predictions over seeds."""
    tr, te, cols = _matrix(m)
    X, y = tr.select(cols).to_numpy().astype(np.float32), tr["y"].to_numpy()
    Xt = te.select(cols).to_numpy().astype(np.float32)
    cat_idx = [cols.index(c) for c in m.get("cat_cols", [])]
    n = _n_rounds(m)
    p = resolved(m["model"], m["params"])
    pred = np.zeros(len(te))
    for s in seeds:
        if m["model"] == "lgbm":
            import lightgbm as lgb
            b = lgb.train({**p, "seed": s}, lgb.Dataset(X, y), num_boost_round=n)
            pred += b.predict(Xt) / len(seeds)
        elif m["model"] == "xgb":
            import xgboost as xgb
            b = xgb.train({**p, "seed": s}, xgb.DMatrix(X, y, missing=np.nan), num_boost_round=n)
            pred += b.predict(xgb.DMatrix(Xt, missing=np.nan)) / len(seeds)
        elif m["model"] == "cat":
            from catboost import CatBoostClassifier
            q = {k: v for k, v in p.items() if k not in ("od_type", "od_wait", "use_best_model")}
            from catboost import Pool
            import pandas as pd

            def pool(A, yy=None):
                if not cat_idx:
                    return Pool(A, yy)
                df = pd.DataFrame(A)
                for j in cat_idx:
                    df[j] = df[j].fillna(-1).astype(np.int64)
                return Pool(df, yy, cat_features=cat_idx)
            b = CatBoostClassifier(iterations=n, **{**q, "random_seed": s}).fit(pool(X, y))
            pred += b.predict_proba(pool(Xt))[:, 1] / len(seeds)
        elif m["model"] == "rf":
            from sklearn.ensemble import RandomForestClassifier
            b = RandomForestClassifier(random_state=s, **p).fit(X, y)
            pred += b.predict_proba(Xt)[:, 1] / len(seeds)
    return te.select("uid").with_columns(pl.Series("p", pred))


def _run_member(m: dict, what: str, token: str | None = None) -> pl.DataFrame:
    """Run a member in-process, or in the CatBoost env as a sub-process."""
    if m["model"] != "cat" or "catboost" in sys.modules or _has_catboost():
        if what == "holdout":
            os.environ["HOLDOUT_AUTH"] = token or ""
            try:
                return member_holdout_pred(m)
            finally:
                os.environ.pop("HOLDOUT_AUTH", None)
        return member_full_pred(m)
    with tempfile.TemporaryDirectory() as td:
        sp, out = Path(td) / "m.json", Path(td) / "p.parquet"
        sp.write_text(json.dumps(m))
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        if what == "holdout":
            env["HOLDOUT_AUTH"] = token
        subprocess.run([str(CB_PY), "-m", "src.final", f"member-{what}", "--spec", str(sp), "--out", str(out)],
                       cwd=ROOT, env=env, check=True)
        return pl.read_parquet(out)


def _has_catboost() -> bool:
    try:
        import catboost  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------- orchestration
def holdout_eval(spec: dict, name: str, force: bool = False) -> dict:
    used = json.loads(USED.read_text()) if USED.exists() else []
    if used and not force:
        raise RuntimeError(f"holdout already scored ({[u['name'] for u in used]}); it is scored once, at the end")
    token = secrets.token_hex(8)
    members, weights = _members(spec)
    preds = [_run_member(m, "holdout", token) for m in members]
    uid = preds[0].select("uid")
    blend = sum(w * _rank(p["p"].to_numpy()) for w, p in zip(weights, preds))
    from src.cv import load_folds
    y = uid.join(load_folds().select("uid", "y"), on="uid", how="left")["y"].to_numpy()
    from src.train import segment_aucs
    res = {"name": name, "holdout_auc": float(roc_auc_score(y, blend)),
           "member_auc": [float(roc_auc_score(y, p["p"].to_numpy())) for p in preds],
           "segments": segment_aucs(uid, y, blend), "time": datetime.now().isoformat(timespec="seconds"),
           "forced": force, "spec": spec}
    used.append(res)
    USED.write_text(json.dumps(used, indent=1, default=str))
    return res


def fit_full_predict(spec: dict) -> pl.DataFrame:
    members, weights = _members(spec)
    preds = [_run_member(m, "full").sort("uid") for m in members]
    s = sum(w * _rank(p["p"].to_numpy()) for w, p in zip(weights, preds))
    return preds[0].select("uid").with_columns(pl.Series("score", _rank(s) if len(members) > 1 else preds[0]["p"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["holdout", "fullfit", "member-holdout", "member-full"])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out")
    ap.add_argument("--name", default="final")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    if a.cmd == "holdout":
        print(json.dumps(holdout_eval(spec, a.name, a.force), indent=1, default=str))
    elif a.cmd == "fullfit":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        fit_full_predict(spec).write_parquet(a.out)
    elif a.cmd == "member-holdout":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        member_holdout_pred(spec).write_parquet(a.out)
    elif a.cmd == "member-full":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        member_full_pred(spec).write_parquet(a.out)
