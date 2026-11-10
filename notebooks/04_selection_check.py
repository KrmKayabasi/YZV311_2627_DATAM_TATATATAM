# %% [markdown]
# # Diagnostic: do LOO global statistics carry label information through the sample design?
# `python notebooks/04_selection_check.py` → reports/selection_check.json
#
# The event population is train ∪ test. Train negatives were downsampled, so train users are a
# LABEL-SELECTED sample (all positives, ~1/4 of negatives); test users are not label-selected.
# A url statistic computed over train users therefore depends on OTHER users' labels through who
# was sampled. To measure this, the URL statistics of the visit family are recomputed from three
# populations and plugged into the same model (dev CV, fold_s42):
#   all   : train ∪ test (production definition)
#   test  : test users only (not label-selected)
#   train : train users only (label-selected)
# DIAGNOSTIC ONLY: it uses train/test membership, so it must never become a feature.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl

from src.cv import dev_mask, load_folds, run_cv
from src.features import build
from src.features.common import loo_count, loo_rate
from src.io import Source, load
from src.train import lgb_fit_predict

src = Source()
v = src.load("visit")
users = load("users").select("uid", "in_train", "in_test")


def url_feats(pop_uids: pl.Series | None) -> pl.DataFrame:
    """Same URL aggregates as src/features/visit.py, statistics from the given population."""
    pairs = v.group_by("uid", "url").agg(pl.col("dbt").min().alias("last"), pl.col("cnt").sum().alias("c"))
    buy_days = src.load("buy_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("b"))
    add_days = src.load("add_dd").select("uid", "date").unique().with_columns(pl.lit(1).alias("a"))
    vd = (v.select("uid", "url", "date").join(buy_days, on=["uid", "date"], how="left")
          .join(add_days, on=["uid", "date"], how="left")
          .group_by("uid", "url").agg(pl.len().alias("n"), pl.col("b").sum().alias("kb"), pl.col("a").sum().alias("ka")))
    if pop_uids is None:
        pop = loo_count(pairs, "url", "pop")
        rb, ra = loo_rate(vd, "url", "kb", "n", "buyday"), loo_rate(vd, "url", "ka", "n", "addday")
    else:
        inpop = pl.col("uid").is_in(pop_uids.implode())
        # statistics from the population; users outside it get the full population value (no LOO needed)
        P = vd.filter(inpop)
        tot = P.group_by("url").agg(pl.col("kb").sum().alias("KB"), pl.col("ka").sum().alias("KA"),
                                    pl.col("n").sum().alias("N"), pl.len().alias("U"))
        p0b, p0a = P["kb"].sum() / P["n"].sum(), P["ka"].sum() / P["n"].sum()
        x = vd.join(tot, on="url", how="left").with_columns(pl.col(["KB", "KA", "N", "U"]).fill_null(0)) \
            .with_columns(inpop.alias("self"))
        own = lambda c: pl.when(pl.col("self")).then(pl.col(c)).otherwise(0)
        x = x.with_columns(
            ((pl.col("KB") - own("kb") + 20 * p0b) / (pl.col("N") - own("n") + 20)).alias("buyday"),
            ((pl.col("KA") - own("ka") + 20 * p0a) / (pl.col("N") - own("n") + 20)).alias("addday"),
            (pl.col("U") - pl.when(pl.col("self")).then(1).otherwise(0)).alias("pop"))
        pop = x.select("uid", "url", "pop")
        rb, ra = x.select("uid", "url", "buyday"), x.select("uid", "url", "addday")
    pu = (pairs.join(pop, on=["uid", "url"]).join(rb.select("uid", "url", "buyday"), on=["uid", "url"])
          .join(ra.select("uid", "url", "addday"), on=["uid", "url"]).sort("uid", "url")
          .with_columns(pl.col("pop").log1p().alias("lpop")))
    r7 = pl.col("last") <= 7
    return pu.group_by("uid").agg(
        pl.col("lpop").mean().alias("u_lpop_mean"), pl.col("lpop").filter(r7).mean().alias("u_lpop_mean_w7"),
        (pl.col("pop") == 0).mean().alias("u_personal_share"), (pl.col("pop") >= 1000).mean().alias("u_popular_share"),
        pl.col("buyday").max().alias("u_buyday_max"), pl.col("buyday").mean().alias("u_buyday_mean"),
        ((pl.col("buyday") * pl.col("c")).sum() / pl.col("c").sum()).alias("u_buyday_wmean"),
        pl.col("buyday").filter(r7).max().alias("u_buyday_max_w7"), pl.col("buyday").filter(r7).mean().alias("u_buyday_mean_w7"),
        pl.col("buyday").filter(pl.col("last") <= 28).max().alias("u_buyday_max_w28"),
        pl.col("addday").max().alias("u_addday_max"), pl.col("addday").mean().alias("u_addday_mean"),
        pl.col("addday").filter(r7).max().alias("u_addday_max_w7"),
        pl.col("last").filter(pl.col("buyday") >= 0.5).min().alias("u_hi_buyday_rec"),
        pl.col("last").filter(pl.col("addday") >= 0.5).min().alias("u_hi_addday_rec"))


folds = load_folds()
dev = folds.filter(dev_mask(folds))
base = build("base")
visit_nourl = build("visit").select([c for c in build("visit").columns if not c.startswith("visit_url_")])
y = dev["y"].to_numpy()
fold = dev["fold_s42"].to_numpy()
pops = {"all": None, "test": users.filter(pl.col("in_test"))["uid"], "train": users.filter(pl.col("in_train"))["uid"],
        # size-matched control: 200k random train users (label-selected, same size as test)
        "train_200k": users.filter(pl.col("in_train"))["uid"].sample(200_000, seed=0)}
import os
if os.environ.get("ONLY"):
    pops = {k: v for k, v in pops.items() if k in os.environ["ONLY"].split(",")}
out = {}
for name, pu in pops.items():
    uf = url_feats(pu)
    m = dev.select("uid").join(base, on="uid", how="left").join(visit_nourl, on="uid", how="left") \
        .join(uf, on="uid", how="left")
    X = m.drop("uid").to_numpy().astype(np.float32)
    r = run_cv(X, y, fold, lgb_fit_predict(42))
    out[name] = {"oof_auc": r["oof_auc"], "fold_aucs": r["fold_aucs"]}
    print(name, round(r["oof_auc"], 5), [round(a, 4) for a in r["fold_aucs"]])
out["reference_base_plus_visit_nourl"] = 0.77267
f = ROOT / "reports" / "selection_check.json"
prev = json.loads(f.read_text()) if f.exists() else {}
f.write_text(json.dumps({**prev, **out}, indent=1))
