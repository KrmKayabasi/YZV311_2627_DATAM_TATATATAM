# %% [markdown]
# # Cluster validation, k selection, examples, stability (label-free)
# `python notebooks/05_clusters.py` → reports/clusters.json
#
# Validation: pairs of distinct ids that co-occur for the same user (categories in buy/add
# baskets; frequent urls co-visited; queries of the same user) vs random pairs drawn from the same
# marginal. P_co = share of co-occurring pairs in the same cluster, P_rand = same for random pairs.
#   lift  = P_co / P_rand              (purity relative to chance)
#   kappa = (P_co - P_rand) / (1 - P_rand)
#
# SELECTION CRITERION = LIFT WITH SATURATION, not kappa:
#   choose the smallest k whose lift is within 2% of the best lift on the grid.
# Why not kappa: kappa is driven by the EXCESS mass of co-occurring pairs that land in the same
# cluster. Merging clusters mechanically puts more co-occurring pairs together (P_co grows faster
# than P_rand when coarse clusters swallow related ids), so kappa rises monotonically as k falls
# and would always pick the coarsest grid value (here k = 50 for categories). It therefore
# cannot choose a granularity. Lift measures how much purer than chance the clusters are; it
# rises with k while splits separate unrelated ids and saturates once further splits stop making
# clusters purer. The saturation point is the finest granularity that is still "earned".
# Kappa is still reported for completeness.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl

from src.features import cluster as C
from src.features.common import loo_rate
from src.io import Source

src = Source()
rng = np.random.default_rng(0)
N = 400_000
R: dict = {}


def pair_validation(items: pl.DataFrame, key: str, lab: pl.DataFrame, lab_col: str) -> dict:
    """items: distinct (uid, key). Same-user pairs vs marginal-matched random pairs."""
    it = items.join(lab, on=key, how="inner").select("uid", key, lab_col)
    g = it.sort("uid", key).group_by("uid", maintain_order=True).agg(pl.col(lab_col)).filter(pl.col(lab_col).list.len() >= 2)
    lists = g[lab_col].to_list()
    lens = np.array([len(l) for l in lists])
    pick = rng.choice(len(lists), N, p=lens * (lens - 1) / (lens * (lens - 1)).sum())
    same = 0
    for i in pick:
        l = lists[i]
        a, b = rng.choice(len(l), 2, replace=False)
        same += l[a] == l[b]
    p_co = same / N
    marg = it.sort("uid", key)[lab_col].to_numpy()
    r1, r2 = marg[rng.integers(0, len(marg), N)], marg[rng.integers(0, len(marg), N)]
    p_rand = float((r1 == r2).mean())
    return {"P_co": round(p_co, 4), "P_rand": round(p_rand, 5), "lift": round(p_co / p_rand, 2),
            "kappa": round((p_co - p_rand) / (1 - p_rand), 4)}


# %% a) category clusters: k in {50, 100, 200}
basket = pl.concat([src.load(t).select("uid", "sku") for t in ["buy_dd", "add_dd"]]).join(
    src.load("products").select("sku", "cat"), on="sku").select("uid", "cat").unique()
R["category"] = {}
cat_labels = {}
for k in [50, 100, 200]:
    cc = C.category_clusters(src, k)
    cat_labels[k] = cc
    sizes = cc["ccl"].value_counts()["count"]
    R["category"][k] = {**pair_validation(basket, "cat", cc, "ccl"), "size_min_med_max": [int(sizes.min()), int(sizes.median()), int(sizes.max())]}
    print("category", k, R["category"][k])

def choose_k(res: dict, tol: float = 0.02) -> int:
    """Smallest k whose lift is within `tol` (relative) of the best lift."""
    best = max(v["lift"] for v in res.values())
    return min(k for k, v in res.items() if v["lift"] >= (1 - tol) * best)


R["category_k_chosen"] = choose_k(R["category"])
print("category k chosen (lift saturation):", R["category_k_chosen"])
assert R["category_k_chosen"] == C.K_CAT, "K_CAT in src/features/cluster.py must follow the selection rule"

# %% b) url clusters: k in {100, 300}; validation on frequent urls
covisit = src.load("visit").select("uid", "url").unique()
R["url"] = {}
url_labels = {}
for k in [100, 300]:
    uc = C.url_clusters(src, k)
    url_labels[k] = uc
    fr = uc.filter(pl.col("nu") >= C.MIN_URL_USERS)
    sizes = fr["ucl"].value_counts()["count"]
    R["url"][k] = {**pair_validation(covisit, "url", fr.select("url", "ucl"), "ucl"),
                   "size_min_med_max": [int(sizes.min()), int(sizes.median()), int(sizes.max())]}
    print("url", k, R["url"][k])

# %% c) query clusters
s = src.load("search")
default = s["q_id"].value_counts().sort(["count", "q_id"], descending=[True, False])["q_id"][0]
uq = s.filter(pl.col("q_id") != default).select("uid", "q_id").unique()
R["query"] = {}
for k in [100, 300]:
    qc = C.query_clusters(src, k, default)
    sizes = qc["qcl"].value_counts()["count"]
    R["query"][k] = {**pair_validation(uq, "q_id", qc, "qcl"), "size_min_med_max": [int(sizes.min()), int(sizes.median()), int(sizes.max())]}
    print("query", k, R["query"][k])

R["url_k_chosen"] = choose_k(R["url"])
R["query_k_chosen"] = choose_k(R["query"])
R["selection_rule"] = "smallest k with lift >= 0.98 * max lift on the grid (lift saturation); kappa reported only"

# %% examples
b, a = C.same_day_flags(src)
cc = cat_labels[C.K_CAT]
buys = src.load("buy_dd").join(src.load("products").select("sku", "cat"), on="sku").join(cc, on="cat")
top = buys.group_by("ccl").agg(pl.len().alias("buys"), pl.col("cat").n_unique().alias("n_cats_bought")).sort("buys", descending=True)
ex = []
for row in top.head(4).iter_rows(named=True):
    cats = buys.filter(pl.col("ccl") == row["ccl"]).group_by("cat").len().sort("len", descending=True).head(3)
    ex.append({"cluster": row["ccl"], "n_cats_in_cluster": int((cc["ccl"] == row["ccl"]).sum()), "buys": row["buys"],
               "top_cats(buys)": [(str(c)[:10], n) for c, n in cats.rows()]})
R["examples_category"] = ex
uc = url_labels[100]
vd = src.load("visit").select("uid", "url", "date").unique().join(uc, on="url").join(b, on=["uid", "date"], how="left")
cs = vd.group_by("ucl").agg(pl.col("url").n_unique().alias("n_urls"), pl.len().alias("visit_days"),
                            pl.col("b").fill_null(0).mean().alias("same_day_buy_rate")).sort("visit_days", descending=True)
R["examples_url_k100"] = {"largest": cs.head(3).to_dicts(), "highest_buy_rate(>=1000 visit-days)":
                          cs.filter(pl.col("visit_days") >= 1000).sort("same_day_buy_rate", descending=True).head(3).to_dicts(),
                          "lowest_buy_rate(>=1000 visit-days)": cs.filter(pl.col("visit_days") >= 1000).sort("same_day_buy_rate").head(3).to_dicts()}

# %% stability for rare ids: split-half reliability of url-level vs cluster-level same-day buy rate
users = vd.select("uid").unique().sort("uid")
half = users.with_columns(pl.Series("h", rng.integers(0, 2, users.height)))
vdh = vd.join(half, on="uid").with_columns(pl.col("b").fill_null(0))
p0 = float(vdh["b"].mean())
stab = {}
for lo, hi in [(2, 5), (5, 20), (20, 100)]:
    ids = uc.filter((pl.col("nu") >= lo) & (pl.col("nu") < hi)).select("url", "ucl")
    out = {}
    for lvl, key in [("url", "url"), ("cluster", "ucl")]:
        src_rows = vdh if lvl == "cluster" else vdh.join(ids.select("url"), on="url")
        r = src_rows.group_by(key, "h").agg(((pl.col("b").sum() + 20 * p0) / (pl.len() + 20)).alias("r"))
        w = r.pivot(on="h", index=key, values="r")
        w = ids.join(w, on=key, how="left").drop_nulls(["0", "1"])
        out[lvl] = round(float(np.corrcoef(w["0"].to_numpy(), w["1"].to_numpy())[0, 1]), 3)
    out["n_urls"] = ids.height
    stab[f"nu_{lo}_{hi}"] = out
R["stability_split_half_corr"] = stab
print(json.dumps(R["stability_split_half_corr"], indent=1))
(ROOT / "reports" / "clusters.json").write_text(json.dumps(R, indent=1, default=str))
