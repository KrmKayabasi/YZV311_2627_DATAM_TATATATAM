# %% [markdown]
# # Query / name codes as product-quantization codes
# `python notebooks/03_pq_codes.py` → reports/pq_codes.json, reports/figures/pq_*.png
# Each of the 16 numbers is a codebook index (0..255), not a magnitude. Similarity = number of
# equal positions (Hamming similarity, 0..16). Label-free.

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.io import CFG, Source

FIG = CFG["paths"]["figures"]
rng = np.random.default_rng(0)
src = Source()
NC = [f"n{i:02d}" for i in range(16)]
QC = [f"q{i:02d}" for i in range(16)]
prod = src.load("products")
qv = src.load("query_vectors")
R: dict = {}
N = 300_000


def ham(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b).sum(1)


def summ(x):
    return {"mean": float(x.mean()), "p_ge4": float((x >= 4).mean()), "p_ge8": float((x >= 8).mean()),
            "hist_0_16": np.bincount(x, minlength=17).tolist()}


# %% 0. per-position code usage (is each position a separate codebook?)
P = prod.select(NC).to_numpy()
Q = qv.select(QC).to_numpy()
R["position_entropy_bits"] = {
    "name": [float(-(np.bincount(P[:, j], minlength=256) / len(P) * np.log2(np.bincount(P[:, j], minlength=256) / len(P) + 1e-12)).sum()) for j in range(16)],
    "query": [float(-(np.bincount(Q[:, j], minlength=256) / len(Q) * np.log2(np.bincount(Q[:, j], minlength=256) / len(Q) + 1e-12)).sum()) for j in range(16)]}
R["name_distinct_codes_per_position"] = [int(len(np.unique(P[:, j]))) for j in range(16)]

# %% 1. same-category product pairs vs random pairs
cat = prod["cat"].to_numpy()
order = np.argsort(cat, kind="stable")
cs = cat[order]
starts = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]
sizes = np.diff(np.r_[starts, len(cs)])
ok = sizes >= 2
w = sizes[ok] / sizes[ok].sum()
gi = rng.choice(np.flatnonzero(ok), N, p=w)
i1 = starts[gi] + (rng.random(N) * sizes[gi]).astype(int)
i2 = starts[gi] + (rng.random(N) * sizes[gi]).astype(int)
keep = i1 != i2
same = ham(P[order[i1[keep]]], P[order[i2[keep]]])
r1, r2 = rng.integers(0, len(P), N), rng.integers(0, len(P), N)
rnd = ham(P[r1], P[r2])
# exclude degenerate "constant" codes (all 16 positions equal) as a robustness check
nonconst = (P != P[:, [0]]).any(1)
same_nc = ham(P[order[i1[keep]]], P[order[i2[keep]]])[nonconst[order[i1[keep]]] & nonconst[order[i2[keep]]]]
rnd_nc = rnd[nonconst[r1] & nonconst[r2]]
# same price bucket, different category (control)
R["hamming_name"] = {"same_category": summ(same), "random": summ(rnd), "same_category_nonconst": summ(same_nc),
                     "random_nonconst": summ(rnd_nc),
                     "per_position_equal_same_cat": ((P[order[i1[keep]]] == P[order[i2[keep]]]).mean(0)).round(4).tolist(),
                     "per_position_equal_random": ((P[r1] == P[r2]).mean(0)).round(4).tolist(),
                     "share_constant_codes": float((~nonconst).mean())}

# %% 2. do query codes share the name codebook? search vs sku added/bought the same (user, day)
s = src.load("search")
top_q = s["q_id"].value_counts().sort("count", descending=True)["q_id"][0]
s = s.filter(pl.col("q_id") != top_q).select("uid", "date", "q_id").unique()
a = pl.concat([src.load("add").select("uid", "date", "sku"), src.load("buy").select("uid", "date", "sku")]).unique()
pairs = s.join(a, on=["uid", "date"]).sample(fraction=1.0, seed=0, shuffle=True).head(N)
pidx = prod.select("sku").with_row_index("pi")
qidx = qv.select("q_id").with_row_index("qi")
pairs = pairs.join(pidx, on="sku").join(qidx, on="q_id")
hq_same = ham(Q[pairs["qi"].to_numpy()], P[pairs["pi"].to_numpy()])
hq_rnd = ham(Q[pairs["qi"].to_numpy()], P[rng.integers(0, len(P), pairs.height)])
R["hamming_query_vs_name"] = {"same_user_day": summ(hq_same), "random_sku": summ(hq_rnd), "n_pairs": pairs.height}
# and query vs query of the same user (repetition of interest)
s2 = s.join(qidx, on="q_id")
g = s2.group_by("uid").agg(pl.col("qi").unique(maintain_order=True)).filter(pl.col("qi").list.len() >= 2).sort("uid").sample(fraction=1.0, seed=1, shuffle=True).head(N)
q1 = np.array([l[0] for l in g["qi"].to_list()])
q2 = np.array([l[1] for l in g["qi"].to_list()])
h_uu = ham(Q[q1], Q[q2])
h_ur = ham(Q[q1], Q[rng.integers(0, len(Q), len(q1))])
R["hamming_query_same_user"] = {"same_user": summ(h_uu), "random": summ(h_ur)}

# %% figure
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (title, x, y) in zip(axes, [("name: same category vs random", same, rnd),
                                    ("query vs name of skus carted/bought same day", hq_same, hq_rnd),
                                    ("query vs another query of the same user", h_uu, h_ur)]):
    ax.bar(np.arange(17) - .2, np.bincount(x, minlength=17) / len(x), .4, label="related")
    ax.bar(np.arange(17) + .2, np.bincount(y, minlength=17) / len(y), .4, label="random")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Hamming similarity (# equal positions)")
    ax.legend()
fig.tight_layout()
fig.savefig(FIG / "pq_01_hamming.png")
plt.close(fig)

(ROOT / "reports" / "pq_codes.json").write_text(json.dumps(R, indent=1))
print(json.dumps({k: v for k, v in R.items() if k not in ("position_entropy_bits",)}, indent=1)[:5000])
print("entropy name", np.round(R["position_entropy_bits"]["name"], 2))
print("entropy query", np.round(R["position_entropy_bits"]["query"], 2))
