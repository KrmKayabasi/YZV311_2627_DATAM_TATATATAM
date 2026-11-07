# %% [markdown]
# # Same-day repeated rows: logging error (H1) or real behaviour (H2)?
# `python notebooks/02_duplicates.py` → reports/duplicates.json, reports/figures/dup_*.png
#
# event_date is truncated to the day, so an "exact duplicate row" = the same (user, sku|query)
# repeated on the same day. H1: a logging error (the event is recorded twice). H2: real behaviour
# (2 units bought, the same query searched again, add-remove-add, ...).
# Labels are used only in (h), on dev users only.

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
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score

from src.io import CFG, Source

FIG = CFG["paths"]["figures"]
src = Source()
KEYS = {"buy": "sku", "add": "sku", "remove": "sku", "search": "q_id"}
ev = {t: src.load(t) for t in KEYS}
prod = src.load("products").select("sku", "cat", "price")
R: dict = {}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})


def trips(t):
    return ev[t].group_by("uid", KEYS[t], "date").agg(pl.len().alias("k"))


T = {t: trips(t) for t in KEYS}


# %% a. multiplicity distribution vs Poisson / NB / NB + doubling
def fit_models(k: np.ndarray, c: np.ndarray) -> dict:
    """k = multiplicity values (>=1), c = counts. Zero-truncated Poisson, ZT-NB, ZT-NB + doubling."""
    N = c.sum()
    m = (k * c).sum() / N
    lam = optimize.brentq(lambda l: l / (1 - np.exp(-l)) - m, 1e-9, 100)
    pois = stats.poisson.pmf(k, lam) / (1 - np.exp(-lam))

    def zt_nb(kk, r, p):
        return stats.nbinom.pmf(kk, r, p) / (1 - stats.nbinom.pmf(0, r, p))

    def nll_nb(th):
        r, p = np.exp(th[0]), 1 / (1 + np.exp(-th[1]))
        return -(c * np.log(zt_nb(k, r, p) + 1e-300)).sum()
    o = optimize.minimize(nll_nb, [0.0, 0.0], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8})
    r_nb, p_nb = np.exp(o.x[0]), 1 / (1 + np.exp(-o.x[1]))
    nb = zt_nb(k, r_nb, p_nb)

    def mix(th):
        r, p, q = np.exp(th[0]), 1 / (1 + np.exp(-th[1])), 1 / (1 + np.exp(-th[2]))
        f = zt_nb(k, r, p)
        f2 = np.where(k % 2 == 0, zt_nb(k // 2, r, p), 0.0)
        return (1 - q) * f + q * f2, (r, p, q)

    def nll_mix(th):
        return -(c * np.log(mix(th)[0] + 1e-300)).sum()
    om = optimize.minimize(nll_mix, [o.x[0], o.x[1], -1.0], method="Nelder-Mead",
                           options={"maxiter": 8000, "xatol": 1e-8, "fatol": 1e-8})
    pm, (r_m, p_m, q_m) = mix(om.x)
    return {"poisson": pois * N, "nb": nb * N, "nb_doubling": pm * N,
            "params": {"poisson_lambda": lam, "nb_r": r_nb, "nb_p": p_nb, "mix_r": r_m, "mix_p": p_m,
                       "doubling_q": q_m},
            "loglik": {"nb": -o.fun, "nb_doubling": -om.fun, "LR_stat": 2 * (o.fun - om.fun)}}


fig, axes = plt.subplots(1, 4, figsize=(18, 4))
R["a_multiplicity"] = {}
for ax, t in zip(axes, KEYS):
    vc = T[t]["k"].value_counts().sort("k")
    k, c = vc["k"].to_numpy(), vc["count"].to_numpy().astype(float)
    f = fit_models(k, c)
    sel = k <= 10
    tab = {int(kk): {"obs": int(cc), "pois": round(float(pp), 1), "nb": round(float(nn), 1),
                     "nb_dbl": round(float(mm), 1)}
           for kk, cc, pp, nn, mm in zip(k[sel], c[sel], f["poisson"][sel], f["nb"][sel], f["nb_doubling"][sel])}
    obs = dict(zip(k, c))
    ratio = {f"n{a}/n{b}": round(obs.get(a, 0) / max(obs.get(b, 1), 1), 4) for a, b in [(2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6), (8, 7)]}
    nbr = {f"n{a}/n{b}": round(float(f["nb"][k == a][0] / f["nb"][k == b][0]), 4) if (a in obs and b in obs) else None
           for a, b in [(2, 1), (3, 2), (4, 3), (5, 4), (6, 5), (7, 6), (8, 7)]}
    R["a_multiplicity"][t] = {"counts_1_10": tab, "obs_ratios": ratio, "nb_ratios": nbr, **f["params"], **f["loglik"],
                              "share_triples_k2plus": float((c[k >= 2]).sum() / c.sum()),
                              "share_k2_among_k2plus": float(obs.get(2, 0) / c[k >= 2].sum())}
    ax.semilogy(k[sel], c[sel], "ko-", label="observed")
    ax.semilogy(k[sel], f["poisson"][sel], "--", label="ZT Poisson")
    ax.semilogy(k[sel], f["nb"][sel], "--", label="ZT NB")
    ax.semilogy(k[sel], f["nb_doubling"][sel], ":", lw=2, label=f"NB + doubling (q={f['params']['doubling_q']:.2f})")
    ax.set_title(f"{t}: (user, {KEYS[t]}, day) multiplicity")
    ax.set_xlabel("k")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "dup_01_multiplicity.png")
plt.close(fig)

# %% b. within (user, day): share of that day's keys that are repeated
fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
R["b_within_day"] = {}
for ax, t in zip(axes, KEYS):
    d = T[t].group_by("uid", "date").agg(pl.len().alias("n"), (pl.col("k") >= 2).mean().alias("share"))
    d2 = d.filter(pl.col("n") >= 2)
    p = float(T[t].join(d2.select("uid", "date"), on=["uid", "date"])["k"].ge(2).mean())
    n = d2["n"].to_numpy()
    exp_aon = float(((1 - p) ** n + p ** n).sum())
    obs_all = int((d2["share"] == 1).sum())
    obs_none = int((d2["share"] == 0).sum())
    exp_all = float((p ** n).sum())
    has_any = d2.filter(pl.col("share") > 0)
    R["b_within_day"][t] = {
        "user_days_with_2plus_keys": d2.height, "triple_dup_rate_p": p,
        "obs_all_repeated": obs_all, "exp_all_repeated_if_independent": round(exp_all, 1),
        "obs_none_repeated": obs_none, "exp_none_if_independent": round(float(((1 - p) ** n).sum()), 1),
        "obs_all_or_nothing_share": (obs_all + obs_none) / d2.height, "exp_all_or_nothing_share": exp_aon / d2.height,
        "among_days_with_any_repeat_share_all": float((has_any["share"] == 1).mean()) if has_any.height else None,
    }
    ax.hist(has_any["share"].to_numpy(), bins=20)
    ax.set_title(f"{t}: repeated share | day has ≥1 repeat, ≥2 keys")
fig.tight_layout()
fig.savefig(FIG / "dup_02_within_day_share.png")
plt.close(fig)

# %% c. dup rate by price bucket (10-wide) and top-30 categories
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
R["c_price_category"] = {}
for t in ["buy", "add", "remove"]:
    j = T[t].join(prod, on="sku", how="left").with_columns((pl.col("price") // 10 * 10).alias("pb"))
    pb = j.group_by("pb").agg(pl.len().alias("n"), (pl.col("k") >= 2).mean().alias("rate")).sort("pb")
    top = j.group_by("cat").agg(pl.len().alias("n"), (pl.col("k") >= 2).mean().alias("rate")).sort("n", descending=True).head(30)
    R["c_price_category"][t] = {"by_price_group": pb.with_columns(pl.col("rate").round(4)).rows(),
                                "top30_cat_rate_min_max_std": [round(float(top["rate"].min()), 4), round(float(top["rate"].max()), 4),
                                                               round(float(top["rate"].std()), 4)],
                                "top30_cat_rates": top["rate"].round(4).to_list()}
    axes[0].plot(pb["pb"], pb["rate"], marker="o", label=t)
    axes[1].plot(range(30), top["rate"], marker=".", label=t)
axes[0].set_xlabel("price bucket group")
axes[0].set_ylabel("share of (user, sku, day) with k ≥ 2")
axes[0].legend()
axes[1].set_xlabel("top-30 categories (by triples)")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG / "dup_03_price_category.png")
plt.close(fig)

# %% d. dup rate by day and weekday
fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [3, 1]})
R["d_time"] = {}
for t in KEYS:
    dd = T[t].group_by("date").agg((pl.col("k") >= 2).mean().alias("rate")).sort("date")
    wd = T[t].group_by(pl.col("date").dt.weekday().alias("wd")).agg((pl.col("k") >= 2).mean().alias("rate")).sort("wd")
    r = dd["rate"].to_numpy()
    R["d_time"][t] = {"daily_mean": float(r.mean()), "daily_std": float(r.std()), "daily_min": float(r.min()),
                      "daily_max": float(r.max()),
                      "first30_vs_last30_mean": [float(r[:30].mean()), float(r[-30:].mean())],
                      "weekday_mon_sun": wd["rate"].round(4).to_list(),
                      "max_abs_day_to_day_jump": float(np.abs(np.diff(r)).max())}
    axes[0].plot(dd["date"], dd["rate"], lw=1, label=t)
    axes[1].plot(wd["wd"], wd["rate"], marker="o", label=t)
axes[0].set_title("daily share of triples with k ≥ 2")
axes[0].legend()
axes[1].set_title("by weekday (1 = Mon)")
fig.tight_layout()
fig.savefig(FIG / "dup_04_daily_weekday.png")
plt.close(fig)

# %% e. per-user share of extra rows (users with >= 5 rows)
fig, axes = plt.subplots(1, 4, figsize=(18, 3.6))
R["e_user_share"] = {}
for ax, t in zip(axes, KEYS):
    u = T[t].group_by("uid").agg(pl.col("k").sum().alias("rows"), pl.len().alias("trip")).filter(pl.col("rows") >= 5) \
        .with_columns((1 - pl.col("trip") / pl.col("rows")).alias("share"))
    s = u["share"].to_numpy()
    h, edges = np.histogram(s, bins=20, range=(0, 1))
    R["e_user_share"][t] = {"n_users": u.height, "hist_0_1_20bins": h.tolist(), "share_eq_0": float((s == 0).mean()),
                            "share_ge_0.45": float((s >= .45).mean()), "median": float(np.median(s)),
                            "mass_0.45_0.55": float(((s >= .45) & (s <= .55)).mean())}
    ax.hist(s, bins=40)
    ax.set_title(f"{t}: per-user extra-row share (rows ≥ 5)")
    ax.axvline(.5, color="r", ls="--", lw=.8)
fig.tight_layout()
fig.savefig(FIG / "dup_05_user_share.png")
plt.close(fig)

# %% f. cross-table consistency
ud = {t: T[t].group_by("uid", "date").agg((pl.col("k") >= 2).any().alias(f"{t}_dup")) for t in KEYS}
b = ud["buy"]
f_res = {}
for t in ["add", "search", "remove"]:
    j = b.join(ud[t], on=["uid", "date"], how="inner")
    f_res[f"P({t}_dup | buy_dup)"] = float(j.filter(pl.col("buy_dup"))[f"{t}_dup"].mean())
    f_res[f"P({t}_dup | buy_no_dup)"] = float(j.filter(~pl.col("buy_dup"))[f"{t}_dup"].mean())
    f_res[f"n_user_days_buy_and_{t}"] = j.height
# for buy x2 triples: add multiplicity of the same (user, sku, day)
b2 = T["buy"].filter(pl.col("k") == 2).join(T["add"].rename({"k": "k_add"}), on=["uid", "sku", "date"], how="left")
b1 = T["buy"].filter(pl.col("k") == 1).join(T["add"].rename({"k": "k_add"}), on=["uid", "sku", "date"], how="left")
f_res["add_k_given_buy_k2"] = b2["k_add"].fill_null(0).clip(upper_bound=5).value_counts().sort("k_add").rows()
f_res["add_k_given_buy_k1"] = b1["k_add"].fill_null(0).clip(upper_bound=5).value_counts().sort("k_add").rows()
f_res["P(add_k=2 | buy_k=2, add>=1)"] = float((b2.filter(pl.col("k_add") >= 1)["k_add"] == 2).mean())
f_res["P(add_k=2 | buy_k=1, add>=1)"] = float((b1.filter(pl.col("k_add") >= 1)["k_add"] == 2).mean())
# add-remove-add the same day: (user, sku, day) with add >= 2 and remove >= 1
ar = T["add"].rename({"k": "k_add"}).join(T["remove"].rename({"k": "k_rem"}), on=["uid", "sku", "date"], how="left")
a2 = ar.filter(pl.col("k_add") >= 2)
f_res["share_add_k2plus_with_same_day_remove"] = float(a2["k_rem"].is_not_null().mean())
f_res["share_add_k1_with_same_day_remove"] = float(ar.filter(pl.col("k_add") == 1)["k_rem"].is_not_null().mean())
f_res["n_add_remove_add_candidates"] = int(a2["k_rem"].is_not_null().sum())
f_res["share_add_k2plus_rem_eq_kadd_minus1"] = float((a2.filter(pl.col("k_rem").is_not_null())
                                                      .select((pl.col("k_rem") == pl.col("k_add") - 1).mean())).item())
R["f_cross_table"] = f_res

# %% g. search: how much comes from the default query
top_q = ev["search"]["q_id"].value_counts().sort("count", descending=True)["q_id"][0]
st = T["search"].with_columns((pl.col("q_id") == top_q).alias("is_default"))
extra = st.with_columns((pl.col("k") - 1).alias("extra"))
R["g_search_default"] = {
    "share_of_extra_rows_from_default": float(extra.filter("is_default")["extra"].sum() / extra["extra"].sum()),
    "dup_rate_default_triples": float(st.filter("is_default")["k"].ge(2).mean()),
    "dup_rate_other_triples": float(st.filter(~pl.col("is_default"))["k"].ge(2).mean()),
    "default_share_of_rows": float(ev["search"].filter(pl.col("q_id") == top_q).height / ev["search"].height),
}

# %% h. dup features: univariate AUC (dev users) and CV gain on top of base4
from src.cv import dev_mask, load_folds
from src.features import build as fbuild

folds = load_folds()
dev = folds.filter(dev_mask(folds)).select("uid", "y")
dup = dev.join(fbuild("dup"), on="uid", how="left").join(fbuild("base").select("uid", "buy_n"), on="uid", how="left")
y = dup["y"].to_numpy()
h = {}
for c in [c for c in dup.columns if c.startswith("dup_")]:
    x = dup[c].cast(pl.Float64).fill_null(-1).to_numpy()
    a = roc_auc_score(y, x)
    hb = dup.filter(pl.col("buy_n") > 0)
    xb = hb[c].cast(pl.Float64).fill_null(-1).to_numpy()
    h[c] = {"auc": round(max(a, 1 - a), 4), "dir": "+" if a >= .5 else "-",
            "auc_with_hist": round(float(roc_auc_score(hb["y"].to_numpy(), xb)), 4)}
R["h_univariate_dev"] = h

(ROOT / "reports" / "duplicates.json").write_text(json.dumps(R, indent=1, default=float))
print(json.dumps(R, indent=1, default=float))
