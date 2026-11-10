# %% [markdown]
# # Phase 1 — EDA
# Run from the repo root: `python -m notebooks.01_eda` is not valid (leading digit), use
# `python notebooks/01_eda.py`. Writes figures to reports/figures and numbers to reports/eda_stats.json.
# Labels are used here ONLY for descriptive statistics (positive-rate curves), never for features.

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

from src.io import CFG, T0, load
from src.labels import load_labels

FIG = CFG["paths"]["figures"]
FIG.mkdir(parents=True, exist_ok=True)
S: dict = {}  # all stats for the data card
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# %% load
users = load("users")
lab = load_labels()
ev = {k: load(k) for k in ["buy", "add", "remove", "search", "visit"]}
products = load("products")
qv = load("query_vectors")

grp = (users.select("uid", "in_train", "in_test")
       .join(lab.select("uid", "y"), on="uid", how="left")
       .with_columns(pl.when(pl.col("in_train")).then(pl.lit("train"))
                     .when(pl.col("in_test")).then(pl.lit("test"))
                     .otherwise(pl.lit("other")).alias("set")))

# %% 1. volumes & coverage
S["volumes"] = {k: {"rows": v.height, "users": v["uid"].n_unique()} for k, v in ev.items()}
S["volumes"]["visit"]["sum_page_visit_count"] = int(ev["visit"]["cnt"].sum())
S["n_users_total"] = users.height
S["n_users_in_events"] = int(users["in_events"].sum())
S["users_by_set"] = grp.group_by("set").agg(
    pl.len().alias("n"), pl.col("uid").is_in(
        pl.concat([v["uid"] for v in ev.values()]).unique().implode()).mean().alias("share_with_any_event")
).sort("set").to_dicts()

# duplicates / data quality
S["quality"] = {
    "buy_exact_dupe_rows": ev["buy"].height - ev["buy"].unique().height,
    "add_exact_dupe_rows": ev["add"].height - ev["add"].unique().height,
    "remove_exact_dupe_rows": ev["remove"].height - ev["remove"].unique().height,
    "search_exact_dupe_rows": ev["search"].height - ev["search"].unique().height,
    "visit_dupe_uid_date_url": ev["visit"].height - ev["visit"].select("uid", "date", "url").unique().height,
    "page_visit_count": ev["visit"]["cnt"].describe().to_dicts(),
}
prop_skus = set(products["sku"].to_list())
for k in ["buy", "add", "remove"]:
    s = ev[k]["sku"]
    S["quality"][f"{k}_sku_missing_in_properties_share"] = float((~s.is_in(list(prop_skus))).mean())
S["quality"]["n_products"] = products.height
S["quality"]["n_categories"] = products["cat"].n_unique()
S["quality"]["price_min_max"] = [int(products["price"].min()), int(products["price"].max())]
S["quality"]["price_n_unique"] = products["price"].n_unique()

# search: dominant query vector
qc = ev["search"]["q_id"].value_counts().sort("count", descending=True)
top_q = qc["q_id"][0]
S["search_top_query_share"] = float(qc["count"][0] / ev["search"].height)
S["search_n_distinct_queries"] = qc.height
S["search_top_query_vector"] = qv.filter(pl.col("q_id") == top_q).drop("q_id").row(0)

# %% 2. daily volume
fig, axes = plt.subplots(len(ev), 1, figsize=(12, 11), sharex=True)
daily = {}
for ax, (k, v) in zip(axes, ev.items()):
    d = (v.group_by("date").agg(pl.len().alias("rows"), pl.col("uid").n_unique().alias("users"))
         .sort("date"))
    daily[k] = d
    ax.plot(d["date"], d["rows"], lw=1, label="rows")
    ax.plot(d["date"], d["users"], lw=1, label="distinct users")
    ax.set_title(k)
    ax.legend(loc="upper left", fontsize=8)
    for sat in d.filter(pl.col("date").dt.weekday() == 6)["date"]:
        ax.axvline(sat, color="grey", alpha=.08)
fig.suptitle("Daily volume per event type (grey = Saturdays)")
save(fig, "01_daily_volume")

wk = {}
for k, d in daily.items():
    w = d.with_columns(pl.col("date").dt.weekday().alias("wd")).group_by("wd").agg(pl.col("rows").mean()).sort("wd")
    wk[k] = (w["rows"] / w["rows"].mean()).round(3).to_list()
S["weekday_index_mon_to_sun"] = wk
# last 14 days vs previous 28 days daily average (pre-11.11 ramp)
S["ramp_last14_vs_prev28"] = {
    k: round(float(d.filter(pl.col("date") >= pl.lit(T0) - pl.duration(days=14))["rows"].mean()
                   / d.filter((pl.col("date") < pl.lit(T0) - pl.duration(days=14))
                              & (pl.col("date") >= pl.lit(T0) - pl.duration(days=42)))["rows"].mean()), 3)
    for k, d in daily.items()}
S["daily_top_days"] = {k: d.sort("rows", descending=True).head(5).select(
    pl.col("date").cast(str), "rows").rows() for k, d in daily.items()}
S["daily_last7"] = {k: d.tail(7).select(pl.col("date").cast(str), "rows").rows() for k, d in daily.items()}

# %% 3. per-user summary (as of T0) for train/test
per = grp.filter(pl.col("set") != "other").select("uid", "set", "y")
for k, v in ev.items():
    a = v.group_by("uid").agg(
        pl.len().alias(f"{k}_n"),
        pl.col("dbt").min().alias(f"{k}_rec"),
        pl.col("date").n_unique().alias(f"{k}_days"),
    )
    per = per.join(a, on="uid", how="left")
per = per.with_columns(
    pl.min_horizontal([f"{k}_rec" for k in ev]).alias("any_rec"),
    pl.sum_horizontal([pl.col(f"{k}_n").fill_null(0) for k in ev]).alias("any_n"),
)
# distinct active days (any event)
act_days = pl.concat([v.select("uid", "date") for v in ev.values()]).unique().group_by("uid").agg(
    pl.len().alias("act_days"))
per = per.join(act_days, on="uid", how="left")

# activity profile
seg = per.with_columns(
    pl.when(pl.col("set") == "train").then(pl.format("train_y{}", pl.col("y"))).otherwise(pl.col("set")).alias("seg"))
prof = []
for name, df in [("train", seg.filter(pl.col("set") == "train")), ("test", seg.filter(pl.col("set") == "test")),
                 ("train_y1", seg.filter(pl.col("seg") == "train_y1")), ("train_y0", seg.filter(pl.col("seg") == "train_y0"))]:
    row = {"group": name, "n": df.height}
    for k in ev:
        row[f"has_{k}"] = round(float(df[f"{k}_n"].is_not_null().mean()), 4)
    row["has_any"] = round(float(df["any_rec"].is_not_null().mean()), 4)
    row["median_act_days"] = float(df["act_days"].fill_null(0).median())
    row["mean_buy_n"] = round(float(df["buy_n"].fill_null(0).mean()), 3)
    row["mean_any_n"] = round(float(df["any_n"].mean()), 2)
    prof.append(row)
S["activity_profile"] = prof

# %% 4. positive rate: with vs without purchase history, and by event-type presence
tr = per.filter(pl.col("set") == "train")
S["pos_rate_by_purchase_history"] = tr.group_by(pl.col("buy_n").is_not_null().alias("has_purchase_history")).agg(
    pl.len().alias("n"), pl.col("y").mean().round(4).alias("pos_rate")).sort("has_purchase_history").to_dicts()
combo = tr.with_columns(
    pl.concat_str([pl.when(pl.col(f"{k}_n").is_not_null()).then(pl.lit(k[0].upper())).otherwise(pl.lit("."))
                   for k in ev]).alias("pattern"))
S["pos_rate_by_event_pattern_BARSV"] = combo.group_by("pattern").agg(
    pl.len().alias("n"), pl.col("y").mean().round(4).alias("pos_rate")).sort("n", descending=True).head(15).to_dicts()
S["pos_rate_no_events"] = tr.filter(pl.col("any_rec").is_null()).select(
    pl.len().alias("n"), pl.col("y").mean().alias("pos_rate")).to_dicts()

# %% 5. recency curves
bins = [1, 2, 3, 4, 6, 8, 11, 15, 22, 29, 43, 57, 85, 113, 141]
labels_b = [f"{bins[i]}-{bins[i+1]-1}" for i in range(len(bins) - 1)]
fig, ax = plt.subplots(figsize=(11, 5))
rec_tab = {}
for k in list(ev) + ["any"]:
    c = f"{k}_rec"
    t = (tr.with_columns(pl.col(c).cut(breaks=[b - .5 for b in bins[1:-1]], labels=labels_b).alias("b"))
         .group_by("b").agg(pl.len().alias("n"), pl.col("y").mean().alias("pr")))
    nul = t.filter(pl.col("b").is_null())
    t = t.filter(pl.col("b").is_not_null()).with_columns(pl.col("b").cast(pl.Utf8))
    t = pl.DataFrame({"b": labels_b}).join(t, on="b", how="left")
    rec_tab[k] = {"bins": t["b"].to_list(), "pos_rate": [None if x is None else round(x, 4) for x in t["pr"].to_list()],
                  "n": t["n"].to_list(), "never": nul.select("n", "pr").rows()}
    ax.plot(range(len(labels_b)), t["pr"], marker="o", label=k)
ax.axhline(.2, color="k", ls="--", lw=.8)
ax.set_xticks(range(len(labels_b)), labels_b, rotation=45)
ax.set_xlabel("days since last event (1 = 2022-11-09)")
ax.set_ylabel("positive rate (train, 20% base)")
ax.set_title("Recency curves")
ax.legend()
save(fig, "02_recency_curves")
S["recency_curves"] = rec_tab

# %% 6. frequency curves
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
freq = {}
for ax, (c, cap, lab_) in zip(axes, [("buy_days", 15, "distinct purchase days"),
                                     ("act_days", 60, "distinct active days (any event)"),
                                     ("add_n", 30, "add-to-cart events")]):
    t = (tr.with_columns(pl.col(c).fill_null(0).clip(upper_bound=cap).alias("v"))
         .group_by("v").agg(pl.len().alias("n"), pl.col("y").mean().alias("pr")).sort("v"))
    freq[c] = t.with_columns(pl.col("pr").round(4)).rows()
    ax.plot(t["v"], t["pr"], marker=".")
    ax.set_xlabel(f"{lab_} (capped at {cap})")
    ax.set_ylabel("positive rate")
    ax.axhline(.2, color="k", ls="--", lw=.8)
save(fig, "03_frequency_curves")
S["frequency_curves"] = {k: v[:16] for k, v in freq.items()}

# %% 7. inter-purchase gaps (distinct purchase days, all users in events)
bd = ev["buy"].select("uid", "date").unique().sort("uid", "date")
gaps = bd.with_columns((pl.col("date").diff().over("uid")).dt.total_days().alias("gap")).drop_nulls("gap")
g = gaps["gap"]
S["inter_purchase_gap_days"] = {
    "n_gaps": g.len(), "n_repeat_buyers": gaps["uid"].n_unique(),
    "share_of_buyers_repeat": round(gaps["uid"].n_unique() / bd["uid"].n_unique(), 4),
    "quantiles": {q: float(g.quantile(q)) for q in [.1, .25, .5, .75, .9]}, "mean": round(float(g.mean()), 2),
    "share_le_14": round(float((g <= 14).mean()), 4)}
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(g.to_numpy(), bins=np.arange(1, 141, 1))
ax.set_xlabel("gap between consecutive distinct purchase days (days)")
ax.set_title("Inter-purchase gap distribution (repeat buyers, all users)")
save(fig, "04_interpurchase_gaps")
# purchases per (user, day)
S["buy_items_per_user_day"] = ev["buy"].group_by("uid", "date").len()["len"].describe().to_dicts()

# %% 8. products: price buckets & categories
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
pb = ev["buy"].join(products.select("sku", "cat", "price"), on="sku", how="left")
pa = ev["add"].join(products.select("sku", "cat", "price"), on="sku", how="left")
for lab_, df in [("catalog", products), ("bought", pb), ("carted", pa)]:
    h = df["price"].drop_nulls().value_counts().sort("price")
    axes[0].plot(h["price"], h["count"] / h["count"].sum(), label=lab_)
axes[0].set_xlabel("price bucket")
axes[0].set_title("Price bucket distribution")
axes[0].legend()
cc = pb["cat"].value_counts().sort("count", descending=True)
axes[1].plot(np.arange(1, cc.height + 1), np.cumsum(cc["count"]) / cc["count"].sum())
axes[1].set_xscale("log")
axes[1].set_xlabel("category rank (by purchases)")
axes[1].set_title("Cumulative share of purchases by category")
save(fig, "05_price_category")
S["products"] = {
    "price_mean_catalog": round(float(products["price"].mean()), 2),
    "price_mean_bought": round(float(pb["price"].mean()), 2),
    "price_mean_carted": round(float(pa["price"].mean()), 2),
    "n_categories_bought": cc.height,
    "top10_cat_share_of_purchases": round(float(cc["count"].head(10).sum() / cc["count"].sum()), 4),
    "top100_cat_share_of_purchases": round(float(cc["count"].head(100).sum() / cc["count"].sum()), 4),
    "distinct_skus_bought": pb["sku"].n_unique(),
}

# skus / urls seen in train vs test users
setmap = grp.select("uid", "set")
cov = {}
for k, col in [("buy", "sku"), ("add", "sku"), ("visit", "url")]:
    j = ev[k].select("uid", col).join(setmap, on="uid")
    s = {st: set(j.filter(pl.col("set") == st)[col].unique().to_list()) for st in ["train", "test", "other"]}
    cov[f"{k}_{col}"] = {"train": len(s["train"]), "test": len(s["test"]), "other": len(s["other"]),
                        "test_seen_in_train_share": round(len(s["test"] & s["train"]) / max(len(s["test"]), 1), 4),
                        "test_seen_in_train_or_other_share": round(len(s["test"] & (s["train"] | s["other"])) / max(len(s["test"]), 1), 4)}
S["id_coverage"] = cov
S["event_rows_by_set"] = {k: v.join(setmap, on="uid").group_by("set").len().sort("set").rows() for k, v in ev.items()}

# %% 9. train vs test comparison of key features + moment-based prevalence estimate
# If negatives were downsampled at random, test = pi*P(x|pos) + (1-pi)*P(x|neg)  =>  pi = (test - neg)/(pos - neg)
te = per.filter(pl.col("set") == "test")
pos, neg = tr.filter(pl.col("y") == 1), tr.filter(pl.col("y") == 0)
ind = {
    "has_buy": lambda d: d["buy_n"].is_not_null().mean(),
    "has_add": lambda d: d["add_n"].is_not_null().mean(),
    "has_search": lambda d: d["search_n"].is_not_null().mean(),
    "has_visit": lambda d: d["visit_n"].is_not_null().mean(),
    "has_any": lambda d: d["any_rec"].is_not_null().mean(),
    "any_rec_le_7": lambda d: (d["any_rec"].fill_null(999) <= 7).mean(),
    "buy_rec_le_28": lambda d: (d["buy_rec"].fill_null(999) <= 28).mean(),
    "add_rec_le_7": lambda d: (d["add_rec"].fill_null(999) <= 7).mean(),
    "act_days_ge_10": lambda d: (d["act_days"].fill_null(0) >= 10).mean(),
}
cmp = []
for nm, f in ind.items():
    p, n_, t = float(f(pos)), float(f(neg)), float(f(te))
    cmp.append({"feature": nm, "train_pos": round(p, 4), "train_neg": round(n_, 4), "train_all": round(float(f(tr)), 4),
                "test": round(t, 4), "pi_hat": round((t - n_) / (p - n_), 4) if abs(p - n_) > .01 else None})
S["train_vs_test"] = cmp

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, c, cap in zip(axes, ["any_rec", "act_days", "buy_days"], [140, 60, 15]):
    for nm, d in [("train_pos", pos), ("train_neg", neg), ("test", te)]:
        v = d[c].fill_null(cap + 1 if c == "any_rec" else 0).clip(upper_bound=cap + 1).to_numpy()
        ax.hist(v, bins=40, density=True, histtype="step", label=nm, lw=1.4)
    ax.set_title(c + (" (no events = 141)" if c == "any_rec" else ""))
    ax.legend()
save(fig, "06_train_vs_test")

# %% 10. historical base rate: share of event-users buying in (c, c+14] for historical cutoffs
from datetime import timedelta
first_seen = pl.concat([v.select("uid", "date") for v in ev.values()]).group_by("uid").agg(pl.col("date").min().alias("first"))
buyers = ev["buy"].select("uid", "date").unique()
hb = []
c = T0 - timedelta(days=14)
while c >= T0 - timedelta(days=126):
    # users with any event on or before c
    base = first_seen.filter(pl.col("first") < c)
    b = buyers.filter((pl.col("date") >= c) & (pl.col("date") < c + timedelta(days=14)))["uid"].unique()
    # buyers in window that were already "seen" before c
    rate_seen = float(base["uid"].is_in(b.implode()).mean())
    hb.append({"cutoff": str(c), "n_seen_before": base.height, "buy_rate_next14_seen": round(rate_seen, 4),
               "n_buyers_in_window": b.len(), "share_buyers_new": round(1 - float(b.is_in(base["uid"].implode()).mean()), 4)})
    c -= timedelta(days=7)
S["historical_14d_buy_rate"] = hb[::-1]

# %% write
out = ROOT / "reports" / "eda_stats.json"
out.write_text(json.dumps(S, indent=1, default=str))
print("wrote", out)
