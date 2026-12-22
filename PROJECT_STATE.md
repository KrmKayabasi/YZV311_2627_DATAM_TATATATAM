# PROJECT_STATE

_Last update: 2026-12-22. All phases (1–5) complete: WP-01/02/03/04/06/08 merged; WP-07 blend check, parsimony-aware selection (`A_d_p4_lgbm_pruned_3s`, 40 features), one-time sealed holdout (`0.78614`), 262k `fullfit`, single-pass SHAP/calibration/error diagnostics, and final IEEE LaTeX report completed._

## Status
| Phase | State |
|---|---|
| 1. Setup, labels, EDA | **done** (`src/io.py`, `src/labels.py`, `src/clean.py`, `notebooks/01_eda.py`) |
| 2. Validation design + baselines | **done** (`src/cv.py`, `src/features/base.py`, `src/baselines.py`, `src/adversarial.py`, `src/report_metrics.py`) |
| 3. Feature families | **done**: all families built, leakage-tested, evaluated; see "Phase 3" below |
| 3b. Paired rule, total contribution, promo, cluster | **done** (no new family accepted) |
| 4. Modelling & pruning (`WP-01/02/04/06/07`) | **done**: `173 → 40` frozen, GBDTs/LR/RF compared, `A_d_p4_lgbm_pruned_3s` chosen (`0.78602` dev / **`0.78614` holdout**) |
| 5. Diagnostics & final report (`WP-07`) | **done** (LaTeX ready in `report/final/main.tex`; PDF compiles on Overleaf / `tectonic`) |

**Protocol (since 2026-11-07):** the 20% holdout (`holdout_val`) is sealed. All CV, feature selection, tuning and early stopping use the **dev users only** (209,660; existing `fold_s*`), early stopping on an inner 10% split. The holdout was scored once at the end (`src/final.py`, 2026-12-22, AUC 0.78614); the final submission is a refit on all labelled users. Experiment ids under this protocol start with `A_d_` / `B_d_`. Earlier ids (`A_base1..4`, `A_base4b`) used all 262k users and are not comparable.

**Final model: `A_d_p4_lgbm_pruned_3s` (40 features, 3-seed dev OOF 0.78602).** **Phase 3 reference (2026-11-08): `A_d_p3_r_search_raw_3s` = base + visit + prod + search_raw (173 features), dev OOF 0.78457 (s42), 3-seed mean 0.78464.** Previous: `A_d_p3_prod_3s` (139 features, 3-seed mean 0.78415, public LB 0.78160). Track B = Track A (no hist_* family helped). Phase 3 started from `A_d_base4` (dev OOF 0.77257, 3-seed mean 0.77264).

Public LB so far: `A_base4b` 0.76999, `A_d_p3_prod_3s` 0.78160. Final submissions: see `reports/final_fullfit.json`.

Leakage gate: `pytest -q` (tests/test_leakage.py) must pass for a family before `src.build_features` accepts it (code-hash stamps in `data/features/_leak_ok/`).

Reproduce Phase 2: `python -c "from src.io import build_dedup; build_dedup()"`, then `python -m src.baselines`, then `python -m src.adversarial --pi 0.058`. Folds are fixed in `data/folds.parquet` (do not regenerate).

Reproduce Phase 1: `python -c "from src.labels import check_user_files; from src.io import build_interim; check_user_files(); build_interim(force=True)"` then `python notebooks/01_eda.py`. Numbers: `reports/eda_stats.json`. Figures: `reports/figures/01–06_*.png`.

---

## Data Card

### Files & counts (verified against `configs/base.yaml` and the raw data guide; all assertions pass)
| File | Rows | Notes |
|---|---|---|
| `users/train_users.csv` | 262,075 | unique |
| `users/train_labels.csv` | 262,075 | 52,415 pos / 209,660 neg (20.00%), values {0,1}, no dupes, same user set **and same row order** as train_users |
| `users/test_users.csv` | 200,000 | unique, **0 overlap** with train |
| `users/sample_submission.csv` | 200,000 | same users **and same row order** as test_users; all values 0.0 |
| `events/product_buy` | 676,770 | 241,205 users |
| `events/add_to_cart` | 1,464,916 | 260,317 users |
| `events/remove_from_cart` | 653,778 | 137,957 users |
| `events/search_query` | 2,376,506 | 163,674 users, 594,926 distinct query vectors |
| `events/page_visit` | 8,988,616 | 396,146 users; Σ page_visit_count = 21.46 M; unique per (user, date, url) |
| `events/product_properties` | 1,260,365 | unique sku; 6,774 categories; price bucket 0–99 (100 values) |

No other files are used. The early exploratory notebook is archived in `notebooks/archive/` (see `report/notes/early_eda.md`); it is not part of this pipeline.

### Types & format
- All ids are strings (`user_<32 hex>`, `sku_…`, `url_…`, `cat_…`). Mapped to `Int32` ids (sorted string order → carries no label/membership information; never a feature). Cached in `data/interim/`.
- `event_date` is a `YYYY-MM-DD` **string, day granularity** in all event files → `date` (Date) and `dbt` = days before T0 (Int16, 1 = 2022-11-09, 140 = 2022-06-23).
- `query` / `name`: 16 space-separated integers in `[...]`, always 16 values, range 0–255 → quantized uint8 vectors, parsed to `q00..q15` / `n00..n15` (UInt8). Queries are deduplicated to `q_id`.
- Every sku in buy/add/remove exists in product_properties.

### Leakage checks (rule 1)
- Date range of every event table: **2022-06-23 … 2022-11-09**. 0 rows ≥ T0, 0 nulls, 0 rows before the feature start. `src/clean.enforce_before_t0` drops/reports violators; `src/io.load` re-asserts `max(date) < T0` on every load.

### User universe
- The event files contain **exactly the 462,075 train ∪ test users**, no other users. Every train and test user has ≥ 1 event (share with no events = 0%).
- ⇒ "Global" statistics (sku/url popularity, category cycles) can only be computed over train ∪ test. That is label-free and allowed (rule 5), but note that this population is enriched with future buyers because train negatives were downsampled.
- First-seen month (any event): Jun 52.5k, Jul 132k, Aug 94k, Sep 83k, Oct 78.5k, Nov (1–9) 21.9k. Train positive rate by first-seen month: Jun 26.0%, Jul 19.2%, Aug 16.6%, Sep 18.3%, Oct 21.3%, Nov 25.9% (U-shape: long-tenure loyal users and very new users both buy more).

### Data quality / quirks
- **Exact duplicate rows** are common (day granularity): buy 129k (19%), add 322k (22%), remove 107k (16%), search 1.20M (50%). For buy, (user, sku, date) multiplicity is 1 for 431k triples and **exactly 2 for 106k** but only 3 for 8k → looks like systematic double logging, not quantity. Features should use both raw counts and deduplicated counts (distinct sku-days); let CV decide.
- **Dominant query vector** `[203 242 203 … 240]` = **30.1%** of all searches (likely the empty/default query). 37.6k users have only this query. Treat it as a separate "default search" signal; exclude it from query-vector features.
- 64k buyers have no page visit at all; 79k buyers have no add-to-cart; only 68.6% of (user, sku, day) purchases are preceded by an add-to-cart of the same sku → purchase logging is not fully funnel-consistent (probably different channels, e.g. app/direct buy).
- `page_visit_count`: median 1, mean 2.39, max 748 (heavy tail → log/clip).
- Purchases per (user, day): median 1, mean 1.84, max 253.

### Temporal patterns
- Strong **weekly cycle**: Saturday is the lowest day (buy index 0.73, visits 0.79), Mon–Wed the highest (≈1.10–1.16).
- Upward trend over the 140 days for add/remove/search (cart and search volume ≈ 3× from July to November); buys and visits trend up more mildly.
- **Pre-11.11 pattern:** purchases dip on 11-01 … 11-05 (≈5k/day) and spike on 11-06 … 11-09 (7–9k/day); all event types peak on **Sun 2022-11-06** (visits 102.6k, searches 30.9k, adds 20.1k). Last-14-days vs previous-28-days daily volume: buy ×1.13, visit ×1.18, search ×1.06, add ×1.04. Other peaks: 10-23, 10-25/26 (likely smaller promos). Cart-building right before 11.11 is visible.

### Activity profile (share of users with ≥ 1 event of each type)
| Group | n | buy | add | remove | search | visit | median active days | mean events |
|---|---|---|---|---|---|---|---|---|
| train | 262,075 | 53.2% | 56.9% | 30.6% | 36.3% | 86.0% | 2 | 33.1 |
| test | 200,000 | 50.9% | 55.7% | 28.9% | 34.3% | 85.4% | 2 | 27.4 |
| train y=1 | 52,415 | 64.5% | 63.2% | 40.1% | 47.4% | 88.8% | 5 | 65.6 |
| train y=0 | 209,660 | 50.4% | 55.3% | 28.2% | 33.5% | 85.3% | 2 | 25.0 |

Test sits close to train negatives, as expected from the lower test prevalence.

### Positive rate (train, base 20%)
- **With vs without purchase history:** 24.3% (n = 139,424) vs **15.2%** (n = 122,651). This is the required report segment; 47% of train users have no purchase history, and their positives are 35% of all positives.
- **Recency is the strongest single signal** (fig. 02). Last visit 1 day ago: 49.9% → 113–140 days ago: 5.6%. Last search 1 day: 61.6%, last remove 1 day: 62.0%, last add 1 day: 58.9%, last buy 1 day: 51.6% (buy decays slowest: still 12.5% at 113–140 days).
- **Frequency** (distinct purchase days): 0 → 15.2%, **1 → 16.8%** (single buyers barely above non-buyers), 2 → 33.6%, 3 → 47.2%, 5 → 63.2%, 10 → 81.1%. Repeat purchasing is the key, not "has bought".
- Distinct active days: 1 → 10.5%, 5 → 21.6%, 10 → 29.3%, 16 → 40.0%.
- **Add-to-cart count is non-monotonic:** 0 adds → 17.1%, 1 add → 13.6%, then rising (5 → 25.6%, 15 → 41.6%). Users who carted once and left are worse than users who never carted.
- Event-type pattern (B/A/R/S/V present): visit-only 19.0% (n 52k); all five 40.0% (n 36k); buy-only 15.6% (n 34k); add+remove+visit without buy 7.0% (n 12.7k, the worst large segment: abandoned carts).

### Inter-purchase gaps (distinct purchase days, all users)
- 25.7% of buyers are repeat buyers (61.9k users, 125.7k gaps).
- Gap quantiles: p10 = 2, p25 = 5, **median = 14**, p75 = 34, p90 = 62 days; mean 23.8; **50.8% of gaps ≤ 14 days** → "overdue ratio" vs a 14-day horizon is promising.

### Products
- Price bucket mean: catalog 47.7, bought 49.4, carted 45.8 (bought items slightly pricier than carted).
- 5,559 categories have purchases; long tail: top 10 categories = 11.5% of purchases, top 100 = 36.3%.
- Train vs test id overlap is low: only 36% of skus bought by test users and 27% of urls visited by test users are also seen for train users → sku/url-level features must rely on global (all-user) statistics with smoothing, not on per-id memorization.

### Train vs test & prevalence
- No events outside train ∪ test; the test activity distribution lies between train negatives and train positives, much closer to the negatives (fig. 06).
- **Moment-based prevalence estimate** (if downsampling was random, `test = π·pos + (1−π)·neg` for any indicator): π̂ = 0.037 (has_buy), 0.049 (has_add), 0.054 (has_search), 0.051 (has_visit), 0.063 (any event ≤ 7 d), 0.060 (buy ≤ 28 d), 0.065 (add ≤ 7 d), 0.058 (≥ 10 active days). Range ≈ **4–6.5%**. The spread is somewhat larger than sampling noise (≈ ±0.01), so the test set may not be a perfectly random natural sample; adversarial validation on negatives-only (Phase 2) will check this.
- Historical analogue: share of already-seen users who buy within the next 14 days, rolling cutoffs Jul–Oct: 10.0% (Jul 7, small base) falling to 5.2–5.8% for Sep–Oct cutoffs. **⚠ This rate is biased upward and is NOT a validation of π̂.** The event population is train ∪ test, and train negatives were downsampled, so the population over-represents future buyers. Those users also buy more in historical windows. It is descriptive only.
- ⇒ Precision@K / Lift / AP on the 20%-positive train set will strongly overstate test values; report them prevalence-adjusted with π̂.

### Figures
`reports/figures/01_daily_volume.png`, `02_recency_curves.png`, `03_frequency_curves.png`, `04_interpurchase_gaps.png`, `05_price_category.png`, `06_train_vs_test.png`.

---

## Phase 2 — Validation design & baselines

### Folds (`data/folds.parquet`, generated once, shared by all experiments in both tracks)
`user_id, uid, y, fold_s42, fold_s7, fold_s2024, holdout_val`. StratifiedKFold(5, shuffle) for seeds 42 / 7 / 2024; each fold has 52,415 users at exactly 20.0% positives. `holdout_val`: stratified 80/20 split (seed 42): 209,660 / 52,415 users, 20% positives each. Main loop: `fold_s42`; important decisions: all 3 seeds.

### Interim tables
Raw and deduplicated tables both kept: `{buy,add,remove,search}.parquet` and `*_dd.parquet` (exact duplicate rows removed). Rows raw → dedup: buy 676,770 → 547,495; add 1,464,916 → 1,142,803; remove 653,778 → 546,516; search 2,376,506 → 1,177,439. The raw-vs-dedup decision is made in Phase 3 by CV. Univariately they are equivalent (buy_n 0.6230 vs buy_n_dd 0.6237).

### Univariate AUC (train, oriented; full table `reports/univariate_auc.csv`)
| Feature | AUC | dir | AUC with purchase history | AUC no purchase history |
|---|---|---|---|---|
| any_rec (days since last event) | **0.7188** | − | 0.712 | 0.711 |
| visit_rec | 0.6902 | − | 0.683 | 0.710 |
| visit_n_w28 (page views, 28 d) | 0.6864 | + | 0.690 | 0.668 |
| act_days | 0.6800 | + | 0.693 | 0.633 |
| visit_days | 0.6593 | + | 0.672 | 0.632 |
| any_n_w7 | 0.6543 | + | 0.662 | 0.627 |
| buy_rec | 0.6241 | − | 0.664 | – |
| buy_n_dd / buy_days | 0.6237 / 0.6234 | + | 0.663 / 0.662 | – |
| add_n_w28 | 0.6193 | + | 0.654 | 0.541 |
| add_rec | 0.6126 | − | 0.669 | **0.483** |
| search_rec | 0.6035 | − | 0.650 | 0.507 |
| remove_rec | 0.5807 | − | 0.633 | **0.471** |
| has_purchase_history | 0.5707 | + | – | – |
| any_first (tenure) | 0.5084 | + | 0.534 | 0.451 |

Fold std of univariate AUCs: 0.001–0.003. Visit-based recency and volume dominate. Cart and search signals **reverse direction** in the no-purchase-history segment (more cart/remove activity without ever buying → less likely to buy), so trees will need interactions with `has_purchase_history`.

### Baselines (`experiments/log.csv`)
| exp_id | Model | n feat | OOF AUC (s42) | fold std | OOF s7 / s2024 | 80/20 holdout | AUC with hist | AUC no hist |
|---|---|---|---|---|---|---|---|---|
| A_base1 | −days since last purchase (no purchase → last) | 1 | 0.62414 | 0.0029 | – | 0.62749 | 0.6644 | 0.5 (constant) |
| A_base2 | −days since last event | 1 | 0.71882 | 0.0017 | – | 0.71998 | 0.7122 | 0.7106 |
| A_base3 | Logistic regression, log RFM + cart/visit counts + NaN flags | 28 | 0.75623 | 0.0015 | 0.75625 / 0.75626 | 0.75675 | 0.7486 | 0.7511 |
| A_base4 | LightGBM (lr 0.05, 63 leaves, ES 200), base features | 51 | **0.77381** | 0.0018 | 0.77386 / 0.77382 | 0.77483 | 0.7546 | **0.7817** |

- Base4 best iterations 106–192 (lr 0.05); top gain: any_rec 36%, buy_days 13%, visit_rec 6%, act_days 3.5%, add_rec 3.5%.
- The seed-to-seed spread of OOF AUC is < 0.0001, so differences ≥ 0.0005 are real (as the acceptance rule assumes).
- Within-segment AUC is **lower for users with purchase history** (0.755) than without (0.782). Within-segment AUCs are not directly comparable with the overall AUC, because `has_purchase_history` itself separates the segments.
- A_base4 used each outer validation fold for early stopping, which is slightly optimistic. Fixed in **A_base4b**: early stopping on a stratified 10% inner split of each training fold (and of the holdout's training part); the outer fold only scores. All later experiments use this protocol (`src/train.py`).

| | OOF s42 | fold std | OOF s7 / s2024 | 3-seed mean | 80/20 holdout | AUC with hist / no hist | best iters |
|---|---|---|---|---|---|---|---|
| A_base4 (ES on outer fold) | 0.77381 | 0.0018 | 0.77386 / 0.77382 | 0.77383 | 0.77483 | 0.7546 / 0.7817 | 106–192 |
| **A_base4b** (ES on inner 10%) | **0.77339** | 0.0019 | 0.77358 / 0.77338 | **0.77345** | **0.77448** | 0.7542 / 0.7812 | 108–196 |
| Δ | −0.00042 | | | −0.00038 | −0.00035 | −0.0004 / −0.0005 | |

The ≈ −0.0004 difference combines two effects: the removed early-stopping optimism and 10% less training data per fold. It is below the 0.0005 noise threshold. Ranking conclusions are unchanged; A_base4b is the reference for Phase 3.
- Base4b extra segments (OOF s42): cart-active (28 d) 0.752 (n 54k); no-history cart users 0.796 (n 54k); visit-only 0.745 (n 52k); inactive > 28 d **0.691** (n 140k, 10.2% positive) ← the weakest large segment.

### Prevalence estimate
- EM prior adjustment (Saerens 2002) on base4's fold-averaged test scores (3 seeds × 5 folds): **π̂ = 0.058**. OOF mean score 0.200 (calibrated at 20%), test mean score 0.175.
- Consistent with the Phase 1 moment estimates (0.037–0.065). (The historical 14-day buy rate is biased upward and is not used as validation; see the Data Card.)
- Base4 prevalence-dependent metrics (OOF s42): AP 0.494 at 20% → **0.222 adjusted to π̂**; top 5%: precision 0.680 → 0.288 adjusted, lift 3.40 → 4.97 adjusted; top 10%: precision 0.593 → 0.225 adjusted, recall 0.296 → 0.388 adjusted, lift 2.96 → 3.88 adjusted.

### Id overlap: user-level vs event-weighted (`reports/phase2_adversarial.json`)
| Id | Distinct test ids seen in train | **Test events** on ids seen in train | Same reference set (60% of train negatives) → other train negatives / train positives / test |
|---|---|---|---|
| buy sku | 36.1% | **57.5%** | 44.1% / 41.2% / 43.8% |
| add sku | 39.0% | **64.6%** | 50.9% / 48.7% / 50.8% |
| remove sku | 31.6% | 52.6% | 37.9% / 35.4% / 38.0% |
| visit url (rows) | 27.3% | **69.4%** | 62.7% / 62.0% / 63.1% |
| visit url (page_visit_count weighted) | 27.3% | **74.0%** | 67.7% / 69.9% / 68.5% |
| search query vector | 18.3% | 59.6% | 52.1% / 60.6% / 53.7% |
| buy category | 92.9% | 99.8% | 99.2% / 99.2% / 99.2% |

The low distinct-id overlap comes from the long tail: event-weighted, most test activity is on ids seen in train. Against a size-matched reference, test users look like held-out train negatives (differences ≤ 0.4 pp), so there is **no id-level shift**. Sku/url statistics computed globally (train ∪ test, label-free) will transfer.

### Adversarial validation (LightGBM, 5-fold, base features)
| Run | AUC | Null reference ("no shift, π = 0.058"), 3 runs |
|---|---|---|
| all train vs test | 0.5362 (fold std 0.0015) | 0.5358 (0.5355–0.5360) |
| train negatives only vs test | 0.5140 (fold std 0.0021) | 0.5136 (0.5124–0.5151) |

The null reference is built only from train users: train side = folds 2–4; pseudo-test = all fold-0/1 negatives plus fold-0/1 positives subsampled to 5.8% prevalence. Both real AUCs fall **inside the null range**: the train/test difference is fully explained by the lower test prevalence, and there is **no serious covariate shift**. The top adversarial features in the real and null runs are the same (any_rec, buy_days, visit_rec, rec features), which is again the prevalence signature.
- Per-feature check (`reports/adversarial_univariate.csv`, real (train neg vs test) minus null): the largest excess is on the purchase-history features (buy_first −0.0027, buy_rec −0.0024, buy_days −0.0022, has_purchase_history −0.0020). Test users have slightly less purchase history than π̂ = 0.058 implies, which matches the lower moment π̂ from has_buy (0.037). It is about 2–3 standard errors and practically negligible (adversarial AUC unchanged). No feature needs to be dropped.

## Protocol change: sealed holdout (dev-only CV)
Stratification of the existing folds inside the dev subset (`reports/dev_fold_stratification.json`): dev = 209,660 users, 41,932 positives (20.00%); holdout = 52,415 users (20.00%).

| seed | fold sizes | positive rate per fold |
|---|---|---|
| 42 | 41,851 / 41,841 / 41,861 / 41,951 / 42,156 | 19.97 / 20.00 / 19.98 / 19.92 / 20.13 % |
| 7 | 41,897 / 41,887 / 41,982 / 41,923 / 41,971 | 19.94 / 20.02 / 20.02 / 19.97 / 20.05 % |
| 2024 | 41,869 / 42,018 / 42,010 / 41,874 / 41,889 | 20.20 / 19.98 / 19.95 / 19.95 / 19.93 % |

Max deviation 0.2 pp, so no refolding is needed.

| exp_id | protocol | OOF s42 | fold std | s7 / s2024 | 3-seed mean | best iters | runtime |
|---|---|---|---|---|---|---|---|
| A_base4b | all 262k users, inner ES | 0.77339 | 0.0019 | 0.77358 / 0.77338 | 0.77345 | 108–196 | – |
| **A_d_base4** | dev 210k only, inner ES | **0.77257** | 0.0019 | 0.77266 / 0.77269 | **0.77264** | 119–153 | 104 s |

The −0.0008 difference comes from 20% less training data (and a different evaluation population). Phase 3 compares against A_d_base4. No Phase 3 experiment had been logged before this change: the first cart attempt stopped at the leakage gate, so nothing else needed rerunning.

A_d_base4 segment AUCs (dev OOF s42): with history 0.7538 / no history 0.7800; cart-active 0.7526; no-history cart users 0.7945; visit-only 0.7461; inactive > 28 d 0.6879; activity quartiles (act_days): Q1 (= 1 day, n 79k, 10.4% pos) **0.6818**, Q2 (2 days) 0.7258, Q3 (3–6) 0.7383, Q4 (> 6, 36.6% pos) 0.7464.

Note: the Phase 2 univariate AUC table and the adversarial/EM analyses used all 262k users. They involved no model selection on the holdout, but from now on univariate screening uses dev users only.

## Same-day repeated rows: H1 (logging error) vs H2 (real behaviour)
`notebooks/02_duplicates.py` → `reports/duplicates.json`, `reports/figures/dup_01..05_*.png`. Day granularity: "exact duplicate" = same (user, sku | query, day) repeated.

| Test | Result | Supports |
|---|---|---|
| a. Multiplicity k (buy) | k = 1: 431k, 2: 106k, **3: 8.4k** (zero-truncated NB expects 14.2k), 4: 1.1k, 6: 120 (NB 12), 8: 23 (NB 0.1). **91% of repeated triples are exactly k = 2**; n3/n2 = 0.079 vs NB 0.149; mild even excess in the tail (n6/n5 0.50, n8/n7 0.64 vs NB 0.08, 0.06). | **H1** for buy (a spike at exactly 2, not a smooth quantity curve) |
| a. Multiplicity (add, remove, search) | Smooth, monotone ratios with no even/odd alternation (add n4/n3 0.40, n5/n4 0.48, n6/n5 0.57); heavier tails than NB (power users). Search is close to NB at every k. | **H2** for add/remove/search |
| b. Within (user, day), ≥ 2 keys | buy: "all repeated" days 8,936 vs 1,439 expected if triples repeated independently; 40% of days with any repeat have the whole basket repeated. add: 5,456 vs 2,152 (7.5%); remove 1,191 vs 254 (5.3%); search 9,156 vs 7,876 (7.3%). | **H1** for buy (whole baskets doubled); add/remove/search mostly partial → H2 |
| c. Price bucket / category | buy repeat rate **rises with price**: 0.16 (0–9) → 0.25 (80–89) → **0.36 (90–99)**. Unchanged on normal days (0.08 → 0.29). Top-30 category rates 0.13–0.49. add: highest for the cheapest items (0.20 vs ≈ 0.155 elsewhere), flat otherwise; remove flat. | buy: **H1** (people do not buy two of the most expensive items more often); add: weak H2 (cheap items added repeatedly) |
| d. Time | **buy: episodic spikes**: 33 days with repeat rate > 0.3 (up to 0.80), roughly at each month end (06-30/07-01, 07-27…08-01, 08-22…09-01, 09-27…10-01, 10-24…10-31) and **11-04 … 11-08**. Normal days ≈ 0.10–0.12. Spike days hold 25% of buy triples, and half of their triples are doubled (k = 2: 61.7k vs k = 1: 67.9k). add/remove/search: flat (daily std 0.010 / 0.011 / 0.036); weekday effect only for buy (Fri 0.25 vs Tue 0.19). | **H1** for buy (an on/off process, a pipeline artifact); H2 for the others |
| e. Per-user extra-row share (≥ 5 rows) | buy: 27% of users have 0; no clear second mode at 0.5 (7% in 0.45–0.55). search: median 0.49 (most users repeat searches). | Inconclusive for buy (the artifact is day-level, not user-level); H2 for search |
| f. Cross-table | P(add repeated \| buy repeated) = 0.40 vs 0.27 when buy is not repeated; for buy k = 2 triples, add k = 2 in only 19.5% (vs 13.7% for buy k = 1). Search is unaffected (0.68 vs 0.66). Add-remove-add: 61% of add k ≥ 2 triples have a same-day remove (vs 19% for k = 1), and in 62.5% of them remove = add − 1. | Buy doubling is not mirrored by client events → **H1 in the order pipeline** (not a double-firing device); add-remove-add → **H2** for add/remove |
| g. Search default query | The default code produces 43% of all extra search rows; its triples repeat 65% of the time vs 33% for other queries. | H2 (repeated empty/landing searches) |
| h. dup features | Univariate AUC (dev): dup_all_n 0.607, dup_search_n 0.590, dup_buy_share 0.584, mostly a volume proxy. **CV: base4 + 13 dup features = 0.77244 vs 0.77257 (Δ −0.00013**, folds −0.0004…+0.0002). | The dup features add nothing; the dup family is not used |

**Conclusion.** Buy repeats are dominantly a logging artifact (H1): episodic month-end spikes, whole baskets doubled, rising with price, not mirrored by add events. **The 11-04 … 11-08 spike sits right before T0**, so raw buy counts in the most important short windows are inflated by the artifact. Add/remove/search repeats look like real behaviour (H2). Expected decision (still confirmed by CV per family): **buy → dedup**; add/remove/search → raw (or both if CV says so).

## Query / name codes (product quantization), `notebooks/03_pq_codes.py` → `reports/pq_codes.json`, `pq_01_hamming.png`
- Each of the 16 positions uses all 256 codes, at ≈ 7.9–8.0 bits of entropy per position. This is typical of PQ codebooks; the numbers are indices, not magnitudes, so no means, cosine or k-means on them.
- **Hamming similarity is meaningful within a codebook.** Same-category product pairs: on average 2.79 / 16 equal positions vs **0.065** for random pairs (chance = 16/256 = 0.0625). P(≥ 4 equal) = 28% vs 0.18%; per position 0.13–0.19 vs 0.004. Unchanged when the 0.56% constant codes are excluded.
- Two different queries of the same user: 2.11 equal positions vs 0.067 random (P(≥ 4) 22% vs 0.2%). Users' searches are topically coherent.
- **Query codes and name codes do NOT share a codebook.** A non-default search vs skus carted/bought by the same user on the same day: 0.0705 equal positions vs 0.0622 for random skus, i.e. chance level (P(≥ 4) 0.05% vs 0.02%). ⇒ No search ↔ product similarity features. Hamming features are used only within names (product taste coherence) and within queries (search coherence/repetition), plus categorical code statistics.

## Phase 3 — Feature families (dev-only CV; Δ vs the accepted set at that time)
Protocol per family: leakage test (stamp) → seed 42 run for each variant → accept if Δ ≥ 0.0005, confirmed on 3 seeds → otherwise reject. Borderline families (all-positive but < 0.0005) were also tested as a bundle. Logs: `experiments/log.csv` (`A_d_p3_*`, `B_d_p3_*`); details: `reports/experiments/{exp_id}.json`; state: `experiments/phase3_state.json`.

| # | Family (features added) | Variant results, Δ OOF s42 | 3-seed Δ | Decision |
|---|---|---|---|---|
| – | dup (13) | −0.00013 (vs base4) | – | rejected (duplicate analysis, h) |
| 1 | cart (49): open cart, add→buy conversion, LOO sku conversion, windows, price | raw +0.00009, dd +0.00004 | – | rejected |
| 2 | **visit (57)**: windows 1–56, gaps, momentum, **LOO URL popularity / same-day buy & add rates** | +0.01046 | **+0.01048** (+0.01046/+0.01051/+0.01047) | **accepted** |
| 3 | buy (101): windows, gaps/overdue, price, repeat skus | raw −0.00008, **dd +0.00016** | – | rejected |
| 4 | act (122): windows, momentum, streaks, mix, decayed counts | raw +0.00018, **dd +0.00038** | dd +0.00026 | rejected (borderline) |
| 5 | search (34): default query, repetition, LOO code popularity / same-day buy & add rate, Hamming coherence | **raw +0.00043**, dd +0.00036 | raw +0.00042 | rejected (borderline) |
| 6 | **prod (31)**: category diversity/entropy, LOO category repurchase cycle & repeat rate, sku/category trend, name-code Hamming, 12-dim TF-IDF SVD | +0.00125 | **+0.00103** (+0.00125/+0.00113/+0.00072) | **accepted** |
| 7 | btyd (3): own BG/NBD (P(alive), E[purchases 7/14 d]); a at its lower bound | −0.00026 | – | rejected |
| B | hist (12): user historical 14-day rate, URL / query forward-purchase rates (LOO) | −0.00018 | – | rejected (Track B) |
| B | histm (1): stacked snapshot LightGBM (6 cutoffs, base + visit) | −0.00008; hist + histm −0.00003 | – | rejected (Track B) |
| – | bundle act_dd + search_raw | +0.00052 | **+0.00049** (+0.00052/+0.00022/+0.00072; fold std 0.00117 vs 0.00157) | rejected *just* below the rule; **human may override**; retest after tuning |
| – | bundle act_dd + search_raw + buy_dd + cart_raw | +0.00053 (331 features) | – | rejected |

> **Report note (btyd):** the rejection may reflect a poor BG/NBD fit rather than the absence of signal. The MLE drove the dropout parameter a to its lower bound (1.0001), where the conditional expectation (factor (a+b+x−1)/(a−1)) becomes unstable; exp7/exp14 reach 3.0/5.9 for some users. No fix is planned (the purchase-recency information is already carried by base/prod), but the report should state that BG/NBD was not converged at an interior optimum.

**Raw vs dedup** (decided after the duplicate analysis): buy dd > raw (+0.00024) and act dd > raw (+0.00020), both consistent with H1 for buy repeats; search raw > dd (+0.00007, H2); cart ≈. The accepted set uses base (has both raw and dd totals) and prod (dd tables).

**URL statistics check (visit):** the whole visit gain comes from the 15 URL-level LOO features (without them: +0.0001; only them: +0.0101). Because the event population is label-selected (downsampled train negatives), `notebooks/04_selection_check.py` (diagnostic only, uses membership) recomputed them from different populations: all 0.78303; test-only (not label-selected) 0.78213; train-only 0.78295; random 200k train users (size-matched) 0.78260. The gain is behavioural; at most ≈ 0.0005 could come from the sample design (test-only vs size-matched train: 0.00047, within noise). The production definition (all users, rule 5) is kept.

**hist redundancy:** hist_model_score alone has dev AUC 0.7765, but Spearman 0.944 with the Track A OOF score; hist_user_rate 0.61, hist_url_max_w28 0.65 (32% coverage). They duplicate what Track A already captures.

### Leave-one-family-out ablation on the final set (s42; reference 0.78427)
| Removed | OOF without | Δ | with hist / no hist / inactive > 28 d / act Q1 |
|---|---|---|---|
| base | 0.77577 | −0.00851 | −0.0053 / −0.0134 / −0.0127 / −0.0102 |
| visit | 0.77379 | **−0.01049** | −0.0021 / −0.0221 / −0.0195 / −0.0140 |
| prod | 0.78303 | −0.00125 | −0.0022 / −0.0002 / −0.0022 / −0.0023 |

### Final-set segment AUCs (A_d_p3_prod_3s, s42)
with history 0.7585 · no history 0.8016 · cart-active 28 d 0.7629 · no-history cart users 0.8272 · visit-only 0.7590 · inactive > 28 d 0.7092 · activity quartiles Q1 (1 day) **0.6979** / Q2 0.7407 / Q3 0.7525 / Q4 0.7567. The weakest segments are users with a single active day and users inactive for > 28 days.

### RQ1 / RQ2 (same LightGBM, dev CV s42; `reports/rq1_rq2.json`)
| Question | Feature set | n | OOF AUC | with hist / no hist |
|---|---|---|---|---|
| RQ1 | purchase features only (base buy_* + buy_dd) | 56 | 0.65324 | 0.7091 / 0.4986 |
| RQ1 | + browsing (visit), cart, search | 235 | **0.78365** (+0.130) | 0.7572 / 0.8020 |
| RQ2 | all-period totals only (counts, no windows/recency/days) | 14 | 0.72372 | 0.7104 / 0.7144 |
| RQ2 | + temporal summaries (windows, recency, active days, gaps, momentum, ratios; no URL stats) | 158 | **0.77309** (+0.049) | 0.7543 / 0.7804 |

## Phase 3b — paired acceptance rule, re-evaluation (2026-11-07)
**Acceptance rule:** screen on seed 42 (Δ > 0 and ≥ 4/5 fold deltas > 0) → 3 seeds × 5 folds = 15 paired fold deltas vs the reference: accept if mean > 0, t > 2 and ≥ 11/15 positive. Decisions are stored in `experiments/log.csv` (`decision`, `paired_*`, `fold_std_delta`) and `experiments/phase3_state.json`. The reference reports were backfilled with per-seed fold AUCs by a deterministic re-run (OOF AUCs identical to the logged values).

### Re-evaluation of the rejected Phase 3 families, all against `A_d_p3_prod_3s` (base + visit + prod), 3 seeds each
| Candidate | Δ s42 (folds > 0) | paired mean Δ | t | positive / 15 | fold std Δ | Decision |
|---|---|---|---|---|---|---|
| bundle act_dd + search_raw | +0.00052 (3/5) | +0.00048 | 2.65 | **10/15** | −0.00016 | **not accepted**: screen fails (3/5) and 10/15 < 11 |
| act_dd | −0.00011 (2/5) | +0.00015 | 1.20 | 10/15 | −0.00018 | rejected |
| search_raw | +0.00029 (3/5) | **+0.00050** | **3.17** | **11/15** | −0.00020 | rejected by the screen (3/5 folds), although the paired criterion passes (borderline, **human decision**) |
| buy_dd | −0.00018 (1/5) | +0.00008 | 0.56 | 7/15 | −0.00024 | rejected |
| cart_raw | −0.00019 (2/5) | +0.00003 | 0.23 | 8/15 | −0.00012 | rejected |
| btyd | −0.00026 (1/5) | −0.00006 | −0.48 | 6/15 | −0.00021 | rejected |

- **A3:** the act_dd + search_raw bundle does **not** pass the new rule. Only 10 of 15 paired fold deltas are positive (11 needed), and seed 42 has only 3/5 positive folds. The whole bundle gain comes from search_raw: on top of prod, act_dd alone is t = 1.2. **The reference therefore stays `A_d_p3_prod_3s`** (dev OOF 0.78427 s42, 3-seed mean 0.78415). Phase 3b families are evaluated against it.
- search_raw alone meets the acceptance criterion exactly at the limits (t 3.17, 11/15) but fails the seed-42 screen. It is not accepted under the rule as written.
- Bookkeeping fix: the first version of `evaluate(force_3s=True)` ignored a failed screen and wrote `accept` for `A_d_p3_r_search_raw_3s`. The field was corrected to `reject_screen_paired_pass` (noted in the row), and the code was fixed.

### LB submissions (dev fold-model averages, 80% of the data; CV–LB consistency check only)
| exp_id | dev OOF s42 | 3-seed mean | file | LB |
|---|---|---|---|---|
| A_base4b | 0.77339 (all 262k, pre-protocol) | 0.77345 | `submissions/A_base4b_oof0.77339.csv` | pending |
| A_d_p3_prod_3s | 0.78427 | 0.78415 | `submissions/A_d_p3_prod_3s_oof0.78427.csv` | pending |
| A_d_p3_bundle2_3s (not accepted) | 0.78479 | 0.78464 | `submissions/A_d_p3_bundle2_3s_oof0.78479.csv` | pending |

### Spike days (promo family), label-free
Weekday-adjusted log-volume residuals of distinct buyers / visitors / add-to-cart users vs a centred 15-day rolling median (days < cutoff only); robust z ≥ 1.5 → **12 spike days, 7 periods**: 07-03, 08-01…08-03, 08-11…08-12, 08-23, 10-09, 10-23, **11-04…11-06**. Overlap with the 33 buy-duplication spike days (duplicates.json): 5 days (Jaccard 0.12). The duplication episodes are **not** traffic peaks, which is further evidence that they are a logging artifact (H1). The feature code does not use the duplication list. (A fixed ratio threshold of 1.25 flagged a single day; without the weekday adjustment the robust sd was 0.14, after it 0.058.)

### Clusters (`notebooks/05_clusters.py` → `reports/clusters.json`)
Validation = pairs of distinct ids co-occurring for the same user vs marginal-matched random pairs; P_co / P_rand = share in the same cluster; lift = P_co / P_rand; kappa = (P_co − P_rand) / (1 − P_rand).

| Clustering | k | P_co | P_rand | lift | kappa | cluster size min / median / max |
|---|---|---|---|---|---|---|
| category (name codes, catalog) | 50 | 0.095 | 0.0327 | 2.91 | 0.064 | 66 / 133 / 265 categories |
|  | **100** | 0.064 | 0.0188 | 3.38 | 0.046 | 23 / 65 / 170 categories |
|  | 200 | 0.049 | 0.0145 | 3.39 | 0.035 | 9 / 30 / 96 categories |
| url (co-visitation, urls with ≥ 5 users) | **100** | 0.152 | 0.0997 | 1.52 | 0.058 | 239 / 986 / 9,247 urls |
|  | 300 | 0.105 | 0.0792 | 1.33 | 0.028 | 63 / 356 / 2,851 urls |
| query (codes, non-default) | 100 | 0.075 | 0.0133 | 5.60 | 0.062 | 1,254 / 5,586 / 19,514 queries |
|  | **300** | 0.046 | 0.0053 | 8.73 | 0.041 | 457 / 1,824 / 7,740 queries |

- **k selection rule: lift saturation, not kappa.** Choose the smallest k whose lift is within 2% of the best lift on the grid (bold = chosen: categories 100, urls 100, queries 300). Kappa is driven by the excess mass of co-occurring pairs in the same cluster. Merging clusters mechanically raises it, so it falls monotonically with k in every row and would always pick the coarsest grid value; it cannot choose a granularity. Lift measures purity relative to chance and saturates once further splits stop making clusters purer. Kappa is reported only. The rule is coded in `notebooks/05_clusters.py` (`choose_k`), which asserts that `K_CAT` in `src/features/cluster.py` follows it. URL/query k in the family are tied by the variant (k100 / k300); both variants were evaluated by CV.
- The notebook is now deterministic: users are sorted before pair sampling, and two runs give identical numbers. The table above is from that version; the earlier table differed by sampling noise only (e.g., category lift 3.33 vs 3.38).
- 144,204 of 2,790,184 urls have ≥ 5 users and are used for the fit; the rest are folded into the SVD space and assigned to the nearest centroid.
- **Stability for rare ids** (split-half correlation of the smoothed same-day buy rate, users split at random):

| url popularity (users) | n urls | url-level rate | cluster-level rate |
|---|---|---|---|
| 2–4 | 367,434 | 0.09 | **0.93** |
| 5–19 | 116,523 | 0.27 | **0.93** |
| 20–99 | 24,361 | 0.62 | **0.93** |

  Url-level statistics of rare urls are mostly noise; their cluster-level counterparts are stable.
- Examples (category k = 100, url k = 100) are in `reports/clusters.json` (`examples_category`, `examples_url_k100`): the largest clusters with their top categories, and url clusters with the highest / lowest same-day buy rate.

## Bilgi türlerinin toplam katkısı (total contribution of information types), `reports/total_contribution.json`
Reference `A_d_p3_prod_3s` (base + visit + prod, 139 features, 3-seed mean **0.78415**). Each row removes one information type **completely** (every column derived from it) and re-runs 3 seeds on the same folds. Paired stats are over the 15 fold deltas. Segment Δ are for seed 42.

| Removed information | cols removed | 3-seed mean | Δ | t | pos | with hist | no hist | inactive > 28 d | act Q1 (1 d) | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| visit (all) | 65 | 0.76966 | **−0.01449** | −53.3 | 0/15 | −0.0029 | −0.0317 | −0.0285 | **−0.0259** | −0.0201 | −0.0176 | −0.0112 |
| cart (add/remove) | 44 | 0.77008 | **−0.01407** | −67.5 | 0/15 | −0.0027 | −0.0301 | −0.0263 | −0.0153 | −0.0213 | −0.0236 | −0.0122 |
| purchase | 50 | 0.77170 | **−0.01245** | −59.5 | 0/15 | **−0.0115** | −0.0132 | −0.0188 | −0.0101 | −0.0152 | −0.0179 | −0.0189 |
| URL statistics only (visit_url_*) | 15 | 0.77437 | −0.00978 | −48.3 | 0/15 | −0.0016 | −0.0217 | −0.0185 | −0.0131 | −0.0119 | −0.0120 | −0.0081 |
| search | 9 | 0.78045 | −0.00370 | −19.6 | 0/15 | −0.0007 | −0.0088 | −0.0066 | −0.0070 | −0.0066 | −0.0072 | −0.0032 |

Removed columns (exact lists in the JSON):
- **visit:** base visit_n, visit_days, visit_rec, visit_first, visit_n_w7, visit_n_w28, visit_rows, visit_urls, plus the whole visit family (57, including the 15 visit_url_*). act is not in the reference, so there are no act columns.
- **cart:** base add_* (9) and remove_* (9); visit_url_addday_max / _mean / _max_w7 and visit_url_hi_addday_rec; the 22 prod features computed from buy+add(+remove): p_cats, p_cat_entropy, p_top_cat_share, p_svd00–11, p_sku_lpop_mean, p_sku_personal_share, p_sku_trend_mean/max_w14, p_cat_trend_mean_w14, p_name_ham_mean/max_last5. search family not in the reference.
- **purchase:** base buy_* (11) and has_purchase_history; **all 31 prod features** (9 purchase-only: category cycle/overdue/repeat-rate; 22 mixed); visit_url_buyday_* (6) and visit_url_hi_buyday_rec.
- **search:** base search_* (9). The search family is not in the reference.
- **URL statistics:** the 15 visit_url_* columns.

The 22 mixed prod features are removed in both the cart and the purchase rows, because they are derived from both. So these two rows overlap and their Δ are upper bounds for "cart alone" / "purchase alone". The overall-activity features (any_rec, any_first, act_days, any_n_w7) stay in every row.

**Importance ≠ additional contribution.** This table measures how much the model loses when an information type is absent altogether, so no other column can stand in for it. The family-level results (Phase 3 tables, LOFO) measure what a family adds *on top of* everything already in the model. A type can therefore be very important here (cart: −0.014) while a new cart family adds nothing at the margin (cart_raw: t = 0.2).

## Phase 3b — new families (B1 promo, B2 cluster), against `A_d_p3_prod_3s`
Both families passed the leakage test (promo; cluster k100 and k300). All candidates were screened on seed 42; **none passed the screen** (Δ > 0 and ≥ 4/5 positive folds), so no 3-seed run was needed.

| Candidate | n cols | Δ s42 | folds > 0 | Δ act Q1 (1 day) | Δ inactive > 28 d | Δ with hist | Δ no hist |
|---|---|---|---|---|---|---|---|
| promo (full) | 21 | −0.00032 | 1/5 | −0.00009 | +0.00007 | −0.00052 | +0.00017 |
| promo: spike shares | 4 | −0.00023 | 2/5 | −0.00006 | −0.00051 | +0.00005 | −0.00047 |
| promo: last two spike periods | 6 | −0.00026 | 1/5 | −0.00058 | −0.00002 | −0.00003 | −0.00041 |
| promo: first-seen-on-spike, intensity ratio | 2 | −0.00027 | 2/5 | −0.00004 | −0.00025 | +0.00004 | −0.00038 |
| promo: single-active-day context | 9 | −0.00014 | 1/5 | −0.00068 | +0.00035 | +0.00016 | −0.00029 |
| cluster k100 (full) | 35 | −0.00023 | 1/5 | +0.00007 | −0.00051 | +0.00018 | −0.00059 |
| cluster k300 (full) | 35 | −0.00017 | 2/5 | −0.00024 | +0.00017 | +0.00026 | −0.00051 |
| cluster k300: category clusters | 9 | −0.00023 | 2/5 | −0.00039 | +0.00025 | +0.00004 | −0.00038 |
| cluster k300: url clusters | 17 | −0.00049 | 1/5 | −0.00056 | −0.00033 | −0.00012 | −0.00080 |
| cluster k300: query clusters | 9 | −0.00004 | 3/5 | −0.00014 | −0.00026 | −0.00001 | +0.00020 |

- **Segments:** neither family helps the weak segments. For single-active-day users (Q1), the dedicated "one-day context" features give −0.0007, and nothing improves inactive > 28 d by more than +0.0004 (noise level).
- **Interpretation:** the stable cluster-level statistics (split-half 0.93 vs 0.09 for rare urls) do not add to the id-level URL statistics already in the model; trees seem to obtain the same "high-intent page" signal from the url-level maxima. Promo exposure is largely a function of recency (the last spike period is 11-04…11-06), which the model already has.
- **Common pattern:** every addition on top of base + visit + prod is slightly negative on seed 42 with the current LightGBM (lr 0.05, best iterations ≈ 110–200). Whether this is saturation or under-capacity is the first question for C1 (tuning), after which the rejected families (incl. search_raw, borderline) should be re-screened.

## B3 — final set after Phase 3b (`reports/b3_lofo_rq.json`)
**The accepted set is unchanged:** base + visit + prod = `A_d_p3_prod_3s` (139 features; dev OOF s42 0.78427, 3-seed mean 0.78415; submission `submissions/A_d_p3_prod_3s_oof0.78427.csv`). Track B = Track A. Re-running the identical configuration is deterministic, so no new run or file was needed.

### Leave-one-family-out, 3 seeds (paired vs the reference)
| Removed family | n left | 3-seed mean | Δ | t | pos | Δ with hist | Δ no hist | Δ inactive > 28 d | Δ act Q1 |
|---|---|---|---|---|---|---|---|---|---|
| visit | 82 | 0.77373 | **−0.01042** | −40.9 | 0/15 | −0.0021 | −0.0221 | −0.0195 | −0.0140 |
| base | 88 | 0.77583 | −0.00833 | −36.2 | 0/15 | −0.0053 | −0.0134 | −0.0127 | −0.0101 |
| prod | 108 | 0.78312 | −0.00103 | −6.6 | 0/15 | −0.0022 | −0.0002 | −0.0022 | −0.0023 |

### RQ1 / RQ2 on the current set (3 seeds; same LightGBM and folds)
| Question | Feature set (subset of base + visit + prod) | n | 3-seed mean | Δ vs full set |
|---|---|---|---|---|
| RQ1 | purchase-derived columns only (base buy_*, has_purchase_history, 9 purchase-only prod features) | 21 | 0.65461 | −0.12955 |
| RQ1 | + browsing, cart, search (= full set) | 139 | **0.78415** | – |
| RQ2 | all-period totals only (14 base totals + p_cats) | 15 | 0.72581 | −0.05834 |
| RQ2 | + temporal summaries (base + visit without URL statistics: windows, recency, active days, gaps, momentum) | 93 | 0.77285 | −0.01131 |
| RQ2 | + id-level global statistics (URL LOO rates, prod) (= full set) | 139 | **0.78415** | – |

Purchase-only features carry no information for users without purchase history (segment AUC 0.498). Temporal summaries add +0.047 on top of totals, and the label-free global id statistics add a further +0.011.

## Phase 4 / Section 0 — corrections (2026-11-08)
- **0.1 Rule clarified:** the seed-42 screen is only a cost filter. When 3-seed results exist, the paired test alone decides. **search_raw is accepted** (paired mean Δ +0.00050, t = 3.17, 11/15 vs base + visit + prod). Its log row was re-decided with a note.
  **New reference: `A_d_p3_r_search_raw_3s` = base + visit + prod + search_raw, 173 features, dev OOF s42 0.78457, 3-seed mean 0.78464** (s7 0.78488, s2024 0.78446). The existing 3-seed run (save=True) is the reference; a rerun is deterministic and identical. Submission: `submissions/A_d_p3_r_search_raw_3s_oof0.78457.csv` (LB pending).
- **0.3** Cluster k selection rule made explicit (lift saturation, coded in `notebooks/05_clusters.py`); see "Clusters" above.
- **0.4** `.gitignore`: `*.zip`, `.venv-cb/`. The histm leakage stamp was refreshed (`pytest -k histm` passed).
- **0.5** `reports/feature_dictionary.md` (`python -m src.feature_dictionary`): all 173 columns with family, sub-group, Turkish description, source tables, NaN meaning and the 3-seed mean gain rank, plus one paragraph per rejected family. Top-5 gain: any_rec 23.2%, buy_days 8.5%, visit_rec2 6.0%, visit_days_w28 2.9%, visit_url_addday_max 2.9%.

### 0.2 Total contribution v2 — inclusive vs pure (reference `A_d_p3_r_search_raw_3s`, 3 seeds; `reports/total_contribution_v2.json`)
- *Inclusive* removes every column derived (even partly) from the type: the cross-type URL / query same-day rates and the 22 mixed prod features go with every type they use.
- *Pure* removes only columns derived from that type alone: no mixed prod, no visit_url_*, no s_q_buyday/addday.
- In **neither** version are the overall-activity columns removed (any_rec, any_first, act_days, any_n_w7). They are computed from all event types and remain as a partial substitute in every row.

| Removed | cols | 3-seed mean | Δ | t | pos | with hist | no hist | inactive > 28 d | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| visit — inclusive | 65 | 0.77295 | **-0.01169** | -55.4 | 0/15 | -0.0031 | -0.0246 | -0.0244 | -0.0194 | -0.0157 | -0.0133 | -0.0092 |
| visit — pure (no url stats) | 50 | 0.78397 | **-0.00066** | -4.2 | 2/15 | -0.0004 | -0.0012 | -0.0014 | -0.0004 | -0.0021 | -0.0002 | -0.0013 |
| cart — inclusive | 47 | 0.77044 | **-0.01420** | -79.4 | 0/15 | -0.0024 | -0.0297 | -0.0258 | -0.0146 | -0.0221 | -0.0231 | -0.0120 |
| cart — pure (base add_/remove_) | 18 | 0.78269 | **-0.00194** | -16.0 | 0/15 | -0.0001 | -0.0047 | -0.0023 | -0.0009 | -0.0027 | -0.0037 | -0.0023 |
| purchase — inclusive | 53 | 0.77223 | **-0.01241** | -51.1 | 0/15 | -0.0117 | -0.0133 | -0.0188 | -0.0098 | -0.0151 | -0.0179 | -0.0192 |
| purchase — pure | 21 | 0.78054 | **-0.00410** | -18.4 | 0/15 | -0.0050 | -0.0034 | -0.0051 | -0.0025 | -0.0030 | -0.0057 | -0.0091 |
| search — inclusive | 43 | 0.78045 | **-0.00419** | -21.4 | 0/15 | -0.0006 | -0.0098 | -0.0066 | -0.0074 | -0.0076 | -0.0076 | -0.0034 |
| search — pure (no s_q_ rates) | 37 | 0.78396 | **-0.00068** | -5.8 | 1/15 | -0.0001 | -0.0011 | +0.0004 | +0.0000 | +0.0005 | -0.0008 | -0.0014 |
| URL statistics (visit_url_*) | 15 | 0.77565 | **-0.00899** | -53.3 | 0/15 | -0.0017 | -0.0195 | -0.0180 | -0.0120 | -0.0111 | -0.0111 | -0.0066 |

**Range for the report (Δ AUC when the type is absent):** visit −0.0007 … −0.0117; cart −0.0019 … −0.0142; purchase −0.0041 … −0.0124; search −0.0007 … −0.0042; URL statistics alone −0.0090.

The pure losses are small: each single event type is largely substitutable by the others plus the overall-activity columns. The large inclusive losses come from the **cross-type** columns (URL / query same-day buy and add rates, mixed prod category features), which link one behaviour (a page, a query, a category) to another (buying, carting) across all users. The inclusive rows overlap (a cross-type column appears in two rows), so they are upper bounds and do not add up.

## Phase 4 / Section 1 — LB check
| exp_id | protocol | dev OOF s42 | 3-seed mean | public LB | LB − CV (s42) |
|---|---|---|---|---|---|
| A_base4b | all 262k labelled users, base features | 0.77339 | 0.77345 | **0.76999** | −0.0034 |
| A_d_p3_prod_3s | dev users, base + visit + prod | 0.78427 | 0.78415 | **0.78160** | −0.0027 |
| **difference** | | +0.01088 | +0.01070 | **+0.01161** | |

- **LB gain (+0.0116) ≥ 0.006 and ≈ the CV gain (+0.0107 to +0.0115; vs the dev-only `A_d_base4`, +0.0115).** The URL statistics and the other Phase 3 features carry over to the test users. → Proceed to Section 2.
- Both LB scores are ~0.003 below CV. That is within public-LB noise (±0.002) plus the expected effect of fold-model averages trained on 80% of the data. The gap does not grow with the stronger model.

## Phase 4 / WP-01 — LightGBM tuning (2026-12-13 … 2026-12-18)
- Optuna TPE, 80 trials (0 pruned), dev users, fold_s42, lr 0.05, inner 10% ES, 173 features (base + visit + prod + search_raw); `reports/tuning/lgbm.json`, log row `A_d_tune_lgbm_n80`. Best trial #60: **0.78480** (was 0.78477 after 55 trials; the search has plateaued). This search-fold AUC is optimistically biased; only the 3-seed numbers below go into report tables.
- Top-3 configurations confirmed at lr 0.02, 3 seeds × 5 folds, paired vs `A_d_p3_r_search_raw_3s` (untuned, lr 0.05, nl63; 3-seed mean 0.78464):

| exp_id | trial | num_leaves | OOF s42 | 3-seed mean | paired Δ | t | pos | best_iters (s42) | runtime |
|---|---|---|---|---|---|---|---|---|---|
| **A_d_p4_lgbm_top1_3s** | 60 | 207 | 0.78505 | **0.78528** | +0.00062 | 5.41 | 13/15 | 939, 1373, 488, 704, 738 | 211 s |
| A_d_p4_lgbm_top2_3s | 16 | 237 | 0.78490 | 0.78520 | +0.00054 | 5.20 | 14/15 | 1193, 949, 601, 834, 836 | 222 s |
| A_d_p4_lgbm_top3_3s | 68 | 181 | 0.78478 | 0.78511 | +0.00046 | 3.55 | 13/15 | 754, 1137, 371, 685, 714 | 188 s |

- All three pass the paired rule; the differences between them (≤ 0.00017) are within noise. Winner by 3-seed mean: **top1** → `phase4_state.json["lgbm"]`, the reference for WP-02, WP-04/05/06 and WP-09. Segment AUC (top1, s42): with purchase history 0.7594, without 0.8026.
- Part of the gain likely comes from the lower final learning rate (0.02 vs 0.05) rather than from the tuned tree shape; not separated (not needed for the decision).
- `src.phase4 confirm_lgbm` is now resumable: a config whose report already exists is reused instead of retrained (the log is append-only).

## WP-02 / WP-04 / WP-06 / WP-07 — Final Model Ladder, Holdout & Diagnostics (2026-12-20 … 2026-12-22)

- **WP-02 (`src/select.py`, `reports/feature_selection.json`):** 4-stage dev-only pruning reduced **`173 → 165 → 127 → 85 → 40` features** (**−76.9%**, 0/12 opaque `p_svd*`; `base=14`, `visit=15`, `prod=6`, `search_raw=5`). Frozen **`A_d_p4_lgbm_pruned_3s`** = **0.78602** (3-seed dev mean; **+0.00072, t = 9.57, 15/15** vs. 173-feat `A_d_p4_lgbm_top1_3s` at `0.78528`). Track B (`hist`/`histm`) remains retired (= Track A).
- **WP-04 (`xgb_pruned` 25 trials, `cat_pruned` 20 trials):** XGBoost `0.78479` (default) → **`0.78568`** (`+0.00088`, 15/15; −0.00033 vs. LGBM-40, 3/15; 1-seed 173 check `0.78487`, pruned +0.00068 5/5). CatBoost `0.78478` (default) → **`0.78527`** (`+0.00049`, 15/15; −0.00074 vs. LGBM-40, 2/15; 1-seed archived depth-9 173 check `0.78515`). Archived 57-trial `cat.db` (~13.8 h) untouched; `--catid` retired.
- **WP-06 (LR & RF):** L2/L1 Logistic Regression (fold-internal median impute + signed `log1p` + scaling): **`0.75331` / `0.75328`** (−0.0327 vs. LGBM-40, 0/15). Random Forest (`rf_pruned`, 20 trials, 500 trees): **`0.78333`** (−0.00268 vs. LGBM-40, 0/15; +0.03003 vs. L2 LR); RF on 51 `base` features only: **`0.77089`** (other channels add +0.01243, 15/15).
- **WP-07 Blend & Parsimony Decision (`configs/final_spec.json`, `reports/A_d_p4_blend.json`):** Rank-average blend (`lgbm 0.5 + xgb 0.2 + cat 0.2 + rf 0.1`) achieved **0.78635** (3-seed mean; `Δ = +0.00034`, `t = 9.35`, 15/15 vs. LGBM-40); LR logit stacking = `0.78633`. Under the pre-specified parsimony rule (`Δ ≥ 0.0005` required to justify ensemble complexity and loss of calibration: ECE `0.00147 → 0.30000`, Brier `0.12884 → 0.24137`), **`A_d_p4_lgbm_pruned_3s` (40 features)** was selected as the final model (fallback CSV: `A_d_p4_blend`).
- **One-Time Sealed Holdout (`experiments/holdout_used.json`, `reports/final_holdout.json`, 1 run, `forced=false`):** **`0.78614`** (`0.786138`, **`+0.00012`** vs. 3-seed dev mean `0.78602`). Holdout segments: `with_hist` `0.7586`, `no_hist` `0.8051`, `no_hist_cart_user` `0.8334`, `cart_active_w28` `0.7616`, `visit_only` `0.7509`, `inactive_28d` `0.7147`, `act_days_Q1(<=1)` `0.7044`, `Q2` `0.7361`, `Q3` `0.7603`, `Q4(>6)` `0.7557`.
- **Full Refit & Submissions (`reports/final_fullfit.json`, git-ignored CSVs):** 262,075 labelled users, 869 fixed rounds × 3 seeds → `submissions/final_A_d_p4_lgbm_pruned_3s.csv` (200,000 rows, mean `0.17238`, std `0.15244`, range `[0.00411, 0.95582]`, Spearman vs. dev-CV test **`0.99747`**); fallback `submissions/fallback_A_d_p4_blend_dev.csv` (200,000 rows, rank-average, mean `0.50000`).
- **Single-Pass Diagnostics (`src/diagnose.py`, `reports/diagnostics.json`, `notebooks/06_error_analysis.ipynb`):** Top TreeSHAP drivers (`any_rec` `0.244`, `visit_url_addday_max` `0.171`, `p_cat_entropy` `0.151`, `buy_days` `0.132`, `visit_rec2` `0.089`); LGBM-40 calibration (`Brier=0.12884`, `LogLoss=0.40897`, `ECE=0.00147`); EM test prior `π̂ = 0.0574` (`AP` `0.5092 → 0.2301`, `P@5%` `0.6940 → 0.2982`, `Lift@5%` `3.47 → 5.19`, `P@10%` `0.6086 → 0.2303`, `Lift@10%` `3.04 → 4.01`).

## Decisions
- Interim cache: polars + parquet, Int32 ids, UInt8 vectors, `dbt` as integer days (data is day-granular).
- Phase 2: no reweighting of classes (AUC is prevalence-invariant). π̂ = 0.058 is used only for reporting.
- CatBoost (if used) computes ordered target statistics for categorical features inside each training fold. That is a modelling step, not a feature built from labels; the report will state it.
- Never download or use the public Synerise / RecSys Challenge 2025 data (may contain the target period).
- Folds fixed in `data/folds.parquet`; `src/cv.log_experiment` is append-only and refuses duplicate exp_ids.
- Environment: `.venv` (Python 3.15); added `polars`, `pyyaml`. The machine is macOS (10 cores, 32 GB RAM) without a CUDA GPU, so the GPU plans need another machine or CPU fallbacks.

## Next ideas (ranked) — stage C, after approval
1. ~~C1 LightGBM tuning~~ done (WP-01, see above). WP-02: re-screen everything rejected so far with the tuned parameters: search_raw (passes the paired criterion, fails the screen), act_dd, buy_dd, cart_raw, btyd, promo and cluster sub-groups, Track B hist/histm (histm's leakage stamp must be refreshed first: `pytest -k histm`).
2. C2 CatBoost / XGBoost with the same folds, inner early stopping and an equal Optuna budget; CatBoost with low-cardinality categoricals (main category cluster / main url cluster).
3. C3 rank-average blend (weights on dev OOF, grid step 0.1) tested with the paired rule; LR stacking only if it beats rank averaging.
4. Final (with approval): `src/final.holdout_eval` once, `src/final.fit_full_predict` on all labelled users.
