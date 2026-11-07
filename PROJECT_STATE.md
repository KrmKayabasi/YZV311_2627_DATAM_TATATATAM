# PROJECT_STATE

_Last update: 2026-11-07. Phases 1 and 2 done. Phase 3 waits for the human's go-ahead._

## Status
| Phase | State |
|---|---|
| 1. Setup, labels, EDA | **done** (`src/io.py`, `src/labels.py`, `src/clean.py`, `notebooks/01_eda.py`) |
| 2. Validation design + baselines | **done** (`src/cv.py`, `src/features/base.py`, `src/baselines.py`, `src/adversarial.py`, `src/report_metrics.py`) |
| 3–5 | not started (waiting for approval) |

Best OOF AUC: **0.77381** (`A_base4`, LightGBM on 51 base features, 5-fold s42; seeds 7/2024: 0.77386 / 0.77382). This baseline is shared by Track A and Track B (no `hist_*` yet).

Reproduce Phase 2: `python -c "from src.io import build_dedup; build_dedup()"`, then `python -m src.baselines`, then `python -m src.adversarial --pi 0.058`. Folds are fixed in `data/folds.parquet` (do not regenerate).

Reproduce Phase 1: `python -c "from src.labels import check_user_files; from src.io import build_interim; check_user_files(); build_interim(force=True)"` then `python notebooks/01_eda.py`. Numbers: `reports/eda_stats.json`. Figures: `reports/figures/01–06_*.png`.

---

## Data Card

### Files & counts (verified against AGENTS.md Section 0; all assertions pass)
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

No other files are used. `raw_train_features.csv` and `feature_engineering_analysis.ipynb` in the repo root are earlier exploratory work, not part of this pipeline.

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
- Historical analogue: share of already-seen users who buy within the next 14 days, rolling cutoffs Jul–Oct: 10.0% (Jul 7, small base) falling to **5.2–5.8% for Sep–Oct cutoffs**. Consistent with π̂ ≈ 5–6% (the 11.11 window may be somewhat higher).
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
- The seed-to-seed spread of OOF AUC is < 0.0001, so differences ≥ 0.0005 are real (as AGENTS 4.1 assumes).
- Within-segment AUC is **lower for users with purchase history** (0.755) than without (0.782). Within-segment AUCs are not directly comparable with the overall AUC, because `has_purchase_history` itself separates the segments.
- Small optimism caveat: early stopping uses each fold's validation part (as AGENTS 6.1 specifies). The 80/20 holdout (0.7748) agrees with OOF.

### Prevalence estimate
- EM prior adjustment (Saerens 2002) on base4's fold-averaged test scores (3 seeds × 5 folds): **π̂ = 0.058**. OOF mean score 0.200 (calibrated at 20%), test mean score 0.175.
- Consistent with the Phase 1 moment estimates (0.037–0.065) and with the historical 14-day buy rate (5.2–5.8%).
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

## Decisions
- Interim cache: polars + parquet, Int32 ids, UInt8 vectors, `dbt` as integer days (data is day-granular).
- Phase 2: no reweighting of classes (AUC is prevalence-invariant). π̂ = 0.058 is used only for reporting.
- Folds fixed in `data/folds.parquet`; `src/cv.log_experiment` is append-only and refuses duplicate exp_ids.
- Environment: `.venv` (Python 3.15); added `polars`, `pyyaml`. The machine is macOS (10 cores, 32 GB RAM) without a CUDA GPU, so the GPU plans in AGENTS.md 0.1 need another machine or CPU fallbacks.

## Next ideas (ranked, for Phase 3)
1. `act_*` and `visit_*` families with all windows {1, 2, 3, 4, 7, 14, 28, 56, 140}: visit volume and recency are the strongest signals; add pre-11.11 momentum (last 2/4 days vs previous 28) and decayed counts.
2. `cart_*`: open cart, add→buy conversion, and the "carted but never bought" pattern (cart/search signals reverse in the no-history segment).
3. `buy_*`: gaps, overdue ratio vs the 14-day median gap, repeat-buyer features, price.
4. Raw vs dedup decision per family by CV (keep the better one, or both if both add).
5. Search (default-query flag, vectors) and product/category context; then `hist_*` for Track B.
6. Segment to watch: users **with** purchase history currently have the lower within-segment AUC (0.755); the overdue/gap features target this segment.
