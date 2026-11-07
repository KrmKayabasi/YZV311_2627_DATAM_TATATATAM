# PROJECT_STATE

_Last update: 2026-11-07. Phase 1 (setup, labels, EDA) done. Phase 2 not started; it waits for the human's go-ahead._

## Status
| Phase | State |
|---|---|
| 1. Setup, labels, EDA | **done** (`src/io.py`, `src/labels.py`, `src/clean.py`, `notebooks/01_eda.py`) |
| 2. Validation design + baselines | not started (waiting for approval) |
| 3–5 | not started |

Best OOF AUC: none yet (Track A: –, Track B: –).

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

## Decisions
- Interim cache: polars + parquet, Int32 ids, UInt8 vectors, `dbt` as integer days (data is day-granular).
- Environment: `.venv` (Python 3.15); added `polars`, `pyyaml`. The machine is macOS (10 cores, 32 GB RAM) without a CUDA GPU, so the GPU plans in AGENTS.md 0.1 need another machine or CPU fallbacks.

## Next ideas (ranked, for Phase 2–3)
1. Phase 2: 5-fold stratified CV (seed 42) + repeated seeds, 80/20 holdout, baselines 1–4, adversarial validation (negatives-only vs test), EM prior estimate.
2. Core features with highest expected gain from the EDA: per-type recency (all 5 types), distinct purchase days / repeat-buyer flags, open-cart features, recent (1/3/7-day) activity, pre-11.11 momentum (last 4 days vs before), dedup vs raw counts, default-query flag.
3. Weak segment to watch: no-purchase-history users (15.2% positive) and add+remove-without-buy users (7.0%).
