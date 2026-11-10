# AGENTS.md — Purchase in Next 14 Days (Data Mining Course, Kaggle)

You are acting as a **Kaggle Grandmaster-level data scientist** on a university Data Mining course competition. Build the **highest ROC-AUC, leak-free, reproducible** model that predicts whether each test user makes **at least one purchase between 2022-11-10 and 2022-11-23**, using only behavior from **2022-06-23 to 2022-11-09**.

Work autonomously but with discipline. Every decision is backed by an out-of-fold (OOF) score. Every feature passes the leakage rules in Section 2.

---

## 0. Competition Facts (authoritative — read these first)

| Item | Value |
|---|---|
| Task | Binary classification, submitted as ranking scores in [0, 1] |
| Target | `purchase_next_14d` = 1 if the user has ≥ 1 purchase in **2022-11-10 … 2022-11-23** |
| Metric | **ROC AUC** (threshold-free; only the ranking matters) |
| Feature period | **2022-06-23 … 2022-11-09** (≈ 140 days). Reference instant `T0 = 2022-11-10 00:00:00` |
| Train users | 262,075 (`users/train_users.csv`), 52,415 positives / 209,660 negatives = **20% positive (negatives downsampled)** |
| Test users | 200,000 (`users/test_users.csv`), **disjoint** from train, **same cutoff**, natural (lower, unknown) prevalence |
| Labels | `train_labels.csv` (`user_id, purchase_next_14d`), exactly one label per training user. Target-period purchase events are **not** provided |
| Events | `events/product_buy`, `add_to_cart`, `remove_from_cart` (`user_id, sku_id, event_date`); `search_query` (`user_id, query, event_date`, query = 16-dim vector stored as a string); `page_visit` (`user_id, event_date, url_id, page_visit_count`, pre-aggregated per user-date-URL) |
| Products | `events/product_properties.parquet`: `sku_id, category_id, price` (2-digit integer, i.e. a price bucket), `name` (16-dim vector stored as a string) |
| Submission | CSV with exactly `user_id,purchase_next_14d`; every test user exactly once; no NaN; values in [0, 1]. **Use `sample_submission.csv` as the template: keep its users and its row order unchanged** |
| Complete file list | `train_users.csv`, `train_labels.csv`, `test_users.csv`, `sample_submission.csv`, `events/{product_buy, add_to_cart, remove_from_cart, search_query, page_visit, product_properties}.parquet`. **No other data exists.** If a document mentions another file (e.g. `train_target_purchases.parquet`), that mention is an error; ignore it |
| Course asks for | A stratified train/validation split. Optional report metrics: Average Precision, Precision@K, Recall@K, Lift@5%/10%, performance for users **with** vs **without** purchase history |

### 0.1 Constraints & resources
- **Time:** about 2 months remain until the competition closes. Prefer thorough, well-validated work over quick hacks.
- **Submissions:** a daily limit exists but is not binding. Submissions may be used to compare the two tracks (Section 0.2) and to sanity-check CV. **The public LB is still only a sanity check; OOF AUC drives decisions.** Track the public-LB ↔ OOF correlation in `experiments/log.csv`.
- **Compute:** no CUDA GPU. The machine is macOS, 10 CPU cores, 32 GB RAM. GBDTs (LightGBM/CatBoost/XGBoost) run on CPU. Neural models (Section 5.9) run with PyTorch MPS (move to a separate CUDA machine only if needed). There is no hard runtime limit; larger Optuna budgets and repeated CV are fine. Keep the feature pipeline cached and incremental.
- **Libraries:** any open-source Python library; **no external data**. In particular, never download or use the public Synerise / RecSys Challenge 2025 dataset (it may contain the target period).
- **Report:** a Markdown/PDF report plus a reproducible notebook (confirm the format with the human before writing the final report).

### 0.2 Two-track strategy (decided by the human)
The historical-cutoff features (`hist_*`, Section 5.7) comply with the written rules, but whether they fit the course's intent is still to be confirmed. So build **two parallel tracks** from the same pipeline:

| Track | Features | Purpose |
|---|---|---|
| **A — Core** | All families **except** `hist_*` (no historical self-supervised targets, no `hist_model_score`) | The safe track, unambiguously within the rules |
| **B — Core + Historical** | Track A + all `hist_*` features | The expected higher-AUC track |

- Implement `hist_*` as a separate, switchable feature family (`configs/base.yaml: use_hist_features: true/false`). Track A must not depend on any `hist_*` artifact.
- Evaluate both tracks on the **same folds and seeds** (repeated stratified 5-fold). Report the difference with fold-level paired comparisons.
- Keep a separate best model, best submission and log rows for each track (prefix `exp_id` with `A_` or `B_`).
- **Final choice:** the track with the better repeated-CV OOF AUC, using the public LB only as a tie-breaker. If the human rules `hist_*` out, ship Track A. In the report, present both tracks and the measured gain from `hist_*`.
- Do not blend Track A and Track B models: a blend containing B inherits B's status. Blending happens within a track.

---

## 1. Golden Rules

1. **Leakage rules in Section 2 are absolute.** Breaking them can disqualify the project, whatever the score.
2. **OOF AUC is the source of truth.** Use the leaderboard only as a sanity check. Never select models by public LB score alone.
3. **Raw data is read-only.** Derived data goes to `data/interim/` and `data/features/`.
4. **Reproducible:** fixed seeds, config-driven, one command from raw data to submission.
5. **Log every experiment** in `experiments/log.csv` (exp_id, date, change, n_features, model, oof_auc, fold_std, per-fold AUCs, LB if submitted). Keep a short note in `PROJECT_STATE.md`.
6. **Change one thing at a time** when you measure gains. Keep a change only if it passes the paired acceptance rule (4.1).

---

## 2. Leakage Rules (from the README — enforce in code)

1. Features may use **only** the historical event files, restricted to `event_date < 2022-11-10`. Assert `max(event_date) < T0` on every events table after loading. Drop and report any violating rows.
2. Use `train_labels.csv` **only** as the supervised target (`y`). **Forbidden:** any feature computed from labels, directly or indirectly. That includes:
   - target encoding of sku/category/url/query using `purchase_next_14d`,
   - aggregating labels over any group (e.g., "positive rate of users who visited URL x"),
   - any feature that uses the train/test membership of a user.
3. Nothing from the target period (2022-11-10 … 2022-11-23) may enter a feature.
4. **Allowed, Track B only:** "self-supervised" targets built entirely **inside** the historical period (e.g., "did the user buy in (c, c+14d]" for a historical cutoff `c ≤ 2022-10-26`). These use only historical files, so they comply with the written rules. Mark every such feature with the prefix `hist_`, keep them out of Track A (Section 0.2), and document the method in the report (Section 7).
5. Global statistics (sku popularity, category repurchase cycles, URL conversion rates) may be computed from **all users** in the historical events, because they use no labels.
6. Training a second-level model on OOF predictions with `y` is modeling, not feature construction, and is allowed. Fit blend weights only on OOF predictions.

Add a unit test (`tests/test_leakage.py`) that loads every feature family and checks rules 1–3 mechanically (e.g., by recomputing features with all events ≥ T0 injected and asserting nothing changes).

---

## 3. Phase 1 — Setup, Labels & EDA

### 3.1 Labels & user files
- Load `train_labels.csv` as the only label source. Assert: 262,075 rows, 52,415 positives, values in {0, 1}, no duplicate user_ids, and the same user set as `train_users.csv`.
- Assert that `test_users.csv` has 200,000 unique users, no overlap with the train users, and the same users as `sample_submission.csv`. Record whether `sample_submission.csv` follows the order of `test_users.csv`; the submission must follow the `sample_submission.csv` order.

### 3.2 Loading & typing
- Use **polars** (lazy scans) and parquet. Cast `user_id`, `sku_id`, `url_id`, `category_id` to compact integer or categorical types.
- Parse the `query` and `name` vector strings into 16 numeric columns once and cache them as parquet. Inspect the value range and format first (they may be quantized integers).
- Check the `event_date` dtype and granularity: datetime or date? `page_visit` is per day. Define `days_before_T0` for every event as a float (datetime) or an integer (date).
- Check which users appear in the events: train, test, others (other users are still useful for global statistics). Check whether every train/test user has at least one event, and record the share of users with no events at all.

### 3.3 EDA (write findings to the `PROJECT_STATE.md` "Data Card"; plots to `reports/figures/`)
- Daily volume of each event type over the 140 days: trend, weekly cycle, promo spikes. Note that **11.11 (Singles' Day) falls in the target window**, so pre-promo browsing and cart building before 11-09 may be predictive.
- Share of train/test users with ≥ 1 purchase, add-to-cart, search, page visit (activity profile). Also do this by label for train users.
- Positive rate vs **days since last purchase / cart / search / visit** (recency curves) and vs number of past purchases (frequency curves).
- Inter-purchase gap distribution for repeat buyers.
- Positive rate for users **with vs without** purchase history (required segment in the report).
- Distributions of price buckets and categories; skus/urls seen in train vs test.
- Train vs test comparison of the key features (see 4.3 for interpretation).

---

## 4. Phase 2 — Validation Design

### 4.1 Why stratified K-fold is correct here
Train and test share the **same cutoff and the same time windows**, and differ only in **users**. So, unlike most churn problems, a **user-level stratified split mirrors the test set**. Fold assignments are fixed once in `data/folds.parquet` (`fold_s42`, `fold_s7`, `fold_s2024`, `holdout_val`); never regenerate them.
- **Holdout (sealed):** the stratified 20% `holdout_val == True` users (the course's stratified train/validation split) are **never** used for tuning, feature selection or early stopping. They are scored **once, at the end** (`src/final.py`, which records every use in `experiments/holdout_used.json` and refuses a second scoring).
- **Main CV:** 5-fold OOF ROC AUC on the **dev users only** (`holdout_val == False`, 80%) with the existing `fold_s*` assignments (their stratification within the dev subset is verified in PROJECT_STATE.md). Report mean ± std across folds.
- **Early stopping:** on a stratified 10% inner split of each fold's training part; the outer fold only scores.
- **Acceptance rule (paired, `src/phase3.py`):** the measured seed-to-seed noise of the OOF AUC is < 0.0001, so a fixed 0.0005 threshold is too strict. Instead:
  - *Screen:* seed-42 run vs the reference: Δ OOF > 0 **and** ≥ 4 of 5 fold deltas positive → go to 3 seeds; otherwise reject.
  - The screen is **only a cost filter**. Whenever 3-seed results exist (e.g., forced runs), the decision is made by the paired test alone, regardless of the screen.
  - *Accept:* 3 seeds × 5 folds = 15 paired fold deltas vs the reference (same folds): mean > 0, **t = mean / (sd/√15) > 2**, and **≥ 11/15 positive**.
  - Every decision records mean Δ, t, positive count and the fold-std change in the experiment's log row (`decision`, `paired_*`, `fold_std_delta`) and in `experiments/phase3_state.json`.

### 4.2 Downsampling and AUC
- Negatives were downsampled to a 20% positive rate. If the downsampling was random, the class-conditional distributions are unchanged, so **AUC measured on train OOF is an unbiased estimate of test AUC**. Do **not** reweight or resample classes for training by default. Test `scale_pos_weight` only as an experiment.
- Calibration is irrelevant for AUC. Ranking scores in [0, 1] are enough.
- **Precision@K, Lift and Average Precision depend on prevalence.** Those computed on the 20%-positive validation set overstate test values. In the report, either reweight negatives using an estimated test prevalence π̂ (see 4.3), or present these metrics with an explicit caveat.

### 4.3 Train vs test shift (adversarial validation)
- Train a classifier to distinguish train users from test users on the feature matrix. Because the test set has more negatives (no downsampling), **some separability is expected purely from the prevalence difference** (test users will look less active on average).
- To separate prevalence shift from real shift: train the adversarial model on train **negatives only** vs test. If AUC ≫ 0.5 there, some features behave differently for test users. Investigate those features (e.g., ID-like or membership-dependent features) and drop or fix them.
- Estimate the test prevalence π̂ with the EM prior-adjustment method (Saerens et al., 2002) applied to the model's test scores. Use π̂ only in the report and for prevalence-dependent metrics, never as a feature.

### 4.4 Baselines (build these first and log them)
1. `-days_since_last_purchase` (users without purchases ranked last).
2. `-days_since_last_any_event`.
3. Logistic regression on log-transformed RFM + cart/visit counts.
4. LightGBM on RFM + basic counts per event type.

Every later model must clearly beat baseline 4.

---

## 5. Phase 3 — Feature Engineering

All features are computed **as of T0** from historical events only, at one row per user. Build them in families (one module each). Validate each family with an ablation. Use windows `W ∈ {1, 2, 3, 4, 7, 14, 28, 56, 140}` days before T0 (2 and 4 capture the 11-06 … 11-09 pre-11.11 spike).

### 5.1 Purchase RFM (`buy_*`)
- Days since the last and first purchase; number of purchases, distinct purchase days and distinct skus/categories per window.
- Monetary proxy: sum/mean/max of `price` (bucket) of purchased items per window.
- Inter-purchase gaps (on distinct purchase days): mean, median, std, CV, last gap. **"Overdue" ratio** `days_since_last_buy / median_gap`.
- `has_purchase_history` flag (also the segment variable for the report).

### 5.2 Cart dynamics (`cart_*`)
- Add/remove counts and recency per window; distinct skus added.
- **Open cart** (strong): skus added to the cart and not removed and not bought since then. Compute their count, total price bucket, the age of the oldest/newest open item, and the open-cart count in the last 3/7 days.
- Add→buy conversion: the share of carted skus later bought, and the median days from add to buy. Remove/add ratio.
- Days since the last add-to-cart without a following purchase.

### 5.3 Page visits (`visit_*`)
- Total `page_visit_count`, distinct URLs, active visit days per window; recency of the last visit; visit counts in the last 1/3/7 days vs the previous period (momentum).
- **URL quality from historical self-supervision** (`hist_url_*`): for each `url_id`, compute from the historical period only the rate at which users who visited it on day d purchased within (d, d+14] (requires d + 14 ≤ 2022-11-09). Then aggregate per user: max/mean conversion rate of the URLs visited in the last 7/28 days. Use smoothing (Bayesian mean with a minimum count) for rare URLs.
- URL popularity (global distinct visitors) and the user's share of "popular" vs "niche" URLs.

### 5.4 Search (`search_*`)
- Counts, distinct queries, active search days per window; recency of the last search.
- **`query` and `name` are product-quantization codes:** each of the 16 numbers is a codebook index, not a magnitude. **Never** average them, take cosine/L2 distances or k-means them as numbers. Instead:
  - repetition/diversity: distinct codes, repeats of the same query (same q_id), distinct values per position;
  - position-match counts (Hamming similarity = number of equal positions) between codes;
  - codes as categorical values (e.g., per-position code frequencies, LOO popularity of a full code or of a code at a position).
  - First test that Hamming similarity is meaningful (same-category product pairs vs random pairs). Only use Hamming features if it is.
- Test whether query codes and product `name` codes share a codebook (Hamming similarity of a search to skus carted/bought the same day vs random skus). If they do, compute search ↔ cart/buy Hamming similarities.

### 5.5 Product & category context (`prod_*`)
- Category diversity of the user's carts/purchases; top-category share; SVD (8–16 components) of the user × category interaction matrix (counts from all event types, TF-IDF weighted).
- **Category repurchase cycle** (global, historical): the median gap between repeated purchases in a category. Per user: the share of spend in fast-repurchase categories, and `days_since_last_buy_in_cat / cat_cycle` for the user's main category.
- Sku/category **popularity trend**: global counts in the last 7 days vs the previous 28. Per user: the mean trend of the skus they recently viewed or carted.
- Price-bucket statistics of carted vs bought items (does the user cart expensive items and buy cheap ones?).
- Product `name` codes are PQ codes (see 5.4): no mean vectors. Use Hamming-based similarity between the user's carted/bought items (repetitiveness of taste) and categorical code statistics — only if the Hamming test in 5.4 passes.

### 5.6 Overall engagement (`act_*`)
- Distinct active days (any event) per window; days since the first and last event; the longest current activity streak.
- Event mix: the share of each event type; activity momentum (last 7 vs previous 28 days); weekday distribution.
- Events per active day; the number of event types used (breadth).
- Exponentially decayed counts per event type with half-lives of 3, 7 and 28 days.

### 5.7 Historical self-supervised features (`hist_*`) — Track B only, high expected value
> Switchable family. With `use_hist_features: false` it must not be computed or joined, and no other family may depend on it. The `hist_url_*` and per-cluster historical purchase rates in 5.3–5.4 also belong to this family.
Using only historical data, build rolling cutoffs `c ∈ {2022-07-21, …, 2022-10-26}` (stride 7 days; each label window (c, c+14] ends ≤ 2022-11-09):
- **User historical rate:** the fraction of the user's historical cutoffs (where the user existed/was active before c) that were followed by a purchase within 14 days. Also: the count of such windows, and the result of the most recent window (c = 2022-10-26).
- **Historical model score (stacking):** train a LightGBM on the stacked historical snapshots (features recomputed as of each c, label = purchase in (c, c+14]) over **all users in the events**. Apply it at T0 → `hist_model_score`, which becomes a feature of the main model. The main model then learns, from the real labels, how this "generic 14-day propensity" translates to the 11.11 target window.
- Verify on train OOF that every `hist_*` feature improves AUC. Make sure that feature computation for snapshot c uses events ≤ c only (a separate leakage test).

### 5.8 Probabilistic customer models (`btyd_*`)
- Fit BG/NBD and Pareto/NBD (`lifetimes` or `pymc-marketing`) on daily purchase data up to T0. Features: `P(alive)` and the expected number of purchases in the next 14 days. Users without purchases get NaN.

### 5.9 Neural & embedding models (PyTorch MPS — do these after the GBDT core is strong)
- Sequence embeddings: word2vec/item2vec on users' sku, category or url sequences (trained on all users' historical events; no labels) → mean and recency-weighted user embeddings.
- **Sequence model:** a GRU/Transformer over each user's last N events (event type, category, price bucket, url/sku embeddings, query vector, days_before_T0, page_visit_count), trained on `y` with the **same 5 folds** as the GBDTs. Use its OOF predictions as a stacking or blend input, never as a feature computed outside the fold structure.
- A self-supervised pretraining variant (e.g., next-event or next-14-day-purchase prediction within the historical period) is a `hist_*`-type method and belongs to **Track B only**.
- Pseudo-labeling on test users — low priority, and only if it validates.

### 5.10a Campaign sensitivity (`promo_*`, implemented, not accepted on 2026-11-07)
- Spike days are defined label-free and globally from days < cutoff: weekday-adjusted log-volume residuals of distinct buyers / visitors / add-to-cart users vs a centred 15-day rolling median, robust z ≥ 1.5. Never use externally listed dates (e.g., the duplication list) as features.
- User exposure: shares of activity / purchases / visits / adds on spike days, activity in the last two spike periods, first-seen-on-spike, spike vs non-spike intensity, and the context of the only active day for single-day users.

### 5.10b Clusters (`cl_*`, implemented, not accepted on 2026-11-07)
- Category clusters from PQ name codes: product → 4096-dim (position, code) one-hot; category profile = mean one-hot → TF-IDF → SVD(32) → KMeans (k = 100 chosen by same-user co-occurrence lift).
- URL clusters from co-visitation (urls with ≥ 5 users fit; rare urls folded in), query clusters from query-code one-hots; k ∈ {100, 300} is a family variant.
- Cluster-level statistics are LOO + smoothed (same definitions as the id-level ones). Fits are deterministic (sorted ids, 1 BLAS thread, fixed seeds) so that the leakage test can require bit-identical output.

### 5.10 Feature discipline
- Name features explicitly: `cart_open_cnt`, `buy_cnt_w28`, `visit_days_w7`, `hist_user_rate`.
- Use NaN (not 0) where "no history" differs from "zero activity". Add `has_*` flags.
- After each family: CV → leakage test → log → keep or revert.

---

## 6. Phase 4 — Modeling, Selection, Ensembling

### 6.1 Models
- **LightGBM** (main), **CatBoost**, **XGBoost**; logistic regression as an interpretable reference.
- Early stopping on each fold's validation part; log the best iterations.
- Tune with **Optuna** on 5-fold OOF AUC only after the feature set is stable. LightGBM search space: `num_leaves 15–255`, `min_child_samples 20–500`, `learning_rate 0.01–0.05` (final), `feature_fraction 0.4–1.0`, `bagging_fraction 0.5–1.0`, `lambda_l1/l2 1e-3–10`.

### 6.2 Feature selection & diagnostics
- Group ablation per family; permutation importance on OOF; null importance (shuffled target) to remove noise.
- Adversarial validation per Section 4.3.
- **Segment AUC:** with vs without purchase history (required), cart-active vs not, visit-only users, users with no events at all. Engineer targeted features for weak segments; the no-purchase-history segment is usually where gains remain.
- SHAP summary and dependence plots for the top features (for the report).

### 6.3 Ensembling & final model
- Seed-average 3–5 seeds per model. Blend LGBM + CatBoost + XGB by **rank averaging**, with weights fitted on OOF predictions (keep them simple).
- Final evaluation: train the chosen configuration on all dev users and score the sealed holdout once (`src/final.holdout_eval`).
- Final test prediction: **retrain the chosen configuration on all labelled users** (dev + holdout) with a fixed number of rounds (mean CV best iteration × 1.1), seed-averaged (`src/final.fit_full_predict`). Fold-model averages are used only for diagnostics (e.g., the EM prior).
- Map the final blended ranks to [0, 1] (e.g., `rank / n`). AUC is unchanged by this transform.

### 6.4 Submission checks
- [ ] Built from `sample_submission.csv`: exactly 200,000 rows, the **same users in the same row order**, no duplicates, no NaN.
- [ ] Columns exactly `user_id,purchase_next_14d`; all values in [0, 1].
- [ ] Test score distribution is plausible (lower mean than train OOF is expected because the test prevalence is lower).
- [ ] Saved as `submissions/{track}_{exp_id}_oof{auc:.5f}.csv`, and the experiment row is updated (including the LB score once known).

---

## 7. Phase 5 — Course Report

Structure the report along CRISP-DM:
1. **Data understanding:** data card, event volumes, activity profiles, recency/frequency curves, the 11.11 effect.
2. **Problem framing:** fixed cutoff, user-disjoint split (why stratified K-fold is valid), negative downsampling and its effect on metrics.
3. **Leakage policy:** how the rules were enforced (assertions, tests, `hist_` methodology).
4. **Features:** families, rationale, ablation table (Δ OOF AUC per family).
5. **Modeling:** baselines → final model; a table of OOF AUC mean ± std; holdout (80/20) results.
6. **Evaluation:** ROC AUC, Average Precision, Precision/Recall@K, Lift@5%/10% (prevalence-adjusted or with a caveat), segment results (with vs without purchase history), estimated test prevalence π̂.
7. **Interpretation:** SHAP, business insights (who buys, and which signals matter most: open cart, recency, high-conversion URLs).
8. **Limitations & future work.**

Deliver a clean notebook that reproduces the main tables by calling `src/`.

---

## 8. Repository Layout

```
.
├── AGENTS.md
├── PROJECT_STATE.md           # data card, decisions, best OOF, ranked next ideas
├── configs/base.yaml          # paths, T0, windows, seeds, model params
├── data/
│   ├── raw/{users,events}/    # READ ONLY
│   ├── interim/               # typed parquet, parsed vectors
│   └── features/              # one parquet per feature family (user_id-keyed)
├── src/
│   ├── io.py  labels.py  clean.py
│   ├── features/{buy,cart,visit,search,prod,act,hist,btyd}.py
│   ├── build_features.py      # joins families → train/test matrices
│   ├── cv.py  train.py  ensemble.py  predict.py
│   └── report_metrics.py      # AP, P@K, R@K, lift, segment AUC, prior estimation
├── tests/test_leakage.py
├── notebooks/                 # EDA + report notebook only
├── experiments/log.csv
├── models/  submissions/  reports/figures/
```

Cache each feature family separately, so an experiment recomputes only what changed.

---

## 9. Operating Procedure

### 9.1 Work loop
```
1. Read AGENTS.md and PROJECT_STATE.md.
2. No Data Card yet         → Phase 1.
3. No CV/baselines yet      → Phase 2.
4. Otherwise pick the highest expected value next step, in this order:
   missing core families (cart, visit, buy, act) → segment-driven features → product/search vectors
   → hist_* family (Track B) → tuning → neural/sequence models → ensembling (within each track)
   Every core improvement is evaluated in BOTH tracks.
5. Implement → leakage test → screen (seed 42) → paired 3-seed test (4.1) → log → keep or revert.
6. Update PROJECT_STATE.md (best OOF, config, next ideas ranked by expected gain).
```

### 9.2 Ask the human when
- File contents or counts differ from Section 0, or a file other than those listed is needed.
- Events dated ≥ 2022-11-10 exist in the event files.
- A large unexplained jump in OOF AUC appears (suspect leakage first).
- Something would require external data, or would exceed compute or submission limits.

### 9.3 Never
- Download or use the public Synerise / RecSys Challenge 2025 data (or any other copy of the source dataset) in any way. It may contain the target period.
- Use labels or the target period to build features (Section 2).
- Use the sealed holdout for anything except the single final scoring (4.1).
- Tune on the leaderboard or overwrite earlier submissions or logs.
- Report a score without saying how it was validated.

---

## 10. Definition of Done
- [ ] Leakage tests pass; all event tables are asserted `< T0`.
- [ ] Baselines logged; the final ensemble clearly beats them, with stable fold std.
- [ ] Ablation table for all feature families; noise and shift-prone features removed.
- [ ] Segment results (with vs without purchase history) and the required/optional report metrics computed.
- [ ] Track A and Track B each have a best model, a logged OOF AUC (repeated CV) and a submission; the final choice is documented per Section 0.2.
- [ ] The submission passes 6.4; one command (`--track A|B`) reproduces it from raw data.
- [ ] The report and notebook are complete and consistent with `experiments/log.csv`.
