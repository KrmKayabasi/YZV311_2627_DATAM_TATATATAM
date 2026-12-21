# Early feature-engineering notebook vs. the final EDA (WP-08)

Notebook: `notebooks/archive/feature_engineering_analysis.ipynb`, written by Ömer on 2026-11-06, before the pipeline in `src/` existed. It built 27 user-level features with pandas (RFM, cart, visit, search, category diversity, overall activity) for the 262,075 train users. It then ranked them by Pearson/Spearman correlation with `purchase_next_14d`. Its output `raw_train_features.csv` (45 MB) was removed from the repository, because the notebook reproduces it.

Numbers below were recomputed on 2026-12-13 from `raw_train_features.csv`, and compared with `reports/univariate_auc.csv` (Phase 2, `src/baselines.py`).

## What agrees with the final EDA
- **Activity and recency of browsing are the strongest single signals.** The top Spearman correlations in the notebook are:
  - `visit_frequency_last_30d` (+0.284)
  - `total_active_days` (+0.257)
  - `days_since_last_visit` (−0.229)
  - `visit_days` (+0.224)

  In the final univariate table, the leaders are also activity and recency: `any_rec` (AUC 0.719), `visit_rec` (0.690), `visit_n_w28` (0.686), `act_days` (0.680).
- **Repeat purchasing matters more than "has bought".** `purchase_days` (+0.187) is clearly stronger than `has_purchase_history` (+0.113; AUC 0.571). This matches the frequency curve in the Data Card: 1 purchase day → 16.8 % positive, 2 → 33.6 %, 5 → 63.2 %.
- **Price is weak.** `avg_price_bucket` (+0.084) is near the bottom in both analyses.

## What differs, and why
**Purchase and search recency look useless or even reversed in the notebook.** The notebook gives `days_since_last_purchase` a Spearman of +0.018 (wrong sign) and `days_since_last_search` +0.034. The final EDA instead finds that recency is the strongest signal type. The cause is the last step of the notebook's `create_features`, `features.fillna(0)`: a user **without** any purchase gets `days_since_last_purchase = 0`, which ranks them as if they had bought on the last day.

| Feature | Users without that event | AUC with `fillna(0)` | AUC with no-event users ranked last | Final pipeline (`univariate_auc.csv`) |
|---|---|---|---|---|
| days since last purchase | 46.8 % | 0.4879 | **0.6241** | `buy_rec` 0.6241 |
| days since last search | 63.7 % | 0.4789 | **0.6035** | `search_rec` 0.6035 |
| days since last visit | 14.0 % | 0.6643 | **0.6902** | `visit_rec` 0.6902 |

With the missing values treated correctly, the notebook's features give exactly the final pipeline's values. The only problem was the encoding of "no history". This is why the final pipeline uses its NaN policy: recency without an event stays **NaN** (LightGBM routes it natively) instead of 0.

## Other differences (minor)
- The notebook measures days from 2022-11-09 instead of T0 = 2022-11-10. This shifts every recency by one day and does not change any ranking.
- Correlations measure only monotone, univariate relations. The final work uses OOF AUC with a model, because several effects reverse between segments. For example, add-to-cart recency has AUC 0.48 among users without purchase history.
- Ratio features (`cart_to_purchase_ratio`, `search_to_purchase_ratio`, `category_diversity_score`) did not reappear in the final set. The tested cart conversion family was rejected (paired Δ +0.00003, t = 0.23).

## Use in the report
One or two sentences in Data Understanding / Preprocessing: an early correlation analysis confirmed the activity and recency signals, and showed that filling "no history" with 0 turns the purchase-recency AUC from 0.624 into 0.488. This motivated the NaN policy.
