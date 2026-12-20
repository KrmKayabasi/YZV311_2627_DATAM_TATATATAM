# WP-02: Feature Selection, Redundancy Pruning & Parsimony Freeze

| Field | Value |
|---|---|
| **WP ID** | `WP-02` |
| **GitHub Issue Title** | `exp(features): reduce 173 features via collinearity, permutation/SHAP and null-importance pruning and freeze compact set` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp02-feature-pruning-freeze` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Ömer Türk & Kerem Kayabaş |
| **Phase / Milestone** | `M1` (Feature Pruning & Models) |
| **Deadline** | **2026-12-20** |
| **Blocked By** | `WP-01` (DONE) |
| **Blocks** | `WP-04`, `WP-05`, `WP-06` (all steps), `WP-09` (pass 1) |
| **Labels** | `features`, `feature-selection`, `experiment` |

---

## 1. Objective & Scientific Context

During the interim progress meeting, we were explicitly asked to **reduce the feature count** (currently **173 features** across `base` 51, `visit` 57, `prod` 31, and `search_raw` 34). Gain statistics from `WP-01` (`reports/experiments/A_d_p4_lgbm_top1_3s.json`, 3-seed mean) confirm substantial redundancy:

- **Top 11 / 173 features** carry **50%** of total gain (`any_rec` alone = 16.46%); **top 51** carry **80%**; **top 80** carry **90%**; **top 104** carry **95%**.
- **48 features** contribute `< 0.1%` gain each (**32** contribute `< 0.05%`, e.g., `has_purchase_history` = 0.0005%).
- **Structural duplication & noise:** `base.py` keeps raw `buy_n` alongside `buy_n_dd` even though `notebooks/02_duplicates.py` and `WP-03` proved raw `buy` repeats are an H1 order-pipeline doubling artifact; `visit.py` builds 8 overlapping windows (`1, 2, 3, 4, 7, 14, 28, 56`) that overlap `base.visit_n_w7/w28`; `prod.py` includes 12 opaque `p_svd00..11` components that hurt interpretability; `search_raw` adds 34 columns for only `5.93%` gain (`+0.00050` AUC).

**Why the original `WP-02` (re-screening 10 rejected families) is retired:** re-testing `act_dd`, `buy_dd`, `cart_raw`, `btyd`, `promo`, `cluster_k100/k300`, `hist`, and `histm` would expand the matrix to 176–300+ features, directly contradicting interim feedback and chasing marginal Kaggle decimals instead of explainable data-mining parsimony. The existing Phase 3/3b rejections stand as controlled negative evidence in the final report (and Track B remains equal to Track A).

## 2. Scope

### In Scope
- Implement a leak-free, dev-only feature selection module **`src/select.py`** executing **4 justified stages**:
  1. **Domain & preprocessing continuity filter:** remove proven H1 artifact duplicates (e.g., raw `buy_n` where `buy_n_dd` is clean) and exact cross-family duplicates (e.g., overlapping `visit` windows with `base`).
  2. **Collinearity & near-zero-variance audit:** compute pairwise Spearman rank correlation on dev users (`|ρ| ≥ 0.95` clusters) and keep the single most interpretable / highest-signal representative per cluster.
  3. **OOF Permutation Importance + TreeSHAP + Null Importance:** rank surviving features using dev out-of-fold permutation AUC drop and TreeSHAP `mean(|SHAP|)`, and prune features failing a target-shuffled Null Importance gate (real importance ≤ 95th percentile across 5–10 shuffled-`y` runs, per `AGENTS.md §6.2`). Explicitly ablate the 12 opaque `p_svd00..11` components to test whether they justify their interpretability cost.
  4. **Controlled Top-K Parsimony Curve & Pre-Specified Freeze Rule:** evaluate `K ∈ {20, 30, 40, 50, 60, 80, 100}` plus Stage 1–3 candidate subsets on 3-seed × 5-fold dev CV (same tuned LightGBM params, `lr 0.02`, inner 10% ES) against `A_d_p4_lgbm_top1_3s` (`0.78528`, 173 features).
     - **Pre-specified selection rule:** select the **smallest `K*`** (target **~35–60 features**, ≥ 65% reduction) whose 3-seed dev OOF AUC stays within a non-inferiority margin of **`Δ ≥ -0.0010`** (or `-0.0015` if removing opaque `p_svd*` yields clear interpretability gain) vs. 173 features, with no key segment (`with_hist`, `no_hist`, `inactive > 28d`, `act Q1`) regressing by more than `-0.0020`.
- Freeze dropped column names into **`experiments/phase3_state.json["drop"]`** (already propagated end-to-end by `src/build_features.py::load_matrix`, `src/phase4.py`, `src/tune.py`, `src/diagnose.py`, and `src/final.py`).
- Run **`A_d_p4_lgbm_pruned_3s`** (`save=True`) on the frozen compact set, update `experiments/phase4_state.json["lgbm"]`, and **force-add BOTH** `models/A_d_p4_lgbm_pruned_3s_oof.parquet` and `models/A_d_p4_lgbm_pruned_3s_test.parquet`.
- Add a dev-only fold-internal **`logreg` factory** (`SimpleImputer(median)` + signed `log1p` + `StandardScaler` + L2/L1 `LogisticRegression`) to `src/models.py` (unblocking `WP-06` without ownership conflicts) and fix minor handoff bugs in `src/phase4.py` (`tuned("rf")` `n_estimators` consistency with `RF_PARAMS`, and explicit `_test.parquet` presence checks in `blend()`).
- Regenerate **`reports/feature_dictionary.md`** (adding a *"Pruned Features & Drop Rationale"* table documenting why each dropped column was removed) and save 300-dpi **`reports/figures/feature_pruning_curve.png`** + **`reports/feature_selection.json`**.

### Out of Scope
- Adding new feature families or re-testing rejected Phase 3/3b families.
- Touching `holdout_val` (remains sealed until `WP-07`).
- Tuning downstream XGBoost, CatBoost, or Random Forest (owned by `WP-04/05/06`).

## 3. Technical Specifications & Deliverables

1. `git pull origin main` and run `pytest -q` first to refresh `data/features/_leak_ok/` stamps invalidated by `WP-03`'s `src/io.py` update.
2. Implement `src/select.py`, add the fold-internal `logreg` factory to `src/models.py`, and fix `tuned("rf")` / `_test.parquet` checks in `src/phase4.py`.
3. Run the 4-stage pruning pipeline and Top-K curve on dev users → `reports/feature_selection.json` and 300-dpi `reports/figures/feature_pruning_curve.png`.
4. Write the winning dropped column list into `experiments/phase3_state.json["drop"]` (keeping `specs` and recording `"pre_prune_ref": "A_d_p4_lgbm_top1_3s"`), run `A_d_p4_lgbm_pruned_3s` (`save=True`, 3 seeds), update `experiments/phase4_state.json["lgbm"]`, force-add **both** `_oof.parquet` and `_test.parquet`, and regenerate `reports/feature_dictionary.md` with `python -m src.feature_dictionary`.
5. Post a comment in the `WP-02` issue: **"Feature set frozen: `<K*>` features (dropped `<173 - K*>`), `A_d_p4_lgbm_pruned_3s` = `<auc>` (Δ vs 173: `<delta>`)."** This unblocks `WP-04`, `WP-05`, `WP-06`, and `WP-09` (pass 1).
6. Include the full Stage 1–4 / Top-K ablation table (AUC, Δ vs 173, segment Δs, runtime, drop counts per rationale) in the PR description.

## 4. Anti-Leakage & Scientific Integrity Rules

- Every selection diagnostic (Spearman clusters, permutation importance, TreeSHAP, null importance, Top-K CV) uses **dev users only** (`holdout_val == False`). Importance metrics are computed **out-of-fold** (never in-sample).
- The non-inferiority freeze rule above is fixed before inspecting the pruning curve — do not relax thresholds post-hoc to keep pet features.
- `pytest -q` must pass after every edit to `src/models.py` or `src/phase4.py`.
- Track B (`hist_*`) remains equal to Track A; document in `reports/feature_selection.json` and the PR why Track B expansion was retired under the parsimony mandate.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `src/select.py`, `reports/feature_selection.json`, `reports/figures/feature_pruning_curve.png`, `reports/feature_dictionary.md` | no (owned) |
| `src/models.py` (`logreg` factory), `src/phase4.py` (`tuned("rf")` / `_test.parquet` check), `src/feature_dictionary.py` (pruned-features table) | no (owned by Ali Mert in `WP-02`) |
| `models/A_d_p4_lgbm_pruned_3s_oof.parquet`, `models/A_d_p4_lgbm_pruned_3s_test.parquet` (force-added) | no |
| `experiments/phase3_state.json` (`drop`), `experiments/phase4_state.json` (`lgbm`), `experiments/log.csv` | yes |

## 6. Definition of Done & Verification Checklist

- [ ] `src/select.py` produces `reports/feature_selection.json` covering Stages 1–4 (artifact/duplicate filter, Spearman `|ρ| ≥ 0.95` clusters, OOF permutation + TreeSHAP + null importance, `p_svd*` ablation, Top-K curve).
- [ ] 300-dpi `reports/figures/feature_pruning_curve.png` committed (ready for `WP-11` and `WP-12`).
- [ ] `experiments/phase3_state.json["drop"]` frozen at compact `K*` (target ~35–60 features) matching the pre-specified non-inferiority rule.
- [ ] `A_d_p4_lgbm_pruned_3s` logged with paired Δ vs `A_d_p4_lgbm_top1_3s` (173 feats) and segment AUCs; **both** `_oof.parquet` and `_test.parquet` force-added.
- [ ] `logreg` factory added to `src/models.py` and `tuned("rf")` / `_test.parquet` fixes merged in `src/phase4.py`.
- [ ] `reports/feature_dictionary.md` regenerated with drop rationale table for all pruned columns.
- [ ] Freeze comment posted in issue; `pytest -q` passes (with refreshed `_leak_ok/` stamps).
- [ ] Reviewed and approved by Ömer Türk and Kerem Kayabaş before merging to `main`.
