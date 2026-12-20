# WP-04: GBDT Competitors — XGBoost & CatBoost on Frozen Pruned Set

| Field | Value |
|---|---|
| **WP ID** | `WP-04` *(consolidates prior `WP-04` + `WP-05`)* |
| **GitHub Issue Title** | `exp(xgb,cat): controlled tuning and 3-seed comparison of XGBoost and CatBoost on the frozen pruned set` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp04-xgb-catboost` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Ömer Türk & Kerem Kayabaş |
| **Phase / Milestone** | `M1` (Feature Pruning & Models) |
| **Deadline** | **2026-12-21** |
| **Blocked By** | **`WP-02` (all steps)** *(report sections wait on `WP-08` skeleton)* |
| **Blocks** | `WP-07` |
| **Labels** | `modeling`, `experiment` |

---

## 1. Objective & Scientific Context

Both boosting competitors to LightGBM share the exact same prerequisite (`WP-02` frozen pruned feature set), owner (Ali Mert), and experimental protocol (`default → compact Optuna TPE search → 3-seed confirmation`). Combining them into one WP avoids redundant PR overhead and halves conflicts on `experiments/log.csv` and `experiments/phase4_state.json`. *(Use separate logical commits for XGBoost, CatBoost, and report sections inside the PR.)*

- **XGBoost:** second-order histogram gradients, explicit `reg_alpha`/`reg_lambda` penalties, and **learned default directions for missing values** — directly fitting sparse e-commerce histories (`NaN` for absent channels).
- **CatBoost:** **symmetric (oblivious) decision trees** and **ordered boosting** acting as structural regularization. Note that `experiments/optuna/cat.db` and `reports/tuning/cat.json` on `main` (merged in PR #29) **already contain 57 trials** (`55` complete, `0` pruned, best trial #52 = `0.78502` on 173 features, **~13.8 h** — already plateaued). We do **not** extend that slow 173-feature study to 80 trials, and we **retire `--catid`** opaque KMeans cluster IDs to stay aligned with the feature-reduction mandate.

## 2. Scope

### In Scope
- **XGBoost (on frozen pruned set):**
  - Default baseline (`A_d_p4_xgb_default_3s`, 3 seeds) to isolate what tuning actually adds.
  - Bounded Optuna TPE study: `--name xgb_pruned --trials 25` on dev `fold_s42`, justifying each search dimension (`max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`).
  - Final 3-seed confirmation (`A_d_p4_xgb_3s`, `eta=0.02`, `save=True`), paired vs. `A_d_p4_lgbm_pruned_3s`.
  - *(Optional, `report_only`)* 1-seed check of tuned XGBoost on full 173 features (`drop=[]`) to test whether pruning generalizes across model families.
- **CatBoost (on frozen pruned set):**
  - Default baseline (`A_d_p4_cat_default_3s`, 3 seeds).
  - Compact Optuna TPE study: `--name cat_pruned --trials 20` on dev `fold_s42` (fast on ~35–60 features).
  - Final 3-seed confirmation (`A_d_p4_cat_3s`, `0.4 × lr`, `save=True`), paired vs. `A_d_p4_lgbm_pruned_3s`.
  - *(Optional, `report_only`)* 1-seed check on full 173 features (`drop=[]`) reusing `reports/tuning/cat.json` best params.
- **Handoff:** force-add **both** `_oof.parquet` and `_test.parquet` for `A_d_p4_xgb_3s` and `A_d_p4_cat_3s`.
- **Ali Mert's Report Sections** (in this PR, or a short follow-up `docs/report-alimert` PR once `WP-08` merges the skeleton):
  - `report/sections/related_work.tex`
  - `report/sections/preprocessing.tex` (full section using `WP-03` `report/notes/data_preparation.md` + pipeline/leakage firewall)
  - `report/sections/features.tex` (RQ1/RQ2/RQ3 + dedicated `WP-02` *"Feature Selection & Dimensionality Reduction (`173 → K*`)"* subsection & `feature_pruning_curve.png`)
  - `report/sections/models_lgbm.tex`, `models_xgb.tex`, `models_cat.tex` (explicitly correcting the interim report's `"20 trials"` CatBoost error: 15 at interim → 57 archived 173-feat → 20 pruned)
  - Ali Mert's 1-line public AI interaction-history URL in `report/sections/acknowledgment.tex` (send any new BibTeX entries in the PR description for Ömer to add to `refs.bib`).

### Out of Scope
- Extending the archived 57-trial 173-feature `cat.db` study to 80 trials.
- Adding `--catid` cluster features, changing frozen features, tuning blend weights, or touching `holdout_val`.

## 3. Technical Specifications & Deliverables

1. After `WP-02` merges, `git pull origin main`, create `exp/wp04-xgb-catboost`, confirm `pytest -q` passes, and ensure `.venv-cb` (`requirements-cb.txt`) is ready.
2. **XGBoost:** run `A_d_p4_xgb_default_3s`, `python -m src.tune xgb --name xgb_pruned --trials 25`, and final 3-seed `A_d_p4_xgb_3s` (`eta=0.02`, `save=True`, update `phase4_state.json["xgb"]`). *(Optional: 1-seed full-173 check.)*
3. **CatBoost:** run `A_d_p4_cat_default_3s`, `.venv-cb/bin/python -m src.tune cat --name cat_pruned --trials 20` (Windows: `.venv-cb\Scripts\python`), and final 3-seed `A_d_p4_cat_3s` (`0.4 × lr`, `save=True`, update `phase4_state.json["cat"]`). *(Optional: 1-seed full-173 check.)*
4. Force-add all 4 handoff files: `git add -f models/A_d_p4_xgb_3s_oof.parquet models/A_d_p4_xgb_3s_test.parquet models/A_d_p4_cat_3s_oof.parquet models/A_d_p4_cat_3s_test.parquet`.
5. Commit and push; include default-vs-tuned tables, 3-seed means, paired Δ / t / positives vs. `A_d_p4_lgbm_pruned_3s`, search-space rationale, `--catid` retirement note, and runtimes in the PR description.
6. Draft Ali Mert's 6 `.tex` sections + `acknowledgment.tex` line (plus BibTeX entries in PR description).

## 4. Anti-Leakage & Scientific Integrity Rules

- Same dev-only folds, inner 10% early stopping, and frozen `phase3_state.json["drop"]` list as `WP-02` and `WP-06`.
- Disclose all tuning budgets transparently (80 pre-pruning LightGBM trials, 57 archived 173-feat CatBoost trials, 25 `xgb_pruned`, 20 `cat_pruned`).
- Search-fold best-trial AUCs are optimistically biased; only 3-seed confirmation AUCs enter report tables.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `experiments/optuna/{xgb,cat}_pruned.db`, `reports/tuning/{xgb,cat}_pruned.json` | no |
| `models/A_d_p4_{xgb,cat}_3s_{oof,test}.parquet` (force-added) | no |
| `report/sections/{related_work,preprocessing,features,models_lgbm,models_xgb,models_cat}.tex` | no (owned by Ali Mert) |
| `report/sections/acknowledgment.tex` (Ali Mert's line) | shared |
| `experiments/log.csv` | append-only |
| `experiments/phase4_state.json` (`xgb`, `cat` keys) | yes: pull before, push right after; keep all keys on conflict |

## 6. Definition of Done & Verification Checklist

- [ ] `A_d_p4_xgb_default_3s` and `A_d_p4_cat_default_3s` logged as pre-tuning baselines on the frozen pruned set.
- [ ] `reports/tuning/xgb_pruned.json` (25 trials) and `reports/tuning/cat_pruned.json` (20 trials) committed; old 57-trial `cat.db` left archived; `--catid` retirement documented.
- [ ] `A_d_p4_xgb_3s` and `A_d_p4_cat_3s` logged with 3-seed mean, runtime, and paired statistics vs. `A_d_p4_lgbm_pruned_3s`.
- [ ] `phase4_state.json` contains `xgb` and `cat` without losing other model keys.
- [ ] **Final selection & diagnostics hand-off (`WP-07`):** **all 4** files force-added (`_{oof,test}.parquet` for both `xgb` and `cat`).
- [ ] Ali Mert's 6 `.tex` sections + `acknowledgment.tex` line committed (or submitted in `docs/report-alimert` PR).
- [ ] `pytest -q` passes in the main venv.
- [ ] Reviewed and approved by Ömer Türk and Kerem Kayabaş before merging to `main`.
