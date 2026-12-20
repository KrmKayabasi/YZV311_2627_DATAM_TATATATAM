# WP-04: XGBoost Controlled Tuning & 3-Seed Run (Pruned Set)

| Field | Value |
|---|---|
| **WP ID** | `WP-04` |
| **GitHub Issue Title** | `exp(xgb): controlled tuning (25 trials) and 3-seed comparison on the frozen pruned feature set` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp04-xgboost` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Kerem Kayabaş & Ömer Türk |
| **Phase / Milestone** | `M1` (Feature Pruning & Models) |
| **Deadline** | **2026-12-21** |
| **Blocked By** | **`WP-02` (all steps — do NOT tune on unpruned 173 features)** |
| **Blocks** | `WP-07` |
| **Labels** | `modeling`, `experiment` |

---

## 1. Objective & Scientific Context

XGBoost is the primary second-order boosting candidate named in the proposal. It uses exact/histogram second-order gradients, explicit tree-complexity penalties (`reg_alpha`, `reg_lambda`), and **learned default directions for missing values** — directly matching our e-commerce data where users without purchase/cart/search history carry `NaN`.

Rather than running an expensive 80-trial search on the redundant 173-feature matrix before feature selection, this WP waits for `WP-02`'s compact frozen set, measures **default vs. tuned** XGBoost under the same protocol to quantify what tuning actually adds, and tests whether feature pruning generalizes across boosting algorithms.

## 2. Scope

### In Scope
- **Pre-tuning baseline:** default XGBoost on the frozen pruned feature set (`A_d_p4_xgb_default_3s`, 3 seeds, `eta=0.05` or `0.02`, inner 10% ES) to isolate the true gain of tuning.
- **Controlled Optuna TPE study:** `--name xgb_pruned --trials 25` on dev `fold_s42` over the frozen pruned set, explicitly justifying each search dimension (`max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`).
- **Final 3-seed confirmation:** best config at `eta=0.02` (`A_d_p4_xgb_3s`, 3 seeds, `save=True`), paired against pruned LightGBM (`A_d_p4_lgbm_pruned_3s`).
- **Pruning generalization check (optional, `report_only`):** 1-seed check of the tuned XGBoost config on full 173 features (`drop=[]`) to verify that dropping redundant columns does not hurt XGBoost.

### Out of Scope
- Feature changes, blend weights, or touching `holdout_val`.
- Tuning on the retired unpruned 173-feature matrix.

## 3. Technical Specifications & Deliverables

1. After `WP-02` merges, `git pull origin main`, create the branch, and ensure `pytest -q` passes (with valid `_leak_ok/` stamps).
2. Run default XGBoost baseline on the frozen pruned set → `A_d_p4_xgb_default_3s` row in `experiments/log.csv`.
3. Run bounded tuning on the frozen pruned set:
   `python -m src.tune xgb --name xgb_pruned --trials 25` → `experiments/optuna/xgb_pruned.db`, `reports/tuning/xgb_pruned.json`.
4. Run final 3-seed confirmation using the `xgb_pruned` best config (e.g., `python -m src.phase4 final xgb` pointing at `xgb_pruned` params, or record via `run_experiment` + `phase4_state.json["xgb"]`) → `A_d_p4_xgb_3s`, `models/A_d_p4_xgb_3s_oof.parquet`, and `models/A_d_p4_xgb_3s_test.parquet`. Commit and push immediately.
5. *(Optional)* Run 1-seed full-173 check (`drop=[]`, `report_only`) and note Δ (pruned vs. full) in the PR.
6. Draft `report/sections/models_xgb.tex`: explain why XGBoost fits missing-heavy e-commerce data, justify the 25-trial search space, report default-vs-tuned gain, runtime, and comparison vs. pruned LightGBM.

## 4. Anti-Leakage & Scientific Integrity Rules

- Same dev-only folds, inner 10% early stopping, and frozen `phase3_state.json["drop"]` list as `WP-02`, `WP-05`, and `WP-06`.
- Clearly state the reduced, justified tuning budget (25 trials on the compact pruned set vs. 80 pre-pruning LightGBM trials) and why search-fold AUC is optimistically biased; only 3-seed confirmation scores enter report tables.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `experiments/optuna/xgb_pruned.db`, `reports/tuning/xgb_pruned.json`, `report/sections/models_xgb.tex` | no |
| `models/A_d_p4_xgb_3s_oof.parquet`, `models/A_d_p4_xgb_3s_test.parquet` (force-added) | no |
| `experiments/log.csv` | append-only |
| `experiments/phase4_state.json` (`xgb` key) | yes: pull before, push right after; keep all keys on conflict |

## 6. Definition of Done & Verification Checklist

- [ ] `A_d_p4_xgb_default_3s` logged as pre-tuning baseline on the frozen pruned set.
- [ ] 25 trials completed in `reports/tuning/xgb_pruned.json` with justified search-space notes in the PR.
- [ ] `A_d_p4_xgb_3s` row logged with 3-seed mean, runtime, and paired statistics vs. `A_d_p4_lgbm_pruned_3s`.
- [ ] `phase4_state.json["xgb"]` present without losing other model keys.
- [ ] **Blend & diagnostics hand-off (`WP-07`):** force-add **both** files: `git add -f models/A_d_p4_xgb_3s_oof.parquet models/A_d_p4_xgb_3s_test.parquet`. (`src/phase4.py::blend()` requires `_test.parquet` as well as `_oof.parquet`.)
- [ ] `report/sections/models_xgb.tex` drafted and `pytest -q` passes.
- [ ] Reviewed and approved by Kerem Kayabaş and Ömer Türk before merging to `main`.
