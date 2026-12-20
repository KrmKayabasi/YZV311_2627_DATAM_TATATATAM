# WP-05: CatBoost Evaluation on the Frozen Pruned Set

| Field | Value |
|---|---|
| **WP ID** | `WP-05` |
| **GitHub Issue Title** | `exp(cat): justify and evaluate CatBoost on the frozen pruned feature set (retire catid expansion)` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp05-catboost` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Kerem Kayabaş & Ömer Türk |
| **Phase / Milestone** | `M1` (Feature Pruning & Models) |
| **Deadline** | **2026-12-21** |
| **Blocked By** | **`WP-02` (all steps)** |
| **Blocks** | `WP-07` |
| **Labels** | `modeling`, `experiment` |

---

## 1. Objective & Scientific Context

CatBoost uses **symmetric (oblivious) decision trees** and **ordered boosting**, which act as strong structural regularizers against overfitting on noisy tabular behavioral data.

**Updated ground truth on `main`:** `experiments/optuna/cat.db` and `reports/tuning/cat.json` (merged via PR #29) **already contain 57 trials** (`55` complete, `0` pruned, best trial #52 = `0.78502` on 173 features, **~13.8 hours** of runtime — already plateaued), NOT 15 trials as the older plan stated. Extending that slow 173-feature study to 80 trials adds little scientific value.

**Why `--catid` is retired:** adding `catid_main_ccl`, `catid_main_ucl`, and `catid_main_qcl` introduces opaque KMeans cluster-ID features and extra pipeline fragility on top of the frozen set, directly contradicting the interim feedback to keep the feature representation compact and explainable.

## 2. Scope

### In Scope
- **Pre-tuning baseline:** default CatBoost (`A_d_p4_cat_default_3s`, 3 seeds) on the frozen pruned feature set.
- **Compact Optuna study on the pruned set:** `--name cat_pruned --trials 20` on dev `fold_s42` (much faster on ~35–60 features than the 13.8 h 173-feature run).
- **Final 3-seed confirmation:** best `cat_pruned` config at `0.4 × lr` (`A_d_p4_cat_3s`, 3 seeds, `save=True`), paired against pruned LightGBM (`A_d_p4_lgbm_pruned_3s`).
- **Pruning generalization check (optional, `report_only`):** 1-seed check on full 173 features (`drop=[]`) reusing the existing 57-trial best params from `reports/tuning/cat.json` to test whether pruning generalizes to symmetric trees.

### Out of Scope
- Extending the old 173-feature `cat.db` study to 80 trials.
- The retired `--catid` categorical-cluster variant.
- Touching `holdout_val` or blend weights.

## 3. Technical Specifications & Deliverables

1. After `WP-02` merges, `git pull origin main`, create the branch, and ensure CatBoost venv (`.venv-cb`, `requirements-cb.txt`) is ready.
2. Run default CatBoost on the frozen pruned set → `A_d_p4_cat_default_3s` row in `experiments/log.csv`.
3. Run bounded tuning on the frozen pruned set:
   `.venv-cb/bin/python -m src.tune cat --name cat_pruned --trials 20` (on Windows: `.venv-cb\Scripts\python ...`) → `experiments/optuna/cat_pruned.db`, `reports/tuning/cat_pruned.json`.
4. Run final 3-seed confirmation at `0.4 × lr` → `A_d_p4_cat_3s`, `models/A_d_p4_cat_3s_oof.parquet`, and `models/A_d_p4_cat_3s_test.parquet`. Update `phase4_state.json["cat"]`, commit and push immediately.
5. *(Optional)* Run 1-seed full-173 check reusing `reports/tuning/cat.json` best params (`drop=[]`, `report_only`) and report Δ (pruned vs. full).
6. Draft `report/sections/models_cat.tex`: explain symmetric trees and ordered boosting, explain why `--catid` was retired for parsimony, **correct the interim report's "20 trials" error** (15 at interim time → 57 on the archived 173-feature study → 20 on the pruned set), and compare default-vs-tuned AUC and runtime vs. LightGBM and XGBoost.

## 4. Anti-Leakage & Scientific Integrity Rules

- Same dev-only folds, inner 10% early stopping, and frozen `phase3_state.json["drop"]` list as `WP-02`, `WP-04`, and `WP-06`.
- Clearly report both the archived 57-trial 173-feature study and the 20-trial pruned study so tuning effort is fully transparent.
- Only 3-seed confirmation AUCs enter report comparison tables.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `experiments/optuna/cat_pruned.db`, `reports/tuning/cat_pruned.json`, `report/sections/models_cat.tex` | no |
| `models/A_d_p4_cat_3s_oof.parquet`, `models/A_d_p4_cat_3s_test.parquet` (force-added) | no |
| `experiments/log.csv` | append-only |
| `experiments/phase4_state.json` (`cat` key) | yes: pull before, push right after; keep all keys on conflict |

## 6. Definition of Done & Verification Checklist

- [ ] `A_d_p4_cat_default_3s` logged as pre-tuning baseline on the frozen pruned set.
- [ ] 20 trials completed in `reports/tuning/cat_pruned.json` (old 57-trial `cat.db` left archived, not wasted on 80).
- [ ] `--catid` retirement documented with parsimony rationale.
- [ ] `A_d_p4_cat_3s` row logged with 3-seed mean, runtime, and paired statistics vs. `A_d_p4_lgbm_pruned_3s`.
- [ ] `phase4_state.json["cat"]` present without losing other model keys.
- [ ] **Blend & diagnostics hand-off (`WP-07`):** force-add **both** files: `git add -f models/A_d_p4_cat_3s_oof.parquet models/A_d_p4_cat_3s_test.parquet`. (`src/phase4.py::blend()` requires `_test.parquet` as well as `_oof.parquet`.)
- [ ] `report/sections/models_cat.tex` drafted (correcting the interim "20 trials" count) and `pytest -q` passes in the main venv.
- [ ] Reviewed and approved by Kerem Kayabaş and Ömer Türk before merging to `main`.
