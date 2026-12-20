# WP-06: Interpretable Linear Baseline (Regularized LR) & Random Forest Reference

| Field | Value |
|---|---|
| **WP ID** | `WP-06` |
| **GitHub Issue Title** | `exp(baselines,rf): dev-only Regularized Logistic Regression and Random Forest on pruned vs base features` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp06-logreg-random-forest` |
| **Owner** | Ömer Türk |
| **PR Reviewer** | Kerem Kayabaş & Ali Mert Kaya |
| **Phase / Milestone** | `M1` (Feature Pruning & Models) |
| **Deadline** | **2026-12-21** |
| **Blocked By** | **`WP-02` (all steps — needs frozen pruned features + `logreg` factory in `src/models.py`)** |
| **Blocks** | `WP-07` |
| **Labels** | `modeling`, `baselines`, `experiment` |

---

## 1. Objective & Scientific Context

A defensible Data Mining pipeline requires a **progressive model-complexity ladder** on the **exact same dev-only folds**:

`Simple Rule → Regularized Linear (L2/L1 LR) → Bagged Trees (RFM-only vs. Pruned RF) → Gradient Boosted Trees (LGBM / XGB / CatBoost)`

Today, `A_base3` (28-feature Logistic Regression) was run under the old pre-protocol all-262k split, leaving **no valid linear/interpretable benchmark on the dev-only 210k protocol**. Moreover, tuning Random Forest on 173 redundant, collinear features degrades split diversity and wastes compute. Running both **Regularized Logistic Regression (L2 & L1)** and **Random Forest** on `WP-02`'s frozen compact set directly measures what (1) non-linearity (`RF` vs. `LR`), (2) multi-channel features (`RF-pruned` vs. `RF-base`), and (3) sequential error correction (`GBDT` vs. `RF`) each contribute — and cross-checks `WP-02`'s feature selection with linear standardized coefficients.

## 2. Scope

### In Scope
- **L2 Regularized Logistic Regression** (`A_d_p4_logreg_l2_3s`, 3 seeds) on the frozen pruned feature set using the fold-internal `logreg` factory added to `src/models.py` by `WP-02` (`SimpleImputer(median)` + signed `log1p` + `StandardScaler`), selecting `C` over `{0.01, 0.1, 1.0, 10.0}` inside dev CV.
- **L1 Sparse Logistic Regression** (`A_d_p4_logreg_l1_3s`, 3 seeds) on the frozen pruned feature set, logging non-zero standardized top coefficients as an interpretable cross-check of `WP-02` pruning.
- **Random Forest on frozen pruned features:** bounded **15–20 trial** Optuna search (`--name rf_pruned --trials 20`, dev `fold_s42`, justifying `max_depth`, `min_samples_leaf`, `max_features`), then final 3-seed confirmation (`A_d_p4_rf_3s`, paired vs. `A_d_p4_lgbm_pruned_3s`).
- **RF on RFM/`base`-only** (`A_d_p4_rf_base_3s`, `specs=[("base", None)]`, 3 seeds via `scripts/rf_base_only.py`), fulfilling the proposal commitment.

### Out of Scope
- Editing `src/models.py` or `src/tune.py` (owned by Ali Mert in `WP-02`; open a small issue if a bug or `n_jobs` / `n_estimators` fix is needed).
- Tuning RF on the unpruned 173-feature matrix.

## 3. Technical Specifications & Deliverables

1. **Setup** (after `WP-02` merges): `git pull origin main`, create the branch, confirm environment works (`python -c "from src.io import build_interim, build_dedup; build_interim(); build_dedup()"`, then `pytest -q`). Note any Windows setup issue in the PR so `WP-08`'s `README.md` stays accurate.
2. **Regularized LR runs:** run a short script `scripts/run_logreg_baselines.py` (owned by this WP) calling `src.train.run_experiment` on the frozen pruned set with `model="logreg"` for L2 (`C` grid `{0.01, 0.1, 1.0, 10.0}`) and L1 (`save=True` for `A_d_p4_logreg_l2_3s` and `A_d_p4_logreg_l1_3s`). Export the top standardized LR coefficients (mean across folds) to `reports/logreg_coefficients.csv`.
3. **RF tuning (pruned set):** `python -m src.tune rf --name rf_pruned --trials 20` → `experiments/optuna/rf_pruned.db`, `reports/tuning/rf_pruned.json`. Commit the outputs.
4. **RF final run:** run 3-seed `A_d_p4_rf_3s` on the frozen pruned set (`save=True`, update `phase4_state.json["rf"]`, paired vs. `A_d_p4_lgbm_pruned_3s`). Commit and push immediately.
5. **RFM-only ablation:** run `scripts/rf_base_only.py` (`specs=[("base", None)]`, `model="rf"`, tuned `rf_pruned` params, `seeds=(42, 7, 2024)`, `exp_id="A_d_p4_rf_base_3s"`).
6. Draft Ömer's early report sections once `WP-08` lands the skeleton: `report/sections/intro.tex`, `data.tex`, `validation.tex`, `baselines.tex`, and `models_rf.tex` (complexity ladder `Rule → Reg. LR → RF-base → RF-pruned → GBDTs`, L1/L2 agreement with `WP-02` pruning, non-linearity/multi-channel/boosting gains, and runtime).

## 4. Anti-Leakage & Scientific Integrity Rules

- All imputers, `log1p` transforms, scalers, and `C` selection run strictly inside dev training folds (`holdout_val == False`).
- RF has no early stopping (so the inner 10% split is unused — state this explicitly in the report).
- State the 20-trial RF budget transparently alongside the LightGBM/XGBoost/CatBoost budgets.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `experiments/optuna/rf_pruned.db`, `reports/tuning/rf_pruned.json`, `reports/logreg_coefficients.csv` | no |
| `scripts/run_logreg_baselines.py`, `scripts/rf_base_only.py`, `report/sections/models_rf.tex` | no |
| `models/A_d_p4_rf_3s_oof.parquet`, `models/A_d_p4_rf_3s_test.parquet` (force-added) | no |
| `models/A_d_p4_logreg_l2_3s_oof.parquet`, `models/A_d_p4_logreg_l2_3s_test.parquet` (force-added) | no |
| `models/A_d_p4_logreg_l1_3s_oof.parquet`, `models/A_d_p4_logreg_l1_3s_test.parquet` (force-added) | no |
| `experiments/log.csv` | append-only |
| `experiments/phase4_state.json` (`rf`, `logreg_l2`, `logreg_l1` keys) | yes: pull before, push right after |

## 6. Definition of Done & Verification Checklist

- [ ] `A_d_p4_logreg_l2_3s` and `A_d_p4_logreg_l1_3s` logged on dev-only folds with `reports/logreg_coefficients.csv`.
- [ ] 20 trials completed in `reports/tuning/rf_pruned.json`.
- [ ] `A_d_p4_rf_3s` and `A_d_p4_rf_base_3s` rows logged in `experiments/log.csv` (paired vs. `A_d_p4_lgbm_pruned_3s`).
- [ ] `phase4_state.json` has `rf` (and `logreg_l2`/`logreg_l1`) without losing other model keys.
- [ ] **Final selection & diagnostics hand-off (`WP-07`):** force-add **both** `_oof.parquet` and `_test.parquet` for `A_d_p4_rf_3s`, `A_d_p4_logreg_l2_3s`, and `A_d_p4_logreg_l1_3s`.
- [ ] `report/sections/{intro,data,validation,baselines,models_rf}.tex` drafted (if `WP-08` skeleton is merged) and `pytest -q` passes.
- [ ] Reviewed and approved by Kerem Kayabaş and Ali Mert Kaya before merging to `main`.
