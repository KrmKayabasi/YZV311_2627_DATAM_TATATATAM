# WP-09: SHAP Interpretability, Calibration & Segment Error Analysis

| Field | Value |
|---|---|
| **WP ID** | `WP-09` |
| **GitHub Issue Title** | `analysis(diagnostics): SHAP cross-model ranking, calibration check, segment error analysis and prevalence-adjusted metrics` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `analysis/wp09-shap-errors` |
| **Owner** | Ömer Türk |
| **PR Reviewer** | Kerem Kayabaş & Ali Mert Kaya |
| **Phase / Milestone** | `M2` (Final Solution) |
| **Deadline** | Pass 1: **2026-12-21** *(after `WP-02` freeze)* · Pass 2: **2026-12-22** *(after `WP-07`)* |
| **Blocked By** | Pass 1: `WP-02` *(needs frozen pruned set + `models/A_d_p4_lgbm_pruned_3s_{oof,test}.parquet`)* · Pass 2: `WP-07` |
| **Blocks** | `WP-11` (Results and Error Analysis sections) |
| **Labels** | `analysis`, `interpretability`, `report` |

---

## 1. Objective & Scientific Context

The course guideline emphasizes: *"Go beyond reporting aggregate performance scores. Investigate where and why your models fail."* The proposal commits to **SHAP** and **segment error analysis**.

Running Pass 1 on the **frozen compact feature set from `WP-02`** (instead of 173 redundant features) makes every SHAP plot clearer, validates whether feature pruning preserved behavioral coherence, and checks **cross-model feature-importance agreement** (LightGBM SHAP vs. XGBoost/CatBoost gain vs. Regularized LR standardized coefficients). It also evaluates **probability calibration** (Brier score / reliability curve under 20% downsampling, and calibration impact if rank averaging is considered) alongside prevalence-adjusted metrics (`π̂ ≈ 0.058`).

## 2. Scope

### In Scope
- Small, focused extensions to **`src/diagnose.py`** (owned by this WP):
  1. Export **all-feature SHAP rankings** (not only top-20) to `reports/diagnostics.json` so we can cross-check `WP-02` pruning and compare top drivers across model families.
  2. Save report figures at **300 dpi** (currently 110 dpi).
  3. Add **Brier score and reliability-curve plot** (`err_calibration.png`) on dev OOF to document probability calibration under the 20% downsampled training rate (and highlight loss of calibration if rank averaging is chosen).
- Run `python -m src.phase4 diagnose` (Pass 1 on pruned LightGBM, Pass 2 on final spec from `WP-07`):
  - exact out-of-sample TreeSHAP on fold-0 dev users (summary + top-6 dependence plots);
  - `FN_1000` (lowest-scored positives) and `FP_1000` (highest-scored negatives) profiles vs. population;
  - segment AUCs (`with_hist`, `no_hist`, `carted_no_hist`, `visit_only`, `inactive > 28d`, activity quartiles Q1–Q4);
  - EM prior estimate (`π̂`) and prevalence-adjusted AP, Precision@5/10%, Recall@5/10%, Lift@5/10%.
- Interpretation notebook **`notebooks/06_error_analysis.ipynb`** answering 5 concrete analytical questions with report-ready 300-dpi figures and tables.
- Draft `report/sections/error_analysis.tex` (~0.75 page) and results tables for `report/sections/results.tex`.

### Out of Scope
- Adding new features after `WP-02` freeze.
- Touching `holdout_val` (`diagnose` runs strictly on dev users).

## 3. Technical Specifications & Deliverables

1. **Pass 1 (after `WP-02` merges):** `git pull origin main`, confirm `models/A_d_p4_lgbm_pruned_3s_{oof,test}.parquet` exist, update `src/diagnose.py` (300 dpi, full-feature SHAP export, Brier/reliability curve), and run `python -m src.phase4 diagnose` → `reports/diagnostics.json`, `reports/figures/shap_*.png`, `reports/figures/err_calibration.png`.
2. Build and execute **`notebooks/06_error_analysis.ipynb`** top-to-bottom answering:
   - **Feature drivers & direction:** do `any_rec`, `buy_days`, `visit_rec2`, and URL LOO features behave as EDA predicted? How well do LightGBM SHAP, XGB/Cat gain, and LR coefficients agree?
   - **False negatives (`FN_1000`):** characterize missed buyers (single active day, long recency, no purchase history) quantitatively.
   - **False positives (`FP_1000`):** characterize high-scored non-buyers (heavy browsers, abandoned carts, promo-window activity) quantitatively.
   - **Segment progression:** 7-segment AUC comparison table (`B4 → Reg. LR → RF → Pruned LGBM → Final`).
   - **Prevalence & calibration:** AP, P@5/10%, R@5/10%, Lift@5/10% at 20% and at `π̂`, plus Brier/reliability curve interpretation.
3. Document **explicit data/problem limitations:** day granularity hiding within-day sequence order, **11.11 Singles' Day promo shift** unobservable in labels, incomplete funnel logging (64k buyers with no visits; 79k with no adds; H1 `buy` doubling artifact), and negative downsampling.
4. **Pass 2 (after `WP-07` merges):** re-run `diagnose` on the final chosen spec and refresh tables/figures (including cross-model importance comparison once `WP-04/05/06` are merged).
5. Draft `report/sections/error_analysis.tex` and `report/sections/results.tex`.

## 4. Anti-Leakage & Scientific Integrity Rules

- `π̂` is used solely for reporting, never as a feature or selection signal.
- SHAP is strictly out-of-sample (fold-0 dev users excluded from the fold-0 model).
- Every reported number must trace directly to `reports/diagnostics.json`, `reports/feature_selection.json`, or `experiments/log.csv`.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `src/diagnose.py`, `reports/diagnostics.json`, `reports/figures/shap_*.png`, `reports/figures/err_*.png` | no (owned) |
| `notebooks/06_error_analysis.ipynb`, `report/sections/error_analysis.tex`, `report/sections/results.tex` | no (owned) |

## 6. Definition of Done & Verification Checklist

- [ ] `src/diagnose.py` outputs 300-dpi figures, full-feature SHAP rankings, and Brier/reliability curve.
- [ ] Pass 1 committed by 21.12; Pass 2 committed by 22.12.
- [ ] `notebooks/06_error_analysis.ipynb` executes top-to-bottom answering all 5 questions (incl. cross-model ranking agreement & limitations).
- [ ] At least 3 report-ready 300-dpi figures (`shap_summary.png`, `err_calibration.png`, segment/pruning figure).
- [ ] `report/sections/error_analysis.tex` and `report/sections/results.tex` drafted.
- [ ] `pytest -q` passes; reviewed and approved by Kerem Kayabaş and Ali Mert Kaya before merging to `main`.
