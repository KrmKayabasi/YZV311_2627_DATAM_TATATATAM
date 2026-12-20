# WP-07: Final Selection, Single Holdout, SHAP/Error Analysis & Final IEEE Report

| Field | Value |
|---|---|
| **WP ID** | `WP-07` *(consolidates prior `WP-07` + single-pass `WP-09` + `WP-11` integration)* |
| **GitHub Issue Title** | `feat(final): parsimony-aware final selection, holdout, single-pass SHAP/error analysis and IEEE report` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `feat/wp07-final-diagnostics-report` |
| **Owner** | Ömer Türk |
| **PR Reviewer** | Ali Mert Kaya & Kerem Kayabaş |
| **Phase / Milestone** | `M2` (Final Solution & Ninova Submission) |
| **Deadline** | **2026-12-22 23:59** *(Ninova PDF + code zip + Kaggle hard cutoff)* |
| **Blocked By** | `WP-04`, `WP-06`, `WP-08` *(and `WP-03` DONE)* |
| **Blocks** | – *(Dec 30 demo & presentation will be planned separately after Dec 22)* |
| **Labels** | `modeling`, `analysis`, `report`, `final`, `submission` |

---

## 1. Objective & Scientific Context

This closing WP executes the end-of-pipeline steps **once**, with zero redundant passes:
1. Choose the final model on dev OOF using a **parsimony-aware rule** (prefer the best single pruned model unless ensembling yields a meaningful gain).
2. Score the sealed 20% holdout **exactly once**, refit on all 262,075 labelled users, and submit to Kaggle before `22.12 23:59`.
3. Run **single-pass** SHAP interpretability, calibration, segment error analysis, and prevalence-adjusted metrics directly on the final chosen spec (fulfilling course guideline §7 and proposal commitments without running two separate diagnostic passes).
4. Integrate and compile the **3–4 page IEEE final report** and upload **PDF + clean code zip** to Ninova before **`2026-12-22 23:59`**.

## 2. Scope

### In Scope
1. **Model Ladder & Parsimony-Aware Final Selection:**
   - Verify **both** `_oof.parquet` and `_test.parquet` exist for pruned `lgbm` (`WP-02`), `xgb`/`cat` (`WP-04`), and `rf`/`logreg_l2`/`logreg_l1` (`WP-06`).
   - Run `python -m src.phase4 blend` over pruned `lgbm`, `xgb`, `cat`, and `rf` (checking both rank averaging and logit/LR stacking).
   - **Pre-specified parsimony rule:** select the **best single pruned model** unless a blend passes **both**:
     - 15-fold paired test vs. the best single pruned model (`mean Δ > 0`, `t > 2`, `≥ 11/15` positive folds); **and**
     - Practically meaningful gain (**`mean Δ ≥ 0.0005`**) justifying added complexity, runtime, multi-env dependencies (`.venv-cb`), and — for rank averaging — loss of probability calibration.
   - Save decision to `configs/final_spec.json`.
2. **One-Time Sealed Holdout & Kaggle Submission:**
   - Wait until **all three members** post `"approve holdout"` in the issue.
   - Run `python -m src.final holdout --spec configs/final_spec.json` **once** (never `--force`).
   - Run `python -m src.final fullfit --spec configs/final_spec.json --out models/final_test.parquet` → write & validate `submissions/final_<exp>.csv` (200,000 rows, exact `sample_submission.csv` order, no NaNs, `[0, 1]`).
   - Upload to Kaggle before **22.12 23:59** (mind 3/day limit); select final 2 submissions (chosen spec + best single pruned model fallback); update `PROJECT_STATE.md`.
3. **Single-Pass SHAP, Calibration & Error Analysis (`src/diagnose.py` + `notebooks/06_error_analysis.ipynb`):**
   - Extend `src/diagnose.py` cleanly to: (a) save **300-dpi** figures, (b) export **all-feature SHAP rankings** (not only top-20) to cross-check `WP-02` pruning and measure cross-model agreement (LGBM SHAP vs. XGB/Cat gain vs. LR standardized coefficients), and (c) compute **Brier score + reliability curve** (`err_calibration.png`) on dev OOF.
   - Run `python -m src.phase4 diagnose` **once** on the final chosen spec (never on holdout).
   - Document in `notebooks/06_error_analysis.ipynb`: top drivers & directions, `FN_1000` (missed buyers) & `FP_1000` (high-scored non-buyers) profiles, 7-segment AUC progression (`B4 → Reg. LR → RF → Pruned LGBM → Final`), EM prior `π̂ ≈ 0.058` prevalence-adjusted AP / P@5/10% / R@5/10% / Lift@5/10%, calibration, and explicit **limitations** (day granularity, 11.11 Singles' Day shift, funnel logging gaps & H1 `buy` doubling, negative downsampling).
4. **Final 3–4 Page IEEE Report & Ninova Upload:**
   - Integrate Ömer's sections (`intro`, `data`, `validation`, `baselines`, `models_rf`, `results`, `error_analysis`, `final_solution`, `conclusion`) with Ali Mert's sections (`related_work`, `preprocessing`, `features`, `models_lgbm`, `models_xgb`, `models_cat`) and any BibTeX entries into `report/final/main.tex` & `refs.bib`.
   - Fill all placeholders: team **`Datam Tatatatam`**, full names, student IDs, Kaggle team, GitHub URL.
   - Collect **mandatory public AI interaction-history hyperlinks for all 3 members** in `report/sections/acknowledgment.tex` (Kerem's sole report input per course Sec. 11).
   - Cross-check every table number against `experiments/log.csv`, `reports/*.json`, and `reports/feature_selection.json`; confirm **every citation is a real peer-reviewed publication** (zero fabricated references).
   - Compile clean **3–4 body-page PDF** (excl. references & appendices), build clean code zip per root `README.md` checklist (exclude `data/raw/`, `.venv*`, `models/`, `submissions/*.csv`, `*.zip`, `.git/`), and upload **both** to Ninova before **`2026-12-22 23:59`**.

### Out of Scope
- Any new feature, re-tuning, or post-holdout tweaking (report holdout − CV honestly).
- Demo sample dataset, `run_all.py --sample`, and Dec 30 slides (planned separately after Dec 22).

## 3. Technical Specifications & Deliverables

1. After `WP-04`, `WP-06`, and `WP-08` merge, `git pull origin main` and verify all `_oof.parquet` & `_test.parquet` handoffs are present.
2. Run `python -m src.phase4 blend`, apply the parsimony rule, build the full ladder table (`Rule → Reg. LR → RF-base → RF-pruned → LGBM/XGB/Cat-pruned → Blend` + `LGBM-173` pre-pruning ref), write `configs/final_spec.json`, and post it in the issue.
3. Wait for all 3 `"approve holdout"` comments → run `src/final.py holdout` once → `src/final.py fullfit` → validate & upload Kaggle submission → update `PROJECT_STATE.md`.
4. Extend `src/diagnose.py` (300 dpi, full SHAP export, Brier/reliability curve), run `python -m src.phase4 diagnose` once, and execute `notebooks/06_error_analysis.ipynb` top-to-bottom.
5. Finalize `report/sections/{results,error_analysis,final_solution,conclusion}.tex`, merge Ali Mert's sections + all 3 AI chat links, audit numbers & citations, compile `report/final/main.pdf` (3–4 body pages), and upload PDF + clean code zip to Ninova before **2026-12-22 23:59**.

## 4. Anti-Leakage & Scientific Integrity Rules

- Holdout is scored **once**, strictly via `src/final.py`, only after recorded 3-member approval.
- Blend weights, SHAP, calibration, `π̂`, and error profiles use **dev users only** (`π̂` is reporting-only, never a feature).
- Full refit uses fixed rounds (`mean CV best iteration × 1.1`). Public LB is strictly a consistency check.
- Zero unedited AI prose; all 3 members' public AI chat URLs included; zero fabricated citations.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `configs/final_spec.json`, `reports/A_d_p4_blend.json`, `reports/final_*.json`, `PROJECT_STATE.md` | no (owned) |
| `src/diagnose.py`, `reports/diagnostics.json`, `reports/figures/{shap,err}_*.png`, `notebooks/06_error_analysis.ipynb` | no (owned) |
| `report/final/{main.tex,main.pdf,refs.bib,figures/}`, `report/sections/{results,error_analysis,final_solution,conclusion}.tex` | no (owned) |
| `report/sections/acknowledgment.tex` (Ömer's line + Kerem's mandatory AI link) | shared |
| `experiments/phase4_state.json` (`blend`), `experiments/log.csv`, `experiments/holdout_used.json` | shared |
| `submissions/*.csv`, `models/final_test.parquet` | git-ignored; attach final CSV to issue |

## 6. Definition of Done & Verification Checklist

- [ ] Full model ladder table + parsimony-aware single-vs-blend decision logged with paired stats and complexity/calibration trade-off.
- [ ] All 3 `"approve holdout"` comments recorded **before** `src/final.py holdout`; `experiments/holdout_used.json` shows exactly 1 run.
- [ ] Submission CSV validated (200,000 rows, exact `sample_submission.csv` order, `[0, 1]`) and selected on Kaggle **before 22.12 23:59**.
- [ ] Single-pass `diagnose` completed (300-dpi `shap_summary.png`, `err_calibration.png`, full-feature cross-model rankings, `FN_1000`/`FP_1000`, 7-segment table, `π̂` metrics) and `notebooks/06_error_analysis.ipynb` runs top-to-bottom.
- [ ] Final IEEE PDF compiles cleanly at **3–4 body pages**, all numbers verified by a second member, all citations verified real peer-reviewed, all placeholders & 3 public AI chat links filled.
- [ ] PDF + clean code zip uploaded to Ninova before **2026-12-22 23:59**.
- [ ] `pytest -q` passes; reviewed and approved by Ali Mert Kaya and Kerem Kayabaş before merging to `main`.
