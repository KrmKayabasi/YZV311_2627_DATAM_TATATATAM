# WP-11: Final Report (IEEE Conference, 3–4 Pages)

| Field | Value |
|---|---|
| **WP ID** | `WP-11` |
| **GitHub Issue Title** | `docs(report): final IEEE report justifying preprocessing, feature pruning, model ladder and error analysis` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `docs/wp11-final-report` (skeleton) · then one branch per author: `docs/wp11-<name>` |
| **Owner** | Ömer Türk (lead and integration) |
| **PR Reviewer** | Kerem Kayabaş & Ali Mert Kaya |
| **Phase / Milestone** | `M2` (Final Solution) |
| **Deadline** | Skeleton **2026-12-20** · sections **2026-12-21** · integration & PDF **2026-12-22** · Ninova **2026-12-22 23:59** |
| **Blocked By** | Skeleton: `WP-08` · Content: `WP-03` (DONE), `WP-02`, `WP-07`, `WP-09` |
| **Blocks** | `WP-12` |
| **Labels** | `report`, `docs` |

---

## 1. Objective & Scientific Context

The final report is **20%** of the grade and must fit into **3–4 pages** (IEEE Conference template, excluding references and appendices). Every choice in our pipeline — cleaning, leakage firewall, **feature reduction (`173 → K*`)**, model-complexity ladder, tuning budgets, calibration, error analysis, and final selection — must be explicitly justified with controlled experimental evidence, directly addressing interim progress feedback and course grading criteria.

## 2. Scope

### In Scope
- Skeleton in `report/final/`: `main.tex` (`\input`ting section files), shared `refs.bib`, and `figures/`.
- Per-author section ownership (each author edits **only** their own files to prevent merge conflicts):

| Section file | Author | Focus & Evidence |
|---|---|---|
| `intro.tex`, `data.tex` | Ömer | Problem framing, dataset card, `WP-08` early-EDA reconciliation |
| `related_work.tex` | Ali Mert | Related work connected directly to our methodology (not a paper list) |
| `preprocessing.tex` | Ali Mert | Full section: cleaning from `WP-03` (`report/notes/data_preparation.md`: H1 buy doubling, PQ `UInt8`, SHA-256 read-only raw guard) + pipeline/leakage firewall |
| `features.tex` | Ali Mert | RQ1/RQ2/RQ3 **+ dedicated "Feature Selection & Dimensionality Reduction (`173 → K*`)" subsection** (`WP-02`) with `feature_pruning_curve.png` and drop-rationale counts |
| `validation.tex`, `baselines.tex` | Ömer | Sealed holdout, dev inner-ES CV, 15-fold paired test, downsampling & `π̂` prevalence adjustment; rule baselines (`A_base1/2`) & pre-protocol context |
| `models_lgbm.tex`, `models_xgb.tex`, `models_cat.tex` | Ali Mert | LightGBM (`WP-01` 173-feat ref vs. `WP-02` pruned); rationale for XGBoost/CatBoost, search spaces, default-vs-tuned gains, runtime, pruning generalization, `--catid` retirement, corrected CatBoost trial count (15 interim → 57 archived 173-feat → 20 pruned) |
| `models_rf.tex` | Ömer | Model-complexity ladder (`Rule → Reg. LR L2/L1 → RF-base → RF-pruned → GBDTs`), L1/L2 agreement with `WP-02` pruning |
| `results.tex`, `error_analysis.tex` | Ömer (`WP-09`) | Dev CV ± std, paired stats, single holdout score, LB sanity check, `π̂` metrics, Brier/reliability calibration, cross-model SHAP agreement, FN/FP profiles, limitations |
| `final_solution.tex`, `conclusion.tex` | Ömer (`WP-07`) | Parsimony & evidence-based final choice (accuracy, simplicity, calibration, reproducibility), takeaways, future work |
| `acknowledgment.tex` | Ali Mert & Ömer *(+ Kerem's mandatory AI link)* | **Mandatory AI-use disclosure + public interaction-history URLs for all 3 members** (Kerem provides only his 1-line link per course Sec. 11) |

- Fill ALL placeholders: team **`Datam Tatatatam`**, full names, student IDs, Kaggle team name, GitHub repository URL.

### Out of Scope
- New experiments. If any number is missing, ask the WP owner — never estimate or interpolate.

## 3. Technical Specifications & Deliverables

1. **Skeleton (20.12):** start from `report/interim/main.tex` (moved from `reports/interim_report/` by `WP-08`). Split into `report/sections/*.tex` keeping interim text as initial drafts. Push and notify authors.
2. Each author edits only their assigned file(s) on their own branch (`docs/wp11-<name>`), sending any new BibTeX entries in the PR description for Ömer to add to `refs.bib`.
3. **Number audit:** every table/text number must trace directly to `experiments/log.csv`, `reports/*.json`, `reports/feature_selection.json`, or `PROJECT_STATE.md`. Explicitly correct the CatBoost trial count (interim text said 20; actual: 15 at interim → 57 archived 173-feat → 20 pruned).
4. **Integration (Ömer, 22.12):** compile PDF, trim to **3–4 body pages**, verify consistent terminology and IEEE citation style, and **verify every single citation is a real, peer-reviewed publication** (no fabricated references).
5. **Ninova upload (Ömer, 22.12 before 23:59):** compiled final PDF + clean code zip built per Ali Mert's `WP-10` checklist.

## 4. Anti-Leakage & Scientific Integrity Rules

- Mandatory AI-use statement with **publicly accessible interaction-history hyperlinks for all three members**.
- Zero unedited AI-generated prose; every author revises and owns their section.
- Final model justified by dev CV, parsimony, calibration, and single holdout — public LB cited only as a sanity check.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `report/final/main.tex`, `report/final/refs.bib`, `report/final/figures/` | Ömer only |
| `report/sections/<file>.tex` | assigned author in table above |

## 6. Definition of Done & Verification Checklist

- [ ] PDF compiles cleanly at **3–4 pages** (excluding references and appendices).
- [ ] All guideline §7 sections present, incl. dedicated Feature Selection (`173 → K*`) subsection and model-complexity ladder.
- [ ] Every table number cross-checked against `experiments/log.csv` / `reports/*.json` by a second team member.
- [ ] Every citation verified as a real peer-reviewed publication.
- [ ] `acknowledgment.tex` contains team placeholders filled + public AI chat URLs of all 3 members.
- [ ] Uploaded to Ninova (PDF + code zip) before **22.12 23:59**.
- [ ] Reviewed and approved by Kerem Kayabaş and Ali Mert Kaya.
