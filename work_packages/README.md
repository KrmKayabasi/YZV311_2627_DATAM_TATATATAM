# Work Packages: Index, Order & Merge Rules

_Simplified **2026-12-20** from `main` @ `1cf770a` (with `WP-03` and `WP-01` merged): **5 open WPs** covering the **2026-12-22 23:59** Ninova & Kaggle deadline, focused on **feature reduction (`173 → K*`)**, **justified Data Mining best practices**, and **balanced ownership**._

> **Post-Dec-22 scope (deferred):** The **Dec 30** in-class demo & presentation (small sample dataset, `run_all.py --sample`, and 5-minute slide deck) are intentionally excluded here and will be planned separately after **2026-12-22**.

Every work package (WP) is one GitHub issue, one branch, and one PR. Open the issue with the **GitHub Issue Title** from the WP file, then create the **Suggested Branch** from an up-to-date `main`.

## Milestones
| Milestone | Window | Goal |
|---|---|---|
| `M1` Pruning, Hygiene & Models | 20.12 – 21.12 | Feature pruning freeze (`WP-02`), hygiene + `README.md` + report skeleton (`WP-08`), GBDTs (`WP-04`) and LR + RF (`WP-06`) on pruned set |
| `M2` Final Solution & Report | 21.12 – 22.12 (23:59) | Parsimony-aware final choice, single holdout, Kaggle submission, single-pass SHAP/calibration/error analysis, final 3–4 page IEEE PDF + clean code zip on Ninova (`WP-07`) |

## Overview (All 7 WPs Done)
| WP | Title | Status | Owner | Reviewers | Deadline | Blocked by | Blocks |
|---|---|---|---|---|---|---|---|
| [WP-01](WP-01-lgbm-tuning.md) | LightGBM tuning & 3-seed confirmation (173-feat ref) | **DONE** (`1cf770a`, PR #29) | Kerem | Ali Mert, Ömer | 13.12 | – | WP-02 |
| [WP-02](WP-02-feature-selection-freeze.md) | **Feature selection, pruning (`173 → K*`) & freeze** | **DONE** (PR #33) | Ali Mert | Ömer, Kerem | 20.12 | WP-01 (done) | WP-04, WP-06 |
| [WP-03](WP-03-preprocessing-reconcile.md) | Reconcile `preprocessing` branch into `src/clean.py` | **DONE** (`8eef544`, PR #28) | Ali Mert | Kerem, Ömer | 12.12 | – | WP-07 |
| [WP-04](WP-04-xgboost-catboost.md) | XGBoost & CatBoost on pruned set *(+ Ali Mert report sections)* | **DONE** (PR #34) | Ali Mert | Ömer, Kerem | 21.12 | WP-02 *(sections: WP-08)* | WP-07 |
| [WP-06](WP-06-random-forest.md) | Regularized LR (L2/L1) & Random Forest (pruned vs. base) | **DONE** (PR #35) | Ömer | Ali Mert, Kerem | 21.12 | WP-02 | WP-07 |
| [WP-07](WP-07-final-diagnostics-report.md) | Final choice, holdout, single-pass SHAP/errors & IEEE report | **DONE** (PR #36, follow-up #37) | Ömer | Ali Mert, Kerem | **22.12 23:59** | WP-04, WP-06, WP-08 | – |
| [WP-08](WP-08-repo-hygiene.md) | Repo hygiene, reproduction `README.md` & report skeleton | **DONE** (PR #32) | Ömer | Ali Mert, Kerem | 20.12 | – | WP-04 *(sections)*, WP-07 |

> **Workload & Commit Balance (2026-12-20):** On `main` (`1cf770a`), non-merge commits are Kerem **13** (Phases 1–3 + `WP-01`), Ali Mert **2** (`WP-03`), and Ömer **1**. To keep total contribution balanced:
> - **Kerem (0 open WPs):** PR reviews, `WP-07` 3-member `"approve holdout"` sign-off, mandatory 1-line public AI chat link in `acknowledgment.tex` (course Sec. 11), and Dec 30 demo Q&A covering his completed Phases 1–3 & `WP-01`.
> - **Ali Mert (2 open WPs, heavy ML + 6 report sections):** `WP-02` (pruning pipeline + `logreg` factory + `A_d_p4_lgbm_pruned_3s`) and `WP-04` (XGBoost + CatBoost default/tuned/3-seed + 6 `.tex` sections).
> - **Ömer (3 open WPs, hygiene + LR/RF + closing pipeline):** `WP-08` (hygiene, `README.md`, LaTeX skeleton), `WP-06` (L2/L1 LR + RF + early `.tex` sections), and `WP-07` (final choice, holdout, Kaggle, single-pass SHAP/calibration/errors, IEEE PDF + Ninova upload).

## Summary of Consolidations & Fixes (vs. Original Plan)
- **Feature reduction, not expansion:** `WP-02` replaces the old rejected-family re-test with a 4-stage pruning pipeline (`src/select.py`: H1 artifact/duplicate filter, Spearman `|ρ| ≥ 0.95` clusters, OOF permutation/SHAP + null importance + `p_svd*` ablation, Top-K non-inferiority curve → freeze **~35–60 feats** in `phase3_state.json["drop"]`).
- **Consolidated 10 → 5 open WPs:** prior `WP-04` + `WP-05` merged into **`WP-04`** (XGBoost + CatBoost; `--catid` retired, archived 57-trial `cat.db` not extended); prior `WP-07` + single-pass `WP-09` + final `WP-11` merged into **`WP-07`**; prior `WP-08` + `README.md` (from `WP-10`) + report skeleton (from `WP-11`) merged into **`WP-08`**. Sample demo runner (`WP-10`) and slides (`WP-12`) are deferred until after Dec 22.
- **Operational fixes:** handoff requires **both** `_oof.parquet` and `_test.parquet` (for `blend()` and `diagnose.py`); `WP-08` moves `reports/interim_report/` → `report/interim/`; `WP-04` documents the actual 57-trial `cat.db` on `main` (not 15); stale `_leak_ok/` stamps reminder after `WP-03`'s `src/io.py` change; broken legacy references removed.

## Dependency Graph
```mermaid
graph LR
  WP01["WP-01 LGBM 173 (DONE)"] --> WP02["WP-02 prune & freeze"]
  WP03["WP-03 clean.py (DONE)"] --> WP07["WP-07 final, holdout, SHAP & report"]
  WP02 --> WP04["WP-04 XGB + Cat pruned"]
  WP02 --> WP06["WP-06 LR + RF pruned"]
  WP08["WP-08 hygiene, README & skeleton"] -.->|sections| WP04
  WP08 --> WP07
  WP04 --> WP07
  WP06 --> WP07
```

**What starts today (20.12) in parallel, with no conflicts:**
- **Ali Mert:** `WP-02` (refresh `_leak_ok/` via `pytest -q`, implement `src/select.py` + `logreg` factory + `phase4.py` fixes, freeze compact `drop` list & `A_d_p4_lgbm_pruned_3s`).
- **Ömer:** `WP-08` (archive root notebook, remove `raw_train_features.csv`, `git mv reports/interim_report report/interim`, write root `README.md`, build `report/final/` & `report/sections/*.tex` skeleton).
- **Kerem:** No implementation tasks (PR reviews & `WP-07` holdout sign-off only).

## File Ownership (Conflict Avoidance)
| File / folder | Owner WP | Rule |
|---|---|---|
| `src/select.py`, `src/models.py`, `src/phase4.py`, `src/feature_dictionary.py`, `experiments/phase3_state.json` | Ali Mert (`WP-02`) | Others do not edit; open a tiny issue/PR if a bug is found. |
| `src/tune.py`, `src/final.py`, `src/train.py` | Shared (read-only) | Bug fixes via tiny PR if needed. |
| `src/clean.py`, `notebooks/00_cleaning.ipynb`, `report/notes/data_preparation.md` | Ali Mert (`WP-03`, done) | – |
| `src/diagnose.py`, `notebooks/06_error_analysis.ipynb`, `reports/diagnostics.json`, `reports/figures/{shap,err}_*.png` | Ömer (`WP-07`) | – |
| `experiments/optuna/<study>.db`, `reports/tuning/<study>.json` | Model's WP | One file per study (`xgb_pruned`, `cat_pruned`, `rf_pruned`). |
| `models/<exp>_oof.parquet`, `models/<exp>_test.parquet` | Model's WP | `models/` is git-ignored: force-add (`git add -f`) **BOTH** `_oof.parquet` and `_test.parquet` of final runs. |
| `experiments/log.csv` | Shared, **append-only** | On conflict, keep both sides' rows. Never edit or delete existing rows. |
| `experiments/phase4_state.json` | Shared | One key per model (`lgbm`, `xgb`, `cat`, `rf`, `logreg_l2`, `logreg_l1`, `blend`). Pull before, push right after; keep all keys on conflict. |
| `configs/final_spec.json`, `reports/A_d_p4_blend.json`, `reports/final_*.json`, `PROJECT_STATE.md`, `holdout_val` | Ömer (`WP-07`) | Holdout scored **once** only after all 3 `"approve holdout"` comments. |
| `README.md`, `notebooks/archive/`, `report/interim/`, `report/notes/early_eda.md`, `.gitignore` | Ömer (`WP-08`) | – |
| `report/final/` & `report/sections/*.tex` | Ömer (`WP-07` lead) | Ali Mert owns `related_work`, `preprocessing`, `features`, `models_{lgbm,xgb,cat}`; Ömer owns the rest; all 3 provide their `acknowledgment.tex` AI chat link. |
| `work_packages/**` | Shared (planning docs) | Update via PR when scope or schedule changes. |
| `data/raw/**` | Nobody | **Never written by any code or commit.** |

## PR Rules
1. Branch from an up-to-date `main`. Rebase or merge `main` before opening a PR.
2. Before every push, **`pytest -q` must pass** (refreshes `data/features/_leak_ok/` stamps after `src/io.py` / `src/features/common.py` changes).
3. Every PR description lists: WP id, `exp_id`s added to `experiments/log.csv`, **methodological justification** (why each step/hyperparameter/drop was chosen), headline numbers (3-seed mean OOF AUC, paired Δ, t, positive folds, feature count), and runtime.
4. Both reviewers approve before merge. Squash merge is not allowed (individual commits count as GitHub activity).
5. Do not commit `data/interim/`, `data/features/`, `models/` (except explicitly force-added final `_{oof,test}.parquet` handoffs), `.venv*`, or any `*.zip`.
