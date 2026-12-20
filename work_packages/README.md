# Work Packages: Index, Order & Merge Rules

_Replanned **2026-12-20** from `main` @ `1cf770a` (with `WP-03` and `WP-01` merged) to address interim feedback requesting **feature-count reduction** and to align the remaining work with **justified Data Mining best practices** rather than leaderboard-driven expansion._

Every work package (WP) is one GitHub issue, one branch, and one PR. Open the issue with the **GitHub Issue Title** from the WP file, then create the **Suggested Branch** from an up-to-date `main`.

## Milestones
| Milestone | Window | Goal |
|---|---|---|
| `M1` Pruning & Models | 20.12 – 21.12 | Repo hygiene (`WP-08`), compact feature freeze (`WP-02`), justified model ladder on pruned set (`WP-04/05/06`) |
| `M2` Final Solution | 21.12 – 22.12 | Parsimony-aware final selection & holdout (`WP-07`), SHAP/calibration/error analysis (`WP-09`), runner & sample (`WP-10`), IEEE report & Ninova upload (**22.12 23:59**) |
| `M3` Demo & Presentation | 23.12 – 30.12 | Slides on Ninova (**28.12**), rehearsal (**29.12**), mandatory in-class demo & presentation (**30.12**) |

## Overview
| WP | Title | Status | Owner | Reviewers | Deadline | Blocked by | Blocks |
|---|---|---|---|---|---|---|---|
| [WP-01](WP-01-lgbm-tuning.md) | LightGBM tuning & 3-seed confirmation (173-feat ref) | **DONE** (`1cf770a`, PR #29) | Kerem | Ali Mert, Ömer | 13.12 | – | WP-02 |
| [WP-02](WP-02-feature-selection-freeze.md) | **Feature selection, pruning (173 → K\*) & freeze** | Open | Ali Mert | Ömer, Kerem | 20.12 | WP-01 (done) | WP-04, WP-05, WP-06, WP-09 (p1) |
| [WP-03](WP-03-preprocessing-reconcile.md) | Reconcile `preprocessing` branch into `src/clean.py` | **DONE** (`8eef544`, PR #28) | Ali Mert | Kerem, Ömer | 12.12 | – | WP-11 |
| [WP-04](WP-04-xgboost.md) | XGBoost default vs. tuned (25 trials, pruned set) | Open | Ali Mert | Kerem, Ömer | 21.12 | WP-02 | WP-07 |
| [WP-05](WP-05-catboost.md) | CatBoost default vs. tuned (20 trials, pruned; `catid` retired) | Open | Ali Mert | Kerem, Ömer | 21.12 | WP-02 | WP-07 |
| [WP-06](WP-06-random-forest.md) | Regularized LR (L2/L1) & Random Forest (pruned vs. base) | Open | Ömer | Kerem, Ali Mert | 21.12 | WP-02 | WP-07 |
| [WP-07](WP-07-blend-holdout-submission.md) | Parsimony-aware final choice, holdout, refit & submission | Open | Ömer | Ali Mert, Kerem | 21–22.12 (12:00) | WP-04, WP-05, WP-06 | WP-09 (p2), WP-10, WP-11 |
| [WP-08](WP-08-repo-hygiene.md) | Archive early notebook, remove CSV, align interim path | Open | Ömer | Kerem, Ali Mert | 20.12 | – | WP-10, WP-11 (skeleton) |
| [WP-09](WP-09-shap-error-analysis.md) | SHAP cross-model ranking, calibration & error analysis | Open | Ömer | Kerem, Ali Mert | p1: 21.12 · p2: 22.12 | p1: WP-02 · p2: WP-07 | WP-11 |
| [WP-10](WP-10-runner-demo-sample.md) | End-to-end runner, README, Ninova zip & sample dataset | Open | Ali Mert | Ömer, Kerem | 22.12 | WP-07, WP-08 | WP-12 |
| [WP-11](WP-11-final-report.md) | Final report (IEEE, 3–4 pages) | Open | Ömer (lead) | all | skel 20.12 · final 22.12 (23:59) | skel: WP-08 · body: WP-02/03/07/09 | WP-12 |
| [WP-12](WP-12-presentation-demo.md) | Presentation (5 min) & demo rehearsal | Open | Ali Mert (lead) | all | slides 28.12 · demo 30.12 | WP-10, WP-11 | – |

> **Workload & Commit Balance (2026-12-20):** On `main` (`1cf770a`), non-merge commit counts are Kerem **13** (Phases 1–3 + `WP-01`), Ali Mert **2** (`WP-03`), and Ömer **1**. Because many remaining WPs close in 1–2 commits, **Kerem is assigned 0 open WPs** and the **10 open WPs are split 5–5**:
> - **Ali Mert (5 open WPs):** `WP-02`, `WP-04`, `WP-05`, `WP-10`, `WP-12`
> - **Ömer (5 open WPs):** `WP-06`, `WP-07`, `WP-08`, `WP-09`, `WP-11`
> - **Kerem (0 open WPs):** PR reviews, `WP-07` 3-member holdout sign-off, mandatory 1-line public AI chat link in `acknowledgment.tex` (course Sec. 11), and mandatory Dec 30 demo Q&A covering his completed Phases 1–3 & `WP-01`.

## Key Changes in the 2026-12-20 Replan
- **Retired expansion:** `WP-02` no longer re-screens the 10 rejected Phase 3/3b families (176–300+ features) and `WP-05` retires `--catid` and stops extending the plateaued 57-trial 173-feature `cat.db`.
- **Added principled reduction:** `WP-02` runs a 4-stage leak-free pruning pipeline (`src/select.py`: H1 artifact/duplicate removal, Spearman `|ρ| ≥ 0.95` clustering, OOF permutation/SHAP + null importance + `p_svd*` ablation, Top-K non-inferiority curve) to freeze a compact **~35–60 feature set** in `experiments/phase3_state.json["drop"]`.
- **Closed methodological gaps:** `WP-06` adds dev-only L2/L1 Regularized Logistic Regression; `WP-04/05` add default-vs-tuned baselines and optional full-173 pruning generalization checks; `WP-07` applies a parsimony-aware single-vs-blend rule; `WP-09` adds 300-dpi full-feature SHAP rankings, cross-model agreement, and Brier/reliability calibration plots.
- **Fixed operational bugs:** handoff now requires **both** `_oof.parquet` and `_test.parquet` (needed by `src/phase4.py::blend()` and `src/diagnose.py`); `WP-08` moves `reports/interim_report/` → `report/interim/`; `WP-05` corrects the stale `cat.db` trial count (15 → 57 already on `main`); broken `docs/work_packages/` and `GOREVLER.md` links fixed.

## Dependency graph
```mermaid
graph LR
  WP01["WP-01 LGBM 173 (DONE)"] --> WP02["WP-02 prune & freeze"]
  WP03["WP-03 clean.py (DONE)"] --> WP11["WP-11 final report"]
  WP02 --> WP04["WP-04 XGB pruned"]
  WP02 --> WP05["WP-05 Cat pruned"]
  WP02 --> WP06["WP-06 LR + RF pruned"]
  WP02 --> WP09["WP-09 SHAP/calib/errors"]
  WP04 --> WP07["WP-07 final choice & holdout"]
  WP05 --> WP07
  WP06 --> WP07
  WP07 --> WP09
  WP07 --> WP10["WP-10 runner & sample"]
  WP08["WP-08 hygiene"] --> WP10
  WP08 --> WP11
  WP07 --> WP11
  WP09 --> WP11
  WP10 --> WP12["WP-12 slides & demo"]
  WP11 --> WP12
```

**What starts today (20.12) in parallel, with no conflicts:**
- **Ali Mert:** `WP-02` (refresh `_leak_ok/` via `pytest -q`, implement `src/select.py` + `logreg` factory + `phase4.py` fixes, freeze compact `drop` list & `A_d_p4_lgbm_pruned_3s`).
- **Ömer:** `WP-08` (archive root notebook, remove `raw_train_features.csv`, `git mv reports/interim_report report/interim`) + `WP-11` report skeleton.
- **Kerem:** No implementation tasks (PR review & `WP-07` holdout sign-off only).

*(Unlike the previous plan, do **not** run tuning steps for `WP-04/05/06` before `WP-02` freezes the pruned feature set.)*

## File ownership (how we avoid merge conflicts)
| File / folder | Owner WP | Rule |
|---|---|---|
| `src/select.py`, `src/models.py`, `src/phase4.py`, `src/feature_dictionary.py`, `experiments/phase3_state.json` | Ali Mert (`WP-02`) | Others do not edit these. Open a tiny issue/PR to Ali Mert if a bug is found. |
| `src/tune.py`, `src/final.py`, `src/train.py` | Shared (read-only) | Bug fixes via a tiny PR if needed. |
| `src/clean.py`, `notebooks/00_cleaning.ipynb`, `report/notes/data_preparation.md` | Ali Mert (`WP-03`, done) | – |
| `src/diagnose.py`, `notebooks/06_error_analysis.ipynb`, `reports/diagnostics.json`, `reports/figures/shap_*`, `reports/figures/err_*` | Ömer (`WP-09`) | – |
| `experiments/optuna/<study>.db`, `reports/tuning/<study>.json` | the model's WP | One file per study (`xgb_pruned`, `cat_pruned`, `rf_pruned`). |
| `models/<exp>_oof.parquet`, `models/<exp>_test.parquet` of each final model | the model's WP | `models/` is git-ignored: force-add (`git add -f`) **BOTH** `_oof.parquet` and `_test.parquet` of final runs so `WP-07` (`blend()`) and `WP-09` (`diagnose.py`) work on every machine. |
| `experiments/log.csv` | shared, **append-only** | On merge conflict, keep both sides' rows. Never edit or delete an existing row. |
| `experiments/phase4_state.json` | shared | Holds one key per model (`lgbm`, `xgb`, `cat`, `rf`, `logreg_l2`, `logreg_l1`, `blend`). Pull right before, push right after; keep all keys on conflict. |
| `configs/final_spec.json`, `reports/A_d_p4_blend.json`, `reports/final_*.json`, `PROJECT_STATE.md` | Ömer (`WP-07`) | Members put results in PR descriptions; Ömer integrates on merge. |
| `README.md`, `run_all.py`, `scripts/make_sample.py`, `data/sample/**` | Ali Mert (`WP-10`) | – |
| `report/` (final LaTeX + Ninova upload) | Ömer (`WP-11`) | Each author edits only their assigned `report/sections/*.tex` file. |
| `work_packages/**` | shared (planning docs) | Update via PR when scope or schedule changes. |
| `data/raw/**` | nobody | **Never written by any code or commit.** |
| holdout users (`holdout_val`) | Ömer (`WP-07`) | Only `src/final.py holdout`, **once**, after all three members approve in the `WP-07` issue. |

## PR rules
1. Branch from an up-to-date `main`. Rebase or merge `main` again before opening the PR.
2. Before every push, **`pytest -q` must pass** (this also refreshes `data/features/_leak_ok/` stamps whenever `src/io.py` or `src/features/common.py` changes).
3. Every PR description includes: WP id, `exp_id`s added to `experiments/log.csv`, **methodological justification** (why each step/hyperparameter/drop was chosen), headline numbers (3-seed mean OOF AUC, paired Δ, t, positive folds, feature count), and runtime.
4. Both reviewers named in the WP approve before merge. Squash merge is not allowed (individual commits are graded as GitHub activity).
5. Do not commit `data/interim/`, `data/features/`, `models/` (except explicitly force-added final `_{oof,test}.parquet` handoffs), `.venv*`, or any `*.zip`.
