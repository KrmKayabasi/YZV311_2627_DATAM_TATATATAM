# WP-08: Repository Hygiene, Reproduction README & Report Skeleton

| Field | Value |
|---|---|
| **WP ID** | `WP-08` |
| **GitHub Issue Title** | `chore(repo): archive early notebook, align interim report path, add README and report skeleton` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `chore/wp08-repo-hygiene` |
| **Owner** | Ömer Türk |
| **PR Reviewer** | Ali Mert Kaya & Kerem Kayabaş |
| **Phase / Milestone** | `M1` (Pruning & Parallel Prep) |
| **Deadline** | **2026-12-20** *(parallel with `WP-02` — zero blockers)* |
| **Blocked By** | None |
| **Blocks** | `WP-04` (report sections), `WP-07` |
| **Labels** | `cleanup`, `docs` |

---

## 1. Objective & Scientific Context

This WP consolidates repository cleanup, the reproduction `README.md` required for the Dec 22 Ninova code submission, and the IEEE LaTeX report skeleton into one blocker-free task that runs in parallel with `WP-02`:
- The repo root still holds early exploratory leftovers (`feature_engineering_analysis.ipynb`, 45 MB `raw_train_features.csv`).
- Commit `12108f6` placed the interim report at **`reports/interim_report/`**, whereas the final report structure uses **`report/interim/`**.
- Both team members need the split `report/sections/*.tex` skeleton early so they can draft sections in parallel with zero merge conflicts.

*(Demo sample data and `run_all.py --sample` for the Dec 30 presentation are intentionally deferred until after the Dec 22 deadline.)*

## 2. Scope

### In Scope
- Compare `feature_engineering_analysis.ipynb` against `PROJECT_STATE.md` / `reports/eda_stats.json` → `report/notes/early_eda.md`.
- Move `feature_engineering_analysis.ipynb` to `notebooks/archive/` with a status header cell, and `git rm raw_train_features.csv`.
- Reconcile interim report path: **`git mv reports/interim_report report/interim`** (contains `main.tex`, `main.pdf`, `figures/`).
- Update `.gitignore` to cover local leftovers (`data/*.csv` at the `data/` root, `preprocessing/`).
- Add a clean root **`README.md`** for the Dec 22 Ninova code submission:
  - project summary, macOS/Windows venv setup (noting optional `.venv-cb` for CatBoost),
  - exact reproduction commands (`build_interim`, `build_dedup`, `pytest -q`, `src.select`, `src.phase4`, `src.final`),
  - folder layout and link to `work_packages/`,
  - **Ninova code-zip packaging checklist** (exclude `data/raw/`, `.venv*`, `models/`, `submissions/*.csv`, `*.zip`, `.git/`; include `src/`, `tests/`, `configs/`, `notebooks/`, `experiments/`, `reports/`, `report/`, `work_packages/`, `README.md`, `requirements*.txt`).
- Create the **`report/final/` IEEE LaTeX skeleton**: `main.tex` (`\input`ting section files), shared `refs.bib`, `figures/`, and split `report/sections/*.tex` initialized from `report/interim/main.tex` (`intro`, `data`, `related_work`, `preprocessing`, `features`, `validation`, `baselines`, `models_lgbm`, `models_xgb`, `models_cat`, `models_rf`, `results`, `error_analysis`, `final_solution`, `conclusion`, `acknowledgment`).
- Run `pytest -q` to verify repo health and refresh `_leak_ok/` stamps after `WP-03`'s `src/io.py` update.

### Out of Scope
- Any change under `src/`, `data/raw/`, or `experiments/`.
- Creating demo sample datasets or `run_all.py --sample` (deferred until after Dec 22).

## 3. Technical Specifications & Deliverables

1. `git pull origin main`, then create `chore/wp08-repo-hygiene`.
2. Write 3–5 bullet points reconciling `feature_engineering_analysis.ipynb` with `reports/eda_stats.json` in `report/notes/early_eda.md`.
3. `git mv feature_engineering_analysis.ipynb notebooks/archive/` (add status header cell); confirm `git grep raw_train_features` has no references in `src/` or `notebooks/0*.py`, then `git rm raw_train_features.csv`.
4. `git mv reports/interim_report report/interim`.
5. Update `.gitignore` for `data/*.csv` and `preprocessing/`.
6. Write root `README.md` with setup, commands, folder layout, link to `work_packages/`, and the Ninova code-zip checklist.
7. Build `report/final/{main.tex,refs.bib,figures/}` and split `report/sections/*.tex` initialized from `report/interim/main.tex`. Push and notify Ali Mert so section writing can proceed in parallel.
8. Run `pytest -q` and confirm `git status` shows only intended changes.

## 4. Anti-Leakage & Scientific Integrity Rules

- Verify with `git grep` that nothing deleted is referenced by `src/` or `notebooks/0*.py`.
- Never commit raw data or duplicate CSVs beyond tracked files.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `notebooks/archive/`, `report/interim/`, `report/notes/early_eda.md`, `report/final/`, `report/sections/*.tex` (skeleton), `README.md`, `.gitignore` | no (owned) |
| removes `raw_train_features.csv`, root `feature_engineering_analysis.ipynb`, `reports/interim_report/` | – |

## 6. Definition of Done & Verification Checklist

- [ ] `git grep raw_train_features` returns nothing outside `notebooks/archive/`.
- [ ] `report/interim/main.tex` moved via `git mv`; `report/final/main.tex` skeleton compiles cleanly with all `report/sections/*.tex` files created.
- [ ] `report/notes/early_eda.md` committed.
- [ ] Root `README.md` includes macOS/Windows setup, reproduction commands, `work_packages/` link, and Ninova code-zip checklist.
- [ ] `.gitignore` covers `data/*.csv` and `preprocessing/`.
- [ ] `pytest -q` passes (with refreshed `_leak_ok/` stamps).
- [ ] Reviewed and approved by Ali Mert Kaya and Kerem Kayabaş before merging to `main`.
