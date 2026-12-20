# WP-08: Archive Early Exploratory Work & Repository Hygiene

| Field | Value |
|---|---|
| **WP ID** | `WP-08` |
| **GitHub Issue Title** | `chore(repo): archive early feature-engineering notebook, remove root CSV, align interim report path` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `chore/wp08-repo-hygiene` |
| **Owner** | Ömer Türk |
| **PR Reviewer** | Kerem Kayabaş & Ali Mert Kaya |
| **Phase / Milestone** | `M1` (Hygiene & Report Skeleton) |
| **Deadline** | **2026-12-20** *(immediate parallel track — zero blockers)* |
| **Blocked By** | None |
| **Blocks** | `WP-10`, `WP-11` (skeleton) |
| **Labels** | `cleanup`, `docs` |

---

## 1. Objective & Scientific Context

The repo root still contains early exploratory leftovers outside the main pipeline: `feature_engineering_analysis.ipynb` and the 45 MB `raw_train_features.csv`. In addition, commit `12108f6` placed the interim report at **`reports/interim_report/`**, whereas `WP-11` expects `report/interim/`. Because Code + Demo is **60%** of the grade and the course evaluates widely accepted repository best practices, every tracked file must have a clear, justified purpose before `WP-10` packages the Ninova submission and `WP-11` builds the final report skeleton.

## 2. Scope

### In Scope
- Compare the findings of `feature_engineering_analysis.ipynb` with `PROJECT_STATE.md` (Data Card / EDA): what agrees, what differs, and why (`report/notes/early_eda.md`).
- Move `feature_engineering_analysis.ipynb` to `notebooks/archive/` with a short status header cell.
- Remove `raw_train_features.csv` from the repo (`git rm`). Document how it is reproducible from the archived notebook.
- Reconcile the interim report path: **`git mv reports/interim_report report/interim`** (already committed on `main` via `12108f6` — contains `main.tex`, `main.pdf`, and `figures/`).
- Update `.gitignore` to cover local leftovers (`data/*.csv` at the `data/` root, `preprocessing/`).
- Run `pytest -q` to verify the repository stays healthy and refresh `_leak_ok/` stamps after `WP-03`'s `src/io.py` update.

### Out of Scope
- Any change under `src/`, `data/raw/`, or `experiments/`.

## 3. Technical Specifications & Deliverables

1. `git pull origin main`, then create `chore/wp08-repo-hygiene` from `main`.
2. Run/inspect `feature_engineering_analysis.ipynb` against `data/raw/users/*` and compare with `reports/eda_stats.json`. Write 3–5 bullet points of agreement or difference in `report/notes/early_eda.md` (feeds `WP-11` Data Understanding).
3. `git mv feature_engineering_analysis.ipynb notebooks/archive/` and prepend a markdown status header cell noting it is archived early exploration.
4. Confirm `git grep raw_train_features` shows no references inside `src/` or `notebooks/0*.py`, then run `git rm raw_train_features.csv`.
5. `git mv reports/interim_report report/interim` so `WP-11` starts cleanly from `report/interim/main.tex`.
6. Update `.gitignore` for `data/*.csv` and `preprocessing/`, confirm `git status` shows only intended changes, and run `pytest -q`.

## 4. Anti-Leakage & Scientific Integrity Rules

- Do not delete anything referenced by `src/` or `notebooks/0*.py` (verify with `git grep` first).
- Never commit raw or duplicate data files beyond what is already tracked.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `notebooks/archive/`, `report/interim/` (moved from `reports/interim_report/`), `report/notes/early_eda.md`, `.gitignore` | no (owned) |
| removes `raw_train_features.csv`, root `feature_engineering_analysis.ipynb`, `reports/interim_report/` | – |

## 6. Definition of Done & Verification Checklist

- [ ] `git grep raw_train_features` returns nothing outside `notebooks/archive/`.
- [ ] `report/interim/main.tex` is in place (moved via `git mv`) and compiles cleanly.
- [ ] `report/notes/early_eda.md` committed.
- [ ] `.gitignore` covers `data/*.csv` and `preprocessing/`.
- [ ] `pytest -q` passes (with refreshed `_leak_ok/` stamps).
- [ ] Reviewed and approved by Kerem Kayabaş and Ali Mert Kaya before merging to `main`.
