# WP-03: Reconcile the `preprocessing` Branch with the Main Pipeline

> **Status:** `DONE` — Merged on `main` (PR #28, commit `8eef544`, 2026-12-18).
>
> **Outcome:** Ported label-free cleaning & validation helpers (`clean_strings`, `parse_event_dates`, `validate_vectors`, `clean_page_visit`, `validate_product_properties`, `raw_file_hashes`, `assert_raw_unchanged`) into `src/clean.py` and wired into `src/io.py::build_interim()`; 46/46 `pytest -q` pass; 0 raw mutations; 0 row-count changes vs Data Card; committed `notebooks/00_cleaning.ipynb` and `report/notes/data_preparation.md`.
>
> **Role in Revised Plan (2026-12-20):** Its duplicate forensics (`product_buy` H1 order-pipeline double-logging) directly justify Stage 1 domain-artifact removal in revised `WP-02`. *(Reminder: because `src/io.py` was modified, refresh `_leak_ok/` stamps via `pytest -q` before running `WP-02`.)*

| Field | Value |
|---|---|
| **WP ID** | `WP-03` |
| **GitHub Issue Title** | `chore(data): reconcile preprocessing branch findings into src/clean.py without touching raw data` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `chore/wp03-preprocessing-reconcile` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Kerem Kayabaş & Ömer Türk |
| **Phase / Milestone** | `M1` (Models) |
| **Deadline** | **2026-12-12** |
| **Blocked By** | None |
| **Blocks** | `WP-11` (Data preparation section) |
| **Labels** | `data`, `cleanup` |

---

## 1. Objective & Scientific Context

The `origin/preprocessing` branch (5 commits) contains a separate cleaning and exploration pass. It was never merged, and it conflicts with the pipeline on `main`:
- `main` cleans in `src/clean.py` and caches to `data/interim/`;
- the branch writes split files to `events/training` / `events/test`, and **overwrites `data/raw/events/product_properties.parquet`**.

Raw data must stay untouched for reproducibility. The goal is to keep the findings and the real contribution of this work, **without** merging the branch.

## 2. Scope

### In Scope
- A written comparison: which checks/cleaning steps of the branch already exist in `src/clean.py` / `src/io.py` / the `PROJECT_STATE.md` Data Card, and which are new.
- Porting the genuinely new, needed steps into `src/clean.py` as small functions, each covered by `pytest`.
- Moving the useful notebook parts to `notebooks/00_cleaning.ipynb`, with every cell that writes to `data/raw/` removed.
- A half-page "Data preparation" note (missing values, types, outliers, duplicates, embedding parsing) for `WP-11`.

### Out of Scope
- Merging `preprocessing` into `main`.
- Changing feature families or folds.

## 3. Technical Specifications & Deliverables

1. `git diff main...origin/preprocessing --stat` and read the notebooks. Make a list: *already on main / new and needed / not needed*.
2. For each "new and needed" item, add a function in `src/clean.py`, wire it into `build_interim`, and add a unit test.
3. Rebuild and verify:
   - `python -c "from src.io import build_interim; build_interim(force=True)"`
   - `pytest -q`
   - The row counts in the Data Card must not change unexpectedly. If they change, explain why in the PR.
4. If anything in step 2 changes the interim tables, tell Kerem **before 13.12**. A change after `WP-02` would invalidate the frozen experiments.
5. Commit the note as `report/notes/data_preparation.md`.

## 4. Anti-Leakage & Scientific Integrity Rules

- Nothing reads labels or train/test membership during cleaning.
- `data/raw/**` is read-only. Add an assertion or test that the raw file hashes are unchanged after `build_interim`.
- Cleaning must keep `max(event_date) < 2022-11-10`.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `src/clean.py`, `tests/test_clean.py`, `notebooks/00_cleaning.ipynb`, `report/notes/data_preparation.md` | no (owned) |

## 6. Definition of Done & Verification Checklist

- [ ] Comparison list is in the PR description.
- [ ] No file under `data/raw/` is modified (`git status data/raw` is clean).
- [ ] `pytest -q` passes, including the new cleaning tests.
- [ ] `notebooks/00_cleaning.ipynb` runs top to bottom without writing to `data/raw/`.
- [ ] Data-preparation note is committed.
- [ ] Reviewed and approved by Kerem Kayabaş and Ömer Türk before merging to `main`.
