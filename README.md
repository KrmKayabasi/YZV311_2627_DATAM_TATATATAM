# Purchase in the Next 14 Days

YZV311E Data Mining term project (2026–27), team **Datam Tatatatam**: Kerem Kayabaş, Ali Mert Kaya, Ömer Türk.

We predict whether an e-commerce user makes at least one purchase between **2022-11-10 and 2022-11-23**, using only their behaviour from 2022-06-23 to 2022-11-09 (purchases, cart events, searches, page visits). The metric is **ROC AUC**.

- Data card, decisions and results: [PROJECT_STATE.md](PROJECT_STATE.md)
- Who does what: [work_packages/](work_packages/README.md)
- Every experiment: [experiments/log.csv](experiments/log.csv)
- Features: [reports/feature_dictionary.md](reports/feature_dictionary.md)

## 1. Setup

Run everything from the repository root. The raw files belong in `data/raw/users/` and `data/raw/events/` (file list: [data/raw/README.md](data/raw/README.md)). They are read-only.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt pytest
```

- `requirements.lock` pins the exact versions used on macOS. It contains a macOS-only package (`appnope`), so use `requirements.txt` on Windows.
- **CatBoost (optional)** uses its own environment, `.venv-cb`, because it has no wheel for Python 3.15. Create it with Python 3.14 or 3.13 and install `requirements-cb.txt` into it. Run the CatBoost commands with that environment's Python: `.venv-cb/bin/python` (macOS) or `.venv-cb\Scripts\python` (Windows).

## 2. Reproduce

| Step | Command | Output |
|---|---|---|
| 1. Type and cache the raw data | `python -c "from src.io import build_interim, build_dedup; build_interim(); build_dedup()"` | `data/interim/` |
| 2. Tests, including leakage tests | `python -m pytest -q` | stamps in `data/features/_leak_ok/` |
| 3. Feature selection | `python -m src.select` | `reports/feature_selection.json` |
| 4. Tuning (optional, hours) | `python -m src.tune lgbm --trials 80` | `reports/tuning/` |
| 5. Final model runs, 3 seeds | `python -m src.phase4 final xgb` (or `rf`; `cat` with `.venv-cb`) | `models/`, `experiments/log.csv` |
| 6. Blend check | `python -m src.phase4 blend` | `reports/` |
| 7. Diagnostics (SHAP, errors) | `python -m src.phase4 diagnose` | `reports/diagnostics.json`, `reports/figures/` |
| 8. Refit on all labelled users and score the test set | `python -m src.final fullfit --spec configs/final_spec.json --out models/final_test.parquet` | `models/final_test.parquet` |

- **Do not skip step 2.** Feature families are only loaded if their leakage test has passed for the current code. If you see a missing or stale stamp error, run the tests again.
- `configs/final_spec.json` holds the final model: `A_d_p4_lgbm_pruned_3s` (LightGBM, 40 features).
- `python -m src.final holdout --spec configs/final_spec.json` scores the sealed holdout. It was run **once** (AUC 0.78614, `experiments/holdout_used.json`). Do not run it again and never use `--force`.

## 3. Rules the code enforces

- **Leakage:** features use only events before 2022-11-10. Labels are used only as the target, and no feature uses train/test membership. `tests/test_leakage.py` checks this for every feature family.
- **Validation:** a stratified 20% holdout is sealed. All selection and tuning use the other 209,660 users with fixed stratified 5-fold splits (seeds 42, 7, 2024) from `data/folds.parquet`.
- **Accepting a change:** 15 paired fold differences against the reference, with mean > 0, t > 2 and at least 11 of 15 positive.
- **Historical self-supervised features (`hist_*`)** are kept in a separate Track B and are not part of the submitted Track A model.

## 4. Folders

| Path | Content |
|---|---|
| `src/` | Pipeline: loading, features, CV, tuning, blending, final fit |
| `tests/` | Leakage and data-cleaning tests |
| `configs/` | Paths, dates, windows, seeds |
| `notebooks/` | EDA and cleaning; early work in `notebooks/archive/` |
| `experiments/` | Experiment log, Optuna studies, accepted state |
| `reports/` | Generated results and figures |
| `report/` | Written reports: `interim/`, `final/` (LaTeX main file), `sections/` (one file per section), `notes/` |
| `work_packages/` | Task plan, owners and PR rules |
| `data/interim/`, `data/features/`, `models/`, `submissions/` | Generated locally, not in Git |

**Building the report:** run `tectonic main.tex` in `report/final/`. On Overleaf, upload the whole `report/` folder and choose `final/main.tex` as the main document.

## 5. Ninova code zip

Commit everything first; the command below packs only committed files:

```bash
git archive --format=zip -o code.zip HEAD src tests configs notebooks experiments reports report work_packages data/folds.parquet data/raw/README.md README.md PROJECT_STATE.md pytest.ini requirements.txt requirements.lock requirements-cb.txt requirements-cb.lock
```

Check before uploading:
- [ ] Included: `src/`, `tests/`, `configs/`, `notebooks/`, `experiments/`, `reports/`, `report/`, `work_packages/`, `README.md`, `requirements*.txt`, `data/folds.parquet`
- [ ] Not included: raw data files, `.venv*`, `models/`, `submissions/*.csv`, other `*.zip` files, `.git/`
- [ ] `report/final/main.pdf` is the final version and is uploaded separately as well
- [ ] The zip opens and `python -m pytest -q` passes in a fresh copy with the raw data added
