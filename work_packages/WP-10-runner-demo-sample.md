# WP-10: End-to-End Runner, README & Demo Sample Dataset

| Field | Value |
|---|---|
| **WP ID** | `WP-10` |
| **GitHub Issue Title** | `feat(repro): one-command pipeline runner, sample dataset for the demo, and README` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `feat/wp10-runner-demo` |
| **Owner** | Ali Mert Kaya |
| **PR Reviewer** | Ömer Türk & Kerem Kayabaş |
| **Phase / Milestone** | `M2` (Final Solution) |
| **Deadline** | **2026-12-22** *(tested on macOS & Windows before `22.12 23:59` Ninova code-zip upload)* |
| **Blocked By** | `WP-07`, `WP-08` |
| **Blocks** | `WP-12` |
| **Labels** | `infra`, `docs`, `demo` |

---

## 1. Objective & Scientific Context

Code + Demo is **60%** of the course grade. The guideline requires end-to-end runnable code with a small sample dataset if full execution is slow. Because `WP-02` freezes a **compact pruned feature set** (`phase3_state.json["drop"]`) and `WP-07` favors a **parsimonious final spec**, the end-to-end runner can run cleanly and fast (**target `< 3 minutes` in `--sample` mode**) across both macOS and Windows while transparently printing every Data Mining pipeline stage.

## 2. Scope

### In Scope
- **`scripts/make_sample.py`:** deterministic sample (seed 42) of ~5,000 train and ~2,000 test users with all their events and referenced `product_properties`, saved under `data/sample/` (`< 20 MB`, committed).
- **`run_all.py` (`--sample` / `--full`):** runs and prints a crisp stage-by-stage Data Mining pipeline trace:
  1. Raw SHA-256 integrity verification (`src.clean.raw_file_hashes`);
  2. Cleaning & interim/dedup build (`build_interim`, `build_dedup`);
  3. Mechanical leakage tests (`pytest -q tests/test_clean.py tests/test_leakage.py`);
  4. Feature matrix build + **pruning count printout** (173 candidate → `K*` frozen features from `experiments/phase3_state.json["drop"]`);
  5. Final spec training & evaluation (CV in `--sample` mode; graceful handling if CatBoost `.venv-cb` is optional or absent from the chosen final spec);
  6. Submission schema & row-order validation + stage-wise runtime summary.
- **Path switch in `configs/base.yaml`** (`paths.raw`, `paths.interim`, `paths.features`) and strict config-based path reading in `src/io.py`.
- **`README.md`:** project overview, setup instructions for macOS and Windows (noting optional `.venv-cb`), commands, expected runtimes, folder layout, link to `work_packages/`, and **Ninova code-zip packaging checklist**.

### Out of Scope
- Changing feature definitions or model choices. The runner orchestrates existing modules only.

## 3. Technical Specifications & Deliverables

1. Write `scripts/make_sample.py`: stratified user sample from `train_users` / `test_users`, filter all 5 event Parquets to sampled users, filter `product_properties` to referenced SKUs.
2. Add sample-mode path overrides to `configs/base.yaml` and confirm `src/io.py` reads paths solely from config.
3. Implement `run_all.py` printing clear stage banners, pruning counts, and runtimes; in `--sample` mode use small round counts so the entire run completes in **`< 3 minutes`**. If CatBoost is not in `configs/final_spec.json` (or in `--sample` mode), run in a single Python environment without requiring `.venv-cb`; if CatBoost IS in the final spec, invoke `.venv-cb` cleanly with a clear fallback error message if missing.
4. Generate sample folds strictly inside `data/sample/` — **never overwrite `data/folds.parquet`**.
5. Ali Mert verifies `python run_all.py --sample` on macOS, and Ömer verifies it on a clean Windows clone; fix any cross-platform path/encoding issues.
6. Update `README.md` with the **Ninova code-zip packaging checklist**:
   - **Exclude:** `data/raw/`, `.venv*`, `models/`, `submissions/*.csv`, `*.zip`, `.git/`.
   - **Include:** `src/`, `tests/`, `configs/`, `notebooks/`, `experiments/` (logs/state), `reports/`, `report/`, `work_packages/`, `data/sample/`, `run_all.py`, `scripts/`, `README.md`, `requirements*.txt`.

## 4. Anti-Leakage & Scientific Integrity Rules

- Both `--sample` and `--full` modes execute raw-hash checks and leakage tests automatically.
- Sample-mode AUCs are strictly smoke-test outputs; README and CLI stdout must label them `"sample data — not a reported result"`.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `run_all.py`, `scripts/make_sample.py`, `data/sample/**`, `README.md` | no (owned) |
| `configs/base.yaml`, `src/io.py` (path handling only) | announce in issue before editing |

## 6. Definition of Done & Verification Checklist

- [ ] Clean clone + `README.md` setup + `python run_all.py --sample` passes on macOS **and** Windows (Ömer confirms in PR).
- [ ] Sample-mode runtime is **`< 3 minutes`**, printing stage-by-stage DM pipeline trace (incl. pruning count and raw hash check).
- [ ] `data/folds.parquet` and `data/raw/**` are untouched.
- [ ] `README.md` links to `work_packages/` and includes the Ninova code-zip checklist.
- [ ] `pytest -q` passes.
- [ ] Reviewed and approved by Ömer Türk and Kerem Kayabaş before merging to `main`.
