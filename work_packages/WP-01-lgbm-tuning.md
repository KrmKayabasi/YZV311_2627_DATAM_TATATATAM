# WP-01: LightGBM Tuning & 3-Seed Confirmation

> **Status:** `DONE` — Merged on `main` (PR #29, commit `1cf770a`, 2026-12-19).
>
> **Outcome:** 80-trial Optuna study (`A_d_tune_lgbm_n80`, best trial #60 = `0.78480`) and 3-seed confirmation (`A_d_p4_lgbm_top1_3s`: 3-seed mean `0.78528`, paired Δ `+0.00062`, `t = 5.41`, `13/15` pos vs `A_d_p3_r_search_raw_3s` on 173 features; 211.2 s).
>
> **Role in Revised Plan (2026-12-20):** Serves as the **173-feature tuned LightGBM upper-bound reference** for the feature-pruning study in revised `WP-02`. Note: `models/A_d_p4_lgbm_top1_3s_{oof,test}.parquet` were not committed; `WP-02` produces and force-adds the frozen pruned LightGBM OOF/test predictions (`models/A_d_p4_lgbm_pruned_3s_{oof,test}.parquet`).

| Field | Value |
|---|---|
| **WP ID** | `WP-01` |
| **GitHub Issue Title** | `exp(lgbm): Optuna tuning (80 trials) and 3-seed confirmation of top-3 configs` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `exp/wp01-lgbm-tuning` |
| **Owner** | Kerem Kayabaş |
| **PR Reviewer** | Ali Mert Kaya & Ömer Türk |
| **Phase / Milestone** | `M1` (Models) |
| **Deadline** | **2026-12-13** |
| **Blocked By** | None |
| **Blocks** | `WP-02`, `WP-09` (pass 1); indirectly the final steps of `WP-04`, `WP-05`, `WP-06` |
| **Labels** | `modeling`, `experiment` |

---

## 1. Objective & Scientific Context

All feature experiments so far used a fixed, untuned LightGBM (lr 0.05, 63 leaves). The tuned CatBoost (0.7848, fold_s42) is only 0.0002 above it, which is inside the fold-to-fold noise (≈0.0015). The proposal and course guideline require a fair model comparison with **equal tuning budgets**. This WP tunes LightGBM with the same protocol and produces the **tuned LightGBM reference**. Every later model is compared against it with the paired rule.

## 2. Scope

### In Scope
- Optuna TPE search, 80 trials, dev users, fold_s42, inner 10% early stopping (`src/tune.py`, unchanged protocol).
- Confirmation of the top-3 configurations at lr 0.02 on 3 seeds × 5 folds, paired against the current reference `A_d_p3_r_search_raw_3s`.
- Writing the winner to `experiments/phase4_state.json` (`lgbm` key).

### Out of Scope
- Changing the feature set (that is `WP-02`).
- Touching holdout users.

## 3. Technical Specifications & Deliverables

1. `git pull` on `main`, create the branch, make sure `pytest -q` passes.
2. `python -m src.tune lgbm --trials 80` → `experiments/optuna/lgbm.db`, `reports/tuning/lgbm.json`, one `A_d_tune_lgbm_n80` row in `experiments/log.csv`. The study resumes if it is interrupted.
3. `python -m src.phase4 confirm_lgbm` → `A_d_p4_lgbm_top{1,2,3}_3s` rows; `phase4_state.json` gets `lgbm` and `confirm_lgbm`.
4. **Commit and push immediately** after step 3, because `WP-02`, `WP-04`, `WP-05`, `WP-06` and `WP-09` read the `lgbm` key.
5. In the PR description, give: best trial AUC, 3-seed mean of each top-3 config, paired Δ / t / positives vs the reference, best iterations, runtime.

## 4. Anti-Leakage & Scientific Integrity Rules

- Tuning uses only dev users and fold_s42. The holdout must not influence any choice.
- Report that the best-trial AUC on the search folds is optimistically biased; only the 3-seed confirmation numbers go into the report tables.
- Do not change the search space after looking at the results without logging it as a new study name (`--name`).

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `experiments/optuna/lgbm.db`, `reports/tuning/lgbm.json` | no |
| `experiments/log.csv` | append-only |
| `experiments/phase4_state.json` (`lgbm`, `confirm_lgbm` keys) | yes: pull before, push right after |

## 6. Definition of Done & Verification Checklist

- [ ] 80 trials completed (`n_complete + n_pruned = 80` in `reports/tuning/lgbm.json`).
- [ ] Three `A_d_p4_lgbm_top*_3s` rows in `experiments/log.csv`, with paired statistics.
- [ ] `phase4_state.json["lgbm"]` contains `exp`, `params`, `seed_mean`.
- [ ] `pytest -q` passes.
- [ ] PR description lists the numbers in step 5. Ali Mert and Ömer have been notified that `WP-02` and the tuning-dependent steps can start.
- [ ] Reviewed and approved by Ali Mert Kaya and Ömer Türk before merging to `main`.
