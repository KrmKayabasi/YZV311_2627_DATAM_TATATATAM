# WP-07: Parsimony-Aware Final Model Selection, Single Holdout Evaluation & Submission

| Field | Value |
|---|---|
| **WP ID** | `WP-07` |
| **GitHub Issue Title** | `feat(final): evidence-based final model selection (single vs blend), one-time holdout evaluation, full refit and submission` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `feat/wp07-blend-final` |
| **Owner** | Ömer Türk |
| **PR Reviewer** | Ali Mert Kaya & Kerem Kayabaş |
| **Phase / Milestone** | `M2` (Final Solution) |
| **Deadline** | **2026-12-21 / 2026-12-22 12:00** *(before `WP-09` p2, `WP-10`, `WP-11`, and Kaggle **22.12 23:59**)* |
| **Blocked By** | `WP-04`, `WP-05`, `WP-06` *(all merged, with BOTH `_oof.parquet` and `_test.parquet`)* |
| **Blocks** | `WP-09` (pass 2), `WP-10`, `WP-11` |
| **Labels** | `modeling`, `final`, `submission` |

---

## 1. Objective & Scientific Context

The course evaluates whether the final solution follows transparently from **controlled experimental evidence and Data Mining best practices**, not leaderboard trial-and-error or unnecessary complexity. This WP:
- compares the complete **model-complexity ladder** (`Rule → Reg. LR → RF-base → RF-pruned → LGBM-pruned / XGB-pruned / Cat-pruned → Blend`, plus pre-pruning `LGBM-173` from `WP-01`);
- applies a **parsimony-aware final selection rule** (prefer the best single pruned model unless ensembling yields a statistically AND practically meaningful gain);
- evaluates the chosen solution **exactly once** on the sealed 20% holdout (52,415 users, untouched throughout development);
- refits on all 262,075 labelled users and produces the final Kaggle submission.

## 2. Scope

### In Scope
- Evaluate `python -m src.phase4 blend` over pruned `lgbm`, `xgb`, `cat`, and `rf` (checking both **rank averaging** and **probability/logit averaging via LR stacking**).
- **Parsimony-aware selection rule:** choose the **best single pruned model** unless a blend satisfies **both**:
  1. Passes the 15-fold paired test vs. the best single pruned model (`mean Δ > 0`, `t > 2`, `≥ 11/15` positive folds); **and**
  2. Adds a **practically meaningful gain (`mean Δ ≥ 0.0005`)** that justifies multi-model complexity, training/inference runtime, multi-environment dependencies (e.g., `.venv-cb`), and — for rank averaging — loss of probability calibration.
- Record the decision in `configs/final_spec.json` (format in `src/final.py` docstring).
- Run the single sealed-holdout evaluation, full-data refit, submission validation, and final Kaggle upload/selection.

### Out of Scope
- Any new feature, re-tuning, or post-holdout iteration. If the holdout score differs from CV, **report it honestly** rather than adjusting the model.

## 3. Technical Specifications & Deliverables

1. `git pull origin main`. Verify `models/` contains **BOTH** `_oof.parquet` and `_test.parquet` for `lgbm` (`A_d_p4_lgbm_pruned_3s` from `WP-02`), `xgb` (`WP-04`), `cat` (`WP-05`), `rf` (`WP-06`), and `logreg_l2`/`logreg_l1` (`WP-06`).
2. Run `python -m src.phase4 blend` → `reports/A_d_p4_blend.json`, `blend` key in `experiments/phase4_state.json`. Commit and push.
3. Apply the parsimony-aware selection rule, build the full comparison table (`Rule → Reg. LR → RF-base → RF-pruned → LGBM-pruned / XGB-pruned / Cat-pruned → Blend` + `LGBM-173` pre-pruning reference, with 3-seed AUC, std, paired Δ, runtime, feature count, and calibration/complexity note), write `configs/final_spec.json`, and post it in the issue.
4. **Holdout gate:** wait until **all three members** comment `"approve holdout"` in the issue. Then run **once**:
   `python -m src.final holdout --spec configs/final_spec.json`
   Never pass `--force`.
5. Run `python -m src.final fullfit --spec configs/final_spec.json --out models/final_test.parquet`, then write `submissions/final_<exp>.csv` in `sample_submission.csv` row order. Validate: 200,000 rows, identical user order, zero NaNs, scores in `[0, 1]`.
6. Upload to Kaggle before **22.12 23:59** (mind the 3/day submission limit). Select the final 2 submissions: the chosen spec and the best single pruned model as fallback. Record public LB as a sanity check only.
7. Update `PROJECT_STATE.md` with the final ladder table, pruning summary, holdout AUC, `holdout − CV` gap, public LB, final choice, and justification.

## 4. Anti-Leakage & Scientific Integrity Rules

- The holdout is touched strictly by `src/final.py`, exactly once, only after all three team approvals are recorded in the issue.
- Blend weights / stacking coefficients are fit on dev OOF only. Public LB is strictly a consistency check, never a selection target.
- Full refit uses fixed rounds (`mean CV best iteration × 1.1`), with no early stopping on holdout labels.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `configs/final_spec.json`, `reports/A_d_p4_blend.json`, `reports/final_*.json`, `PROJECT_STATE.md` | no (owned) |
| `experiments/phase4_state.json` (`blend` key), `experiments/log.csv`, `experiments/holdout_used.json` | shared |
| `submissions/*.csv`, `models/final_test.parquet` | git-ignored; attach the final CSV to the issue |

## 6. Definition of Done & Verification Checklist

- [ ] Both `_oof.parquet` and `_test.parquet` verified for all candidate models before blending.
- [ ] Full model ladder table + parsimony-aware single-vs-blend decision documented with paired statistics and complexity/calibration trade-off.
- [ ] Holdout approval comments from all 3 members recorded **before** running `src/final.py holdout`.
- [ ] Holdout AUC logged exactly once (`experiments/holdout_used.json`).
- [ ] Submission CSV validated (200,000 rows, exact `sample_submission.csv` order, `[0, 1]`) and selected on Kaggle **before 22.12 23:59**.
- [ ] `PROJECT_STATE.md` updated and `pytest -q` passes.
- [ ] Reviewed and approved by Ali Mert Kaya and Kerem Kayabaş before merging to `main`.
