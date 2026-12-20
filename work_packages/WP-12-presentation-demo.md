# WP-12: Presentation (5 min) & Demo Rehearsal

| Field | Value |
|---|---|
| **WP ID** | `WP-12` |
| **GitHub Issue Title** | `docs(presentation): 5–7 slide deck highlighting DM pipeline, feature pruning and model ladder, plus demo rehearsal` |
| **Issue Type** | `Task` |
| **Suggested Branch** | `docs/wp12-presentation` |
| **Owner** | Ali Mert Kaya (lead) |
| **PR Reviewer** | Kerem Kayabaş & Ömer Türk |
| **Phase / Milestone** | `M3` (Demo & Presentation) |
| **Deadline** | Draft inputs **2026-12-24** · Slides on Ninova **2026-12-28** · rehearsal **2026-12-29** · demo & presentation **2026-12-30** |
| **Blocked By** | `WP-10`, `WP-11` |
| **Blocks** | – |
| **Labels** | `presentation`, `demo` |

---

## 1. Objective & Scientific Context

Presentation is **10%** of the grade; Code + Demo is **60%**, and **attendance at the demo is mandatory for grading**. The talk is strictly **5 minutes** (+1–2 min Q&A) on a shared PC, so slides go to Ninova in advance. Because every team shares the same task and dataset, spend zero time re-explaining the task — focus on our **justified Data Mining pipeline, principled feature reduction (`173 → K*`), model-complexity ladder, and error analysis**.

## 2. Scope

### In Scope
- **7-slide deck** (`presentation/slides.pptx` or PDF):

| # | Slide | Content owner |
|---|---|---|
| 1 | Pipeline, Data Forensics & Leakage Firewall (H1 buy doubling, PQ `UInt8` codes, SHA-256 raw guard) | Ali Mert (`WP-03`, `WP-10`) |
| 2 | Validation Protocol & Prevalence Shift (sealed holdout, dev inner-ES CV, 15-fold paired test, `π̂`) | Ömer |
| 3 | Feature Engineering & **Principled Pruning (`173 → K*`)** (RQ1/RQ2 + `feature_pruning_curve.png` addressing interim feedback) | Ali Mert (`WP-02`) |
| 4 | Model Ladder & Comparison (LR / RF / LGBM / XGB / CatBoost) | Ali Mert (`WP-04`, `WP-05`) |
| 5 | SHAP Interpretability, Calibration & Segment Error Analysis (behavioral drivers, cross-model agreement, FN/FP on weak segments, `π̂`-adjusted Lift) | Ömer (`WP-09`) |
| 6 | Final Choice, Limitations & Takeaways | Ömer (`WP-07`) |
| 7 | **Team Contributions** (WP table from `work_packages/README.md` + `git shortlog -sn`) | Ali Mert, with input from all |

- Speaker script with timings (`≈40–45 s` per slide, hard cap `5:00`).
- Demo script: `python run_all.py --sample` live on a clean clone, plus a fallback screen recording. All three members attend the mandatory Dec 30 demo & Q&A (Ali Mert and Ömer cover their open WPs; Kerem covers his completed Phases 1–3 & `WP-01`).

### Out of Scope
- Re-explaining the shared competition prompt or basic dataset schema.

## 3. Technical Specifications & Deliverables

1. By **24.12**, each content owner delivers their slide's 300-dpi figure(s) (reused from `reports/figures/`) and 3 concise bullets.
2. Ali Mert builds the deck with consistent visual styling — clean diagrams and plots, minimal text.
3. Build Slide 7 directly from **`work_packages/README.md`** (owners per WP) and `git shortlog -sn`.
4. Rehearse **twice** with a timer; keep total runtime `≤ 5:00`.
5. Rehearse the live demo (`python run_all.py --sample`) from a clean clone on the presentation laptop and record a fallback video.
6. Upload final slides to Ninova by **28.12**.

## 4. Anti-Leakage & Scientific Integrity Rules

- Every number on the slides must match the final report (`WP-11`) identically.
- Label any live sample-mode output explicitly as `"sample data — not a reported result"`.

## 5. Files Touched

| Writes | Shared? |
|---|---|
| `presentation/**` | no (owned) |

## 6. Definition of Done & Verification Checklist

- [ ] 7-slide deck complete (incl. feature-pruning story, model ladder, and contribution slide); rehearsed time `≤ 5:00`.
- [ ] Slides uploaded to Ninova by **28.12**.
- [ ] Live demo runs cleanly from a fresh clone on the presentation laptop; fallback video recorded.
- [ ] All three members attend rehearsal (29.12) and in-class demo/presentation (30.12).
- [ ] Reviewed and approved by Kerem Kayabaş and Ömer Türk.
