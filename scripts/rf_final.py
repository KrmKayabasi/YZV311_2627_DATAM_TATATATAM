"""WP-06: final Random Forest on the frozen pruned feature set (run after the rf_pruned study).

    python -m src.tune rf --name rf_pruned --trials 20     # tuning, dev fold_s42
    python scripts/rf_final.py                              # 3 seeds with the best config

Uses the best rf_pruned trial with n_estimators raised to 500 (src.phase4.final_params), runs 3 seeds on
the dev users (save=True), pairs it with the pruned LightGBM and stores key "rf" in
experiments/phase4_state.json. The experiment id is A_d_p4_rf_3s. Random Forest has no early stopping,
so the inner 10% split of the shared protocol is not used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.phase3 import SEEDS, paired_stats, record, rep  # noqa: E402
from src.phase4 import final_params, p4, save_p4, specs_ref, tuned  # noqa: E402
from src.train import run_experiment  # noqa: E402

STUDY = "rf_pruned"
EXP = "A_d_p4_rf_3s"


def main() -> None:
    if not (ROOT / "reports" / "tuning" / f"{STUDY}.json").exists():
        sys.exit(f"reports/tuning/{STUDY}.json is missing: run `python -m src.tune rf --name {STUDY} --trials 20` first")
    specs, _, drop = specs_ref()
    params = final_params("rf", tuned("rf", study=STUDY))
    r = run_experiment(EXP, specs, f"final rf (tuned, study={STUDY}, n_estimators {params['n_estimators']}) on the "
                       "frozen pruned set, 3 seeds", track="A", seeds=tuple(SEEDS), params=params, drop=drop,
                       save=True, model="rf")
    d = p4()
    ref = d["lgbm"]["exp"]
    p = paired_stats(rep(EXP), rep(ref))
    record(EXP, ref, "report_only", p)
    d["rf"] = {"exp": EXP, "study": STUDY, "n_features": int(r["n_features"]), "params": r["params"],
               "seed_mean": r["oof_auc_seed_mean"], "paired_vs_lgbm": p, "runtime": r["train_runtime_sec"]}
    save_p4(d)
    print(EXP, round(r["oof_auc_seed_mean"], 5), json.dumps(p))


if __name__ == "__main__":
    main()
