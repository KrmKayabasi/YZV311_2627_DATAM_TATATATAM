"""WP-06: Random Forest on the base (RFM) family only, the ablation promised in the proposal.

    python scripts/rf_base_only.py        # after scripts/rf_final.py

Same model and tuned rf_pruned parameters as A_d_p4_rf_3s, but the features are the full base family
(51 columns: counts, recency, tenure and price per event type; the same input as baseline B4) instead of
the pruned multi-source set. The difference measures what the visit, product and search channels add
for a fixed model. Result: A_d_p4_rf_base_3s, stored under phase4_state["rf"]["base_only"].
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.phase3 import SEEDS, paired_stats, record, rep  # noqa: E402
from src.phase4 import final_params, p4, save_p4, tuned  # noqa: E402
from src.train import run_experiment  # noqa: E402

STUDY = "rf_pruned"
EXP = "A_d_p4_rf_base_3s"
PRUNED = "A_d_p4_rf_3s"


def main() -> None:
    d = p4()
    if "rf" not in d or d["rf"]["exp"] != PRUNED:
        sys.exit("run scripts/rf_final.py first")
    params = final_params("rf", tuned("rf", study=STUDY))
    r = run_experiment(EXP, [("base", None)], f"rf (tuned, study={STUDY}) on the base family only (RFM-type, "
                       "51 features), 3 seeds", track="A", seeds=tuple(SEEDS), params=params, drop=None,
                       save=True, model="rf")
    p_rf = paired_stats(rep(EXP), rep(PRUNED))
    record(EXP, PRUNED, "report_only", p_rf)
    d = p4()
    d["rf"]["base_only"] = {"exp": EXP, "n_features": int(r["n_features"]), "seed_mean": r["oof_auc_seed_mean"],
                            "paired_vs_rf_pruned": p_rf, "runtime": r["train_runtime_sec"]}
    save_p4(d)
    print(EXP, round(r["oof_auc_seed_mean"], 5), "vs rf pruned", json.dumps(p_rf))


if __name__ == "__main__":
    main()
