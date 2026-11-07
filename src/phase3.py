"""Phase 3 driver: one feature family at a time.

    python -m src.phase3 try cart            # leakage test + S+cart_raw / S+cart_dd (seed 42)
    python -m src.phase3 accept cart dd      # 3-seed confirmation, add to the accepted set
    python -m src.phase3 reject cart "reason"
    python -m src.phase3 ablate              # leave-one-family-out on the accepted set
    python -m src.phase3 status

State (accepted specs + reference experiment) lives in experiments/phase3_state.json.
Every run is logged in experiments/log.csv (exp ids A_p3_*). Until hist_* exists, Track B
equals Track A, so core families are run once (Track A ids) and apply to both tracks.
"""
from __future__ import annotations

import json
import subprocess
import sys

from src import features as F
from src.cv import SEEDS
from src.io import ROOT
from src.train import REPORTS, run_experiment

STATE = ROOT / "experiments" / "phase3_state.json"
NOISE = 0.0005


def state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"specs": [["base", None]], "ref_s42": "A_d_base4", "ref_3s": "A_d_base4", "history": []}


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=1))


def rep(exp_id: str) -> dict:
    return json.loads((REPORTS / f"{exp_id}.json").read_text())


def leak_test(fam: str) -> None:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_leakage.py", "-k", f"{fam}-"],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-600:])
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit(f"leakage test failed for {fam}")
    for v in F.variants(fam):
        assert F.stamp_ok(fam, v), f"no stamp for {fam}/{v}"


def compare(new: dict, ref: dict) -> dict:
    d = {"oof_auc": new["oof_auc"], "delta": new["oof_auc"] - ref["oof_auc"], "fold_std": new["fold_std"],
         "fold_deltas": [round(a - b, 5) for a, b in zip(new["fold_aucs"], ref["fold_aucs"])],
         "n_features": new["n_features"], "best_iters": new["best_iters"], "segments": {}}
    for k, v in new["segments"].items():
        d["segments"][k] = {"auc": round(v["auc"], 5), "delta": round(v["auc"] - ref["segments"][k]["auc"], 5)}
    return d


def try_family(fam: str, drop: list[str] | None = None, tag: str = "") -> dict:
    st = state()
    leak_test(fam)
    ref = rep(st["ref_s42"])
    specs = [tuple(s) for s in st["specs"]]
    out = {}
    for v in F.variants(fam):
        exp = f"A_d_p3_{F.fname(fam, v)}{tag}"
        r = run_experiment(exp, specs + [(fam, v)], change=f"+{F.fname(fam, v)}{tag} on {st['ref_s42']}",
                           seeds=(42,), drop=drop)
        out[F.fname(fam, v)] = compare(rep(exp), ref)
    print(json.dumps(out, indent=1))
    return out


def accept(fam: str, variant, drop: list[str] | None = None) -> dict:
    st = state()
    variant = None if variant in (None, "None", "none") else variant
    specs = [tuple(s) for s in st["specs"]] + [(fam, variant)]
    exp = f"A_d_p3_{F.fname(fam, variant)}_3s"
    r = run_experiment(exp, specs, change=f"accept {F.fname(fam, variant)} (3-seed confirmation)",
                       seeds=tuple(SEEDS), save=True, drop=drop)
    ref = rep(st["ref_3s"])
    res = compare(rep(exp), ref)
    res["seed_mean"] = r["oof_auc_seed_mean"]
    res["seed_mean_delta"] = r["oof_auc_seed_mean"] - ref["oof_auc_seed_mean"]
    res["seed_deltas"] = [round(a - b, 5) for a, b in zip(r["oof_auc_seeds"], ref["oof_auc_seeds"])]
    st["specs"].append([fam, variant])
    st["drop"] = sorted(set(st.get("drop", []) + (drop or [])))
    st["ref_s42"] = exp
    st["ref_3s"] = exp
    st["history"].append({"family": fam, "variant": variant, "exp_id": exp, "seed_mean": r["oof_auc_seed_mean"],
                          "delta_seed_mean": res["seed_mean_delta"]})
    save(st)
    print(json.dumps(res, indent=1))
    return res


def reject(fam: str, reason: str) -> None:
    st = state()
    st["history"].append({"family": fam, "rejected": reason})
    save(st)


def ablate() -> dict:
    st = state()
    specs = [tuple(s) for s in st["specs"]]
    ref = rep(st["ref_s42"])
    out = {}
    for i, (fam, v) in enumerate(specs):
        exp = f"A_d_p3_abl_minus_{F.fname(fam, v)}_n{len(specs)}"
        rest = specs[:i] + specs[i + 1:]
        run_experiment(exp, rest, change=f"ablation: final set minus {F.fname(fam, v)}", seeds=(42,),
                       drop=st.get("drop"))
        c = compare(rep(exp), ref)
        out[F.fname(fam, v)] = {"oof_without": c["oof_auc"], "delta_when_removed": c["delta"],
                                 "segments": c["segments"]}
    (ROOT / "reports" / "phase3_ablation.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "try":
        try_family(args[0])
    elif cmd == "accept":
        accept(args[0], args[1] if len(args) > 1 else None)
    elif cmd == "reject":
        reject(args[0], args[1])
    elif cmd == "ablate":
        ablate()
    elif cmd == "status":
        print(json.dumps(state(), indent=1))
