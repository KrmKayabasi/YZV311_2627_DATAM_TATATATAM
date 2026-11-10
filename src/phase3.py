"""Feature-family evaluation driver with the paired acceptance rule (AGENTS 4.1).

Rule (since 2026-11-07):
  Screen : seed-42 run vs the reference: Δ OOF > 0 AND >= 4 of 5 fold deltas > 0
           -> go to 3 seeds; otherwise reject. The screen is ONLY a cost filter: whenever 3-seed
           results exist (e.g. forced), the decision is made by the paired test alone.
  Accept : 3 seeds x 5 folds = 15 paired fold deltas vs the reference (same folds):
           mean > 0, t = mean / (sd / sqrt(15)) > 2, and >= 11 of 15 positive.
Every decision is written to the experiment's log row (decision, paired_ref, paired_mean_delta,
paired_t, paired_pos, fold_std_delta) and to experiments/phase3_state.json.

    python -m src.phase3 eval NAME fam:variant [fam:variant ...]   # screen (+3 seeds if passed)
    python -m src.phase3 status
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from src import features as F
from src.cv import SEEDS, update_fields
from src.io import ROOT
from src.train import REPORTS, run_experiment

STATE = ROOT / "experiments" / "phase3_state.json"


def state() -> dict:
    return json.loads(STATE.read_text())


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=1))


def rep(exp_id: str) -> dict:
    return json.loads((REPORTS / f"{exp_id}.json").read_text())


def specs_of(st: dict) -> list:
    return [tuple(s) for s in st["specs"]]


# ---------------------------------------------------------------- statistics
def fold_aucs(r: dict, seed: int) -> list[float]:
    if "fold_aucs_by_seed" in r:
        return r["fold_aucs_by_seed"][str(seed)]
    assert seed == 42, f"{r['exp_id']} has no per-seed fold AUCs"
    return r["fold_aucs"]


def screen_stats(new: dict, ref: dict) -> dict:
    d = np.array(fold_aucs(new, 42)) - np.array(fold_aucs(ref, 42))
    delta = new["oof_auc"] - ref["oof_auc"] if "fold_aucs_by_seed" not in ref else \
        new["oof_auc"] - ref["oof_auc"]
    return {"delta_s42": float(delta), "fold_deltas_s42": d.round(5).tolist(), "pos_s42": int((d > 0).sum()),
            "passed": bool(delta > 0 and (d > 0).sum() >= 4)}


def paired_stats(new: dict, ref: dict) -> dict:
    d = np.concatenate([np.array(fold_aucs(new, s)) - np.array(fold_aucs(ref, s)) for s in SEEDS])
    sd = d.std(ddof=1)
    t = float(d.mean() / (sd / math.sqrt(len(d)))) if sd > 0 else float("inf")
    fsd = float(np.mean([new["fold_std_by_seed"][str(s)] - ref["fold_std_by_seed"][str(s)] for s in SEEDS]))
    seed_means = [new["oof_auc_seeds"][i] - ref["oof_auc_seeds"][i] for i in range(len(SEEDS))]
    return {"mean_delta": float(d.mean()), "t": t, "pos": int((d > 0).sum()), "n": len(d),
            "fold_std_delta": fsd, "seed_oof_deltas": [round(x, 5) for x in seed_means],
            "passed": bool(d.mean() > 0 and t > 2 and (d > 0).sum() >= 11)}


def record(exp_id: str, ref_id: str, decision: str, p: dict | None) -> None:
    f = {"decision": decision, "paired_ref": ref_id}
    if p:
        f.update(paired_mean_delta=p["mean_delta"], paired_t=p["t"], paired_pos=f"{p['pos']}/{p['n']}",
                 fold_std_delta=p["fold_std_delta"])
    update_fields(exp_id, **f)


# ---------------------------------------------------------------- evaluation
def evaluate(name: str, extra: list, ref_id: str | None = None, base_specs: list | None = None,
             drop: list[str] | None = None, force_3s: bool = False, accept_if_pass: bool = False,
             track: str = "A", params: dict | None = None, prefix: str = "p3") -> dict:
    """Screen `base_specs + extra` against the reference; run 3 seeds if the screen passes."""
    st = state()
    ref_id = ref_id or st["ref"]
    ref = rep(ref_id)
    specs = (base_specs if base_specs is not None else specs_of(st)) + list(extra)
    drop = sorted(set((drop or []) + st.get("drop", [])))
    pre = f"{track}_d_{prefix}_"
    e42 = f"{pre}{name}"
    out = {"name": name, "extra": extra, "ref": ref_id}
    if not force_3s:
        run_experiment(e42, specs, f"screen {name} vs {ref_id}", track=track, seeds=(42,), drop=drop, params=params)
        sc = screen_stats(rep(e42), ref)
        out["screen"] = sc
        if not sc["passed"]:
            record(e42, ref_id, "reject_screen", None)
            out["decision"] = "reject_screen"
            _hist(st, out)
            return out
        record(e42, ref_id, "screen_passed", None)
    e3 = f"{pre}{name}_3s"
    run_experiment(e3, specs, f"paired 3-seed test {name} vs {ref_id}", track=track, seeds=tuple(SEEDS), drop=drop,
                   save=True, params=params)
    p = paired_stats(rep(e3), ref)
    out["paired"] = p
    out["screen"] = out.get("screen") or screen_stats(rep(e3), ref)
    # The seed-42 screen is only a cost filter: once 3-seed results exist, the paired test alone decides.
    dec = "accept" if p["passed"] else "reject_paired"
    record(e3, ref_id, dec, p)
    out["decision"] = dec
    if dec == "accept" and accept_if_pass:
        st = state()
        st["specs"] = [list(s) for s in specs]
        st["drop"] = drop
        st["ref"] = e3
        out["new_ref"] = e3
    _hist(st, out)
    return out


def _hist(st: dict, out: dict) -> None:
    st.setdefault("history_v2", []).append(json.loads(json.dumps(out, default=str)))
    save(st)


def backfill(exp_id: str, specs: list, drop: list[str] | None = None, track: str = "A") -> None:
    """Add per-seed fold AUCs to an existing 3-seed report by a deterministic re-run (no new log row)."""
    old = rep(exp_id)
    tmp = f"_tmp_{exp_id}"
    r = run_experiment(tmp, specs, "backfill", track=track, seeds=tuple(SEEDS), drop=drop, log=False)
    assert np.allclose(r["oof_auc_seeds"], old["oof_auc_seeds"], atol=1e-12), (r["oof_auc_seeds"], old["oof_auc_seeds"])
    old["fold_aucs_by_seed"] = {str(s): v for s, v in r["fold_aucs_by_seed"].items()}
    old["fold_std_by_seed"] = r["fold_std_by_seed"]
    old["gain_by_seed"] = r["gain_by_seed"]
    (REPORTS / f"{exp_id}.json").write_text(json.dumps(old, indent=1, default=str))
    (REPORTS / f"{tmp}.json").unlink()


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "status":
        print(json.dumps(state(), indent=1)[:4000])
    elif cmd == "eval":
        extra = [(a.split(":")[0], None if a.split(":")[1] in ("", "None") else a.split(":")[1]) for a in args[1:]]
        print(json.dumps(evaluate(args[0], extra), indent=1, default=str))
