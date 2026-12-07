# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Tune the parameters of schemes C (k and the dropping rule) and D (k and the headroom eta) on the validation seeds,
per scenario and arrival rate.

python tune_cd.py --runs VAL_OUT --out VAL_OUT/cd_choice.json [--schemes C,D]
Reads the stored grid summaries of every validation run (each run file keeps the on-time rate and mean latency of all
parameter sets), averages them over the validation seeds, and keeps per (scenario, rate) the parameter set with the
highest mean on-time rate, ties to the lower mean latency, then to the earlier grid entry. The evaluation runs then
use that single parameter set (run.py --point_grid).
"""
import argparse
import glob
import gzip
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--schemes", default="C,D")
A = ap.parse_args()
choice, detail = {}, {}
for sch in A.schemes.split(","):
    acc = {}
    for f in sorted(glob.glob(os.path.join(A.runs, "runs", "*", sch, "*.json.gz"))):
        with gzip.open(f, "rt") as fh:
            d = json.load(fh)
        m = d["meta"]
        key = (m["scen"], f"{float(m['lam']):.3f}")
        a = acc.setdefault(key, {})
        for i, g in enumerate(d["grid"]):
            pk = json.dumps(g["param"], sort_keys=True)
            e = a.setdefault(pk, {"param": g["param"], "order": i, "gp": [], "e2e": []})
            e["gp"].append(g["summary"]["goodput"])
            e["e2e"].append(g["summary"]["mean_e2e"] if g["summary"]["mean_e2e"] is not None else 1e9)
    for (scen, lam), a in sorted(acc.items()):
        rows = sorted(a.values(), key=lambda e: (-sum(e["gp"]) / len(e["gp"]), sum(e["e2e"]) / len(e["e2e"]), e["order"]))
        best = rows[0]
        choice.setdefault(sch, {}).setdefault(scen, {})[lam] = best["param"]
        detail.setdefault(sch, {}).setdefault(scen, {})[lam] = [
            {"param": e["param"], "goodput_mean": sum(e["gp"]) / len(e["gp"]), "seeds": len(e["gp"])} for e in rows[:5]]
json.dump({"choice": choice, "top5": detail}, open(A.out, "w"), indent=1)
for sch, by in choice.items():
    for scen, bl in by.items():
        print(sch, scen, " ".join(f"{lam}:{json.dumps(p)}" for lam, p in sorted(bl.items())))
