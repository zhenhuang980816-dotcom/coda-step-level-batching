# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Collect training, validation and evaluation figures of the DRL baselines.

python summarize.py --out OUT      (after evaluate.py and sim/metrics.py --out OUT/eval)
Writes OUT/drl_summary.json and OUT/drl_summary.md: per model the training budget (environment steps, gradient
updates, episodes, wall time), the selected checkpoint, the validation curve, capacity and on-time rates from
OUT/eval/summary.json, and the pooled per-decision inference time over all evaluation runs.
"""
import argparse
import glob
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rollout import SCHEME, read_jsonl  # noqa: E402


def pooled(xs):
    x = np.asarray(xs, float)
    if x.size == 0:
        return None
    return {"n": int(x.size), "mean": float(x.mean()), "p50": float(np.percentile(x, 50)),
            "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    tr_root, ev = os.path.join(A.out, "train"), os.path.join(A.out, "eval")
    summ = json.load(open(os.path.join(ev, "summary.json")))["schemes"] if os.path.exists(
        os.path.join(ev, "summary.json")) else {}
    res = {}
    for d in sorted(os.listdir(tr_root)):
        algo, scen = d.split("_")
        p = os.path.join(tr_root, d)
        r = {"algo": algo, "scen": scen, "scheme": SCHEME[algo]}
        if os.path.exists(os.path.join(p, "train_done.json")):
            td = json.load(open(os.path.join(p, "train_done.json")))
            r["train"] = {k: td.get(k) for k in ("stop", "env_steps", "updates", "episodes", "rounds", "wall_s", "device")}
        if os.path.exists(os.path.join(p, "best.json")):
            r["best"] = json.load(open(os.path.join(p, "best.json")))
        val = [v for v in read_jsonl(os.path.join(p, "val.jsonl")) if "mean_ontime" in v]
        r["val_curve"] = [{"env_steps": v["env_steps"], "wall_s": v["wall_s"], "mean_ontime": v["mean_ontime"],
                           "mean_goodput": v["mean_goodput"]} for v in sorted(val, key=lambda v: v["env_steps"])]
        eps = [e for e in read_jsonl(os.path.join(p, "train.jsonl")) if e.get("type") == "ep"]
        if eps:
            g = np.array([e["goodput"] for e in eps])
            w = max(1, len(eps) // 20)
            r["train_goodput_ma"] = [{"ep_end": int(i + w), "env_steps": eps[min(i + w, len(eps)) - 1]["env_steps"],
                                      "goodput": float(g[i:i + w].mean())} for i in range(0, len(eps), w)]
            r["train_seeds"] = [int(min(e["seed"] for e in eps)), int(max(e["seed"] for e in eps))]
        sv = summ.get(scen, {}).get(SCHEME[algo])
        if sv:
            r["eval"] = {k: sv.get(k) for k in ("lams", "capacity", "goodput", "goodput_inter", "goodput_s8",
                                                "goodput_s15", "goodput_s25", "commit_viol_rate", "commit_viol_pooled",
                                                "mean_batch", "q_cos_ontime", "rt_mean", "rt_p99_max", "rt_max")}
        rc, ra = [], []
        for f in sorted(glob.glob(os.path.join(ev, "runs", scen, SCHEME[algo], "*.json.gz"))):
            with gzip.open(f, "rt") as fh:
                doc = json.load(fh)
            rc += doc["rt"]["call_ms"]
            ra += doc["rt"]["arr_ms"]
        r["infer_ms"] = {"call": pooled(rc), "arrival": pooled(ra), "all": pooled(rc + ra)}
        res[d] = r
    json.dump(res, open(os.path.join(A.out, "drl_summary.json"), "w"), indent=1)
    L = ["# DRL baselines\n", "| Model | Capacity | Env steps | Gradient updates | Episodes | Training wall time (min) | Selected checkpoint steps | Wall time at selection (min) | "
         "Mean on-time requests (validation) | Mean inference ms | p99 ms |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d, r in res.items():
        c = r.get("eval", {}).get("capacity") or {}
        cap = ({"=": "", ">=": "≥", "<": "<"}[c["flag"]] + f"{c['cap']:.3f}") if c else "–"
        t, b, im = r.get("train", {}), r.get("best", {}), (r.get("infer_ms") or {}).get("all") or {}
        L.append(f"| {d} | {cap} | {t.get('env_steps', '–')} | {t.get('updates', '–')} | {t.get('episodes', '–')} | "
                 f"{(t.get('wall_s') or 0) / 60:.1f} | {b.get('env_steps', '–')} | {(b.get('wall_s') or 0) / 60:.1f} | "
                 f"{b.get('mean_ontime', float('nan')):.2f} | {im.get('mean', float('nan')):.3f} | "
                 f"{im.get('p99', float('nan')):.3f} |")
    for d, r in res.items():
        L.append(f"\n## {d} validation curve (env steps: mean on-time requests / on-time rate)\n")
        L.append(", ".join(f"{v['env_steps']}: {v['mean_ontime']:.1f}/{v['mean_goodput']:.3f}" for v in r["val_curve"]))
        if r.get("eval"):
            e = r["eval"]
            L.append(f"\nOn-time rate versus λ ({', '.join(f'{x:g}' for x in e['lams'])}): "
                     + ", ".join(f"{x:.3f}" for x in e["goodput"]))
    open(os.path.join(A.out, "drl_summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
