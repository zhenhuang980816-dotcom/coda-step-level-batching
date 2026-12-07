# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Sweep tables: capacities, capacity ratios against the reference scheme and paired per-seed statistics.

python sweep_tables.py --out OUTDIR --tag P1 [--ref CoDA] [--params '{"T1": {...}}']
Reads OUTDIR/runs/<scen>/<scheme>/*.json.gz and OUTDIR/ub/*.json and writes
  OUTDIR/plot_<tag>.json and .csv : one row per (scheme, scenario, rate) with the seed means and the per-seed values of
      on-time rate, interactive and per-tier on-time rates, fidelity (image cosine of on-time requests), mean end-to-end
      latency, mean batch, GPU busy fraction, decision time mean / p99 / max, certificate gap, started-request violation
      rate, share of the downlink in the end-to-end latency of on-time requests;
  OUTDIR/stats_<tag>.json and .md : per scheme and scenario the capacity of the seed-mean curve, the capacity of every
      seed's own curve (threshold 0.95, linear interpolation, flags for censoring), and the paired per-seed differences
      ref - scheme (absolute and relative), their mean and 95% t interval over the seeds.
"""
import argparse
import csv
import glob
import gzip
import json
import math
import os

import numpy as np
from scipy import stats as sst

from metrics import capacity

F = ["goodput", "goodput_inter", "goodput_s8", "goodput_s15", "goodput_s25", "q_cos_ontime", "q_clip_ontime", "mean_e2e",
     "mean_batch", "gpu_util", "rt_mean", "rt_p99", "rt_max", "cert_mean", "commit_viol_rate", "dl_share",
     "goodput_fix", "frac_inc_ontime", "frac_dec_ontime", "q_cos_ontime_fix"]  # last four: start-step accounting


def load(out):
    pts = {}
    for f in sorted(glob.glob(os.path.join(out, "runs", "*", "*", "*.json.gz"))):
        with gzip.open(f, "rt") as fh:
            d = json.load(fh)
        m, s, rq = d["meta"], d["summary"], d["req"]
        sh = [(rq["dl_end"][j] - rq["gen"][j]) / (rq["dl_end"][j] - rq["a"][j]) for j in range(len(rq["a"]))
              if rq["ontime"][j] and rq["dl_end"][j] - rq["a"][j] > 0]
        rec = {k: s.get(k) for k in F if k in s}
        rec.update({"rt_mean": s["rt_ms"]["mean"], "rt_p99": s["rt_ms"]["p99"], "rt_max": s["rt_ms"]["max"],
                    "cert_mean": s.get("sched", {}).get("cert_mean"), "dl_share": float(np.mean(sh)) if sh else None,
                    "param": m["param"]})
        pts.setdefault(m["scen"], {}).setdefault(m["scheme"], {}).setdefault(float(m["lam"]), {})[int(m["seed"])] = rec
    for f in sorted(glob.glob(os.path.join(out, "ub", "*.json"))):
        u = json.load(open(f))
        pts.setdefault(u["scen"], {}).setdefault("UB", {}).setdefault(float(u["lam"]), {})[int(u["seed"])] = {"goodput": u["goodput"]}
    return pts


def gv(rec):  # capacity basis: tier-meeting on-time rate when recorded, else the on-time rate (LP bound)
    return rec["goodput_fix"] if rec.get("goodput_fix") is not None else rec["goodput"]


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None, "lo": None, "hi": None}
    h = sst.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
    return {"n": n, "mean": float(x.mean()), "lo": float(x.mean() - h), "hi": float(x.mean() + h), "sd": float(x.std(ddof=1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref", default="CoDA")
    ap.add_argument("--params", default="{}")
    A = ap.parse_args()
    params = json.load(open(A.params[1:])) if A.params.startswith("@") else json.loads(A.params)  # @file: sweep2 params
    pts = load(A.out)
    rows, st = [], {}
    for scen, bys in sorted(pts.items()):
        st[scen] = {}
        for sch, byl in sorted(bys.items()):
            lams = sorted(byl)
            for lam in lams:
                seeds = sorted(byl[lam])
                row = {"scheme": sch, "scen": scen, "params": params.get(scen, {}), "lam": lam, "seeds": seeds}
                for k in F:
                    vals = [byl[lam][s].get(k) for s in seeds]
                    if all(v is None for v in vals):
                        continue
                    vv = [v for v in vals if v is not None]
                    row[k] = float(np.mean(vv))
                    row[k + "_seeds"] = vals
                rows.append(row)
            gm = [float(np.mean([gv(byl[l][s]) for s in byl[l]])) for l in lams]
            allseeds = sorted({s for l in lams for s in byl[l]})
            per = {}
            for s in allseeds:
                ls = [l for l in lams if s in byl[l]]
                if len(ls) == len(lams):
                    per[s] = capacity(ls, [gv(byl[l][s]) for l in ls])
            st[scen][sch] = {"lams": lams, "goodput_mean": gm, "capacity": capacity(lams, gm), "capacity_seeds": per}
        ref = st[scen].get(A.ref)
        if ref:
            for sch, v in st[scen].items():
                if sch == A.ref:
                    continue
                common = sorted(set(ref["capacity_seeds"]) & set(v["capacity_seeds"]))
                da = [ref["capacity_seeds"][s]["cap"] - v["capacity_seeds"][s]["cap"] for s in common]
                dr = [ref["capacity_seeds"][s]["cap"] / v["capacity_seeds"][s]["cap"] - 1.0 for s in common
                      if v["capacity_seeds"][s]["cap"] > 0]
                cens = [s for s in common if ref["capacity_seeds"][s]["flag"] != "=" or v["capacity_seeds"][s]["flag"] != "="]
                v["paired_vs_ref"] = {"seeds": common, "abs": tci(da), "rel": tci(dr), "censored_seeds": cens}
                rc, vc = ref["capacity"], v["capacity"]  # ratio of the seed-mean curve capacities, minus 1
                if vc["cap"] > 0:
                    v["curve_ratio_vs_ref"] = {"ratio": rc["cap"] / vc["cap"] - 1.0, "ref_flag": rc["flag"], "flag": vc["flag"]}
    with open(os.path.join(A.out, f"plot_{A.tag}.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    keys = ["scheme", "scen", "lam"] + F
    with open(os.path.join(A.out, f"plot_{A.tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys + ["seeds"])
        for r in rows:
            w.writerow([r.get(k) for k in keys] + [":".join(map(str, r["seeds"]))])
    json.dump(st, open(os.path.join(A.out, f"stats_{A.tag}.json"), "w"), indent=1)
    L = []
    for scen, by in st.items():
        L.append(f"\n### {scen}\n")
        L.append(f"| Scheme | Capacity (seed-mean curve) | Capacity ratio ({A.ref} / scheme − 1) | Mean per-seed capacity | {A.ref} minus scheme (paired per seed, mean and 95% t-interval) | Relative difference, mean and interval | Censored seeds |")
        L.append("|---|---|---|---|---|---|---|")
        for sch, v in sorted(by.items(), key=lambda z: -z[1]["capacity"]["cap"]):
            c = v["capacity"]
            cs = [x["cap"] for x in v["capacity_seeds"].values()]
            p = v.get("paired_vs_ref")
            fl = {"=": "", ">=": "≥", "<": "<"}[c["flag"]]
            cr = v.get("curve_ratio_vs_ref")
            if cr:  # a censored curve makes the ratio a bound: "<" capacity of the other side -> ratio is a lower bound
                lb = cr["flag"] == "<" or cr["ref_flag"] == ">="
                ub = cr["flag"] == ">=" or cr["ref_flag"] == "<"
                crs = ("≥" if lb and not ub else "≤" if ub and not lb else "") + f"{100 * cr['ratio']:+.1f}%"
            else:
                crs = ""
            if p and p["abs"]["n"]:
                pa, pr = p["abs"], p["rel"]
                ps = f"{pa['mean']:+.3f} [{pa['lo']:+.3f}, {pa['hi']:+.3f}]" if pa["lo"] is not None else f"{pa['mean']:+.3f}"
                rs = f"{100 * pr['mean']:+.1f}% [{100 * pr['lo']:+.1f}%, {100 * pr['hi']:+.1f}%]" if pr["lo"] is not None else ""
                L.append(f"| {sch} | {fl}{c['cap']:.3f} | {crs} | {np.mean(cs):.3f} | {ps} | {rs} | {len(p['censored_seeds'])} |")
            else:
                L.append(f"| {sch} | {fl}{c['cap']:.3f} | {crs} | {np.mean(cs) if cs else float('nan'):.3f} | | | |")
    open(os.path.join(A.out, f"stats_{A.tag}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
