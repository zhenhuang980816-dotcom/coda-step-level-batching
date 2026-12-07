# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Aggregate run outputs of the simulator.

python metrics.py --out OUTDIR      reads OUTDIR/runs/<scen>/<scheme>/*.json.gz and OUTDIR/ub/*.json,
writes OUTDIR/summary.json and OUTDIR/table.md.
Capacity = largest arrival rate whose seed-averaged on-time rate is >= 0.95, linear interpolation between grid points
(same definition as the rough estimate); flag ">=" when the whole grid is above the threshold, "<" when the first point is below.
"""
import argparse
import glob
import gzip
import json
import os

import numpy as np

FIELDS = ["goodput", "goodput_inter", "goodput_normal", "goodput_s8", "goodput_s15", "goodput_s25", "q_clip_ontime",
          "q_cos_ontime", "mean_steps_ontime", "mean_e2e", "gpu_util", "mean_batch", "frac_rejected", "frac_removed",
          "frac_dropped", "frac_late", "frac_stuck", "calls", "commit_viol_rate", "commit_viol", "n_started",
          # quality accounting of requests whose step count changes after the start (startrec.start_metrics)
          "goodput_fix", "q_cos_ontime_fix", "q_clip_ontime_fix", "frac_inc_ontime", "frac_dec_ontime", "n_inc_ontime",
          "n_dec_ontime", "n_ontime"]
SCHED_FIELDS = ["cert_mean", "cert_max", "cert_pos_frac", "viol_dec_frac", "k_mean", "steps_added", "rho_mean",
                "viol_per_decision", "fallback_calls", "fallback", "rounds", "mean_round_batch", "removed_per_decision"]


def capacity(lams, g, thr=0.95, rule="last"):
    """rule "last" = largest rate of the curve with g >= thr (interpolated towards the next grid point), flag
    ">=" when the last grid point is still >= thr, "<" when no point is; rule "first" = the earlier first-crossing rule"""
    lams, g = np.asarray(lams, float), np.asarray(g, float)
    o = np.argsort(lams)
    lams, g = lams[o], g[o]
    if rule == "last":
        above = np.where(g >= thr)[0]
        if len(above) == 0:
            return {"cap": float(lams[0]), "flag": "<"}
        i = above[-1]
        if i == len(lams) - 1:
            return {"cap": float(lams[-1]), "flag": ">="}
        l0, l1, g0, g1 = lams[i], lams[i + 1], g[i], g[i + 1]
        return {"cap": float(l0 + (g0 - thr) / (g0 - g1) * (l1 - l0)), "flag": "="}
    below = np.where(g < thr)[0]
    if len(below) == 0:
        return {"cap": float(lams[-1]), "flag": ">="}
    i = below[0]
    if i == 0:
        return {"cap": float(lams[0]), "flag": "<"}
    l0, l1, g0, g1 = lams[i - 1], lams[i], g[i - 1], g[i]
    return {"cap": float(l0 + (g0 - thr) / (g0 - g1) * (l1 - l0)), "flag": "="}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def collect(out):
    pts = {}
    for f in sorted(glob.glob(os.path.join(out, "runs", "*", "*", "*.json.gz"))):
        with gzip.open(f, "rt") as fh:
            doc = json.load(fh)
        m, s = doc["meta"], doc["summary"]
        rec = {"seed": m["seed"], "n": m["n"], "param": m["param"], "wall_s": m.get("wall_s")}
        for k in FIELDS:
            rec[k] = s.get(k)
        rec["rt_mean"] = s["rt_ms"]["mean"]
        rec["rt_p99"] = s["rt_ms"]["p99"]
        rec["rt_max"] = s["rt_ms"]["max"]
        rec["rt_arr_mean"] = s["rt_arr_ms"]["mean"]
        for k in SCHED_FIELDS:
            if k in s.get("sched", {}):
                rec["sched_" + k] = s["sched"][k]
        rec["grid"] = [{"param": g["param"], "goodput": g["summary"]["goodput"]} for g in doc["grid"]]
        pts.setdefault(m["scen"], {}).setdefault(m["scheme"], {}).setdefault(float(m["lam"]), []).append(rec)
    return pts


def summarize(out):
    pts = collect(out)
    S = {}
    for scen, bys in pts.items():
        S[scen] = {}
        for sch, byl in bys.items():
            lams = sorted(byl)
            v = {"lams": lams, "seeds": [sorted(r["seed"] for r in byl[l]) for l in lams]}
            keys = FIELDS + ["rt_mean", "rt_arr_mean", "wall_s"] + ["sched_" + k for k in SCHED_FIELDS]
            for k in keys:
                col = [_mean([r.get(k) for r in byl[l]]) for l in lams]
                if any(c is not None for c in col):
                    v[k] = col
            v["rt_p99_max"] = [max(r["rt_p99"] for r in byl[l]) for l in lams]
            v["rt_max"] = [max(r["rt_max"] for r in byl[l]) for l in lams]
            v["params"] = [[r["param"] for r in sorted(byl[l], key=lambda z: z["seed"])] for l in lams]
            # last crossing of the tier-meeting on-time rate (requests lowered after the start not counted)
            gbase = v["goodput_fix"] if v.get("goodput_fix") and all(x is not None for x in v["goodput_fix"]) else v["goodput"]
            v["capacity"] = capacity(lams, gbase)
            v["capacity_basis"] = "goodput_fix" if gbase is not v["goodput"] else "goodput"
            v["capacity_old"] = capacity(lams, v["goodput"], rule="first")  # earlier first-crossing rule, kept for comparison
            allr = [r for l in lams for r in byl[l]]
            if all(r.get("n_ontime") is not None for r in allr):
                no = max(sum(r["n_ontime"] for r in allr), 1)
                v["frac_inc_ontime_pooled"] = sum(r["n_inc_ontime"] for r in allr) / no
                v["frac_dec_ontime_pooled"] = sum(r["n_dec_ontime"] for r in allr) / no
                v["n_inc_ontime_total"] = sum(r["n_inc_ontime"] for r in allr)
                v["n_dec_ontime_total"] = sum(r["n_dec_ontime"] for r in allr)
                v["n_ontime_total"] = sum(r["n_ontime"] for r in allr)
                v["capacity_fix"] = capacity(lams, v["goodput_fix"])
            if all(r.get("n_started") is not None for r in allr):
                v["commit_viol_pooled"] = sum(r["commit_viol"] for r in allr) / max(sum(r["n_started"] for r in allr), 1)
            v["rt_mean_all"] = float(np.mean([r["rt_mean"] for r in allr]))
            S[scen][sch] = v
    ub = {}
    for f in sorted(glob.glob(os.path.join(out, "ub", "*.json"))):
        r = json.load(open(f))
        ub.setdefault(r["scen"], []).append({"lam": r["lam"], "seed": r["seed"], "goodput": r["goodput"],
                                             "time_s": r["time_s"], "nvar": r["nvar"]})
    return {"schemes": S, "ub": ub}


def fmt_cap(c):
    return {"=": "", ">=": "≥", "<": "<"}[c["flag"]] + f"{c['cap']:.3f}"


def table(summ, order=None):
    S = summ["schemes"]
    L = []
    scens = sorted(S)
    allsch = sorted({s for sc in scens for s in S[sc]})
    if order:
        allsch = [s for s in order if s in allsch] + [s for s in allsch if s not in order]
    L.append("## Capacity (req/s, largest arrival rate with tier-meeting on-time rate >= 95%, last crossing of the seed-averaged curve)\n")
    L.append("| Scheme | " + " | ".join(scens) + " |")
    L.append("|---|" + "---|" * len(scens))
    for sch in allsch:
        L.append(f"| {sch} | " + " | ".join(fmt_cap(S[sc][sch]["capacity"]) if sch in S[sc] else "–" for sc in scens) + " |")
    if any("capacity_fix" in S[sc][s] for sc in scens for s in S[sc]):
        L.append("\n## On-time requests whose step count changed after the start (all points pooled) and capacity under both rules\n")
        L.append("| Scenario | Scheme | On-time requests | Raised after start | Lowered after start | Capacity (first crossing, on-time rate) | Capacity (last crossing, tier-meeting on-time rate) |")
        L.append("|---|---|---|---|---|---|---|")
        for sc in scens:
            for sch in allsch:
                v = S[sc].get(sch)
                if not v or "capacity_fix" not in v:
                    continue
                no = v["n_ontime_total"]
                L.append(f"| {sc} | {sch} | {no:.0f} | {v['n_inc_ontime_total']} ({100 * v['frac_inc_ontime_pooled']:.2f}%) | "
                         f"{v['n_dec_ontime_total']} ({100 * v['frac_dec_ontime_pooled']:.2f}%) | {fmt_cap(v['capacity_old'])} | "
                         f"{fmt_cap(v['capacity'])} |")
    for sc in scens:
        lams = sorted({l for v in S[sc].values() for l in v["lams"]})
        for fld, title, f in (("goodput", "on-time rate", "{:.3f}"), ("goodput_inter", "on-time rate of interactive requests", "{:.3f}"),
                              ("goodput_s8", "on-time rate of the 8-step tier", "{:.3f}"), ("goodput_s15", "on-time rate of the 15-step tier", "{:.3f}"),
                              ("goodput_s25", "on-time rate of the 25-step tier", "{:.3f}"), ("commit_viol_rate", "miss rate of admitted (started) requests", "{:.4f}"),
                              ("goodput_fix", "tier-meeting on-time rate (requests lowered after the start not counted)", "{:.3f}"),
                              ("frac_inc_ontime", "share of on-time requests raised after the start", "{:.4f}"),
                              ("frac_dec_ontime", "share of on-time requests lowered after the start", "{:.4f}"),
                              ("q_cos_ontime_fix", "fidelity (image cosine, raised at the start step count, lowered not counted)", "{:.4f}"),
                              ("q_clip_ontime", "mean CLIP of on-time requests", "{:.3f}"),
                              ("q_cos_ontime", "mean image cosine of on-time requests", "{:.4f}"), ("mean_e2e", "mean end-to-end latency of on-time requests (s)", "{:.2f}"),
                              ("mean_batch", "mean batch size", "{:.2f}"), ("gpu_util", "GPU utilisation", "{:.3f}"),
                              ("rt_mean", "mean runtime per decision (ms)", "{:.3f}"), ("sched_cert_mean", "mean certificate gap per decision", "{:.3f}")):
            rows = [s for s in allsch if s in S[sc] and fld in S[sc][s]]
            if not rows:
                continue
            L.append(f"\n## {sc}: {title}\n")
            L.append("| Scheme | " + " | ".join(f"λ={x:g}" for x in lams) + " |")
            L.append("|---|" + "---|" * len(lams))
            for s in rows:
                gm = dict(zip(S[sc][s]["lams"], S[sc][s][fld]))
                L.append(f"| {s} | " + " | ".join(f.format(gm[x]) if gm.get(x) is not None else "–" for x in lams) + " |")
    if summ["ub"]:
        L.append("\n## LP upper bound (single points)\n")
        for sc, rs in summ["ub"].items():
            for r in rs:
                L.append(f"- {sc} λ={r['lam']:g} seed={r['seed']}: {r['goodput']:.4f} ({r['nvar']} variables, {r['time_s']:.0f} s)")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--order", default="")
    A = ap.parse_args()
    summ = summarize(A.out)
    json.dump(summ, open(os.path.join(A.out, "summary.json"), "w"), indent=1)
    md = table(summ, A.order.split(",") if A.order else None)
    open(os.path.join(A.out, "table.md"), "w").write(md)
    print(md)
