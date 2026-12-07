# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Independent recheck (does not import any simulator module).

python recheck.py --out OUTDIR [--timing ../data/timing_v100_s4.json]
From the per-request and per-call logs only:
  1. recompute every request's on-time flag (generated, steps >= s_min, downlink end <= deadline) and compare with the
     logged flag and status, and the run's on-time rate with the logged summary;
  2. check the call log: members <= 32 and distinct, calls do not overlap, each request's step count equals the number
     of calls it was in, first call >= arrival and = logged start, generation end >= last call end + decode, downlink
     end >= generation end + transmission time (fdma: tx / share), call durations = T(members) + TE(new starts)
     recomputed from the timing file (measured timing only);
  3. recompute per (scenario, scheme, rate) the seed means of the on-time rate, the interactive and per-tier rates,
     and the capacity with an independently written interpolation, and compare with OUTDIR/summary.json.
Writes OUTDIR/recheck.json and prints the counts of failed checks.
"""
import argparse
import glob
import gzip
import json
import math
import os

import numpy as np

TOL = 1e-9


def unet_time_fn(timing_path):
    tj = json.load(open(timing_path))
    u = [r for r in tj["timing"]["unet"] if not r.get("oom")]
    xs = [float(r["latents"]) for r in u]
    ys = [float(r["mean_s"]) for r in u]
    te = {int(r["prompts"]): float(r["mean_s"]) for r in tj["timing"]["te"]}
    tk = sorted(te)
    dec = float([r for r in tj["timing"]["vae"] if not r.get("oom")][0]["mean_s"])

    def T(r):
        return float(np.interp(2.0 * r, xs, ys))

    def TE(m):
        if m <= 0:
            return 0.0
        q, rr = divmod(m, 8)
        t = q * te[16]
        if rr:
            t += float(np.interp(2.0 * rr, [float(k) for k in tk], [te[k] for k in tk]))
        return t

    return T, TE, dec


_TF = {}


def tfn_for(meta, default):
    """the call-duration model of a run from its meta (timing file; synth alpha, beta with the file's decode and
    text encoding); runs without a usable timing file fall back to --timing (synth with its own decode: not checked)"""
    tp, sy = meta.get("timing"), meta.get("synth")
    key = (tp, json.dumps(sy, sort_keys=True) if sy else None)
    if key not in _TF:
        f = default if not sy else None
        if tp and os.path.exists(tp):
            T, TE, dec = unet_time_fn(tp)
            if not sy:
                f = (T, TE, dec)
            elif "alpha" in sy and "beta" in sy and "dec" not in sy and "te16" not in sy:
                a, b = float(sy["alpha"]), float(sy["beta"])
                f = (lambda r, a=a, b=b: a + b * r, TE, dec)
        _TF[key] = f
    return _TF[key]


def cap_interp(lams, gs, thr=0.95, rule="last"):
    """capacity at the last crossing (independent of metrics.capacity): last grid point with g >= thr, interpolated
    towards the next point"""
    pairs = sorted(zip(lams, gs))
    if rule == "last":
        last = None
        for idx, (lam, g) in enumerate(pairs):
            if g >= thr:
                last = idx
        if last is None:
            return pairs[0][0], "<"
        if last == len(pairs) - 1:
            return pairs[-1][0], ">="
        (l0, g0), (l1, g1) = pairs[last], pairs[last + 1]
        return l0 + (l1 - l0) * (g0 - thr) / (g0 - g1), "="
    prev = None
    for lam, g in pairs:
        if g < thr:
            if prev is None:
                return lam, "<"
            l0, g0 = prev
            return l0 + (lam - l0) * (g0 - thr) / (g0 - g), "="
        prev = (lam, g)
    return pairs[-1][0], ">="


def check_run(doc, Tfn):
    m, s, rq, cl = doc["meta"], doc["summary"], doc["req"], doc["calls"]
    n = len(rq["a"])
    fails = []
    # 1. on-time flags
    ont = []
    for j in range(n):
        ok = (rq["gen"][j] is not None and rq["dl_end"][j] is not None and rq["steps"][j] >= rq["smin"][j]
              and rq["dl_end"][j] <= rq["d"][j] + TOL)
        ont.append(ok)
        if ok != bool(rq["ontime"][j]):
            fails.append(f"ontime flag j={j}")
        if ok != (rq["status"][j] == "ontime"):
            fails.append(f"status j={j} {rq['status'][j]}")
    gp = sum(ont) / n if n else 1.0
    if abs(gp - s["goodput"]) > 1e-12:
        fails.append(f"goodput {gp} vs {s['goodput']}")
    nst = sum(1 for j in range(n) if rq["start"][j] is not None)
    ncv = sum(1 for j in range(n) if rq["start"][j] is not None and not ont[j])
    if "commit_viol" in s and (ncv != s["commit_viol"] or nst != s["n_started"]):
        fails.append(f"commit violations {ncv}/{nst} vs {s['commit_viol']}/{s['n_started']}")
    # 2. call log
    cnt = [0] * n
    first = [None] * n
    last_end = [None] * n
    pos = 0
    prev_end = -math.inf
    for c in range(len(cl["t"])):
        t, nb, dur = cl["t"][c], cl["nb"][c], cl["dur"][c]
        mem = cl["mem"][pos:pos + nb]
        pos += nb
        if nb > 32 or len(set(mem)) != nb:
            fails.append(f"call {c} members")
        if t < prev_end - 1e-9:
            fails.append(f"call {c} overlaps")
        newst = 0
        for j in mem:
            if first[j] is None:
                first[j] = t
                newst += 1
            cnt[j] += 1
            last_end[j] = t + dur
        if Tfn is not None:
            T, TE, _ = Tfn
            if abs(dur - (T(nb) + TE(newst))) > 1e-9:
                fails.append(f"call {c} duration {dur} vs {T(nb) + TE(newst)}")
        prev_end = t + dur
    if pos != len(cl["mem"]):
        fails.append("member list length")
    dec = Tfn[2] if Tfn is not None else 0.0
    for j in range(n):
        if cnt[j] != rq["steps"][j]:
            fails.append(f"steps j={j} {cnt[j]} vs {rq['steps'][j]}")
        if first[j] is not None:
            if first[j] < rq["a"][j] - 1e-9:
                fails.append(f"start before arrival j={j}")
            if rq["start"][j] is None or abs(first[j] - rq["start"][j]) > 1e-9:
                fails.append(f"start j={j}")
        if rq["gen"][j] is not None:
            if last_end[j] is None or rq["gen"][j] < last_end[j] + dec - 1e-9:
                fails.append(f"gen before last call + decode j={j}")
            if rq["dl_end"][j] is not None:
                txj = rq["tx"][j] / (rq["share"][j] if m.get("dl_mode") == "fdma" or s.get("dl_mode") == "fdma" else 1.0)
                if rq["dl_end"][j] < rq["gen"][j] + txj - 1e-9:
                    fails.append(f"downlink too short j={j}")
    # per-class rates
    out = {"goodput": gp, "commit_viol_rate": ncv / max(nst, 1)}
    ts = rq.get("tgt_start")
    if ts is not None:  # step changes after the start and the start-step quality accounting
        inc = sum(1 for j in range(n) if ont[j] and ts[j] is not None and rq["steps"][j] > ts[j])
        dcr = sum(1 for j in range(n) if ont[j] and ts[j] is not None and rq["steps"][j] < ts[j])
        keep = [min(rq["steps"][j], ts[j]) if ts[j] is not None else rq["steps"][j] for j in range(n)
                if ont[j] and not (ts[j] is not None and rq["steps"][j] < ts[j])]
        if any(ont[j] and ts[j] is None for j in range(n)):
            fails.append("on-time request without a start target")
        out["goodput_fix"] = len(keep) / n if n else 1.0
        no = max(sum(ont), 1)
        out["frac_inc_ontime"], out["frac_dec_ontime"] = inc / no, dcr / no
        for k, val in (("n_inc_ontime", inc), ("n_dec_ontime", dcr)):
            if k in s and s[k] != val:
                fails.append(f"{k} {val} vs {s[k]}")
        if "goodput_fix" in s and abs(out["goodput_fix"] - s["goodput_fix"]) > 1e-12:
            fails.append(f"goodput_fix {out['goodput_fix']} vs {s['goodput_fix']}")
        qt = m.get("qtab")
        if qt is not None and "q_cos_ontime_fix" in s:
            q = (sum(qt["cos"][min(x, qt["smax"])] for x in keep) / len(keep)) if keep else None
            if (q is None) != (s["q_cos_ontime_fix"] is None) or (q is not None and abs(q - s["q_cos_ontime_fix"]) > 1e-12):
                fails.append(f"q_cos_ontime_fix {q} vs {s['q_cos_ontime_fix']}")
    inter = [j for j in range(n) if rq["inter"][j]]
    if inter:
        out["goodput_inter"] = sum(ont[j] for j in inter) / len(inter)
    for sv in sorted(set(rq["smin"])):
        ids = [j for j in range(n) if rq["smin"][j] == sv]
        out[f"goodput_s{sv}"] = sum(ont[j] for j in ids) / len(ids)
    return fails, out


def _g(r):  # tier-meeting on-time rate recomputed from the logs, else the on-time rate
    return r["goodput_fix"] if r.get("goodput_fix") is not None else r["goodput"]


def recheck_stats(out, agg):
    """independent recomputation of the per-seed capacities and paired intervals of every stats_*.json in out"""
    from scipy import stats as sst
    res, worst, nfile = {}, 0.0, 0
    for f in sorted(glob.glob(os.path.join(out, "stats_*.json"))):
        nfile += 1
        st = json.load(open(f))
        tag = os.path.basename(f)[6:-5]
        bad = []
        for scen, by in st.items():
            caps, curve = {}, {}
            for sch, v in by.items():
                byl = agg.get((scen, sch))
                if byl is None:
                    continue  # UB: LP values are not recomputed here
                lams = sorted(byl)
                curve[sch] = cap_interp(lams, [sum(_g(r) for r in byl[l]) / len(byl[l]) for l in lams])[0]
                seeds = sorted({r["seed"] for l in lams for r in byl[l]})
                cs = {}
                for s in seeds:
                    g = [next((_g(r) for r in byl[l] if r["seed"] == s), None) for l in lams]
                    if None not in g:
                        cs[s] = cap_interp(lams, g)[0]
                caps[sch] = cs
                for s, c in cs.items():
                    c0 = v["capacity_seeds"].get(str(s), {}).get("cap")
                    if c0 is None or abs(c0 - c) > 1e-9:
                        bad.append(f"{scen}/{sch}/seed{s} cap {c} vs {c0}")
                    else:
                        worst = max(worst, abs(c0 - c))
            rn = next((s_ for s_, v_ in by.items() if "paired_vs_ref" not in v_ and s_ in caps), "CoDA")  # reference of the file
            ref = caps.get(rn)
            for sch, v in by.items():  # ratio of the seed-mean curve capacities
                cr = v.get("curve_ratio_vs_ref")
                if cr is None or rn not in curve or sch not in curve or curve[sch] <= 0:
                    continue
                val = curve[rn] / curve[sch] - 1.0
                if abs(val - cr["ratio"]) > 1e-9:
                    bad.append(f"{scen}/{sch} curve ratio {val} vs {cr['ratio']}")
                else:
                    worst = max(worst, abs(val - cr["ratio"]))
            for sch, v in by.items():
                p = v.get("paired_vs_ref")
                if not p or ref is None or sch not in caps:
                    continue
                common = sorted(set(ref) & set(caps[sch]))
                d = [ref[s] - caps[sch][s] for s in common]
                if len(d) >= 2:
                    mu = sum(d) / len(d)
                    sd = (sum((x - mu) ** 2 for x in d) / (len(d) - 1)) ** 0.5
                    h = sst.t.ppf(0.975, len(d) - 1) * sd / len(d) ** 0.5
                    for name, val in (("mean", mu), ("lo", mu - h), ("hi", mu + h)):
                        if abs(val - p["abs"][name]) > 1e-9:
                            bad.append(f"{scen}/{sch} paired {name} {val} vs {p['abs'][name]}")
                        else:
                            worst = max(worst, abs(val - p["abs"][name]))
        res[tag] = {"mismatches": bad[:20], "n_mismatch": len(bad)}
    res["summary"] = {"files": nfile, "mismatches": sum(v["n_mismatch"] for k, v in res.items() if k != "summary"),
                      "max_diff": worst}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--timing", default="")
    A = ap.parse_args()
    files = sorted(glob.glob(os.path.join(A.out, "runs", "*", "*", "*.json.gz")))
    Tfn_meas = unet_time_fn(A.timing) if A.timing else None
    agg, allfails = {}, {}
    nchk = 0
    for f in files:
        with gzip.open(f, "rt") as fh:
            doc = json.load(fh)
        Tfn = tfn_for(doc["meta"], Tfn_meas)
        fails, rates = check_run(doc, Tfn)
        nchk += 1
        if fails:
            allfails[os.path.relpath(f, A.out)] = fails[:20] + ([f"... {len(fails) - 20} more"] if len(fails) > 20 else [])
        m = doc["meta"]
        rates["seed"] = int(m["seed"])
        agg.setdefault((m["scen"], m["scheme"]), {}).setdefault(float(m["lam"]), []).append(rates)
    stats_cmp = recheck_stats(A.out, agg)
    if not os.path.exists(os.path.join(A.out, "summary.json")):
        json.dump({"runs_checked": nchk, "runs_with_failures": len(allfails), "failures": allfails, "stats": stats_cmp},
                  open(os.path.join(A.out, "recheck.json"), "w"), indent=1)
        print(f"RECHECK runs={nchk} runs_with_failures={len(allfails)} stats={stats_cmp.get('summary')}")
        return
    summ = json.load(open(os.path.join(A.out, "summary.json")))["schemes"]
    cmp, worst = [], 0.0
    for (scen, sch), byl in sorted(agg.items()):
        lams = sorted(byl)
        mine = {}
        for k in ("goodput", "goodput_inter", "goodput_s8", "goodput_s15", "goodput_s25", "commit_viol_rate", "goodput_fix",
                  "frac_inc_ontime", "frac_dec_ontime"):
            col = []
            for l in lams:
                vals = [r[k] for r in byl[l] if k in r]
                col.append(sum(vals) / len(vals) if vals else None)
            mine[k] = col
        gb = mine["goodput_fix"] if all(x is not None for x in mine["goodput_fix"]) else mine["goodput"]  # capacity basis
        cap, flag = cap_interp(lams, gb)
        ref = summ.get(scen, {}).get(sch)
        rec = {"scen": scen, "scheme": sch, "lams": lams, "goodput": mine["goodput"], "capacity": cap, "flag": flag}
        if ref is None:
            rec["missing_in_summary"] = True
        else:
            d = 0.0
            for k, col in mine.items():
                if k not in ref:
                    continue
                for a_, b_ in zip(col, ref[k]):
                    if a_ is not None and b_ is not None:
                        d = max(d, abs(a_ - b_))
            dc = abs(cap - ref["capacity"]["cap"])
            rec.update({"max_rate_diff": d, "capacity_summary": ref["capacity"]["cap"], "capacity_diff": dc,
                        "flag_match": flag == ref["capacity"]["flag"]})
            worst = max(worst, d, dc)
        cmp.append(rec)
    res = {"runs_checked": nchk, "runs_with_failures": len(allfails), "failures": allfails, "aggregate": cmp,
           "max_aggregate_diff": worst, "stats": stats_cmp}
    json.dump(res, open(os.path.join(A.out, "recheck.json"), "w"), indent=1)
    print(f"RECHECK runs={nchk} runs_with_failures={len(allfails)} max_aggregate_diff={worst:.3g} "
          f"flag_mismatch={sum(1 for r in cmp if r.get('flag_match') is False)} stats={stats_cmp.get('summary')}")
    for k, v in list(allfails.items())[:10]:
        print(k, v[:3])


if __name__ == "__main__":
    main()
