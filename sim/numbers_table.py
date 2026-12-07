# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Numbers for the paper, every value with its source file.

python numbers_table.py --main P1_OUT --px P2P8_OUT --job LABEL --sha SHA256_OF_CODA --out numbers.md
Reads the tables written by metrics.py and sweep_tables.py (capacity: last crossing of the tier-meeting on-time
rate, reference CoDA = M1 + M2) and writes one Markdown file. Paired values are means and 95% t intervals over the
per-seed capacities; the paired comparisons that are not in the stats files (DRL against rule C) are computed here from
the per-seed capacities of stats_P1.json with the same formula.
"""
import argparse
import json
import math
import os

from scipy import stats as sst

REC = {"CoDA+M3rho", "CoDA-noM3"}  # record rows (the old M3 version; CoDA-noM3 is the same scheme as CoDA)
LBL = {"CoDA-M1": "M1 only", "CoDA-edf_lrw": "EDF batching", "UB": "LP upper bound"}


def lb(s):
    return LBL.get(s, s)


def fcap(c):
    return {"=": "", ">=": "≥", "<": "<"}[c["flag"]] + f"{c['cap']:.3f}"


def pct(x):
    return "" if x is None else f"{100 * x:+.1f}%"


def tci_str(t, scale=100.0, unit="%"):
    if not t or t.get("lo") is None:
        return ""
    if unit == "%":
        return f"{scale * t['mean']:+.1f}% [{scale * t['lo']:+.1f}%, {scale * t['hi']:+.1f}%]"
    return f"{t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]"


def tci(x):
    n = len(x)
    if n < 2:
        return None
    mu = sum(x) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in x) / (n - 1))
    h = sst.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"mean": mu, "lo": mu - h, "hi": mu + h, "n": n}


def ratio_str(cr):
    if not cr:
        return ""
    lo = cr["flag"] == "<" or cr["ref_flag"] == ">="
    hi = cr["flag"] == ">=" or cr["ref_flag"] == "<"
    return ("≥" if lo and not hi else "≤" if hi and not lo else "") + pct(cr["ratio"])


def at(v, key, lam):
    for l_, x in zip(v["lams"], v.get(key, [])):
        if abs(l_ - lam) < 1e-9:
            return x
    return None


def rng(v, key):
    xs = [x for x in v.get(key, []) if x is not None]
    return (min(xs), max(xs)) if xs else (None, None)


def f3(x, n=3):
    return "–" if x is None else f"{x:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--px", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--sha", default="")
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    J = A.job
    s_st1, s_S1 = f"results/sim_sweep/{J}/main/stats_P1.json", f"results/sim_sweep/{J}/main/summary.json"
    s_stx, s_Sx = f"results/sim_sweep/{J}/p2p8/stats_P2P8.json", f"results/sim_sweep/{J}/p2p8/summary.json"
    st1 = json.load(open(os.path.join(A.main, "stats_P1.json")))
    S1 = json.load(open(os.path.join(A.main, "summary.json")))["schemes"]
    stx = json.load(open(os.path.join(A.px, "stats_P2P8.json")))
    Sx = json.load(open(os.path.join(A.px, "summary.json")))["schemes"]
    L = ["# Numbers of the paper (written by numbers_table.py, run " + J + ")", "",
         "Definitions: capacity = largest arrival rate with seed-averaged tier-meeting on-time rate >= 0.95 (last crossing); requests lowered after the start do not count as meeting their tier. "
         "Reference CoDA = M1 + M2 (M3 off). Curve capacity ratio = CoDA's curve capacity / the other's - 1. "
         "Paired = mean and 95% t interval of the per-seed capacity difference (or ratio - 1). P1 seeds 0 to 9, P2 to P8 seeds 0 to 4.",
         "", f"coda.py (default) sha256: `{A.sha}`", ""]

    # 1. P1
    L += ["## 1. P1 capacity, curve capacity ratio and paired interval against every baseline, gap to the LP upper bound", f"Source: `{s_st1}`", ""]
    for sc in ("T1", "T2"):
        by = st1[sc]
        L += [f"### {sc}: CoDA capacity {fcap(by['CoDA']['capacity'])}", "",
              "| Baseline | Capacity | Curve capacity ratio | Paired abs. diff (req/s) | Paired rel. diff | Censored seeds |", "|---|---|---|---|---|---|"]
        for sch, v in sorted(by.items(), key=lambda z: -z[1]["capacity"]["cap"]):
            if sch == "CoDA" or sch in REC:
                continue
            p = v.get("paired_vs_ref", {})
            L.append(f"| {lb(sch)} | {fcap(v['capacity'])} | {ratio_str(v.get('curve_ratio_vs_ref'))} | "
                     f"{tci_str(p.get('abs'), unit='abs')} | {tci_str(p.get('rel'))} | {len(p.get('censored_seeds', []))} |")
        L.append("")
    L += ["Ablations (rows of the same table): M1 only, EDF batching, E, F-defer, F-drop, LP upper bound. The version with M3, CoDA+M3(ρ), is not in the paper"
          f" (row CoDA+M3rho of `{s_st1}`).", ""]

    # 2. B vs A
    L += ["## 2. Capacity ratio of always batching (B) to no batching (A)", f"Source: `{s_st1}`", "", "| Scenario | B capacity | A capacity | B / A - 1 |", "|---|---|---|---|"]
    for sc in ("T1", "T2"):
        b, a = st1[sc]["B"]["capacity"], st1[sc]["A"]["capacity"]
        L.append(f"| {sc} | {fcap(b)} | {fcap(a)} | {pct(b['cap'] / a['cap'] - 1.0)} |")
    L.append("")

    # 3. commitment violations
    L += ["## 3. Miss rate of started requests (seed average)", f"Source: commit_viol_rate of `{s_S1}`", "",
          "| Scheme | T1 λ = 1.5 | T1 range over all λ | T2 λ = 1.3 | T2 range over all λ |", "|---|---|---|---|---|"]
    for sch in sorted(S1["T1"], key=lambda s: (s != "CoDA", s)):
        if sch in REC or sch not in S1["T2"]:
            continue
        r1, r2 = rng(S1["T1"][sch], "commit_viol_rate"), rng(S1["T2"][sch], "commit_viol_rate")
        L.append(f"| {lb(sch)} | {pct(at(S1['T1'][sch], 'commit_viol_rate', 1.5))} | {pct(r1[0])} to {pct(r1[1])} | "
                 f"{pct(at(S1['T2'][sch], 'commit_viol_rate', 1.3))} | {pct(r2[0])} to {pct(r2[1])} |")
    L.append("")

    # 4. interactive
    L += ["## 4. On-time rate of interactive requests (T2)", f"Source: goodput_inter of `{s_S1}`", "", "| Scheme | λ = 1.3 | λ = 1.9 |", "|---|---|---|"]
    for sch in ("CoDA", "CoDA-M1", "BD-roll-full", "D"):
        v = S1["T2"][sch]
        L.append(f"| {lb(sch)} | {f3(at(v, 'goodput_inter', 1.3))} | {f3(at(v, 'goodput_inter', 1.9))} |")
    L.append("")

    # 5. overload
    L += ["## 5. Overload (λ = 1.9)", f"Source: `{s_S1}` (goodput_fix, goodput, goodput_s8/s15/s25)", "",
          "| Scenario | Scheme | Tier-meeting on-time rate | On-time rate | 8-step tier | 15-step tier | 25-step tier |", "|---|---|---|---|---|---|---|"]
    for sc in ("T1", "T2"):
        for sch in ("CoDA", "CoDA-M1"):
            v = S1[sc][sch]
            L.append(f"| {sc} | {lb(sch)} | " + " | ".join(f3(at(v, k, 1.9)) for k in
                                                           ("goodput_fix", "goodput", "goodput_s8", "goodput_s15", "goodput_s25")) + " |")
    L.append("")

    # 6. P8
    L += ["## 6. Tier weighting (P8, seeds 0 to 4, P1 grid)", f"Source: `{s_Sx}`, `{s_stx}`", "",
          "| Scenario | Scheme | Capacity | Capacity cost against CoDA (curve capacity ratio, paired) | 8/15/25-step tiers at λ = 1.5 | 8/15/25-step tiers at λ = 1.9 |",
          "|---|---|---|---|---|---|"]
    for sc in ("P8_T1", "P8_T2"):
        for sch in ("CoDA", "CoDA-w1.5", "CoDA-w2"):
            v, s = Sx[sc][sch], stx[sc][sch]
            cost = "" if sch == "CoDA" else f"{ratio_str(s.get('curve_ratio_vs_ref'))} ({tci_str(s.get('paired_vs_ref', {}).get('rel'))})"
            t15 = "/".join(f3(at(v, k, 1.5)) for k in ("goodput_s8", "goodput_s15", "goodput_s25"))
            t19 = "/".join(f3(at(v, k, 1.9)) for k in ("goodput_s8", "goodput_s15", "goodput_s25"))
            L.append(f"| {sc} | {sch} | {fcap(s['capacity'])} | {cost} | {t15} | {t19} |")
    L.append("")

    # 7. low load
    L += ["## 7. Fidelity and latency at low load", f"Source: `{s_S1}` (q_cos_ontime_fix: mean image cosine of on-time requests, raised requests at their start step count; mean_e2e: mean end-to-end latency of on-time requests, s)", "",
          "| Scheme | T1 λ = 0.9 fidelity | T1 λ = 0.9 latency | T2 λ = 0.3 fidelity | T2 λ = 0.3 latency |", "|---|---|---|---|---|"]
    for sch in sorted(S1["T1"], key=lambda s: (s != "CoDA", s)):
        if sch in REC or sch not in S1["T2"]:
            continue
        a, b = S1["T1"][sch], S1["T2"][sch]
        L.append(f"| {lb(sch)} | {f3(at(a, 'q_cos_ontime_fix', 0.9), 4)} | {f3(at(a, 'mean_e2e', 0.9), 2)} | "
                 f"{f3(at(b, 'q_cos_ontime_fix', 0.3), 4)} | {f3(at(b, 'mean_e2e', 0.3), 2)} |")
    L.append("")

    # 8. runtime
    L += ["## 8. Runtime per decision (ms, range over λ)", f"Source: `{s_S1}` (rt_mean: seed-averaged mean; rt_p99_max: largest per-seed p99; rt_max: maximum)", "",
          "| Scenario | Scheme | Mean | p99 | Max |", "|---|---|---|---|---|"]
    for sc in ("T1", "T2"):
        for sch in ("CoDA", "BD-roll-full"):
            v = S1[sc][sch]
            cells = []
            for k in ("rt_mean", "rt_p99_max", "rt_max"):
                lo, hi = rng(v, k)
                cells.append(f"{lo:.2f} to {hi:.2f}")
            L.append(f"| {sc} | {sch} | " + " | ".join(cells) + " |")
    L.append("")

    # 9. DRL vs C
    L += ["## 9. Capacity of the DRL schemes against the fixed-k rule C", f"Source: `{s_st1}` (curve and per-seed capacities; the paired values are computed here with the same formula)", "",
          "| Scenario | Scheme | Capacity | C capacity | Scheme / C - 1 (curve) | Per-seed paired rel. diff [95% t interval] | Censored seeds |", "|---|---|---|---|---|---|---|"]
    for sc in ("T1", "T2"):
        cC = st1[sc]["C"]
        for x in ("PPO", "D2SAC"):
            v = st1[sc][x]
            seeds = sorted(set(v["capacity_seeds"]) & set(cC["capacity_seeds"]))
            rel = [v["capacity_seeds"][s]["cap"] / cC["capacity_seeds"][s]["cap"] - 1.0 for s in seeds]
            cens = sum(1 for s in seeds if v["capacity_seeds"][s]["flag"] != "=" or cC["capacity_seeds"][s]["flag"] != "=")
            L.append(f"| {sc} | {x} | {fcap(v['capacity'])} | {fcap(cC['capacity'])} | "
                     f"{pct(v['capacity']['cap'] / cC['capacity']['cap'] - 1.0)} | {tci_str(tci(rel))} | {cens} |")
    L.append("")

    # 10. P2-P8
    L += ["## 10. P2 to P8: CoDA against BD-roll-4 and D", f"Source: `{s_stx}`", ""]
    for comp in ("BD-roll-4", "D"):
        rows = []
        for sc, by in stx.items():
            if sc.startswith("P8") or comp not in by or "CoDA" not in by:
                continue
            v = by[comp]
            cr = v.get("curve_ratio_vs_ref")
            rel = v.get("paired_vs_ref", {}).get("rel")
            rows.append((sc, cr["ratio"] if cr else None, rel))
        ok = [r for r in rows if r[1] is not None]
        mn, mx = min(ok, key=lambda r: r[1]), max(ok, key=lambda r: r[1])
        inc0 = [r for r in rows if r[2] and r[2].get("lo") is not None and r[2]["lo"] <= 0.0 <= r[2]["hi"]]
        L += [f"### Against {comp}", "",
              f"- Range of the curve capacity ratio: {pct(mn[1])} ({mn[0]}) to {pct(mx[1])} ({mx[0]}), {len(ok)} settings.",
              f"- Settings whose paired interval contains 0 ({len(inc0)}): " + (", ".join(f"{r[0]} ({tci_str(r[2])})" for r in inc0) or "none"), ""]
        L += ["| Setting | Curve capacity ratio | Paired rel. diff [95% t interval] |", "|---|---|---|"]
        for sc, r, rel in sorted(rows):
            L.append(f"| {sc} | {pct(r)} | {tci_str(rel)} |")
        L.append("")
    open(A.out, "w").write("\n".join(L) + "\n")
    print(f"NUMBERS written {A.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
