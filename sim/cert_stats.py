# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-06
"""Certificate statistics of Proposition 1 (Section V-E of the paper).

python cert_stats.py --ref P1_OUT --out OUTDIR [--job LABEL] [--procs N]
Replays every P1 run of CoDA (M1 + M2) in P1_OUT/runs/<scen>/CoDA/ with the stored parameter set; the call log must be
identical to the stored one. At every decision the candidates of CoDA (one per batch size k, plus the incumbent
candidate) and the live requests are recorded, and MH(k) is recomputed here with an independently written
Moore-Hodgson-Sidney pass under the aggregate constraint (requests scanned in increasing slot deadline D_j, cumulative
remaining steps <= k D_j, only unstarted requests can be removed, the largest remainder first). The certificate gap
of a decision is max_{k in K} MH(k) - |A(k*)| (the incumbent candidate is not part of the maximum).
Reported per (scenario, rate): decisions, share with gap 0, mean and maximum gap, share of decisions whose admitted set
is smaller than the live set (some live request has to be rejected or deferred), and the number of decisions where CoDA's own value differs from the recomputed one. Writes OUTDIR/cert_stats.json and
OUTDIR/cert_section.md.
"""
import argparse
import glob
import gzip
import json
import math
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run as R  # noqa: E402
from engine import run as run_engine  # noqa: E402
from policies.coda import CoDA  # noqa: E402
from workload import make_trace  # noqa: E402

CFG = {"timing": "../data/timing_v100_s4.json", "quality": "../data/quality_s4.json", "jpeg": "../data/jpeg_bits_s2.json",
       "dl_mode": "edf", "H": 300.0}


def fl(x):
    return math.floor(x + 1e-9)


def mh_indep(rem, D, stv, own, k):
    """Moore-Hodgson-Sidney under sum_{l <= j, kept} rem_l <= k D_j, scanned in increasing (D_j, position) as (13) of the
    paper; only unstarted requests are removable, the largest remainder first (ties to the later position)"""
    idx = sorted((p for p in range(len(rem)) if own[p]), key=lambda p: (D[p], p))
    kept, cum = [], 0
    for p in idx:
        kept.append(p)
        cum += rem[p]
        while cum > k * D[p]:
            cand = [x for x in kept if not stv[x]]
            if not cand:
                break
            x = max(cand, key=lambda x: (rem[x], x))
            kept.remove(x)
            cum -= rem[x]
    return len(kept)


class Rec(CoDA):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.rows = []

    def _prep(self, st, Q):
        out = super()._prep(st, Q)
        self._last = (list(Q), list(out[1]), list(out[2]), list(out[3]))
        return out

    def _pick(self, evs):
        b = super()._pick(evs)
        self._evs, self._best = evs, b
        return b

    def decide(self, st):
        self._evs = self._best = None
        dc = super().decide(st)
        if self._evs is None:
            return dc
        Q, rem, dh, stv = self._last
        n = len(Q)
        te, dl, Tm = self.te, self.dl, self.Tm
        mh_c, mh_i, reg = [], [], []
        for e in self._evs:
            k = e["k"]
            tau = Tm[min(k, n)]
            D = [fl((dh[p] - (0.0 if stv[p] else te) - dl) / tau) for p in range(n)]
            Dpre = [fl((dh[p] - (0.0 if stv[p] else te) - dl) / Tm[1]) for p in range(n)] \
                if (self.dec_reserve == "sim" and self.simfix) else D
            own = [stv[p] or rem[p] <= Dpre[p] for p in range(n)]
            mh_i.append(mh_indep(rem, D, stv, own, k))
            mh_c.append(e["mh"])
            reg.append(not e.get("inc"))
        a = len(self._best["A"])
        mc = max(x for x, r in zip(mh_c, reg) if r)  # k in K only: the incumbent candidate is not part of Proposition 1(c)
        mi = max(x for x, r in zip(mh_i, reg) if r)
        self.rows.append((mc - a, mi - a, int(a < n)))
        return dc


def one(f):
    with gzip.open(f, "rt") as fh:
        ref = json.load(fh)
    m = ref["meta"]
    sc = R.scen_of(R.G["cfg"], m["scen"])
    lam, seed = float(m["lam"]), int(m["seed"])
    tr = make_trace(sc, lam, seed, R.G["bits"])
    c = Rec(**m["param"])
    res = run_engine(R.G["m"], tr, c, dl_mode=m.get("dl_mode", "edf"), qual=R.G["q"],
                     seed_key=(sc["sid"], round(lam * 1000), seed), keep_log=True)
    same = res["calls"]["mem"] == ref["calls"]["mem"] and res["calls"]["t"] == ref["calls"]["t"] and \
        res["req"]["status"] == ref["req"]["status"]
    g_c = [r[0] for r in c.rows]
    g_i = [r[1] for r in c.rows]
    return {"scen": m["scen"], "lam": lam, "seed": seed, "identical": same, "decisions": len(c.rows),
            "gap0": sum(1 for g in g_i if g == 0), "gap_sum": sum(g_i), "gap_max": max(g_i) if g_i else 0,
            "reject": sum(r[2] for r in c.rows), "mismatch": sum(1 for a, b in zip(g_c, g_i) if a != b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--job", default="")
    ap.add_argument("--procs", type=int, default=4)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(A.ref, "runs", "*", "CoDA", "*.json.gz")))
    t0 = time.time()
    with Pool(A.procs, initializer=R.init, initargs=(CFG,)) as pool:
        res = list(pool.imap_unordered(one, files))
    agg = {}
    for r in res:
        g = agg.setdefault((r["scen"], r["lam"]), {"runs": 0, "identical": 0, "decisions": 0, "gap0": 0, "gap_sum": 0,
                                                  "gap_max": 0, "reject": 0, "mismatch": 0})
        g["runs"] += 1
        g["identical"] += int(r["identical"])
        for k in ("decisions", "gap0", "gap_sum", "reject", "mismatch"):
            g[k] += r[k]
        g["gap_max"] = max(g["gap_max"], r["gap_max"])
    rows = []
    for (sc, lam), g in sorted(agg.items()):
        d = max(g["decisions"], 1)
        rows.append({"scen": sc, "lam": lam, "runs": g["runs"], "identical": g["identical"], "decisions": g["decisions"],
                     "gap0_share": g["gap0"] / d, "gap_mean": g["gap_sum"] / d, "gap_max": g["gap_max"],
                     "reject_share": g["reject"] / d, "mismatch": g["mismatch"]})
    tot = {k: sum(r[k] for r in res) for k in ("decisions", "gap0", "gap_sum", "reject", "mismatch")}
    tot["identical"] = sum(int(r["identical"]) for r in res)
    tot["runs"] = len(res)
    json.dump({"rows": rows, "total": tot, "runs": res, "wall_s": time.time() - t0},
              open(os.path.join(A.out, "cert_stats.json"), "w"), indent=1)
    src = f"results/sim_sweep/{A.job}/cert/cert_stats.json"
    L = ["", "## 11. Certificate gap (Proposition 1)",
         f"Source: `{src}` (cert_stats.py replays the CoDA runs of P1, seeds 0 to 9; the number of runs whose call log is "
         "identical to the stored one is given below; MH(k) is recomputed by an independently written Moore-Hodgson-Sidney pass)", "",
         f"- Replayed runs {tot['runs']}, identical call logs {tot['identical']}; decisions {tot['decisions']}; "
         f"decisions where CoDA's own certificate differs from the recomputed one {tot['mismatch']}.",
         f"- Share of decisions with certificate gap 0: {100 * tot['gap0'] / max(tot['decisions'], 1):.2f}%, "
         f"mean gap {tot['gap_sum'] / max(tot['decisions'], 1):.4f}, "
         f"share of decisions whose admitted set is smaller than the live set (rejection or deferral needed) {100 * tot['reject'] / max(tot['decisions'], 1):.2f}%.", "",
         "| Scenario | λ | Decisions | Share with gap 0 | Mean gap | Max gap | Share needing rejection or deferral | Mismatches |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['scen']} | {r['lam']:g} | {r['decisions']} | {100 * r['gap0_share']:.2f}% | {r['gap_mean']:.4f} | "
                 f"{r['gap_max']} | {100 * r['reject_share']:.2f}% | {r['mismatch']} |")
    open(os.path.join(A.out, "cert_section.md"), "w").write("\n".join(L) + "\n")
    print(f"CERT runs {tot['runs']} identical {tot['identical']} decisions {tot['decisions']} mismatch {tot['mismatch']} "
          f"gap0 {tot['gap0'] / max(tot['decisions'], 1):.4f}")


if __name__ == "__main__":
    main()
