# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Adaptive-grid sweeps P2 to P8 (Section V-D of the paper and the tier-weighted variants).

python sweep2.py --out OUT --groups ref,P2,P3,P4,P5,P6,P7,P8 --procs N [--p1 P1_MAIN_DIR]
Settings (scenario overrides, model, image-size scale) per group, in the order in which they are run:
  ref : T1 and T2 defaults under the same protocol (reference point of every sweep)
  P2  : T2 with interactive share 0, 20, 60, 80 % (40 % is the default)
  P3  : T(1) fixed at the measured value, T(r) = alpha + beta r with beta/alpha in {4.3, 1.8, 1.0, 0.5, 0.2, 0.07}
        (decode and text encoding measured), T1 and T2
  P4  : quality-tier mix light (0.6, 0.3, 0.1) and heavy (0.1, 0.3, 0.6), T1 and T2
  P5  : measured timing of SD 2.1 768^2 and SD 1.5 512^2, deadlines times T_cfg(1) / T_default(1), 768^2 image sizes x 2.25
        (quality table of the default), T1 and T2
  P6  : downlink 5, 2, 1 MHz, T1 and T2 (CoDA with the generation deadlines of the backward pass, its default)
  P7  : two-state MMPP, high/low rate ratio 3 and 9, mean stay 10 s in each state, same mean rate, T1 and T2
  P8  : CoDA, CoDA-w1.5, CoDA-w2 on the P1 rate grids, T1 and T2 (fixed grid)
Methods (ref, P2 to P7): CoDA, BD-roll-4, D, TS, B, A, ET, GAO; seeds 0 to 4. BD-roll-4 is BD-roll-full restricted to
the 4 parameter sets chosen most often in P1 (all cap = tier); at every (setting, rate) one of them is chosen on the
validation seeds 100 to 102 (mean on-time rate, then mean CLIP of on-time requests, then lower latency) and only that one
runs on the evaluation seeds. D chooses (k, eta) the same way. CoDA, TS, B, A, ET, GAO keep the P1 protocol (every run
takes the best entry of the scheme's grid on its own trace).
Rate grid per (setting, method): ladder 0.2 x 1.25^i (3 decimals); start at 0.954 (BD-roll-4: D's bracket); extend
downward while some seed is below 0.95 at the lowest point, upward while some seed is at or above 0.95 at the highest,
then two refinement rates at the geometric thirds of the ladder step where the seed-mean curve crosses 0.95.
Runs are written as run.py does (OUT/runs/<setting>/<method>/lam<rate>_s<seed>.json.gz, meta with the setting's timing
file, synth and image scale), validation summaries to OUT/val/. A task that cannot finish before AM_DEADLINE (estimate
from the observed time per unit rate of the method) is skipped and its search stops. OUT/search.json lists every
search with its rates, choices and status; OUT/settings.json the settings.
"""
import argparse
import glob
import gzip
import heapq
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run as R  # noqa: E402
from engine import run as run_engine  # noqa: E402
from model import Model, Quality  # noqa: E402
from policies.bdroll import BDRoll  # noqa: E402
from startrec import StartRec, qtab_of, start_metrics  # noqa: E402
from workload import load_bits, make_trace, scenario  # noqa: E402

TIMING = "../data/timing_v100_s4.json"
QUALITY = "../data/quality_s4.json"
JPEG = "../data/jpeg_bits_s2.json"
G2 = {"sd21_768": "../data/timing_v100_sd21_768.json", "sd15_512": "../data/timing_v100_sd15_512.json"}
BD4 = [{"bmode": "inverse", "cap": "tier", "sort": "tp", "drop": "alone", "tsel": "orig", "tgrid": "full"},
       {"bmode": "affine", "cap": "tier", "sort": "tp", "drop": "alone", "tsel": "orig", "tgrid": "full"},
       {"bmode": "affine", "cap": "tier", "sort": "tp", "drop": "orig", "tsel": "OT", "tgrid": "full"},
       {"bmode": "inverse", "cap": "tier", "sort": "tp_smin", "drop": "alone", "tsel": "orig", "tgrid": "full"}]
METHODS = ["CoDA", "D", "A", "B", "TS", "ET", "GAO", "BD-roll-4"]
P8M = ["CoDA", "CoDA-w1.5", "CoDA-w2"]
P1GRID = {"T1": [0.9, 1.1, 1.3, 1.5, 1.7, 1.9], "T2": [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9]}
GROUPS = ["ref", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
LADDER = [round(0.2 * 1.25 ** i, 3) for i in range(20)]
I_START = 7  # 0.954
THR = 0.95
H = 300.0


def _p(p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(HERE, p))


def _dl(base, f=1.0, p_inter=None):
    if base == "T1":
        return {"type": "uniform", "lo": 3.0 * f, "hi": 10.0 * f}
    return {"type": "mix", "p_inter": 0.4 if p_inter is None else p_inter, "inter": [1.5 * f, 3.0 * f],
            "normal": [5.0 * f, 15.0 * f]}


def settings(groups):
    t1 = Model(timing=_p(TIMING)).T(1)
    out = []

    def add(name, group, base, over=None, timing=TIMING, synth=None, jscale=1.0, param=None, methods=None, grid=None):
        sc = {"base": base, "sid": 1 if base == "T1" else 2}
        sc.update(over or {})
        out.append({"name": name, "group": group, "base": base, "scen": sc, "timing": timing, "synth": synth,
                    "jpeg_scale": jscale, "param": param or {}, "methods": methods or METHODS, "grid": grid})

    for g in groups:
        if g == "ref":
            for b in ("T1", "T2"):
                add(f"R_{b}", g, b, param={"default": True})
        elif g == "P2":
            for pi in (0.0, 0.2, 0.6, 0.8):
                add(f"P2_T2_pi{pi:g}", g, "T2", {"deadline": _dl("T2", p_inter=pi)}, param={"p_inter": pi})
        elif g == "P3":
            for b in ("T1", "T2"):
                for rho in (4.3, 1.8, 1.0, 0.5, 0.2, 0.07):
                    a = t1 / (1.0 + rho)
                    add(f"P3_{b}_ba{rho:g}", g, b, synth={"alpha": a, "beta": rho * a}, param={"beta_over_alpha": rho,
                                                                                         "alpha": a, "beta": rho * a})
        elif g == "P4":
            for b in ("T1", "T2"):
                for nm, ps in (("light", [0.6, 0.3, 0.1]), ("heavy", [0.1, 0.3, 0.6])):
                    add(f"P4_{b}_{nm}", g, b, {"psmin": ps}, param={"psmin": ps})
        elif g == "P5":
            for b in ("T1", "T2"):
                for nm, tp in G2.items():
                    f = Model(timing=_p(tp)).T(1) / t1
                    add(f"P5_{b}_{nm}", g, b, {"deadline": _dl(b, f)}, timing=tp, jscale=2.25 if "768" in nm else 1.0,
                        param={"model": nm, "deadline_scale": f, "jpeg_scale": 2.25 if "768" in nm else 1.0})
        elif g == "P6":
            for b in ("T1", "T2"):
                for bw in (5e6, 2e6, 1e6):
                    add(f"P6_{b}_bw{bw / 1e6:g}", g, b, {"bw": bw}, param={"bw_MHz": bw / 1e6})
        elif g == "P7":
            for b in ("T1", "T2"):
                for rt in (3.0, 9.0):
                    add(f"P7_{b}_mmpp{rt:g}", g, b, {"arrival": {"type": "mmpp", "ratio": rt, "t_hi": 10.0, "t_lo": 10.0}},
                        param={"mmpp_ratio": rt})
        elif g == "P8":
            for b in ("T1", "T2"):
                add(f"P8_{b}", g, b, param={"theta": [0, 1.5, 2]}, methods=P8M, grid=P1GRID[b])
    return out


# ------------------------------------------------------------------------------------------------ worker
W = {}


def winit(sets):
    W["q"] = Quality(_p(QUALITY))
    W["qtab"] = qtab_of(W["q"])
    W["bits"] = load_bits(_p(JPEG))
    W["sets"] = {s["name"]: s for s in sets}
    W["m"] = {}


def _model(s):
    k = (s["timing"], json.dumps(s["synth"], sort_keys=True) if s["synth"] else None)
    if k not in W["m"]:
        W["m"][k] = Model(timing=_p(s["timing"]), synth=s["synth"])
    return W["m"][k]


def _grid(method):
    if method == "BD-roll-4":
        return BDRoll, [dict(x) for x in BD4], None, "q"
    cls, grid, st2, skey = R.REG[method]
    return cls, [dict(x) for x in grid], st2, skey


def _key(s, skey):
    e2e = -(s["mean_e2e"] if s.get("mean_e2e") is not None else 1e9)
    if skey == "q":
        return (s["goodput"], s.get("q_clip_ontime") if s.get("q_clip_ontime") is not None else -1e9, e2e)
    return (s["goodput"], e2e)


def run_one(task):
    """task: kind (val | eval), setting, method, lam, seed, grid (None: the scheme's grid and stage 2), out"""
    kind, sname, method, lam, seed, grid, out = (task[k] for k in ("kind", "set", "method", "lam", "seed", "grid", "out"))
    t_all = time.time()
    try:
        s = W["sets"][sname]
        m = _model(s)
        bits = W["bits"] * float(s["jpeg_scale"])
        sc = scenario(sname, dict(s["scen"], H=H))
        tr = make_trace(sc, lam, seed, bits)
        cls, g0, st2, skey = _grid(method)
        if grid is not None:
            g0, st2 = [dict(x) for x in grid], None
        ctx = {"lam": lam, "scen": sc, "cbar": float(bits.mean())}
        rows, best = [], None

        def run_grid(gr, stage):
            nonlocal best
            for prm in gr:
                if any(r_["param"] == prm for r_ in rows):
                    continue
                t0 = time.time()
                kw = dict(prm, ctx=ctx) if getattr(cls, "needs_ctx", False) else prm
                sch = StartRec(cls(**kw))  # records the target step count at each request's first step
                res = run_engine(m, tr, sch, dl_mode="edf", qual=W["q"], seed_key=(sc["sid"], round(lam * 1000), seed),
                                 keep_log=(kind == "eval"))
                if kind == "eval":
                    res["req"]["tgt_start"] = sch.tgt_start
                    res["summary"].update(start_metrics(res["req"], W["qtab"]))
                res["summary"]["wall_s"] = time.time() - t0
                k = _key(res["summary"], skey)
                rows.append({"param": prm, "stage": stage, "summary": res["summary"]})
                if best is None or k > best[0]:
                    best = (k, prm, res)

        run_grid(g0, 1)
        if st2 is not None:
            run_grid(st2(best[1]), 2)
        if kind == "val":
            doc = {"set": sname, "method": method, "lam": lam, "seed": seed, "skey": skey,
                   "grid": [{"param": r_["param"], "goodput": r_["summary"]["goodput"],
                             "q_clip_ontime": r_["summary"].get("q_clip_ontime"), "mean_e2e": r_["summary"].get("mean_e2e")}
                            for r_ in rows]}
            p = os.path.join(out, "val", sname, method, f"lam{lam:.3f}_s{seed}.json")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(doc, open(p, "w"), indent=1, default=float)
            return {"task": task, "ok": True, "val": doc["grid"], "wall": time.time() - t_all}
        bprm, bres = best[1], best[2]
        doc = {"meta": {"scen": sname, "lam": lam, "seed": seed, "scheme": method, "n": len(tr["a"]), "dl_mode": "edf",
                        "param": bprm, "H": sc["H"], "sid": sc["sid"], "wall_s": time.time() - t_all,
                        "timing": s["timing"], "synth": s["synth"], "jpeg_scale": s["jpeg_scale"], "setting": s["param"],
                        "group": s["group"], "select_key": skey, "staged": st2 is not None,
                        "val_choice": task.get("val_choice"), "qtab": W["qtab"]},
               "summary": bres["summary"], "req": bres["req"], "calls": bres["calls"], "grid": rows}
        p = R.fname(out, sname, method, lam, seed)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with gzip.open(p + ".tmp", "wt") as f:
            json.dump(doc, f, default=float)
        os.replace(p + ".tmp", p)
        return {"task": task, "ok": True, "goodput": bres["summary"]["goodput"], "wall": time.time() - t_all}
    except Exception:
        err = traceback.format_exc()
        p = os.path.join(out, "errors", f"{kind}_{sname}_{method}_lam{lam:.3f}_s{seed}.txt")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(err)
        return {"task": task, "ok": False, "err": err.splitlines()[-1], "wall": time.time() - t_all}


# ------------------------------------------------------------------------------------------------ searches
class Search:
    """capacity search of one (setting, method)"""

    def __init__(self, s, method, seeds, vseeds, out, prio):
        self.s, self.method, self.seeds, self.vseeds, self.out, self.prio = s, method, seeds, vseeds, out, prio
        self.val = method in ("BD-roll-4", "D")
        self.pts = {}  # lam -> {seed: goodput}
        self.vres = {}  # lam -> {seed: grid rows}
        self.choice = {}  # lam -> chosen parameter set
        self.pending = {}  # lam -> phase
        self.status = "new"
        self.ladder = {}  # ladder index -> lam
        self.refined = False
        self.fixed = s.get("grid") is not None and method in P8M

    def key(self):
        return f"{self.s['name']}/{self.method}"

    def _point(self, lam):
        """tasks of the first phase of a rate point"""
        if self.val:
            self.pending[lam] = "val"
            self.vres[lam] = {}
            return [self._task("val", lam, v, None) for v in self.vseeds]
        self.pending[lam] = "eval"
        self.pts[lam] = {}
        return [self._task("eval", lam, sd, None) for sd in self.seeds]

    def _task(self, kind, lam, seed, grid, choice=None):
        return {"kind": kind, "set": self.s["name"], "method": self.method, "lam": lam, "seed": seed, "grid": grid,
                "out": self.out, "val_choice": choice, "prio": self.prio}

    def start(self, i0=I_START):
        self.status = "running"
        if self.fixed:
            tasks = []
            for lam in self.s["grid"]:
                tasks += self._point(float(lam))
            return tasks
        self.ladder[i0] = LADDER[i0]
        return self._point(LADDER[i0])

    def on_result(self, res):
        t = res["task"]
        lam = t["lam"]
        if not res["ok"]:
            self.status = "error"
            self.pending.pop(lam, None)
            return []
        if t["kind"] == "val":
            self.vres[lam][t["seed"]] = res["val"]
            if len(self.vres[lam]) < len(self.vseeds):
                return []
            skey = "q" if self.method == "BD-roll-4" else "est"
            grid = self.vres[lam][self.vseeds[0]]
            best, bk = None, None
            for i, g in enumerate(grid):
                rows = [next(r for r in self.vres[lam][v] if r["param"] == g["param"]) for v in self.vseeds]
                gm = sum(r["goodput"] for r in rows) / len(rows)
                qs = [r["q_clip_ontime"] for r in rows if r["q_clip_ontime"] is not None]
                es = [r["mean_e2e"] for r in rows if r["mean_e2e"] is not None]
                k = (gm, sum(qs) / len(qs) if qs else -1e9, -(sum(es) / len(es)) if es else -1e9) if skey == "q" else \
                    (gm, -(sum(es) / len(es)) if es else -1e9)
                if bk is None or k > bk:
                    best, bk = g["param"], k
            self.choice[lam] = best
            self.pending[lam] = "eval"
            self.pts[lam] = {}
            return [self._task("eval", lam, sd, [best], {"param": best, "val_seeds": self.vseeds}) for sd in self.seeds]
        self.pts[lam][t["seed"]] = res["goodput"]
        if len(self.pts[lam]) < len(self.seeds):
            return []
        self.pending.pop(lam, None)
        if self.pending:
            return []
        return self._next()

    def bracket(self):
        """ladder index where the seed-mean curve first falls below the threshold, or None"""
        idx = sorted(self.ladder)
        for i in idx:
            g = self.pts[self.ladder[i]]
            if sum(g.values()) / len(g) < THR:
                return i
        return None

    def _next(self):
        if self.fixed:
            self.status = "done"
            return []
        idx = sorted(self.ladder)
        lo, hi = idx[0], idx[-1]
        glo, ghi = self.pts[self.ladder[lo]], self.pts[self.ladder[hi]]
        if min(glo.values()) < THR and lo > 0:
            self.ladder[lo - 1] = LADDER[lo - 1]
            return self._point(LADDER[lo - 1])
        if max(ghi.values()) >= THR and hi < len(LADDER) - 1:
            self.ladder[hi + 1] = LADDER[hi + 1]
            return self._point(LADDER[hi + 1])
        if self.refined:
            self.status = "done"
            return []
        self.refined = True
        i1 = self.bracket()
        if i1 is None or i1 == lo:
            self.status = "done"
            return []
        l0 = LADDER[i1 - 1]
        tasks = []
        for e in (1.0 / 3.0, 2.0 / 3.0):
            lam = round(l0 * 1.25 ** e, 3)
            if lam not in self.pts and lam not in self.pending:
                tasks += self._point(lam)
        if not tasks:
            self.status = "done"
        return tasks

    def record(self):
        return {"setting": self.s["name"], "method": self.method, "status": self.status, "ladder": self.ladder,
                "rates": sorted(self.pts), "goodput": {f"{l:.3f}": self.pts[l] for l in sorted(self.pts)},
                "choice": {f"{l:.3f}": c for l, c in sorted(self.choice.items())}, "bracket_index": self.bracket()
                if not self.fixed and self.ladder and all(len(self.pts.get(self.ladder[i], {})) == len(self.seeds)
                                                          for i in self.ladder) else None}


def bd_counts(p1):
    """how often each BD-roll-full parameter set was chosen in P1 (the basis of BD4)"""
    cnt = {}
    for f in sorted(glob.glob(os.path.join(p1, "runs", "*", "BD-roll-full", "*.json.gz"))):
        with gzip.open(f, "rt") as fh:
            m = json.load(fh)["meta"]
        p = {k: v for k, v in m["param"].items() if k not in ("impl", "tgrid")}
        k = json.dumps(p, sort_keys=True)
        c = cnt.setdefault(k, {"param": p, "T1": 0, "T2": 0})
        c[m["scen"]] += 1
    rows = sorted(cnt.values(), key=lambda c: -(c["T1"] + c["T2"]))
    for c in rows:
        c["total"] = c["T1"] + c["T2"]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--seeds", default="0:1:2:3:4")
    ap.add_argument("--val", default="100:101:102")
    ap.add_argument("--p1", default="")
    ap.add_argument("--only", default="")  # restrict every setting to these methods (e.g. the CoDA family)
    ap.add_argument("--extra", default="")  # methods added to every setting outside P8
    A = ap.parse_args()
    out = A.out
    os.makedirs(out, exist_ok=True)
    groups = A.groups.split(",")
    sets = settings(groups)
    if A.extra:
        for s in sets:
            if s["group"] != "P8":
                s["methods"] = s["methods"] + [m_ for m_ in A.extra.split(",") if m_ not in s["methods"]]
    if A.only:
        keep = A.only.split(",")
        for s in sets:
            s["methods"] = [m_ for m_ in s["methods"] if m_ in keep]
    json.dump(sets, open(os.path.join(out, "settings.json"), "w"), indent=1)
    json.dump({s["name"]: dict(s["param"], group=s["group"], base=s["base"]) for s in sets},
              open(os.path.join(out, "params.json"), "w"), indent=1)
    if A.p1:
        rows = bd_counts(A.p1)
        json.dump(rows, open(os.path.join(out, "bd_sets.json"), "w"), indent=1)
        for c in rows[:6]:
            print("BD-SET", c["total"], c["T1"], c["T2"], json.dumps(c["param"], sort_keys=True))
    seeds = [int(x) for x in A.seeds.split(":")]
    vseeds = [int(x) for x in A.val.split(":")]
    deadline = float(os.environ.get("AM_DEADLINE", "0") or 0)
    searches, order = {}, []
    for gi, s in enumerate(sets):
        for mi, mth in enumerate(s["methods"]):
            prio = (GROUPS.index(s["group"]), gi, mi)
            sr = Search(s, mth, seeds, vseeds, out, prio)
            searches[sr.key()] = sr
            order.append(sr)
    ready, seq = [], 0

    def push(tasks):
        nonlocal seq
        for t in tasks:
            heapq.heappush(ready, (t["prio"], seq, t))
            seq += 1

    for sr in order:  # BD-roll-4 waits for D's bracket in the same setting
        if sr.method != "BD-roll-4":
            push(sr.start())
    rate = {}  # method -> observed seconds per unit rate per task (val tasks per parameter set)
    inflight, t0 = {}, time.time()
    last_dump = t0
    nskip = nerr = ndone = 0
    log = open(os.path.join(out, "sweep2.log"), "a")

    def est(t):
        v = rate.get((t["method"], t["kind"]))
        base = {"BD-roll-4": 30.0, "CoDA": 8.0, "CoDA-w1.5": 8.0, "CoDA-w2": 8.0, "ET": 4.0, "GAO": 3.0}.get(t["method"], 2.0)
        per = (sorted(v)[int(0.9 * (len(v) - 1))] if v else base) * (4 if t["kind"] == "val" and t["method"] == "BD-roll-4" else 1)
        return 2.0 * per * max(t["lam"], 0.3)  # factor 2: run time grows faster than linearly in the rate

    with ProcessPoolExecutor(max_workers=A.procs, initializer=winit, initargs=(sets,)) as ex:
        while ready or inflight:
            while ready and len(inflight) < A.procs + 2:
                _, _, t = heapq.heappop(ready)
                sr = searches[f"{t['set']}/{t['method']}"]
                if sr.status in ("skipped", "error"):
                    continue
                if deadline and time.time() + est(t) > deadline:
                    sr.status = "skipped"
                    nskip += 1
                    continue
                inflight[ex.submit(run_one, t)] = t
            if not inflight:
                break
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in done:
                t = inflight.pop(fut)
                try:
                    res = fut.result()
                except Exception as e:  # worker crash
                    res = {"task": t, "ok": False, "err": repr(e), "wall": 0.0}
                sr = searches[f"{t['set']}/{t['method']}"]
                if res["ok"]:
                    ndone += 1
                    per = res["wall"] / max(t["lam"], 0.3) / (4 if t["kind"] == "val" and t["method"] == "BD-roll-4" else 1)
                    rate.setdefault((t["method"], t["kind"]), []).append(per)
                else:
                    nerr += 1
                    log.write(f"ERROR {t['set']} {t['method']} {t['lam']} {t['seed']}: {res['err']}\n")
                if sr.status in ("skipped", "error"):
                    continue
                push(sr.on_result(res))
                if sr.method == "D" and sr.status == "done":  # start BD-roll-4 at D's bracket
                    bd = searches.get(f"{t['set']}/BD-roll-4")
                    if bd is not None and bd.status == "new":
                        i1 = sr.bracket()
                        push(bd.start(max(0, (i1 if i1 is not None else I_START + 1) - 1)))
                elif sr.method == "D" and sr.status == "error":
                    bd = searches.get(f"{t['set']}/BD-roll-4")
                    if bd is not None and bd.status == "new":
                        push(bd.start())
                log.write(f"[{time.time() - t0:.0f}s] {t['kind']} {t['set']} {t['method']} lam={t['lam']} seed={t['seed']} "
                          f"ok={res['ok']} wall={res['wall']:.1f}s status={sr.status}\n")
                log.flush()
            if time.time() - last_dump > 60:  # partial record in case the run is stopped from outside
                last_dump = time.time()
                json.dump({"partial": True, "searches": [sr.record() for sr in order]},
                          open(os.path.join(out, "search_partial.json"), "w"), indent=1, default=float)
    recs = [sr.record() for sr in order]
    json.dump({"searches": recs, "tasks_done": ndone, "errors": nerr, "skipped_searches": nskip,
               "wall_s": time.time() - t0, "rate_s_per_lam": {f"{k[0]}|{k[1]}": sorted(v)[len(v) // 2] for k, v in rate.items()}},
              open(os.path.join(out, "search.json"), "w"), indent=1, default=float)
    st = {}
    for r_ in recs:
        st[r_["status"]] = st.get(r_["status"], 0) + 1
    print(f"SWEEP2 DONE tasks={ndone} errors={nerr} searches={st} wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
