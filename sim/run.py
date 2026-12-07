# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Config-driven runner of the simulator.

python run.py --config configs/smoke.json --out OUTDIR --procs 12
Each task (scenario, arrival rate, seed, scheme) runs every parameter set of the scheme's grid on the same trace,
keeps the best (goodput, then lower mean end-to-end latency, ties to the earlier grid entry, as in the rough estimate), and
writes OUTDIR/runs/<scenario>/<scheme>/lam<rate>_s<seed>.json.gz with the per-request and per-call logs of the best
parameter set and the summaries of all sets. Tasks with an existing output file are skipped (resume).
"ub_points" adds LP upper bounds: OUTDIR/ub/<scenario>_lam<rate>_s<seed>.json.
"""
import argparse
import gzip
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from engine import run as run_engine  # noqa: E402
from model import Model, Quality  # noqa: E402
from policies.bdroll import BDRoll  # noqa: E402
from policies.coda import CoDA  # noqa: E402
from policies.edget2i import EdgeT2I  # noqa: E402
from policies.fluid_f import SchedF  # noqa: E402
from policies.gao import GaoS  # noqa: E402
from policies.rules import KGRID, SchedA, SchedB, SchedC, SchedD, SchedE  # noqa: E402
from policies.ts import TS  # noqa: E402
from startrec import StartRec, qtab_of, start_metrics  # noqa: E402
from workload import load_bits, make_trace, scenario  # noqa: E402

DROPS = ("expired", "alone")
ETAS = (0.85, 1.0, 1.15)
D3 = ("none", "expired", "alone")


def _bd_s2(b):  # BD-roll stage 2 on the best (bmode, cap) of stage 1 (two-stage search)
    return [dict(b, sort=s, drop=d, tsel=t) for s in ("tp", "tp_smin") for d in ("orig", "alone") for t in ("OT", "orig")]


def _et_s2(b):  # EdgeT2I quality stage on the best structure
    return [dict(b, V=V, rho=f, nmax=nm) for V in (1e-4, 1e-3, 1e-2, 0.05, 0.1, 1.0, 10.0) for f in (0.25, 0.5, 0.75)
            for nm in (25, 50)]


# name: (class, stage-1 grid, stage-2 builder or None, selection key: "est" = (goodput, -e2e) as in the rough estimate,
#        "q" = (goodput, mean CLIP of on-time requests, -e2e))
REG = {
    "A": (SchedA, [{}], None, "est"),
    "Ap": (SchedC, [{"k": 1, "drop": x} for x in DROPS], None, "est"),
    "B": (SchedB, [{"drop": x} for x in DROPS], None, "est"),
    "C": (SchedC, [{"k": k, "drop": x} for k in KGRID for x in DROPS], None, "est"),
    "D": (SchedD, [{"k": k, "eta": e} for k in KGRID for e in ETAS], None, "est"),
    "E": (SchedE, [{"mode": md, "eta": e} for md in ("max", "min") for e in ETAS], None, "est"),
    "F-drop": (SchedF, [{"treat": "drop", "eta": e} for e in ETAS], None, "est"),
    "F-defer": (SchedF, [{"treat": "defer", "eta": e} for e in ETAS], None, "est"),
    "CoDA-M1": (CoDA, [{"m2": False, "m3": False}], None, "est"),
    "CoDA-M12-drop": (CoDA, [{"m2": True, "m3": False, "treat": "drop"}], None, "est"),
    "CoDA-M12-defer": (CoDA, [{"m2": True, "m3": False, "treat": "defer"}], None, "est"),
    "CoDA-M123-drop": (CoDA, [{"m2": True, "m3": True, "treat": "drop"}], None, "est"),
    "CoDA-M123-defer": (CoDA, [{"m2": True, "m3": True, "treat": "defer"}], None, "est"),
    "CoDA-M123-drop-cum": (CoDA, [{"m2": True, "m3": True, "treat": "drop", "dec_reserve": "cum"}], None, "est"),
    "CoDA-M12-drop-edf": (CoDA, [{"m2": True, "m3": False, "treat": "drop", "rule": "edf_lrw"}], None, "est"),
    "CoDA-M12-drop-flow": (CoDA, [{"m2": True, "m3": False, "treat": "drop", "rule": "flow"}], None, "est"),
    "CoDA-M12-drop-dlarge": (CoDA, [{"m2": True, "m3": False, "treat": "drop", "tie": "dlarge"}], None, "est"),
    "TS": (TS, [{"round_len": R, "drop": x} for R in (0.25, 0.5, 1.0, 2.0) for x in DROPS], None, "est"),
    "BD-roll": (BDRoll, [{"bmode": bm, "cap": c, "sort": "tp_smin", "drop": "alone", "tsel": "OT", "tgrid": "coarse"}
                         for bm in ("affine", "inverse") for c in ("deadline", "tstar", "tier")], _bd_s2, "q"),
    "BD-roll-orig": (BDRoll, [{"bmode": "affine", "cap": "deadline", "sort": "tp", "drop": "orig", "tsel": "orig",
                               "tgrid": "full"}], None, "q"),
    "ET": (EdgeT2I, [{"mode": md, "order": o, "drop": d, "rho": None} for md in ("event", 0.25, 0.5, 1.0, 2.0)
                     for o in ("fcfs", "edf") for d in D3], _et_s2, "q"),
    "ET-orig": (EdgeT2I, [{"mode": 1.0, "order": "fcfs", "drop": "none", "V": 0.05, "rho": 0.25, "nmax": 50}], None, "q"),
    "GAO": (GaoS, [{"reward": "orig", "w2": w, "order": o, "drop": d} for w in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
                   for o in ("fcfs", "edf") for d in D3] +
            [{"reward": "OT", "order": o, "drop": d} for o in ("fcfs", "edf") for d in D3], None, "q"),
    "GAO-orig": (GaoS, [{"reward": "orig", "w2": 0.1, "order": "fcfs", "drop": "none"}], None, "q"),
}
# design variants compared on the selection seeds 100 to 102 before the evaluation: {self, cum, safe, sim} x
# {llf, edf_lrw} x {drop, defer} x {large, small k on ties}, M3 on; names C-<reserve>-<rule>-<treat>-<ktie>.
for _res in ("self", "cum", "safe", "sim"):
    for _rule, _rn in (("llf", "llf"), ("edf_lrw", "edf")):
        for _tr in ("drop", "defer"):
            for _kt in ("large", "small"):
                REG[f"C-{_res}-{_rn}-{_tr}-{_kt}"] = (CoDA, [{"m2": True, "m3": True, "treat": _tr, "rule": _rule,
                                                             "dec_reserve": _res, "ktie": _kt}], None, "est")
# BD-roll with the full 48-entry grid and every T* = 1..T*max
REG["BD-roll-full"] = (BDRoll, [{"bmode": bm, "cap": c, "sort": s, "drop": d, "tsel": t, "tgrid": "full"}
                                for bm in ("affine", "inverse") for c in ("deadline", "tstar", "tier")
                                for s in ("tp", "tp_smin") for d in ("orig", "alone") for t in ("OT", "orig")], None, "q")
# CoDA of the paper (variant C-sim-llf-defer-large with M1 + M2, M3 off, the coda.py default), its ablations
# (CoDA-M1: without admission, CoDA-edf_lrw: EDF batching) and the tier-weighted variants (theta = 0 is CoDA itself).
# CoDA+M3rho and CoDA-v* keep the step augmentation M3, which the paper does not use.
CODA_P = {"m2": True, "treat": "defer", "rule": "llf", "dec_reserve": "sim", "ktie": "large"}
if os.environ.get("AM_M3RES"):  # optional M3 reserve for the CoDA family (not used in the paper)
    CODA_P["m3res"] = os.environ["AM_M3RES"]
for _v in ("rho", "ph", "phnw"):  # M3 reserve variants (with M3, not used in the paper)
    REG[f"CoDA-v{_v}"] = (CoDA, [dict(CODA_P, m3=True, m3res=_v)], None, "est")
REG["CoDA+M3rho"] = (CoDA, [dict(CODA_P, m3=True)], None, "est")
REG["CoDA"] = (CoDA, [dict(CODA_P)], None, "est")
REG["CoDA-noM3"] = (CoDA, [dict(CODA_P, m3=False)], None, "est")
REG["CoDA-M1"] = (CoDA, [dict(CODA_P, m2=False, m3=False)], None, "est")
REG["CoDA-edf_lrw"] = (CoDA, [dict(CODA_P, rule="edf_lrw")], None, "est")
for _th in (0.5, 1.0, 1.5, 2.0):
    REG[f"CoDA-w{_th:g}"] = (CoDA, [dict(CODA_P, theta=_th)], None, "est")


def register_coda(chosen):
    """the selected configuration and its ablations (no M3, M1 only, the other batching rule)"""
    p = dict(chosen)
    alt = "edf_lrw" if p.get("rule", "llf") == "llf" else "llf"
    REG["CoDA"] = (CoDA, [p], None, "est")
    REG["CoDA-noM3"] = (CoDA, [dict(p, m3=False)], None, "est")
    REG["CoDA-M1"] = (CoDA, [dict(p, m2=False, m3=False)], None, "est")
    REG["CoDA-" + alt] = (CoDA, [dict(p, rule=alt)], None, "est")


COST = {"BD-roll-full": 160, "BD-roll": 40, "BD-roll-orig": 30, "ET": 6, "GAO": 6, "TS": 4, "CoDA-M123-drop": 3, "CoDA-M123-defer": 3,
        "CoDA-M123-drop-cum": 3, "CoDA-M12-drop": 2, "CoDA-M12-defer": 2, "CoDA-M1": 2, "CoDA-M12-drop-edf": 2,
        "CoDA-M12-drop-flow": 3, "CoDA-M12-drop-dlarge": 2, "C": 2, "D": 3, "E": 1.5}
G = {}


def _path(p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(HERE, p))


def init(cfg):
    G["cfg"] = cfg
    G["m"] = Model(timing=_path(cfg["timing"]) if cfg.get("timing") else None, synth=cfg.get("synth"),
                   stat=cfg.get("tstat", "mean"))
    G["q"] = Quality(_path(cfg["quality"]))
    G["qtab"] = qtab_of(G["q"])
    G["bits"] = load_bits(_path(cfg["jpeg"])) * float(cfg.get("jpeg_scale", 1.0))  # P6: 768^2 images scaled by pixels
    G["pgrid"] = json.load(open(_path(cfg["point_grid"])))["choice"] if cfg.get("point_grid") else {}


def scen_of(cfg, name):
    return scenario(name, cfg.get("scen_over", {}).get(name, {"H": cfg.get("H", 300.0)}) | {"H": cfg.get("H", 300.0)})


def fname(out, scen, scheme, lam, seed):
    return os.path.join(out, "runs", scen, scheme, f"lam{lam:.3f}_s{seed}.json.gz")


def run_task(task):
    kind, scen, lam, seed, scheme, out = task
    dl_ = float(os.environ.get("AM_DEADLINE", "0") or 0)
    est = ((450.0 if scen == "T1" else 525.0) * lam) if scheme == "BD-roll-full" else (150.0 * lam if kind == "ub" else 0.0)
    if dl_ and time.time() + est > dl_:  # wall-clock guard: tasks that cannot finish by then are skipped
        return {"task": task[:5], "ok": False, "skip": "deadline", "err": "skipped (deadline)", "wall": 0.0}
    cd_ = os.environ.get("AM_CLAIMDIR", "")
    if cd_:  # several runners may share one task list: claim each task atomically
        done_p = fname(out, scen, scheme, lam, seed) if kind == "sim" else os.path.join(out, "ub", f"{scen}_lam{lam:.3f}_s{seed}.json")
        if os.path.exists(done_p):
            return {"task": task[:5], "ok": False, "skip": "done", "err": "", "wall": 0.0}
        try:
            os.makedirs(cd_, exist_ok=True)
            os.close(os.open(os.path.join(cd_, f"{scen}_{scheme}_lam{lam:.3f}_s{seed}"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return {"task": task[:5], "ok": False, "skip": "claimed", "err": "", "wall": 0.0}
    cfg, m, q = G["cfg"], G["m"], G["q"]
    t_all = time.time()
    try:
        sc = scen_of(cfg, scen)
        tr = make_trace(sc, lam, seed, G["bits"])
        if kind == "ub":
            import ub
            t0 = time.time()
            r = ub.upper_bound(m, tr, cfg.get("ub_delta", 0.1))
            r.update({"scen": scen, "lam": lam, "seed": seed, "n": len(tr["a"]), "time_s": time.time() - t0})
            p = os.path.join(out, "ub", f"{scen}_lam{lam:.3f}_s{seed}.json")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(r, open(p, "w"), indent=1, default=float)
            return {"task": task[:5], "ok": True, "goodput": r["goodput"], "wall": time.time() - t_all}
        cls, grid, stage2, skey = REG[scheme]
        grid = cfg.get("grid_over", {}).get(scheme, grid)
        pg = G.get("pgrid", {}).get(scheme, {}).get(scen, {}).get(f"{lam:.3f}")
        if pg is not None:  # parameter chosen on the validation seeds (tune_cd.py)
            grid, stage2 = [pg], None
        ctx = {"lam": lam, "scen": sc, "cbar": float(G["bits"].mean())}

        def key_of(s):
            e2e = -(s["mean_e2e"] if s["mean_e2e"] is not None else 1e9)
            if skey == "q":
                return (s["goodput"], s.get("q_clip_ontime") if s.get("q_clip_ontime") is not None else -1e9, e2e)
            return (s["goodput"], e2e)

        rows, best = [], None  # rows keep summaries of all parameter sets; logs only for the running best

        def run_grid(gr, stage):
            nonlocal best
            for prm in gr:
                if any(r_["param"] == prm for r_ in rows):
                    continue
                t0 = time.time()
                kw = dict(prm, ctx=ctx) if getattr(cls, "needs_ctx", False) else prm
                sch = StartRec(cls(**kw))  # records the target step count at each request's first step
                res = run_engine(m, tr, sch, dl_mode=cfg.get("dl_mode", "edf"), qual=q,
                                 seed_key=(sc["sid"], round(lam * 1000), seed), keep_log=True)
                res["req"]["tgt_start"] = sch.tgt_start
                res["summary"].update(start_metrics(res["req"], G["qtab"]))
                res["summary"]["wall_s"] = time.time() - t0
                k = key_of(res["summary"])
                rows.append({"param": prm, "stage": stage, "summary": res["summary"]})
                if best is None or k > best[0]:  # strict: ties keep the earlier grid entry (as the rough estimate)
                    best = (k, prm, res)

        run_grid(grid, 1)
        if stage2 is not None:
            run_grid(stage2(best[1]), 2)
        bprm, bres = best[1], best[2]
        doc = {"meta": {"scen": scen, "lam": lam, "seed": seed, "scheme": scheme, "n": len(tr["a"]),
                        "dl_mode": cfg.get("dl_mode", "edf"), "param": bprm, "H": sc["H"], "sid": sc["sid"],
                        "wall_s": time.time() - t_all, "timing": cfg.get("timing"), "synth": cfg.get("synth"),
                        "select_key": skey, "staged": stage2 is not None, "qtab": G["qtab"]},
               "summary": bres["summary"], "req": bres["req"], "calls": bres["calls"], "grid": rows}
        p = fname(out, scen, scheme, lam, seed)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with gzip.open(tmp, "wt") as f:
            json.dump(doc, f, default=float)
        os.replace(tmp, p)
        return {"task": task[:5], "ok": True, "goodput": bres["summary"]["goodput"], "param": bprm,
                "wall": time.time() - t_all, "rt_ms": bres["summary"]["rt_ms"]["mean"]}
    except Exception:
        err = traceback.format_exc()
        p = os.path.join(out, "errors", f"{kind}_{scen}_{scheme}_lam{lam:.3f}_s{seed}.txt")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(err)
        return {"task": task[:5], "ok": False, "err": err.splitlines()[-1], "wall": time.time() - t_all}


def _cost(s, cfg):
    if s.startswith("C-sim"):
        return 25
    if s.startswith("C-"):
        return 3
    if s.startswith("CoDA") and cfg.get("coda_param", {}).get("dec_reserve") == "sim":
        return 25
    return COST.get(s, 3 if s.startswith("CoDA") else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--schemes", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--coda_from", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--point_grid", default="")
    ap.add_argument("--lams", default="")  # scen:lam:lam,... restricts the rate grid
    A = ap.parse_args()
    cfg = json.load(open(A.config))
    out = A.out
    os.makedirs(out, exist_ok=True)
    if A.point_grid:
        cfg["point_grid"] = A.point_grid
    if A.lams:
        for part in A.lams.split(","):
            sc_, *ls_ = part.split(":")
            cfg["scenarios"][sc_] = [float(x) for x in ls_]
    if A.coda_from:
        cfg["coda_from"] = A.coda_from
    if A.seeds:
        cfg["seeds"] = [int(x) for x in A.seeds.split(":")]
    if cfg.get("coda_from"):  # evaluation round: the configuration chosen by select.py (registered before the pool)
        chosen = json.load(open(_path(cfg["coda_from"]) if not os.path.isabs(cfg["coda_from"]) else cfg["coda_from"]))
        register_coda(chosen["param"])
        cfg["coda_param"] = chosen["param"]
    schemes = A.schemes.split(",") if A.schemes else cfg["schemes"]
    if cfg.get("coda_from"):
        alt = "CoDA-edf_lrw" if cfg["coda_param"].get("rule", "llf") == "llf" else "CoDA-llf"
        schemes = [alt if s == "CoDA-altrule" else s for s in schemes]
    tasks = []
    for scen, lams in cfg["scenarios"].items():
        for lam in lams:
            for seed in cfg["seeds"]:
                for sch in schemes:
                    if not os.path.exists(fname(out, scen, sch, lam, seed)):
                        tasks.append(("sim", scen, float(lam), int(seed), sch, out))
    if cfg.get("ub_all"):  # an LP upper bound for every (scenario, rate, seed) of the grid
        cfg["ub_points"] = [[s_, l_, d_] for s_, ls_ in cfg["scenarios"].items() for l_ in ls_ for d_ in cfg["seeds"]]
    for scen, lam, seed in cfg.get("ub_points", []):
        if not os.path.exists(os.path.join(out, "ub", f"{scen}_lam{lam:.3f}_s{seed}.json")):
            tasks.append(("ub", scen, float(lam), int(seed), "UB", out))
    tasks.sort(key=lambda t: -(60 if t[0] == "ub" else _cost(t[4], cfg)) * t[2] * (1.6 if t[1] == "T1" else 1.0))
    json.dump({"config": cfg, "schemes": schemes, "n_tasks": len(tasks), "argv": sys.argv,
               "start": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(out, f"run_meta{A.tag}.json"), "w"), indent=1)
    t0 = time.time()
    nerr = 0
    nskip = {}
    with Pool(A.procs, initializer=init, initargs=(cfg,)) as pool:
        for i, r in enumerate(pool.imap_unordered(run_task, tasks)):
            if r.get("skip"):
                nskip[r["skip"]] = nskip.get(r["skip"], 0) + 1
                continue
            nerr += int(not r["ok"])
            msg = f"goodput={r['goodput']:.4f} param={r.get('param')} rt={r.get('rt_ms', 0):.2f}ms" if r["ok"] else "ERROR " + r["err"]
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:.0f}s] {r['task'][:5]} {msg} ({r['wall']:.1f}s)", flush=True)
    print(f"DONE tasks={len(tasks)} errors={nerr} skipped={nskip} wall={time.time() - t0:.0f}s", flush=True)
    meta = json.load(open(os.path.join(out, f"run_meta{A.tag}.json")))
    meta.update({"wall_s": time.time() - t0, "errors": nerr, "skipped": nskip})
    json.dump(meta, open(os.path.join(out, f"run_meta{A.tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
