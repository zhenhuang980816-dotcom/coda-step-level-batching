# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Prototype, simulator side (CPU only; the simulator in ../sim is imported read-only).

python g3_sim.py tune   --out TUNE --procs N
    Validation-seed tuning of the methods whose parameters the real runs need (D, B, BD-roll-full): at each of the four
    points (T1 1.3, 1.5; T2 1.1, 1.3), every parameter set of the method's grid in sim/run.py (D 27, B 2,
    BD-roll-full 48) is run on the 200 s prefix of the seed 100, 101, 102 traces; the set with the best seed-mean key of
    run.py is kept (key "est": on-time rate, then -mean end-to-end latency; key "q": on-time rate, then mean CLIP of the
    on-time requests, then -latency; ties keep the earlier grid entry). Rows go to TUNE/raw.jsonl as they finish (resume),
    the choice to TUNE/chosen.json.
python g3_sim.py simrun --mode smoke|full --out OUT [--tune TUNE/chosen.json] --procs N
    Every run of the plan (g3_common.build_plan) in the simulator, on the same truncated trace with the same parameters:
    OUT/sim/<id>.json.gz in the layout of run.py (meta, summary, req, calls).
python g3_sim.py repro  --ref REFDIR --out OUT --procs N
    Reproduction check of an earlier simulator version against stored runs (REFDIR/<scen>_lam<lam>_s0.json.gz); not
    used for the paper, and the stored runs are not part of this repository.
"""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import g3_common as C  # noqa: E402
import engine as E  # noqa: E402
import run as RUN  # noqa: E402  (snapshot run.py: grids REG and selection keys)

G = {}


def init():
    G["m"], G["q"], G["bits"] = C.load_model()


def _key(s, skey):
    e2e = -(s["mean_e2e"] if s["mean_e2e"] is not None else 1e9)
    if skey == "q":
        return (s["goodput"], s.get("q_clip_ontime") if s.get("q_clip_ontime") is not None else -1e9, e2e)
    return (s["goodput"], e2e)


def tune_task(t):
    scen, lam, method, pi, seed = t
    dl_ = float(os.environ.get("AM_DEADLINE", "0") or 0)
    if dl_ and time.time() > dl_ - 90.0:  # wall-clock guard: leave the rest for a resumed run
        return {"scen": scen, "lam": lam, "method": method, "pi": pi, "seed": seed, "ok": False, "skip": True,
                "err": "skipped (deadline)"}
    try:
        prm = RUN.REG[method][1][pi]
        tr, sc, skey = C.trace(scen, lam, seed, C.HCUT, G["bits"])
        t0 = time.time()
        res = E.run(G["m"], tr, C.make_sched(method, prm), dl_mode=C.DL_MODE, qual=G["q"], seed_key=skey,
                    keep_log=False)
        s = res["summary"]
        return {"scen": scen, "lam": lam, "method": method, "pi": pi, "seed": seed, "param": prm, "ok": True,
                "goodput": s["goodput"], "mean_e2e": s["mean_e2e"], "q_clip_ontime": s.get("q_clip_ontime"),
                "n": s["n"], "commit_viol_rate": s["commit_viol_rate"], "wall": time.time() - t0}
    except Exception:
        return {"scen": scen, "lam": lam, "method": method, "pi": pi, "seed": seed, "ok": False,
                "err": traceback.format_exc()}


def tune(A):
    os.makedirs(A.out, exist_ok=True)
    rawp = os.path.join(A.out, "raw.jsonl")
    done = set()
    rows = []
    if os.path.exists(rawp):
        for line in open(rawp):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("ok"):
                done.add((r["scen"], r["lam"], r["method"], r["pi"], r["seed"]))
                rows.append(r)
    caps = A.bd_caps.split(",") if A.bd_caps else None

    def in_grid(method, pi):
        return not (caps and method == "BD-roll-full" and RUN.REG[method][1][pi]["cap"] not in caps)

    tasks = []
    for scen, lam in C.POINTS:
        for method in C.TUNED:
            for pi in range(len(RUN.REG[method][1])):
                if not in_grid(method, pi):
                    continue
                for seed in C.VAL_SEEDS:
                    t = (scen, lam, method, pi, seed)
                    if t not in done:
                        tasks.append(t)
    tasks.sort(key=lambda t: -(100 if t[2] == "BD-roll-full" else 1) * t[1] * (1.2 if t[0] == "T1" else 1.0))
    print(f"tune: {len(tasks)} tasks to run, {len(done)} done", flush=True)
    t0 = time.time()
    nerr = 0
    with open(rawp, "a") as f, Pool(A.procs, initializer=init) as pool:
        for i, r in enumerate(pool.imap_unordered(tune_task, tasks)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if r["ok"]:
                rows.append(r)
            elif not r.get("skip"):
                nerr += 1
                print("ERROR", r["scen"], r["lam"], r["method"], r["pi"], r["seed"], r["err"].splitlines()[-1], flush=True)
            if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                print(f"[{i + 1}/{len(tasks)} {time.time() - t0:.0f}s] last {r['method']} wall {r.get('wall', 0):.1f}s",
                      flush=True)
    chosen, table = {}, {}
    complete = True
    for scen, lam in C.POINTS:
        pk = f"{scen}_{lam:.3f}"
        chosen[pk], table[pk] = {}, {}
        for method in C.TUNED:
            grid, skey = RUN.REG[method][1], RUN.REG[method][3]
            best, tab = None, []
            for pi, prm in enumerate(grid):
                if not in_grid(method, pi):
                    continue
                rs = [r for r in rows if r["scen"] == scen and r["lam"] == lam and r["method"] == method and r["pi"] == pi]
                by = {r["seed"]: r for r in rs}
                if any(sd not in by for sd in C.VAL_SEEDS):
                    complete = False
                    continue
                ks = [_key(by[sd], skey) for sd in C.VAL_SEEDS]
                mk = tuple(sum(k[i] for k in ks) / len(ks) for i in range(len(ks[0])))
                tab.append({"pi": pi, "param": prm, "key": mk, "goodput": [by[sd]["goodput"] for sd in C.VAL_SEEDS]})
                if best is None or mk > best[0]:
                    best = (mk, pi, prm)
            table[pk][method] = tab
            if best is not None:
                chosen[pk][method] = {"param": best[2], "pi": best[1], "key": best[0], "select_key": skey}
    out = {"chosen": chosen, "complete": complete, "errors": nerr, "seeds": list(C.VAL_SEEDS), "hcut": C.HCUT,
           "bd_caps": caps or "all",
           "rule": "seed-mean of run.py's selection key over the validation seeds, strict improvement keeps the earlier "
                   "grid entry", "table": table}
    json.dump(out, open(os.path.join(A.out, "chosen.json"), "w"), indent=1)
    print("TUNE_DONE complete=%s errors=%d wall=%.0fs" % (complete, nerr, time.time() - t0), flush=True)
    for pk, d in chosen.items():
        print(pk, {m: (v["param"], [round(x, 4) for x in v["key"]]) for m, v in d.items()}, flush=True)


def sim_task(r):
    try:
        tr, sc, skey = C.trace(r["scen"], r["lam"], r["seed"], r["hcut"], G["bits"])
        t0 = time.time()
        res = E.run(G["m"], tr, C.make_sched(r["method"], r["param"]), dl_mode=C.DL_MODE, qual=G["q"], seed_key=skey,
                    keep_log=True)
        doc = {"meta": {"id": r["id"], "scen": r["scen"], "lam": r["lam"], "seed": r["seed"], "hcut": r["hcut"],
                        "method": r["method"], "param": r["param"], "tag": r["tag"], "n": len(tr["a"]), "H_sim": C.H_SIM,
                        "dl_mode": C.DL_MODE, "kind": "sim", "wall_s": time.time() - t0,
                        "sim_snapshot": os.path.basename(C.SIM), "coda_sha256": hashlib.sha256(
                            open(os.path.join(C.SIM, "policies", "coda.py"), "rb").read()).hexdigest()},
               "summary": res["summary"], "req": res["req"], "calls": res["calls"]}
        p = os.path.join(r["out"], "sim", r["id"] + ".json.gz")
        with gzip.open(p + ".tmp", "wt") as f:
            json.dump(doc, f, default=float)
        os.replace(p + ".tmp", p)
        return {"id": r["id"], "ok": True, "goodput": res["summary"]["goodput"], "wall": time.time() - t0}
    except Exception:
        return {"id": r["id"], "ok": False, "err": traceback.format_exc()}


def simrun(A):
    os.makedirs(os.path.join(A.out, "sim"), exist_ok=True)
    plan = C.build_plan(A.mode, A.tune or None)
    for r in plan:
        r["out"] = A.out
    nerr = 0
    with Pool(min(A.procs, len(plan)), initializer=init) as pool:
        for x in pool.imap_unordered(sim_task, plan):
            if x["ok"]:
                print(f"sim {x['id']} goodput={x['goodput']:.4f} ({x['wall']:.1f}s)", flush=True)
            else:
                nerr += 1
                print("ERROR", x["id"], x["err"], flush=True)
    print(f"SIMRUN_DONE runs={len(plan)} errors={nerr}", flush=True)


def repro_task(t):
    scen, lam, ref = t
    try:
        with gzip.open(ref, "rt") as f:
            doc = json.load(f)
        tr, sc, skey = C.trace(scen, lam, C.EVAL_SEED, 1e9, G["bits"])
        prm = C.chosen_coda()
        res = E.run(G["m"], tr, C.make_sched("CoDA", prm), dl_mode=C.DL_MODE, qual=G["q"], seed_key=skey, keep_log=True)
        mine = json.loads(json.dumps({"req": res["req"], "calls": res["calls"]}, default=float))
        diff = []
        if doc["meta"]["param"] != prm:
            diff.append("param")
        for k in ("a", "d", "smin", "tx", "inter", "steps", "tgt", "start", "gen", "dl_end", "status", "ontime"):
            if mine["req"][k] != doc["req"][k]:
                diff.append("req." + k)
        for k in ("t", "nb", "dur", "k", "mem"):
            if mine["calls"][k] != doc["calls"][k]:
                diff.append("calls." + k)
        return {"scen": scen, "lam": lam, "n": len(tr["a"]), "goodput": res["summary"]["goodput"],
                "goodput_ref": doc["summary"]["goodput"], "diff": diff, "match": not diff}
    except Exception:
        return {"scen": scen, "lam": lam, "match": False, "diff": ["error"], "err": traceback.format_exc()}


def repro(A):
    tasks = [(s, l, os.path.join(A.ref, f"{s}_lam{l:.3f}_s{C.EVAL_SEED}.json.gz")) for s, l in C.POINTS]
    with Pool(min(A.procs, len(tasks)), initializer=init) as pool:
        out = list(pool.imap(repro_task, tasks))
    json.dump(out, open(os.path.join(A.out, "repro.json"), "w"), indent=1)
    for r in out:
        print("REPRO", r["scen"], r["lam"], "MATCH" if r["match"] else "MISMATCH " + str(r["diff"]),
              r.get("goodput"), r.get("goodput_ref"), r.get("err", ""), flush=True)
    print("REPRO_ALL_MATCH" if all(r["match"] for r in out) else "REPRO_MISMATCH", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "simrun", "repro"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="smoke", choices=["smoke", "full", "r2"])
    ap.add_argument("--tune", default="")
    ap.add_argument("--ref", default=os.path.join(HERE, "ref"))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--bd_caps", default="")   # tune: restrict the BD-roll-full grid to these caps (default: all 48)
    A = ap.parse_args()
    {"tune": tune, "simrun": simrun, "repro": repro}[A.cmd](A)


if __name__ == "__main__":
    main()
