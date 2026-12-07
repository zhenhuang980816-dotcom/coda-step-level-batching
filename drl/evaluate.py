# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Evaluate the selected checkpoints on the evaluation traces (same generator, seeds and defaults as the full sweep).

python evaluate.py --train_root OUT/train --out OUT/eval [--seeds 0:9] [--procs 10] [--lamsT1 ...] [--lamsT2 ...]
For every model DIR in train_root (named <algo>_<scen>, best checkpoint in DIR/best.json) and every (rate, seed) runs
one episode with argmax actions on the CPU (1 thread) and writes OUT/eval/runs/<scen>/<D2SAC|PPO>/lam<rate>_s<seed>.json.gz
in the layout of sim/run.py (meta, summary, req, calls, grid), so sim/metrics.py and the sweep tables can
read it. summary.rt_ms / rt_arr_ms hold the inference time per call / arrival decision (observation + mask + forward +
argmax); the raw per-decision times are kept under "rt" for pooled statistics.
"""
import argparse
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from drl_env import GRID, N_ACT, OBS_DIM, World  # noqa: E402
from rollout import SCHEME, load_policy, rt_stats, run_episode, setup_torch  # noqa: E402

G = {}


def init(models):
    setup_torch(1)
    G["world"] = World()
    G["pol"] = {k: load_policy(v["algo"], v["ckpt"])[0] for k, v in models.items()}
    G["models"] = models
    o, m = np.zeros(OBS_DIM, np.float32), np.ones(N_ACT, bool)
    for pol in G["pol"].values():  # one-time initialisation of the CPU kernels, kept out of the per-decision timing
        for _ in range(50):
            pol.act(o, m, True)


def fname(out, scen, scheme, lam, seed):
    return os.path.join(out, "runs", scen, scheme, f"lam{lam:.3f}_s{seed}.json.gz")


def run_task(task):
    key, lam, seed, out = task
    md = G["models"][key]
    t0 = time.time()
    env, rt_c, rt_a, acts = run_episode(G["pol"][key], G["world"], md["scen"], lam, seed, keep_log=True, timing=True)
    res = env.result
    s = res["summary"]
    s["rt_ms"] = rt_stats(rt_c, True)
    s["rt_arr_ms"] = rt_stats(rt_a, False)
    s["rt_all_ms"] = rt_stats(rt_c + rt_a, True)
    s["infer"] = {"device": "cpu", "threads": 1, "policy": "argmax"}
    s["action_counts"] = acts.tolist()
    s["wall_s"] = time.time() - t0
    sc = G["world"].scen(md["scen"])
    param = {"algo": md["algo"], "ckpt": os.path.basename(md["ckpt"]), "env_steps": md["env_steps"]}
    doc = {"meta": {"scen": md["scen"], "lam": lam, "seed": seed, "scheme": md["scheme"], "n": s["n"], "dl_mode": "edf",
                    "param": param, "H": sc["H"], "sid": sc["sid"], "wall_s": time.time() - t0,
                    "timing": "../data/timing_v100_s4.json", "synth": None, "select_key": "drl", "staged": False},
           "summary": s, "req": res["req"], "calls": res["calls"], "grid": [{"param": param, "stage": 1, "summary": s}],
           "rt": {"call_ms": [x * 1e3 for x in rt_c], "arr_ms": [x * 1e3 for x in rt_a]}}
    p = fname(out, md["scen"], md["scheme"], lam, seed)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with gzip.open(p + ".tmp", "wt") as f:
        json.dump(doc, f, default=float)
    os.replace(p + ".tmp", p)
    return key, lam, seed, s["goodput"], s["rt_ms"]["mean"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0:9")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--lamsT1", default="")
    ap.add_argument("--lamsT2", default="")
    A = ap.parse_args()
    a, b = (int(x) for x in A.seeds.split(":")) if ":" in A.seeds else (int(A.seeds), int(A.seeds))
    seeds = list(range(a, b + 1))
    lams = {"T1": [float(x) for x in A.lamsT1.split(",")] if A.lamsT1 else GRID["T1"],
            "T2": [float(x) for x in A.lamsT2.split(",")] if A.lamsT2 else GRID["T2"]}
    models = {}
    for d in sorted(os.listdir(A.train_root)):
        bp = os.path.join(A.train_root, d, "best.json")
        if not os.path.exists(bp):
            print("no best.json in", d, flush=True)
            continue
        algo, scen = d.split("_")
        best = json.load(open(bp))
        models[d] = {"algo": algo, "scen": scen, "scheme": SCHEME[algo], "ckpt": os.path.join(A.train_root, d, best["path"]),
                     "env_steps": best["env_steps"]}
    tasks = [(k, lam, sd, A.out) for k, md in models.items() for lam in lams[md["scen"]] for sd in seeds
             if not os.path.exists(fname(A.out, md["scen"], md["scheme"], lam, sd))]
    tasks.sort(key=lambda t: (-(3.0 if models[t[0]]["algo"].startswith("d2sac") else 1.0) * t[1]))
    os.makedirs(A.out, exist_ok=True)
    json.dump({"models": models, "seeds": seeds, "lams": lams, "n_tasks": len(tasks), "argv": sys.argv},
              open(os.path.join(A.out, "eval_meta.json"), "w"), indent=1)
    t0 = time.time()
    with Pool(A.procs, initializer=init, initargs=(models,)) as pool:
        for i, r in enumerate(pool.imap_unordered(run_task, tasks)):
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:.0f}s] {r[0]} lam={r[1]} seed={r[2]} goodput={r[3]:.4f} "
                  f"rt={r[4]:.3f}ms ({r[5]:.1f}s)", flush=True)
    print(f"EVAL_DONE tasks={len(tasks)} wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
