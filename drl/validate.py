# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Checkpoint validation worker (runs next to train.py).

python validate.py --run DIR --algo d2sac|ppo --scen T1|T2 [--seeds 100,101,102] [--lams 0.9,...] [--deadline EPOCH]
Polls DIR/ckpt_index.jsonl, evaluates every checkpoint with argmax actions on the validation traces (seeds 100-102 on
the scenario's main grid by default), appends DIR/val.jsonl, and when DIR/train_done.json exists and every checkpoint
is done writes DIR/best.json: the checkpoint with the largest mean number of on-time requests per validation trace
(ties: fewer environment steps). After the deadline only the last checkpoint is still validated.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from drl_env import GRID, World  # noqa: E402
from rollout import append_jsonl, load_policy, read_jsonl, run_episode, setup_torch  # noqa: E402


def validate(pol, world, scen, lams, seeds):
    pts = []
    for lam in lams:
        for sd in seeds:
            env, _, _, acts = run_episode(pol, world, scen, lam, sd)
            s = env.result["summary"]
            pts.append({"lam": lam, "seed": sd, "n": s["n"], "ontime": int(round(s["goodput"] * s["n"])),
                        "goodput": s["goodput"], "acts": acts.tolist()})
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--algo", required=True)
    ap.add_argument("--scen", required=True)
    ap.add_argument("--seeds", default="100,101,102")
    ap.add_argument("--lams", default="")
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--deadline", type=float, default=0.0)
    A = ap.parse_args()
    setup_torch(1)
    seeds = [int(x) for x in A.seeds.split(",")]
    lams = [float(x) for x in A.lams.split(",")] if A.lams else GRID[A.scen]
    assert not set(seeds) & set(range(10)), "validation seeds overlap the evaluation seeds"
    world = World()
    vp = os.path.join(A.run, "val.jsonl")
    done = {r["path"] for r in read_jsonl(vp)}
    t_start = time.time()
    while True:
        idx = read_jsonl(os.path.join(A.run, "ckpt_index.jsonl"))
        finished = os.path.exists(os.path.join(A.run, "train_done.json"))
        todo = [c for c in idx if c["path"] not in done]
        if A.deadline and time.time() > A.deadline and todo:
            skip, todo = todo[:-1], todo[-1:] if finished else []
            for c in skip:
                append_jsonl(vp, {"path": c["path"], "env_steps": c["env_steps"], "skipped": "deadline"})
                done.add(c["path"])
        if not todo:
            if finished and all(c["path"] in done for c in read_jsonl(os.path.join(A.run, "ckpt_index.jsonl"))):
                break
            time.sleep(A.poll)
            continue
        c = todo[0]
        t0 = time.time()
        pol, meta = load_policy(A.algo, os.path.join(A.run, c["path"]))
        pts = validate(pol, world, A.scen, lams, seeds)
        rec = {"path": c["path"], "env_steps": c["env_steps"], "updates": c.get("updates"), "episodes": c.get("episodes"),
               "wall_s": c["wall_s"], "mean_ontime": sum(p["ontime"] for p in pts) / len(pts),
               "mean_goodput": sum(p["goodput"] for p in pts) / len(pts), "points": pts, "val_s": time.time() - t0}
        append_jsonl(vp, rec)
        done.add(c["path"])
        print(f"[val {A.algo} {A.scen}] {c['path']} steps={c['env_steps']} mean_ontime={rec['mean_ontime']:.2f} "
              f"goodput={rec['mean_goodput']:.4f} ({rec['val_s']:.0f}s, {time.time() - t_start:.0f}s)", flush=True)
    recs = [r for r in read_jsonl(vp) if "mean_ontime" in r]
    best = max(recs, key=lambda r: (r["mean_ontime"], -r["env_steps"]))
    out = {k: best[k] for k in ("path", "env_steps", "updates", "episodes", "wall_s", "mean_ontime", "mean_goodput")}
    out.update({"n_validated": len(recs), "seeds": seeds, "lams": lams, "rule": "max mean on-time count, ties fewer steps"})
    json.dump(out, open(os.path.join(A.run, "best.json"), "w"), indent=1)
    print("BEST", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
