# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Train one DRL baseline on one scenario (one general policy over the scenario's arrival-rate grid).

python train.py --algo d2sac|ppo --scen T1|T2 --out DIR [--minutes 55] [--device cuda] [--ckpt_every N]
Training traces: episode e uses the trace (scen, lam_e, seed 1000 + e) of the sim/workload.py generator, lam_e drawn
uniformly from the scenario's main grid by default_rng([1000, sid]) (both algorithms see the same trace sequence).
Validation seeds 100-102 and evaluation seeds 0-9 never occur in training.
Writes DIR/train.jsonl (one line per episode and per update round), DIR/ckpt/ck_<env steps>.pt, DIR/ckpt_index.jsonl
(read by validate.py) and DIR/train_done.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from drl_env import GRID, N_ACT, OBS_DIM, DRLEnv, World  # noqa: E402
from rollout import SID, append_jsonl, setup_torch  # noqa: E402


class TraceStream:
    def __init__(self, world, scen, seed_base=1000, lams=None):
        self.w, self.scen = world, scen
        self.lams = list(lams or GRID[scen])
        self.rng = np.random.default_rng([seed_base, SID[scen]])
        self.seed_base, self.e = seed_base, 0

    def next(self):
        lam = float(self.lams[int(self.rng.integers(len(self.lams)))])
        seed = self.seed_base + self.e
        self.e += 1
        return lam, seed, DRLEnv(self.w.m, self.w.trace(self.scen, lam, seed), self.w.q)


class Ckpt:
    def __init__(self, out, algo, scen, hp):
        self.out, self.algo, self.scen, self.hp = out, algo, scen, hp
        os.makedirs(os.path.join(out, "ckpt"), exist_ok=True)
        self.last = -1

    def save(self, actor_state, meta):
        if meta["env_steps"] == self.last:
            return
        rel = os.path.join("ckpt", f"ck_{meta['env_steps']:09d}.pt")
        p = os.path.join(self.out, rel)
        torch.save({"actor": actor_state, "hp": self.hp, "meta": dict(meta, algo=self.algo, scen=self.scen)}, p + ".tmp")
        os.replace(p + ".tmp", p)
        append_jsonl(os.path.join(self.out, "ckpt_index.jsonl"), dict(meta, path=rel))
        self.last = meta["env_steps"]


def train_d2sac(A, world, out, log):
    from d2sac import D2SAC, HP, Replay
    hp = dict(HP)
    if A.spc:
        hp["step_per_collect"] = A.spc
    if A.gamma:
        hp["gamma"] = A.gamma
    dev = A.device if (A.device == "cpu" or torch.cuda.is_available()) else "cpu"
    ag = D2SAC(OBS_DIM, N_ACT, dev, hp, seed=10 * SID[A.scen] + 1, graph=bool(A.graph))
    buf = Replay(hp["buffer"], OBS_DIM, N_ACT)
    rng = np.random.default_rng(10 * SID[A.scen] + 1)
    rng_act = np.random.default_rng(100 + SID[A.scen])
    ck = Ckpt(out, "d2sac", A.scen, hp)
    ts = TraceStream(world, A.scen)
    t0 = time.time()
    steps = eps = rounds = 0
    lam, seed, env = ts.next()
    o, mk = env.reset(), env.mask()
    ret = 0.0
    nst = 0
    ck.save(ag.state()["actor"], {"env_steps": 0, "updates": 0, "episodes": 0, "wall_s": 0.0})
    spc, nup = hp["step_per_collect"], int(round(hp["update_per_step"] * hp["step_per_collect"]))
    stop = ""
    while not stop:
        tc = time.time()
        for _ in range(spc):
            a = ag.act(o, mk, rng_act)
            r, done = env.act(a)
            o2, m2 = env.observe(), env.mask()
            buf.add(o, mk, a, r, o2, m2, done)
            steps += 1
            nst += 1
            ret += r
            if done:
                s = env.result["summary"]
                append_jsonl(log, {"type": "ep", "ep": eps, "lam": lam, "seed": seed, "n": s["n"],
                                   "goodput": s["goodput"], "ontime": int(round(s["goodput"] * s["n"])), "ret": ret,
                                   "steps": nst, "env_steps": steps, "wall_s": time.time() - t0})
                eps += 1
                lam, seed, env = ts.next()
                o, mk = env.reset(), env.mask()
                ret, nst = 0.0, 0
            else:
                o, mk = o2, m2
            if buf.full():
                break
        tu = time.time()
        cs = torch.zeros((), device=ag.dev)
        as_ = torch.zeros((), device=ag.dev)
        hs = torch.zeros((), device=ag.dev)
        for _ in range(nup):
            cl, al, H = ag.update(buf.sample(hp["batch"], hp["n_step"], hp["gamma"], rng))
            cs += cl.detach()
            as_ += al.detach()
            hs += H.detach().mean()
        rounds += 1
        te = time.time()
        append_jsonl(log, {"type": "round", "round": rounds, "env_steps": steps, "updates": ag.updates,
                           "episodes": eps, "wall_s": te - t0, "t_collect": tu - tc, "t_update": te - tu,
                           "critic_loss": float(cs.item()) / nup, "actor_loss": float(as_.item()) / nup,
                           "entropy": float(hs.item()) / nup})
        if te - t0 > A.minutes * 60:
            stop = "time"
        elif A.max_steps and steps >= A.max_steps:
            stop = "steps"
        elif buf.full():
            stop = "buffer"
        meta = {"env_steps": steps, "updates": ag.updates, "episodes": eps, "wall_s": te - t0}
        if rounds % A.ckpt_every == 0 or stop:
            ck.save(ag.state()["actor"], meta)
    return {"stop": stop, "env_steps": steps, "updates": ag.updates, "episodes": eps, "rounds": rounds,
            "wall_s": time.time() - t0, "device": str(ag.dev), "cuda_graph": ag.graph_on, "hp": hp}


def train_ppo(A, world, out, log):
    from ppo import HP, PPO
    hp = dict(HP)
    if A.episodes:
        hp["episodes"] = A.episodes
    if A.ent:
        hp["ent_coef"] = A.ent
    ag = PPO(OBS_DIM, N_ACT, hp, seed=10 * SID[A.scen] + 2)
    ck = Ckpt(out, "ppo", A.scen, hp)
    ts = TraceStream(world, A.scen)
    t0 = time.time()
    steps = eps = 0
    lam, seed, env = ts.next()
    o, mk = env.reset(), env.mask()
    ret, nst = 0.0, 0
    ck.save(ag.state()["actor"], {"env_steps": 0, "updates": 0, "episodes": 0, "wall_s": 0.0})
    stop = ""
    while not stop:
        a, lp, v = ag.act(o, mk)
        r, done = env.act(a)
        full = ag.store(o, mk, a, lp, v, r, done)
        steps += 1
        nst += 1
        ret += r
        if done:
            s = env.result["summary"]
            append_jsonl(log, {"type": "ep", "ep": eps, "lam": lam, "seed": seed, "n": s["n"], "goodput": s["goodput"],
                               "ontime": int(round(s["goodput"] * s["n"])), "ret": ret, "steps": nst,
                               "env_steps": steps, "wall_s": time.time() - t0})
            eps += 1
            lam, seed, env = ts.next()
            env.reset()
            ret, nst = 0.0, 0
        o, mk = env.observe(), env.mask()
        if full:
            al, cl = ag.update(0.0 if done else ag.value(o))
            if ag.updates % 20 == 0:
                append_jsonl(log, {"type": "round", "round": ag.updates, "env_steps": steps, "episodes": eps,
                                   "wall_s": time.time() - t0, "actor_loss": al, "critic_loss": cl})
        if done:
            if time.time() - t0 > A.minutes * 60:
                stop = "time"
            elif eps >= hp["episodes"]:
                stop = "episodes"
            elif A.max_steps and steps >= A.max_steps:
                stop = "steps"
            if eps % A.ckpt_every == 0 or stop:
                ck.save(ag.state()["actor"], {"env_steps": steps, "updates": ag.updates, "episodes": eps,
                                              "wall_s": time.time() - t0})
    return {"stop": stop, "env_steps": steps, "updates": ag.updates, "episodes": eps, "wall_s": time.time() - t0,
            "device": "cpu", "hp": hp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["d2sac", "ppo"])
    ap.add_argument("--scen", required=True, choices=["T1", "T2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=55.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt_every", type=int, default=25)  # d2sac: update rounds (1000 steps each); ppo: episodes
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--spc", type=int, default=0)  # d2sac: steps per collect (default 1000)
    ap.add_argument("--episodes", type=int, default=0)  # ppo: E1 (default 2000)
    ap.add_argument("--graph", type=int, default=1)  # d2sac on the GPU: CUDA graphs for the update and the sampling
    ap.add_argument("--gamma", type=float, default=0.0)  # d2sac: override the paper's 0.95 (variant d2sacg99)
    ap.add_argument("--ent", type=float, default=0.0)  # ppo: entropy coefficient (variant ppoent)
    A = ap.parse_args()
    setup_torch(1)
    os.makedirs(A.out, exist_ok=True)
    log = os.path.join(A.out, "train.jsonl")
    world = World()
    t0 = time.time()
    info = train_d2sac(A, world, A.out, log) if A.algo == "d2sac" else train_ppo(A, world, A.out, log)
    info.update({"algo": A.algo, "scen": A.scen, "argv": sys.argv, "start": t0, "end": time.time(),
                 "torch": torch.__version__, "cuda": torch.cuda.is_available()})
    json.dump(info, open(os.path.join(A.out, "train_done.json"), "w"), indent=1)
    print("TRAIN_DONE", json.dumps({k: info[k] for k in ("algo", "scen", "stop", "env_steps", "updates", "episodes",
                                                          "wall_s")}), flush=True)


if __name__ == "__main__":
    main()
