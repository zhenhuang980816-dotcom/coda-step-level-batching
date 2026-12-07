# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Shared helpers: policy loading and one test episode (argmax actions), with per-decision inference timing."""
import json
import os
import time

import numpy as np
import torch

from drl_env import N_ACT, OBS_DIM, DRLEnv

SID = {"T1": 1, "T2": 2}
SCHEME = {"d2sac": "D2SAC", "ppo": "PPO", "d2sacg99": "D2SAC-g99",  # d2sacg99: D2SAC with gamma 0.99 (not in the paper)
          "ppoent": "PPO-ent"}  # ppoent: PPO with entropy coefficient 0.01 (not in the paper)


def setup_torch(threads=1):
    torch.set_num_threads(threads)
    torch.set_flush_denormal(True)


def load_policy(algo, path):
    ck = torch.load(path, map_location="cpu")
    if algo.startswith("d2sac"):
        from d2sac import D2SACPolicy
        return D2SACPolicy(OBS_DIM, N_ACT, ck.get("hp"), ck["actor"]), ck.get("meta", {})
    from ppo import PPOPolicy
    return PPOPolicy(OBS_DIM, N_ACT, ck.get("hp"), ck["actor"]), ck.get("meta", {})


def episode_seed(scen, lam, seed):
    """torch seed of a test episode (the D2SAC actor samples x_T and the reverse-chain noise even at test time)"""
    return int(1_000_003 * int(seed) + 1000 * int(round(float(lam) * 1000)) + SID[scen])


def run_episode(pol, world, scen, lam, seed, keep_log=False, timing=False):
    torch.manual_seed(episode_seed(scen, lam, seed))
    tr = world.trace(scen, lam, seed)
    env = DRLEnv(world.m, tr, world.q, keep_log=keep_log)
    env.reset()
    rt_c, rt_a = [], []
    pc = time.perf_counter
    acts = np.zeros(N_ACT, np.int64)
    while not env.done:
        t0 = pc()
        o = env.observe()
        m = env.mask()
        a = pol.act(o, m, True)
        t1 = pc()
        if not m[a]:
            raise RuntimeError(f"invalid action {a}")
        ev = env.ev[0]
        env.act(a)
        acts[a] += 1
        if timing:
            (rt_c if ev == "call" else rt_a).append(t1 - t0)
    return env, rt_c, rt_a, acts


def rt_stats(xs, full=True):
    x = np.asarray(xs, float) * 1e3
    if x.size == 0:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p99": 0.0, "max": 0.0} if full else {"n": 0, "mean": 0.0, "p99": 0.0,
                                                                                         "max": 0.0}
    d = {"n": int(x.size), "mean": float(x.mean()), "p99": float(np.percentile(x, 99)), "max": float(x.max())}
    if full:
        d["p50"] = float(np.percentile(x, 50))
    return d


def read_jsonl(p):
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut by a killed process
                pass
    return out


def append_jsonl(p, rec):
    with open(p, "a") as f:
        f.write(json.dumps(rec) + "\n")
