# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""DRL environment for the D2SAC and PPO baselines, a subclass of sim/rl_env.StepBatchEnv.

sim/ is used read only. The engine, the trace generator, the decision
points, the batch rule and the reward are those of StepBatchEnv. Three changes:
  1. Observation (102 dims): the 32 x 3 request block of StepBatchEnv, then the newest arrival (remaining steps / 50,
     remaining generation budget / 15 s, tier / 2; zeros at call events), the queue length / 32, the arrival rate of
     the last 30 s / 2 req/s and the event flag (1 = arrival). In StepBatchEnv the newest arrival, the request the
     admission action is about, cannot be told apart from the other queued requests.
  2. Action encoding: 12 discrete actions, 0..9 = batch-size level {1,2,3,4,6,8,12,16,24,32} (call events),
     10 = reject, 11 = admit (arrival events), with a validity mask. At a call event the levels whose size is at least
     the number n of alone-feasible requests all give the same batch (all n), only the smallest of them stays valid.
     Same set of reachable decisions as the joint 10 x 2 encoding of StepBatchEnv.
  3. Reward bookkeeping: the same reward (requests generated in this step whose generation end + downlink time <=
     deadline and steps >= s_min), counted over the members of the call just run (only those can finish in a step)
     instead of a scan over all requests; the arrival rate uses bisect on the sorted arrival times. Same values.
Batch rule (unchanged): the requests that can still finish alone, earliest deadline first, the first k form the call;
requests that cannot finish alone are dropped.
"""
import bisect
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.environ.get("AM_SIM", os.path.normpath(os.path.join(HERE, "..", "sim")))
DATA = os.environ.get("AM_DATA", os.path.normpath(os.path.join(SIM, "..", "data")))
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from engine import Decision, Log, State, finalize, loop  # noqa: E402
from model import Model, Quality  # noqa: E402
from policies.base import alone_ok  # noqa: E402
from rl_env import KLEVELS, NOBS, StepBatchEnv, _External  # noqa: E402
from workload import load_bits, make_trace, scenario  # noqa: E402

N_ACT = len(KLEVELS) + 2      # 12
A_REJECT, A_ADMIT = len(KLEVELS), len(KLEVELS) + 1
OBS_DIM = NOBS * 3 + 3 + 3    # 102
GRID = {"T1": [0.9, 1.1, 1.3, 1.5, 1.7, 1.9], "T2": [0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9]}
TIMING = "timing_v100_s4.json"
QUALITY = "quality_s4.json"
JPEG = "jpeg_bits_s2.json"


class World:
    """model, quality table and image sizes, loaded as in sim/run.py init()"""

    def __init__(self, data=DATA, H=300.0):
        self.data = data
        self.m = Model(timing=os.path.join(data, TIMING))
        self.q = Quality(os.path.join(data, QUALITY))
        self.bits = load_bits(os.path.join(data, JPEG))
        self.H = float(H)

    def scen(self, name):  # same as run.scen_of with no scen_over
        return scenario(name, {"H": self.H})

    def trace(self, name, lam, seed):
        return make_trace(self.scen(name), float(lam), int(seed), self.bits)


class DRLEnv(StepBatchEnv):
    def __init__(self, m, tr, qual=None, dl_mode="edf", rate_win=30.0, tiers=(8, 15, 25), keep_log=False):
        super().__init__(m, tr, qual, dl_mode, rate_win, tiers)
        self.obs_dim = OBS_DIM
        self.n_actions = N_ACT
        self.keep_log = keep_log

    # ------------------------------------------------------------------ episode
    def reset(self):
        self.st = State(self.m, self.tr, self.qual)
        self.log = Log(self.st.n)
        self.sched = _External()
        self.g = loop(self.st, self.sched, self.log)
        self.done = False
        self.result = None
        self.n_ontime_gen = 0
        try:
            self.ev = next(self.g)
        except StopIteration:
            self._finish()
        return self.observe()

    def _finish(self):
        self.done = True
        self.ev = None
        self.result = finalize(self.st, self.log, self.sched, self.dl_mode, self.qual, self.keep_log)

    def event(self):
        return None if self.ev is None else self.ev[0]

    # ------------------------------------------------------------------ observation and mask
    def observe(self):
        st = self.st
        o = np.zeros(OBS_DIM, np.float32)
        if self.done:
            return o
        Q = sorted(st.Q, key=lambda j: st.d[j])[:NOBS]
        for i, j in enumerate(Q):
            o[3 * i] = (st.tgt[j] - st.done[j]) / 50.0
            o[3 * i + 1] = (st.d[j] - st.now - st.tx[j]) / 15.0
            o[3 * i + 2] = self.tiers.get(st.smin[j], 0) / 2.0
        b = 3 * NOBS
        if self.ev[0] == "arrival":
            j = self.ev[1]
            o[b] = (st.tgt[j] - st.done[j]) / 50.0
            o[b + 1] = (st.d[j] - st.now - st.tx[j]) / 15.0
            o[b + 2] = self.tiers.get(st.smin[j], 0) / 2.0
        o[b + 3] = len(st.Q) / 32.0
        cnt = len(st.arr_t) - bisect.bisect_right(st.arr_t, st.now - self.win)
        o[b + 4] = cnt / self.win / 2.0
        o[b + 5] = 1.0 if self.ev[0] == "arrival" else 0.0
        return o

    def n_keep(self):
        st = self.st
        return sum(1 for j in st.Q if alone_ok(st, j))

    def mask(self):
        mk = np.zeros(N_ACT, bool)
        if self.done:
            mk[0] = True
            return mk
        if self.ev[0] == "arrival":
            mk[A_REJECT] = mk[A_ADMIT] = True
            return mk
        n = self.n_keep()
        for i, k in enumerate(KLEVELS):
            mk[i] = True
            if k >= n:  # smallest level that takes all n alone-feasible requests; larger levels give the same batch
                break
        return mk

    # ------------------------------------------------------------------ transition
    def act(self, a):
        """apply action a (0..11) at the current event; returns (reward, done)"""
        if self.done:
            raise RuntimeError("episode finished")
        a = int(a)
        st = self.st
        batch = []
        if self.ev[0] == "arrival":
            if a not in (A_REJECT, A_ADMIT):
                raise ValueError(f"action {a} at an arrival event")
            dc = Decision(reject=[] if a == A_ADMIT else [self.ev[1]])
        else:
            if not 0 <= a < len(KLEVELS):
                raise ValueError(f"action {a} at a call event")
            keep = [j for j in st.Q if alone_ok(st, j)]
            ks = set(keep)
            drops = [j for j in st.Q if j not in ks]
            k = KLEVELS[a]
            batch = keep[:k]
            dc = Decision(batch=batch, drop=drops, k=k)
        try:
            self.ev = self.g.send(dc)
        except StopIteration:
            self.ev = None
        r = 0
        gen = self.log.gen
        for j in batch:
            gt = gen[j]
            if gt is not None:
                r += int(gt + st.tx[j] <= st.d[j] + 1e-9 and st.done[j] >= st.smin[j])
        self.n_ontime_gen += r
        if self.ev is None:
            self._finish()
        return float(r), self.done

    def step(self, a):
        r, done = self.act(a)
        info = {"summary": self.result["summary"]} if done else {}
        return self.observe(), r, done, info


def load_json(p):
    with open(p) as f:
        return json.load(f)
