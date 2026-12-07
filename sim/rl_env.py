# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""gym-style interface for the DRL baselines (D2SAC, PPO; trained in week 2, not here).

The environment wraps the engine generator: it stops at every arrival (action part 2: admit the newest arrival or
not) and at every call decision (action part 1: batch-size level; the batch is then the requests of earliest deadline
that can still finish alone). Observation (float32, 32 * 3 + 2): for the 32 live requests of earliest deadline,
remaining steps / 50, remaining generation budget (d - now - downlink) / 15 s, tier index / 2 (zero padded); then the
arrival rate of the last 30 s / 2 req/s and the event flag (1 = arrival, 0 = call). Reward: number of requests whose
generation ended in time (gen + downlink <= deadline) since the previous step; info["summary"] holds the final metrics
(downlink included) when done.
"""
import numpy as np

from engine import Decision, Log, State, finalize, loop
from policies.base import Base, alone_ok

KLEVELS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
NOBS = 32


class _External(Base):
    name = "external"
    order = "deadline"
    external = True


class StepBatchEnv:
    def __init__(self, m, tr, qual=None, dl_mode="edf", rate_win=30.0, tiers=(8, 15, 25)):
        self.m, self.tr, self.qual, self.dl_mode, self.win = m, tr, qual, dl_mode, float(rate_win)
        self.tiers = {s: i for i, s in enumerate(tiers)}
        self.obs_dim = NOBS * 3 + 2
        self.n_actions = (len(KLEVELS), 2)

    def reset(self):
        self.st = State(self.m, self.tr, self.qual)
        self.log = Log(self.st.n)
        self.sched = _External()
        self.g = loop(self.st, self.sched, self.log)
        self.counted = set()
        self.done = False
        try:
            self.ev = next(self.g)
        except StopIteration:
            self.done = True
            self.ev = None
        return self._obs()

    def _obs(self):
        st = self.st
        o = np.zeros(self.obs_dim, np.float32)
        Q = sorted(st.Q, key=lambda j: st.d[j])[:NOBS]
        for i, j in enumerate(Q):
            o[3 * i] = (st.tgt[j] - st.done[j]) / 50.0
            o[3 * i + 1] = (st.d[j] - st.now - st.tx[j]) / 15.0
            o[3 * i + 2] = self.tiers.get(st.smin[j], 0) / 2.0
        cnt = sum(1 for t in st.arr_t if t > st.now - self.win)
        o[-2] = cnt / self.win / 2.0
        o[-1] = 1.0 if (self.ev is not None and self.ev[0] == "arrival") else 0.0
        return o

    def step(self, action):
        if self.done:
            raise RuntimeError("episode finished")
        kidx, admit = int(action[0]), int(action[1])
        st = self.st
        if self.ev[0] == "arrival":
            dc = Decision(reject=[] if admit else [self.ev[1]])
        else:
            keep = [j for j in st.Q if alone_ok(st, j)]
            drops = [j for j in st.Q if j not in set(keep)]
            k = KLEVELS[kidx]
            dc = Decision(batch=keep[:k], drop=drops, k=k)
        try:
            self.ev = self.g.send(dc)
        except StopIteration:
            self.done = True
            self.ev = None
        r = 0
        for j, gt in enumerate(self.log.gen):
            if gt is not None and j not in self.counted:
                self.counted.add(j)
                r += int(gt + st.tx[j] <= st.d[j] + 1e-9 and st.done[j] >= st.smin[j])
        info = {}
        if self.done:
            info["summary"] = finalize(st, self.log, self.sched, self.dl_mode, self.qual, False)["summary"]
        return self._obs(), float(r), self.done, info
