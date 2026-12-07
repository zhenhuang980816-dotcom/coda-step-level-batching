# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""TetriServe (ASPLOS '26, github.com/DiT-Serving/TetriServe, MIT), round scheduler rewritten for one GPU with
step-level batching. Source read: tetriserve/scheduler/dyn_step_scheduler.py (dyn_slo_schedule_global with "_dp",
_dynamic_programming_combo_search, _calculate_round_duration, _adjust_steps_for_synchronization, SLO_TOLERANCE = 0.07)
and tetriserve/engine/request_tracker.py.

Original: fixed-length rounds; the round length is the time of a step granularity (10 or 20 steps at 512^2) on the
slowest configuration; each round a group-knapsack DP over the first world_size requests (arrival order) picks, per
request, skip or a GPU configuration (1, 2, 4, 8 GPUs) with the steps completable in the round; capacity = number of
GPUs; value = survival (1 if round start + round time + lower bound of the remaining work <= deadline, or within 7% of
the latency threshold), ties to more scheduled requests and more GPUs used; blocks run to their allotted steps and
the scheduler is called again when they end.
One-GPU step-level version used here: the "configuration" of a request is the batch it shares; for each batch size
b = 1..min(32, N) the same DP picks exactly b requests (capacity b, unit weight), each scheduled request gets
m_j = min(rem_j, floor(R / T(b))) steps in the round, survival uses m_j T(b) for the round plus rem_j - m_j steps at
the alone speed T(1) (lower bound), plus decode, downlink and text encoding; the b with the highest survival wins
(ties to larger b). The round runs calls with the selected requests until their allotments are used or the round time
R is up; finished requests leave the batch (selective continuous batching), new arrivals wait for the next round.
Steps are fixed at s_min. Tuned: R (round length) and the drop rule (expired / alone), the latter is our addition.
"""
from .base import Base, Decision, alone_ok


class TS(Base):
    name = "TS"
    order = "arrival"

    def __init__(self, round_len=0.5, drop="alone", nmax=32, tol=0.07):
        self.R, self.drop, self.nmax, self.tol = float(round_len), drop, int(nmax), float(tol)

    def reset(self, st):
        self.S, self.allot, self.rend = [], {}, -1.0
        self.rounds = 0
        self.bsum = 0

    @staticmethod
    def _dp(skip, sch, cap):
        """literal port of the DP of _dynamic_programming_combo_search with unit GPU need; state = exactly c used"""
        dp = [None] * (cap + 1)
        dp[0] = (0, ())
        for p in range(len(skip)):
            nd = list(dp)
            for c in range(cap + 1):
                if dp[c] is not None:
                    v = dp[c][0] + skip[p]
                    if nd[c] is None or v > nd[c][0]:
                        nd[c] = (v, dp[c][1])
                if c >= 1 and dp[c - 1] is not None:
                    v = dp[c - 1][0] + sch[p]
                    if nd[c] is None or v > nd[c][0]:
                        nd[c] = (v, dp[c - 1][1] + (p,))
            dp = nd
        return (None, None) if dp[cap] is None else dp[cap]

    def decide(self, st):
        now = st.now
        keep, drops = [], []
        for j in st.Q:
            ok = (now + st.tx[j] <= st.d[j]) if self.drop == "expired" else alone_ok(st, j)
            (keep if ok else drops).append(j)
        if not keep:
            return Decision(drop=drops)
        ks = set(keep)
        mem = [j for j in self.S if j in ks and self.allot.get(j, 0) > 0]
        if mem and now + st.T[len(mem)] <= self.rend + 1e-9:
            for j in mem:
                self.allot[j] -= 1
            return Decision(batch=mem, drop=drops, k=len(mem))
        T, T1, R = st.T, st.T1, self.R
        rs, re = now, now + R
        cand = keep[:self.nmax]
        N = len(cand)
        rem = [st.tgt[j] - st.done[j] for j in cand]
        extra = [st.dec + st.tx[j] + (0.0 if st.started[j] else st.te1) for j in cand]
        dd = [st.d[j] for j in cand]
        lat = [st.d[j] - st.a[j] for j in cand]
        tol = self.tol

        def surv(end, p):
            return 1 if (end <= dd[p] or abs(end - dd[p]) / lat[p] <= tol) else 0

        skip = [surv(re + rem[p] * T1 + extra[p], p) for p in range(N)]
        best = None
        for b in range(1, min(st.bmax, N) + 1):
            nc = int(R / T[b] + 1e-9)
            if nc <= 0:
                break
            ms = [min(rem[p], nc) for p in range(N)]
            sch = [surv(rs + ms[p] * T[b] + (rem[p] - ms[p]) * T1 + extra[p], p) for p in range(N)]
            val, chosen = self._dp(skip, sch, b)
            if val is None:
                continue
            if best is None or (val, b) > best[0]:
                best = ((val, b), chosen, ms)
        if best is None:
            return Decision(drop=drops)
        chosen, ms = sorted(best[1]), best[2]
        self.S = [cand[p] for p in chosen]
        self.allot = {cand[p]: ms[p] - 1 for p in chosen}
        self.rend = re
        self.rounds += 1
        self.bsum += len(self.S)
        return Decision(batch=list(self.S), drop=drops, k=len(self.S))

    def stats(self):
        return {"rounds": self.rounds, "mean_round_batch": self.bsum / max(self.rounds, 1)}
