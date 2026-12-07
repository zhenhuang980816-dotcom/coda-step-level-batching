# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Scheme F (fluid-test scheme), ported from the first rough-estimate script: enumerated batch size + Moore-Hodgson
admission under the fluid test with headroom eta. F-drop rejects the removed not-started requests at once, F-defer keeps
them queued. Both drop requests that cannot finish even alone (at the top of every engine iteration, as in the rough
estimate)."""
import heapq

from .base import BMAX, Base, Decision, alone_ok
from .rules import KGRID


def mh_decide(st, Q, eta):
    """est_F.mh_decide: Q in deadline order -> (k, A, removed, violations)"""
    m = st.m
    now = st.now
    nn = len(Q)
    dec = m.t_dec1
    te1 = m.TE(1)
    remv = [st.tgt[j] - st.done[j] for j in Q]
    stv = [st.started[j] for j in Q]
    bud = [st.d[j] - now - st.tx[j] - dec - (0.0 if stv[p] else te1) for p, j in enumerate(Q)]
    kl = sorted(set([x for x in KGRID if x < nn] + [min(nn, BMAX)]))
    best = None
    for k in kl:
        r = min(k, nn)
        tau = float(m.Tarr[r])
        c = tau / r
        inA = [False] * nn
        heap = []
        cum = 0.0
        nA = 0
        viol = 0
        removed = []
        for p in range(nn):
            own = remv[p] * tau <= bud[p] + 1e-9
            if not stv[p] and not own:
                removed.append(p)
                continue
            w = c * remv[p] + dec
            inA[p] = True
            nA += 1
            cum += w
            if not stv[p]:
                heapq.heappush(heap, (-w, -p, p))
            lim = eta * (bud[p] + 1e-9) + dec
            while cum > lim and heap:
                negw, _, x = heapq.heappop(heap)
                inA[x] = False
                nA -= 1
                cum += negw
                removed.append(x)
                if x == p:
                    break
            if inA[p] and (cum > lim or not own):
                viol += 1
        key = (nA - viol, k, -c)
        if best is None or key > best[0]:
            best = (key, k, inA, removed, viol)
    _, k, inA, removed, viol = best
    A = [Q[p] for p in range(nn) if inA[p]]
    return k, A, [Q[p] for p in removed], viol


class SchedF(Base):
    name = "F"

    def __init__(self, treat="drop", eta=1.0):
        self.drop_mode = treat == "drop"
        self.eta = float(eta)

    def reset(self, st):
        self.viol_sum = self.viol_dec = self.decisions = self.fallback = 0

    def on_tick(self, st):
        drops = [j for j in st.Q if not alone_ok(st, j)]
        return Decision(drop=drops) if drops else None

    def on_arrival(self, st, i):
        if not self.drop_mode:
            return None
        _, _, rmv, _ = mh_decide(st, st.Q, self.eta)
        return Decision(reject=rmv) if rmv else None

    def decide(self, st):
        keep, drops = [], []
        for j in st.Q:
            (keep if alone_ok(st, j) else drops).append(j)
        if not keep:
            return Decision(drop=drops)
        k, A, rmv, viol = mh_decide(st, keep, self.eta)
        self.decisions += 1
        self.viol_sum += viol
        self.viol_dec += int(viol > 0)
        rej = []
        if self.drop_mode and rmv:
            rs = set(rmv)
            rej = rmv
            keep = [j for j in keep if j not in rs]
        if not A:
            if not keep:
                return Decision(drop=drops, reject=rej)
            A, k = keep[:1], 1
            self.fallback += 1
        return Decision(batch=A[:min(k, len(A))], drop=drops, reject=rej, k=k)

    def stats(self):
        dd = max(self.decisions, 1)
        return {"decisions": self.decisions, "viol_per_decision": self.viol_sum / dd,
                "viol_decision_frac": self.viol_dec / dd, "fallback_calls": self.fallback}
