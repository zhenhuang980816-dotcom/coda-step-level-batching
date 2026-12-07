# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""EdgeT2I (Dong S. et al., IEEE TMC 25(11):21028-21043, 2026), implemented from the description in the paper.

Original: multi-server offloading x(t) (MABS) and one iteration count n(t) shared by all requests of a slot, chosen by
Lyapunov drift-plus-penalty  Y(n) = V T^serve(n) + Q (rho_avg - rho(n)) + 1/2 (rho_avg - rho(n))^2  (eq. 21) with the
virtual queue Q(t+1) = max(Q(t) + rho_avg - rho(n(t)), 0) (eq. 11); batch size 1, requests served one by one
(footnote 1); T^serve = queueing (eqs. 3-5) + generation (linear in n) + return.
Single GPU (1.6): the offloading part degenerates (one server) and is dropped; generation T^gen_j(n) = n T(1) + delta
+ TE(1); T^rem = exact remaining work W on the GPU; quality = our q normalised to [0, 1] (q(8) = 0, q(50) = 1);
n_j = max(n, s_min) (tier floor); objective of the outer tuning = on-time count (inner decision unchanged).
mode "event": every arrival decides its own n_j in {s_min..n_max} with T^serve(n) = W + n T(1) + delta + TE(1) + l_j
and updates Q once; mode tau_s (seconds): arrivals wait for the next slot boundary, the group U decides one shared n
with T^serve(n) = W + mean_j T^gen_j(n_j) (m - 1) / 2 + mean_j (T^gen_j(n_j) + l_j) and the mean quality, Q is
updated once per non-empty slot (groups whose boundary passed while the GPU was busy are decided at the next decision
point). rho=None: quality term off, every request takes s_min (structure stage of the tuning). fixed_n: LO baseline
(n_j = max(fixed_n, s_min)). Execution: batch 1, non-preemptive, queue order FCFS or EDF (EDF is our addition);
drop "none" (original), "expired" (downlink alone would miss), "alone" (at the start of service, s_min alone would
miss).
"""
import math

from .base import Base, Decision


class Batch1(Base):
    """batch-1 non-preemptive executor with the drop rules of the specification"""

    def _b1(self, st, eligible=None, targets=None, wake=None):
        drops = []
        if self.cur is not None and not st.inq[self.cur]:
            self.cur = None
        if self.drop == "expired":
            drops = [j for j in st.Q if st.now + st.tx[j] > st.d[j]]
            if self.cur in drops:
                self.cur = None
        if self.cur is not None:
            return Decision(batch=[self.cur], drop=drops, targets=targets, k=1)
        ds = set(drops)
        for j in st.Q:
            if j in ds or (eligible is not None and not eligible(j)):
                continue
            if self.drop == "alone" and not st.started[j]:
                need = st.smin[j] - st.done[j]
                if st.now + need * st.T1 + st.dec + st.te1 + st.tx[j] > st.d[j] + 1e-9:
                    drops.append(j)
                    continue
            self.cur = j
            return Decision(batch=[j], drop=drops, targets=targets, k=1)
        return Decision(drop=drops, targets=targets, wake=wake)


class EdgeT2I(Batch1):
    name = "ET"

    def __init__(self, mode="event", order="fcfs", drop="none", V=0.05, rho=None, nmax=50, qmetric="clip",
                 fixed_n=None, tiers=(8, 15, 25), ptiers=(0.3, 0.4, 0.3)):
        self.slot = None if mode == "event" else float(mode)
        self.order = "arrival" if order == "fcfs" else "deadline"
        self.drop, self.V, self.rho, self.nmax, self.qmetric = drop, float(V), rho, int(nmax), qmetric
        self.fixed_n, self.tiers, self.ptiers = fixed_n, tuple(tiers), tuple(ptiers)

    def reset(self, st):
        t = st.qual.tab[self.qmetric]
        self.smax = min(self.nmax, st.qual.smax)
        lo, hi = float(t[8]), float(t[st.qual.smax])
        self.qn = [(float(x) - lo) / max(hi - lo, 1e-12) for x in t]
        qmix = sum(p * self.qn[s] for s, p in zip(self.tiers, self.ptiers))
        self.rho_avg = None if self.rho is None else qmix + float(self.rho) * (1.0 - qmix)
        self.qmix = qmix
        self.Q = 0.0
        self.cur = None
        self.pending = []      # arrivals waiting for their slot boundary
        self.released = set()
        self.n_sum = self.n_cnt = 0
        self.q_sum = 0.0
        self.Q_sum = self.Q_max = 0.0
        self.nupd = 0

    def _W(self, st, skip=()):
        w = 0.0
        for i in st.Q:
            if i in skip or (self.slot is not None and i not in self.released):
                continue
            w += (st.tgt[i] - st.done[i]) * st.T1 + st.dec + (0.0 if st.started[i] else st.te1)
        return w

    def _Y(self, ts, qv):
        return self.V * ts + self.Q * (self.rho_avg - qv) + 0.5 * (self.rho_avg - qv) ** 2

    def _upd(self, qv):
        self.Q = max(self.Q + self.rho_avg - qv, 0.0)
        self.Q_sum += self.Q
        self.Q_max = max(self.Q_max, self.Q)
        self.nupd += 1

    def _assign(self, n_list, qv_list):
        for n, qv in zip(n_list, qv_list):
            self.n_sum += n
            self.n_cnt += 1
            self.q_sum += qv

    def on_arrival(self, st, j):
        if self.slot is not None:
            self.pending.append(j)
            return None
        s0 = st.smin[j]
        if self.fixed_n is not None:
            n = max(int(self.fixed_n), s0)
        elif self.rho_avg is None:
            n = s0
        else:
            W = self._W(st, skip=(j,))
            base = W + st.dec + st.te1 + st.tx[j]
            best = None
            for nn in range(s0, max(s0, self.smax) + 1):
                y = self._Y(base + nn * st.T1, self.qn[nn])
                if best is None or y < best[0] - 1e-15:
                    best = (y, nn)
            n = best[1]
            self._upd(self.qn[n])
        self._assign([n], [self.qn[n]])
        return Decision(targets={j: n})

    def decide(self, st):
        targets = None
        if self.slot is not None and self.pending:
            tau = self.slot
            groups = {}
            for j in self.pending:
                if not st.inq[j]:
                    continue
                b = math.ceil(st.a[j] / tau - 1e-9) * tau
                groups.setdefault(b, []).append(j)
            rest = []
            targets = {}
            for b in sorted(groups):
                U = groups[b]
                if b > st.now + 1e-12:
                    rest += U
                    continue
                sm = [st.smin[j] for j in U]
                if self.fixed_n is not None:
                    nj = [max(int(self.fixed_n), s) for s in sm]
                elif self.rho_avg is None:
                    nj = list(sm)
                else:
                    W = self._W(st)
                    m = len(U)
                    best = None
                    for n in range(min(sm), max(max(sm), self.smax) + 1):
                        nl = [max(n, s) for s in sm]
                        gen = [x * st.T1 + st.dec + st.te1 for x in nl]
                        tcur = (sum(gen) / m) * (m - 1) / 2.0
                        ts = W + tcur + sum(g + st.tx[j] for g, j in zip(gen, U)) / m
                        qb = sum(self.qn[x] for x in nl) / m
                        y = self._Y(ts, qb)
                        if best is None or y < best[0] - 1e-15:
                            best = (y, nl, qb)
                    nj = best[1]
                    self._upd(best[2])
                self._assign(nj, [self.qn[x] for x in nj])
                for j, x in zip(U, nj):
                    targets[j] = x
                    self.released.add(j)
            self.pending = [j for j in self.pending if st.inq[j] and j not in self.released]
        if self.slot is None:
            return self._b1(st, targets=targets)
        nb = None
        if self.pending:
            nb = min(math.ceil(st.a[j] / self.slot - 1e-9) * self.slot for j in self.pending)
        return self._b1(st, eligible=lambda j: j in self.released, targets=targets, wake=nb)

    def stats(self):
        return {"n_mean": self.n_sum / max(self.n_cnt, 1), "q_assigned_mean": self.q_sum / max(self.n_cnt, 1),
                "rho_avg": self.rho_avg, "qmix": self.qmix, "Q_final": self.Q, "Q_mean": self.Q_sum / max(self.nupd, 1),
                "Q_max": self.Q_max, "updates": self.nupd}
