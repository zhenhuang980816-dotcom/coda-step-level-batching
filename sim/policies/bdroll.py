# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""BD-roll: Batch Denoising (Xu J., Guo K., Teng W., Liu C., Feng W., IEEE TVT 75(8):18793-18798, 2026, published
version) with rolling execution, implemented from the description in the paper (STACKING algorithm, mapping to the
step-level setting, parameter grid).

STACKING for one auxiliary target T* (planning time now, live requests only):
  tau_k = d_k - now - l_k - delta - TE_k, T_k = steps done, cap_k by the cap rule;
  per batch n: (15) tau_k -= g(X_{n-1}) for n > 1; (16) T^e_k = floor(tau_k / (a + b)); (17) T'_k = T_k + T^e_k;
  (18) F = {T'_k <= T*}; sort by T'_k (or T'_k - s_min); (19) X = max(|F|, min(|K|, floor((tau_min - b Te_max) /
  (a Te_max)))) if F is non-empty, (20) X = min(|K|, floor(((a + b) T'_min - b T*) / (a T*))) otherwise;
  X clipped to [1, min(|K|, 32)]; batch = first X; packed members with tau_k < g(|batch|) end and leave (repeat);
  an empty batch ends the plan; members gain a step (leave at cap); non-members with tau_k - g(|batch|) < 0 end.
  bmode "affine": g(X) = a X + b with a = least-squares slope of the measured T(r), b = T(1) - a (V100: 32.7 and
  18.0 ms; synthetic curves: a = beta, b = alpha); bmode "inverse": g = measured T, (16) uses T(1), (19) max{X:
  T(X) Te_max <= tau_min}, (20) max{X: T(X) T* <= T(1) T'_min}.
Outer loop: T* = 1..T*max, T*max = min(50, floor(max tau / T(1))); tsel "OT" keeps the plan with the most requests
reaching s_min, then the largest sum of q; "orig" the lowest mean loss 1 - q~(T_k) (loss 1 below s_min).
Rolling execution: the first batch of the best plan is executed; replan="event" (default) replans after an arrival,
a completion or a removal, otherwise the next batch of the stored plan is executed (allowed by 3.7; "call" replans
before every call). At each decision a request with remaining budget < T(1) is decoded if it has s_min steps and
dropped otherwise; drop "alone" also drops requests that cannot reach s_min even alone. cap "deadline": target 50,
"tstar": max(T*, s_min) of the latest plan, "tier": s_min. Bandwidth PSO is off (shared EDF downlink, 3.7).
"""
import math

import numpy as np

from .base import Base, Decision


class BDRoll(Base):
    name = "BD-roll"
    order = "arrival"

    def __init__(self, bmode="inverse", cap="deadline", sort="tp", drop="orig", tsel="OT", replan="event",
                 tgrid="full", qmetric="clip", smax=50, ab=None, impl="scalar"):
        self.bmode, self.cap, self.sort, self.drop, self.tsel = bmode, cap, sort, drop, tsel
        self.replan, self.tgrid, self.qmetric, self.smax, self.ab = replan, tgrid, qmetric, int(smax), ab
        self.impl = impl  # "vec": score all T* at once, decisions identical to "scalar"

    def reset(self, st):
        self.q = st.qual.tab[self.qmetric].tolist()
        self.qn = st.qual.norm(self.qmetric).tolist()
        self.smax = min(self.smax, st.qual.smax)
        m = st.m
        if self.ab is not None:
            self.a, self.b = float(self.ab[0]), float(self.ab[1])
        elif m.source.get("synth"):
            self.a, self.b = float(m.source["synth"]["beta"]), float(m.source["synth"]["alpha"])
        else:
            r = [x / 2.0 for x in m.nl if x >= 2]
            t = [y for x, y in zip(m.nl, m.tl) if x >= 2]
            rb, tb = sum(r) / len(r), sum(t) / len(t)
            self.a = sum((x - rb) * (y - tb) for x, y in zip(r, t)) / sum((x - rb) ** 2 for x in r)
            self.b = st.T1 - self.a
        self.plan, self.ptgt, self.last = [], {}, []
        self.dirty = True
        self.nplan = self.nreplan = self.nfollow = 0
        self.ts_sum = 0
        self.x_sum, self.x_n = 0, 0

    # ------------------------------------------------------------ batch-time model inside STACKING
    def _g(self, st, X):
        return self.a * X + self.b if self.bmode == "affine" else st.T[X]

    def _e1(self, st):
        return self.a + self.b if self.bmode == "affine" else st.T1

    def _x19(self, st, tmin, emax):
        if emax <= 0:
            return st.bmax
        if self.bmode == "affine":
            return math.floor((tmin - self.b * emax) / (self.a * emax) + 1e-9)
        xb = 0
        for X in range(1, st.bmax + 1):
            if st.T[X] * emax <= tmin + 1e-12:
                xb = X
            else:
                break
        return xb

    def _x20(self, st, tpmin, ts):
        if self.bmode == "affine":
            return math.floor(((self.a + self.b) * tpmin - self.b * ts) / (self.a * ts) + 1e-9)
        xb = 0
        for X in range(1, st.bmax + 1):
            if st.T[X] * ts <= st.T1 * tpmin + 1e-12:
                xb = X
            else:
                break
        return xb

    def _plan(self, st, tau, Tc, sm, ts):
        n = len(tau)
        tau = list(tau)
        T = list(Tc)
        if self.cap == "deadline":
            cap = [self.smax] * n
        elif self.cap == "tstar":
            cap = [max(ts, s) for s in sm]
        else:
            cap = list(sm)
        K = [i for i in range(n) if T[i] < cap[i]]
        e1 = self._e1(st)
        bmax = st.bmax
        G = [self._g(st, x) for x in range(bmax + 1)]  # batch-time table of the planning model
        smin_sort = self.sort == "tp_smin"
        Te = [0] * n
        Tp = [0] * n
        batches = []
        xprev = 0
        fl = math.floor
        while K:
            if xprev:
                gp = G[xprev]
                for i in K:
                    tau[i] -= gp
            for i in K:
                e = fl(tau[i] / e1 + 1e-9)
                Te[i] = e if e > 0 else 0
                Tp[i] = T[i] + Te[i]
            if smin_sort:
                order = sorted(K, key=lambda i: (Tp[i] - sm[i], i))
            else:
                order = sorted(K, key=lambda i: (Tp[i], i))
            F = [i for i in K if Tp[i] <= ts]
            nk = len(K)
            if F:
                X = max(len(F), min(nk, self._x19(st, min(tau[i] for i in F), max(Te[i] for i in F))))
            else:
                X = min(nk, self._x20(st, min(Tp[i] for i in K), ts))
            if X < 1:
                X = 1
            if X > nk:
                X = nk
            if X > bmax:
                X = bmax
            batch = order[:X]
            while batch:
                gb = G[len(batch)]
                bad = [i for i in batch if tau[i] < gb - 1e-12]
                if not bad:
                    break
                bs = set(bad)
                batch = [i for i in batch if i not in bs]
                K = [i for i in K if i not in bs]
            if not batch:
                break
            batches.append(batch)
            gb = G[len(batch)]
            bset = set(batch)
            out = set()
            for i in batch:
                T[i] += 1
                if T[i] >= cap[i]:
                    out.add(i)
            for i in K:
                if tau[i] - gb < 0 and i not in bset:
                    out.add(i)
            if out:
                K = [i for i in K if i not in out]
            xprev = len(batch)
        if self.tsel == "OT":
            score = (sum(1 for i in range(n) if T[i] >= sm[i]), sum(self.q[min(T[i], self.smax)] for i in range(n)))
        else:
            loss = sum((1.0 - self.qn[min(T[i], self.smax)]) if T[i] >= sm[i] else 1.0 for i in range(n)) / max(n, 1)
            score = (-loss,)
        return score, batches

    def _scores_vec(self, st, tau0, Tc0, sm, tsl):
        """plan scores for every T* in tsl at once (numpy over T*), same arithmetic and order as _plan; only the scores
        are returned, the chosen T*'s batches come from _plan (checked by replaying stored scalar runs)"""
        R, n = len(tsl), len(tau0)
        bmax = st.bmax
        G = np.array([self._g(st, x) for x in range(bmax + 1)], dtype=float)
        e1 = self._e1(st)
        ts = np.array(tsl, dtype=np.int64)
        smv = np.array(sm, dtype=np.int64)
        tau = np.tile(np.array(tau0, dtype=float), (R, 1))
        T = np.tile(np.array(Tc0, dtype=np.int64), (R, 1))
        if self.cap == "deadline":
            cap = np.full((R, n), self.smax, dtype=np.int64)
        elif self.cap == "tstar":
            cap = np.maximum(ts[:, None], smv[None, :])
        else:
            cap = np.tile(smv, (R, 1))
        alive = T < cap
        active = alive.any(1)
        xprev = np.zeros(R, dtype=np.int64)
        idx = np.arange(n)
        BIG = np.int64(1) << 40
        affine = self.bmode == "affine"
        smin_sort = self.sort == "tp_smin"
        G1 = G[1:]
        while active.any():
            ar = np.nonzero(active)[0]
            m = len(ar)
            xp = xprev[ar]
            gp = np.where(xp > 0, G[xp], 0.0)
            tau[ar] -= gp[:, None]  # x - 0.0 == x for the first batch
            ta = tau[ar]
            Ta = T[ar]
            al = alive[ar].copy()
            tsa = ts[ar]
            Te = np.floor(ta / e1 + 1e-9)
            Te = np.where(Te > 0, Te, 0.0).astype(np.int64)
            Tp = Ta + Te
            key = Tp - smv[None, :] if smin_sort else Tp
            keym = np.where(al, key, BIG)
            order = np.lexsort((np.broadcast_to(idx, keym.shape), keym), axis=-1)
            Fm = al & (Tp <= tsa[:, None])
            nk = al.sum(1)
            nF = Fm.sum(1)
            hasF = nF > 0
            X = np.zeros(m, dtype=np.int64)
            if hasF.any():
                tminF = np.where(Fm, ta, np.inf).min(1)
                emaxF = np.where(Fm, Te, -1).max(1)
                if affine:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        xb = np.floor((tminF - self.b * emaxF) / (self.a * emaxF) + 1e-9)
                    xb = np.where(emaxF <= 0, bmax, np.where(np.isfinite(xb), xb, bmax)).astype(np.int64)
                else:
                    cond = (G1[None, :] * emaxF[:, None]) <= (tminF[:, None] + 1e-12)
                    xb = np.where(cond.all(1), bmax, np.argmin(cond, axis=1)).astype(np.int64)
                    xb = np.where(emaxF <= 0, bmax, xb)
                X = np.where(hasF, np.maximum(nF, np.minimum(nk, xb)), X)
            if (~hasF).any():
                tpmin = np.where(al, Tp, BIG).min(1)
                if affine:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        x2 = np.floor(((self.a + self.b) * tpmin - self.b * tsa) / (self.a * tsa) + 1e-9)
                    x2 = np.where(np.isfinite(x2), x2, 0).astype(np.int64)
                else:
                    cond = (G1[None, :] * tsa[:, None]) <= ((st.T1 * tpmin)[:, None] + 1e-12)
                    x2 = np.where(cond.all(1), bmax, np.argmin(cond, axis=1)).astype(np.int64)
                X = np.where(hasF, X, np.minimum(nk, x2))
            X = np.maximum(X, 1)
            X = np.minimum(X, nk)
            X = np.minimum(X, bmax)
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.broadcast_to(idx, order.shape), axis=1)
            bm = al & (rank < X[:, None])
            while True:
                gb = G[bm.sum(1)]
                bad = bm & (ta < (gb[:, None] - 1e-12))
                if not bad.any():
                    break
                bm &= ~bad
                al &= ~bad
            bs = bm.sum(1)
            nonempty = bs > 0
            gb = G[bs]
            Tn = Ta + bm.astype(np.int64)
            out = (bm & (Tn >= cap[ar])) | (al & ~bm & ((ta - gb[:, None]) < 0))
            aln = al & ~out
            T[ar] = Tn
            alive[ar] = np.where(nonempty[:, None], aln, al)
            xprev[ar] = bs
            active[ar] = nonempty & aln.any(1)
        res = []
        qv, qn, smax = self.q, self.qn, self.smax
        for r in range(R):
            Tr = T[r].tolist()
            if self.tsel == "OT":
                res.append((sum(1 for i in range(n) if Tr[i] >= sm[i]), sum(qv[min(Tr[i], smax)] for i in range(n))))
            else:
                loss = sum((1.0 - qn[min(Tr[i], smax)]) if Tr[i] >= sm[i] else 1.0 for i in range(n)) / max(n, 1)
                res.append((-loss,))
        return res

    def on_arrival(self, st, i):
        self.dirty = True
        return None

    def decide(self, st):
        now, T1 = st.now, st.T1
        drops, fin, live = [], [], []
        for j in st.Q:
            te = 0.0 if st.started[j] else st.te1
            bud = st.d[j] - now - st.tx[j] - st.dec - te
            if bud < T1 - 1e-12:
                (fin if st.done[j] >= st.smin[j] else drops).append(j)
                continue
            need = st.smin[j] - st.done[j]
            if self.drop == "alone" and need > 0 and now + need * T1 + st.dec + te + st.tx[j] > st.d[j] + 1e-9:
                drops.append(j)
                continue
            live.append(j)
        if drops or fin:
            self.dirty = True
        if any(not st.inq[j] for j in self.last):
            self.dirty = True
        if not live:
            self.last = []
            return Decision(drop=drops, finish=fin)
        batch = None
        if self.replan == "event" and not self.dirty and self.plan:
            lv = set(live)
            nb = [j for j in self.plan[0] if j in lv]
            if nb:
                batch = nb
                self.plan = self.plan[1:]
                self.nfollow += 1
        if batch is None:
            tau = [st.d[j] - now - st.tx[j] - st.dec - (0.0 if st.started[j] else st.te1) for j in live]
            Tc = [st.done[j] for j in live]
            sm = [st.smin[j] for j in live]
            tmax = max(1, min(self.smax, int(max(tau) / T1 + 1e-9)))
            tsl = range(1, tmax + 1) if self.tgrid == "full" else [x for x in (4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50) if x <= tmax] or [1]
            best = None
            if self.impl == "vec" and len(tsl) > 1:
                scores = self._scores_vec(st, tau, Tc, sm, list(tsl))
                for ts, sc in zip(tsl, scores):
                    if best is None or sc > best[0]:
                        best = (sc, ts, None)
                sc, bs = self._plan(st, tau, Tc, sm, best[1])  # batches of the chosen T* from the reference planner
                if sc != best[0]:
                    raise RuntimeError(f"vectorised score {best[0]} differs from the planner's {sc}")
                best = (sc, best[1], bs)
            else:
                for ts in tsl:
                    sc, bs = self._plan(st, tau, Tc, sm, ts)
                    if best is None or sc > best[0]:
                        best = (sc, ts, bs)
            self.nplan += len(tsl)
            self.nreplan += 1
            self.ts_sum += best[1]
            plan = [[live[i] for i in b] for b in best[2]]
            if not plan:
                plan = [[live[0]]]
            batch, self.plan = plan[0], plan[1:]
            if self.cap == "deadline":
                self.ptgt = {j: self.smax for j in live}
            elif self.cap == "tstar":
                self.ptgt = {j: max(best[1], st.smin[j]) for j in live}
            else:
                self.ptgt = {j: st.smin[j] for j in live}
            self.dirty = False
        targets = {j: self.ptgt.get(j, self.smax if self.cap == "deadline" else st.smin[j]) for j in live}
        self.last = list(batch)
        self.x_sum += len(batch)
        self.x_n += 1
        return Decision(batch=batch, drop=drops, finish=fin, targets=targets, k=len(batch))

    def stats(self):
        return {"a": self.a, "b": self.b, "replans": self.nreplan, "followed": self.nfollow, "plans": self.nplan,
                "tstar_mean": self.ts_sum / max(self.nreplan, 1), "mean_batch_planned": self.x_sum / max(self.x_n, 1)}
