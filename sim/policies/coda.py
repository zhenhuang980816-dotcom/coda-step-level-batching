# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-06
"""CoDA: count-decoupled admission and step-level batching (Section IV of the paper).

Time constants used inside CoDA carry a margin (default 1.02): tau'(k) = margin * T(min(k, n)), delta' = margin * delta,
TE' = margin * TE(1); the same margin for every variant. At each decision (each arrival for admission, each call for the
full plan), for every candidate batch size k (fast grid {1,2,3,4,6,8,12,16,24,32} below n, plus min(n, 32)):
  dh_j = d_j - l_j - now (generation budget), rem_j = remaining steps to the base target (s_min, or done + 1 once s_min
  is passed under M3), slot deadlines by dec_reserve:
  "self": D_j = floor((dh_j - TE'_j - delta') / tau'), TE'_j = TE' if j has not started;
  "cum" : D_j = floor((dh_j - TE'_j - delta' * (position of j in the admitted set, deadline order)) / tau');
  "safe": D0_j = floor(dh_j / tau'); N_j = |{l in A: rem_l <= D0_j}| (j included: every request that may finish before
          j); M = number of unstarted requests in A; D_j = floor((dh_j - delta' N_j - TE' M) / tau'). Our engine charges
          text encoding per call for the requests starting in that call (at least one TE(1) per such call), so the
          worst case is M calls of TE(1), not ceil(M / 16) (following the model's rule);
  "sim" : feasibility = Horn condition with the "self" D as a quick pre-filter, then a forward simulation of the plan
          with the model (measured T(r) x margin, per-image decode with the requests finishing in one call decoded in
          end-to-end deadline order as in the engine (dec_by_d), text encoding per call, batches of min(k, live) by
          the batching rule, no future arrivals) that must finish every admitted request by d_j - l_j.
M1  exact feasibility (horn.horn_ok on the mode's D, plus the simulation for "sim"); without M2: the largest k (or the
    smallest, ktie="small") under which all live requests are feasible; arrivals rejected if no k keeps all feasible.
M2  Horn-aware Moore-Hodgson with backfill under the mode's feasibility test: unstarted requests with rem > D_self are set
    aside; requests are added in deadline order, and whenever the test fails the unstarted member with the largest rem is
    removed (ties to the smaller D, option tie="dlarge"); afterwards the removed requests are re-tried in increasing rem.
    Started requests are never removed. k* maximises admitted - violations, ties to the larger k (ktie="large") or the
    smaller (ktie="small"). For "sim" the violation flag of a k comes from the simulation of the final admitted set
    (reverify): a deadline-order prefix can fail while the whole set passes, because the LLF plan is not
    monotone in the set (a member that finishes early puts its decode in front of a tighter one).
    Certificate = max over k in K (the incumbent candidate excluded) of |MH-Sidney set under the aggregate constraint, scanned in increasing D_self| - admitted at k*.
M3  (off by default and not used in the paper, kept as an option) marginal-gain greedy on the concave quality table, each step accepted if the Horn condition (mode's D, tau' replaced
    by tau' / (1 - rho), rho = min(0.9, lam_hat E[s_min] tau' / k) over the last 30 s) still holds, else the request is
    frozen; for "sim" the final step vector is also simulated with durations / (1 - rho) and the additions are scaled
    back (1/2, 1/4, 0) until the simulation passes.
fix_start (with M3): a request's step count is fixed when it makes its first step. Started requests keep their
    target (rem = tgt - done is a constant in M1, M2 and the simulation), M3 adds steps to unstarted requests only.
incumbent ("sim" and defer only): the last admitted set (finished requests gone, started ones added) at the last
    k is one more candidate when the simulation finds it feasible (listed last, so regular candidates win ties).
tandem ("sim" only): d_j - l_j is replaced by the generation deadline through the shared preemptive-EDF downlink
    (Section IV-C of the paper): CoDA keeps a shadow of the images it has generated (times by the engine's rules), advances it to now,
    and goes backward over (unsent images U live requests) in decreasing d: s = min(d, s_next) - work, d_hat_j = s_j.
Batch: the min(k*, |A|) admitted requests of least laxity D_j - rem_j (LLF; D of the mode, "self" D for "sim");
"edf_lrw" (earliest D, ties most remaining) and "flow" (max-flow slot-1 members, filled by LLF) are alternatives.
treat="drop": unstarted requests outside the admitted set are rejected at once; "defer": they stay queued.
"""
import bisect
import heapq
import math

from .base import Base, Decision, alone_ok_rem
from .horn import flow_assign, horn_excess, horn_ok

KFAST = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def _fl(x):
    return math.floor(x + 1e-9)


class CoDA(Base):
    name = "CoDA"
    order = "deadline"

    def __init__(self, m2=True, m3=False, rule="llf", kgrid="fast", treat="drop", tie="dsmall", dec_reserve="self",
                 rho_win=30.0, rho_max=0.9, qmetric="clip", smax=50, backfill=True, margin=1.02, ktie="large",
                 theta=0.0, simfix=True, commit_first=True, reverify=True, dec_by_d=True, incumbent=True, tandem=True,
                 fix_start=True, m3res="rho"):
        self.m2, self.m3, self.rule, self.kgrid, self.treat = bool(m2), bool(m3), rule, kgrid, treat
        self.tie, self.dec_reserve, self.backfill = tie, dec_reserve, bool(backfill)
        self.rho_win, self.rho_max, self.qmetric, self.smax = float(rho_win), float(rho_max), qmetric, int(smax)
        self.margin, self.ktie = float(margin), ktie
        self.theta = float(theta)  # tier weighting of the M2 removal (CoDA-w variants); 0 keeps the CoDA rule
        self.simfix = bool(simfix)  # for dec_reserve "sim": execute the first batch of the verified plan (False: earlier version)
        self.commit_first = bool(commit_first)  # a k keeping every started request feasible wins (False: earlier version)
        self.reverify = bool(reverify)  # for dec_reserve "sim": violation flag from the simulation of the final set
        self.dec_by_d = bool(dec_by_d)  # simulated same-call decodes in d order like the engine (False: earlier version)
        self.incumbent = bool(incumbent)  # previous admitted set at the previous k as a fallback (False: earlier version)
        self.tandem = bool(tandem)  # generation deadlines through the shared EDF downlink (False: earlier version)
        self.fix_start = bool(fix_start)  # the step count is fixed at the first step, M3 only for unstarted
        if m3res not in ("rho", "ph", "phnw"):
            raise ValueError(m3res)
        self.m3res = m3res  # reserve of M3, "rho" or virtual arrivals "ph" / "phnw"
        self._dk = None

    def reset(self, st):
        self.q = None
        if self.m3:
            if st.qual is None:
                raise ValueError("M3 needs a quality table")
            self.q = st.qual.tab[self.qmetric].tolist()
            self.smax = min(self.smax, st.qual.smax)
        mg = self.margin
        self.dl = st.dec * mg
        self.te = st.te1 * mg
        self.Tm = [t * mg for t in st.T]
        self.TEm = [st.m.TE(x) * mg for x in range(0, st.bmax + 1)]
        self.nd = 0
        self.cert_sum = self.cert_max = self.cert_pos = 0
        self.viol_dec = self.fallback = self.added = 0
        self.rho_sum = 0.0
        self.k_sum = 0
        self.adm_sum = 0
        self.removed_sum = 0
        self.nsim = 0
        self.m3_scaled = 0
        self.plan_batches = 0
        self._inc = None  # incumbent: (request ids of the last admitted set, its k)
        self.inc_cand = self.inc_used = 0
        self._shadow = []  # tandem: [generation time, d, remaining transmission, request] of the downlink
        self.tt_pairs = self.tt_tight = 0
        self.tt_gap = 0.0
        self.ph_calls = self.ph_virt = 0  # m3res: M3 calls with virtual arrivals, virtual requests used

    # ------------------------------------------------------------ tandem: two-stage (GPU, shared downlink) deadlines
    def _tandem_on(self):
        return self.tandem and self.dec_reserve == "sim"

    def _dl_backlog(self, now):
        """advance the shadow downlink (preemptive EDF over the whole band, an image that cannot finish by its deadline is
        not sent, as engine.downlink) to now; returns [(d, remaining work)] of the images still to send. Images generated
        after now (pushed by the decision being executed) are kept untouched."""
        rel = sorted([x for x in self._shadow if x[0] <= now + 1e-12], key=lambda x: (x[0], x[3]))
        fut = [x for x in self._shadow if x[0] > now + 1e-12]
        if not rel:
            return []
        t, idx, hp, rw, dd = rel[0][0], 0, [], {}, {}
        while True:
            if not hp:
                if idx >= len(rel):
                    break
                t = max(t, rel[idx][0])
            while idx < len(rel) and rel[idx][0] <= t + 1e-12:
                g, d, w, j = rel[idx]
                heapq.heappush(hp, (d, j))
                rw[j], dd[j] = w, d
                idx += 1
            if t >= now - 1e-12:
                break
            d, j = hp[0]
            if t + rw[j] > d + 1e-9:  # cannot finish by its deadline: not sent
                heapq.heappop(hp)
                del rw[j]
                continue
            na = rel[idx][0] if idx < len(rel) else math.inf
            stop = min(na, now)
            if t + rw[j] <= stop + 1e-12:
                t += rw[j]
                heapq.heappop(hp)
                del rw[j]
            else:
                rw[j] -= stop - t
                t = stop
        left = [(dd[j], rw[j], j) for _, j in hp if j in rw]
        self._shadow = [[now, d, w, j] for d, w, j in left] + fut
        return [(d, w) for d, w, _ in left]

    def _dhat(self, st, Q):
        """generation deadlines of the live requests Q: backward over (unsent images U Q) in decreasing d,
        s = min(d, s_next) - work; d_hat = s for the live requests (design 3.4)"""
        jobs = [(d, w, -1) for d, w in self._dl_backlog(st.now)]
        jobs += [(st.d[j], st.tx[j], p) for p, j in enumerate(Q)]
        jobs.sort(key=lambda x: -x[0])
        out = [0.0] * len(Q)
        s = math.inf
        for d, w, p in jobs:
            s = min(s, d) - w
            if p >= 0:
                out[p] = s
        return out

    def _shadow_push(self, st, dc):
        """generation times of the requests finishing in the call about to run, by the engine's rules (targets applied
        as engine._apply, duration T(batch) + TE(new starts), decodes one by one in d order)"""
        b = dc.batch
        tg = dc.targets or {}
        newst = sum(1 for j in b if not st.started[j])
        fin = [j for j in b if st.done[j] + 1 >= (max(int(tg[j]), st.done[j] + 1) if j in tg else st.tgt[j])]
        fin.sort(key=lambda j: st.d[j])
        t = st.now
        t += st.T[len(b)] + st.m.TE(newst)
        for j in fin:
            t += st.dec
            self._shadow.append([t, st.d[j], st.tx[j], j])

    # ------------------------------------------------------------ helpers
    def _klist(self, st, n):
        g = KFAST if self.kgrid == "fast" else range(1, st.bmax + 1)
        return sorted(set([x for x in g if x < n] + [min(n, st.bmax)]))

    def _base(self, st, j):
        if self.m3:
            if self.fix_start and st.started[j]:  # fix_start: target fixed when the request made its first step
                return st.tgt[j]
            return st.smin[j] if st.done[j] < st.smin[j] else st.done[j] + 1
        return st.tgt[j]

    def _prep(self, st, Q):
        base, rem, dh, stv = [], [], [], []
        now = st.now
        for j in Q:
            b = self._base(st, j)
            base.append(b)
            rem.append(b - st.done[j])
            stv.append(st.started[j])
            dh.append(st.d[j] - st.tx[j] - now)
        if self._tandem_on():  # tandem: d_hat through the shared EDF downlink replaces d - l
            dhat = self._dhat(st, Q)
            for p, j in enumerate(Q):
                g = st.d[j] - st.tx[j] - dhat[p]
                self.tt_pairs += 1
                if g > 1e-9:
                    self.tt_tight += 1
                    self.tt_gap += g
                dh[p] = dhat[p] - now
        self._dk = [st.d[j] for j in Q]  # dec_by_d: the engine decodes the requests finishing in one call in d order
        return base, rem, dh, stv

    def _Dself(self, dh, stv, tau):
        dl, te = self.dl, self.te
        return [_fl((dh[p] - (0.0 if stv[p] else te) - dl) / tau) for p in range(len(dh))]

    def _Dmode(self, A, rem, dh, stv, tau, Dself):
        """slot deadlines of the members of A (positions into Q, deadline order) under dec_reserve"""
        mode = self.dec_reserve
        if mode in ("self", "sim"):
            return [Dself[p] for p in A]
        if mode == "cum":
            dl, te = self.dl, self.te
            return [_fl((dh[p] - (0.0 if stv[p] else te) - dl * (i + 1)) / tau) for i, p in enumerate(A)]
        # safe
        D0 = [_fl(dh[p] / tau) for p in A]
        ra = [rem[p] for p in A]
        M = sum(1 for p in A if not stv[p])
        sr = sorted(ra)
        out = []
        for i, p in enumerate(A):
            N = bisect.bisect_right(sr, D0[i])
            out.append(_fl((dh[p] - self.dl * N - self.te * M) / tau))
        return out

    def _sim(self, st, A, k, rem, dh, stv, infl=1.0, first=None):
        """forward simulation of the plan for the admitted set A; True if every member finishes by dh (no arrivals);
        first (a list) receives the positions of the plan's first batch"""
        self.nsim += 1
        if not A:
            return True
        Tm, TEm, dl, te = self.Tm, self.TEm, self.dl * infl, self.te
        items = [[dh[p], rem[p], stv[p], p] for p in A]
        t = 0.0
        tr = Tm[min(k, len(items))]
        llf = self.rule != "edf_lrw"
        dk = self._dk if self.dec_by_d else None
        while items:
            if llf:
                items.sort(key=lambda x: (x[0] - t - (0.0 if x[2] else te)) / tr - x[1])
            else:
                items.sort(key=lambda x: (x[0], -x[1]))
            m = k if k < len(items) else len(items)
            if first is not None and not first:
                first.extend(x[3] for x in items[:m])
            newst = 0
            for x in items[:m]:
                if not x[2]:
                    x[2] = True
                    newst += 1
                x[1] -= 1
            t += (Tm[m] + TEm[newst if newst <= len(TEm) - 1 else len(TEm) - 1]) * infl
            fin = [x for x in items[:m] if x[1] <= 0]
            if fin:
                if dk is not None:
                    fin.sort(key=lambda x: dk[x[3]])
                else:
                    fin.sort(key=lambda x: x[0])
                for x in fin:
                    t += dl
                    if t > x[0] + 1e-9:
                        return False
                items = [x for x in items if x[1] > 0]
        return True

    def _Drelax(self, dh, stv):
        """slot deadlines on slots of length T(1) x margin: every simulated call lasts at least that long and a request
        needs its own text encoding and decode, so Horn on these slots is a necessary condition of the simulation"""
        t1, dl, te = self.Tm[1], self.dl, self.te
        return [_fl((dh[p] - (0.0 if stv[p] else te) - dl) / t1) for p in range(len(dh))]

    def _ok(self, A, k, rem, dh, stv, tau, Dself, st, Dpre=None):
        D = self._Dmode(A, rem, dh, stv, tau, Dself)
        if self.dec_reserve == "sim" and Dpre is not None:  # simfix: pre-filter that never rejects a feasible plan
            ok = horn_ok([rem[p] for p in A], [Dpre[p] for p in A], k)
        else:
            ok = horn_ok([rem[p] for p in A], D, k)
        if ok and self.dec_reserve == "sim":
            ok = self._sim(st, A, k, rem, dh, stv)
        return ok, D

    def _mh_agg(self, rem, stv, own, k, Dself):
        """Moore-Hodgson-Sidney under the aggregate constraint sum_{l <= j} rem_l <= k D_self_j, (13) of the paper
        (certificate only): the own requests are scanned in increasing (D_self, queue position); while the cumulative
        remaining steps exceed k D_self of the request just added, the unstarted request with the most remaining steps
        (ties to the later position) is removed; started requests are mandatory"""
        idx = sorted((p for p in range(len(rem)) if own[p]), key=lambda p: (Dself[p], p))
        heap, cum, kept = [], 0, 0
        for p in idx:
            kept += 1
            cum += rem[p]
            if not stv[p]:
                heapq.heappush(heap, (-rem[p], -p))
            while heap and cum > k * Dself[p]:
                nr, _ = heapq.heappop(heap)
                kept -= 1
                cum += nr
        return kept

    def _eval_k(self, st, Q, rem, dh, stv, k, n, Dpre=None):
        tau = self.Tm[min(k, n)]
        Dself = self._Dself(dh, stv, tau)
        Down = Dpre if Dpre is not None else Dself
        own = [stv[p] or rem[p] <= Down[p] for p in range(len(Q))]
        A, removed = [], []
        viol = 0
        for p in range(len(Q)):
            if not own[p]:
                continue
            A.append(p)
            while True:
                if viol and stv[A[-1]] is False and A[-1] == p:
                    ok, D = False, self._Dmode(A, rem, dh, stv, tau, Dself)
                else:
                    ok, D = self._ok(A, k, rem, dh, stv, tau, Dself, st, Dpre)
                if ok:
                    break
                cand = [i for i, x in enumerate(A) if not stv[x]]
                if not cand:
                    viol = 1
                    break
                if self.theta:  # CoDA-w: largest rem / (s_min)^theta, then the CoDA rule (larger rem, smaller D)
                    th = self.theta
                    i = max(cand, key=lambda i: (rem[A[i]] / (st.smin[Q[A[i]]] ** th), rem[A[i]], -D[i], A[i]))
                elif self.tie == "dlarge":
                    i = max(cand, key=lambda i: (rem[A[i]], D[i], A[i]))
                else:
                    i = max(cand, key=lambda i: (rem[A[i]], -D[i], A[i]))
                removed.append(A.pop(i))
        rv = self.reverify and self.dec_reserve == "sim"
        if rv and viol and self._ok(A, k, rem, dh, stv, tau, Dself, st, Dpre)[0]:
            viol = 0  # reverify: a deadline-order prefix of started requests failed, the whole admitted set passes
        if self.backfill and removed and not viol:
            for x in sorted(removed, key=lambda p: (rem[p], Dself[p], p)):
                trial = sorted(A + [x])
                ok, _ = self._ok(trial, k, rem, dh, stv, tau, Dself, st, Dpre)
                if ok:
                    A = trial
            Aset = set(A)
            removed = [x for x in removed if x not in Aset]
        D = self._Dmode(A, rem, dh, stv, tau, Dself)
        if rv:  # reverify: A was verified by the simulation (loop, re-verification or backfill) unless viol is set
            ok = True
        else:
            ok = horn_ok([rem[p] for p in A], D, k)
            if ok and self.dec_reserve == "sim" and viol:
                ok = self._sim(st, A, k, rem, dh, stv)
        if not ok or viol:
            viol = max(1, sum(1 for i, p in enumerate(A) if rem[p] > D[i]))
        removed = sorted(set(removed) | {p for p in range(len(Q)) if not own[p]})
        return {"k": k, "tau": tau, "A": A, "D": D, "Dself": Dself, "removed": removed, "viol": viol,
                "mh": self._mh_agg(rem, stv, own, k, Dself)}

    def _rank(self, A, rem, D, k):
        idx = list(range(len(A)))
        llf = sorted(idx, key=lambda i: (D[i] - rem[i], D[i], -rem[i], A[i]))
        if self.rule == "edf_lrw":
            return [A[i] for i in sorted(idx, key=lambda i: (D[i], -rem[i], A[i]))]
        if self.rule == "flow":
            ok, S = flow_assign([rem[i] for i in idx], D, k)
            if ok:
                llf = [i for i in llf if i in S] + [i for i in llf if i not in S]
        return [A[i] for i in llf]

    def _virtual(self, st, A, dh):
        """m3res: virtual arrivals over the planning horizon H = latest generation deadline in A - now. lam_hat from the
        30 s window, m = floor(lam_hat H), the i-th at now + i / lam_hat copies s_min, relative deadline and downlink time
        of the i-th most recent real arrival (cycling). Returns [(generation deadline - now, s_min, arrival - now, d)]."""
        now = st.now
        lo = bisect.bisect_right(st.arr_t, now - self.rho_win)
        cnt = len(st.arr_t) - lo
        if not cnt or not A:
            return []
        lam = cnt / self.rho_win
        H = max(dh[p] for p in A)
        m = int(math.floor(lam * H + 1e-9)) if H > 0 else 0
        na = len(st.arr_t)  # arrivals are processed in index order: request j arrived as the (j + 1)-th
        out = []
        for i in range(1, m + 1):
            j = na - 1 - ((i - 1) % na)
            ti = i / lam
            drel = st.d[j] - st.a[j]
            out.append((ti + drel - st.tx[j], st.smin[j], ti, now + ti + drel))
        return out

    def _sim_v(self, st, A, k, rem, dh, stv, virt, stop_on_late=True):
        """forward simulation of the plan of A plus the virtual requests (released at their arrival, fixed at s_min, LLF
        among the released ones, no inflation); returns (every request of A on time, number of late virtual requests)"""
        self.nsim += 1
        Tm, TEm, dl, te = self.Tm, self.TEm, self.dl, self.te
        dk = self._dk if self.dec_by_d else None
        items = [[dh[p], rem[p], stv[p], True, 0.0, (dk[p] if dk is not None else dh[p] + st.now)] for p in A]
        items += [[v[0], v[1], False, False, v[2], v[3]] for v in virt]
        if not items:
            return True, 0
        t = 0.0
        tr = Tm[min(k, len(items))]
        llf = self.rule != "edf_lrw"
        ok, late = True, 0
        while items:
            av = [x for x in items if x[4] <= t + 1e-12]
            if not av:
                t = min(x[4] for x in items)
                continue
            if llf:
                av.sort(key=lambda x: (x[0] - t - (0.0 if x[2] else te)) / tr - x[1])
            else:
                av.sort(key=lambda x: (x[0], -x[1]))
            m = k if k < len(av) else len(av)
            newst = 0
            for x in av[:m]:
                if not x[2]:
                    x[2] = True
                    newst += 1
                x[1] -= 1
            t += Tm[m] + TEm[newst if newst <= len(TEm) - 1 else len(TEm) - 1]
            fin = [x for x in av[:m] if x[1] <= 0]
            if fin:
                fin.sort(key=lambda x: x[5])
                for x in fin:
                    t += dl
                    if t > x[0] + 1e-9:
                        if x[3]:
                            ok = False
                            if stop_on_late:
                                return False, late
                        else:
                            late += 1
                            if stop_on_late and self.m3res == "ph":
                                return ok, late
                items = [x for x in items if x[1] > 0]
        return ok, late

    def _m3_ph(self, st, Q, A, k, n, rem, dh, stv):
        """m3res: M3 with virtual arrivals instead of the rho rule ("ph": A and every virtual request must stay
        feasible; "phnw": A must stay feasible and the virtual excess must not grow)"""
        add = [0] * len(A)
        if not A:
            return add
        tau = self.Tm[min(k, n)]
        virt = self._virtual(st, A, dh)
        self.ph_calls += 1
        self.ph_virt += len(virt)
        nw = self.m3res == "phnw"
        Dr = self._Dmode(A, rem, dh, stv, tau, self._Dself(dh, stv, tau))
        Dv = [_fl((v[0] - self.te - self.dl) / tau) for v in virt]
        sv = [v[1] for v in virt]
        r = list(rem)
        if not horn_ok([r[p] for p in A], Dr, k):
            return add
        Dall = Dr + Dv
        if nw:
            ex = max(0, horn_excess([r[p] for p in A] + sv, Dall, k)) if virt else 0
        elif virt and not horn_ok([r[p] for p in A] + sv, Dall, k):
            return add
        q, smax = self.q, self.smax
        tg = [st.done[Q[p]] + rem[p] for p in A]
        heap = []
        for i in range(len(A)):
            if self.fix_start and stv[A[i]]:
                continue
            if tg[i] < smax:
                gn = q[tg[i] + 1] - q[tg[i]]
                if gn > 1e-12:
                    heap.append((-gn, i))
        heapq.heapify(heap)
        while heap:
            _, i = heapq.heappop(heap)
            p = A[i]
            r[p] += 1
            dem = [r[x] for x in A]
            if nw:
                good = horn_ok(dem, Dr, k) and (not virt or max(0, horn_excess(dem + sv, Dall, k)) <= ex)
            else:
                good = horn_ok(dem + sv, Dall, k)
            if good:
                tg[i] += 1
                add[i] += 1
                if tg[i] < smax:
                    gn = q[tg[i] + 1] - q[tg[i]]
                    if gn > 1e-12:
                        heapq.heappush(heap, (-gn, i))
            else:
                r[p] -= 1  # frozen
        if self.dec_reserve == "sim" and any(add):
            late0 = None
            if nw:
                late0 = self._sim_v(st, A, k, list(rem), dh, stv, virt, stop_on_late=False)[1]
            for f in (1.0, 0.5, 0.25, 0.0):
                trial = list(rem)
                cur = [int(a * f) for a in add]
                for i, p in enumerate(A):
                    trial[p] += cur[i]
                if f == 0.0:
                    ok = True
                elif nw:
                    okA, late = self._sim_v(st, A, k, trial, dh, stv, virt, stop_on_late=False)
                    ok = okA and late <= late0
                else:
                    okA, late = self._sim_v(st, A, k, trial, dh, stv, virt)
                    ok = okA and late == 0
                if ok:
                    if f < 1.0:
                        self.m3_scaled += 1
                    add = cur
                    break
        self.added += sum(add)
        return add

    def _m3(self, st, Q, A, k, n, rem, dh, stv):
        if self.m3res != "rho":
            return self._m3_ph(st, Q, A, k, n, rem, dh, stv)
        add = [0] * len(A)
        if not A:
            return add
        tau = self.Tm[min(k, n)]
        now = st.now
        lo = bisect.bisect_right(st.arr_t, now - self.rho_win)
        cnt = len(st.arr_t) - lo
        rho = 0.0
        if cnt:
            lam = cnt / self.rho_win
            es = sum(st.arr_s[lo:]) / cnt
            rho = min(self.rho_max, lam * es * tau / k)
        self.rho_sum += rho
        taup = tau / (1.0 - rho)
        Dsp = self._Dself(dh, stv, taup)
        r = list(rem)  # per Q position, M3 additions applied in place

        def Dvec():
            return self._Dmode(A, r, dh, stv, taup, Dsp)

        if not horn_ok([r[p] for p in A], Dvec(), k):
            return add
        q, smax = self.q, self.smax
        tg = [st.done[Q[p]] + rem[p] for p in A]
        heap = []
        for i in range(len(A)):
            if self.fix_start and stv[A[i]]:  # fix_start: no additions for started requests
                continue
            if tg[i] < smax:
                gn = q[tg[i] + 1] - q[tg[i]]
                if gn > 1e-12:
                    heap.append((-gn, i))
        heapq.heapify(heap)
        safe = self.dec_reserve == "safe"
        Dfix = None if safe else Dvec()
        while heap:
            _, i = heapq.heappop(heap)
            p = A[i]
            r[p] += 1
            D = Dvec() if safe else Dfix
            if horn_ok([r[x] for x in A], D, k):
                tg[i] += 1
                add[i] += 1
                if tg[i] < smax:
                    gn = q[tg[i] + 1] - q[tg[i]]
                    if gn > 1e-12:
                        heapq.heappush(heap, (-gn, i))
            else:
                r[p] -= 1  # frozen
        if self.dec_reserve == "sim" and any(add):
            infl = 1.0 / (1.0 - rho)
            for f in (1.0, 0.5, 0.25, 0.0):
                trial = list(rem)
                cur = [int(a * f) for a in add]
                for i, p in enumerate(A):
                    trial[p] += cur[i]
                if f == 0.0 or self._sim(st, A, k, trial, dh, stv, infl):
                    if f < 1.0:
                        self.m3_scaled += 1
                    add = cur
                    break
        self.added += sum(add)
        return add

    def _live(self, st):
        """live requests (deadline order) that can still reach their base target alone, and the dropped rest"""
        Q, drops = [], []
        for j in st.Q:
            (Q if alone_ok_rem(st, j, self._base(st, j) - st.done[j]) else drops).append(j)
        return Q, drops

    def _pick(self, evs):
        kk = (lambda e: -e["k"]) if self.ktie == "small" else (lambda e: e["k"])
        if self.commit_first:  # commit_first: a k that keeps every started request feasible always wins over one that does not
            return max(evs, key=lambda e: (e["viol"] == 0, len(e["A"]) - e["viol"], kk(e)))
        return max(evs, key=lambda e: (len(e["A"]) - e["viol"], kk(e)))

    # ------------------------------------------------------------ interface
    def on_arrival(self, st, i):
        if self.m2 and self.treat == "defer":
            return None
        Q, _ = self._live(st)
        if i not in Q:
            return Decision(reject=[i])
        n = len(Q)
        base, rem, dh, stv = self._prep(st, Q)
        Dpre = self._Drelax(dh, stv) if (self.dec_reserve == "sim" and self.simfix) else None
        kl = self._klist(st, n)
        if not self.m2:
            for k in kl:
                tau = self.Tm[min(k, n)]
                if self._ok(list(range(n)), k, rem, dh, stv, tau, self._Dself(dh, stv, tau), st, Dpre)[0]:
                    return None
            return Decision(reject=[i])
        best = self._pick([self._eval_k(st, Q, rem, dh, stv, k, n, Dpre) for k in kl])
        rej = [Q[p] for p in best["removed"]]
        return Decision(reject=rej) if rej else None

    def _inc_eval(self, st, Q, rem, dh, stv, n, Dpre):
        """incumbent: the last admitted set (finished requests gone, every started request added) at the last k, as a
        candidate when the forward simulation finds it feasible"""
        if self._inc is None:
            return None
        ids, k = self._inc
        A = [p for p in range(len(Q)) if Q[p] in ids or stv[p]]
        if not A:
            return None
        tau = self.Tm[min(k, n)]
        Dself = self._Dself(dh, stv, tau)
        if not self._ok(A, k, rem, dh, stv, tau, Dself, st, Dpre)[0]:
            return None
        Down = Dpre if Dpre is not None else Dself
        own = [stv[p] or rem[p] <= Down[p] for p in range(len(Q))]
        Aset = set(A)
        return {"k": k, "tau": tau, "A": A, "D": self._Dmode(A, rem, dh, stv, tau, Dself), "Dself": Dself,
                "removed": [p for p in range(len(Q)) if p not in Aset], "viol": 0,
                "mh": self._mh_agg(rem, stv, own, k, Dself), "inc": True}

    def decide(self, st):
        dc = self._decide(st)
        if self._tandem_on() and dc.batch:  # tandem: record the generation times of this call in the shadow downlink
            self._shadow_push(st, dc)
        return dc

    def _decide(self, st):
        Q, drops = self._live(st)
        if not Q:
            return Decision(drop=drops)
        n = len(Q)
        base, rem, dh, stv = self._prep(st, Q)
        Dpre = self._Drelax(dh, stv) if (self.dec_reserve == "sim" and self.simfix) else None
        kl = self._klist(st, n)
        reject = []
        if not self.m2:
            A = list(range(n))
            k, D = None, None
            for kk in (kl if self.ktie == "large" else list(reversed(kl))):
                tau = self.Tm[min(kk, n)]
                ok, DD = self._ok(A, kk, rem, dh, stv, tau, self._Dself(dh, stv, tau), st, Dpre)
                if ok:
                    k, D = kk, DD
                    if self.ktie == "small":
                        break
            if k is None:  # nobody can be made fully feasible: the k with the longest feasible deadline-order prefix
                best = None
                for kk in kl:
                    tau = self.Tm[min(kk, n)]
                    Ds = self._Dself(dh, stv, tau)
                    m = 0
                    for p in range(1, n + 1):
                        if self._ok(A[:p], kk, rem, dh, stv, tau, Ds, st, Dpre)[0]:
                            m = p
                        else:
                            break
                    key = (m, kk) if self.ktie == "large" else (m, -kk)
                    if best is None or key > best[0]:
                        best = (key, kk)
                k = best[1]
                tau = self.Tm[min(k, n)]
                D = self._Dmode(A, rem, dh, stv, tau, self._Dself(dh, stv, tau))
                self.viol_dec += 1
        else:
            evs = [self._eval_k(st, Q, rem, dh, stv, kk, n, Dpre) for kk in kl]
            inc = None
            if self.incumbent and self.dec_reserve == "sim" and self.treat == "defer":  # incumbent
                inc = self._inc_eval(st, Q, rem, dh, stv, n, Dpre)
                if inc is not None:
                    evs.append(inc)  # last: ties go to the regular candidates
                    self.inc_cand += 1
            best = self._pick(evs)
            if inc is not None and best is inc:
                self.inc_used += 1
            if self.incumbent:
                self._inc = ({Q[p] for p in best["A"]}, best["k"])
            cert = max(e["mh"] for e in evs if not e.get("inc")) - len(best["A"])  # k in K only, as in Proposition 1(c)
            self.cert_sum += cert
            self.cert_max = max(self.cert_max, cert)
            self.cert_pos += int(cert > 0)
            self.viol_dec += int(best["viol"] > 0)
            k, A, D = best["k"], best["A"], best["D"]
            self.removed_sum += len(best["removed"])
            if self.treat == "drop":
                reject = [Q[p] for p in best["removed"]]
        self.nd += 1
        self.k_sum += k
        self.adm_sum += len(A)
        targets = None
        remq = list(rem)
        if self.m3:
            add = self._m3(st, Q, A, k, n, rem, dh, stv)
            targets = {Q[p]: base[p] for p in range(n)}
            for i, p in enumerate(A):
                targets[Q[p]] = base[p] + add[i]
                remq[p] += add[i]
        if not A:
            rs = set(reject)
            rest = [j for j in Q if j not in rs]
            if not rest:
                return Decision(drop=drops, reject=reject, targets=targets)
            self.fallback += 1  # defer mode with nothing admissible: stay work-conserving
            return Decision(batch=rest[:1], drop=drops, reject=reject, targets=targets, k=1)
        if self.dec_reserve == "sim" and self.simfix:  # simfix: execute the first batch of the verified plan
            fb = []
            self._sim(st, A, k, remq, dh, stv, first=fb)
            if fb:
                self.plan_batches += 1
                return Decision(batch=[Q[p] for p in fb], drop=drops, reject=reject, targets=targets, k=k)
        tau = self.Tm[min(k, n)]
        Drank = self._Dmode(A, remq, dh, stv, tau, self._Dself(dh, stv, tau))
        order = self._rank(A, [remq[p] for p in A], Drank, k)
        return Decision(batch=[Q[p] for p in order[:min(k, len(A))]], drop=drops, reject=reject, targets=targets, k=k)

    def stats(self):
        nd = max(self.nd, 1)
        return {"decisions": self.nd, "cert_mean": self.cert_sum / nd, "cert_max": self.cert_max,
                "cert_pos_frac": self.cert_pos / nd, "viol_dec_frac": self.viol_dec / nd, "fallback": self.fallback,
                "steps_added": self.added, "rho_mean": self.rho_sum / nd, "k_mean": self.k_sum / nd,
                "admitted_mean": self.adm_sum / nd, "removed_per_decision": self.removed_sum / nd,
                "sims": self.nsim, "m3_scaled": self.m3_scaled, "plan_batches": self.plan_batches,
                "inc_cand": self.inc_cand, "inc_used": self.inc_used, "tandem_pairs": self.tt_pairs,
                "tandem_tight_frac": self.tt_tight / max(self.tt_pairs, 1),
                "tandem_gap_mean": self.tt_gap / max(self.tt_tight, 1), "m3res": self.m3res,
                "ph_virtual_mean": self.ph_virt / max(self.ph_calls, 1)}
