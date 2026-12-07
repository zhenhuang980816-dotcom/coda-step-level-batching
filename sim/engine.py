# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Discrete-event engine of the step-level batching simulator.

GPU model. The GPU runs UNet calls one after another; a call is not interruptible. A call with members M advances
every member by one step and lasts T(|M|) + TE(number of members starting in this call). A request whose step count
reaches its target is decoded right after the call (delta per image, GPU busy, in deadline order). Arrivals are
processed when the GPU is free (at call ends, or at once when the GPU is idle). Loop order per iteration (same as
the first rough-estimate script so the ported schemes A to F reproduce it exactly):
  sched.on_tick -> admit arrivals with a <= now (sched.on_arrival after each insertion) -> jump to the next arrival
  if the queue is empty -> sched.decide -> apply removals, targets, early finishes -> run the call.
Downlink (computed after the GPU run, it does not feed back): "edf" preemptive EDF, one image at a time over the whole
band, an image that cannot finish by its deadline is not sent; "np_edf" non-preemptive EDF (rough estimate); "ps" equal
sharing of the band; "fdma" fixed share per request given by the scheduler (Batch Denoising).
A request is on time iff it was generated with at least s_min steps and its downlink ended by its deadline.
The scheduler interface: reset(st), on_tick(st), on_arrival(st, i), decide(st) -> Decision.
"""
import bisect
import heapq
import time

import numpy as np

INF = float("inf")


class Decision:
    __slots__ = ("batch", "reject", "drop", "finish", "targets", "share", "k", "info", "wake")

    def __init__(self, batch=None, reject=None, drop=None, finish=None, targets=None, share=None, k=None, info=None,
                 wake=None):
        self.wake = wake            # with an empty batch: idle until min(next arrival, wake) (slot-based policies)
        self.batch = batch or []    # members of this call (decide only)
        self.reject = reject or []  # not-started requests removed by admission control
        self.drop = drop or []      # requests removed because they cannot finish
        self.finish = finish or []  # requests decoded now with the steps done so far (Batch Denoising)
        self.targets = targets      # {request: total step target}
        self.share = share          # {request: downlink bandwidth share} (fdma)
        self.k = k                  # chosen batch-size level (logged)
        self.info = info


class State:
    def __init__(self, m, tr, qual=None, seed_key=(0,)):
        self.m = m
        self.qual = qual
        self.seed_key = tuple(int(x) for x in seed_key)
        self.a = np.asarray(tr["a"], float).tolist()
        self.d = np.asarray(tr["d"], float).tolist()
        self.smin = np.asarray(tr["s"]).astype(int).tolist()
        self.tx = np.asarray(tr["tx"], float).tolist()
        self.inter = np.asarray(tr["inter"], bool).tolist()
        self.n = len(self.a)
        self.done = [0] * self.n
        self.tgt = list(self.smin)
        self.started = [False] * self.n
        self.inq = [False] * self.n
        self.share = [1.0] * self.n
        self.Q = []
        self.now = 0.0
        self.arr_t, self.arr_s = [], []
        self.T = m.Tl
        self.T1 = float(m.Tl[1])
        self.dec = m.t_dec1
        self.te1 = m.TE(1)
        self.bmax = m.bmax


class Log:
    def __init__(self, n):
        self.status = [None] * n
        self.gen = [None] * n
        self.start = [None] * n
        self.c_t, self.c_nb, self.c_dur, self.c_k, self.c_mem = [], [], [], [], []
        self.rt, self.rt_arr = [], []
        self.busy = 0.0
        self.calls = 0
        self.bsum = 0
        self.idle_jumps = 0


def _remove(st, j, status, log):
    st.inq[j] = False
    st.Q.remove(j)
    log.status[j] = status


def _decode(st, fin, log):
    fin.sort(key=lambda j: st.d[j])
    for j in fin:
        st.now += st.dec
        log.busy += st.dec
        log.gen[j] = st.now
        log.status[j] = "gen"
        st.inq[j] = False
        st.Q.remove(j)


def _apply(st, dc, arrival, log):
    if dc is None:
        return
    for j in dc.reject:
        if st.inq[j]:
            _remove(st, j, "rejected" if j == arrival else "removed", log)
    for j in dc.drop:
        if st.inq[j]:
            _remove(st, j, "dropped", log)
    if dc.targets:
        for j, s in dc.targets.items():
            if st.inq[j]:
                st.tgt[j] = max(int(s), st.done[j] + 1)
    if dc.share:
        for j, v in dc.share.items():
            st.share[j] = float(v)
    if dc.finish:
        fin = [j for j in dc.finish if st.inq[j]]
        if fin:
            _decode(st, fin, log)


def _call(st, batch, k, log):
    nb = len(batch)
    if nb > st.bmax or len(set(batch)) != nb:
        raise RuntimeError(f"bad batch {batch}")
    newst = 0
    for j in batch:
        if not st.inq[j]:
            raise RuntimeError(f"member {j} not in queue")
        if not st.started[j]:
            st.started[j] = True
            log.start[j] = st.now
            newst += 1
    dur = st.T[nb] + st.m.TE(newst)
    log.c_t.append(st.now)
    log.c_nb.append(nb)
    log.c_dur.append(dur)
    log.c_k.append(int(k) if k is not None else nb)
    log.c_mem.extend(batch)
    st.now += dur
    log.busy += dur
    log.calls += 1
    log.bsum += nb
    fin = []
    for j in batch:
        st.done[j] += 1
        if st.done[j] >= st.tgt[j]:
            fin.append(j)
    if fin:
        _decode(st, fin, log)


def loop(st, sched, log):
    """generator; yields ("arrival", i) / ("call", None) only for an external scheduler (RL interface)"""
    Q, n, a = st.Q, st.n, st.a
    key = (lambda j: st.a[j]) if sched.order == "arrival" else (lambda j: st.d[j])
    external = getattr(sched, "external", False)
    pc = time.perf_counter
    nxt = 0
    st.now = 0.0
    while True:
        _apply(st, sched.on_tick(st), None, log)
        while nxt < n and a[nxt] <= st.now:
            i = nxt
            nxt += 1
            st.arr_t.append(a[i])
            st.arr_s.append(st.smin[i])
            bisect.insort(Q, i, key=key)
            st.inq[i] = True
            if external:
                dc = yield ("arrival", i)
            else:
                t0 = pc()
                dc = sched.on_arrival(st, i)
                log.rt_arr.append(pc() - t0)
            _apply(st, dc, i, log)
        if not Q:
            if nxt >= n:
                break
            st.now = max(st.now, a[nxt])
            continue
        if external:
            dc = yield ("call", None)
        else:
            t0 = pc()
            dc = sched.decide(st)
            log.rt.append(pc() - t0)
        _apply(st, dc, None, log)
        if not Q:
            continue
        if not dc.batch:
            tn = a[nxt] if nxt < n else INF
            if dc.wake is not None and dc.wake > st.now:
                tn = min(tn, dc.wake)
            if tn < INF:
                st.now = max(st.now, tn)
                log.idle_jumps += 1
                continue
            for j in list(Q):
                _remove(st, j, "stuck", log)
            break
        _call(st, dc.batch, dc.k, log)


# ---------------------------------------------------------------- downlink
def downlink(gen, d, tx, mode, share=None):
    n = len(gen)
    ontime = np.zeros(n, bool)
    dl_end = [None] * n
    items = sorted((gen[j], j) for j in range(n) if gen[j] is not None)
    if mode == "np_edf":  # rough estimate: non-preemptive EDF, whole band, late images are not sent
        t, idx, hp = 0.0, 0, []
        while idx < len(items) or hp:
            if not hp:
                t = max(t, items[idx][0])
            while idx < len(items) and items[idx][0] <= t + 1e-12:
                heapq.heappush(hp, (d[items[idx][1]], items[idx][1]))
                idx += 1
            _, j = heapq.heappop(hp)
            if t + tx[j] > d[j] + 1e-9:
                continue
            t += tx[j]
            ontime[j] = True
            dl_end[j] = t
    elif mode == "edf":  # preemptive EDF, whole band to the earliest deadline
        t, idx, hp, rw = 0.0, 0, [], {}
        while idx < len(items) or hp:
            if not hp:
                t = max(t, items[idx][0])
            while idx < len(items) and items[idx][0] <= t + 1e-12:
                j = items[idx][1]
                heapq.heappush(hp, (d[j], j))
                rw[j] = tx[j]
                idx += 1
            _, j = hp[0]
            if t + rw[j] > d[j] + 1e-9:
                heapq.heappop(hp)
                continue
            na = items[idx][0] if idx < len(items) else INF
            if t + rw[j] <= na + 1e-12:
                t += rw[j]
                heapq.heappop(hp)
                ontime[j] = True
                dl_end[j] = t
            else:
                rw[j] -= na - t
                t = na
    elif mode == "ps":  # equal sharing among the images in transmission; an image is dropped at its deadline
        t, idx, act = 0.0, 0, {}
        while idx < len(items) or act:
            if not act:
                t = max(t, items[idx][0])
            while idx < len(items) and items[idx][0] <= t + 1e-12:
                act[items[idx][1]] = tx[items[idx][1]]
                idx += 1
            for j in [j for j in act if t >= d[j] - 1e-12]:
                del act[j]
            if not act:
                continue
            mm = len(act)
            na = items[idx][0] if idx < len(items) else INF
            tc = t + min(act.values()) * mm
            te = min(d[j] for j in act)
            t1 = min(na, tc, te)
            prog = (t1 - t) / mm
            t = t1
            for j in list(act):
                act[j] -= prog
                if act[j] <= 1e-12:
                    del act[j]
                    dl_end[j] = t
                    ontime[j] = t <= d[j] + 1e-9
                elif t >= d[j] - 1e-12:
                    del act[j]
    elif mode == "fdma":  # fixed bandwidth share per request, transmissions do not interact
        for g, j in items:
            sh = share[j] if share is not None else 1.0
            dl_end[j] = g + tx[j] / sh
            ontime[j] = dl_end[j] <= d[j] + 1e-9
    else:
        raise ValueError(mode)
    return dl_end, ontime


# ---------------------------------------------------------------- run
def finalize(st, log, sched, mode, qual, keep_log):
    n = st.n
    dl_end, ontime = downlink(log.gen, st.d, st.tx, mode, st.share)
    for j in range(n):
        if log.status[j] == "gen":
            ok = bool(ontime[j]) and st.done[j] >= st.smin[j]
            ontime[j] = ok
            log.status[j] = "ontime" if ok else "late"
    e2e = np.full(n, np.nan)
    for j in range(n):
        if ontime[j]:
            e2e[j] = dl_end[j] - st.a[j]
    cnt = {s: 0 for s in ("ontime", "late", "rejected", "removed", "dropped", "stuck")}
    for s in log.status:
        cnt[s] = cnt.get(s, 0) + 1
    steps = np.array(st.done)
    sm = np.array(st.smin)
    out = {"n": n, "goodput": float(ontime.mean()) if n else 1.0,
           "mean_e2e": float(np.nanmean(e2e)) if ontime.any() else None,
           "mean_batch": log.bsum / log.calls if log.calls else 0.0,
           "gpu_util": log.busy / max(st.now, 1e-9), "calls": log.calls, "horizon_s": st.now,
           "idle_jumps": log.idle_jumps, "dl_mode": mode}
    for s, c in cnt.items():
        out["frac_" + s] = c / max(n, 1)
    nst = sum(1 for j in range(n) if log.start[j] is not None)
    ncv = sum(1 for j in range(n) if log.start[j] is not None and not ontime[j])
    out["n_started"] = nst
    out["commit_viol"] = ncv  # started (admitted and committed) but not on time: late, or dropped after starting
    out["commit_viol_rate"] = ncv / max(nst, 1)
    out["rejected"] = out["frac_rejected"]
    out["dropped"] = out["frac_dropped"]
    out["generated"] = (cnt["ontime"] + cnt["late"]) / max(n, 1)
    inter = np.array(st.inter, bool)
    if inter.any():
        out["goodput_inter"] = float(ontime[inter].mean())
        out["goodput_normal"] = float(ontime[~inter].mean()) if (~inter).any() else None
    for sv in sorted(set(st.smin)):
        msk = sm == sv
        out[f"goodput_s{sv}"] = float(ontime[msk].mean())
    if ontime.any():
        out["mean_steps_ontime"] = float(steps[ontime].mean())
        if qual is not None:
            for mt, tab in qual.tab.items():
                out[f"q_{mt}_ontime"] = float(tab[np.minimum(steps[ontime], qual.smax)].mean())
    rt = np.array(log.rt) * 1e3
    out["rt_ms"] = {"n": int(rt.size), "mean": float(rt.mean()) if rt.size else 0.0,
                    "p50": float(np.percentile(rt, 50)) if rt.size else 0.0,
                    "p99": float(np.percentile(rt, 99)) if rt.size else 0.0, "max": float(rt.max()) if rt.size else 0.0}
    ra = np.array(log.rt_arr) * 1e3
    out["rt_arr_ms"] = {"n": int(ra.size), "mean": float(ra.mean()) if ra.size else 0.0,
                        "p99": float(np.percentile(ra, 99)) if ra.size else 0.0, "max": float(ra.max()) if ra.size else 0.0}
    out["sched"] = sched.stats()
    res = {"summary": out}
    if keep_log:
        res["req"] = {"a": st.a, "d": st.d, "smin": st.smin, "tx": st.tx, "share": st.share,
                      "inter": [int(x) for x in st.inter], "steps": st.done, "tgt": st.tgt, "start": log.start,
                      "gen": log.gen, "dl_end": dl_end, "status": log.status, "ontime": [int(x) for x in ontime]}
        res["calls"] = {"t": log.c_t, "nb": log.c_nb, "dur": log.c_dur, "k": log.c_k, "mem": log.c_mem}
    return res


def run(m, tr, sched, dl_mode="edf", qual=None, seed_key=(0,), keep_log=True):
    st = State(m, tr, qual, seed_key)
    log = Log(st.n)
    sched.reset(st)
    g = loop(st, sched, log)
    try:
        next(g)
        raise RuntimeError("an external scheduler needs the RL interface")
    except StopIteration:
        pass
    return finalize(st, log, sched, sched.dl_mode or dl_mode, qual, keep_log)
