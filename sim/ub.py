# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""LP upper bound on the number of on-time completions (ported unchanged from the first rough-estimate script).

max sum_i y_i. x_it: steps of request i in slot t (window [a_i, d_i - dec - tx_i]); w_it: decode + text time (window
[a_i, d_i - tx_i]); per slot and lower-hull line alpha*m_t + 2*beta*sum_i x_it + sum_i w_it <= delta; x_it <= m_t,
sum_i x_it <= 32 m_t, x_it <= y_i overlap/T(1), w_it <= y_i overlap. Fractional service, full knowledge of arrivals.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from model import lower_hull_lines


def upper_bound(m, tr, delta=0.1):
    a, d, s, tx = tr["a"], tr["d"], tr["s"].astype(float), tr["tx"]
    n = len(a)
    T1 = m.T(1)
    tw = m.t_dec1 + m.te_unit
    feas = s * T1 + tw + tx <= d - a + 1e-9
    lines = lower_hull_lines(m.nl[m.nl >= 2], m.tl[m.nl >= 2])
    t0 = np.floor(a / delta).astype(int)
    t1x = np.maximum(np.ceil((d - m.t_dec1 - tx) / delta).astype(int), t0 + 1)
    t1w = np.maximum(np.ceil((d - tx) / delta).astype(int), t0 + 1)
    ns = int(t1w.max()) + 1
    lx, lw = t1x - t0, t1w - t0
    nx, nw = int(lx.sum()), int(lw.sum())
    reqx = np.repeat(np.arange(n), lx)
    slx = np.concatenate([np.arange(t0[i], t1x[i]) for i in range(n)])
    reqw = np.repeat(np.arange(n), lw)
    slw = np.concatenate([np.arange(t0[i], t1w[i]) for i in range(n)])
    ox, ow, oy, om = 0, nx, nx + nw, nx + nw + n
    nv = om + ns
    er = np.concatenate([reqx, np.arange(n), n + reqw, n + np.arange(n)])
    ec = np.concatenate([ox + np.arange(nx), oy + np.arange(n), ow + np.arange(nw), oy + np.arange(n)])
    ev = np.concatenate([np.ones(nx), -s, np.ones(nw), -tw * np.ones(n)])
    A_eq = coo_matrix((ev, (er, ec)), shape=(2 * n, nv)).tocsr()
    rows, cols, vals, b = [], [], [], []
    r = 0
    for al, be in lines:
        rows += [r + slx, r + slw, r + np.arange(ns)]
        cols += [ox + np.arange(nx), ow + np.arange(nw), om + np.arange(ns)]
        vals += [np.full(nx, 2 * be), np.ones(nw), np.full(ns, al)]
        b.append(np.full(ns, delta))
        r += ns
    rows += [r + np.arange(nx), r + np.arange(nx)]
    cols += [ox + np.arange(nx), om + slx]
    vals += [np.ones(nx), -np.ones(nx)]
    b.append(np.zeros(nx))
    r += nx
    rows += [r + slx, r + np.arange(ns)]
    cols += [ox + np.arange(nx), om + np.arange(ns)]
    vals += [np.full(nx, 1.0 / m.bmax), -np.ones(ns)]
    b.append(np.zeros(ns))
    r += ns
    A_ub = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, nv)).tocsr()
    lb = np.zeros(nv)
    endx = np.repeat(d - m.t_dec1 - tx, lx)
    endw = np.repeat(d - tx, lw)
    ovx = np.clip(np.minimum((slx + 1) * delta, endx) - np.maximum(slx * delta, np.repeat(a, lx)), 0.0, delta)
    ovw = np.clip(np.minimum((slw + 1) * delta, endw) - np.maximum(slw * delta, np.repeat(a, lw)), 0.0, delta)
    ub = np.concatenate([ovx / T1, ovw, feas.astype(float), np.full(ns, np.inf)])
    r0 = A_ub.shape[0]
    pr = np.concatenate([np.arange(nx), np.arange(nx), nx + np.arange(nw), nx + np.arange(nw)])
    pc = np.concatenate([ox + np.arange(nx), oy + reqx, ow + np.arange(nw), oy + reqw])
    pv = np.concatenate([np.ones(nx), -ovx / T1, np.ones(nw), -ovw])
    A_ub = vstack([A_ub, coo_matrix((pv, (pr, pc)), shape=(nx + nw, nv)).tocsr()]).tocsr()
    b.append(np.zeros(nx + nw))
    r = r0 + nx + nw
    c = np.zeros(nv)
    c[oy:oy + n] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=np.concatenate(b), A_eq=A_eq, b_eq=np.zeros(2 * n),
                  bounds=np.column_stack([lb, ub]), method="highs")
    assert res.status == 0, res.message
    y = res.x[oy:oy + n]
    return {"goodput": float(y.mean()) if n else 1.0, "alone_feasible": float(feas.mean()) if n else 1.0,
            "nvar": int(nv), "nrow": int(r + 2 * n), "lines": lines}
