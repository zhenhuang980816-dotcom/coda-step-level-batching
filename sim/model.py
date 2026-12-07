# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Timing and quality model of the step-level batching simulator.

Timing. T(r) is the time of one UNet call that advances r requests by one step (2r latents with CFG), read from a
measured curve by linear interpolation in the latent count (data/timing_v100_s4.json by default; any file with the same
layout, such as the other curves of timing/bench.py, or a generic {"unet_req": [[r, seconds], ...]} file), or a synthetic affine curve
T(r) = alpha + beta * r for the batch-time-regime sweep. VAE decode delta per image (never batched, batched decode is
slower per image on V100), text encoding measured per call of up to 16 prompts (8 requests).
stat="q" replaces the UNet mean by mean + z * std (upper quantile, used for the commitment argument).

Quality. Per-step CLIP score ("clip") and CLIP image cosine to the 50-step image ("cos"), averaged over prompts,
isotonic regression (PAVA), then the upper concave envelope, read at integer step counts 0..SMAX (flat outside the
measured range). Accepts the layout of data/quality_s4.json (per-prompt lists keyed by step) or a summary layout with
one mean per step.
"""
import json
import math

import numpy as np

BMAX = 32
SMAX = 50


def pava(y):
    """isotonic (non-decreasing) regression with equal weights (pool adjacent violators)"""
    blocks = []
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    out = []
    for v, n in blocks:
        out += [v] * n
    return np.array(out)


def upper_concave(xs, ys):
    """vertices of the upper concave envelope of the points (xs, ys), left to right"""
    pts = sorted(zip([float(x) for x in xs], [float(y) for y in ys]))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def lower_hull_lines(xs, ys):
    """lines (alpha, beta) of the lower convex hull of (xs, ys) plus the ray through the origin (copied from the
    first rough-estimate script, used by the LP upper bound)"""
    pts = sorted(zip(xs, ys))
    hull = []
    for p in pts:
        while len(hull) >= 2 and (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) >= (p[1] - hull[-2][1]) * (
                hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append(p)
    lines = []
    for p0, p1 in zip(hull[:-1], hull[1:]):
        b = (p1[1] - p0[1]) / (p1[0] - p0[0])
        lines.append((p0[1] - b * p0[0], b))
    lines.append((0.0, min(y / x for x, y in pts)))
    return [(al, be) for al, be in lines if al >= 0 and be >= 0]


def _load(x):
    if x is None or isinstance(x, dict):
        return x
    with open(x) as f:
        return json.load(f)


class Model:
    def __init__(self, timing=None, synth=None, bmax=BMAX, stat="mean", z=1.645):
        self.bmax = int(bmax)
        tj = _load(timing)
        self.source = {"timing": timing if isinstance(timing, str) else ("dict" if tj else None),
                       "synth": synth, "stat": stat, "z": z}
        if synth is not None:
            al, be = float(synth["alpha"]), float(synth["beta"])
            r = np.arange(1, self.bmax + 1, dtype=float)
            self.nl = 2.0 * r
            self.tl = al + be * r
        elif "timing" in tj:  # layout of timing/bench.py
            u = [r for r in tj["timing"]["unet"] if not r.get("oom")]
            self.nl = np.array([r["latents"] for r in u], float)
            if stat == "q":
                self.tl = np.array([r["mean_s"] + z * r.get("std_s", 0.0) for r in u], float)
            else:
                self.tl = np.array([r["mean_s"] for r in u], float)
        elif "unet_req" in tj:  # generic: seconds per call for r requests
            self.nl = np.array([2.0 * r for r, _ in tj["unet_req"]], float)
            self.tl = np.array([t for _, t in tj["unet_req"]], float)
        else:
            raise ValueError("unknown timing layout")
        self.Tarr = np.array([0.0] + [self.T(r) for r in range(1, self.bmax + 1)])
        self.Tl = self.Tarr.tolist()
        # decode and text encoder: synthetic values override the measured file
        if synth is not None and "dec" in synth:
            self.t_dec1 = float(synth["dec"])
        else:
            v = [r for r in tj["timing"]["vae"] if not r.get("oom")]
            self.t_dec1 = float(v[0]["mean_s"])  # one image
        if synth is not None and "te16" in synth:
            self.te16 = float(synth["te16"])
            self.te_p = (np.array([16.0]), np.array([self.te16]))
        else:
            te = {r["prompts"]: r["mean_s"] for r in tj["timing"]["te"]}
            self.te_p = np.array(sorted(te), float), np.array([te[k] for k in sorted(te)], float)
            self.te16 = float(te[16])
        self.te_unit = self.te16 / 8.0
        self.TEarr = [self.TE(m) for m in range(0, 4 * self.bmax + 1)]
        T1, TB = self.Tl[1], self.Tl[self.bmax]
        self.beta_chord = (TB - T1) / (self.bmax - 1)
        self.alpha_chord = T1 - self.beta_chord

    def T(self, r):  # UNet call time for r requests (2r latents)
        return float(np.interp(2 * r, self.nl, self.tl))

    def TE(self, m):  # text encoding of m new requests (2m prompts), measured per call of up to 16 prompts
        if m <= 0:
            return 0.0
        if m < len(getattr(self, "TEarr", [])):
            return self.TEarr[m]
        full, rem = divmod(m, 8)
        t = full * self.te16
        if rem:
            t += float(np.interp(2 * rem, *self.te_p))
        return t

    def info(self):
        return {"T_req": self.Tl, "t_dec1": self.t_dec1, "te16": self.te16, "bmax": self.bmax,
                "alpha_chord": self.alpha_chord, "beta_chord": self.beta_chord, "source": self.source}


class Quality:
    """q[metric][s] for integer s in 0..smax; metric in {"clip", "cos"}"""

    def __init__(self, src=None, table=None, smax=SMAX):
        self.smax = int(smax)
        self.tab, self.raw = {}, {}
        if table is not None:  # {metric: {step: value}}
            for mt, dct in table.items():
                st = sorted(int(s) for s in dct)
                self._build(mt, st, [float(dct[s]) for s in st])
            return
        q = _load(src)
        steps = [int(s) for s in q["steps"]]
        for mt, keys in (("clip", ("clip",)), ("cos", ("cos_to_ref", "cos"))):
            key = next((k for k in keys if k in q), None)
            if key is None:
                continue
            v = q[key]
            if isinstance(v, dict):
                vals = [float(np.mean(v[str(s)])) for s in steps]
            else:
                vals = [float(x) for x in v]
            self._build(mt, steps, vals)

    def _build(self, mt, steps, vals):
        iso = pava(np.array(vals, float))
        hull = upper_concave(steps, iso)
        hx = [p[0] for p in hull]
        hy = [p[1] for p in hull]
        self.tab[mt] = np.interp(np.arange(self.smax + 1, dtype=float), hx, hy)
        self.raw[mt] = {"steps": list(steps), "mean": list(vals), "iso": iso.tolist(), "hull": [list(p) for p in hull],
                        "smin_measured": min(steps)}

    def norm(self, mt):
        """0 at the smallest measured step, 1 at smax (clipped), used as BD's quality loss 1 - qn"""
        t = self.tab[mt]
        lo = t[self.raw[mt]["smin_measured"]]
        hi = t[self.smax]
        return np.clip((t - lo) / max(hi - lo, 1e-12), 0.0, 1.0)

    def info(self):
        return {mt: {"table": self.tab[mt].tolist(), **self.raw[mt]} for mt in self.tab}
