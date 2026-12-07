# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-06
"""Fig. 3 of the CoDA paper (GPU prototype, G3; the script name follows an earlier figure order): two single-column subfigures, each saved alone, and their shared
legend strip fig_legend_g3.

python g3_fig8.py --full RUNS/g3/full --r2 RUNS/g3/r2 --timing TIMING_JSON --font TTF --out OUTDIR [--panel-h 1.55]
                  [--figs time,ontime,legend] [--ref OLD_FIG8_DATA_JSON]
fig_g3_time   : relative error (%) to the S4 model T(r) of the step time of every call (wall time from batch assembly to the CUDA sync after the DDIM update, the
                "measured step") per batch size r: mean and p5 to p95 bars, all calls of the 20 runs of mode full and
                the 4 CoDA runs of mode r2 pooled; a dotted grey line at 0; r with at least
                10 calls; no legend (the caption explains it). Check: the full subset reproduces the per-r statistics
                of full/summary.json.
fig_g3_ontime : on-time rate on the 4 traces (200 s prefix, seed 0) of CoDA (final version, mode r2), Batch Denoising
                (BD-roll-full), Tuned EDF-k (D), EDF without batching (A), ORCA (B) (mode full): real system as bars, the
                simulator on the same trace as small hollow black circles; no legend in the panel (fig_legend_g3).
Layout (same as plot_figs.py): every panel file is exactly 1.70 in x panel_h
with the axes box at left 0.42, bottom 0.33, right 0.06, top 0.05 in, saved without cropping; Times New Roman, mathtext
stix, axis labels 8 pt, ticks 7 pt, legend 6.5 pt (grey #808080 0.5 frame on white), ticks inward on all sides, light
grey grid. EPS (600 dpi), PDF and a 300 dpi PNG preview in OUTDIR/{eps,pdf,png}, TrueType fonts embedded. Writes
OUTDIR/fig8_data.json with every plotted number and OUTDIR/fig8_layout.json with the layout checks.
"""
import argparse
import glob
import gzip
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--full", required=True)
ap.add_argument("--r2", required=True)
ap.add_argument("--timing", required=True)
ap.add_argument("--font", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--figs", default="time,ontime,legend")   # which subfigures to draw (legend = legend strip)
ap.add_argument("--panel-h", type=float, default=1.55)
ap.add_argument("--ref", default="")                      # fig8_data.json of a reference run to compare with
A = ap.parse_args()
for d in ("eps", "pdf", "png"):
    os.makedirs(os.path.join(A.out, d), exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

font_manager.fontManager.addfont(A.font)
FAM = font_manager.FontProperties(fname=A.font).get_name()
LW, MS, MEW = 1.0, 3.0, 0.7
plt.rcParams.update({
    "font.family": FAM, "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "legend.title_fontsize": 6.5, "axes.linewidth": .6, "lines.linewidth": LW, "lines.markersize": MS,
    "lines.markeredgewidth": MEW, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3,
    "ytick.minor.size": 1.3, "xtick.major.width": .6, "ytick.major.width": .6, "axes.grid": True,
    "grid.color": "#d9d9d9", "grid.linewidth": .5, "grid.alpha": 1.0, "axes.axisbelow": True,
    "axes.edgecolor": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": None,
    "savefig.pad_inches": 0, "savefig.transparent": False, "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.facecolor": "white"})
C_CODA, C_BD, C_D, C_A, C_B = "#D55E00", "#0072B2", "#009E73", "#7F7F7F", "#CC79A7"
FW, FH = 1.70, A.panel_h
ML, MB, MR, MT = 0.42, 0.33, 0.06, 0.05            # same axes box as every panel of plot_figs.py
AXW, AXH = FW - ML - MR, FH - MB - MT
AXBOX = [ML / FW, MB / FH, AXW / FW, AXH / FH]
W2 = 3.5                                            # legend strip = column width
LEG_CX = (ML + (W2 - FW + ML + AXW)) / 2.0 / W2     # midpoint of the two axes areas (panels at the column edges)
LEG_EDGE = 0.02
LEGEND_KW = dict(fontsize=6.5, title_fontsize=6.5, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#808080",
                 fancybox=False, handlelength=1.5, handletextpad=.4, columnspacing=.8, labelspacing=.2, borderpad=.3,
                 borderaxespad=.3)
LAYOUT = {"panel_in": [FW, FH], "axes_box_in": [AXW, AXH], "margins_in": [ML, MB, MR, MT], "figures": {}}


def rd(p):
    with gzip.open(p, "rt") as f:
        return json.load(f)


def newfig():
    fig = plt.figure(figsize=(FW, FH), dpi=100)
    ax = fig.add_axes(AXBOX)
    ax.tick_params(which="both", direction="in", top=True, right=True, pad=2.0)
    ax.xaxis.labelpad = 2.0
    ax.yaxis.labelpad = 2.5
    return fig, ax


def audit(name, fig, ax):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    a = {}
    if ax is not None:
        tb = ax.get_tightbbox(rend)
        a["overhang_in"] = {"left": round((fb.x0 - tb.x0) / fig.dpi, 4), "bottom": round((fb.y0 - tb.y0) / fig.dpi, 4),
                            "right": round((tb.x1 - fb.x1) / fig.dpi, 4), "top": round((tb.y1 - fb.y1) / fig.dpi, 4)}
        a["inside_canvas"] = all(v <= 1e-6 for v in a["overhang_in"].values())
        a["min_edge_margin_in"] = round(-max(a["overhang_in"].values()), 4)
        a["axes_frac"] = [round(v, 6) for v in ax.get_position().bounds]
    txt = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    a["min_font_pt"] = min(t.get_fontsize() for t in txt) if txt else None
    a["texts"] = sorted({t.get_text() for t in txt})
    a["fig_in"] = [round(float(v), 6) for v in fig.get_size_inches()]
    LAYOUT["figures"][name] = a
    print(f"AUDIT {name}: {a}", flush=True)


def save(fig, name, ax):
    audit(name, fig, ax)
    for ext, dpi in (("eps", 600), ("pdf", 600), ("png", 300)):
        fig.savefig(os.path.join(A.out, ext, f"{name}.{ext}"), format=ext, dpi=dpi, bbox_inches=None, pad_inches=0,
                    facecolor="white", transparent=False)
    plt.close(fig)


# ---------------------------------------------------------------- data: call times
tj = json.load(open(A.timing))
u = [r for r in tj["timing"]["unet"] if not r.get("oom")]
xs, ys = np.array([r["latents"] for r in u], float), np.array([r["mean_s"] for r in u], float)


def T(r):
    return float(np.interp(2.0 * r, xs, ys))


full_files = sorted(glob.glob(os.path.join(A.full, "real", "*.json.gz")))
r2_files = sorted(glob.glob(os.path.join(A.r2, "real", "*_CoDA__r2.json.gz")))
calls = {"full": {}, "r2": {}}
for tag, files in (("full", full_files), ("r2", r2_files)):
    for p in files:
        d = rd(p)
        for nb, cu in zip(d["calls"]["nb"], d["real"]["c_unet"]):
            calls[tag].setdefault(nb, []).append(cu)
check = []
fs = json.load(open(os.path.join(A.full, "summary.json")))
for b in fs["calls"]["by_r"]:
    v = np.asarray(calls["full"][b["r"]])
    e = (v - T(b["r"])) / T(b["r"]) * 100
    for k, val in (("mean", e.mean()), ("p5", np.percentile(e, 5)), ("p95", np.percentile(e, 95))):
        check.append(abs(val - b["rel_unet_pct"][k]) <= 1e-9 * max(1.0, abs(val)))
print("CHECK_FULL_BY_R", "OK" if all(check) and len(fs["calls"]["by_r"]) == len(calls["full"]) else "MISMATCH",
      len(check), flush=True)
pool = {}
for tag in calls:
    for r, v in calls[tag].items():
        pool.setdefault(r, []).extend(v)
rows = []
for r in sorted(pool):
    v = np.asarray(pool[r]) * 1e3
    e = (v / (T(r) * 1e3) - 1.0) * 100.0           # relative error of every call to the S4 model, %
    rows.append({"r": r, "n": int(v.size), "mean_ms": float(v.mean()), "p5_ms": float(np.percentile(v, 5)),
                 "p95_ms": float(np.percentile(v, 95)), "model_ms": T(r) * 1e3,
                 "rel_mean_pct": float((v.mean() / (T(r) * 1e3) - 1) * 100),
                 "rel_p5_pct": float(np.percentile(e, 5)), "rel_p95_pct": float(np.percentile(e, 95)),
                 "rel_errmean_pct": float(e.mean())})
shown = [x for x in rows if x["n"] >= 10]

# ---------------------------------------------------------------- data: on-time rates
r2s = json.load(open(os.path.join(A.r2, "summary.json")))
POINTS = [("T1", 1.3), ("T1", 1.5), ("T2", 1.1), ("T2", 1.3)]
METH = [("CoDA", "CoDA", C_CODA), ("BD-roll-full", "Batch Denoising", C_BD), ("D", "Tuned EDF-k", C_D),
        ("A", "EDF without batching", C_A), ("B", "ORCA", C_B)]
ontime = {}
for key, _, _ in METH:
    src = r2s["runs"] if key == "CoDA" else fs["runs"]
    for scen, lam in POINTS:
        hit = [x for x in src if x["method"] == key and x["scen"] == scen and abs(x["lam"] - lam) < 1e-9
               and (key != "CoDA" or x["id"].endswith("__r2"))]
        if len(hit) != 1:
            raise RuntimeError(f"run not found {key} {scen} {lam}: {len(hit)}")
        ontime[f"{key}|{scen}|{lam:.1f}"] = {"id": hit[0]["id"], "real": hit[0]["goodput_real"],
                                            "sim": hit[0]["goodput_sim"]}
json.dump({"calls": rows, "shown_r": [x["r"] for x in shown], "ontime": ontime,
           "sources": {"full_runs": [os.path.basename(p) for p in full_files],
                       "r2_runs": [os.path.basename(p) for p in r2_files]},
           "n_calls": sum(x["n"] for x in rows)}, open(os.path.join(A.out, "fig8_data.json"), "w"), indent=1)


def _diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'new' if k in a else 'ref'}")
            else:
                _diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                _diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: new {a!r} ref {b!r}")


if A.ref:   # plotted numbers must equal those of the reference run
    new = json.load(open(os.path.join(A.out, "fig8_data.json")))
    diffs = []
    _diff(new, json.load(open(A.ref)), "", diffs)
    print(f"REGRESSION vs {A.ref}: {len(diffs)} difference(s)", flush=True)
    for d_ in diffs:
        print("  DIFF", d_, flush=True)

# ---------------------------------------------------------------- fig_g3_time (relative error to T(r), %)
FIGS = A.figs.split(",")
if "time" in FIGS:
    fig, ax = newfig()
    rmax = max(x["r"] for x in shown)
    mr = np.array([x["r"] for x in shown])
    mm = np.array([x["rel_errmean_pct"] for x in shown])
    lo = mm - np.array([x["rel_p5_pct"] for x in shown])
    hi = np.array([x["rel_p95_pct"] for x in shown]) - mm
    ax.axhline(0.0, color="#7F7F7F", lw=0.8, ls=":", zorder=1.5)
    ax.errorbar(mr, mm, yerr=[lo, hi], fmt="o", ms=MS, mfc="white", mec=C_BD, mew=MEW, ecolor=C_BD, elinewidth=0.7,
                capsize=1.5, capthick=0.7, zorder=3)
    ax.set_xlim(0.3, rmax + 0.7)
    ax.set_xticks(list(range(1, rmax + 1, 2)))
    ylo = 2 * np.floor(min(x["rel_p5_pct"] for x in shown) / 2)
    yhi = 2 * np.ceil(max(x["rel_p95_pct"] for x in shown) / 2)
    ax.set_ylim(ylo, yhi)
    ax.set_yticks(np.arange(ylo, yhi + 0.1, 2))
    ax.set_yticklabels([f"{t:g}".replace("-", "−") for t in np.arange(ylo, yhi + 0.1, 2)])  # U+2212 minus
    ax.set_xlabel("Batch size $r$")
    ax.set_ylabel("Relative error (%)")
    save(fig, "fig_g3_time", ax)
    print("TIME_AXIS", {"ylim": [float(ylo), float(yhi)], "r": [int(mr[0]), int(mr[-1])],
                        "mean_pct": [float(mm.min()), float(mm.max())],
                        "p5_min_pct": float(min(x["rel_p5_pct"] for x in shown)),
                        "p95_max_pct": float(max(x["rel_p95_pct"] for x in shown))}, flush=True)

# ---------------------------------------------------------------- fig_g3_ontime
SIM_KW = dict(ls="none", marker="o", ms=2.4, mfc="white", mec="black", mew=0.6)
if "ontime" in FIGS:
    fig, ax = newfig()
    ax.xaxis.grid(False)   # grid on the y axis only
    w = 0.16
    tops = {}              # per group: bar tops (data) and simulated values (data)
    for mi, (key, lab, col) in enumerate(METH):
        xs_ = np.arange(len(POINTS)) + (mi - 2) * w
        real = [ontime[f"{key}|{s}|{l:.1f}"]["real"] for s, l in POINTS]
        sim = [ontime[f"{key}|{s}|{l:.1f}"]["sim"] for s, l in POINTS]
        ax.bar(xs_, real, w, color=col, edgecolor="none", linewidth=0, zorder=2)
        ax.plot(xs_, sim, zorder=3, **SIM_KW)
        for g in range(len(POINTS)):
            tops.setdefault(g, {"bar": [], "sim": []})
            tops[g]["bar"].append(real[g])
            tops[g]["sim"].append(sim[g])
    # separator between the T1 and T2 groups, below the bars
    ax.axvline(1.5, color="#7F7F7F", lw=0.6, ls="--", zorder=1)
    ax.set_xlim(-0.5, len(POINTS) - 0.5)
    ax.set_xticks(range(len(POINTS)))
    ax.set_xticklabels([f"{l:.1f}" for s, l in POINTS])   # arrival rate only, one line
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_yticklabels(["0.80", "0.85", "0.90", "0.95", "1.00"])
    ax.set_xlabel("Arrival rate (req$/$s)")
    ax.set_ylabel("On-time rate")
    # upper y limit fixed at 1.03; "T1" and "T2" centred vertically between y = 1.00 and the top
    # frame; clearances to the highest bar or marker of their groups and to the frame are recorded
    groups = {"T1": [g for g, (s, _) in enumerate(POINTS) if s == "T1"],
              "T2": [g for g, (s, _) in enumerate(POINTS) if s == "T2"]}
    px = fig.dpi / 72.0
    mrad = (SIM_KW["ms"] / 2 + SIM_KW["mew"] / 2) * px
    ax.set_ylim(0.80, 1.03)
    fig.canvas.draw()
    axb = ax.get_window_extent()
    y100 = ax.transData.transform((0, 1.00))[1]
    ymid = (y100 + axb.y1) / 2.0
    yd = float(ax.transData.inverted().transform((0, ymid))[1])
    clear = {}
    for name, gs in groups.items():
        t = ax.text(float(np.mean(gs)), yd, name, fontsize=7, color="black", ha="center", va="center", zorder=4)
        fig.canvas.draw()
        tb = t.get_window_extent()
        ctop = max(max(ax.transData.transform((0, max(tops[g]["bar"])))[1],
                       ax.transData.transform((0, max(tops[g]["sim"])))[1] + mrad) for g in gs)
        clear[name] = {"to_content_in": round((tb.y0 - ctop) / fig.dpi, 4),
                       "to_grid_1.00_in": round((tb.y0 - y100) / fig.dpi, 4),
                       "to_frame_in": round((axb.y1 - 0.3 * px - tb.y1) / fig.dpi, 4)}
    chosen = 1.03
    LAYOUT["fig_g3_ontime_scenario_text"] = {"ylim_top": chosen, "text_y": yd, "clearance": clear}
    print("ONTIME_TEXT", LAYOUT["fig_g3_ontime_scenario_text"], flush=True)
    if min(v for c in clear.values() for v in c.values()) < 2.0 / fig.dpi:
        raise RuntimeError("scenario text closer than 2 px to a bar, marker, the 1.00 grid line or the frame")
    save(fig, "fig_g3_ontime", ax)

# ---------------------------------------------------------------- fig_legend_g3
if "legend" in FIGS:
    h = {key: Patch(facecolor=col, edgecolor="none", linewidth=0, label=lab) for key, lab, col in METH}
    hs = Line2D([], [], label="Simulated", **SIM_KW)
    rowmajor = [h["CoDA"], h["BD-roll-full"], h["D"], h["A"], h["B"], hs]   # rows: 3 + 3
    handles = [rowmajor[(i % 2) * 3 + i // 2] for i in range(6)]          # matplotlib fills column-major
    fig = plt.figure(figsize=(W2, 0.6), dpi=100)
    lg = fig.legend(handles=handles, loc="center", bbox_to_anchor=(LEG_CX, 0.5), bbox_transform=fig.transFigure, ncol=3,
                    **dict(LEGEND_KW, borderaxespad=0.0))
    lg.get_frame().set_linewidth(0.5)
    fig.canvas.draw()
    bb = lg.get_window_extent()
    lh = bb.height / fig.dpi
    fig.set_size_inches(W2, lh + 0.02)
    fig.canvas.draw()
    bb, fb = lg.get_window_extent(), fig.bbox
    LAYOUT["fig_legend_g3_box"] = {"legend_box_in": [round(bb.width / fig.dpi, 4), round(lh, 4)],
                                   "fig_in": [W2, round(lh + 0.02, 4)], "centre_x_frac": round((bb.x0 + bb.x1) / 2 / fb.width, 4),
                                   "target_centre_x_frac": round(LEG_CX, 4),
                                   "left_right_clearance_in": [round(bb.x0 / fig.dpi, 4), round((fb.width - bb.x1) / fig.dpi, 4)],
                                   "fits_edge_clearance": bool(bb.x0 / fig.dpi >= LEG_EDGE and bb.x1 / fig.dpi <= W2 - LEG_EDGE),
                                   "entries_column_major": [x.get_label() for x in handles]}
    print("LEGEND_G3", LAYOUT["fig_legend_g3_box"], flush=True)
    save(fig, "fig_legend_g3", None)
json.dump(LAYOUT, open(os.path.join(A.out, "fig8_layout.json"), "w"), indent=1)
print("FIG8_DONE", flush=True)
