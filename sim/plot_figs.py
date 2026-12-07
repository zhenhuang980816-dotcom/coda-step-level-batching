# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-06
"""Simulation figures of the paper (Figs. 4 to 7), one file per subfigure, EPS (600 dpi), PDF and a 300 dpi
PNG preview with the same name. fig_motiv_a and fig_motiv_b are two panels of an earlier draft that the paper does not use.

python plot_figs.py --main P1_OUT --px P2P8_OUT --font TTF --out OUTDIR [--panel-h 1.55] [--ref OLD_FIGDATA_JSON]
                    [--timing ../data/timing_v100_s4.json] [--g2 ../data/timing_v100_sd21_768.json] [--job LABEL]
Layout: every panel file is exactly W x panel_h
(1.70 in x 1.55 in by default) with the same axes box (left 0.42, bottom 0.33, right 0.06, top 0.05 in), saved without
cropping; no legend above the axes. rcParams: Times New Roman, mathtext stix, axis labels
8 pt, ticks 7 pt, legend 6.5 pt, ticks inward on all four sides, light grey grid; lines 1.0, markers 3.0, edges 0.7;
one colour, marker and line style per scheme in every figure (STY). Legends inside the axes for fig_motiv_a/b,
fig_inter_ontime and fig_commit_miss at a position that covers no curve, marker or reference line (y headroom added
only if no position is free); the six panels of Figs. 4 to 6 share fig_legend_main (3.5 in = column width, box centred
at the midpoint of the two axes areas). On-time ratios are the tier-meeting on-time rates (the capacity basis).
Writes OUTDIR/{eps,pdf,png}/* and OUTDIR/figdata.json (the plotted values with their sources and the layout).
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedLocator, FormatStrFormatter, FuncFormatter, MultipleLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Model  # noqa: E402

# ---------------------------------------------------------------------------------------------- geometry
W = 1.70                                   # panel width (in)
ML, MB, MR, MT = 0.42, 0.33, 0.06, 0.05    # fixed margins of every panel (in)
AXW = W - ML - MR                          # 1.22 in
H = 1.55                                   # panel height, set from --panel-h in main()
AXH = H - MB - MT
DPI_CANVAS = 100                           # canvas dpi used for layout tests (2 px safety margin is at this dpi)
W2 = 3.5  # width of the shared legend file = the column width, 252 pt
# legend centre at the midpoint of the two axes areas, panel 1 at the left column edge and panel 2 at the right edge
LEG_CX = (ML + (W2 - W + ML + AXW)) / 2.0 / W2
LEG_EDGE = 0.02  # minimum clearance (in) between the legend box and the left and right file edges

# ---------------------------------------------------------------------------------------------- style
LW, MS, MEW = 1.0, 3.0, 0.7
DASH = (0, (4, 2))
LEGEND_KW = dict(fontsize=6.5, title_fontsize=6.5, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#808080",
                 fancybox=False, handlelength=1.5, handletextpad=.4, columnspacing=.8, labelspacing=.2, borderpad=.3,
                 borderaxespad=.3)
LEG_FRAME_LW = 0.5
YPHYS = (0.0, 1.0)  # no tick label outside [0, 1] when legend headroom extends a y axis (rates, normalized time)
REF = dict(color="#7F7F7F", lw=0.8, ls=":", zorder=1.5)   # reference lines (95% level), below the curves
MAIN_KEYS = ("CoDA", "BD", "D", "TS", "B", "ET")  # schemes of Figs. 4 to 6, legend order
# key: label, colour, marker, line style, filled, zorder
STY = {
    "CoDA": ("CoDA", "#D55E00", "o", "-", True, 4),
    "BD": ("Batch Denoising", "#0072B2", "s", "-", False, 3),
    "D": ("Tuned EDF-k", "#009E73", "^", "-", False, 3),
    "TS": ("TetriServe", "#E69F00", "D", DASH, False, 2),
    "B": ("ORCA", "#CC79A7", "v", DASH, False, 2),
    "ET": ("EdgeT2I", "#882255", "P", "-.", False, 2),
    "PPO": ("PPO", "#56B4E9", "X", "-.", False, 2),
    "M1": ("CoDA without admission", "#D55E00", "o", DASH, False, 3),
    "ALW": ("Always batching", "#CC79A7", "v", "-", False, 3),
    "NOB": ("No batching", "#7F7F7F", "x", "-", False, 3),
}
DATA = {}
AUDIT = {}


def set_geom(h):
    global H, AXH
    H = float(h)
    AXH = H - MB - MT


def setup(font):
    font_manager.fontManager.addfont(font)
    name = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({
        "font.family": name, "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "legend.title_fontsize": 6.5, "axes.linewidth": .6, "lines.linewidth": LW, "lines.markersize": MS,
        "lines.markeredgewidth": MEW, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3,
        "ytick.minor.size": 1.3, "xtick.major.width": .6, "ytick.major.width": .6, "axes.grid": True,
        "grid.color": "#d9d9d9", "grid.linewidth": .5, "grid.alpha": 1.0, "axes.axisbelow": True,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": None,
        "savefig.pad_inches": 0, "savefig.transparent": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.facecolor": "white"})
    return name


def newfig():
    fig = plt.figure(figsize=(W, H), dpi=DPI_CANVAS)
    ax = fig.add_axes([ML / W, MB / H, AXW / W, AXH / H])
    ax.tick_params(which="both", direction="in", top=True, right=True, pad=2.0)
    ax.xaxis.labelpad = 2.0
    ax.yaxis.labelpad = 2.5
    return fig, ax


def _ms(mk, ms=MS):
    return ms * (0.9 if mk == "D" else 1.0)


def line(ax, x, y, key):
    lab, col, mk, ls, filled, z = STY[key]
    return ax.plot(x, y, color=col, ls=ls, lw=LW, marker=mk, ms=_ms(mk), mfc=col if filled else "white", mec=col,
                   mew=MEW, label=lab, zorder=z, clip_on=True)[0]


def proxy(key):
    lab, col, mk, ls, filled, _ = STY[key]
    return Line2D([], [], color=col, ls=ls, lw=LW, marker=mk, ms=_ms(mk), mfc=col if filled else "white", mec=col,
                  mew=MEW, label=lab)


def _overlap(fig, ax, bb, lines, hlines=()):
    """True if the legend box bb (display px) comes within 2 px of a drawn line segment (plus half its width), of a
    marker (plus its half size and half edge width) or of a horizontal reference line (plus half its width)"""
    px = fig.dpi / 72.0
    for ln in lines:
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        pts = ax.transData.transform(np.column_stack([x, y]))  # straight segments in display space (log x too)
        if ln.get_linestyle() not in ("None", "none", " ", ""):
            m = 2.0 + ln.get_linewidth() * px / 2.0
            t = np.linspace(0.0, 1.0, 400)[:, None]
            for i in range(len(pts) - 1):
                s = pts[i] + t * (pts[i + 1] - pts[i])
                if np.any((s[:, 0] >= bb.x0 - m) & (s[:, 0] <= bb.x1 + m) & (s[:, 1] >= bb.y0 - m) & (s[:, 1] <= bb.y1 + m)):
                    return True
        if ln.get_marker() not in (None, "None", "none", "", " "):
            m = 2.0 + (ln.get_markersize() / 2.0 + ln.get_markeredgewidth() / 2.0) * px
            if np.any((pts[:, 0] >= bb.x0 - m) & (pts[:, 0] <= bb.x1 + m) & (pts[:, 1] >= bb.y0 - m) & (pts[:, 1] <= bb.y1 + m)):
                return True
    for yv in hlines:  # horizontal reference lines across the whole axes
        yd = ax.transData.transform((ax.get_xlim()[0], yv))[1]
        m = 2.0 + REF["lw"] * px / 2.0
        if bb.y0 - m <= yd <= bb.y1 + m:
            return True
    return False


def _mk_legend(ax, lines, **kw):
    lg = ax.legend(handles=lines, **dict(LEGEND_KW, **kw))
    lg.get_frame().set_linewidth(LEG_FRAME_LW)
    return lg


LOCS = ("lower left", "lower right", "upper right", "upper left", "center right", "center left", "lower center",
        "upper center")


def _try_positions(fig, ax, lines, hlines):
    for nc in (1, 2):
        for loc in LOCS:
            lg = _mk_legend(ax, lines, loc=loc, ncol=nc)
            fig.canvas.draw()
            bb, axb = lg.get_window_extent(), ax.get_window_extent()
            inside = bb.x0 >= axb.x0 and bb.x1 <= axb.x1 and bb.y0 >= axb.y0 and bb.y1 <= axb.y1
            if inside and not _overlap(fig, ax, bb, lines, hlines):
                return loc, nc
            lg.remove()
    return None


def legend_inside(fig, ax, lines, hlines):
    """first free position (1 column, then 2); if none, extend the upper (then the lower) y limit in steps of 2% of the
    range until one is free, with the tick positions frozen to the original ones (no new tick labels)"""
    y0, y1 = ax.get_ylim()
    r = _try_positions(fig, ax, lines, hlines)
    if r is not None:
        return {"legend": f"inside, {r[0]}, {r[1]} column(s)", "ylim_changed": False, "ylim": [y0, y1]}
    ticks = [t for t in ax.get_yticks() if y0 - 1e-9 <= t <= y1 + 1e-9]
    step = float(np.round(ticks[1] - ticks[0], 10))
    plo, phi = YPHYS  # physical range of every y quantity with an inside legend (rates and ratios in [0, 1])

    def freeze(lo, hi):  # same tick spacing, round multiples, only inside the physical range
        k0, k1 = int(np.ceil(max(lo, plo) / step - 1e-9)), int(np.floor(min(hi, phi) / step + 1e-9))
        ax.yaxis.set_major_locator(FixedLocator([float(np.round(k * step, 10)) for k in range(k0, k1 + 1)]))

    for k in range(1, 41):
        d = 0.02 * k * (y1 - y0)
        for side, lim in (("upper", (y0, y1 + d)), ("lower", (y0 - d, y1))):
            ax.set_ylim(*lim)
            freeze(*lim)
            r = _try_positions(fig, ax, lines, hlines)
            if r is not None:
                return {"legend": f"inside, {r[0]}, {r[1]} column(s)", "ylim_changed": True,
                        "ylim_old": [y0, y1], "ylim": list(lim), "headroom": f"{side} limit extended by {d:.4f}"}
    ax.set_ylim(y0, y1)
    freeze(y0, y1)
    return {"legend": "NO FREE POSITION", "ylim_changed": False, "ylim": [y0, y1]}


def audit(name, fig, ax):
    """canvas clipping, smallest font size and axes position of one figure"""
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
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    a["min_font_pt"] = min(sizes) if sizes else None
    a["texts"] = sorted({t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})
    a["fig_in"] = [round(float(v), 6) for v in fig.get_size_inches()]
    AUDIT[name] = a
    return a


def save(fig, out, name):
    fig.savefig(os.path.join(out, "eps", name + ".eps"), format="eps", dpi=600, bbox_inches=None, pad_inches=0)
    fig.savefig(os.path.join(out, "pdf", name + ".pdf"), format="pdf", dpi=600, bbox_inches=None, pad_inches=0)
    fig.savefig(os.path.join(out, "png", name + ".png"), format="png", dpi=300, bbox_inches=None, pad_inches=0)


def finish(item, out, legend, shared="fig_legend_main"):
    name, fig, ax, lines, hl = item
    lay = legend_inside(fig, ax, lines, hl) if legend else {"legend": f"none (shared {shared})",
                                                             "ylim_changed": False, "ylim": list(ax.get_ylim())}
    a = audit(name, fig, ax)
    save(fig, out, name)
    DATA.setdefault(name, {})["_layout"] = dict(lay, fig_in=[W, H], axes_box_in=[AXW, AXH], margins_in=[ML, MB, MR, MT],
                                                audit=a)
    plt.close(fig)


def fig_legend_main(out, keys=MAIN_KEYS):
    """shared legend of Figs. 4 to 6, W2 wide, box centred at x = LEG_CX; one row if the box keeps LEG_EDGE from both
    file edges (default spacing, then handlelength 1.2 and columnspacing 0.6), else two rows of three in row-major
    order; file height = legend box height + 0.02 in"""
    hs = [proxy(k) for k in keys]
    n = len(hs)
    half = (n + 1) // 2
    # matplotlib fills column-major: with ncol = half and 2 rows, column j holds handles 2j and 2j + 1
    rowmajor = [hs[(i % 2) * half + i // 2] for i in range(n)]
    cands = [(n, "one row", hs, {}), (n, "one row, handlelength 1.2, columnspacing 0.6", hs,
                                     dict(handlelength=1.2, columnspacing=0.6)),
             (half, "two rows of three (row-major)", rowmajor, {})]
    strip(out, "fig_legend_main", cands, [STY[k][0] for k in keys])


def fig_legend_commit(out):
    """shared legend of Fig. 7 (fig_inter_ontime, fig_commit_miss), same box, centre and height rule as
    fig_legend_main; two rows of four in row-major order (last cell empty), then the same with handlelength 1.2 and
    columnspacing 0.6 (third pass: no three-row fallback, box centred at x = 0.5). matplotlib fills column-major
    (7 entries in 4 columns: 2, 2, 2, 1), so the handles are reordered"""
    keys = ("CoDA", "M1", "BD", "D", "TS", "B", "PPO")
    hs = {k: proxy(k) for k in keys}
    four = [hs[k] for k in ("CoDA", "TS", "M1", "B", "BD", "PPO", "D")]
    # third pass: two rows of four only, box centred at the column centre x = 0.5 (this strip only)
    cands = [(4, "two rows of four (row-major, last cell empty)", four, {}),
             (4, "two rows of four, handlelength 1.2, columnspacing 0.6", four, dict(handlelength=1.2, columnspacing=0.6))]
    strip(out, "fig_legend_commit", cands, [STY[k][0] for k in keys], cx=0.5)


def strip(out, name, cands, entries, cx=None):
    """legend strip W2 wide, box centred at x = LEG_CX, first candidate whose box keeps LEG_EDGE from both file edges
    (else the last), file height = legend box height + 0.02 in"""
    cx = LEG_CX if cx is None else cx
    fig = plt.figure(figsize=(W2, 0.6), dpi=DPI_CANVAS)
    tried = []
    for i, (nc, how, hh, kw) in enumerate(cands):
        lg = fig.legend(handles=hh, loc="center", bbox_to_anchor=(cx, 0.5), bbox_transform=fig.transFigure, ncol=nc,
                        **dict(LEGEND_KW, borderaxespad=0.0, **kw))
        lg.get_frame().set_linewidth(LEG_FRAME_LW)
        fig.canvas.draw()
        bb = lg.get_window_extent()
        fits = bb.x0 / fig.dpi >= LEG_EDGE and bb.x1 / fig.dpi <= W2 - LEG_EDGE
        tried.append([how, round(bb.width / fig.dpi, 4), round(bb.x0 / fig.dpi, 4), round(W2 - bb.x1 / fig.dpi, 4)])
        if fits or i == len(cands) - 1:
            break
        lg.remove()
    lw, lh = bb.width / fig.dpi, bb.height / fig.dpi
    h = lh + 0.02
    fig.set_size_inches(W2, h)
    fig.canvas.draw()
    bb = lg.get_window_extent()
    fb = fig.bbox
    inside = bool(bb.x0 >= fb.x0 and bb.y0 >= fb.y0 and bb.x1 <= fb.x1 and bb.y1 <= fb.y1)
    a = audit(name, fig, None)
    save(fig, out, name)
    DATA[name] = {"_layout": {"legend": f"{how}, {nc} column(s), centre at x = {cx:.4f}",
                                           "fig_in": [W2, round(h, 4)], "legend_box_in": [round(lw, 4), round(lh, 4)],
                                           "inside_figure": inside, "fits_edge_clearance": bool(fits),
                                           "box_centre_x_frac": round((bb.x0 + bb.x1) / 2 / fb.width, 4),
                                           "left_right_clearance_in": [round(bb.x0 / fig.dpi, 4),
                                                                       round((fb.width - bb.x1) / fig.dpi, 4)],
                                           "entries_rowmajor": entries, "tried_width_left_right_in": tried, "audit": a}}
    plt.close(fig)


def col(S, sc, sch, key):
    v = S[sc][sch]
    return list(v["lams"]), [x for x in v[key]]


def pct_fmt(x, _):
    return f"{100 * x:.0f}%"


RATE = "Arrival rate (req$/$s)"   # the slash of the unit is set in math (no "/" outside math in figure text)


def pin_y(ax, step, fmt):
    """fixed tick spacing and format (the taller axes would make AutoLocator choose other ticks)"""
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))


def rate_x(ax):
    """arrival-rate axes: ticks every 0.5 req/s with one decimal, as in the accepted figures"""
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))


def fig_ontime(S, sc, out, src):
    fig, ax = newfig()
    lines = []
    for sch, key in (("BD-roll-full", "BD"), ("D", "D"), ("TS", "TS"), ("B", "B"), ("ET", "ET"), ("CoDA", "CoDA")):
        x, y = col(S, sc, sch, "goodput_fix")
        lines.append(line(ax, x, y, key))
        DATA.setdefault(f"fig_ontime_{sc.lower()}", {})[sch] = {"lam": x, "ontime_fix": y, "source": src}
    lines = lines[-1:] + lines[:-1]
    ax.axhline(0.95, **REF)
    ax.set_xlabel(RATE)
    rate_x(ax)
    ax.set_ylabel("On-time rate")
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylim(min(min(l_.get_ydata()) for l_ in lines) - 0.05, 1.02)
    return [fig, ax, lines, [0.95]]


def fig_motiv_b(S, out, src):
    fig, ax = newfig()
    lines = []
    for sch, key in (("B", "ALW"), ("A", "NOB")):
        x, y = col(S, "T2", sch, "goodput_fix")
        lines.append(line(ax, x, y, key))
        DATA.setdefault("fig_motiv_b", {})[sch] = {"lam": x, "ontime_fix": y, "source": src}
    ax.axhline(0.95, **REF)
    ax.set_xlabel(RATE)
    rate_x(ax)
    ax.set_ylabel("On-time rate")
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylim(min(min(l_.get_ydata()) for l_ in lines) - 0.05, 1.02)
    return [fig, ax, lines, [0.95]]


def fig_motiv_a(timing, g2, out):
    fig, ax = newfig()
    r = np.array([1, 2, 4, 8, 16, 32])
    lines = []
    curves = []
    for lab, tp, col_, mk in (("SD 2.1, 512²", timing, "#0072B2", "o"), ("SD 2.1, 768²", g2, "#009E73", "s")):
        m = Model(timing=tp)
        t = np.array([m.T(int(x)) for x in r])
        y = t / (r * t[0])
        curves.append((lab, col_, mk, y))
        DATA.setdefault("fig_motiv_a", {})[lab] = {"r": r.tolist(), "T_s": t.tolist(), "rel": y.tolist(), "source": tp}
    a, b = 0.0240, 0.3543
    ybd = (a * r + b) / (r * (a + b))
    DATA["fig_motiv_a"]["Batch Denoising model"] = {"r": r.tolist(), "rel": ybd.tolist(),
                                                     "source": "batch model of Batch Denoising: g(X) = 0.0240 X + 0.3543 s"}
    for lab, col_, mk, y in curves:
        lines.append(ax.plot(r, y, color=col_, ls="-", lw=LW, marker=mk, ms=MS, mfc="white", mec=col_, mew=MEW,
                             label=lab, zorder=3)[0])
    lines.append(ax.plot(r, ybd, color="black", ls=DASH, lw=0.9, marker="None", label="Batch Denoising", zorder=2)[0])
    ax.set_xscale("log", base=2)
    ax.set_xticks(r)
    ax.set_xticklabels([str(x) for x in r])
    ax.set_xlabel("Batch size $r$")
    ax.set_ylabel("Normalized GPU time")
    ax.set_ylim(0.0, 1.08)
    pin_y(ax, 0.5, "%.1f")  # tick positions and format of the accepted figure (0.0, 0.5, 1.0)
    return [fig, ax, lines, []]


def fig_cap(stx, out, name, settings, xs, xlabel, src, logx=False, xt=None, xfmt=None, ystep=0.5, yfmt="%.1f"):
    fig, ax = newfig()
    lines = []
    for sch, key in (("BD-roll-4", "BD"), ("D", "D"), ("TS", "TS"), ("B", "B"), ("ET", "ET"), ("CoDA", "CoDA")):
        y = [stx[s][sch]["capacity"]["cap"] for s in settings]
        fl = [stx[s][sch]["capacity"]["flag"] for s in settings]
        lines.append(line(ax, xs, y, key))
        DATA.setdefault(name, {})[sch] = {"x": xs, "settings": settings, "capacity": y, "flags": fl, "source": src}
    lines = lines[-1:] + lines[:-1]
    if logx:
        ax.set_xscale("log")
    if xt is not None:
        ax.set_xticks(xt)
        ax.set_xticklabels([xfmt(v) if xfmt else str(v) for v in xt])
        ax.minorticks_off()
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Capacity (req$/$s)")
    ys = [v for l_ in lines for v in l_.get_ydata()]
    ax.set_ylim(0.0, max(ys) * 1.08)
    pin_y(ax, ystep, yfmt)  # tick positions and format of the accepted figure
    return [fig, ax, lines, []]


def fig_inter(S, out, src):
    fig, ax = newfig()
    lines = []
    for sch, key in (("BD-roll-full", "BD"), ("D", "D"), ("CoDA-M1", "M1"), ("CoDA", "CoDA")):
        x, y = col(S, "T2", sch, "goodput_inter")
        lines.append(line(ax, x, y, key))
        DATA.setdefault("fig_inter_ontime", {})[sch] = {"lam": x, "ontime_inter": y, "source": src}
    lines = lines[-1:] + lines[:-1]
    ax.set_xlabel(RATE)
    rate_x(ax)
    ax.set_ylabel("Interactive on-time rate")
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylim(min(min(l_.get_ydata()) for l_ in lines) - 0.05, 1.02)
    return [fig, ax, lines, []]


def fig_commit(S, out, src):
    fig, ax = newfig()
    lines = []
    for sch, key in (("BD-roll-full", "BD"), ("TS", "TS"), ("B", "B"), ("PPO", "PPO"), ("D", "D"), ("CoDA", "CoDA")):
        x, y = col(S, "T1", sch, "commit_viol_rate")
        lines.append(line(ax, x, y, key))
        DATA.setdefault("fig_commit_miss", {})[sch] = {"lam": x, "commit_miss": y, "source": src}
    lines = lines[-1:] + lines[:-1]
    ax.yaxis.set_major_locator(MultipleLocator(0.1))  # 10% steps as in the accepted figure
    ax.yaxis.set_major_formatter(FuncFormatter(pct_fmt))
    ax.set_xlabel(RATE)
    rate_x(ax)
    ax.set_ylabel("Started-request miss rate")
    ax.set_ylim(-0.01, max(v for l_ in lines for v in l_.get_ydata()) * 1.08)
    return [fig, ax, lines, []]


def _strip_layout(d):
    if isinstance(d, dict):
        return {k: _strip_layout(v) for k, v in d.items() if k != "_layout"}
    return d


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


def compare(ref_path):
    new = _strip_layout(json.loads(json.dumps(DATA, default=float)))
    ref = _strip_layout(json.load(open(ref_path))["figures"])
    new = {k: v for k, v in new.items() if v}  # the legend strip carries only a layout
    ref = {k: v for k, v in ref.items() if v}
    out = []
    _diff(new, ref, "", out)
    n = sum(1 for _ in json.dumps(new).split(","))
    print(f"REGRESSION vs {ref_path}: {len(out)} difference(s) over {len(new)} figures (~{n} scalars)")
    for o in out:
        print("  DIFF", o)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--px", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timing", default=os.path.join(HERE, "..", "data", "timing_v100_s4.json"))
    ap.add_argument("--g2", default=os.path.join(HERE, "..", "data", "timing_v100_sd21_768.json"))
    ap.add_argument("--job", default="")
    ap.add_argument("--panel-h", type=float, default=1.55)
    ap.add_argument("--ref", default="")
    A = ap.parse_args()
    set_geom(A.panel_h)
    for d in ("eps", "pdf", "png"):
        os.makedirs(os.path.join(A.out, d), exist_ok=True)
    fam = setup(A.font)
    S = json.load(open(os.path.join(A.main, "summary.json")))["schemes"]
    stx = json.load(open(os.path.join(A.px, "stats_P2P8.json")))
    s1 = f"results/sim_sweep/{A.job}/main/summary.json"
    sx = f"results/sim_sweep/{A.job}/p2p8/stats_P2P8.json"
    it = {"fig_motiv_a": fig_motiv_a(A.timing, A.g2, A.out), "fig_motiv_b": fig_motiv_b(S, A.out, s1),
          "fig_ontime_t1": fig_ontime(S, "T1", A.out, s1), "fig_ontime_t2": fig_ontime(S, "T2", A.out, s1)}
    it["fig_cap_inter"] = fig_cap(stx, A.out, "fig_cap_inter", ["P2_T2_pi0", "P2_T2_pi0.2", "R_T2", "P2_T2_pi0.6",
                                                                "P2_T2_pi0.8"], [0.0, 0.2, 0.4, 0.6, 0.8],
                                  "Interactive share", sx, xt=[0.0, 0.2, 0.4, 0.6, 0.8], xfmt=lambda v: f"{100 * v:.0f}%")
    it["fig_cap_beta"] = fig_cap(stx, A.out, "fig_cap_beta", ["P3_T2_ba0.07", "P3_T2_ba0.2", "P3_T2_ba0.5", "P3_T2_ba1",
                                                              "P3_T2_ba1.8", "P3_T2_ba4.3"], [0.07, 0.2, 0.5, 1.0, 1.8, 4.3],
                                 r"$\beta/\alpha$", sx, logx=True, xt=[0.07, 0.2, 0.5, 1.0, 1.8, 4.3], ystep=2.0, yfmt="%g",
                                 xfmt=lambda v: f"{v:g}")
    it["fig_cap_bw"] = fig_cap(stx, A.out, "fig_cap_bw", ["P6_T2_bw1", "P6_T2_bw2", "P6_T2_bw5", "R_T2"],
                               [1.0, 2.0, 5.0, 20.0], "Bandwidth (MHz)", sx, logx=True, xt=[1, 2, 5, 20],
                               xfmt=lambda v: f"{v:g}")
    it["fig_cap_burst"] = fig_cap(stx, A.out, "fig_cap_burst", ["R_T2", "P7_T2_mmpp3", "P7_T2_mmpp9"], [1.0, 3.0, 9.0],
                                  "Burst ratio", sx, xt=[1, 3, 9], xfmt=lambda v: f"{v:g}")
    it["fig_inter_ontime"] = fig_inter(S, A.out, s1)
    it["fig_commit_miss"] = fig_commit(S, A.out, s1)
    for n in ("fig_motiv_a", "fig_motiv_b"):
        finish([n] + it[n], A.out, legend=True)
    for n in ("fig_inter_ontime", "fig_commit_miss"):  # shared strip fig_legend_commit, accepted y limits
        finish([n] + it[n], A.out, legend=False, shared="fig_legend_commit")
    for n in ("fig_ontime_t1", "fig_ontime_t2", "fig_cap_inter", "fig_cap_beta", "fig_cap_bw", "fig_cap_burst"):
        finish([n] + it[n], A.out, legend=False)
    fig_legend_main(A.out)
    fig_legend_commit(A.out)
    json.dump({"font": fam, "panel_in": [W, H], "axes_box_in": [AXW, AXH],
               "margins_in": {"left": ML, "right": MR, "bottom": MB, "top": MT}, "figures": DATA},
              open(os.path.join(A.out, "figdata.json"), "w"), indent=1, default=float)
    for n in sorted(DATA):
        lay = dict(DATA[n]["_layout"])
        a = lay.pop("audit")
        print(f"LAYOUT {n}: legend={lay['legend']} ylim_changed={lay.get('ylim_changed')} ylim={lay.get('ylim')}"
              f"{' ' + lay['headroom'] if 'headroom' in lay else ''} fig_in={lay['fig_in']}")
        print(f"AUDIT {n}: axes_frac={a.get('axes_frac')} inside_canvas={a.get('inside_canvas')} "
              f"overhang_in={a.get('overhang_in')} min_edge_margin_in={a.get('min_edge_margin_in')} min_font_pt={a['min_font_pt']}")
        print(f"TEXT {n}: {a['texts']}")
    if A.ref:
        compare(A.ref)
    print(f"PLOT font {fam}: " + " ".join(sorted(os.listdir(os.path.join(A.out, "pdf")))))


if __name__ == "__main__":
    main()
