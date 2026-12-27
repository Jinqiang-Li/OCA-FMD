"""Figure 1 (revised): OCA-M pipeline, drawn at print size with legible labels."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig1_rev.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "mathtext.fontset": "dejavusans"})
fig = plt.figure(figsize=(7.2, 3.55))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis("off")


def box(x, y, w, h, title, body, fc, ec="#33415c"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=9.5, fontweight="bold")
    ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=8.3, linespacing=1.25)


def arrow(x0, y0, x1, y1, style="-|>", ls="-", c="#222222"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11, lw=1.0, color=c, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


ON = "#eef2fb"
y, h = 31.5, 16.5
xs = [0.8, 17.6, 34.4, 51.2, 68.0, 84.6]; w = 14.6
box(xs[0], y, w, h, "Acquisition", "67 sensors in\n6 groups; head h,\nload p (SCADA)", ON)
box(xs[1], y, w, h, "Features", "95 descriptors\nper step\n(1 step = 30 min)", ON)
box(xs[2], y, w, h, "Regime", "GMM on (h, p),\nK regimes;\nlikelihood gate", ON)
box(xs[3], y, w, h, "Baseline", "regime mean,\nshrinkage cov. $S_k$\n(+ local trend)", ON)
box(xs[4], y, w, h, "Score", "$T^2_k$ / median$_k$,\nlog, then\nEWMA $e_t$", ON)
box(xs[5], y, w, h, "Alarm", "$e_t$ > limit $L$\n(calibrated on\nhealthy data)", ON)
for i in range(5):
    arrow(xs[i] + w + 0.3, y + h / 2, xs[i + 1] - 0.3, y + h / 2)
# offline stages
box(0.8, 2.0, 30.6, 16.0, "Offline (healthy data only)", "history \u2192 regimes, baselines\ncalibration \u2192 medians, limit L\nvalidation \u2192 K, \u03bb, regime size", "#f4f4f4", ec="#7a7a7a")
# fallback branch
box(33.6, 2.0, 31.0, 16.0, "Gated step", "outside the trained range:\nabstain or global $T^2$ chart;\nhealthy campaign closes gap", "#fff4e0", ec="#b7791f")
arrow(xs[2] + w / 2, y - 0.3, xs[2] + w / 2, 18.3, ls="--", c="#b7791f")
arrow(64.9, 16.8, xs[5] - 0.3, y + 1.5, ls="--", c="#b7791f")
# post-alarm stages
box(67.6, 2.0, 15.4, 16.0, "Localisation", "group contribution\nat alarm time", "#e7f6e7", ec="#2f7d32")
box(84.6, 2.0, 14.6, 16.0, "Diagnosis", "random forest;\nneeds labelled\nfault library", "#fde8e8", ec="#b23a48")
arrow(xs[5] + 9.5, y - 0.3, 91.9, 18.3)
arrow(xs[5] + 3.5, y - 0.3, 75.3, 18.3)
ax.text(50, 53.2, "Operating-condition-aware monitoring (OCA-M): online processing of each step", ha="center", va="top",
        fontsize=10, fontweight="bold")
fig.savefig(OUT, dpi=300)
print("saved", OUT)
