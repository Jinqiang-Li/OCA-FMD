import matplotlib; matplotlib.use("Agg")
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # package root
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Ellipse
import numpy as np
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6})
FIG = BASE + "/figures"
COL = {"GEN": "#d1495b", "BRG": "#edae49", "TUR": "#00798c", "VOL": "#30638e", "BOLT": "#8d6bb8", "TRF": "#4c956c"}

def box(ax, x, y, w, h, txt="", fc="#f2f2f2", ec="#444", fs=7, lw=0.8, r=0.02, tc="k", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if txt: ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.15)

def arrow(ax, p0, p1, c="#333", lw=1.0, style="-|>", ms=8, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=c, connectionstyle=f"arc3,rad={rad}"))

def dots(ax, x, y, n, c, dx=0.012):
    for i in range(n):
        ax.add_patch(Circle((x + i * dx - (n - 1) * dx / 2, y), 0.0065, fc=c, ec="k", lw=0.4, zorder=5))

def p2_fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.9)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    S = [("Acquisition\n67 sensors,\n(h, p) from SCADA", 0.01), ("Features\n95 descriptors", 0.17), ("Regime recognition\nGMM on (h, p)\nK regimes", 0.33), ("Regime baseline\nlocal linear f_k(h,p)\n+ shrinkage cov. S_k", 0.51), ("Score\nT2_k / median_k\nlog + EWMA", 0.69), ("Alarm\nEWMA > limit\n(calibrated)", 0.85)]
    for t, x in S: box(ax, x, 0.58, 0.13, 0.27, t, fc="#eef3f8", fs=6.4)
    for i in range(len(S) - 1): arrow(ax, (S[i][1] + 0.13, 0.715), (S[i + 1][1], 0.715))
    box(ax, 0.51, 0.18, 0.20, 0.22, "Localisation\nper-group contribution\nr_g' (S^-1 r)_g", fc="#e8f4ea", fs=6.4)
    box(ax, 0.75, 0.18, 0.22, 0.22, "Diagnosis\nregime-aware residuals +\nregime one-hot -> RF", fc="#fde8e8", fs=6.4)
    box(ax, 0.03, 0.18, 0.40, 0.22, "Offline: healthy history (training) -> regimes, f_k, S_k;\nhealthy calibration sequences -> median_k and alarm limit (99.5th pct.)\nLabelled fault library (synthetic) -> diagnosis model", fc="#fff7e6", fs=6.2)
    arrow(ax, (0.915, 0.58), (0.86, 0.40)); arrow(ax, (0.915, 0.58), (0.62, 0.40), rad=-0.05); arrow(ax, (0.43, 0.29), (0.51, 0.29), style="-|>", c="#777")
    ax.text(0.5, 0.95, "Operating-condition-aware monitoring and diagnosis (OCA-M) pipeline", ha="center", fontsize=8.5, fontweight="bold")
    fig.savefig(f"{FIG}/p2_f1.png", dpi=250, bbox_inches="tight"); plt.close(fig)

def p2_fig2():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    p = np.linspace(0.2, 1, 300); v = np.exp(-((p - 0.42) / 0.11) ** 2)
    base = 0.45 + 0.7 * p + 0.35 * v
    ax = axs[0]; ax.plot(p, base, c="#00798c", lw=1.4, label="healthy level")
    ax.fill_between(p, base - 0.05, base + 0.05, color="#00798c", alpha=0.25)
    ax.axhline(base.max() + 0.08, c="#d1495b", ls="--", lw=1, label="single global limit")
    ax.annotate("fault at p=0.8\nstays under limit", (0.8, base[np.argmin(abs(p - 0.8))] + 0.22), (0.62, 0.62), arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=6.3)
    ax.scatter([0.8], [base[np.argmin(abs(p - 0.8))] + 0.22], c="#d1495b", s=14, zorder=5)
    ax.set_title("(a) Global limit misses\nfaults at high load", fontsize=7.2); ax.set_xlabel("load p"); ax.set_ylabel("feature level"); ax.legend(fontsize=5.8, loc="upper left")
    ax = axs[1]; ax.plot(p, base, c="#00798c", lw=1.4)
    ax.fill_between(p, base - 0.05, base + 0.05, color="#00798c", alpha=0.25)
    ax.axvspan(0.28, 0.58, color="#edae49", alpha=0.25); ax.text(0.43, 1.48, "vortex-rope\nzone", ha="center", fontsize=6.3)
    ax.plot(p, base + 0.12 + 0.2 * v, c="#d1495b", ls="--", lw=1, label="normal but near zone")
    ax.set_title("(b) Healthy part-load\nrise triggers false alarms", fontsize=7.2); ax.set_xlabel("load p"); ax.legend(fontsize=5.8, loc="upper left")
    ax = axs[2]; ax.plot(p, base - base, c="#00798c", lw=1.4)
    ax.fill_between(p, -0.05, 0.05, color="#00798c", alpha=0.25); ax.axhline(0.14, c="#4c956c", ls="--", lw=1, label="regime-wise limit")
    ax.scatter([0.8], [0.22], c="#d1495b", s=14, zorder=5); ax.scatter([0.43], [0.02], c="#00798c", s=14, zorder=5)
    ax.set_title("(c) Compensated residual:\nfault stands out everywhere", fontsize=7.2); ax.set_xlabel("load p"); ax.set_ylabel("residual"); ax.legend(fontsize=5.8, loc="upper left")
    for a in axs: a.tick_params(labelsize=6.5)
    fig.tight_layout(); fig.savefig(f"{FIG}/p2_f2.png", dpi=250, bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    _os.makedirs(FIG, exist_ok=True)
    p2_fig1(); p2_fig2(); print("ok")
