"""Figures of the revised manuscript from the aggregated multi-seed results (SYNTHETIC data).

usage: python figs_rev.py AGG_JSON OUT_DIR
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as _t

AGG, OUT = sys.argv[1], sys.argv[2]
J = json.load(open(AGG))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 11.5, "axes.labelsize": 11,
                     "legend.fontsize": 9.8, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
                     "lines.linewidth": 2.0, "savefig.dpi": 300, "savefig.bbox": "tight"})
# Okabe-Ito categorical palette, fixed per monitor (identity also carried by markers, hatches and line styles)
COL = {"Fixed limit": "#999999", "Global T2": "#0072B2", "Global residual T2": "#56B4E9", "Regime T2": "#009E73",
       "OCA-M": "#D55E00", "Profile T2": "#CC79A7", "Profile reg": "#CC79A7", "Conditional AE": "#E69F00",
       "Global MEWMA": "#000000"}
MRK = {"Fixed limit": "x", "Global T2": "o", "Global residual T2": "v", "Regime T2": "s", "OCA-M": "D", "Profile T2": "^",
       "Profile reg": "^", "Conditional AE": "P", "Global MEWMA": "*"}
FAULTS = ["Rub", "Bearing", "Hydraulic", "Crack", "Bolt", "Winding", "Brush", "Impact"]
n_seeds = len(J["seeds"])
M = J["MAIN"]
tq = _t.ppf(0.975, n_seeds - 1) / np.sqrt(n_seeds)


def panel(ax, s):
    ax.text(-0.16, 1.03, s, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")


def err(m):
    """95% interval of the seed mean, clipped to [0, 100]; m: rows of (mean, sd) in %."""
    lo = m[:, 0] - np.maximum(m[:, 0] - tq * m[:, 1], 0)
    hi = np.minimum(m[:, 0] + tq * m[:, 1], 100) - m[:, 0]
    return [lo, hi]


# ------------------------------------------------------------------ Fig. 6: survival curves and per-seed detection
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
ax = axs[0]
kmfams = [("Global T2 + EWMA", "Global T2", "Global $T^2$ + EWMA", "-"), ("Global MEWMA", "Global MEWMA", "Global MEWMA", "--"),
          ("Conditional autoencoder + EWMA", "Conditional AE", "Conditional AE", "-."),
          ("Regime T2 + EWMA", "Regime T2", "Regime $T^2$ + EWMA", "-"), ("OCA-M + EWMA", "OCA-M", "OCA-M + EWMA", "--"),
          ("Profile T2, regime covariance + EWMA", "Profile reg", "Profile, regime cov.", "-")]
for fam, key, lab, ls in kmfams:
    S = np.array(J["KM"][fam]["B"])
    ax.step(np.arange(len(S)), 100 * (1 - S), where="post", color=COL[key], ls=ls, lw=1.8, label=lab,
            marker=MRK[key], markevery=list(range(10, len(S), 20)), ms=6, mec="white", mew=0.6)
ax.set_xlim(0, 110); ax.set_ylim(0, 100)
ax.set_xlabel("Steps after fault onset"); ax.set_ylabel("Faults detected (%)")
ax.legend(loc="lower right", frameon=False, fontsize=9.2, handlelength=2.6)
panel(ax, "a")
ax = axs[1]
trio = [("Global T2 [paper]", "Global T2"), ("Regime T2 [paper]", "Regime T2"), ("OCA-M [paper]", "OCA-M")]
V = np.array([[100 * x for x in M[f]["B"]["per_seed_det"]] for f, _ in trio])
jit = np.linspace(-0.1, 0.1, V.shape[1])
for j in range(V.shape[1]):
    ax.plot(np.arange(3) + jit[j], V[:, j], color="#c8c8c8", lw=0.8, zorder=1)
for i, (f, lab) in enumerate(trio):
    ax.scatter(np.full(V.shape[1], i) + jit, V[i], color=COL[lab], marker=MRK[lab], s=26,
               zorder=2, edgecolor="white", linewidth=0.5)
    ax.plot([i - 0.28, i + 0.28], [V[i].mean()] * 2, color="black", lw=2.4, zorder=3)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Global\n$T^2$", "Regime\n$T^2$", "OCA-M"])
ax.set_xlim(-0.5, 2.5); ax.set_ylabel("Detection rate per seed (%)")
ax.grid(axis="x", visible=False)
panel(ax, "b")
fig.tight_layout(w_pad=2.0)
fig.savefig(f"{OUT}/fig6_rev.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 7: per-fault detection over seeds (calibration B)
fig, ax = plt.subplots(figsize=(7.4, 3.3))
pf = [("Fixed limit [paper]", "Fixed limit", "Fixed limit"), ("Global T2 [paper]", "Global T2", "Global $T^2$"),
      ("Global residual T2 [paper]", "Global residual T2", "Global residual $T^2$"),
      ("Regime T2 [paper]", "Regime T2", "Regime $T^2$"), ("OCA-M [paper]", "OCA-M", "OCA-M")]
w = 0.16
hatch = {"Fixed limit": "//", "Global T2": "", "Global residual T2": "..", "Regime T2": "", "OCA-M": "xx"}
for i, (fam, key, lab) in enumerate(pf):
    mu = np.array([100 * M[fam]["per_fault_B"][str(k)][0] for k in range(1, 9)])
    sd = np.array([100 * M[fam]["per_fault_B"][str(k)][1] for k in range(1, 9)])
    x = np.arange(8) + (i - 2) * w
    ax.bar(x, mu, w * 0.92, color=COL[key], label=lab, hatch=hatch[key], edgecolor="white", linewidth=0.4,
           yerr=[np.minimum(sd, mu), np.minimum(sd, 100 - mu)], error_kw=dict(lw=0.8, capsize=1.5, ecolor="#333333"))
ax.set_xticks(np.arange(8)); ax.set_xticklabels(FAULTS)
ax.set_ylabel("Detection rate (%)"); ax.set_ylim(0, 105)
ax.grid(axis="x", visible=False)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False, columnspacing=1.0, handlelength=1.4, fontsize=9.4)
fig.tight_layout()
fig.savefig(f"{OUT}/fig7_rev.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 9: K sweep and coverage gap
fig, axs = plt.subplots(1, 3, figsize=(7.8, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1.45]))
KSW = J["KSW"]
Ks = [int(k) for k in KSW["OCA-M"]]
for lab, key, off in [("Regime T2", "Regime T2", -0.12), ("OCA-M", "OCA-M", 0.12)]:
    d = np.array([KSW[lab][str(K)]["det_B"] for K in Ks]) * 100
    q = np.array([KSW[lab][str(K)]["far_A_q"] for K in Ks])
    axs[0].errorbar(np.array(Ks) + off, d[:, 0], yerr=d[:, 1], color=COL[key], marker=MRK[key], ms=5.5, capsize=2,
                    lw=1.6, label=lab.replace("T2", "$T^2$"))
    axs[1].errorbar(np.array(Ks) + off, q[:, 2], yerr=[q[:, 2] - q[:, 1], q[:, 3] - q[:, 2]], color=COL[key], marker=MRK[key],
                    ms=5.5, capsize=2, lw=1.6)
axs[0].set_xlabel("Number of regimes $K$"); axs[0].set_ylabel("Detection at matched FAR (%)")
axs[1].set_xlabel("Number of regimes $K$"); axs[1].set_ylabel("FAR under A (per 1000)")
axs[0].legend(frameon=False, loc="lower right", fontsize=9.2)
for a in axs[:2]:
    a.set_xticks([1, 2, 4, 6, 8, 10, 12])
panel(axs[0], "a"); panel(axs[1], "b")
ax = axs[2]
C = J["COV2"]
vs = [("Global T2", "Global\n$T^2$"), ("OCA-M", "OCA-M"), ("OCA-M + gate 1.0", "OCA-M\ngate"),
      ("OCA-M + gate 1.0 + Global T2 fallback", "gate +\nfallback"), ("OCA-M + 300 gap steps", "+300\nsteps")]
x = np.arange(len(vs))
cov = np.array([C[v]["far_cov"][0] for v, _ in vs]); gap = np.array([C[v]["far_gap"][0] for v, _ in vs])
ax.bar(x - 0.2, cov, 0.38, color="#0072B2", label="covered range")
ax.bar(x + 0.2, gap, 0.38, color="#D55E00", hatch="//", edgecolor="white", linewidth=0.4, label="unseen range")
ax.set_yscale("symlog", linthresh=1.0); ax.set_ylim(0, max(gap.max(), cov.max(), 1) * 6)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in vs], fontsize=8.6)
ax.set_ylabel("FAR (per 1000 steps)")
ax.legend(frameon=False, loc="upper right", fontsize=8.8)
for xi, (v, _) in zip(x, vs):
    a = C[v]["abst_gap"][0]
    if a > 0.005:
        ax.text(xi + 0.2, gap[xi] * 1.3 + 0.4, f"{100 * a:.0f}%", ha="center", va="bottom", fontsize=8.5)
ax.grid(axis="x", visible=False)
panel(ax, "c")
fig.tight_layout(w_pad=1.0)
fig.savefig(f"{OUT}/fig9_rev.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 10: localisation and diagnosis
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axs[0]
L = J["LOC"]
labs = ["Global T2", "Global residual T2", "Profile T2", "Regime T2", "OCA-M"]
x = np.arange(len(labs))
a0 = np.array([L[l]["at_alarm"] for l in labs]) * 100; a1 = np.array([L[l]["plus15"] for l in labs]) * 100
ax.bar(x - 0.19, a0[:, 0], 0.36, yerr=err(a0), color="#56B4E9", label="at the alarm", error_kw=dict(capsize=2, lw=0.8))
ax.bar(x + 0.19, a1[:, 0], 0.36, yerr=err(a1), color="#0072B2", hatch="//", edgecolor="white", linewidth=0.4,
       label="15 steps later", error_kw=dict(capsize=2, lw=0.8))
ax.set_xticks(x); ax.set_xticklabels(["Global\n$T^2$", "Global\nresid.", "Profile\n$T^2$", "Regime\n$T^2$", "OCA-M"], fontsize=9.2)
ax.set_ylim(50, 104); ax.set_ylabel("Top-1 localisation (%)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9, handlelength=1.5, columnspacing=1.0)
ax.grid(axis="x", visible=False)
panel(ax, "a")
ax = axs[1]
DG = J["DG"]
libs = [("LIB", "same\nstream"), ("LIB2", "independent"), ("LIBM", "mismatched")]
rfs = [("Raw features RF", "raw RF", "#999999", "//"), ("Global residual RF", "global resid. RF", "#56B4E9", ".."),
       ("Regime residual RF", "regime RF", "#009E73", "")]
x = np.arange(len(libs))
for i, (rf, rl, c, h) in enumerate(rfs):
    v = np.array([DG[f"{lb} | {rf}"]["mean"] for lb, _ in libs]) * 100
    ax.bar(x + (i - 1) * 0.26, v[:, 0], 0.25, yerr=err(v), color=c, hatch=h, edgecolor="white", linewidth=0.4, label=rl,
           error_kw=dict(capsize=2, lw=0.8))
ax.set_xticks(x); ax.set_xticklabels([l for _, l in libs], fontsize=9.6)
ax.set_xlabel("Fault library used for training")
ax.set_ylim(50, 100); ax.set_ylabel("Fault-type accuracy (%)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.56, 1.0), ncol=3, fontsize=9, handlelength=1.5, columnspacing=0.9)
ax.grid(axis="x", visible=False)
panel(ax, "b")
fig.tight_layout(w_pad=1.5)
fig.savefig(f"{OUT}/fig10_rev.png"); plt.close(fig)
print("figures written to", OUT)
