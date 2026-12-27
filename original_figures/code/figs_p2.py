import matplotlib; matplotlib.use("Agg")
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # package root
import matplotlib.pyplot as plt, numpy as np, json, pickle
from matplotlib.patches import Ellipse
from common import *
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6})
R = BASE + "/results"; FIG = BASE + "/figures"
res = json.load(open(f"{R}/p2_results.json")); ph = np.load(f"{R}/p2_phys.npz"); ex = pickle.load(open(f"{R}/p2_examples.pkl", "rb"))
FN = ["Rub", "Bearing", "Hydraulic", "Crack", "Bolt", "Winding", "Brush", "Impact"]
MC = {"Fixed-limit (no condition)": "#999999", "Global T2": "#7aa6c2", "Global residual T2": "#edae49", "OCA-M (proposed)": "#d1495b"}
# F3 physics 3x3
fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.2)); nm = ["TUR vib log-RMS", "TRF vib 100-400 Hz band", "GEN acoustic centroid"]
for r in range(3):
    a = axs[r, 0].scatter(ph["p"], ph["X"][:, r], c=ph["h"], s=2, cmap="viridis"); axs[r, 0].set_ylabel(nm[r], fontsize=6.8)
    b = axs[r, 1].scatter(ph["h"], ph["X"][:, r], c=ph["p"], s=2, cmap="plasma")
    c = axs[r, 2].scatter(ph["p"], ph["R"][:, r], c=ph["reg"], s=2, cmap="tab10", vmin=0, vmax=9); axs[r, 2].axhline(0, c="k", lw=0.5)
    if r == 0:
        axs[r, 0].set_title("raw vs load (colour: head)", fontsize=7.2); axs[r, 1].set_title("raw vs head (colour: load)", fontsize=7.2); axs[r, 2].set_title("regime residual vs load", fontsize=7.2)
    if r == 2: axs[r, 0].set_xlabel("load p"); axs[r, 1].set_xlabel("head h"); axs[r, 2].set_xlabel("load p")
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f3.png", dpi=250); plt.close(fig)
# F4 regime map + schedule example
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0)); ax = axs[0]
ax.scatter(ph["h"], ph["p"], c=ph["reg"], s=2, cmap="tab10", vmin=0, vmax=9)
for k in range(len(ph["means"])):
    mu = ph["means"][k]; cv = ph["covs"][k]; w, v = np.linalg.eigh(cv); ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse((0.95 + 0.1 * mu[0], 0.6 + 0.2 * mu[1]), 2 * 2 * np.sqrt(w[1]) * 0.1, 2 * 2 * np.sqrt(w[0]) * 0.2, angle=ang, fc="none", ec="k", lw=0.8))
    ax.text(0.95 + 0.1 * mu[0], 0.6 + 0.2 * mu[1], str(k), fontsize=8, fontweight="bold", ha="center", va="center")
ax.set_xlabel("normalised head h"); ax.set_ylabel("normalised load p"); ax.set_title("(a) GMM operating regimes (healthy history)", fontsize=7.6)
ax = axs[1]; D = ex[3]; ax.plot(D["p"], c="#d1495b", lw=1, label="load p"); ax.plot(D["h"], c="#30638e", lw=1, label="head h")
ax.axvline(D["t0"], c="k", ls="--", lw=0.8); ax.text(D["t0"] + 2, 0.22, "fault onset", fontsize=6.3); ax.set_xlabel("step"); ax.set_title("(b) Example operating schedule", fontsize=7.6); ax.legend(fontsize=6.3)
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f4.png", dpi=250); plt.close(fig)
# F5 3x3 sequences
fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex=True); names = {3: "Hydraulic instability", 6: "Winding looseness", 1: "Rotor-stator rub"}
for r, k in enumerate([3, 6, 1]):
    D = ex[k]
    axs[r, 0].plot(D["p"], c="#d1495b", lw=0.9); axs[r, 0].plot(D["h"], c="#30638e", lw=0.9); axs[r, 0].set_ylabel(names[k], fontsize=7)
    for c, m in enumerate(["Global T2", "OCA-M (proposed)"], start=1):
        E = D[m]; axs[r, c].plot(D[m]["raw"], c="#cccccc", lw=0.6); axs[r, c].plot(E["e"], c=MC[m], lw=1.1); axs[r, c].axhline(E["thr"], c="k", ls=":", lw=0.9)
    for c in range(3): axs[r, c].axvline(D["t0"], c="k", ls="--", lw=0.6)
    if r == 0:
        axs[r, 0].set_title("load (red) / head (blue)", fontsize=7.2); axs[r, 1].set_title("Global T2: log score, EWMA, limit", fontsize=7.2); axs[r, 2].set_title("OCA-M: log score, EWMA, limit", fontsize=7.2)
for c in range(3): axs[2, c].set_xlabel("step")
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f5.png", dpi=250); plt.close(fig)
# F6 sweeps
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for m, c in MC.items():
    S = np.array(res["SW"][m]); axs[0].plot(S[:, 1], S[:, 2], "-o", ms=3, c=c, label=m, lw=1.2); axs[1].plot(S[:, 1], S[:, 3], "-o", ms=3, c=c, lw=1.2)
axs[0].set_xscale("log"); axs[1].set_xscale("log"); axs[0].set_xlabel("false alarms per 1000 healthy steps"); axs[1].set_xlabel("false alarms per 1000 healthy steps")
axs[0].set_ylabel("detection rate (<=110 steps)"); axs[1].set_ylabel("median delay (steps)"); axs[0].legend(fontsize=5.8); axs[0].set_title("(a) Detection vs false alarms", fontsize=7.6); axs[1].set_title("(b) Delay vs false alarms", fontsize=7.6)
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f6.png", dpi=250); plt.close(fig)
# F7 per fault
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9)); w = 0.2
for i, (m, c) in enumerate(MC.items()):
    axs[0].bar(np.arange(8) + (i - 1.5) * w, [res["PERF"][m][str(f)]["det"] for f in range(1, 9)], w, color=c, label=m)
    axs[1].bar(np.arange(8) + (i - 1.5) * w, [res["PERF"][m][str(f)]["med"] for f in range(1, 9)], w, color=c)
for a, t, yl in zip(axs, ["(a) Detection rate by fault", "(b) Median delay by fault (110 = missed)"], ["detection rate", "steps after onset"]):
    a.set_xticks(range(8)); a.set_xticklabels(FN, rotation=45, fontsize=6.3); a.set_title(t, fontsize=7.6); a.set_ylabel(yl)
axs[0].legend(fontsize=5.6, loc="lower left")
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f7.png", dpi=250); plt.close(fig)
# F8 healthy score by regime (global vs OCA-M)
import pickle as pk
from run_paper2 import OCA
TR, CAL, HT, FT, LIB = pk.load(open(f"{R}/p2_data.pkl", "rb"))
m1 = OCA(1, "none").fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
m6 = OCA(6, "lin").fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
rg = m6.regime(HT["h"], HT["p"]); s1 = np.log(m1.t2(HT["X"], HT["h"], HT["p"])); s6 = np.log(m6.t2(HT["X"], HT["h"], HT["p"]))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True); STAT = {}
for ax, sc, t in zip(axs, [s1, s6], ["(a) Global T2 (log)", "(b) OCA-M normalised score (log)"]):
    data = [sc[rg == k] for k in range(6)]; ax.boxplot(data, showfliers=False, widths=0.55); ax.set_xticklabels([f"regime {k}" for k in range(6)], fontsize=6.3, rotation=30); ax.set_title(t, fontsize=7.6)
    STAT[t] = [float(np.median(d)) for d in data]
axs[0].set_ylabel("healthy test steps: log score")
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f8.png", dpi=250); plt.close(fig)
json.dump({"med_global": STAT["(a) Global T2 (log)"], "med_oca": STAT["(b) OCA-M normalised score (log)"], "n": [int((rg == k).sum()) for k in range(6)],
           "spread_global": float(np.ptp(STAT["(a) Global T2 (log)"])), "spread_oca": float(np.ptp(STAT["(b) OCA-M normalised score (log)"]))}, open(f"{R}/p2_f8stat.json", "w"))
# F9 localisation + diagnosis
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9)); w = 0.26
for i, m in enumerate(["Global T2", "Global residual T2", "OCA-M (proposed)"]):
    axs[0].bar(np.arange(8) + (i - 1) * w, [res["LOC"][m][str(f)] for f in range(1, 9)], w, color=MC[m], label=m)
axs[0].set_xticks(range(8)); axs[0].set_xticklabels(FN, rotation=45, fontsize=6.3); axs[0].set_ylabel("top-1 group hit rate"); axs[0].set_title("(a) Fault localisation", fontsize=7.6); axs[0].legend(fontsize=5.8)
cols = ["#999999", "#edae49", "#d1495b"]
for i, m in enumerate(res["DG"]): axs[1].bar(np.arange(8) + (i - 1) * w, [res["DG"][m][str(f)] for f in range(1, 9)], w, color=cols[i], label=m)
axs[1].set_xticks(range(8)); axs[1].set_xticklabels(FN, rotation=45, fontsize=6.3); axs[1].set_ylabel("accuracy (steps with severity >= 0.5)"); axs[1].set_title("(b) Fault-type diagnosis", fontsize=7.6); axs[1].legend(fontsize=5.8, loc="lower left")
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f9.png", dpi=250); plt.close(fig)
# F10 K sweep + coverage
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7)); Ks = sorted(int(k) for k in res["KS"])
axs[0].plot(Ks, [res["KS"][str(k)]["far"] for k in Ks], "-o", c="#d1495b", ms=3); axs[0].set_xlabel("regimes K"); axs[0].set_ylabel("false alarms / 1000 steps"); axs[0].set_title("(a) FAR vs K", fontsize=7.4)
ax = axs[1]; ax.plot(Ks, [res["KS"][str(k)]["det"] for k in Ks], "-o", c="#30638e", ms=3, label="detection rate"); ax2 = ax.twinx(); ax2.plot(Ks, [res["KS"][str(k)]["med_delay"] for k in Ks], "-s", c="#edae49", ms=3); ax.set_xlabel("regimes K"); ax.set_ylabel("detection rate"); ax2.set_ylabel("median delay"); ax.set_title("(b) Detection vs K", fontsize=7.4)
ax = axs[2]; mm = ["Global T2", "Global residual T2", "OCA-M (proposed)"]; x = np.arange(3)
ax.bar(x - 0.2, [res["COV"][m]["far_cov"] for m in mm], 0.4, color="#7aa6c2", label="covered (p>=0.38)"); ax.bar(x + 0.2, [res["COV"][m]["far_gap"] for m in mm], 0.4, color="#d1495b", label="unseen (p<0.38)")
ax.set_xticks(x); ax.set_xticklabels(["Global\nT2", "Global\nresid.", "OCA-M"], fontsize=6.3); ax.set_ylabel("false alarms / 1000 steps"); ax.set_yscale("symlog", linthresh=10); ax.legend(fontsize=5.8); ax.set_title("(c) Coverage-gap test", fontsize=7.4)
fig.tight_layout(); fig.savefig(f"{FIG}/p2_f10.png", dpi=250); plt.close(fig)
print("p2 figs ok")
