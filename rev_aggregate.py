"""Aggregate the per-seed results into tables and tests (SYNTHETIC data).

usage: python rev_aggregate.py RES_DIR OUT_JSON
"""
import os
import sys
import glob
import json
import pickle
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_lib import summarize, mcnemar, logrank, km_curve, WIN   # noqa: E402

RES, OUT = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{RES}/main_[0-9]*.pkl"))
R = [pickle.load(open(f, "rb")) for f in files]
seeds = [r["seed"] for r in R]
print("seeds", len(seeds), seeds)
J = dict(seeds=seeds)


def ms(x):
    x = np.asarray(x, float)
    return [float(np.nanmean(x)), float(np.nanstd(x, ddof=1)) if len(x) > 1 else 0.0]


def ci(x):
    x = np.asarray(x, float); n = len(x)
    from scipy.stats import t as _t
    h = _t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return [float(x.mean() - h), float(x.mean() + h)]


def all_delays(ev, cal="A"):
    return np.concatenate([ev[cal]["delays"][k] for k in range(1, 9)])


# ---------------------------------------------------------------- main table
fams = list(R[0]["EVAL"])
CALS = [c for c in "ABCD" if c in R[0]["EVAL"][fams[0]]]
J["CALS"] = CALS
MAIN = {}
for fam in fams:
    row = {}
    for cal in CALS:
        far, evr, det, med, rmdd, arl0 = [], [], [], [], [], []
        for r in R:
            e = r["EVAL"][fam]; s = summarize(all_delays(e, cal))
            far.append(e[cal]["far"]); evr.append(e[cal]["evr"]); det.append(s["det"]); med.append(s["med"])
            rmdd.append(s["rmdd"]); arl0.append(e[cal]["arl0"])
        row[cal] = dict(far=ms(far), evr=ms(evr), det=ms(det), med=ms(med), rmdd=ms(rmdd),
                        arl0_median=float(np.median(arl0)), arl0=ms(arl0),
                        far_q=[float(np.quantile(far, q)) for q in (0, 0.25, 0.5, 0.75, 1)],
                        det_ci=ci(det), med_ci=ci(med), det_q=[float(np.min(det)), float(np.median(det)), float(np.max(det))],
                        per_seed_det=[float(x) for x in det], per_seed_far=[float(x) for x in far])
    row["auc"] = ms([r["EVAL"][fam].get("auc", np.nan) for r in R])
    row["val_det"] = ms([r["EVAL"][fam]["val"][0] for r in R])
    sels = [r["EVAL"][fam]["sel"] for r in R]
    row["selected"] = {str(s): sels.count(s) for s in set(map(tuple, sels))}
    # per fault detection under A
    row["per_fault"] = {k: ms([(r["EVAL"][fam]["A"]["delays"][k] >= 0).mean() for r in R]) for k in range(1, 9)}
    row["per_fault_B"] = {k: ms([(r["EVAL"][fam]["B"]["delays"][k] >= 0).mean() for r in R]) for k in range(1, 9)}
    row["per_fault_med_B"] = {k: ms([np.median(np.where(r["EVAL"][fam]["B"]["delays"][k] >= 0, r["EVAL"][fam]["B"]["delays"][k], WIN)) for r in R]) for k in range(1, 9)}
    row["per_fault_med"] = {k: ms([np.median(np.where(r["EVAL"][fam]["A"]["delays"][k] >= 0, r["EVAL"][fam]["A"]["delays"][k], WIN)) for r in R]) for k in range(1, 9)}
    # per-seed values (for the supplement)
    row["per_seed"] = {str(r["seed"]): dict(far=r["EVAL"][fam]["A"]["far"], det=summarize(all_delays(r["EVAL"][fam]))["det"],
                                            med=summarize(all_delays(r["EVAL"][fam]))["med"], auc=r["EVAL"][fam].get("auc"))
                       for r in R}
    MAIN[fam] = row
J["MAIN"] = MAIN


# ---------------------------------------------------------------- paired comparisons
def hier_boot(fa, fb, cal, B=2000, rng=np.random.default_rng(1)):
    """Two-level paired bootstrap (seeds, then sequences within seed) of the difference a - b in
    detection rate and in median delay; sequences are paired across the two methods."""
    da = [all_delays(r["EVAL"][fa], cal) for r in R]; db = [all_delays(r["EVAL"][fb], cal) for r in R]
    n = len(R); dd, dm = [], []
    for _ in range(B):
        si = rng.integers(0, n, n); A, Bv = [], []
        for s in si:
            j = rng.integers(0, len(da[s]), len(da[s])); A.append(da[s][j]); Bv.append(db[s][j])
        A = np.concatenate(A); Bv = np.concatenate(Bv)
        dd.append((A >= 0).mean() - (Bv >= 0).mean())
        dm.append(np.median(np.where(A >= 0, A, WIN)) - np.median(np.where(Bv >= 0, Bv, WIN)))
    return dict(det_diff=[float(np.mean(dd)), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                med_diff=[float(np.mean(dm)), float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))])


def compare(fa, fb, cal="A"):
    A = np.concatenate([all_delays(r["EVAL"][fa], cal) for r in R]); B = np.concatenate([all_delays(r["EVAL"][fb], cal) for r in R])
    n10, n01, p = mcnemar(A >= 0, B >= 0)
    z2, plr = logrank(A, B)
    sa = [summarize(all_delays(r["EVAL"][fa], cal))["det"] for r in R]; sb = [summarize(all_delays(r["EVAL"][fb], cal))["det"] for r in R]
    fa_ = [r["EVAL"][fa][cal]["far"] for r in R]; fb_ = [r["EVAL"][fb][cal]["far"] for r in R]
    try:
        pw = float(wilcoxon(sa, sb).pvalue) if np.any(np.array(sa) != np.array(sb)) else 1.0
    except ValueError:
        pw = 1.0
    try:
        pwf = float(wilcoxon(fa_, fb_).pvalue) if np.any(np.array(fa_) != np.array(fb_)) else 1.0
    except ValueError:
        pwf = 1.0
    out = dict(mcnemar=dict(a_only=n10, b_only=n01, p=p), logrank=dict(chi2=z2, p=plr),
               wilcoxon_det_p=pw, wilcoxon_far_p=pwf, seeds_a_better=int(np.sum(np.array(sa) > np.array(sb))),
               seeds_b_better=int(np.sum(np.array(sa) < np.array(sb))))
    out.update(hier_boot(fa, fb, cal))
    return out


PAIRS = [("OCA-M [paper]", "Global T2 [paper]"), ("OCA-M [paper]", "Regime T2 [paper]"), ("Regime T2 [paper]", "Global T2 [paper]"),
         ("OCA-M + EWMA", "Regime T2 + EWMA"), ("OCA-M + EWMA", "Global T2 + EWMA"), ("Regime T2 + EWMA", "Global T2 + EWMA"),
         ("Regime T2 + EWMA", "Global MEWMA"), ("Regime T2 + EWMA", "PCA-MEWMA"), ("Regime T2 + EWMA", "PLS-EWMA"),
         ("Regime T2 + EWMA", "Profile T2 + EWMA"), ("Regime T2 + EWMA", "Conditional autoencoder + EWMA"),
         ("Regime T2 + EWMA", "Global residual T2 + EWMA"), ("Regime MEWMA", "Global MEWMA"),
         ("Regime T2 soft + EWMA", "Regime T2 + EWMA"), ("OCA-M soft + EWMA", "OCA-M + EWMA"),
         ("Regime T2 soft [K=6]", "Regime T2 [paper]"), ("OCA-M soft [K=6]", "OCA-M [paper]"),
         ("Profile T2 + EWMA", "Global T2 + EWMA"), ("OCA-M + EWMA", "Profile T2 + EWMA"),
         ("Profile T2, regime covariance + EWMA", "Profile T2 + EWMA"), ("Profile T2, regime covariance + EWMA", "Regime T2 + EWMA"),
         ("Regime T2 + EWMA", "Global T2 + CUSUM"), ("Regime T2 + EWMA", "Global MCUSUM"), ("Regime T2 + EWMA", "Conditional one-class SVM + EWMA")]
CMP = {}
for a, b in PAIRS:
    if a in MAIN and b in MAIN:
        CMP[f"{a} vs {b}"] = {cal: compare(a, b, cal) for cal in CALS if cal != "C"}
J["CMP"] = CMP

# Kaplan-Meier curves (pooled) for the figure
KM = {}
for fam in ["Global T2 [paper]", "Regime T2 [paper]", "OCA-M [paper]", "Global T2 + EWMA", "Regime T2 + EWMA", "OCA-M + EWMA",
            "Global MEWMA", "PCA-MEWMA", "PLS-EWMA", "Profile T2 + EWMA", "Profile T2, regime covariance + EWMA",
            "Conditional autoencoder + EWMA"]:
    if fam in MAIN:
        KM[fam] = {cal: km_curve(np.concatenate([all_delays(r["EVAL"][fam], cal) for r in R])).tolist() for cal in CALS}
J["KM"] = KM

# ---------------------------------------------------------------- lambda sweep
LS = {}
for lab in R[0]["LSW"]:
    LS[lab] = {str(lam): {cal: dict(det=ms([r["LSW"][lab][lam][cal]["det"] for r in R]),
                                    far=ms([r["LSW"][lab][lam][cal]["far"] for r in R]),
                                    med=ms([r["LSW"][lab][lam][cal]["med"] for r in R])) for cal in "AB"}
               for lam in R[0]["LSW"][lab]}
J["LSW"] = LS

# ---------------------------------------------------------------- K criteria
KC = {}
Ks = list(R[0]["KC"])
choice = dict(bic=[], nll=[], val=[])
for r in R:
    kc = r["KC"]
    choice["bic"].append(min(Ks, key=lambda K: kc[K]["bic"]))
    choice["nll"].append(min(Ks, key=lambda K: kc[K]["heldout_nll"]))
    choice["val"].append(max(Ks, key=lambda K: (kc[K]["val_det"], -kc[K]["val_med"])))
for K in Ks:
    KC[str(K)] = dict(bic=ms([r["KC"][K]["bic"] for r in R]), nll=ms([r["KC"][K]["heldout_nll"] for r in R]),
                      val_det=ms([r["KC"][K]["val_det"] for r in R]), smallest=ms([r["KC"][K]["smallest"] for r in R]),
                      n_fallback=ms([r["KC"][K]["n_fallback"] for r in R]))
J["KC"] = KC
J["K_choice"] = {k: {str(K): v.count(K) for K in sorted(set(v))} for k, v in choice.items()}
J["K_choice_per_seed"] = {str(s): dict(bic=choice["bic"][i], nll=choice["nll"][i], val=choice["val"][i]) for i, s in enumerate(seeds)}

# ---------------------------------------------------------------- localisation
LOC = {}
for lab in R[0]["LOC"]:
    at, at15, per = [], [], {k: [] for k in range(1, 9)}
    for r in R:
        rec = [x for x in r["LOC"][lab] if x[2] >= 0]
        at.append(np.mean([x[3] for x in rec])); at15.append(np.mean([x[4] for x in rec]))
        for k in range(1, 9):
            rk = [x[3] for x in rec if x[0] == k]
            if rk:
                per[k].append(np.mean(rk))
    LOC[lab] = dict(at_alarm=ms(at), plus15=ms(at15), per_fault_at_alarm={k: ms(v) for k, v in per.items()})
J["LOC"] = LOC

# ---------------------------------------------------------------- diagnosis
DG = {}
for key in R[0]["DG"]:
    vals = [np.mean(list(r["DG"][key].values())) for r in R]
    DG[" | ".join(key)] = dict(mean=ms(vals), per_fault={k: ms([r["DG"][key][k] for r in R]) for k in range(1, 9)})
J["DG"] = DG
E2E = {}
for key in R[0]["E2E"]:
    for chain in R[0]["E2E"][key]:
        det, loc, diag, allok = [], [], [], []
        for r in R:
            rec = r["E2E"][key][chain]
            det.append(np.mean([x[1] for x in rec])); loc.append(np.mean([x[1] and x[2] for x in rec]))
            diag.append(np.mean([x[1] and x[3] for x in rec])); allok.append(np.mean([x[1] and x[2] and x[3] for x in rec]))
        E2E[f"{chain} | {' | '.join(key)}"] = dict(detected=ms(det), detected_localised=ms(loc), detected_diagnosed=ms(diag), all_three=ms(allok))
J["E2E"] = E2E

# ---------------------------------------------------------------- coverage gap
COV = {}
for g in R[0]["COV"]:
    COV[str(g)] = {}
    for v in R[0]["COV"][g]:
        COV[str(g)][v] = {m: ms([r["COV"][g][v][m] for r in R]) for m in
                          ["far_cov", "far_gap", "abst_gap", "coverage", "far_gap_monitored", "det", "med", "far_preonset"]}
J["COV"] = COV
cf = sorted(glob.glob(f"{RES}/cov_*.pkl"))
if cf:
    CR = [pickle.load(open(f, "rb")) for f in cf]
    J["COV2"] = {v: {m: ms([r["COV"][v][m] for r in CR]) for m in
                     ["far_cov", "far_gap", "abst_gap", "coverage", "det", "med", "far_preonset", "far_preonset_gap"]}
                 for v in CR[0]["COV"]}
    J["COV2_seeds"] = [r["seed"] for r in CR]
    J["COV2_gap_seed"] = {v: [float(r["COV"][v]["far_gap"]) for r in CR] for v in CR[0]["COV"]}

# ---------------------------------------------------------------- hydraulic instability: exposure vs detection
HY = {}
expo = np.concatenate([[h["vort"] for h in r["HYD"]] for r in R])
cuts = np.quantile(expo, [1 / 3, 2 / 3])
grp = np.digitize(expo, cuts)
for fam in ["Global T2 [paper]", "Regime T2 [paper]", "OCA-M [paper]", "Regime T2 soft [K=6]", "OCA-M soft [K=6]",
            "Regime T2 + EWMA", "OCA-M + EWMA", "Regime T2 soft + EWMA", "OCA-M soft + EWMA", "Profile T2 + EWMA",
            "Conditional autoencoder + EWMA", "Global MEWMA", "Regime MEWMA", "Profile T2, regime covariance + EWMA", "PLS-EWMA",
            "Global T2 + EWMA", "OCA-M + Shewhart", "Profile MEWMA"]:
    if fam not in MAIN:
        continue
    d = np.concatenate([r["EVAL"][fam]["A"]["delays"][3] for r in R])
    dB = np.concatenate([r["EVAL"][fam]["B"]["delays"][3] for r in R])
    HY[fam] = dict(overall=float((d >= 0).mean()), by_tercile=[float((d[grp == g] >= 0).mean()) for g in range(3)],
                   overall_B=float((dB >= 0).mean()), by_tercile_B=[float((dB[grp == g] >= 0).mean()) for g in range(3)])
HY["tercile_cuts"] = cuts.tolist()
HY["tercile_mean_exposure"] = [float(expo[grp == g].mean()) for g in range(3)]
J["HYD"] = HY

# ---------------------------------------------------------------- robustness scenarios
rob = sorted(glob.glob(f"{RES}/robust_*.pkl"))
if rob:
    RB = [pickle.load(open(f, "rb")) for f in rob]
    ROB = {}
    for sc in RB[0]["ROB"]:
        ROB[sc] = {}
        for fam in RB[0]["ROB"][sc]:
            ROB[sc][fam] = {cal: dict(det=ms([summarize(np.concatenate([rb["ROB"][sc][fam][cal]["delays"][k] for k in range(1, 9)]))["det"] for rb in RB]),
                                      med=ms([summarize(np.concatenate([rb["ROB"][sc][fam][cal]["delays"][k] for k in range(1, 9)]))["med"] for rb in RB]),
                                      far=ms([rb["ROB"][sc][fam][cal]["far"] for rb in RB]),
                                      hyd=ms([(rb["ROB"][sc][fam][cal]["delays"][3] >= 0).mean() for rb in RB]))
                             for cal in "AB"}
    J["ROB"] = ROB
    J["ROB_seeds"] = [rb["seed"] for rb in RB]

# full-regeneration scenarios (noise, nonlinear generator)
SC = {}
for tag in ["noise2", "noise4", "nonlinear"]:
    fs = sorted(glob.glob(f"{RES}/main_{tag}_*.pkl"))
    if not fs:
        continue
    RS = [pickle.load(open(f, "rb")) for f in fs]
    SC[tag] = dict(seeds=[r["seed"] for r in RS])
    for fam in RS[0]["EVAL"]:
        SC[tag][fam] = {cal: dict(det=ms([summarize(all_delays(r["EVAL"][fam], cal))["det"] for r in RS]),
                                  med=ms([summarize(all_delays(r["EVAL"][fam], cal))["med"] for r in RS]),
                                  far=ms([r["EVAL"][fam][cal]["far"] for r in RS])) for cal in "AB"}
        SC[tag][fam]["auc"] = ms([r["EVAL"][fam].get("auc", np.nan) for r in RS])
        SC[tag][fam]["hyd_A"] = ms([(r["EVAL"][fam]["A"]["delays"][3] >= 0).mean() for r in RS])
    SC[tag]["COV1"] = {v: {m: ms([r["COV"][1.0][v][m] for r in RS]) for m in ["far_cov", "far_gap", "abst_gap", "det"]} for v in RS[0]["COV"][1.0]}
J["SCEN_FULL"] = SC


# ---------------------------------------------------------------- K sweep on the test set
ks = sorted(glob.glob(f"{RES}/ksweep_*.pkl"))
if ks:
    KR = [pickle.load(open(f, "rb")) for f in ks]
    KSW = {}
    for lab in KR[0]["KS"]:
        KSW[lab] = {str(K): dict(far_A=ms([r["KS"][lab][K]["A"]["far"] for r in KR]), det_A=ms([r["KS"][lab][K]["A"]["det"] for r in KR]),
                                 med_A=ms([r["KS"][lab][K]["A"]["med"] for r in KR]), det_B=ms([r["KS"][lab][K]["B"]["det"] for r in KR]),
                                 med_B=ms([r["KS"][lab][K]["B"]["med"] for r in KR]), auc=ms([r["KS"][lab][K]["auc"] for r in KR]),
                                 far_A_range=[float(min(r["KS"][lab][K]["A"]["far"] for r in KR)), float(max(r["KS"][lab][K]["A"]["far"] for r in KR))],
                                 far_A_q=[float(np.quantile([r["KS"][lab][K]["A"]["far"] for r in KR], q)) for q in (0, 0.25, 0.5, 0.75, 1)],
                                 smallest=ms([r["KS"][lab][K]["smallest"] for r in KR]), n_fallback=ms([r["KS"][lab][K]["n_fallback"] for r in KR]))
                    for K in KR[0]["KS"][lab]}
    J["KSW"] = KSW
    J["KSW_seeds"] = [r["seed"] for r in KR]

json.dump(J, open(OUT, "w"), indent=1, default=float)
print("wrote", OUT)
