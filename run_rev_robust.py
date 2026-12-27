"""Experiment: robustness of the monitors to fault and schedule scenarios (SYNTHETIC data).

usage: python run_rev_robust.py CACHE_DIR RES_DIR seed1 seed2 ... [--procs N]
Reuses each seed's training and calibration sets and the configurations selected on that seed's
validation set (main_<seed>.pkl), and evaluates them on new test sets: abrupt, fast and slow
degradation, low severity, intermittent and compound faults, and two changed operating schedules.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
import pickle
import warnings
import traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rev_lib import *                                   # noqa: E402,F401,F403
from sklearn.ensemble import IsolationForest            # noqa: E402

warnings.filterwarnings("ignore")
FAR_MATCH = 1.5
SCEN = {"abrupt": dict(ramp=1), "fast": dict(ramp=20), "slow": dict(ramp=150), "lowsev": dict(smax=(0.25, 0.5)),
        "intermittent": dict(mode="intermittent"), "compound": dict(mode="compound"),
        "sched_part": dict(sched=dict(every=30)), "sched_base": dict(sched=dict(every=0, diurnal=0.12))}
ROB_FAMS = ["Global T2 + EWMA", "Global MEWMA", "PCA-MEWMA", "PLS-EWMA", "Global residual T2 + EWMA",
            "Profile T2 + EWMA", "Profile T2, regime covariance + EWMA", "Conditional autoencoder + EWMA", "Regime T2 + EWMA", "Regime T2 + CUSUM",
            "Regime MEWMA", "OCA-M + EWMA", "OCA-M soft + EWMA", "Global T2 [paper]", "Regime T2 [paper]", "OCA-M [paper]"]


def builders(TR, CAL):
    sx = TR["X"].std(0) + 1e-6
    XTR = TR["X"] / sx
    log = lambda s: np.log(s + 1e-9)
    cache = {}

    def rm(K, basis, ms=80, **kw):
        key = (K, basis, ms, tuple(sorted(kw.items())))
        if key not in cache:
            cache[key] = RegimeModel(K, basis, minsize=ms, **kw).fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
        return cache[key]

    def raw(rk):
        p = rk.split("|")
        if p[0] == "gT2":
            m = rm(1, "none"); return lambda d: log(m.t2(d["X"], d["h"], d["p"]))
        if p[0] == "gresT2":
            m = rm(1, "quad"); return lambda d: log(m.t2(d["X"], d["h"], d["p"]))
        if p[0] == "profT2":
            m = rm(1, "spline", n_knots=int(p[1][1:]), spline_kind={"a": "additive", "t": "tensor"}[p[1][0]])
            return lambda d: log(m.t2(d["X"], d["h"], d["p"]))
        if p[0] == "profreg":
            m = rm(int(p[2]), "spline", 80, n_knots=int(p[1][1:]), spline_kind="additive", global_mean=True)
            return lambda d: log(m.t2(d["X"], d["h"], d["p"]))
        if p[0] in ("regT2", "ocam"):
            m = rm(int(p[1]), "none" if p[0] == "regT2" else "lin", int(p[2])); return lambda d: log(m.t2(d["X"], d["h"], d["p"]))
        if p[0] in ("regsoft", "ocamsoft"):
            m = rm(int(p[1]), "none" if p[0] == "regsoft" else "lin", 80); return lambda d: m.soft_nll(d["X"], d["h"], d["p"])
        if p[0] == "cae":
            ae = CondAE(int(p[1]), seed=0).fit(XTR, TR["h"], TR["p"]); return lambda d: log(ae.score(d["X"] / sx, d["h"], d["p"]))
        if p[0] == "pcaSPE":
            pm = PCAModel(float(p[1])).fit(XTR); return lambda d: log(pm.spe(d["X"] / sx))
        raise KeyError(rk)

    def vec(lab):
        p = lab.split("|")
        if p[0] == "g":
            m = rm(1, "none"); return lambda d: m.white(d["X"], d["h"], d["p"])
        if p[0] == "reg":
            m = rm(int(p[1]), "none"); return lambda d: m.white(d["X"], d["h"], d["p"])
        if p[0] == "pca":
            pm = PCAModel(float(p[1])).fit(XTR); return lambda d: pm.white_resid(d["X"] / sx)
        if p[0] == "pls":
            pl = PLSModel(int(p[1])).fit(XTR, TR["h"], TR["p"]); return lambda d: pl.white(d["X"] / sx, d["h"], d["p"])
        if p[0] == "prof":
            m = rm(1, "spline", n_knots=int(p[1][1:]), spline_kind="additive"); return lambda d: m.white(d["X"], d["h"], d["p"])
        raise KeyError(lab)

    return raw, vec


def charted(fn_raw, sets, CAL, kind, par, is_vec):
    out = {}
    if is_vec:
        for n, d in sets.items():
            out[n] = vchart(fn_raw(d), d["sid"], kind, lam=par, k=par)
        return out
    U = {n: fn_raw(d) for n, d in sets.items()}
    if kind == "cusum":
        med = np.median(U["CAL"]); sc = np.std(U["CAL"]) + 1e-9
        return {n: chart((U[n] - med) / sc, sets[n]["sid"], "cusum", k=par) for n in sets}
    lam = 1.0 if kind == "shewhart" else par
    kk = "ewma" if kind in ("ewma", "shewhart") else kind
    return {n: chart(U[n], sets[n]["sid"], kk, lam=lam) for n in sets}


def run_seed(seed, CACHE, RES):
    out_fn = f"{RES}/robust_{seed}.pkl"
    if os.path.exists(out_fn):
        return out_fn
    D = make_seed(seed, CACHE)
    main = pickle.load(open(f"{RES}/main_{seed}.pkl", "rb"))
    TR, CAL = D["TR"], D["CAL"]
    raw, vec = builders(TR, CAL)
    OUT = {}
    for si, (sname, opts) in enumerate(SCEN.items()):
        rng = np.random.default_rng([seed, 100 + si])
        HT = build(rng, 24, TL, sched=opts.get("sched")) if "sched" in opts else D["HT"]
        FT = {k: build(rng, 12, TL, fault=k, **opts) for k in range(1, 9)}
        sets = {"CAL": CAL, "HT": HT}; sets.update({("FT", k): FT[k] for k in range(1, 9)})
        TESTH = ["HT"] + [("FT", k) for k in range(1, 9)]
        res = {}
        for fam in ROB_FAMS:
            key, kind, par = main["EVAL"][fam]["sel"]
            is_vec = kind in ("mewma", "mcusum")
            fn = vec(key) if is_vec else raw(key)
            E = charted(fn, sets, CAL, kind, par, is_vec)
            r = {}
            thrA = np.quantile(E["CAL"], QCAL)
            thrB = np.quantile(healthy_pool([E[n] for n in TESTH], [sets[n] for n in TESTH]), 1 - FAR_MATCH / 1000)
            for lab, thr in (("A", thrA), ("B", thrB)):
                M = {n: seq_metrics(E[n], thr, sets[n]) for n in TESTH}
                fa = sum(M[n]["fa"].sum() for n in TESTH); nh = sum(M[n]["nh"].sum() for n in TESTH)
                r[lab] = dict(far=1000 * fa / nh, delays={k: M[("FT", k)]["delay"] for k in range(1, 9)})
            res[fam] = r
        OUT[sname] = res
    pickle.dump(dict(seed=seed, ROB=OUT), open(out_fn, "wb"))
    return out_fn


def _job(args):
    seed, CACHE, RES = args
    try:
        t = time.time(); fn = run_seed(seed, CACHE, RES)
        return f"robust seed {seed} done in {time.time() - t:.0f}s -> {fn}"
    except Exception:
        return f"robust seed {seed} FAILED\n" + traceback.format_exc()


if __name__ == "__main__":
    args = sys.argv[1:]
    procs = 1
    if "--procs" in args:
        i = args.index("--procs"); procs = int(args[i + 1]); del args[i:i + 2]
    CACHE, RES = args[0], args[1]
    seeds = [int(s) for s in args[2:]]
    if procs == 1:
        for s in seeds:
            print(_job((s, CACHE, RES)), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            for msg in pool.imap_unordered(_job, [(s, CACHE, RES) for s in seeds]):
                print(msg, flush=True)
