"""Experiment: coverage gap, likelihood gate, fallback monitors and short gap campaigns (SYNTHETIC data).

usage: python run_rev_cov.py CACHE_DIR RES_DIR seed1 seed2 ... [--procs N]
Healthy history and calibration restricted to p >= 0.38. Variants: no gate; gate (abstain); gate + global T2
fallback; gate + fixed-limit fallback (the conventional plant alarm); and the history augmented with a short
campaign of n healthy steps below p = 0.38 (no gate). EWMA lambda = 0.3 throughout; limits matched to 1.5 false alarms per 1000 on the covered healthy validation steps.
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
from hydro_synth import FEAT_NAMES                      # noqa: E402

warnings.filterwarnings("ignore")
PG = 0.38
FAR_MATCH = 1.5                    # target false alarms per 1000 healthy validation steps
GATES = [0.5, 1.0, 2.0, 5.0]
NEXTRA = [100, 300]


def run_seed(seed, CACHE, RES):
    out_fn = f"{RES}/cov_{seed}.pkl"
    if os.path.exists(out_fn):
        return out_fn
    D = make_seed(seed, CACHE)
    TR, CAL, HT, FT = D["TR"], D["CAL"], D["HT"], D["FT"]
    cm = CAL["p"] >= PG
    VH, LH = D["VH"], D["LH"]
    CS = {"CAL": CAL, "HT": HT, "VH": VH, "LH": LH}; CS.update({("FT", k): FT[k] for k in range(1, 9)})

    def vpool(E, mask=None):
        """charted healthy validation steps after burn-in in the covered range (optionally also not gated)"""
        out = []
        for n in ("VH", "LH"):
            T = CS[n]["T"]; ok = (np.arange(len(E[n])) % T) >= BURN
            ok &= CS[n]["p"] >= PG
            if mask is not None:
                ok &= ~mask[n]
            out.append(E[n][ok])
        return np.concatenate(out)

    QV = 1 - FAR_MATCH / 1000
    TRc = sub(TR, TR["p"] >= PG)
    log = lambda s: np.log(s + 1e-9)

    def fit(K, basis, TRX, **kw):
        return RegimeModel(K, basis, **kw).fit(TRX["X"], TRX["h"], TRX["p"]).calibrate(CAL["X"][cm], CAL["h"][cm], CAL["p"][cm])

    models = {"Global T2": fit(1, "none", TRc), "Global residual T2": fit(1, "quad", TRc),
              "Profile T2": fit(1, "spline", TRc, n_knots=6, spline_kind="additive"),
              "Regime T2": fit(6, "none", TRc), "OCA-M": fit(6, "lin", TRc)}
    # fixed limit (conventional alarm) fitted on the covered history
    rms_cols = [i for i, n in enumerate(FEAT_NAMES) if n.endswith("logrms")] + [90, 91, 92, 93, 94]
    mu0, sd0 = TRc["X"][:, rms_cols].mean(0), TRc["X"][:, rms_cols].std(0) + 1e-6
    U = {lab: {n: log(m.t2(d["X"], d["h"], d["p"])) for n, d in CS.items()} for lab, m in models.items()}
    U["Fixed limit"] = {n: np.abs((d["X"][:, rms_cols] - mu0) / sd0).max(1) for n, d in CS.items()}
    E = {lab: {n: chart(U[lab][n], CS[n]["sid"], "ewma", lam=0.3) for n in CS} for lab in U}
    thr = {lab: np.quantile(vpool(E[lab]), QV) for lab in U}
    # short campaigns: the first n healthy-history steps below PG are added to the history
    low_idx = np.where(TR["p"] < PG)[0]
    for n_extra in NEXTRA:
        keep = (TR["p"] >= PG); keep[low_idx[:n_extra]] = True
        TRa = sub(TR, keep)
        for lab, (K, basis, kw) in {"Global T2": (1, "none", {}), "Regime T2": (6, "none", dict(minsize=40)),
                                    "OCA-M": (6, "lin", dict(minsize=40))}.items():
            m = fit(K, basis, TRa, **kw); key = f"{lab} + {n_extra} gap steps"
            U[key] = {n: log(m.t2(d["X"], d["h"], d["p"])) for n, d in CS.items()}
            E[key] = {n: chart(U[key][n], CS[n]["sid"], "ewma", lam=0.3) for n in CS}
            thr[key] = np.quantile(vpool(E[key]), QV)

    def summary(AM):
        al, mon = AM["HT"]
        ok = (np.arange(len(al)) % TL) >= BURN
        unseen = HT["p"] < PG
        o = dict(far_cov=float(al[~unseen & ok].mean() * 1000), far_gap=float(al[unseen & ok].mean() * 1000),
                 abst_gap=float(1 - mon[unseen & ok].mean()), coverage=float(mon[ok].mean()))
        dls, fa, nh, fa_g, nh_g = [], 0, 0, 0, 0
        for k in range(1, 9):
            a, _ = AM[("FT", k)]; A = a.reshape(-1, TL); Pp = FT[k]["p"].reshape(-1, TL)
            for i in range(A.shape[0]):
                t0 = FT[k]["t0"][i]; w = A[i, t0:t0 + WIN]
                dls.append(int(np.argmax(w)) if w.any() else -1)
                pre = slice(BURN, t0); fa += A[i, pre].sum(); nh += t0 - BURN
                g = Pp[i, pre] < PG; fa_g += A[i, pre][g].sum(); nh_g += g.sum()
        o.update(summarize(dls)); o["far_preonset"] = 1000 * fa / nh; o["far_preonset_gap"] = 1000 * fa_g / max(nh_g, 1)
        o["delays"] = np.array(dls)
        return o

    OUT = {}
    for lab in U:
        if "gap steps" in lab or lab == "Fixed limit":
            OUT[lab] = summary({n: (E[lab][n] > thr[lab], np.ones(len(CS[n]["h"]), bool)) for n in CS})
    for g in GATES:
        for lab in ["Regime T2", "OCA-M"]:
            m = models[lab]; thr_ll = np.percentile(m.ll_train, g)
            gated = {n: m.loglik_cond(d["h"], d["p"]) < thr_ll for n, d in CS.items()}
            Eh = {n: chart(U[lab][n], CS[n]["sid"], "ewma", lam=0.3, hold=gated[n]) for n in CS}
            th = np.quantile(vpool(Eh, gated), QV)
            own = {n: (Eh[n] > th) & ~gated[n] for n in CS}
            if g == 1.0:
                OUT[lab] = summary({n: (E[lab][n] > thr[lab], np.ones(len(CS[n]["h"]), bool)) for n in CS})
            OUT[f"{lab} + gate {g}"] = summary({n: (own[n], ~gated[n]) for n in CS})
            for fb in ["Global T2", "Fixed limit"]:
                OUT[f"{lab} + gate {g} + {fb} fallback"] = summary(
                    {n: (own[n] | ((E[fb][n] > thr[fb]) & gated[n]), np.ones(len(CS[n]["h"]), bool)) for n in CS})
    for lab in ["Global T2", "Global residual T2", "Profile T2"]:
        OUT[lab] = summary({n: (E[lab][n] > thr[lab], np.ones(len(CS[n]["h"]), bool)) for n in CS})
    pickle.dump(dict(seed=seed, COV=OUT), open(out_fn, "wb"))
    return out_fn


def _job(args):
    seed, CACHE, RES = args
    try:
        t = time.time(); fn = run_seed(seed, CACHE, RES)
        return f"cov seed {seed} done in {time.time() - t:.0f}s -> {fn}"
    except Exception:
        return f"cov seed {seed} FAILED\n" + traceback.format_exc()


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
