"""Experiment: test-set sensitivity to the number of regimes K over seeds (SYNTHETIC data).

usage: python run_rev_ksweep.py CACHE_DIR RES_DIR seed1 seed2 ... [--procs N]
Uses the cached data of each seed; lambda = 0.3, minimum regime size 80, calibrations A and B.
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

warnings.filterwarnings("ignore")
KALL = [1, 2, 3, 4, 6, 8, 10, 12]


def run_seed(seed, CACHE, RES):
    out_fn = f"{RES}/ksweep_{seed}.pkl"
    if os.path.exists(out_fn):
        return out_fn
    D = make_seed(seed, CACHE)
    TR, CAL, HT, FT = D["TR"], D["CAL"], D["HT"], D["FT"]
    sets = {"CAL": CAL, "HT": HT}; sets.update({("FT", k): FT[k] for k in range(1, 9)})
    TESTH = ["HT"] + [("FT", k) for k in range(1, 9)]
    out = {}
    for basis, lab in (("lin", "OCA-M"), ("none", "Regime T2")):
        out[lab] = {}
        for K in KALL:
            m = RegimeModel(K, basis if K > 1 else ("lin" if basis == "lin" else "none"), minsize=80).fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
            U = {n: np.log(m.t2(d["X"], d["h"], d["p"]) + 1e-9) for n, d in sets.items()}
            E = {n: chart(U[n], sets[n]["sid"], "ewma", lam=0.3) for n in sets}
            thrA = np.quantile(E["CAL"], QCAL)
            thrB = np.quantile(healthy_pool([E[n] for n in TESTH], [sets[n] for n in TESTH]), 1 - 1.5 / 1000)
            r = dict(auc=auc_raw(U["HT"], [U[("FT", k)] for k in range(1, 9)], [FT[k]["sev"] for k in range(1, 9)]),
                     smallest=int(min(np.bincount(m.regime(TR["h"], TR["p"]), minlength=K))), n_fallback=int(sum(m.fallback.values())))
            for c, thr in (("A", thrA), ("B", thrB)):
                M = {n: seq_metrics(E[n], thr, sets[n]) for n in TESTH}
                fa = sum(M[n]["fa"].sum() for n in TESTH); nh = sum(M[n]["nh"].sum() for n in TESTH)
                s = summarize(np.concatenate([M[("FT", k)]["delay"] for k in range(1, 9)]))
                r[c] = dict(far=1000 * fa / nh, det=s["det"], med=s["med"])
            out[lab][K] = r
    pickle.dump(dict(seed=seed, KS=out), open(out_fn, "wb"))
    return out_fn


def _job(args):
    seed, CACHE, RES = args
    try:
        t = time.time(); fn = run_seed(seed, CACHE, RES)
        return f"ksweep seed {seed} done in {time.time() - t:.0f}s -> {fn}"
    except Exception:
        return f"ksweep seed {seed} FAILED\n" + traceback.format_exc()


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
