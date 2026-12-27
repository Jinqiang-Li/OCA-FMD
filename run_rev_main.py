"""Main benchmark over independent generator seeds (SYNTHETIC data).

usage: python run_rev_main.py CACHE_DIR RES_DIR seed1 seed2 ... [--procs N]
For every seed: data (run_paper2 order + validation/long-healthy/library streams), all monitors
tuned on the validation set, calibrated on the calibration set and evaluated on the test set under
(A) common percentile calibration, (B) matched realised FAR and (C) matched ARL0 (oracle on the healthy test steps); localisation,
end-to-end diagnosis on three fault libraries, coverage gap with a global fallback, lambda sweep,
criteria for K. One pickle per seed.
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
from rev_lib import *                                                     # noqa: E402,F401,F403
from sklearn.ensemble import RandomForestClassifier, IsolationForest     # noqa: E402

warnings.filterwarnings("ignore")
KS = [2, 3, 4, 6, 8, 10, 12]
MS = [40, 80, 160]
EW = [0.1, 0.2, 0.3, 0.5]
CUSK = [0.25, 0.5, 1.0, 1.5]
DEW = [0.1, 0.2, 0.3]
MEW = [0.05, 0.1, 0.2, 0.3]
MCK = [6.0, 9.0, 12.0]
PROFK = [("a", 4), ("a", 6), ("a", 8), ("t", 4)]   # additive (a) or tensor-product (t) spline profiles, knots per axis
SPK = {"a": "additive", "t": "tensor"}
VAL_FAR = [1.0, 2.0, 4.0]          # validation operating points (false alarms per 1000 healthy steps)
FAR_MATCH = 1.5                    # matched realised FAR on the test set (per 1000)
EV_MATCH = 1.0                     # matched event rate on the healthy test steps (ARL0 = 1000 steps)


def vortex(h, p):
    return np.exp(-((p - 0.42) / 0.11) ** 2) * (1.15 - 0.6 * (h - 0.78) / 0.34)


def run_seed(seed, CACHE, RES, tag="base", noise=1.0, params=None):
    out_fn = f"{RES}/main_{seed}.pkl" if tag == "base" else f"{RES}/main_{tag}_{seed}.pkl"
    if os.path.exists(out_fn):
        return out_fn
    t_start = time.time()
    D = make_seed(seed, CACHE, noise=noise, params=params, tag=tag)
    TR, CAL, HT, FT, VH, VF, LH = D["TR"], D["CAL"], D["HT"], D["FT"], D["VH"], D["VF"], D["LH"]
    SETS = {"CAL": CAL, "HT": HT, "VH": VH, "LH": LH}
    SETS.update({("FT", k): FT[k] for k in range(1, 9)})
    SETS.update({("VF", k): VF[k] for k in range(1, 9)})
    VALK = ["VH"] + [("VF", k) for k in range(1, 9)]
    sx = TR["X"].std(0) + 1e-6
    Xs = {n: d["X"] / sx for n, d in SETS.items()}
    XTR = TR["X"] / sx
    log = lambda s: np.log(s + 1e-9)
    RAW = {}            # raw per-step scalar statistics, name -> {set: array}
    MODELS = {}

    def add_raw(name, fn):
        RAW[name] = {n: fn(n, d) for n, d in SETS.items()}

    # ---------------- scalar base statistics
    rms_cols = [i for i, n in enumerate(FEAT_NAMES) if n.endswith("logrms")] + [90, 91, 92, 93, 94]
    mu0, sd0 = TR["X"][:, rms_cols].mean(0), TR["X"][:, rms_cols].std(0) + 1e-6
    add_raw("fixed", lambda n, d: np.abs((d["X"][:, rms_cols] - mu0) / sd0).max(1))

    def regime_model(K, basis, ms=80, **kw):
        key = (K, basis, ms, tuple(sorted(kw.items())))
        if key not in MODELS:
            MODELS[key] = RegimeModel(K, basis, minsize=ms, **kw).fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
        return MODELS[key]

    m = regime_model(1, "none"); add_raw("gT2", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
    m = regime_model(1, "quad"); add_raw("gresT2", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
    for kd, nk in PROFK:
        m = regime_model(1, "spline", n_knots=nk, spline_kind=SPK[kd]); add_raw(f"profT2|{kd}{nk}", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
    for nk in [4, 6]:
        for K in [4, 6, 8]:
            m = regime_model(K, "spline", 80, n_knots=nk, spline_kind="additive", global_mean=True)
            add_raw(f"profreg|a{nk}|{K}", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
    PCAS = {}
    for v in [0.8, 0.9, 0.95]:
        pm = PCAModel(v).fit(XTR); PCAS[v] = pm
        add_raw(f"pcaT2|{v}", lambda n, d, pm=pm: log(pm.t2(Xs[n])))
        add_raw(f"pcaSPE|{v}", lambda n, d, pm=pm: log(pm.spe(Xs[n])))
    iso = IsolationForest(n_estimators=150, random_state=0).fit(XTR)
    add_raw("iso", lambda n, d: -iso.score_samples(Xs[n]))
    ciso = IsolationForest(n_estimators=150, random_state=0).fit(np.column_stack([XTR, 2 * cond(TR["h"], TR["p"])]))
    add_raw("ciso", lambda n, d: -ciso.score_samples(np.column_stack([Xs[n], 2 * cond(d["h"], d["p"])])))
    for b in [8, 16, 32]:
        ae = CondAE(b, seed=0).fit(XTR, TR["h"], TR["p"])
        add_raw(f"cae|{b}", lambda n, d, ae=ae: log(ae.score(Xs[n], d["h"], d["p"])))
    for nu in [0.01, 0.05]:
        oc = CondOCSVM(nu).fit(XTR, TR["h"], TR["p"])
        add_raw(f"cocsvm|{nu}", lambda n, d, oc=oc: oc.score(Xs[n], d["h"], d["p"]))
    for K in KS:
        for ms in MS:
            m = regime_model(K, "none", ms); add_raw(f"regT2|{K}|{ms}", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
            m = regime_model(K, "lin", ms); add_raw(f"ocam|{K}|{ms}", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
        m = regime_model(K, "none", 80); add_raw(f"regsoft|{K}", lambda n, d, m=m: m.soft_nll(d["X"], d["h"], d["p"]))
        m = regime_model(K, "lin", 80); add_raw(f"ocamsoft|{K}", lambda n, d, m=m: m.soft_nll(d["X"], d["h"], d["p"]))
    m = regime_model(6, "lin", 80, norm=False); add_raw("ocam_nonorm|6", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
    m = regime_model(6, "lin", 80, cov_regime=False); add_raw("ocam_pooled|6", lambda n, d, m=m: log(m.t2(d["X"], d["h"], d["p"])))
    t_raw = time.time() - t_start

    # ---------------- chart helpers
    def charted(u_by_set, kind, par, keys=None):
        keys = list(SETS) if keys is None else keys
        if kind == "cusum":
            base = u_by_set["CAL"]; med = np.median(base); sc = np.std(base) + 1e-9
            return {n: chart((u_by_set[n] - med) / sc, SETS[n]["sid"], "cusum", k=par) for n in keys}
        lam = 1.0 if kind == "shewhart" else par
        kk = "ewma" if kind in ("ewma", "shewhart") else kind
        return {n: chart(u_by_set[n], SETS[n]["sid"], kk, lam=lam) for n in keys}

    def val_obj(E):
        pool = healthy_pool([E[n] for n in VALK], [SETS[n] for n in VALK])
        dets, meds = [], []
        for f in VAL_FAR:
            thr = np.quantile(pool, 1 - f / 1000)
            d = np.concatenate([seq_metrics(E[("VF", k)], thr, VF[k])["delay"] for k in range(1, 9)])
            s = summarize(d); dets.append(s["det"]); meds.append(s["med"])
        return float(np.mean(dets)), float(np.mean(meds))

    FAM = {}            # family -> dict(sel=..., E=charted all sets, raw=raw key or None)

    def consider(fam, E_val, spec, full_fn, raw_key=None):
        o = val_obj(E_val)
        cur = FAM.get(fam)
        if cur is None or (o[0] > cur["obj"][0] + 1e-12) or (abs(o[0] - cur["obj"][0]) <= 1e-12 and o[1] < cur["obj"][1]):
            FAM[fam] = dict(obj=o, sel=spec, full_fn=full_fn, raw=raw_key)

    def scalar_family(fam, raw_keys, kind, grid):
        for rk in raw_keys:
            for par in grid:
                Ev = charted(RAW[rk], kind, par, VALK)
                consider(fam, Ev, (rk, kind, par), (lambda rk=rk, par=par: charted(RAW[rk], kind, par)), rk)

    def vector_family(fam, models, kind, grid):
        """models: list of (label, fn(set_name, data) -> whitened residual matrix)."""
        for lab, wf in models:
            Wv = {n: wf(n, SETS[n]) for n in SETS}
            for par in grid:
                Ev = {n: vchart(Wv[n], SETS[n]["sid"], kind, lam=par, k=par) for n in VALK}
                full = {n: vchart(Wv[n], SETS[n]["sid"], kind, lam=par, k=par) for n in SETS}
                consider(fam, Ev, (lab, kind, par), (lambda full=full: full), None)
            del Wv

    # ---------------- method families (each tuned on the validation set)
    scalar_family("Fixed limit + EWMA", ["fixed"], "ewma", EW)
    scalar_family("Global T2 + Shewhart", ["gT2"], "shewhart", [1.0])
    scalar_family("Global T2 + EWMA", ["gT2"], "ewma", EW)
    scalar_family("Global T2 + CUSUM", ["gT2"], "cusum", CUSK)
    scalar_family("Global T2 + DEWMA", ["gT2"], "dewma", DEW)
    g1 = regime_model(1, "none")
    vector_family("Global MEWMA", [("g", lambda n, d: g1.white(d["X"], d["h"], d["p"]))], "mewma", MEW)
    vector_family("Global MCUSUM", [("g", lambda n, d: g1.white(d["X"], d["h"], d["p"]))], "mcusum", MCK)
    scalar_family("PCA-T2 + EWMA", [f"pcaT2|{v}" for v in PCAS], "ewma", EW)
    scalar_family("PCA-SPE + EWMA", [f"pcaSPE|{v}" for v in PCAS], "ewma", EW)
    vector_family("PCA-MEWMA", [(f"pca|{v}", (lambda n, d, pm=pm: pm.white_resid(Xs[n]))) for v, pm in PCAS.items()], "mewma", MEW)
    PLSM = {nc: PLSModel(nc).fit(XTR, TR["h"], TR["p"]) for nc in [2, 4, 5]}
    vector_family("PLS-EWMA", [(f"pls|{nc}", (lambda n, d, pl=pl: pl.white(Xs[n], d["h"], d["p"]))) for nc, pl in PLSM.items()], "mewma", MEW)
    scalar_family("Global residual T2 + EWMA", ["gresT2"], "ewma", EW)
    prof = [f"profT2|{kd}{nk}" for kd, nk in PROFK]
    scalar_family("Profile T2 + Shewhart", prof, "shewhart", [1.0])
    scalar_family("Profile T2 + EWMA", prof, "ewma", EW)
    scalar_family("Profile T2 + CUSUM", prof, "cusum", CUSK)
    vector_family("Profile MEWMA", [(f"prof|a{nk}", (lambda n, d, m=regime_model(1, "spline", n_knots=nk, spline_kind="additive"): m.white(d["X"], d["h"], d["p"]))) for nk in [4, 6, 8]], "mewma", MEW)
    scalar_family("Profile T2, regime covariance + EWMA", [f"profreg|a{nk}|{K}" for nk in [4, 6] for K in [4, 6, 8]], "ewma", EW)
    scalar_family("Isolation forest + EWMA", ["iso"], "ewma", EW)
    scalar_family("Conditional isolation forest + EWMA", ["ciso"], "ewma", EW)
    scalar_family("Conditional autoencoder + EWMA", [f"cae|{b}" for b in [8, 16, 32]], "ewma", EW)
    scalar_family("Conditional one-class SVM + EWMA", [f"cocsvm|{nu}" for nu in [0.01, 0.05]], "ewma", EW)
    rk_reg = [f"regT2|{K}|{ms}" for K in KS for ms in MS]
    rk_oca = [f"ocam|{K}|{ms}" for K in KS for ms in MS]
    scalar_family("Regime T2 + Shewhart", rk_reg, "shewhart", [1.0])
    scalar_family("Regime T2 + EWMA", rk_reg, "ewma", EW)
    scalar_family("Regime T2 + CUSUM", rk_reg, "cusum", CUSK)
    scalar_family("Regime T2 + DEWMA", rk_reg, "dewma", DEW)
    vector_family("Regime MEWMA", [(f"reg|{K}", (lambda n, d, m=regime_model(K, "none"): m.white(d["X"], d["h"], d["p"]))) for K in KS], "mewma", MEW)
    vector_family("Regime MCUSUM", [(f"reg|{K}", (lambda n, d, m=regime_model(K, "none"): m.white(d["X"], d["h"], d["p"]))) for K in KS], "mcusum", MCK)
    scalar_family("Regime T2 soft + EWMA", [f"regsoft|{K}" for K in KS], "ewma", EW)
    scalar_family("OCA-M + Shewhart", rk_oca, "shewhart", [1.0])
    scalar_family("OCA-M + EWMA", rk_oca, "ewma", EW)
    scalar_family("OCA-M + CUSUM", rk_oca, "cusum", CUSK)
    scalar_family("OCA-M soft + EWMA", [f"ocamsoft|{K}" for K in KS], "ewma", EW)
    # reference configurations, not tuned (K = 6, lambda = 0.3, minimum regime size 80)
    PAPER = {"Fixed limit [paper]": "fixed", "Global T2 [paper]": "gT2", "Global PCA-SPE [paper]": "pcaSPE|0.9",
             "Isolation forest [paper]": "iso", "Global residual T2 [paper]": "gresT2", "Regime T2 [paper]": "regT2|6|80",
             "OCA-M [paper]": "ocam|6|80", "OCA-M w/o normalisation [paper]": "ocam_nonorm|6",
             "OCA-M pooled covariance [paper]": "ocam_pooled|6", "Regime T2 soft [K=6]": "regsoft|6", "OCA-M soft [K=6]": "ocamsoft|6"}
    for fam, rk in PAPER.items():
        FAM[fam] = dict(obj=val_obj(charted(RAW[rk], "ewma", 0.3, VALK)), sel=(rk, "ewma", 0.3),
                        full_fn=(lambda rk=rk: charted(RAW[rk], "ewma", 0.3)), raw=rk)
    FAM["OCA-M no EWMA [paper]"] = dict(obj=val_obj(charted(RAW["ocam|6|80"], "shewhart", 1.0, VALK)), sel=("ocam|6|80", "shewhart", 1.0),
                                        full_fn=(lambda: charted(RAW["ocam|6|80"], "shewhart", 1.0)), raw="ocam|6|80")
    FAM["Global T2 no EWMA [paper]"] = dict(obj=val_obj(charted(RAW["gT2"], "shewhart", 1.0, VALK)), sel=("gT2", "shewhart", 1.0),
                                            full_fn=(lambda: charted(RAW["gT2"], "shewhart", 1.0)), raw="gT2")
    t_tune = time.time() - t_start

    # ---------------- test evaluation of every family
    FTK = [("FT", k) for k in range(1, 9)]
    TESTH = ["HT"] + FTK

    def evaluate(E, raw_key):
        r = {}
        thrA = np.quantile(E["CAL"], QCAL)
        pool_test = healthy_pool([E[n] for n in TESTH], [SETS[n] for n in TESTH])
        thrB = np.quantile(pool_test, 1 - FAR_MATCH / 1000)
        # (D) realisable matched FAR: the same target rate, set on the healthy validation stream (VH + LH)
        pool_val = healthy_pool([E["VH"], E["LH"]], [SETS["VH"], SETS["LH"]])
        thrD = np.quantile(pool_val, 1 - FAR_MATCH / 1000)
        # (C) matched ARL0: oracle limit on the healthy test steps, the lowest limit (scanning downwards) before
        # merged alarm events first exceed EV_MATCH per 1000 steps (event counts need not be monotone in the limit)
        def evrate(c):
            ev = nh = 0
            for n in TESTH:
                mm = seq_metrics(E[n], c, SETS[n]); ev += mm["ev"].sum(); nh += mm["nh"].sum()
            return 1000 * ev / nh

        thrC = pool_test.max() + 1e-9
        for qq in 1 - np.geomspace(1e-5, 0.1, 160):
            c = np.quantile(pool_test, qq)
            if evrate(c) > EV_MATCH:
                break
            thrC = c
        for lab, thr in (("A", thrA), ("B", thrB), ("C", thrC), ("D", thrD)):
            M = {n: seq_metrics(E[n], thr, SETS[n]) for n in TESTH + ["LH"]}
            fa = sum(M[n]["fa"].sum() for n in TESTH); nh = sum(M[n]["nh"].sum() for n in TESTH)
            ev = sum(M[n]["ev"].sum() for n in TESTH)
            evL = M["LH"]["ev"].sum(); nhL = M["LH"]["nh"].sum()
            fa_seq = np.r_[M["HT"]["fa"], np.concatenate([M[n]["fa"] for n in FTK])]
            nh_seq = np.r_[M["HT"]["nh"], np.concatenate([M[n]["nh"] for n in FTK])]
            ev_seq = np.r_[M["HT"]["ev"], np.concatenate([M[n]["ev"] for n in FTK])]
            r[lab] = dict(thr=float(thr), far=1000 * fa / nh, evr=1000 * ev / nh,
                          arl0=float(nh / max(ev, 1)), arl0_censored=bool(ev == 0),
                          arl0_long=float(nhL / max(evL, 1)),
                          delays={k: M[("FT", k)]["delay"] for k in range(1, 9)},
                          fa_seq=fa_seq, nh_seq=nh_seq, ev_seq=ev_seq)
        if raw_key is not None:
            u = RAW[raw_key]
            r["auc"] = auc_raw(u["HT"], [u[n] for n in FTK], [SETS[n]["sev"] for n in FTK])
        return r

    EVAL = {}
    for fam, f in FAM.items():
        E = f["full_fn"]()
        EVAL[fam] = dict(sel=f["sel"], val=f["obj"], **evaluate(E, f["raw"]))
        if fam in ("OCA-M [paper]", "Global T2 [paper]", "Regime T2 [paper]", "OCA-M + EWMA", "Regime T2 + EWMA",
                   "Global T2 + EWMA", "Regime T2 soft [K=6]", "OCA-M soft [K=6]"):
            EVAL[fam]["E_FT3"] = E[("FT", 3)].astype(np.float32)
    t_eval = time.time() - t_start

    # ---------------- lambda sweep with fixed configurations (R2.4)
    LSW = {}
    for lab, rk in [("Fixed limit", "fixed"), ("Global T2", "gT2"), ("Global PCA-SPE", "pcaSPE|0.9"), ("Isolation forest", "iso"),
                    ("Global residual T2", "gresT2"), ("Profile T2", "profT2|a6"), ("Conditional autoencoder", "cae|16"),
                    ("Regime T2", "regT2|6|80"), ("OCA-M", "ocam|6|80")]:
        LSW[lab] = {}
        for lam in [0.1, 0.2, 0.3, 0.5, 1.0]:
            E = charted(RAW[rk], "ewma", lam)
            rr = evaluate(E, None)
            LSW[lab][lam] = {c: dict(far=rr[c]["far"], **summarize(np.concatenate(list(rr[c]["delays"].values())))) for c in "AB"}

    # ---------------- criteria for K (R2.2)
    KC = {}
    C_tr = cond(TR["h"], TR["p"])
    for K in [1] + KS:
        bic = GaussianMixture(K, covariance_type="full", random_state=0, n_init=3).fit(C_tr).bic(C_tr) if K > 1 else \
            GaussianMixture(1, covariance_type="full", random_state=0).fit(C_tr).bic(C_tr)
        m = regime_model(K, "lin", 80) if K > 1 else regime_model(1, "lin", 80)
        nll = m.heldout_nll(CAL["X"], CAL["h"], CAL["p"])
        rk = f"ocam|{K}|80" if K > 1 else None
        if rk is None:
            RAW["ocam|1|80"] = {n: log(m.t2(d["X"], d["h"], d["p"])) for n, d in SETS.items()}; rk = "ocam|1|80"
        vo = val_obj(charted(RAW[rk], "ewma", 0.3, VALK))
        KC[K] = dict(bic=float(bic), heldout_nll=nll, val_det=vo[0], val_med=vo[1],
                     smallest=int(min(np.bincount(m.regime(TR["h"], TR["p"]), minlength=K))),
                     n_fallback=int(sum(m.fallback.values())))

    # ---------------- localisation at alarm time (causal) and 15 steps later
    BL = blocks()
    grp_cols = {g: BL[f"{g}-ac"] + BL[f"{g}-vib"] for g in GROUPS}
    grp_cols["GEN"] = grp_cols["GEN"] + [90]; grp_cols["BRG"] = grp_cols["BRG"] + [91]; grp_cols["TRF"] = grp_cols["TRF"] + [92]
    grp_cols["BOLT"] = [93, 94]
    GN = list(grp_cols)

    def contrib(mdl, d):
        R, r = mdl.resid(d["X"], d["h"], d["p"]); C = np.zeros((len(R), len(GN)))
        for k in range(mdl.K):
            mm = r == k
            if not mm.any():
                continue
            Z = R[mm] @ mdl.P_[k] * R[mm]
            for j, g in enumerate(GN):
                C[mm, j] = Z[:, grp_cols[g]].sum(1)
        return C

    LOCM = {"Global T2": (regime_model(1, "none"), "gT2"), "Global residual T2": (regime_model(1, "quad"), "gresT2"),
            "Profile T2": (regime_model(1, "spline", n_knots=6, spline_kind="additive"), "profT2|a6"), "Regime T2": (regime_model(6, "none"), "regT2|6|80"),
            "OCA-M": (regime_model(6, "lin"), "ocam|6|80")}
    LOC = {}
    ALARM = {}
    for lab, (mdl, rk) in LOCM.items():
        mu = np.maximum(contrib(mdl, CAL).mean(0), 1e-3)
        E = charted(RAW[rk], "ewma", 0.3)
        # realisable limit (calibration D): matched FAR on the healthy validation stream
        thr = np.quantile(healthy_pool([E["VH"], E["LH"]], [SETS["VH"], SETS["LH"]]), 1 - FAR_MATCH / 1000)
        rec = []
        for k in range(1, 9):
            d = FT[k]; e = E[("FT", k)].reshape(-1, TL); C = contrib(mdl, d).reshape(-1, TL, len(GN)) / mu
            for i in range(e.shape[0]):
                t0 = d["t0"][i]; al = np.where(e[i, t0:t0 + WIN] > thr)[0]
                if len(al) == 0:
                    rec.append((k, i, -1, False, False)); continue
                ta = t0 + al[0]; tb = min(ta + 15, TL - 1)
                rec.append((k, i, int(al[0]), GN[int(np.argmax(C[i, ta]))] in FAULT_GROUP[k],
                            GN[int(np.argmax(C[i, tb]))] in FAULT_GROUP[k]))
        LOC[lab] = rec
        ALARM[lab] = {(k, i): (dl, h0) for (k, i, dl, h0, _) in rec}

    # ---------------- diagnosis: step level and end-to-end, three libraries
    mg = regime_model(1, "quad"); mo = regime_model(6, "lin")
    FEATS = {"Raw features RF": lambda X, h, p: np.column_stack([X, h, p]),
             "Global residual RF": lambda X, h, p: np.column_stack([mg.resid(X, h, p)[0], h, p]),
             "Regime residual RF": lambda X, h, p: np.column_stack([mo.resid(X, h, p)[0], h, p, np.eye(6)[mo.regime(h, p)]])}
    DG, E2E = {}, {}
    for libname in (["LIB", "LIB2", "LIBM"] if tag == "base" else ["LIB"]):
        L = D[libname]
        for fname, ff in FEATS.items():
            rf = RandomForestClassifier(200, n_jobs=1, random_state=0).fit(ff(L["X"], L["h"], L["p"]), L["y"])
            step = {}
            seqrec = {}
            for k in range(1, 9):
                d = FT[k]; mask = d["sev"] >= 0.5
                step[k] = float((rf.predict(ff(d["X"][mask], d["h"][mask], d["p"][mask])) == k).mean())
                P = rf.predict(ff(d["X"], d["h"], d["p"])).reshape(-1, TL)
                for chain in ("OCA-M", "Global T2"):
                    for i in range(P.shape[0]):
                        dl, lhit = ALARM[chain][(k, i)]
                        if dl < 0:
                            seqrec.setdefault(chain, []).append((k, False, False, False)); continue
                        ta = d["t0"][i] + dl
                        votes = P[i, ta:min(ta + 10, TL)]
                        diag_ok = np.bincount(votes, minlength=9).argmax() == k
                        seqrec.setdefault(chain, []).append((k, True, bool(lhit), bool(diag_ok)))
            DG[(libname, fname)] = step
            E2E[(libname, fname)] = seqrec

    # ---------------- coverage gap with gate and global fallback (R2.3, R4)
    PG = 0.38
    TRc = sub(TR, TR["p"] >= PG); CALc_mask = CAL["p"] >= PG
    cov_models = {"Global T2": RegimeModel(1, "none"), "Global residual T2": RegimeModel(1, "quad"),
                  "Profile T2": RegimeModel(1, "spline", n_knots=6, spline_kind="additive"), "Regime T2": RegimeModel(6, "none"),
                  "OCA-M": RegimeModel(6, "lin")}
    for mm in cov_models.values():
        mm.fit(TRc["X"], TRc["h"], TRc["p"]).calibrate(CAL["X"][CALc_mask], CAL["h"][CALc_mask], CAL["p"][CALc_mask])
    CS = {"CAL": CAL, "HT": HT}; CS.update({("FT", k): FT[k] for k in range(1, 9)})
    U = {lab: {n: log(mm.t2(d["X"], d["h"], d["p"])) for n, d in CS.items()} for lab, mm in cov_models.items()}
    COV = {}
    for gate_pct in [0.5, 1.0, 2.0, 5.0]:
        res_g = {}
        for lab, mm in cov_models.items():
            gated = {n: np.zeros(len(d["h"]), bool) for n, d in CS.items()}
            if mm.K > 1:
                thr_ll = np.percentile(mm.ll_train, gate_pct)
                gated = {n: mm.loglik_cond(d["h"], d["p"]) < thr_ll for n, d in CS.items()}
            Eplain = {n: chart(U[lab][n], CS[n]["sid"], "ewma", lam=0.3) for n in CS}
            Ehold = {n: chart(U[lab][n], CS[n]["sid"], "ewma", lam=0.3, hold=gated[n]) for n in CS}
            res_g[lab] = dict(gated=gated, Eplain=Eplain, Ehold=Ehold,
                              thr_plain=np.quantile(Eplain["CAL"][CALc_mask], QCAL),
                              thr_hold=np.quantile(Ehold["CAL"][CALc_mask & ~gated["CAL"]], QCAL) if (CALc_mask & ~gated["CAL"]).any() else np.inf)
        gl = res_g["Global T2"]
        variants = {}
        for lab in cov_models:
            r = res_g[lab]
            variants[lab] = {n: (r["Eplain"][n] > r["thr_plain"], np.ones(len(CS[n]["h"]), bool)) for n in CS}
            if cov_models[lab].K > 1:
                variants[lab + " + gate"] = {n: ((r["Ehold"][n] > r["thr_hold"]) & ~r["gated"][n], ~r["gated"][n]) for n in CS}
                variants[lab + " + gate + global fallback"] = {
                    n: (((r["Ehold"][n] > r["thr_hold"]) & ~r["gated"][n]) | ((gl["Eplain"][n] > gl["thr_plain"]) & r["gated"][n]),
                        np.ones(len(CS[n]["h"]), bool)) for n in CS}
        out = {}
        for vname, AM in variants.items():
            al, mon = AM["HT"]
            ok = (np.arange(len(al)) % TL) >= BURN
            unseen = HT["p"] < PG
            o = dict(far_cov=float(al[~unseen & ok].mean() * 1000), far_gap=float(al[unseen & ok].mean() * 1000),
                     abst_gap=float(1 - mon[unseen & ok].mean()), coverage=float(mon[ok].mean()),
                     far_gap_monitored=float(al[unseen & ok & mon].mean() * 1000) if (unseen & ok & mon).sum() else float("nan"),
                     n_cov=int((~unseen & ok).sum()), n_gap=int((unseen & ok).sum()))
            dls, fa, nh = [], 0, 0
            for k in range(1, 9):
                a, _ = AM[("FT", k)]; A = a.reshape(-1, TL)
                for i in range(A.shape[0]):
                    t0 = FT[k]["t0"][i]; w = A[i, t0:t0 + WIN]
                    dls.append(int(np.argmax(w)) if w.any() else -1)
                    fa += A[i, BURN:t0].sum(); nh += t0 - BURN
            o.update(summarize(dls)); o["far_preonset"] = 1000 * fa / nh
            o["delays"] = np.array(dls)
            out[vname] = o
        COV[gate_pct] = out

    # ---------------- hydraulic instability: exposure to the vortex zone after onset
    HYD = []
    d = FT[3]
    for i in range(len(d["t0"])):
        t0 = d["t0"][i]; sl = slice(i * TL + t0, i * TL + min(t0 + WIN, TL))
        HYD.append(dict(vort=float(vortex(d["h"][sl], d["p"][sl]).mean()), partload=float((d["p"][sl] < 0.5).mean()),
                        smax=float(d["sev"][i * TL:(i + 1) * TL].max())))

    res = dict(seed=seed, EVAL=EVAL, LSW=LSW, KC=KC, LOC=LOC, DG=DG, E2E=E2E, COV=COV, HYD=HYD,
               LIBM_gain=D.get("LIBM_gain"), tag=tag, timing=dict(raw=t_raw, tune=t_tune, eval=t_eval, total=time.time() - t_start))
    pickle.dump(res, open(out_fn, "wb"))
    return out_fn


def _job(args):
    seed, CACHE, RES, tag, noise, params = args
    try:
        t = time.time(); fn = run_seed(seed, CACHE, RES, tag, noise, params)
        return f"seed {seed} done in {time.time() - t:.0f}s -> {fn}"
    except Exception:
        return f"seed {seed} FAILED\n" + traceback.format_exc()


if __name__ == "__main__":
    args = sys.argv[1:]
    procs, tag, noise, params = 1, "base", 1.0, None
    if "--procs" in args:
        i = args.index("--procs"); procs = int(args[i + 1]); del args[i:i + 2]
    if "--noise" in args:
        i = args.index("--noise"); noise = float(args[i + 1]); del args[i:i + 2]; tag = f"noise{noise:g}"
    if "--nonlinear" in args:
        args.remove("--nonlinear"); params = dict(variant="nonlinear"); tag = "nonlinear"
    CACHE, RES = args[0], args[1]
    seeds = [int(s) for s in args[2:]]
    os.makedirs(CACHE, exist_ok=True); os.makedirs(RES, exist_ok=True)
    if procs == 1:
        for s in seeds:
            print(_job((s, CACHE, RES, tag, noise, params)), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            for msg in pool.imap_unordered(_job, [(s, CACHE, RES, tag, noise, params) for s in seeds]):
                print(msg, flush=True)
