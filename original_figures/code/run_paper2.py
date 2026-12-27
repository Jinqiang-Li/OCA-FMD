"""Operating-condition-aware monitoring and diagnosis, single seed (SYNTHETIC data); data for Figures 2-5 and 8."""
import os as _os
BASE = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # package root
import numpy as np, json, os, time, warnings, pickle
from sklearn.mixture import GaussianMixture
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from common import *
warnings.filterwarnings("ignore")
QUICK = os.environ.get("QUICK") == "1"
OUT = BASE + "/results"; os.makedirs(OUT, exist_ok=True)
NTR, LTR, NCAL, LCAL = (5, 800, 4, 400) if not QUICK else (2, 400, 2, 300)
NHT, NFS = (24, 12) if not QUICK else (4, 3)
TL, R_RAMP, WIN = 240, 70, 110
LAM, QCAL = 0.3, 0.995

def seqs(n, Tn, rng, fault=0):
    H, P, Y, S, I, K = [], [], [], [], [], []
    for i in range(n):
        h, p = schedule(Tn, rng)
        y = np.zeros(Tn, int); sev = np.zeros(Tn); t0 = -1
        if fault:
            t0 = int(rng.integers(80, 131)); smax = rng.uniform(0.5, 1.0)
            t = np.arange(Tn); sev = np.where(t >= t0, smax * np.minimum(1, (t - t0 + 1) / R_RAMP), 0.0)
            y = np.where(t >= t0, fault, 0)
        H.append(h); P.append(p); Y.append(y); S.append(sev); I.append(np.full(Tn, i)); K.append(t0)
    return [np.concatenate(a) for a in (H, P, Y, S, I)] + [K]

def build(rng, n, Tn, fault=0):
    h, p, y, sev, sid, t0 = seqs(n, Tn, rng, fault)
    X = synth_in_chunks(h, p, y, sev, rng)
    return dict(X=X, h=h, p=p, y=y, sev=sev, sid=sid, t0=np.array(t0), T=Tn)

class OCA:
    """Operating-condition-aware baseline: GMM regimes on (h,p) + per-regime (local) regression + per-regime shrinkage covariance."""
    def __init__(self, K=6, basis="lin", cov_regime=True, seed=0, norm=True):
        self.K, self.basis, self.cov_regime, self.seed, self.norm = K, basis, cov_regime, seed, norm
    def phi(self, h, p):
        if self.basis == "none": return np.ones((len(h), 1))
        if self.basis == "lin": return np.column_stack([np.ones_like(h), h, p])
        return poly2(h, p)
    def cond(self, h, p):
        return np.column_stack([(h - 0.95) / 0.1, (p - 0.6) / 0.2])
    def fit(self, X, h, p):
        self.sx = X.std(0) + 1e-6
        Xs = X / self.sx
        C = self.cond(h, p)
        if self.K > 1:
            self.gmm = GaussianMixture(self.K, covariance_type="full", random_state=self.seed, n_init=3).fit(C)
            r = self.gmm.predict(C)
            self.ll_thr = np.percentile(self.gmm.score_samples(C), 1)
        else:
            r = np.zeros(len(h), int); self.ll_thr = -np.inf
        self.B, self.P_ = {}, {}
        Phi = self.phi(h, p)
        def fitreg(idx):
            A = Phi[idx].T @ Phi[idx] + 1e-3 * np.eye(Phi.shape[1])
            B = np.linalg.solve(A, Phi[idx].T @ Xs[idx])
            R = Xs[idx] - Phi[idx] @ B
            return B, LedoitWolf().fit(R).precision_
        Bg, Pg = fitreg(np.arange(len(h)))
        for k in range(self.K):
            idx = np.where(r == k)[0]
            if len(idx) >= 80:
                B, Pk = fitreg(idx)
                self.B[k] = B; self.P_[k] = Pk if self.cov_regime else Pg
            else:
                self.B[k] = Bg; self.P_[k] = Pg
        self.Bg, self.Pg = Bg, Pg
        self.q = {k: 1.0 for k in range(self.K)}
        return self
    def regime(self, h, p):
        return self.gmm.predict(self.cond(h, p)) if self.K > 1 else np.zeros(len(h), int)
    def resid(self, X, h, p):
        Xs = X / self.sx; Phi = self.phi(h, p); r = self.regime(h, p)
        R = np.zeros_like(Xs)
        for k in range(self.K):
            m = r == k
            if m.any(): R[m] = Xs[m] - Phi[m] @ self.B[k]
        return R, r
    def t2(self, X, h, p, raw=False):
        R, r = self.resid(X, h, p)
        s = np.zeros(len(h))
        for k in range(self.K):
            m = r == k
            if m.any(): s[m] = np.einsum("ij,jk,ik->i", R[m], self.P_[k], R[m])
        if raw or not self.norm: return s
        return s / np.array([self.q[k] for k in r])
    def calibrate(self, X, h, p):
        s = self.t2(X, h, p, raw=True); r = self.regime(h, p)
        g = np.median(s)
        for k in range(self.K):
            m = r == k
            self.q[k] = np.median(s[m]) if m.sum() >= 20 else g
        return self
    def incov(self, h, p):
        return self.gmm.score_samples(self.cond(h, p)) >= self.ll_thr if self.K > 1 else np.ones(len(h), bool)

def ewma(x, sid, lam=LAM):
    out = np.zeros_like(x)
    for s in np.unique(sid):
        idx = np.where(sid == s)[0]; e = x[idx[0]]
        for j, i in enumerate(idx):
            e = x[i] if j == 0 else lam * x[i] + (1 - lam) * e
            out[i] = e
    return out

def evaluate(score, D, cal_score, Dc, qcal=QCAL, use_ewma=True, W=WIN):
    f = (lambda x, d: ewma(x, d["sid"])) if use_ewma else (lambda x, d: x)
    thr = np.quantile(f(cal_score, Dc), qcal)
    e = f(score, D)
    return thr, e

def metrics(e, thr, D, W=WIN):
    """D: dict with sid,y,t0 for ONE faulty set or healthy set. Returns per-seq delays and false-alarm steps."""
    n_seq = len(np.unique(D["sid"])); T = D["T"]
    E = e.reshape(n_seq, T); alarm = E > thr
    t0s = D["t0"]
    fa_steps = 0; fa_alarm = 0; delays = []
    for i in range(n_seq):
        t0 = t0s[i] if t0s[i] >= 0 else T
        fa_steps += max(0, t0 - 10); fa_alarm += alarm[i, 10:t0].sum()
        if t0s[i] >= 0:
            w = alarm[i, t0:t0 + W]
            delays.append(int(np.argmax(w)) if w.any() else -1)
    return fa_alarm, fa_steps, delays

if __name__ == "__main__":
    t_start = time.time()
    rng = np.random.default_rng(2026)
    cache = f"{OUT}/p2_data{'_q' if QUICK else ''}.pkl"
    if os.path.exists(cache):
        TR, CAL, HT, FT, LIB = pickle.load(open(cache, "rb"))
    else:
        TR = build(rng, NTR, LTR); CAL = build(rng, NCAL, LCAL); HT = build(rng, NHT, TL)
        FT = {k: build(rng, NFS, TL, fault=k) for k in range(1, 9)}
        Xl, yl, hl, pl, sl = make_labelled(300 if not QUICK else 60, 600 if not QUICK else 120, rng)
        LIB = dict(X=Xl, y=yl, h=hl, p=pl, sev=sl)
        pickle.dump((TR, CAL, HT, FT, LIB), open(cache, "wb"))
    print("data ready", time.time() - t_start, flush=True)
    BL = blocks()
    # ---------- scorers ----------
    scorers = {}
    rms_cols = [i for i, n in enumerate(FEAT_NAMES) if n.endswith("logrms")] + [90, 91, 92, 93, 94]
    mu0, sd0 = TR["X"][:, rms_cols].mean(0), TR["X"][:, rms_cols].std(0) + 1e-6
    scorers["Fixed-limit (no condition)"] = lambda D: np.abs((D["X"][:, rms_cols] - mu0) / sd0).max(1)
    m1 = OCA(1, "none").fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
    scorers["Global T2"] = lambda D: np.log(m1.t2(D["X"], D["h"], D["p"]) + 1e-9)
    pca = PCA(0.9, random_state=0).fit(TR["X"] / m1.sx)
    scorers["Global PCA-SPE"] = lambda D: np.log(((D["X"] / m1.sx - pca.inverse_transform(pca.transform(D["X"] / m1.sx))) ** 2).sum(1))
    iso = IsolationForest(n_estimators=150, random_state=0).fit(TR["X"] / m1.sx)
    scorers["Isolation forest"] = lambda D: -iso.score_samples(D["X"] / m1.sx)
    m4 = OCA(1, "quad").fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
    scorers["Global residual T2"] = lambda D: np.log(m4.t2(D["X"], D["h"], D["p"]) + 1e-9)
    m5 = OCA(6, "none").fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
    scorers["Regime T2 (no regression)"] = lambda D: np.log(m5.t2(D["X"], D["h"], D["p"]) + 1e-9)
    m6 = OCA(6, "lin").fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
    scorers["OCA-M (proposed)"] = lambda D: np.log(m6.t2(D["X"], D["h"], D["p"]) + 1e-9)
    m6n = OCA(6, "lin", norm=False).fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
    scorers["OCA-M w/o regime normalisation"] = lambda D: np.log(m6n.t2(D["X"], D["h"], D["p"]) + 1e-9)
    m6g = OCA(6, "lin", cov_regime=False).fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
    scorers["OCA-M w/ global covariance"] = lambda D: np.log(m6g.t2(D["X"], D["h"], D["p"]) + 1e-9)
    # ---------- main evaluation ----------
    def run_all(scorers, qcal=QCAL, use_ewma=True):
        res = {}
        for name, fn in scorers.items():
            cal = fn(CAL); thr, eh = evaluate(fn(HT), HT, cal, CAL, qcal, use_ewma)
            fa_a, fa_s, _ = metrics(eh, thr, HT)
            allD, auc_h = [], fn(HT)
            per = {}; fa_a2, fa_s2 = fa_a, fa_s; auc_f = []; fsc = {}
            for k, D in FT.items():
                sc = fn(D); _, e = evaluate(sc, D, cal, CAL, qcal, use_ewma)
                a, s, dl = metrics(e, thr, D)
                fa_a2 += a; fa_s2 += s; per[k] = dl
                auc_f.append(sc[D["sev"] >= 0.3]); fsc[k] = (sc, e)
            auc = roc_auc_score(np.r_[np.zeros(len(auc_h)), np.ones(sum(len(a) for a in auc_f))], np.r_[auc_h, np.concatenate(auc_f)])
            res[name] = dict(far=fa_a2 / fa_s2 * 1000, per=per, auc=auc, thr=float(thr))
        return res
    RES = run_all(scorers)
    def summarize(r):
        d = np.concatenate([np.array(v) for v in r["per"].values()])
        det = (d >= 0).mean(); dd = np.where(d >= 0, d, WIN)
        return dict(far=r["far"], det=det, med_delay=float(np.median(dd)), mean_delay_det=float(d[d >= 0].mean()) if (d >= 0).any() else None, auc=r["auc"])
    SUM = {k: summarize(v) for k, v in RES.items()}
    for k, v in SUM.items(): print(k, {a: (round(b, 3) if b is not None else None) for a, b in v.items()}, flush=True)
    # bootstrap CI over sequences for 3 key methods
    rngb = np.random.default_rng(7)
    BOOT = {}
    for k in ["Global T2", "Global residual T2", "OCA-M (proposed)"]:
        d_all = [np.array(RES[k]["per"][f]) for f in range(1, 9)]
        d = np.concatenate(d_all); dets, meds = [], []
        for _ in range(1000):
            s = rngb.choice(d, len(d)); dets.append((s >= 0).mean()); meds.append(np.median(np.where(s >= 0, s, WIN)))
        BOOT[k] = dict(det=[float(np.percentile(dets, 2.5)), float(np.percentile(dets, 97.5))], med=[float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))])
    # per-fault table
    PERF = {k: {f: dict(det=float((np.array(RES[k]["per"][f]) >= 0).mean()),
                        med=float(np.median(np.where(np.array(RES[k]["per"][f]) >= 0, np.array(RES[k]["per"][f]), WIN))))
                for f in range(1, 9)} for k in ["Fixed-limit (no condition)", "Global T2", "Global residual T2", "OCA-M (proposed)"]}
    # ---------- FAR by region (healthy test) ----------
    REG = {}
    for name in ["Global T2", "Global residual T2", "OCA-M (proposed)"]:
        fn = scorers[name]; cal = fn(CAL); thr, eh = evaluate(fn(HT), HT, cal, CAL)
        al = eh > thr; rg = region(HT["h"], HT["p"]); ok = np.zeros(len(al), bool)
        for i in range(len(al)): ok[i] = (i % TL) >= 10
        REG[name] = [[float(al[(rg == r) & ok].mean() * 1000) if ((rg == r) & ok).sum() > 20 else None for r in range(9)]]
        REG[name].append([int(((rg == r) & ok).sum()) for r in range(9)])
    # ---------- threshold sweep ----------
    SW = {}
    for name in ["Fixed-limit (no condition)", "Global T2", "Global residual T2", "OCA-M (proposed)"]:
        SW[name] = []
        for q in [0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995]:
            r = run_all({name: scorers[name]}, qcal=q)[name]; s = summarize(r)
            SW[name].append([q, s["far"], s["det"], s["med_delay"]])
        print("sweep", name, [[round(x, 3) for x in a] for a in SW[name]], flush=True)
    # ---------- K sweep ----------
    KS = {}
    for K in [1, 2, 3, 4, 6, 8, 10, 12]:
        m = OCA(K, "lin").fit(TR["X"], TR["h"], TR["p"]).calibrate(CAL["X"], CAL["h"], CAL["p"])
        fn = lambda D, m=m: np.log(m.t2(D["X"], D["h"], D["p"]) + 1e-9)
        s = summarize(run_all({"m": fn})["m"]); KS[K] = s; print("K", K, {a: round(b, 3) for a, b in s.items() if b is not None}, flush=True)
    # ---------- no-EWMA ablation ----------
    NOE = {k: summarize(run_all({k: scorers[k]}, use_ewma=False)[k]) for k in ["Global T2", "OCA-M (proposed)"]}
    # ---------- coverage-gap experiment ----------
    msk = TR["p"] >= 0.38
    sub = lambda D, m: {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in D.items()}
    TRc = sub(TR, msk)
    covm = {"Global T2": OCA(1, "none"), "Global residual T2": OCA(1, "quad"), "OCA-M (proposed)": OCA(6, "lin")}
    COV = {}
    hl_ok = HT["p"] < 0.38
    for name, mdl in covm.items():
        mdl.fit(TRc["X"], TRc["h"], TRc["p"]).calibrate(CAL["X"][CAL["p"] >= 0.38], CAL["h"][CAL["p"] >= 0.38], CAL["p"][CAL["p"] >= 0.38])
        sc = np.log(mdl.t2(HT["X"], HT["h"], HT["p"]) + 1e-9)
        thr = np.quantile(np.log(mdl.t2(CAL["X"], CAL["h"], CAL["p"]) + 1e-9)[CAL["p"] >= 0.38], QCAL)
        al = sc > thr
        okm = np.array([(i % TL) >= 10 for i in range(len(al))])
        inc = mdl.incov(HT["h"], HT["p"])
        COV[name] = dict(far_cov=float(al[(~hl_ok) & okm].mean() * 1000), far_gap=float(al[hl_ok & okm].mean() * 1000),
                         flagged_gap=float((~inc[hl_ok & okm]).mean()), far_gap_after_gating=float(al[hl_ok & okm & inc].mean() * 1000) if (hl_ok & okm & inc).sum() > 5 else None,
                         flagged_cov=float((~inc[(~hl_ok) & okm]).mean()))
        print("coverage", name, COV[name], flush=True)
    # ---------- localisation ----------
    grp_cols = {g: BL[f"{g}-ac"] + BL[f"{g}-vib"] for g in GROUPS}
    grp_cols["GEN"] = grp_cols["GEN"] + [90]; grp_cols["BRG"] = grp_cols["BRG"] + [91]; grp_cols["TRF"] = grp_cols["TRF"] + [92]
    grp_cols["BOLT"] = [93, 94]
    GN = list(grp_cols)
    def contrib(mdl, D):
        R, r = mdl.resid(D["X"], D["h"], D["p"]); C = np.zeros((len(R), len(GN)))
        for k in range(mdl.K):
            m = r == k
            if not m.any(): continue
            Z = R[m] @ mdl.P_[k] * R[m]
            for j, g in enumerate(GN): C[m, j] = Z[:, grp_cols[g]].sum(1)
        return C
    LOC = {}
    for name, mdl in [("Global T2", m1), ("Global residual T2", m4), ("OCA-M (proposed)", m6)]:
        Ch = contrib(mdl, CAL); mu = np.maximum(Ch.mean(0), 1e-3)
        fn = scorers[name]; cal = fn(CAL); thr = np.quantile(ewma(cal, CAL["sid"]), QCAL)
        hit1 = {}; tot = {}
        for k, D in FT.items():
            e = ewma(fn(D), D["sid"]).reshape(-1, TL); C = contrib(mdl, D).reshape(-1, TL, len(GN)) / mu
            h1 = 0; n = 0
            for i in range(e.shape[0]):
                al = np.where(e[i, D["t0"][i]:D["t0"][i] + WIN] > thr)[0]
                if len(al) == 0: continue
                t = min(D["t0"][i] + al[0] + 15, TL - 1)
                top = GN[int(np.argmax(C[i, t]))]; n += 1; h1 += top in FAULT_GROUP[k]
            hit1[k] = h1 / max(n, 1); tot[k] = n
        LOC[name] = hit1
        print("loc", name, {k: round(v, 2) for k, v in hit1.items()}, flush=True)
    # ---------- diagnosis after alarm ----------
    Xl, yl, hl_, pl_ = LIB["X"], LIB["y"], LIB["h"], LIB["p"]
    mg = OCA(1, "quad").fit(TR["X"], TR["h"], TR["p"])
    def feats_global(X, h, p): return np.column_stack([X, h, p])
    def feats_res(X, h, p): return np.column_stack([m4.resid(X, h, p)[0], h, p])
    def feats_oca(X, h, p):
        R, r = m6.resid(X, h, p); oh = np.eye(m6.K)[r]
        return np.column_stack([R, h, p, oh])
    DG = {}
    ev = []
    for k, D in FT.items():
        e = ewma(scorers["OCA-M (proposed)"](D), D["sid"]); mask = (D["sev"] >= 0.5)
        ev.append((k, D, mask))
    for fname, ff in [("Raw features RF", feats_global), ("Global residual RF", feats_res), ("Regime-aware residual RF", feats_oca)]:
        rf = RandomForestClassifier(200, n_jobs=-1, random_state=0).fit(ff(Xl, hl_, pl_), yl)
        accs = {}
        for k, D, mask in ev:
            pr = rf.predict(ff(D["X"][mask], D["h"][mask], D["p"][mask]))
            accs[k] = float((pr == k).mean())
        DG[fname] = accs; print("diag", fname, round(np.mean(list(accs.values())), 3), flush=True)
    # ---------- save figure data ----------
    ex = {}
    for k in [3, 6, 1]:
        D = FT[k]; sl = slice(0, TL)
        ex[k] = dict(p=D["p"][sl], h=D["h"][sl], sev=D["sev"][sl], t0=int(D["t0"][0]))
        for name in ["Global T2", "OCA-M (proposed)"]:
            fn = scorers[name]; cal = fn(CAL); thr = np.quantile(ewma(cal, CAL["sid"]), QCAL)
            ex[k][name] = dict(e=ewma(fn(D), D["sid"])[sl], thr=float(thr), raw=fn(D)[sl])
    # healthy-feature physics panel data + regimes
    reg_tr = m6.regime(TR["h"], TR["p"])
    np.savez(f"{OUT}/p2_phys.npz", X=TR["X"][:, [FEAT_NAMES.index("TUR_vib_logrms"), FEAT_NAMES.index("TRF_vib_b2"), FEAT_NAMES.index("GEN_ac_cent")]],
             R=m6.resid(TR["X"], TR["h"], TR["p"])[0][:, [FEAT_NAMES.index("TUR_vib_logrms"), FEAT_NAMES.index("TRF_vib_b2"), FEAT_NAMES.index("GEN_ac_cent")]],
             h=TR["h"], p=TR["p"], reg=reg_tr, means=m6.gmm.means_, covs=m6.gmm.covariances_)
    # healthy-test regime counts
    out = dict(SUM=SUM, BOOT=BOOT, PERF=PERF, REG=REG, SW=SW, KS={str(k): v for k, v in KS.items()}, NOE=NOE, COV=COV, LOC=LOC, DG=DG,
               sizes=dict(train=len(TR["h"]), cal=len(CAL["h"]), healthy_test=len(HT["h"]), fault_test=sum(len(D["h"]) for D in FT.values()), lib=len(yl)))
    json.dump(out, open(f"{OUT}/p2_results.json", "w"), default=float)
    pickle.dump(ex, open(f"{OUT}/p2_examples.pkl", "wb"))
    print("done", time.time() - t_start, flush=True)
