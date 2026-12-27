"""Experiments (SYNTHETIC data): data sets, monitors, control charts and metrics.

Everything here extends original_figures/code/run_paper2.py. With the default options the data of a
seed are generated in exactly the same order as there, so seed 2026 gives the same data; all
additional sets (validation, long healthy runs, independent libraries) come from separate streams.
"""
import os
import pickle
import numpy as np
from scipy.signal import lfilter
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score
from hydro_synth import (synth_in_chunks, make_labelled, schedule, GROUPS, FAULT_GROUP, FEAT_NAMES)
from common import poly2, blocks

TL, WIN, R_RAMP = 240, 110, 70
BURN = 10
QCAL = 0.995


# ----------------------------------------------------------------------------- data
def seqs(n, Tn, rng, fault=0, ramp=R_RAMP, smax=(0.5, 1.0), sched=None, mode="ramp", fault2=0):
    """Operating schedules and fault trajectories. Defaults reproduce run_paper2.seqs exactly."""
    H, P, Y, S, I, K, Y2, S2 = [], [], [], [], [], [], [], []
    for i in range(n):
        h, p = schedule(Tn, rng, **(sched or {}))
        y = np.zeros(Tn, int); sev = np.zeros(Tn); t0 = -1
        y2 = np.zeros(Tn, int); sev2 = np.zeros(Tn)
        if fault:
            t0 = int(rng.integers(80, 131)); sm = rng.uniform(*smax)
            t = np.arange(Tn)
            sev = np.where(t >= t0, sm * np.minimum(1, (t - t0 + 1) / ramp), 0.0)
            y = np.where(t >= t0, fault, 0)
            if mode == "intermittent":                       # fault expressed in on/off bursts after onset
                on = np.zeros(Tn, bool); tt = t0; state = True
                while tt < Tn:
                    L = int(rng.integers(5, 16)) if state else int(rng.integers(5, 21))
                    on[tt:tt + L] = state; tt += L; state = not state
                sev = np.where(on, sev, 0.0)
            if mode == "compound":                           # second, different fault starting 0-30 steps later
                f2 = fault2 if fault2 else int(rng.choice([k for k in range(1, 9) if k != fault]))
                t0b = t0 + int(rng.integers(0, 31)); sm2 = rng.uniform(*smax)
                sev2 = np.where(t >= t0b, sm2 * np.minimum(1, (t - t0b + 1) / ramp), 0.0)
                y2 = np.where(t >= t0b, f2, 0)
        H.append(h); P.append(p); Y.append(y); S.append(sev); I.append(np.full(Tn, i)); K.append(t0)
        Y2.append(y2); S2.append(sev2)
    cat = np.concatenate
    return cat(H), cat(P), cat(Y), cat(S), cat(I), np.array(K), cat(Y2), cat(S2)


def build(rng, n, Tn, fault=0, noise=1.0, params=None, **kw):
    h, p, y, sev, sid, t0, y2, s2 = seqs(n, Tn, rng, fault, **kw)
    comp = kw.get("mode") == "compound"
    X = synth_in_chunks(h, p, y, sev, rng, noise, params=params,
                        fault2=y2 if comp else None, sev2=s2 if comp else None)
    return dict(X=X.astype(np.float64), h=h, p=p, y=y, sev=sev, sid=sid, t0=t0, T=Tn, y2=y2, sev2=s2)


def lib(rng, n_per=300, n_norm=600, noise=1.0, params=None):
    X, y, h, p, s = make_labelled(n_per, n_norm, rng, noise, params=params)
    return dict(X=X, y=y, h=h, p=p, sev=s)


def make_seed(seed, cache_dir, noise=1.0, params=None, tag="base"):
    """All data of one seed. The first five sets are drawn exactly as in run_paper2.py."""
    fn = f"{cache_dir}/data_{tag}_{seed}.pkl"
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    rng = np.random.default_rng(seed)
    D = {}
    D["TR"] = build(rng, 5, 800, noise=noise, params=params)
    D["CAL"] = build(rng, 4, 400, noise=noise, params=params)
    D["HT"] = build(rng, 24, TL, noise=noise, params=params)
    D["FT"] = {k: build(rng, 12, TL, fault=k, noise=noise, params=params) for k in range(1, 9)}
    D["LIB"] = lib(rng, noise=noise, params=params)
    r2 = np.random.default_rng([seed, 1])                   # independent validation and long healthy runs
    D["VH"] = build(r2, 8, TL, noise=noise, params=params)
    D["VF"] = {k: build(r2, 4, TL, fault=k, noise=noise, params=params) for k in range(1, 9)}
    D["LH"] = build(r2, 4, 1500, noise=noise, params=params)
    if tag == "base":
        D["LIB2"] = lib(np.random.default_rng([seed, 2]))  # library from an independent random stream
        r4 = np.random.default_rng([seed, 3])               # library with mismatched fault physics
        g = np.r_[1.0, r4.uniform(0.6, 1.4, 8)]
        D["LIBM"] = lib(r4, noise=1.5, params=dict(fault_gain=g, vortex_p0=0.36, vortex_w=0.14))
        D["LIBM_gain"] = g
    pickle.dump(D, open(fn, "wb"))
    return D


def sub(D, m):
    """Restrict a data dict to a step mask (used for the coverage-gap experiment)."""
    return {k: (v[m] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(m) else v) for k, v in D.items()}


# ----------------------------------------------------------------------------- models
def cond(h, p):
    return np.column_stack([(h - 0.95) / 0.1, (p - 0.6) / 0.2])


class Spline2:
    """Cubic B-spline basis in (h, p) with knots at quantiles of the healthy history: a semiparametric profile
    f(h, p). kind 'additive': f1(h) + f2(p) + a bilinear interaction (generalised additive profile);
    kind 'tensor': full tensor product."""
    def __init__(self, n_knots=5, kind="additive"):
        self.n_knots, self.kind = n_knots, kind

    def fit(self, h, p):
        self.sh = SplineTransformer(n_knots=self.n_knots, degree=3, extrapolation="linear", knots="quantile").fit(h[:, None])
        self.sp = SplineTransformer(n_knots=self.n_knots, degree=3, extrapolation="linear", knots="quantile").fit(p[:, None])
        return self

    def __call__(self, h, p):
        A = self.sh.transform(h[:, None]); B = self.sp.transform(p[:, None])
        if self.kind == "tensor":
            return (A[:, :, None] * B[:, None, :]).reshape(len(h), -1)
        return np.column_stack([A, B[:, 1:], (h - 0.95) * (p - 0.6)])


class RegimeModel:
    """Generalised OCA model. K=1, basis 'none' -> global T2; K=1, 'quad' -> global residual T2;
    K=1, 'spline' -> profile T2; K>1, 'none' -> regime T2; K>1, 'lin' -> OCA-M.
    Hard assignment (argmax responsibility, Eq. 2) or soft assignment (mixture likelihood)."""
    def __init__(self, K=6, basis="lin", cov_regime=True, norm=True, minsize=80, seed=0, n_knots=5, ridge=1e-3,
                 spline_kind="additive", global_mean=False):
        self.K, self.basis, self.cov_regime, self.norm, self.minsize = K, basis, cov_regime, norm, minsize
        self.seed, self.n_knots, self.ridge = seed, n_knots, ridge
        self.spline_kind, self.global_mean = spline_kind, global_mean   # global_mean: one regression, regime covariances

    def phi(self, h, p):
        if self.basis == "none":
            return np.ones((len(h), 1))
        if self.basis == "lin":
            return np.column_stack([np.ones_like(h), h, p])
        if self.basis == "quad":
            return poly2(h, p)
        return self.spl(h, p)

    def fit(self, X, h, p):
        self.sx = X.std(0) + 1e-6
        Xs = X / self.sx
        if self.basis == "spline":
            self.spl = Spline2(self.n_knots, self.spline_kind).fit(h, p)
        C = cond(h, p)
        if self.K > 1:
            self.gmm = GaussianMixture(self.K, covariance_type="full", random_state=self.seed, n_init=3).fit(C)
            r = self.gmm.predict(C)
            self.ll_train = self.gmm.score_samples(C)
        else:
            r = np.zeros(len(h), int); self.ll_train = None
        Phi = self.phi(h, p)
        rid = self.ridge if self.basis != "spline" else 1e-2

        def fitreg(idx, B=None):
            if B is None:
                A = Phi[idx].T @ Phi[idx] + rid * np.eye(Phi.shape[1])
                B = np.linalg.solve(A, Phi[idx].T @ Xs[idx])
            R = Xs[idx] - Phi[idx] @ B
            lw = LedoitWolf().fit(R)
            P = lw.precision_
            return B, P, np.linalg.slogdet(lw.covariance_)[1]

        Bg, Pg, ldg = fitreg(np.arange(len(h)))
        self.B, self.P_, self.ld, self.fallback = {}, {}, {}, {}
        for k in range(self.K):
            idx = np.where(r == k)[0]
            if len(idx) >= self.minsize:
                B, Pk, ldk = fitreg(idx, Bg if self.global_mean else None)
                self.B[k] = B
                self.P_[k], self.ld[k] = (Pk, ldk) if self.cov_regime else (Pg, ldg)
                self.fallback[k] = False
            else:
                self.B[k], self.P_[k], self.ld[k], self.fallback[k] = Bg, Pg, ldg, True
        self.Bg, self.Pg = Bg, Pg
        self.L_ = {k: np.linalg.cholesky(self.P_[k]) for k in range(self.K)}   # whitening: w = r L
        self.q = {k: 1.0 for k in range(self.K)}
        self.qs = 1.0
        return self

    def regime(self, h, p):
        return self.gmm.predict(cond(h, p)) if self.K > 1 else np.zeros(len(h), int)

    def resid(self, X, h, p, r=None):
        Xs = X / self.sx; Phi = self.phi(h, p)
        r = self.regime(h, p) if r is None else r
        R = np.zeros_like(Xs)
        for k in range(self.K):
            m = r == k
            if m.any():
                R[m] = Xs[m] - Phi[m] @ self.B[k]
        return R, r

    def t2(self, X, h, p, raw=False):
        R, r = self.resid(X, h, p)
        s = np.zeros(len(h))
        for k in range(self.K):
            m = r == k
            if m.any():
                s[m] = np.einsum("ij,jk,ik->i", R[m], self.P_[k], R[m])
        if raw or not self.norm:
            return s
        return s / np.array([self.q[k] for k in r])

    def white(self, X, h, p):
        """Residuals whitened by the regime precision (identity covariance in control)."""
        R, r = self.resid(X, h, p)
        W = np.zeros_like(R)
        for k in range(self.K):
            m = r == k
            if m.any():
                W[m] = R[m] @ self.L_[k]
        return W

    def soft_nll(self, X, h, p):
        """Soft assignment: negative log of the mixture density sum_k gamma_k N(r_k; 0, S_k)."""
        if self.K == 1:
            return 0.5 * self.t2(X, h, p, raw=True)
        Xs = X / self.sx; Phi = self.phi(h, p)
        G = np.clip(self.gmm.predict_proba(cond(h, p)), 1e-12, 1)
        L = np.zeros((len(h), self.K))
        for k in range(self.K):
            R = Xs - Phi @ self.B[k]
            L[:, k] = np.log(G[:, k]) - 0.5 * np.einsum("ij,jk,ik->i", R, self.P_[k], R) - 0.5 * self.ld[k]
        return -logsumexp(L, axis=1)

    def calibrate(self, X, h, p, minn=20):
        s = self.t2(X, h, p, raw=True); r = self.regime(h, p)
        g = np.median(s)
        for k in range(self.K):
            m = r == k
            self.q[k] = np.median(s[m]) if m.sum() >= minn else g
        return self

    def loglik_cond(self, h, p):
        return self.gmm.score_samples(cond(h, p)) if self.K > 1 else np.zeros(len(h))

    def heldout_nll(self, X, h, p):
        """Held-out Gaussian negative log-likelihood of residuals (healthy-only K criterion)."""
        R, r = self.resid(X, h, p)
        out = np.zeros(len(h))
        for k in range(self.K):
            m = r == k
            if m.any():
                out[m] = 0.5 * np.einsum("ij,jk,ik->i", R[m], self.P_[k], R[m]) + 0.5 * self.ld[k]
        return float(out.mean())


class PCAModel:
    def __init__(self, var=0.9):
        self.var = var

    def fit(self, Xs):
        self.mu = Xs.mean(0)
        self.pca = PCA(self.var, random_state=0).fit(Xs)
        self.ev = self.pca.explained_variance_
        E = (Xs - self.mu) - self.pca.inverse_transform(self.pca.transform(Xs)) + self.mu
        lw = LedoitWolf().fit(E)
        self.Le = np.linalg.cholesky(lw.precision_)
        return self

    def t2(self, Xs):
        T = self.pca.transform(Xs)
        return (T ** 2 / self.ev).sum(1)

    def resid(self, Xs):
        return Xs - self.pca.inverse_transform(self.pca.transform(Xs))

    def spe(self, Xs):
        return (self.resid(Xs) ** 2).sum(1)

    def white_resid(self, Xs):
        return self.resid(Xs) @ self.Le


class PLSModel:
    """PLS from the quadratic condition basis to the scaled features; residuals monitored."""
    def __init__(self, nc=4):
        self.nc = nc

    def fit(self, Xs, h, p):
        Z = poly2(h, p)[:, 1:]
        self.zm, self.zs = Z.mean(0), Z.std(0) + 1e-9
        self.pls = PLSRegression(self.nc, scale=False).fit((Z - self.zm) / self.zs, Xs)
        R = Xs - self.pls.predict((Z - self.zm) / self.zs)
        lw = LedoitWolf().fit(R)
        self.L = np.linalg.cholesky(lw.precision_)
        return self

    def white(self, Xs, h, p):
        Z = (poly2(h, p)[:, 1:] - self.zm) / self.zs
        return (Xs - self.pls.predict(Z)) @ self.L


class CondAE:
    """Conditional autoencoder: [scaled features, condition] -> bottleneck -> scaled features.
    Score: Mahalanobis norm of the reconstruction residual (shrinkage covariance)."""
    def __init__(self, bott=12, seed=0):
        self.bott, self.seed = bott, seed

    def fit(self, Xs, h, p):
        self.mu = Xs.mean(0)
        Z = np.column_stack([Xs - self.mu, cond(h, p)])
        self.net = MLPRegressor(hidden_layer_sizes=(64, self.bott, 64), activation="tanh", alpha=1e-4,
                                learning_rate_init=1e-3, max_iter=400, early_stopping=True,
                                validation_fraction=0.15, n_iter_no_change=20, random_state=self.seed).fit(Z, Xs - self.mu)
        R = (Xs - self.mu) - self.net.predict(Z)
        self.P = LedoitWolf().fit(R).precision_
        return self

    def score(self, Xs, h, p):
        Z = np.column_stack([Xs - self.mu, cond(h, p)])
        R = (Xs - self.mu) - self.net.predict(Z)
        return np.einsum("ij,jk,ik->i", R, self.P, R)


class CondOCSVM:
    """One-class SVM (RBF) on [PCA-reduced scaled features, condition]."""
    def __init__(self, nu=0.05, gscale=1.0, ncomp=30):
        self.nu, self.gscale, self.ncomp = nu, gscale, ncomp

    def _z(self, Xs, h, p):
        T = self.pca.transform(Xs) / np.sqrt(self.pca.explained_variance_)
        return np.column_stack([T, 2.0 * cond(h, p)])

    def fit(self, Xs, h, p):
        self.pca = PCA(self.ncomp, random_state=0).fit(Xs)
        Z = self._z(Xs, h, p)
        g = self.gscale / (Z.shape[1] * Z.var())
        self.svm = OneClassSVM(kernel="rbf", nu=self.nu, gamma=g).fit(Z)
        return self

    def score(self, Xs, h, p):
        return -self.svm.decision_function(self._z(Xs, h, p))


# ----------------------------------------------------------------------------- charts
def _seq_slices(sid):
    b = np.r_[0, np.where(np.diff(sid) != 0)[0] + 1, len(sid)]
    return [slice(b[i], b[i + 1]) for i in range(len(b) - 1)]


def ewma1(x, lam):
    """e_0 = x_0, e_t = lam x_t + (1-lam) e_{t-1}; x may be (n,) or (n, d)."""
    if lam >= 1:
        return x.copy()
    zi_shape = (1,) + x.shape[1:]
    zi = ((1 - lam) * x[0]).reshape(zi_shape)
    y, _ = lfilter([lam], [1, -(1 - lam)], x, axis=0, zi=zi)
    return y


def chart(u, sid, kind="ewma", lam=0.3, k=0.5, mu0=0.0, hold=None):
    """Univariate chart on a per-step score u. kinds: shewhart, ewma, dewma, cusum.
    hold: boolean mask of steps excluded from the chart (the statistic is carried forward)."""
    out = np.zeros(len(u))
    for sl in _seq_slices(sid):
        x = u[sl].astype(float)
        if hold is not None and hold[sl].any():      # carry the last admissible value through held steps
            x = x.copy(); hm = hold[sl]
            last = x[~hm][0] if (~hm).any() else 0.0
            ev = np.zeros(len(x)); e = None
            for j in range(len(x)):
                if hm[j]:
                    ev[j] = e if e is not None else last
                    continue
                e = x[j] if e is None else (lam * x[j] + (1 - lam) * e if kind == "ewma" else x[j])
                ev[j] = e
            out[sl] = ev
            continue
        if kind == "shewhart":
            out[sl] = x
        elif kind == "ewma":
            out[sl] = ewma1(x, lam)
        elif kind == "dewma":
            out[sl] = ewma1(ewma1(x, lam), lam)
        elif kind == "cusum":
            c = 0.0; ev = np.zeros(len(x))
            for j in range(len(x)):
                c = max(0.0, c + x[j] - mu0 - k); ev[j] = c
            out[sl] = ev
        else:
            raise ValueError(kind)
    return out


def vchart(W, sid, kind="mewma", lam=0.2, k=5.0):
    """Multivariate chart on whitened residual vectors W (n, d): MEWMA (Lowry et al.) or MCUSUM (Crosier)."""
    out = np.zeros(len(W))
    for sl in _seq_slices(sid):
        x = W[sl]
        if kind == "mewma":
            zi = np.zeros((1, x.shape[1]))
            Z, _ = lfilter([lam], [1, -(1 - lam)], x, axis=0, zi=zi)     # Z_0 = 0
            out[sl] = (2 - lam) / lam * (Z ** 2).sum(1)
        else:
            S = np.zeros(x.shape[1]); ev = np.zeros(len(x))
            for j in range(len(x)):
                v = S + x[j]; C = np.sqrt(v @ v)
                S = np.zeros_like(S) if C <= k else v * (1 - k / C)
                ev[j] = np.sqrt(S @ S)
            out[sl] = ev
    return np.log(out + 1e-9)


# ----------------------------------------------------------------------------- metrics
def seq_metrics(e, thr, D, W=WIN):
    """Per-sequence results of a charted statistic e against limit thr.
    Returns dict: delay (-1 = missed within W), fa (alarm steps before onset, after burn-in),
    nh (monitored healthy steps), ev (false-alarm events = runs of consecutive exceedances)."""
    T = D["T"]; n = len(e) // T
    A = (e > thr).reshape(n, T)
    t0s = D["t0"]
    delay = np.full(n, -1); fa = np.zeros(n, int); nh = np.zeros(n, int); ev = np.zeros(n, int)
    for i in range(n):
        t0 = t0s[i] if t0s[i] >= 0 else T
        a = A[i, BURN:t0]
        nh[i] = len(a); fa[i] = a.sum()
        if len(a):
            ev[i] = int(a[0]) + int(((a[1:]) & (~a[:-1])).sum())
        if t0s[i] >= 0:
            w = A[i, t0:t0 + W]
            delay[i] = int(np.argmax(w)) if w.any() else -1
    return dict(delay=delay, fa=fa, nh=nh, ev=ev)


def healthy_pool(E, Ds):
    """Concatenate charted healthy steps (after burn-in, before onset) of several sets."""
    out = []
    for e, D in zip(E, Ds):
        T = D["T"]; n = len(e) // T; M = e.reshape(n, T)
        for i in range(n):
            t0 = D["t0"][i] if D["t0"][i] >= 0 else T
            out.append(M[i, BURN:t0])
    return np.concatenate(out)


def summarize(delays):
    d = np.asarray(delays)
    det = (d >= 0).mean()
    dd = np.where(d >= 0, d, WIN)
    return dict(det=float(det), med=float(np.median(dd)), rmdd=float(dd.mean()),
                mean_det=float(d[d >= 0].mean()) if (d >= 0).any() else float("nan"))


def auc_raw(u_h, u_f_list, sev_list, smin=0.3):
    pos = np.concatenate([u[s >= smin] for u, s in zip(u_f_list, sev_list)])
    y = np.r_[np.zeros(len(u_h)), np.ones(len(pos))]
    return float(roc_auc_score(y, np.r_[u_h, pos]))


def km_curve(delays, W=WIN):
    """Kaplan-Meier estimate of P(not yet detected) at t = 0..W, missed detections censored at W."""
    d = np.asarray(delays); t = np.where(d >= 0, d, W); ev = d >= 0
    S = np.ones(W + 1); s = 1.0
    for j in range(W + 1):
        at_risk = (t >= j).sum(); dj = ((t == j) & ev).sum()
        if at_risk > 0:
            s *= 1 - dj / at_risk
        S[j] = s
    return S


def logrank(d1, d2, W=WIN):
    """Two-sample log-rank test of detection times (missed detections censored at W)."""
    from scipy.stats import chi2
    t1 = np.where(np.asarray(d1) >= 0, d1, W); e1 = np.asarray(d1) >= 0
    t2 = np.where(np.asarray(d2) >= 0, d2, W); e2 = np.asarray(d2) >= 0
    O1 = E1 = V = 0.0
    for j in np.unique(np.r_[t1[e1], t2[e2]]):
        n1 = (t1 >= j).sum(); n2 = (t2 >= j).sum(); n = n1 + n2
        o1 = ((t1 == j) & e1).sum(); o = o1 + ((t2 == j) & e2).sum()
        if n < 2:
            continue
        O1 += o1; E1 += o * n1 / n; V += o * (n1 / n) * (1 - n1 / n) * (n - o) / (n - 1)
    z2 = (O1 - E1) ** 2 / V if V > 0 else 0.0
    return float(z2), float(chi2.sf(z2, 1))


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes a, b (detected yes/no)."""
    from scipy.stats import binomtest
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n10 = int((a & ~b).sum()); n01 = int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
    return n10, n01, float(p)
