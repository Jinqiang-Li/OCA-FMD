"""
hydro_synth.py -- stylised synthetic signal generator for a large Francis-type hydro-generating unit.

IMPORTANT: every signal produced here is SYNTHETIC. The measurement-point layout (5 sensor groups,
temperature channels on generator / bearings / transformer only, 8 head-cover bolt preload sensors)
follows Table 1 of the project implementation plan; every numerical parameter below (levels, spectral
bumps, fault gains) is an illustrative modelling assumption, NOT a measured plant value.
"""
import numpy as np

FS, L = 4096, 2048
FREQ = np.fft.rfftfreq(L, 1 / FS)
T = np.arange(L) / FS
GROUPS = ["GEN", "BRG", "TUR", "VOL", "TRF"]      # generator/stator, bearings, head-cover & runner cavity, volute/draft-tube doors, main transformer
MODS = ["ac", "vib"]
FAULTS = ["Normal", "Rotor-stator rub", "Bearing wear", "Hydraulic instability", "Runner crack",
          "Bolt loosening", "Winding looseness", "Brush/slip-ring wear", "Foreign-object impact"]
FAULT_GROUP = {1: ["GEN"], 2: ["BRG"], 3: ["TUR", "VOL"], 4: ["TUR"], 5: ["BOLT", "TUR"],
               6: ["TRF"], 7: ["GEN"], 8: ["VOL", "TUR"]}
H_RANGE = (0.78, 1.12)
P_MIN = 0.20
BANDS = [(10, 100), (100, 400), (400, 1000), (1000, 2000)]


def p_max(h):
    return np.minimum(1.0, 0.55 + 1.35 * (h - H_RANGE[0]))


def sample_conditions(n, rng):
    h = rng.uniform(*H_RANGE, n)
    p = P_MIN + rng.uniform(0, 1, n) * (p_max(h) - P_MIN)
    return h, p


def bump(fc, w):
    return np.exp(-0.5 * ((FREQ - fc) / w) ** 2)[None, :]


def base_shape(m):
    return (1.0 / (1 + FREQ / 200.0))[None, :] if m == "vib" else (0.25 + 1.0 / (1 + FREQ / 600.0))[None, :]


def cnoise(rng, shape):
    n, nf = shape.shape
    X = (rng.standard_normal((n, nf)) + 1j * rng.standard_normal((n, nf))) * shape
    X[:, 0] = 0
    return np.fft.irfft(X, n=L, axis=1) * np.sqrt(L / 2)


def tone(rng, f0, amp, n):
    f = f0 * (1 + 0.003 * rng.standard_normal((n, 1)))
    ph = rng.uniform(0, 2 * np.pi, (n, 1))
    return amp[:, None] * np.sin(2 * np.pi * f * T[None, :] + ph)


def impulses(rng, n, counts, amps, fc, tau):
    imp = np.zeros((n, L))
    cmax = int(counts.max()) if len(counts) else 0
    for k in range(cmax):
        act = counts > k
        pos = rng.integers(0, L - 200, n)
        a = amps * rng.uniform(0.6, 1.4, n) * act
        imp[np.arange(n), pos] += a
    t = np.arange(400) / FS
    ker = np.exp(-t / tau) * np.sin(2 * np.pi * fc * t)
    K = np.zeros(L); K[:400] = ker
    return np.fft.irfft(np.fft.rfft(imp, axis=1) * np.fft.rfft(K)[None, :], n=L, axis=1)


def band_feats(x):
    X = np.fft.rfft(x, axis=1)
    P = np.abs(X) ** 2 + 1e-12
    rms = np.sqrt(np.mean(x ** 2, axis=1))
    xc = x - x.mean(1, keepdims=True)
    s = xc.std(1) + 1e-9
    kurt = np.mean((xc / s[:, None]) ** 4, axis=1)
    crest = np.max(np.abs(x), axis=1) / (rms + 1e-9)
    cen = (P * FREQ[None, :]).sum(1) / P.sum(1)
    pn = P / P.sum(1, keepdims=True)
    ent = -(pn * np.log(pn)).sum(1) / np.log(P.shape[1])
    bl = [np.log10(P[:, (FREQ >= a) & (FREQ < b)].sum(1) + 1e-9) for a, b in BANDS]
    return np.column_stack([np.log10(rms + 1e-9), kurt, crest, cen / 1000.0, ent] + bl)


FEAT_NAMES = [f"{g}_{m}_{k}" for g in GROUPS for m in MODS
              for k in ["logrms", "kurt", "crest", "cent", "entr", "b1", "b2", "b3", "b4"]] + \
             ["T_GEN", "T_BRG", "T_TRF", "bolt_mean", "bolt_min"]


def synth(h, p, fault, sev, rng, noise_scale=1.0, return_raw=False, fault2=None, sev2=None, params=None):
    """h,p: (n,) operating condition; fault: (n,) int label 0..8; sev: (n,) severity in [0,1].
    Scenario options (with the defaults the generator is identical to original_figures/code/hydro_synth.py):
    fault2, sev2: a second simultaneous fault (compound faults);
    params: dict with optional keys
      variant    "base" (default) or "nonlinear": healthy couplings that are not linear/quadratic in (h, p)
      fault_gain array of 9 multipliers on the fault severities (mismatched fault libraries)
      vortex_p0, vortex_w  centre and width of the part-load vortex index (default 0.42, 0.11)
    """
    params = params or {}
    nonlin = params.get("variant", "base") == "nonlinear"
    gain = params.get("fault_gain", np.ones(9))
    n = len(h)
    q = np.clip(p / h, 0, 1.3)
    v = np.exp(-((p - params.get("vortex_p0", 0.42)) / params.get("vortex_w", 0.11)) ** 2) * (1.15 - 0.6 * (h - 0.78) / 0.34)   # part-load vortex-rope activity
    hl = 1 / (1 + np.exp(-(p - 0.9) / 0.03))                                    # high-load cavitation-like noise
    s = {k: gain[k] * sev * (fault == k) for k in range(1, 9)}
    if fault2 is not None:
        for k in range(1, 9):
            s[k] = s[k] + gain[k] * sev2 * (fault2 == k)
    if nonlin:   # healthy couplings with thresholds, saturation and a head-dependent part-load zone
        sig = lambda z: 1 / (1 + np.exp(-z))
        p0h = 0.36 + 0.25 * (h - 0.78)                                          # part-load zone moves with head
        vh = np.exp(-(((p - p0h) / 0.07) ** 4))                                 # flat-topped healthy vortex zone
    hist = np.exp(0.10 * rng.standard_normal(n))                                # unit-state variability
    feats = []
    for g in GROUPS:
        for m in MODS:
            sh = base_shape(m)
            gm = np.exp(0.08 * rng.standard_normal(n))                          # channel gain jitter
            va, ac = (1.0, 0.6) if m == "vib" else (0.6, 1.0)
            if g == "GEN":
                lvl = 0.35 + 0.55 * p if not nonlin else 0.35 + 0.55 * sig((p - 0.55) / 0.07)
                x = cnoise(rng, sh * lvl[:, None])
                T100 = (0.4 + 1.1 * p ** 2 if not nonlin else 0.4 + 1.1 * p ** 3.5) * (1.0 if m == "vib" else 0.6)
                x += tone(rng, 100, T100, n) + tone(rng, 200, 0.5 * T100, n)
                # rub: periodic HF bursts, load dependent
                env = (0.5 + 0.5 * np.cos(2 * np.pi * 6.0 * T[None, :] + rng.uniform(0, 6.28, (n, 1)))) ** 4
                x += cnoise(rng, (0.9 * s[1] * (0.4 + 0.8 * p) * (1.2 if m == "ac" else 0.5))[:, None] * bump(1100, 350)) * env
                # brush wear: stationary HF + tone
                bw = 0.8 * s[7] * (0.5 + 0.4 * p) * (1.3 if m == "ac" else 0.3)
                x += cnoise(rng, bw[:, None] * bump(1500, 400)) + tone(rng, 1200, 0.5 * s[7] * (1.3 if m == "ac" else 0.3), n)
            elif g == "BRG":
                lvl = 0.3 + 0.2 * p if not nonlin else 0.3 + 0.2 * p + 0.25 * vh
                x = cnoise(rng, sh * lvl[:, None]) + tone(rng, 60, 0.3 * np.ones(n), n)
                x += cnoise(rng, (0.7 * s[2] * (0.5 + 0.5 * p) * (1.0 if m == "ac" else 0.7))[:, None] * bump(900, 500))
            elif g == "TUR":
                lvl = 0.45 + 0.7 * q if not nonlin else 0.45 + 0.7 * q ** 2 / (0.25 + q ** 2) + 0.3 * vh
                x = cnoise(rng, sh * lvl[:, None])
                x += cnoise(rng, (0.35 * (v if not nonlin else vh) * (1.0 if m == "vib" else 0.5))[:, None] * bump(50, 20))
                x += cnoise(rng, (0.4 * hl * ac)[:, None] * bump(1500, 400))
                mod = 1 + 0.6 * np.cos(2 * np.pi * rng.uniform(2.5, 4.5, (n, 1)) * T[None, :])
                x += cnoise(rng, (0.8 * s[3] * (0.3 + 1.6 * v) * va)[:, None] * bump(45, 25)) * mod
                x += cnoise(rng, (0.2 * s[3] * np.ones(n))[:, None] * sh)
                cnt = (2 + np.floor(8 * s[4])) * (s[4] > 0)
                x += impulses(rng, n, cnt.astype(int), 1.4 * s[4] * (0.5 + q) * (1.0 if m == "ac" else 0.5), 1300, 0.004)
                x += tone(rng, 50, 0.5 * s[5], n)
                x += impulses(rng, n, np.floor(3 * s[5]).astype(int), 0.6 * s[5], 600, 0.005)
                x += impulses(rng, n, (s[8] > 0) * 1, 0.8 * s[8], 500, 0.006)     # weak leakage of volute impacts
            elif g == "VOL":
                lvl = 0.35 + 0.6 * q if not nonlin else 0.35 + 0.6 * q ** 3 / (0.15 + q ** 3)
                x = cnoise(rng, sh * lvl[:, None])
                x += cnoise(rng, (0.2 * (v if not nonlin else vh))[:, None] * bump(80, 40))
                x += cnoise(rng, (0.5 * s[3] * (0.3 + v) * va)[:, None] * bump(60, 30))
                cnt = (1 + np.floor(3 * s[8])) * (s[8] > 0)
                x += impulses(rng, n, cnt.astype(int), 2.5 * s[8] * (1.0 if m == "ac" else 0.8), 500, 0.006)
            else:  # TRF
                base = np.array([1, 0.45, 0.25, 0.12])
                x = cnoise(rng, sh * 0.15 * np.ones((n, 1)))
                for k, f0 in enumerate([100, 200, 300, 400]):
                    x += tone(rng, f0, base[k] * ((0.35 + 0.9 * p ** 2) if not nonlin else (0.35 + 0.9 * p ** 2 + 0.5 * sig((p - 0.8) / 0.03))) * (1.0 if m == "vib" else 0.7), n)
                for k, f0 in enumerate([300, 400, 500, 600]):
                    x += tone(rng, f0, [0.9, 0.7, 0.5, 0.35][k] * 0.5 * s[6] * (0.3 + p ** 2), n)
                x += tone(rng, 100, 0.5 * s[6] * p ** 2, n)
            x = x * (gm * hist)[:, None] + noise_scale * 0.03 * rng.standard_normal((n, L))
            feats.append(band_feats(x))
    F = np.hstack(feats)
    amb = 2.5 * rng.standard_normal(n)
    if not nonlin:
        tg0, tb0, tt0 = 38 + 20 * p, 36 + 12 * p, 30 + 25 * p ** 2
    else:
        tg0, tb0, tt0 = 38 + 26 * p ** 2.5, 36 + 15 * np.sqrt(p), 30 + 25 * p ** 2 + 6 * sig((p - 0.85) / 0.04)
    tg = tg0 + amb + 0.8 * rng.standard_normal(n) + 5 * s[1] * p + 3 * s[7]
    tb = tb0 + amb + 0.8 * rng.standard_normal(n) + 11 * s[2] * (0.5 + 0.5 * p)
    tt = tt0 + amb + 0.8 * rng.standard_normal(n) + 6 * s[6] * p
    nl = np.where(s[5] > 0, 1 + np.floor(2 * s[5]), 0).astype(int)
    bolts = 100 + 1.5 * (h - 0.95)[:, None] + 0.8 * rng.standard_normal((n, 8))
    if nonlin:
        bolts = bolts - 2.0 * vh[:, None]                                      # part-load pulsation unloads the bolts
    for k in range(3):
        act = nl > k
        bolts[np.arange(n), k] -= act * (8 + 30 * s[5]) * rng.uniform(0.7, 1.3, n)
    X = np.hstack([F, np.column_stack([tg, tb, tt, bolts.mean(1), bolts.min(1)])])
    return X


def synth_in_chunks(h, p, fault, sev, rng, noise_scale=1.0, chunk=1000, fault2=None, sev2=None, params=None):
    return np.vstack([synth(h[i:i + chunk], p[i:i + chunk], fault[i:i + chunk], sev[i:i + chunk], rng, noise_scale,
                            fault2=None if fault2 is None else fault2[i:i + chunk], sev2=None if sev2 is None else sev2[i:i + chunk], params=params)
                      for i in range(0, len(h), chunk)])


def make_labelled(n_per_fault, n_normal, rng, noise_scale=1.0, sev_range=(0.3, 1.0), params=None):
    labs = np.concatenate([np.zeros(n_normal, int)] + [np.full(n_per_fault, k) for k in range(1, 9)])
    h, p = sample_conditions(len(labs), rng)
    sev = np.where(labs > 0, rng.uniform(*sev_range, len(labs)), 0.0)
    X = synth_in_chunks(h, p, labs, sev, rng, noise_scale, params=params)
    return X, labs, h, p, sev


def schedule(T_steps, rng, h0=None, every=70, diurnal=0.28, exc_range=(0.22, 0.45)):
    """Operating schedule of a peaking plant: diurnal load, slow head drift, occasional part-load excursions."""
    t = np.arange(T_steps)
    h0 = rng.uniform(0.85, 1.05) if h0 is None else h0
    h = h0 + 0.10 * np.sin(2 * np.pi * t / rng.uniform(300, 600) + rng.uniform(0, 6.28)) + 0.01 * rng.standard_normal(T_steps)
    h = np.clip(h, *H_RANGE)
    ar = np.zeros(T_steps)
    for i in range(1, T_steps):
        ar[i] = 0.9 * ar[i - 1] + 0.05 * rng.standard_normal()
    p = 0.60 + diurnal * np.sin(2 * np.pi * t / 48 - np.pi / 2 + rng.uniform(-0.5, 0.5)) + ar
    n_exc = max(1, T_steps // every) if every else 0                             # every=0: no excursions
    for _ in range(n_exc):                                                       # part-load excursions
        a = rng.integers(0, T_steps); w = rng.integers(6, 20)
        p[a:a + w] = rng.uniform(*exc_range)
    p = np.clip(p, P_MIN, p_max(h))
    return h, p
