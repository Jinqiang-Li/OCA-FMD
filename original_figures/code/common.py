import numpy as np
from hydro_synth import *

def poly2(h, p):
    return np.column_stack([np.ones_like(h), h, p, h * h, h * p, p * p])

class Residualizer:
    """Condition-compensated residuals: ridge fit of each feature on quadratic (h,p) basis, healthy data only."""
    def __init__(self, alpha=1e-3):
        self.alpha = alpha
    def fit(self, X, h, p):
        Phi = poly2(h, p)
        A = Phi.T @ Phi + self.alpha * np.eye(Phi.shape[1])
        self.B = np.linalg.solve(A, Phi.T @ X)
        R = X - Phi @ self.B
        self.sd = R.std(0) + 1e-6
        return self
    def transform(self, X, h, p):
        return (X - poly2(h, p) @ self.B) / self.sd

def head_band(h):
    e = np.linspace(*H_RANGE, 4)[1:-1]
    return np.digitize(h, e)

def load_band(p):
    return np.digitize(p, [0.4, 0.7])

def region(h, p):
    return head_band(h) * 3 + load_band(p)

def blocks():
    b = {}
    k = 0
    for g in GROUPS:
        for m in MODS:
            b[f"{g}-{m}"] = list(range(k, k + 9)); k += 9
    b["Temp"] = [90, 91, 92]
    b["Bolt"] = [93, 94]
    return b
