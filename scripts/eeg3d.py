"""Shared loading / featurisation utilities for the EEG-3D pilots."""
import os
import glob
import numpy as np
import pandas as pd

ROOT = r"g:\codes\Ass\ML_1\project\data\raw"
EEG = os.path.join(ROOT, "EEGdata")

# 64-channel international 10-10 montage order used by the EASYCAP in EEG-3D.
# (Order taken from the standard 64-ch actiCAP/EASYCAP layout.)
OCCIPITAL = ["O1", "Oz", "O2", "PO7", "PO3", "POz", "PO4", "PO8", "PO9", "PO10"]


def subjects():
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(EEG, "sub*"))
                  if os.path.isdir(d))


def load_split(sub, variant="1s_250Hz"):
    """Returns train (72,8,2,64,T) and test (72,2,4,64,T) float32 arrays."""
    tr = np.load(os.path.join(EEG, sub, f"{sub}_train_data_{variant}.npy"))
    te = np.load(os.path.join(EEG, sub, f"{sub}_test_data_{variant}.npy"))
    return tr, te


def object_names():
    """Canonical (72, 10) grid of object names, matching the class/object index
    order used by the official dataloader (sorted names, objects 00-09)."""
    files = sorted(glob.glob(os.path.join(ROOT, "point_cloud_simple", "*.npy")))
    names = [os.path.basename(f)[:-4] for f in files]
    return np.array(names).reshape(72, 10)


def colour_labels():
    df = pd.read_excel(os.path.join(ROOT, "color_label.xlsx"))
    m = {r["name"]: int(r["label"]) for _, r in df.iterrows()}
    grid = object_names()
    return np.vectorize(lambda n: m[n])(grid)          # (72,10)


# --------------------------------------------------------------------------- #
# featurisation
# --------------------------------------------------------------------------- #
def erp_features(X, n_bins=25, tmin=0, tmax=None):
    """Baseline-corrected, time-binned ERP.  X: (..., 64, T) -> (..., 64*n_bins).

    Time-binning is the standard way to make ERP decoding tractable with ~1e3
    trials: it averages out high-frequency noise and cuts dimensionality ~10x.
    """
    X = X[..., tmin:tmax]
    T = X.shape[-1]
    edges = np.linspace(0, T, n_bins + 1).astype(int)
    binned = np.stack([X[..., edges[i]:edges[i + 1]].mean(-1)
                       for i in range(n_bins)], axis=-1)
    binned = binned - binned.mean(-1, keepdims=True)            # per-channel DC
    return binned.reshape(*binned.shape[:-2], -1)


def cov_features(X, shrink=0.1):
    """Log-Euclidean tangent-space features of the channel covariance.
    X: (..., 64, T) -> (..., 64*65/2).  Robust for small-sample EEG."""
    from scipy.linalg import eigh
    sh = X.shape[:-2]
    Xf = X.reshape(-1, X.shape[-2], X.shape[-1]).astype(np.float64)
    Xf = Xf - Xf.mean(-1, keepdims=True)
    C = np.einsum("nct,ndt->ncd", Xf, Xf) / Xf.shape[-1]
    C += shrink * np.trace(C, axis1=1, axis2=2)[:, None, None] / C.shape[-1] \
        * np.eye(C.shape[-1])[None]
    out = []
    iu = np.triu_indices(C.shape[-1])
    w = np.sqrt(2) * np.ones(len(iu[0])); w[iu[0] == iu[1]] = 1.0
    for c in C:
        ev, V = eigh(c)
        L = V @ np.diag(np.log(np.maximum(ev, 1e-12))) @ V.T
        out.append(L[iu] * w)
    return np.array(out).reshape(*sh, -1)


def flatten_trials(arr):
    """(72, n_obj, n_rep, 64, T) -> X (N,64,T), y_class (N,), y_obj (N,)"""
    n_cls, n_obj, n_rep = arr.shape[:3]
    X = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
    y_cls = np.repeat(np.arange(n_cls), n_obj * n_rep)
    y_obj = np.tile(np.repeat(np.arange(n_obj), n_rep), n_cls)
    return X, y_cls, y_obj
