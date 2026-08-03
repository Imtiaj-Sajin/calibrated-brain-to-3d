"""PILOT F -- If the epochs are drift-dominated, does removing the drift help?

Pilot E showed that 27-59% of the variance in the released 1 s epochs is a slow
polynomial ramp, and that the late window (800-1000 ms) carries a far larger and
far more reliable deflection than the classic 80-200 ms visual evoked complex.

If that slow component is non-visual nuisance variance, projecting it out should
*raise* decoding accuracy.  If accuracy instead falls, the "drift" is carrying
the stimulus information -- which would itself be a serious warning about what
these models are learning.

Either outcome is informative, which is what makes this the right experiment.
"""
import os
import sys
import json
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.dirname(__file__))
import eeg3d

OUT = r"g:\codes\Ass\ML_1\project\results"
rng = np.random.default_rng(0)
N_PERM = 500


def detrend(X, order):
    """Project out polynomials up to `order` along the time axis, per trial/channel."""
    T = X.shape[-1]
    t = np.linspace(-1, 1, T)
    B = np.stack([t ** k for k in range(order + 1)], 1)
    R = np.eye(T) - B @ np.linalg.pinv(B)
    return X @ R.T


def bandpass(X, fs, lo, hi):
    from scipy.signal import butter, filtfilt
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, X, axis=-1)


def evaluate(Xtr, ytr, Xte, yte, n_bins=25):
    ftr = eeg3d.erp_features(Xtr, n_bins=n_bins)
    fte = eeg3d.erp_features(Xte, n_bins=n_bins)
    clf = make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    clf.fit(ftr, ytr)
    p = clf.predict_proba(fte)
    order = np.argsort(-p, 1)
    cls = clf.classes_
    t1 = np.mean([yte[i] == cls[order[i, 0]] for i in range(len(yte))]) * 100
    t5 = np.mean([yte[i] in cls[order[i, :5]] for i in range(len(yte))]) * 100
    pred = clf.predict(fte)
    null = [np.mean(pred == rng.permutation(yte)) * 100 for _ in range(N_PERM)]
    return {"top1": float(t1), "top5": float(t5),
            "null_p95": float(np.percentile(null, 95)),
            "p": float((np.sum(np.array(null) >= t1) + 1) / (N_PERM + 1))}


CONDS = {
    "as released": lambda X: X,
    "baseline-corrected (first 100 ms)": lambda X: X - X[..., :25].mean(-1, keepdims=True),
    "linear detrend": lambda X: detrend(X, 1),
    "cubic detrend": lambda X: detrend(X, 3),
    "quintic detrend": lambda X: detrend(X, 5),
    "band-pass 1-40 Hz": lambda X: bandpass(X, 250, 1.0, 40.0),
    "band-pass 4-40 Hz": lambda X: bandpass(X, 250, 4.0, 40.0),
    "crop 50-350 ms only": lambda X: X[..., 12:88],
    "crop 600-1000 ms only": lambda X: X[..., 150:250],
}


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = eeg3d.subjects()
    out = {}
    print(f"72-way object decoding, chance = 1.39% (top-1) / 6.94% (top-5)")
    print(f"{'preprocessing':36s}" + "".join(f"{s:>16s}" for s in subs) + f"{'MEAN top1':>12s}")
    for name, fn in CONDS.items():
        row, cells = [], []
        for sub in subs:
            tr, te = eeg3d.load_split(sub, "1s_250Hz")
            te = te.mean(axis=2, keepdims=True)
            Xtr, ytr, _ = eeg3d.flatten_trials(tr)
            Xte, yte, _ = eeg3d.flatten_trials(te)
            r = evaluate(fn(Xtr.astype(np.float64)), ytr,
                         fn(Xte.astype(np.float64)), yte)
            row.append(r)
            cells.append(f"{r['top1']:5.2f}/{r['top5']:5.2f}{'*' if r['p'] < 0.05 else ' '}")
        out[name] = {s: r for s, r in zip(subs, row)}
        m = np.mean([r["top1"] for r in row])
        out[name]["mean_top1"] = float(m)
        out[name]["mean_top5"] = float(np.mean([r["top5"] for r in row]))
        out[name]["n_significant"] = int(sum(r["p"] < 0.05 for r in row))
        print(f"{name:36s}" + "".join(f"{c:>16s}" for c in cells) + f"{m:12.2f}")

    print("\ncells are top1/top5, * = permutation p < 0.05")
    print("published on this dataset: Neuro-3D 5.91/16.30, BrainGS 6.48/18.75")
    json.dump(out, open(os.path.join(OUT, "pilot_f_drift_removal.json"), "w"), indent=2)
    print(f"saved -> {os.path.join(OUT,'pilot_f_drift_removal.json')}")


if __name__ == "__main__":
    main()
