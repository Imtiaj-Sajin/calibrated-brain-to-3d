"""PILOT C -- When is information present, and does it transfer across subjects?

Three questions the two source papers never ask:
  1. Is there a healthy visual evoked response at all?  (data-quality sanity
     check -- we must not confuse "weak decoder" with "no signal".)
  2. WHERE IN TIME is category information?  EEG's one advantage over fMRI is
     millisecond resolution, yet both papers collapse the whole epoch into a
     single latent.  A time-resolved profile tells us what a temporally
     structured decoder could exploit.
  3. Does anything transfer across subjects?  Both papers train one model per
     subject and never test generalisation.
"""
import os
import sys
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
import eeg3d

OUT = r"g:\codes\Ass\ML_1\project\results"
rng = np.random.default_rng(0)


def sliding_windows(T, fs, win_ms=100, step_ms=40):
    w = max(1, int(win_ms * fs / 1000))
    s = max(1, int(step_ms * fs / 1000))
    return [(i, i + w) for i in range(0, T - w + 1, s)], w


def erp_sanity(subs):
    """Grand-average posterior ERP -- confirms a genuine visual response."""
    out = {}
    for sub in subs:
        tr, _ = eeg3d.load_split(sub, "1s_250Hz")
        X = tr.reshape(-1, 64, tr.shape[-1])
        X = X - X[..., :25].mean(-1, keepdims=True)      # first 100 ms baseline
        gfp = X.std(axis=1).mean(0)                       # global field power
        t = np.arange(X.shape[-1]) / 250 * 1000
        pk = t[int(np.argmax(gfp[25:]) + 25)]
        out[sub] = {"t_ms": t.tolist(), "gfp": gfp.tolist(),
                    "peak_ms": float(pk),
                    "peak_over_baseline": float(gfp[25:].max() / gfp[:25].mean())}
        print(f"  {sub}: GFP peaks at {pk:.0f} ms, "
              f"{out[sub]['peak_over_baseline']:.2f}x baseline")
    return out


def time_resolved(sub, variant, fs, win_ms, step_ms, task="object"):
    """Cross-validated decoding accuracy in each sliding window (train split).

    Uses shrinkage-regularised LDA on the window-averaged 64-channel pattern --
    the standard estimator for time-resolved M/EEG MVPA.  It is well suited to
    the n_trials << n_features regime here and is orders of magnitude faster
    than a multinomial logistic fit per window.
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    tr, _ = eeg3d.load_split(sub, variant)
    X, y_cls, y_obj = eeg3d.flatten_trials(tr)
    y = eeg3d.colour_labels()[y_cls, y_obj] if task == "colour" else y_cls
    wins, _ = sliding_windows(X.shape[-1], fs, win_ms, step_ms)
    prof = []
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
    for a, b in wins:
        F = X[:, :, a:b].mean(-1)                       # (N, 64) window mean
        accs, baccs = [], []
        for tri, tei in skf.split(F, y):
            clf = LDA(solver="lsqr", shrinkage="auto")
            clf.fit(F[tri], y[tri])
            p = clf.predict_proba(F[tei])
            order = np.argsort(-p, 1)
            cls = clf.classes_
            hit1 = np.mean([y[tei][i] == cls[order[i, 0]] for i in range(len(tei))])
            hit5 = np.mean([y[tei][i] in cls[order[i, :5]] for i in range(len(tei))])
            accs.append((hit1 * 100, hit5 * 100))
            baccs.append(balanced_accuracy_score(y[tei], clf.predict(F[tei])) * 100)
        accs = np.array(accs)
        prof.append({"t_start_ms": a / fs * 1000, "t_end_ms": b / fs * 1000,
                     "top1": float(accs[:, 0].mean()), "top5": float(accs[:, 1].mean()),
                     "balacc": float(np.mean(baccs))})
    return prof


def cross_subject(subs, variant="1s_250Hz", n_bins=25):
    """Train on N-1 subjects, test on the held-out one (leave-one-subject-out)."""
    feats = {}
    for s in subs:
        tr, te = eeg3d.load_split(s, variant)
        te = te.mean(axis=2, keepdims=True)
        Xtr, ytr, otr = eeg3d.flatten_trials(tr)
        Xte, yte, ote = eeg3d.flatten_trials(te)
        # per-subject z-scoring is the minimal domain alignment; without it,
        # amplitude scale differences alone destroy transfer.
        f_tr = eeg3d.erp_features(Xtr, n_bins=n_bins)
        f_te = eeg3d.erp_features(Xte, n_bins=n_bins)
        mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-8
        feats[s] = ((f_tr - mu) / sd, ytr, (f_te - mu) / sd, yte)

    res = {}
    for held in subs:
        src = [s for s in subs if s != held]
        Xtr = np.concatenate([feats[s][0] for s in src])
        ytr = np.concatenate([feats[s][1] for s in src])
        Xte, yte = feats[held][2], feats[held][3]
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.003, max_iter=1500))
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xte)
        order = np.argsort(-p, 1)
        t1 = np.mean([yte[i] == clf.classes_[order[i, 0]] for i in range(len(yte))]) * 100
        t5 = np.mean([yte[i] in clf.classes_[order[i, :5]] for i in range(len(yte))]) * 100
        null = [np.mean(clf.predict(Xte) == rng.permutation(yte)) * 100 for _ in range(200)]
        res[held] = {"train_on": src, "top1": float(t1), "top5": float(t5),
                     "null_p95": float(np.percentile(null, 95)),
                     "p_value": float((np.sum(np.array(null) >= t1) + 1) / 201)}
        print(f"  LOSO -> {held}: top1={t1:5.2f} top5={t5:5.2f} "
              f"(null95={res[held]['null_p95']:.2f}, p={res[held]['p_value']:.3f})")
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = eeg3d.subjects()
    print(f"subjects: {subs}\n")
    out = {}

    print("[1] ERP sanity check (is there a visual response at all?)")
    out["erp_sanity"] = erp_sanity(subs)

    print("\n[2] Time-resolved decoding, 1 s static epoch (250 Hz)")
    out["temporal_static"] = {}
    for sub in subs:
        prof = time_resolved(sub, "1s_250Hz", 250, 100, 40, "object")
        best = max(prof, key=lambda d: d["top5"])
        out["temporal_static"][sub] = prof
        print(f"  {sub}: peak top5={best['top5']:5.2f} at "
              f"{best['t_start_ms']:.0f}-{best['t_end_ms']:.0f} ms "
              f"(chance 6.94); peak top1={max(p['top1'] for p in prof):.2f} (chance 1.39)")

    print("\n[3] Time-resolved decoding, 6 s dynamic epoch (100 Hz)")
    out["temporal_dynamic"] = {}
    for sub in subs:
        prof = time_resolved(sub, "6s_100Hz", 100, 500, 250, "object")
        best = max(prof, key=lambda d: d["top5"])
        out["temporal_dynamic"][sub] = prof
        print(f"  {sub}: peak top5={best['top5']:5.2f} at "
              f"{best['t_start_ms']:.0f}-{best['t_end_ms']:.0f} ms (chance 6.94)")

    print("\n[4] Leave-one-subject-out transfer (72-way, static)")
    out["cross_subject"] = cross_subject(subs)

    json.dump(out, open(os.path.join(OUT, "pilot_c_temporal_crosssubject.json"), "w"))
    print(f"\nsaved -> {os.path.join(OUT,'pilot_c_temporal_crosssubject.json')}")


if __name__ == "__main__":
    main()
