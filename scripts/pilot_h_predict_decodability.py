"""PILOT H -- Can we tell in advance whether a subject is decodable?

Four unrelated model families agree on the per-subject decodability ordering
(Spearman rho 0.51-0.78), so decodability is a property of the recording rather
than the decoder.  If that is true, a cheap LABEL-FREE statistic computed from
the training split alone should predict it -- which would let a BCI screen a
participant from a few minutes of data instead of 5.5 hours plus a full training
run.

Every predictor here is computed WITHOUT using category labels, so nothing leaks
from the quantity being predicted.
"""
import os
import sys
import json
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import eeg3d

OUT = r"g:\codes\Ass\ML_1\project\results"


def predictors(sub):
    """Label-free quality statistics from the training split only."""
    tr, _ = eeg3d.load_split(sub, "1s_250Hz")
    X = tr.reshape(-1, 64, tr.shape[-1]).astype(np.float64)
    n_cls, n_obj, n_rep = tr.shape[:3]
    R = tr.reshape(n_cls * n_obj, n_rep, 64, tr.shape[-1]).astype(np.float64)

    # 1. repetition reliability: correlation between the two repetitions of the
    #    SAME stimulus. High = the brain response is reproducible. Label-free.
    a, b = R[:, 0], R[:, 1]
    rel = np.mean([np.corrcoef(a[i].ravel(), b[i].ravel())[0, 1] for i in range(len(a))])

    # 2. explainable variance: between-stimulus variance over total variance
    m = R.mean(1)
    ev = float(m.var(0).mean() / (X.var(0).mean() + 1e-12))

    # 3. fraction of variance NOT captured by a slow polynomial ramp
    T = X.shape[-1]
    t = np.linspace(-1, 1, T)
    B = np.stack([t ** k for k in range(4)], 1)
    P = B @ np.linalg.pinv(B)
    Xf = X.reshape(-1, T)
    drift = float(((Xf @ P.T) ** 2).sum() / (Xf ** 2).sum())

    # 4. broadband SNR proxy: alpha-band power ratio is a standard vigilance /
    #    data-quality marker in EEG
    F = np.fft.rfft(X - X.mean(-1, keepdims=True), axis=-1)
    ps = (np.abs(F) ** 2).mean((0, 1))
    fr = np.fft.rfftfreq(T, 1 / 250)
    band = lambda lo, hi: ps[(fr >= lo) & (fr < hi)].sum()
    alpha = float(band(8, 13) / (band(1, 45) + 1e-12))

    # 5. head-motion / artefact proxy: fraction of samples beyond 5 robust SDs
    s = np.median(np.abs(X - np.median(X, -1, keepdims=True)), -1, keepdims=True) * 1.4826
    art = float((np.abs(X) > 5 * s).mean())

    return {"repetition_reliability": float(rel), "explainable_variance": ev,
            "drift_fraction": drift, "alpha_ratio": alpha, "artefact_rate": art}


def main():
    subs = eeg3d.subjects()
    # decodability = mean top-1 across the four model families (from prior runs)
    acc = {}
    d = json.load(open(os.path.join(OUT, "consolidated_full_cohort.json")))
    for r in d["per_subject"]:
        acc.setdefault(r["sub"], []).append(r["object72"]["top1"])
    for f, key in [("model_final_ensemble.json", "per_subject"),
                   ("model_gputest.json", "per_subject"),
                   ("model_shallow_pooled.json", "pooled")]:
        p = os.path.join(OUT, f)
        if not os.path.exists(p):
            continue
        dd = json.load(open(p))
        for s, v in dd[key].items():
            acc.setdefault(s, []).append(v["top1"])
    y = np.array([np.mean(acc[s]) for s in subs])

    print("computing label-free predictors")
    P = {s: predictors(s) for s in subs}
    for s in subs:
        print(f"  {s} done", flush=True)
    keys = list(P[subs[0]])

    print(f"\n{'predictor':26s}{'Spearman rho':>14s}{'p':>10s}")
    print("=" * 52)
    res = {}
    for k in keys:
        x = np.array([P[s][k] for s in subs])
        rho, pv = stats.spearmanr(x, y)
        res[k] = {"rho": float(rho), "p": float(pv)}
        star = " *" if pv < .05 else ""
        print(f"{k:26s}{rho:+14.3f}{pv:10.4f}{star}")

    # combined: leave-one-subject-out linear prediction from all predictors
    from sklearn.linear_model import RidgeCV
    X = np.array([[P[s][k] for k in keys] for s in subs])
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    pred = np.zeros(len(subs))
    for i in range(len(subs)):
        m = np.ones(len(subs), bool); m[i] = False
        pred[i] = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(X[m], y[m]).predict(X[i:i + 1])[0]
    rho, pv = stats.spearmanr(pred, y)
    print("-" * 52)
    print(f"{'ALL, leave-one-subject-out':26s}{rho:+14.3f}{pv:10.4f}"
          f"{' *' if pv < .05 else ''}")
    res["combined_loso"] = {"rho": float(rho), "p": float(pv)}

    print(f"\n{'subject':9s}{'predicted':>11s}{'actual':>9s}")
    for s, pr, ac in sorted(zip(subs, pred, y), key=lambda t: -t[2]):
        print(f"{s:9s}{pr:11.2f}{ac:9.2f}")

    json.dump({"predictors": P, "decodability": dict(zip(subs, y.tolist())),
               "correlations": res},
              open(os.path.join(OUT, "pilot_h_predict_decodability.json"), "w"), indent=2)
    print(f"\nsaved -> results/pilot_h_predict_decodability.json")


if __name__ == "__main__":
    main()
