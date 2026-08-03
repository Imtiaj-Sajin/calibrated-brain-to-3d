"""A shallow, heavily-regularised pooled decoder.

The deep model overfits catastrophically (93.7% train / 1.74% test), which is
what 0.2 bits of signal and 1.9M parameters predicts.  This tests the SAME
hypothesis -- does pooling subjects help? -- with a model whose capacity is
matched to the signal.

Design:
  * cubic detrend + robust scaling      (drift suppression, Lever 1)
  * per-subject whitening of the feature space  (domain alignment, Lever 2)
  * time-binned ERP over the informative window
  * one pooled multinomial logistic regression across all subjects

Compared head-to-head against per-subject models on identical features, so the
pooling effect is isolated from everything else.
"""
import os
import sys
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from data import all_subjects, colour_grid, detrend, robust_scale, EEG as EEGDIR

OUT = r"g:\codes\Ass\ML_1\project\results"
rng = np.random.default_rng(0)
N_PERM = 500


def load(sub, train, objects=None):
    tag = "train" if train else "test"
    s = np.load(os.path.join(EEGDIR, sub, f"{sub}_{tag}_data_1s_250Hz.npy"))
    if not train:
        s = s.mean(axis=2, keepdims=True)
    if objects is not None:
        s = s[:, objects]
    n_cls, n_obj, n_rep = s.shape[:3]
    X = s.reshape(-1, 64, s.shape[-1]).astype(np.float32)
    X = robust_scale(detrend(X, 3))
    y = np.repeat(np.arange(n_cls), n_obj * n_rep)
    ids = np.array(objects) if objects is not None else np.arange(n_obj)
    o = np.tile(np.repeat(ids, n_rep), n_cls) + (0 if train else 8)
    return X, y, o


def feats(X, n_bins=20):
    T = X.shape[-1]
    e = np.linspace(0, T, n_bins + 1).astype(int)
    B = np.stack([X[..., e[i]:e[i + 1]].mean(-1) for i in range(n_bins)], -1)
    B = B - B.mean(-1, keepdims=True)
    return B.reshape(len(B), -1)


def whiten_fit(F):
    mu, sd = F.mean(0), F.std(0) + 1e-8
    return mu, sd


def score(prob, y, ks=(1, 5)):
    o = np.argsort(-prob, 1)
    return {f"top{k}": float(np.mean([y[i] in o[i, :k] for i in range(len(y))]) * 100)
            for k in ks}


def perm_p(pred, y, obs):
    null = np.array([np.mean(pred == rng.permutation(y)) * 100 for _ in range(N_PERM)])
    return float((np.sum(null >= obs) + 1) / (N_PERM + 1)), float(np.percentile(null, 95))


def main():
    subs = all_subjects()
    col_grid = colour_grid()
    print(f"cohort: {len(subs)} subjects\n")

    # ---------------- gather features, whitened per subject ----------------- #
    TR, TE = {}, {}
    for s in subs:
        Xtr, ytr, otr = load(s, True)
        Xte, yte, ote = load(s, False)
        Ftr, Fte = feats(Xtr), feats(Xte)
        mu, sd = whiten_fit(Ftr)
        TR[s] = ((Ftr - mu) / sd, ytr, otr)
        TE[s] = ((Fte - mu) / sd, yte, ote)
    d = TR[subs[0]][0].shape[1]
    print(f"feature dim {d}, {len(TR[subs[0]][1])} train / {len(TE[subs[0]][1])} test per subject\n")

    results = {"per_subject": {}, "pooled": {}}

    # ---------------- (a) per-subject models (published setting) ------------ #
    print("PER-SUBJECT models (the published setting)")
    ps = []
    for s in subs:
        Ftr, ytr, otr = TR[s]; Fte, yte, ote = TE[s]
        clf = LogisticRegression(C=.01, max_iter=3000).fit(Ftr, ytr)
        p = clf.predict_proba(Fte)
        r = score(p, yte)
        pv, n95 = perm_p(p.argmax(1), yte, r["top1"])
        cc = LDA(solver="lsqr", shrinkage="auto").fit(Ftr, col_grid[ytr, otr])
        cp = cc.predict(Fte); ctrue = col_grid[yte, ote]
        r.update(p=pv, colour_top1=float((cp == ctrue).mean() * 100),
                 colour_bal=float(balanced_accuracy_score(ctrue, cp) * 100))
        results["per_subject"][s] = r; ps.append(r)
        print(f"  {s}: obj {r['top1']:5.2f}/{r['top5']:5.2f} p={pv:.3f} | "
              f"col {r['colour_top1']:5.2f} (bal {r['colour_bal']:5.2f})")
    mean = lambda k: float(np.mean([r[k] for r in ps]))
    results["per_subject_mean"] = {k: mean(k) for k in
                                   ("top1", "top5", "colour_top1", "colour_bal")}
    results["per_subject_mean"]["n_significant"] = int(sum(r["p"] < .05 for r in ps))

    # ---------------- (b) pooled model -------------------------------------- #
    print("\nPOOLED model (all subjects, one classifier)")
    Xtr = np.concatenate([TR[s][0] for s in subs])
    ytr = np.concatenate([TR[s][1] for s in subs])
    otr = np.concatenate([TR[s][2] for s in subs])
    print(f"  pooled training set: {len(ytr)} trials ({len(ytr)//len(subs)}x per subject)")
    clf = LogisticRegression(C=.003, max_iter=3000).fit(Xtr, ytr)
    cc = LDA(solver="lsqr", shrinkage="auto").fit(Xtr, col_grid[ytr, otr])

    pooled = []
    for s in subs:
        Fte, yte, ote = TE[s]
        p = clf.predict_proba(Fte)
        r = score(p, yte)
        pv, _ = perm_p(p.argmax(1), yte, r["top1"])
        cp = cc.predict(Fte); ctrue = col_grid[yte, ote]
        r.update(p=pv, colour_top1=float((cp == ctrue).mean() * 100),
                 colour_bal=float(balanced_accuracy_score(ctrue, cp) * 100))
        results["pooled"][s] = r; pooled.append(r)
        print(f"  {s}: obj {r['top1']:5.2f}/{r['top5']:5.2f} p={pv:.3f} | "
              f"col {r['colour_top1']:5.2f} (bal {r['colour_bal']:5.2f})")
    mean = lambda k: float(np.mean([r[k] for r in pooled]))
    results["pooled_mean"] = {k: mean(k) for k in
                              ("top1", "top5", "colour_top1", "colour_bal")}
    results["pooled_mean"]["n_significant"] = int(sum(r["p"] < .05 for r in pooled))

    # ---------------- summary ----------------------------------------------- #
    a, b = results["per_subject_mean"], results["pooled_mean"]
    print("\n" + "=" * 76)
    print(f"{'':22s}{'obj@1':>8s}{'obj@5':>8s}{'col@1':>8s}{'col bal':>9s}{'#sig':>7s}")
    print("=" * 76)
    print(f"{'chance / majority':22s}{1.39:8.2f}{6.94:8.2f}{41.67:8.2f}{16.67:9.2f}")
    print(f"{'Neuro-3D  CVPR25':22s}{5.91:8.2f}{16.30:8.2f}{39.93:8.2f}{'—':>9s}{'—':>7s}")
    print(f"{'BrainGS   CVPR26':22s}{6.48:8.2f}{18.75:8.2f}{42.20:8.2f}{'—':>9s}{'—':>7s}")
    print("-" * 76)
    print(f"{'ours, per-subject':22s}{a['top1']:8.2f}{a['top5']:8.2f}"
          f"{a['colour_top1']:8.2f}{a['colour_bal']:9.2f}{a['n_significant']:5d}/12")
    print(f"{'ours, POOLED':22s}{b['top1']:8.2f}{b['top5']:8.2f}"
          f"{b['colour_top1']:8.2f}{b['colour_bal']:9.2f}{b['n_significant']:5d}/12")
    print("=" * 76)
    print(f"pooling effect: obj@1 {b['top1']-a['top1']:+.2f}, "
          f"obj@5 {b['top5']-a['top5']:+.2f}")
    from scipy import stats
    t = stats.ttest_rel([r["top1"] for r in pooled], [r["top1"] for r in ps])
    print(f"paired t-test over subjects: t={t.statistic:+.2f}, p={t.pvalue:.4f}")
    results["pooling_effect"] = {"d_top1": b["top1"] - a["top1"],
                                 "d_top5": b["top5"] - a["top5"],
                                 "t": float(t.statistic), "p": float(t.pvalue)}
    json.dump(results, open(os.path.join(OUT, "model_shallow_pooled.json"), "w"), indent=2)
    print(f"\nsaved -> {os.path.join(OUT,'model_shallow_pooled.json')}")


if __name__ == "__main__":
    main()
