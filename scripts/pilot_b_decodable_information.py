"""PILOT B -- How many bits about the stimulus does EEG-3D actually carry?

Neuro-3D and BrainGS report 72-way object accuracy of 5.91% / 6.48% with large
deep encoders.  We ask what a *simple, well-regularised linear* decoder gets,
and convert every result into bits of mutual information so the numbers can be
compared against the ~6.17 bits needed to name the object category.

Tasks
  1. 72-way object category      (chance 1.39%)
  2.  6-way dominant colour      (chance 16.67%)
  3.  continuous shape descriptors decoded by ridge regression
Every number is accompanied by a permutation null (labels shuffled) so we can
state significance rather than eyeball it against chance.
"""
import os
import sys
import json
import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(__file__))
import eeg3d

OUT = r"g:\codes\Ass\ML_1\project\results"
N_PERM = 200
rng = np.random.default_rng(0)


def info_transfer_bits(prob, y, K):
    """Information actually transferred to the decoder, in bits/trial.

    log2(K) - E[-log2 p(y_true)].  This is a strictly proper scoring rule: it is
    0 for a uniform predictor, log2(K) for a perfect confident one, and NEGATIVE
    for a confidently wrong one.  Unlike the plug-in MI of a 72x72 confusion
    matrix estimated from 144 trials -- which is dominated by small-sample bias
    (nearly every cell is 0 or 1) -- this is well behaved at our sample size.
    """
    p = np.clip(prob[np.arange(len(y)), y], 1e-12, 1.0)
    return float(np.log2(K) - np.mean(-np.log2(p)))


def topk(prob, y, ks=(1, 5)):
    order = np.argsort(-prob, axis=1)
    return {f"top{k}": float(np.mean([y[i] in order[i, :k] for i in range(len(y))]) * 100)
            for k in ks}


def shape_descriptors():
    """Low-dimensional, interpretable geometry of every object (72,10,D)."""
    import glob
    files = sorted(glob.glob(os.path.join(eeg3d.ROOT, "point_cloud_simple", "*.npy")))
    feats = []
    for f in files:
        p = np.load(f)[:, :3].astype(np.float64)
        p = p - p.mean(0)
        p = p / np.max(np.linalg.norm(p, axis=1))
        ev = np.sort(np.linalg.eigvalsh(np.cov(p.T)))[::-1]
        ev = ev / ev.sum()
        ext = p.max(0) - p.min(0)
        r = np.linalg.norm(p, axis=1)
        feats.append([
            ev[1] / ev[0],                    # elongation  (planarity axis 2/1)
            ev[2] / ev[0],                    # flatness    (axis 3/1)
            ext[2] / (ext[0] + ext[1] + 1e-9),  # verticality
            r.mean(),                          # compactness / fill
            r.std(),                           # radial spread
            float(np.abs(p[:, 0]).mean() / (np.abs(p[:, 2]).mean() + 1e-9)),  # aspect
        ])
    return np.array(feats).reshape(72, 10, -1)


DESC_NAMES = ["elongation", "flatness", "verticality", "compactness",
              "radial_spread", "aspect_ratio"]


def build(sub, variant, n_bins, feat="erp"):
    tr, te = eeg3d.load_split(sub, variant)
    te = te.mean(axis=2, keepdims=True)        # official protocol averages test reps
    f = (lambda a: eeg3d.erp_features(a, n_bins=n_bins)) if feat == "erp" \
        else (lambda a: eeg3d.cov_features(a))
    Xtr, ytr, otr = eeg3d.flatten_trials(tr)
    Xte, yte, ote = eeg3d.flatten_trials(te)
    return f(Xtr), ytr, otr, f(Xte), yte, ote


def run_subject(sub, variant="1s_250Hz", n_bins=25, feat="erp"):
    Xtr, ytr, otr, Xte, yte, ote = build(sub, variant, n_bins, feat)
    res = {"sub": sub, "variant": variant, "feat": feat,
           "n_train": len(ytr), "n_test": len(yte), "dim": Xtr.shape[1]}

    clf = make_pipeline(StandardScaler(), PCA(n_components=min(200, len(ytr) - 1)),
                        LogisticRegression(C=0.01, max_iter=2000,
                                           multi_class="multinomial"))
    # ---- task 1: 72-way category ------------------------------------------- #
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)
    res["object72"] = topk(prob, yte, (1, 5))
    res["object72"]["info_bits"] = info_transfer_bits(prob, yte, 72)
    res["object72"]["info_bits_max"] = float(np.log2(72))
    null = [np.mean(clf.predict(Xte) == rng.permutation(yte)) * 100
            for _ in range(N_PERM)]
    res["object72"]["null_top1_mean"] = float(np.mean(null))
    res["object72"]["null_top1_p95"] = float(np.percentile(null, 95))
    res["object72"]["p_value"] = float(
        (np.sum(np.array(null) >= res["object72"]["top1"]) + 1) / (N_PERM + 1))

    # ---- task 2: 6-way dominant colour -------------------------------------- #
    cl = eeg3d.colour_labels()
    ctr = cl[ytr, otr]
    cte = cl[yte, ote + 8]                     # test objects are index 8,9
    clf_c = make_pipeline(StandardScaler(), PCA(n_components=min(200, len(ytr) - 1)),
                          LogisticRegression(C=0.01, max_iter=2000))
    clf_c.fit(Xtr, ctr)
    pc = clf_c.predict_proba(Xte)
    classes = clf_c.classes_
    idx = {c: i for i, c in enumerate(classes)}
    cte_i = np.array([idx[c] for c in cte])
    res["colour6"] = topk(pc, cte_i, (1, 2))
    res["colour6"]["info_bits"] = info_transfer_bits(pc, cte_i, len(classes))
    # The colour classes in EEG-3D are severely imbalanced.  Both published
    # papers score colour against uniform chance (1/6 = 16.67%); the correct
    # reference is the constant predictor that always emits the majority class.
    cnt = np.bincount(cte_i, minlength=len(classes))
    order = np.sort(cnt)[::-1]
    res["colour6"]["uniform_chance"] = 100.0 / len(classes)
    res["colour6"]["majority_top1"] = float(order[0] / cnt.sum() * 100)
    res["colour6"]["majority_top2"] = float(order[:2].sum() / cnt.sum() * 100)
    from sklearn.metrics import balanced_accuracy_score
    res["colour6"]["balanced_acc"] = float(
        balanced_accuracy_score(cte_i, pc.argmax(1)) * 100)
    res["colour6"]["balanced_chance"] = 100.0 / len(classes)

    # ---- task 3: continuous shape descriptors ------------------------------- #
    D = shape_descriptors()
    dtr = D[ytr, otr]
    dte = D[yte, ote + 8]
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    p = PCA(n_components=min(200, len(ytr) - 1)).fit(Ztr)
    Ztr, Zte = p.transform(Ztr), p.transform(Zte)
    res["shape_descriptors"] = {}
    for j, nm in enumerate(DESC_NAMES):
        m = RidgeCV(alphas=np.logspace(0, 6, 25)).fit(Ztr, dtr[:, j])
        pred = m.predict(Zte)
        r = float(np.corrcoef(pred, dte[:, j])[0, 1])
        nulls = [float(np.corrcoef(rng.permutation(pred), dte[:, j])[0, 1])
                 for _ in range(N_PERM)]
        res["shape_descriptors"][nm] = {
            "r": r, "null_r_p95": float(np.percentile(nulls, 95)),
            "p_value": float((np.sum(np.array(nulls) >= r) + 1) / (N_PERM + 1))}
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = eeg3d.subjects()
    print("subjects found:", subs)
    all_res = []
    for sub in subs:
        for variant, nb in [("1s_250Hz", 25), ("6s_100Hz", 30)]:
            r = run_subject(sub, variant, nb)
            all_res.append(r)
            o, c = r["object72"], r["colour6"]
            print(f"{sub} {variant:9s} | obj72 top1={o['top1']:5.2f} top5={o['top5']:5.2f} "
                  f"(null95={o['null_top1_p95']:.2f}, p={o['p_value']:.3f}, "
                  f"info={o['info_bits']:+.3f}/{o['info_bits_max']:.2f} bits)")
            print(f"{'':22s}| colour top1={c['top1']:5.2f} top2={c['top2']:5.2f} "
                  f"balacc={c['balanced_acc']:5.2f} "
                  f"[majority baseline top1={c['majority_top1']:.2f} "
                  f"top2={c['majority_top2']:.2f}]")
            print(f"{'':22s}| shape r: " + ", ".join(
                f"{k}={v['r']:+.3f}{'*' if v['p_value'] < 0.05 else ''}"
                for k, v in r["shape_descriptors"].items()))
    json.dump(all_res, open(os.path.join(OUT, "pilot_b_decodable_information.json"), "w"),
              indent=2)
    print(f"\nsaved -> {os.path.join(OUT,'pilot_b_decodable_information.json')}")


if __name__ == "__main__":
    main()
