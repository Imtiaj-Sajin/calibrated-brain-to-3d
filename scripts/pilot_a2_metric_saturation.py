"""PILOT A2 -- Are the reported 3D metrics discriminative at all?

Neuro-3D reports F1 = 77.01 on EEG-3D but never releases the F1 threshold tau.
We sweep tau and ask: at whatever tau reproduces F1 ~ 77 for a *good* match,
what does a completely stimulus-blind fixed shape score?  If the blind baseline
also scores ~77, the metric cannot distinguish decoding from hallucination.

We also measure the metric's discriminability directly: the separation between
same-object, same-category and different-category pairs.
"""
import os
import glob
import json
import numpy as np
from scipy.spatial import cKDTree

DATA = r"g:\codes\Ass\ML_1\project\data\raw"
OUT = r"g:\codes\Ass\ML_1\project\results"
NPTS = 2048
rng = np.random.default_rng(0)
TAUS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]


def pc_norm(pc):
    xyz = pc[:, :3] - np.mean(pc[:, :3], axis=0)
    return xyz / np.max(np.sqrt(np.sum(xyz ** 2, axis=1)))


def load():
    files = sorted(glob.glob(os.path.join(DATA, "point_cloud_simple", "*.npy")))
    names, xyz = [], []
    for f in files:
        base = os.path.basename(f)[:-4]
        pc = pc_norm(np.load(f).astype(np.float64))
        xyz.append(pc[rng.choice(pc.shape[0], NPTS, replace=False)])
        names.append(base)
    cats = np.array([n.rsplit("_", 1)[0] for n in names])
    idx = np.array([int(n.rsplit("_", 1)[1]) for n in names])
    return names, cats, idx, np.stack(xyz)


def f1_curve(tree_a, tree_b, A, B):
    d_ab, _ = tree_b.query(A, k=1)
    d_ba, _ = tree_a.query(B, k=1)
    out = {}
    for tau in TAUS:
        p, r = (d_ab < tau).mean(), (d_ba < tau).mean()
        out[tau] = 0.0 if p + r == 0 else 2 * p * r / (p + r) * 100
    cd = (d_ab ** 2).mean() + (d_ba ** 2).mean()
    return out, cd


def main():
    os.makedirs(OUT, exist_ok=True)
    names, cats, idx, XYZ = load()
    trees = [cKDTree(x) for x in XYZ]
    te = np.where(idx >= 8)[0]
    tr = np.where(idx < 8)[0]

    # the single fixed shape found in pilot A (zero neural information)
    medoid = names.index("fish_03")

    conditions = {}

    # (a) blind fixed shape vs every test object
    conditions["blind fixed shape (fish_03)"] = [
        f1_curve(trees[medoid], trees[t], XYZ[medoid], XYZ[t]) for t in te]

    # (b) oracle category medoid  (perfect 72-way classifier + retrieval)
    cat_proto = {}
    for c in sorted(set(cats)):
        m = [i for i in tr if cats[i] == c]
        cat_proto[c] = m[0]
    conditions["oracle category prototype"] = [
        f1_curve(trees[cat_proto[cats[t]]], trees[t], XYZ[cat_proto[cats[t]]], XYZ[t])
        for t in te]

    # (c) a genuinely near-perfect match: the object jittered slightly
    jit = []
    for t in te:
        noisy = XYZ[t] + rng.normal(0, 0.02, XYZ[t].shape)
        jit.append(f1_curve(cKDTree(noisy), trees[t], noisy, XYZ[t]))
    conditions["same object + 0.02 jitter"] = jit

    # (d) different-category random pair (pure chance level)
    conditions["random different-category pair"] = [
        f1_curve(trees[r], trees[t], XYZ[r], XYZ[t])
        for t, r in zip(te, rng.choice(tr, len(te)))]

    print(f"{'condition':34s} " + " ".join(f"t={t:<5g}" for t in TAUS) + "   CD_L2x100")
    table = {}
    for k, v in conditions.items():
        f1s = {tau: float(np.mean([x[0][tau] for x in v])) for tau in TAUS}
        cd = float(np.mean([x[1] for x in v]) * 100)
        table[k] = {"f1": f1s, "CD_L2_x100": cd}
        print(f"{k:34s} " + " ".join(f"{f1s[t]:6.1f}" for t in TAUS) + f"   {cd:8.3f}")

    # ---- discriminability: can CD tell same-category from different-category? --
    same, diff = [], []
    for t in rng.choice(te, 60, replace=False):
        sc = [i for i in tr if cats[i] == cats[t]]
        dc = [i for i in tr if cats[i] != cats[t]]
        same.append(f1_curve(trees[rng.choice(sc)], trees[t],
                             XYZ[rng.choice(sc)], XYZ[t])[1])
        diff.append(f1_curve(trees[rng.choice(dc)], trees[t],
                             XYZ[rng.choice(dc)], XYZ[t])[1])
    same, diff = np.array(same), np.array(diff)
    d_prime = (diff.mean() - same.mean()) / np.sqrt((diff.var() + same.var()) / 2)
    print(f"\nCD same-category  {same.mean()*100:.3f} +- {same.std()*100:.3f}")
    print(f"CD diff-category  {diff.mean()*100:.3f} +- {diff.std()*100:.3f}")
    print(f"effect size d' = {d_prime:.3f}  "
          f"(overlap: {np.mean(same[:, None] > diff[None, :])*100:.1f}% of same-cat "
          f"pairs are WORSE than a random different-cat pair)")

    json.dump({"f1_sweep": table, "taus": TAUS,
               "discriminability": {"cd_same_cat_x100": float(same.mean() * 100),
                                    "cd_diff_cat_x100": float(diff.mean() * 100),
                                    "d_prime": float(d_prime),
                                    "overlap_pct": float(np.mean(same[:, None] > diff[None, :]) * 100)}},
              open(os.path.join(OUT, "pilot_a2_metric_saturation.json"), "w"), indent=2)
    print(f"\nsaved -> {os.path.join(OUT,'pilot_a2_metric_saturation.json')}")


if __name__ == "__main__":
    main()
