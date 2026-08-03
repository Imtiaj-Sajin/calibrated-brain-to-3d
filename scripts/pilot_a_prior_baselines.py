"""PILOT A -- How much of "brain-to-3D reconstruction" is actually the brain?

Both Neuro-3D (CVPR'25) and BrainGS (CVPR'26) report strong 3D reconstruction
metrics (Chamfer Distance, F1, EMD, SSIM) on EEG-3D, while their *semantic*
decoding from the same EEG is near floor (5.91% / 6.48% top-1 over 72 classes,
chance 1.39%).  That combination is only possible if the reconstruction metrics
are largely insensitive to which object was actually perceived.

This script quantifies that by running STIMULUS-BLIND baselines: predictors that
receive **zero** EEG input and therefore carry zero neural information.  If they
approach published numbers, the metrics do not measure neural decoding.

Protocol follows the official Neuro-3D dataloader exactly:
  * split   : objects 00-07 = train, 08-09 = test (144 test objects)
  * pc_norm : centre by centroid, scale by max radius (unit sphere)
  * "Top-1 of 5 samples": Neuro-3D reports the best of 5 generated samples, so
    every stochastic baseline is also given a best-of-5 draw (matched control).
"""
import os
import glob
import json
import numpy as np
from scipy.spatial import cKDTree

DATA = r"g:\codes\Ass\ML_1\project\data\raw"
OUT = r"g:\codes\Ass\ML_1\project\results"
NPTS = 2048           # points used for metric computation (standard practice)
SEED = 0
rng = np.random.default_rng(SEED)


def pc_norm(pc):
    """Exactly the normalisation in neuro-3D/eeg_data_process/EEGdataset.py."""
    xyz = pc[:, :3]
    other = pc[:, 3:]
    xyz = xyz - np.mean(xyz, axis=0)
    xyz = xyz / np.max(np.sqrt(np.sum(xyz ** 2, axis=1)))
    return np.concatenate((xyz, (other - 0.5) * 2), axis=1)


def load_all():
    files = sorted(glob.glob(os.path.join(DATA, "point_cloud_simple", "*.npy")))
    assert len(files) == 720, len(files)
    names, xyz, rgb, cats = [], [], [], []
    for f in files:
        base = os.path.basename(f)[:-4]
        cat, idx = base.rsplit("_", 1)
        pc = pc_norm(np.load(f).astype(np.float64))
        sel = rng.choice(pc.shape[0], NPTS, replace=False)
        names.append(base); cats.append(cat)
        xyz.append(pc[sel, :3]); rgb.append(pc[0, 3:])   # simple = one colour/object
    return names, np.array(cats), np.stack(xyz), np.stack(rgb), \
        np.array([int(n.rsplit("_", 1)[1]) for n in names])


def chamfer(a_tree, b_tree, A, B):
    """Returns (CD_L2, CD_L1, F1@0.01, F1@0.02).

    CD_L2 = mean_x min_y ||x-y||^2 + mean_y min_x ||x-y||^2   (PVD/LION convention)
    CD_L1 = mean_x min_y ||x-y||   + mean_y min_x ||x-y||
    """
    d_ab, _ = b_tree.query(A, k=1)      # A -> B
    d_ba, _ = a_tree.query(B, k=1)      # B -> A
    cd_l2 = (d_ab ** 2).mean() + (d_ba ** 2).mean()
    cd_l1 = d_ab.mean() + d_ba.mean()
    out = [cd_l2, cd_l1]
    for tau in (0.01, 0.02):
        prec = (d_ab < tau).mean()
        rec = (d_ba < tau).mean()
        out.append(0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec) * 100)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    names, cats, XYZ, RGB, obj_idx = load_all()
    trees = [cKDTree(x) for x in XYZ]
    is_test = obj_idx >= 8
    te = np.where(is_test)[0]
    tr = np.where(~is_test)[0]
    print(f"train {len(tr)} objects, test {len(te)} objects, {len(set(cats))} categories")

    def pair(i, j):
        return chamfer(trees[i], trees[j], XYZ[i], XYZ[j])

    # ---- pick the single global medoid of the training set (zero information) --
    cand = rng.choice(tr, 60, replace=False)
    ref = rng.choice(tr, 150, replace=False)
    med_cost = [np.mean([pair(c, r)[0] for r in ref if r != c]) for c in cand]
    medoid = cand[int(np.argmin(med_cost))]
    print(f"global medoid = {names[medoid]}")

    # ---- per-category medoid (oracle-category prototype) ----------------------
    cat_medoid = {}
    for c in sorted(set(cats)):
        members = [i for i in tr if cats[i] == c]
        cost = [np.mean([pair(m, o)[0] for o in members if o != m]) for m in members]
        cat_medoid[c] = members[int(np.argmin(cost))]

    results = {}

    def record(tag, per_test):
        arr = np.array(per_test)
        results[tag] = {
            "CD_L2_x100": float(arr[:, 0].mean() * 100),
            "CD_L1_x100": float(arr[:, 1].mean() * 100),
            "F1@0.01": float(arr[:, 2].mean()),
            "F1@0.02": float(arr[:, 3].mean()),
            "n": len(arr),
        }
        r = results[tag]
        print(f"{tag:38s} CD_L2x100={r['CD_L2_x100']:7.3f}  "
              f"CD_L1x100={r['CD_L1_x100']:7.3f}  "
              f"F1@.01={r['F1@0.01']:6.2f}  F1@.02={r['F1@0.02']:6.2f}")

    # B1: one fixed shape for every test object -- ZERO neural information
    record("B1 global medoid (fixed shape)", [pair(medoid, t) for t in te])

    # B2: a random training object per test object -- ZERO neural information
    record("B2 random train object (1 draw)",
           [pair(rng.choice(tr), t) for t in te])

    # B3: best of 5 random training objects -- matches Neuro-3D's "top-1 of 5"
    b3 = []
    for t in te:
        draws = [pair(c, t) for c in rng.choice(tr, 5, replace=False)]
        b3.append(min(draws, key=lambda d: d[0]))
    record("B3 best-of-5 random train (matched)", b3)

    # B4: unit sphere shell -- a generic 3D blob, no dataset knowledge at all
    v = rng.normal(size=(NPTS, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    sph_tree = cKDTree(v)
    record("B4 unit sphere shell",
           [chamfer(sph_tree, trees[t], v, XYZ[t]) for t in te])

    # B5: ORACLE category prototype -- upper bound of perfect 72-way classification
    record("B5 ORACLE category medoid",
           [pair(cat_medoid[cats[t]], t) for t in te])

    # B6: ORACLE best-of-5 within the true category
    b6 = []
    for t in te:
        members = [i for i in tr if cats[i] == cats[t]]
        draws = [pair(c, t) for c in rng.choice(members, 5, replace=False)]
        b6.append(min(draws, key=lambda d: d[0]))
    record("B6 ORACLE cat, best-of-5", b6)

    # B7: ORACLE exact -- the other test object of the same category (identity UB)
    b7 = []
    for t in te:
        sib = [i for i in te if cats[i] == cats[t] and i != t]
        b7.append(pair(sib[0], t))
    record("B7 ORACLE sibling test object", b7)

    published = {
        "Neuro-3D (CVPR'25) reported": {"CD_x100": 5.35, "F1": 77.01},
        "BrainGS (CVPR'26) reported": {"CD": 2.318},
    }
    with open(os.path.join(OUT, "pilot_a_prior_baselines.json"), "w") as f:
        json.dump({"baselines": results, "published": published,
                   "global_medoid": names[medoid], "n_points": NPTS}, f, indent=2)
    print(f"\nsaved -> {os.path.join(OUT, 'pilot_a_prior_baselines.json')}")


if __name__ == "__main__":
    main()
