"""PILOT D -- The constructive half: what SHOULD a decoder output under
genuine uncertainty?

Current brain-to-3D systems emit one sharp object.  But if the neural posterior
over object identity is nearly flat (which pilots B/C show it is), emitting a
sharp sample is both scientifically dishonest *and* provably suboptimal for the
very metrics the field reports.

Under a squared-error-like metric (Chamfer on a fixed support), the risk-minimising
estimator given a posterior p(c | EEG) is the posterior BARYCENTRE, not a draw
from p.  We test this directly: we simulate posteriors whose top-1 accuracy is
swept across the realistic range (1.4% chance -> 100% oracle) and compare

  (a) argmax retrieval           - what a classifier-then-retrieve pipeline does
  (b) single posterior sample    - what a conditional generative model does
  (c) best-of-5 samples          - Neuro-3D's reported protocol
  (d) posterior barycentre       - the risk-minimising estimator (ours)

If (d) dominates across the whole realistic range, then a calibrated posterior +
barycentre readout should beat published numbers *without any new neural
information at all* -- and the honest output is a distribution, not an object.
"""
import os
import sys
import glob
import json
import numpy as np
from scipy.spatial import cKDTree

OUT = r"g:\codes\Ass\ML_1\project\results"
DATA = r"g:\codes\Ass\ML_1\project\data\raw"
RES = 48          # voxel grid resolution for the barycentre
NPTS = 2048
N_DRAWS = 5       # posterior realisations per test object (variance reduction)
rng = np.random.default_rng(0)


def pc_norm(p):
    p = p - p.mean(0)
    return p / np.max(np.linalg.norm(p, axis=1))


def load():
    files = sorted(glob.glob(os.path.join(DATA, "point_cloud_simple", "*.npy")))
    names = [os.path.basename(f)[:-4] for f in files]
    P = np.stack([pc_norm(np.load(f)[:, :3].astype(np.float64)) for f in files])
    cats = np.array([n.rsplit("_", 1)[0] for n in names])
    idx = np.array([int(n.rsplit("_", 1)[1]) for n in names])
    ucats = sorted(set(cats))
    cat_id = np.array([ucats.index(c) for c in cats])
    return P, cat_id, idx, ucats


def voxelize(pts):
    """Soft occupancy grid in [-1,1]^3."""
    g = np.zeros((RES, RES, RES))
    v = np.clip(((pts + 1) / 2 * RES).astype(int), 0, RES - 1)
    g[v[:, 0], v[:, 1], v[:, 2]] = 1.0
    return g


def grid_to_points(g, n=NPTS):
    """Sample n points proportional to (soft) occupancy mass."""
    f = g.ravel()
    if f.sum() <= 0:
        return rng.normal(0, .3, (n, 3))
    p = f / f.sum()
    k = rng.choice(len(f), n, p=p)
    ijk = np.stack(np.unravel_index(k, g.shape), 1).astype(float)
    ijk += rng.random((n, 3))                      # jitter within the voxel
    return ijk / RES * 2 - 1


def cd(A, B, tb=None):
    tb = tb or cKDTree(B)
    d1, _ = tb.query(A, k=1)
    d2, _ = cKDTree(A).query(B, k=1)
    return (d1 ** 2).mean() + (d2 ** 2).mean()


def simulated_posterior(true_c, K, acc, sharp=8.0):
    """A posterior over K categories whose expected top-1 accuracy is ~acc."""
    logits = rng.gumbel(size=K)
    if rng.random() < acc:
        logits[true_c] = logits.max() + abs(rng.normal(1.0, .3))
    p = np.exp(sharp * (logits - logits.max()))
    return p / p.sum()


def main():
    os.makedirs(OUT, exist_ok=True)
    P, cat_id, idx, ucats = load()
    K = len(ucats)
    tr = np.where(idx < 8)[0]
    te = np.where(idx >= 8)[0]

    # per-category voxel prototype, built from training objects only
    proto_grid = np.zeros((K, RES, RES, RES))
    proto_pts = []
    for c in range(K):
        m = [i for i in tr if cat_id[i] == c]
        proto_grid[c] = np.mean([voxelize(P[i]) for i in m], axis=0)
        proto_pts.append(grid_to_points(proto_grid[c]))
    proto_pts = np.stack(proto_pts)
    te_trees = {t: cKDTree(P[t][rng.choice(8192, NPTS, replace=False)]) for t in te}
    te_pts = {t: P[t][rng.choice(8192, NPTS, replace=False)] for t in te}

    accs = [0.0139, 0.03, 0.0591, 0.0648, 0.10, 0.20, 0.40, 0.70, 1.0]
    rows = []
    for acc in accs:
        r = {"argmax": [], "sample": [], "best5": [], "bary": []}
        realised, n = 0, 0
        for t in te:
            c_true = cat_id[t]
            gt = te_pts[t]; tree = te_trees[t]
            for _ in range(N_DRAWS):
                p = simulated_posterior(c_true, K, acc)
                realised += int(p.argmax() == c_true); n += 1

                r["argmax"].append(cd(proto_pts[p.argmax()], gt, tree))
                r["sample"].append(cd(proto_pts[rng.choice(K, p=p)], gt, tree))
                # Neuro-3D's "top-1 of 5": five draws, the one the model itself
                # scores highest is kept.  Selecting by CD instead would need the
                # ground truth and is not a deployable procedure.
                five = rng.choice(K, 5, p=p)
                r["best5"].append(cd(proto_pts[five[np.argmax(p[five])]], gt, tree))

                # posterior barycentre: expected occupancy under p, then resample
                top = np.argsort(-p)[:16]             # 16 terms carry ~all mass
                w = p[top] / p[top].sum()
                g = np.tensordot(w, proto_grid[top], axes=1)
                r["bary"].append(cd(grid_to_points(g), gt, tree))

        row = {"target_top1": acc, "realised_top1": realised / n * 100}
        for k in ("argmax", "sample", "best5", "bary"):
            a = np.array(r[k]) * 100
            row[k] = float(a.mean())
            row[k + "_sem"] = float(a.std() / np.sqrt(len(a)))
        rows.append(row)
        print(f"top1={row['realised_top1']:6.2f}%  |  argmax={row['argmax']:6.3f}"
              f"+-{row['argmax_sem']:.3f}  sample={row['sample']:6.3f}"
              f"+-{row['sample_sem']:.3f}  top1-of-5={row['best5']:6.3f}"
              f"+-{row['best5_sem']:.3f}  BARYCENTRE={row['bary']:6.3f}"
              f"+-{row['bary_sem']:.3f}")

    print("\n(CD_L2 x100, lower is better; reference: Neuro-3D 5.35, BrainGS 2.318)")
    json.dump({"rows": rows, "res": RES, "npts": NPTS},
              open(os.path.join(OUT, "pilot_d_bayes_optimal.json"), "w"), indent=2)
    print(f"saved -> {os.path.join(OUT,'pilot_d_bayes_optimal.json')}")


if __name__ == "__main__":
    main()
