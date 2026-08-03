"""PILOT G -- Evidence for Pillar I: a metric that cannot be gamed by the prior.

F1/F2 showed Chamfer and F1 barely separate a correct reconstruction from a fixed
stand-in.  The fix we propose is an IDENTIFICATION metric: given a reconstruction,
rank all 144 test objects by distance to it and ask where the true one lands.

The property that matters is that a stimulus-blind predictor scores exactly at
chance BY CONSTRUCTION -- emitting the same shape for every trial gives the same
ranking every time, so the true object's rank is uniform.  No threshold to tune,
no scale convention to argue about.

We verify that here, and check the metric responds monotonically to real
information by sweeping simulated posterior quality.
"""
import os
import sys
import glob
import json
import numpy as np
from scipy.spatial import cKDTree

OUT = r"g:\codes\Ass\ML_1\project\results"
DATA = r"g:\codes\Ass\ML_1\project\data\raw"
NPTS = 1024
rng = np.random.default_rng(0)


def pc_norm(p):
    p = p - p.mean(0)
    return p / np.max(np.linalg.norm(p, axis=1))


def load():
    files = sorted(glob.glob(os.path.join(DATA, "point_cloud_simple", "*.npy")))
    names = [os.path.basename(f)[:-4] for f in files]
    P = np.stack([pc_norm(np.load(f)[:, :3].astype(np.float64)) for f in files])
    P = P[:, rng.choice(8192, NPTS, replace=False), :]
    cats = np.array([n.rsplit("_", 1)[0] for n in names])
    idx = np.array([int(n.rsplit("_", 1)[1]) for n in names])
    ucat = sorted(set(cats))
    return P, np.array([ucat.index(c) for c in cats]), idx, len(ucat)


def cd(A, ta, B, tb):
    d1, _ = tb.query(A, k=1)
    d2, _ = ta.query(B, k=1)
    return (d1 ** 2).mean() + (d2 ** 2).mean()


def main():
    os.makedirs(OUT, exist_ok=True)
    P, cat, idx, K = load()
    te = np.where(idx >= 8)[0]
    tr = np.where(idx < 8)[0]
    te_trees = [cKDTree(P[t]) for t in te]
    N = len(te)
    print(f"{N} test objects, chance rank = {(N + 1) / 2:.1f}, "
          f"chance top-1 identification = {100 / N:.2f}%\n")

    # category prototype = first training object of each category
    proto = {c: [i for i in tr if cat[i] == c][0] for c in range(K)}
    proto_tree = {c: cKDTree(P[proto[c]]) for c in range(K)}

    def score(recon_for):
        """recon_for(j) -> (points, tree) proposed for test object j."""
        ranks, hits = [], 0
        for j in range(N):
            R, RT = recon_for(j)
            d = np.array([cd(R, RT, P[te[k]], te_trees[k]) for k in range(N)])
            order = np.argsort(d)
            r = int(np.where(order == j)[0][0]) + 1
            ranks.append(r); hits += (r == 1)
        ranks = np.array(ranks)
        return {"mean_rank": float(ranks.mean()),
                "median_rank": float(np.median(ranks)),
                "top1_identification": float(hits / N * 100),
                "top10_identification": float(np.mean(ranks <= 10) * 100),
                "percentile": float(np.mean((N - ranks) / (N - 1)) * 100)}

    results = {}

    # --- stimulus-blind: one fixed shape for everything -------------------- #
    fixed = tr[0]
    ft = cKDTree(P[fixed])
    results["blind fixed shape"] = score(lambda j: (P[fixed], ft))

    # --- stimulus-blind: a random training object per trial ---------------- #
    picks = rng.choice(tr, N)
    rtrees = {i: cKDTree(P[i]) for i in set(picks)}
    results["blind random train object"] = score(
        lambda j: (P[picks[j]], rtrees[picks[j]]))

    # --- simulated decoders of increasing quality -------------------------- #
    for acc in (0.0648, 0.25, 0.50, 1.00):
        chosen = []
        for j in range(N):
            c = cat[te[j]] if rng.random() < acc else rng.integers(K)
            chosen.append(c)
        results[f"category posterior, top-1 = {acc*100:.1f}%"] = score(
            lambda j: (P[proto[chosen[j]]], proto_tree[chosen[j]]))

    # --- ceiling: the true object itself ----------------------------------- #
    results["ORACLE exact object"] = score(lambda j: (P[te[j]], te_trees[j]))

    print(f"{'predictor':38s}{'mean rank':>11s}{'top-1 ID':>10s}{'top-10 ID':>11s}{'pctile':>9s}")
    for k, v in results.items():
        print(f"{k:38s}{v['mean_rank']:11.1f}{v['top1_identification']:9.2f}%"
              f"{v['top10_identification']:10.2f}%{v['percentile']:8.1f}%")
    print(f"\n{'chance':38s}{(N+1)/2:11.1f}{100/N:9.2f}%{1000/N:10.2f}%{50.0:8.1f}%")
    print("\nA blind predictor sits at chance BY CONSTRUCTION -- which is exactly the")
    print("property Chamfer and F1 lack, and the reason we propose this as the")
    print("headline metric for Pillar I.")

    json.dump({"n_test": N, "chance_rank": (N + 1) / 2,
               "chance_top1": 100 / N, "results": results},
              open(os.path.join(OUT, "pilot_g_identification_metric.json"), "w"), indent=2)
    print(f"\nsaved -> {os.path.join(OUT,'pilot_g_identification_metric.json')}")


if __name__ == "__main__":
    main()
