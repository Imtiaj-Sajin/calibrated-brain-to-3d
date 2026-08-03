"""Final analysis of the 15-seed runs, with the error bars the ablations lacked.

Reports three things the single-number summaries cannot:
  1. per-seed spread, so "config A beat config B" can be checked against noise
  2. the ensemble-size curve -- how much of the gain is just averaging seeds
  3. a bootstrap CI on the final ensemble, and an honest comparison against the
     published numbers
"""
import os
import json
import numpy as np
from scipy import stats

RES = r"g:\codes\Ass\ML_1\project\results"
PUB = {"Neuro-3D CVPR'25": (5.91, 16.30), "BrainGS CVPR'26": (6.48, 18.75)}
rng = np.random.default_rng(0)


def load_scores(tag):
    """Per-seed test score matrices from the training checkpoint."""
    p = os.path.join(RES, f"_seedscores_{tag}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    keys = sorted([k for k in z.files if k.startswith("te_")],
                  key=lambda k: int(k.split("_")[1]))
    return np.stack([z[k] for k in keys])          # (n_seeds, n_test, 72)


def acc(scores, y, ks=(1, 5)):
    o = np.argsort(-scores, 1)
    return tuple(float(np.mean([y[i] in o[i, :k] for i in range(len(y))]) * 100)
                 for k in ks)


def main():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
    from data import EEG3D, all_subjects
    subs = all_subjects()
    te = EEG3D(subs, train=False)
    y, subj = te.cls, te.subj

    out = {}
    for tag, label in [("final_k1", "no supertrials (k=1)"),
                       ("final_k8", "heavy supertrials (k=2-8)"),
                       ("v2_full", "v2 original (k=1-4)")]:
        S = load_scores(tag)
        if S is None:
            print(f"  [{tag}] no checkpoint yet"); continue
        n = len(S)
        per = np.array([acc(S[i], y) for i in range(n)])
        ens = acc(S.sum(0), y)

        # ensemble-size curve, averaged over random subsets
        curve = []
        for m in range(1, n + 1):
            vals = [acc(S[rng.choice(n, m, replace=False)].sum(0), y)[0]
                    for _ in range(min(20, 40))]
            curve.append((m, float(np.mean(vals)), float(np.std(vals))))

        # bootstrap CI over test trials for the full ensemble
        agg = S.sum(0)
        order = np.argsort(-agg, 1)
        hit1 = np.array([y[i] == order[i, 0] for i in range(len(y))], float)
        hit5 = np.array([y[i] in order[i, :5] for i in range(len(y))], float)
        bs1 = [hit1[rng.integers(0, len(y), len(y))].mean() * 100 for _ in range(2000)]
        bs5 = [hit5[rng.integers(0, len(y), len(y))].mean() * 100 for _ in range(2000)]
        ci1 = (float(np.percentile(bs1, 2.5)), float(np.percentile(bs1, 97.5)))
        ci5 = (float(np.percentile(bs5, 2.5)), float(np.percentile(bs5, 97.5)))

        out[tag] = {"label": label, "n_seeds": n,
                    "per_seed_top1_mean": float(per[:, 0].mean()),
                    "per_seed_top1_sd": float(per[:, 0].std(ddof=1)),
                    "per_seed_top5_mean": float(per[:, 1].mean()),
                    "ensemble_top1": ens[0], "ensemble_top5": ens[1],
                    "ci_top1": ci1, "ci_top5": ci5, "curve": curve,
                    "per_seed": per.tolist()}

        print(f"\n=== {label}  ({n} seeds) ===")
        print(f"  single seed : {per[:,0].mean():.2f} +- {per[:,0].std(ddof=1):.2f} top-1   "
              f"{per[:,1].mean():.2f} +- {per[:,1].std(ddof=1):.2f} top-5")
        print(f"  {n}-seed ens : {ens[0]:.2f} [{ci1[0]:.2f}, {ci1[1]:.2f}] top-1   "
              f"{ens[1]:.2f} [{ci5[0]:.2f}, {ci5[1]:.2f}] top-5")
        print(f"  ensemble curve (top-1 vs #seeds): " +
              " ".join(f"{m}:{v:.2f}" for m, v, _ in curve[:: max(1, n // 6)]))

    # ---- head-to-head between configs, matched seeds ----------------------- #
    if "final_k1" in out and "final_k8" in out:
        a = np.array(out["final_k1"]["per_seed"])[:, 0]
        b = np.array(out["final_k8"]["per_seed"])[:, 0]
        n = min(len(a), len(b))
        t = stats.ttest_ind(a[:n], b[:n])
        print(f"\nsupertrials off vs heavy, {n} seeds each:")
        print(f"  {a[:n].mean():.2f} +- {a[:n].std(ddof=1):.2f}  vs  "
              f"{b[:n].mean():.2f} +- {b[:n].std(ddof=1):.2f}   "
              f"t={t.statistic:+.2f}, p={t.pvalue:.3f}"
              f"  -> {'DIFFERENT' if t.pvalue < .05 else 'no detectable difference'}")

    best = max((v for v in out.values()), key=lambda v: v["ensemble_top1"], default=None)
    if best:
        print("\n" + "=" * 72)
        print(f"{'':26s}{'top-1':>9s}{'top-5':>9s}")
        print("=" * 72)
        print(f"{'chance':26s}{1.39:9.2f}{6.94:9.2f}")
        for k, (p1, p5) in PUB.items():
            print(f"{k:26s}{p1:9.2f}{p5:9.2f}")
        print(f"{'ours (best ensemble)':26s}{best['ensemble_top1']:9.2f}"
              f"{best['ensemble_top5']:9.2f}   <- {best['label']}")
        print("=" * 72)
        lo, hi = best["ci_top1"]
        beat = lo > 6.48
        print(f"95% CI on top-1: [{lo:.2f}, {hi:.2f}]  ->  "
              f"{'BEATS BrainGS' if beat else 'does NOT beat BrainGS (6.48)'}")

    json.dump(out, open(os.path.join(RES, "final_analysis.json"), "w"), indent=2)
    print(f"\nsaved -> results/final_analysis.json")


if __name__ == "__main__":
    main()
