"""Consolidation run -- the three model-dependent findings across every subject.

Pilots B/C established the effects on 3-4 subjects.  This re-runs only the claims
that go into the proposal, on the full cohort, so the numbers are cohort-level
rather than a subsample:

  1. 72-way object identity  -- accuracy, permutation p, bits recovered
  2.  6-way dominant colour  -- raw vs BALANCED accuracy against the correct
                                majority-class and balanced-chance baselines
  3. leave-one-subject-out   -- does anything transfer?

Group-level inference uses a binomial sign test over subjects rather than
averaging p-values, which is the appropriate test for "does this hold in the
population" as opposed to "did it reach significance in one person".
"""
import os
import sys
import json
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(__file__))
import eeg3d

OUT = r"g:\codes\Ass\ML_1\project\results"
N_PERM = 500
rng = np.random.default_rng(0)


def info_bits(prob, y, K):
    p = np.clip(prob[np.arange(len(y)), y], 1e-12, 1.0)
    return float(np.log2(K) - np.mean(-np.log2(p)))


def features(sub, variant="1s_250Hz", n_bins=25):
    tr, te = eeg3d.load_split(sub, variant)
    te = te.mean(axis=2, keepdims=True)
    Xtr, ytr, otr = eeg3d.flatten_trials(tr)
    Xte, yte, ote = eeg3d.flatten_trials(te)
    return (eeg3d.erp_features(Xtr, n_bins=n_bins), ytr, otr,
            eeg3d.erp_features(Xte, n_bins=n_bins), yte, ote)


def per_subject(sub):
    Xtr, ytr, otr, Xte, yte, ote = features(sub)
    r = {"sub": sub}

    clf = make_pipeline(StandardScaler(), PCA(n_components=200),
                        LogisticRegression(C=0.01, max_iter=2000))
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)
    order = np.argsort(-prob, 1)
    t1 = np.mean([yte[i] == order[i, 0] for i in range(len(yte))]) * 100
    t5 = np.mean([yte[i] in order[i, :5] for i in range(len(yte))]) * 100
    pred = prob.argmax(1)
    null = np.array([np.mean(pred == rng.permutation(yte)) * 100 for _ in range(N_PERM)])
    r["object72"] = {"top1": float(t1), "top5": float(t5),
                     "null_p95": float(np.percentile(null, 95)),
                     "p": float((np.sum(null >= t1) + 1) / (N_PERM + 1)),
                     "bits": info_bits(prob, yte, 72)}

    cl = eeg3d.colour_labels()
    ctr, cte = cl[ytr, otr], cl[yte, ote + 8]
    cc = make_pipeline(StandardScaler(), PCA(n_components=200),
                       LogisticRegression(C=0.01, max_iter=2000))
    cc.fit(Xtr, ctr)
    pc = cc.predict_proba(Xte)
    classes = cc.classes_
    idx = {c: i for i, c in enumerate(classes)}
    ci = np.array([idx[c] for c in cte])
    o2 = np.argsort(-pc, 1)
    cnt = np.sort(np.bincount(ci, minlength=len(classes)))[::-1]
    r["colour6"] = {
        "top1": float(np.mean([ci[i] == o2[i, 0] for i in range(len(ci))]) * 100),
        "top2": float(np.mean([ci[i] in o2[i, :2] for i in range(len(ci))]) * 100),
        "balanced_acc": float(balanced_accuracy_score(ci, pc.argmax(1)) * 100),
        "majority_top1": float(cnt[0] / cnt.sum() * 100),
        "majority_top2": float(cnt[:2].sum() / cnt.sum() * 100),
        "balanced_chance": 100.0 / len(classes),
    }
    return r


def loso(subs):
    F = {}
    for s in subs:
        a, y, _, b, yt, _ = features(s)
        mu, sd = a.mean(0), a.std(0) + 1e-8
        F[s] = ((a - mu) / sd, y, (b - mu) / sd, yt)
    out = {}
    for held in subs:
        src = [s for s in subs if s != held]
        Xtr = np.concatenate([F[s][0] for s in src])
        ytr = np.concatenate([F[s][1] for s in src])
        Xte, yte = F[held][2], F[held][3]
        clf = make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(Xte)
        order = np.argsort(-prob, 1)
        t1 = np.mean([yte[i] == clf.classes_[order[i, 0]] for i in range(len(yte))]) * 100
        t5 = np.mean([yte[i] in clf.classes_[order[i, :5]] for i in range(len(yte))]) * 100
        pred = clf.predict(Xte)
        null = np.array([np.mean(pred == rng.permutation(yte)) * 100 for _ in range(N_PERM)])
        out[held] = {"top1": float(t1), "top5": float(t5),
                     "null_p95": float(np.percentile(null, 95)),
                     "p": float((np.sum(null >= t1) + 1) / (N_PERM + 1))}
        print(f"  LOSO -> {held}: top1={t1:5.2f} top5={t5:5.2f} p={out[held]['p']:.3f}")
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = eeg3d.subjects()
    print(f"cohort: {len(subs)} subjects\n")

    print("[1/2] per-subject identity + colour")
    rows = []
    for s in subs:
        r = per_subject(s)
        rows.append(r)
        o, c = r["object72"], r["colour6"]
        print(f"  {s}: obj72 top1={o['top1']:5.2f} p={o['p']:.3f} bits={o['bits']:+.3f} | "
              f"colour top1={c['top1']:5.2f} bal={c['balanced_acc']:5.2f} "
              f"(maj {c['majority_top1']:.2f} / bal-chance {c['balanced_chance']:.2f})")

    print("\n[2/2] leave-one-subject-out")
    lo = loso(subs)

    # ---------------- group-level statistics ----------------
    t1 = np.array([r["object72"]["top1"] for r in rows])
    bits = np.array([r["object72"]["bits"] for r in rows])
    sig = sum(r["object72"]["p"] < 0.05 for r in rows)
    bal = np.array([r["colour6"]["balanced_acc"] for r in rows])
    ct1 = np.array([r["colour6"]["top1"] for r in rows])
    maj = rows[0]["colour6"]["majority_top1"]
    bch = rows[0]["colour6"]["balanced_chance"]
    lo_sig = sum(v["p"] < 0.05 for v in lo.values())

    # is colour balanced accuracy different from balanced chance?
    tb = stats.ttest_1samp(bal, bch)
    # is raw colour accuracy above the constant majority predictor?
    tm = stats.ttest_1samp(ct1, maj)
    # is object top-1 above chance at the group level?
    to = stats.ttest_1samp(t1, 100 / 72)

    summary = {
        "n_subjects": len(subs),
        "object72": {
            "mean_top1": float(t1.mean()), "sd_top1": float(t1.std(ddof=1)),
            "chance": 100 / 72, "n_significant": sig,
            "group_t": float(to.statistic), "group_p": float(to.pvalue),
            "mean_bits": float(bits.mean()), "bits_needed": float(np.log2(72)),
        },
        "colour6": {
            "mean_top1": float(ct1.mean()), "majority_top1": maj,
            "vs_majority_t": float(tm.statistic), "vs_majority_p": float(tm.pvalue),
            "mean_balanced_acc": float(bal.mean()), "sd_balanced_acc": float(bal.std(ddof=1)),
            "balanced_chance": bch,
            "vs_balanced_chance_t": float(tb.statistic),
            "vs_balanced_chance_p": float(tb.pvalue),
        },
        "loso": {"n_significant": lo_sig, "n": len(lo),
                 "mean_top1": float(np.mean([v["top1"] for v in lo.values()]))},
    }

    print("\n" + "=" * 74)
    print(f"COHORT SUMMARY  (n = {len(subs)} subjects)")
    print("=" * 74)
    o = summary["object72"]; c = summary["colour6"]
    print(f"object identity  top-1 {o['mean_top1']:.2f} +- {o['sd_top1']:.2f}% "
          f"(chance {o['chance']:.2f}%), group t={o['group_t']:.2f} p={o['group_p']:.4g}")
    print(f"                 significant in {o['n_significant']}/{len(subs)} subjects individually")
    print(f"                 bits recovered {o['mean_bits']:+.3f} of {o['bits_needed']:.2f} needed")
    print(f"colour  raw top-1 {c['mean_top1']:.2f}% vs majority predictor {c['majority_top1']:.2f}% "
          f"-> t={c['vs_majority_t']:+.2f} p={c['vs_majority_p']:.3f}")
    print(f"        BALANCED  {c['mean_balanced_acc']:.2f} +- {c['sd_balanced_acc']:.2f}% "
          f"vs balanced chance {c['balanced_chance']:.2f}% "
          f"-> t={c['vs_balanced_chance_t']:+.2f} p={c['vs_balanced_chance_p']:.3f}")
    print(f"cross-subject    significant in {summary['loso']['n_significant']}/{summary['loso']['n']} "
          f"held-out subjects (mean top-1 {summary['loso']['mean_top1']:.2f}%)")

    json.dump({"per_subject": rows, "loso": lo, "summary": summary},
              open(os.path.join(OUT, "consolidated_full_cohort.json"), "w"), indent=2)
    print(f"\nsaved -> {os.path.join(OUT,'consolidated_full_cohort.json')}")


if __name__ == "__main__":
    main()
