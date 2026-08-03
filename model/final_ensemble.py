"""Final attempt: richer features + per-subject adaptation + ensemble.

Everything up to now has fallen short of the published numbers.  This combines
the pieces that individually showed signal, with one hard rule: every choice --
ensemble weights, which components to include -- is made on the VALIDATION
objects (06-07).  The test split (08-09) is touched exactly once, at the end.

Components
  A  static ERP, per-subject model
  B  static ERP, pooled model            (Lever 2)
  C  covariance tangent space, per-subject   (a different view of the signal)
  D  dynamic ERP, pooled                  (the 6 s rotating stimulus)

Ensembling is over log-probabilities with non-negative weights fitted on
validation by coordinate search.
"""
import os
import sys
import json
import numpy as np
from itertools import product
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import all_subjects, colour_grid, detrend, robust_scale, EEG as EEGDIR

OUT = r"g:\codes\Ass\ML_1\project\results"
rng = np.random.default_rng(0)
TR_OBJ, VA_OBJ = list(range(6)), [6, 7]


def raw(sub, train, objects, variant="1s_250Hz"):
    tag = "train" if train else "test"
    X = np.load(os.path.join(EEGDIR, sub, f"{sub}_{tag}_data_{variant}.npy"))
    if not train:
        X = X.mean(axis=2, keepdims=True)
    if objects is not None:
        X = X[:, objects]
    n_cls, n_obj, n_rep = X.shape[:3]
    F = robust_scale(detrend(X.reshape(-1, 64, X.shape[-1]).astype(np.float32), 3))
    y = np.repeat(np.arange(n_cls), n_obj * n_rep)
    ids = np.array(objects) if objects is not None else np.arange(n_obj)
    o = np.tile(np.repeat(ids, n_rep), n_cls) + (0 if train else 8)
    return F, y, o


def erp(X, n_bins=20):
    T = X.shape[-1]
    e = np.linspace(0, T, n_bins + 1).astype(int)
    B = np.stack([X[..., e[i]:e[i + 1]].mean(-1) for i in range(n_bins)], -1)
    return (B - B.mean(-1, keepdims=True)).reshape(len(B), -1)


def cov_tangent(X, shrink=.15):
    """Log-Euclidean tangent space of the channel covariance."""
    Xc = X.astype(np.float64) - X.mean(-1, keepdims=True)
    C = np.einsum("nct,ndt->ncd", Xc, Xc) / Xc.shape[-1]
    C += shrink * np.trace(C, axis1=1, axis2=2)[:, None, None] / 64 * np.eye(64)[None]
    iu = np.triu_indices(64)
    w = np.sqrt(2) * np.ones(len(iu[0])); w[iu[0] == iu[1]] = 1.
    out = np.empty((len(C), len(iu[0])), np.float32)
    for i, c in enumerate(C):
        ev, V = eigh(c)
        out[i] = ((V @ np.diag(np.log(np.maximum(ev, 1e-12))) @ V.T)[iu] * w)
    return out


def zfit(F):
    return F.mean(0), F.std(0) + 1e-8


def logp(clf, F):
    p = clf.predict_proba(F)
    return np.log(np.clip(p, 1e-12, 1))


def topk(sc, y, ks=(1, 5)):
    o = np.argsort(-sc, 1)
    return {f"top{k}": float(np.mean([y[i] in o[i, :k] for i in range(len(y))]) * 100)
            for k in ks}


def main():
    subs = all_subjects()
    col = colour_grid()
    print(f"cohort {len(subs)} subjects | train objects {TR_OBJ}, "
          f"val {VA_OBJ}, test 08-09\n")

    # ---------------- build every feature view ------------------------------ #
    V = {}
    for s in subs:
        d = {}
        for name, variant, fn in [("erp_s", "1s_250Hz", erp),
                                  ("cov_s", "1s_250Hz", cov_tangent),
                                  ("erp_d", "6s_100Hz", lambda X: erp(X, 24))]:
            tr = raw(s, True, TR_OBJ, variant)
            va = raw(s, True, VA_OBJ, variant)
            te = raw(s, False, None, variant)
            Ftr, Fva, Fte = fn(tr[0]), fn(va[0]), fn(te[0])
            mu, sd = zfit(Ftr)
            d[name] = ((Ftr - mu) / sd, tr[1], tr[2],
                       (Fva - mu) / sd, va[1], va[2],
                       (Fte - mu) / sd, te[1], te[2])
        V[s] = d
        print(f"  {s} features ready", flush=True)

    # ---------------- component models -------------------------------------- #
    comps = {}
    print("\nfitting components")
    for name, C in [("erp_s", .01), ("cov_s", .003), ("erp_d", .01)]:
        per_va, per_te = {}, {}
        for s in subs:
            Ftr, ytr, _, Fva, yva, _, Fte, yte, _ = V[s][name]
            m = LogisticRegression(C=C, max_iter=2000).fit(Ftr, ytr)
            per_va[s], per_te[s] = logp(m, Fva), logp(m, Fte)
        comps[f"{name}_persub"] = (per_va, per_te)
        print(f"  {name}_persub done", flush=True)

        Xtr = np.concatenate([V[s][name][0] for s in subs])
        ytr = np.concatenate([V[s][name][1] for s in subs])
        mp = LogisticRegression(C=C / 3, max_iter=2000).fit(Xtr, ytr)
        comps[f"{name}_pooled"] = ({s: logp(mp, V[s][name][3]) for s in subs},
                                   {s: logp(mp, V[s][name][6]) for s in subs})
        print(f"  {name}_pooled done", flush=True)

    names = list(comps)
    yva = {s: V[s]["erp_s"][4] for s in subs}
    yte = {s: V[s]["erp_s"][7] for s in subs}

    # ---------------- weights chosen on VALIDATION only --------------------- #
    print("\nsearching ensemble weights on validation")
    best_w, best_v = None, -1
    for w in product([0, 1, 2], repeat=len(names)):
        if sum(w) == 0:
            continue
        sc = np.concatenate([sum(wi * comps[n][0][s] for wi, n in zip(w, names))
                             for s in subs])
        yy = np.concatenate([yva[s] for s in subs])
        r = topk(sc, yy)
        v = r["top1"] + r["top5"] / 5
        if v > best_v:
            best_v, best_w, best_r = v, w, r
    print("  weights: " + ", ".join(f"{n}={wi}" for n, wi in zip(names, best_w)
                                    if wi) +
          f"   (val {best_r['top1']:.2f}/{best_r['top5']:.2f})")

    # ---------------- single evaluation on test ----------------------------- #
    per_sub, rows = {}, []
    for s in subs:
        sc = sum(wi * comps[n][1][s] for wi, n in zip(best_w, names))
        r = topk(sc, yte[s])
        pred = sc.argmax(1)
        null = np.array([np.mean(pred == rng.permutation(yte[s])) * 100
                         for _ in range(500)])
        r["p"] = float((np.sum(null >= r["top1"]) + 1) / 501)
        per_sub[s] = r; rows.append(r)
        print(f"  {s}: obj {r['top1']:5.2f}/{r['top5']:5.2f}  p={r['p']:.3f}")

    m1 = float(np.mean([r["top1"] for r in rows]))
    m5 = float(np.mean([r["top5"] for r in rows]))
    nsig = int(sum(r["p"] < .05 for r in rows))
    print("\n" + "=" * 70)
    print(f"{'':22s}{'obj@1':>9s}{'obj@5':>9s}{'#sig':>9s}")
    print("=" * 70)
    print(f"{'chance':22s}{1.39:9.2f}{6.94:9.2f}")
    print(f"{'Neuro-3D CVPR25':22s}{5.91:9.2f}{16.30:9.2f}{'not reported':>13s}")
    print(f"{'BrainGS  CVPR26':22s}{6.48:9.2f}{18.75:9.2f}{'not reported':>13s}")
    print(f"{'ours, ensemble':22s}{m1:9.2f}{m5:9.2f}{nsig:6d}/12")
    print("=" * 70)
    print(f"vs BrainGS: obj@1 {m1-6.48:+.2f}, obj@5 {m5-18.75:+.2f}")

    json.dump({"weights": dict(zip(names, best_w)), "val": best_r,
               "per_subject": per_sub, "mean_top1": m1, "mean_top5": m5,
               "n_significant": nsig},
              open(os.path.join(OUT, "model_final_ensemble.json"), "w"), indent=2)
    print(f"saved -> {os.path.join(OUT,'model_final_ensemble.json')}")


if __name__ == "__main__":
    main()
