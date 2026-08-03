"""PILOT E -- Signal forensics on the released EEG-3D epochs.

Pilot C produced an unexpected result: global field power in the 1 s "static"
epoch rises monotonically to the end of the epoch instead of showing the classic
occipital P1/N1 visual evoked complex at 80-200 ms.  Before building any
temporal story on this data we need to know whether

  (a) a genuine stimulus-evoked response is present at all,
  (b) how much of the epoch variance is slow drift, and
  (c) whether trial-order / drift structure -- not visual content -- is what a
      decoder latches onto.

(c) is the confound identified by Li et al. (TPAMI 2020) for block-design EEG
classification, and neither source paper tests for it.
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import eeg3d

OUT = r"g:\codes\Ass\ML_1\project\results"


def erp_profile(sub):
    tr, _ = eeg3d.load_split(sub, "1s_250Hz")
    X = tr.reshape(-1, 64, 250).astype(np.float64)
    erp = X.mean(0)                                   # (64, 250) grand average
    t = np.arange(250) / 250 * 1000

    # split-half reliability of the evoked waveform, per timepoint
    a, b = X[0::2], X[1::2]
    ea, eb = a.mean(0), b.mean(0)
    rel = np.array([np.corrcoef(ea[:, i], eb[:, i])[0, 1] for i in range(250)])

    # which channels carry the largest deflection in the classic VEP window?
    vep = np.abs(erp[:, 20:50]).max(1)                # 80-200 ms
    late = np.abs(erp[:, 200:]).max(1)                # 800-1000 ms
    return {"t": t, "erp": erp, "reliability": rel,
            "vep_amp": vep, "late_amp": late}


def variance_decomposition(sub):
    """How much epoch variance is a slow linear/quadratic ramp?"""
    tr, _ = eeg3d.load_split(sub, "1s_250Hz")
    X = tr.reshape(-1, 64, 250).astype(np.float64)
    t = np.linspace(-1, 1, 250)
    B = np.stack([np.ones_like(t), t, t ** 2, t ** 3], 1)      # slow basis
    proj = B @ np.linalg.pinv(B)
    Xf = X.reshape(-1, 250)
    drift = Xf @ proj.T
    return float((drift ** 2).sum() / (Xf ** 2).sum() * 100)


def drift_decoding(sub):
    """Can the *object index within a category* be decoded?  Objects 00-07 were
    presented in a fixed order, so this label is a proxy for time-in-session and
    carries no visual-category information.  Above-chance decoding here means
    the features encode session drift."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.model_selection import cross_val_score
    tr, _ = eeg3d.load_split(sub, "1s_250Hz")
    X, y_cls, y_obj = eeg3d.flatten_trials(tr)
    F = eeg3d.erp_features(X, n_bins=10)
    s = cross_val_score(LDA(solver="lsqr", shrinkage="auto"), F, y_obj, cv=4)
    return float(s.mean() * 100), 100 / 8


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = eeg3d.subjects()
    out = {}
    print("[A] Is there a stimulus-evoked response?")
    print(f"{'sub':6s} {'peak|ERP| 80-200ms':>19s} {'peak|ERP| 800-1000ms':>21s} "
          f"{'reliab. 80-200':>15s} {'reliab. 800-1000':>17s}")
    for sub in subs:
        p = erp_profile(sub)
        early_rel = float(np.nanmean(p["reliability"][20:50]))
        late_rel = float(np.nanmean(p["reliability"][200:]))
        out[sub] = {
            "vep_peak_early": float(p["vep_amp"].max()),
            "vep_peak_late": float(p["late_amp"].max()),
            "reliability_early": early_rel, "reliability_late": late_rel,
            "erp_gfp": p["erp"].std(0).tolist(),
            "reliability_curve": np.nan_to_num(p["reliability"]).tolist(),
        }
        print(f"{sub:6s} {p['vep_amp'].max():19.4f} {p['late_amp'].max():21.4f} "
              f"{early_rel:15.3f} {late_rel:17.3f}")

    print("\n[B] How much epoch variance is slow drift (cubic basis)?")
    for sub in subs:
        d = variance_decomposition(sub)
        out[sub]["drift_variance_pct"] = d
        print(f"  {sub}: {d:.1f}% of epoch variance explained by a slow ramp")

    print("\n[C] Confound probe -- decoding object INDEX (a pure time-in-session")
    print("    label with no visual-category meaning; chance = 12.5%)")
    for sub in subs:
        acc, ch = drift_decoding(sub)
        out[sub]["object_index_acc"] = acc
        out[sub]["object_index_chance"] = ch
        flag = "  <-- ABOVE CHANCE: features encode session structure" if acc > ch * 1.3 else ""
        print(f"  {sub}: {acc:5.2f}% (chance {ch:.1f}%){flag}")

    json.dump(out, open(os.path.join(OUT, "pilot_e_signal_forensics.json"), "w"))
    print(f"\nsaved -> {os.path.join(OUT,'pilot_e_signal_forensics.json')}")


if __name__ == "__main__":
    main()
