"""Run the full experiment grid and produce the comparison table.

Three conditions, all evaluated with the identical published protocol:

  per-subject   one model per subject, trained on that subject's 1152 trials.
                This is what Neuro-3D and BrainGS do.
  pooled        one model over all 12 subjects (13,824 trials) with FiLM
                subject conditioning -- Lever 2 of the proposal.
  pooled -FiLM  ablation: pooled data, no subject conditioning, to separate
                "more data" from "modelling the subject".

Reports mean over subjects so the pooled number is comparable to the
per-subject one.
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import EEG3D, all_subjects, clip_bank
from net import CalibNet
from train import train, evaluate, PUBLISHED

OUT = r"g:\codes\Ass\ML_1\project\results"


class A:
    """Lightweight args holder mirroring train.py's argparse namespace."""
    def __init__(self, **kw):
        d = dict(mode="pooled", subjects="all", epochs=60, bs=128, lr=3e-3,
                 wd=1e-2, width=128, drop=.3, w_clip=1., w_cos=1., w_col=1.,
                 eval_every=5, seed=0, tag="run")
        d.update(kw)
        self.__dict__.update(d)


def per_subject_scores(tag, subs, epochs, **kw):
    """Evaluate a pooled checkpoint separately on each subject's test trials."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vid, _ = clip_bank(dev)
    centroids = F.normalize(vid[:, :8].mean(1), dim=-1)
    model = CalibNet(n_subj=len(subs), width=kw.get("width", 128)).to(dev)
    model.load_state_dict(torch.load(
        os.path.join(r"g:\codes\Ass\ML_1\project\model\ckpt", f"{tag}.pt")))
    full = EEG3D(subs, train=False)          # load once, then slice per subject
    import copy
    out = {}
    for i, s in enumerate(subs):
        keep = np.where(full.subj == i)[0]
        ds = copy.copy(full)
        ds.S, ds.D = full.S[keep], full.D[keep]
        ds.subj, ds.cls = full.subj[keep], full.cls[keep]
        ds.obj, ds.col = full.obj[keep], full.col[keep]
        r = evaluate(model, DataLoader(ds, batch_size=256), centroids, dev, n_perm=200)
        out[s] = r
        print(f"    {s}: obj {r['object']['top1']:5.2f}/{r['object']['top5']:5.2f} "
              f"p={r['object']['p']:.3f}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--skip", default="", help="comma list of conditions to skip")
    a = p.parse_args()
    subs = all_subjects()
    skip = set(a.skip.split(",")) if a.skip else set()
    results = {}

    if "pooled" not in skip:
        print("\n" + "#" * 78 + "\n#  POOLED  (12 subjects, FiLM conditioning)\n" + "#" * 78)
        results["pooled"] = train(A(subjects="all", epochs=a.epochs, tag="pooled"))
        print("\n  per-subject breakdown of the pooled model:")
        results["pooled_breakdown"] = {
            k: v["object"] for k, v in per_subject_scores("pooled", subs, a.epochs).items()}

    if "persubject" not in skip:
        print("\n" + "#" * 78 + "\n#  PER-SUBJECT  (published setting)\n" + "#" * 78)
        each = {}
        for s in subs:
            print(f"\n--- {s} ---")
            each[s] = train(A(subjects=s, epochs=a.epochs, tag=f"ps_{s}",
                              eval_every=max(5, a.epochs // 6)))
        results["persubject"] = each
        m = lambda f: float(np.mean([f(v) for v in each.values()]))
        results["persubject_mean"] = {
            "obj_top1": m(lambda v: v["object"]["top1"]),
            "obj_top5": m(lambda v: v["object"]["top5"]),
            "col_top1": m(lambda v: v["colour"]["top1"]),
            "col_top2": m(lambda v: v["colour"]["top2"]),
            "col_bal": m(lambda v: v["colour"]["balanced"]),
            "n_significant": int(sum(v["object"]["p"] < .05 for v in each.values())),
        }

    json.dump(results, open(os.path.join(OUT, "model_experiments.json"), "w"), indent=2)
    print(f"\nsaved -> {os.path.join(OUT,'model_experiments.json')}")


if __name__ == "__main__":
    main()
