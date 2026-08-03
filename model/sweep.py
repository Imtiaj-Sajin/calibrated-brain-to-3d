"""Capacity / regularisation sweep.

The first CALIB-Net run hit 93.7% train accuracy and 1.74% test -- the model has
far more capacity than 0.2 bits of signal can support.  This sweep walks capacity
down and regularisation up, selecting on the validation objects (06-07) so the
test split stays untouched.

Run on a 4-subject subset for speed; the winning configuration is then trained on
the full cohort.
"""
import os
import sys
import json
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import train

OUT = r"g:\codes\Ass\ML_1\project\results"
SUBS = "sub01,sub02,sub03,sub04"


class A:
    def __init__(self, **kw):
        d = dict(mode="pooled", subjects=SUBS, epochs=30, bs=128, lr=1e-3,
                 wd=5e-2, width=32, drop=.5, w_clip=1., w_cos=1., w_col=.3,
                 eval_every=5, seed=0, tag="sweep")
        d.update(kw); self.__dict__.update(d)


GRID = [
    dict(width=16, drop=.5, wd=5e-2, lr=1e-3, tag="w16"),
    dict(width=32, drop=.5, wd=5e-2, lr=1e-3, tag="w32"),
    dict(width=64, drop=.6, wd=1e-1, lr=1e-3, tag="w64_reg"),
    dict(width=32, drop=.7, wd=1e-1, lr=1e-3, tag="w32_heavy"),
]


def main():
    rows = []
    for cfg in GRID:
        print("\n" + "#" * 78)
        print(f"#  {cfg}")
        print("#" * 78, flush=True)
        try:
            best = train(A(**cfg))
            rows.append({**cfg,
                         "obj1": best["object"]["top1"], "obj5": best["object"]["top5"],
                         "col_bal": best["colour"]["balanced"],
                         "p": best["object"].get("p")})
        except Exception as e:
            print(f"  FAILED: {e}")
            rows.append({**cfg, "error": str(e)})

    print("\n" + "=" * 78)
    print(f"{'config':16s}{'width':>7s}{'drop':>6s}{'obj@1':>8s}{'obj@5':>8s}"
          f"{'col bal':>9s}{'perm p':>9s}")
    print("=" * 78)
    for r in sorted([r for r in rows if "obj1" in r], key=lambda r: -r["obj1"]):
        print(f"{r['tag']:16s}{r['width']:7d}{r['drop']:6.1f}{r['obj1']:8.2f}"
              f"{r['obj5']:8.2f}{r['col_bal']:9.2f}{r['p']:9.4f}")
    print(f"{'chance':16s}{'':>7s}{'':>6s}{1.39:8.2f}{6.94:8.2f}{16.67:9.2f}")
    json.dump(rows, open(os.path.join(OUT, "model_sweep.json"), "w"), indent=2)
    print(f"\nsaved -> {os.path.join(OUT,'model_sweep.json')}")


if __name__ == "__main__":
    main()
