"""Ablations for the v2 decoder.

The point is to find out which change is doing the work, not just to report a
number.  The one that matters most is supertrial averaging: if k_max=1 (single
trials, as everyone else trains) performs the same as k_max=4, then the
train/test SNR-matching hypothesis is wrong and the gain came from the smaller
architecture instead.

Each row is a full 12-subject run with the stated setting changed and everything
else held fixed.  Model selection stays on validation objects 06-07 throughout.
"""
import os
import sys
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results")

BASE = ["--subjects", "all", "--epochs", "60", "--seeds", "3", "--eval_every", "6"]

ABLATIONS = [
    ("full",            [], "everything on"),
    ("k1_nosuper",      ["--k_min", "1", "--k_max", "1"], "no supertrial averaging"),
    ("k8_super",        ["--k_min", "2", "--k_max", "8"], "heavier supertrial averaging"),
    ("nomixup",         ["--mixup", "0"], "no mixup"),
    ("onehot",          ["--tau", "0.003"], "near-one-hot targets (no CLIP structure)"),
    ("nodynamic",       ["--no_dynamic"], "static stream only"),
    ("noclip",          ["--w_clip", "0"], "no CLIP retrieval head"),
    ("conformer",       ["--arch", "conformer"], "conformer encoder instead of EEGNet"),
]


def main():
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    rows = []
    for tag, extra, desc in ABLATIONS:
        if only and tag not in only:
            continue
        print("\n" + "#" * 74)
        print(f"#  {tag}  --  {desc}")
        print("#" * 74, flush=True)
        cmd = [sys.executable, "-W", "ignore", "-u",
               os.path.join(HERE, "train2.py"), *BASE, *extra,
               "--tag", f"ab_{tag}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        tail = r.stdout.strip().splitlines()[-14:]
        print("\n".join(tail), flush=True)
        f = os.path.join(OUT, f"model_ab_{tag}.json")
        if os.path.exists(f):
            d = json.load(open(f))
            rows.append({"tag": tag, "desc": desc, "top1": d["top1"],
                         "top5": d["top5"], "p": d["p"],
                         "nsig": d["n_significant"]})
        else:
            print(f"  !! no result file for {tag}")
            print(r.stderr.strip().splitlines()[-5:] if r.stderr else "")

    print("\n" + "=" * 84)
    print(f"{'ablation':16s}{'obj@1':>8s}{'obj@5':>8s}{'p':>10s}{'#sig':>8s}   description")
    print("=" * 84)
    base = next((r for r in rows if r["tag"] == "full"), None)
    for r in rows:
        d1 = f"{r['top1'] - base['top1']:+.2f}" if base and r is not base else ""
        print(f"{r['tag']:16s}{r['top1']:8.2f}{r['top5']:8.2f}{r['p']:10.4f}"
              f"{r['nsig']:6d}/12   {r['desc']} {d1}")
    print("-" * 84)
    print(f"{'chance':16s}{1.39:8.2f}{6.94:8.2f}")
    print(f"{'BrainGS CVPR26':16s}{6.48:8.2f}{18.75:8.2f}")
    json.dump(rows, open(os.path.join(OUT, "model_ablations_v2.json"), "w"), indent=2)
    print(f"\nsaved -> results/model_ablations_v2.json")


if __name__ == "__main__":
    main()
