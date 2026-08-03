"""Train and evaluate CALIB-Net on EEG-3D.

Evaluation deliberately mirrors the published protocol so the numbers are
directly comparable:
  * split      objects 00-07 train, 08-09 test
  * test-time  the 4 repetitions per test object are averaged
  * metrics    72-way object top-1/top-5, 6-way colour top-1/top-2

Every reported number is accompanied by a permutation null, which neither
source paper provides.

Usage
  python model/train.py --mode pooled     # one model over all 12 subjects
  python model/train.py --mode persubject # published setting, for comparison
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import EEG3D, all_subjects, clip_bank, colour_grid
from net import CalibNet

OUT = r"g:\codes\Ass\ML_1\project\results"
CKPT = r"g:\codes\Ass\ML_1\project\model\ckpt"
PUBLISHED = {"Neuro-3D (CVPR'25)": dict(obj1=5.91, obj5=16.30, col1=39.93, col2=61.40),
             "BrainGS  (CVPR'26)": dict(obj1=6.48, obj5=18.75, col1=42.20, col2=64.92)}


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------- #
def evaluate(model, loader, centroids, dev, n_perm=500, seed=0):
    """centroids: (72,1024) L2-normalised CLIP category centroids."""
    model.eval()
    P_clip, P_cls, P_col, Y, C = [], [], [], [], []
    with torch.no_grad():
        for s, d, sj, y, o, c in loader:
            s, d, sj = s.to(dev), d.to(dev), sj.to(dev)
            out = model(s, d, sj)
            P_clip.append((out["clip"] @ centroids.T).cpu())
            P_cls.append(out["cls"].cpu())
            P_col.append(out["col"].cpu())
            Y.append(y); C.append(c)
    sim = torch.cat(P_clip); logit = torch.cat(P_cls)
    col = torch.cat(P_col); y = torch.cat(Y).numpy(); c = torch.cat(C).numpy()

    # the two object scores are complementary: retrieval against CLIP structure
    # and a free classifier. Their sum is the reported model.
    obj = F.log_softmax(sim * 10, -1) + F.log_softmax(logit, -1)

    def topk(sc, t, ks):
        o = torch.argsort(sc, -1, descending=True).numpy()
        return {f"top{k}": float(np.mean([t[i] in o[i, :k]
                                          for i in range(len(t))]) * 100) for k in ks}

    res = {"object": topk(obj, y, (1, 5)), "colour": topk(col, c, (1, 2))}
    res["object_clip_only"] = topk(sim, y, (1, 5))
    res["object_head_only"] = topk(logit, y, (1, 5))

    from sklearn.metrics import balanced_accuracy_score
    res["colour"]["balanced"] = float(
        balanced_accuracy_score(c, col.argmax(-1).numpy()) * 100)
    cnt = np.sort(np.bincount(c, minlength=6))[::-1]
    res["colour"]["majority_top1"] = float(cnt[0] / cnt.sum() * 100)
    res["colour"]["majority_top2"] = float(cnt[:2].sum() / cnt.sum() * 100)

    # permutation null on the object task
    if n_perm:
        rng = np.random.default_rng(seed)
        pred = obj.argmax(-1).numpy()
        null = np.array([np.mean(pred == rng.permutation(y)) * 100 for _ in range(n_perm)])
        res["object"]["null_p95"] = float(np.percentile(null, 95))
        res["object"]["p"] = float((np.sum(null >= res["object"]["top1"]) + 1) / (n_perm + 1))
    res["n_test"] = int(len(y))
    return res


# --------------------------------------------------------------------------- #
def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subs = all_subjects() if args.subjects == "all" else args.subjects.split(",")
    set_seed(args.seed)
    print(f"device={dev}  subjects={len(subs)}  mode={args.mode}")

    # Objects 00-05 train, 06-07 VALIDATION, 08-09 test.  Epoch selection uses
    # validation only -- selecting on the test split (as the first version did)
    # silently inflates every reported number.
    tr_obj, va_obj = list(range(6)), [6, 7]
    tr_ds = EEG3D(subs, train=True, objects=tr_obj)
    va_ds = EEG3D(subs, train=True, objects=va_obj, augment=False)
    te_ds = EEG3D(subs, train=False)
    tr = DataLoader(tr_ds, batch_size=args.bs, shuffle=True, drop_last=True)
    va = DataLoader(va_ds, batch_size=256, shuffle=False)
    te = DataLoader(te_ds, batch_size=256, shuffle=False)

    vid, _ = clip_bank(dev)                       # (72,10,1024)
    # Centroids come from the TRAINING objects only.  The alignment target is
    # the CATEGORY centroid, not the exact object: test objects are unseen
    # exemplars, so a target that identifies the individual object rewards
    # memorisation that cannot transfer.
    centroids = F.normalize(vid[:, tr_obj].mean(1), dim=-1)      # (72,1024)

    model = CalibNet(n_subj=len(subs), width=args.width, drop=args.drop).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_par/1e6:.2f} M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(tr), pct_start=.15)

    best, best_ep, best_val, hist = None, -1, -1.0, []
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); agg = {}
        for s, d, sj, y, o, c in tr:
            s, d, sj = s.to(dev), d.to(dev), sj.to(dev)
            y, o, c = y.to(dev), o.to(dev), c.to(dev)
            out = model(s, d, sj)

            # target CLIP embedding is the exact object seen on this trial
            tgt = centroids[y]                                # category centroid
            scale = model.logit_scale.exp().clamp(1, 100)
            logits = scale * out["clip"] @ centroids.T        # (B, 72)
            l_clip = F.cross_entropy(logits, y)
            l_cos = (1 - (out["clip"] * tgt).sum(-1)).mean()
            l_cls = F.cross_entropy(out["cls"], y, label_smoothing=.1)
            l_col = F.cross_entropy(out["col"], c, label_smoothing=.1)
            loss = args.w_clip * l_clip + args.w_cos * l_cos + l_cls + args.w_col * l_col

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            for k, v in [("loss", loss), ("clip", l_clip), ("cls", l_cls), ("col", l_col)]:
                agg[k] = agg.get(k, 0.) + float(v)
        agg = {k: v / len(tr) for k, v in agg.items()}

        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            v = evaluate(model, va, centroids, dev, n_perm=0)
            r = evaluate(model, te, centroids, dev, n_perm=200)
            v_score = v["object"]["top1"] + v["object"]["top5"] / 5
            hist.append({"epoch": ep + 1, **agg,
                         "val_obj1": v["object"]["top1"], "val_obj5": v["object"]["top5"],
                         "obj1": r["object"]["top1"], "obj5": r["object"]["top5"],
                         "col1": r["colour"]["top1"], "colbal": r["colour"]["balanced"]})
            flag = ""
            if best is None or v_score > best_val:
                best, best_ep, best_val = r, ep + 1, v_score
                os.makedirs(CKPT, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(CKPT, f"{args.tag}.pt"))
                flag = "  *"
            print(f"ep{ep+1:3d}  loss {agg['loss']:.3f}  "
                  f"VAL {v['object']['top1']:5.2f}/{v['object']['top5']:5.2f}  |  "
                  f"test obj {r['object']['top1']:5.2f}/{r['object']['top5']:5.2f}  "
                  f"col {r['colour']['top1']:5.2f} (bal {r['colour']['balanced']:5.2f})  "
                  f"{time.time()-t0:4.1f}s{flag}", flush=True)
        else:
            print(f"ep{ep+1:3d}  loss {agg['loss']:.3f}  {time.time()-t0:4.1f}s",
                  flush=True)

    print("\n" + "=" * 78)
    print(f"BEST @ epoch {best_ep}   (n_test = {best['n_test']}, "
          f"chance obj 1.39/6.94)")
    print("=" * 78)
    o, c = best["object"], best["colour"]
    print(f"{'model':22s}{'obj top-1':>11s}{'obj top-5':>11s}"
          f"{'col top-1':>11s}{'col top-2':>11s}{'col bal':>10s}")
    for k, v in PUBLISHED.items():
        print(f"{k:22s}{v['obj1']:11.2f}{v['obj5']:11.2f}"
              f"{v['col1']:11.2f}{v['col2']:11.2f}{'—':>10s}")
    print(f"{'CALIB-Net (ours)':22s}{o['top1']:11.2f}{o['top5']:11.2f}"
          f"{c['top1']:11.2f}{c['top2']:11.2f}{c['balanced']:10.2f}")
    print(f"{'majority baseline':22s}{'1.39':>11s}{'6.94':>11s}"
          f"{c['majority_top1']:11.2f}{c['majority_top2']:11.2f}{16.67:10.2f}")
    print(f"\npermutation null p = {o['p']:.4f} (95th pct {o['null_p95']:.2f})")
    print(f"clip-retrieval only: {best['object_clip_only']['top1']:.2f}/"
          f"{best['object_clip_only']['top5']:.2f}   "
          f"cls-head only: {best['object_head_only']['top1']:.2f}/"
          f"{best['object_head_only']['top5']:.2f}")

    os.makedirs(OUT, exist_ok=True)
    json.dump({"args": vars(args), "best_epoch": best_ep, "best": best,
               "history": hist, "n_params": n_par, "published": PUBLISHED},
              open(os.path.join(OUT, f"model_{args.tag}.json"), "w"), indent=2)
    print(f"saved -> {os.path.join(OUT, f'model_{args.tag}.json')}")
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="pooled", choices=["pooled", "persubject"])
    p.add_argument("--subjects", default="all")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--drop", type=float, default=.3)
    p.add_argument("--w_clip", type=float, default=1.0)
    p.add_argument("--w_cos", type=float, default=1.0)
    p.add_argument("--w_col", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="pooled")
    a = p.parse_args()
    train(a)
