"""Pool-then-adapt: the standard transfer recipe, which we have not yet tried.

Every model so far has been either purely per-subject (trained on 1152 trials,
badly data-starved) or purely pooled (one model for everyone, with FiLM doing
all the personalisation). The published systems are per-subject.

The obvious middle -- pretrain on all 12 subjects, then fine-tune a copy on each
subject individually -- has not been tested. It is the standard recipe in EEG
decoding precisely because it gets the data volume of pooling and the
specificity of a per-subject model.

Protocol is unchanged: objects 00-05 train, 06-07 validation (used for early
stopping during BOTH stages), 08-09 test, evaluated once at the end.
"""
import os
import sys
import json
import copy
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import EEG3D, all_subjects, clip_bank
from net2 import EEGNetEncoder, Decoder
from train2 import SuperTrialSampler, evaluate, set_seed

OUT = r"g:\codes\Ass\ML_1\project\results"
PUB = {"Neuro-3D CVPR'25": (5.91, 16.30), "BrainGS CVPR'26": (6.48, 18.75)}


def build(n_subj, drop, emb):
    return Decoder(EEGNetEncoder(64, 250, drop=drop),
                   EEGNetEncoder(64, 300, drop=drop, k_temp=32),
                   drop=drop, n_subj=n_subj, emb=emb)


def train_stage(model, ds, va_ds, centroids, dev, epochs, lr, wd, args,
                seed, subj_filter=None, tag=""):
    sampler = SuperTrialSampler(ds, args.k_min, args.k_max, args.bs, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=max(1, epochs * len(sampler)), pct_start=.2)
    with torch.no_grad():
        soft = F.softmax((centroids @ centroids.T) / args.tau, -1)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        for s, d, sj, y, c in sampler:
            s, d, sj, y, c = s.to(dev), d.to(dev), sj.to(dev), y.to(dev), c.to(dev)
            if args.mixup > 0 and np.random.rand() < .5:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(len(s), device=dev)
                s, d = lam * s + (1 - lam) * s[perm], lam * d + (1 - lam) * d[perm]
                tgt = lam * soft[y] + (1 - lam) * soft[y[perm]]
            else:
                tgt = soft[y]
            o = model(s, d, sj)
            scale = model.logit_scale.exp().clamp(1, 100)
            loss = (-(tgt * F.log_softmax(o["cls"], -1)).sum(-1).mean()
                    - (tgt * F.log_softmax(scale * o["clip"] @ centroids.T, -1)).sum(-1).mean()
                    + .3 * F.cross_entropy(o["col"], c, label_smoothing=.1))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        if (ep + 1) % args.eval_every == 0 or ep == epochs - 1:
            v = evaluate(model, va_ds, centroids, dev)
            sc = v["top1"] + v["top5"] / 5
            if sc > best:
                best = sc
                best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return model, best


def subset(ds, i):
    keep = np.where(ds.subj == i)[0]
    o = copy.copy(ds)
    o.S, o.D = ds.S[keep], ds.D[keep]
    o.subj, o.cls, o.obj, o.col = ds.subj[keep], ds.cls[keep], ds.obj[keep], ds.col[keep]
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--ft_epochs", type=int, default=25)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--ft_lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--drop", type=float, default=.5)
    p.add_argument("--k_min", type=int, default=1)
    p.add_argument("--k_max", type=int, default=1)
    p.add_argument("--mixup", type=float, default=.4)
    p.add_argument("--tau", type=float, default=.03)
    p.add_argument("--clip_dim", type=int, default=64)
    p.add_argument("--eval_every", type=int, default=6)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--tag", default="finetune")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subs = all_subjects()
    print(f"device {dev} | pool-then-adapt over {len(subs)} subjects")

    tr = EEG3D(subs, train=True, objects=list(range(6)), augment=False)
    va = EEG3D(subs, train=True, objects=[6, 7], augment=False, avg_reps=True)
    te = EEG3D(subs, train=False)
    vid, _ = clip_bank(dev)
    cent = F.normalize(vid[:, :6].mean(1), dim=-1)
    C = cent - cent.mean(0, keepdim=True)
    _, _, V = torch.linalg.svd(C, full_matrices=False)
    cent = F.normalize(C @ V[:args.clip_dim].T, dim=-1)

    agg_pool, agg_ft = 0, 0
    for sd in range(args.seeds):
        set_seed(sd)
        model = build(len(subs), args.drop, cent.shape[1]).to(dev)
        model, _ = train_stage(model, tr, va, cent, dev, args.epochs,
                               args.lr, args.wd, args, sd)
        base = evaluate(model, te, cent, dev)
        agg_pool = agg_pool + base["_scores"]
        pooled_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # fine-tune a copy per subject, early-stopped on that subject's val split
        ft_scores = np.zeros_like(base["_scores"])
        for i, s in enumerate(subs):
            m = build(len(subs), args.drop, cent.shape[1]).to(dev)
            m.load_state_dict(pooled_state)
            m, _ = train_stage(m, subset(tr, i), subset(va, i), cent, dev,
                               args.ft_epochs, args.ft_lr, args.wd, args, sd)
            r = evaluate(m, subset(te, i), cent, dev)
            ft_scores[te.subj == i] = r["_scores"]
        agg_ft = agg_ft + ft_scores
        a = np.argsort(-base["_scores"], 1); b = np.argsort(-ft_scores, 1)
        y = te.cls
        f = lambda o, k: float(np.mean([y[j] in o[j, :k] for j in range(len(y))]) * 100)
        print(f"  seed {sd}: pooled {f(a,1):5.2f}/{f(a,5):5.2f}   "
              f"fine-tuned {f(b,1):5.2f}/{f(b,5):5.2f}", flush=True)

    y = te.cls
    res = {}
    for name, agg in [("pooled", agg_pool), ("finetuned", agg_ft)]:
        o = np.argsort(-agg, 1)
        t1 = float(np.mean([y[i] == o[i, 0] for i in range(len(y))]) * 100)
        t5 = float(np.mean([y[i] in o[i, :5] for i in range(len(y))]) * 100)
        rng = np.random.default_rng(0)
        hit = np.array([y[i] == o[i, 0] for i in range(len(y))], float)
        bs = [hit[rng.integers(0, len(y), len(y))].mean() * 100 for _ in range(2000)]
        res[name] = {"top1": t1, "top5": t5,
                     "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}

    print("\n" + "=" * 66)
    print(f"{'':26s}{'top-1':>9s}{'top-5':>9s}{'95% CI top-1':>18s}")
    print("=" * 66)
    print(f"{'chance':26s}{1.39:9.2f}{6.94:9.2f}")
    for k, (a_, b_) in PUB.items():
        print(f"{k:26s}{a_:9.2f}{b_:9.2f}")
    for k in ("pooled", "finetuned"):
        r = res[k]
        print(f"{'ours, ' + k:26s}{r['top1']:9.2f}{r['top5']:9.2f}"
              f"   [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]")
    print("=" * 66)
    d = res["finetuned"]["top1"] - res["pooled"]["top1"]
    print(f"fine-tuning effect: {d:+.2f} top-1")
    json.dump(res, open(os.path.join(OUT, f"model_{args.tag}.json"), "w"), indent=2)
    print(f"saved -> results/model_{args.tag}.json")


if __name__ == "__main__":
    main()
