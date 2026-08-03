"""Second attempt at beating the published numbers.

The main idea is a distribution mismatch nobody in this literature fixes.

  The official protocol AVERAGES the 4 test repetitions, so every test example
  has roughly twice the signal-to-noise of a single trial.  Training, however,
  runs on single repetitions.  The model is therefore trained on noisier inputs
  than it is evaluated on -- a train/test shift in exactly the quantity that
  matters most when the signal is 0.2 bits.

  SUPERTRIAL AUGMENTATION fixes it: each training example is the mean of k
  randomly chosen trials of the same category (same subject).  This matches the
  test-time SNR, and because the subsets are resampled every epoch it also turns
  16 trials per category into a combinatorially large training set.

Also included: mixup, soft CLIP-similarity targets instead of one-hot (the 72
categories have real semantic structure worth using), max-norm constrained
spatial filters, and seed ensembling.

Split discipline is unchanged: objects 00-05 train, 06-07 validation, 08-09 test.
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import EEG3D, all_subjects, clip_bank
from net2 import EEGNetEncoder, ConformerEncoder, Decoder
from sklearn.metrics import balanced_accuracy_score

OUT = r"g:\codes\Ass\ML_1\project\results"
PUB = {"Neuro-3D CVPR'25": (5.91, 16.30), "BrainGS  CVPR'26": (6.48, 18.75)}


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)


class SuperTrialSampler:
    """Yields batches of averaged same-category trials."""

    def __init__(self, ds, k_min=1, k_max=4, batch=128, seed=0):
        self.S = torch.from_numpy(ds.S); self.D = torch.from_numpy(ds.D)
        self.cls = ds.cls; self.subj = ds.subj; self.col = ds.col
        self.k_min, self.k_max, self.batch = k_min, k_max, batch
        self.rng = np.random.default_rng(seed)
        # index trials by (subject, category) so averages never mix subjects
        self.groups = {}
        for i in range(len(self.cls)):
            self.groups.setdefault((self.subj[i], self.cls[i]), []).append(i)
        self.keys = list(self.groups)
        self.n_batches = max(1, len(self.cls) // batch)

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            ks = self.rng.integers(0, len(self.keys), self.batch)
            S, D, y, sj, c = [], [], [], [], []
            for ki in ks:
                key = self.keys[ki]
                pool = self.groups[key]
                k = min(len(pool), self.rng.integers(self.k_min, self.k_max + 1))
                pick = self.rng.choice(pool, k, replace=False)
                S.append(self.S[pick].mean(0)); D.append(self.D[pick].mean(0))
                sj.append(key[0]); y.append(key[1]); c.append(self.col[pick[0]])
            yield (torch.stack(S), torch.stack(D),
                   torch.tensor(sj), torch.tensor(y), torch.tensor(c))


def evaluate(model, ds, centroids, dev, bs=256, n_perm=0, seed=0):
    model.eval()
    S = torch.from_numpy(ds.S); D = torch.from_numpy(ds.D)
    sj = torch.from_numpy(ds.subj); y = ds.cls; c = ds.col
    sims, logits, cols = [], [], []
    with torch.no_grad():
        for i in range(0, len(S), bs):
            o = model(S[i:i + bs].to(dev), D[i:i + bs].to(dev), sj[i:i + bs].to(dev))
            sims.append((o["clip"] @ centroids.T).cpu())
            logits.append(o["cls"].cpu()); cols.append(o["col"].cpu())
    sim = torch.cat(sims); lg = torch.cat(logits); cl = torch.cat(cols)
    sc = F.log_softmax(sim * 10, -1) + F.log_softmax(lg, -1)
    order = np.argsort(-sc.numpy(), 1)
    r = {f"top{k}": float(np.mean([y[i] in order[i, :k] for i in range(len(y))]) * 100)
         for k in (1, 5)}
    r["colour_top1"] = float((cl.argmax(-1).numpy() == c).mean() * 100)
    r["colour_bal"] = float(balanced_accuracy_score(c, cl.argmax(-1).numpy()) * 100)
    if n_perm:
        rng = np.random.default_rng(seed)
        pred = order[:, 0]
        null = np.array([np.mean(pred == rng.permutation(y)) * 100 for _ in range(n_perm)])
        r["p"] = float((np.sum(null >= r["top1"]) + 1) / (n_perm + 1))
    r["_scores"] = sc.numpy()
    return r


def build(arch, n_subj, drop, use_dynamic, emb=1024):
    es = (EEGNetEncoder(64, 250, drop=drop) if arch == "eegnet"
          else ConformerEncoder(64, 250, drop=drop))
    ed = None
    if use_dynamic:
        ed = (EEGNetEncoder(64, 300, drop=drop, k_temp=32) if arch == "eegnet"
              else ConformerEncoder(64, 300, drop=drop))
    return Decoder(es, ed, drop=drop, n_subj=n_subj, emb=emb)


def run_one(args, seed, data, dev):
    tr_ds, va_ds, te_ds, centroids = data
    set_seed(seed)
    model = build(args.arch, len(tr_ds.subjects), args.drop, not args.no_dynamic,
                  emb=centroids.shape[1]).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    sampler = SuperTrialSampler(tr_ds, args.k_min, args.k_max, args.bs, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * len(sampler), pct_start=.2)

    # soft targets from CLIP category similarity: categories are not equidistant
    with torch.no_grad():
        sm = (centroids @ centroids.T) / args.tau
        soft = F.softmax(sm, -1)

    best_val, best_state, best_ep = -1, None, -1
    for ep in range(args.epochs):
        model.train()
        for s, d, sj, y, c in sampler:
            s, d, sj, y, c = (s.to(dev), d.to(dev), sj.to(dev), y.to(dev), c.to(dev))
            if args.mixup > 0 and np.random.rand() < .5:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(len(s), device=dev)
                s, d = lam * s + (1 - lam) * s[perm], lam * d + (1 - lam) * d[perm]
                tgt = lam * soft[y] + (1 - lam) * soft[y[perm]]
            else:
                tgt = soft[y]
            out = model(s, d, sj)
            l_cls = -(tgt * F.log_softmax(out["cls"], -1)).sum(-1).mean()
            scale = model.logit_scale.exp().clamp(1, 100)
            l_clip = -(tgt * F.log_softmax(scale * out["clip"] @ centroids.T, -1)).sum(-1).mean()
            l_col = F.cross_entropy(out["col"], c, label_smoothing=.1)
            loss = l_cls + args.w_clip * l_clip + args.w_col * l_col
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()

        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            v = evaluate(model, va_ds, centroids, dev)
            vs = v["top1"] + v["top5"] / 5
            if vs > best_val:
                best_val, best_ep = vs, ep + 1
                best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            if args.verbose:
                t = evaluate(model, te_ds, centroids, dev)
                print(f"    seed{seed} ep{ep+1:3d}  val {v['top1']:5.2f}/{v['top5']:5.2f}"
                      f"   test {t['top1']:5.2f}/{t['top5']:5.2f}", flush=True)
    model.load_state_dict(best_state)
    return model, npar, best_ep, best_val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="eegnet", choices=["eegnet", "conformer"])
    p.add_argument("--subjects", default="all")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--drop", type=float, default=.5)
    p.add_argument("--k_min", type=int, default=1)
    p.add_argument("--k_max", type=int, default=4)
    p.add_argument("--mixup", type=float, default=.4)
    p.add_argument("--tau", type=float, default=.03)
    p.add_argument("--w_clip", type=float, default=1.)
    p.add_argument("--w_col", type=float, default=.3)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--eval_every", type=int, default=4)
    p.add_argument("--no_dynamic", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--clip_dim", type=int, default=64)
    p.add_argument("--tag", default="v2")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subs = all_subjects() if args.subjects == "all" else args.subjects.split(",")
    print(f"device {dev} | {len(subs)} subjects | arch {args.arch} | "
          f"supertrials k={args.k_min}-{args.k_max} | mixup {args.mixup}")

    tr_ds = EEG3D(subs, train=True, objects=list(range(6)), augment=False)
    va_ds = EEG3D(subs, train=True, objects=[6, 7], augment=False, avg_reps=True)
    te_ds = EEG3D(subs, train=False)
    vid, _ = clip_bank(dev)
    centroids = F.normalize(vid[:, :6].mean(1), dim=-1)          # (72,1024)
    # A 1024-d projection head is 524 k parameters on its own -- more than the
    # rest of the model combined, on 0.2 bits of signal.  The 72 centroids span
    # at most 71 dimensions anyway, so reduce the target space by PCA and let the
    # head be small.  Fitted on training centroids only.
    if args.clip_dim and args.clip_dim < centroids.shape[1]:
        C = centroids - centroids.mean(0, keepdim=True)
        _, _, V = torch.linalg.svd(C, full_matrices=False)
        centroids = F.normalize(C @ V[:args.clip_dim].T, dim=-1)
    data = (tr_ds, va_ds, te_ds, centroids)

    # ---- seed ensemble ------------------------------------------------------ #
    # Per-seed scores are checkpointed so a crash (or a machine reboot) costs one
    # seed rather than the whole run.
    ck = os.path.join(OUT, f"_seedscores_{args.tag}.npz")
    done = {}
    if os.path.exists(ck):
        z = np.load(ck)
        done = {int(k.split("_")[1]): z[k] for k in z.files if k.startswith("te_")}
        print(f"  resuming: seeds {sorted(done)} already complete")
    agg_te, npar = 0, 0
    t0 = time.time()
    for sd in range(args.seeds):
        if sd in done:
            agg_te = agg_te + done[sd]
            continue
        m, npar, bep, bval = run_one(args, sd, data, dev)
        te = evaluate(m, te_ds, centroids, dev)
        done[sd] = te["_scores"]
        agg_te = agg_te + te["_scores"]
        np.savez(ck, **{f"te_{k}": v for k, v in done.items()})
        print(f"  seed {sd}: best ep {bep:3d}  val {bval:5.2f}  ->  "
              f"test {te['top1']:5.2f}/{te['top5']:5.2f}  "
              f"col {te['colour_top1']:5.2f} (bal {te['colour_bal']:5.2f})", flush=True)
    if npar:
        print(f"  [{npar/1e3:.1f} k parameters, {time.time()-t0:.0f}s this session]")

    # ---- ensembled scores -------------------------------------------------- #
    y = te_ds.cls
    order = np.argsort(-agg_te, 1)
    t1 = float(np.mean([y[i] == order[i, 0] for i in range(len(y))]) * 100)
    t5 = float(np.mean([y[i] in order[i, :5] for i in range(len(y))]) * 100)
    rng = np.random.default_rng(0)
    null = np.array([np.mean(order[:, 0] == rng.permutation(y)) * 100 for _ in range(500)])
    pv = float((np.sum(null >= t1) + 1) / 501)

    per = {}
    for i, s in enumerate(subs):
        m = te_ds.subj == i
        o = order[m]; yy = y[m]
        per[s] = {"top1": float(np.mean([yy[j] == o[j, 0] for j in range(len(yy))]) * 100),
                  "top5": float(np.mean([yy[j] in o[j, :5] for j in range(len(yy))]) * 100)}
        nn_ = np.array([np.mean(o[:, 0] == rng.permutation(yy)) * 100 for _ in range(300)])
        per[s]["p"] = float((np.sum(nn_ >= per[s]["top1"]) + 1) / 301)

    nsig = sum(v["p"] < .05 for v in per.values())
    print("\n" + "=" * 66)
    print(f"{'':24s}{'obj@1':>9s}{'obj@5':>9s}{'p':>10s}")
    print("=" * 66)
    print(f"{'chance':24s}{1.39:9.2f}{6.94:9.2f}")
    for k, (a, b) in PUB.items():
        print(f"{k:24s}{a:9.2f}{b:9.2f}")
    print("-" * 66)
    print(f"{f'ours v2 ({args.arch}) x{args.seeds}':24s}{t1:9.2f}{t5:9.2f}{pv:10.4f}"
          f"   {nsig}/{len(subs)} subjects sig")
    print("=" * 66)
    print(f"vs BrainGS: {t1-6.48:+.2f} top-1, {t5-18.75:+.2f} top-5   "
          f"{'*** BEATS PUBLISHED ***' if t1 > 6.48 else ''}")
    for s, v in sorted(per.items(), key=lambda kv: -kv[1]["top1"])[:5]:
        print(f"    best subjects: {s} {v['top1']:5.2f}/{v['top5']:5.2f} p={v['p']:.3f}")

    json.dump({"args": vars(args), "top1": t1, "top5": t5, "p": pv,
               "n_significant": nsig, "per_subject": per},
              open(os.path.join(OUT, f"model_{args.tag}.json"), "w"), indent=2)
    print(f"saved -> results/model_{args.tag}.json")


if __name__ == "__main__":
    main()
