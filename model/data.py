"""Dataset for the EEG-3D decoding model.

Two deliberate departures from the published pipelines, both motivated by the
audit:

  1. NUISANCE SUPPRESSION. Pilot E showed 27-59% of epoch variance is a slow
     polynomial ramp and that the late window dominates the visual evoked
     complex.  We project a polynomial basis out of every trial before anything
     else touches it.

  2. SUBJECT POOLING. Neuro-3D and BrainGS train one model per subject on 1152
     trials.  Pooling all 12 subjects gives 13,824 -- a 12x increase -- which is
     the single largest lever available.  Subject identity is kept as an input
     so the model can absorb inter-subject differences rather than average over
     them.

The train/test split and test-time repetition averaging follow the official
Neuro-3D dataloader exactly, so numbers stay comparable to the published ones.
"""
import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = r"g:\codes\Ass\ML_1\project\data\raw"
EEG = os.path.join(ROOT, "EEGdata")


# --------------------------------------------------------------------------- #
def all_subjects():
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(EEG, "sub*"))
                  if os.path.isdir(d))


def object_grid():
    files = sorted(glob.glob(os.path.join(ROOT, "point_cloud_simple", "*.npy")))
    return np.array([os.path.basename(f)[:-4] for f in files]).reshape(72, 10)


def colour_grid():
    df = pd.read_excel(os.path.join(ROOT, "color_label.xlsx"))
    m = {r["name"]: int(r["label"]) for _, r in df.iterrows()}
    return np.vectorize(lambda n: m[n])(object_grid())


def clip_bank(device="cpu"):
    """(72,10,1024) video and (72,10,1024) text CLIP features, L2-normalised."""
    d = torch.load(os.path.join(ROOT, "clip_feature.pth"), weights_only=False)
    grid = object_grid()
    vid = torch.zeros(72, 10, 1024)
    txt = torch.zeros(72, 10, 1024)
    for i in range(72):
        for j in range(10):
            vid[i, j] = d[grid[i, j]]["video"].float()
            txt[i, j] = d[grid[i, j]]["text"].float()
    vid = torch.nn.functional.normalize(vid, dim=-1)
    txt = torch.nn.functional.normalize(txt, dim=-1)
    return vid.to(device), txt.to(device)


# --------------------------------------------------------------------------- #
def detrend(X, order=3):
    """Project polynomials up to `order` out of the time axis. X: (..., C, T)."""
    T = X.shape[-1]
    t = np.linspace(-1, 1, T, dtype=np.float64)
    B = np.stack([t ** k for k in range(order + 1)], 1)
    R = (np.eye(T) - B @ np.linalg.pinv(B)).astype(np.float32)
    return X @ R.T


def robust_scale(X):
    """Per-channel scaling by a robust spread estimate, computed per trial.
    Removes the amplitude differences that otherwise dominate cross-subject
    transfer without touching the temporal pattern."""
    s = np.median(np.abs(X - np.median(X, -1, keepdims=True)), -1, keepdims=True)
    return X / (s * 1.4826 + 1e-6)


class EEG3D(Dataset):
    """One item = one trial.  Returns static + dynamic EEG, subject id, and the
    class / object / colour labels needed by every head."""

    def __init__(self, subjects, train=True, detrend_order=3,
                 static_len=250, dyn_ds=2, objects=None, augment=None,
                 avg_reps=False):
        """objects: which object indices to keep from the split's own numbering.
        Used to carve a VALIDATION set out of the training objects, so that
        epoch selection never touches the test split (objects 08-09)."""
        self.train = train
        self.augment = train if augment is None else augment
        self.subjects = list(subjects)
        self.colour = colour_grid()
        S, D, subj, cls, obj = [], [], [], [], []

        for si, sub in enumerate(self.subjects):
            tag = "train" if train else "test"
            s = np.load(os.path.join(EEG, sub, f"{sub}_{tag}_data_1s_250Hz.npy"))
            d = np.load(os.path.join(EEG, sub, f"{sub}_{tag}_data_6s_100Hz.npy"))
            if not train or avg_reps:
                # Official protocol averages the 4 test repetitions.  The same is
                # applied to the validation split on request, so that model
                # selection happens at the SNR the test set will be scored at.
                s = s.mean(axis=2, keepdims=True)
                d = d.mean(axis=2, keepdims=True)
            if objects is not None:
                s = s[:, objects]
                d = d[:, objects]
            n_cls, n_obj, n_rep = s.shape[:3]
            s = s.reshape(-1, 64, s.shape[-1]).astype(np.float32)
            d = d.reshape(-1, 64, d.shape[-1]).astype(np.float32)

            s = robust_scale(detrend(s, detrend_order))
            d = robust_scale(detrend(d, detrend_order))
            d = d[..., ::dyn_ds]                      # 600 -> 300 samples

            S.append(s); D.append(d)
            subj.append(np.full(len(s), si, np.int64))
            cls.append(np.repeat(np.arange(n_cls), n_obj * n_rep))
            ids = np.array(objects) if objects is not None else np.arange(n_obj)
            obj.append(np.tile(np.repeat(ids, n_rep), n_cls))

        self.S = np.concatenate(S); self.D = np.concatenate(D)
        self.subj = np.concatenate(subj)
        self.cls = np.concatenate(cls)
        self.obj = np.concatenate(obj) + (0 if train else 8)
        self.col = self.colour[self.cls, self.obj]
        print(f"  {'train' if train else 'test '}: {len(self.S):6d} trials, "
              f"{len(self.subjects)} subjects, static {self.S.shape[-1]}, "
              f"dynamic {self.D.shape[-1]}")

    def __len__(self):
        return len(self.S)

    def __getitem__(self, i):
        s, d = self.S[i], self.D[i]
        if self.augment:
            # jitter + scaling: cheap augmentation that respects the temporal
            # structure we are explicitly trying to exploit
            if np.random.rand() < .5:
                sh = np.random.randint(-8, 9)
                s = np.roll(s, sh, -1)
            if np.random.rand() < .5:
                s = s * np.float32(np.random.uniform(.9, 1.1))
                d = d * np.float32(np.random.uniform(.9, 1.1))
            if np.random.rand() < .3:
                s = s + np.random.randn(*s.shape).astype(np.float32) * .1
        return (torch.from_numpy(np.ascontiguousarray(s)),
                torch.from_numpy(np.ascontiguousarray(d)),
                int(self.subj[i]), int(self.cls[i]),
                int(self.obj[i]), int(self.col[i]))
