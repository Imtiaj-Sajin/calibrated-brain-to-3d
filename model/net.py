"""CALIB-Net: the encoder for EEG-3D decoding.

Design follows the three levers from the audit.

  Lever 2 (temporal structure).  Both source papers pool the epoch into a single
  latent.  We keep a multi-scale temporal pyramid and let attention pool over
  time, so windows that actually carry information can be weighted rather than
  averaged away.

  Lever 2 (subject pooling).  A subject embedding drives FiLM modulation at
  every block, so twelve subjects share one backbone while keeping per-subject
  gain and offset -- pooling the data without averaging the people.

  Lever 3 (calibrated readout).  Classification is done by cosine similarity to
  CLIP category centroids rather than a free 72-way softmax.  This ties the
  output to a semantic space with real structure, is far better conditioned at
  16 trials/class, and gives a natural temperature to calibrate later.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLM(nn.Module):
    """Per-subject affine modulation of a feature map."""

    def __init__(self, n_subj, ch):
        super().__init__()
        self.g = nn.Embedding(n_subj, ch)
        self.b = nn.Embedding(n_subj, ch)
        nn.init.ones_(self.g.weight)
        nn.init.zeros_(self.b.weight)

    def forward(self, x, s):
        return x * self.g(s).unsqueeze(-1) + self.b(s).unsqueeze(-1)


class TemporalBlock(nn.Module):
    def __init__(self, cin, cout, k, n_subj, stride=1, drop=.3):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2,
                              groups=1, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.film = FiLM(n_subj, cout)
        self.drop = nn.Dropout(drop)

    def forward(self, x, s):
        return self.drop(F.gelu(self.film(self.bn(self.conv(x)), s)))


class AttnPool(nn.Module):
    """Attention pooling over time -- the learned answer to 'which latencies
    carry information', instead of assuming it is all of them equally."""

    def __init__(self, ch):
        super().__init__()
        self.score = nn.Conv1d(ch, 1, 1)

    def forward(self, x):
        w = torch.softmax(self.score(x), dim=-1)
        return (x * w).sum(-1), w


class Stream(nn.Module):
    """One EEG stream (static or dynamic): spatial filter then temporal pyramid."""

    def __init__(self, n_subj, n_ch=64, width=128, drop=.3):
        super().__init__()
        # spatial filtering across electrodes, applied pointwise in time
        self.spatial = nn.Sequential(
            nn.Conv1d(n_ch, width, 1, bias=False), nn.BatchNorm1d(width), nn.GELU())
        self.b1 = TemporalBlock(width, width, 15, n_subj, 2, drop)
        self.b2 = TemporalBlock(width, width, 11, n_subj, 2, drop)
        self.b3 = TemporalBlock(width, width, 7, n_subj, 2, drop)
        self.pool = AttnPool(width)
        self.out_dim = width * 2

    def forward(self, x, s):
        h = self.spatial(x)
        h1 = self.b1(h, s)
        h2 = self.b2(h1, s)
        h3 = self.b3(h2, s)
        a, w = self.pool(h3)
        return torch.cat([a, h3.mean(-1)], -1), w


class CalibNet(nn.Module):
    def __init__(self, n_subj, n_cls=72, n_col=6, emb=1024, width=128, drop=.3):
        super().__init__()
        self.static = Stream(n_subj, width=width, drop=drop)
        self.dynamic = Stream(n_subj, width=width, drop=drop)
        d = self.static.out_dim + self.dynamic.out_dim

        # learned gate over the two streams rather than a fixed concatenation
        self.gate = nn.Sequential(nn.Linear(d, 2), nn.Softmax(-1))
        self.trunk = nn.Sequential(
            nn.Linear(d, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(drop))
        self.to_clip = nn.Linear(512, emb)          # aligned to CLIP video space
        self.cls_head = nn.Linear(512, n_cls)       # auxiliary direct classifier
        self.col_head = nn.Linear(512, n_col)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))   # ~exp = 10

    def forward(self, s_eeg, d_eeg, subj):
        fs, ws = self.static(s_eeg, subj)
        fd, wd = self.dynamic(d_eeg, subj)
        f = torch.cat([fs, fd], -1)
        g = self.gate(f)
        ns, nd = fs.shape[-1], fd.shape[-1]
        f = torch.cat([fs * g[:, :1], fd * g[:, 1:]], -1)
        z = self.trunk(f)
        return {
            "clip": F.normalize(self.to_clip(z), dim=-1),
            "cls": self.cls_head(z),
            "col": self.col_head(z),
            "gate": g, "attn_static": ws, "attn_dynamic": wd,
        }
