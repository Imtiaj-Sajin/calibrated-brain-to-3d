"""Compact EEG encoders, second attempt.

The first architecture used ordinary 1-D convolutions at width 128 and reached
1.9 M parameters -- roughly a thousand parameters per training trial, which is
why it memorised.  The EEG decoding literature converged long ago on depthwise-
separable designs in the 10-50 k range for exactly this regime, and that is what
these are.

  EEGNetEncoder    the canonical compact design: temporal filters, then a
                   depthwise spatial filter per temporal filter, then a
                   separable convolution.  ~15 k parameters.
  ConformerEncoder shallow conv front-end + a single transformer block, for the
                   case where longer-range temporal structure matters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Constrained(nn.Conv2d):
    """Conv with a max-norm constraint on the kernel -- part of the original
    EEGNet recipe and a meaningful regulariser at this sample size."""

    def __init__(self, *a, max_norm=1.0, **kw):
        super().__init__(*a, **kw)
        self.max_norm = max_norm

    def forward(self, x):
        with torch.no_grad():
            n = self.weight.norm(dim=(2, 3), keepdim=True).clamp(min=1e-8)
            self.weight.mul_((n.clamp(max=self.max_norm) / n))
        return super().forward(x)


class EEGNetEncoder(nn.Module):
    def __init__(self, n_ch=64, n_time=250, F1=16, D=2, F2=32, drop=.5,
                 k_temp=64, n_subj=1):
        super().__init__()
        self.conv_t = nn.Conv2d(1, F1, (1, k_temp), padding=(0, k_temp // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv_s = Constrained(F1, F1 * D, (n_ch, 1), groups=F1, bias=False, max_norm=1.)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(drop)
        self.conv_sep = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8),
                                  groups=F1 * D, bias=False)
        self.conv_pt = nn.Conv2d(F1 * D, F2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(drop)
        with torch.no_grad():
            self.out_dim = self._fwd(torch.zeros(1, 1, n_ch, n_time)).shape[1]

    def _fwd(self, x):
        x = self.bn1(self.conv_t(x))
        x = self.drop1(self.pool1(F.elu(self.bn2(self.conv_s(x)))))
        x = self.drop2(self.pool2(F.elu(self.bn3(self.conv_pt(self.conv_sep(x))))))
        return x.flatten(1)

    def forward(self, x, subj=None):
        return self._fwd(x.unsqueeze(1))


class ConformerEncoder(nn.Module):
    """Shallow conv tokeniser + one transformer block (EEG-Conformer style)."""

    def __init__(self, n_ch=64, n_time=250, emb=40, heads=4, drop=.5, n_subj=1):
        super().__init__()
        self.conv_t = nn.Conv2d(1, emb, (1, 25), stride=(1, 1), bias=False)
        self.conv_s = nn.Conv2d(emb, emb, (n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(emb)
        self.pool = nn.AvgPool2d((1, 25), stride=(1, 5))
        self.drop = nn.Dropout(drop)
        enc = nn.TransformerEncoderLayer(emb, heads, emb * 2, drop,
                                         batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, 1)
        with torch.no_grad():
            self.out_dim = self.forward(torch.zeros(2, n_ch, n_time)).shape[1]

    def forward(self, x, subj=None):
        h = self.bn(self.conv_s(self.conv_t(x.unsqueeze(1))))
        h = self.drop(self.pool(F.elu(h)))          # (B, emb, 1, T')
        h = h.squeeze(2).transpose(1, 2)            # (B, T', emb)
        h = self.tf(h)
        return torch.cat([h.mean(1), h.max(1).values], -1)


class Decoder(nn.Module):
    """Encoder(s) -> shared trunk -> CLIP projection + classifier heads."""

    def __init__(self, enc_static, enc_dynamic=None, n_cls=72, n_col=6,
                 emb=1024, drop=.5, n_subj=12, subj_film=True):
        super().__init__()
        self.es, self.ed = enc_static, enc_dynamic
        d = enc_static.out_dim + (enc_dynamic.out_dim if enc_dynamic else 0)
        self.subj_film = subj_film
        if subj_film:
            self.g = nn.Embedding(n_subj, d); self.b = nn.Embedding(n_subj, d)
            nn.init.ones_(self.g.weight); nn.init.zeros_(self.b.weight)
        self.norm = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(drop)
        self.to_clip = nn.Linear(d, emb)
        self.cls = nn.Linear(d, n_cls)
        self.col = nn.Linear(d, n_col)
        self.logit_scale = nn.Parameter(torch.tensor(2.3))

    def forward(self, s, d, subj):
        h = self.es(s, subj)
        if self.ed is not None:
            h = torch.cat([h, self.ed(d, subj)], -1)
        h = self.norm(h)
        if self.subj_film:
            h = h * self.g(subj) + self.b(subj)
        h = self.drop(h)
        return {"clip": F.normalize(self.to_clip(h), dim=-1),
                "cls": self.cls(h), "col": self.col(h)}
