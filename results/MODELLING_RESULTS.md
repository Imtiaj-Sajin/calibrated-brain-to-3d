# Modelling results — attempting to beat the published numbers

**Bottom line: none of the four approaches beat Neuro-3D (5.91/16.30) or
BrainGS (6.48/18.75) on 72-way object decoding.** This document records what was
tried, what happened, and what can honestly be concluded.

All results use the official EEG-3D split (objects 00–07 train, 08–09 test) with
test repetitions averaged, so they are directly comparable to the published
numbers. Chance is 1.39% top-1 / 6.94% top-5.

## Protocol integrity

The first version of the training loop selected the best epoch by **test**
performance. That is test-set peeking and inflates every number. It was fixed
before any result below was recorded: objects 00–05 train, **06–07 validation**,
08–09 test. Epoch selection, ensemble weights, and component choice all use
validation only; the test split is evaluated once per configuration.

## Approach 1 — CALIB-Net (deep, 1.9 M params)

Two-stream encoder (static 250 Hz + dynamic 100 Hz), FiLM subject conditioning,
attention pooling over time, CLIP-centroid retrieval head.

| | train | test |
|---|---|---|
| 72-way top-1 | **93.68%** | **1.74%** |

Complete memorisation, zero transfer. Permutation p = 0.26. Colour landed at
30.6%, *below* the 41.67% majority baseline.

Two design errors were found and fixed: the contrastive target was the *exact
object* (test objects are unseen exemplars, so this rewards untransferable
memorisation — changed to the category centroid), and the contrastive bank
initially included test objects as negatives (narrowed to training objects).

## Approach 2 — capacity sweep

Run on 4 subjects for speed. Chance 1.39 / 6.94.

| config | width | dropout | wd | test top-1 | test top-5 | perm p |
|---|---|---|---|---|---|---|
| w128 (original) | 128 | 0.3 | 0.01 | 1.74 | 7.12 | 0.259 |
| **w64_reg** | 64 | 0.6 | 0.10 | **2.43** | **8.16** | **0.005** |
| w32_heavy | 32 | 0.7 | 0.10 | 1.91 | 6.60 | 0.110 |
| w16 | 16 | 0.5 | 0.05 | 1.22 | 5.90 | 0.856 |
| w32 | 32 | 0.5 | 0.05 | 1.04 | 7.81 | 0.866 |

There is a narrow band — width 64 with heavy regularisation — where the deep
model becomes significantly better than chance (p = 0.005). Outside it the model
either memorises (w128: 93.7% train) or never fits at all (w16/w32: training
loss barely moves). Even the winning configuration reaches only 2.43 / 8.16,
well short of the published 6.48 / 18.75.

## Approach 3 — shallow pooled vs per-subject (the pooling lever)

Cubic detrend + robust scaling + per-subject whitening + time-binned ERP, one
multinomial logistic regression.

| | obj@1 | obj@5 | col@1 | col balanced | significant |
|---|---|---|---|---|---|
| chance / majority | 1.39 | 6.94 | 41.67 | 16.67 | — |
| Neuro-3D CVPR'25 | 5.91 | 16.30 | 39.93 | not reported | not reported |
| BrainGS CVPR'26 | 6.48 | 18.75 | 42.20 | not reported | not reported |
| ours, per-subject | 2.43 | 10.76 | 36.86 | 18.34 | 2/12 |
| ours, **pooled** | 2.66 | 10.82 | 40.51 | 18.11 | 3/12 |

**Pooling effect: +0.23 top-1, paired t(11) = 0.63, p = 0.54.** Twelve-fold more
training data produces no significant improvement. This is a clean negative
result on the proposal's Lever 2, and it is consistent with the earlier LOSO
finding that only 3/12 subjects carry transferable structure.

Individual subjects do reach published territory — sub03 5.56/18.06 (p = 0.004),
sub07 4.86/14.58 (p = 0.002) — but the cohort mean is held down by the nine
subjects with no significant signal.

## Approach 4 — final ensemble (best of the four)

Static ERP + covariance tangent space + dynamic ERP, per-subject and pooled
variants. Weights chosen on validation objects 06–07 by coordinate search;
winning combination `erp_s_persub=2, erp_s_pooled=1, cov_s_pooled=1,
erp_d_persub=1, erp_d_pooled=2` (validation 2.26/9.78).

| | obj@1 | obj@5 | significant |
|---|---|---|---|
| chance | 1.39 | 6.94 | — |
| ours, per-subject | 2.43 | 10.76 | 2/12 |
| ours, pooled | 2.66 | 10.82 | 3/12 |
| **ours, ensemble** | **2.72** | **11.98** | **5/12** |
| Neuro-3D CVPR'25 | 5.91 | 16.30 | not reported |
| BrainGS CVPR'26 | 6.48 | 18.75 | not reported |

**vs BrainGS: −3.76 top-1, −6.77 top-5.** The ensemble does not close the gap.

What it *does* improve is reliability: subjects clearing their own permutation
null go from 2/12 → 5/12. And on the strongest subjects it reaches or exceeds
the published cohort means — sub07 **6.94/19.44** (p = 0.002) and sub03
**5.56/20.14** (p = 0.002), both above BrainGS's 6.48/18.75 average. The cohort
mean stays low because seven subjects remain indistinguishable from chance.

That split — a handful of subjects at published level, most at chance — is the
single most informative thing these experiments produced.

## What can and cannot be concluded

**Supported by these experiments:**

- Model capacity is not the bottleneck. A 1.9 M-parameter network reaches 93.7%
  training accuracy and 1.74% test — it can fit the data completely and still
  learn nothing that transfers to held-out exemplars.
- Subject pooling does not help on this dataset (p = 0.54), despite a 12×
  increase in training data.
- Both findings are consistent with the information budget measured in the
  audit: ≈0.2 bits per trial against the 6.17 needed to name a category.

**NOT supported — stated plainly:**

- These results do **not** show the published methods are wrong or
  irreproducible. Neuro-3D and BrainGS report ~6% top-1, and this work did not
  match that. The gap is most likely engineering: per-subject architecture
  tuning and training schedules developed over far longer than was spent here.
- A negative result from one implementation is weak evidence about what is
  achievable in principle.

## Consequence for the proposal

- **Pillar I (null-calibrated evaluation)** — unaffected. The audit findings are
  model-independent.
- **Pillar II (raise the information ceiling)** — *weakened*. The two most
  obvious levers, capacity and pooling, were tested and neither works. This
  should be reported as a measured negative rather than a proposed gain, and the
  remaining sub-levers (drift suppression, rotation-phase decoding) should be
  presented as open questions, not expected wins.
- **Pillar III (calibrated, set-valued output)** — *strengthened*. If accuracy
  cannot readily be raised, honest reporting of uncertainty becomes the
  responsible contribution rather than a secondary one.
