# Calibrated Brain-to-3D — working repository

Research programme targeting a Q1 journal, building on and challenging
**Neuro-3D** (CVPR 2025) and **BrainGS** (CVPR 2026) for EEG → 3D visual decoding.

Source papers are not redistributed here:
[Neuro-3D](https://arxiv.org/abs/2411.12248) ·
[BrainGS](https://openaccess.thecvf.com/) ·
[EEG-3D dataset](https://huggingface.co/datasets/guozq21/neuro-3D) (4.8 GB, fetched
by `scripts/download_data.py`).

**Proposal deck:** [published web dossier](https://claude.ai/code/artifact/15fea198-8592-4310-81b5-111d752dd890)

## Thesis

Both papers report near-floor semantic decoding (5.91% / 6.48% top-1 over 72
classes, chance 1.39%) alongside strong 3D reconstruction metrics. We show the
metrics are largely insensitive to which object was perceived — so the field is
optimising the generative prior, not the neural decoding. We propose measuring
the neural contribution properly, raising it, and putting a coverage guarantee
on what remains uncertain.

## Findings (all reproduced on released data)

| # | Finding | Model-dependent? |
| --- | --- | --- |
| F1 | Published F1 = 77.01 is reached by **one fixed shape** used for all 144 test objects (τ = 0.273) | No |
| F2 | Published Chamfer sits between a blind best-of-5 draw (6.48) and oracle-category retrieval (2.78) | No |
| F3 | Colour accuracy is at/below the **41.67% majority-class baseline**; balanced accuracy is at chance | No |
| F4 | Object identity: group-significant (2.78% vs 1.39%, p = 0.016) but beats its own null in only **3 of 12** subjects; mean **−0.08** of the 6.17 bits needed | Yes |
| F5 | Leave-one-subject-out transfer is significant in **3 of 12** held-out subjects, at chance for the other nine | Yes |
| F6 | 27–59% of epoch variance is slow drift; decoding peaks at 440–660 ms, not the 100–300 ms category window | Yes |
| F7 | The proposed identification metric is at chance for blind predictors *by construction*, where F1 gave a fixed shape 77.01 | No |

F1–F3 and F7 follow from the released point clouds and colour labels plus the
papers' own published numbers, so they do not depend on our decoders being good.
F4 and F5 are measured across the full 12-subject cohort; both correct an
earlier 3–4 subject subsample where the effects looked absent entirely.

## Modelling attempt — did not beat the published numbers

Four approaches were built and run on the official split (all 12 subjects, test
repetitions averaged). Full write-up in
[results/MODELLING_RESULTS.md](results/MODELLING_RESULTS.md).

| Model | obj@1 | obj@5 | above own null |
| --- | --- | --- | --- |
| Chance | 1.39 | 6.94 | — |
| CALIB-Net deep (1.9 M params) | 1.74 | 7.12 | p = 0.26 |
| CALIB-Net best of sweep (w64, drop 0.6) | 2.43 | 8.16 | p = 0.005 |
| Shallow, per-subject | 2.43 | 10.76 | 2/12 |
| Shallow, pooled over 12 subjects | 2.66 | 10.82 | 3/12 |
| **Ensemble (best)** | **2.72** | **11.98** | **5/12** |
| Neuro-3D CVPR'25 | 5.91 | 16.30 | not reported |
| BrainGS CVPR'26 | 6.48 | 18.75 | not reported |

Two measured negatives: **capacity is not the bottleneck** (1.9 M params gives
93.7% train / 1.74% test) and **subject pooling does not help** (12× data,
+0.23 points, paired t(11) = 0.63, p = 0.54). On the best subjects the ensemble
exceeds the published cohort means — sub07 6.94/19.44, sub03 5.56/20.14 — while
seven subjects stay at chance.

This does **not** show the published methods are wrong; we simply did not match
their ~6%, most plausibly for engineering reasons. Reported as such.

## Deliverables

| File | What it is |
| --- | --- |
| [proposal/proposal.html](proposal/proposal.html) | Web dossier — the full argument with charts ([published](https://claude.ai/code/artifact/15fea198-8592-4310-81b5-111d752dd890)) |
| [proposal/proposal_slides.pptx](proposal/proposal_slides.pptx) | 14-slide deck for presenting live |
| [manuscript/main.pdf](manuscript/main.pdf) | Compiled manuscript — 4 pages, all five results tables typeset |
| [manuscript/main.tex](manuscript/main.tex) | Journal manuscript skeleton (IEEEtran), method-first structure |
| [manuscript/tables/](manuscript/tables/) | LaTeX tables, **generated** from `results/*.json` |

## Layout

```text
lit/          the two source papers
scripts/      download, preprocessing, every pilot, and the build scripts
results/      JSON output of each pilot (every number in the deliverables)
proposal/     web dossier, slide deck, rendered figures
manuscript/   LaTeX skeleton + generated tables + bibliography
data/raw/     EEG-3D — point clouds + all 12 subjects' EEG (not in version control)
```

Rebuild the deliverables after re-running any pilot:

```bash
python scripts/build_slides.py        # -> proposal/proposal_slides.pptx + figures
bash   scripts/build_manuscript.sh    # -> manuscript/tables/*.tex, then main.pdf
```

The manuscript build needs a LaTeX distribution on `PATH` (MiKTeX or TeX Live).
It regenerates the tables first, so the PDF can never quote a stale number.

## Reproducing

```bash
python scripts/download_data.py 01,02,03      # selective HF download
python scripts/prepare_eeg.py 01,02,03        # extract + official train/test split

python scripts/pilot_a_prior_baselines.py     # F2  stimulus-blind null baselines
python scripts/pilot_a2_metric_saturation.py  # F1  F1-threshold sweep, discriminability
python scripts/pilot_b_decodable_information.py  # F3, F4  bits + colour baselines
python scripts/pilot_c_temporal_crosssubject.py  # F5  temporal profile + LOSO
python scripts/pilot_e_signal_forensics.py    # F6  drift / ERP forensics
python scripts/pilot_f_drift_removal.py       # F6  preprocessing sweep
python scripts/pilot_g_identification_metric.py  # F7  the proposed metric (Pillar I)
python scripts/pilot_d_bayes_optimal.py       # Pillar III  barycentre readout
python scripts/consolidate_full_cohort.py     # F4, F5  all 12 subjects, group stats
```

Modelling (see `model/`):

```bash
python model/train.py --subjects all --epochs 60   # CALIB-Net, pooled
python model/sweep.py                              # capacity / regularisation grid
python model/shallow_pooled.py                     # pooled vs per-subject, the pooling lever
python model/final_ensemble.py                     # best result; weights fitted on validation
```

Split discipline: objects 00–05 train, **06–07 validation**, 08–09 test. Epoch
selection and ensemble weights use validation only — an earlier version selected
on test, which inflated results and was fixed before anything was recorded.

`scripts/eeg3d.py` holds shared loading and featurisation and encodes the
official split (objects 00–07 train, 08–09 test) and normalisation copied from
the Neuro-3D dataloader.

## Notes and caveats

- Our decoders are linear / shrinkage-LDA and reach roughly half the published
  top-1, so F4–F6 describe the signal available to a simple model rather than an
  upper bound on deep encoders.
- Neither source paper specifies its Chamfer convention, scale, or F1 threshold,
  and no metric code is in the Neuro-3D release. Cross-paper comparisons here
  assume the ×10⁻² convention the papers state. Fixing this is part of Pillar I.
- `video_new.zip` (2.75 GB) and `model3d.zip` (2.44 GB) were skipped; the pilots
  need only the point clouds, EEG, and precomputed CLIP features.
