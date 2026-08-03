"""Build the proposal slide deck (PPTX) from the pilot result files.

Charts are rendered with matplotlib into the deck rather than pasted as images
of the web page, so every number traces back to results/*.json.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = r"g:\codes\Ass\ML_1\project"
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "proposal", "figures")
OUT = os.path.join(ROOT, "proposal", "proposal_slides.pptx")
os.makedirs(FIG, exist_ok=True)

INK = RGBColor(0x13, 0x19, 0x1B)
INK2 = RGBColor(0x3B, 0x47, 0x4C)
MUTED = RGBColor(0x5D, 0x6A, 0x71)
PEN = RGBColor(0xB0, 0x34, 0x2B)
PAPER = RGBColor(0xF2, 0xF4, 0xF1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
PENH, MUTEDH = "#b0342b", "#5d6a71"

W, H = Inches(13.333), Inches(7.5)
SERIF = "Georgia"
SANS = "Segoe UI"
MONO = "Consolas"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 11, "axes.edgecolor": "#c7cfca", "axes.linewidth": .8,
    "xtick.color": "#5d6a71", "ytick.color": "#5d6a71", "text.color": "#13191b",
    "axes.labelcolor": "#3b474c", "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#dce1dd",
})


# ───────────────────────────── figures ───────────────────────────── #
def fig_threshold():
    d = json.load(open(os.path.join(RES, "pilot_a2_metric_saturation.json")))
    taus = d["taus"]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    style = {"blind fixed shape (fish_03)": (S2, "One fixed shape for every object (no EEG)", 2.6),
             "oracle category prototype": (S3, "Oracle category prototype", 2.0),
             "same object + 0.02 jitter": (S1, "The true object + small jitter", 2.0)}
    for k, (c, lab, lw) in style.items():
        ax.plot(taus, [d["f1_sweep"][k]["f1"][str(t)] for t in taus],
                color=c, lw=lw, label=lab, solid_joinstyle="round")
    ax.axhline(77.01, color=MUTEDH, ls="--", lw=1.8)
    ax.annotate("Neuro-3D reports F1 = 77.01", (0.398, 78.6), ha="right",
                color=MUTEDH, fontsize=10.5)
    ax.plot([0.273], [77.01], "o", ms=9, color=S2, mec="white", mew=2, zorder=5)
    ax.annotate("τ = 0.273", (0.273, 70), ha="center", color=S2, fontsize=10.5, weight="bold")
    ax.set_xlabel("F1 distance threshold τ  (fraction of object radius)")
    ax.set_ylabel("F1 score")
    ax.set_xlim(0, .41); ax.set_ylim(0, 104)
    ax.grid(axis="y", lw=.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout(); p = os.path.join(FIG, "f1_threshold.png")
    fig.savefig(p, dpi=200); plt.close(fig); return p


def fig_ladder():
    rows = [("Random training object", 16.97, S2), ("One fixed shape, all 144", 9.85, S2),
            ("Sibling test object", 8.80, S2), ("Best-of-5 random training", 6.48, S2),
            ("Oracle category medoid", 6.12, S3), ("Neuro-3D, reported", 5.35, PENH),
            ("Oracle category, best-of-5", 2.78, S3), ("BrainGS, reported", 2.32, PENH)]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=.62)
    for yi, r in zip(y, rows):
        ax.text(r[1] + .3, yi, f"{r[1]:.2f}", va="center", fontsize=10.5,
                color=PENH if r[2] == PENH else INK2.__str__() and "#3b474c",
                weight="bold" if r[2] == PENH else "normal")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=10.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[2] == PENH:
            t.set_color(PENH); t.set_weight("bold")
    ax.set_xlabel("Chamfer distance ×100 — lower is better")
    ax.set_xlim(0, 19); ax.grid(axis="x", lw=.8); ax.set_axisbelow(True)
    fig.tight_layout(); p = os.path.join(FIG, "cd_ladder.png")
    fig.savefig(p, dpi=200); plt.close(fig); return p


def fig_colour():
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    g = np.arange(3); w = .34
    t1 = [39.93, 42.20, 41.03]; t2 = [61.40, 64.92, 72.69]
    ax.bar(g - w / 2, t1, w, color=S1, label="Top-1")
    ax.bar(g + w / 2, t2, w, color=S2, label="Top-2")
    for x, v in zip(g - w / 2, t1):
        ax.text(x, v + 1.2, f"{v:.1f}", ha="center", fontsize=10.5, color="#3b474c")
    for x, v in zip(g + w / 2, t2):
        ax.text(x, v + 1.2, f"{v:.1f}", ha="center", fontsize=10.5, color="#3b474c")
    ax.axhline(41.67, color=MUTEDH, ls="--", lw=1.8)
    ax.axhline(73.61, color=MUTEDH, ls="--", lw=1.8)
    ax.annotate("41.67 — always predict the majority colour", (2.52, 43.2),
                ha="right", color=MUTEDH, fontsize=10)
    ax.annotate("73.61 — majority top-2", (2.52, 75.1), ha="right",
                color=MUTEDH, fontsize=10)
    ax.set_xticks(g)
    ax.set_xticklabels(["Neuro-3D\nCVPR 2025", "BrainGS\nCVPR 2026",
                        "Our linear decoder\n12 subjects"], fontsize=10.5)
    ax.set_ylabel("Colour accuracy (%)"); ax.set_ylim(0, 86)
    ax.grid(axis="y", lw=.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout(); p = os.path.join(FIG, "colour.png")
    fig.savefig(p, dpi=200); plt.close(fig); return p


def fig_temporal():
    d = json.load(open(os.path.join(RES, "pilot_c_temporal_crosssubject.json")))
    subs = list(d["temporal_static"].keys())
    prof = np.array([[w["top5"] for w in d["temporal_static"][s]] for s in subs])
    ts = [w["t_start_ms"] for w in d["temporal_static"][subs[0]]]
    m = prof.mean(0)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.axvspan(100, 300, color=S2, alpha=.10)
    ax.annotate("where object category\nshould appear\n100–300 ms", (200, 9.9),
                ha="center", color=S2, fontsize=10)
    ax.axhline(6.94, color=MUTEDH, ls="--", lw=1.8)
    ax.annotate("chance = 6.94", (880, 7.05), ha="right", color=MUTEDH, fontsize=10)
    ax.plot(ts, m, color=S1, lw=2.6, solid_joinstyle="round")
    i = int(np.argmax(m))
    ax.plot([ts[i]], [m[i]], "o", ms=9, color=S1, mec="white", mew=2, zorder=5)
    ax.annotate(f"peak {m[i]:.2f} at {int(ts[i])}–{int(ts[i])+100} ms",
                (ts[i], m[i] + .28), ha="center", color=S1, fontsize=10.5, weight="bold")
    ax.set_xlabel("Time from static-image onset (ms)")
    ax.set_ylabel("72-way top-5 accuracy (%)  ·  mean of 4 subjects")
    ax.set_ylim(6.2, 10.4); ax.grid(axis="y", lw=.8); ax.set_axisbelow(True)
    fig.tight_layout(); p = os.path.join(FIG, "temporal.png")
    fig.savefig(p, dpi=200); plt.close(fig); return p


def fig_bary():
    d = json.load(open(os.path.join(RES, "pilot_d_bayes_optimal.json")))["rows"]
    x = [r["realised_top1"] for r in d]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.axvspan(0, 8, color=PENH, alpha=.08)
    ax.annotate("published methods\noperate here", (9, 12.3), color=PENH, fontsize=10)
    ax.plot(x, [r["argmax"] for r in d], color=S2, lw=2.6,
            label="Argmax retrieval — classify, then fetch that shape")
    ax.plot(x, [r["bary"] for r in d], color=S1, lw=2.6,
            label="Posterior barycentre — ours")
    ax.fill_between(x, [r["bary"] for r in d], [r["argmax"] for r in d],
                    color=S1, alpha=.10)
    ax.set_xlabel("Category decoding accuracy (%)")
    ax.set_ylabel("Chamfer distance ×100 — lower is better")
    ax.grid(axis="y", lw=.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    fig.tight_layout(); p = os.path.join(FIG, "barycentre.png")
    fig.savefig(p, dpi=200); plt.close(fig); return p


# ───────────────────────────── deck helpers ───────────────────────────── #
def blank(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = PAPER
    return s


def tb(slide, x, y, w, h, text, size=18, color=INK, font=SANS, bold=False,
       align=PP_ALIGN.LEFT, space=0, line=None):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, ln in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line: p.line_spacing = line
        if space: p.space_after = Pt(space)
        r = p.add_run(); r.text = ln
        r.font.size = Pt(size); r.font.color.rgb = color
        r.font.name = font; r.font.bold = bold
    return box


def rule(slide, x, y, w, color=PEN, h=Emu(22860)):
    from pptx.enum.shapes import MSO_SHAPE
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = color; sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def eyebrow(slide, text, color=PEN):
    tb(slide, Inches(.75), Inches(.5), Inches(11), Inches(.3), text.upper(),
       size=11, color=color, font=MONO, bold=True)


def title(slide, text, size=34, y=.95):
    tb(slide, Inches(.75), Inches(y), Inches(11.8), Inches(1.1), text,
       size=size, color=INK, font=SERIF, bold=True, line=1.08)


def chart_slide(prs, eye, head, img, caption):
    s = blank(prs); eyebrow(s, eye); title(s, head, 27)
    rule(s, Inches(.75), Inches(1.72), Inches(1.1))
    s.shapes.add_picture(img, Inches(1.55), Inches(2.02), height=Inches(4.0))
    tb(s, Inches(.75), Inches(6.28), Inches(11.8), Inches(.9), caption,
       size=12.5, color=MUTED, line=1.32)
    return s


def stat_row(slide, items, y=5.55):
    n = len(items); w = 11.83 / n
    for i, (v, k) in enumerate(items):
        x = Inches(.75 + i * w)
        tb(slide, x, Inches(y), Inches(w - .3), Inches(.6), v,
           size=30, color=PEN, font=MONO, bold=True)
        tb(slide, x, Inches(y + .58), Inches(w - .3), Inches(.9), k,
           size=11.5, color=MUTED, line=1.25)


# ───────────────────────────── build ───────────────────────────── #
def main():
    f_thr, f_lad, f_col = fig_threshold(), fig_ladder(), fig_colour()
    f_tmp, f_bar = fig_temporal(), fig_bary()

    prs = Presentation(); prs.slide_width, prs.slide_height = W, H

    # 1 title
    s = blank(prs)
    rule(s, Inches(.75), Inches(1.55), Inches(1.6), PEN, Emu(34290))
    tb(s, Inches(.75), Inches(.85), Inches(11), Inches(.4),
       "RESEARCH PROPOSAL · EEG → 3D VISUAL DECODING", size=12, color=PEN,
       font=MONO, bold=True)
    tb(s, Inches(.75), Inches(1.95), Inches(10.5), Inches(2.1),
       "The prior is doing\nmost of the talking.", size=52, color=INK,
       font=SERIF, bold=True, line=1.02)
    tb(s, Inches(.75), Inches(4.05), Inches(9.4), Inches(1.3),
       "Brain-to-3D decoding from EEG is being won by better generative priors, not by\n"
       "better neural decoding. We re-measured the published benchmarks on the released\n"
       "EEG-3D data — the headline metrics reproduce without using the brain at all.",
       size=15.5, color=INK2, line=1.4)
    stat_row(s, [("77.01", "Published F1 — matched by ONE fixed shape used for all 144 test objects"),
                 ("41.7%", "Majority-colour baseline. Published: 39.9% and 42.2%"),
                 ("−0.08", "Mean bits/trial recovered about identity, of 6.17 needed"),
                 ("3 / 12", "Subjects where identity beats their own permutation null")])

    # 2 the setting
    s = blank(prs); eyebrow(s, "01 — where the field is")
    title(s, "Two years of rapid progress, all of it on the generator")
    rule(s, Inches(.75), Inches(1.95), Inches(1.1))
    tb(s, Inches(.75), Inches(2.35), Inches(6.1), Inches(3.6),
       "Neuro-3D (CVPR 2025) released EEG-3D — 12 subjects, 64-channel EEG,\n"
       "72 categories × 10 objects — and decodes a coloured point cloud with\n"
       "a diffusion decoder.\n\n"
       "BrainGS (CVPR 2026) swaps in 3D Gaussian Splatting, adds a multi-view\n"
       "stabiliser and a colour decoupler, and reports large gains everywhere.\n\n"
       "3D-Telepathy, Mind2Matter, EEG2Mesh and Brain3D all followed within\n"
       "twelve months. Every one of them improves the DECODER.",
       size=14.5, color=INK2, line=1.42)
    tb(s, Inches(7.35), Inches(2.35), Inches(5.2), Inches(.5),
       "Meanwhile, the number that measures\nthe brain's contribution:",
       size=13, color=MUTED, line=1.35)
    tb(s, Inches(7.35), Inches(3.25), Inches(5.2), Inches(1.4),
       "5.91%  →  6.48%", size=34, color=PEN, font=MONO, bold=True)
    tb(s, Inches(7.35), Inches(3.95), Inches(5.2), Inches(1.4),
       "72-way object accuracy, CVPR'25 → CVPR'26.\nChance is 1.39%.",
       size=13, color=MUTED, line=1.35)
    rule(s, Inches(7.35), Inches(4.75), Inches(5.0), RGBColor(0xC7, 0xCF, 0xCA))
    tb(s, Inches(7.35), Inches(5.0), Inches(5.2), Inches(1.4),
       "If a model names the object correctly\n6.5% of the time, what is in the other\n"
       "93.5% of its beautiful reconstructions?",
       size=14.5, color=INK, font=SERIF, line=1.35)

    # 3-7 findings
    chart_slide(prs, "02 — finding F1", "The reported F1 score is reachable by a single fixed shape",
                f_thr,
                "Emitting fish_03 for all 144 test objects reaches F1 = 77.01 at τ = 0.273 — 27% of the object radius. "
                "A random WRONG-category object gets there at τ = 0.369. Neuro-3D does not state its threshold and no "
                "metric code is in the release.")
    chart_slide(prs, "02 — finding F2", "Chamfer places both papers between “no information” and “knows the category”",
                f_lad,
                "Orange = zero neural information. Green = told the true category. Neuro-3D's 5.35 sits between a blind "
                "best-of-5 draw (6.48) and oracle category retrieval (2.78) — about 30% of the available gap. A unit "
                "sphere, off-scale, scores 52.6.")
    chart_slide(prs, "02 — finding F3", "Colour decoding is fully explained by class imbalance",
                f_col,
                "Both papers score colour against “chance = 16.67%”. The correct reference is the constant majority "
                "predictor: 41.67% top-1, 73.61% top-2. Across 12 subjects our balanced accuracy is 17.07 ± 1.00% "
                "against 16.67% balanced chance — t(11) = 1.41, p = 0.19. At chance.")
    chart_slide(prs, "02 — finding F6", "The signal is in the wrong time window",
                f_tmp,
                "Decoding sits at chance through the entire window where object identity should appear, then peaks at "
                "440–660 ms. Between 27% and 59% of epoch variance is a slow ramp. Cropping to 50–350 ms drops top-1 "
                "to 1.25% — chance is 1.39%.")

    # F4/F5 table slide
    s = blank(prs); eyebrow(s, "02 — findings F4 & F5")
    title(s, "A fraction of a bit, and it reaches three people in twelve", 27)
    rule(s, Inches(.75), Inches(1.9), Inches(1.1))
    tb(s, Inches(.75), Inches(2.3), Inches(5.5), Inches(.4), "WITHIN SUBJECT · 72-way identity",
       size=11, color=PEN, font=MONO, bold=True)
    tb(s, Inches(.75), Inches(2.75), Inches(5.5), Inches(3.2),
       "Cohort mean top-1    2.78 ± 1.70%   (chance 1.39%)\n"
       "Group-level test     t(11) = 2.83,  p = 0.016\n"
       "Beats own null in    3 of 12 subjects\n"
       "Mean bits recovered  −0.082  of 6.17 needed\n\n"
       "The effect is real in aggregate. It is not\n"
       "reliable in the individual — and the mean\n"
       "information recovered is NEGATIVE, meaning\n"
       "the decoder is confidently wrong more often\n"
       "than it is right.",
       size=13, color=INK2, font=MONO, line=1.45)
    tb(s, Inches(6.9), Inches(2.3), Inches(5.6), Inches(.4), "ACROSS SUBJECTS · leave-one-out",
       size=11, color=PEN, font=MONO, bold=True)
    tb(s, Inches(6.9), Inches(2.75), Inches(5.6), Inches(3.2),
       "sub07   6.25%   p = 0.002\n"
       "sub01   4.86%   p = 0.012\n"
       "sub03   4.17%   p = 0.026\n"
       "the other nine   at chance\n\n"
       "Neither paper reports generalisation at all.\n"
       "Trained on eleven subjects with no adaptation,\n"
       "three held-out people decode significantly.\n"
       "A shared representation exists — it just does\n"
       "not reach most of the cohort yet.",
       size=13, color=INK2, font=MONO, line=1.45)

    # diagnosis
    s = blank(prs); eyebrow(s, "03 — diagnosis")
    title(s, "The bottleneck is neural information,\nnot generative capacity", 32)
    rule(s, Inches(.75), Inches(2.5), Inches(1.6), PEN, Emu(34290))
    tb(s, Inches(.75), Inches(3.0), Inches(10.8), Inches(1.2),
       "Adding a better 3D generator to a 0.2-bit signal produces a better-looking\nhallucination, not a better reconstruction.",
       size=25, color=PEN, font=SERIF, bold=True, line=1.25)
    tb(s, Inches(.75), Inches(4.5), Inches(10.8), Inches(1.9),
       "The correct responses are to measure the neural contribution honestly, to extract more real signal,\n"
       "and to make the output state what it does and does not know. Those are our three pillars.\n\n"
       "This is not a claim that the published models are broken — EEG-3D is a valuable dataset and both papers\n"
       "are careful engineering. It is a claim that the EVALUATION cannot currently tell decoding from\n"
       "prior-driven plausibility, and the field will keep optimising the wrong thing until it can.",
       size=14.5, color=INK2, line=1.42)

    # we tried to beat it
    s = blank(prs); eyebrow(s, "03b — we tried to beat it")
    title(s, "Four attempts, none of which closed the gap", 27)
    rule(s, Inches(.75), Inches(1.78), Inches(1.1))
    hdr = f"{'model':40s}{'obj@1':>9s}{'obj@5':>9s}{'above null':>14s}"
    rows = [
        ("chance", "1.39", "6.94", "—"),
        ("CALIB-Net deep, 1.9 M params", "1.74", "7.12", "p = 0.26"),
        ("CALIB-Net best of sweep (w64)", "2.43", "8.16", "p = 0.005"),
        ("shallow, per-subject", "2.43", "10.76", "2 / 12"),
        ("shallow, pooled over 12 subjects", "2.66", "10.82", "3 / 12"),
        ("ENSEMBLE — our best", "2.72", "11.98", "5 / 12"),
        ("Neuro-3D   CVPR'25", "5.91", "16.30", "not reported"),
        ("BrainGS    CVPR'26", "6.48", "18.75", "not reported"),
    ]
    tb(s, Inches(.75), Inches(2.18), Inches(9.0), Inches(.3), hdr,
       size=11, color=FAINT if (FAINT := MUTED) else MUTED, font=MONO, bold=True)
    for i, (a, b, c, d) in enumerate(rows):
        y = Inches(2.52 + i * .34)
        col = PEN if "ENSEMBLE" in a else (INK if "CVPR" in a else INK2)
        tb(s, Inches(.75), y, Inches(9.0), Inches(.3),
           f"{a:40s}{b:>9s}{c:>9s}{d:>14s}", size=12, color=col, font=MONO,
           bold="ENSEMBLE" in a)
    tb(s, Inches(.75), Inches(5.42), Inches(11.8), Inches(1.5),
       "Capacity is not the bottleneck — 1.9 M params gives 93.68% TRAIN and 1.74% test.\n"
       "Pooling does not help — 12x more data buys +0.23 points, paired t(11) = 0.63, p = 0.54.\n"
       "But on the best subjects the ensemble beats the published means: sub07 6.94/19.44, sub03 5.56/20.14.\n"
       "Seven of twelve subjects stay at chance. The published means average over exactly this spread.",
       size=13, color=INK2, line=1.42)
    tb(s, Inches(.75), Inches(6.85), Inches(11.8), Inches(.5),
       "This does not show the published methods are wrong. We did not match their ~6%, most plausibly "
       "for engineering reasons, and report it as such.",
       size=11.5, color=MUTED, line=1.35)

    # pillars
    s = blank(prs); eyebrow(s, "04 — proposal")
    title(s, "Decode what is decodable. Guarantee the rest.", 32)
    rule(s, Inches(.75), Inches(2.0), Inches(1.1))
    cols = [
        ("I", "A null-calibrated evaluation protocol",
         "Stimulus-blind nulls matched to each\nsampling protocol.\n\n"
         "Neural Information Gain — a 0-to-1 score\nfor the fraction of the achievable gap\na method actually captures.\n\n"
         "An identification metric that sits at\nchance for blind predictors BY\nCONSTRUCTION. Already built and\nvalidated.\n\n"
         "Balanced scores and permutation tests\nas reporting requirements."),
        ("II", "A drift-robust, transferable front-end",
         "Learn and project out the slow non-visual\nsubspace. A crude cubic detrend already\nlifts mean top-1 from 3.06% to 3.75%.\n\n"
         "Decode a latent trajectory, not one pooled\nvector — bind neural latency to generative\nscale, early to coarse geometry, late to\nsemantics.\n\n"
         "Recover viewpoint from the rotation-locked\nEEG rather than from the stimulus video.\n\n"
         "Subject-adaptive normalisation, evaluated\nleave-one-subject-out."),
        ("III", "Calibrated, set-valued 3D output",
         "Evidential heads over a compact attribute\nspace — category, colour, coarse geometry,\nviewpoint.\n\n"
         "CONFORMAL PREDICTION SETS with\ndistribution-free coverage: “the object is in\nthis set of k shapes with probability ≥ 90%.”\nNever applied in brain-to-3D.\n\n"
         "Render the ensemble and expose a neural\nuncertainty field — which geometry the brain\ndetermined, which the prior supplied.\n\n"
         "Barycentre readout when one object is\nrequired."),
    ]
    for i, (n, h, body) in enumerate(cols):
        x = Inches(.75 + i * 4.05)
        tb(s, x, Inches(2.32), Inches(.6), Inches(.7), n, size=32, color=PEN,
           font=SERIF, bold=True)
        tb(s, x + Inches(.62), Inches(2.42), Inches(3.1), Inches(.8), h,
           size=14.5, color=INK, font=SERIF, bold=True, line=1.2)
        tb(s, x, Inches(3.42), Inches(3.75), Inches(3.5), body,
           size=11, color=INK2, line=1.42)

    # barycentre evidence
    chart_slide(prs, "04 — pillar III, evidence", "Under uncertainty, the right output is a distribution",
                f_bar,
                "Controlled simulation on EEG-3D shapes. The posterior barycentre beats argmax retrieval at all eight "
                "accuracy levels below 100% and loses only at perfect certainty — exactly as the theory predicts "
                "(sign test p = 0.004). At the realistic 5% operating point it improves Chamfer by 4% with no extra "
                "neural information.")

    # plan
    s = blank(prs); eyebrow(s, "05 — execution")
    title(s, "Work plan", 32)
    rule(s, Inches(.75), Inches(1.85), Inches(1.1))
    phases = [("Weeks 1–4", "Complete the audit",
               "All 12 subjects, both published architectures re-run from released code,\nmismatched-EEG permutation tests on the full generative pipeline.",
               "Pillar I benchmark + released harness"),
              ("Weeks 5–10", "Front-end",
               "Nuisance-subspace suppression, time-resolved encoder, rotation-phase\ndecoding, subject-adaptive normalisation with LOSO evaluation.",
               "Measured information gain on NIG"),
              ("Weeks 11–18", "Calibrated decoder",
               "Evidential attribute heads, conformal calibration on a held-out split,\nuncertainty-gated synthesis and the neural uncertainty field.",
               "Coverage curves, set sizes, ablations"),
              ("Weeks 19–24", "Generalisation & write-up",
               "Replicate the protocol on fMRI-Shape and one EEG-2D dataset to show the\nframework is not EEG-3D-specific. Draft and submit.",
               "Manuscript, code, benchmark release")]
    for i, (when, head, body, out) in enumerate(phases):
        y = 2.3 + i * 1.22
        tb(s, Inches(.75), Inches(y), Inches(1.5), Inches(.4), when, size=12,
           color=PEN, font=MONO, bold=True)
        tb(s, Inches(2.4), Inches(y - .04), Inches(3.0), Inches(.4), head,
           size=15, color=INK, font=SERIF, bold=True)
        tb(s, Inches(2.4), Inches(y + .32), Inches(5.6), Inches(.7), body,
           size=11.5, color=MUTED, line=1.35)
        tb(s, Inches(8.5), Inches(y + .02), Inches(4.0), Inches(.7), out,
           size=11.5, color=INK2, line=1.35)
        if i < 3:
            rule(s, Inches(.75), Inches(y + 1.02), Inches(11.8),
                 RGBColor(0xDC, 0xE1, 0xDD), Emu(12700))

    # risks + venues
    s = blank(prs); eyebrow(s, "06 — honest risk register")
    title(s, "What could go wrong", 32)
    rule(s, Inches(.75), Inches(1.85), Inches(1.1))
    risks = [("The improvements are small",
              "Likely — the ceiling is low. The contribution is framed as calibration and correct\nmeasurement, where a modest gain plus a guarantee is a complete result."),
             ("Reviewers read it as an attack",
              "Lead with the constructive framework, keep the audit as motivation, and share\nfindings with the original authors before submission."),
             ("Rotation-phase decoding fails",
              "Plausible — dynamic epochs decoded worse than static in every pilot. A clean null\nwith a power analysis is still reportable; Pillars I and III do not depend on it."),
             ("Someone publishes first",
              "Real — six papers in twelve months. The audit is already done and reproducible;\na short preprint of Pillar I can establish priority early."),
             ("The drift turns out to be load-bearing",
              "If suppressing slow variance destroys accuracy, the models depend on non-visual\nstructure — a more serious finding than the one proposed, and worth reporting.")]
    for i, (h, b) in enumerate(risks):
        y = 2.28 + i * .93
        tb(s, Inches(.75), Inches(y), Inches(4.3), Inches(.4), h, size=14,
           color=PEN, font=SERIF, bold=True)
        tb(s, Inches(5.2), Inches(y - .02), Inches(7.4), Inches(.8), b,
           size=11.5, color=INK2, line=1.35)

    s = blank(prs); eyebrow(s, "07 — target venues")
    title(s, "Where this lands", 32)
    rule(s, Inches(.75), Inches(1.85), Inches(1.1))
    ven = [("IEEE TNNLS", "Q1 · primary target",
            "Trustworthy and calibrated neural decoding is squarely in scope, and the venue\nrewards methodological rigour with statistical backing."),
           ("Neural Networks", "Q1 · strong fit",
            "Regularly publishes critical re-evaluations of neural decoding alongside new\nmethods, so an audit-plus-method paper is a familiar shape."),
           ("Information Fusion", "Q1 · high impact",
            "Fits if the static/dynamic and multi-attribute fusion aspects are foregrounded."),
           ("NeuroImage", "Q1 · neuroscience route",
            "If the temporal-dynamics and brain-region results carry the paper rather than\nthe method.")]
    for i, (n, q, b) in enumerate(ven):
        y = 2.35 + i * 1.12
        tb(s, Inches(.75), Inches(y), Inches(3.4), Inches(.4), n, size=17,
           color=INK, font=SERIF, bold=True)
        tb(s, Inches(.75), Inches(y + .38), Inches(3.4), Inches(.3), q, size=11,
           color=PEN, font=MONO, bold=True)
        tb(s, Inches(4.6), Inches(y + .02), Inches(8.0), Inches(.8), b, size=12,
           color=INK2, line=1.35)

    # closing
    s = blank(prs)
    rule(s, Inches(.75), Inches(2.1), Inches(1.6), PEN, Emu(34290))
    tb(s, Inches(.75), Inches(2.55), Inches(11), Inches(1.6),
       "Everything here is already runnable.", size=40, color=INK,
       font=SERIF, bold=True, line=1.05)
    tb(s, Inches(.75), Inches(3.9), Inches(10.6), Inches(2.2),
       "All twelve subjects downloaded and analysed. Official split and normalisation taken from the\n"
       "authors' own dataloader. Nothing estimated or quoted second-hand except the published figures\n"
       "we compare against.\n\n"
       "Scope note — our decoders are linear or shrinkage-LDA and reach roughly half the published top-1,\n"
       "so F4–F6 describe the signal available to a simple model, not a ceiling on deep encoders.\n"
       "F1–F3 are model-independent: they follow from the released point clouds and colour labels\n"
       "together with the numbers the papers themselves report.",
       size=14, color=INK2, line=1.45)

    prs.save(OUT)
    print(f"saved -> {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
