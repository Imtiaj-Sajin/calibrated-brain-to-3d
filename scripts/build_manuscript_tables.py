"""Generate the manuscript's LaTeX tables directly from results/*.json.

Keeping the tables generated rather than hand-typed means the paper can never
drift from the numbers the code actually produced.
"""
import os
import json

RES = r"g:\codes\Ass\ML_1\project\results"
OUT = r"g:\codes\Ass\ML_1\project\manuscript\tables"
os.makedirs(OUT, exist_ok=True)


def load(n):
    return json.load(open(os.path.join(RES, n)))


def write(name, body):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(body)
    print(f"  {name}")


# ── Table 1: stimulus-blind and oracle baselines ─────────────────────────── #
a = load("pilot_a_prior_baselines.json")["baselines"]
order = [("B4 unit sphere shell", "Unit sphere shell", "blind"),
         ("B2 random train object (1 draw)", "Random training object", "blind"),
         ("B1 global medoid (fixed shape)", "One fixed shape for all 144", "blind"),
         ("B7 ORACLE sibling test object", "Sibling test object, same category", "orac"),
         ("B3 best-of-5 random train (matched)", "Best-of-5 random training", "blind"),
         ("B5 ORACLE category medoid", "Oracle category medoid", "orac"),
         ("B6 ORACLE cat, best-of-5", "Oracle category, best-of-5", "orac")]
rows = []
for k, lab, kind in order:
    r = a[k]
    mark = r"$\varnothing$" if kind == "blind" else r"$\star$"
    rows.append(f"{lab} & {mark} & {r['CD_L2_x100']:.2f} & {r['CD_L1_x100']:.2f} "
                f"& {r['F1@0.01']:.2f} & {r['F1@0.02']:.2f} \\\\")
write("tab_baselines.tex", r"""\begin{table*}[t]
\centering\small
\caption{Stimulus-blind ($\varnothing$, zero neural information) and oracle ($\star$, told
the true category) baselines on the EEG-3D test split, against the published results.
Chamfer is reported $\times 100$; F1 at the stated distance threshold.}
\label{tab:baselines}
\begin{tabular}{lccccc}
\toprule
Predictor & & CD$_{L2}$ & CD$_{L1}$ & F1@.01 & F1@.02 \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
Neuro-3D~\cite{neuro3d} \emph{reported} & & 5.35 & --- & \multicolumn{2}{c}{F1 $=77.01$, $\tau$ unstated} \\
BrainGS~\cite{braings} \emph{reported}  & & 2.32 & --- & \multicolumn{2}{c}{---} \\
\bottomrule
\end{tabular}
\end{table*}
""")

# ── Table 2: F1 threshold saturation ─────────────────────────────────────── #
a2 = load("pilot_a2_metric_saturation.json")
taus = a2["taus"]
show = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4]
lab = {"blind fixed shape (fish_03)": r"One fixed shape ($\varnothing$)",
       "oracle category prototype": r"Oracle category prototype ($\star$)",
       "same object + 0.02 jitter": "The true object $+$ jitter",
       "random different-category pair": r"Random wrong-category object ($\varnothing$)"}
rows = []
for k, l in lab.items():
    v = a2["f1_sweep"][k]["f1"]
    rows.append(l + " & " + " & ".join(f"{v[str(t)]:.1f}" for t in show) + r" \\")
write("tab_f1_saturation.tex", r"""\begin{table*}[t]
\centering\small
\caption{F1 as a function of the distance threshold $\tau$. At the $\tau$ that reproduces
the published $F1=77.01$, a single fixed shape emitted for every test object attains the
published score. The threshold is not stated in~\cite{neuro3d} and no metric code is released.}
\label{tab:f1sat}
\begin{tabular}{l""" + "c" * len(show) + r"""}
\toprule
& \multicolumn{""" + str(len(show)) + r"""}{c}{threshold $\tau$} \\
\cmidrule(l){2-""" + str(len(show) + 1) + r"""}
Predictor & """ + " & ".join(f"{t:g}" for t in show) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

# ── Table 3: cohort decoding ─────────────────────────────────────────────── #
c = load("consolidated_full_cohort.json")
rows = []
for r in sorted(c["per_subject"], key=lambda r: -r["object72"]["top1"]):
    o, col = r["object72"], r["colour6"]
    star = r"\textbf{" + f"{o['p']:.3f}" + "}" if o["p"] < 0.05 else f"{o['p']:.3f}"
    rows.append(f"{r['sub']} & {o['top1']:.2f} & {star} & {o['bits']:+.3f} "
                f"& {col['top1']:.2f} & {col['balanced_acc']:.2f} \\\\")
s = c["summary"]
write("tab_cohort.tex", r"""\begin{table*}[t]
\centering\small
\caption{Per-subject decoding across the full EEG-3D cohort ($n=12$) with a regularised
linear decoder. Bits recovered is $\log_2 72$ minus the mean negative log-likelihood, so it
is negative when the decoder is confidently wrong more often than right. Colour balanced
accuracy corrects for the severe class imbalance; balanced chance is 16.67\%.}
\label{tab:cohort}
\begin{tabular}{lccccc}
\toprule
& \multicolumn{3}{c}{72-way object identity} & \multicolumn{2}{c}{6-way colour} \\
\cmidrule(lr){2-4}\cmidrule(l){5-6}
Subject & top-1 (\%) & $p$ & bits & top-1 (\%) & balanced (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
\textbf{Cohort mean} & \textbf{""" + f"{s['object72']['mean_top1']:.2f}" + r"""} &
\textbf{""" + f"{s['object72']['group_p']:.3f}" + r"""} &
\textbf{""" + f"{s['object72']['mean_bits']:+.3f}" + r"""} &
\textbf{""" + f"{s['colour6']['mean_top1']:.2f}" + r"""} &
\textbf{""" + f"{s['colour6']['mean_balanced_acc']:.2f}" + r"""} \\
Chance / majority baseline & 1.39 & --- & 0.000 & """ + \
    f"{s['colour6']['majority_top1']:.2f}" + r""" & 16.67 \\
\bottomrule
\end{tabular}
\end{table*}
""")

# ── Table 4: identification metric ───────────────────────────────────────── #
g = load("pilot_g_identification_metric.json")
key = [("blind fixed shape", r"One fixed shape ($\varnothing$)"),
       ("blind random train object", r"Random training object ($\varnothing$)"),
       ("category posterior, top-1 = 6.5%", "Category posterior @ 6.5\\% (current SOTA)"),
       ("category posterior, top-1 = 25.0%", "Category posterior @ 25\\%"),
       ("category posterior, top-1 = 50.0%", "Category posterior @ 50\\%"),
       ("category posterior, top-1 = 100.0%", "Perfect 72-way classifier"),
       ("ORACLE exact object", r"The exact object ($\star$)")]
rows = [f"{l} & {g['results'][k]['mean_rank']:.1f} & "
        f"{g['results'][k]['top1_identification']:.2f} & "
        f"{g['results'][k]['top10_identification']:.2f} & "
        f"{g['results'][k]['percentile']:.1f} \\\\" for k, l in key]
write("tab_identification.tex", r"""\begin{table*}[t]
\centering\small
\caption{The proposed identification metric on the 144-object test set. A stimulus-blind
predictor sits at chance \emph{by construction}, the property Chamfer and F1 lack
(cf.\ Tab.~\ref{tab:f1sat}). Note that even a perfect category classifier reaches only the
78th percentile: category identity does not determine which exemplar was seen.}
\label{tab:identification}
\begin{tabular}{lcccc}
\toprule
Predictor & mean rank & top-1 (\%) & top-10 (\%) & percentile \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
Chance & """ + f"{g['chance_rank']:.1f}" + r""" & """ + \
    f"{g['chance_top1']:.2f}" + r""" & 6.94 & 50.0 \\
\bottomrule
\end{tabular}
\end{table*}
""")

# ── Table 5: preprocessing / drift ───────────────────────────────────────── #
f = load("pilot_f_drift_removal.json")
rows = []
for k, v in f.items():
    label = k.replace("%", r"\%")
    rows.append(f"{label} & {v['mean_top1']:.2f} & {v['mean_top5']:.2f} "
                f"& {v['n_significant']}/5 " + r"\\")
write("tab_preprocessing.tex", r"""\begin{table*}[t]
\centering\small
\caption{Effect of nuisance-variance handling on 72-way decoding (5 subjects, chance 1.39\%
top-1). Restricting the decoder to the canonical 50--350\,ms object-category window drops
performance to chance, while the late window does not --- the released epochs do not behave
like a visual category response.}
\label{tab:preproc}
\begin{tabular}{lccc}
\toprule
Preprocessing & top-1 (\%) & top-5 (\%) & \#\,significant \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")

print("\nAll tables written to", OUT)


# NOTE: tables/tab_model.tex is authored by hand -- it aggregates numbers from
# model_sweep.json, model_shallow_pooled.json and model_final_ensemble.json.
# This script does not overwrite it.
