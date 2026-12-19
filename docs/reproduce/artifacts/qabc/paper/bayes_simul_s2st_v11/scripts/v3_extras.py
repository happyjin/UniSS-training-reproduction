"""v3 tables from the experiment reports (no number is typed by hand):
  tab_fluency.tex   RealSI speech output with and without the fluency rules (FR), talker seed 1
  tab_refine.tex    test-time refinements of the amortized posterior: held-out AUC/NLL, RealSI paired tests, and the
                    oracle-commitment headroom under FR on the training-domain dev set
  v3_extras.json    every number quoted in the text, with its source
Sources: reports/uniss_m2_fluency_bayes_v3cfg (FR, LA2+FR, no-SDR, M2), reports/uniss_m2_bayesrisk_v1/v2 (test-time
Bayes-risk policies), reports/uniss_m2_bayesrisk_sf (step 0/0b held-out AUC, step 1 oracle on dev)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
REP = ROOT / "reports"
sys.path.insert(0, str(REP / "uniss_m2_bayesrisk_v2"))
import compare_all as ca  # noqa: E402

DIRS = (("en2zh", "En$\\rightarrow$Zh"), ("zh2en", "Zh$\\rightarrow$En"))
# (row label, run per direction); FR = the fluency rules of Sec. 3.6
FLU_ROWS = [
    ("LA2", {"en2zh": "la2w0.75", "zh2en": "la2w0.5"}),
    ("LA2+\\flu", {"en2zh": "la2v3w0.5", "zh2en": "la2v3w0.4"}),
    ("\\abc+\\sdr", {"en2zh": "m2", "zh2en": "m2"}),
    ("\\abc+\\flu", {"en2zh": "nosdr", "zh2en": "nosdr"}),
    ("\\abc+\\sdr+\\flu", {"en2zh": "v3", "zh2en": "v3"}),
]


def minus(tex: str) -> str:
    """Typeset negative numbers with a math minus."""
    return re.sub(r"(?<![\w$])-(?=\d)", "$-$", tex)


def finals(d):
    res = {}
    for f in ca.FINALS:
        f = Path(f.format(d=d))
        if f.exists():
            for k, v in json.load(open(f)).items():
                res.setdefault(k, v)
    return res


def pair(path, base, run):
    v = json.load(open(REP / path))[run]
    return {"base": base, **{k: v["vs_base_bleu"][k] for k in ("diff", "ci95", "p_b_not_better")},
            "utmos": v.get("vs_base_utmos")}


def fluency(out):
    rows = []
    for label, runs in FLU_ROWS:
        cells = [label]
        for d, _ in DIRS:
            r = finals(d)[f"{runs[d]}_{d}"]
            ab = ca.abrupt(f"{runs[d]}_{d}")
            cells += [f"{r['laal_s']:.2f}", f"{r['asr_bleu']:.2f}", f"{r['utmos']:.2f}" if "utmos" in r else "--",
                      f"{ab:.2f}" if ab is not None else "--", f"{100 * r['one_unit_blocks']:.1f}",
                      f"{100 * r['talker_err']:.1f}"]
            out["fluency"].setdefault(d, {})[label] = {"run": runs[d], "laal": r["laal_s"], "asr_bleu": r["asr_bleu"],
                                                        "utmos": r.get("utmos"), "abrupt_per_min": ab,
                                                        "one_unit": r["one_unit_blocks"], "misread": r["talker_err"]}
        rows.append(" & ".join(cells) + r" \\")
        if label == "\\abc+\\sdr":
            rows.append(r"\midrule")
    # paired tests quoted in the text
    v3c = "uniss_m2_fluency_bayes_v3cfg"
    for d in ("en2zh", "zh2en"):
        f = json.load(open(REP / v3c / f"final_{d}.json"))
        out["tests"][f"m2_vs_full_{d}"] = {**{k: f[f"m2_{d}"]["vs_base_bleu"][k] for k in ("diff", "ci95", "p_b_not_better")},
                                           "utmos": f[f"m2_{d}"].get("vs_base_utmos"), "note": "M2 minus full system"}
        out["tests"][f"nosdr_vs_full_{d}"] = {**{k: f[f"nosdr_{d}"]["vs_base_bleu"][k] for k in ("diff", "ci95", "p_b_not_better")},
                                              "note": "ABC+FR minus full system"}
    out["tests"]["zh2en_full_bm0.5_vs_la2fr_w0.4"] = pair(f"{v3c}/pair_zh2en_lo.json", "la2v3w0.4", "v3bm0.5")
    out["tests"]["zh2en_full_b0_vs_la2fr_w0.4"] = pair(f"{v3c}/pair_zh2en_lo.json", "la2v3w0.4", "v3b0")
    out["tests"]["en2zh_full_b1_vs_la2fr_w0.5"] = pair(f"{v3c}/pair_en2zh_lo.json", "la2v3w0.5", "v3")
    body = minus("\n".join(rows))
    (PAPER / "generated/tab_fluency.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccccccc}
\toprule
 & \multicolumn{6}{c}{En$\rightarrow$Zh} & \multicolumn{6}{c}{Zh$\rightarrow$En} \\
\cmidrule(lr){2-7}\cmidrule(lr){8-13}
System & LAAL & BLEU$\uparrow$ & UTMOS$\uparrow$ & Abrupt$\downarrow$ & 1-unit$\downarrow$ & Misread$\downarrow$
       & LAAL & BLEU$\uparrow$ & UTMOS$\uparrow$ & Abrupt$\downarrow$ & 1-unit$\downarrow$ & Misread$\downarrow$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{RealSI speech output with and without the fluency rules (\flu, \S\ref{sec:fr}) at each system's default
operating point (talker seed 1). Abrupt: abrupt pauses per minute of speech; 1-unit: single-unit blocks (\%); Misread:
the Talker's error rate against the block text (\%). \abc+\flu{} Zh$\rightarrow$En includes one sentence whose last
block loops (730 words).}
\label{tab:fluency}
\end{table*}
""")


def refine(out):
    sf0 = json.load(open(REP / "uniss_m2_bayesrisk_sf/step0.json"))["dirs"]
    sf1 = json.load(open(REP / "uniss_m2_bayesrisk_sf/step0b.json"))["dirs"]
    dev_rows = [("Amortized posterior (\\abc)", lambda d: sf0[d]["cv"]["abc"]),
                ("$\\;$recalibrated on 8 read statistics", lambda d: sf0[d]["cv"]["fit"]),
                ("$\\;$+ sentence effect, filtered", lambda d: sf0[d]["cv"]["filter"]),
                ("$\\;$+ sentence effect, oracle$^\\ast$", lambda d: sf0[d]["cv"]["oracle"]),
                ("$\\;$+ unit history", lambda d: sf1[d]["cv"]["fit_T+history"])]
    rows = []
    for label, get in dev_rows:
        cells = [label]
        for d, _ in DIRS:
            m = get(d)
            cells += [f"{m['auc']:.3f}", f"{m['nll']:.3f}"]
            out["refine_dev"].setdefault(d, {})[label] = m
        rows.append(" & ".join(cells) + r" \\")
    dev_body = minus("\n".join(rows))

    # RealSI: test-time Bayes-risk policies against the nearest-LAAL v3-FR point (paired), as compare_all reports them
    rs = [("en2zh", "brPF-b0.5", "v1, recalibrated posterior"), ("en2zh", "br2Ah3t-b1", "v2, hard \\flu{} set"),
          ("en2zh", "br2Ah3t-b1.5", "v2, hard \\flu{} set"), ("en2zh", "br2Ah3t-b2.5", "v2, hard \\flu{} set"),
          ("zh2en", "brPO-b0", "v1, + per-talk update"), ("zh2en", "br2P-a0.75-b0", "v2, abrupt-pause constraint"),
          ("zh2en", "br2Ph4t-b0", "v2, hard \\flu{} set"), ("zh2en", "br3Pd-a1-b0", "v2, constraint + seam set$^\\dagger$")]
    rrows = []
    for d, run, label in rs:
        res = finals(d)
        k = f"{run}_{d}"
        v = res[k]
        p = ca.paired(k)
        base, b, u = p
        v3 = sorted((x for x in res if x.startswith("v3")), key=lambda x: res[x]["laal_s"])
        xs = [res[x]["laal_s"] for x in v3]
        ab3 = [(res[x]["laal_s"], ca.abrupt(x)) for x in v3]
        ab3 = [q for q in ab3 if q[1] is not None]
        ratio = ca.abrupt(k) / float(np.interp(v["laal_s"], [q[0] for q in ab3], [q[1] for q in ab3]))
        sig = b["ci95"][0] > 0 or b["ci95"][1] < 0
        usig = u is not None and "ci95" in u and (u["ci95"][0] > 0 or u["ci95"][1] < 0)
        db = f"{b['diff']:+.2f}"
        du = f"{u['diff']:+.3f}" if u else "--"
        rrows.append(" & ".join([("En$\\rightarrow$Zh" if d == "en2zh" else "Zh$\\rightarrow$En"), label,
                                 f"{v['laal_s']:.2f}", f"\\textbf{{{db}}}" if sig else db,
                                 f"[{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]",
                                 f"\\textbf{{{du}}}" if usig else du, f"{ratio:.2f}"]) + r" \\")
        out["refine_realsi"][k] = {"label": label, "laal": v["laal_s"], "base": base, "bleu": b, "utmos": u,
                                   "abrupt_ratio": round(ratio, 3)}
    rs_body = minus("\n".join(rrows))

    # oracle commitment on the dev set against the dev v3-FR curve at the same LAAL (pseudo-talk timeline)
    orows = []
    for d, _ in DIRS:
        curve = json.load(open(REP / f"uniss_m2_bayesrisk_v2/dev/talk_check_{d}.json"))
        orc = json.load(open(REP / f"uniss_m2_bayesrisk_sf/dev_oracle_{d}.json"))
        v3 = sorted(((v["laal_s"], v["bleu"], v["talk_abrupt_per_min"]) for k, v in curve.items() if k.startswith("v3")))
        xs, ys, za = (np.array(c) for c in zip(*v3))
        for k, v in orc.items():
            dlt = v["bleu"] - float(np.interp(v["laal_s"], xs, ys))
            rat = v["talk_abrupt_per_min"] / float(np.interp(v["laal_s"], xs, za))
            out["oracle_dev"][f"{k}_{d}"] = {"laal": v["laal_s"], "bleu": v["bleu"], "delta_vs_v3fr": round(dlt, 2),
                                             "abrupt_ratio": round(rat, 2), "one_unit": v["one_unit_blocks"]}
        h = [k for k in orc if k != "oracle"][0]
        brs = curve
        best = {"en2zh": ["Ah3t-b1.5", "Ah3t-b2.5"], "zh2en": ["Ph4t-b0"]}[d]
        gains = [brs[b]["bleu"] - float(np.interp(brs[b]["laal_s"], xs, ys)) for b in best]
        out["oracle_dev"][f"v2_best_{d}"] = {"runs": best, "delta_vs_v3fr": [round(g, 2) for g in gains]}
        orows.append(" & ".join([("En$\\rightarrow$Zh" if d == "en2zh" else "Zh$\\rightarrow$En"),
                                 f"{orc['oracle']['laal_s']:.2f}",
                                 f"{out['oracle_dev'][f'oracle_{d}']['delta_vs_v3fr']:+.2f}",
                                 f"{out['oracle_dev'][f'oracle_{d}']['abrupt_ratio']:.2f}",
                                 f"{orc[h]['laal_s']:.2f}", f"{out['oracle_dev'][f'{h}_{d}']['delta_vs_v3fr']:+.2f}",
                                 f"{out['oracle_dev'][f'{h}_{d}']['abrupt_ratio']:.2f}",
                                 "/".join(f"{g:+.2f}" for g in gains)]) + r" \\")
    or_body = minus("\n".join(orows))

    (PAPER / "generated/tab_refine.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{En$\rightarrow$Zh} & \multicolumn{2}{c}{Zh$\rightarrow$En} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Survival posterior & AUC$\uparrow$ & NLL$\downarrow$ & AUC$\uparrow$ & NLL$\downarrow$ \\
\midrule
""" + dev_body + r"""
\bottomrule
\end{tabular}}
\caption{Test-time refinements of the amortized posterior, scored on the stable lengths of held-out training-domain
reads (two-fold cross-validation by sentence; 136k / 63k unit rows). Recalibration: a logistic posterior on the \abc{}
logit and seven read statistics with the \abc{} logit as its prior mean; sentence effect: a random intercept
$b_n\sim\mathcal{N}(0,\tau^2)$ filtered after every read on which earlier draft units were rewritten; unit history: how
many earlier reads drafted, kept and changed the unit. $^\ast$$b_n$ from the stable lengths of all other reads of the
sentence, which are not observable at test time.}
\label{tab:refine-dev}
\end{table}

\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.6pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
 & Test-time Bayes-risk policy & LAAL & $\Delta$BLEU & 95\% CI & $\Delta$UTMOS & Abrupt$\times$ \\
\midrule
""" + rs_body + r"""
\bottomrule
\end{tabular}}
\caption{Test-time Bayes-risk policies on top of \abc{} on RealSI, paired against the \abc+\sdr+\flu{} point nearest in
LAAL (talker seed 1; bold: CI excludes 0). Abrupt$\times$: abrupt pauses relative to \abc+\sdr+\flu{} at the same LAAL.
$^\dagger$A second look at RealSI Zh$\rightarrow$En.}
\label{tab:refine-realsi}
\end{table}

\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{3}{c}{Oracle} & \multicolumn{3}{c}{Oracle + \flu} & Best test-time \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
 & LAAL & $\Delta$BLEU & Abr.$\times$ & LAAL & $\Delta$BLEU & Abr.$\times$ & $\Delta$BLEU \\
\midrule
""" + or_body + r"""
\bottomrule
\end{tabular}}
\caption{Headroom of commitment timing on the training-domain dev set (805 utterances in pseudo-talks of eight,
text BLEU on the modelled timeline): oracle commitment of exactly $S_k$ units, with and without the fluency rules,
against the \abc+\sdr+\flu{} curve at the same LAAL; last column: the best test-time Bayes-risk policies of
Table~\ref{tab:refine-realsi} on the same dev set.}
\label{tab:oracle-fr}
\end{table}
""")


def main():
    out = {"fluency": {}, "tests": {}, "refine_dev": {}, "refine_realsi": {}, "oracle_dev": {}}
    fluency(out)
    refine(out)
    (PAPER / "generated/v3_extras.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["tests"], indent=1))
    print(json.dumps(out["oracle_dev"], indent=1))


if __name__ == "__main__":
    main()
