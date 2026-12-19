"""LaTeX tables from generated/results.json (collect_results.py): main RealSI table at SimulS2ST-Omni's latency budgets,
ACL60/60 table, the pre-registered range tests, the paired SDR ablation, and the full m1-m6 appendix tables."""

from __future__ import annotations

import json
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
R = json.load(open(PAPER / "generated/results.json"))
OMNI = {"en2zh": [(1.18, 19.80), (1.98, 24.21), (2.46, 25.01), (2.98, 25.54)],
        "zh2en": [(1.18, 14.89), (1.92, 19.55), (2.40, 21.07), (2.98, 22.47)]}
FAMS = [("LA2", ["LA2"]), ("Hold", ["Hold"]), ("Vote", ["Vote"]), ("TTB", ["Head", "HeadRisk"]), ("ABC", ["Amort", "Amort-b0", "Amort-bm1"]),
        ("ABC+SDR", ["AmortRisk", "AmortRisk-b0", "AmortRisk-bm1"])]


def best(points, x):
    ok = [p for p in points if p["laal"] <= x + 1e-9]
    return max(ok, key=lambda p: p["bleu"]) if ok else None


def cell(p, bold=False):
    if p is None:
        return "--"
    v = f"{p['bleu']:.2f}"
    v = f"\\textbf{{{v}}}" if bold else v
    return f"{v}\\,{{\\scriptsize({p['laal']:.2f})}}"


def realsi_main():
    rows = []
    for d, nice in (("en2zh", "En$\\rightarrow$Zh"), ("zh2en", "Zh$\\rightarrow$En")):
        for k, (x, ob) in enumerate(OMNI[d]):
            cells = []
            for _, fams in FAMS:
                pts = [p for f in fams for p in R["realsi"].get(f"{d}|{f}", [])]
                cells.append(best(pts, x))
            top = max([c["bleu"] for c in cells if c] + [ob])
            row = [nice if k == 0 else "", f"m{k + 1}", f"{x:.2f}",
                   (f"\\textbf{{{ob:.2f}}}" if ob == top else f"{ob:.2f}")]
            row += [cell(c, c is not None and c["bleu"] == top) for c in cells]
            rows.append(" & ".join(row) + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    body = "\n".join(rows)
    (PAPER / "generated/tab_realsi_main.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccccc}
\toprule
 & Tier & Budget (s) & SimulS2ST-Omni$^\dagger$ & LA2 & Hold-$n$ & Vote & \ttb{}($+$\sdr) & \abc{} & \abc+\sdr \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{RealSI S2ST within SimulS2ST-Omni's latency tiers ($\leq$3\,s): best ASR-BLEU (mean of three talker seeds) among
a policy's operating points whose segment LAAL (s, in parentheses) fits the tier's budget; ``--'': none fits. $^\dagger$Reported numbers (beam search, $n{=}4$) from \citet{he2026simuls2st}.}
\label{tab:realsi-main}
\end{table*}
""")


def p_fmt(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"


def range_tests():
    names = {"Head(t0.5,b4)-LA2": "\\ttb{} (frozen Thinker)", "4b(b1)-LA2": "\\abc", "4b+scheme1(b1)-LA2": "\\abc+\\sdr",
             "Head+4b+scheme1-LA2": "Full system (\\ttb{} $\\cup$ \\abc+\\sdr)"}
    rows, rows_short = [], []
    for key, label in names.items():
        cells, short = [], []
        for d in ("en2zh", "zh2en"):
            for r in R["tests"][f"realsi_{d}"]:
                if r["range_s"] == "2.0,3.0":
                    v = r[key]
                    s = f"{v['mean_diff']:+.2f}"
                    s = f"\\textbf{{{s}}}" if v["p"] < 0.05 else s
                    cells.append(f"{s} {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & {p_fmt(v['p'])}")
                    short.append(f"{s} & {p_fmt(v['p'])}")
        acl = {"Head(t0.5,b4)-LA2": "Head(t0.5)-LA2", "4b(b1)-LA2": "4b(b1)-LA2", "4b+scheme1(b1)-LA2": "4b+scheme1(b1)-LA2",
               "Head+4b+scheme1-LA2": "AllBayes-LA2"}[key]
        for r in R["tests"]["acl"]:
            if r["range_s"] == "2.0,3.0":
                v = r[acl]
                s = f"{v['mean_diff']:+.2f}"
                s = f"\\textbf{{{s}}}" if v["p"] < 0.05 else s
                cells.append(f"{s} {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & {p_fmt(v['p'])}")
                short.append(f"{s} & {p_fmt(v['p'])}")
        rows.append(label + " & " + " & ".join(cells) + r" \\")
        rows_short.append(label.replace("Full system (\\ttb{} $\\cup$ \\abc+\\sdr)", "Full system") + " & " + " & ".join(short) + r" \\")
    # main text: gains and p only; the appendix keeps the intervals
    (PAPER / "generated/tab_range_tests.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{RealSI En$\rightarrow$Zh} & \multicolumn{2}{c}{RealSI Zh$\rightarrow$En} & \multicolumn{2}{c}{ACL60/60} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
vs.\ LA2 & $\bar{\Delta}$ & $p$ & $\bar{\Delta}$ & $p$ & $\bar{\Delta}$ & $p$ \\
\midrule
""" + "\n".join(rows_short) + r"""
\bottomrule
\end{tabular}}
\caption{Pre-registered test: mean BLEU gain over LA2 across budgets of 2.0--3.0\,s with one fixed setting per family;
paired bootstrap, one-sided $p$ (intervals in Table~\ref{tab:range-full}). Full system: \ttb{} $\cup$ \abc+\sdr.}
\label{tab:range}
\end{table}
""")
    (PAPER / "generated/tab_range_tests_full.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{RealSI En$\rightarrow$Zh (S2ST)} & \multicolumn{2}{c}{RealSI Zh$\rightarrow$En (S2ST)} & \multicolumn{2}{c}{ACL60/60 En$\rightarrow$Zh (S2TT)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Policy vs.\ LA2 & $\bar{\Delta}$BLEU [95\% CI] & $p$ & $\bar{\Delta}$BLEU [95\% CI] & $p$ & $\bar{\Delta}$BLEU [95\% CI] & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Table~\ref{tab:range} with two-sided 95\% bootstrap intervals: paired bootstrap over sentences (RealSI, three
talker seeds) or reference segments (ACL60/60), 1{,}000 resamples, one-sided $p$.}
\label{tab:range-full}
\end{table*}
""")


def sdr_ablation():
    pick = lambda key: next(val for k, val in R["tests"]["paired_scheme1"].items() if k.startswith(key))
    settings = [("0.5", "m1", "$-1$"), ("0.5", "0", "0"), ("0.5", "1", "1"), ("1", "0", "0"), ("1", "1", "1")]
    # main text: both directions side by side, gain and p only
    short = []
    for w, b, bl in settings:
        cells = []
        for d in ("en2zh", "zh2en"):
            v = pick(f"{d} m{w} b{b}")
            g = f"{v['diff']:+.2f}"
            cells.append((f"\\textbf{{{g}}}" if v["p_b_not_better"] < 0.05 else g) + f" & {p_fmt(v['p_b_not_better'])}")
        short.append(f"{w} & {bl} & " + " & ".join(cells) + r" \\")
    (PAPER / "generated/tab_sdr.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{cccccc}
\toprule
 & & \multicolumn{2}{c}{En$\rightarrow$Zh} & \multicolumn{2}{c}{Zh$\rightarrow$En} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
$\Delta$ (s) & $b_0$ & Gain & $p$ & Gain & $p$ \\
\midrule
""" + "\n".join(short) + r"""
\bottomrule
\end{tabular}
\caption{\sdr{} ablation on RealSI: ASR-BLEU gain of \abc+\sdr{} over \abc{} at the same $\Delta$ and $b_0$ (three seeds,
paired bootstrap, one-sided $p$; full numbers in Table~\ref{tab:sdr-full}).}
\label{tab:sdr}
\end{table}
""")
    # appendix: BLEU of both policies and intervals, plus ACL60/60
    rows = []
    for d, nice in (("en2zh", "En$\\rightarrow$Zh"), ("zh2en", "Zh$\\rightarrow$En")):
        for i, (w, b, bl) in enumerate(settings):
            v = pick(f"{d} m{w} b{b}")
            s = f"{v['diff']:+.2f}"
            s = f"\\textbf{{{s}}}" if v["p_b_not_better"] < 0.05 else s
            rows.append(f"{nice if i == 0 else ''} & {w} & {bl} & {v['a_bleu']:.2f} & {v['b_bleu']:.2f} & {s} {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & {p_fmt(v['p_b_not_better'])} \\\\")
    for r in R["tests"]["acl_scheme1"]:
        v = r["4b+scheme1(all b)-4b(all b)"]
        s = f"{v['mean_diff']:+.2f}"
        s = f"\\textbf{{{s}}}" if v["p"] < 0.05 else s
        rows.append(f"ACL60/60 & \\multicolumn{{2}}{{c}}{{budgets {r['range_s'].replace(',', '--')}\\,s}} & & & {s} {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & {p_fmt(v['p'])} \\\\")
    (PAPER / "generated/tab_sdr_full.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & $\Delta$ (s) & $b_0$ & \abc & +\sdr & Gain [95\% CI] & $p$ \\
\midrule
""" + "\n".join(rows[:5]) + "\n\\midrule\n" + "\n".join(rows[5:10]) + "\n\\midrule\n" + "\n".join(rows[10:]) + r"""
\bottomrule
\end{tabular}}
\caption{Full \sdr{} ablation: \abc{} with and without \sdr{} (RealSI ASR-BLEU, three seeds each; ACL60/60 BLEU at
matched StreamLAAL budgets). Bold: one-sided $p<0.05$; intervals are two-sided.}
\label{tab:sdr-full}
\end{table}
""")


def acl_main():
    budgets = [(1.30, 40.80, "--"), (1.90, 51.51, "41.32"), (2.48, 51.94, "41.32"), (2.89, 53.24, "48.77")]
    fams = [("LA2", ["LA2"]), ("TTB", ["Head", "HeadRisk"]), ("ABC", ["Amort"]), ("ABC+SDR", ["AmortRisk"])]
    rows = []
    for x, beam, greedy in budgets:
        cells = [best([p for f in fs for p in R["acl"].get(f, [])], x) for _, fs in fams]
        top = max(c["bleu"] for c in cells if c) if any(cells) else None
        rows.append(f"{x:.2f} & {beam:.2f} & {greedy} & " + " & ".join(cell(c, c is not None and c["bleu"] == top) for c in cells) + r" \\")
    (PAPER / "generated/tab_acl_main.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.6pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{ccccccc}
\toprule
 & \multicolumn{2}{c}{SimulS2ST-Omni$^\dagger$} & \multicolumn{4}{c}{Same Thinker, same segmentation (ours)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}
Budget & beam 4 & greedy & LA2 & \ttb & \abc & \abc+\sdr \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{ACL60/60-dev long-form En$\rightarrow$Zh S2TT: best BLEU (StreamLAAL, s) within SimulS2ST-Omni's beam-search
budgets. $^\dagger$Read from Fig.~5 of \citet{he2026simuls2st}.}
\label{tab:acl}
\end{table}
""")


def appendix_full():
    lines = []
    names = [("LA2", "LA2"), ("Head", "TTB: head posterior ($\\tau{=}0.5$)"), ("HeadRisk", "TTB + SDR"),
             ("Amort", "ABC ($b_0{=}1$)"), ("Amort-b0", "ABC ($b_0{=}0$)"), ("Amort-bm1", "ABC ($b_0{=}{-}1$)"),
             ("AmortRisk", "ABC+SDR ($b_0{=}1$)"), ("AmortRisk-b0", "ABC+SDR ($b_0{=}0$)"), ("AmortRisk-bm1", "ABC+SDR ($b_0{=}{-}1$)"),
             ("Hold", "Hold-$n$"), ("Vote", "Vote ($n{=}8$, $\\gamma{=}0.8$)"), ("Amort-s1", "ABC, adapter s1 ($b_0{=}1$)"),
             ("Amort-s2", "ABC, adapter s2 ($b_0{=}1$)"), ("AmortRisk-s1", "ABC+SDR, adapter s1 ($b_0{=}1$)"),
             ("AmortRisk-s2", "ABC+SDR, adapter s2 ($b_0{=}1$)"), ("AmortRisk-b0-r0.75", "ABC+SDR, $r\\times0.75$ ($b_0{=}0$)"),
             ("AmortRisk-b0-r1.25", "ABC+SDR, $r\\times1.25$ ($b_0{=}0$)")]
    for d, nice in (("en2zh", "En$\\rightarrow$Zh"), ("zh2en", "Zh$\\rightarrow$En")):
        for fam, label in names:
            pts = R["realsi"].get(f"{d}|{fam}", [])
            if not pts:
                continue
            pm = "$\\pm$"
            cells = ", ".join(f"{p['bleu']:.2f}" + ("" if p["sd"] is None else pm + format(p["sd"], ".2f")) + f"/{p['laal']:.2f}" for p in pts)
            lines.append(f"{nice} & {label} & \\parbox[t]{{0.62\\textwidth}}{{\\raggedright {cells}}} \\\\[2pt]")
    (PAPER / "generated/tab_appendix_full.tex").write_text(r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{llp{0.64\textwidth}}
\toprule
Dir. & Policy & Operating points: ASR-BLEU (mean$\pm$sd over talker seeds) / segment LAAL (s), ordered by latency \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{All RealSI S2ST operating points used in this paper.}
\label{tab:appendix-full}
\end{table*}
""")


def appendix_acl():
    lines = []
    names = [("LA2", "LA2"), ("Head", "TTB ($\\tau{=}0.5$)"), ("HeadRisk", "TTB + SDR"), ("Amort", "ABC"),
             ("AmortRisk", "ABC+SDR"), ("Oracle", "Oracle commitment")]
    for fam, label in names:
        pts = R["acl"].get(fam, [])
        cells = ", ".join(f"{p['bleu']:.2f}/{p['laal']:.2f}" + ("" if p.get("bias") is None else f"$_{{b_0={p['bias']}}}$")
                          for p in sorted(pts, key=lambda p: p["laal"]))
        lines.append(f"{label} & \\parbox[t]{{0.74\\textwidth}}{{\\raggedright {cells}}} \\\\[2pt]")
    (PAPER / "generated/tab_appendix_acl.tex").write_text(r"""\begin{table*}[t]
\centering
\scriptsize
\begin{tabular}{lp{0.76\textwidth}}
\toprule
Policy & Operating points: BLEU / StreamLAAL (s), ordered by latency; \abc{} points carry their base bias \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{All ACL60/60-dev long-form En$\rightarrow$Zh S2TT operating points. Figure~\ref{fig:curves} draws the upper
envelope of each policy.}
\label{tab:appendix-acl}
\end{table*}
""")


if __name__ == "__main__":
    realsi_main(); range_tests(); sdr_ablation(); acl_main(); appendix_full(); appendix_acl()
    print("tables written")
