"""v5 tables (no number typed by hand) for the unified method QABC = amortized posterior + queue-aware Bayes risk.

  tab_range_tests.tex / tab_range_tests_full.tex   pre-registered range tests of the frozen-Thinker posterior (TTB),
        QABC with a constant risk (QABC_Delta) and QABC against LA2, from generated/results.json; Holm-adjusted p of
        QABC over the three test sets. The post-hoc union "TTB u ABC+SDR" of v3/v4 is dropped.
  tab_v2_baselines.tex   QABC against LA2, Hold-n and Vote on RealSI (2-3 s), from results.json and
        generated/src/p90_range_qabc_{Hold,Vote}_{d}.jsonl (si_budget_bootstrap, the v2 protocol; src/p90_qabc_range.sh).
  tab_offline.tex        whole-utterance (offline) text BLEU of the frozen Thinker and the adapted one (generated/offline.json).
  tab_prereg_text.tex    the v4 pre-registered text endpoints E1/E2 on LA2's 15 windows (generated/realsi_text.json).
  relabel()              renames the policies in every other generated table to the v5 names (labels only).
  v5_extras.json         every number quoted in the text, with its source.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
G = PAPER / "generated"
R = json.load(open(G / "results.json"))["tests"]
DIRS = (("en2zh", "En$\\rightarrow$Zh"), ("zh2en", "Zh$\\rightarrow$En"))
FAM = [("\\ttb{} (frozen Thinker)", "Head(t0.5,b4)-LA2", "Head(t0.5)-LA2"),
       ("\\qabcc{} (constant risk)", "4b(b1)-LA2", "4b(b1)-LA2"),
       ("\\qabc", "4b+scheme1(b1)-LA2", "4b+scheme1(b1)-LA2")]


def pfmt(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"


def minus(tex: str) -> str:
    return re.sub(r"(?<![\w$-])-(?=\d)", "$-$", tex)


def row_of(key, rng):
    return next(r for r in R[key] if r["range_s"] == rng)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def range_tests(out):
    blocks = [("2.0--3.0\\,s", {"en2zh": ("realsi_en2zh", "2.0,3.0"), "zh2en": ("realsi_zh2en", "2.0,3.0"), "acl": ("acl", "2.0,3.0")}),
              ("below 2\\,s", {"en2zh": ("realsi_lowlat_en2zh", "1.6,2.0"), "zh2en": ("realsi_lowlat_zh2en", "1.8,2.0"),
                              "acl": ("acl", "1.7,2.0")})]
    short, full = [], []
    for title, src in blocks:
        short.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{Budgets {title}}}}} \\\\")
        full.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{Budgets {title}}} (RealSI {src['en2zh'][1].replace(',', '--')} / "
                    f"{src['zh2en'][1].replace(',', '--')}\\,s, ACL60/60 {src['acl'][1].replace(',', '--')}\\,s)}} \\\\")
        for label, kr, ka in FAM:
            vals = [row_of(*src["en2zh"])[kr], row_of(*src["zh2en"])[kr], row_of(*src["acl"])[ka]]
            out["range"][f"{title}|{label}"] = vals
            s, f = [], []
            for v in vals:
                g = f"{v['mean_diff']:+.2f}"
                g = f"\\textbf{{{g}}}" if v["p"] < 0.05 else g
                s.append(f"{g} & {pfmt(v['p'])}")
                f.append(f"{g} {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & {pfmt(v['p'])}")
            short.append(label + " & " + " & ".join(s) + r" \\")
            full.append(label + " & " + " & ".join(f) + r" \\")
        if title.startswith("2.0"):
            qv = [row_of(*src[d])["4b+scheme1(b1)-LA2" if d != "acl" else "4b+scheme1(b1)-LA2"]["p"] for d in ("en2zh", "zh2en", "acl")]
            out["holm_qabc_2to3"] = dict(zip(("en2zh", "zh2en", "acl"), holm(qv)))
        short.append(r"\midrule")
        full.append(r"\midrule")
    short, full = short[:-1], full[:-1]
    head = r""" & \multicolumn{2}{c}{RealSI En$\rightarrow$Zh} & \multicolumn{2}{c}{RealSI Zh$\rightarrow$En} & \multicolumn{2}{c}{ACL60/60} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
vs.\ LA2 & $\bar{\Delta}$ & $p$ & $\bar{\Delta}$ & $p$ & $\bar{\Delta}$ & $p$ \\
\midrule
"""
    h = out["holm_qabc_2to3"]
    (G / "tab_range_tests.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.6pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
""" + head + "\n".join(short) + r"""
\bottomrule
\end{tabular}}
\caption{Pre-registered range test: mean BLEU gain over LA2 across a range of budgets, one fixed setting per policy
($b_0{=}1$, no \flu); RealSI ASR-BLEU (three talker seeds), ACL60/60 text BLEU; paired bootstrap, one-sided $p$. Holm
over the three test sets (2--3\,s, \qabc): """ + f"{pfmt(h['en2zh'])}, {pfmt(h['zh2en'])}, {pfmt(h['acl'])}" + r""".
Intervals in Table~\ref{tab:range-full}.}
\label{tab:range}
\end{table}
"""))
    (G / "tab_range_tests_full.tex").write_text(minus(r"""\begin{table*}[t]
\centering
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{RealSI En$\rightarrow$Zh (S2ST)} & \multicolumn{2}{c}{RealSI Zh$\rightarrow$En (S2ST)} & \multicolumn{2}{c}{ACL60/60 En$\rightarrow$Zh (S2TT)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Policy vs.\ LA2 & $\bar{\Delta}$BLEU [95\% CI] & $p$ & $\bar{\Delta}$BLEU [95\% CI] & $p$ & $\bar{\Delta}$BLEU [95\% CI] & $p$ \\
\midrule
""" + "\n".join(full) + r"""
\bottomrule
\end{tabular}}
\caption{Table~\ref{tab:range} with two-sided 95\% bootstrap intervals: paired bootstrap over sentences (RealSI, three
talker seeds) or reference segments (ACL60/60), 1{,}000 resamples, one-sided $p$.}
\label{tab:range-full}
\end{table*}
"""))


def baselines(out):
    rows = []
    src = {d: {ref: json.loads(open(G / "src" / f"p90_range_qabc_{ref}_{d}.jsonl").read().splitlines()[1])
               for ref in ("Hold", "Vote")} for d, _ in DIRS}
    items = [("\\qabc{} vs.\\ LA2", lambda d: row_of(f"realsi_{d}", "2.0,3.0")["4b+scheme1(b1)-LA2"]),
             ("\\qabc{} vs.\\ Hold-$n$", lambda d: src[d]["Hold"]["QABC-Hold"]),
             ("\\qabc{} vs.\\ Vote", lambda d: src[d]["Vote"]["QABC-Vote"]),
             ("LA2 vs.\\ Hold-$n$", lambda d: src[d]["Hold"]["LA2-Hold"]),
             ("LA2 vs.\\ Vote", lambda d: src[d]["Vote"]["LA2-Vote"])]
    for name, get in items:
        cells = []
        for d, _ in DIRS:
            v = get(d)
            out["baselines"][f"{d}|{name}"] = v
            g = f"{v['mean_diff']:+.2f}"
            cells.append((f"\\textbf{{{g}}}" if v["p"] < 0.05 else g) + f" {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & {pfmt(v['p'])}")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    (G / "tab_v2_baselines.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{RealSI En$\rightarrow$Zh} & \multicolumn{2}{c}{RealSI Zh$\rightarrow$En} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Comparison & $\bar{\Delta}$BLEU [95\% CI] & $p$ & $\bar{\Delta}$BLEU [95\% CI] & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{\qabc{} against every heuristic: mean ASR-BLEU difference across budgets of 2--3\,s, the protocol of
Table~\ref{tab:range} (paired bootstrap, one-sided $p$).}
\label{tab:v2-baselines}
\end{table}
"""))


def offline(out):
    off = json.load(open(G / "offline.json"))
    rows = []
    for name, key in (("Frozen Thinker", "text:base"), ("+ \\qabc{} adapter (seed 0)", "text:s0"),
                      ("+ adapter, seed 1", "text:s1"), ("+ adapter, seed 2", "text:s2"), ("+ adapters, weight average", "text:bma3")):
        cells = []
        for t in ("realsi:en2zh", "realsi:zh2en", "cvss:en2zh", "cvss:zh2en"):
            v = off.get(t, {}).get(key)
            cells.append("--" if v is None else f"{v['bleu']:.2f}")
            if v is not None:
                out["offline"][f"{t}|{key}"] = v["bleu"]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    n = {t: off[t]["text:base"]["n"] for t in ("realsi:en2zh", "realsi:zh2en", "cvss:en2zh", "cvss:zh2en")}
    (G / "tab_offline.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{RealSI} & \multicolumn{2}{c}{CVSS-T} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Whole-utterance text BLEU & En$\rightarrow$Zh & Zh$\rightarrow$En & En$\rightarrow$Zh & Zh$\rightarrow$En \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Offline anchor: the Thinker translating each whole utterance (greedy), without and with the \qabc{} adapter
(""" + f"{n['realsi:en2zh']}/{n['realsi:zh2en']} RealSI and {n['cvss:en2zh']} CVSS-T test utterances" + r"""). The adapter
learns when to stop, not what to say. ``--'': not run.}
\label{tab:offline}
\end{table}
""")


def prereg_text(out):
    t = json.load(open(G / "realsi_text.json"))
    rows = []
    for name, key in (("\\qabc", "A0"), ("\\qabcc{} (constant risk)", "A0-noSDR"), ("\\qabc, adapters averaged", "A1"),
                      ("\\qabcc, adapters averaged", "A1-noSDR")):
        cells = []
        for d, _ in DIRS:
            v = t[key][d]
            out["prereg_text"][f"{d}|{key}"] = {k: v[k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")}
            e1 = f"{v['E1']:+.2f}"
            e1 = f"\\textbf{{{e1}}}" if v["E1_p"] < 0.05 else e1
            cells.append(f"{e1} & {pfmt(v['E1_p'])} & {v['E2']:+.2f} & {pfmt(v['E2_p'])}")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    (G / "tab_prereg_text.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{4}{c}{RealSI En$\rightarrow$Zh} & \multicolumn{4}{c}{RealSI Zh$\rightarrow$En} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
vs.\ LA2 (text) & E1 & $p$ & E2 (s) & $p$ & E1 & $p$ & E2 (s) & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Second pre-registered test, on the committed text (no Talker, no recogniser), every policy on LA2's 15 read
windows: E1, mean BLEU gain at equal latency up to 3\,s; E2, mean latency saved at equal quality (negative: later);
paired bootstrap, one-sided $p$. The posterior was chosen on the training-domain dev set before this test.}
\label{tab:prereg-text}
\end{table}
"""))


# labels only, applied in this order; numbers are never touched
RELABEL = [
    ("Full system: \\ttb{} $\\cup$ \\abc+\\sdr.", ""),
    ("\\abc+\\sdr+\\flu", "\\qabc+\\flu"), ("\\abc+\\flu", "\\qabcc+\\flu"),
    ("\\ttb{}($+$\\sdr)", "\\ttb{}($+$q)"), ("TTB + SDR", "\\ttb{} + queue risk"),
    ("\\abc+\\sdr", "\\qabc"), ("ABC+SDR", "\\qabc"), ("ABCSDR", "\\qabc"),
    ("\\sdr{} ablation on RealSI: ASR-BLEU gain of \\qabc{} over \\abc{}", "Queue-aware risk on RealSI: ASR-BLEU gain of \\qabc{} over \\qabcc{}"),
    ("Full \\sdr{} ablation", "Full ablation of the queue-aware risk"), ("Sensitivity of \\sdr{}", "Sensitivity of the queue-aware risk"),
    ("& +\\sdr &", "& \\qabc &"), ("+\\sdr", "(queue)"),
    ("\\abc{}", "\\qabcc{}"), ("\\abc", "\\qabcc"), ("ABC, adapter", "\\qabcc, adapter"), ("ABC (", "\\qabcc{} ("),
    ("TTB: head posterior", "\\ttb: frozen-Thinker posterior"), ("ABC & \\parbox", "\\qabcc{} & \\parbox"),
    ("\\sdr", "queue-aware risk"),
]
SKIP = {"tab_range_tests.tex", "tab_range_tests_full.tex", "tab_v2_baselines.tex", "tab_offline.tex", "tab_prereg_text.tex"}


def relabel(out):
    for f in sorted(G.glob("tab_*.tex")):
        if f.name in SKIP:
            continue
        s0 = s = f.read_text()
        for a, b in RELABEL:
            s = s.replace(a, b)
        nums = lambda x: re.findall(r"\d+\.\d+", x)
        assert nums(s0) == nums(s), f.name   # labels only
        if s != s0:
            f.write_text(s)
            out["relabelled"].append(f.name)


def main():
    out = {"range": {}, "baselines": {}, "offline": {}, "prereg_text": {}, "relabelled": []}
    range_tests(out)
    baselines(out)
    offline(out)
    prereg_text(out)
    relabel(out)
    (G / "v5_extras.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("v5 tables written; relabelled:", ", ".join(out["relabelled"]))


if __name__ == "__main__":
    main()
