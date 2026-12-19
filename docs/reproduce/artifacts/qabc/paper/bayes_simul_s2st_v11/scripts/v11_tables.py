"""v11 tables from generated/v11_offline.json, v11_devctrl.json and v11_cont.json (whichever exist).

    python paper/bayes_simul_s2st_v11/scripts/v11_tables.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

G = Path(__file__).resolve().parents[1] / "generated"
NICE = {"en2zh": "En$\\rightarrow$Zh", "zh2en": "Zh$\\rightarrow$En"}
SYS = {"la2": "LA2", "p5": "\\qabc", "gate": "binary gate", "linlogit": "linear log-odds", "seqb": "within-block (seq-B)"}


def load(name):
    p = G / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def sg(x, d=2):
    return "--" if x is None else re.sub(r"^-", "$-$", f"{x:+.{d}f}")


def fp(p):
    if p is None:
        return "--"
    return "${<}.001$" if p < 0.001 else f"{p:.3f}"


def table(name, cols, head, rows, caption, label, star=False):
    env = "table*" if star else "table"
    (G / name).write_text(f"""\\begin{{{env}}}[t]
\\centering
\\small
\\setlength{{\\tabcolsep}}{{2.6pt}}
\\resizebox{{{'\\textwidth' if star else '\\columnwidth'}}}{{!}}{{%
\\begin{{tabular}}{{{cols}}}
\\toprule
{head} \\\\
\\midrule
""" + "\n".join(rows) + f"""
\\bottomrule
\\end{{tabular}}}}
\\caption{{{caption}}}
\\label{{{label}}}
\\end{{{env}}}
""")


def posthoc(off):
    rows = []
    for d in ("en2zh", "zh2en"):
        by = {(r["policy"], r["w"]): r for r in off["posthoc"][d]}
        for w in (1.0, 2.0, 3.0):
            a, b = by[("LA2", w)], by[("A0", w)]
            rows.append(f"{NICE[d] if w == 1.0 else ''} & {w:g}\\,s & {a['bleu']:.2f} / {b['bleu']:.2f} & {a['laal_seg']:.2f} / {b['laal_seg']:.2f} & "
                        f"{a['laal_cont']:.2f} / {b['laal_cont']:.2f} & {a['wait']:.2f} / {b['wait']:.2f} & {a['drift']:.2f} / {b['drift']:.2f} & "
                        f"{a['tail']:.1f} / {b['tail']:.1f} \\\\")
    table("tab_v11_posthoc.tex", "llcccccc",
          "v10 re-timing & $\\Delta$ & ASR-BLEU & LAAL seg. & LAAL cont. & Wait (s) & Drift (s/min) & Tail (s)", rows,
          "v10's one clock per recording, re-timed after decoding (LA2 / \\qabc, s0, three talker seeds): decisions were taken "
          "with the queue reset at every sentence and without throughput control, so ASR-BLEU is the sentence-level runs'. "
          "LAAL seg.: the registered segment LAAL; cont.: every unit at its block's start on the talk clock.", "tab:v11-posthoc")


def rules(off, cont):
    rows = []
    for d in ("en2zh", "zh2en"):
        a = off["rules"][d]
        c = (cont or {}).get("dirs", {}).get(d, {}).get("rules_share") if cont else None
        def cell(x):
            st, df = x["states"], x["differ_from_p5"]
            return (f"{100 * st.get('q=0', 0):.0f} / {100 * st.get('0<q<D', 0):.0f} / {100 * st.get('q>=D', 0):.0f} & "
                    f"{100 * df['gate']:.1f} & {100 * df['linlogit']:.1f} & {100 * df['seqb']:.1f}")
        rows.append(f"{NICE[d]} & sentence reset (v10) & {cell(a)} \\\\")
        if c and c["reads"]:
            rows.append(f" & one clock (v11) & {cell(c)} \\\\")
    table("tab_v11_rules.tex", "llcccc",
          "& Queue at the read & $q{=}0$ / $0{<}q{<}\\Delta$ / $q{\\ge}\\Delta$ (\\%) & gate & lin.\\ log-odds & seq-B", rows,
          "How often each rule would commit a different number of units than \\qabc's $\\tau(q)$ on the same draft and queue "
          "(\\% of \\qabc's reads, windows up to 3\\,s). Under sentence reset most reads see an empty or a full window of queue, "
          "where $\\tau(q)$ and the binary gate coincide.", "tab:v11-rules")


def matched(off, section, key, d, L):
    """the two policies' rates interpolated at segment LAAL L (s), over the six windows"""
    import numpy as np
    ph = {(r["policy"], r["w"]): r["laal_seg"] for r in off["posthoc"][d]}
    rows = off[section][d]["rows"] if section == "irrev" else off[section][d]
    out = []
    for pol in ("LA2", "A0"):
        pts = sorted((ph[(pol, r["w"])], r[key]) for r in rows if r["policy"] == pol)
        x, y = np.array([a for a, _ in pts]), np.array([b for _, b in pts])
        out.append(float(np.interp(L, x, y)) if x.min() <= L <= x.max() else None)
    return out


def pc(v):
    return "--" if v is None else f"{100 * v:.1f}"


def irrev(off):
    rows = []
    ph = {d: {(r["policy"], r["w"]): r for r in off["posthoc"][d]} for d in ("en2zh", "zh2en")}
    for d in ("en2zh", "zh2en"):
        rr = {(r["policy"], r["w"]): r for r in off["irrev"][d]["rows"]}
        for w in (0.5, 1.0, 2.0, 3.0):
            a, b = rr[("LA2", w)], rr[("A0", w)]
            la, lb = ph[d][("LA2", w)]["laal_seg"], ph[d][("A0", w)]["laal_seg"]
            t = lambda r: " / ".join(f"{100 * x:.0f}" for x in r["by_crossing_tercile"])  # noqa: E731
            rows.append(f"{NICE[d] if w == 0.5 else ''} & {w:g}\\,s & {la:.2f} / {lb:.2f} & {100 * a['irrev_rate']:.1f} / "
                        f"{100 * b['irrev_rate']:.1f} & {t(a)} & {t(b)} \\\\")
    for d in ("en2zh", "zh2en"):
        for L in (2.0, 2.5):
            a, b = matched(off, "irrev", "irrev_rate", d, L)
            rows.append(f"{NICE[d] if L == 2.0 else ''} & at LAAL {L:g}\\,s & -- & {pc(a)} / {pc(b)} & & \\\\")
    table("tab_v11_irrev.tex", "llcccc",
          "& $\\Delta$ & LAAL (LA2 / \\qabc) & Irreversible (\\%) & LA2 by crossing & \\qabc{} by crossing", rows,
          "Irreversible deviations on RealSI (registered runs, talker seed 0): share of units committed before a sentence's "
          "last read that lie beyond the common prefix with the same Thinker's whole-utterance translation (an upper bound "
          "on irreversible errors: wording can differ without error), overall and by tercile of word-order crossing "
          "(low / mid / high; mBERT alignment of transcript and reference). Compare at equal LAAL, not equal $\\Delta$.",
          "tab:v11-irrev")


def critical(off):
    rows = []
    ph = {d: {(r["policy"], r["w"]): r for r in off["posthoc"][d]} for d in ("en2zh", "zh2en")}
    for d in ("en2zh", "zh2en"):
        rr = {(r["policy"], r["w"]): r for r in off["critical"][d]}
        for w in (0.5, 1.0, 2.0, 3.0):
            a, b = rr[("LA2", w)], rr[("A0", w)]
            la, lb = ph[d][("LA2", w)]["laal_seg"], ph[d][("A0", w)]["laal_seg"]
            rows.append(f"{NICE[d] if w == 0.5 else ''} & {w:g}\\,s & {la:.2f} / {lb:.2f} & {100 * a['num_vs_offline']:.1f} / "
                        f"{100 * b['num_vs_offline']:.1f} & {100 * a['neg_vs_offline']:.1f} / {100 * b['neg_vs_offline']:.1f} & "
                        f"{100 * a['num_vs_ref']:.1f} / {100 * b['num_vs_ref']:.1f} & {100 * a['neg_vs_ref']:.1f} / {100 * b['neg_vs_ref']:.1f} \\\\")
    for d in ("en2zh", "zh2en"):
        for L in (2.0, 2.5):
            a, b = matched(off, "critical", "num_vs_offline", d, L)
            c, e = matched(off, "critical", "neg_vs_offline", d, L)
            rows.append(f"{NICE[d] if L == 2.0 else ''} & at LAAL {L:g}\\,s & -- & {pc(a)} / {pc(b)} & {pc(c)} / {pc(e)} & & \\\\")
    table("tab_v11_critical.tex", "llccccc",
          "& $\\Delta$ & LAAL & Numbers $\\ne$ offline & Negation $\\ne$ offline & Numbers $\\ne$ ref. & Negation $\\ne$ ref.", rows,
          "Rule-based critical-error checks on the committed RealSI translations (LA2 / \\qabc, \\% of sentences): the "
          "multiset of numbers differs, or a negation word appears on one side only, against the same Thinker's "
          "whole-utterance translation and against the reference (references write numbers differently, so the latter is "
          "a high floor). Automatic, not a human annotation.", "tab:v11-critical")


def axes(off):
    rows = []
    for d in ("en2zh", "zh2en"):
        a = off["axes"][d]
        rows.append(f"{NICE[d]} & {sg(a['commit']['E1'])} ({fp(a['commit']['E1_p'])}) & {sg(a['content']['E1'])} "
                    f"({fp(a['content']['E1_p'])}) & {sg(a['speech']['E1'])} ({fp(a['speech']['E1_p'])}) \\\\")
    table("tab_v11_axes.tex", "lccc",
          "E1 (one-sided $p$) & Text at commit & Text when heard & Speech (registered)", rows,
          "The registered RealSI gain on three time axes: the committed text timed at commit (it ignores the queue, which "
          "is what \\qabc{} exploits), the same text timed when it is heard, and the speech. Word-aligned LAAL moves both "
          "policies by 0.7--1.1\\,s (Table~\\ref{tab:wordlaal}).", "tab:v11-axes")


def dev(dc):
    rows = []
    for d in ("en2zh", "zh2en"):
        for c in ("none", "fr", "strong"):
            s = dc["summary"][f"{d}|{c}"]
            rows.append(f"{NICE[d] if c == 'none' else ''} & {c} & {s['bleu']:.2f} & {s['drift']:.2f} & {s['wait']:.2f} & "
                        f"{s['tail']:.1f} & {s['speech_over_source']:.2f} \\\\")
    g = dc["gamma"]
    table("tab_v11_dev.tex", "llccccc",
          "Dev pseudo-talks & Control & ASR-BLEU & Drift (s/min) & Wait (s) & Tail (s) & Speech / source", rows,
          f"Choosing the throughput control on the spontaneous dev (prereg.~v6 \\S1; LA2 and \\qabc's sentence-level "
          f"blocks at 0.5/1/2\\,s, one talker seed, means over the six runs). Paired speed gain per step "
          f"$\\gamma$ = {g['en2zh']['gamma']:.4f} / {g['zh2en']['gamma']:.4f}. Chosen: {dc['choice']}.", "tab:v11-dev")


def cont(cn):
    rows = []
    for d in ("en2zh", "zh2en"):
        D = cn["dirs"][d]
        for key, lab in (("H1", "H1 (registered, LAAL $\\le$5\\,s)"), ("H2", "H2 (registered, LAAL $\\le$5\\,s)"),
                         ("H1_all", "\\qabc{} vs.\\ LA2, common range"), ("H2_all", "$\\tau(q)$ vs.\\ gate, common range"),
                         ("X_linlogit_vs_p5_all", "lin.\\ log-odds vs.\\ $\\tau(q)$, common range"),
                         ("X_seqb_vs_p5_all", "seq-B vs.\\ $\\tau(q)$, common range"),
                         ("X_gate_vs_la2_all", "gate vs.\\ LA2, common range")):
            x = D.get(key)
            if not x:
                continue
            ph = f"{fp(x.get('p_holm'))}" if key in ("H1", "H2") else "--"
            if x["E1"] is None:
                rows.append(f"{NICE[d] if key == 'H1' else ''} & {lab} & not testable$^\\dagger$ & -- & -- & -- \\\\")
                continue
            rng = f"{x['lo']:.2f}--{x['hi']:.2f}" + ("" if x["testable"] else "$^\\dagger$")
            rows.append(f"{NICE[d] if key == 'H1' else ''} & {lab} & {rng} & {sg(x['E1'])} [{sg(x['E1_ci'][0])}, {sg(x['E1_ci'][1])}] & "
                        f"{fp(x['p'])} & {ph} \\\\")
    table("tab_v11_cont.tex", "llcccc", "One clock per talk & Comparison & LAAL range (s) & E1 [95\\% CI] & $p$ & $p_\\mathrm{Holm}$", rows,
          "Registered tests on one clock per RealSI recording (prereg.~v6): decisions see the carried-over tracked queue, the "
          "same throughput control for every policy, s0, six read windows, talker seeds 0--1. E1 on continuous LAAL up to "
          "5\\,s, whole talks resampled, one-sided, Holm over the two directions per hypothesis; the other rows are secondary. "
          "$^\\dagger$the curves share less than 0.5\\,s of continuous LAAL below 5\\,s (\\qabc's starts at 7--8\\,s), so the registered "
          "tests cannot be computed; the common-range rows are secondary and were not registered.", "tab:v11-cont")
    rows = []
    for d in ("en2zh", "zh2en"):
        P, B = cn["dirs"][d]["points"], cn["dirs"][d]["backlog"]
        for w in ("0.5", "1", "2", "3"):
            cells = []
            for s in ("la2", "p5", "gate"):
                p = P.get(f"{s}|{float(w):g}")
                cells.append("--" if p is None else f"{p['bleu']:.2f} @ {p['laal_cont']:.2f}")
            b0, b1 = B.get(f"la2|{w}", {}), B.get(f"p5|{w}", {})
            rows.append(f"{NICE[d] if w == '0.5' else ''} & {w}\\,s & " + " & ".join(cells) +
                        f" & {b0.get('wait', float('nan')):.2f} / {b1.get('wait', float('nan')):.2f} & {b0.get('drift', float('nan')):.2f} / "
                        f"{b1.get('drift', float('nan')):.2f} & {b0.get('tail', float('nan')):.1f} / {b1.get('tail', float('nan')):.1f} \\\\")
    table("tab_v11_contpts.tex", "llcccccc",
          "& $\\Delta$ & LA2 & \\qabc & binary gate & Wait (s) & Drift (s/min) & Tail (s)", rows,
          "One clock per talk, per read window: ASR-BLEU @ continuous LAAL (s), and the backlog of LA2 / \\qabc{} (mean "
          "queue wait at commit, its slope over talk time, speech still playing after the talk).", "tab:v11-contpts")


def main():
    off, dc, cn = load("v11_offline"), load("v11_devctrl"), load("v11_cont")
    if off:
        posthoc(off); rules(off, cn); irrev(off); critical(off); axes(off)
    if dc:
        dev(dc)
    if cn:
        cont(cn)
    print("tables written")


if __name__ == "__main__":
    main()
