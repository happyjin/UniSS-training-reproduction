"""v6 tables answering the review of v5 (docs/review_of_v5.zh-CN.md); no number typed by hand.

  tab_crossing.tex   how often the first-failing-unit rule (Prop. 1) differs from the global minimiser over prefix
                     lengths of the summed per-unit losses, on held-out training-domain reads (bayesrisk_v1 dev dumps:
                     per-unit amortized log-odds; units inside a token cannot stop).
  tab_queue.tex      the queue-aware risk at matched settings (results.json paired_scheme1) with both LAALs and Holm
                     over the ten RealSI pairs.
  tab_fr.tex         the fluent-realisation comparisons quoted in the text (reports/uniss_m2_fluency_bayes_v3cfg), each
                     with both LAALs, the paired difference, its 95% CI and Holm over the family; and QABC+FR against
                     QABC's own curve interpolated to the same LAAL.
  v6_extras.json     every number, with its source.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
G = PAPER / "generated"
REP = ROOT / "reports"
FEATS = ("bias", "abc", "forced", "content", "agree", "pause", "pos", "start")
DIRS = (("en2zh", "En$\\rightarrow$Zh"), ("zh2en", "Zh$\\rightarrow$En"))


def pfmt(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"


def minus(tex):
    return re.sub(r"(?<![\w$-])-(?=\d)", "$-$", tex)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def crossing(out):
    rows = []
    for d, nice in DIRS:
        reads = []
        for f in sorted(glob.glob(str(ROOT / f"eval_outputs/uniss_qwen3_omni_v1/bayesrisk_v1/dev_collect2/dump/*_{d}_*"))):
            for line in open(f):
                r = json.loads(line)
                X = np.asarray(r["X"], float).reshape(-1, len(FEATS))
                if len(X) >= 2:
                    reads.append(1 / (1 + np.exp(-np.where(X[:, 2] > 0, 50.0, X[:, 1]))))
        for b in (-1, 0, 1, 2):
            tau = 1 / (1 + np.exp(-b))
            multi = differ = 0
            gaps = []
            for rho in reads:
                K = len(rho)
                above = rho > tau
                ff = int(np.argmin(above)) if not above.all() else K
                if (~above).any() and above[ff:].any():
                    multi += 1
                surv = np.concatenate([[1.0], np.cumprod(rho)])
                tail = np.concatenate([np.cumsum(surv[:K][::-1])[::-1], [0.0]])
                L = (1 - surv) + (1 - tau) * tail
                a_star = int(np.argmin(L))
                if a_star != ff:
                    differ += 1
                    gaps.append((L[ff] - L[a_star]) / max(L[ff], 1e-9))
            v = {"reads": len(reads), "not_single_crossing": multi / len(reads), "differ": differ / len(reads),
                 "rel_gap": float(np.mean(gaps)) if gaps else 0.0}
            out["crossing"][f"{d}|b{b}"] = v
            rows.append(f"{nice if b == -1 else ''} & {b} & {tau:.2f} & {100 * v['not_single_crossing']:.1f} & "
                        f"{100 * v['differ']:.1f} & {100 * v['rel_gap']:.0f} \\\\")
        rows.append(r"\midrule")
    n = {d: out["crossing"][f"{d}|b0"]["reads"] for d, _ in DIRS}
    (G / "tab_crossing.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{lccccc}
\toprule
 & $b_0$ & $\tau_0$ & Multi-cross.\ (\%) & $\ne\arg\min$ (\%) & Gap (\%) \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\caption{The myopic sequential rule (Theorem~\ref{prop:threshold}) against the global minimiser over prefix
lengths of the summed per-unit losses, on held-out training-domain reads (""" + f"{n['en2zh']}/{n['zh2en']}" + r"""
reads, empty queue): reads whose amortized survival crosses the threshold more than once (Multi-cross.); reads where the
two choose different prefixes ($\ne\arg\min$); and, on those, the mean relative loss reduction of the global minimiser (Gap).}
\label{tab:crossing}
\end{table}
"""))


def queue(out):
    R = json.load(open(G / "results.json"))
    pts = R["realsi"]
    pairs = R["tests"]["paired_scheme1"]
    keys = list(pairs)
    adj = holm([pairs[k]["p_b_not_better"] for k in keys])
    fam = {"b0": ("Amort-b0", "AmortRisk-b0"), "b1": ("Amort", "AmortRisk"), "bm1": ("Amort-bm1", "AmortRisk-bm1")}
    rows = []
    for k, ph in zip(keys, adj):
        m = re.match(r"(\w+) m([\d.]+) (b\w+):", k)
        d, w, b = m.group(1), float(m.group(2)), m.group(3)
        la = {f: next((p["laal"] for p in pts[f"{d}|{f}"] if abs(p["m"] - w) < 1e-9), None) for f in fam[b]}
        v = pairs[k]
        out["queue"][k] = {**v, "holm": ph, "laal": la}
        g = f"{v['diff']:+.2f}"
        rows.append((d, w, b, f"{'En$\\rightarrow$Zh' if d == 'en2zh' else 'Zh$\\rightarrow$En'} & {w:g} & "
                     f"{b.replace('bm', '$-$').replace('b', '')} & {la[fam[b][0]]:.2f} & {la[fam[b][1]]:.2f} & "
                     + (f"\\textbf{{{g}}}" if ph < 0.05 else g)
                     + f" {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & {pfmt(v['p_b_not_better'])} & {pfmt(ph)} \\\\"))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    (G / "tab_queue.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
 & $\Delta$ & $b_0$ & LAAL$_{\qabcc}$ & LAAL$_{\qabc}$ & Gain [95\% CI] & $p$ & Holm \\
\midrule
""" + "\n".join(r[3] for r in rows) + r"""
\bottomrule
\end{tabular}}
\caption{The queue-aware risk at matched settings on RealSI: ASR-BLEU of \qabc{} minus \qabcc{} (constant risk), same
adapter, $\Delta$ and $b_0$, three talker seeds each; segment LAAL (s) of both; paired bootstrap, one-sided $p$ and Holm
over the ten pairs (bold: Holm $<0.05$).}
\label{tab:queue}
\end{table}
"""))


def fr(out):
    v3c = REP / "uniss_m2_fluency_bayes_v3cfg"
    fin = {d: json.load(open(v3c / f"final_{d}.json")) for d, _ in DIRS}
    pair = {"zh2en": json.load(open(v3c / "pair_zh2en_lo.json")), "en2zh": json.load(open(v3c / "pair_en2zh_lo.json"))}
    items = [  # (direction, label, run, base, source of the paired test)
        ("en2zh", "\\qabc+\\flu{} vs.\\ \\qabc", "v3", "m2", "final"),
        ("zh2en", "\\qabc+\\flu{} vs.\\ \\qabc", "v3", "m2", "final"),
        ("en2zh", "\\qabc+\\flu{} vs.\\ LA2+\\flu", "v3", "la2v3w0.5", "pair"),
        ("zh2en", "\\qabc+\\flu{} ($b_0{=}{-}0.5$) vs.\\ LA2+\\flu", "v3bm0.5", "la2v3w0.4", "pair"),
        ("zh2en", "\\qabc+\\flu{} ($b_0{=}0$) vs.\\ LA2+\\flu", "v3b0", "la2v3w0.4", "pair"),
        ("en2zh", "\\qabc+\\flu{} vs.\\ \\qabcc+\\flu", "v3", "nosdr", "final"),
        ("zh2en", "\\qabc+\\flu{} vs.\\ \\qabcc+\\flu$^\\dagger$", "v3", "nosdr", "final"),
    ]
    tests = []
    for d, label, run, base, src in items:
        if src == "pair":
            t = pair[d][run]["vs_base_bleu"]
            diff, ci, p = t["diff"], t["ci95"], t["p_b_not_better"]
            la_a, la_b = pair[d][run]["laal_s"], pair[d][base]["laal_s"]
        else:   # final_*.json tests every run against v3 (= QABC+FR): flip the sign to read run - base
            t = fin[d][f"{base}_{d}"]["vs_base_bleu"]
            diff, ci, p = -t["diff"], [-t["ci95"][1], -t["ci95"][0]], 1 - t["p_b_not_better"]
            la_a, la_b = fin[d][f"{run}_{d}"]["laal_s"], fin[d][f"{base}_{d}"]["laal_s"]
        tests.append((d, label, la_a, la_b, diff, ci, p))
    adj = holm([t[6] for t in tests])
    rows = []
    for (d, label, la_a, la_b, diff, ci, p), ph in zip(tests, adj):
        out["fr"][f"{d}|{label}"] = {"laal": [la_a, la_b], "diff": diff, "ci95": ci, "p": p, "holm": ph}
        g = f"{diff:+.2f}"
        rows.append(f"{'En$\\rightarrow$Zh' if d == 'en2zh' else 'Zh$\\rightarrow$En'} & {label} & {la_a:.2f} / {la_b:.2f} & "
                    + (f"\\textbf{{{g}}}" if ph < 0.05 else g)
                    + f" {{\\scriptsize[{ci[0]:+.2f},{ci[1]:+.2f}]}} & {pfmt(p)} & {pfmt(ph)} \\\\")
    # QABC+FR against QABC's own curve (b0=1, three talker seeds) interpolated to the same LAAL
    pts = json.load(open(G / "results.json"))["realsi"]
    interp = []
    for d, nice in DIRS:
        curve = sorted((p["laal"], p["bleu"]) for p in pts[f"{d}|AmortRisk"])
        x = fin[d][f"v3_{d}"]["laal_s"]
        y = fin[d][f"v3_{d}"]["asr_bleu"]
        xs, ys = zip(*curve)
        inside = xs[0] <= x <= xs[-1]
        yi = float(np.interp(x, xs, ys))
        out["fr"][f"{d}|vs_curve"] = {"laal": x, "bleu_fr": y, "bleu_curve": yi, "inside": inside}
        interp.append(f"{nice}: {y:.2f} vs.\\ {yi:.2f} at {x:.2f}\\,s" + ("" if inside else " (extrapolated)"))
    (G / "tab_fr.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.2pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
 & Comparison (A vs.\ B) & LAAL A / B & $\Delta$ASR-BLEU [95\% CI] & $p$ & Holm \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Fluent realisation on RealSI (talker seed 1): paired bootstrap of A minus B, one-sided $p$ and Holm over the
seven comparisons (bold: Holm $<0.05$); A and B are at different latencies, given in s. Against \qabc's own curve
($b_0{=}1$, three talker seeds) interpolated to the same LAAL, \qabc+\flu{} scores """ + "; ".join(interp) + r""".
$^\dagger$Includes one sentence whose last block loops (730 words).}
\label{tab:fr}
\end{table}
"""))


def wordlaal(out):
    """Segment LAAL (block playback start, three talker seeds) against word-aligned LAAL (each word's own time, one
    talker seed; v2_extras.json) at the same operating point."""
    q = json.load(open(G / "v2_extras.json"))["quality"]
    pts = json.load(open(G / "results.json"))["realsi"]
    runs = [("LA2", "la2_m1", "la2_m1", "LA2", 1.0), ("Hold-$n$", "hold_m1", "hold_m1", "Hold", 1.0),
            ("\\ttb", "vr-t0.5_m1", "vr-t0.5-zh_m1", "Head", 1.0), ("\\qabcc", "op4b-b1_m1", "op4b-b1-zh_m1", "Amort", 1.0),
            ("\\qabc", "swb-q-b1_m1", "swb-q-b1-zh_m1", "AmortRisk", 1.0),
            ("\\qabc, $b_0{=}0$", "swb-q-b0_m0.5", "swb-q-b0-zh_m0.5", "AmortRisk-b0", 0.5)]
    rows = []
    for label, en, zh, fam, w in runs:
        cells = []
        for d, key in (("en2zh", en), ("zh2en", zh)):
            wl = q.get(f"{key}|{d}", {}).get("laal_s")
            sl = next((p["laal"] for p in pts[f"{d}|{fam}"] if abs(p["m"] - w) < 1e-9), None)
            out["wordlaal"][f"{d}|{label}"] = {"segment": sl, "word": wl}
            cells.append("-- & -- & --" if wl is None or sl is None else f"{sl:.2f} & {wl:.2f} & {wl - sl:+.2f}")
        rows.append(f"{label} ($\\Delta{{=}}{w:g}$) & " + " & ".join(cells) + r" \\")
    (G / "tab_wordlaal.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.6pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{En$\rightarrow$Zh} & \multicolumn{3}{c}{Zh$\rightarrow$En} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Policy & seg. & word & diff. & seg. & word & diff. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Segment LAAL (each unit at its block's playback start; three talker seeds) against word-aligned LAAL (each word
at its own time; one talker seed), in s, at the same operating points. Block-committing policies gain more from the
segment metric.}
\label{tab:wordlaal}
\end{table}
"""))


def baselines(out):
    """tab_v2_baselines (first written by v5_extras.py) again, with Holm over the six comparisons of QABC."""
    R = json.load(open(G / "results.json"))["tests"]
    src = {d: {ref: json.loads(open(G / "src" / f"p90_range_qabc_{ref}_{d}.jsonl").read().splitlines()[1])
               for ref in ("Hold", "Vote")} for d, _ in DIRS}
    la2 = {d: next(r for r in R[f"realsi_{d}"] if r["range_s"] == "2.0,3.0")["4b+scheme1(b1)-LA2"] for d, _ in DIRS}
    items = [("\\qabc{} vs.\\ LA2", lambda d: la2[d], True), ("\\qabc{} vs.\\ Hold-$n$", lambda d: src[d]["Hold"]["QABC-Hold"], True),
             ("\\qabc{} vs.\\ Vote", lambda d: src[d]["Vote"]["QABC-Vote"], True),
             ("LA2 vs.\\ Hold-$n$", lambda d: src[d]["Hold"]["LA2-Hold"], False), ("LA2 vs.\\ Vote", lambda d: src[d]["Vote"]["LA2-Vote"], False)]
    fam = [(name, d) for name, _, q in items if q for d, _ in DIRS]
    adj = dict(zip(fam, holm([get(d)["p"] for name, get, q in items if q for d, _ in DIRS])))
    rows = []
    for name, get, q in items:
        cells = []
        for d, _ in DIRS:
            v = get(d)
            h = adj.get((name, d))
            out["baselines"][f"{d}|{name}"] = {**v, "holm": h}
            g = f"{v['mean_diff']:+.2f}"
            sig = (h if h is not None else v["p"]) < 0.05
            cells.append((f"\\textbf{{{g}}}" if sig else g) + f" {{\\scriptsize[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]}} & "
                         + (pfmt(h) if h is not None else "--"))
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
Comparison & $\bar{\Delta}$BLEU [95\% CI] & Holm & $\bar{\Delta}$BLEU [95\% CI] & Holm \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{\qabc{} against every heuristic: mean ASR-BLEU difference across budgets of 2--3\,s with one setting per
policy (Table~\ref{tab:range}); paired bootstrap, one-sided, Holm over the six comparisons of \qabc{} (bold: Holm
$<0.05$). The LA2 rows are reference points.}
\label{tab:v2-baselines}
\end{table}
"""))


def controls(out):
    """The c1 controls (paper v4 realsi_text.json, copied to generated/realsi_text_c1.json): text-side E1/E2 on LA2's
    15 windows, each against frozen LA2 and QABC against each control on the same bootstrap draws."""
    f = G / "realsi_text_c1.json"
    if not f.exists():
        return
    t = json.load(open(f))
    need = ("A0", "LA2-adapted", "LA2-qgate", "A0-qbinary", "A0_vs_LA2-adapted", "A0_vs_LA2-qgate", "A0_vs_A0-qbinary")
    missing = [k for k in need if k not in t]
    if missing:
        raise SystemExit(f"realsi_text_c1.json lacks {missing}")
    rows = []
    labels = [("\\qabc{} vs.\\ LA2", "A0"), ("LA2 on adapted Thinker vs.\\ LA2", "LA2-adapted"),
              ("Queue-gated LA2 vs.\\ LA2", "LA2-qgate"), ("\\qabc, binary gate vs.\\ LA2", "A0-qbinary"),
              ("\\qabc{} vs.\\ LA2 on adapted Thinker", "A0_vs_LA2-adapted"), ("\\qabc{} vs.\\ queue-gated LA2", "A0_vs_LA2-qgate"),
              ("\\qabc{} vs.\\ binary gate", "A0_vs_A0-qbinary")]
    direct = [(key, d) for _, key in labels[4:] for d, _ in DIRS]   # the family: Holm over these six E1 tests
    adj = dict(zip(direct, holm([t[k][d]["E1_p"] for k, d in direct])))
    for i, (name, key) in enumerate(labels):
        cells = []
        for d, _ in DIRS:
            v = t[key][d]
            out["controls"][f"{d}|{key}"] = {k: v.get(k) for k in ("E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")}
            p = adj.get((key, d), v["E1_p"])
            if (key, d) in adj:
                out["controls"][f"{d}|{key}"]["E1_p_holm"] = p
            e1 = f"{v['E1']:+.2f}"
            cells.append((f"\\textbf{{{e1}}}" if p < 0.05 else e1) + f" & {pfmt(p)} & {v['E2']:+.2f}")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
        if i == 3:
            rows.append(r"\midrule")
    pts_all = json.load(open(G / "c1_points.json"))   # scripts/c1_points.py: text-side (LAAL, BLEU) per window
    for d, _ in DIRS:   # quoted in the Controls paragraph: LA2 below 0.5 s windows, QABC's lowest text point at b0=1
        out["controls"][f"{d}|LA2-low"] = pts_all["LA2-low"][d]
        qw, pt = min(pts_all["A0"][d].items(), key=lambda kv: kv[1][0])
        out["controls"][f"{d}|A0-lowest"] = {qw: pt}
    (G / "tab_controls.tex").write_text(minus(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{En$\rightarrow$Zh} & \multicolumn{3}{c}{Zh$\rightarrow$En} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Text side, LA2's windows & E1 & $p$ & E2 & E1 & $p$ & E2 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Controls on the committed text (RealSI, LA2's 15 windows): E1, BLEU gain at equal latency; E2, latency saved
(s); one-sided $p$, Holm-corrected over the six direct tests (bottom). The binary gate replaces \qabc's derived threshold.}
\label{tab:controls}
\end{table}
"""))


def main():
    out = {"crossing": {}, "queue": {}, "fr": {}, "wordlaal": {}, "baselines": {}, "controls": {}}
    crossing(out)
    queue(out)
    fr(out)
    wordlaal(out)
    baselines(out)
    controls(out)
    # labels only: the recalibration uses the amortized logit and seven read statistics (tab_refine caption)
    f = G / "tab_refine.tex"
    s = f.read_text()
    if "recalibrated on 8 read statistics" in s:
        f.write_text(s.replace("recalibrated on 8 read statistics", "recalibrated on logit + 7 read statistics"))
    (G / "v6_extras.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("v6 tables written")


if __name__ == "__main__":
    main()
