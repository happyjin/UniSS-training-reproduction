"""The v2 experiments (docs/plan_v2.zh-CN.md) as numbers and LaTeX tables: text-side S2TT at matched text latency,
ablations (TTB evidence weight, ABC label source and training length, SDR rate), adapter-seed replicates (RealSI and
ACL60/60 range tests), computation-aware latency, and speech quality. Reads the experiment outputs and the scratchpad
logs; writes generated/v2_extras.json and generated/tab_v2_*.tex. Run after collect_results.py:

    python3 paper/bayes_simul_s2st_v2/scripts/v2_extras.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parents[1]
SCR = Path("/tmp/claude-0/-opt-dlami-nvme-jasonleeeli-projects-UniSS/88583ca0-585a-4fad-ada7-4b193b743b50/scratchpad")
O = REPO / "eval_outputs/uniss_qwen3_omni_v1"
E = O / "si_t1c_20261021T181440Z/full_iter0001500"
R1, R2 = (SCR / "p70_rids").read_text().split()
R = json.load(open(PAPER / "generated/results.json"))
BUDGETS = (1.5, 2.0, 2.5, 3.0)
DIRS = (("en2zh", "En$\\rightarrow$Zh"), ("zh2en", "Zh$\\rightarrow$En"))


def text_rows(name):
    """{direction: [(config, bleu, text_laal_s)]} from an si_text_eval table."""
    out, d = {}, None
    for line in open(SCR / "p70_text" / f"{name}.txt", encoding="utf-8"):
        line = line.strip()
        if line in ("en2zh", "zh2en"):
            d = line; out[d] = []
        m = re.match(r"\| (w[^ |]+) \| ([\d.]+) \| [\d.]+s \| ([\d.]+)s \|", line)
        if m and d:
            out[d].append((m.group(1), float(m.group(2)), float(m.group(3))))
    return out


def pick(rows, rx):
    return [(b, l) for c, b, l in rows if re.fullmatch(rx, c)]


def best_within(pts, x):
    ok = [b for b, l in pts if l <= x + 1e-9]
    return max(ok) if ok else None


TX = {k: text_rows(k) for k in ("realsi_thinker_stream_v1", "realsi_thinker_stream_la2dense_v1", "realsi_thinker_stream_virtual_v1",
                                "realsi_thinker_stream_v2abl", "realsi_thinker_stream_v2base",
                                "realsi_thinker_stream_full_thinker_op_v3_20261023T213631Z_iter200", "realsi_thinker_stream_swbayes_v1",
                                f"realsi_thinker_stream_{R1}", f"realsi_thinker_stream_{R2}", "realsi_thinker_stream_sd1",
                                "realsi_thinker_stream_sd2")}
TX |= {f"i{s}": text_rows(f"realsi_thinker_stream_thinker_op_v3_20261023T213631Z_i{s}") for s in (200, 400, 600, 800)}
RATE = {"en2zh": "0.191", "zh2en": "0.339"}


def text_families(d):
    q = RATE[d].replace(".", r"\.")
    v1, ab = TX["realsi_thinker_stream_v1"][d], TX["realsi_thinker_stream_v2abl"][d]
    return {
        "LA2": pick(v1, r"w[\d.]+") + pick(TX["realsi_thinker_stream_la2dense_v1"][d], r"w[\d.]+"),
        "Hold-$n$": pick(v1, r"w[\d.]+_hold") + pick(TX["realsi_thinker_stream_virtual_v1"][d], r"w[\d.]+_hold"),
        "Vote": pick(v1, r"w[\d.]+_vote8g0\.8") + pick(TX["realsi_thinker_stream_v2base"].get(d, []), r"w[\d.]+_vote8g0\.8"),
        "\\ttb{} ($\\beta{=}4$)": pick(TX["realsi_thinker_stream_virtual_v1"][d], r"w(0\.5|1|2)_headhead_cons_allt0\.5a4vr500_look3"),
        "\\ttb{} ($\\beta{=}0$, prior only)": pick(ab, r"w[\d.]+_headhead_cons_allt0\.5a0vr500_look3"),
        "\\ttb{} ($\\beta{=}2$)": pick(ab, r"w[\d.]+_headhead_cons_allt0\.5a2vr500_look3"),
        "\\ttb{} ($\\beta{=}8$)": pick(ab, r"w[\d.]+_headhead_cons_allt0\.5a8vr500_look3"),
        "\\abc{} (s0)": pick(TX["realsi_thinker_stream_full_thinker_op_v3_20261023T213631Z_iter200"][d], r"w(0\.5|1|2)_swop1b[01]"),
        "\\abc{} (s1)": pick(TX[f"realsi_thinker_stream_{R1}"][d], r"w[\d.]+_swop1b[01]"),
        "\\abc{} (s2)": pick(TX[f"realsi_thinker_stream_{R2}"][d], r"w[\d.]+_swop1b[01]"),
        "\\abc+\\sdr{} (s0)": pick(TX["realsi_thinker_stream_swbayes_v1"][d], rf"w(0\.5|1|2)_swop1b[01]q{q}"),
        "\\abc+\\sdr{} (s1)": pick(TX[f"realsi_thinker_stream_{R1}"][d], rf"w[\d.]+_swop1b[01]q{q}"),
        "\\abc+\\sdr{} (s2)": pick(TX[f"realsi_thinker_stream_{R2}"][d], rf"w[\d.]+_swop1b[01]q{q}"),
        "consensus labels (run 1)": pick(TX["realsi_thinker_stream_sd1"][d], r"w[\d.]+_sw[^ ]*"),
        "consensus labels (run 2)": pick(TX["realsi_thinker_stream_sd2"].get(d, []), r"w[\d.]+_sw[^ ]*"),
        **{f"\\abc{{}} step {s}": pick(TX[f"i{s}"][d], r"w[\d.]+_swop1b-?\d") for s in (200, 400, 600, 800)},
    }


def fmt(v, bold=False):
    if v is None:
        return "--"
    s = f"{v:.2f}"
    return f"\\textbf{{{s}}}" if bold else s


def text_table(names, label, caption):
    rows = []
    for d, nice in DIRS:
        fam = text_families(d)
        vals = {n: [best_within(fam[n], x) for x in BUDGETS] for n in names}
        tops = [max((v[i] for v in vals.values() if v[i] is not None), default=None) for i in range(len(BUDGETS))]
        for k, n in enumerate(names):
            rows.append(f"{nice if k == 0 else ''} & {n} & " + " & ".join(fmt(v, v is not None and v == tops[i]) for i, v in enumerate(vals[n])) + r" \\")
        rows.append(r"\midrule")
    body = "\n".join(rows[:-1])
    return rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{3pt}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
 & Policy & $\le$1.5\,s & $\le$2.0\,s & $\le$2.5\,s & $\le$3.0\,s \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\caption{{{caption}}}
\label{{{label}}}
\end{{table}}
"""


def range_rows(path, keys):
    out = {}
    for line in open(path):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if r.get("range_s") == "2.0,3.0":
            for k in keys:
                if k in r:
                    out[k] = (r[k]["mean_diff"], r[k]["ci95"], r[k]["p"])
    return out


def pfmt(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"


def main():
    res = {}
    # ---- text side and ablations
    main_names = ["LA2", "Hold-$n$", "Vote", "\\ttb{} ($\\beta{=}4$)", "\\abc{} (s0)", "\\abc+\\sdr{} (s0)"]
    (PAPER / "generated/tab_v2_text.tex").write_text(text_table(
        main_names, "tab:v2-text",
        "Text side (RealSI S2TT): best text BLEU among a policy's operating points whose text LAAL fits each budget, i.e.\\ "
        "commitment quality without the Talker and the speech recogniser. Bold: best per budget; ``--'': no point fits."))
    abl_names = ["\\ttb{} ($\\beta{=}0$, prior only)", "\\ttb{} ($\\beta{=}2$)", "\\ttb{} ($\\beta{=}4$)", "\\ttb{} ($\\beta{=}8$)",
                 "\\abc{} step 200", "\\abc{} step 400", "\\abc{} step 600", "\\abc{} step 800",
                 "consensus labels (run 1)", "consensus labels (run 2)"]
    (PAPER / "generated/tab_v2_ablation_text.tex").write_text(text_table(
        abl_names, "tab:v2-abl-text",
        "Ablations on the text side (RealSI S2TT, best text BLEU within each text-LAAL budget): the evidence weight $\\beta$ of "
        "\\ttb{} ($\\beta{=}0$ keeps only the prior), the training length of \\abc{} (oracle labels), and adapters trained with "
        "consensus labels from sampled outputs instead of oracle labels."))
    res["text"] = {d: {n: [best_within(text_families(d)[n], x) for x in BUDGETS] for n in main_names + abl_names} for d, _ in DIRS}

    # ---- SDR rate: speech, paired against plain ABC at the same window and bias
    rate, cur = {}, None
    for line in open(SCR / "p71_pair_rate.log"):
        if line.startswith("=="):
            cur = line.strip("= \n")
        elif line.startswith("{") and cur:
            rate[cur] = json.loads(line)
    lat = {}
    for d, _ in DIRS:
        for fam, tag in (("Amort-b0", "plain"), ("AmortRisk-b0-r0.75", "x0.75"), ("AmortRisk-b0", "x1"), ("AmortRisk-b0-r1.25", "x1.25")):
            pts = [p for p in R["realsi"].get(f"{d}|{fam}", []) if p["m"] == 0.5]
            lat[(d, tag)] = pts[0]["laal"] if pts else None
    rows = []
    for d, nice in DIRS:
        for k, tag in enumerate(("x0.75", "x1", "x1.25")):
            v = rate[f"{d} rate {tag}: plain vs SDR"]
            g = f"{v['diff']:+.2f}"
            g = f"\\textbf{{{g}}}" if v["p_b_not_better"] < 0.05 else g
            rows.append(f"{nice if k == 0 else ''} & $r\\times{tag[1:]}$ & {v['a_bleu']:.2f}\\,{{\\scriptsize({lat[(d, 'plain')]:.2f})}} & "
                        f"{v['b_bleu']:.2f}\\,{{\\scriptsize({lat[(d, tag)]:.2f})}} & {g} & {pfmt(v['p_b_not_better'])} \\\\")
        rows.append(r"\midrule")
    (PAPER / "generated/tab_v2_rate.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llcccc}
\toprule
 & Rate & \abc{} & \abc+\sdr & Gain & $p$ \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\caption{Sensitivity of \sdr{} to the speech rate $r$ of Eq.~\eqref{eq:queue} ($\Delta{=}0.5$\,s, $b_0{=}0$, one talker
seed): ASR-BLEU (segment LAAL, s) of plain \abc{} and \abc+\sdr, paired bootstrap, one-sided $p$. A larger $r$ predicts a
longer queue, so the policy waits more.}
\label{tab:v2-rate}
\end{table}
""")
    res["rate"] = {k: v for k, v in rate.items()}
    res["rate_latency"] = {f"{d}|{t}": v for (d, t), v in lat.items()}

    # ---- adapter seeds: RealSI (one talker seed, windows 0.5/1/2) and ACL60/60 range tests against LA2, 2-3 s
    keys = [f"{f}-s{s}-LA2" for f in ("ABC", "ABCSDR") for s in (0, 1, 2)]
    seeds = {d: range_rows(SCR / f"p71_range_seeds_{d}.jsonl", keys) for d, _ in DIRS}
    acl_path = SCR / "p73_acl_compare_seeds.jsonl"
    seeds["acl"] = range_rows(acl_path, keys) if acl_path.exists() else {}
    res["seeds"] = {d: {k: v for k, v in s.items()} for d, s in seeds.items()}
    rows = []
    for f, nice in (("ABC", "\\abc"), ("ABCSDR", "\\abc+\\sdr")):
        for s in (0, 1, 2):
            cells = []
            for d in ("en2zh", "zh2en", "acl"):
                v = seeds[d].get(f"{f}-s{s}-LA2")
                if v is None:
                    cells.append("-- & --")
                else:
                    g = f"{v[0]:+.2f}"
                    cells.append((f"\\textbf{{{g}}}" if v[2] < 0.05 else g) + f" & {pfmt(v[2])}")
            rows.append(f"{nice if s == 0 else ''} & s{s} & " + " & ".join(cells) + r" \\")
        means = []
        for d in ("en2zh", "zh2en", "acl"):
            vs = [seeds[d][f"{f}-s{s}-LA2"][0] for s in (0, 1, 2) if f"{f}-s{s}-LA2" in seeds[d]]
            means.append(f"{sum(vs) / len(vs):+.2f}" if len(vs) == 3 else "--")
        rows.append(" & mean & " + " & ".join(f"{m} & " for m in means) + r" \\")
        rows.append(r"\midrule")
    (PAPER / "generated/tab_v2_seeds.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{2}{c}{RealSI En$\rightarrow$Zh} & \multicolumn{2}{c}{RealSI Zh$\rightarrow$En} & \multicolumn{2}{c}{ACL60/60} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
 & Adapter & $\bar{\Delta}$ & $p$ & $\bar{\Delta}$ & $p$ & $\bar{\Delta}$ & $p$ \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\caption{Adapter-seed replicates: three \abc{} adapters trained with the same recipe and different seeds (data order and
LoRA initialisation; s0 is the adapter of the main results), $b_0{=}1$. Mean gain over LA2 across budgets of 2--3\,s
(RealSI: one talker seed and windows 0.5/1/2\,s for every adapter; ACL60/60: windows 0.5--6\,s), paired bootstrap,
one-sided $p$; ``mean'' averages the three adapters.}
\label{tab:v2-seeds}
\end{table}
""")

    # ---- computation-aware latency
    ca = {}
    for f in sorted((O / "v2_ca_latency").glob("*.score.json")):
        ca[f.name.replace(".score.json", "")] = json.loads(f.read_text())
    res["ca"] = ca
    names = (("la2", "LA2", "1"), ("vote8g0.8", "Vote", "0.5"), ("vr-t0.5", "\\ttb", "1"), ("op4b-b1", "\\abc", "1"), ("swb-q-b1", "\\abc+\\sdr", "1"))
    rows = []
    for key, nice, w in names:
        cells = []
        for d, _ in DIRS:
            v = ca.get(f"{key}_{d}_w{w}")
            cells.append("-- & -- & --" if v is None else
                         f"{v['read_ms_mean']:.0f} & {v['speech_laal_s']:.2f} & +{v['speech_ca_laal_s'] - v['speech_laal_s']:.2f}")
        rows.append(f"{nice} ($\\Delta{{=}}{w}$) & " + " & ".join(cells) + r" \\")
    (PAPER / "generated/tab_v2_cost.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{En$\rightarrow$Zh} & \multicolumn{3}{c}{Zh$\rightarrow$En} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Policy & ms/read & LAAL & +CA & ms/read & LAAL & +CA \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Computation-aware latency: one stream at a time on one H200, 100 RealSI sentences. ms/read: Thinker time per
read (\ttb{} includes its virtual draft); LAAL: word-aligned speech LAAL (s) without computation; +CA: its increase when
each read's computation is added on the source clock.}
\label{tab:v2-cost}
\end{table}
""")

    # ---- speech quality on key runs
    q = {}
    runs = (("la2_m1", "la2_m1", "LA2", "1"), ("hold_m1", "hold_m1", "Hold-$n$", "1"), ("vote8g0.8_m0.5", "vote8g0.8_m0.5", "Vote", "0.5"),
            ("vr-t0.5_m1", "vr-t0.5-zh_m1", "\\ttb", "1"), ("op4b-b1_m1", "op4b-b1-zh_m1", "\\abc", "1"),
            ("swb-q-b1_m1", "swb-q-b1-zh_m1", "\\abc+\\sdr", "1"), ("op4b-b0_m0.5", "op4b-b0-zh_m0.5", "\\abc, $b_0{=}0$", "0.5"),
            ("swb-q-b0_m0.5", "swb-q-b0-zh_m0.5", "\\abc+\\sdr, $b_0{=}0$", "0.5"))
    rows = []
    for en, zh, nice, w in runs:
        cells = []
        for d, run in (("en2zh", en), ("zh2en", zh)):
            f = E / f"system_{run}" / f"realsi_{d}" / "metrics_extra.json"
            v = json.loads(f.read_text()) if f.exists() else None
            q[f"{run}|{d}"] = v
            cells.append("-- & -- & --" if v is None else f"{v['apcp']:.2f} & {v['sim_src']:.3f} & {v['laal_s']:.2f}")
        rows.append(f"{nice} ($\\Delta{{=}}{w}$) & " + " & ".join(cells) + r" \\")
    res["quality"] = q
    (PAPER / "generated/tab_v2_quality.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{En$\rightarrow$Zh} & \multicolumn{3}{c}{Zh$\rightarrow$En} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Policy & A.PCP & SIM & LAAL$_w$ & A.PCP & SIM & LAAL$_w$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Speech quality (one talker seed): prosody similarity to the source (AutoPCP, 1--4), speaker similarity to the
source speaker (WavLM-SV cosine), and word-aligned speech LAAL (s), a stricter latency than segment LAAL.}
\label{tab:v2-quality}
\end{table}
""")
    # ---- stronger baselines: range tests against each baseline (2-3 s, same fixed families as the primary test)
    base = {}
    for d, _ in DIRS:
        for ref in ("LA2", "Hold", "Vote"):
            for k, v in range_rows(SCR / f"p71_range_base_{ref}_{d}.jsonl",
                                   [f"{x}-{ref}" for x in ("LA2", "Hold", "Vote", "Full")]).items():
                base[f"{d}|{k}"] = v
    res["baselines"] = base
    rows = []
    for name, key in (("Full system vs.\\ LA2", "Full-LA2"), ("Full system vs.\\ Hold-$n$", "Full-Hold"),
                      ("Full system vs.\\ Vote", "Full-Vote"), ("Hold-$n$ vs.\\ LA2", "Hold-LA2"), ("Vote vs.\\ LA2", "Vote-LA2")):
        cells = []
        for d, _ in DIRS:
            v = base.get(f"{d}|{key}")
            g = f"{v[0]:+.2f}"
            cells.append((f"\\textbf{{{g}}}" if v[2] < 0.05 else g) + f" {{\\scriptsize[{v[1][0]:+.2f},{v[1][1]:+.2f}]}} & {pfmt(v[2])}")
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    (PAPER / "generated/tab_v2_baselines.tex").write_text(r"""\begin{table}[t]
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
\caption{Stronger baselines: mean ASR-BLEU difference across budgets of 2--3\,s, the protocol of Table~\ref{tab:range}
(paired bootstrap, one-sided $p$). Full system: \ttb{} $\cup$ \abc+\sdr.}
\label{tab:v2-baselines}
\end{table}
""")
    (PAPER / "generated/v2_extras.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print("v2 tables written")


if __name__ == "__main__":
    main()
