"""Numbers and tables new in v7, all from existing outputs (read-only):
  prereg      the registered primary test (docs/prereg_v4.zh-CN.md, section 2): E1/E2 of A0 against LA2 on RealSI speech
              (realsi_speech.py -> generated/realsi_speech.json) and on ACL60/60 text (StreamLAAL, resegmented
              segments from si_streamlaal --dump), Holm over the three test sets; with the text-side test beside it
  dirsel      the per-direction dev choice of posterior and prior bias (reports/uniss_si_v4/prereg_dirsel.zh-CN.md):
              dev scores (diag/d1_selection.json, d1b_selection.json), its single RealSI test (diag/d1_test.json),
              and A2 reported only (diag/p2_test.json)
  power       E1, its standard error (95% interval width / 3.92), the effect detectable with 80% power at one-sided
              alpha = 0.05 (2.49 SE), the power at the observed effect, and the sample factor needed
  diag        why Zh->En is weaker: dev AUC/NLL of the posterior (v3_extras.json), premature commitments of A0 against LA2
              on the adapted drafts at matched aggressiveness (diag/commit_errors.json), oracle headroom (v3_extras.json)
Writes generated/v7_extras.json and generated/tab_{prereg_all,dirsel,power}.tex.

    PYTHONPATH=. python paper/bayes_simul_s2st_v7/scripts/v7_extras.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, endpoints, make_run  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
GEN = PAPER / "generated"
DIAG = ROOT / "reports/uniss_si_v4/diag"
ACL = ROOT / "eval_outputs/uniss_qwen3_omni_v1/acl6060_dev_v1"
ACL_W15 = ROOT / "eval_outputs/uniss_qwen3_omni_v1/acl6060_dev_v1_w15"   # v8: the registered windows run on the new server
ACL_REFS = [json.loads(l)["ref"] for l in open(ROOT / "data/acl6060_dev_v1/refs.jsonl", encoding="utf-8")]
NICE = {"en2zh": "En$\\rightarrow$Zh", "zh2en": "Zh$\\rightarrow$En"}


def acl_run(seg_json):
    d = json.load(open(seg_json, encoding="utf-8"))
    assert len(d["hyps"]) == len(ACL_REFS), seg_json
    return make_run(list(range(len(ACL_REFS))), d["hyps"], ACL_REFS, d["laal_ms"], "cmn")


def acl_family(folder, pattern):
    rx = re.compile(pattern)
    pts = {}
    for f in sorted(Path(folder).glob("*.seg.json")):
        m = rx.fullmatch(f.name)
        if m:
            pts[float(m.group(1))] = [acl_run(f)]
    return dict(sorted(pts.items()))


REGISTERED = [0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]   # prereg_v4 section 3


def acl_family15(pattern):
    """The registered 15 windows: those run on the old server (ACL) plus the ones filled in for v8 (ACL_W15)."""
    old, new = acl_family(ACL / "seg", pattern), acl_family(ACL_W15 / "seg", pattern)
    assert not set(old) & set(new), sorted(set(old) & set(new))
    return dict(sorted({**old, **new}.items()))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def power_row(e1, ci):
    se = (ci[1] - ci[0]) / 3.92
    mde = 2.487 * se
    pw = 0.5 * (1 + math.erf((e1 / se - 1.645) / math.sqrt(2)))
    return {"E1": e1, "SE": se, "MDE80": mde, "power": pw, "n_factor": (mde / e1) ** 2 if e1 > 0 else None}


def interp(xs, ys, x):
    pts = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y0
    return None


def f2(x, sign=True):
    if x is None:
        return "--"
    s = f"{x:+.2f}" if sign else f"{x:.2f}"
    return s.replace("-", "$-$")


def fp(p):
    return "<.001" if p < 0.001 else f"{p:.3f}"


def main():
    out = {}
    # 1. the registered primary test: RealSI speech + ACL60/60 text, Holm over the three test sets
    sp = json.load(open(GEN / "realsi_speech.json"))
    la2 = acl_family15(r"blocks_en2zh_w([\d.]+)\.seg\.json")
    a0 = acl_family15(r"blocks_en2zh_w([\d.]+)_swop1b1q0\.191\.seg\.json")
    assert sorted(la2) == sorted(a0) == REGISTERED, (sorted(la2), sorted(a0))
    acl = endpoints({"LA2": list(la2.values()), "A0": list(a0.values())}, "A0", "LA2", B=1000)
    acl["windows"] = {"LA2": sorted(la2), "A0": sorted(a0)}
    pre = {"realsi_en2zh": sp["A0"]["en2zh"], "realsi_zh2en": sp["A0"]["zh2en"], "acl": acl}
    for e in ("E1", "E2"):
        for k, p in zip(pre, holm([pre[k][f"{e}_p"] for k in pre])):
            pre[k][f"{e}_p_holm"] = p
    out["prereg_speech"] = {k: {x: v[x] for x in v if x not in ("curves", "runs")} for k, v in pre.items()}
    txt = json.load(open(GEN / "realsi_text_c1.json"))
    rows = []
    for k, label in (("realsi_en2zh", "RealSI En$\\rightarrow$Zh, speech"), ("realsi_zh2en", "RealSI Zh$\\rightarrow$En, speech"),
                     ("acl", "ACL60/60 En$\\rightarrow$Zh, text")):
        r = pre[k]
        e1 = f"\\textbf{{{f2(r['E1'])}}}" if r["E1_p_holm"] < 0.05 else f2(r["E1"])
        e2 = f"\\textbf{{{f2(r['E2'])}}}" if r["E2_p_holm"] < 0.05 else f2(r["E2"])
        rows.append(f"{label} & {e1} {{\\scriptsize[{f2(r['E1_ci'][0])},{f2(r['E1_ci'][1])}]}} & {fp(r['E1_p_holm'])} & "
                    f"{e2} & {fp(r['E2_p_holm'])} \\\\")
    rows.append(r"\midrule")
    for d in ("en2zh", "zh2en"):
        r = txt["A0"][d]
        rows.append(f"RealSI {NICE[d]}, text & {f2(r['E1'])} {{\\scriptsize[{f2(r['E1_ci'][0])},{f2(r['E1_ci'][1])}]}} & "
                    f"{fp(r['E1_p'])}$^\\ast$ & {f2(r['E2'])} & {fp(r['E2_p'])}$^\\ast$ \\\\")
    (GEN / "tab_prereg_all.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
\qabc{} vs.\ LA2 & E1 [95\% CI] & $p_\mathrm{Holm}$ & E2 (s) & $p_\mathrm{Holm}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{The registered test: \qabc{} ($b_0{=}1$) against LocalAgreement on the same Thinker and Talker over LA2's grid
of read windows (RealSI: 15 windows, three talker seeds each; ACL60/60: the same 15, completed in v8, Table~\ref{tab:acl-sens}).
E1: mean BLEU gain at equal latency up to 3\,s; E2: mean latency saved at equal quality (s). Paired bootstrap over
sentences or reference segments (1{,}000 resamples), one-sided, Holm over the three test sets as registered; the
bracketed intervals are two-sided 95\% intervals of the same draws, so a one-sided $p<0.05$ can sit beside a bound that
rounds to $+0.00$ (Table~\ref{tab:protocol}).
$^\ast$Second registered test, committed text only, uncorrected $p$.}
\label{tab:prereg}
\end{table}
""")

    # 2. per-direction choice (D1), its RealSI test, A2 reported only
    d1 = json.load(open(DIAG / "d1b_selection.json"))
    t1 = json.load(open(DIAG / "d1_test.json"))
    p2 = json.load(open(DIAG / "p2_test.json"))
    out["dirsel"] = {"dev": d1, "test": t1, "a2": p2}
    nice_c = lambda c: {"s0": "single adapter", "bma3": "adapters averaged", "a2": "+ spontaneous audio (A2)"}[c.split("_")[0]] + \
        f", $b_0{{=}}{c.split('_b')[1]}$"
    rows = []
    for d in ("en2zh", "zh2en"):
        v = d1[d]
        best_a2 = max((k for k in v["candidates"] if k.startswith("a2") and v["candidates"][k]["score"] is not None),
                      key=lambda k: v["candidates"][k]["score"])
        t = t1[d]
        a2 = p2["A2"][d]
        rows.append(f"{NICE[d]} & {nice_c(v['chosen'])} & {v['candidates'][v['chosen']]['score']:.2f} & "
                    f"{v['default_score']:.2f} & {v['candidates'][best_a2]['score']:.2f} & "
                    f"{f2(t['E1'])} {{\\scriptsize[{f2(t['E1_ci'][0])},{f2(t['E1_ci'][1])}]}} & {fp(t['E1_p'])} & {fp(t['E1_p_holm'])} & "
                    f"{f2(a2['E1'])} & {fp(a2['E1_p'])} \\\\")
    (GEN / "tab_dirsel.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{3}{c}{Dev score (mean E1, two dev sets)} & \multicolumn{3}{c}{RealSI text, one test} & \multicolumn{2}{c}{A2, $b_0{=}1$ (reported only)} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}
 & Dev choice & choice & default & best A2 & E1 [95\% CI] & $p$ & Holm & E1 & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Per-direction choice of posterior and prior bias, registered before any new RealSI result and made on the two
dev sets only (UniST dev and a spontaneous dev; $b_0\in\{0,1,2,3\}$, all with the queue-aware threshold; the default
single adapter at $b_0{=}1$ is replaced only by a candidate at least 0.3 higher). The choice is then tested once on
RealSI text against LA2 (15 windows), Holm over the two directions. A2, an adapter trained with spontaneous audio added,
did not win on dev; its RealSI result is reported, not used.}
\label{tab:dirsel}
\end{table*}
""")

    # 3. power of the RealSI text test
    c1 = json.load(open(GEN / "realsi_text_c1.json"))
    pw = {"A0 vs LA2, En->Zh": power_row(c1["A0"]["en2zh"]["E1"], c1["A0"]["en2zh"]["E1_ci"]),
          "A0 vs LA2, Zh->En": power_row(c1["A0"]["zh2en"]["E1"], c1["A0"]["zh2en"]["E1_ci"]),
          "D1 choice vs LA2, Zh->En": power_row(t1["zh2en"]["E1"], t1["zh2en"]["E1_ci"]),
          "A0 vs LA2 same drafts, En->Zh": power_row(c1["A0_vs_LA2-adapted"]["en2zh"]["E1"], c1["A0_vs_LA2-adapted"]["en2zh"]["E1_ci"]),
          "A0 vs LA2 same drafts, Zh->En": power_row(c1["A0_vs_LA2-adapted"]["zh2en"]["E1"], c1["A0_vs_LA2-adapted"]["zh2en"]["E1_ci"])}
    out["power"] = pw
    lab = {"A0 vs LA2, En->Zh": "\\qabc{} vs.\\ LA2, En$\\rightarrow$Zh", "A0 vs LA2, Zh->En": "\\qabc{} vs.\\ LA2, Zh$\\rightarrow$En",
           "D1 choice vs LA2, Zh->En": "Dev choice vs.\\ LA2, Zh$\\rightarrow$En",
           "A0 vs LA2 same drafts, En->Zh": "Same drafts, En$\\rightarrow$Zh", "A0 vs LA2 same drafts, Zh->En": "Same drafts, Zh$\\rightarrow$En"}
    times = lambda n: "--" if n is None or n < 1 else "$\\times$%.1f" % n  # noqa: E731
    rows = [f"{lab[k]} & {f2(v['E1'])} & {v['SE']:.2f} & {v['MDE80']:.2f} & {v['power']:.2f} & {times(v['n_factor'])} \\\\"
            for k, v in pw.items()]
    (GEN / "tab_power.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
RealSI text, E1 & E1 & SE & MDE$_{80}$ & Power & Sentences \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Power of the RealSI text test (346/431 sentences). SE: 95\% bootstrap interval width / 3.92; MDE$_{80}$: the
gain detectable with 80\% power at one-sided $\alpha{=}0.05$ ($2.49\,$SE); power at the observed E1; sentences: the
factor by which the test set would have to grow for the observed E1 to reach 80\% power.}
\label{tab:power}
\end{table}
""")

    # 4. why Zh->En is weaker
    v3 = json.load(open(GEN / "v3_extras.json"))
    ce = json.load(open(DIAG / "commit_errors.json"))
    diag = {}
    for d in ("en2zh", "zh2en"):
        cal = v3["refine_dev"][d]["Amortized posterior (\\abc)"]
        rec = v3["refine_dev"][d]["$\\;$recalibrated on 8 read statistics"]
        la = ce[d]["LA2-adapted"]
        xs = [v["early_share"] for v in la.values()]
        ys = [v["premature"] for v in la.values()]
        gaps = []
        for w, v in ce[d]["A0"].items():
            base = interp(xs, ys, v["early_share"])
            if base is not None and float(w) <= 2.5:
                gaps.append(v["premature"] - base)
        orc = v3["oracle_dev"][f"oracle_{d}"]["delta_vs_v3fr"]
        best = max(v3["oracle_dev"][f"v2_best_{d}"]["delta_vs_v3fr"])
        diag[d] = {"auc": cal["auc"], "nll": cal["nll"], "nll_recal": rec["nll"], "premature_excess": [min(gaps), max(gaps)],
                   "oracle_headroom": orc, "best_learned": best, "captured": best / orc}
    out["diag"] = diag
    (GEN / "v7_extras.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("prereg_speech", "power", "diag")}, indent=1, default=float))


if __name__ == "__main__":
    main()
