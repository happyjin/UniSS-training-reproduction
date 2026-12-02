"""ICLR v2 tables / figure from data/*.json (copied by scripts/collect_v2.sh). Writes generated/*.tex and figures/frontier.pdf.
Main reference = ASC (counterfactual labels, p3v2cf). All numbers are five-condition means; CIs are cluster-paired bootstrap
95% intervals (experiments/sst_hsmm_v1/v2_boot.py)."""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1]
G = D / "generated"; G.mkdir(exist_ok=True)
J = lambda n: json.load(open(D / "data" / n))
DIRS = ("en2zh", "zh2en")
DN = {"en2zh": "\\enzh{}", "zh2en": "\\zhen{}"}
M = J("boot_main.json")                                   # ref p3v2cf
REF = M["ref"]


def S(s, d):
    return M["dirs"][d]["sys"].get(s)


def ab(s, d, m):
    """absolute 5-cell value of system s (ref included)"""
    if s == REF:
        x = next(iter(M["dirs"][d]["sys"].values()))
        return x[m]["ref"]
    x = S(s, d)
    return None if x is None else x[m]["arm"]


def f(v, nd=2):
    return "--" if v is None else f"{v:.{nd}f}"


def sg(v, nd=2):
    return "--" if v is None else f"{v:+.{nd}f}"


EXT = [("SeamlessStreaming~\\citep{seamless2023}", "ext:ext/seam/run_{d}"),
       ("X-Translator~\\citep{zhao2026xtranslator}", "ext:ext/xt"),
       ("Hy-SimulMT, standard~\\citep{hysimulmt2026}", "ext:ext/hytts/hy-std-w4"),
       ("Hy-SimulMT, short chunk", "ext:ext/hytts/hy-sc-w4")]
POL_ALL = [("Hold-$k$, small $k$", "p3v2hk1"), ("Hold-$k$, medium $k$", "p3v2hk2"), ("Support gate", "p3v2gs"), ("Joint-confidence gate", "p3v2gj")]
POL = [("LA-2~\\citep{liu2020low,polak2022cuni}", "p3v2la2"), ("LA-3", "p3v2la3"),
       ("Hold-$k$, large $k$~\\citep{arivazhagan2020retranslation}", "p3v2hk3"),
       ("LA-2+CV", "p3v2lacv"),
       ("TAF, speech adaptation~\\citep{ouyang2025taf}", "p3v2taf"), ("Latent-state model, max.\\ likelihood", "p3v2una")]
EST = [("Logistic regression", "p3v2lr"), ("Latent-state model, discriminative only", "p3v2disc"),
       ("\\ours{}, logged labels", "p3hk")]
EST_ALL = [("MLP", "p3v2mlp"), ("GRU", "p3v2gru"), ("\\ours{}, logged labels, $\\theta{=}0.85$", "p3v2t85")]
MAIN = [("\\ours{} (counterfactual labels, dev-selected $\\theta$)", REF), ("\\ours{}, $\\theta{=}0.85$", "p3v2cf85"), ("\\ours{}, $\\theta{=}0.95$", "p3v2cf95")]
OFF = [("Same drafter, full utterance", "p3v2off"), ("Qwen3-Omni native~\\citep{xu2025qwen3omni}", "ext:ext/omni/run_{d}")]


def block(title, rows, out, bold=False):
    out.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
    for lab, s in rows:
        vals = []
        for d in DIRS:
            vals += [f(ab(s, d, "asr")), f(ab(s, d, "text")), f(ab(s, d, "d2"))]
        if bold:
            vals = [f"\\textbf{{{v}}}" for v in vals]
        out.append(lab + " & " + " & ".join(vals) + " \\\\")


L = []
block("External simultaneous S2ST systems (own speech generation)", EXT, L)
L.append("\\midrule")
block("Commit rules on the same drafter and pipeline", POL, L)
L.append("\\midrule")
block("Survival estimators on the same certificates and labels", EST, L)
L.append("\\midrule")
block("Ours", MAIN, L, bold=True)
L.append("\\midrule")
block("Offline references (speech starts after the source ends)", OFF, L)
(G / "tab_main.tex").write_text("\n".join(L) + "\n")

# deltas vs ASC with CIs
DEL = [("LA-2", "p3v2la2"), ("LA-2+CV", "p3v2lacv"), ("TAF", "p3v2taf"), ("Max.-likelihood latent state", "p3v2una"),
       ("Logistic regression", "p3v2lr"), ("Discriminative latent state", "p3v2disc"), ("\\ours{}, logged labels", "p3hk"),
       ("Same drafter, offline", "p3v2off")]
L = []
for lab, s in DEL:
    c = []
    for d in DIRS:
        x = S(s, d)
        if x is None:
            c += ["--", "--"]; continue
        for m, nd in (("asr", 2), ("d2", 2)):
            v, lo, hi = -x[m]["mean"], -x[m]["ci95"][1], -x[m]["ci95"][0]      # ASC minus system
            t = f"{v:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"
            c.append(f"\\textbf{{{t}}}" if lo > 0 or hi < 0 else t)
    L.append(lab + " & " + " & ".join(c) + " \\\\")
(G / "tab_delta.tex").write_text("\n".join(L) + "\n")

# per-condition: ASC minus LA-2+CV and minus LA-2
CELLS = ("realsi/clean", "realsi/noisy", "obsi/clean", "obsi/id2", "obsi/ood1")
L = []
for lab, s in (("vs.\\ LA-2+CV", "p3v2lacv"), ("vs.\\ LA-2", "p3v2la2")):
    for d in DIRS:
        x = S(s, d)
        if x is None:
            continue
        c = []
        for cell in CELLS:
            a, l_ = x["asr"]["cells"][cell], x["d2"]["cells"][cell]
            va, la, ha = -a["diff"], -a["ci95"][1], -a["ci95"][0]
            vl, ll, hl = -l_["diff"], -l_["ci95"][1], -l_["ci95"][0]
            ta = f"{va:+.2f}"; tl = f"{vl:+.2f}"
            ta = f"\\textbf{{{ta}}}" if la > 0 or ha < 0 else ta
            tl = f"\\textbf{{{tl}}}" if ll > 0 or hl < 0 else tl
            c.append(f"{ta} / {tl}")
        L.append(f"{lab} & {DN[d]} & " + " & ".join(c) + " \\\\")
(G / "tab_cells.tex").write_text("\n".join(L) + "\n")

# full appendix table (all systems, more metrics)
COMET = J("comet.json") if (D / "data" / "comet.json").exists() else {}
L = []
for title, rows in (("External", EXT), ("Commit rules", POL + POL_ALL), ("Estimators", EST + EST_ALL), ("Ours", MAIN), ("Offline", OFF),
                    ("System reference", [("B (stock drafter, LA-2, source voice, default rate)", "B_b")])):
    for d in DIRS:
        L.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{title}, {DN[d]}}}}} \\\\")
        for lab, s in rows:
            L.append(lab + " & " + " & ".join(f(ab(s, d, m), nd) for m, nd in (("asr", 2), ("text", 2), ("d2", 2), ("EndOffset", 2), ("NP_in", 2), ("PT_in", 2))) + " & " +
                     f(COMET.get(s, {}).get(d, {}).get("asr"), 3) + " \\\\")
(G / "tab_full.tex").write_text("\n".join(L) + "\n")

# calibration (held-out)
H = J("heldout.json")
CAL = [("Max.\\ likelihood", "ml"), ("Anchored (\\ours{}, logged labels)", "h14r"), ("Discriminative only", "disc"),
       ("Logistic regression", "lr"), ("MLP", "mlp"), ("GRU", "gru")]
L = []
for lab, k in CAL:
    h = H[k]
    L.append(lab + " & " + " & ".join(f"{h[m]:.3f}" for m in ("ece", "nll", "brier", "auc")) +
             f" & [{h['ci95']['ece'][0]:.3f}, {h['ci95']['ece'][1]:.3f}] \\\\")
(G / "tab_calib.tex").write_text("\n".join(L) + "\n")

# ablations: held-out AUC / ECE + test deltas vs logged-label ASC
A = J("boot_abl.json")
ABL = [("$-$ support verifier", "nv", "p3v2nv"), ("$-$ cross-view agreement", "ncv", "p3v2ncv"), ("$-$ temporal agreement", "nt", "p3v2nt"),
       ("$-$ drafter confidence", "nc", "p3v2nc"), ("$-$ reliability inputs", "nr", "p3v2nr")]
L = ["\\ours{}, logged labels & " + f"{H['h14r']['auc']:.3f} & {H['h14r']['ece']:.3f} & 0 & 0 & 0 & 0 \\\\"]
for lab, k, s in ABL:
    c = [f"{H[k]['auc']:.3f}", f"{H[k]['ece']:.3f}"]
    for d in DIRS:
        x = A["dirs"][d]["sys"].get(s)
        c += ["--", "--"] if x is None else [sg(x["asr"]["mean"]), sg(x["d2"]["mean"])]
    L.append(lab + " & " + " & ".join(c) + " \\\\")
(G / "tab_abl.tex").write_text("\n".join(L) + "\n")

# compute
C = J("ca_latency.json")
L = []
for d in DIRS:
    for lab, k in (("LA-2", "la2"), ("LA-2+CV", "la2cv"), ("\\ours{}", "asc")):
        x = C[f"{k}/{d}"]
        L.append(f"{DN[d]} & {lab} & {x['read_ms_p50']:.0f} / {x['read_ms_p95']:.0f} & {x['gen_ms_mean']:.0f} & "
                 f"{x['dfn_ms_mean']:.0f} & {x['hsmm_ms_mean']:.1f} & {x['rtf_thinker']:.2f} & {x['sim']['D2']:.2f} & {x['ca_thinker']['D2']:.2f} & {x['ca_full']['D2']:.2f} \\\\")
(G / "tab_compute.tex").write_text("\n".join(L) + "\n")

# frontier figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(10, 3.15))
grey, blue, orange, green = "#8a8a8a", "#1f5fa8", "#c2571a", "#2e7d32"
for ax, d in zip(axs, DIRS):
    def pt(s, **kw):
        a, l_ = ab(s, d, "asr"), ab(s, d, "d2")
        if a is not None:
            ax.plot(l_, a, linestyle="none", **kw)
        return l_, a
    for s in ("p3v2la2", "p3v2la3", "p3v2lacv", "p3v2gs", "p3v2gj", "p3v2taf", "p3v2una"):
        pt(s, marker="s", color=grey, ms=5)
    hk = [pt(s, marker="v", color=grey, ms=5) for s in ("p3v2hk1", "p3v2hk2", "p3v2hk3")]
    hk = [p for p in hk if p[1] is not None]
    if hk:
        ax.plot(*zip(*sorted(hk)), color=grey, lw=0.8, ls=":")
    for s in ("p3v2lr", "p3v2mlp", "p3v2gru", "p3v2disc"):
        pt(s, marker="D", color=green, ms=4)
    lg = [p for p in (pt(s, marker="o", color=blue, ms=4, mfc="none") for s in (["p3hk2"] if d == "en2zh" else []) + ["p3hk", "p3v2t85"]) if p[1] is not None]
    if lg:
        ax.plot(*zip(*sorted(lg)), color=blue, lw=0.7, ls=":")
    asc = [p for p in (pt(s, marker="o", color=blue, ms=5) for s in (REF, "p3v2cf85", "p3v2cf95")) if p[1] is not None]
    if asc:
        ax.plot(*zip(*sorted(asc)), color=blue, lw=1.2)
    pt(REF, marker="*", color=blue, ms=12)
    pt("p3v2la3", marker="s", color=grey, ms=5)
    for s in [e[1] for e in EXT]:
        pt(s, marker="^", color=orange, ms=6)
    for s in ("p3v2off",):
        a = ab(s, d, "asr")
        if a is not None:
            ax.axhline(a, color=grey, lw=0.8, ls="--")
    ax.set_title("En→Zh" if d == "en2zh" else "Zh→En", fontsize=10)
    ax.set_xlabel("speech LAAL (s)"); ax.set_ylabel("ASR-BLEU")
    ax.grid(alpha=0.25)
from matplotlib.lines import Line2D
H_ = [Line2D([], [], marker="s", color=grey, ls="none", label="commit rules (same pipeline)"),
      Line2D([], [], marker="v", color=grey, ls=":", label="hold-$k$"),
      Line2D([], [], marker="D", color=green, ls="none", ms=4, label="other survival estimators"),
      Line2D([], [], marker="o", color=blue, mfc="none", ls=":", ms=4, label="ASC, logged labels"),
      Line2D([], [], marker="o", color=blue, ls="-", label="ASC, counterfactual labels"),
      Line2D([], [], marker="*", color=blue, ls="none", ms=10, label="ASC (main)"),
      Line2D([], [], marker="^", color=orange, ls="none", label="external systems"),
      Line2D([], [], color=grey, ls="--", label="same drafter, offline")]
fig.legend(handles=H_, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.1, 1, 1))
(D / "figures").mkdir(exist_ok=True)
fig.savefig(D / "figures" / "frontier_v2.pdf"); fig.savefig(D / "figures" / "frontier_v2.png", dpi=200)
print("tables + figure written")
