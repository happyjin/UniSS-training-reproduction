"""ICLR v3 tables and figures. Baseline = B (B_b: stock drafter, LA-2, no healing, source voice, default rate).
Reads data/v3/*.json (cluster-paired bootstraps from experiments/sst_hsmm_v1/v2_boot.py, copied by scripts/collect_v3.sh) and
the v2 data files (heldout.json, onpol.json, comet.json, ca_latency.json). Main text and the ladder use ONE item set: items
common to every system of Table 1 (externals included). Writes generated/*_v3.tex and figures/{teaser,rq3}_v3.pdf.
    <python with matplotlib> scripts/tables_v3.py      (run from the paper directory or anywhere)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = Path(__file__).resolve().parents[1]
G = D / "generated"; F = D / "figures"
J = lambda n: json.load(open(D / "data" / n))
DIRS = ("en2zh", "zh2en")
DN = {"en2zh": "\\enzh{}", "zh2en": "\\zhen{}"}
MAIN = J("v3/boot_main_v3.json")          # ref p3v2cf, all systems
LAD = {r: J(f"v3/ladder_ref_{r}.json") for r in ("B_b", "p3v2bla2", "p3v2la2", "p3v2una", "p3hk", "p3v2base")}
RQ3 = J("v3/boot_rq3.json")               # ref p3hk (logged-label ASC)
COMET = J("comet.json")
H = J("heldout.json"); ONP = J("onpol.json")
REF = MAIN["ref"]


def ab(s, d, m):
    if s == REF:
        return next(iter(MAIN["dirs"][d]["sys"].values()))[m]["ref"]
    x = MAIN["dirs"][d]["sys"].get(s)
    return None if x is None else x[m]["arm"]


def diff(boot, s, d, m):
    x = boot["dirs"][d]["sys"][s][m]
    return x["mean"], x["ci95"][0], x["ci95"][1]


def step(a, b, d, m):
    """b minus a on the common item set (bootstrap with ref a)"""
    return diff(LAD[a], b, d, m)


def f(v, nd=2):
    return "--" if v is None else f"{v:.{nd}f}"


def sgn(v, nd=2):
    t = f"{v:+.{nd}f}"
    if float(t) == 0:
        t = f"{0:.{nd}f}"
    return t.replace("-", "$-$")


def ci(v, lo, hi, nd=2, bold=True):
    m = sgn(v, nd)
    if bold and (lo > 0 or hi < 0):
        m = f"\\textbf{{{m}}}"
    return f"{m}\\,{{\\tiny[{sgn(lo, nd)}, {sgn(hi, nd)}]}}"


# ------------------------------------------------------------------ Table 1 (main)
EXT = [("SeamlessStreaming~\\citep{seamless2023}", "ext:ext/seam/run_{d}"),
       ("X-Translator~\\citep{zhao2026xtranslator}", "ext:ext/xt"),
       ("Hy-SimulMT, standard~\\citep{hysimulmt2026}", "ext:ext/hytts/hy-std-w4"),
       ("Hy-SimulMT, short chunk", "ext:ext/hytts/hy-sc-w4")]
OURS = [("\\ours{} (dev-selected $\\theta$)", REF), ("\\ours{}, $\\theta{=}0.85$", "p3v2cf85"), ("\\ours{}, $\\theta{=}0.95$", "p3v2cf95")]
OFF = [("Same drafter, full utterance", "p3v2off"), ("Qwen3-Omni native~\\citep{xu2025qwen3omni}", "ext:ext/omni/run_{d}")]


def row(lab, s, bold=False):
    v = []
    for d in DIRS:
        c = COMET.get(s, {}).get(d, {}).get("asr")
        v += [f(ab(s, d, "asr")), f(ab(s, d, "text")), "--" if c is None else f"{100 * c:.1f}", f(ab(s, d, "d2"))]
    if bold:
        v = [f"\\textbf{{{x}}}" for x in v]
    return lab + " & " + " & ".join(v) + " \\\\"


L = [row("B: stock drafter, LA-2 (no component of ours)", "B_b")]
L += [row(lab, s, bold=(s == REF)) for lab, s in OURS]
L += ["\\midrule", "\\multicolumn{9}{l}{\\textit{Published simultaneous S2ST systems (own speech generation)}} \\\\"]
L += [row(lab, s) for lab, s in EXT]
L += ["\\midrule", "\\multicolumn{9}{l}{\\textit{Offline references (speech starts after the source ends)}} \\\\"]
L += [row(lab, s) for lab, s in OFF]
(G / "tab_main_v3.tex").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------ Table 2 (ladder vs B)
STEPS = [("\\quad + boundary healing, talker rate, voice prompt", "B_b", "p3v2bla2", False),
         ("\\quad + noise-robust encoder adapter (\\cref{sec:enc})", "p3v2bla2", "p3v2la2", False),
         ("\\quad + survival commit module, replacing LA-2", "p3v2la2", REF, False),
         ("\\qquad certificates + latent-state model, max.\\ likelihood", "p3v2la2", "p3v2una", True),
         ("\\qquad + anchoring to survival (\\cref{sec:anchor})", "p3v2una", "p3hk", True),
         ("\\qquad + counterfactual labels", "p3hk", REF, True)]
L = []
v = []
for d in DIRS:
    v += [f(ab("B_b", d, "asr")), f(ab("B_b", d, "d2"))]          # same items as Table 1 (MAIN), avoids rounding drift
L.append("B (absolute) & " + " & ".join(v) + " \\\\")
L.append("\\midrule")
for lab, a, b, sub in STEPS:
    c = []
    for d in DIRS:
        c += [ci(*step(a, b, d, "asr")), ci(*step(a, b, d, "d2"))]
    L.append(lab + " & " + " & ".join(c) + " \\\\")
L.append("\\midrule")
c = []
for d in DIRS:
    c += [ci(*step("B_b", REF, d, "asr")), ci(*step("B_b", REF, d, "d2"))]
L.append("\\textbf{Full system minus B} & " + " & ".join(c) + " \\\\")
(G / "tab_ladder_v3.tex").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------ appendix: per condition, ASC minus B and ladder steps
CELLS = ("realsi/clean", "realsi/noisy", "obsi/clean", "obsi/id2", "obsi/ood1")
L = []
for lab, a, b in (("\\ours{} minus B", "B_b", REF), ("healing etc.", "B_b", "p3v2bla2"), ("encoder adapter", "p3v2bla2", "p3v2la2"),
                  ("commit module", "p3v2la2", REF)):
    for d in DIRS:
        c = []
        for cell in CELLS:
            xa = LAD[a]["dirs"][d]["sys"][b]["asr"]["cells"][cell]; xl = LAD[a]["dirs"][d]["sys"][b]["d2"]["cells"][cell]
            ta = sgn(xa["diff"]); tl = sgn(xl["diff"])
            ta = f"\\textbf{{{ta}}}" if xa["ci95"][0] > 0 or xa["ci95"][1] < 0 else ta
            tl = f"\\textbf{{{tl}}}" if xl["ci95"][0] > 0 or xl["ci95"][1] < 0 else tl
            c.append(f"{ta} / {tl}")
        L.append(f"{lab} & {DN[d]} & " + " & ".join(c) + " \\\\")
(G / "tab_cells_bb_v3.tex").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------ appendix: all systems minus B (same item set as Table 1)
RULES = [("LA-2 (all our other components)", "p3v2la2"), ("LA-3", "p3v2la3"), ("LA-2+CV", "p3v2lacv"),
         ("Hold-$k$, small / medium / large $k$", ("p3v2hk1", "p3v2hk2", "p3v2hk3")), ("Support gate", "p3v2gs"),
         ("Joint-confidence gate", "p3v2gj"), ("TAF, speech adaptation~\\citep{ouyang2025taf}", "p3v2taf"),
         ("Latent-state model, max.\\ likelihood", "p3v2una"), ("Logistic regression", "p3v2lr"), ("MLP", "p3v2mlp"),
         ("GRU", "p3v2gru"), ("Latent-state model, discriminative only", "p3v2disc"), ("\\ours{}, logged labels", "p3hk"),
         ("\\ours{}, logged labels, latency point", "p3hk2"), ("\\ours{}, logged labels, $\\theta{=}0.85$", "p3v2t85"),
         ("\\ours{} (main)", REF), ("\\ours{}, $\\theta{=}0.85$", "p3v2cf85"), ("\\ours{}, $\\theta{=}0.95$", "p3v2cf95"),
         ("Oracle commit layer", "p3v2orc")]
L = []
for lab, s in RULES:
    for k, ss in enumerate(s if isinstance(s, tuple) else (s,)):
        c = []
        for d in DIRS:
            if ss == REF:
                x = {m: next(iter(MAIN["dirs"][d]["sys"].values()))[m]["ref"] for m in ("asr", "text", "d2")}
            else:
                y = MAIN["dirs"][d]["sys"].get(ss)
                x = None if y is None else {m: y[m]["arm"] for m in ("asr", "text", "d2")}
            c += ["--"] * 3 if x is None else [f(x["asr"]), f(x["text"]), f(x["d2"])]
        name = lab if k == 0 else ""
        if isinstance(s, tuple):
            name = ("Hold-$k$, " + ("small", "medium", "large")[k] + " $k$~\\citep{arivazhagan2020retranslation}") if k == 0 else \
                   "Hold-$k$, " + ("small", "medium", "large")[k] + " $k$"
        L.append(name + " & " + " & ".join(c) + " \\\\")
(G / "tab_rules_v3.tex").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------ Figure 1 (teaser): quality-latency plane
INK, MUTED, GRID = "#1f1f1e", "#6b6b66", "#e4e4e0"
BLUE, ORANGE, GREY = "#2a78d6", "#c2571a", "#a3a39e"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.15))
for ax, d in zip(axs, DIRS):
    P = lambda s: (ab(s, d, "d2"), ab(s, d, "asr"))
    for s in ("p3v2la3", "p3v2lacv", "p3v2gs", "p3v2gj", "p3v2taf", "p3v2hk1", "p3v2hk2", "p3v2hk3"):
        x, y = P(s)
        if y is not None:
            ax.plot(x, y, marker="s", color=GREY, ms=3.5, ls="none", zorder=2)
    for _, s in EXT:
        x, y = P(s)
        ax.plot(x, y, marker="^", color=ORANGE, ms=6, ls="none", mec="white", mew=0.6, zorder=3)
    # ladder path B -> (1) -> (2) -> ASC
    path = [P(s) for s in ("B_b", "p3v2bla2", "p3v2la2", REF)]
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=3, shrinkB=4,
                                                            mutation_scale=7), zorder=4)
    for (x, y) in path[1:3]:
        ax.plot(x, y, marker="o", color=INK, ms=2.5, ls="none", zorder=5)
    x, y = P("B_b")
    ax.plot(x, y, marker="X", color=INK, ms=7, ls="none", mec="white", mew=0.6, zorder=5)
    ax.annotate("B", (x, y), textcoords="offset points", xytext=(5, -9), color=INK, fontsize=8, fontweight="bold")
    asc = sorted(P(s) for s in (REF, "p3v2cf85", "p3v2cf95"))
    ax.plot(*zip(*asc), color=BLUE, lw=1.6, zorder=4)
    ax.plot(*P(REF), marker="*", color=BLUE, ms=11, ls="none", mec="white", mew=0.6, zorder=6)
    ax.annotate("ASC", P(REF), textcoords="offset points", xytext=(-8, 6), color=BLUE, fontsize=8, fontweight="bold")
    off = ab("p3v2off", d, "asr")
    ax.axhline(off, color=MUTED, lw=0.8, ls="--", zorder=1)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, off + 0.09 * (off - lo)))          # head-room for the offline label
    ax.annotate("same drafter, offline", (0.01, off), xycoords=("axes fraction", "data"), textcoords="offset points",
                xytext=(0, 2), ha="left", fontsize=6.5, color=MUTED)
    ax.set_title("English$\\rightarrow$Chinese" if d == "en2zh" else "Chinese$\\rightarrow$English", fontsize=8.5)
    ax.set_xlabel("speech LAAL (s)")
    ax.set_ylabel("ASR-BLEU")
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
H_ = [Line2D([], [], marker="X", color=INK, ls="none", ms=6, label="B (stock drafter, LA-2)"),
      Line2D([], [], marker="*", color=BLUE, ls="-", ms=9, label="ASC (ours)"),
      Line2D([], [], marker="s", color=GREY, ls="none", ms=3.5, label="other commit rules (our pipeline)"),
      Line2D([], [], marker="^", color=ORANGE, ls="none", ms=6, label="published systems")]
fig.legend(handles=H_, loc="lower center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(F / "teaser_v3.pdf"); fig.savefig(F / "teaser_v3.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 2 (RQ3): forest plot vs logged-label ASC
ROWS = [("Certificates", None), ("$-$ support verifier", "p3v2nv"), ("$-$ cross-view agreement", "p3v2ncv"),
        ("$-$ temporal agreement", "p3v2nt"), ("$-$ drafter confidence", "p3v2nc"), ("$-$ reliability inputs", "p3v2nr"),
        ("Training target", None), ("$-$ anchoring (max. likelihood)", "p3v2una"), ("counterfactual labels", "p3v2cf"),
        ("Estimator (same target)", None), ("logistic regression", "p3v2lr"), ("MLP", "p3v2mlp"), ("GRU", "p3v2gru"),
        ("filter, discriminative only", "p3v2disc")]
fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.4), sharey=True)
ys = list(range(len(ROWS)))[::-1]
for j, (d, m) in enumerate([(d, m) for d in DIRS for m in ("asr", "d2")]):
    ax = axs[j]
    ax.axvline(0, color=MUTED, lw=0.7)
    for (lab, s), y in zip(ROWS, ys):
        if s is None:
            continue
        v, lo, hi = diff(RQ3, s, d, m)
        sig = lo > 0 or hi < 0
        good = (v > 0) if m == "asr" else (v < 0)
        col = (BLUE if good else ORANGE) if sig else MUTED
        ax.plot([lo, hi], [y, y], color=col, lw=1.2)
        ax.plot(v, y, marker="o", color=col, ms=3.5, mec="white", mew=0.4)
    ax.set_title(("En$\\rightarrow$Zh " if d == "en2zh" else "Zh$\\rightarrow$En ") +
                 ("$\\Delta$ASR-BLEU" if m == "asr" else "$\\Delta$LAAL (s)"), fontsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(ys)
axs[0].set_yticklabels([lab for lab, _ in ROWS], fontsize=7)
for t, (lab, s) in zip(axs[0].get_yticklabels(), ROWS):
    if s is None:
        t.set_fontweight("bold"); t.set_color(INK)
fig.tight_layout(w_pad=0.6)
fig.savefig(F / "rq3_forest_v3.pdf"); fig.savefig(F / "rq3_forest_v3.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ Figure 3: reliability (held-out, logged labels) + on-policy
fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.2))
ax = axs[0]
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=":")
for k, lab, col, mk in (("ml", "max. likelihood", ORANGE, "v"), ("h14r", "anchored (ASC)", BLUE, "o"), ("lr", "logistic regression", INK, "s")):
    pts = [(p, y) for _, p, y, n in H[k]["reliability"] if n and n >= 200]
    ax.plot(*zip(*pts), marker=mk, color=col, ms=3.2, lw=1.0, label=f"{lab}, ECE {H[k]['ece']:.2f}")
ax.set_xlabel("predicted survival"); ax.set_ylabel("observed survival")
ax.set_title("held-out, logging policy", fontsize=7.5)
ax.legend(fontsize=6.2, frameon=False, loc="lower right")
ax = axs[1]
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=":")
for d, col, mk in (("en2zh", BLUE, "o"), ("zh2en", INK, "s")):
    pts = [(p, y) for _, p, y, n in ONP[d]["reliability"] if n and n >= 200]
    ax.plot(*zip(*pts), marker=mk, color=col, ms=3.2, lw=1.0, label=("En$\\rightarrow$Zh" if d == "en2zh" else "Zh$\\rightarrow$En") +
            f", ECE {ONP[d]['ece']:.2f}")
ax.set_xlabel("predicted survival")
ax.set_title("on-policy (ASC's own runs)", fontsize=7.5)
ax.legend(fontsize=6.2, frameon=False, loc="lower right")
for ax in axs:
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout(w_pad=1.0)
fig.savefig(F / "reliability_v3.pdf"); fig.savefig(F / "reliability_v3.png", dpi=200)
plt.close(fig)
print("v3 tables + figures written")
