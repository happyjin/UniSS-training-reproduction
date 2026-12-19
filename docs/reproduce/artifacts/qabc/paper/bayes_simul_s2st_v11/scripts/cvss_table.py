"""Table 1 of v7: offline S2ST on CVSS-T test (4,897 utterances a direction), in the layout of SimulS2ST-Omni's Table 1.
Rows other than ours are copied from that table (He et al. 2026, Table 1), keeping its marks: dagger = scores they quote
from Cheng et al. (2025b), double dagger = re-evaluated under their unified protocol. Our rows: the Thinker (frozen, and
with the QABC adapter s0 at b0 = 0, whole utterances, greedy) and the Talker T1c speaking its text in the source voice.
  Text-BLEU / ASR-BLEU  evaluation.text_metrics.corpus_bleu (punctuation removed, OpenCC simplified Chinese, sacreBLEU zh
                        / 13a); ASR is Paraformer-zh / Whisper-large-v3 on the speech alone (evaluation.asr_transcribe)
  A.PCP                 AutoPCP multilingual v2 (wav2vec2-XLSR layer 9, symmetrised), source vs. output speech
  SIM-O                 not computed: WavLM-Large is not available here (a wavlm-base-plus-sv run was stopped, see
                        logs/si_v4/cvss_table1.log)
Inputs: si_v4/cvss_off_{base,s0}, si_v4/speech/cvss_{base,s0}, si_v4/cvss_table1/{base,s0}_{dir} (run_cvss_table1*.sh).
Writes generated/cvss_table.json and generated/tab_cvss.tex.

    PYTHONPATH=. python paper/bayes_simul_s2st_v7/scripts/cvss_table.py
"""
from __future__ import annotations

import glob
import json
import statistics as st
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.text_metrics import corpus_bleu  # noqa: E402

V4 = ROOT / "eval_outputs/uniss_qwen3_omni_v1/si_v4"
TEXT = {"base": V4 / "cvss_off_base/blocks_{d}_w60.jsonl", "s0": V4 / "cvss_off_s0/blocks_{d}_w60_sws0b0.jsonl"}
# He et al. (2026), Table 1: (category, model, size, ASR-BLEU en2zh, zh2en, Text-BLEU en2zh, zh2en, A.PCP en2zh, zh2en,
# SIM-O en2zh, zh2en); None = undisclosed
QUOTED = [
    ("MLLM", "GPT-4o$^\\dagger$", "--", 25.42, 31.64, None, None, 2.66, 2.58, None, None),
    ("MLLM", "Qwen-Omni2.5$^\\dagger$", "7B", 8.04, 22.66, 34.85, 24.39, 1.90, 1.92, None, None),
    ("MLLM", "Step-Audio 2 mini", "7B", 32.81, 25.35, None, None, None, None, None, None),
    ("S2ST", "Seamless-m4t-v2-large$^\\ddagger$", "2.3B", 20.86, 22.25, 20.75, 22.60, 2.43, 2.67, 0.26, 0.11),
    ("S2ST", "Seamless-expressive$^\\ddagger$", "1.7B", 23.70, 15.89, 25.45, 16.67, 2.73, 2.76, 0.42, 0.34),
    ("S2ST", "UniSS (P)$^\\ddagger$", "1.5B", 30.09, 23.77, 30.77, 24.63, 2.73, 2.75, 0.40, 0.43),
    ("S2ST", "UniSS (Q)$^\\ddagger$", "1.5B", 32.04, 24.72, 32.95, 25.51, 2.71, 2.75, 0.40, 0.42),
    ("SimulS2ST-Omni", "Dec-only", "3B", 27.12, 23.41, 31.59, 24.90, 2.96, 2.75, 0.45, 0.59),
    ("SimulS2ST-Omni", "Thinker--Talker", "3B", 31.12, 25.18, 33.73, 26.41, 2.70, 2.64, 0.35, 0.45),
]
DIRS = ("en2zh", "zh2en")


def refs(d):
    return {r["id"]: r["translation"] for r in map(json.loads, open(ROOT / f"data/cvss_t/si_items_v1/items_{d}.jsonl", encoding="utf-8"))}


def lang(d):
    return "cmn" if d == "en2zh" else "eng"


def ours(m):
    out = {}
    for d in DIRS:
        R = refs(d)
        recs = [json.loads(l) for l in open(str(TEXT[m]).format(d=d), encoding="utf-8")]
        recs = [r for r in recs if r["id"] in R]
        text = corpus_bleu([r["translation"] for r in recs], [R[r["id"]] for r in recs], language=lang(d))["score"]
        run = V4 / f"speech/cvss_{m}/cvss_{d}"
        asr = None
        if (run / "asr_speech.jsonl").exists():
            res = [json.loads(l) for l in open(run / "results.jsonl", encoding="utf-8")]
            heard = {x["id"]: x.get("asr_text", "") for x in map(json.loads, open(run / "asr_speech.jsonl", encoding="utf-8"))}
            asr = corpus_bleu([heard.get(x["id"], "") for x in res], [x["translation_ref"] for x in res], language=lang(d))["score"]
        mdir = V4 / f"cvss_table1/{m}_{d}"
        ap = [json.loads(l)["autopcp_score"] for f in glob.glob(str(mdir / "apcp/*.jsonl")) for l in open(f)
              if "autopcp_score" in json.loads(l)]
        sim = None
        if (mdir / "sim_o_baseplus.json").exists():
            sim = float(next(iter(json.load(open(mdir / "sim_o_baseplus.json"))["groups"].values()))["mean"])
        out[d] = {"n_text": len(recs), "text_bleu": text, "asr_bleu": asr, "apcp": st.mean(ap) if ap else None,
                  "n_apcp": len(ap), "sim_baseplus": sim}
    return out


def fmt(x, nd=2, bold=False):
    if x is None:
        return "--"
    s = f"{x:.{nd}f}"
    return f"\\textbf{{{s}}}" if bold else s


def main():
    res = {"base": ours("base"), "s0": ours("s0")}
    (PAPER / "generated/cvss_table.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    rows = list(QUOTED)
    for m, name in (("base", "Qwen3-Omni Thinker + UniSS Talker"), ("s0", "\\quad + \\qabc{} adapter")):
        r = res[m]
        rows.append(("Ours", name, "30B-A3B + 1.5B", r["en2zh"]["asr_bleu"], r["zh2en"]["asr_bleu"], r["en2zh"]["text_bleu"],
                     r["zh2en"]["text_bleu"], r["en2zh"]["apcp"], r["zh2en"]["apcp"], None, None))
    # bold: best among the S2ST baselines, SimulS2ST-Omni and ours (the convention of the source table)
    elig = [r for r in rows if r[0] != "MLLM"]
    best = [max((r[i] for r in elig if r[i] is not None), default=None) for i in range(3, 11)]
    lines, prev = [], None
    for r in rows:
        if prev is not None and r[0] != prev:
            lines.append(r"\midrule")
        cat = r[0] if r[0] != prev else ""
        prev = r[0]
        cells = [fmt(v, 2, r[0] != "MLLM" and v is not None and v == best[i]) for i, v in enumerate(r[3:11])]
        if r[0] == "Ours":   # v8: SIM-O on wavlm-base-plus-sv, another scale; shown in brackets, never bold
            sims = res[{"Qwen3-Omni Thinker + UniSS Talker": "base"}.get(r[1], "s0")]
            cells[6:8] = [f"({sims[d]['sim_baseplus']:.2f})$^\\S$" if sims[d]["sim_baseplus"] is not None else "--"
                          for d in ("en2zh", "zh2en")]
        lines.append(" & ".join([cat, r[1], r[2]] + cells) + r" \\")
    (PAPER / "generated/tab_cvss.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllcccccccc}
\toprule
 & & & \multicolumn{2}{c}{ASR-BLEU$\uparrow$} & \multicolumn{2}{c}{Text-BLEU$\uparrow$} & \multicolumn{2}{c}{A.PCP$\uparrow$} & \multicolumn{2}{c}{SIM-O$\uparrow$} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Category & Model & \# & En$\rightarrow$Zh & Zh$\rightarrow$En & En$\rightarrow$Zh & Zh$\rightarrow$En & En$\rightarrow$Zh & Zh$\rightarrow$En & En$\rightarrow$Zh & Zh$\rightarrow$En \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\caption{Offline S2ST on CVSS-T test (4{,}897 utterances a direction), the anchor for the simultaneous results. All rows
but ours are copied from Table~1 of \citet{he2026simuls2st}: $^\dagger$quoted there from \citet{uniss2025},
$^\ddagger$re-evaluated under their unified protocol; ``--'': undisclosed. Ours: the Thinker translates each whole
utterance (greedy), frozen or with the \qabc{} adapter, and our Talker (a streaming UniSS, 1.5B, not Qwen3-Omni's own
Talker) speaks it in the source voice; scored with our
protocol (punctuation removed, simplified Chinese, sacreBLEU; Paraformer/Whisper-large-v3; AutoPCP as in the source),
so differences of a few tenths are within protocol variation. Our Thinker (30B-A3B) is far larger than the other S2ST
models. $^\S$SIM-O on wavlm-base-plus-sv, not the source's
verification-tuned WavLM-Large: another scale, not comparable. Bold: best among S2ST systems, SimulS2ST-Omni and ours.}
\label{tab:cvss}
\end{table*}
""")


if __name__ == "__main__":
    main()
