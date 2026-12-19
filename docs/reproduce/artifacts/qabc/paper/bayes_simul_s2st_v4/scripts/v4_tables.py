"""v4 tables from generated/*.json (no number typed by hand except the published offline results marked with a dagger):
  tab_offline.tex   whole-sentence S2ST and S2TT of the same Thinker and Talker the simultaneous systems use, on CVSS-T
                    and RealSI, and the ABC adapter's whole-sentence translation (it must not change what is said)
  macros_v4.tex     \\vnum{key} for numbers quoted in the prose

    python paper/bayes_simul_s2st_v4/scripts/v4_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

P = Path(__file__).resolve().parents[1]
G = P / "generated"
# SimulS2ST-Omni, Table 1 (CVSS-T, offline, greedy): text BLEU and ASR-BLEU, En->Zh / Zh->En
PUBLISHED = [("UniSS (Q), 1.5B, re-scored", (32.95, 25.51), (32.04, 24.72)),
             ("SimulS2ST-Omni, Thinker--Talker, 3B", (33.73, 26.41), (31.12, 25.18))]


def f(x):
    return "--" if x is None else f"{x:.2f}"


def main() -> None:
    off = json.loads((G / "offline.json").read_text())
    g = lambda b, d, k, m="bleu": off.get(f"{b}:{d}", {}).get(k, {}).get(m)  # noqa: E731
    rows = []
    for name, t, s in PUBLISHED:
        rows.append(rf"{name}$^\dagger$ & {t[0]:.2f} & {t[1]:.2f} & {s[0]:.2f} & {s[1]:.2f} & -- & -- & -- & -- \\")
    rows.append(r"\midrule")
    rows.append("Our Thinker + Talker (frozen Thinker) & "
                + " & ".join(f(g("cvss", d, "text:base")) for d in ("en2zh", "zh2en")) + " & "
                + " & ".join(f(g("cvss", d, "speech:base", "asr_bleu")) for d in ("en2zh", "zh2en")) + " & "
                + " & ".join(f(g("realsi", d, "text:base")) for d in ("en2zh", "zh2en")) + " & "
                + " & ".join(f(g("realsi", d, "speech:base", "asr_bleu")) for d in ("en2zh", "zh2en")) + r" \\")
    for m, label in (("s0", r"\quad with the \abc{} adapter"), ("bma3", r"\quad with the three adapters averaged")):
        rows.append(f"{label} & " + " & ".join(f(g("cvss", d, f"text:{m}")) for d in ("en2zh", "zh2en"))
                    + " & -- & -- & " + " & ".join(f(g("realsi", d, f"text:{m}")) for d in ("en2zh", "zh2en")) + r" & -- & -- \\")
    (G / "tab_offline.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{4}{c}{CVSS-T test (4,897 a direction)} & \multicolumn{4}{c}{RealSI, whole sentences} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
 & \multicolumn{2}{c}{Text BLEU} & \multicolumn{2}{c}{ASR-BLEU} & \multicolumn{2}{c}{Text BLEU} & \multicolumn{2}{c}{ASR-BLEU} \\
System & En$\rightarrow$Zh & Zh$\rightarrow$En & En$\rightarrow$Zh & Zh$\rightarrow$En & En$\rightarrow$Zh & Zh$\rightarrow$En & En$\rightarrow$Zh & Zh$\rightarrow$En \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Offline (whole-sentence) translation by the Thinker and Talker that every simultaneous policy shares: the
quality every policy is bounded by. RealSI speech: mean of three talker seeds. The \abc{} adapter leaves the whole-sentence
translation unchanged or slightly better. $^\dagger$Reported by \citet{he2026simuls2st} (Table~1, greedy decoding, their
ASR and normalisation); other models, shown for context only.}
\label{tab:offline}
\end{table*}
""")
    mac = [r"\providecommand{\vnum}[1]{\csname v@#1\endcsname}"]
    for k, v in off.items():
        for m, x in v.items():
            val = x.get("bleu", x.get("asr_bleu"))
            mac.append(rf"\expandafter\def\csname v@off:{k}:{m}\endcsname{{{val:.2f}}}")
    (G / "macros_v4.tex").write_text("\n".join(mac) + "\n")
    print("wrote tab_offline.tex, macros_v4.tex")


if __name__ == "__main__":
    main()
