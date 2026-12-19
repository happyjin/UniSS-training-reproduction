"""Latency-tier table (v7), in the style of SimulS2ST-Omni's Table 3: for each tier m1-m6 (the budgets of SimulS2ST-Omni's
reported points), each policy's best operating point whose latency fits the budget, with and without QABC on the same
Thinker and Talker.
  RealSI (sentence level, speech): ASR-BLEU, text BLEU of the committed text, segment LAAL; talker seed 0 (the default) for
         every policy. Policies: LA2 (15 windows of the registered grid + 0.2-0.4 s), Hold-n, Vote, QABC (adapter seed
         chosen on dev, generated/seed_selection.json; b0 in {-1, 0, 1, 2} with the queue-aware threshold).
  ACL60/60-dev (long form, text): BLEU and StreamLAAL after resegmentation (si_streamlaal --dump).
Per tier, QABC minus LA2 and QABC minus the best non-Bayesian baseline of that tier, paired bootstrap over sentences or
reference segments (1,000 resamples, the same draw for every run), one-sided p, Holm over the six tiers of a test set.
The points compared are each policy's best within the budget on the full test set, chosen the same way for every policy.
Writes generated/tiers.json and generated/tab_tiers.tex.

    PYTHONPATH=. python paper/bayes_simul_s2st_v7/scripts/tiers.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, _score, make_run, speech_run  # noqa: E402
from v7_extras import ACL, ACL_W15, acl_run, fp, holm  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
GEN = PAPER / "generated"
O = ROOT / "eval_outputs/uniss_qwen3_omni_v1"
ROOTS = [O / "si_t1c_20261021T181440Z/full_iter0001500", O / "si_v4/speech"]
RX = re.compile(r"system_(.+?)(?:-seed(\d+)r?\d*|-r\d*)?_m([\d.]+)$")
BUDGET = {"en2zh": [1.18, 1.98, 2.46, 2.98, 3.48, 4.04], "zh2en": [1.18, 1.92, 2.40, 2.98, 3.62, 4.24],
          "acl": [1.30, 1.90, 2.48, 2.89, 3.40, 3.88]}
# SimulS2ST-Omni (He et al. 2026): RealSI sentence-level ASR-BLEU (Table 3 for m2-m6, curve for m1), ACL60/60 beam-4 BLEU
OMNI = {"en2zh": [19.80, 24.21, 25.01, 25.54, 25.92, 26.32], "zh2en": [14.89, 19.55, 21.07, 22.47, 22.94, 23.47]}
OMNI_DOC = {"en2zh": [None, 26.58, 28.42, 29.69, 30.04, 29.73], "zh2en": [None, 22.40, 22.62, 24.37, 26.53, 25.60]}
LIVEINTERPRET = {"en2zh": (29.09, 29.33), "zh2en": (22.19, 26.80)}   # sentence, document level
QABC_NAMES = {"s0": ["swb-q-bm1", "swb-q-b0", "swb-q-b1", "swb-q-b2"],
              "s1": ["v2s1-q-b1", "v7s1-q-bm1", "v7s1-q-b0", "v7s1-q-b1", "v7s1-q-b2"], "s2": ["v2s2-q-b1"]}
TALKER_SEEDS = {0}   # one talker seed (the default) for every policy; three-seed means are in the appendix tables
BASE = {"LA2": ["la2", "la2low"], "Hold": ["hold", "v2hold"], "Vote": ["vote8g0.8", "v2vote"]}


def complete(run: Path) -> bool:
    if not (run / "asr_speech.jsonl").exists() or not (run / "results.jsonl").exists():
        return False
    n = sum(1 for _ in open(run / "results.jsonl", encoding="utf-8"))
    return sum(1 for _ in open(run / "asr_speech.jsonl", encoding="utf-8")) >= 0.99 * n


def text_of(run: Path):
    recs = [json.loads(l) for l in open(run / "results.jsonl", encoding="utf-8")]
    lang = recs[0]["tgt_lang"]
    return make_run([r["id"] for r in recs], [r.get("translated_text") or "" for r in recs], [r["translation_ref"] for r in recs],
                    [float("nan")] * len(recs), lang)


def realsi_family(names, d):
    names = set(names) | {n + "-zh" for n in names}
    best = {}
    for root in ROOTS:
        for p in sorted(root.glob("system_*")):
            m = RX.match(p.name)
            if not m or m.group(1) not in names:
                continue
            key = (m.group(1).removesuffix("-zh"), float(m.group(3)), int(m.group(2) or 0))
            if key[2] not in TALKER_SEEDS:
                continue
            for run in (p / f"realsi_{d}", p / f"_{d}" / f"realsi_{d}"):
                if complete(run):
                    t = (run / "asr_speech.jsonl").stat().st_mtime
                    if key not in best or t > best[key][0]:
                        best[key] = (t, run)
    pts = {}
    for (n, w, s), (_, run) in sorted(best.items()):
        pts.setdefault((n, w), []).append({"speech": speech_run(run), "text": text_of(run), "dir": str(run.relative_to(O))})
    return [{"name": n, "window": w, "runs": v} for (n, w), v in pts.items()]


def acl_family(folders_patterns):
    out = []
    for folder, pat in folders_patterns:
        rx = re.compile(pat)
        for f in sorted(Path(folder).glob("*.seg.json")):
            m = rx.fullmatch(f.name)
            if m:
                r = acl_run(f)
                out.append({"name": f.name.removesuffix(".seg.json"), "window": float(m.group(1)),
                            "runs": [{"speech": r, "text": r, "dir": str(f.relative_to(O))}]})
    return out


def score(pt, sel=None):
    """(LAAL, ASR-BLEU, text BLEU) of a point: means over its talker seeds; sel: bootstrap draw of sentence ids."""
    lat, b, t = [], [], []
    for r in pt["runs"]:
        idx = np.arange(len(r["speech"]["ids"])) if sel is None else sel[id(r["speech"])]
        s = _score(r["speech"], idx)
        lat.append(s[1]); b.append(s[0])
        tidx = np.arange(len(r["text"]["ids"])) if sel is None else sel[id(r["text"])]
        t.append(_score(r["text"], tidx)[0])
    return float(np.mean(lat)), float(np.mean(b)), float(np.mean(t))


def best_within(pts, budget):
    ok = [(score(p), p) for p in pts]
    ok = [(s, p) for s, p in ok if s[0] <= budget + 1e-9]
    return max(ok, key=lambda x: x[0][1]) if ok else (None, None)


def boot(a, b, B=1000, seed=20261030):
    """One-sided paired bootstrap of ASR-BLEU(a) - ASR-BLEU(b) over the sentences both cover."""
    runs = [r for p in (a, b) for r in p["runs"]]
    ids = sorted(set.intersection(*[set(r["speech"]["ids"]) for r in runs]))
    where = {}
    for r in runs:
        for k in ("speech", "text"):
            pos = {x: i for i, x in enumerate(r[k]["ids"])}
            where[id(r[k])] = np.array([pos[x] for x in ids])
    rng = np.random.default_rng(seed)
    full = {k: v for k, v in where.items()}
    d0 = score(a, full)[1] - score(b, full)[1]
    ds = []
    for _ in range(B):
        s = rng.integers(0, len(ids), len(ids))
        sel = {k: v[s] for k, v in where.items()}
        ds.append(score(a, sel)[1] - score(b, sel)[1])
    ds = np.array(ds)
    return {"diff": d0, "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], "p": float((ds <= 0).mean())}


def main():
    seed = json.load(open(GEN / "seed_selection.json"))["chosen"]
    res = {"seed": seed}
    sets = {}
    for d in ("en2zh", "zh2en"):
        fams = {k: realsi_family(v, d) for k, v in BASE.items()}
        fams["QABC"] = realsi_family(QABC_NAMES[seed], d)
        sets[d] = fams
    qpat = r"blocks_en2zh_w([\d.]+)_swop1b-?\dq0\.191\.seg\.json"
    acl_q = {"s0": ACL / "seg", "s1": O / "acl6060_dev_v2_thinker_op_v3s1_20261025T143042Z/seg",
             "s2": O / "acl6060_dev_v2_thinker_op_v3s2_20261025T143042Z/seg"}
    sets["acl"] = {"LA2": acl_family([(ACL / "seg", r"blocks_en2zh_w([\d.]+)\.seg\.json"),
                                      (O / "acl6060_dev_v1_la2low/seg", r"blocks_en2zh_w([\d.]+)\.seg\.json"),
                                      (ACL_W15 / "seg", r"blocks_en2zh_w([\d.]+)\.seg\.json")]),   # v8: registered windows filled in
                   "QABC": acl_family([(acl_q[seed], qpat)])}
    for key, fams in sets.items():
        rows = []
        for k, budget in enumerate(BUDGET[key]):
            row = {"tier": f"m{k + 1}", "budget": budget}
            for name, pts in fams.items():
                s, p = best_within(pts, budget)
                row[name] = None if s is None else {"laal": s[0], "asr_bleu": s[1], "text_bleu": s[2], "point": p["name"] if "name" in p else None,
                                                    "window": p["window"], "_p": p}
            q = row.get("QABC")
            bases = [n for n in fams if n != "QABC" and row.get(n)]
            if q and row.get("LA2"):
                row["vs_LA2"] = boot(q["_p"], row["LA2"]["_p"])
            if q and bases:
                bb = max(bases, key=lambda n: row[n]["asr_bleu"])
                row["best_base"] = bb
                row["vs_best"] = boot(q["_p"], row[bb]["_p"])
            rows.append(row)
        for t in ("vs_LA2", "vs_best"):
            idx = [i for i, r in enumerate(rows) if t in r]
            for i, p in zip(idx, holm([rows[i][t]["p"] for i in idx])):
                rows[i][t]["p_holm"] = p
        res[key] = [{k: ({kk: vv for kk, vv in v.items() if kk != "_p"} if isinstance(v, dict) else v) for k, v in r.items()}
                    for r in rows]
        print(key, json.dumps(res[key], indent=None, default=float)[:3000], flush=True)
    (GEN / "tiers.json").write_text(json.dumps(res, indent=1, default=float))
    write_table(res)
    write_main_table(res)


def cell(c, bold=False, text=True):
    if not c:
        return "--"
    v = f"{c['asr_bleu']:.2f}"
    v = f"\\textbf{{{v}}}" if bold else v
    return v + (f"/{c['text_bleu']:.1f}" if text else "") + f"\\,{{\\scriptsize({c['laal']:.2f})}}"


def write_table(res):
    lines = []
    for key, nice in (("en2zh", "RealSI En$\\rightarrow$Zh"), ("zh2en", "RealSI Zh$\\rightarrow$En"), ("acl", "ACL60/60 En$\\rightarrow$Zh")):
        if key not in res:
            continue
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{nice}}}}} \\\\")
        for k, r in enumerate(res[key]):
            omni = OMNI[key][k] if key in OMNI else None
            cells = [r.get(n) for n in ("LA2", "Hold", "Vote", "QABC")]
            top = max([c["asr_bleu"] for c in cells if c] or [0])
            txt = key != "acl"
            row = [r["tier"], f"{r['budget']:.2f}", f"{omni:.2f}" if omni else ("--" if key != "acl" else OMNI_ACL[k])]
            row += [cell(c, c is not None and c["asr_bleu"] == top, txt) if key != "acl" or n in ("LA2", "QABC") else "n/a"
                    for c, n in zip(cells, ("LA2", "Hold", "Vote", "QABC"))]
            v = r.get("vs_LA2")
            row.append("--" if not v else f"{v['diff']:+.2f} ({fp(v['p_holm'])})".replace("-", "$-$"))
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\midrule")
    body = "\n".join(lines[:-1])
    (GEN / "tab_tiers.tex").write_text(r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
Tier & Budget (s) & SimulS2ST-Omni$^\dagger$ & LA2 & Hold-$n$ & Vote & \qabc & $\Delta_\mathrm{LA2}$ ($p_\mathrm{Holm}$) \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\caption{Supplementary, not registered. Latency tiers m1--m6 (SimulS2ST-Omni's operating points). Each cell is a policy's best operating point within
the budget: RealSI ASR-BLEU/text BLEU (segment LAAL, s), default talker seed; ACL60/60 text BLEU (StreamLAAL, s).
All policies share the Thinker (Qwen3-Omni) and the Talker; supplementary, not registered: \qabc{} uses the adapter
seed chosen on dev (""" + res["seed"] + r""") after the registered results of s0 were known.
$\Delta_\mathrm{LA2}$: \qabc{} minus LA2 in ASR-BLEU (ACL: BLEU), paired bootstrap, one-sided, Holm over the six tiers.
$^\dagger$Reported by \citet{he2026simuls2st} for another model (RealSI: sentence level, Table~3 and Fig.~3; ACL60/60:
beam 4, Fig.~5); LiveInterpret~2.0 reports """ + f"{LIVEINTERPRET['en2zh'][0]:.2f}/{LIVEINTERPRET['zh2en'][0]:.2f}" + r""" sentence-level
ASR-BLEU (En$\rightarrow$Zh/Zh$\rightarrow$En) at one undisclosed latency.}
\label{tab:tiers}
\end{table*}
""")


OMNI_ACL = ["40.80", "51.51", "51.94", "53.24", "53.09", "51.29"]


def write_main_table(res):
    """Single-column version for the main text: SimulS2ST-Omni, LA2, QABC and the paired difference."""
    lines = []
    for key, nice in (("en2zh", "RealSI En$\\rightarrow$Zh (ASR-BLEU)"), ("zh2en", "RealSI Zh$\\rightarrow$En (ASR-BLEU)"),
                      ("acl", "ACL60/60 En$\\rightarrow$Zh (BLEU)")):
        if key not in res:
            continue
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{nice}}}}} \\\\")
        for k, r in enumerate(res[key]):
            omni = f"{OMNI[key][k]:.2f}" if key in OMNI else OMNI_ACL[k]
            la, q, v = r.get("LA2"), r.get("QABC"), r.get("vs_LA2")
            top = max([c["asr_bleu"] for c in (la, q) if c] or [0])
            d = "--" if not v else (f"\\textbf{{{v['diff']:+.2f}}}" if v["p_holm"] < 0.05 else f"{v['diff']:+.2f}") + \
                f" ({fp(v['p_holm'])})"
            lines.append(" & ".join([f"{r['tier']} ({r['budget']:.2f})", omni, cell(la, la is not None and la["asr_bleu"] == top, False),
                                     cell(q, q is not None and q["asr_bleu"] == top, False), d if not v else d.replace("-", "$-$")]) + r" \\")
        lines.append(r"\midrule")
    (GEN / "tab_tiers_main.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.5pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Tier (budget, s) & Omni$^\dagger$ & LA2 & \qabc & $\Delta$ ($p_\mathrm{Holm}$) \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}}
\caption{Supplementary, not registered. Latency tiers m1--m6 of SimulS2ST-Omni: each policy's best point within the budget (LAAL, s, in parentheses),
same Thinker and Talker, talker seed 0. \qabc{} uses the adapter seed chosen on dev
(s1) after the registered s0 results were known. $\Delta$: \qabc{} minus LA2, paired
bootstrap, one-sided, Holm over six tiers. $^\dagger$Reported by \citet{he2026simuls2st} for another model. Text BLEU,
Hold-$n$ and Vote in Table~\ref{tab:tiers}.}
\label{tab:tiers-main}
\end{table}
""")

if __name__ == "__main__":
    main()
