"""v10 tables (no number typed by hand), from the generated/v10_*.json of the v10 scripts; a table whose source is not
there yet is skipped. Also generated/v10_extras.json with every number quoted in the text.

  tab_v10_seeds.tex    C1: QABC vs LA2 for adapter seeds s0-s4 (per-seed E1, seed mean with the seed x sentence interval
                       and Holm p, worst seed, talk-cluster p) on the three registered test sets and the committed text
  tab_v10_gate.tex     C2: the derived threshold vs the binary queue gate on the same posterior
  tab_v10_robust.tex   the registered s0 endpoints by sentence and by talk, leave-one-talk-out range, grid sensitivity
  tab_v10_decomp.tex   speech gain = committed content at its delivered latency + realisation; the commit-time endpoint
  tab_v10_delay.tex    the queue's modelled delay against playback: D and the within-block D(u)
  tab_v10_talk.tex     RealSI on one clock per talk
  tab_v10_rules.tex    the decision rules on dev (gate) and, for those that pass, on the test sets
  tab_v10_calib.tex    the posterior on the policy's own reads: calibration, pi, realised loss of each rule

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_tables.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

G = Path(__file__).resolve().parents[1] / "generated"
NICE = {"en2zh": "En$\\rightarrow$Zh", "zh2en": "Zh$\\rightarrow$En"}
TESTS = [("realsi_speech_en2zh", "RealSI En$\\rightarrow$Zh, speech"), ("realsi_speech_zh2en", "RealSI Zh$\\rightarrow$En, speech"),
         ("acl", "ACL60/60 En$\\rightarrow$Zh, text"), ("realsi_text_en2zh", "RealSI En$\\rightarrow$Zh, text$^\\ast$"),
         ("realsi_text_zh2en", "RealSI Zh$\\rightarrow$En, text$^\\ast$")]
EXTRAS = {}


def load(name):
    p = G / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def fw(x):
    """the worst seed: three decimals when it would otherwise print as +0.00 (v11, review minor comment)"""
    if x is not None and abs(x) < 0.005:
        return re.sub(r"^-", "$-$", f"{x:+.3f}")
    return f2(x)


def f2(x, bold=False):
    if x is None:
        return "--"
    s = re.sub(r"^-", "$-$", f"{x:+.2f}")
    return f"\\textbf{{{s}}}" if bold else s


def fp(p):
    return "--" if p is None else "${<}.001$" if p < 0.001 else f"{p:.3f}"


def ci(c):
    return "" if not c else f" {{\\scriptsize[{f2(c[0])},{f2(c[1])}]}}"


def table(name, cols, head, rows, caption, label, wide=False):
    env = "table*" if wide else "table"
    (G / name).write_text(f"""\\begin{{{env}}}[t]
\\centering
\\small
\\setlength{{\\tabcolsep}}{{2.6pt}}
\\resizebox{{{'\\textwidth' if wide else '\\columnwidth'}}}{{!}}{{%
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


def seeds():
    d = load("v10_seeds")
    if d is None:
        return
    rows = []
    for key, lab in TESTS:
        if key not in d["C1"]:
            continue
        v = d["C1"][key]
        s, t = v["sentence"], v["talk"]
        per = [s["per_seed"].get(k, {}).get("E1") for k in ("s0", "s1", "s2", "s3", "s4")]
        sig = (s.get("E1_mean_p_holm") if "text" not in key else s["E1_mean_p"]) is not None and \
            (s.get("E1_mean_p_holm") if "text" not in key else s["E1_mean_p"]) < 0.05
        rows.append(" & ".join([lab] + [f2(x) for x in per] + [
            f2(s["E1_mean"], sig) + ci(s["E1_mean_ci"]),
            fp(s.get("E1_mean_p_holm")) if "text" not in key else fp(s["E1_mean_p"]) + "$^\\ast$",
            f2(s["E1_worst"]), fp(t["E1_mean_p"]), f2(s["E2_mean"]),
            fp(s.get("E2_mean_p_holm")) if "text" not in key else fp(s["E2_mean_p"]) + "$^\\ast$"]) + r" \\")
        if key == "realsi_speech_zh2en":
            rows.append(r"\midrule")
        EXTRAS[f"C1_{key}"] = {k: s[k] for k in s if k not in ("per_seed", "base_curve")} | {
            "per_seed": {k: x["E1"] for k, x in s["per_seed"].items()}, "talk_p": t["E1_mean_p"], "missing": v["missing"]}
    rows = [r.replace(r"\midrule \\", r"\midrule") for r in rows]
    table("tab_v10_seeds.tex", "lccccccccccc",
          r"\qabc{} vs.\ LA2 & s0 & s1 & s2 & s3 & s4 & Mean E1 [95\% CI] & $p_\mathrm{Holm}$ & Worst & $p_\mathrm{talk}$ & E2 & $p_\mathrm{Holm}$",
          rows, r"""Adapter training randomness (prereg.~v5, C1): \qabc{} ($b_0{=}1$) against LocalAgreement over LA2's 15 read windows
for five adapters trained with the same recipe and different seeds (s0 is the registered adapter; RealSI speech with
talker seeds 0--1 for every adapter). E1 per seed, their
mean with a two-level bootstrap interval (seeds and sentences/segments resampled, 1{,}000 draws), one-sided $p$ Holm-corrected
over the three registered test sets, the worst seed, the $p$ of the same mean when whole talks are resampled, and the
mean E2 (s). $^\ast$Committed text, secondary, uncorrected.""", "tab:v10-seeds", wide=True)


def seeds_main():
    """The registered test and its five-seed replication side by side (main text)."""
    d, reg = load("v10_seeds"), load("v10_cluster")
    if d is None or reg is None:
        return
    rows = []
    for key, lab in TESTS[:3]:
        if key not in d["C1"]:
            continue
        s, r = d["C1"][key]["sentence"], reg[key]["sentence"]
        sig = s.get("E1_mean_p_holm") is not None and s["E1_mean_p_holm"] < 0.05
        rows.append(" & ".join([lab.replace(", speech", "").replace(", text", ""), f2(r["E1_mean"]),
                                f2(s["E1_mean"], sig) + ci(s["E1_mean_ci"]), fp(s.get("E1_mean_p_holm")), fw(s["E1_worst"]),
                                f"{sum(x['E1'] > 0 for x in s['per_seed'].values())}/{len(s['per_seed'])}"]) + r" \\")
    table("tab_v10_seeds_main.tex", "lccccc",
          r"\qabc{} vs.\ LA2, E1 & Registered (s0) & Mean of 5 seeds [95\% CI] & $p_\mathrm{Holm}$ & Worst & Seeds $>0$",
          rows, r"""The registered test (s0) and its replication over five adapter training seeds (prereg.~v5, C1): mean E1 with a
two-level bootstrap interval (seeds and sentences/segments resampled), one-sided $p$ Holm-corrected over the three test
sets, the worst seed and how many seeds are ahead. RealSI: speech, talker seeds 0--1 for every adapter seed (the
registered column: s0 with three); ACL60/60: text. Per-seed values,
E2 and talk-level resampling in Table~\ref{tab:v10-seeds}.""", "tab:v10-seeds-main")


def gate():
    d = load("v10_seeds")
    if d is None or not d["C2"]:
        return
    rows = []
    for key, lab in TESTS[:3]:
        if key in d["C2"]:
            s = d["C2"][key]
            sig = s.get("E1_mean_p_holm") is not None and s["E1_mean_p_holm"] < 0.05
            rows.append(" & ".join([lab, f2(s["E1_mean"], sig) + ci(s["E1_mean_ci"]), fp(s.get("E1_mean_p_holm")),
                                    f2(s["E2_mean"]), fp(s.get("E2_mean_p_holm"))]) + r" \\")
            EXTRAS[f"C2_{key}"] = {k: s[k] for k in s if k not in ("per_seed", "base_curve")}
    table("tab_v10_gate.tex", "lcccc", r"Derived vs.\ binary gate & E1 [95\% CI] & $p_\mathrm{Holm}$ & E2 (s) & $p_\mathrm{Holm}$",
          rows, r"""The derived queue-aware threshold against a binary queue gate on the same posterior (s0) and the same tracked
queue (the gate holds every uncertain unit while a whole read window of speech is queued and otherwise uses $\tau_0$),
over LA2's 15 windows; RealSI with talker seeds 0--1. Prereg.~v5, C2: one-sided, Holm over the three test sets.""",
          "tab:v10-gate")


def robust():
    d = load("v10_cluster")
    if d is None:
        return
    rows = []
    for key, lab in TESTS:
        v = d[key]
        s, t = v["sentence"], v["talk"]
        wo = [x["without"]["E1"] for x in v["loo"].values()]
        g = v["grid"]
        rows.append(" & ".join([lab, f2(s["E1_mean"]), fp(s["E1_mean_p"]), str(t["clusters"]), fp(t["E1_mean_p"]) + ci(t["E1_mean_ci"]),
                                f"{f2(min(wo))}..{f2(max(wo))}",
                                f"{f2(min(g[k] for k in g if k.startswith('envelope')))}..{f2(max(g[k] for k in g if k.startswith('envelope')))}",
                                f2(g["points_0.05"])]) + r" \\")
        EXTRAS[f"robust_{key}"] = {"E1": s["E1_mean"], "p_sentence": s["E1_mean_p"], "p_talk": t["E1_mean_p"],
                                   "talk_ci": t["E1_mean_ci"], "loo_min": min(wo), "loo_max": max(wo), "grid": g,
                                   "E2_p_sentence": s["E2_mean_p"], "E2_p_talk": t["E2_mean_p"]}
    table("tab_v10_robust.tex", "lccccccc",
          r"Registered s0 vs.\ LA2 & E1 & $p_\mathrm{sent}$ & Talks & $p_\mathrm{talk}$ [CI] & Leave one talk out & Grid 0.025--0.1\,s & No envelope",
          rows, r"""Robustness of the registered endpoints (prereg.~v5, \S3). $p_\mathrm{sent}$: the registered bootstrap over sentences
(segments), uncorrected; $p_\mathrm{talk}$: whole talks resampled (RealSI 10 per direction, ACL60/60 5; with five
clusters the interval is coarse). Leave one talk out: the range of E1 without each talk. Grid: E1 with latency steps of
0.025/0.05/0.1\,s; no envelope: linear between the actual operating points instead of their upper envelope.
$^\ast$Committed text.""", "tab:v10-robust", wide=True)


def decomp():
    d = load("v10_decomp")
    if d is None:
        return
    rows = []
    for dd in ("en2zh", "zh2en"):
        v = d[dd]
        r = v["realisation"]
        rows.append(" & ".join([NICE[dd], f2(v["speech"]["E1"]) + ci(v["speech"]["E1_ci"]), f2(v["content"]["E1"]) + ci(v["content"]["E1_ci"]),
                                f2(r["E1_diff"]) + ci(r["ci"]), f2(v["commit"]["E1"]) + ci(v["commit"]["E1_ci"])]) + r" \\")
        st = v["stats"]
        EXTRAS[f"decomp_{dd}"] = {k: {"E1": v[k]["E1"], "p": v[k]["E1_p"]} for k in ("speech", "content", "commit")} | {"realisation": r}
        for pol in ("LA2", "A0"):
            ws = [w for w in st if w.startswith(pol + "|") and float(w.split("|")[1]) <= 3]
            EXTRAS[f"decomp_{dd}"][f"{pol}_err_rate"] = sum(st[w]["err_rate"] for w in ws) / len(ws)
            EXTRAS[f"decomp_{dd}"][f"{pol}_units_per_block"] = sum(st[w]["units_per_block"] for w in ws) / len(ws)
            EXTRAS[f"decomp_{dd}"][f"{pol}_one_unit"] = sum(st[w]["one_unit_share"] for w in ws) / len(ws)
    table("tab_v10_decomp.tex", "lcccc",
          r"E1 vs.\ LA2 & Speech (ASR-BLEU) & Content & Realisation & Commit-time text",
          rows, r"""Where the registered speech gain comes from (s0, LA2's 15 windows, three talker seeds). Speech: the registered E1.
Content: BLEU of the committed text the Talker was given, at the same segment LAAL (when it was heard). Realisation:
speech minus content on the same bootstrap draws (Talker and recogniser). Commit-time text: the second registered test,
the committed text at the time it was committed. 95\% intervals from 1{,}000 sentence draws.""", "tab:v10-decomp")


def delay():
    d = load("v10_decomp")
    if d is None:
        return
    rows = []
    for dd in ("en2zh", "zh2en"):
        dl = d[dd]["delay"]
        ws = [w for w in dl if float(w) <= 3]
        n = sum(dl[w]["units"] for w in ws)
        avg = lambda k: sum(dl[w][k] * dl[w]["units"] for w in ws) / n   # noqa: E731
        rows.append(" & ".join([NICE[dd], f"{avg('true_mean'):.2f}", f"{avg('D_mean'):.2f}", f"{avg('D_mae'):.2f}", f"{avg('D_corr'):.2f}",
                                f"{avg('Du_mean'):.2f}", f"{avg('Du_mae'):.2f}", f"{avg('Du_corr'):.2f}"]) + r" \\")
        EXTRAS[f"delay_{dd}"] = {k: avg(k) for k in ("true_mean", "D_mean", "D_mae", "D_corr", "Du_mean", "Du_mae", "Du_corr")} | {"units": n}
    table("tab_v10_delay.tex", "lccccccc",
          r" & Measured & \multicolumn{3}{c}{$D_k$ (Eq.~\ref{eq:delay})} & \multicolumn{3}{c}{$D_k(u)$, within block} \\ \cmidrule(lr){3-5}\cmidrule(lr){6-8}"
          r" & mean & mean & MAE & $r$ & mean & MAE & $r$",
          rows, r"""The delay that waiting one more read would have cost each committed unit, measured on the played speech (unit $i$ of a
block of $n$ written at $t$ and played from $s$ for $d$ starts at $s+d\,i/n$; withheld, it would start at
$\max(t+\Delta, s+d\,i/n)$), against the model's $D_k$ and the within-block $D_k(u)$; s0 \qabc{} runs at windows up to 3\,s,
talker seed 0, unit-weighted. MAE in s; $r$: Pearson correlation.""", "tab:v10-delay")


def talk():
    d = load("v10_talk")
    if d is None:
        return
    rows = []
    for dd in ("en2zh", "zh2en"):
        v = d[dd]
        for w in ("1", "2", "3"):
            a, b = v["stats"].get(f"LA2|{w}"), v["stats"].get(f"A0|{w}")
            if a and b:
                rows.append(" & ".join([NICE[dd] if w == "1" else "", f"{w}\\,s",
                                        f"{a['laal_cont'] / 1000:.2f} / {b['laal_cont'] / 1000:.2f}", f"{a['wait']:.2f} / {b['wait']:.2f}",
                                        f"{a['drift']:.2f} / {b['drift']:.2f}", f"{a['tail']:.1f} / {b['tail']:.1f}"]) + r" \\")
        EXTRAS[f"talk_{dd}"] = {"E1": v["E1"], "E1_ci": v["E1_ci"], "E1_p": v["E1_p"]}
    table("tab_v10_talk.tex", "llcccc", r"One clock per talk & $\Delta$ & LAAL (s) & Queue wait (s) & Drift (s/min) & Tail (s)",
          rows, r"""RealSI on one clock per recording (LA2 / \qabc, s0, three talker seeds): every block is committed at its sentence's
offset plus its write time and one Talker plays the talk's blocks in order, so the queue carries over between
sentences. LAAL: each unit at its block's start; queue wait: start minus commit; drift: slope of the wait over talk
time; tail: speech still playing after the talk ends. At equal continuous LAAL, \qabc{} is not ahead
(E1 over the common range: """ + f"{f2(d['en2zh']['E1'])} / {f2(d['zh2en']['E1'])}, $p{{=}}{d['en2zh']['E1_p']:.2f}$ / ${d['zh2en']['E1_p']:.2f}$).",
          "tab:v10-talk")


def rules():
    d = load("v10_devgate")
    if d is None:
        return
    test = load("v10_rules_test") or {}
    names = {"seq": "Theorem~\\ref{prop:threshold} exactly (seq)", "seqb": "Within-block queue (seq-B)",
             "glob": "Global argmin (glob)", "recal": "Platt recalibration (recal)"}
    rows = []
    for r, lab in names.items():
        if r not in d:
            continue
        v = d[r]
        cells = [lab]
        for dd in ("en2zh", "zh2en"):
            for kind in ("text", "speech"):
                x = v[dd][kind]
                cells.append("--" if x is None else f2(x["E1"]))
        cells.append("yes" if v["pass"] else "no" if v["pass"] is not None else "--")
        for dd in ("en2zh", "zh2en"):
            t = (test.get(r, {}).get(dd) or {}).get("speech")
            cells.append("--" if not t else f2(t["E1"]) + f" {{\\scriptsize({fp(t['E1_p'])})}}")
        rows.append(" & ".join(cells) + r" \\")
        EXTRAS[f"rules_{r}"] = {"dev": v, "test": test.get(r)}
    table("tab_v10_rules.tex", "lccccccc",
          r" & \multicolumn{4}{c}{Dev: E1 vs.\ p5 (text / speech)} & & \multicolumn{2}{c}{RealSI speech E1 vs.\ p5} \\ \cmidrule(lr){2-5}\cmidrule(lr){7-8}"
          r"Decision rule on the same posterior & En$\rightarrow$Zh txt & sp & Zh$\rightarrow$En txt & sp & Pass & En$\rightarrow$Zh & Zh$\rightarrow$En",
          rows, r"""Decision rules on the same s0 posterior and the same drafts, against p5, the replay of the deployed rule
(Proposition~\ref{prop:bias}). Dev: 805 held-out training-domain utterances, 8 windows, speech with one talker seed;
a rule passes if its speech E1 is $\ge0$ in both directions and its text E1 is not negative (prereg.~v5, \S4); recal is
fitted on one half of the dev sentences and scored on the other. Only passing rules are run on RealSI (15 windows, one
talker seed; one-sided $p$, exploratory).""", "tab:v10-rules", wide=True)


def calib():
    rows = []
    for tag, lab in (("realsi", "RealSI (test)"), ("dev", "Dev")):
        d = load(f"v10_calib_{tag}")
        if d is None:
            continue
        for dd in ("en2zh", "zh2en"):
            v = d[dd]
            c = v["calibration"].get("adapted") or {}
            cf = v["calibration"].get("frozen") or {}
            a = v["actions"]
            rows.append(" & ".join([lab if dd == "en2zh" else "", NICE[dd], f"{c.get('nll', 0):.3f}", f"{c.get('ece', 0):.3f}",
                                    f"{cf['ece']:.3f}" if cf else "--",
                                    f"{100 * v['label_disagreement']:.1f}" if v["label_disagreement"] is not None else "--",
                                    f"{v['pi']['median']:.2f}", f"{100 * v['withheld_by_p5_only']:.1f}",
                                    f"{100 * v['seq_glob_differ']:.1f}",
                                    " / ".join(f"{a[r + '|uniform']['loss']:.2f}" for r in ("p5", "seq", "glob", "seqb") if r + "|uniform" in a),
                                    " / ".join(f"{a[r + '|block']['loss']:.2f}" for r in ("p5", "seq", "glob", "seqb") if r + "|block" in a)]) + r" \\")
            EXTRAS[f"calib_{tag}_{dd}"] = v
    if rows:
        table("tab_v10_calib.tex", "llccccccccc",
              r"Reads & Dir. & NLL & ECE & ECE$_\mathrm{frozen}$ & $\Delta S$ (\%) & med.\ $\pi$ & Withheld by p5 (\%) & seq$\ne$glob (\%) & Loss, $D_k$: p5/seq/glob/seq-B & Loss, $D_k(u)$",
              rows, r"""The adapter's posterior on the reads \qabc{} itself makes (s0, p5 replay, every window): calibration of $\rho_\theta(u)$ for
the survival of unit $u{+}1$ given that units $1..u$ survive, against the adapted Thinker's whole-sentence continuation
and (ECE$_\mathrm{frozen}$) the frozen Thinker's; $\Delta S$: reads on which the two give a different stable length;
median $\pi_k(u)$ and the share of decisions with $\tau(q_k)<\rho_\theta\le\sigma(b_k-\log\pi_k)$, which the deployed rule
withholds and Theorem~\ref{prop:threshold} would commit; how often the sequential and global rules choose differently;
and the realised loss per read of each rule's action under the true stable length (Appendix~\ref{app:proofs}, in units
of $C_\mathrm{err}$; with the read-uniform delay $D_k$ and with the within-block $D_k(u)$), i.e.\ its regret against
committing exactly $S_k$.""", "tab:v10-calib", wide=True)


def main():
    for f in (seeds, seeds_main, gate, robust, decomp, delay, talk, rules, calib):
        f()
    (G / "v10_extras.json").write_text(json.dumps(EXTRAS, indent=1, default=float))
    print(sorted(p.name for p in G.glob("tab_v10_*.tex")))


if __name__ == "__main__":
    main()
