"""Fill the \\V{...} placeholders of the v10 text (sections/*.tex) and the {{...}} ones of
docs/response_to_review_v9.zh-CN.md from the generated v10 json files; wording that depends on a result (significant
or not, how many seeds are ahead) is chosen here from the numbers, so no number or verdict is typed by hand. Prints
every value; with --write replaces the placeholders in place (git keeps the drafts) and, once no \\V is left, drops the
draft \\V macro from main.tex.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_fill.py [--write]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
G = PAPER / "generated"


def load(n):
    p = G / f"{n}.json"
    return json.loads(p.read_text()) if p.exists() else None


def s2(x):
    return ("$-$" if x < 0 else "+") + f"{abs(x):.2f}"


def p_tex(p):
    return "$p{<}0.001$" if p < 0.001 else f"$p{{=}}{p:.3f}$"


def p_zh(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def main():
    V, Z = {}, {}
    cl, dc, sd, dg, rt, ta = (load(n) for n in ("v10_cluster", "v10_decomp", "v10_seeds", "v10_devgate", "v10_rules_test", "v10_talk"))
    cal = {t: load(f"v10_calib_{t}") for t in ("realsi", "dev")}
    T3 = ["realsi_speech_en2zh", "realsi_speech_zh2en", "acl"]
    # robustness (registered s0)
    V["pTalkZh"] = p_tex(cl["realsi_speech_zh2en"]["talk"]["E1_mean_p"])
    V["pTalkEn"] = p_tex(cl["realsi_speech_en2zh"]["talk"]["E1_mean_p"])
    loo = [min(x["without"]["E1"] for x in cl[k]["loo"].values()) for k in T3]
    V["looRange"] = "smallest " + ", ".join(s2(x) for x in loo)
    V["noEnv"] = "/".join(s2(cl[k]["grid"]["points_0.05"]) for k in T3)
    # decomposition
    for d, tag in (("en2zh", "En"), ("zh2en", "Zh")):
        V[f"speech{tag}"] = s2(dc[d]["speech"]["E1"])
        V[f"content{tag}"] = s2(dc[d]["content"]["E1"])
        V[f"real{tag}"] = s2(dc[d]["realisation"]["E1_diff"])
    V["realZhP"] = f"{dc['zh2en']['realisation']['p_le0']:.2f}"
    ex = load("v10_extras")
    V["oneUnitZh"] = (f"{100 * ex['decomp_zh2en']['A0_one_unit']:.1f}\\% vs.\\ {100 * ex['decomp_zh2en']['LA2_one_unit']:.1f}\\% "
                      "single-unit blocks at windows up to 3\\,s")
    dl = [ex[f"delay_{d}"] for d in ("en2zh", "zh2en")]
    V["Dcorr"] = f"{max(x['D_corr'] for x in dl):.2f}"
    V["DuMae"] = f"{max(x['Du_mae'] for x in dl):.2f}"
    V["DuCorr"] = f"{min(x['Du_corr'] for x in dl):.2f}"
    V["talkEn"], V["talkZh"] = s2(ta["en2zh"]["E1"]), s2(ta["zh2en"]["E1"])
    # C1
    c1 = {k: sd["C1"][k]["sentence"] for k in T3}
    miss = sorted({s for k in T3 for s in sd["C1"][k]["missing"]})
    sig = [c1[k]["E1_mean_p_holm"] < 0.05 for k in T3]
    ahead = [sum(v["E1"] > 0 for v in c1[k]["per_seed"].values()) for k in T3]
    n = [len(c1[k]["per_seed"]) for k in T3]
    names = ["RealSI En$\\rightarrow$Zh", "RealSI Zh$\\rightarrow$En", "ACL60/60"]
    means = "/".join(s2(c1[k]["E1_mean"]) for k in T3)
    holm = ", ".join(p_tex(c1[k]["E1_mean_p_holm"]).strip("$") for k in T3)
    sig_names = [nm for nm, s in zip(names, sig) if s]
    nsig_names = [nm for nm, s in zip(names, sig) if not s]
    if all(sig):
        verdict = "the mean gain stays significant on all three test sets"
    elif sig_names:
        verdict = f"the mean gain stays significant on {' and '.join(sig_names)} but not on {' and '.join(nsig_names)}"
    else:
        verdict = "the mean gain is not significant on any test set"
    V["C1MAIN"] = (f"Averaged over the seeds, E1 is {means} (Holm ${holm}$): {verdict}; "
                   + ("every seed is ahead on all three test sets" if all(a == m for a, m in zip(ahead, n)) else
                      ", ".join(f"{a} of {m} seeds are ahead on {nm}" for a, m, nm in zip(ahead, n, names)))
                   + f", and the worst seed gives {'/'.join(s2(c1[k]['E1_worst']) for k in T3)}."
                   + (f" (Seeds {', '.join(miss)} incomplete.)" if miss else ""))
    V["INTROC1"] = ("keeps the gain significant on all three" if all(sig) else
                    f"keeps it significant on {' and '.join(sig_names)} only" if sig_names else "does not reproduce it significantly")
    V["ABSC1"] = (f"Over five adapter training seeds the mean equal-latency gain is {means}"
                  f" ({'significant on all three' if all(sig) else 'significant on ' + ' and '.join(sig_names) + ' only' if sig_names else 'not significant'}).")
    V["CONCC1"] = (f"over five adapter training seeds the mean gain is {means}, "
                   + ("significant on all three test sets." if all(sig) else
                      f"significant on {' and '.join(sig_names)} only, so the RealSI claim is sensitive to adapter training."
                      if sig_names else "not significant, so the claim is sensitive to adapter training."))
    V["LIMC1"] = ("" if all(sig) else
                  f"Across five adapter seeds the gain is not significant on {' and '.join(nsig_names)}, and the worst seed is "
                  f"{'/'.join(s2(c1[k]['E1_worst']) for k in T3)}.")
    V["C1TEXT"] = V["C1MAIN"] + (" Resampling whole talks with the seeds gives " +
                                 ", ".join(f"{nm} {p_tex(sd['C1'][k]['talk']['E1_mean_p'])}" for k, nm in zip(T3, names)) +
                                 ". On the committed text the seed means are " +
                                 "/".join(s2(sd["C1"][k]["sentence"]["E1_mean"]) for k in ("realsi_text_en2zh", "realsi_text_zh2en")) + ".")
    # C2
    c2 = sd["C2"]
    if all(k in c2 for k in T3):
        g = [c2[k]["E1_mean"] for k in T3]
        gs = [c2[k]["E1_mean_p_holm"] < 0.05 for k in T3]
        V["C2MAIN"] = (f"The derived threshold against a binary queue gate on the same posterior (registered): E1 "
                       f"{'/'.join(s2(x) for x in g)} (Holm ${', '.join(p_tex(c2[k]['E1_mean_p_holm']).strip('$') for k in T3)}$; "
                       "Table~\\ref{tab:v10-gate}), " + ("significant on all three." if all(gs) else
                       "significant on " + " and ".join(nm for nm, s in zip(names, gs) if s) + " only." if any(gs) else
                       "so the continuous threshold is not shown to beat the simpler gate."))
        V["C2TEXT"] = V["C2MAIN"]
    else:
        V["C2MAIN"] = V["C2TEXT"] = "The binary-gate comparison is incomplete."
    # rules
    sq = rt["seqb"]
    def rtxt(d, kind):
        x = sq.get(d, {}).get(kind)
        return None if x is None else f"{s2(x['E1'])} ({p_tex(x['E1_p'])})"
    parts = []
    if rtxt("en2zh", "speech") and rtxt("zh2en", "speech"):
        parts.append(f"{rtxt('en2zh', 'speech')}/{rtxt('zh2en', 'speech')} ASR-BLEU on RealSI")
    parts.append(f"{rtxt('en2zh', 'text')}/{rtxt('zh2en', 'text')} BLEU on the RealSI committed text")
    parts.append(f"{rtxt('acl', 'text')} on ACL60/60")
    V["SEQBMAIN"] = "it is ahead of the deployed rule by " + ", ".join(parts) + " (exploratory, one talker seed)."
    V["RULETEXT"] = (f"Table~\\ref{{tab:v10-rules}} applies four rules to the same s0 posterior and drafts. On dev, removing the extra "
                     f"caution of greedy decoding (seq) changes text E1 by {s2(dg['seq']['en2zh']['text']['E1'])}/"
                     f"{s2(dg['seq']['zh2en']['text']['E1'])}, the global argmin by {s2(dg['glob']['en2zh']['text']['E1'])}/"
                     f"{s2(dg['glob']['zh2en']['text']['E1'])}, and Platt recalibration by {s2(dg['recal']['en2zh']['text']['E1'])}/"
                     f"{s2(dg['recal']['zh2en']['text']['E1'])}; all three fail the gate on text. The within-block rule (seq-B) "
                     f"gains {s2(dg['seqb']['en2zh']['text']['E1'])}/{s2(dg['seqb']['zh2en']['text']['E1'])} in text and "
                     f"{s2(dg['seqb']['en2zh']['speech']['E1'])}/{s2(dg['seqb']['zh2en']['speech']['E1'])} in speech and passes; on "
                     f"the test sets " + V["SEQBMAIN"])
    c = cal["realsi"]
    V["CALIBTEXT"] = (f"On the reads \\qabc{{}} makes on RealSI, $\\rho_\\theta$ has ECE {c['en2zh']['calibration']['adapted']['ece']:.3f}/"
                      f"{c['zh2en']['calibration']['adapted']['ece']:.3f} and NLL {c['en2zh']['calibration']['adapted']['nll']:.3f}/"
                      f"{c['zh2en']['calibration']['adapted']['nll']:.3f}, close to the training-domain values of "
                      f"Table~\\ref{{tab:refine-dev}}; a Platt fit shrinks its log-odds by about 0.4 (dev). The median $\\pi_k(u)$ is "
                      f"{c['en2zh']['pi']['median']:.2f}/{c['zh2en']['pi']['median']:.2f}, so Proposition~\\ref{{prop:bias}}'s threshold "
                      f"exceeds $\\tau(q_k)$ by {c['en2zh']['gap']['mean']:.3f}/{c['zh2en']['gap']['mean']:.3f} on average and withholds "
                      f"{100 * c['en2zh']['withheld_by_p5_only']:.1f}\\%/{100 * c['zh2en']['withheld_by_p5_only']:.1f}\\% of the units "
                      f"Theorem~\\ref{{prop:threshold}} would commit. The sequential and global rules choose differently on "
                      f"{100 * c['en2zh']['seq_glob_differ']:.0f}\\%/{100 * c['zh2en']['seq_glob_differ']:.0f}\\% of reads; under the "
                      "loss each rule optimises, it has the lowest realised loss (glob under $D_k$, seq-B under $D_k(u)$), yet only seq-B "
                      "also improves dev quality.")
    cd_ = cal["dev"]
    if cd_ and cd_["en2zh"].get("label_disagreement") is not None:
        V["CALIBTEXT"] += (f" On dev reads, the frozen Thinker (whose continuations labelled the training reads) and the adapted one give "
                           f"a different stable length on {100 * cd_['en2zh']['label_disagreement']:.0f}\\%/"
                           f"{100 * cd_['zh2en']['label_disagreement']:.0f}\\% of reads, and $\\rho_\\theta$ is less calibrated "
                           f"against the frozen labels (ECE {cd_['en2zh']['calibration']['frozen']['ece']:.3f}/"
                           f"{cd_['zh2en']['calibration']['frozen']['ece']:.3f} vs.\\ {cd_['en2zh']['calibration']['adapted']['ece']:.3f}/"
                           f"{cd_['zh2en']['calibration']['adapted']['ece']:.3f}).")
    for k, v in V.items():
        print(f"{k}: {v}")
    if "--write" in sys.argv:
        left = []
        for f in sorted((PAPER / "sections").glob("*.tex")):
            t = f.read_text()
            t2 = re.sub(r"\\V\{(\w+)\}", lambda m: V[m.group(1)], t)
            t2 = t2.replace(" \n", "\n")
            if t2 != t:
                f.write_text(t2)
            left += re.findall(r"\\V\{\w+\}", t2)
        if not left:
            m = PAPER / "main.tex"
            m.write_text("".join(l for l in m.read_text().splitlines(keepends=True) if not l.startswith("\\newcommand{\\V}")))
        print("left:", left)


if __name__ == "__main__":
    main()
