"""v8: the registered ACL60/60 endpoint (A0 vs LA2, 15 windows, E1/E2, B = 1000) computed three ways, because decoding is
not bit-identical across servers (re-running window 1 on the new server leaves 2/3 of the sentences identical):
  v7       the windows run on the old server only (LA2 9, A0 7)
  mixed    old-server windows plus the registered ones filled in on the new server (both 15)
  new      every window of both curves run on the new server (both 15)
Holm over the three registered test sets uses the RealSI speech endpoints of generated/v7_extras.json. Writes
generated/acl_sensitivity.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v8/scripts/acl_sensitivity.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, endpoints  # noqa: E402
from v7_extras import ACL, ACL_W15, GEN, acl_family, holm  # noqa: E402

NS15 = ROOT / "eval_outputs/uniss_qwen3_omni_v1/acl6060_dev_v1_newserver15"
P_LA2, P_A0 = r"blocks_en2zh_w([\d.]+)\.seg\.json", r"blocks_en2zh_w([\d.]+)_swop1b1q0\.191\.seg\.json"


def test(la2, a0):
    r = endpoints({"LA2": list(la2.values()), "A0": list(a0.values())}, "A0", "LA2", B=1000)
    return {k: r[k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")} | {"windows": {"LA2": sorted(la2), "A0": sorted(a0)}}


def main():
    sp = json.load(open(GEN / "v7_extras.json"))["prereg_speech"]
    out = {}
    out["v7"] = test(acl_family(ACL / "seg", P_LA2), acl_family(ACL / "seg", P_A0))
    out["mixed"] = test({**acl_family(ACL / "seg", P_LA2), **acl_family(ACL_W15 / "seg", P_LA2)},
                        {**acl_family(ACL / "seg", P_A0), **acl_family(ACL_W15 / "seg", P_A0)})
    out["new"] = test(acl_family(NS15 / "seg", P_LA2), acl_family(NS15 / "seg", P_A0))
    for v in out.values():
        for e in ("E1", "E2"):
            ps = [sp["realsi_en2zh"][f"{e}_p"], sp["realsi_zh2en"][f"{e}_p"], v[f"{e}_p"]]
            v[f"{e}_p_holm"] = holm(ps)[2]
    (GEN / "acl_sensitivity.json").write_text(json.dumps(out, indent=1))
    lab = {"v7": "Old server only (v7)", "mixed": "Old server + registered windows filled in",
           "new": "All windows re-run on the new server"}
    f2 = lambda x: f"{x:+.2f}"
    fp = lambda x: "${<}0.001$" if x < 0.001 else f"{x:.3f}"
    rows = [f"{lab[k]} & {len(v['windows']['LA2'])}/{len(v['windows']['A0'])} & {f2(v['E1'])} {{\\scriptsize[{f2(v['E1_ci'][0])},"
            f"{f2(v['E1_ci'][1])}]}} & {fp(v['E1_p_holm'])} & {f2(v['E2'])} {{\\scriptsize[{f2(v['E2_ci'][0])},{f2(v['E2_ci'][1])}]}} & "
            f"{fp(v['E2_p_holm'])} \\\\" for k, v in out.items()]
    (GEN / "tab_acl_sensitivity.tex").write_text(r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{2.4pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
ACL60/60, \qabc{} vs.\ LA2 & Windows & E1 [95\% CI] & $p_\mathrm{Holm}$ & E2 (s) & $p_\mathrm{Holm}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{The registered ACL60/60 endpoints three ways (windows: LA2/\qabc). v7 had run only some of the 15 registered
windows; v8 runs the rest. Decoding is not bit-identical across servers (re-running the 1\,s window leaves 66--67\% of
the 633 pieces unchanged, BLEU within 0.4), so we also re-run both whole curves on one server. Holm over the three
registered test sets, with the RealSI speech endpoints of Table~\ref{tab:prereg}.}
\label{tab:acl-sens}
\end{table}
""")
    for k, v in out.items():
        print(k, {x: (round(v[x], 3) if isinstance(v[x], float) else v[x]) for x in v if x != "windows"},
              {p: len(w) for p, w in v["windows"].items()})


if __name__ == "__main__":
    main()
