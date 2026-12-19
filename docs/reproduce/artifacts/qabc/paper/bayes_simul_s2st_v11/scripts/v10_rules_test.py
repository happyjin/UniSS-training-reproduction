"""v10, prereg_v5 section 4: the decision rule that passed the dev gate (seq-B) against the p5 replay of the deployed rule
on the test sets, exploratory: RealSI committed text (commit-time LAAL) and speech (one talker seed, segment LAAL), and
ACL60/60 text (StreamLAAL), 15 windows, E1/E2 with the paired bootstrap of endpoints.py (one-sided). Writes
generated/v10_rules_test.json as {"seqb": {"en2zh": {"text", "speech"}, "zh2en": {...}, "acl": {...}}}.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_rules_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from endpoints import ROOT, endpoints, realsi_refs, text_run  # noqa: E402
from v7_extras import acl_family  # noqa: E402
from v10_seeds import O10, W15, full, v10_speech  # noqa: E402

GEN = HERE.parent / "generated"
RATE = {"en2zh": "0.191", "zh2en": "0.339"}


def test(base, ours):
    if not base or not ours or len(base) != len(ours):
        return None
    r = endpoints({"base": list(base.values()), "ours": list(ours.values())}, "ours", "base", B=1000)
    return {k: r[k] for k in ("n", "E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p", "curves")}


def main():
    out = {"seqb": {}}
    for d in ("en2zh", "zh2en"):
        refs = realsi_refs(d)
        lang = "cmn" if d == "en2zh" else "eng"
        txt = {}
        for rule in ("p5", "seqb"):
            pts = {}
            for w in W15:
                f = O10 / "realsi_rules" / f"blocks_{d}_w{w:g}_qr{rule}s0b1q{RATE[d]}.jsonl"
                if f.exists():
                    pts[w] = [text_run(f, refs, lang)]
            txt[rule] = pts
        sp = {rule: v10_speech(f"v10{rule}", d) for rule in ("p5", "seqb")}
        out["seqb"][d] = {"text": test(txt["p5"], txt["seqb"]),
                          "speech": test(sp["p5"], sp["seqb"]) if all(full(sp[r], 1) for r in sp) else None}
        print(d, {k: (None if v is None else (round(v["E1"], 3), v["E1_p"], round(v["E2"], 3))) for k, v in out["seqb"][d].items()},
              flush=True)
    a = {r: acl_family(O10 / "acl_rules" / "seg", rf"blocks_en2zh_w([\d.]+)_qr{r}s0b1q0\.191\.seg\.json") for r in ("p5", "seqb")}
    out["seqb"]["acl"] = {"text": test(a["p5"], a["seqb"])}
    print("acl", None if out["seqb"]["acl"]["text"] is None else (round(out["seqb"]["acl"]["text"]["E1"], 3), out["seqb"]["acl"]["text"]["E1_p"]))
    (GEN / "v10_rules_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
