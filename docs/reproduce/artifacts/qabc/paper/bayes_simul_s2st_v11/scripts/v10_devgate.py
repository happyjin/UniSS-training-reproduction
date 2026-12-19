"""v10, prereg_v5 section 4: the dev gate for the exploratory decision rules.

Each rule (si_qabc_rules on the s0 Thinker, dev items, the 8 dev windows) against the replay of the current
implementation (p5) on the same drafts: text E1/E2 (commit-time LAAL) and speech E1/E2 (ASR-BLEU at segment LAAL, one
talker seed; si_infer on the dev items), paired bootstrap over sentences (B = 1000). A rule passes when its speech E1
is >= 0 in both directions and its text E1 is not negative. recal is scored on the half of the dev sentences its
calibration was not fitted on (v10_calib.half == 1), against p5 on the same half. Also LA2 on dev (si_v4/dev_la2) for
reference. Writes generated/v10_devgate.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_devgate.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from endpoints import ROOT, endpoints, items_refs, speech_run, text_run  # noqa: E402
from v10_calib import half  # noqa: E402

GEN = HERE.parent / "generated"
O = ROOT / "eval_outputs/uniss_qwen3_omni_v1"
O10 = O / "qabc_v10"
DEV = "data/si_thinker_oracle_prefix_v1/dev_items_{d}.jsonl"
RATE = {"en2zh": "0.191", "zh2en": "0.339"}
DEVW = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]


def restrict(run, keep):
    import numpy as np
    m = np.array([k in keep for k in run["ids"]])
    return {**run, "ids": [k for k, x in zip(run["ids"], m) if x], "stats": run["stats"][m], "lag": run["lag"][m]}


def text_pts(rule, d, tag=""):
    refs = items_refs(ROOT / DEV.format(d=d))
    lang = "cmn" if d == "en2zh" else "eng"
    pts = {}
    for w in DEVW:
        f = O10 / "dev_rules" / f"blocks_{d}_w{w:g}_qr{rule}{tag}s0b1q{RATE[d]}.jsonl"
        if f.exists():
            pts[w] = [text_run(f, refs, lang)]
    return pts


def speech_pts(name, d):
    pts = {}
    for w in DEVW:   # the run, or its most recent complete re-run (-r<n>, after an engine that failed to start)
        runs = [r for r in [O10 / "devspeech" / f"{name}_{d}_m{w:g}"] + sorted((O10 / "devspeech").glob(f"{name}_{d}_m{w:g}-r*"))
                if (r / "asr_speech.jsonl").exists()]
        if runs:
            pts[w] = [speech_run(max(runs, key=lambda r: (r / "asr_speech.jsonl").stat().st_mtime))]
    return pts


def compare(ours, base, keep=None):
    if keep is not None:
        ours = {w: [restrict(r, keep) for r in v] for w, v in ours.items()}
        base = {w: [restrict(r, keep) for r in v] for w, v in base.items()}
    if len(ours) < len(DEVW) or len(base) < len(DEVW):
        return None
    r = endpoints({"base": list(base.values()), "ours": list(ours.values())}, "ours", "base", B=1000)
    return {k: r[k] for k in ("n", "E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p", "curves")}


def main():
    out = {}
    for rule, tag in (("seq", ""), ("seqb", ""), ("glob", ""), ("recal", "pl")):
        res = {}
        for d in ("en2zh", "zh2en"):
            keep = None
            if rule == "recal":
                keep = {json.loads(l)["id"] for l in open(ROOT / DEV.format(d=d), encoding="utf-8")}
                keep = {k for k in keep if half(k) == 1}
            res[d] = {"text": compare(text_pts(rule, d, tag), text_pts("p5", d), keep),
                      "speech": compare(speech_pts(f"{rule}{tag}", d), speech_pts("p5", d), keep)}
        text_fail = any(res[d]["text"] is not None and res[d]["text"]["E1"] < 0 for d in ("en2zh", "zh2en"))
        ok = all(res[d]["speech"] is not None and res[d]["text"] is not None for d in ("en2zh", "zh2en"))
        # a negative text E1 fails the gate without speech (no dev speech is run for it)
        res["pass"] = False if text_fail else (all(res[d]["speech"]["E1"] >= 0 for d in ("en2zh", "zh2en")) if ok else None)
        out[rule] = res
        print(rule, "pass", res["pass"], {d: {k: (None if res[d][k] is None else (round(res[d][k]["E1"], 3), res[d][k]["E1_p"],
                                                round(res[d][k]["E2"], 3))) for k in ("text", "speech")} for d in ("en2zh", "zh2en")},
              flush=True)
    for d in ("en2zh", "zh2en"):   # p5 against LA2 on dev, for reference
        la2 = {}
        refs = items_refs(ROOT / DEV.format(d=d))
        for w in DEVW:
            f = O / "si_v4/dev_la2" / f"blocks_{d}_w{w:g}.jsonl"
            if f.exists():
                la2[w] = [text_run(f, refs, "cmn" if d == "en2zh" else "eng")]
        out.setdefault("p5_vs_la2_text", {})[d] = compare(text_pts("p5", d), la2)
    (GEN / "v10_devgate.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
