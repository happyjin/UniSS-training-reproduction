"""prereg_v6 section 1: the throughput control and gamma, chosen on the spontaneous-dev pseudo-talks only.

For every dev speech run of reports/qabc_v11/make_dev_tasks.py (LA2 / A0, windows 0.5/1/2, control none/fr/strong,
talker seed 0): ASR-BLEU (speech-only ASR against the dev references), and on the real timeline of the pseudo-talks
(cont_queue.timeline) the mean drift, wait, tail and speech/source. gamma_d (prereg_v6 amendment 1): paired -- the same
block (sentence, index, text) spoken under none and under fr / strong by the same system at the same window; least
squares through the origin of log(duration ratio) on the shift, slope negated (blocks of at least 3 units). Rule: a control is admissible iff in both
directions its mean ASR-BLEU over the 6 runs is not below none's by more than 0.3; among the admissible ones the
weakest (none < fr < strong) whose mean drift is <= 0.1 s/min in both directions, else the admissible one with the
smallest worse-direction drift. Writes generated/v11_devctrl.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/v11_devctrl.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "reports/qabc_v11"))
import cont_queue as cq  # noqa: E402
import endpoints as ep  # noqa: E402

G = HERE.parent / "generated"
DEV = ep.ROOT / "eval_outputs/uniss_qwen3_omni_v1/qabc_v11/devcont/speech"
ORDER = ("none", "fr", "strong")


def run_dir(name):
    for p in [DEV / name] + [DEV / f"{name}-r{n}" for n in range(1, 10)]:
        if (p / "asr_speech.jsonl").exists():
            return p
    return None


def main():
    out = {"runs": {}, "gamma": {}, "summary": {}}
    for d in ("en2zh", "zh2en"):
        zh = d.endswith("zh")
        talks = cq.pseudo_talks(d)
        xs, ys, base = [], [], {}
        for ctrl in ORDER:
            bl, dr, wa, ta, so = [], [], [], [], []
            for system in ("la2", "a0"):
                for w in ("0.5", "1", "2"):
                    p = run_dir(f"{system}_{d}_m{w}_{ctrl}")
                    if p is None:
                        raise SystemExit(f"missing dev run {system}_{d}_m{w}_{ctrl}")
                    run = ep.speech_run(p)
                    lag, bleu = ep.point_score([run], lambda r: np.arange(len(r["ids"])))
                    res = {r["id"]: r for r in map(json.loads, open(p / "results.jsonl", encoding="utf-8"))}
                    _, per = cq.timeline(res, talks, d)
                    v = {k: float(np.mean([t[k] for t in per.values()])) for k in ("drift", "wait", "tail", "speech_over_source", "wait95")}
                    out["runs"][f"{system}_{d}_m{w}_{ctrl}"] = {"bleu": bleu, "laal_seg": lag, **v, "dir": str(p.name)}
                    bl.append(bleu); dr.append(v["drift"]); wa.append(v["wait"]); ta.append(v["tail"]); so.append(v["speech_over_source"])
                    if ctrl == "none":
                        base[(system, w)] = res
                    else:
                        for i, r in res.items():
                            r0 = base[(system, w)].get(i)
                            if r0 is None or len(r0["blocks"]) != len(r["blocks"]):
                                continue
                            for b, b0 in zip(r["blocks"], r0["blocks"]):
                                if b["text"] == b0["text"] and len(cq.units(b["text"], zh)) >= 3 and b["dur_ms"] > 0 and b0["dur_ms"] > 0:
                                    xs.append(b.get("shift", 0)); ys.append(np.log(b["dur_ms"] / b0["dur_ms"]))
            out["summary"][f"{d}|{ctrl}"] = {"bleu": float(np.mean(bl)), "drift": float(np.mean(dr)), "wait": float(np.mean(wa)),
                                             "tail": float(np.mean(ta)), "speech_over_source": float(np.mean(so))}
        x, y = np.array(xs, float), np.array(ys, float)
        out["gamma"][d] = {"gamma": float(-(x * y).sum() / max((x * x).sum(), 1e-9)), "pairs": len(xs),
                           "share_shifted": float(np.mean(x > 0)), "mean_log_ratio_unshifted": float(y[x == 0].mean()) if (x == 0).any() else None}
    S = out["summary"]
    adm = [c for c in ORDER if all(S[f"{d}|{c}"]["bleu"] >= S[f"{d}|none"]["bleu"] - 0.3 for d in ("en2zh", "zh2en"))]
    ok = [c for c in adm if all(S[f"{d}|{c}"]["drift"] <= 0.1 for d in ("en2zh", "zh2en"))]
    choice = ok[0] if ok else min(adm, key=lambda c: max(S[f"{d}|{c}"]["drift"] for d in ("en2zh", "zh2en")))
    out["admissible"], out["drift_ok"], out["choice"] = adm, ok, choice
    for k, v in S.items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    print("gamma", out["gamma"], "admissible", adm, "drift<=0.1", ok, "CHOICE", choice)
    (G / "v11_devctrl.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
