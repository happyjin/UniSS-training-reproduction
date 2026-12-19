"""RealSI speech side of the pre-registration (docs/prereg_v4.zh-CN.md, section 2): E1/E2 (endpoints.py, B = 1000,
one-sided) of A0 (b0 = 1 with SDR) and A0 without SDR against LA2, ASR-BLEU and segment LAAL with the three talker
seeds of a window averaged, on LA2's 15 read windows. Runs come from v3 (si_t1c.../full_iter0001500/system_<name>_m<w>/
realsi_<dir>) and v4 (si_v4/speech/system_<name>_m<w>/_<dir>/realsi_<dir>); a run counts when its speech-only ASR covers
99% of the sentences. v4's version of this script (bayes_simul_s2st_v4/scripts/realsi_speech.py) counted a re-run
directory (-seed1r) as another policy and a seed with two complete runs twice; here a window keeps one run per talker
seed (re-runs -seed<k>r are seed k; the most recent complete run wins). Writes generated/realsi_speech.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v7/scripts/realsi_speech.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, endpoints, speech_run  # noqa: E402

O = ROOT / "eval_outputs/uniss_qwen3_omni_v1"
ROOTS = [O / "si_t1c_20261021T181440Z/full_iter0001500", O / "si_v4/speech"]
RX = re.compile(r"system_(.+?)(?:-seed(\d+)r?\d*|-r\d*)?_m([\d.]+)$")
FAMILIES = {  # policy -> run names (Zh->En runs of v3 carry -zh, except LA2's first windows)
    "LA2": {"en2zh": {"la2"}, "zh2en": {"la2", "la2-zh"}},
    "A0": {"en2zh": {"swb-q-b1"}, "zh2en": {"swb-q-b1-zh"}},
    "A0-noSDR": {"en2zh": {"op4b-b1"}, "zh2en": {"op4b-b1-zh"}},
}


def complete(run: Path) -> bool:
    if not (run / "asr_speech.jsonl").exists() or not (run / "results.jsonl").exists():
        return False
    n = sum(1 for _ in open(run / "results.jsonl", encoding="utf-8"))
    return sum(1 for _ in open(run / "asr_speech.jsonl", encoding="utf-8")) >= 0.99 * n


def family(names, d):
    best = {}   # (window, seed) -> (mtime, run dir)
    for root in ROOTS:
        for p in sorted(root.glob("system_*")):
            m = RX.match(p.name)
            if not m or m.group(1) not in names:
                continue
            key = (float(m.group(3)), int(m.group(2) or 0))
            for run in (p / f"realsi_{d}", p / f"_{d}" / f"realsi_{d}"):
                if complete(run):
                    t = (run / "asr_speech.jsonl").stat().st_mtime
                    if key not in best or t > best[key][0]:
                        best[key] = (t, run)
    pts, used = {}, {}
    for (w, s), (_, run) in sorted(best.items()):
        pts.setdefault(w, []).append(speech_run(run))
        used.setdefault(w, []).append(str(run.relative_to(O)))
    return dict(sorted(pts.items())), used


def main() -> None:
    out = {}
    for d in ("en2zh", "zh2en"):
        la2, la2_used = family(FAMILIES["LA2"][d], d)
        for name, fam in FAMILIES.items():
            if name == "LA2":
                continue
            ours, used = family(fam[d], d)
            r = endpoints({"LA2": list(la2.values()), name: list(ours.values())}, name, "LA2", B=1000)
            r["seeds"] = {name: {w: len(v) for w, v in ours.items()}, "LA2": {w: len(v) for w, v in la2.items()}}
            r["runs"] = {name: used, "LA2": la2_used}
            out.setdefault(name, {})[d] = r
            print(d, name, {k: r[k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")}, r["seeds"], flush=True)
    (Path(__file__).resolve().parents[1] / "generated" / "realsi_speech.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
