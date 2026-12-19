"""RealSI speech side of v4: the pre-registered endpoints E1/E2 (endpoints.py) of each policy against LA2, ASR-BLEU and
segment LAAL with the talker seeds of a window averaged. Runs come from v3 (si_t1c.../full_iter0001500/system_<name>_m<w>/
realsi_<dir>) and v4 (si_v4/speech/system_<name>_m<w>/_<dir>/realsi_<dir>); a run counts when its speech-only ASR covers
99% of the sentences. Writes generated/realsi_speech.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v4/scripts/realsi_speech.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, endpoints, speech_run  # noqa: E402

O = ROOT / "eval_outputs/uniss_qwen3_omni_v1"
ROOTS = [O / "si_t1c_20261021T181440Z/full_iter0001500", O / "si_v4/speech"]
RX = re.compile(r"system_(.+?)(-seed\d+)?_m([\d.]+)$")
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
    pts = defaultdict(list)
    for root in ROOTS:
        for p in sorted(root.glob("system_*")):
            m = RX.match(p.name)
            if not m or m.group(1) not in names:
                continue
            for run in (p / f"realsi_{d}", p / f"_{d}" / f"realsi_{d}"):
                if complete(run):
                    pts[float(m.group(3))].append(speech_run(run))
    return dict(sorted(pts.items()))


def main() -> None:
    out = {}
    for d in ("en2zh", "zh2en"):
        la2 = family(FAMILIES["LA2"][d], d)
        for name, fam in FAMILIES.items():
            if name == "LA2":
                continue
            ours = family(fam[d], d)
            r = endpoints({"LA2": list(la2.values()), name: list(ours.values())}, name, "LA2", B=1000)
            r["seeds"] = {name: {w: len(v) for w, v in ours.items()}, "LA2": {w: len(v) for w, v in la2.items()}}
            out.setdefault(name, {})[d] = r
            print(d, name, {k: r[k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")}, r["seeds"][name], flush=True)
    (Path(__file__).resolve().parents[1] / "generated" / "realsi_speech.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
