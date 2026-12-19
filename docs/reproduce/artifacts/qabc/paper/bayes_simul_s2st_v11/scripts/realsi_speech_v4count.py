"""Robustness check of the registered speech test: the same endpoints with v4's run counting
(bayes_simul_s2st_v4/scripts/realsi_speech.py, imported unchanged: -seed<k>r re-runs are not counted as seed k, and a seed
with two complete runs counts twice), against v7's (realsi_speech.py). Writes generated/realsi_speech_v4count.json; v4's
own output file is not touched.

    PYTHONPATH=. python paper/bayes_simul_s2st_v7/scripts/realsi_speech_v4count.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "bayes_simul_s2st_v4/scripts"))
import realsi_speech as v4  # noqa: E402
from endpoints import endpoints  # noqa: E402

out = {}
for d in ("en2zh", "zh2en"):
    la2 = v4.family(v4.FAMILIES["LA2"][d], d)
    a0 = v4.family(v4.FAMILIES["A0"][d], d)
    r = endpoints({"LA2": list(la2.values()), "A0": list(a0.values())}, "A0", "LA2", B=1000)
    out[d] = {k: r[k] for k in ("n", "E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")}
    out[d]["runs_per_window"] = {"A0": {w: len(v) for w, v in a0.items()}, "LA2": {w: len(v) for w, v in la2.items()}}
    print(d, out[d], flush=True)
(HERE.parent / "generated/realsi_speech_v4count.json").write_text(json.dumps(out, indent=1))
