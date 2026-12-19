"""Text-side operating points (LAAL s, BLEU) on RealSI for QABC (A0), frozen LA2, LA2 on the adapted Thinker and LA2 at
0.2-0.4 s windows, from paper v4's realsi_text.py file lists: where each policy reaches at low latency.
Writes generated/c1_points.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v6/scripts/c1_points.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "bayes_simul_s2st_v4" / "scripts"))
from endpoints import point_score  # noqa: E402
from realsi_text import POLICIES, V4, points  # noqa: E402

spec = {k: POLICIES[k] for k in ("A0", "LA2", "LA2-adapted", "LA2-qgate")} | {"LA2-low": [(V4 / "realsi_la2low", "")]}
out = {}
for d in ("en2zh", "zh2en"):
    for name, s in spec.items():
        out.setdefault(name, {})[d] = {f"{w:g}": [round(x, 3) for x in point_score(runs, lambda r: slice(None))]
                                      for w, runs in points(s, d).items()}
        print(d, name, out[name][d], flush=True)
(HERE.parent / "generated" / "c1_points.json").write_text(json.dumps(out, indent=1))
