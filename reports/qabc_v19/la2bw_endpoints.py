"""v19 control: speech of LocalAgreement-2 run on the QABC-adapted Thinker (blocks si_v4/realsi_la2_s0bw, talker runs in
/dev/shm/qabc_v19_la2bw_b). Endpoints (v11 endpoints.py, B = 1000) of QABC (A0, seed 0) against it, and of it against
the base-Thinker LA2. Writes reports/qabc_v19/la2bw_endpoints.json.

    PYTHONPATH=. python reports/qabc_v19/la2bw_endpoints.py
"""
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parents[2] / "paper/bayes_simul_s2st_v11/scripts"
sys.path.insert(0, str(S))
import realsi_speech as rs  # noqa: E402
from endpoints import endpoints  # noqa: E402

out = {}
for d in ("en2zh", "zh2en"):
    la2, _ = rs.family(rs.FAMILIES["LA2"][d], d)
    a0, _ = rs.family(rs.FAMILIES["A0"][d], d)
    roots, o, rs.ROOTS, rs.O = rs.ROOTS, rs.O, [Path("/dev/shm/qabc_v19_la2bw_b/speech")], Path("/dev/shm")
    try:
        bw, used = rs.family({"v19la2bw", "v19la2bw-zh"}, d)
    finally:
        rs.ROOTS, rs.O = roots, o
    for name, ours, base in (("QABC_vs_LA2bw", a0, bw), ("LA2bw_vs_LA2", bw, la2), ("QABC_vs_LA2", a0, la2)):
        r = endpoints({"base": list(base.values()), "ours": list(ours.values())}, "ours", "base", B=1000)
        r["seeds"] = {"ours": {w: len(v) for w, v in ours.items()}, "base": {w: len(v) for w, v in base.items()}}
        out.setdefault(name, {})[d] = r
        print(d, name, {k: r[k] for k in ("E1", "E1_ci", "E2", "E2_ci")}, r["seeds"], flush=True)
(Path(__file__).resolve().parent / "la2bw_endpoints.json").write_text(json.dumps(out, indent=1, default=str))
