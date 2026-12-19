"""Dev-only choice of the adapter seed for the tier table (v7): for each adapter seed (s0, s1, s2), QABC at b0 = 1 with SDR
against LA2 on the UniST dev and the spontaneous dev, both directions, E1 (endpoints.py, B = 200) on the 8 dev windows;
the score is the mean of the four E1. The seed with the highest score is used; RealSI and ACL60/60 play no part.
Writes generated/seed_selection.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v7/scripts/select_seed.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "reports/uniss_si_v4"))
from endpoints import ROOT, endpoints, items_refs  # noqa: E402
from select_d1 import DEVS, RATE, V4, family  # noqa: E402


def main():
    out = {}
    for m in ("s0", "s1", "s2"):
        res = {}
        for d in ("zh2en", "en2zh"):
            lang = "cmn" if d == "en2zh" else "eng"
            for dev, (items, folder, la2dir) in DEVS.items():
                refs = items_refs(str(ROOT / items.format(d=d)))
                la2 = family(V4 / la2dir, d, "", refs, lang)
                ours = family(V4 / folder.format(m=m), d, f"_sw{m}b1q{RATE[d]}", refs, lang)
                if len(ours) < 8:
                    print("missing", m, d, dev, len(ours), flush=True)
                    continue
                r = endpoints({"LA2": la2, "x": ours}, "x", "LA2", B=200)
                res[f"{d}|{dev}"] = r["E1"]
                print(m, d, dev, r["E1"], flush=True)
        e = list(res.values())
        out[m] = {"E1": res, "score": sum(e) / 4 if len(e) == 4 and None not in e else None}
    ok = {m: v["score"] for m, v in out.items() if v["score"] is not None}
    out["chosen"] = max(ok, key=ok.get)
    print(json.dumps(out, indent=1))
    (Path(__file__).resolve().parents[1] / "generated" / "seed_selection.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
