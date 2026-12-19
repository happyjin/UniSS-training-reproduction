"""v10, prereg_v5 section 3 (review M7): the registered s0 endpoints (QABC b0 = 1 with SDR against LA2, 15 windows)
under talk-level resampling, leave-one-talk-out, and other latency grids.

  RealSI speech (3 talker seeds a window) and RealSI committed text: talk = the sentence id without its last _<n>
  (10 talks a direction); ACL60/60 text (the registered mixed-server curves of v8): talk = refs.jsonl "talk" (5 talks).
Writes generated/v10_cluster.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_cluster.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from endpoints import ROOT  # noqa: E402
from realsi_speech import FAMILIES, family  # noqa: E402
from realsi_text import POLICIES, points  # noqa: E402
from v7_extras import acl_family15  # noqa: E402
import v10_stats as vs  # noqa: E402

GEN = HERE.parent / "generated"
P_LA2, P_A0 = r"blocks_en2zh_w([\d.]+)\.seg\.json", r"blocks_en2zh_w([\d.]+)_swop1b1q0\.191\.seg\.json"


def acl_talks():
    talks = [json.loads(l)["talk"] for l in open(ROOT / "data/acl6060_dev_v1/refs.jsonl", encoding="utf-8")]
    return {i: t for i, t in enumerate(talks)}


def one(base, ours, clusters, tag):
    base, ours = list(base.values()), list(ours.values())
    r = {"sentence": vs.multi_seed(base, {"s0": ours}, B=1000),
         "talk": vs.multi_seed(base, {"s0": ours}, B=1000, clusters=clusters),
         "loo": vs.loo(base, ours, clusters), "grid": vs.grid_sensitivity(base, ours)}
    s, t = r["sentence"], r["talk"]
    print(tag, f"E1 {s['E1_mean']:+.3f} sentence p {s['E1_mean_p']} CI {s['E1_mean_ci']} | talk ({t['clusters']}) p "
          f"{t['E1_mean_p']} CI {t['E1_mean_ci']} | E2 {s['E2_mean']:+.3f} p {s['E2_mean_p']} / talk p {t['E2_mean_p']}",
          {k: round(v, 3) for k, v in r["grid"].items()}, flush=True)
    return r


def main():
    out = {}
    for d in ("en2zh", "zh2en"):
        la2, _ = family(FAMILIES["LA2"][d], d)
        a0, _ = family(FAMILIES["A0"][d], d)
        ids = {r_id for p in la2.values() for run in p for r_id in run["ids"]}
        cl = {k: k.rsplit("_", 1)[0] for k in ids}
        out[f"realsi_speech_{d}"] = one(la2, a0, cl, f"speech {d}")
        tl, ta = points(POLICIES["LA2"], d), points(POLICIES["A0"], d)
        out[f"realsi_text_{d}"] = one(tl, ta, cl, f"text {d}")
    out["acl"] = one(acl_family15(P_LA2), acl_family15(P_A0), acl_talks(), "acl")
    p = GEN / "v10_cluster.json"
    if p.exists():
        raise SystemExit(f"拒绝覆盖已有输出: {p}")
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
