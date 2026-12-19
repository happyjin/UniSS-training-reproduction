"""The dev-only choice of the posterior (docs/prereg_v4.zh-CN.md, section 4): text-side E1 and E2 of each candidate
(+SDR, b0 = 1) against LA2 on the 805 dev items, per direction and averaged; a candidate replaces A0 (s0) only if
its mean E1 is at least 0.3 BLEU higher. Writes generated/dev_selection.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v4/scripts/select_dev.py [unist|spont] [candidate=dir ...]   (repository root)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, endpoints, items_refs, text_run  # noqa: E402

V4 = ROOT / "eval_outputs/uniss_qwen3_omni_v1/si_v4"
DEVS = {  # dev set -> (items with references, LA2 folder, candidate folders)
    "unist": (ROOT / "data/si_thinker_oracle_prefix_v1/dev_items_{d}.jsonl", "dev_la2", {"A0": "dev_s0", "A1": "dev_bma3"}),
    # amendment 1: the spontaneous dev (GigaSpeech test / WenetSpeech DEV, Hy-MT2 silver references)
    "spont": (ROOT / "data/si_spont_v1/dev_{d}_ref.jsonl", "devsp_la2", {"A0": "devsp_s0"}),
}


def family(dirname, d, match, dev):
    refs = items_refs(str(dev).format(d=d))
    lang = "cmn" if d == "en2zh" else "eng"
    files = sorted((V4 / dirname).glob(f"blocks_{d}_w*{match}.jsonl" if not match else f"blocks_{d}_w*{match}*.jsonl"),
                   key=lambda f: float(f.name.split("_w")[1].split("_")[0].removesuffix(".jsonl")))
    return [[text_run(f, refs, lang)] for f in files]


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 and "=" not in sys.argv[1] else "unist"
    dev, la2_dir, cand = DEVS[which]
    cand = dict(cand)
    cand.update(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    out = {}
    for name, dirname in cand.items():
        out[name] = {}
        for d in ("en2zh", "zh2en"):
            la2 = family(la2_dir, d, "", dev)
            ours = family(dirname, d, "q", dev)
            if not la2 or not ours:
                continue
            r = endpoints({"LA2": la2, name: ours}, name, "LA2", B=200)
            out[name][d] = {k: r[k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")} | {"curve": r["curves"][name]}
        es = [out[name][d]["E1"] for d in out[name]]
        out[name]["E1_mean"] = sum(es) / len(es) if len(es) == 2 else None
        print(name, json.dumps({d: {k: v for k, v in out[name][d].items() if k != "curve"} for d in out[name] if d in
                                ("en2zh", "zh2en")}), "E1_mean", out[name]["E1_mean"], flush=True)
    a0 = out.get("A0", {}).get("E1_mean")
    better = {k: v["E1_mean"] for k, v in out.items() if k != "A0" and v.get("E1_mean") is not None and a0 is not None
              and v["E1_mean"] >= a0 + 0.3}
    out["chosen"] = max(better, key=better.get) if better else "A0"
    print("chosen", out["chosen"])
    name = "dev_selection.json" if which == "unist" else f"dev_selection_{which}.json"
    (Path(__file__).resolve().parents[1] / "generated" / name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
