"""RealSI text side of v4 on LA2's 15 windows: E1/E2 (endpoints.py) against LA2 for each policy, by direction --
commitment quality without the Talker and the recogniser. Writes generated/realsi_text.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v4/scripts/realsi_text.py [name=dir:suffix,dir:suffix ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, endpoints, realsi_refs, text_run  # noqa: E402

O = ROOT / "eval_outputs/uniss_qwen3_omni_v1"
V4 = O / "si_v4"
R = {"en2zh": "0.191", "zh2en": "0.339"}
# policy -> [(folder, file suffix)]; {r} is the SDR rate of the direction
POLICIES = {
    "LA2": [(O / "realsi_thinker_stream_v1", ""), (O / "realsi_thinker_stream_la2dense_v1", "")],
    "A0": [(O / "realsi_thinker_stream_swbayes_v1", "_swop1b1q{r}"), (V4 / "realsi_grid_s0", "_sws0b1q{r}")],
    "A0-noSDR": [(O / "realsi_thinker_stream_full_thinker_op_v3_20261023T213631Z_iter200", "_swop1b1"),
                 (V4 / "realsi_grid_s0", "_sws0b1")],
    "A1": [(V4 / "realsi_grid_bma3", "_swbma3b1q{r}")],
    "A1-noSDR": [(V4 / "realsi_grid_bma3", "_swbma3b1")],
}


def points(spec, d):
    refs = realsi_refs(d)
    lang = "cmn" if d == "en2zh" else "eng"
    found = {}
    for folder, suf in spec:
        pat = re.compile(rf"blocks_{d}_w([\d.]+){re.escape(suf.format(r=R[d]))}\.jsonl$")
        for f in Path(folder).glob(f"blocks_{d}_w*.jsonl"):
            m = pat.match(f.name)
            if m and float(m.group(1)) not in found:
                found[float(m.group(1))] = f
    return {w: [text_run(found[w], refs, lang)] for w in sorted(found)}


def main() -> None:
    pol = dict(POLICIES)
    for a in sys.argv[1:]:
        name, specs = a.split("=", 1)
        pol[name] = [(Path(s.split(":")[0]), s.split(":")[1]) for s in specs.split(",")]
    out = {}
    for d in ("en2zh", "zh2en"):
        la2 = points(pol["LA2"], d)
        for name, spec in pol.items():
            if name == "LA2":
                continue
            ours = points(spec, d)
            if not ours:
                continue
            r = endpoints({"LA2": list(la2.values()), name: list(ours.values())}, name, "LA2", B=1000)
            out.setdefault(name, {})[d] = r | {"windows": sorted(ours), "la2_windows": sorted(la2)}
            print(d, name, len(ours), "windows", {k: r[k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_ci", "E2_p")}, flush=True)
    (Path(__file__).resolve().parents[1] / "generated" / "realsi_text.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
