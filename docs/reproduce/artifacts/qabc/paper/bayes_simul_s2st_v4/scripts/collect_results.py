"""Collect every number the paper reports from the experiment outputs: per-point seed means (speech-only ASR-BLEU and
segment LAAL on RealSI; BLEU and StreamLAAL on ACL60/60-dev), the bootstrap tests, the digitised SimulS2ST-Omni curves.
Writes data/*.dat for pgfplots and generated/*.tex tables. Run from the repository root:

    PYTHONPATH=. python paper/bayes_simul_s2st_v2/scripts/collect_results.py
"""

from __future__ import annotations

import glob
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAPER = Path(__file__).resolve().parents[1]
SCR = Path("/tmp/claude-0/-opt-dlami-nvme-jasonleeeli-projects-UniSS/88583ca0-585a-4fad-ada7-4b193b743b50/scratchpad")
E = REPO / "eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/full_iter0001500"
RX = re.compile(r"system_(.+?)(-seed\d+(?:r\d*)?|-r\d*)?_m([\d.]+)")
FAMILY = {   # run kind (zh2en variants carry -zh) -> family in the paper
    "la2": "LA2", "la2-zh": "LA2",
    "vr-t0.5": "Head", "vr-t0.5-zh": "Head", "vr-w0.75-t0.5": "Head", "vr-w0.75-t0.5-zh": "Head",
    "op4b-b1": "Amort", "op4b-b1-zh": "Amort", "op4b-b0": "Amort-b0", "op4b-b0-zh": "Amort-b0",
    "op4b-bm1": "Amort-bm1", "op4b-bm1-zh": "Amort-bm1",
    "swb-q-b1": "AmortRisk", "swb-q-b1-zh": "AmortRisk", "swb-q-b0": "AmortRisk-b0", "swb-q-b0-zh": "AmortRisk-b0",
    "swb-q-bm1": "AmortRisk-bm1", "swb-q-bm1-zh": "AmortRisk-bm1",
    "q-t0.35": "HeadRisk", "q-t0.5-zh": "HeadRisk",
    # v2: stronger baselines, adapter-seed replicates, SDR-rate ablation
    "hold": "Hold", "v2hold": "Hold", "v2hold-zh": "Hold", "vote8g0.8": "Vote", "v2vote": "Vote", "v2vote-zh": "Vote",
    "v2s1-b1": "Amort-s1", "v2s1-b1-zh": "Amort-s1", "v2s2-b1": "Amort-s2", "v2s2-b1-zh": "Amort-s2",
    "v2s1-q-b1": "AmortRisk-s1", "v2s1-q-b1-zh": "AmortRisk-s1", "v2s2-q-b1": "AmortRisk-s2", "v2s2-q-b1-zh": "AmortRisk-s2",
    "v2r0.75-b0": "AmortRisk-b0-r0.75", "v2r0.75-b0-zh": "AmortRisk-b0-r0.75",
    "v2r1.25-b0": "AmortRisk-b0-r1.25", "v2r1.25-b0-zh": "AmortRisk-b0-r1.25",
}
OMNI_SENT = {"en2zh": [(1.18, 19.80), (1.98, 24.21), (2.46, 25.01), (2.98, 25.54), (3.48, 25.92), (4.04, 26.32)],
             "zh2en": [(1.18, 14.89), (1.92, 19.55), (2.40, 21.07), (2.98, 22.47), (3.62, 22.94), (4.24, 23.47)]}


def realsi_points():
    from evaluation.text_metrics import corpus_bleu
    from experiments.uniss_qwen3_omni_v1.evaluation.si_metrics import laal, units

    groups = defaultdict(list)
    for run in sorted(glob.glob(str(E / "system_*_m*/realsi_*"))):
        run = Path(run)
        m = RX.fullmatch(run.parent.name)
        if not m or m.group(1) not in FAMILY or not (run / "asr_speech.jsonl").exists():
            continue
        d = run.name.split("_")[1]
        recs = [json.loads(l) for l in open(run / "results.jsonl", encoding="utf-8")]
        heard = {r["id"]: r.get("asr_text", "") for r in map(json.loads, open(run / "asr_speech.jsonl", encoding="utf-8"))}
        if len(heard) < len(recs) * 0.99:
            continue
        lang = recs[0]["tgt_lang"]
        b = corpus_bleu([heard.get(r["id"], "") for r in recs], [r["translation_ref"] for r in recs], language=lang)["score"]
        seg = []
        for r in recs:
            ds = [bl["start_ms"] for bl in r["blocks"] for _ in units(bl["text"], lang)]
            if ds:
                seg.append(laal(ds, r["source_duration_ms"], len(units(r["translation_ref"], lang))))
        groups[(d, FAMILY[m.group(1)], float(m.group(3)))].append((b, st.mean(seg) / 1000))
    pts = defaultdict(list)
    for (d, fam, w), v in groups.items():
        bs = [x[0] for x in v]
        pts[(d, fam)].append({"m": w, "bleu": round(st.mean(bs), 2), "sd": round(st.stdev(bs), 2) if len(bs) > 1 else None,
                              "laal": round(st.mean(x[1] for x in v), 2), "n": len(v)})
    return {k: sorted(v, key=lambda p: p["laal"]) for k, v in pts.items()}


def acl_points():
    out = defaultdict(list)
    for l in open(SCR / "p64_scores.jsonl", encoding="utf-8"):
        if not l.startswith("{"):
            continue
        r = json.loads(l)
        b = r["blocks"]
        fam = ("Oracle" if "oraclecommit" in b else "AmortRisk" if "swop1" in b and "q0.191" in b else "Amort" if "swop1" in b
               else "HeadRisk" if "headhead" in b and "q0.191" in b else "Head" if "headhead" in b else "LA2")
        if fam == "Head" and "t0.5a4" not in b:
            continue
        w = re.search(r"_w(\d+(?:\.\d+)?)", b).group(1)
        bias = re.search(r"swop1b(-?\d)", b)
        out[fam].append({"m": float(w), "bias": int(bias.group(1)) if bias else None, "bleu": r["bleu"], "laal": r["stream_laal_s"]})
    return {k: sorted(v, key=lambda p: p["laal"]) for k, v in out.items()}


def envelope(pts):
    best, out = -1, []
    for p in sorted(pts, key=lambda p: p["laal"]):
        if p["bleu"] > best:
            out.append(p); best = p["bleu"]
    return out


def write_dat(name, rows, cols=("laal", "bleu")):
    with open(PAPER / "data" / name, "w") as fh:
        fh.write(" ".join(cols) + "\n")
        for r in rows:
            fh.write(" ".join(str(r[c]) if not isinstance(r, tuple) else str(r[i]) for i, c in enumerate(cols)) + "\n")


def main():
    (PAPER / "data").mkdir(exist_ok=True)
    (PAPER / "generated").mkdir(exist_ok=True)
    rs = realsi_points()
    acl = acl_points()
    res = {"realsi": {f"{d}|{f}": v for (d, f), v in rs.items()}, "acl": acl}
    for (d, fam), v in rs.items():
        write_dat(f"realsi_{d}_{fam}.dat", v)
    for d, v in OMNI_SENT.items():
        write_dat(f"realsi_{d}_Omni.dat", [{"laal": a, "bleu": b} for a, b in v])
    for fam, v in acl.items():
        write_dat(f"acl_{fam}.dat", envelope(v))   # every policy is drawn as its upper envelope; all points are in the appendix
    omni_acl = json.load(open(SCR / "omni_acl6060_points.json"))
    for k, v in omni_acl.items():
        v = sorted(p for p in v if p[1] > 30)   # drop the legend glyphs
        write_dat("acl_omni_" + re.sub(r"[^A-Za-z0-9]+", "_", k).strip("_") + ".dat", [{"laal": a, "bleu": b} for a, b in v])
    # bootstrap tests
    tests = {}
    for d in ("en2zh", "zh2en"):
        rows = [json.loads(l) for l in open(SCR / f"p62final_fixed_{d}.jsonl")]
        tests[f"realsi_{d}"] = [r for r in rows if "range_s" in r]
        # additional (not pre-registered) test below 2 s with the same fixed families
        tests[f"realsi_lowlat_{d}"] = [json.loads(l) for l in open(SCR / f"p67_lowlat_{d}.jsonl") if '"range_s"' in l]
    tests["acl"] = [json.loads(l) for l in open(SCR / "p64_compare2.jsonl") if '"range_s"' in l]
    tests["acl_scheme1"] = [json.loads(l) for l in open(SCR / "p64_compare_s1.jsonl") if '"range_s"' in l]
    pairs = {}
    for f in ("p55_boot_fixed.log", "p56_logs/bootstrap.log", "p66_boot_bm1.log"):
        cur = None
        for l in open(SCR / f):
            if l.startswith("=="):
                cur = l.strip("= \n")
            elif l.startswith("{") and cur:
                pairs[cur] = json.loads(l)
    tests["paired_scheme1"] = pairs
    res["tests"] = tests
    (PAPER / "generated/results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: len(v) for k, v in res["realsi"].items()}))
    print(json.dumps({k: len(v) for k, v in acl.items()}))


if __name__ == "__main__":
    main()
