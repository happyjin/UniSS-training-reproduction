"""change 69-D analysis: computation-aware playback from the rt_bench replays (report only).
Per item and read j (audio time a_j = t_j): processing starts at s_j = max(a_j, f_{j-1}) and ends at f_j = s_j + c_j with
c_j = gen_ms + hsmm_ms + dfn_ms (reads are processed one after another; a slow read delays the next). A block written at read j
becomes playable at g_b = max(f_j, g_{b-1}) + synth_b (talker blocks synthesised in order); synth_b = RTF_talk x block audio,
RTF_talk = mean over the single-item talker runs of (talker + decode seconds) / output audio seconds; 'thinker' variant: synth = 0.
The test run's talker rows (subset ids) are rewritten with write_ms = g_b and played with s0_apply --policy dip, as in testing.
    PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.ca_latency --out <json>"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
D0 = REPO / "eval_outputs/sst_hsmm_v1"
R = D0 / "v2rt"
SYS = {"la2": "p3v2la2", "la2cv": "p3v2lacv", "asc": "p3hk"}


def talker_rtf(d):
    v = []
    for f in glob.glob(str(R / "talk" / d / "*" / "log.txt")):
        m = re.search(r"timing .*talker ([\d.]+)s\s+decode ([\d.]+)s", open(f, encoding="utf-8", errors="ignore").read())
        part = Path(f).parent / "out" / "part_0.jsonl"
        if not m or not part.exists():
            continue
        row = json.loads(open(part, encoding="utf-8").readline())
        dur = sum(b["dur_ms"] for b in row["blocks"]) / 1000.0
        if dur > 0:
            v.append((float(m.group(1)) + float(m.group(2))) / dur)
    return (float(np.mean(v)) if v else None), len(v)


def play(rows, d, tag):
    run = R / "ca" / tag
    run.mkdir(parents=True, exist_ok=False)
    with open(run / "results.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    out = run / "play.jsonl"
    subprocess.run([sys.executable, "-m", "experiments.voice_onset_v1.s0_apply", "--run", str(run), "--dir", d, "--policy", "dip",
                    "--out", str(out), "--procs", "16"], check=True, cwd=REPO, env={"PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
    P = [json.loads(l) for l in open(out, encoding="utf-8")]
    P = [p for p in P if p.get("D2") is not None]
    return {"n": len(P), "D2": float(np.mean([p["D2"] for p in P])) / 1000, "EndOffset": float(np.mean([p["EndOffset"] for p in P]))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refuse to overwrite {a.out}")
    res = {}
    for d in ("en2zh", "zh2en"):
        rtf, nt = talker_rtf(d)
        res[f"talker/{d}"] = {"rtf": rtf, "items": nt}
        for pol, root in SYS.items():
            f = R / f"rt_{pol}_{d}.jsonl"
            if not f.exists():
                continue
            rt = {}
            for r in map(json.loads, open(f, encoding="utf-8")):
                rt.setdefault(r["id"], []).append(r)
            c = np.array([x["gen_ms"] + x["hsmm_ms"] + x["dfn_ms"] for v in rt.values() for x in v if not x["final"]])
            cf = np.array([x["gen_ms"] for v in rt.values() for x in v if x["final"]])
            rows = [json.loads(l) for l in open(D0 / root / "new" / f"talker_{d}" / "results.jsonl", encoding="utf-8")]
            rows = [r for r in rows if r["id"] in rt and not r.get("error")]
            out = {"items": len(rows), "read_ms_p50": float(np.percentile(c, 50)), "read_ms_p95": float(np.percentile(c, 95)),
                   "final_read_ms_p50": float(np.percentile(cf, 50)), "gen_ms_mean": float(np.mean([x["gen_ms"] for v in rt.values() for x in v if not x["final"]])),
                   "hsmm_ms_mean": float(np.mean([x["hsmm_ms"] for v in rt.values() for x in v if not x["final"]])),
                   "dfn_ms_mean": float(np.mean([x["dfn_ms"] for v in rt.values() for x in v if not x["final"]]))}
            tot_c = sum(x["gen_ms"] + x["hsmm_ms"] + x["dfn_ms"] for v in rt.values() for x in v) / 1000
            tot_a = sum(r["source_duration_ms"] for r in rows) / 1000
            out["rtf_thinker"] = tot_c / tot_a
            variants = {"sim": None, "ca_thinker": 0.0, "ca_full": rtf}
            lag, back = [], []
            for name, rt_talk in variants.items():
                new_rows = []
                for r in rows:
                    r2 = json.loads(json.dumps(r))
                    if rt_talk is not None:
                        reads = sorted(rt[r["id"]], key=lambda x: x["j"])
                        fin, fmap = 0.0, {}
                        for x in reads:
                            s = max(float(x["t"]), fin); fin = s + x["gen_ms"] + x["hsmm_ms"] + x["dfn_ms"]
                            fmap[int(x["t"])] = fin
                            if name == "ca_thinker":
                                lag.append(fin - x["t"]); back.append(int(s > x["t"]))
                        ts = sorted(fmap)
                        g = 0.0
                        for b in r2["blocks"]:
                            w = int(b["write_ms"])
                            k = max([t for t in ts if t <= w] or [ts[0]])
                            g = max(fmap[k], g) + rt_talk * b["dur_ms"]
                            b["write_ms"] = int(round(g))
                    new_rows.append(r2)
                out[name] = play(new_rows, d, f"{pol}_{d}_{name}")
            out["mean_lag_ms"] = float(np.mean(lag)); out["share_backlogged_reads"] = float(np.mean(back))
            res[f"{pol}/{d}"] = out
            print(pol, d, json.dumps(out), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
