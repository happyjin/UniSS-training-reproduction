"""v10, review M8: RealSI on one clock per talk. The registered speech runs (s0 QABC and LA2, 15 windows, 3 talker seeds)
are put back onto their recordings: block b of sentence s is committed at offset(s) + write_ms(b) and one Talker plays
all blocks of the talk in order, each at the later of its commit and the end of the block before it (durations dur_ms
from results.jsonl, as played; no re-synthesis). The queue therefore carries over from one sentence to the next.
Per run: continuous LAAL (each unit at its block's start on the talk clock, minus the sentence offset, the sentence's
duration as source length), mean queue wait (start - commit), share of talk time with more than 2 s of committed speech
unplayed, drift (queue wait against talk time, s/min) and the speech still playing after the talk's source ends.
E1 of QABC against LA2 with the continuous LAAL as the latency axis (ASR-BLEU unchanged) over the whole range both curves
cover (the queue carries over, so latencies pass 3 s; E2 is not defined there), paired bootstrap over sentences (B = 1000). Writes generated/v10_talk.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_talk.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import endpoints as ep  # noqa: E402
from realsi_speech import FAMILIES, family  # noqa: E402
import v10_stats as vs  # noqa: E402

GEN = HERE.parent / "generated"
O = ep.ROOT / "eval_outputs/uniss_qwen3_omni_v1"


def meta(d):
    from experiments.uniss_qwen3_omni_v1.evaluation.si_infer import realsi_items
    return {it["id"]: (Path(it["wav"]).stem, it["start"], it["end"]) for it in realsi_items(d)}


def timeline(run_dir, d, M):
    recs = [json.loads(l) for l in open(Path(run_dir) / "results.jsonl", encoding="utf-8")]
    lang = recs[0]["tgt_lang"]
    unit = ep.CJK if lang == "cmn" else ep.EN
    talks = {}
    for r in recs:
        talk, off, end = M[r["id"]]
        for k, b in enumerate(r["blocks"]):
            talks.setdefault(talk, []).append((off + b["write_ms"], r["id"], k, b.get("dur_ms", 0), len(unit.findall(b["text"]))))
    start_of, waits, backlog, drift, tail = {}, [], [], [], []
    for talk, bl in talks.items():
        bl.sort()
        free, t_end = -1e9, max(M[i][2] for i in {x[1] for x in bl})
        rows = []
        for commit, sid, k, dur, n in bl:
            s = max(commit, free)
            free = s + dur
            start_of[(sid, k)] = s
            waits.append((s - commit) / 1000)
            rows.append((commit, s, dur))
        tail.append(max(0.0, (free - t_end) / 1000))
        ts = np.arange(rows[0][0], free, 100.0)
        ends = np.array([s + du for _, s, du in rows])
        commits = np.array([c for c, _, _ in rows])
        dur = np.array([du for _, _, du in rows])
        starts = np.array([s for _, s, _ in rows])
        unplayed = [dur[(commits <= t)].sum() - np.clip(np.minimum(ends, t) - starts, 0, None)[(commits <= t)].sum() for t in ts]
        backlog.append(float(np.mean(np.array(unplayed) > 2000)))
        w = np.array([(s - c) / 1000 for c, s, _ in rows])
        tt = np.array([c / 60000 for c, _, _ in rows])
        drift.append(float(np.polyfit(tt, w, 1)[0]) if len(rows) > 2 and tt.std() > 0 else 0.0)
    heard = {r["id"]: r.get("asr_text", "") for r in map(json.loads, open(Path(run_dir) / "asr_speech.jsonl", encoding="utf-8"))}
    lags = []
    for r in recs:
        off = M[r["id"]][1]
        ds = [start_of[(r["id"], k)] - off for k, b in enumerate(r["blocks"]) for _ in unit.findall(b["text"])]
        lags.append(ep._laal(ds, r["source_duration_ms"], len(unit.findall(r["translation_ref"]))) if ds else float("nan"))
    run = ep.make_run([r["id"] for r in recs], [heard.get(r["id"], "") for r in recs], [r["translation_ref"] for r in recs],
                      lags, lang)
    return run, {"wait": float(np.mean(waits)), "backlog2s": float(np.mean(backlog)), "drift": float(np.mean(drift)),
                 "tail": float(np.mean(tail)), "laal_cont": float(np.nanmean(lags))}


def main():
    out = {}
    for d in ("en2zh", "zh2en"):
        M = meta(d)
        pts, stats = {}, {}
        for pol in ("LA2", "A0"):
            _, used = family(FAMILIES[pol][d], d)
            pts[pol] = {}
            for w, runs in used.items():
                res = [timeline(O / u, d, M) for u in runs]
                pts[pol][w] = [r[0] for r in res]
                stats[f"{pol}|{w:g}"] = {k: float(np.mean([r[1][k] for r in res])) for k in res[0][1]}
        r = vs.multi_seed(list(pts["LA2"].values()), {"A0": list(pts["A0"].values())}, B=1000, hi=99.0)
        out[d] = {"E1": r["E1_mean"], "E1_ci": r["E1_mean_ci"], "E1_p": r["E1_mean_p"], "E2": r["E2_mean"],
                  "E2_ci": r["E2_mean_ci"], "E2_p": r["E2_mean_p"],
                  "curves": {"LA2": r["base_curve"], "A0": r["per_seed"]["A0"]["curve"]}, "stats": stats}
        print(d, {k: out[d][k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_p")}, flush=True)
        for w in (1.0, 2.0, 3.0):
            print("  ", w, {p: {k: round(v, 3) for k, v in stats.get(f"{p}|{w:g}", {}).items()} for p in ("LA2", "A0")}, flush=True)
    (GEN / "v10_talk.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
