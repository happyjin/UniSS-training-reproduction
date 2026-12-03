"""v21 exploratory tail analysis (NOT preregistered; written 2026-12-03 after the check-2 preliminary strata were
seen): where in the backlog distribution a speech layer shortens the heard delay. CPU, read-only on finished runs.

For a pair (control row, candidate row) on the same text, both TTS seeds:
  strata   blocks grouped by the backlog they meet in the CONTROL row when written (0, (0, 2] s, > 2 s); mean
           write-to-end-of-playback time (queue wait + own duration) of the same blocks in both rows; per-meeting
           paired difference, exact sign-flip p (all 2^M flips) and meeting-bootstrap 95% interval.
  tail     unit-level EndOffset (v11f_analysis/lat/perword/<set>_<row>_s<k>.json.units.jsonl, key speech_end_online):
           mean, p50, p90, p95 per row; difference with a meeting-bootstrap 95% interval.

    python -m experiments.mist_w3po_v1.evaluation.v21_tail_analysis --pairs R3p:__rlc1b1s8,R5:__rlplem ... --out <json>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.evaluation import post_review_v10_analysis as PRA
from experiments.mist_w3po_v1.evaluation import v11_factorial_analysis as FA
from experiments.mist_w3po_v1.evaluation.v21_rate_analysis import STRATA, block_times

NB = 10000


def signflip(d: np.ndarray) -> float:
    M = len(d)
    idx = np.arange(2 ** M, dtype=np.int64)
    F = 1.0 - 2.0 * ((idx[:, None] >> np.arange(M)[None, :]) & 1)
    return float((np.abs(F @ d) >= abs(d.sum()) - 1e-12).mean())


def strata(s, ctrl, cand, rng):
    per = {name: defaultdict(lambda: [0.0, 0.0, 0]) for name, _ in STRATA}   # meeting -> [sum ctrl, sum cand, n]
    for k in (0, 1):
        A, B = block_times(FA.runs(s, ctrl)[k]), block_times(FA.runs(s, cand)[k])
        for i in sorted(set(A) & set(B)):
            if len(A[i]) != len(B[i]):
                continue
            m = PRA.meeting_of(i.split("__S")[0])
            for (q, ta), (_, tb) in zip(A[i], B[i]):
                for name, sel in STRATA:
                    if bool(sel(np.float64(q))):
                        x = per[name][m]
                        x[0] += ta
                        x[1] += tb
                        x[2] += 1
    out = {}
    for name, d in per.items():
        ms = sorted(m for m in d if d[m][2] > 0)
        a = np.asarray([d[m][0] for m in ms])
        b = np.asarray([d[m][1] for m in ms])
        n = np.asarray([d[m][2] for m in ms], float)
        J = rng.integers(0, len(ms), (NB, len(ms)))
        bs = (b[J].sum(1) - a[J].sum(1)) / n[J].sum(1)
        out[name] = {"blocks_2seeds": int(n.sum()), "ctrl_s": round(float(a.sum() / n.sum()), 4),
                     "cand_s": round(float(b.sum() / n.sum()), 4),
                     "diff_s": round(float((b.sum() - a.sum()) / n.sum()), 4),
                     "rel": round(float(b.sum() / a.sum() - 1), 4),
                     "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                     "p_signflip": signflip(b - a), "meetings": len(ms)}
    return out


def units(s, row):
    d = defaultdict(list)
    for k in (1, 2):
        for l in open(FA.A / "lat" / "perword" / f"{s}_{row}_s{k}.json.units.jsonl"):
            m, uid, reg, key, v = json.loads(l)
            if key == "speech_end_online" and reg in ("ov", "1spk"):
                d[m].append(v)
    return {m: np.asarray(v) for m, v in d.items()}


def tail(s, rc, rd, rng):
    A, B = units(s, rc), units(s, rd)
    ms = sorted(set(A) & set(B))

    def st(U, sel):
        v = np.concatenate([U[m] for m in sel])
        return np.asarray([v.mean(), np.percentile(v, 50), np.percentile(v, 90), np.percentile(v, 95)])

    a, b = st(A, ms), st(B, ms)
    bs = []
    for _ in range(1000):
        sel = [ms[j] for j in rng.integers(0, len(ms), len(ms))]
        bs.append(st(B, sel) - st(A, sel))
    bs = np.asarray(bs)
    names = ("mean", "p50", "p90", "p95")
    return {n: {"ctrl": round(float(a[i]), 3), "cand": round(float(b[i]), 3), "diff": round(float(b[i] - a[i]), 3),
                "ci95": [round(float(np.percentile(bs[:, i], 2.5)), 3), round(float(np.percentile(bs[:, i], 97.5)), 3)]}
            for i, n in enumerate(names)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="CTRL:suffix,CAND:suffix")
    ap.add_argument("--sets", nargs="+", default=["ami", "ali", "en"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    rng = np.random.default_rng(20261203)
    res = {"doc": __doc__, "pairs": {}}
    for p in a.pairs:
        (rc, sc), (rd, sd) = [x.split(":") for x in p.split(",")]
        key = f"{rd}-{rc}"
        res["pairs"][key] = {}
        for s in a.sets:
            res["pairs"][key][s] = {"strata_by_ctrl_backlog": strata(s, sc, sd, rng), "endoffset_units": tail(s, rc, rd, rng)}
    with open(a.out, "x", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    for key, R in res["pairs"].items():
        for s, x in R.items():
            print("==", key, s)
            for n, v in x["strata_by_ctrl_backlog"].items():
                print("  backlog", n, v)
            for n, v in x["endoffset_units"].items():
                print("  EndOffset", n, v)


if __name__ == "__main__":
    main()
