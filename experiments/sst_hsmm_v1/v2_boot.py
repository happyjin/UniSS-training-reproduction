"""change 69-E: cluster-paired bootstrap of test differences (5-cell means and per cell). Systems: B_b, N (= LA-2+CV of v1, from the
first root) and test roots under eval_outputs/sst_hsmm_v1 (p3hk, p3v2la2, ...). Items = common to all listed systems, minus the
p3_score drops and OBSI exclusions (as collect.py / pf_comet_dump). Cluster = meta "pair" (the same source speech across RealSI
clean / noisy and across the three OBSI conditions; prereg change 69) or, with --unit rec, the RealSI talk / OBSI stream.
Metrics: ASR-BLEU and text BLEU (official wave2_s1_score.Bleu, corpus per cell from per-item statistics), speech LAAL (d2),
EndOffset, NP_in, PT_in (item means per cell). 1000 resamples of clusters, seed 20261130; the 5-cell mean is recomputed on every
resample (cells weighted equally, as in the paper).
    PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.v2_boot --ref p3hk --sys p3v2la2 p3v2lacv ... --roots <all roots> --out <json>"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.voicecond.combo_score import jl
from experiments.mist_w3po_v1.voicecond.test_score import EXCL
from experiments.mist_w3po_v1.voicecond.wave2_s1_score import Bleu
from experiments.sst_hsmm_v1 import p3_score as PS

D0 = PS.REPO / "eval_outputs/sst_hsmm_v1"
QM = ("d2", "EndOffset", "NP_in", "PT_in")


def load(name, d, first):
    if name.startswith("ext:"):              # change 70: external systems scored by ext_score.py (<run>/<d>/per_item.jsonl)
        sub = name[4:].format(d=d) if "{d}" in name else f"{name[4:]}/{d}"     # e.g. ext:ext/seam/run_{d}
        return {r["id"]: r for r in map(json.loads, open(D0 / sub / "per_item.jsonl", encoding="utf-8"))}
    if name in ("B_b", "N"):
        PS.R = D0 / first
        return PS.load(name, d)
    PS.R = D0 / name
    return PS.load("NEW", d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--sys", nargs="+", required=True)
    ap.add_argument("--unit", default="pair", choices=("pair", "rec")); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refuse to overwrite {a.out}")
    first = next(s for s in [a.ref] + a.sys if s not in ("B_b", "N") and not s.startswith("ext:"))
    names = list(dict.fromkeys([a.ref] + a.sys))
    out = {"unit": a.unit, "ref": a.ref, "n_boot": a.n, "dirs": {}}
    for d in PS.DIRS:
        bl = Bleu("cmn" if d == "en2zh" else "eng")
        meta = {m["id"]: m for m in jl(PS.T / "data" / f"meta_{d}.jsonl")}
        it = {r["id"]: r for r in jl(PS.T / "data" / f"items_{d}.jsonl")}
        P = {s: load(s, d, first) for s in names}
        common = set.intersection(*[set(p) for p in P.values()]) - PS.DROP
        cells = {}
        for cell in PS.CELLS:
            cells[cell] = sorted(i for i in common if f"{meta[i]['set']}/{meta[i]['cond']}" == cell
                                 and not (meta[i]["set"] == "obsi" and meta[i]["pair"] in EXCL[d]))

        def key(i):
            m = meta[i]
            if a.unit == "pair":
                return m["pair"]
            return m.get("rec") or re.sub(r":.*$", "", m["stream"])
        ST, Q = {}, {}
        for s in names:
            for k in ("asr", "text"):
                for c, ids in cells.items():
                    ST[(s, k, c)] = bl.stats([P[s][i][k] or "" for i in ids], [it[i]["translation"] for i in ids])
            for q in QM:
                for c, ids in cells.items():
                    Q[(s, q, c)] = np.array([P[s][i][q] for i in ids], float)
        clus = sorted({key(i) for ids in cells.values() for i in ids})
        cpos = {k: j for j, k in enumerate(clus)}
        cidx = {c: np.array([cpos[key(i)] for i in ids]) for c, ids in cells.items()}
        rng = np.random.default_rng(20261130)
        W = [np.bincount(rng.integers(0, len(clus), len(clus)), minlength=len(clus)) for _ in range(a.n)]

        def val(s, k, c, w=None):
            if k in ("asr", "text"):
                st = ST[(s, k, c)]
                return bl.score(st if w is None else (st * w[cidx[c]][:, None]))
            x = Q[(s, k, c)]
            if w is None:
                return float(x.mean())
            ww = w[cidx[c]]
            return float((x * ww).sum() / max(ww.sum(), 1))
        res = {"n_items": {c: len(v) for c, v in cells.items()}, "n_clusters": len(clus), "sys": {}}
        for s in names:
            if s == a.ref:
                continue
            R = {}
            for k in ("asr", "text") + QM:
                pc = {c: val(s, k, c) - val(a.ref, k, c) for c in cells}
                bs = np.array([[val(s, k, c, w) - val(a.ref, k, c, w) for c in cells] for w in W])
                R[k] = {"mean": float(np.mean(list(pc.values()))), "ci95": [float(np.percentile(bs.mean(1), 2.5)), float(np.percentile(bs.mean(1), 97.5))],
                        "arm": float(np.mean([val(s, k, c) for c in cells])), "ref": float(np.mean([val(a.ref, k, c) for c in cells])),
                        "cells": {c: {"diff": pc[c], "ci95": [float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))]}
                                  for j, c in enumerate(cells)}}
            res["sys"][s] = R
            print(d, s, "vs", a.ref, " ".join(f"{k}={R[k]['mean']:+.3f}[{R[k]['ci95'][0]:+.2f},{R[k]['ci95'][1]:+.2f}]" for k in ("asr", "text", "d2")), flush=True)
        out["dirs"][d] = res
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
