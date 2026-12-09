"""Backlog-grid sensitivity of PL-EM's training target (v23; CPU). For Delta in --deltas (ms; cap 8 s), on the training
candidates: lambda at the same budget (the A' rule path's latency on that grid - drop), the share of blocks whose A'
state sits at the cap, the posterior mass at the cap, the A' path's latency on the grid against the exact (ungridded)
one, and the target q(c | b_n = the A' state) against the Delta = 80 ms target (total variation, expected duration).
Writes one JSON (refuses to overwrite).

    python -m experiments.mist_w3po_v1.talker.grid_sensitivity --cands '<glob>' --win <windows> [--lang cmn --units char] --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.talker import playback_lattice as PL
from experiments.mist_w3po_v1.talker import talker_rows as TR


def exact_latency(st: PL.Stream, path: list[int]) -> float:
    """the path's sum of l_n with the real-valued backlog (no grid, no cap)."""
    b, tot = 0.0, 0.0
    for n, c in enumerate(path):
        W, d = st.words[n], float(st.dur[n][c])
        tot += W * b / 1000.0 + d / 1000.0 * (W + 1) / 2.0
        if n + 1 < len(st.a):
            b = max(0.0, st.a[n] + b + d - st.a[n + 1])
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--win", required=True)
    ap.add_argument("--lang", choices=("eng", "cmn"), default="eng")
    ap.add_argument("--units", choices=("word", "char"), default="word")
    ap.add_argument("--deltas", default="80,40,160")
    ap.add_argument("--drop", type=float, default=TR.BUDGET_DROP_S)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    TR.LANG = TR.LANG_CMN if a.lang == "cmn" else TR.LANG_ENG
    TR.UNITS = a.units
    items = TR.load_items(a.cands)
    W = TR.windows(a.win)
    res, ref = {"doc": __doc__, "cands": a.cands, "grids": {}}, None
    for delta in [int(x) for x in a.deltas.split(",")]:
        streams = []
        for it in items:
            w = W[it["id"].split("__S")[0]]
            bl = it["blocks"]
            streams.append(PL.Stream([TR.availability(w, b["write_ms"]) for b in bl],
                                     [[len(c["codes"]) * 20 for c in b["cands"]] for b in bl],
                                     [[TR.feat(c) for c in b["cands"]] for b in bl],
                                     [TR.n_units(b["text"]) for b in bl], delta=delta))
        words = sum(sum(st.words) for st in streams)
        paths = [[b["chosen"] for b in it["blocks"]] for it in items]
        a_lat = sum(st.path_latency(p) for st, p in zip(streams, paths)) / words
        a_exact = sum(exact_latency(st, p) for st, p in zip(streams, paths)) / words
        lam, e = PL.solve_lambda(streams, a_lat - a.drop)
        tgt, n, cap_path, cap_mass, dsum = [], 0, 0, 0.0, 0.0
        for st, p in zip(streams, paths):
            _, marg, _, beta = st.forward_backward(lam)
            states = st.path_states(p)
            for r, s in enumerate(states):
                q = st.conditional(r, s, lam, beta)
                tgt.append(q)
                n += 1
                cap_path += int(s == st.S - 1)
                cap_mass += float(marg[r][st.S - 1].sum())
                dsum += float(q @ st.dur[r]) / 1000.0
        g = {"lambda": lam, "aprule_latency_grid_s": round(a_lat, 4), "aprule_latency_exact_s": round(a_exact, 4),
             "grid_minus_exact_s": round(a_lat - a_exact, 4), "budget_s": round(a_lat - a.drop, 4), "eq_latency_s": round(e, 4),
             "blocks": n, "aprule_state_at_cap": round(cap_path / n, 5), "posterior_mass_at_cap": round(cap_mass / n, 5),
             "target_mean_dur_s": round(dsum / n, 4)}
        if ref is None:
            ref = tgt
        else:
            tv = [0.5 * float(np.abs(x - y).sum()) for x, y in zip(tgt, ref)]
            g.update({"tv_to_first_mean": round(float(np.mean(tv)), 4), "tv_to_first_p95": round(float(np.quantile(tv, 0.95)), 4),
                      "argmax_differs": round(float(np.mean([int(np.argmax(x) != np.argmax(y)) for x, y in zip(tgt, ref)])), 4)})
        res["grids"][str(delta)] = g
        print(delta, json.dumps(g), flush=True)
    out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
