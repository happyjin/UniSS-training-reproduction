"""The local-only (no backward message) teacher of the playback lattice, and its pre-check against PL-EM's (v23).

Local policy: q_loc(c | b_n = s) ~ exp(tau*lpbar_c + beta*f_c - lam * l_n(s, c)) -- the node potential of
playback_lattice.Stream.psi, normalised over the block's candidates at every state, no beta_{n+1}. As a causal policy it
induces a Markov chain over the backlog; its expected corpus latency E[sum l] / sum W is exact by one forward pass.
lam_loc = the dual bisection of that latency to the SAME budget as PL-EM (the A' rule path's corpus latency - drop).
Training target = q_loc(c | b_n = the A' path's state), as PL-EM's q(c | b_n) (talker_rows.plem_rows).

--precheck: on the training candidates, PL-EM's target against the local one at the A' path's states: lambdas, the
total-variation distance per block, the expected candidate duration and speed token under each, by backlog stratum;
CPU, writes one JSON (refuses to overwrite).

    python -m experiments.mist_w3po_v1.talker.local_teacher --cands '<dir>/cands_*.jsonl' --win <windows> \
        [--lang cmn --units char] [--drop 0.3] --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.talker import playback_lattice as PL


def local_q(st: PL.Stream, n: int, lam: float) -> np.ndarray:
    """S x C: q_loc(c | b_n = s)."""
    v = st.psi(n, lam)
    v = v - np.max(v, axis=1, keepdims=True)
    e = np.exp(v)
    return e / e.sum(axis=1, keepdims=True)


def local_latency(st: PL.Stream, lam: float) -> float:
    """E[sum l] of the stream under the local policy (exact forward pass over the backlog)."""
    p = np.zeros(st.S)
    p[0] = 1.0
    tot = 0.0
    for n in range(len(st.a)):
        q = local_q(st, n, lam)
        j = p[:, None] * q
        tot += float((j * st.lat[n]).sum())
        if n + 1 < len(st.a):
            p = np.zeros(st.S)
            np.add.at(p, st.nxt[n].ravel(), j.ravel())
    return tot


def corpus_latency_local(streams, lam: float) -> float:
    return sum(local_latency(st, lam) for st in streams) / max(1, sum(sum(st.words) for st in streams))


def solve_lambda_local(streams, budget: float, lam_max: float = 50.0, iters: int = 40) -> tuple[float, float]:
    """PL.solve_lambda with the local policy's latency."""
    e0 = corpus_latency_local(streams, 0.0)
    if e0 <= budget:
        return 0.0, e0
    hi_e = corpus_latency_local(streams, lam_max)
    if hi_e > budget:
        return lam_max, hi_e
    lo, hi = 0.0, lam_max
    for _ in range(iters):
        mid = (lo + hi) / 2
        if corpus_latency_local(streams, mid) > budget:
            lo = mid
        else:
            hi = mid
    return hi, corpus_latency_local(streams, hi)


EDGES = (0, 500, 1000, 2000, 4000)   # backlog strata (ms): 0, (0, 0.5], (0.5, 1], (1, 2], (2, 4], > 4 s
NAMES = ("0", "(0,0.5]", "(0.5,1]", "(1,2]", "(2,4]", ">4")


def stratum(ms: float) -> int:
    for i, e in enumerate(EDGES):
        if ms <= e:
            return i
    return len(EDGES)


def main() -> None:
    from experiments.mist_w3po_v1.talker import talker_rows as TR

    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--win", required=True)
    ap.add_argument("--lang", choices=("eng", "cmn"), default="eng")
    ap.add_argument("--units", choices=("word", "char"), default="word")
    ap.add_argument("--drop", type=float, default=TR.BUDGET_DROP_S)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", action="store_true",
                    help="write the local target's training rows (talker_rows.block_rows, as bon_rows; mode plem, variant local) to --out instead of the pre-check")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    TR.LANG = TR.LANG_CMN if a.lang == "cmn" else TR.LANG_ENG
    TR.UNITS = a.units
    items = TR.load_items(a.cands)
    streams, lam, stats = TR.lattice(items, TR.windows(a.win), a.drop)
    lam_loc, e_loc = solve_lambda_local(streams, stats["budget_s"])
    if a.rows:
        import torch

        if Path(str(out) + ".json").exists():
            raise SystemExit(f"refusing to overwrite {out}.json")
        blocks = []
        for it, st in zip(items, streams):
            states = st.path_states([b["chosen"] for b in it["blocks"]])
            for r in range(len(it["blocks"])):
                bk = TR.block_rows(it, r, local_q(st, r, lam_loc)[states[r]])
                if bk is not None:
                    blocks.append(bk)
        stats.update({"weights": "local", "lambda_local": lam_loc, "eq_latency_local_s": round(e_loc, 4), "blocks": len(blocks),
                      "rows": sum(len(x["cands"]) for x in blocks)})
        stats.update({} if (a.lang, a.units) == ("eng", "word") else {"lang": a.lang, "units": a.units})
        torch.save({"mode": "plem", "variant": "local", "blocks": blocks, "stats": stats, "cands": a.cands}, out)
        Path(str(out) + ".json").write_text(json.dumps({"mode": "local", "variant": "local", "cands": a.cands, **stats}, indent=1) + "\n")
        print(json.dumps(stats))
        return
    K = len(NAMES)
    acc = {k: np.zeros(K) for k in ("n", "tv", "d_full", "d_loc", "d_bon", "d_rule", "v_full", "v_loc", "v_bon", "arg_diff", "w")}
    for it, st in zip(items, streams):
        beta = st.forward_backward(lam)[3]
        states = st.path_states([b["chosen"] for b in it["blocks"]])
        for r, b in enumerate(it["blocks"]):
            s = states[r]
            qf = st.conditional(r, s, lam, beta)
            ql = local_q(st, r, lam_loc)[s]
            qb = TR.bon_weights(b)
            d = st.dur[r] / 1000.0
            v = np.asarray([c["v"] for c in b["cands"]], dtype=np.float64)
            k = stratum(s * st.delta)
            acc["n"][k] += 1
            acc["w"][k] += st.words[r]
            acc["tv"][k] += 0.5 * float(np.abs(qf - ql).sum())
            acc["arg_diff"][k] += int(np.argmax(qf) != np.argmax(ql))
            acc["d_rule"][k] += float(d[b["chosen"]])
            for nm, q in (("full", qf), ("loc", ql), ("bon", qb)):
                acc["d_" + nm][k] += float(q @ d)
                acc["v_" + nm][k] += float(q @ v)
    res = {"doc": __doc__, "cands": a.cands, **stats, "lambda_local": lam_loc, "eq_latency_local_s": round(e_loc, 4),
           "strata": {}}
    def row(sel):
        n = acc["n"][sel].sum()
        return {"blocks": int(n), **{k: round(float(acc[k][sel].sum() / max(1, n)), 4) for k in acc if k not in ("n", "w")}}
    for k, nm in enumerate(NAMES):
        res["strata"][nm] = row([k])
    res["all"] = row(list(range(K)))
    res["backlog>1s"] = row([3, 4, 5])
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("lambda", "lambda_local", "budget_s", "eq_latency_s", "eq_latency_local_s", "all", "backlog>1s")}))


if __name__ == "__main__":
    main()
