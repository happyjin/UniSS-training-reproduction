"""v21 check 2 analysis (prereg reports/mist_w3po_v1/v21_rate_checks_prereg.zh-CN.md §2.3-§2.4): v11_factorial_analysis
(its numbers and paired tests, unchanged) on the rows R1 __rlt1c, R2 __rlc1s2, R4 __rlplemk1 and the backlog-blind rows
F2/F3/F4 __rlc1q0s<N>. CPU, read-only; writes one new JSON (refuses to overwrite).

  N*       per direction, the F row whose dev speaking rate (units per second of speech, two seeds) is nearest R2's.
  primary  R2 - F(N*): tcpASR-BLEU (asr_all) and EndOffset on ami / ali / en, Holm over the 6 tests.
  strata   descriptive: the blocks (identical text in every row) grouped by the backlog they meet in F(N*) when written
           (0, (0, 2] s, > 2 s; from the blocks' write times and code counts), and their mean write-to-end-of-playback
           time (queue wait + own duration) in F(N*), R2 and R4; mean of the two seeds.

    python -m experiments.mist_w3po_v1.evaluation.v21_rate_analysis --out <new json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.evaluation import v11_factorial_analysis as FA

ROWS = {"R1": "__rlt1c", "R2": "__rlc1s2", "R4": "__rlplemk1", "F2": "__rlc1q0s2", "F3": "__rlc1q0s3", "F4": "__rlc1q0s4"}
FS = ("F2", "F3", "F4")
DEV_OF = {"ami": "devz", "ali": "devz", "en": "deve"}
STRATA = (("0", lambda q: q <= 0), ("(0, 2]", lambda q: (q > 0) & (q <= 2)), ("> 2", lambda q: q > 2))


def block_times(run: str):
    """id -> list of (backlog when written s, write-to-end s) per block, FIFO on the stream's own queue."""
    out = {}
    f = FA.SPD / run / "talker/results.jsonl"
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r.get("error"):
            continue
        end, rows = 0.0, []
        for b in r.get("blocks") or []:
            n = len(b["codes"]) if isinstance(b["codes"], list) else int(b["codes"])
            q = max(0.0, end - b["write_ms"])
            end = max(b["write_ms"], end) + n * 20
            rows.append((q / 1000.0, (end - b["write_ms"]) / 1000.0))
        out[r["id"]] = rows
    return out


def strata(s: str, ctrl: str) -> dict:
    res = {}
    T = {row: [block_times(n) for n in FA.runs(s, ROWS[row])] for row in (ctrl, "R2", "R4")}
    for k in (0, 1):
        ids = sorted(set(T[ctrl][k]) & set(T["R2"][k]) & set(T["R4"][k]))
        ids = [i for i in ids if len(T[ctrl][k][i]) == len(T["R2"][k][i]) == len(T["R4"][k][i])]
        q = np.asarray([x[0] for i in ids for x in T[ctrl][k][i]])
        for name, sel in STRATA:
            m = sel(q)
            d = res.setdefault(name, {"blocks": [], ctrl: [], "R2": [], "R4": []})
            d["blocks"].append(int(m.sum()))
            for row in (ctrl, "R2", "R4"):
                v = np.asarray([x[1] for i in ids for x in T[row][k][i]])
                d[row].append(float(v[m].mean()) if m.any() else float("nan"))
    return {name: {"blocks": int(np.mean(d["blocks"])), **{row: round(float(np.mean(d[row])), 4) for row in (ctrl, "R2", "R4")}}
            for name, d in res.items()}


def main() -> None:
    global FS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fs", nargs="+", default=list(FS), help="the backlog-blind rows to use (a preliminary run: F3 only)")
    a = ap.parse_args()
    FS = tuple(a.fs)
    for f in set(("F2", "F3", "F4")) - set(FS):
        ROWS.pop(f)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    FA.CONTRASTS = tuple(("R2", f) for f in FS) + tuple((f, "R1") for f in FS) + tuple(("R4", f) for f in FS) + (("R4", "R2"),)
    rng = np.random.default_rng(20261114)
    res = {"doc": __doc__, "rows": ROWS, "sets": {}}
    for s in ("devz", "deve", "ami", "ali", "en"):
        res["sets"][s] = FA.analyse_set(s, ROWS, rng)
    nstar = {}
    for d in ("devz", "deve"):
        rr = res["sets"][d]["rows"]
        nstar[d] = min(FS, key=lambda f: abs(rr[f]["rate"] - rr["R2"]["rate"]))
    res["n_star"] = nstar
    tests = {}
    for s in ("ami", "ali", "en"):
        f = nstar[DEV_OF[s]]
        P = res["sets"][s]["paired"][f"R2-{f}"]
        for m in ("asr_all", "endoff"):
            t = dict(P[m])
            t["p"] = t.get("p", t.get("p_signflip"))
            tests[f"{s}:{m}:R2-{f}"] = t
        res["sets"][s]["strata_by_ctrl_backlog"] = strata(s, f)
    FA.holm(tests)
    res["primary_holm"] = tests
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
