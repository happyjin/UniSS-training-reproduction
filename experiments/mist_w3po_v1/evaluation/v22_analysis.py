"""v22 CRF evidence analysis (prereg reports/mist_w3po_v1/v22_crf_evidence_prereg.zh-CN.md). CPU, read-only; writes
one new JSON (refuses to overwrite).

  --stage dev    experiment 2's dev choice: C1 (__rlplemcrf) / C2 (__rlplemcrf2) against R5 on devz, deve; prints
                 CHOSEN=<variant or none> as the last line.
  --stage test   experiments 1-3 on ami / ali / en (--crf <variant> = the dev winner, or none).

    python -m experiments.mist_w3po_v1.evaluation.v22_analysis --stage dev|test [--crf plemcrf|plemcrf2|none] --out <new json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.evaluation import v11_factorial_analysis as FA

FS = ("F2", "F3", "F4", "F6", "F8", "F10")
PA = ("B01", "B02", "R4", "B04")
BASE = {"R2": "__rlc1s2", "R3p": "__rlc1b1s8", "R4": "__rlplemk1", "R5": "__rlplem", "B01": "__rlplemk1b01",
        "B02": "__rlplemk1b02", "B04": "__rlplemk1b04", **{f: f"__rlc1q0s{f[1:]}" for f in FS}}


def pv(t: dict) -> dict:
    t = dict(t)
    t["p"] = t.get("p", t.get("p_signflip"))
    return t


def dev(out: Path, rng) -> None:
    rows = {"R5": "__rlplem", "C1": "__rlplemcrf", "C2": "__rlplemcrf2"}
    FA.CONTRASTS = (("C1", "R5"), ("C2", "R5"))
    res = {"doc": __doc__, "rows": rows, "sets": {s: FA.analyse_set(s, rows, rng) for s in ("devz", "deve")}}
    cand = {}
    for c in ("C1", "C2"):
        ok, rel, lower = True, [], False
        for s in ("devz", "deve"):
            P = res["sets"][s]["paired"].get(f"{c}-R5", {})
            rr = res["sets"][s]["rows"]
            if "asr_all" not in P or "endoff" not in rr.get(c, {}) or "endoff" not in rr.get("R5", {}):
                ok = False
                continue
            if P["asr_all"]["diff"] < 0 and P["asr_all"]["p"] < 0.05:
                ok = False
            rel.append(rr[c]["endoff"] / rr["R5"]["endoff"] - 1)
            lower = lower or rr[c]["endoff"] < rr["R5"]["endoff"]
        cand[c] = {"eligible": ok and len(rel) == 2, "endoff_rel_mean": float(np.mean(rel)) if rel else None, "lower_somewhere": lower}
    el = [c for c in cand if cand[c]["eligible"] and cand[c]["lower_somewhere"]]
    win = min(el, key=lambda c: cand[c]["endoff_rel_mean"]) if el else None
    res["choice"] = {"candidates": cand, "winner": {"C1": "plemcrf", "C2": "plemcrf2", None: "none"}[win]}
    json.dump(res, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res["choice"]))
    print(f"CHOSEN={res['choice']['winner']}")


LOCAL = False    # --local: v23, the row LOC (Talker of the local-only teacher) on every set; use with --bon-en
BON_EN = False   # --bon-en: experiment 3b, the En->Zh quality-only Talker row (en BON) is there


def test(out: Path, crf: str, rng) -> None:
    rows = dict(BASE)
    con = [("R4", f) for f in FS] + [(p, f) for p in PA if p != "R4" for f in FS] + [("R4", "R2"), ("R5", "R3p")]
    if crf != "none":
        rows["CS"] = f"__rl{crf}"
        con += [("CS", "R5"), ("CS", "R3p"), ("CS", "R4")]
    res = {"doc": __doc__, "crf": crf, "sets": {}}
    t1, t2, t3 = {}, {}, {}
    for s in ("ami", "ali", "en"):
        rs = dict(rows)
        FA.CONTRASTS = tuple(con)
        if s != "en" or BON_EN:
            rs["BON"] = "__rlbonk1"
            FA.CONTRASTS = tuple(con) + (("R4", "BON"), ("BON", "R2"))
        if LOCAL:
            rs["LOC"] = "__rllocalk1"
            FA.CONTRASTS = tuple(FA.CONTRASTS) + (("R4", "LOC"), ("LOC", "BON"), ("LOC", "R2"))
        R = res["sets"][s] = FA.analyse_set(s, rs, rng)
        rr = R["rows"]
        fs = sorted([f for f in FS if "endoff" in rr.get(f, {})], key=lambda f: -rr[f]["endoff"])   # slow -> fast
        R["curve"] = {k: {m: rr[k].get(m) for m in ("endoff", "asr_all", "rate", "laal_spread")} for k in rs if k in rr}
        R["brackets"] = {}
        for p in PA:
            e = rr[p]["endoff"]
            slower = [f for f in fs if rr[f]["endoff"] >= e]
            faster = [f for f in fs if rr[f]["endoff"] <= e]
            br = ([slower[-1]] if slower else []) + ([faster[0]] if faster else [])
            interp = None
            if slower and faster and slower[-1] != faster[0]:
                a, b = slower[-1], faster[0]
                w = (rr[a]["endoff"] - e) / (rr[a]["endoff"] - rr[b]["endoff"])
                interp = round(rr[a]["asr_all"] + w * (rr[b]["asr_all"] - rr[a]["asr_all"]), 3)
            R["brackets"][p] = {"neighbours": br, "covered": bool(slower and faster), "f_bleu_at_same_endoff": interp,
                                "bleu": rr[p]["asr_all"], "tests": {f: R["paired"][f"{p}-{f}"]["asr_all"] for f in br}}
            if p == "R4":
                for f in br:
                    t1[f"{s}:asr_all:R4-{f}"] = pv(R["paired"][f"R4-{f}"]["asr_all"])
        if crf != "none":
            for m in ("endoff", "asr_all"):
                t2[f"{s}:{m}:CS-R5"] = pv(R["paired"]["CS-R5"][m])
        if s != "en" or BON_EN:
            for m in ("endoff", "asr_all"):
                t3[f"{s}:{m}:R4-BON"] = pv(R["paired"]["R4-BON"][m])
    for t in (t1, t2, t3):
        if t:
            FA.holm(t)
    res["exp1_holm"], res["exp2_holm"], res["exp3_holm"] = t1, t2, t3
    json.dump(res, open(out, "x", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "test"), required=True)
    ap.add_argument("--crf", default="none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bon-en", action="store_true")
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    global BON_EN, LOCAL
    BON_EN = a.bon_en
    LOCAL = a.local
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rng = np.random.default_rng(20261205)
    dev(out, rng) if a.stage == "dev" else test(out, a.crf, rng)


if __name__ == "__main__":
    main()
