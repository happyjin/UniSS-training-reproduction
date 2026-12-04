"""v21 budget sweep analysis (prereg reports/mist_w3po_v1/v21_budget_sweep_prereg.zh-CN.md §4-§5). CPU, read-only;
writes one new JSON (refuses to overwrite).

Rows (all one sample, no scorer): PA Talker trained at drop 0.1 / 0.2 / 0.3 / 0.4 below A' (B01, B02, R4 = the paper's
PA one sample, B04); controls R2 (backlog rule) and F2 / F3 / F4 (backlog-blind pace + N), base T1c.
  primary  adjacent budgets B02-B01, R4-B02, B04-R4: EndOffset on ami / ali / en, paired by meeting (exact sign flip),
           Holm over the 9 tests.  Verdict per §5.
  also     the same contrasts for tcpASR-BLEU and LAAL (descriptive), B01-R4 quality cost, and per set the Spearman
           correlation between the training posterior's expected latency (budget, s) and the test EndOffset (4 points).

    python -m experiments.mist_w3po_v1.evaluation.v21_budget_analysis --out <new json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.evaluation import v11_factorial_analysis as FA

ROWS = {"R2": "__rlc1s2", "F2": "__rlc1q0s2", "F3": "__rlc1q0s3", "F4": "__rlc1q0s4",
        "B01": "__rlplemk1b01", "B02": "__rlplemk1b02", "R4": "__rlplemk1", "B04": "__rlplemk1b04"}
PA = ("B01", "B02", "R4", "B04")
DROP = {"B01": 0.1, "B02": 0.2, "R4": 0.3, "B04": 0.4}
ADJ = (("B02", "B01"), ("R4", "B02"), ("B04", "R4"))
RB = Path("eval_outputs/mist_w3po_v1/talker_crf/rows_budget")
BUDGET0 = {"zh2en": 2.2482, "en2zh": 1.9208}   # A' path latency (s): budget = BUDGET0 - drop


def spearman(x, y) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    FA.CONTRASTS = ADJ + (("B01", "R4"), ("R4", "R2"), ("R4", "F3"))
    rng = np.random.default_rng(20261204)
    res = {"doc": __doc__, "rows": ROWS, "sets": {}}
    for s in ("devz", "deve", "ami", "ali", "en"):
        res["sets"][s] = FA.analyse_set(s, ROWS, rng)
    tests = {}
    for s in ("ami", "ali", "en"):
        for c, r in ADJ:
            t = dict(res["sets"][s]["paired"][f"{c}-{r}"]["endoff"])
            t["p"] = t.get("p", t.get("p_signflip"))
            tests[f"{s}:endoff:{c}-{r}"] = t
        d = "en2zh" if s == "en" else "zh2en"
        rr = res["sets"][s]["rows"]
        bud = [BUDGET0[d] - DROP[k] for k in PA]
        eo = [rr[k].get("endoff", float("nan")) for k in PA]
        res["sets"][s]["spearman_budget_endoff"] = round(spearman(bud, eo), 3)
        res["sets"][s]["curve"] = {k: {"endoff": rr[k].get("endoff"), "asr_all": rr[k].get("asr_all"),
                                        "rate": rr[k].get("rate")} for k in ROWS}
    FA.holm(tests)
    res["primary_holm"] = tests
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
