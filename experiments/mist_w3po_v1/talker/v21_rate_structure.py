"""v21 check 1 (paper/gstar_si_v21_revision_plan.zh-CN.md; prereg reports/mist_w3po_v1/v21_rate_checks_prereg.zh-CN.md):
does the playback CRF's preference for faster renderings rise with the backlog, and does that come from the backward
messages?  CPU only, read-only on the PL-EM candidate dumps (train).

Per block n on the A' rule path (state s_n = its backlog on the 80 ms grid):
  full    q(c | s_n) with the backward message (playback_lattice.Stream.conditional, lambda of the budget A' - 0.3 s)
  local   q(c) ~ exp(feat_c - lam_loc * d_c/1000 * (W_n+1)/2): the same potential without beta (the W_n*s term is
          constant over c, so this posterior cannot depend on the backlog); lam_loc = lambda ("same") or bisected so
          that the corpus mean E_q[duration] equals the full posterior's ("matched")
  bon     q(c) ~ exp(feat_c)
Reported by backlog bin: blocks, the rule's own shift (speed - speed_base), P_q(a candidate faster than the rule's
speed), E_q[duration] / the A' path's duration, and the future multiplier
  m_n(s) = -(beta_n(s+1) - beta_n(s)) / (lambda * delta_s * W_n)
(log-value lost per second of extra backlog, in units of the block's own words: 1 = only the block itself waits, as in
the local model; > 1 = later blocks wait too).

    python -m experiments.mist_w3po_v1.talker.v21_rate_structure --cands '<glob>' --win <windows> --out <json> [--units char]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.talker import playback_lattice as PL
from experiments.mist_w3po_v1.talker import talker_rows as TR

BINS = [(0, 0.0), (0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.01)]   # (lo, hi] seconds; first = exactly 0


def bin_of(h: float) -> int:
    if h <= 0:
        return 0
    for k, (lo, hi) in enumerate(BINS[1:], 1):
        if lo < h <= hi:
            return k
    return len(BINS) - 1


def soft(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max())
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--win", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", choices=("word", "char"), default="word")
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    TR.UNITS = a.units
    items = TR.load_items(a.cands)
    W = TR.windows(a.win)
    streams, lam, stats = TR.lattice(items, W)
    rec = []   # per block: h, rule shift, fast mask, dur, feat, W, q_full, mult, chosen dur
    for it, st in zip(items, streams):
        _, _, _, beta = st.forward_backward(lam)
        states = st.path_states([b["chosen"] for b in it["blocks"]])
        for r, b in enumerate(it["blocks"]):
            s = states[r]
            q = st.conditional(r, s, lam, beta)
            s2 = min(s + 1, st.S - 1)
            mult = (-(beta[r][s2] - beta[r][s]) / (lam * st.delta / 1000.0 * st.words[r])) if s2 > s else float("nan")
            v = np.asarray([c["v"] for c in b["cands"]])
            rec.append({"h": s * st.delta / 1000.0, "shift": int(b["speed"] - b["speed_base"]), "fast": v > b["speed"],
                        "dur": st.dur[r] / 1000.0, "feat": st.feat[r], "W": st.words[r], "q": q, "mult": float(mult),
                        "dch": float(st.dur[r][b["chosen"]] / 1000.0), "final": bool(b["final"])})

    def local(lm: float):
        return [soft(x["feat"] - lm * x["dur"] * (x["W"] + 1) / 2.0) for x in rec]

    def mean_dur(qs):
        return float(np.mean([float((q * x["dur"]).sum()) for q, x in zip(qs, rec)]))

    q_full = [x["q"] for x in rec]
    target = mean_dur(q_full)
    lo, hi = 0.0, 50.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if mean_dur(local(mid)) > target:
            lo = mid
        else:
            hi = mid
    lam_m = (lo + hi) / 2
    post = {"full": q_full, "local_same": local(lam), "local_matched": local(lam_m), "bon": local(0.0)}
    out = {"stats": stats, "lambda": lam, "lambda_local_matched": lam_m, "blocks": len(rec),
           "mean_E_dur_s": {k: round(mean_dur(v), 4) for k, v in post.items()},
           "mean_chosen_dur_s": round(float(np.mean([x["dch"] for x in rec])), 4), "bins": []}
    idx = np.asarray([bin_of(x["h"]) for x in rec])
    for k, (lo_, hi_) in enumerate(BINS):
        sel = np.where(idx == k)[0]
        if not len(sel):
            continue
        row = {"backlog_s": "0" if k == 0 else f"({lo_}, {hi_}]", "blocks": int(len(sel)),
               "rule_shift_mean": round(float(np.mean([rec[i]["shift"] for i in sel])), 3),
               "future_multiplier_mean": round(float(np.nanmean([rec[i]["mult"] for i in sel])), 3),
               "future_multiplier_median": round(float(np.nanmedian([rec[i]["mult"] for i in sel])), 3)}
        for name, qs in post.items():
            row[f"p_fast_{name}"] = round(float(np.mean([float(qs[i][rec[i]["fast"]].sum()) for i in sel])), 4)
            row[f"dur_ratio_{name}"] = round(float(np.sum([float((qs[i] * rec[i]["dur"]).sum()) for i in sel])
                                                   / np.sum([rec[i]["dch"] for i in sel])), 4)
        out["bins"].append(row)
    h = np.asarray([x["h"] for x in rec])
    for name, qs in post.items():   # slope of P(fast) on backlog (per second), least squares over blocks
        y = np.asarray([float(q[x["fast"]].sum()) for q, x in zip(qs, rec)])
        out[f"slope_p_fast_per_s_{name}"] = round(float(np.polyfit(h, y, 1)[0]), 5)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
