"""v21 check 1b (prereg reports/mist_w3po_v1/v21_rate_checks_prereg.zh-CN.md §1b): the rate the playback CRF chooses
at each backlog, on candidates sampled at the block pace + {0,2,4,6,8} steps (v21_widecands_orch.py). CPU, read-only.

Per lambda: forward-backward marginals mu_n(h, c); E[o | h] = sum_n sum_c mu_n(h, c) o_c / sum_n sum_c mu_n(h, c) on the
80 ms backlog grid, where o_c is the candidate's rate offset over the block pace. Controls with the same per-state
block mass (sum_c mu_n(h, c)): local = q_n(c) ~ exp(feat_c - lam * d_c/1000 * (W_n+1)/2) (no backward message; cannot
depend on h for a given block), bon = q_n(c) ~ exp(feat_c). Weighted least squares of E[o | h] on h in [0, 2] s
(weights = mass) -> intercept, slope (steps per second); plateau = the mass-weighted mean over h > 2 s. Also the
Viterbi path's offsets regressed on its backlogs. The rule of the paper: o = 2 + min(6, round(3 h)) for h >= 0.5 s.

    python -m experiments.mist_w3po_v1.talker.v21_wide_rate --cands '<glob>' --win <windows> --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.talker import talker_rows as TR

LAMS = (0.25, 0.49717123852133227, 1.0)
EDGES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.01]


def soft(v):
    e = np.exp(v - v.max())
    return e / e.sum()


def wls(h, y, w):
    A = np.stack([np.ones_like(h), h], 1) * np.sqrt(w)[:, None]
    c, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
    return float(c[0]), float(c[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--win", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    items = TR.load_items(a.cands)
    W = TR.windows(a.win)
    streams = [TR.stream_of(it, W[it["id"].split("__S")[0]]) for it in items]
    offs = [[np.asarray([c["o"] for c in b["cands"]], dtype=np.float64) for b in it["blocks"]] for it in items]
    S = streams[0].S
    hgrid = np.arange(S) * streams[0].delta / 1000.0
    out = {"items": len(items), "blocks": sum(len(it["blocks"]) for it in items),
           "cands_per_block": float(np.mean([len(o) for x in offs for o in x])),
           "rule": "o = 2 + min(6, round(3 h)) for h >= 0.5 s, else 2", "lambdas": {}}
    for lam in LAMS:
        mass = np.zeros(S)
        num = {k: np.zeros(S) for k in ("full", "local", "bon")}
        dur = {k: 0.0 for k in num}
        vh, vo = [], []
        for st, of in zip(streams, offs):
            _, marg, _, _ = st.forward_backward(lam)
            for n, mu in enumerate(marg):
                m = mu.sum(1)
                mass += m
                num["full"] += mu @ of[n]
                ql = soft(st.feat[n] - lam * st.dur[n] / 1000.0 * (st.words[n] + 1) / 2.0)
                qb = soft(st.feat[n])
                num["local"] += m * float(ql @ of[n])
                num["bon"] += m * float(qb @ of[n])
                dur["full"] += float((mu.sum(0) * st.dur[n]).sum()) / 1000.0
                dur["local"] += float(ql @ st.dur[n]) / 1000.0
                dur["bon"] += float(qb @ st.dur[n]) / 1000.0
            path = st.viterbi(lam)
            vh += [s * st.delta / 1000.0 for s in st.path_states(path)]
            vo += [float(of[n][c]) for n, c in enumerate(path)]
        res = {"mean_dur_s": {k: round(v / out["blocks"], 4) for k, v in dur.items()},
               "mass_frac_h0": round(float(mass[0] / mass.sum()), 4),
               "mass_frac_h_gt_2": round(float(mass[hgrid > 2].sum() / mass.sum()), 4)}
        ok = mass > 1e-9
        for k, v in num.items():
            e = np.where(ok, v / np.maximum(mass, 1e-300), np.nan)
            lo = ok & (hgrid <= 2.0)
            i0, sl = wls(hgrid[lo], e[lo], mass[lo])
            hi = ok & (hgrid > 2.0)
            res[k] = {"intercept": round(i0, 3), "slope_steps_per_s": round(sl, 3),
                      "plateau_h_gt_2": round(float((v[hi].sum()) / max(mass[hi].sum(), 1e-300)), 3),
                      "mean_offset": round(float(v.sum() / mass.sum()), 3),
                      "by_bin": [{"h": f"[{EDGES[j]}, {EDGES[j + 1]})",
                                  "mass": round(float(mass[(hgrid >= EDGES[j]) & (hgrid < EDGES[j + 1])].sum()), 1),
                                  "E_offset": round(float(v[(hgrid >= EDGES[j]) & (hgrid < EDGES[j + 1])].sum()
                                                          / max(mass[(hgrid >= EDGES[j]) & (hgrid < EDGES[j + 1])].sum(), 1e-300)), 3)}
                                 for j in range(len(EDGES) - 1)]}
        vh, vo = np.asarray(vh), np.asarray(vo)
        lo = vh <= 2.0
        i0, sl = wls(vh[lo], vo[lo], np.ones(int(lo.sum())))
        res["viterbi"] = {"intercept": round(i0, 3), "slope_steps_per_s": round(sl, 3),
                          "plateau_h_gt_2": round(float(vo[~lo].mean()), 3) if (~lo).any() else None,
                          "mean_offset": round(float(vo.mean()), 3), "frac_h0": round(float((vh == 0).mean()), 4),
                          "by_bin": [{"h": f"[{EDGES[j]}, {EDGES[j + 1]})", "blocks": int(((vh >= EDGES[j]) & (vh < EDGES[j + 1])).sum()),
                                      "mean_offset": (round(float(vo[(vh >= EDGES[j]) & (vh < EDGES[j + 1])].mean()), 3)
                                                      if ((vh >= EDGES[j]) & (vh < EDGES[j + 1])).any() else None)}
                                     for j in range(len(EDGES) - 1)]}
        out["lambdas"][f"{lam:.3f}"] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
