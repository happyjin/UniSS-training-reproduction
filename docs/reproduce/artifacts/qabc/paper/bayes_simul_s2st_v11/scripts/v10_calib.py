"""v10, review M1/M6: the adapter's posterior on the reads a policy actually makes (si_qabc_rules --dump --label).

For every read of a dump: the draft units, the hazard h(u) at each unit a token starts (units that begin inside a token
cannot be preceded by the marker and are left out as decisions), pi(u), the threshold tau(q) and the whole-sentence
continuation of the same adapted Thinker (full_units); optionally the frozen Thinker's continuation for the same read
(si_qabc_rules label, --frozen <dir of label files>). S = lcp(draft, continuation). Reported per direction:
  calibration   NLL, Brier, ECE (15 equal-width bins) and AUC of rho(u) = 1 - h(u) for the survival of unit u+1 given
                units 1..u survive (the quantity Theorem 1 thresholds), against adapted and against frozen labels
  labels        how often the adapted and frozen continuations give different S
  pi            quantiles of pi(u) at the decisions, and of the gap sigma(b - log pi) - tau between the threshold greedy
                decoding applies (Proposition 5) and the one the rule asks for; the share of units with
                tau < rho <= sigma(b - log pi) (committed by seq, withheld by p5)
  actions       per read, each rule's commit length a (p5 replay, seq, seqb, glob) and its realised loss under the true S,
                L(a) = 1[a > S] + sum_{u=a}^{K-1} w_u 1[u < S] (Appendix A's loss / C_err), under the read-uniform delay
                (w_u = 1 - tau(q)) and under the within-block one (w_u = 1 - tau(q + r u)); the regret against the oracle
                action a = S; how often seq and glob differ
  platt         with --fit <out.json>: a Platt recalibration logit h' = alpha logit h + beta fitted by maximum likelihood on the
                sentences of the first half (by a hash of the id), and its NLL/ECE on the other half
Writes generated/v10_calib_<tag>.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_calib.py <tag> <dump dir> [--glob 'blocks_*_qrp5*'] \
        [--frozen <label dir>] [--fit <recal.json>] [--rate-en2zh 0.191 --rate-zh2en 0.339 --b0 1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from experiments.uniss_qwen3_omni_v1.evaluation.si_qabc_rules import tau_of  # noqa: E402

GEN = HERE.parent / "generated"


def lcp(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def half(i):
    return int(hashlib.md5(i.encode()).hexdigest(), 16) % 2


def metrics(p, y):
    p, y = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(y, float)
    if not len(p):
        return None
    nll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    brier = float(((p - y) ** 2).mean())
    bins = np.minimum((p * 15).astype(int), 14)
    ece = float(sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(15) if (bins == b).any()))
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) and len(neg):
        order = np.argsort(np.concatenate([pos, neg]))
        ranks = np.empty(len(order))
        ranks[order] = np.arange(1, len(order) + 1)
        auc = float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    else:
        auc = None
    return {"n": int(len(p)), "nll": nll, "brier": brier, "ece": ece, "auc": auc, "base_rate": float(y.mean())}


def decisions(rec, S):
    """(unit index, rho, label) for the decisions that matter: units 0..min(S, K-1) that a token starts."""
    out = []
    for u in range(min(S + 1, len(rec["h"]))):
        if rec["h"][u] > 0:
            out.append((u, 1 - rec["h"][u], int(u < S)))
    return out


def platt_fit(x, y):
    """Maximum-likelihood logistic regression of the stop event on logit h (Newton, 2 parameters)."""
    x, y = np.asarray(x), np.asarray(y, float)
    w = np.zeros(2)
    X = np.stack([x, np.ones_like(x)], 1)
    for _ in range(50):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), float(w[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("dump_dir")
    ap.add_argument("--glob", default="blocks_*_qrp5*.jsonl")
    ap.add_argument("--frozen", default="")
    ap.add_argument("--fit", default="")
    ap.add_argument("--b0", type=float, default=1.0)
    ap.add_argument("--rate-en2zh", type=float, default=0.191)
    ap.add_argument("--rate-zh2en", type=float, default=0.339)
    a = ap.parse_args()
    tau0 = 1 / (1 + math.exp(-a.b0))
    rate = {"en2zh": a.rate_en2zh, "zh2en": a.rate_zh2en}
    out, recal = {}, {}
    for d in ("en2zh", "zh2en"):
        files = sorted(f for f in Path(a.dump_dir).glob(a.glob) if f"_{d}_" in f.name)
        rows = {"adapted": ([], []), "frozen": ([], [])}
        fit = {0: ([], []), 1: ([], [])}
        pis, gaps, flips, n_dec = [], [], 0, 0
        act = {}
        differ = reads = disagree = both = 0
        for f in files:
            w = float(re.search(r"_w([\d.]+)_", f.name).group(1))
            frozen = {}
            if a.frozen and (Path(a.frozen) / f.name).exists():
                frozen = {(r["id"], r["t"]): r["full_units"] for r in map(json.loads, open(Path(a.frozen) / f.name, encoding="utf-8"))}
            for rec in map(json.loads, open(f, encoding="utf-8")):
                if "full_units" not in rec:
                    continue
                reads += 1
                K = len(rec["draft_units"])
                S = lcp(rec["draft_units"], rec["full_units"])
                for u, rho, y in decisions(rec, S):
                    rows["adapted"][0].append(rho)
                    rows["adapted"][1].append(y)
                    h = 1 - rho
                    fit[half(rec["id"])][0].append(math.log(h / (1 - h)) if 0 < h < 1 else (-20 if h <= 0 else 20))
                    fit[half(rec["id"])][1].append(1 - y)
                key = (rec["id"], rec["t"])
                if key in frozen:
                    Sf = lcp(rec["draft_units"], frozen[key])
                    both += 1
                    disagree += Sf != S
                    for u, rho, y in decisions(rec, Sf):
                        rows["frozen"][0].append(rho)
                        rows["frozen"][1].append(y)
                tau = rec["tau"]
                b = math.log(tau / (1 - tau))
                for u in range(K):
                    if rec["h"][u] <= 0:
                        continue
                    n_dec += 1
                    pi = rec["pi"][u]
                    pis.append(pi)
                    eff = 1 / (1 + math.exp(-(b - math.log(max(pi, 1e-9)))))
                    gaps.append(eff - tau)
                    rho = 1 - rec["h"][u]
                    flips += tau < rho <= eff
                rho = [1 - x for x in rec["h"]]
                q = rec["q_s"]
                taus = {"seq": [tau] * K, "seqb": [tau_of(tau0, w, q + rate[d] * u) for u in range(K)]}
                choice = {"p5": rec["keep"] if "qrp5" in f.name else None}
                for r in ("seq", "seqb"):
                    k = 0
                    while k < K and rho[k] > taus[r][k]:
                        k += 1
                    choice[r] = k
                surv = np.concatenate([[1.0], np.cumprod(rho)])
                tail = np.concatenate([np.cumsum(surv[:K][::-1])[::-1], [0.0]])
                choice["glob"] = int(np.argmin(1 - surv + (1 - tau) * tail))
                differ += choice["seq"] != choice["glob"]
                for r, k in choice.items():
                    if k is None:
                        continue
                    for lossname, ws in (("uniform", taus["seq"]), ("block", taus["seqb"])):
                        act.setdefault(f"{r}|{lossname}", []).append(float(k > S) + sum(1 - ws[u] for u in range(k, K) if u < S))
        res = {"reads": reads, "calibration": {lab: metrics(*v) for lab, v in rows.items() if v[0]},
               "label_disagreement": disagree / both if both else None, "label_pairs": both,
               "pi": {"n": len(pis), "q10": float(np.percentile(pis, 10)) if pis else None,
                      "median": float(np.median(pis)) if pis else None, "share_pi_1": float(np.mean(np.array(pis) > 0.999)) if pis else None},
               "gap": {"mean": float(np.mean(gaps)) if gaps else None, "q90": float(np.percentile(gaps, 90)) if gaps else None},
               "withheld_by_p5_only": flips / max(n_dec, 1),
               "actions": {r: {"reads": len(v), "loss": float(np.mean(v))} for r, v in act.items() if v},
               "seq_glob_differ": differ / max(reads, 1)}
        if a.fit and fit[0][0]:
            al, be = platt_fit(*fit[0])
            recal[d] = [al, be]
            x1, y1 = np.asarray(fit[1][0]), np.asarray(fit[1][1])
            p_raw = 1 / (1 + np.exp(-x1))
            p_cal = 1 / (1 + np.exp(-(al * x1 + be)))
            res["platt"] = {"alpha": al, "beta": be, "fit_rows": len(fit[0][0]),
                            "heldout_raw": metrics(1 - p_raw, 1 - y1), "heldout_recal": metrics(1 - p_cal, 1 - y1)}
        out[d] = res
        print(d, json.dumps({k: v for k, v in res.items()}, default=float)[:1500], flush=True)
    (GEN / f"v10_calib_{a.tag}.json").write_text(json.dumps(out, indent=1))
    if a.fit:
        if Path(a.fit).exists():
            raise SystemExit(f"拒绝覆盖已有输出: {a.fit}")
        Path(a.fit).write_text(json.dumps(recal))


if __name__ == "__main__":
    main()
