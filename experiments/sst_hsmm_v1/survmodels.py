"""change 69-B: supervised survival models on the SAME per-position evidence as the HSMM (numpy online scoring + shared features).
A position's history = list of observations o = (a, v, sq, qN) (hsmm_commit2 categories, NA = a 2 / v 2 / sq 4 / qN 3) and inputs
u = hsmm_joint.inputs_vec (r, vad, age/10, t/10, zh). posterior(model, seq, inps) = P(prefix survives) at the LAST observation.
  lr   logistic regression on onehot(o_t) + u_t                                   (20 features)
  mlp  32-unit tanh MLP on onehot(o_t) + u_t + history summary of o_1..o_t         (26 features)
  gru  32-unit GRU over [onehot(o_k) + u_k], k = 1..t, linear read-out at step t
Params files (written by v2fit.py): {"kind": ..., "model": {...}, "dirs": {d: {"params": <h14 params>}}} (dirs only for loading)."""
from __future__ import annotations

import math

import numpy as np

NCAT = (3, 3, 5, 4)          # a, v, sq, qN including NA
NOBS = sum(NCAT)             # 15
OFF = (0, 3, 6, 11)


def onehot(o):
    x = np.zeros(NOBS)
    for j, c in enumerate(o):
        x[OFF[j] + int(c)] = 1.0
    return x


def hist_feats(seq):
    """6 summary features of o_1..o_t: shares of a == 1 (among a != NA), v == 1, sq >= 1 (among sq != NA), qN == 0, trailing
    run of a == 1 (/10), length (/10); 0.5 for an empty share."""
    def share(vals, ok, good):
        v = [x for x in vals if ok(x)]
        return sum(good(x) for x in v) / len(v) if v else 0.5
    a = [o[0] for o in seq]; v = [o[1] for o in seq]; s = [o[2] for o in seq]; q = [o[3] for o in seq]
    run = 0
    for x in reversed(a):
        if x == 1:
            run += 1
        else:
            break
    return np.array([share(a, lambda x: x != 2, lambda x: x == 1), share(v, lambda x: x != 2, lambda x: x == 1),
                     share(s, lambda x: x != 4, lambda x: x >= 1), share(q, lambda x: x != 3, lambda x: x == 0),
                     min(run, 15) / 10.0, min(len(seq), 15) / 10.0])


def feats(kind, seq, inps, j):
    """feature vector of step j (0-based) for lr / mlp"""
    x = np.concatenate([onehot(seq[j]), np.asarray(inps[j], float)])
    if kind == "mlp":
        x = np.concatenate([x, hist_feats(seq[: j + 1])])
    return x


def _sig(z):
    return 1.0 / (1.0 + math.exp(-z)) if z > -30 else 0.0


def load(d):
    m = {k: np.asarray(v, float) if isinstance(v, list) else v for k, v in d["model"].items()}
    m["kind"] = d["kind"]
    return m


def posterior(m, seq, inps):
    if not seq:
        return 0.0
    k = m["kind"]
    if k in ("lr", "mlp"):
        x = feats(k, seq, inps, len(seq) - 1)
        if k == "lr":
            return _sig(float(m["w"] @ x + m["b"]))
        h = np.tanh(m["w1"] @ x + m["b1"])
        return _sig(float(m["w2"] @ h + m["b2"]))
    if k == "gru":
        H = m["whh"].shape[1]
        h = np.zeros(H)
        for o, u in zip(seq, inps):
            x = np.concatenate([onehot(o), np.asarray(u, float)])
            gi = m["wih"] @ x + m["bih"]
            gh = m["whh"] @ h + m["bhh"]
            r = 1.0 / (1.0 + np.exp(-(gi[:H] + gh[:H])))
            z = 1.0 / (1.0 + np.exp(-(gi[H:2 * H] + gh[H:2 * H])))
            nn_ = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            h = (1.0 - z) * nn_ + z * h
        return _sig(float(m["wo"] @ h + m["bo"]))
    raise ValueError(k)
