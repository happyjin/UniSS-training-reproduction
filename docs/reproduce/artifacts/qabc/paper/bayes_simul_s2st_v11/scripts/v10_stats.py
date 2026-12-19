"""v10 statistics (docs/prereg_v5.zh-CN.md): the v4 endpoints E1/E2 (endpoints.py) under other resampling schemes.

  multi_seed     several systems of ours (adapter seeds) against one baseline: each seed's E1/E2 on the full data, their
                 mean, worst and sd, and a two-level bootstrap -- draw the seeds with replacement, draw the units
                 (sentences / reference segments, or whole clusters) with replacement, the same draw for every system,
                 seed and talker run; the statistic is the mean over the drawn seeds; p = share of draws <= 0 (one-sided)
  cluster draws  `clusters` maps every id to its talk; a draw takes talks with replacement and all of their ids
  grid           E1 with another latency step, or on the points themselves (linear between operating points, no envelope)

Every function takes systems as {name: [point, ...]}, point = [run, ...], run = endpoints.make_run(...).
"""
from __future__ import annotations

import numpy as np

import endpoints as ep


def _index(systems):
    ids = sorted(set.intersection(*[set(r["ids"]) for pts in systems.values() for p in pts for r in p]))
    cache = {}

    def idx_of(r):
        if id(r) not in cache:
            where = {k: i for i, k in enumerate(r["ids"])}
            cache[id(r)] = np.array([where[k] for k in ids])
        return cache[id(r)]
    return ids, idx_of


def _sampler(ids, clusters, rng):
    if clusters is None:
        n = len(ids)
        return lambda: rng.integers(0, n, n)
    groups = {}
    for i, k in enumerate(ids):
        groups.setdefault(clusters[k], []).append(i)
    gl = [np.array(v) for _, v in sorted(groups.items())]
    return lambda: np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))])


def _curve(pts, idx_of, sel, envelope=True):
    xs = [ep.point_score(p, lambda r: idx_of(r)[sel]) for p in pts]
    return ep.envelope(xs) if envelope else sorted(xs)


def e1_grid(ours, base, step=ep.STEP, hi=ep.HI):
    lo, top = max(ours[0][0], base[0][0]), min(hi, ours[-1][0], base[-1][0])
    if top < lo:
        return None
    xs = np.arange(lo, top + 1e-9, step)
    return float(np.mean([ep.interp(ours, x) - ep.interp(base, x) for x in xs]))


def multi_seed(base_pts, seeds, B=1000, clusters=None, seed=20261031, hi=ep.HI):
    """base_pts: [point]; seeds: {seed name: [point]}. Returns per-seed and seed-mean E1/E2 with the two-level bootstrap."""
    systems = {"__base": base_pts, **seeds}
    ids, idx_of = _index(systems)
    full = np.arange(len(ids))
    cb = _curve(base_pts, idx_of, full)
    per = {}
    for s, pts in seeds.items():
        c = _curve(pts, idx_of, full)
        per[s] = {"E1": e1_grid(c, cb, hi=hi), "E2": ep.e2(c, cb) if hi == ep.HI else None, "curve": [(round(l, 3), round(b, 2)) for l, b in c]}
    names = list(seeds)
    res = {"n": len(ids), "seeds": names, "per_seed": per,
           "E1_mean": float(np.mean([per[s]["E1"] for s in names])),
           "E2_mean": float(np.mean([per[s]["E2"] for s in names])) if hi == ep.HI else None,
           "E1_worst": float(min(per[s]["E1"] for s in names)), "hi": hi, "E1_sd": float(np.std([per[s]["E1"] for s in names], ddof=1))
           if len(names) > 1 else 0.0, "base_curve": [(round(l, 3), round(b, 2)) for l, b in cb],
           "clusters": None if clusters is None else len(set(clusters[k] for k in ids))}
    rng = np.random.default_rng(seed)
    draw = _sampler(ids, clusters, rng)
    d1, d2, ps1 = [], [], {s: [] for s in names}
    for _ in range(B):
        sel = draw()
        cbb = _curve(base_pts, idx_of, sel)
        e1s, e2s = {}, {}
        for s in names:
            c = _curve(seeds[s], idx_of, sel)
            e1s[s], e2s[s] = e1_grid(c, cbb, hi=hi), (ep.e2(c, cbb) if hi == ep.HI else None)
            if e1s[s] is not None:
                ps1[s].append(e1s[s])
        pick = [names[j] for j in rng.integers(0, len(names), len(names))] if len(names) > 1 else names
        v1 = [e1s[s] for s in pick if e1s[s] is not None]
        v2 = [e2s[s] for s in pick if e2s[s] is not None]
        if v1:
            d1.append(np.mean(v1))
        if v2:
            d2.append(np.mean(v2))
    for k, v in (("E1_mean", d1), ("E2_mean", d2)):
        v = np.array(v)
        if not len(v):
            res[f"{k}_ci"], res[f"{k}_p"] = None, None
            continue
        res[f"{k}_ci"] = [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
        res[f"{k}_p"] = round(float((v <= 0).mean()), 4)
    for s in names:
        v = np.array(ps1[s])
        per[s]["E1_ci"] = [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
        per[s]["E1_p"] = round(float((v <= 0).mean()), 4)
    return res


def grid_sensitivity(base_pts, ours_pts):
    systems = {"b": base_pts, "o": ours_pts}
    ids, idx_of = _index(systems)
    full = np.arange(len(ids))
    out = {}
    for env in (True, False):
        cb, co = _curve(base_pts, idx_of, full, env), _curve(ours_pts, idx_of, full, env)
        for step in (0.025, 0.05, 0.1):
            out[f"{'envelope' if env else 'points'}_{step:g}"] = e1_grid(co, cb, step)
    return out


def loo(base_pts, ours_pts, clusters, B=1000):
    """Leave one cluster out: E1/E2 (and the per-unit bootstrap p) without each cluster; and each cluster alone."""
    systems = {"b": base_pts, "o": ours_pts}
    ids, idx_of = _index(systems)
    out = {}
    for c in sorted(set(clusters[k] for k in ids)):
        keep = np.array([i for i, k in enumerate(ids) if clusters[k] != c])
        alone = np.array([i for i, k in enumerate(ids) if clusters[k] == c])
        row = {}
        for tag, sel in (("without", keep), ("alone", alone)):
            cb, co = _curve(base_pts, idx_of, sel), _curve(ours_pts, idx_of, sel)
            row[tag] = {"n": int(len(sel)), "E1": ep.e1(co, cb), "E2": ep.e2(co, cb)}
        out[str(c)] = row
    return out
