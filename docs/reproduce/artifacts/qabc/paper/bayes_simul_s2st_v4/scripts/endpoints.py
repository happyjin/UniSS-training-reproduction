"""The pre-registered endpoints of v4 (docs/prereg_v4.zh-CN.md) and their paired bootstrap.

A system is a list of operating points (one per read window); a point is one or more runs (talker seeds), each run a
per-sentence table of BLEU sufficient statistics and LAAL. A point's score is the mean over its runs of corpus BLEU and
of mean LAAL, as in v3. A curve is the upper envelope of a system's points (each point that beats every point of lower
latency), linear between envelope points.
  E1  mean BLEU(ours) - BLEU(LA2) over the latencies both curves cover up to 3.0 s, on a 0.05 s grid;
  E2  mean over LA2's envelope points within 3.0 s of LAAL_LA2(q) - LAAL_ours(q), where LAAL_ours(q) is where our curve
      first reaches LA2's quality q (its first point if it starts above q); -(3.0 - LAAL_LA2(q)) when it never does.
The bootstrap redraws sentences with replacement (the same draw for every run of every system) and recomputes every
point, curve and endpoint; p is the share of draws with the endpoint <= 0 (one-sided).

Loaders: text_run (si_thinker_stream blocks against RealSI or an items file's references; delays are commit times)
and speech_run (si_infer results with speech-only ASR; delays are the blocks' playback starts, as v3).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CJK = re.compile(r"[一-鿿]|[A-Za-z0-9']+")
EN = re.compile(r"[A-Za-z0-9']+")
HI, STEP = 3.0, 0.05


def _laal(delays, src_ms, ref_len):
    rate = src_ms / max(len(delays), ref_len, 1)
    total, n = 0.0, 0
    for i, d in enumerate(delays):
        total += d - i * rate
        n += 1
        if d >= src_ms:
            break
    return total / n


def _bleu():
    import sys
    sys.path.insert(0, str(ROOT))
    from sacrebleu.metrics import BLEU
    from evaluation.text_metrics import normalize_for_bleu
    return BLEU, normalize_for_bleu


def make_run(ids, hyps, refs, lags_ms, lang):
    """Per-sentence statistics of one run: {id: (bleu stats vector, laal s or nan)}."""
    BLEU, norm = _bleu()
    tok = "zh" if lang == "cmn" else "13a"
    m = BLEU(tokenize=tok)
    H = [norm(h, lang) for h in hyps]
    R = [norm(r, lang) for r in refs]
    stats = m._extract_corpus_statistics(H, [R])
    return {"lang": lang, "ids": list(ids), "stats": np.array(stats, dtype=np.float64),
            "lag": np.array([x / 1000 if x == x else np.nan for x in lags_ms])}


def realsi_refs(direction):
    import sys
    sys.path.insert(0, str(ROOT))
    from experiments.uniss_qwen3_omni_v1.evaluation.si_infer import realsi_items
    return {it["id"]: (it["trg_text"], it["end"] - it["start"]) for it in realsi_items(direction)}


def items_refs(path):
    return {r["id"]: (r["translation"], r["dur_ms"]) for r in map(json.loads, open(path, encoding="utf-8"))}


def text_run(blocks_file, refs, lang):
    unit = CJK if lang == "cmn" else EN
    recs = [json.loads(l) for l in open(blocks_file, encoding="utf-8")]
    recs = [r for r in recs if r["id"] in refs]
    lags = []
    for r in recs:
        ref, src = refs[r["id"]]
        ds = [bl["write_ms"] for bl in r["blocks"] for _ in unit.findall(bl["text"])]
        lags.append(_laal(ds, src, len(unit.findall(ref))) if ds else float("nan"))
    return make_run([r["id"] for r in recs], [r["translation"] for r in recs], [refs[r["id"]][0] for r in recs], lags, lang)


def speech_run(run_dir):
    run_dir = Path(run_dir)
    recs = [json.loads(l) for l in open(run_dir / "results.jsonl", encoding="utf-8")]
    heard = {r["id"]: r.get("asr_text", "") for r in map(json.loads, open(run_dir / "asr_speech.jsonl", encoding="utf-8"))}
    lang = recs[0]["tgt_lang"]
    unit = CJK if lang == "cmn" else EN
    lags = []
    for r in recs:
        ds = [bl["start_ms"] for bl in r["blocks"] for _ in unit.findall(bl["text"])]
        lags.append(_laal(ds, r["source_duration_ms"], len(unit.findall(r["translation_ref"]))) if ds else float("nan"))
    return make_run([r["id"] for r in recs], [heard.get(r["id"], "") for r in recs], [r["translation_ref"] for r in recs],
                    lags, lang)


def _score(run, idx):
    BLEU, _ = _bleu()
    tok = "zh" if run["lang"] == "cmn" else "13a"
    b = BLEU(tokenize=tok)._compute_score_from_stats(list(run["stats"][idx].sum(0))).score
    return b, float(np.nanmean(run["lag"][idx]))


def point_score(runs, idx_of):
    s = [_score(r, idx_of(r)) for r in runs]
    return float(np.mean([x[1] for x in s])), float(np.mean([x[0] for x in s]))


def envelope(pts):
    out, best = [], -1e9
    for lat, b in sorted(pts):
        if b > best:
            out.append((lat, b))
            best = b
    return out


def interp(env, x):
    if not env or x < env[0][0] or x > env[-1][0]:
        return None
    for (l0, b0), (l1, b1) in zip(env, env[1:]):
        if l0 <= x <= l1:
            return b0 + (b1 - b0) * (x - l0) / (l1 - l0) if l1 > l0 else max(b0, b1)
    return env[-1][1] if abs(x - env[-1][0]) < 1e-9 else env[0][1]


def first_reach(env, q):
    if not env or env[-1][1] < q:
        return None
    if env[0][1] >= q:
        return env[0][0]
    for (l0, b0), (l1, b1) in zip(env, env[1:]):
        if b0 < q <= b1:
            return l0 + (l1 - l0) * (q - b0) / (b1 - b0)
    return None


def e1(ours, base):
    lo, hi = max(ours[0][0], base[0][0]), min(HI, ours[-1][0], base[-1][0])
    if hi < lo:
        return None
    xs = np.arange(lo, hi + 1e-9, STEP)
    return float(np.mean([interp(ours, x) - interp(base, x) for x in xs]))


def e2(ours, base):
    d = []
    for l0, q in base:
        if l0 > HI:
            continue
        l1 = first_reach(ours, q)
        d.append(l0 - l1 if l1 is not None else -(HI - l0))
    return float(np.mean(d)) if d else None


def endpoints(systems, ours, base, B=1000, seed=20261029):
    """systems: {name: [point, ...]}, point = [run, ...]. Returns E1/E2 with 95% intervals and one-sided p."""
    ids = sorted(set.intersection(*[set(r["ids"]) for pts in systems.values() for p in pts for r in p]))
    pos = {}

    def idx_of_full(r):
        key = id(r)
        if key not in pos:
            where = {k: i for i, k in enumerate(r["ids"])}
            pos[key] = np.array([where[k] for k in ids])
        return pos[key]

    def curves(sel):
        return {n: envelope([point_score(p, lambda r: idx_of_full(r)[sel]) for p in pts]) for n, pts in systems.items()}

    full = np.arange(len(ids))
    c = curves(full)
    res = {"n": len(ids), "E1": e1(c[ours], c[base]), "E2": e2(c[ours], c[base]),
           "curves": {n: [(round(l, 3), round(b, 2)) for l, b in v] for n, v in c.items()}}
    rng = np.random.default_rng(seed)
    draws = {"E1": [], "E2": []}
    for _ in range(B):
        sel = rng.integers(0, len(ids), len(ids))
        cb = curves(sel)
        for k, f in (("E1", e1), ("E2", e2)):
            v = f(cb[ours], cb[base])
            if v is not None:
                draws[k].append(v)
    for k, v in draws.items():
        v = np.array(v)
        res[f"{k}_ci"] = [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if len(v) else None
        res[f"{k}_p"] = round(float((v <= 0).mean()), 4) if len(v) else None
    return res
