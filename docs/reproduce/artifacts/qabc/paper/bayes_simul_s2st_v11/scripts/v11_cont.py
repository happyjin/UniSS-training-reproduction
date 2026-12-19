"""prereg_v6 sections 2-3: H1 (QABC vs LA2) and H2 (derived threshold vs binary gate) on the continuous clock.

Runs: eval_outputs/uniss_qwen3_omni_v1/qabc_v11/cont_speech/<system>_<d>_m<w>[-seed1] (or a -r<n> re-run), system in
la2 / p5 / gate / linlogit / seqb, windows 0.5..3, talker seeds 0 and 1; a run counts when its speech-only ASR covers
99% of the sentences. Each run is scored with its ASR-BLEU and the continuous LAAL of reports/qabc_v11/cont_queue.py
(one Talker per talk, blocks at the later of commit and the previous block's end, real durations). A window's point is
the mean of its talker seeds. E1 as v4 (upper envelopes, 0.05 s grid) over [lo, hi], hi = min(5.0 s, both curves'
ends); the bootstrap draws whole talks (B = 1000, one-sided); Holm over the two directions per hypothesis. Also: the
sentence bootstrap, hi = 3.0 s and the whole common range; per-window BLEU / continuous LAAL; the backlog of every
system; tracked against real queue at commit; how often the rules would choose differently on p5's reads (dumps).
Writes generated/v11_cont.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/v11_cont.py [--tag s0]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "reports/qabc_v11"))
import cont_queue as cq  # noqa: E402
import endpoints as ep  # noqa: E402
import v10_stats as vs  # noqa: E402

G = HERE.parent / "generated"
Q11 = ep.ROOT / "eval_outputs/uniss_qwen3_omni_v1/qabc_v11"
W6 = ("0.5", "0.75", "1", "1.5", "2", "3")
SYSTEMS = ("la2", "p5", "gate", "linlogit", "seqb")
HI = 5.0


def run_dir(name):
    best = None
    for p in [Q11 / "cont_speech" / name] + [Q11 / "cont_speech" / f"{name}-r{n}" for n in range(1, 10)]:
        r, a = p / "results.jsonl", p / "asr_speech.jsonl"
        if r.exists() and a.exists() and sum(1 for _ in open(a)) >= 0.99 * sum(1 for _ in open(r)):
            best = p
    return best


def cont_run(p, d, talks):
    res = {r["id"]: r for r in map(json.loads, open(p / "results.jsonl", encoding="utf-8"))}
    starts, per_talk = cq.timeline(res, talks, d)
    lag = cq.laal_cont(res, talks, d, starts)
    heard = {r["id"]: r.get("asr_text", "") for r in map(json.loads, open(p / "asr_speech.jsonl", encoding="utf-8"))}
    ids = [i for _, s in talks for i, _, _ in s if i in res]
    run = ep.make_run(ids, [heard.get(i, "") for i in ids], [res[i]["translation_ref"] for i in ids], [lag[i] for i in ids],
                      res[ids[0]]["tgt_lang"])
    trk, real = [], []
    offs = {j: o for _, s in talks for j, o, _ in s}
    for i in ids:
        for k, b in enumerate(res[i]["blocks"]):
            if "q_ms" in b:
                off = offs[i]
                trk.append(b["q_ms"] / 1000)
                real.append((starts[(i, k)] - (off + b["write_ms"])) / 1000)
    back = {k: float(np.mean([t[k] for t in per_talk.values()])) for k in next(iter(per_talk.values()))}
    if trk:
        back["tracked_minus_real"] = float(np.mean(np.array(trk) - np.array(real)))
        back["tracked_real_r"] = float(np.corrcoef(trk, real)[0, 1]) if np.std(trk) > 0 and np.std(real) > 0 else None
    return run, back


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def compare(pts, ours, base, clusters, hi=HI, sentence=False):
    try:
        r = vs.multi_seed(list(pts[base].values()), {ours: list(pts[ours].values())}, B=1000,
                          clusters=None if sentence else clusters, hi=hi)
    except TypeError:   # no common latency range below hi: E1 undefined
        return {"E1": None, "E1_ci": [None, None], "p": None, "lo": None, "hi": None, "testable": False, "curves": None}
    cb, co = r["base_curve"], r["per_seed"][ours]["curve"]
    lo, top = max(co[0][0], cb[0][0]), min(hi, co[-1][0], cb[-1][0])
    return {"E1": r["E1_mean"], "E1_ci": r["E1_mean_ci"], "p": r["E1_mean_p"], "lo": lo, "hi": top,
            "testable": top - lo >= 0.5, "curves": {base: cb, ours: co}}


def main():
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "s0"
    out = {"tag": tag, "dirs": {}}
    for d in ("en2zh", "zh2en"):
        talks = cq.realsi_talks(d)
        clusters = {i: t for t, s in talks for i, _, _ in s}
        pts, back, missing = {}, {}, []
        for system in SYSTEMS:
            pts[system] = {}
            for w in W6:
                runs = []
                for s in (0, 1):
                    name = f"{system}{'' if system == 'la2' or tag == 's0' else '_' + tag}_{d}_m{w}" + (f"-seed{s}" if s else "")
                    p = run_dir(name)
                    if p is None:
                        missing.append(name)
                        continue
                    run, b = cont_run(p, d, talks)
                    runs.append(run)
                    back.setdefault(f"{system}|{w}", []).append(b)
                if runs:
                    pts[system][float(w)] = runs
        D = {"missing": missing, "points": {}, "backlog": {}}
        for system in SYSTEMS:
            for w, runs in pts[system].items():
                lag, bleu = ep.point_score(runs, lambda r: np.arange(len(r["ids"])))
                D["points"][f"{system}|{w:g}"] = {"laal_cont": lag, "bleu": bleu, "seeds": len(runs)}
        for k, v in back.items():
            D["backlog"][k] = {a: float(np.mean([x[a] for x in v if x.get(a) is not None])) for a in v[0] if v[0][a] is not None}
        have = lambda s: len(pts.get(s, {})) == len(W6)  # noqa: E731
        if have("p5") and have("la2"):
            D["H1"] = compare(pts, "p5", "la2", clusters)
            D["H1_sentence"] = compare(pts, "p5", "la2", clusters, sentence=True)
            D["H1_hi3"] = compare(pts, "p5", "la2", clusters, hi=3.0)
            D["H1_all"] = compare(pts, "p5", "la2", clusters, hi=99.0)
        if have("p5") and have("gate"):
            D["H2"] = compare(pts, "p5", "gate", clusters)
            D["H2_all"] = compare(pts, "p5", "gate", clusters, hi=99.0)
        for ours, base in (("linlogit", "p5"), ("seqb", "p5"), ("gate", "la2")):
            if have(ours) and have(base):
                D[f"X_{ours}_vs_{base}"] = compare(pts, ours, base, clusters)
                D[f"X_{ours}_vs_{base}_all"] = compare(pts, ours, base, clusters, hi=99.0)
        alt, states, n = Counter(), Counter(), 0
        for f in sorted((Q11 / f"cont_{tag}/dump").glob(f"blocks_{d}_w*_cp5{tag}b1q*_*.jsonl")):
            w = float(f.name.split("_w")[1].split("_")[0])
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                n += 1
                q = r["q_s"]
                states["q=0" if q <= 1e-9 else "0<q<D" if q < w else "q>=D"] += 1
                for rr in ("gate", "linlogit", "seqb"):
                    alt[rr] += r["alt"][rr] != r["alt"]["p5"]
        D["rules_share"] = {"reads": n, "states": {k: v / max(n, 1) for k, v in states.items()},
                            "differ_from_p5": {k: v / max(n, 1) for k, v in alt.items()}}
        out["dirs"][d] = D
        print(d, {k: (round(v["E1"], 3) if v.get("E1") is not None else None, v.get("p")) for k, v in D.items()
                  if k.startswith(("H", "X_"))}, "missing", len(missing), flush=True)
    for h in ("H1", "H2"):
        ps = [out["dirs"][d].get(h, {}).get("p") for d in ("en2zh", "zh2en")]
        if all(p is not None for p in ps):
            for d, a in zip(("en2zh", "zh2en"), holm(ps)):
                out["dirs"][d][h]["p_holm"] = a
    (G / f"v11_cont{'' if tag == 's0' else '_' + tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
