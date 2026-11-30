"""change 69 zero-GPU analyses (report only) -> one JSON.
 tok    : share of non-final commitments whose end is a token end of the commit read's draft (Qwen3-Omni tokenizer), per test
          root and direction (p3h8 = no healing, p3hk = healing; zh2en checks the claim that word ends are token ends)
 heal   : heal_set / heal_fail / mid_commits / commits_nonfinal summed over the thinker shards of p3hk
 drop   : 5-cell ASR-BLEU / text BLEU with and without the excluded RealSI sentence (p3_score DROP) for B_b, N, p3x, p3h8, p3hk
 mono   : prefix monotonicity of the posterior on pfb0 dev (theta 0.75 runs): share of reads with some P[j+1] > P[j], share of
          adjacent pairs violating, mean violation size
 book   : position bookkeeping of the h1 rollouts (v2fit/seqs.pkl): sequences, observations, share > 16 observations, share with
          a gap (read without observation), share committed at a non-final read
    PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.v2_zero --out <json>"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np

from experiments.mist_w3po_v1.voicecond.combo_score import jl
from experiments.mist_w3po_v1.voicecond.test_score import EXCL
from experiments.mist_w3po_v1.voicecond.wave2_s1_score import Bleu
from experiments.sst_hsmm_v1 import p3_score as PS
from experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream import QWEN3, join, units

D0 = PS.REPO / "eval_outputs/sst_hsmm_v1"


def tokcheck(tok):
    out = {}
    for root in ("p3h8", "p3hk"):
        for d in ("en2zh", "zh2en"):
            zh = d == "en2zh"
            n = inside = 0
            for f in glob.glob(str(D0 / root / f"thinker_{d}" / f"blocks_{d}_w1.jsonl")):
                for r in jl(Path(f)):
                    c = 0
                    for x in r["drafts"][:-1]:
                        k = x.get("cv_new", 0)
                        c += k
                        if k <= 0:
                            continue
                        du = units(x["draft"], zh)
                        dt = join(du, zh)
                        ends = {e for _, e in tok(dt, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]}
                        n += 1
                        inside += int(len(join(du[:c], zh)) not in ends)
            out[f"{root}/{d}"] = {"nonfinal_commits": n, "inside_token": inside, "share": inside / max(n, 1)}
    return out


def healstats():
    out = {}
    for d in ("en2zh", "zh2en"):
        agg = {}
        for f in glob.glob(str(D0 / "p3hk" / f"thinker_{d}_*" / "job_*.combo.json")):
            s = json.load(open(f))
            for k in ("heal_set", "heal_fail", "mid_commits", "commits_nonfinal", "reads_nonfinal"):
                agg[k] = agg.get(k, 0) + int(s.get(k, 0))
        out[d] = agg
    return out


def dropcheck():
    out = {}
    for d in PS.DIRS:
        bl = Bleu("cmn" if d == "en2zh" else "eng")
        meta = {m["id"]: m for m in jl(PS.T / "data" / f"meta_{d}.jsonl")}
        it = {r["id"]: r for r in jl(PS.T / "data" / f"items_{d}.jsonl")}
        for s in ("B_b", "N", "p3x", "p3h8", "p3hk"):
            PS.R = D0 / ("p3hk" if s in ("B_b", "N") else s)
            P = PS.load(s if s in ("B_b", "N") else "NEW", d)
            res = {}
            for drop in (True, False):
                vals = {"asr": [], "text": []}
                for cell in PS.CELLS:
                    ids = sorted(i for i in P if f"{meta[i]['set']}/{meta[i]['cond']}" == cell and not (drop and i in PS.DROP)
                                 and not (meta[i]["set"] == "obsi" and meta[i]["pair"] in EXCL[d]))
                    for k in vals:
                        vals[k].append(bl.score(bl.stats([P[i][k] or "" for i in ids], [it[i]["translation"] for i in ids])))
                res["dropped" if drop else "kept"] = {k: float(np.mean(v)) for k, v in vals.items()}
            out[f"{d}/{s}"] = res
    return out


def mono():
    out = {}
    for d, sp in (("en2zh", "heal_0.75"), ("zh2en", "base_0.75")):
        reads = viol_reads = pairs = viol = 0
        size = []
        for f in glob.glob(str(D0 / "pfb0/dev/*" / f"run_{d}_*" / f"blocks_{d}_{sp}.jsonl")):
            for r in jl(Path(f)):
                for x in r["drafts"][:-1]:
                    P = x.get("P")
                    if not P or len(P) < 2:
                        continue
                    reads += 1
                    v = [b - a for a, b in zip(P, P[1:]) if b > a + 1e-9]
                    pairs += len(P) - 1; viol += len(v); viol_reads += int(bool(v)); size += v
        out[d] = {"reads": reads, "reads_with_violation": viol_reads / max(reads, 1), "pairs": pairs,
                  "violating_pairs": viol / max(pairs, 1), "mean_violation": float(np.mean(size)) if size else 0.0}
    return out


def book():
    S = pickle.load(open(D0 / "v2fit/seqs.pkl", "rb"))["seqs"]
    out = {}
    for zh, d in ((True, "en2zh"), (False, "zh2en")):
        ss = [s for s in S if s["zh"] == zh]
        L = np.array([len(s["obs"]) for s in ss])
        gaps = sum(any(b - a > 1000 for a, b in zip(s["t"], s["t"][1:])) for s in ss)
        nonfinal = sum(s["commit_t"] not in (None, "final") for s in ss)
        out[d] = {"sequences": len(ss), "observations": int(L.sum()), "mean_len": float(L.mean()), "share_gt16": float((L > 16).mean()),
                  "share_with_gap": gaps / len(ss), "share_committed_nonfinal": nonfinal / len(ss),
                  "labelled": int(sum(sum(y >= 0 for y in s["ylog"]) for s in ss))}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refuse to overwrite {a.out}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN3)
    res = {"tok": tokcheck(tok), "heal": healstats(), "mono": mono(), "book": book(), "drop": dropcheck()}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
