"""v10, review M2 and M4 on the registered RealSI speech runs (s0 QABC b0 = 1 with SDR and LA2, 15 windows, 3 talker
seeds; the runs realsi_speech.py uses). No new decoding.

M2  where the speech gain comes from. Three curves per policy, all paired by sentence (B = 1000):
      speech      ASR-BLEU at segment LAAL                                   (the registered E1)
      content     BLEU of the committed text the Talker was given, at the same segment LAAL of the same runs
                  (what was committed, at the latency it was delivered)
      commit      BLEU of the committed text at its commit-time LAAL         (the registered text E1, other runs)
    speech - content is the realisation term (Talker + recogniser); content - commit is how the queue moves delivery.
    Per point also: the speech's error rate against its own committed text (character / word level, after the paper's
    normalisation), blocks per sentence, units per block, single-unit blocks, and the silence ratio.
M4  the queue's delay against playback: for every unit of a non-final block (block written at t, played from s for d),
    unit i of n starts at s + d i / n; withheld one read it would start at max(t + Delta, that time), so the delay that
    waiting would have cost is D_true = max(0, t + Delta - s - d i / n). Compared with the model's D = max(0, Delta - q)
    (q from Eq. 7, the SDR rate, as the policy tracked it) and the within-block D(u) = max(0, Delta - q - r u).
Writes generated/v10_decomp.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v10/scripts/v10_decomp.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import endpoints as ep  # noqa: E402
from realsi_speech import FAMILIES, family  # noqa: E402
from realsi_text import POLICIES, points  # noqa: E402
import v10_stats as vs  # noqa: E402

GEN = HERE.parent / "generated"
RATE = {"en2zh": 0.191, "zh2en": 0.339}


def content_run(run_dir):
    """The committed text the Talker was given, at the speech's block start times."""
    recs = [json.loads(l) for l in open(Path(run_dir) / "results.jsonl", encoding="utf-8")]
    lang = recs[0]["tgt_lang"]
    unit = ep.CJK if lang == "cmn" else ep.EN
    hyps, lags = [], []
    for r in recs:
        hyps.append("".join(b["text"] for b in r["blocks"]))
        ds = [b["start_ms"] for b in r["blocks"] for _ in unit.findall(b["text"])]
        lags.append(ep._laal(ds, r["source_duration_ms"], len(unit.findall(r["translation_ref"]))) if ds else float("nan"))
    return ep.make_run([r["id"] for r in recs], hyps, [r["translation_ref"] for r in recs], lags, lang)


def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1]


def run_stats(run_dir, d, window):
    _, norm = ep._bleu()
    lang = "cmn" if d == "en2zh" else "eng"
    unit = ep.CJK if lang == "cmn" else ep.EN
    recs = [json.loads(l) for l in open(Path(run_dir) / "results.jsonl", encoding="utf-8")]
    heard = {r["id"]: r.get("asr_text", "") for r in map(json.loads, open(Path(run_dir) / "asr_speech.jsonl", encoding="utf-8"))}
    errs = toks = 0
    nb, upb, one, sil = [], [], 0, []
    dly = {"true": [], "D": [], "Du": []}
    for r in recs:
        said = unit.findall(norm("".join(b["text"] for b in r["blocks"]), lang))
        got = unit.findall(norm(heard.get(r["id"], ""), lang))
        errs += edit(said, got)
        toks += len(said)
        bl = [b for b in r["blocks"] if unit.findall(b["text"])]
        nb.append(len(bl))
        for b in bl:
            upb.append(len(unit.findall(b["text"])))
            one += upb[-1] == 1
        sil.append(r.get("silence_ratio", np.nan))
        busy = 0.0
        for b in r["blocks"]:
            n = len(unit.findall(b["text"]))
            t = b["write_ms"]
            q = max(0.0, busy - t) / 1000
            if n and not b.get("final"):
                for i in range(n):
                    s_i = (b["start_ms"] + b["dur_ms"] * i / n) / 1000
                    dly["true"].append(max(0.0, t / 1000 + window - s_i))
                    dly["D"].append(max(0.0, window - q))
                    dly["Du"].append(max(0.0, window - q - RATE[d] * i))
            if n:
                busy = max(busy, t) + n * RATE[d] * 1000
    return {"err_rate": errs / max(toks, 1), "blocks": float(np.mean(nb)), "units_per_block": float(np.mean(upb)),
            "one_unit_share": one / max(len(upb), 1), "silence": float(np.nanmean(sil))}, dly


def main():
    out = {}
    for d in ("en2zh", "zh2en"):
        fam = {}
        for pol in ("LA2", "A0"):
            pts, used = family(FAMILIES[pol][d], d)
            fam[pol] = {"speech": pts,
                        "content": {w: [content_run(ep.ROOT / "eval_outputs/uniss_qwen3_omni_v1" / u) for u in used[w]] for w in used},
                        "used": used}
            fam[pol]["commit"] = points(POLICIES[pol], d)
        res = {}
        for kind in ("speech", "content", "commit"):
            r = vs.multi_seed(list(fam["LA2"][kind].values()), {"A0": list(fam["A0"][kind].values())}, B=1000)
            res[kind] = {"E1": r["E1_mean"], "E1_ci": r["E1_mean_ci"], "E1_p": r["E1_mean_p"], "E2": r["E2_mean"],
                         "E2_p": r["E2_mean_p"], "curves": {"LA2": r["base_curve"], "A0": r["per_seed"]["A0"]["curve"]}}
            print(d, kind, {k: res[kind][k] for k in ("E1", "E1_ci", "E1_p", "E2", "E2_p")}, flush=True)
        # realisation term with its own paired bootstrap: E1(speech) - E1(content) on the same sentence draws
        ids = sorted(set.intersection(*[set(r["ids"]) for pol in fam for kind in ("speech", "content")
                                        for p in fam[pol][kind].values() for r in p]))
        rng = np.random.default_rng(20261031)
        idx = {}

        def ix(r):
            if id(r) not in idx:
                w = {k: i for i, k in enumerate(r["ids"])}
                idx[id(r)] = np.array([w[k] for k in ids])
            return idx[id(r)]
        diffs = []
        for _ in range(1000):
            sel = rng.integers(0, len(ids), len(ids))
            e = {}
            for kind in ("speech", "content"):
                cb = vs._curve(list(fam["LA2"][kind].values()), ix, sel)
                co = vs._curve(list(fam["A0"][kind].values()), ix, sel)
                e[kind] = ep.e1(co, cb)
            if None not in e.values():
                diffs.append(e["speech"] - e["content"])
        diffs = np.array(diffs)
        res["realisation"] = {"E1_diff": res["speech"]["E1"] - res["content"]["E1"],
                              "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                              "p_le0": float((diffs <= 0).mean())}
        print(d, "realisation", res["realisation"], flush=True)
        stats, delay = {}, {}
        for pol in ("LA2", "A0"):
            for w, runs in fam[pol]["used"].items():
                per = [run_stats(ep.ROOT / "eval_outputs/uniss_qwen3_omni_v1" / u, d, w) for u in runs]
                stats[f"{pol}|{w:g}"] = {k: float(np.mean([p[0][k] for p in per])) for k in per[0][0]}
                if pol == "A0":
                    dl = per[0][1]
                    t, D, Du = (np.array(dl[k]) for k in ("true", "D", "Du"))
                    delay[f"{w:g}"] = {"units": int(len(t)), "true_mean": float(t.mean()), "D_mean": float(D.mean()),
                                       "Du_mean": float(Du.mean()), "D_mae": float(np.abs(D - t).mean()),
                                       "Du_mae": float(np.abs(Du - t).mean()),
                                       "D_corr": float(np.corrcoef(D, t)[0, 1]) if t.std() > 0 and D.std() > 0 else None,
                                       "Du_corr": float(np.corrcoef(Du, t)[0, 1]) if t.std() > 0 and Du.std() > 0 else None}
        res["stats"], res["delay"] = stats, delay
        allt = {k: np.concatenate([[v[k]] for v in delay.values()]) for k in ("D_mae", "Du_mae")}
        print(d, "delay MAE (mean over windows): D", allt["D_mae"].mean().round(3), "D(u)", allt["Du_mae"].mean().round(3), flush=True)
        out[d] = res
    p = GEN / "v10_decomp.json"
    if p.exists():
        raise SystemExit(f"拒绝覆盖已有输出: {p}")
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
