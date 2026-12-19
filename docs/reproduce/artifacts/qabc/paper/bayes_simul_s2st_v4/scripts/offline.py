"""Offline anchors of v4 (whole sentences, the same Thinker and the same Talker T1c@1500 as the simultaneous systems):
text BLEU of the base Thinker and of the ABC adapters (s0, s1, s2, their weight average) on RealSI and CVSS-T, and the
ASR-BLEU of their speech where it has been spoken. Writes generated/offline.json.

    PYTHONPATH=. python paper/bayes_simul_s2st_v4/scripts/offline.py   (from the repository root)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from endpoints import ROOT, items_refs, realsi_refs  # noqa: E402

sys.path.insert(0, str(ROOT))
from evaluation.text_metrics import corpus_bleu  # noqa: E402

O = ROOT / "eval_outputs/uniss_qwen3_omni_v1"
V4 = O / "si_v4"
TEXT = {  # (benchmark, model) -> folder of blocks_<dir>_w60*.jsonl
    ("realsi", "base"): O / "realsi_thinker_offline_check/base",
    **{("realsi", m): V4 / f"realsi_off_{m}" for m in ("s0", "s1", "s2", "bma3")},
    ("cvss", "base"): V4 / "cvss_off_base", ("cvss", "s0"): V4 / "cvss_off_s0",
}
SPEECH = {("realsi", "base"): V4 / "speech/system_offline-base{seed}_m60", ("cvss", "base"): V4 / "speech/cvss_base"}


def refs_of(bench, d):
    if bench == "realsi":
        return {k: v[0] for k, v in realsi_refs(d).items()}
    return {k: v[0] for k, v in items_refs(str(ROOT / f"data/cvss_t/si_items_v1/items_{d}.jsonl")).items()}


def main() -> None:
    out = {}
    for (bench, model), folder in TEXT.items():
        for d in ("en2zh", "zh2en"):
            fs = sorted(Path(folder).glob(f"blocks_{d}_w60*.jsonl"))
            if not fs:
                continue
            refs = refs_of(bench, d)
            recs = [json.loads(l) for l in open(fs[0], encoding="utf-8")]
            recs = [r for r in recs if r["id"] in refs]
            lang = "cmn" if d == "en2zh" else "eng"
            b = corpus_bleu([r["translation"] for r in recs], [refs[r["id"]] for r in recs], language=lang)["score"]
            out.setdefault(f"{bench}:{d}", {})[f"text:{model}"] = {"bleu": round(b, 2), "n": len(recs), "file": str(fs[0])}
    for (bench, model), pat in SPEECH.items():
        for d in ("en2zh", "zh2en"):
            runs = []
            for seed in ("", "-seed1", "-seed2"):
                base = Path(str(pat).format(seed=seed))
                r = next((x for x in (base / f"{bench}_{d}", base / f"_{d}" / f"{bench}_{d}") if (x / "asr_speech.jsonl").exists()),
                         base / f"{bench}_{d}")
                if (r / "asr_speech.jsonl").exists():
                    recs = [json.loads(l) for l in open(r / "results.jsonl", encoding="utf-8")]
                    heard = {x["id"]: x.get("asr_text", "") for x in map(json.loads, open(r / "asr_speech.jsonl", encoding="utf-8"))}
                    if len(heard) < 0.99 * len(recs):   # still being transcribed
                        continue
                    lang = recs[0]["tgt_lang"]
                    runs.append(corpus_bleu([heard.get(x["id"], "") for x in recs], [x["translation_ref"] for x in recs],
                                            language=lang)["score"])
                if bench == "cvss":
                    break
            if runs:
                out.setdefault(f"{bench}:{d}", {})[f"speech:{model}"] = {"asr_bleu": round(sum(runs) / len(runs), 2),
                                                                         "seeds": len(runs)}
    print(json.dumps(out, indent=1, ensure_ascii=False))
    (Path(__file__).resolve().parents[1] / "generated" / "offline.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
