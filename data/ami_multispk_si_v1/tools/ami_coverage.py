"""AMI en->zh coverage from the processed indexes (no Lance needed): which source utterances have a translation
and a translated wav, per split and per meeting; what the missing ones look like; ihm vs sdm targets.
Writes <data>/reports/coverage_index.json and coverage_by_meeting.tsv (refuses existing files)."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.dataset as pads

D = Path(sys.argv[1])
OUT = D / "reports"
OUT.mkdir(exist_ok=True)
HES = {"UM", "UH", "HMM", "MM", "MM-HMM", "UH-HUH", "HM", "AH", "OH", "EH", "ER", "ERM", "UM-HUM", "MHM", "UH-UH", "MM-MM"}


def load(sub, kind, cols):
    t = pads.dataset(D / "index" / f"{kind}_{sub}", format="parquet", partitioning="hive").to_table(columns=cols)
    return t.to_pylist()


def is_hes(text):
    w = re.findall(r"[A-Z'\-]+", (text or "").upper())
    return bool(w) and all(x in HES for x in w)


def ecapa(r):
    try:
        return json.loads(r["selected_tts_metrics_json"])["score_by_candidate"][r["selected_tts_candidate_id"]]
    except Exception:
        return None


res, rows_by = {}, {}
for sub in ("ihm", "sdm"):
    src = load(sub, "source", ["record_id", "original_split", "meeting_id", "speaker_id", "begin_time", "end_time",
                               "transcript", "duration_ms"])
    tgt = load(sub, "chain_en_zh", ["record_id", "original_split", "translation_text", "shard_uri", "byte_offset",
                                    "byte_length", "duration_ms", "selected_mt_candidate_id", "selected_mt_score",
                                    "selected_tts_candidate_id", "selected_tts_metrics_json", "audio_id"])
    tg = {r["record_id"]: r for r in tgt}
    rows_by[sub] = (src, tg)
    per_split, per_meet = {}, defaultdict(lambda: [0, 0, 0.0, 0.0, 0, ""])
    for sp in ("train", "validation", "test"):
        S = [r for r in src if r["original_split"] == sp]
        have = [r for r in S if r["record_id"] in tg]
        miss = [r for r in S if r["record_id"] not in tg]
        bad = [tg[r["record_id"]] for r in have if not tg[r["record_id"]]["shard_uri"] or not tg[r["record_id"]]["byte_length"]
               or not (tg[r["record_id"]]["translation_text"] or "").strip()]
        hes_have = sum(is_hes(r["transcript"]) for r in have)
        words = lambda r: len(re.findall(r"[A-Za-z']+", r["transcript"] or ""))
        per_split[sp] = {
            "source_utts": len(S), "with_target": len(have), "missing": len(miss),
            "target_without_audio_or_text": len(bad),
            "hesitation_only_with_target": hes_have,
            "src_speech_h": round(sum(r["duration_ms"] for r in S) / 3.6e6, 2),
            "covered_speech_h": round(sum(r["duration_ms"] for r in have) / 3.6e6, 2),
            "missing_speech_h": round(sum(r["duration_ms"] for r in miss) / 3.6e6, 2),
            "missing_dur_s_p50": round(sorted(r["duration_ms"] for r in miss)[len(miss) // 2] / 1000, 2) if miss else None,
            "missing_le_2words": sum(words(r) <= 2 for r in miss),
            "missing_ge_6words": sum(words(r) >= 6 for r in miss),
            "missing_hesitation_only": sum(is_hes(r["transcript"]) for r in miss),
            "missing_examples": [r["transcript"] for r in miss if words(r) >= 6][:8],
            "meetings": len({r["meeting_id"] for r in S}),
            "target_sec_total_h": round(sum(tg[r["record_id"]]["duration_ms"] for r in have) / 3.6e6, 2),
            "mt_choice": {k: sum(tg[r["record_id"]]["selected_mt_candidate_id"] == k for r in have)
                          for k in ("hymt2_30b", "lmt_60_4b", "milmmt_46_4b")},
        }
        for r in S:
            m = per_meet[(sp, r["meeting_id"])]
            m[0] += 1; m[2] += r["duration_ms"] / 1000
            if r["record_id"] in tg:
                m[1] += 1; m[3] += r["duration_ms"] / 1000
            else:
                m[4] += words(r) >= 6
    res[sub] = per_split
    with open(OUT / f"coverage_by_meeting_{sub}.tsv", "x") as fh:
        fh.write("split\tmeeting\tutts\twith_target\tutt_cov\tspeech_s\tcovered_s\tspeech_cov\tmissing_ge6words\n")
        for (sp, m), v in sorted(per_meet.items()):
            fh.write(f"{sp}\t{m}\t{v[0]}\t{v[1]}\t{v[1]/v[0]:.4f}\t{v[2]:.1f}\t{v[3]:.1f}\t{v[3]/max(v[2],1e-9):.4f}\t{v[4]}\n")
    covs = sorted(v[3] / v[2] for v in per_meet.values())
    res[sub + "_meeting_speech_cov"] = {"min": round(covs[0], 4), "p10": round(covs[len(covs) // 10], 4),
                                        "p50": round(covs[len(covs) // 2], 4), "n": len(covs)}

# ihm vs sdm: same utterance (meeting, speaker, begin, end) -> same translation? target voice quality?
key = lambda r: (r["meeting_id"], r["speaker_id"], round(r["begin_time"], 2), round(r["end_time"], 2))
ih_src, ih_tg = rows_by["ihm"]; sd_src, sd_tg = rows_by["sdm"]
ih = {key(r): ih_tg[r["record_id"]] for r in ih_src if r["record_id"] in ih_tg}
sd = {key(r): sd_tg[r["record_id"]] for r in sd_src if r["record_id"] in sd_tg}
both = [k for k in ih if k in sd]
same = sum((ih[k]["translation_text"] or "").strip() == (sd[k]["translation_text"] or "").strip() for k in both)
e_ih = [ecapa(ih[k]) for k in both]; e_sd = [ecapa(sd[k]) for k in both]
pairs = [(a, b) for a, b in zip(e_ih, e_sd) if a is not None and b is not None]
res["ihm_vs_sdm"] = {
    "utts_in_both": len(both), "ihm_only": len(set(ih) - set(sd)), "sdm_only": len(set(sd) - set(ih)),
    "same_translation_text": same,
    "ecapa_mean_ihm": round(sum(a for a, _ in pairs) / len(pairs), 4),
    "ecapa_mean_sdm": round(sum(b for _, b in pairs) / len(pairs), 4),
    "ecapa_ihm_better_share": round(sum(a > b for a, b in pairs) / len(pairs), 4),
}
with open(OUT / "coverage_index.json", "x") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
