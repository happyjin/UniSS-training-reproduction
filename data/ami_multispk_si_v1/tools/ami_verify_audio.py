"""Open every AMI ihm en->zh row's translated wav and source wav from the downloaded shards and check it:
present, decodable, sample rate, duration against the index, not silent; translated/source duration ratio.
Writes <data>/reports/audio_check_rows.jsonl and audio_check.json (refuses existing files)."""
import io
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads
import soundfile as sf

D = Path(sys.argv[1])
ROOTS = {"speech_chain_all_local_en_zh_v1": D / "shards" / "target_ihm_en_zh", "clean_16k_mono_v1": D / "shards" / "source_ihm"}


def local(uri):
    # audio/processed/shards/dataset=ami/process_version=<pv>/source_subset=ihm/<rest>
    parts = uri.split("/")
    pv = next(p.split("=", 1)[1] for p in parts if p.startswith("process_version="))
    i = parts.index("source_subset=ihm")
    return ROOTS[pv].joinpath(*parts[i + 1:])


def check_one(buf, want_ms):
    try:
        x, sr = sf.read(io.BytesIO(buf), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"decode: {type(e).__name__}"}
    dur = len(x) / sr * 1000
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    out = {"sr": sr, "ch": x.shape[1], "dur_ms": round(dur), "rms": round(rms, 5)}
    if not x.size:
        return {**out, "ok": False, "why": "empty"}
    if rms < 1e-4:
        return {**out, "ok": False, "why": "silent"}
    if want_ms and abs(dur - want_ms) > 60:
        return {**out, "ok": False, "why": f"duration {dur:.0f} vs index {want_ms}"}
    return {**out, "ok": True}


def work(job):
    path, items = job
    res = []
    try:
        fh = open(path, "rb")
    except OSError:
        return [{"record_id": r, "side": side, "ok": False, "why": "shard missing"} for r, side, _, _, _ in items]
    with fh:
        for rid, side, off, ln, want in items:
            fh.seek(off)
            buf = fh.read(ln)
            if len(buf) != ln:
                res.append({"record_id": rid, "side": side, "ok": False, "why": "short read"})
                continue
            res.append({"record_id": rid, "side": side, **check_one(buf, want)})
    return res


def main():
    t = pads.dataset(D / "index" / "chain_en_zh_ihm", format="parquet", partitioning="hive").to_table(columns=[
        "record_id", "original_split", "shard_uri", "byte_offset", "byte_length", "duration_ms",
        "source_audio_shard_uri", "source_audio_byte_offset", "source_audio_byte_length", "source_audio_duration_ms",
        "translation_text"]).to_pylist()
    split = {r["record_id"]: r["original_split"] for r in t}
    jobs = defaultdict(list)
    for r in t:
        jobs[local(r["shard_uri"])].append((r["record_id"], "target", r["byte_offset"], r["byte_length"], r["duration_ms"]))
        jobs[local(r["source_audio_shard_uri"])].append((r["record_id"], "source", r["source_audio_byte_offset"],
                                                         r["source_audio_byte_length"], r["source_audio_duration_ms"]))
    with Pool(32) as p:
        rows = [x for part in p.imap_unordered(work, sorted(jobs.items(), key=lambda kv: str(kv[0]))) for x in part]
    by = {(x["record_id"], x["side"]): x for x in rows}
    summ = {}
    for sp in ("train", "validation", "test"):
        ids = [r["record_id"] for r in t if r["original_split"] == sp]
        s = {}
        for side in ("target", "source"):
            xs = [by[(i, side)] for i in ids]
            s[side] = {"rows": len(xs), "ok": sum(x["ok"] for x in xs),
                       "fail_reasons": dict(Counter(x.get("why") for x in xs if not x["ok"]).most_common(6)),
                       "sample_rates": dict(Counter(x.get("sr") for x in xs if x.get("sr"))),
                       "hours": round(sum(x.get("dur_ms", 0) for x in xs) / 3.6e6, 2)}
        ratio = [by[(i, "target")]["dur_ms"] / max(by[(i, "source")]["dur_ms"], 1) for i in ids
                 if by[(i, "target")].get("dur_ms") and by[(i, "source")].get("dur_ms")]
        ratio.sort()
        s["tgt_over_src_duration"] = {"p01": round(ratio[len(ratio) // 100], 2), "p50": round(ratio[len(ratio) // 2], 2),
                                      "p99": round(ratio[len(ratio) * 99 // 100], 2),
                                      "gt_3x": sum(r > 3 for r in ratio), "lt_0.3x": sum(r < 0.3 for r in ratio)}
        s["both_ok"] = sum(by[(i, "target")]["ok"] and by[(i, "source")]["ok"] for i in ids)
        summ[sp] = s
    with open(D / "reports" / "audio_check_rows.jsonl", "x") as fh:
        for x in rows:
            fh.write(json.dumps({**x, "split": split[x["record_id"]]}) + "\n")
    with open(D / "reports" / "audio_check.json", "x") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
