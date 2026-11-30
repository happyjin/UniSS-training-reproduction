"""change 70 amendment (ext_hystd / ext_hysc): Hy-SimulMT's committed blocks on the v2 test items spoken by Hy-SimulMT's own
speech back end (SimulInfer: Qwen3-TTS-12Hz-0.6B-Base, x-vector clone of the source speaker), with the settings of
experiments/baselines_hysimulmt_qwen3tts_v1 (make_jobs.py rules; tts_worker.py unchanged does the synthesis):
  jobs      one request per block whose stripped text has an alphanumeric character; reference = source audio from 0 to the
            first commit (>= 1 s), peak-normalised as SimulInfer SourceVoice; blocks sorted by text length, batches of 32,
            torch seed 20261112 + batch index (one seed); language Chinese / English
  assemble  per item: blocks in write order, block audio 24 kHz -> 16 kHz (librosa default), unspeakable blocks 0 ms;
            results.jsonl in si_infer shape (blocks write_ms / text / dur_ms / final, speech_path = blocks concatenated)
    PYTHONPATH=. venvs/tts_schemes/bin/python experiments/sst_hsmm_v1/ext_hytts.py jobs
    PYTHONPATH=. venvs/tts_schemes/bin/python experiments/sst_hsmm_v1/ext_hytts.py assemble
Refuses to overwrite."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
R = REPO / "eval_outputs/sst_hsmm_v1/ext/hytts"
HY = REPO / "eval_outputs/sst_hsmm_v1/ext/hy"
T = REPO / "eval_outputs/mist_w3po_v1/test_robust/UE_abs/data"
POINTS = ("hy-std-w4", "hy-sc-w4")
LANGUAGE = {"en2zh": "Chinese", "zh2en": "English"}


def speakable(text):
    return any(c.isalnum() for c in text)


def reference(wav):
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if 1e-4 <= peak and (peak < 0.5 or peak > 0.95):
        wav = wav * (0.7 / peak)
    return wav.astype(np.float32)


def items(d):
    return {r["id"]: r for r in map(json.loads, open(T / f"items_{d}.jsonl", encoding="utf-8"))}


def jobs():
    jp = R / "jobs.jsonl"
    if jp.exists():
        raise SystemExit(f"refuse to overwrite {jp}")
    out = []
    for p in POINTS:
        for d in ("en2zh", "zh2en"):
            it = items(d); blocks = []
            for r in map(json.loads, open(HY / p / f"blocks_{d}_w1.jsonl", encoding="utf-8")):
                if not r["blocks"]:
                    continue
                x, sr = sf.read(it[r["id"]]["audio"], dtype="float32", always_2d=True)
                assert sr == 16000
                wav = x.mean(axis=1)
                first = r["blocks"][0]["write_ms"]
                ref = R / "refs" / p / d / f"{r['id']}.wav"
                ref.parent.mkdir(parents=True, exist_ok=True)
                buf = io.BytesIO(); sf.write(buf, reference(wav[: max(first, 1000) * 16]), 16000, format="WAV", subtype="PCM_16")
                with open(ref, "xb") as fh:
                    fh.write(buf.getvalue())
                for k, b in enumerate(r["blocks"]):
                    t = b["text"].strip()
                    if speakable(t):
                        blocks.append({"id": r["id"], "k": k, "text": t, "ref": str(ref.relative_to(REPO))})
            blocks.sort(key=lambda b: (len(b["text"]), b["id"], b["k"]))
            for n, i in enumerate(range(0, len(blocks), 32)):
                out.append({"job": f"{p}_{d}_s0_b{n:04d}", "point": p, "direction": d, "seed": 0, "torch_seed": 20261112 + n,
                            "language": LANGUAGE[d], "out": str((R / "tts" / p / d).relative_to(REPO)), "blocks": blocks[i: i + 32]})
            print(p, d, "tts blocks", len(blocks), flush=True)
    with open(jp, "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print("jobs", len(out))


def assemble():
    import librosa
    for p in POINTS:
        for d in ("en2zh", "zh2en"):
            out = R / p / d
            if out.exists():
                raise SystemExit(f"refuse to overwrite {out}")
            done = {}
            for f in sorted((R / "tts" / p / d / "done").glob("*.json")):
                for b in json.load(open(f))["blocks"]:
                    done[(b["id"], b["k"])] = b
            it = items(d)
            (out / "wav").mkdir(parents=True)
            rows = []
            for r in map(json.loads, open(HY / p / f"blocks_{d}_w1.jsonl", encoding="utf-8")):
                src = it[r["id"]]
                pieces, blocks = [], []
                for k, b in enumerate(r["blocks"]):
                    s = done.get((r["id"], k))
                    piece = np.zeros(0, dtype=np.float32)
                    if s is not None:
                        w24, sr24 = sf.read(REPO / s["wav"], dtype="float32")
                        piece = librosa.resample(w24, orig_sr=sr24, target_sr=16000).astype(np.float32) if w24.size else piece
                    pieces.append(piece)
                    blocks.append({"write_ms": int(b["write_ms"]), "text": b["text"], "final": bool(b.get("final")), "dur_ms": int(len(piece) / 16),
                                   "tts": s is not None})
                speech = np.concatenate(pieces) if pieces else np.zeros(320, dtype=np.float32)
                sp = out / "wav" / f"{r['id']}_speech.wav"
                sf.write(sp, speech if speech.size else np.zeros(320, dtype=np.float32), 16000)
                rows.append({"id": r["id"], "mode": "si", "name": r["id"], "translation_ref": src["translation"],
                             "transcription_ref": src.get("src_text", ""), "translated_text": r["translation"],
                             "speech_path": str(sp), "audio_path": str(sp), "source_audio_path": src["audio"],
                             "source_duration_ms": int(src["dur_ms"]), "blocks": blocks, "error": None if r["blocks"] else "no output"})
            with open(out / "results.jsonl", "x", encoding="utf-8") as fh:
                fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
            missing = sum(1 for r in map(json.loads, open(HY / p / f"blocks_{d}_w1.jsonl", encoding="utf-8"))
                          for k, b in enumerate(r["blocks"]) if speakable(b["text"].strip()) and (r["id"], k) not in done)
            print(p, d, "rows", len(rows), "speakable blocks without audio", missing, flush=True)


if __name__ == "__main__":
    {"jobs": jobs, "assemble": assemble}[sys.argv[1]]()
