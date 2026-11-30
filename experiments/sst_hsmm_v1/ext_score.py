"""change 70: score an external system that synthesises its own speech (SeamlessStreaming, Qwen3-Omni native offline,
X-Translator) with OUR playback simulator. Input <run>/results.jsonl (si_infer-shaped rows) + <run>/asr_speech.jsonl (speech-only
ASR, as for our systems). Rows are normalised for the player: speech_at_ms = cumulative block durations (the speech file is the
blocks concatenated without waits), the last block final; a row without blocks (offline output) gets one block written at the
source end. Then s0_apply --policy dip (as in testing) -> <run>/play.jsonl, and <run>/per_item.jsonl with
{id, asr, text, d1, d2, EndOffset, NP_in, PT_in} for v2_boot (system name ext:<name>/<run dir>).
    PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.ext_score --run <dir> --dir en2zh [--text-key translated_text]"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import soundfile as sf

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--dir", required=True, choices=("en2zh", "zh2en"))
    ap.add_argument("--text-key", default="translated_text")
    a = ap.parse_args()
    run = Path(a.run)
    play_dir = run / "play_in"
    if play_dir.exists() or (run / "per_item.jsonl").exists() or (run / "play.jsonl").exists():
        raise SystemExit(f"refuse to overwrite {play_dir}")
    rows = [json.loads(l) for l in open(run / "results.jsonl", encoding="utf-8") if l.strip()]
    out_rows, nfix = [], 0
    for r in rows:
        if r.get("error"):
            continue
        r = dict(r)
        bl = [dict(b) for b in (r.get("blocks") or [])]
        if not bl:
            info = sf.info(r["speech_path"]); dur = int(round(info.frames * 1000 / info.samplerate))
            bl = [{"write_ms": int(r["source_duration_ms"]), "text": r.get(a.text_key, ""), "dur_ms": dur}]
            nfix += 1
        at = 0
        for b in bl:
            b["speech_at_ms"] = at; at += int(b["dur_ms"]); b["final"] = False
            b.setdefault("text", "")
        bl[-1]["final"] = True
        r["blocks"] = bl
        out_rows.append(r)
    play_dir.mkdir(parents=True)
    import numpy as np  # the player's reader (wave) needs 16 kHz PCM16: convert other formats (e.g. float WAV of Qwen3-Omni)
    for r in out_rows:
        for k in ("speech_path", "source_audio_path"):
            info = sf.info(r[k])
            if info.subtype != "PCM_16" or info.samplerate != 16000 or info.channels != 1:
                x, sr = sf.read(r[k], dtype="float32", always_2d=True); x = x.mean(axis=1)
                if sr != 16000:
                    import librosa
                    x = librosa.resample(x, orig_sr=sr, target_sr=16000)
                q = play_dir / "pcm16" / k / f"{r['id']}.wav"; q.parent.mkdir(parents=True, exist_ok=True)
                sf.write(q, np.clip(x, -1, 1), 16000, subtype="PCM_16"); r[k] = str(q.resolve()); nfix += 0
    with open(play_dir / "results.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
    subprocess.run([sys.executable, "-m", "experiments.voice_onset_v1.s0_apply", "--run", str(play_dir), "--dir", a.dir, "--policy", "dip",
                    "--out", str(run / "play.jsonl"), "--procs", "32"], check=True, cwd=REPO,
                   env={"PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
    asr = {r["id"]: r.get("asr_text", "") for r in map(json.loads, open(run / "asr_speech.jsonl", encoding="utf-8"))}
    txt = {r["id"]: r.get(a.text_key, "") for r in out_rows}
    n = 0
    with open(run / "per_item.jsonl", "x", encoding="utf-8") as fh:
        for p in map(json.loads, open(run / "play.jsonl", encoding="utf-8")):
            if p.get("D2") is None:
                continue
            i = p["id"]
            fh.write(json.dumps({"id": i, "asr": asr.get(i, ""), "text": txt.get(i, ""), "d1": p["D1"] / 1000, "d2": p["D2"] / 1000,
                                 **{k: (p.get(k) if p.get(k) is not None else 0.0) for k in ("EndOffset", "NP_in", "PT_in", "NC", "PT_all", "n_pause")}},
                                ensure_ascii=False) + "\n")
            n += 1
    print("rows", len(rows), "scored", n, "single-block (offline) rows", nfix, flush=True)


if __name__ == "__main__":
    main()
