"""change 70 (v2hystd / v2hysc): Hy-SimulMT-30B-A3B through SimulInfer's own policy on the v2 test items (UE_abs, whole files =
dur_ms), one VLLMSession per item, exactly as experiments/baselines_hysimulmt_v1/hy_realsi.py (settings_for, run_one, blocks_of
imported unchanged). Writes <out>/events_<d>.jsonl and <out>/blocks_<d>_w1.jsonl in our test format {id, translation, blocks}
(translation = the concatenated committed text). Refuses to overwrite.
    venvs/hysimulmt/bin/python experiments/sst_hsmm_v1/ext_hy.py --direction en2zh --point hy-std-w4 --url http://127.0.0.1:18816/v1 --out <dir>"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/baselines_hysimulmt_v1"))
import hy_realsi as HY  # noqa: E402

T = REPO / "eval_outputs/mist_w3po_v1/test_robust/UE_abs/data"


async def main_async(a):
    from simulinfer.translation import ChatAPI
    settings, model = HY.settings_for(a.point, a.url)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ev, bl = out / f"events_{a.direction}.jsonl", out / f"blocks_{a.direction}_w1.jsonl"
    for p in (ev, bl):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    api = ChatAPI(model, settings, "target_only", HY.SIMUL_DIR[a.direction])
    try:
        print("preflight", json.dumps(await api.check(), ensure_ascii=False), flush=True)
    finally:
        await api.close()
    items = [json.loads(l) for l in open(T / f"items_{a.direction}.jsonl", encoding="utf-8")]
    wavs = {}
    for it in items:
        x, sr = sf.read(it["audio"], dtype="float32", always_2d=True)
        assert sr == 16000
        wavs[it["id"]] = np.ascontiguousarray(x.mean(axis=1)[: int(it["dur_ms"]) * 16], dtype=np.float32)
    sem = asyncio.Semaphore(a.concurrency)
    t0 = time.time()
    tasks = [asyncio.create_task(HY.run_one(it, wavs[it["id"]], settings, model, a.direction, sem)) for it in items]
    rows = {}
    for n, fut in enumerate(asyncio.as_completed(tasks), 1):
        r = await fut; rows[r["id"]] = r
        if n % 200 == 0:
            print(f"{n}/{len(items)} {time.time() - t0:.0f} s", flush=True)
    tgt_en = a.direction == "zh2en"
    nerr = 0
    with open(ev, "x", encoding="utf-8") as fe, open(bl, "x", encoding="utf-8") as fb:
        for it in items:
            r = rows[it["id"]]; nerr += int(bool(r["error"]))
            fe.write(json.dumps(r, ensure_ascii=False) + "\n")
            blocks, _ = HY.blocks_of(r["events"], r["dur_ms"], tgt_en)
            fb.write(json.dumps({"id": it["id"], "translation": "".join(b["text"] for b in blocks).strip(), "blocks": blocks},
                                ensure_ascii=False) + "\n")
    print("DONE", a.point, a.direction, len(items), "errors", nerr, f"{time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True, choices=("en2zh", "zh2en")); ap.add_argument("--point", required=True, choices=tuple(HY.GRID))
    ap.add_argument("--url", required=True); ap.add_argument("--out", required=True); ap.add_argument("--concurrency", type=int, default=48)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
