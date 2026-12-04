"""Tasks for the adapted-Thinker LocalAgreement-2 speech control (v19): 15 windows x 2 directions x 3 talker seeds.
Wavs go to /dev/shm (RAM disk); they are packed to S3 afterwards.   python make_la2bw_tasks.py <out.jsonl>"""
import json
import sys

B = "eval_outputs/uniss_qwen3_omni_v1/si_v4/realsi_la2_s0bw"
OUT = "/dev/shm/qabc_v19_la2bw_b"   # the first root, qabc_v19_la2bw, holds only empty folders of a failed start
W15 = ["0.5", "0.6", "0.75", "0.9", "1", "1.1", "1.25", "1.5", "1.75", "2", "2.5", "3", "4", "5", "6"]
with open(sys.argv[1], "x", encoding="utf-8") as fh:
    n = 0
    for seed in (0, 1, 2):
        for d in ("en2zh", "zh2en"):
            for w in W15:
                nm = ("v19la2bw" if d == "en2zh" else "v19la2bw-zh") + (f"-seed{seed}" if seed else "")
                fh.write(json.dumps({"key": f"sp_{nm}_m{w}_{d}", "blocks": f"{B}/blocks_{d}_w{w}_bw.jsonl", "direction": d,
                                     "window": float(w), "seed": seed,
                                     "out": f"{OUT}/speech/system_{nm}_m{w}/_{d}/realsi_{d}"}) + "\n")
                n += 1
print(n, "tasks")
