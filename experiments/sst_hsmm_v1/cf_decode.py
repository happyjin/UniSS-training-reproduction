"""change 69-A: counterfactual final translations. For every non-final read t of a rollout (blocks file; reads with "lp0" only, as
hsmm_anchor.walk), freeze the prefix committed AFTER read t's decision (L = n + cv_new units of that read's draft d0), stop
committing, and let the drafter translate the WHOLE audio greedily from it: prompt = drafter head + d0[:k0], k0 = the last
token boundary of d0's text at or before L (zh; en: k0 = L), the rolled-back span d0[k0:L] enforced by structured decoding and
stripped (= hsc boundary healing). cf = join(d0[:L]) + continuation. Rows {"id", "t", "L", "k0", "cf", "ok"}.
--before (P1 on-policy calibration): L = n, the prefix committed before read t's decision.
    <vllm python> -m experiments.sst_hsmm_v1.cf_decode --blocks <blocks.jsonl> --items <items.jsonl> --direction d --out <jsonl>
Refuses to overwrite."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream import QWEN3, THINKER_EOS, join, units  # noqa: E402

WAVE17 = str(REPO / "eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--direction", required=True, choices=("en2zh", "zh2en")); ap.add_argument("--out", required=True)
    ap.add_argument("--thinker", default=WAVE17); ap.add_argument("--gpu-mem", type=float, default=0.6)
    ap.add_argument("--before", action="store_true", help="P1 on-policy: freeze the prefix committed BEFORE read t (L = n)")
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refuse to overwrite {a.out}")
    import soundfile as sf
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from experiments.uniss_qwen3_omni_v1.training.e2_batch import inference_instruction
    zh = a.direction.endswith("zh")
    proc = Qwen3OmniMoeProcessor.from_pretrained(QWEN3)
    tok = proc.tokenizer
    instr = inference_instruction()["cmn" if zh else "eng"]
    conv = [{"role": "user", "content": [{"type": "audio", "audio": "x.wav"}, {"type": "text", "text": instr}]}]
    head = proc.apply_chat_template([conv], add_generation_prompt=True, tokenize=False)[0]
    items = {r["id"]: r for r in map(json.loads, open(a.items, encoding="utf-8"))}

    def tends(text):
        return {e for _, e in tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]}

    reqs, meta, audio = [], [], {}
    for line in open(a.blocks, encoding="utf-8"):
        r = json.loads(line)
        it = items[r["id"]]
        if r["id"] not in audio:
            x, sr = sf.read(it["audio"], dtype="float32", always_2d=True)
            assert sr == 16000, it["audio"]
            audio = {r["id"]: x.mean(axis=1)[: int(it["dur_ms"]) * 16]}
        au = (audio[r["id"]], 16000)
        n = 0
        for x in r["drafts"][:-1]:
            if "lp0" not in x:
                continue
            d0 = units(x["draft"], zh)
            L = n if a.before else n + x["cv_new"]
            k0 = L
            if zh and L > 0:
                te = tends(join(d0, zh))
                while k0 > 0 and len(join(d0[:k0], zh)) not in te:
                    k0 -= 1
            suf = join(d0[k0:L], zh) if k0 < L else ""
            kw = dict(temperature=0.0, max_tokens=256, stop_token_ids=[THINKER_EOS])
            if suf:
                kw["structured_outputs"] = StructuredOutputsParams(regex=re.escape(suf) + r"[\s\S]*")
            reqs.append(({"prompt": head + join(d0[:k0], zh), "multi_modal_data": {"audio": au}}, SamplingParams(**kw)))
            meta.append((r["id"], x["t"], L, k0, join(d0[:L], zh), suf))
            n = n + x["cv_new"]
    print("requests", len(reqs), flush=True)
    llm = LLM(model=a.thinker, gpu_memory_utilization=a.gpu_mem, max_model_len=8192, limit_mm_per_prompt={"audio": 1},
              seed=20261130, tensor_parallel_size=1)
    res = llm.generate([q for q, _ in reqs], [s for _, s in reqs], use_tqdm=False)
    nbad = 0
    with open(a.out, "x", encoding="utf-8") as fh:
        for (i, t, L, k0, base, suf), o in zip(meta, res):
            txt = o.outputs[0].text
            ok = txt.startswith(suf)
            cont = txt[len(suf):] if ok else ""
            sep = "" if zh or not base or cont[:1].isspace() or cont[:1] in ",.;:!?)" else " "
            nbad += int(not ok)
            fh.write(json.dumps({"id": i, "t": t, "L": L, "k0": k0, "cf": base + sep + cont, "ok": ok}, ensure_ascii=False) + "\n")
    print("done", len(meta), "constraint failures", nbad, flush=True)


if __name__ == "__main__":
    main()
