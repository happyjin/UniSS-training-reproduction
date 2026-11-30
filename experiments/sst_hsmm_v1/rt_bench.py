"""change 69-D: single-stream compute replay of a test run. Subset per direction (prereg): the first 100 ids (sorted) of RealSI clean
and of OBSI ood1 (minus p3_score DROP / OBSI exclusions). Items are processed one after another on one GPU; for every read of the
system's recorded trajectory (committed prefix, healing state) the requests the policy needs are re-issued exactly as in hsc31
(greedy, max 160 tokens, logprobs 1, healed regex), one llm.generate per read:
  la2  : drafter on the raw view;   la2cv: + drafter on the enhanced view;   asc: + verifier (LoRA) on the raw view
  final read: drafter only (all policies).
Per read: gen_ms (wall clock of the generate call), hsmm_ms (asc: observations + posteriors of the uncommitted positions, the
hsmm_joint numpy filter), dfn_ms (la2cv / asc: DeepFilterNet3 CPU time of the read from the views index), n_req, out_tokens.
    <vllm python> -m experiments.sst_hsmm_v1.rt_bench --root p3hk --policy asc --direction en2zh --out <jsonl>
Refuses to overwrite."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream import QWEN3, THINKER_EOS, join, units  # noqa: E402

D0 = REPO / "eval_outputs/sst_hsmm_v1"
T = REPO / "eval_outputs/mist_w3po_v1/test_robust"
WAVE17 = str(REPO / "eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05")


def subset(d):
    from experiments.mist_w3po_v1.voicecond.combo_score import jl
    from experiments.mist_w3po_v1.voicecond.test_score import EXCL
    from experiments.sst_hsmm_v1 import p3_score as PS
    meta = {m["id"]: m for m in jl(T / "data" / f"meta_{d}.jsonl")}
    out = []
    for cell in ("realsi/clean", "obsi/ood1"):
        ids = sorted(i for i, m in meta.items() if f"{m['set']}/{m['cond']}" == cell and i not in PS.DROP
                     and not (m["set"] == "obsi" and m["pair"] in EXCL[d]))
        out += ids[:100]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--policy", required=True, choices=("la2", "la2cv", "asc"))
    ap.add_argument("--direction", required=True, choices=("en2zh", "zh2en")); ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.6)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"refuse to overwrite {a.out}")
    import soundfile as sf
    from transformers import Qwen3OmniMoeProcessor
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import StructuredOutputsParams
    from experiments.uniss_qwen3_omni_v1.training.e2_batch import inference_instruction
    from experiments.sst_hsmm_v1 import hsmm_commit2 as HC
    from experiments.sst_hsmm_v1 import hsmm_joint as HN
    from experiments.mist_w3po_v1.voicecond.wave15_si_thinker_cvla import load_views
    d = a.direction; zh = d.endswith("zh")
    ids = subset(d)
    blocks = {}
    for line in open(D0 / a.root / f"thinker_{d}" / f"blocks_{d}_w1.jsonl", encoding="utf-8"):
        r = json.loads(line)
        blocks[r["id"]] = r
    items = {r["id"]: r for r in map(json.loads, open(T / "UE_abs" / "data" / f"items_{d}.jsonl", encoding="utf-8"))}
    its = []
    for i in ids:
        r = items[i]
        x, sr = sf.read(r["audio"], dtype="float32", always_2d=True)
        assert sr == 16000
        au = x.mean(axis=1)[: int(r["dur_ms"]) * 16]
        its.append({"id": i, "audio": au, "dur_ms": len(au) // 16})
    load_views(T / "views" / d, its)
    secs = {r["id"]: dict(zip(r["reads"], r.get("secs", []))) for r in map(json.loads, open(T / "views" / d / "index.jsonl", encoding="utf-8"))}
    proc = Qwen3OmniMoeProcessor.from_pretrained(QWEN3)
    tok = proc.tokenizer
    conv = [{"role": "user", "content": [{"type": "audio", "audio": "x.wav"}, {"type": "text", "text": inference_instruction()["cmn" if zh else "eng"]}]}]
    head = proc.apply_chat_template([conv], add_generation_prompt=True, tokenize=False)[0]
    vreq = LoRARequest("sap_verifier", 1, str((D0 / "v/lora/a1.0000").resolve()))
    llm = LLM(model=WAVE17, gpu_memory_utilization=a.gpu_mem, max_model_len=8192, limit_mm_per_prompt={"audio": 1}, seed=20261021,
              tensor_parallel_size=1, enable_lora=True, max_loras=1, max_lora_rank=16, lora_target_modules=["qkv_proj", "o_proj"],
              hf_overrides={"architectures": ["Qwen3OmniMoeThinkerForConditionalGeneration"]})
    HP = HN.NParams(json.load(open(D0 / "h14/params.json"))["dirs"][d]["params"])

    def tends(text):
        return {e for _, e in tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]}
    sp0 = SamplingParams(temperature=0.0, max_tokens=160, stop_token_ids=[THINKER_EOS], logprobs=1)
    w = its[0]
    for _ in range(3):                                            # warm-up (not timed)
        llm.generate([{"prompt": head, "multi_modal_data": {"audio": (w["audio"][:16000], 16000)}}] * 3, [sp0] * 3,
                     use_tqdm=False, lora_request=[None, None, vreq])
    with open(a.out, "x", encoding="utf-8") as fh:
        for it in its:
            r = blocks[it["id"]]
            n, heal_k, prev, H = 0, None, None, {}
            last = len(r["drafts"]) - 1
            for j, x in enumerate(r["drafts"]):
                t = int(x["t"]); fin = j == last
                du = units(x["draft"], zh)
                com = du[:n]
                base = com[:heal_k] if heal_k is not None else com
                suf = join(com[heal_k:], zh) if heal_k is not None else ""
                kw = dict(temperature=0.0, max_tokens=160, stop_token_ids=[THINKER_EOS], logprobs=1)
                if suf:
                    kw["structured_outputs"] = StructuredOutputsParams(regex=re.escape(suf) + r"[\s\S]*")
                sp = SamplingParams(**kw)
                P = head + join(base, zh)
                aud = it["audio"][: min(t, it["dur_ms"]) * 16]
                q, lr = [{"prompt": P, "multi_modal_data": {"audio": (aud, 16000)}}], [None]
                if not fin and a.policy in ("la2cv", "asc"):
                    q.append({"prompt": P, "multi_modal_data": {"audio": (it["v1"][t][: t * 16], 16000)}}); lr.append(None)
                if not fin and a.policy == "asc":
                    q.append({"prompt": P, "multi_modal_data": {"audio": (aud, 16000)}}); lr.append(vreq)
                t0 = time.perf_counter()
                res = llm.generate(q, [sp] * len(q), use_tqdm=False, lora_request=lr)
                gen_ms = 1000 * (time.perf_counter() - t0)
                hs_ms = 0.0
                if not fin and a.policy == "asc" and "lp0" in x:
                    t1 = time.perf_counter()
                    d1 = units(x.get("draft_v1", ""), zh); ds = units(x.get("draft_sap", ""), zh)
                    lp0 = [0.0] * n + x["lp0"]; lps = [0.0] * n + x["lps"]
                    rr, vv = HN.rel_vad(it["audio"][(t - 1000) * 16: t * 16], it["v1"][t][-16000:])
                    for i_, o_ in HC.observations(du, prev, d1, ds, lp0, lps, n).items():
                        h = H.setdefault(i_, ([], []))
                        h[1].append(HN.inputs_vec(rr, vv, len(h[0]), t, zh)); h[0].append(o_)
                    _ = [HN.posterior_stable(H[i_][0], H[i_][1], HP) for i_ in range(n, len(du)) if i_ in H]
                    hs_ms = 1000 * (time.perf_counter() - t1)
                dfn_ms = 1000 * float(secs.get(it["id"], {}).get(t, 0.0)) if (not fin and a.policy != "la2") else 0.0
                fh.write(json.dumps({"id": it["id"], "j": j, "t": t, "final": fin, "n_req": len(q), "gen_ms": round(gen_ms, 2),
                                     "hsmm_ms": round(hs_ms, 3), "dfn_ms": round(dfn_ms, 2),
                                     "out_tokens": sum(len(o.outputs[0].token_ids) for o in res)}) + "\n")
                new = x.get("cv_new", 0) if not fin else len(du) - n
                if not fin and new > 0 and zh:
                    L = n + new; te = tends(join(du, zh))
                    if len(join(du[:L], zh)) in te:
                        heal_k = None
                    else:
                        k0 = L - 1
                        while k0 > 0 and len(join(du[:k0], zh)) not in te:
                            k0 -= 1
                        heal_k = k0
                n += max(0, new)
                prev = du
            fh.flush()
    print("done", len(its), flush=True)


if __name__ == "__main__":
    main()
