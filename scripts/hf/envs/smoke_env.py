"""Import the key packages of one env with that env's own interpreter (no GPU). Prints SMOKE_OK or SMOKE_FAIL.

    <env>/bin/python smoke_env.py <name>
"""
import importlib
import sys

MODS = {
    "uniss-eval": ["torch", "transformers", "vllm", "flash_attn", "transformer_engine", "sacrebleu", "funasr", "stopes"],
    "uniss-train": ["torch", "transformers", "transformer_engine", "flash_attn"],
    "qwen3omni": ["torch", "transformers", "transformer_engine"],
    "vllm_omni_030": ["torch", "transformers", "vllm", "vllm_omni"],
    "nemo_diar": ["torch", "nemo", "nemo.collections.asr"],
    "align_omni_v1": ["torch", "sentence_transformers", "faiss", "nltk"],
    "tts_schemes": ["torch", "transformers"],
    "comet": ["torch", "comet"],
    "hysimulmt": ["torch", "vllm", "simulinfer"],
    "s2st_baselines": ["torch", "fairseq2", "seamless_communication", "simuleval"],
    "xtranslator": ["torch", "vllm", "qwen_asr", "df", "x_voice"],
    "uniss-formal-align-v1": ["torch", "transformers"],
    "multi_speaker": ["torch", "vllm", "transformers"],
}
name = sys.argv[1]
bad = []
for m in MODS[name]:
    try:
        mod = importlib.import_module(m)
        print("ok  ", m, getattr(mod, "__version__", ""))
    except Exception as e:  # noqa: BLE001
        bad.append(m)
        print("FAIL", m, type(e).__name__, str(e)[:200])
print(("SMOKE_OK " if not bad else "SMOKE_FAIL ") + name + " " + sys.version.split()[0] + (" " + ",".join(bad) if bad else ""))
