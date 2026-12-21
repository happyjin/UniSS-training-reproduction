---
license: other
tags:
- simultaneous-speech-translation
- speech-to-speech-translation
---

# Checkpoints for three simultaneous speech translation papers

This repository holds the self-trained weights behind three papers. The code, data-building scripts and step-by-step
reproduction guides are in the companion GitHub repository under `docs/reproduce/`:

| Paper | Guide |
|---|---|
| When to Speak: Queue-Aware Amortized Bayesian Commitment for Simultaneous Speech-to-Speech Translation (QABC) | `docs/reproduce/QABC_reproduction.zh-CN.md` |
| Who Said What, and When It Is Heard: A Playback-Queue CRF for Speaker-Attributed Simultaneous Meeting Interpretation (MIST) | `docs/reproduce/MIST_reproduction.zh-CN.md` |
| Commit What Will Survive: Anchored Survival Estimation for Simultaneous Speech Translation (SST-HSMM) | `docs/reproduce/SST_HSMM_reproduction.zh-CN.md` |

Public base models are not copied here; download them from their own pages: `Qwen/Qwen3-Omni-30B-A3B-Instruct`
(Thinker base) and `cmots/UniSS` (Talker codec and tokenizer).

## Layout

Each directory mirrors the path the scripts expect in the code repository (shown on the right). After downloading,
put each directory back at that path, or pass its location through the script arguments listed in the guides.

| Directory here | Size | What it is | Path in the code repository |
|---|---|---|---|
| `shared/talker_t1c/` | 3.5 GB | Base streaming Talker T1c (full model). Used by all speech results of all three papers. | `eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/` |
| `qabc/thinker_lora/op_v3_s{0..4}/iter_0000200/` | 18 MB each | QABC adapter LoRAs, seeds 0–4 (step 200). Merge into the Thinker with the guide's merge command (QABC §6.5). | `checkpoints/uniss_qwen3_omni_v1/thinker_op_v3*/iter_0000200/` |
| `qabc/thinker_lora/op_v3_s0/iter_0000{400,600,800}/` | 18 MB each | Later checkpoints of seed 0, for the dev checkpoint selection (QABC §6.6) and the "4 ckpts" ablation row. | `checkpoints/uniss_qwen3_omni_v1/thinker_op_v3_20261023T213631Z/iter_0000{400,600,800}/` |
| `qabc/prior_head/head_cons_all.pt` | 0.2 MB | Prior head used by the TTB policy. | `data/unist_simul_thinker_v1/p1/heads/` |
| `shared/talker_r2/uniss/` | 3.75 GB | Talker chain step 1 (R2): UniSS fine-tuned offline; frozen teacher of T1b/T1c and init of T1b (QABC §6.1). Original export. | `eval_outputs/uniss_qwen3_omni_v1/e2_clean1_kl05_teacher_20261021T095400Z/full_iter2000_natclip_loop8_min30/export/uniss/` |
| `shared/talker_t1b/uniss/` | 3.75 GB | Talker chain step 2 (T1b, step 1000): init of T1c (QABC §6.2). Original export. | `eval_outputs/uniss_qwen3_omni_v1/si_t1b_20261021T164343Z/probe_iter0001000/export/uniss/` |
| `qabc/consensus_lora/thinker_sd_v{1,2}_*/iter_*/` | 18 MB each | The two consensus-label adapter LoRAs (ablation table only; QABC §6.5). | `checkpoints/uniss_qwen3_omni_v1/thinker_sd_v1_20261022T101727Z/`, `thinker_sd_v2_20261022T113337Z/` |
| `qabc/calib_prior_head/prior_oracle_noagree_v1_20261023T131754Z/` | 71 KB | Megatron checkpoint of the prior network behind `tab:calib`; export with `export_commit_head.py` (QABC §8.5). | `checkpoints/uniss_qwen3_omni_v1/prior_oracle_noagree_v1_20261023T131754Z/` |
| `mist/thinker_lora/thinker_gstar_*/iter_*/` | 66 MB each | MIST Thinker LoRAs (Megatron distributed checkpoints, last step of each run): offline, offline with speaker tokens zeroed, single-direction En→Zh / Zh→En, speaker-blind En→Zh / Zh→En. | `checkpoints/uniss_qwen3_omni_v1/<run>/` |
| `mist/thinker_lora/joint_v8h6k_20261113T073658Z/iter_0006000/` | 0.46 GB | Deadline Thinker (text of MIST and baseline B), step 6000, includes optimizer state. | `checkpoints/mist_w3po_v1/<run>/` |
| `mist/a_prime/*/step_*/` | 0.13 GB each | A′ Thinkers that produced the PA Talker's training text (Zh→En step 3000, En→Zh step 2000); LoRA and extra tensors only. | `eval_outputs/mist_w3po_v1/crf/train/<run>/ckpt/` |
| `mist/talker/<run>/export[_i0400]/` | 3.5 GB each | Twelve MIST Talkers: PA (both directions), quality-only control (both directions), budget sweep (3 budgets × 2 directions), local-only teacher (both directions). Zh→En uses step 1200 (`export`), En→Zh step 400 (`export_i0400`). | `eval_outputs/mist_w3po_v1/talker_crf/<run>/` |
| `sst_hsmm/voice_encoder/encoder.pt` | 40 MB | Voice encoder V1. | `eval_outputs/mist_w3po_v1/voicecond_idea1/m2/ctrl/` |
| `sst_hsmm/voice_filter/model.pt` | 0.2 MB | Voice filter. | `eval_outputs/voice_onset_v1/p1/train/` |
| `sst_hsmm/enc_adapter/` | 21 MB | Noise-robust encoder adapter (`run_enc`) and the half-strength config (`run_enc_wise05`). Merge with the guide's command (SST-HSMM §6.1). | `eval_outputs/mist_w3po_v1/wave17/` |
| `sst_hsmm/lm_adapter/run_unist/` | 54 MB | LM-layer adapter (appendix control). | `eval_outputs/mist_w3po_v1/wave14/run_unist/` |
| `sst_hsmm/verifier_lora/a1.0000/` | 54 MB | Support verifier LoRA (PEFT format). | `eval_outputs/sst_hsmm_v1/v/lora/a1.0000/` |

| `public_mirror/modelscope/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch/` | 0.9 GB | Private mirror of the ModelScope Paraformer-large zh model behind every Chinese ASR-BLEU (Apache-2.0). ModelScope only offers `master`, so the exact copy the author used is kept here. | `$MODELSCOPE_CACHE/models/iic--speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch/snapshots/master/` |
| `public_mirror/modelscope/iic/speech_campplus_sv_zh-cn_16k-common/` | 28 MB | Mirror of ModelScope CAM++ zh (Apache-2.0), speaker embedding of the X-Translator baseline. | `$J/models/xtranslator/campplus/` |
| `public_mirror/stopes/AutoPCP-multilingual-v2/` | 44 MB | Mirror of the stopes AutoPCP-multilingual-v2 comparator (prosody preservation score). | `$J/evaluation_models/AutoPCP-multilingual-v2/` |

Exact revisions of every public Hugging Face model used are in `docs/reproduce/envs/public_models.tsv` of the code repository; sha256 of the mirrored files in `docs/reproduce/envs/public_mirror_sha256.tsv`.

Merged 66 GB Thinkers are not uploaded; the guides show how to rebuild them from the LoRAs and the public base model.

## Licence

These weights are fine-tuned from Qwen3-Omni and UniSS and inherit their licences; some training data
(UniST) is CC-BY-NC-4.0, so use is limited to non-commercial research.
