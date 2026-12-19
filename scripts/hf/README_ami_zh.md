---
license: cc-by-4.0
language:
- zh
- en
tags:
- speech-translation
- simultaneous-interpretation
- multi-speaker
---

# AMI Chinese data for MIST

Derived data used by the MIST paper ("Who Said What, and When It Is Heard: A Playback-Queue CRF for Speaker-Attributed
Simultaneous Meeting Interpretation"). The source corpus is the AMI Meeting Corpus (IHM configuration of the Hugging
Face dataset `edinburghcstr/ami`), released under CC BY 4.0. How each file is built and used is described in the
companion code repository, `docs/reproduce/MIST_reproduction.zh-CN.md` (§5 data, §6 training, §8 scoring).

Everything sits under `ami_multispk_si_v1/`, which maps to `data/ami_multispk_si_v1/` in the code repository.

| Path | Size | Content |
|---|---|---|
| `annotations/ihm_all/` | 169 MB | Per-utterance Chinese translations (three MT candidates and the selected one), TTS selection, TTS ASR error rates and quality scores (parquet). |
| `index/` | 87 MB | Utterance indexes for the source and the En→Zh chain (parquet). |
| `shards/target_ihm_en_zh/` | 16 GB | Synthesized Chinese speech of the selected translations (VoxCPM2, voice cloned from each utterance's own source audio), tar shards. |
| `session_audio/zh_mix_v8/` | 11 GB | Chinese meetings re-voiced with the base Talker: the source audio of all Zh→En experiments. One sampled realisation; results are comparable to the paper only with this copy. |
| `zh_mix_v8/`, `zh_mix_v6/exclude.jsonl`, `zh_fa_v6/` | 0.1 GB | Mixing plan and audit of the Chinese meetings, exclusion list, Chinese forced alignments. |
| `diar/` | 0.6 GB | Diarization outputs (RTTM + posteriors) used by the online systems. |
| `en_norm_v1.jsonl`, `meetings.json` | 22 MB | Normalized English references; meeting split (train / validation / test). |
| `e2e_*` | ~1.5 GB | Thinker training rows, test / validation windows with references, and per-window speaker posteriors packed as `post.tar` (untar in place). Window audio is not included; the row builders in the guide regenerate it from the AMI audio and `session_audio/zh_mix_v8`. Paths inside the rows are absolute paths of the author's machine; rewrite the prefix to your checkout. |

AMI source audio is not included; download it from `edinburghcstr/ami`.

## Licence and use

AMI is CC BY 4.0. The translations were produced with third-party MT models (Hy-MT2-30B-A3B, NiuTrans LMT-60-4B,
MiLMMT-46-4B) and the synthesized speech clones the voices of AMI participants; check the terms of those models and
the appropriateness of releasing voice clones before any redistribution. Research use only.
