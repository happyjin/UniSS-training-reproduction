---
license: other
tags:
- speech-translation
- simultaneous-interpretation
---

# Training data for three simultaneous speech translation papers

Training data (and test sets that cannot be rebuilt from public sources) of QABC, MIST and SST-HSMM, packed as tar
shards of at most 10 GB. The companion code repository explains how each file is built and used:
`docs/reproduce/{QABC,MIST,SST_HSMM}_reproduction.zh-CN.md`, section 5 (data) and section 6 (training).
Model weights are in `happyjason/simul-s2st-checkpoints`; MIST's AMI Chinese data (translations, synthesized speech,
redubbed meetings, rows and windows) is in `happyjason/simul-s2st-ami-zh`.

## Use

Every member is stored under its path relative to the root of the code repository. Extract in that root:

```bash
cd UniSS
for t in /path/to/download/<bundle>-*.tar; do tar -xf "$t"; done
for t in /path/to/download/<bundle>-*.tar.zst; do zstd -dc "$t" | tar -xf -; done   # text-heavy bundles are zstd-compressed
```

Each bundle has a `<bundle>.index.tsv` listing every member, its shard and its size. Rows files contain absolute
paths of the author's machine (`/opt/dlami/nvme/jasonleeeli/projects/UniSS/...`); rewrite that prefix to your
checkout, e.g. `sed -i "s#/opt/dlami/nvme/jasonleeeli/projects/UniSS#$PWD#g" <rows files>`.

## Bundles

| Bundle | Paper | Content |
|---|---|---|
| `shared/stage_a_source_subset` | QABC, MIST, SST-HSMM | The 79,704 UniST source utterances (16 kHz FLAC, decoded from UniST codec tokens) that the training rows of the three papers reference, out of 1.5 M. |
| `qabc/unist_talker_index` | QABC (and the base Talker of all three) | Training indexes of the Talker R2 → T1b → T1c (clean index, simultaneous labels, streaming train indexes). The Talker reads codec tokens from the public UniST parquet files, which are not copied here. |
| `qabc/adapter_rows` | QABC | Adapter training rows (oracle-prefix and self-distillation variants), dev items and shards. |
| `mist/ami_window_audio` | MIST | Cut audio windows of AMI (English) and of the redubbed Chinese meetings, referenced by the Thinker rows in `simul-s2st-ami-zh`. |
| `mist/windows` | MIST | Online decoding windows of the train-16 / dev / test meetings (AMI, AliMeeting eval, OBSI), with audio. |
| `mist/talker_crf_rows` | MIST | Training rows of the PA Talker, the quality-only control and the budget sweep (CRF posteriors). |
| `mist/a_prime_sched` | MIST | Training schedules of the two A′ Thinkers. |
| `sst_hsmm/wave14_data` | SST-HSMM | Training rows and clips of the encoder adapter and the LM adapter. |
| `sst_hsmm/verifier_data` | SST-HSMM | Support-verifier training data and filter rollouts. |
| `sst_hsmm/verifier_p4_premixed` | SST-HSMM | The 16,000 pre-mixed verifier training samples (the mixing statistics behind them are not released, so they are shipped instead). |
| `sst_hsmm/voice_filter_data` | SST-HSMM | Embeddings and rollouts the voice filter is trained on. |
| `sst_hsmm/test_dev_bench` | SST-HSMM | The built OBSI test and dev benches (clean / id2 / ood1 mixtures, background pools from MUSAN, FSD50K, ESC-50, FMA, DEMAND), OOD single-speaker slices, RealSI noisy segments, OOD raw sources. `bench/meta/stats.json` is not included. |
| `qabc/decode_outputs` (zst) | QABC | Text outputs (hypotheses, ASR transcripts, metrics, logs; no audio) of every decode the paper's tables and figures are computed from, so the analysis scripts run without a GPU. |
| `mist/alimeeting_refs` (zst) | MIST | AliMeeting test/eval references, MT items and audit, utterance lists, diarization outputs, posteriors, reference windows, and the DiariST human reference windows (CC BY-SA 4.0). |
| `mist/alimeeting_session_audio` | MIST | Near-field mixed session audio of the AliMeeting test and eval meetings used by the windows. |
| `mist/windows_extra` (zst) | MIST | The detector chunk windows and the Zh→En dev chunk windows. |
| `mist/overlap_study` (zst) | MIST | Decodes and scores of the overlap study (gstar v7/v8 online runs). |
| `mist/online_v6_windows` | MIST | Online windows of the overlap study (En→Zh, Zh→En, AliMeeting). |
| `mist/decode_outputs` (zst) | MIST | Text outputs of all MIST decodes and Talker runs (hypotheses, Talker inputs and candidates, ASR, metrics; no audio), incl. the train-16 decodes the CRF rows are built from. |
| `mist/control_speech_text` (zst) | MIST | Text outputs of the 98 control speech runs (fixed offsets, budget sweep, BON, local, CRF variants), read from the backup tars. |
| `mist/analysis_intermediates` (zst) | MIST | Latency, pause and quality (UTMOS/SIM) intermediates, second-recognizer and COMET scores, text-latency (`crf/t_eval`) outputs. |
| `mist/v8_appendix_inputs` (zst) | MIST | Non-audio outputs of the v8 appendix studies (`gstar_v8_20261103/{b5,b6,b7,b8,c2,latency}`) that `make_tables_v8.py` reads for the `v8:*` macros. |
| `mist/provenance_extras` (zst) | MIST | Inputs of frozen macros and uncompiled tables (`v6:caus`, the rest of `macros_v10.tex`, `v8:lag:ali`), so every generated file regenerates byte-identical. |
| `sst_hsmm/dev_audio` | SST-HSMM | The cvdev clean/noisy audio and manifests (wave1_K2K3K5, wave2_S1) used for dev selection and appendix B. |
| `sst_hsmm/test_robust_scoring` | SST-HSMM | Test items and the B / UE / UE_mbr / UE_abs outputs the scorers and playback simulator read (with the Talker wavs). |
| `sst_hsmm/v2_test_outputs` (zst) | SST-HSMM | Text outputs of the 30 p3v2* test runs (playback, metrics, blocks, Talker results; no audio). |
| `sst_hsmm/analysis_inputs` (zst) | SST-HSMM | External-system per-item scores, counterfactual fit inputs (v2fit cf/cfb, seqs), v2stats and the pfb0 dev blocks. |
| `sst_hsmm/hk_test_outputs` (zst) | SST-HSMM | Text outputs of the p3hk / p3hk2 test runs (ASC-recorded labels; used by the main and ladder bootstraps, COMET and the compute table) and of p3h8 / p3x (zero-shot ablation inputs). |
| `sst_hsmm/v2rt_timing` (zst) | SST-HSMM | Real-time replay outputs and per-utterance Talker timing logs behind the compute table. |
| `sst_hsmm/ca_replay_wav` | SST-HSMM | The 2,400 Talker and source wavs (0.42 GB) that `ca_latency.py` replays for the compute table. |
| `qabc/recovered_s3_text` | QABC | (zst) First consensus-label adapter's rows `data/si_thinker_selfdistill_v1/`; early RealSI text dirs `realsi_thinker_stream_{virtual_v1,v2base,v2abl,bayeslr_v1,sd1,sd1_i200,sd2}` and the "4 ckpts" `..._thinker_op_v3_20261023T213631Z_i{200,400,600,800}` (no audio). Recovered 2026-12-21. |
| `qabc/calib_inputs` | QABC | `data/si_bayes_lr_v1/` (roll-in dumps, `rows_v1.npz`, `table_v1.json`) and `data/si_belief_v1/`: inputs and original output of `tab:calib` (3.89 GB). Recovered 2026-12-21. |
| `qabc/vote_rollouts` | QABC | Vote roll-in dumps `data/unist_simul_thinker_v1/p1/shard{0..3}/`, DAgger dumps `p1/dagger1/`, `p1/rows_v1.npz`, `p1/rows_v2_dagger1.npz` (3.94 GB). Recovered 2026-12-21. |
| `sst_hsmm/appendix_b_runs` | SST-HSMM | (zst) Text outputs of the appendix-B runs `wave2_S1`, `wave5/M/eval_erm_wise05`, `wave5/base_rerun{1,2}`, `wave14/eval_unist_wise05`, `wave17/eval_enc{,_wise05}`; `wave17_score.py` runs unchanged (recreate the `data` symlinks, SST guide §8.8). Recovered 2026-12-21. |
| `qabc/spont_dev` | QABC | `data/si_spont_v1/`: the spontaneous dev used only to pick the adapter seed for the latency-tier table — sentence tables, machine reference translations, 662 dev wavs (`audio/{en,zh}_dev`), 20,000 wavs in `audio/{en,zh}_train` and the `dump_*` roll-in dumps (20,687 files, 4.12 GB). Source audio comes from GigaSpeech test and WenetSpeech DEV (both gated: check their terms before any public release). Added 2026-12-21. |
| `qabc/unist_timing_intermediates` | QABC (and the Talker of all three) | Intermediates of the read/write timing labels behind `data/unist_simul_v1`: `data/unist_clean_v1/{meta, si_keys_v1.parquet, prefix_bounds_v1.parquet, scores.parquet, asr/, asr_items.parquet}`, the alignments `context_align_v3/`, `omni_links_v1/`, and the timing tables `simul_staging/` (`supports_final_v1`, `segments_hybrid_v1`, omni-rule variants). 823 files, 9.11 GB. Added 2026-12-21. |

Public test sets are not included; download them from their sources: RealSI (CC BY 4.0, audio fetched by its own
script), ACL 60/60, AliMeeting, AMI, CVSS-T / Common Voice. The guides list the exact versions.

## Licence

Derived from UniST (CC BY-NC 4.0), AMI (CC BY 4.0), AliMeeting / DiariST references (CC BY-SA 4.0), RealSI (CC BY 4.0), CoVoST 2 / Common Voice, MUSAN, FSD50K,
ESC-50, FMA and DEMAND; each part keeps its source licence. Research use only.
