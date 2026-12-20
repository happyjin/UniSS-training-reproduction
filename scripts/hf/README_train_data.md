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

Public test sets are not included; download them from their sources: RealSI (CC BY 4.0, audio fetched by its own
script), ACL 60/60, AliMeeting, AMI, CVSS-T / Common Voice. The guides list the exact versions.

## Licence

Derived from UniST (CC BY-NC 4.0), AMI (CC BY 4.0), RealSI (CC BY 4.0), CoVoST 2 / Common Voice, MUSAN, FSD50K,
ESC-50, FMA and DEMAND; each part keeps its source licence. Research use only.
