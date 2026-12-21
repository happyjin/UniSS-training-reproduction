# QABC 论文复现指南（单说话人同声传译：什么时候开口）

论文：*When to Speak: Queue-Aware Amortized Bayesian Commitment for Simultaneous Speech-to-Speech Translation*（简称 QABC，ICML 模板）。
本指南对应的论文版本是 `paper/bayes_simul_s2st_v19/`（`main.pdf` 共 25 页），只覆盖这一版正文、附录和补充材料里出现的实验。
仓库里还有更早版本的脚本、表格和已经放弃的实验分支（例如 `reports/qabc_v11/` 的“连续时钟”实验、流畅度规则、测试时贝叶斯风险策略、方向选择）；它们不在 v19 里，本指南不描述。

本指南的写法：

- 每条命令都抄自仓库里的脚本、作业生成器、文档字符串或运行日志，命令后面标出它的出处。
- 一部分早期实验（2026-10-21 至 10-28）是用临时脚本跑的，这些脚本当时放在内存盘上，已经丢失；它们的命令只能从作者的会话命令历史里恢复。这类命令标注“出处：作者会话命令历史（未入库）”。命令历史本身不在仓库里。
- 凡是查不到实际运行方式的步骤，都不编造命令，而是写进第 12 节“复现缺口”。
- 论文或文档里的说法和脚本、日志不一致时，以脚本和日志为准，并在第 12.6 节列出。

目录：R 复现路线（推荐）；0 记号与术语；1 论文检验什么；2 克隆后有什么、缺什么；3 环境与硬件；4 写死的绝对路径；5 数据；6 训练；7 解码与推理；8 打分与统计；9 表图对应表；10 编译 PDF；11 核对数字；12 复现缺口。

先读“R 复现路线”和第 12 节。只有 `git clone` 是不够的；加上 `docs/reproduce/artifacts/qabc/`（随仓库）、作者的两个 Hugging Face 仓库（`happyjason/simul-s2st-checkpoints` 权重、`happyjason/simul-s2st-train-data` 训练数据）和公开的模型与测试集，可以走下面的路线 A（用发布的权重）或路线 B（从发布的训练数据重训）；只想核对分析和出表的，走路线 C（下载发布的解码输出，不用 GPU，只重算分析脚本）。路线 A、B 都不能逐位重现论文数字（12.4）；路线 C 的输入就是作者的解码输出，重算的结果应和作者的一致；也有少数几项三条路线都复现不了（R.5、12.0）。

---

## R. 复现路线（推荐）

本节把散在第 2–10 节里的步骤按执行顺序串起来。每条命令的出处标在命令后；凡是本指南为了串流程而补写、作者没有按这个形式跑过的命令，标“（重构）”。各步的细节、参数含义和作者当时的实际运行方式，看括号里指向的小节。

### R.0 每样东西从哪里来

| 东西 | 来源 | 放到哪里（相对 `$R`） |
|---|---|---|
| 代码、作业生成器、作业表、基线脚本、论文 LaTeX、外部基线的结果 JSON | `git clone` | — |
| 分析与制表脚本（`paper/bayes_simul_s2st_v11/scripts`、`v4/scripts`）、`v11/generated`、dev/ACL/CVSS 的句子表、先验头、`tab:crossing` 和目标偏移的输入转储、基线快照、X-Translator/Hy-SimulMT 的安装脚本 | 仓库里的 `docs/reproduce/artifacts/qabc/`（2.5 节） | 按原相对路径放回（R.1 第 2 步） |
| Talker T1c、五个适配器 LoRA（第 200 步）、TTB 先验头 | HF 模型仓库 `happyjason/simul-s2st-checkpoints` 的 `shared/talker_t1c`、`qabc/thinker_lora/op_v3_s{0..4}/iter_0000200`、`qabc/prior_head`（2.6 节） | R.2 第 1 步 |
| s0 的第 400/600/800 步 LoRA（6.6 节选存档、`tab:ablation` 的“4 ckpts”行） | 同一模型仓库的 `qabc/thinker_lora/op_v3_s0/iter_0000{400,600,800}`（各 18 MB） | R.2 第 1 步（可选） |
| 适配器和 dev 句子引用的 79,704 条 UniST 源语音 FLAC | HF 数据集 `happyjason/simul-s2st-train-data` 的 bundle `shared/stage_a_source_subset` | `tar -xf` 到 `$R` 后在 `data/processed/simul_uniss_subsecond_v1/pilot_15shard/stage_a_source/parts/...` |
| Talker 的训练索引（`audio_index_clean_v1`、`unist_simul_v1`、`unist_simul_train_v1`、`unist_simul_train_v2`） | 同一数据集的 bundle `qabc/unist_talker_index`（约 3.0 GB） | `tar -xf` 后在 `data/` 下原位 |
| 适配器训练行（`si_thinker_oracle_prefix_v1`，含 `rows_train.jsonl`、`rows_val.jsonl`、dev 句子表、`choice.json`，以及 6.6 节四个存档和冻结 Thinker 的 dev 解码输出 `dev_eval_thinker_op_v3_20261023T213631Z/{iter*,off_*}`）、第二个共识标签适配器的训练行（`si_thinker_selfdistill_v2`）、抽出的 2×20,000 句（`unist_simul_thinker_v1/items_*.jsonl`） | 同一数据集的 bundle `qabc/adapter_rows`（约 0.24 GB） | `tar -xf` 后在 `data/` 下原位 |
| 论文表图用到的全部解码输出的文本部分（文本块、`results.jsonl`、只对语音段的 ASR 转写 `asr_speech.jsonl`、`metrics.json`、ACL 的 `seg/*.seg.json`、规则回放和校准转储、计算时间的 `*.score.json`、日志；不含 wav/flac/mp3/npy/pt） | 同一数据集的 bundle `qabc/decode_outputs`（zstd 压缩，1 个分片，压缩后 0.24 GB，解开 6.92 GB，16,343 个文件） | `zstd -dc … \| tar -xf -` 后在 `eval_outputs/uniss_qwen3_omni_v1/` 下原位（目录清单见 R.4） |
| Qwen3-Omni-30B-A3B-Instruct、UniSS、UniST 的 codec parquet、Whisper、Paraformer、AutoPCP 等 | 公开发布（2.3 节） | 2.3 节“脚本期望的位置” |
| RealSI、ACL 60/60 dev、CVSS-T zh↔en 测试、Common Voice v4 zh-CN | 公开发布（5.3–5.5 节） | 5.3–5.5 节 |

HF 数据集里每个 bundle 是若干个不超过 10 GB 的分片，外加一个 `<bundle>.index.tsv`（每个成员的路径、所在分片、大小）。以音频为主的 bundle 是普通 tar 分片 `<bundle>-NNNNN.tar`；以文本为主的 bundle 是 zstd 压缩的 `<bundle>-NNNNN.tar.zst`（本论文用到的 bundle 里只有 `qabc/decode_outputs` 是这种，`shared/stage_a_source_subset`、`qabc/unist_talker_index`、`qabc/adapter_rows` 仍是 `.tar`）。tar 成员是相对仓库根目录的路径，所以在 `$R` 里解包：`.tar` 用 `tar -xf <分片>`，`.tar.zst` 用 `zstd -dc <分片> | tar -xf -`（需要装 `zstd` 命令行工具；出处：`scripts/hf/pack_bundles.py`、`scripts/hf/README_train_data.md`）。`hf download --include` 的模式写成 `<bundle>*`，就同时匹配 `.tar`、`.tar.zst` 和 `.index.tsv`。数据集的上传已在 2026-12-20 完成并逐文件核对大小（共 202.08 GB，含另外两篇论文的 bundle）。两个 HF 仓库现在是 private，公开前下载需要作者授权的账号。

### R.1 共用的准备（路线 C 只用其中一部分，见 R.4 第 1 步）

1. **克隆，放好第三方代码。** Megatron-LM 只有路线 B（训练）需要；路线 A 的 LoRA 合并也在它的 `PYTHONPATH` 下跑（R.2 第 2 步），所以一并准备：

   ```bash
   git clone <本仓库> UniSS && cd UniSS          # 之后所有命令都在这里执行，即 $R
   git clone https://github.com/NVIDIA/Megatron-LM third_party/Megatron-LM
   git -C third_party/Megatron-LM checkout "$(cat training/MEGATRON_COMMIT)"
   bash scripts/apply_megatron_full_validation_patch.sh
   ```

   （出处：第 6 节开头；前两行按 `training/MEGATRON_COMMIT` 写，第三行是入库脚本。）补丁脚本早先用 ripgrep（`rg`）检查目标行，机器上没有 `rg` 时会报 “does not match the pinned supported version” 并退出（2026-12-20 干净环境里遇到过）；现在入库的脚本已改用 `grep -F`，不再需要 ripgrep。成功时打印 `Applied Megatron full-validation scalar eval_iters fix.`，已经打过时打印 `... already applied.`。

2. **放回随仓库的补充文件**（出处：2.5 节、`docs/reproduce/artifacts/qabc/README.md`）：

   ```bash
   cp -rn docs/reproduce/artifacts/qabc/eval_outputs docs/reproduce/artifacts/qabc/data docs/reproduce/artifacts/qabc/paper docs/reproduce/artifacts/qabc/logs .
   ```

3. **环境。** 三个主环境 `uniss-eval`、`qwen3omni`、`vllm_omni_030` 没有锁定文件，按 3.2 节的版本表自己建；下文的 `$PYE`、`$PYQ`、`$PYV` 分别是它们的 python（0.1 节）。脚本默认它们在 `$J/conda_envs/` 和 `$J/venvs/`（第 4 节）；最省事的是让目录布局和作者一致，否则按第 4 节替换字面值，并用 `ENV_ROOT`、`PYE`、`PYV` 等环境变量覆盖。再建 `.tmp/pylib_jieba`（3.3 节；下面这条是按 `docs/migration/new_server_run_guide.zh-CN.md` 的说明写的，重构）：

   ```bash
   mkdir -p .tmp/pylib_jieba
   ln -s $J/conda_envs/uniss-eval/lib/python3.12/site-packages/jieba .tmp/pylib_jieba/jieba
   ```

4. **公开模型**（2.3 节；作者机器上 HF 缓存元数据记录的修订号：Qwen3-Omni `26291f793822fb6be9555850f06dfe95f2d7e695`，UniSS `3f71386f9035cfc81dea6ddc4e69fa5281cb7838`）：

   ```bash
   hf download Qwen/Qwen3-Omni-30B-A3B-Instruct --revision 26291f793822fb6be9555850f06dfe95f2d7e695 \
     --local-dir pretrained_models/Qwen3-Omni-30B-A3B-Instruct                                   # （重构）
   bash scripts/download_hf_assets.sh uniss          # → pretrained_models/UniSS（Talker 的分词器和 BiCodec 前端）
   ```

   Whisper-large-v3 和 Paraformer-zh 在第一次 ASR 时自动下到 HF/ModelScope 缓存；`tab:cvss` 的 A.PCP/SIM-O 还要 `$J/evaluation_models/` 下的三个模型（2.3 节）。

5. **测试集**：RealSI 按 5.3 节（公开，CC BY 4.0；GitHub 仓库现在直接带 16 kHz wav 和标注 json，和作者用的逐字节相同，不必再跑它的视频下载脚本），ACL 60/60 按 5.4 节，CVSS-T 按 5.5 节第 1–4 步。RealSI 的放法（本指南给的写法，重构；2026-12-20 在干净环境里跑过）：

   ```bash
   git clone https://github.com/byteresearchcla/RealSI .tmp/RealSI
   for d in en2zh zh2en; do for k in json wav; do mkdir -p data/raw/realsi/RealSI_data/data/$d/$k
     cp .tmp/RealSI/data/$d/$k/* data/raw/realsi/RealSI_data/data/$d/$k/; done; done
   ```

6. **改写句子表里的绝对路径。** 补充文件和 HF bundle 里的句子表、训练行把音频写成作者机器上的绝对路径。下面的命令从文件本身取出旧前缀再整体替换（本指南给的命令，重构；`$CVSS_ROOT` 是你放规范化 CVSS-T 音频的目录，即 5.5 节第 4 步 `canonical_16k` 的上一级）。路线 B 在解开 HF bundle 之后**再跑一遍**：

   ```bash
   OLD=$(head -1 data/acl6060_dev_v1/items.jsonl | python3 -c 'import json,sys; print(json.loads(sys.stdin.readline())["audio"].split("/data/acl6060_dev_v1/")[0])')
   OLDC=$(head -1 data/cvss_t/si_items_v1/items_en2zh.jsonl | python3 -c 'import json,sys; print(json.loads(sys.stdin.readline())["audio"].split("/canonical_16k/")[0])')
   grep -rlF "$OLD" data/acl6060_dev_v1 data/si_thinker_oracle_prefix_v1 data/unist_simul_thinker_v1 data/si_thinker_selfdistill_v2 \
     eval_outputs/baselines_xtranslator_v1 --include='*.jsonl' 2>/dev/null | xargs -r sed -i "s#$OLD#$PWD#g"
   sed -i "s#$OLDC#$CVSS_ROOT#g" data/cvss_t/si_items_v1/items_*.jsonl
   ```

   `data/unist_simul_v1/rows/*.parquet` 里也有绝对路径（`source_audio`、`target_audio`），sed 改不了；它们只在 5.2 第 1 步重新抽句时用到，三条路线都不需要。

### R.2 路线 A：用发布的权重复现解码、打分、出表和 PDF

1. **下载权重并放回原路径**（出处：`scripts/hf/README_checkpoints.md` 的对照表；`ln`/`cp` 是本指南给的写法，重构）：

   ```bash
   hf download happyjason/simul-s2st-checkpoints --local-dir hf_ckpt --include "shared/*" "qabc/*"
   O=eval_outputs/uniss_qwen3_omni_v1; C=checkpoints/uniss_qwen3_omni_v1
   mkdir -p $O/si_t1c_20261021T181440Z/autoext
   ln -s "$PWD/hf_ckpt/shared/talker_t1c" $O/si_t1c_20261021T181440Z/autoext/export_1500     # 含 uniss/ 和 added.pt
   for k in 0 1 2 3 4; do
     case $k in 0) RID=thinker_op_v3_20261023T213631Z;; 1|2) RID=thinker_op_v3s${k}_20261025T143042Z;; *) RID=thinker_op_v3s${k}_20261031;; esac
     mkdir -p $C/$RID && ln -s "$PWD/hf_ckpt/qabc/thinker_lora/op_v3_s$k/iter_0000200" $C/$RID/iter_0000200
   done
   for s in 400 600 800; do   # 可选：s0 的后几个存档，只有 6.6 节选存档和 tab:ablation 的“4 ckpts”行要用
     ln -s "$PWD/hf_ckpt/qabc/thinker_lora/op_v3_s0/iter_0000$s" $C/thinker_op_v3_20261023T213631Z/iter_0000$s
   done
   cmp hf_ckpt/qabc/prior_head/head_cons_all.pt data/unist_simul_thinker_v1/p1/heads/head_cons_all.pt   # 应相同（R.1 第 2 步已放好）
   ```

   （`--include "qabc/*"` 已经包括 `op_v3_s0/iter_0000{400,600,800}`，共多 54 MB；不要它们就加 `--exclude "qabc/thinker_lora/op_v3_s0/iter_0000[468]00/*"`，重构。）

2. **把五个 LoRA 合并进 Qwen3-Omni**，得到 vLLM 用的 adapted Thinker（每个约 66 GB；出处：`run_thinker_sd.sh` 末尾的合并步骤，6.5 节）。合并目录名必须和作业生成器里写死的一致（`make_v10_jobs.py` 的 `M`）：

   ```bash
   merge() { CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:third_party/Megatron-LM $PYQ experiments/uniss_qwen3_omni_v1/training/merge_thinker_sd.py \
     --checkpoint-dir $C/$1/iter_0000200 --rank 32 --alpha 64 --out $O/$1/$2; }
   merge thinker_op_v3_20261023T213631Z   thinker_merged_i200     # s0（论文的 seed 0，下文 M0）
   merge thinker_op_v3s1_20261025T143042Z thinker_merged          # s1
   merge thinker_op_v3s2_20261025T143042Z thinker_merged          # s2
   merge thinker_op_v3s3_20261031         thinker_merged_i200     # s3
   merge thinker_op_v3s4_20261031         thinker_merged_i200     # s4
   ```

   核对：每次合并打印 `"adapted": 64`，`delta_norm_mean` 约 0.59–0.60（11.1 节）。

   只有要重跑 6.6 节的 dev 解码或 `tab:ablation` 的“4 ckpts”行时，才另外合并 s0 的第 400/600/800 步（同一条合并命令，换 `--checkpoint-dir`；合并目录名 `thinker_merged_i<s>` 是本指南给的，作者当时的目录名没有记录，6.6、7.3 节的命令用 `--thinker` 显式指向它，名字不影响结果；重构）：

   ```bash
   for s in 400 600 800; do CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:third_party/Megatron-LM $PYQ experiments/uniss_qwen3_omni_v1/training/merge_thinker_sd.py \
     --checkpoint-dir $C/thinker_op_v3_20261023T213631Z/iter_0000$s --rank 32 --alpha 64 --out $O/thinker_op_v3_20261023T213631Z/thinker_merged_i$s; done
   ```

   6.6 节的选择本身不必重新解码：四个存档和冻结 Thinker 的 dev 解码输出在 `qabc/adapter_rows` 里，`si_dev_select` 可以直接在 CPU 上重算（R.4 第 6 步）。

3. **准备测试集的音频**：RealSI 放到 `data/raw/realsi/RealSI_data/data/{en2zh,zh2en}/{json,wav}`（5.3 节）。ACL 60/60 的句子表、参考和报告表已由补充文件放好，只需重新切出音频片段（5.4 节第 (1)(3) 步，不要再跑第 (2) 步，它会撞上已有的 `refs.jsonl`）：

   ```bash
   for t in 2022.acl-long.110 2022.acl-long.117 2022.acl-long.268 2022.acl-long.367 2022.acl-long.590; do
     PYTHONPATH=. $PYE experiments/uniss_qwen3_omni_v1/evaluation/si_longform_demo.py segment \
       --audio data/raw/acl6060/extracted/2/acl_6060/dev/full_wavs/$t.wav --direction en2zh --out data/acl6060_dev_v1/seg/$t
   done
   cat data/acl6060_dev_v1/seg/*/items.jsonl | wc -l        # 应为 633；片段名应与 data/acl6060_dev_v1/items.jsonl 的 audio 一一对应
   ```

   CVSS-T 按 5.5 节第 1–4 步做出 `canonical_16k/cvss_t_zh_en_test`；句子表 `data/cvss_t/si_items_v1` 已由补充文件放好，第 5、6 步可以跳过。

4. **文本侧解码**（Thinker）。公共前缀见 3.3 节（`--tp 2 --gpu-mem 0.3` 是 143 GB 显存的 H200 上的值；80 GB 的卡要把 `--gpu-mem` 调到大约 0.6–0.7）。论文每个数字对应哪些运行，见 7.3、7.5、7.7–7.10 节。作者的主曲线有一半是早期单卡跑的（7 节开头），重新复现建议全部用后期形式。作者自己的解码输出（第 4、5 步产生的那些文件）已经发布在 `qabc/decode_outputs` 里；只想核对分析的话，第 3–5 步可以整个跳过，走路线 C（R.4）。下面要求的目录和文件名，也就是 `qabc/decode_outputs` 解开后的布局，可以拿它对照自己的输出。

   **输出目录和文件名必须是分析脚本认的那些**：`paper/bayes_simul_s2st_v11/scripts/` 里的脚本按写死的目录和后缀找输入，不扫描别的地方。主要的几处：

   | 脚本 | 读什么 |
   |---|---|
   | `realsi_text.py`（RealSI 文本 E1） | LA2：`O/realsi_thinker_stream_v1`、`O/realsi_thinker_stream_la2dense_v1`，无后缀；QABC（A0）：`O/realsi_thinker_stream_swbayes_v1` 的 `_swop1b1q<r>` 加 `O/si_v4/realsi_grid_s0` 的 `_sws0b1q<r>`；QABC_Δ（A0-noSDR）：`O/realsi_thinker_stream_full_thinker_op_v3_20261023T213631Z_iter200` 的 `_swop1b1` 加 `O/si_v4/realsi_grid_s0` 的 `_sws0b1`。可以在命令行用 `name=dir:suffix,...` 覆盖 |
   | `collect_results.py`（`fig:curves` 的 `.dat`、延迟档表、附录的运行点表） | 语音只读早期根目录 `O/si_t1c_20261021T181440Z/full_iter0001500/system_*_m*/realsi_*`（没有 `_<d>` 这一层）；ACL 和统计检验读入库的 `reports/uniss_si_v4/scratch_inputs_v7/` |
   | `realsi_speech.py`、`tiers.py` | 语音在上面的早期根目录和 `O/si_v4/speech` 两处找，run 名见 7.4 节 |
   | `v10_seeds.py`（五种子） | s0 同 `realsi_speech.py`；s1 文本 `O/si_v4/realsi_grid_s1`（`_sws1b1q<r>`）；s2–s4 文本 `O/qabc_v10/realsi_grid_<s>`；s1–s4 语音 `O/qabc_v10/speech/system_v10s<k>-q-b1…`；ACL 的 s0 和 LA2 读 `O/acl6060_dev_v1/seg` 加 `O/acl6060_dev_v1_w15/seg`（s0 的 tag 是 `op1`，两个目录的窗口不许重复），s1–s4 读 `O/qabc_v10/acl_<s>/seg` |
   | `acl_sensitivity.py` | `O/acl6060_dev_v1`、`_w15`、`_newserver15` 三个目录的 `seg/` |

   按这些位置，`tab:primary`、`tab:realsi-main`、`fig:curves` 最少要跑的是下面几组（`<前缀>` 是 3.3 节的 Thinker 前缀加 `--tp 2 --gpu-mem 0.3`；`M0` = `$O/thinker_op_v3_20261023T213631Z/thinker_merged_i200`；`W15` 和 `<r>` 见 7.3 节）：

   | 内容 | 命令 | 出处 |
   |---|---|---|
   | LA2（RealSI，15 个窗口） | `<前缀> --policy la2 --direction <d> --windows W15 --out $O/realsi_thinker_stream_v1` | 7.3 节早期 LA2 的参数改成后期形式（重构） |
   | QABC 和 QABC_Δ（s0，b0 = 1，RealSI，15 个窗口） | `<前缀> --policy selfwait --thinker M0 --thinker-tag s0 --wait-biases=1 [--sw-queue-rate <r>] --direction <d> --windows W15 --out $O/si_v4/realsi_grid_s0`（带和不带 `--sw-queue-rate` 各一次） | `make_p0_jobs.py` 的 `grid_*` 作业，窗口从 8 个补到 15 个（重构） |
   | QABC 的 b0 = 0、−1（延迟档表的低延迟点） | 同上，`--wait-biases=-1,0 --sw-queue-rate <r> --windows 0.5,1` | 7.3 节早期命令改成后期形式（重构） |
   | ACL 的 LA2 和 QABC（s0，15 个窗口） | `jobs/v8_acl_ns15_jobs.json` 的两条命令（LA2；QABC 的 `--thinker-tag op1 --wait-biases=1 --sw-queue-rate 0.191`），把 `--out` 换成 `$O/acl6060_dev_v1`，然后 `PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_streamlaal score --refs data/acl6060_dev_v1/refs.jsonl --items data/acl6060_dev_v1/items.jsonl --blocks "$O/acl6060_dev_v1/blocks_en2zh_*.jsonl" --dump $O/acl6060_dev_v1/seg --procs 48 > $O/acl6060_dev_v1/streamlaal.jsonl` | 入库作业表和 7.5 节的打分命令（换输出目录是重构） |
   | s1 的 QABC（RealSI，b0 ∈ {−1,0,1,2}） | `python3 reports/uniss_si_v4/make_tier2_jobs.py text reports/uniss_si_v4/jobs/<新>.json` → `O/si_v4/realsi_grid_s1` | 入库生成器 |
   | s2–s4 的 QABC（RealSI）和 s1–s4 的 ACL | `python3 reports/qabc_v10/make_v10_jobs.py <新>.json text s1 s2 s3 s4` → `O/qabc_v10/realsi_grid_<s>`、`O/qabc_v10/acl_<s>`（ACL 作业自带 StreamLAAL 打分）；生成的 `grid_s1_*` 两个作业用不到（s1 的 RealSI 文本读 `si_v4/realsi_grid_s1`），删掉即可 | 入库生成器 |
   | Hold-n、TTB、LA2 低延迟点、LA2 用适配后的 Thinker、LA2 加队列门控 | 7.3 节表格；`make_c1_jobs.py`（`la2bw`、`la2qg`、`la2low`）；`make_tier_jobs.py`（ACL 的 `la2low`） | 7.3 节 |
   | dev 上的规则回放和转储（`tab:v10-calib`、精确阈值对照） | `make_v10_jobs.py <新>.json rules en2zh,zh2en p5,seq,seqb,glob`（与入库的 `jobs/p1_rules_dev.json` 相同）；RealSI 上的见 `jobs/p1_rules_realsi.json` | 7.7 节 |
   | CVSS-T 离线 | `make_p0_jobs.py` 的 `cvss_*` 作业 | 7.9 节 |

   生成器写的作业表交给 `scripts/gpu_queue/gpuq7.py` 执行，或者取每个作业的 `cmd`，自己设好 `GPUS`、`GPU0`、`GPU1` 后用 bash 执行（7.1 节）。生成器里写死了 `$J` 下的环境路径（第 4 节），先改常量再生成；生成器拒绝覆盖已有的作业表，输出文件名换一个新的。

5. **语音侧**（Talker 说出文本块，再只对语音段做 ASR；7.4、8.1 节）。s0 和 LA2 的语音要放进早期根目录 `E` = `$O/si_t1c_20261021T181440Z/full_iter0001500`，因为 `collect_results.py` 只读那里（`realsi_speech.py`、`tiers.py` 也读）；run 名用 `la2`/`la2-zh`、`swb-q-b1`/`swb-q-b1-zh`、`op4b-b1`/`op4b-b1-zh`，talker 种子 1、2 加 `-seed1`、`-seed2`。每个 run 的命令是 7.4 节“早期的形式”（包装脚本 `sys_runs_dirs.sh` 的等价内容）接 8.1 节的 ASR；下面把它写成循环（循环是本指南给的，重构）：

   ```bash
   E=$O/si_t1c_20261021T181440Z/full_iter0001500; GPUS="0 1"                      # 两张卡
   run() {   # run <名字> <方向> <窗口> <文本目录> <后缀> <talker 种子>
     local nm=$1$([ "$6" = 0 ] || echo "-seed$6") out
     out=$E/system_${nm}_m$3
     env EXPORT_DIR=$O/si_t1c_20261021T181440Z/autoext/export_1500 TALKER_GPU_MEM=0.15 LIMIT=0 SPEED_POLICY=block HISTORY_BAN=8 \
       EXTRA=0 REPORT=0 TEXT_POLICY=file BLOCKS_DIR=$4 GPUS="$GPUS" OUT=$out WINDOW=$3 BLOCKS_SUFFIX=$5 DIRS=$2 \
       $([ "$6" = 0 ] || echo SEED=$6) bash experiments/uniss_qwen3_omni_v1/scripts/run_si_probe.sh \
     && $PYE reports/uniss_si_v4/speech_only.py $out/realsi_$2 > /dev/null \
     && CUDA_VISIBLE_DEVICES=${GPUS%% *} PYTHONPATH=. $PYE -m evaluation.asr_transcribe --input $out/realsi_$2/results_speechonly.jsonl \
          --output $out/realsi_$2/asr_speech.jsonl --device cuda:0 --batch-size 4
   }
   for d in en2zh zh2en; do z=$([ $d = zh2en ] && echo -zh); r=$([ $d = en2zh ] && echo 0.191 || echo 0.339)
     for w in 0.5 0.6 0.75 0.9 1 1.1 1.25 1.5 1.75 2 2.5 3 4 5 6; do for k in 0 1 2; do
       run la2$z      $d $w $O/realsi_thinker_stream_v1 ""             $k
       run swb-q-b1$z $d $w $O/si_v4/realsi_grid_s0     _sws0b1q$r     $k
       run op4b-b1$z  $d $w $O/si_v4/realsi_grid_s0     _sws0b1        $k
     done; done; done
   ```

   ASR 的两个模型第一次用时自动下载（8.1 节）：Whisper-large-v3 进 `HF_HOME`，Paraformer-zh（`model.pt` 880 MB）从 ModelScope 进 `MODELSCOPE_CACHE`（不设时是 `~/.cache/modelscope`）。2026-12-20 在干净环境里从 ModelScope 下载只有约 220 kB/s（要一个多小时），`run_si_probe.sh` 末尾的 `si_metrics` 就卡在这里；先单独把它下好，并在上面的循环之前 `export MODELSCOPE_CACHE=<缓存目录>`、`HF_HOME=<缓存目录>`，让所有 run 共用（本指南的建议）。

   一个 run 只占两张卡的一小部分显存（`TALKER_GPU_MEM=0.15`），可以按 7.1 节用队列并行。s1–s4 的语音用入库生成器写到 `O/qabc_v10/speech`（`v10_seeds.py` 读那里；参数格式 `<name>=<blocks_dir>:<en2zh 后缀>:<zh2en 后缀>` 出自它的文档字符串）：

   ```bash
   python3 reports/qabc_v10/make_v10_jobs.py reports/qabc_v10/jobs/<新>.json speech \
     v10s1-q-b1=$O/si_v4/realsi_grid_s1:_sws1b1q0.191:_sws1b1q0.339 v10s2-q-b1=$O/qabc_v10/realsi_grid_s2:_sws2b1q0.191:_sws2b1q0.339 \
     v10s3-q-b1=$O/qabc_v10/realsi_grid_s3:_sws3b1q0.191:_sws3b1q0.339 v10s4-q-b1=$O/qabc_v10/realsi_grid_s4:_sws4b1q0.191:_sws4b1q0.339
   ```

   其余系统（Hold-n、TTB、b0 = 0/−1、速率敏感性、LA2 低延迟点、LA2 用适配后的 Thinker 等）的 run 名、文本目录、后缀和窗口见 7.4 节的“论文系统 → 语音 run 的名字”表和 7.6 节；`make_speech_jobs.py`（写到 `O/si_v4/speech`）生成的作业 `realsi_speech.py`、`tiers.py` 能读到，`collect_results.py` 读不到。En→Zh 0.5 s 窗口的个别 run 会超出 Talker 的上下文，加 `MAX_MODEL_LEN=16384` 重跑，目录名加 `-r`（7.4 节；分析脚本把 `-r<n>`、`-seed<k>r` 认作重跑）。

6. **打分和统计**：ASR-BLEU、segment LAAL、StreamLAAL 的定义见 8.2–8.3 节；ACL 的 StreamLAAL 用 7.5 节的 `si_streamlaal score`。`tab:range`、`tab:queue` 用 8.5 节的 `si_budget_bootstrap`、`si_paired_bootstrap` 命令（按你的 run 目录改 `--family`、`--a`/`--b`）。

7. **分析脚本和表**：按 8.6 节的顺序（更细、按读写依赖排好的顺序见 R.4 第 4 步）跑 `paper/bayes_simul_s2st_v11/scripts/` 下的脚本，结果写进 `paper/bayes_simul_s2st_v11/generated/`。注意三点：(a) `collect_results.py` 要读三个已经丢失的自助法日志，`v2_extras.py` 要读同样丢失的 `p71_pair_rate.log`（12.3），原样都会失败；按 R.4 第 3 步用 `si_paired_bootstrap` 在你的语音 run 上把它们重新写出来（重构）即可。补充文件里的 `generated/results.json` 是作者那次运行的输出。(b) `collect_results.py` 的 ACL 点和 `tab:range`、`tab:queue` 的检验结果读的是入库的 `reports/uniss_si_v4/scratch_inputs_v7/` 里作者当时的输出（`p64_scores.jsonl`、`p62final_fixed_*.jsonl`、`p67_lowlat_*.jsonl`、`p64_compare2.jsonl` 等），不读你新跑的结果；要让它用新结果，就把第 4 步 ACL 的 `streamlaal.jsonl` 和第 6 步 8.5 节命令的输出按同名文件放进这个目录（它们是同一条命令的输出，格式相同；这是本指南的建议，重构）。(c) 没有任何脚本写 v19 的 tex（第 9 节），复现的终点是把新的 `generated/*.json` 和 v19 tex 里的数字逐项比较（第 9 节的对照表、第 11 节的目标值）。外部基线不必重跑：结果 JSON 已入库（`reports/s2st_baselines_v1/*_results/`，拷到 `paper/baselines_results/` 的做法见 12.1 B）。

8. **编译 PDF**（第 10 节）：

   ```bash
   cd paper/bayes_simul_s2st_v19 && tectonic main.tex     # 25 页 main.pdf；不需要任何实验输出
   ```

9. **2026-12-20 在干净克隆上（2 张 H200，`--tp 2 --gpu-mem 0.3`，后期形式）实跑的结果**，供对照（论文值是三个 talker 种子的平均）：
   - s0 合并：`"adapted": 64`，`delta_norm_mean` 0.598。ACL 切段 633 段，wav 和作者的逐字节相同。
   - 文本（BLEU @ LAAL）：RealSI QABC 窗口 0.75 / 1.25 s，En→Zh 30.10 @ 1.75、30.38 @ 1.90（作者 29.95 @ 1.74、30.13 @ 1.88），Zh→En 21.34 @ 1.63、21.78 @ 1.85（作者 21.55、21.31）；ACL（StreamLAAL）QABC 窗口 1 / 2 s 49.49 @ 1.94、50.50 @ 2.19（作者 49.61 @ 1.96、50.69 @ 2.17），LA2 窗口 1 / 2 s 49.46 @ 2.17、51.15 @ 2.91（作者 49.45 @ 2.24、50.62 @ 2.90）；CVSS 前 500 句离线 39.96 / 31.10（作者 39.60 / 30.70）。和作者的文本逐句相同的比例：RealSI 约 53%，ACL 66–70%（12.4 节）。
   - `tab:realsi-main` 的两个 QABC 格子（三个 talker 种子，ASR-BLEU (segment LAAL)）：En→Zh m2（窗口 0.5 s）27.70 (1.73)，论文 28.26 (1.77)；Zh→En m3（窗口 1 s）22.56 (2.16)，论文 22.46 (2.18)。En→Zh 低 0.56 来自 Thinker 文本（同一格子的文本 BLEU 29.25 对作者的 29.68），不是 Talker。
   - Talker 单独核对：用作者发布的 QABC 文本块（En→Zh 窗口 1.25 s）重新合成，ASR-BLEU 28.76，作者三个种子 28.61 / 28.53 / 28.75。LA2 窗口 1 s 的语音：En→Zh 29.83 (2.55)，Zh→En 23.63 (2.69)（作者种子 0：29.93 (2.51)、23.22 (2.70)）。
   - 每次文本解码（一个方向、一组窗口）约 2–4 分钟；一个语音格子（合成 + Paraformer/Whisper 识别）约 3–8 分钟。

### R.3 路线 B：从发布的训练数据重训，再走路线 A

先做完 R.1 第 1–5 步。

1. **下载训练数据并解包**（出处：`scripts/hf/README_train_data.md`；`--include` 的写法是本指南给的，重构）：

   ```bash
   hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data \
     --include "shared/stage_a_source_subset*" "qabc/unist_talker_index*" "qabc/adapter_rows*"   # 结尾的 * 同时匹配 .tar、.tar.zst、.index.tsv
   for t in hf_data/shared/stage_a_source_subset-*.tar hf_data/qabc/unist_talker_index-*.tar hf_data/qabc/adapter_rows-*.tar; do
     tar -xf "$t"                                 # 在 $R 里执行；成员路径相对仓库根目录
   done
   for t in hf_data/shared/*.tar.zst hf_data/qabc/*.tar.zst; do
     [ -e "$t" ] && zstd -dc "$t" | tar -xf -     # zstd 压缩的 bundle；这三个 bundle 现在都是 .tar，没有匹配时什么也不做
   done
   ```

   路线 B 不需要 `qabc/decode_outputs`；想拿作者的解码输出和自己重训后的结果对照，就按 R.4 第 2 步另外下载。

   然后再跑一遍 R.1 第 6 步，把 `rows_*.jsonl`、`items_*.jsonl`、`dev_items_*.jsonl` 里的音频前缀改成你的 `$R`。核对：`data/si_thinker_oracle_prefix_v1/rows_train.jsonl` 235,265 行、`rows_val.jsonl` 4,735 行；每行的 `audio` 都应是存在的文件。

2. **UniST 的 codec parquet 和 UniSS 的 LM 权重**（Talker 训练读 codec token，不读音频）：

   ```bash
   bash scripts/download_hf_assets.sh unist      # → data/raw/UniST/；只用 train-00000 … train-00014
   $PYE -c 'from huggingface_hub import snapshot_download; snapshot_download("cmots/UniSS", local_dir="pretrained_models/UniSS_full", allow_patterns=["*.json","*.txt","*.safetensors","merges.txt","vocab.json"])'
   ```

   （第一行出处 `scripts/download_hf_assets.sh`，它会下整个数据集，198 个 parquet、约 30 GB，只留前 15 个即可；第二行出处是作者会话命令历史，2.3 节。）只想下那 15 个（约 2.5 GB）可以把第一行换成下面这条（本指南给的写法，重构；2026-12-20 在干净环境里跑过，15 个文件的字节数和下面列的一致，两个 md5 也对上）：

   ```bash
   hf download cmots/UniST --revision 9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f --repo-type dataset --local-dir data/raw/UniST --include "train-0000[0-9].parquet" "train-0001[0-4].parquet"
   ```

   作者用的 15 个 parquet 的字节数：train-00000 108,813,422；00001 104,580,058；00002 140,420,054；00003 194,312,173；00004 162,695,220；00005 163,894,533；00006 159,879,528；00007 164,253,489；00008 192,458,834；00009 172,847,592；00010 178,752,767；00011 178,444,572；00012 184,603,694；00013 182,246,647；00014 177,882,499（md5：00000 `284a7b4a2fbe47138653e7cba3537cc0`，00001 `65ae707a8b8d594df69775f94798b3fd`）。大小对不上说明 UniST 换过版本，清洗索引里的行号就不再对应。

3. **Talker：R2 → T1b → T1c**，命令原样照 6.1、6.2、6.3 节（每一步完成后导出，下一步用导出目录）。R2 和 T1b 的原始导出现在在模型仓库的 `shared/talker_r2/`、`shared/talker_t1b/`（2026-12-21 找回），只想重训 T1c 时把它们放到下面两个导出路径，直接从第 3 小步开始。三步的原始 Megatron 参数和逐步学习率、loss 曲线在 `docs/reproduce/artifacts/qabc/talker_tensorboard/`，可以逐步核对。顺序：
   1. R2：6.1 节的 `run_e2.sh` 命令（4 卡，2000 步），再 `export_e2.py` 导出到 `.../e2_clean1_kl05_teacher_20261021T095400Z/full_iter2000_natclip_loop8_min30/export`（`run_si.sh` 的默认教师路径）。
   2. T1b：6.2 节的两段 `run_si.sh` 命令（第一段 `EXIT_INTERVAL=100`，第二段续训），取第 1000 步；导出到 `.../si_t1b_20261021T164343Z/probe_iter0001000/export`（只导出的话直接用 `export_e2.py --checkpoint-dir checkpoints/uniss_qwen3_omni_v1/si_t1b_20261021T164343Z/iter_0001000 --output <该目录>`，不必跑 `run_si_probe.sh` 的 RealSI 试听）。
   3. T1c：6.3 节的两段命令（第二段 `NO_SAVE_OPTIM=1 NO_LOAD_OPTIM=1`，这会让学习率日程整体后移 100 步，要照做），取第 1500 步，导出到 `.../si_t1c_20261021T181440Z/autoext/export_1500`。
   
   核对：T1c 的 TensorBoard 学习率第 200 步 9.985e-6、第 1000 步 6.40e-6、第 1500 步 2.94e-6（11.1 节）。

4. **TTB 的先验头**：可以直接用发布的 `head_cons_all.pt`（它在补充文件和 HF 里都有）。要重训，先按 5.2 第 1 步的规则切分片（发布的 `items_*.jsonl` 就是第 1 步的输出），再跑 5.2 第 2 步的投票滚动采样和 6.4 节的训练命令；初始化没有固定种子，重训的头不会和发布的逐位相同。切分片的代码（5.2 节只留下了规则 `lines[k::4]`，下面是按规则写的，重构）：

   ```bash
   mkdir -p data/unist_simul_thinker_v1/shards
   python3 -c '
   for d in ("en2zh", "zh2en"):
       L = open(f"data/unist_simul_thinker_v1/items_{d}.jsonl", encoding="utf-8").readlines()
       for k in range(4):
           open(f"data/unist_simul_thinker_v1/shards/items_{d}_{k}.jsonl", "x", encoding="utf-8").writelines(L[k::4])'
   ```

5. **五个 QABC 适配器**：命令原样照 6.5 节（s0 跑满 800 步、`SAVE_INTERVAL=200`；s1、s2、s3、s4 在第 200 步退出；s4 用 `MBS=16`）。训练数据是解包得到的 `data/si_thinker_oracle_prefix_v1/rows_train.jsonl`，不需要重跑 5.2 节的滚动采样。`run_thinker_sd.sh` 训练完会自动合并最后一个存档；s0 的第 200 步按 6.5 节的合并命令另外合并到 `thinker_merged_i200`。然后按 6.6 节在 dev 上比较 s0 的四个存档（结果应选第 200 步）。

6. **共识标签适配器**（只用于 `tab:ablation`）：第二次（sd2）的训练行 `data/si_thinker_selfdistill_v2/rows_train.jsonl` 在 bundle 里，按 6.7 节的 sd2 训练命令训练。第一次（sd1）的训练行已丢失，要先重跑 5.2 第 2 步的投票滚动采样，再按 6.7 节用 `build_thinker_selfdistill` 重建。

7. **之后走路线 A 的第 3–8 步。** 路线 A 的第 1、2 步不用做：你自己训练的 T1c 导出、五个 LoRA 存档和合并模型已经在原路径上（第 3、5 步）。

8. **2026-12-20 在干净克隆上做过的冒烟测试**（2 张卡、每段只跑 2–4 步，只验证命令、数据和续训逻辑，没有跑满）：解包后的数据条数和 11.1 节一致（适配器训练行 235,265、验证 4,735、sd2 行 183,200、items 各 20,000、dev 408 + 397，引用的源语音全部存在）；R2 的 `run_e2.sh` 学习率按预热上升（5e-8、1e-7、1.5e-7），导出到 `run_si.sh` 的默认教师路径；T1b 带优化器续训，学习率接着走；T1c 第二段 `NO_SAVE_OPTIM=1 NO_LOAD_OPTIM=1` 时学习率从头预热（2e-7、4e-7），印证了上面“日程后移”的说法；三步导出都成功。适配器用 `run_thinker_sd.sh` 打印的 torchrun 命令（`DRY_RUN=1` 得到）加 `--exit-interval 3` 跑了 3 步（`NPROC=2 MBS=32 GBS=256`，每卡峰值约 70 GB，每步 8–12 s，loss 约 2.3）。5.2 节的数据链（`--limit 8`）：投票转储、`si_commit_head` 训练（6 个 epoch，验证 AUC 0.93）、TTB oracle 转储、belief 转储和 `build_thinker_oracle_prefix` 都能跑通。sd2 用的是同一个 `run_thinker_sd.sh`，只换了 `ROWS`，没有单独跑。
   注意：Talker 或适配器训练不要和 vLLM 解码放在同一组卡上；vLLM 启动时按当时的空闲显存估 KV cache，卡上有训练进程就会初始化失败。

### R.4 路线 C：只重算分析（不用 GPU）

适用于：想核对论文的每个数是怎样从解码输出算出来的，但不重新解码、不重新合成语音。HF 数据集的 bundle `qabc/decode_outputs` 收了论文表图用到的解码输出的文本部分。`paper/bayes_simul_s2st_v11/scripts/` 里的分析脚本只读这些文本（文本块、`results.jsonl`、`asr_speech.jsonl`、`*.seg.json`、转储、`*.score.json`），不打开 wav，也不需要 GPU（已逐个查过脚本里的读文件和导入：只有 `v11_offline.py` 真正用 `torch` 计算，在 CPU 上跑 mBERT；取 RealSI 参考的 `si_infer.realsi_items` 所在模块在导入时会加载 `torch`、`soundfile`，装 CPU 版即可）。输入就是作者的解码输出，自助法的种子是固定的，所以重算的数字应当和补充文件里作者那次的 `generated/*.json` 相同；整条路线没有在干净环境里跑过（12.5）。

1. **准备。** 做 R.1 第 2 步（放回补充文件：分析脚本 `paper/bayes_simul_s2st_v11/scripts`、`v4/scripts`，作者那次的 `generated/`，ACL、CVSS、dev 的句子表和参考都在里面）。R.1 第 3 步只需要 `uniss-eval` 环境（下文的 `python` 指它，即 `$PYE`，最省事的是先 `export PATH=$J/conda_envs/uniss-eval/bin:$PATH`；要有 `sacrebleu`、`numpy`、`torch`、`soundfile`，`v11_offline.py` 还要 `transformers`）。注意 `uniss-eval` 的 `bin/` 里只有 `python` 和 `python3.12`，**没有 `python3`**：写成 `python3` 会落到系统的 Python（作者机器上是 3.9，没有 numpy），2026-12-20 的干净环境里 `v3_extras.py`（`No module named 'numpy'`）和 `v6_extras.py`（3.12 的 f-string 语法报 `SyntaxError`）就是这样失败的，所以第 4 步一律写 `python`。Megatron、公开模型、测试集音频、R.1 第 6 步的路径改写都不需要（`results.jsonl` 里的 wav 绝对路径只是字符串，脚本不打开）。另外要两样东西：
   - **RealSI 的标注 json**：RealSI 的参考译文和句子时长由 `si_infer.realsi_items` 从 `data/raw/realsi/RealSI_data/data/<d>/json/*.json` 读出，不需要音频。按 5.3 节从 GitHub `byteresearchcla/RealSI` 取标注，只放 json（下面的写法是本指南给的，重构；放好后用 5.3 节的 md5 表核对版本。标注在那个仓库的 `data/<d>/json/` 子目录里，不在 `data/<d>/` 下；2026-12-20 在干净环境里跑过）：

     ```bash
     git clone https://github.com/byteresearchcla/RealSI .tmp/RealSI
     for d in en2zh zh2en; do mkdir -p data/raw/realsi/RealSI_data/data/$d/json
       cp .tmp/RealSI/data/$d/json/*.json data/raw/realsi/RealSI_data/data/$d/json/; done
     ```

   - **`bert-base-multilingual-cased`**：只有 `v11_offline.py` 的 `irrev` 部分用到。`MBERT` 写死在 `v11_offline.py` 第 45–46 行（一条语句占两行），指向作者 HF 缓存里修订号 `3f076fdb1ab68d5b2880cb87a0886f315b8146f8` 的快照。下载同一修订号再改这条语句（本指南给的写法，重构；2026-12-20 在干净环境里跑过，`v11_offline.json` 和作者的逐字节相同）：

     ```bash
     hf download google-bert/bert-base-multilingual-cased --revision 3f076fdb1ab68d5b2880cb87a0886f315b8146f8 \
       --local-dir pretrained_models/bert-base-multilingual-cased --include "*.json" "*.txt" "model.safetensors"
     python - <<'PY'
     import re; p = "paper/bayes_simul_s2st_v11/scripts/v11_offline.py"; s = open(p).read()
     s = re.sub(r'MBERT = Path\("[^"]*"\n\s*"[^"]*"\)', 'MBERT = ep.ROOT / "pretrained_models/bert-base-multilingual-cased"', s)
     open(p, "w").write(s)
     PY
     ```

2. **下载并解开解码输出**（解包写法出自 `scripts/hf/README_train_data.md`；`--include` 是本指南给的，重构）：

   ```bash
   hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data \
     --include "qabc/decode_outputs*" "qabc/adapter_rows*"        # adapter_rows 只有第 6 步用到，可以不要
   for t in hf_data/qabc/decode_outputs-*.tar.zst; do zstd -dc "$t" | tar -xf -; done      # 在 $R 里执行
   for t in hf_data/qabc/adapter_rows-*.tar; do tar -xf "$t"; done
   tail -n +2 hf_data/qabc/decode_outputs.index.tsv | wc -l          # 16343
   ```

   解开后的目录（都在 `O` = `eval_outputs/uniss_qwen3_omni_v1/` 下；按 `decode_outputs.index.tsv` 统计）：

   | 目录 | 内容 | 谁读 |
   |---|---|---|
   | `si_t1c_20261021T181440Z/full_iter0001500`（3.8 GB，8,470 个文件） | 早期语音 run `system_<名字>_m<窗口>/realsi_<d>/`：`results.jsonl`、`results_speechonly.jsonl`、`asr_speech.jsonl`、`metrics.json`、日志（也有论文之外的探索 run） | `collect_results.py`、`realsi_speech.py`、`tiers.py`、`v10_decomp.py`、`v10_talk.py`、8.5 节的两种自助法 |
   | `si_v4`（1.0 GB） | 后期文本 `realsi_grid_{s0,s0qb,s1,bma3,a2}`、`realsi_la2_s0bw`、`realsi_la2qg`、`realsi_la2low`、`realsi_off_*`、`cvss_off_{base,s0}`、dev 上的 `dev_*`、`devsp_*`；语音 `speech/`（s0 补的 8 个窗口、s1 的 `v7s1-*`、LA2 的低延迟点、离线和 CVSS）；`cvss_table1/`（A.PCP、SIM-O 的逐句结果） | `realsi_text.py`、`c1_points.py`、`offline.py`、`cvss_table.py`、`v10_devgate.py`、`v11_offline.py` 等 |
   | `qabc_v10`（1.7 GB） | s2–s4 的 RealSI 文本、s1–s4 和二值门控的 ACL（`acl_*`）、s1–s4 和规则对照的语音 `speech/`、`dev_rules/`（含 `dump/`、`frozen_labels/`）、`realsi_rules/`（含 `dump/`）、`devspeech/` | `v10_seeds.py`、`v10_calib.py`、`v10_devgate.py`、`v11_offline.py` |
   | `realsi_thinker_stream_{v1,la2dense_v1,swbayes_v1,full_thinker_op_v3_20261023T213631Z_iter200}` | 早期 RealSI 文本块 | `realsi_text.py`、`v10_seeds.py`、`v10_cluster.py` 等 |
   | `acl6060_dev_v1`、`acl6060_dev_v1_w15`、`acl6060_dev_v1_newserver15`、`acl6060_dev_v1_la2low`、`acl6060_dev_v2_thinker_op_v3s{1,2}_20261025T143042Z` | ACL 文本块和打好分的 `seg/*.seg.json` | `acl_sensitivity.py`、`v7_extras.py`、`tiers.py`、`v10_seeds.py`、`v10_cluster.py` |
   | `qabc_v19_results/speech` | `tab:adapted-la2` 的语音 run（7.6 节） | `reports/qabc_v19/la2bw_endpoints.py` |
   | `bayesrisk_v1/dev_collect2/dump`、`v2_ca_latency`、`realsi_thinker_offline_check` | `tab:crossing` 的转储（和补充文件里的相同）、每次读入的计算时间（`*.timing.jsonl`、`*.score.json`）、冻结 Thinker 的整句解码 | `v6_extras.py`、`v2_extras.py`、`offline.py`、`v11_offline.py` |

3. **补回两处丢失的自助法日志**（不补的话 `collect_results.py`、`v2_extras.py` 会因为打不开文件而退出；12.3）。两个脚本都只按行解析：`==` 开头的行是标签，下一行是 `si_paired_bootstrap` 打印的 JSON；标签必须和作者的写法一致（`generated/results.json` 的 `tests.paired_scheme1` 和 `generated/v2_extras.json` 的 `rate` 里能看到）。比较的 run 按 8.5 节；循环、标签的拼法和文件安排是本指南给的（重构）。2026-12-20 在作者磁盘上的同一批 run 上试过其中 4 对（`tab:queue` 的 En→Zh m0.5 bm1、Zh→En m1 b1；`tab:rate` 的 En→Zh ×0.75、Zh→En ×1），输出和 `results.json`、`v2_extras.json` 里的数逐位相同：

   ```bash
   SCR=reports/uniss_si_v4/scratch_inputs_v7; E=eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/full_iter0001500
   pb() { PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_paired_bootstrap "$@"; }
   # tab:queue：QABC_Δ（op4b）对 QABC（swb-q），三个 talker 种子；10 对全部写进第一个日志，另外两个留空
   { for d in en2zh zh2en; do z=$([ $d = zh2en ] && echo -zh)
       for wb in 0.5:bm1 0.5:b0 0.5:b1 1:b0 1:b1; do w=${wb%%:*}; b=${wb##*:}
         A="op4b-$b$z op4b-$b$z-seed1 op4b-$b$z-seed2"
         [ $d$b = en2zhbm1 ] && A="op4b-bm1-seed1 op4b-bm1-r2 op4b-bm1-seed2r2"     # En→Zh 的 b0 = −1 用重跑的目录（8.5 节）
         args=; for n in $A; do args="$args --a $E/system_${n}_m$w/realsi_$d"; done
         for n in swb-q-$b$z swb-q-$b$z-seed1 swb-q-$b$z-seed2; do args="$args --b $E/system_${n}_m$w/realsi_$d"; done
         echo "== $d m$w $b: plain vs queue-aware (3 seeds each)"; pb $args
       done; done; } > $SCR/p55_boot_fixed.log
   mkdir -p $SCR/p56_logs && : > $SCR/p56_logs/bootstrap.log && : > $SCR/p66_boot_bm1.log
   # tab:rate：Δ = 0.5 s、b0 = 0、talker 种子 0；plain（op4b-b0）对 r×0.75 / r×1（swb-q-b0）/ r×1.25
   { for d in en2zh zh2en; do z=$([ $d = zh2en ] && echo -zh)
       for x in 0.75:v2r0.75-b0 1:swb-q-b0 1.25:v2r1.25-b0; do
         echo "== $d rate x${x%%:*}: plain vs SDR"
         pb --a $E/system_op4b-b0${z}_m0.5/realsi_$d --b $E/system_${x##*:}${z}_m0.5/realsi_$d
       done; done; } > $SCR/p71_pair_rate.log
   ```

   用到的 60 + 8 个 run 目录的 `results.jsonl`、`asr_speech.jsonl` 都在 bundle 里（按 index 核对过）。`tab:rate` 当时比较的是哪几对没有记录，上面是按表题（Δ = 0.5 s、b0 = 0、一个 talker 种子）、7.4 节的 run 名和 `v2_extras.json` 里 `seeds: [1, 1]` 推出来的，试过的两对和作者的数一致。

4. **按读写依赖跑分析脚本**（每一行的用法出自脚本的文档字符串；文档字符串没有用法行的 `make_tables.py`、`v3_extras.py`、`v5_extras.py`、`v6_extras.py` 照 8.6 节写成 `python <脚本>`；8.6 节原来写的 `python3` 必须是 `uniss-eval` 的 Python，见第 1 步）。和 8.6 节的顺序相比有两处调整，都是按脚本读的文件推出来的：`acl_sensitivity.py` 读 `generated/v7_extras.json`，所以放在 `v7_extras.py` 之后；`realsi_text_c1.json` 由 v4 的 `realsi_text.py` 产生，作者当时是手工拷过去的（`v6_extras.py` 第 292 行的说明），这里把拷贝写成命令（重构）：

   `v10_cluster.py` 和 `v10_decomp.py` 发现 `generated/v10_cluster.json`、`generated/v10_decomp.json` 已存在就退出（“拒绝覆盖已有输出”，返回 1，结果只打印不写盘），而 R.1 第 2 步的 `cp -rn` 正好放回了作者的这两个文件。先把它们挪开（原件在 `docs/reproduce/artifacts/qabc/` 里还有一份，第 7 步照样能比较），再跑下面的命令：

   ```bash
   mkdir -p .tmp/generated_author && mv paper/bayes_simul_s2st_v11/generated/{v10_cluster,v10_decomp}.json .tmp/generated_author/
   ```

   ```bash
   S=paper/bayes_simul_s2st_v11/scripts; G=paper/bayes_simul_s2st_v11/generated; O=eval_outputs/uniss_qwen3_omni_v1
   PYTHONPATH=. python $S/collect_results.py           # → results.json、paper/bayes_simul_s2st_v11/data/*.dat
   python $S/make_tables.py
   python $S/v2_extras.py                              # 读第 3 步的 p71_pair_rate.log
   PYTHONPATH=. python $S/offline.py
   PYTHONPATH=. python $S/realsi_text.py
   PYTHONPATH=. python $S/realsi_speech.py
   mkdir -p paper/bayes_simul_s2st_v4/generated && PYTHONPATH=. python paper/bayes_simul_s2st_v4/scripts/realsi_text.py \
     && cp paper/bayes_simul_s2st_v4/generated/realsi_text.json $G/realsi_text_c1.json
   PYTHONPATH=. python $S/c1_points.py
   python $S/v3_extras.py                              # 读入库的 reports/uniss_m2_*；内容不在 v19 里，v7_extras.py 要它的输出
   python $S/v5_extras.py
   python $S/v6_extras.py
   PYTHONPATH=. python $S/v7_extras.py
   PYTHONPATH=. python $S/acl_sensitivity.py
   PYTHONPATH=. python $S/tiers.py                      # 读 seed_selection.json：select_seed.py 跑不了（见下），用补充文件里的
   PYTHONPATH=. python $S/cvss_table.py
   PYTHONPATH=. python $S/v10_seeds.py
   PYTHONPATH=. python $S/v10_cluster.py
   PYTHONPATH=. python $S/v10_calib.py dev $O/qabc_v10/dev_rules/dump --frozen $O/qabc_v10/dev_rules/frozen_labels   # 重构
   PYTHONPATH=. python $S/v10_calib.py realsi $O/qabc_v10/realsi_rules/dump                                          # 重构
   PYTHONPATH=. python $S/v10_decomp.py
   PYTHONPATH=. python $S/v10_talk.py
   PYTHONPATH=. python $S/v10_devgate.py
   PYTHONPATH=. python $S/v10_tables.py
   PYTHONPATH=. python $S/v11_offline.py                # 读 v10_talk.json、两种规则转储和冻结标签
   python $S/v11_tables.py
   ```

   `v10_calib.py` 当时的两次调用没有保存（8.5 节）；上面的参数按它的文档字符串和作者输出的内容定：`v10_calib_dev.json` 有 `label_disagreement` 和 `frozen` 一栏，`v10_calib_realsi.json` 没有，所以 dev 带 `--frozen`、RealSI 不带；`--glob` 用默认的 `blocks_*_qrp5*.jsonl`。

5. **`tab:adapted-la2`**：`la2bw_endpoints.py` 把语音目录写死成内存盘 `/dev/shm/qabc_v19_la2bw_b/speech`。bundle 里的 `qabc_v19_results/speech` 就是那个目录的文本拷贝（目录结构相同），链回去即可（重构；也可以照 7.6 节改脚本第 20 行）：

   ```bash
   mkdir -p /dev/shm/qabc_v19_la2bw_b && ln -s "$PWD/eval_outputs/uniss_qwen3_omni_v1/qabc_v19_results/speech" /dev/shm/qabc_v19_la2bw_b/speech
   PYTHONPATH=. python reports/qabc_v19/la2bw_endpoints.py     # → reports/qabc_v19/la2bw_endpoints.json（入库，可直接对照）
   ```

   `/dev/shm` 在仓库外、整台机器共用，链接会留在那里；不想在仓库外写东西就照 7.6 节改第 20 行（2026-12-20 在干净克隆上用的是这个办法，输出和入库的 `la2bw_endpoints.json` 完全相同，约 4 分钟）。

6. **6.6 节的 dev 选存档**（要第 2 步的 `qabc/adapter_rows`）：用 6.6 节的 `si_dev_select` 命令，只把 `--out` 换成一个新文件（换输出文件是重构），再和 bundle 里的 `choice.json` 比较。2026-12-20 在作者磁盘上的同一批文件上重跑过，输出和 `choice.json` 完全相同（选第 200 步）。

7. **核对。** 第 4 步会覆盖 R.1 第 2 步放回的 `generated/*.json`；作者那次的原件仍在 `docs/reproduce/artifacts/qabc/` 里，逐个比较（重构）：

   ```bash
   for f in paper/bayes_simul_s2st_v11/generated/*.json; do cmp -s "$f" "docs/reproduce/artifacts/qabc/$f" || echo "不同：$f"; done
   ```

   字节不同时再按键比较数值：有些脚本按目录遍历的顺序写键，顺序不同不算差异。之后按第 9 节的对照表、第 11 节的目标值和 v19 的 tex 逐项核对，PDF 照 R.2 第 8 步编译。

   2026-12-20 在干净克隆上按 R.4 全程跑过一遍（第 4 步共约 1.6 小时，`v10_seeds.py` 约 19 分钟、`v11_offline.py` 约 24 分钟最慢），比较结果：
   - 字节相同或数值相同：`acl_sensitivity`、`c1_points`、`cvss_table`、`realsi_speech`、`realsi_text`、`realsi_text_c1`、`tiers`、`v2_extras`、`v3_extras`、`v6_extras`、`v7_extras`、`v10_seeds`、`v10_decomp`、`v10_talk`、`v10_devgate`、`v11_offline`，以及 `reports/qabc_v19/la2bw_endpoints.json`（`git diff` 为空）。`v10_cluster.json` 只多出每个检验的 `hi` 键（值 3.0，脚本后来加的区间上限），其余数值相同。
   - `v10_calib_{dev,realsi}.json`（和汇总它们的 `v10_extras.json`）：只有 AUC 在小数点后第六位不同（例如 0.792593 对 0.792590），ECE、标签分歧率完全相同；表里只用 ECE。
   - `results.json`：多出 Vote 在 Zh→En、0.5 s 窗口的一个点（22.89 BLEU，LAAL 2.85 s），因为 bundle 里有 `system_vote8g0.8_m0.5/realsi_zh2en` 这个 run，而作者的 `results.json` 生成在这个 run 之前。v11 的 `tab_appendix_full.tex`、`tab_realsi_main.tex` 因此多一个 Vote 格子；v19 的正文表和补充 CSV 都不含这个点，不受影响。
   - `offline.json`：多出 `cvss:<d>.speech:base`（36.6 / 28.17），就是 `tab:cvss` 冻结 Thinker 那一行的数；作者的副本没有这两个键。
   - `v5_extras.json`：`relabelled` 列出了 14 个被改名的 tex（作者的为空，因为作者那次的 tex 已经改过名）；数值部分相同。
   - v11 的 `tab_cvss.tex`、`tab_range_tests.tex` 只有表题措辞不同（作者入库的 tex 是后来手工改过的），数字相同。
   - 第 4 步不重写的文件（`dev_selection`、`seed_selection`、`realsi_speech_v4count`、`v10_rules_test`、`v10_seeds_interim{1,2}`、`v11_cont`、`v11_cont_s1`、`v11_devctrl`）保持补充文件里的原样。
   - 第 6 步的 `choice.json`、第 8 步的 `p62final_fixed_{en2zh,zh2en}.jsonl` 逐字节相同；`p64_scores.jsonl` 的 61 行和入库的相同，另多 4 行 w5 的分数（入库文件没有留 w5，12.3 节）。

8. **（可选）重算入库的中间打分。** 这些文件已经入库在 `reports/uniss_si_v4/scratch_inputs_v7/`，第 4 步直接读；它们的输入也都在 bundle 里，可以不用 GPU 重算后和入库的比较（输出写到新文件名，不要覆盖入库的）：`tab:range` 的 `p62final_fixed_<d>.jsonl`、`p67_lowlat_<d>.jsonl`（8.5 节的 `si_budget_bootstrap` 命令，`E` 同上）；ACL 的 `p64_scores.jsonl`（7.5 节的 `si_streamlaal score`，`--dump` 指向一个新目录，免得覆盖 bundle 里的 `seg/`）；四个早期文本目录的 `p70_text/*.txt`（8.5 节末尾的 `si_text_eval`）；正文的 word-level LAAL（8.3 节的 `laal_defs.py`，单说话人部分只读本论文的语音 run）。

9. **从重算的表到 v19 的 PDF。** v19 编译进 PDF 的文件里，只有 `data/*.dat` 和 `generated/tab_crossing.tex` 是 `V11S` 的脚本直接写的（上面第 4 步已重算）；外部基线的 `.dat`、`figures/curves.tex` 和 v14–v17 的 `body_*.tex` 由 `SB/fill_paper_v1*.py` 写，`tables/*.tex`、`generated/app_*.tex`、`figures/queue_effect.tex` 和附录里的表是手写的。逐个文件的来源、重跑填表链的命令、手写文件和重算结果的逐数核对，以及 `tab:calib`、`tab:oracle` 两处只在作者会话记录里留下的数，见 9.1 节（2026-12-20 在干净克隆上全部跑过：填表链 54 个输出逐字节相同，手写文件的数字全部能在重算的表或 json 里找到，PDF 文字和入库的相同）。

**路线 C 做不到的**（需要音频、GPU，或输入没有发布）：

- 重新做 ASR、重新合成：`asr_speech.jsonl` 是作者那次的转写，重新识别要有 wav（路线 A 第 5 步）。同理，CVSS 的 A.PCP、SIM-O（`cvss_table1_metrics.py` 读 wav）、`si_extra_metrics` 和 `si_ca_latency time`（GPU）、`frozen_labels.py`（GPU）都不能重跑；它们的输出在 bundle 里，下游脚本直接用。
- `select_seed.py`：spontaneous dev 的参考 `data/si_spont_v1/dev_*_ref.jsonl` 2026-12-21 起在 bundle `qabc/spont_dev` 里（5.6 节），连同 bundle 里 `si_v4/devsp_*` 的解码输出可以重新打分；也可以直接用补充文件里的 `generated/seed_selection.json`。
- （2026-12-21 更新：下面这一条列的早期文本目录和“4 ckpts”文本块已找回，在 bundle `qabc/recovered_s3_text` 里，汇总可以从文本块重算；两个共识标签适配器的存档也在模型仓库 `qabc/consensus_lora/`。原文保留作对照。）文本块不在 bundle 里的运行（12.3 第 6 条）：“4 ckpts”的 RealSI 文本（s0 的第 400/600/800 步存档现在在 HF 上，可以合并后按 7.3 节重新解码，但要 GPU，走路线 A）、两个共识标签适配器（存档已丢失）、RealSI 的 oracle（`realsi_thinker_stream_bayeslr_v1`）、TTB / Hold 0.5 s / Vote 2 s / 速率敏感性的早期文本目录（`realsi_thinker_stream_{virtual_v1,v2base,v2abl}`）。这些系统在表里的文本数（`tab:ablation`、`tab:rate` 由 `v2_extras.py` 读入；`tab:oracle` 是手写的，第 9 节）来自入库的 `p70_text/*.txt` 汇总，所以照样能出表、能核对，只是不能从文本块重算这些汇总；这些系统的语音 run（`vr-t0.5`、`hold`、`v2r*` 等）在 bundle 里。
- `tab:calib`：**2026-12-21 起可以不用 GPU 重算**。原始输出 `rows_v1.npz`、`table_v1.json` 和先验网络存档已找回（bundle `qabc/calib_inputs`、模型 `qabc/calib_prior_head/`）。先用 `export_commit_head.py --checkpoint-dir checkpoints/uniss_qwen3_omni_v1/prior_oracle_noagree_v1_20261023T131754Z/iter_0000468 --rows data/si_bayes_lr_v1/rows_v1.npz --label final --out data/unist_simul_thinker_v1/p1/heads/prior_oracle_noagree_v1_20261023T131754Z.pt --check`（CPU，`PYTHONPATH=.:third_party/Megatron-LM`）导出先验头，再跑 8.5 节的 `si_bayes_lr fit`（先把 bundle 里的 `table_v1.json` 改名留作对照）。2026-12-21 实测：重算的 `table_v1.json` 除两个路径字段外和原件完全相同，四行 NLL/ECE/AUC/Units@risk 都与表一致。

### R.5 三条路线都覆盖不到的地方

- 路线 A、B 的论文数字不能逐位重现（vLLM 跨机器不确定、早期和后期两种服务方式混在一条曲线里、代码在 10-26 首次提交之前就地改过等，12.4 节）；作者自己在两台服务器之间重跑，ACL 的 BLEU 差 0.2–0.4。路线 C 用的是作者的解码输出，没有这个问题，但它只验证“从解码输出到表”这一段。
- ~~`tab:calib` 的原始输出已丢失~~ 已找回，可以重算（R.4 的 `tab:calib` 条）。`tab:queue` 的三个原始自助法日志和 `tab:rate` 的 `p71_pair_rate.log` 已丢失，但输入的语音 run 都在 `qabc/decode_outputs` 里，按 R.4 第 3 步可以不用 GPU 重新生成（重构；试过的几对和作者的数逐位相同）。
- “4 ckpts”消融行：s0 的第 400/600/800 步存档已经发布，但它们当时的 RealSI 文本块已丢失，只剩 `p70_text/*.txt` 汇总；要重算就得用 GPU 重新解码（R.2 第 1–2 步 + 7.3 节）。两个共识标签适配器的存档和第一个的训练行已找回（模型 `qabc/consensus_lora/`、bundle `qabc/recovered_s3_text`），“4 ckpts”的 RealSI 文本块也在这个 bundle 里。
- spontaneous dev（`data/si_spont_v1`，只用于给延迟档表挑适配器种子）的语料来自需申请的 GigaSpeech 和 WenetSpeech。作者的原件（句子表、机器参考译文、`audio/{en,zh}_dev` 的 662 个 dev wav、`audio/{en,zh}_train` 的 20,000 个 wav，以及 `dump_*` 转储，共 20,687 个文件、4.12 GB）2026-12-21 已上传到私有数据集的 bundle `qabc/spont_dev`；公开前要先确认 GigaSpeech/WenetSpeech 的许可。也可以按 5.6 节自己重建，参考译文的 Hy-MT2 模型路径是作者单位内部的。
- 5.1 节的 UniST 清洗和对齐链条（重建 `stage_a_source` 全部 150 万条、a45/a68、清洗索引）只有部分命令；路线 B 直接用发布的结果，不重跑这条链。
- 外部基线（SeamlessStreaming、X-Translator、Hy-SimulMT + Qwen3-TTS、Qwen3-Omni 自带 Talker）有入库的结果 JSON；重跑要按 7.11 节，部分采样没有固定种子。

---

## 0. 记号与术语

### 0.1 路径缩写

| 缩写 | 含义 |
|---|---|
| `$R` | 仓库根目录（克隆出来的目录）。所有命令都在 `$R` 下执行。 |
| `$J` | 脚本里写死的上层根目录。它的字面值在 `reports/uniss_si_v4/make_p0_jobs.py` 的 `PY = (...)` 一行里（`PATH=` 后面、`/venvs/` 前面的那一段）。作者机器上 `$R = $J/projects/UniSS`。本指南不重复这个字面值，一律写 `$J`。 |
| `U` | `experiments/uniss_qwen3_omni_v1`（模型定义、Megatron 训练入口、解码、打分、数据构建）。 |
| `O` | `eval_outputs/uniss_qwen3_omni_v1`（本论文几乎所有输出；`eval_outputs/` 被 `.gitignore` 忽略）。 |
| `SB` | `experiments/s2st_baselines_v1`（外部基线）。 |
| `V11S` | `paper/bayes_simul_s2st_v11/scripts`（论文的分析与制表脚本；**不在主仓库的 git 里**，见 2.3 和 12.1）。 |
| `$PYV` | `$J/venvs/vllm_omni_030/bin/python`（vLLM 0.30 环境，跑 Thinker 解码和 Talker 合成）。 |
| `$PYE` | `$J/conda_envs/uniss-eval/bin/python`（跑 ASR、打分、数据构建）。 |
| `$PYQ` | `$J/conda_envs/qwen3omni/bin/python`（跑 Megatron 训练、合并 LoRA、部分打分）。 |

`uniss_qwen3_omni`、`uniss_si_v4`、`qabc_v10`、`bayes_simul_s2st` 都只是目录名里的历史代号，没有别的含义。

### 0.2 模型与组件：论文名称和仓库内部名称

| 论文里的名称 | 仓库内部名称 / run id | 说明 |
|---|---|---|
| Thinker | `base`（不带 `--thinker`） | 文本侧模型：公开的 Qwen3-Omni-30B-A3B-Instruct 的音频编码器加文本 LLM，冻结。用 vLLM 提供服务，贪心解码，每次读入最多生成 160 个 token，上下文 8192。 |
| QABC adapter（适配器） | `op_v3`、`Plan 4b`、`oracle-prefix`；种子 `s0`–`s4` | 加在 Thinker 文本 LLM 第 32–47 层 q/k/v/o 上的 LoRA（秩 32，α 64，约 890 万参数）。它让 Thinker 在草稿译文里自己写出“等待标记”：标记之前的译文是它认为不会再被改的部分。训练标签来自整句音频（full-context）。训练后把 LoRA 合并进权重，得到“adapted Thinker”（合并后的完整模型目录，每个约 66 GB）。 |
| wait marker（等待标记） | `<\|box_end\|>`，token id 151649 | 适配器输出的标记。它在每个位置的概率就是论文的 hazard；`<\|im_end\|>`（151645）是句子结束。（这里的反斜杠只是表格转义，token 本身是尖括号加竖线的形式。） |
| base bias b0 | `--wait-biases`，文件名里的 `b1`、`b0`、`bm1`（= −1）、`b2` | 加在等待标记 logit 上的常数，决定阈值 τ0 = σ(b0)。论文主设置 b0 = 1。 |
| QABC（完整方法） | `swb-q-*`、`AmortRisk`、`+SDR`；`--policy selfwait --sw-queue-rate <r>` | 适配器的后验加“看播放队列的阈值”：已提交但还没播完的语音越多，等待越便宜，阈值越高。 |
| QABC_Δ（常数延迟变体） | `op4b-*`、`Amort`；`--policy selfwait`，不带 `--sw-queue-rate` | 同一个适配器，阈值不看队列。 |
| TTB（test-time posterior，测试时后验） | `vr-t0.5`、`Head`；`--policy head` | 不训练 Thinker：一个小的 MLP“先验头”（6.4 节）加上“虚拟草稿一致性”证据（β = 4，虚拟前瞻 500 ms），阈值 0.5。 |
| LocalAgreement（LA2） | `la2`；`--policy la2`（默认策略） | 基线：相邻两次读入的草稿的公共前缀才提交。 |
| Hold-n | `hold`、`v2hold`；`--policy hold` | 基线：每次保留草稿末尾 n 个单位不提交（默认英文 2 词、中文 3 字）。 |
| Vote | `vote8g0.8`、`v2vote`；`--policy vote --n 8 --gammas 0.8` | 基线：每次读入采样 8 个译文，一致度达到 γ 的前缀才提交。v19 的结果表里没有 Vote 这一行；它出现在正文的基线说明、计算时间那一句、附录的策略说明，以及补充材料的运行点 CSV 里。 |
| LA2 on the adapted Thinker | `la2bw`；`--policy la2 --thinker <s0> --ban-wait` | 对照：LA2 用同一个适配后的 Thinker，禁止输出等待标记。 |
| 速率 r | `--sw-queue-rate` | 队列模型里每个目标单位的播放时长：En→Zh 0.191 s/字，Zh→En 0.339 s/词。阈值上限 0.9975 写死在代码里。 |
| Talker | `T1c`，目录 `O/si_t1c_20261021T181440Z/autoext/export_1500/uniss` | 语音侧模型：UniSS（1.5B，生成 BiCodec 语义 token）经过三步微调得到的流式分块 Talker，取第 1500 步。它不是公开模型（6.1–6.3 节）。所有“我们的系统”和 LA2/Hold/Vote/TTB 基线都用它把提交的文本说出来。 |
| R2 | run `e2_clean1_kl05_teacher_20261021T095400Z` | Talker 的第一步：在清洗过的 UniST 上离线微调 UniSS。也是后两步的冻结教师。 |
| T1b | run `si_t1b_20261021T164343Z` 第 1000 步 | Talker 的第二步：分块流式训练。T1c 从它初始化。 |
| 适配器种子 s0…s4 | run `thinker_op_v3_20261023T213631Z`（s0）、`thinker_op_v3s{1,2}_20261025T143042Z`、`thinker_op_v3s{3,4}_20261031` | 同一配方、不同训练种子的五个适配器。s0 在跑测试集之前就固定下来（论文的“seed 0”）。内部也把 s0 在 b0 = 1 的设置叫 `A0`。 |
| talker seed | 目录名后缀：无（种子 0）、`-seed1`、`-seed2` | Talker 采样的随机种子。语音数字多数是三个 talker 种子的平均。 |
| p5 / seqb / glob / recal | `si_qabc_rules --rules ...` | 在同一批草稿上回放不同决策规则：`p5` 是部署规则的回放。v19 只用到 `p5` 的转储（校准表）和“逐单位精确阈值”的 dev 对照。 |
| qb | `--sw-queue-binary` | 二值队列门控（对照；v19 正文只引用了 LA2 上的队列门控数字）。 |

### 0.3 测试集、读入窗口和延迟档

| 名称 | 含义 |
|---|---|
| RealSI | 真实同传场景的测试集：每个方向 10 场讲话，按句切好。En→Zh 346 句，Zh→En 431 句。逐句评测。 |
| ACL 60/60 | ACL 60/60 开发集的 5 场英文技术报告，En→Zh。长音频按停顿切成 633 段，译文拼接后用 StreamLAAL 重新对齐到 468 个参考句上打分。只做文本评测。 |
| CVSS-T | CVSS-T 的 zh↔en 测试集，每个方向 4,897 句。只做离线（整句）评测。 |
| dev | 从 UniST 训练域留出的 805 句（En→Zh 408，Zh→En 397）：`data/si_thinker_oracle_prefix_v1/dev_items_{en2zh,zh2en}.jsonl`。只用来选检查点和做 dev 对照。 |
| spontaneous dev | `data/si_spont_v1`：GigaSpeech 测试集和 WenetSpeech DEV 里抽的自发语音（英文 262 句，中文 400 句），参考译文是机器译的。只用来给延迟档表选适配器种子。 |
| 读入窗口 Δ（read window） | 每次给 Thinker 多读多少秒源音频。测试集用 15 个窗口：0.5、0.6、0.75、0.9、1、1.1、1.25、1.5、1.75、2、2.5、3、4、5、6 s；dev 用 8 个：0.5、0.75、1、1.25、1.5、2、2.5、3 s。离线评测用 60 s 窗口（整句一次读完）。 |
| 延迟档 m1–m4（tier） | SimulS2ST-Omni 论文的四个读入档位（m 秒的读入窗口）对应的延迟预算；那篇论文没有给出每档的 LAAL，预算是作者从它的质量–延迟图（Fig. 3、Fig. 5）上读出来的。RealSI En→Zh：1.18 / 1.98 / 2.46 / 2.98 s；Zh→En：1.18 / 1.92 / 2.40 / 2.98 s；ACL 60/60：1.30 / 1.90 / 2.48 / 2.89 s。 |
| E1 / E2 | 论文预先规定的两个终点。E1：在两条“质量–延迟”曲线都覆盖、且不超过 3.0 s 的延迟范围内，每 0.05 s 取一点，我们的 BLEU 减 LA2 的 BLEU 的平均。E2：在相同质量下节省的延迟的平均。定义见 8.4 节。 |

**测试集规则**：RealSI、ACL 60/60（以及本仓库另一篇论文用的 AliMeeting）只作测试集，从不用于训练、调参或选检查点。所有选择（适配器检查点、b0、延迟档表的适配器种子）都只在 dev 和 spontaneous dev 上做。

---

## 1. 论文检验什么

论文的问题是：同声传译系统每读入一段源语音，应该把草稿译文的多大一段前缀“提交”出去（交给 Talker 说出来、不能再改）。论文把它写成一个贝叶斯决策：对“稳定长度”（草稿里以后不会被改的前缀长度）做后验估计，再按“等待的代价”和“说错的代价”定阈值。

被检验的三个说法和对应的实验：

1. **摊销（amortized）的后验比测试时估计的后验好。** 适配器在训练时用整句音频的标签学会后验（QABC_Δ、QABC），对比不训练 Thinker 的测试时后验（TTB）。实验：`tab:range`、`tab:calib`、`tab:ablation`、`tab:oracle`。
2. **阈值应该看播放队列。** QABC 对比 QABC_Δ（同一适配器、同一窗口、同一 b0）。实验：`fig:queue`、`tab:queue`、`tab:rate`、`tab:timeaxes`。
3. **完整方法在三个测试集上都不差于 LocalAgreement，并且能到更低的延迟档。** 主比较（QABC，b0 = 1，对 LA2 的 15 个窗口）：`tab:primary`；延迟档：`tab:realsi-main`；曲线：`fig:curves`；稳健性：`tab:v10-robust`、`tab:adapted-la2`。

另外：`tab:cvss` 检查适配器不损害离线翻译质量；`tab:omnitalker` 把 Talker 换成 Qwen3-Omni 自带的 Talker；`tab:crossing` 比较短视的逐单位规则和全局最优前缀；`tab:v10-calib` 检查后验在策略自己产生的读入上是否仍然校准。

被比较的系统：

| 系统 | 来源 | Thinker | Talker |
|---|---|---|---|
| QABC、QABC_Δ | 本文 | Qwen3-Omni + 适配器 | T1c |
| TTB、LA2、Hold-n、Vote | 本文实现的策略 | Qwen3-Omni（冻结） | T1c |
| LA2（adapted Thinker） | 对照 | Qwen3-Omni + 适配器（禁等待标记） | T1c |
| SeamlessStreaming | 我们用公开权重跑 | — | — |
| X-Translator | 我们用公开权重跑 | — | — |
| Hy-SimulMT | 我们用公开权重跑（文本），用 Qwen3-TTS 说出来 | — | Qwen3-TTS |
| Qwen3-Omni（own Talker） | 我们用公开权重跑，只在 CVSS-T 离线表里 | Qwen3-Omni | Qwen3-Omni 自带 Talker |
| SimulS2ST-Omni、LiveInterpret 以及 `tab:cvss` 里带 †、‡ 的行 | **引用别人论文里的数字**，没有运行 | — | — |

---

## 2. 克隆后有什么、缺什么

### 2.1 `.gitignore` 忽略的东西

`.gitignore` 忽略：`data/`、`checkpoints/`、`third_party/*`（只保留 `third_party/liveinterpret_training_pipelines`）、`runs/`、`eval_outputs/`、`logs/`、`outputs/`、`pretrained_models`、`.cache/`，以及所有 `*.parquet *.safetensors *.ckpt *.pt *.pth *.bin *.idx *.npy *.npz *.flac *.wav *.mp3 *.mp4 *.log`。

所以克隆下来**没有**：任何数据集、任何模型权重、任何检查点、任何解码输出、Megatron-LM 源码、运行日志。

注意：规则 `data/` 会匹配任何层级的 `data` 目录，所以代码目录 `experiments/uniss_omni_s2st_v1/data/` 也被忽略了，里面的三个 Python 文件原来从没提交过（见 12.1 第 1 条）；后来已经用 `git add -f` 补进 git（2.5 节）。

### 2.2 克隆里有的（和本论文有关的）

| 路径 | 内容 |
|---|---|
| `experiments/uniss_qwen3_omni_v1/` | `training/`（Megatron 训练入口：`pretrain_thinker_sd.py`、`merge_thinker_sd.py`、`export_e2.py`、`build_audio_index.py` 等）、`evaluation/`（`si_thinker_stream.py` 解码、`si_infer.py` Talker 合成、`si_metrics.py`、`si_streamlaal.py`、`si_budget_bootstrap.py`、`si_paired_bootstrap.py`、`si_commit_head.py`、`si_dev_select.py`、`si_qabc_rules.py`、`si_ca_latency.py`、`si_text_eval.py`、`si_longform_demo.py` 等）、`data_clean/`（数据构建）、`scripts/`（启动脚本 `run_thinker_sd.sh`、`run_si.sh`、`run_e2.sh`、`run_si_probe.sh`）。 |
| `evaluation/` | 通用打分：`asr_transcribe.py`、`text_metrics.py`、`autopcp_metrics.py`、`cvss_manifest.py`。 |
| `reports/uniss_si_v4/` | 作业生成器（`make_p0_jobs.py`、`make_c1_jobs.py`、`make_tier_jobs.py`、`make_tier2_jobs.py`、`make_speech_jobs.py`、`make_v8_jobs.py` 等）、`jobs/*.json`（当时实际提交的作业表）、`speech_only.py`、`cvss_table1_metrics.py`、`run_cvss_table1.sh`、`scratch_inputs_v7/`（早期统计检验的输出，33 个文件）、`diag/*.json`。 |
| `reports/qabc_v10/` | 五个适配器种子的实验：`make_v10_jobs.py`、`make_talker_tasks.py`、`talker_worker.py`、`start_workers.sh`、`train_seeds.sh`、`frozen_labels.py`、`jobs/`。 |
| `reports/qabc_v19/` | “LA2 用适配后的 Thinker”对照：`make_la2bw_tasks.py`、`start_la2bw.sh`、`talker_worker_shm.py`、`la2bw_endpoints.py`、`la2bw_endpoints.json`。 |
| `experiments/s2st_baselines_v1/`、`experiments/baselines_xtranslator_v1/`、`experiments/baselines_hysimulmt_v1/`、`experiments/baselines_hysimulmt_qwen3tts_v1/` | 外部基线的运行、打分脚本，以及把结果填进论文的 `fill_paper_v1*.py`。 |
| `reports/s2st_baselines_v1/*_results/`、`paper/baselines_results/seamless/` | 外部基线每个运行点的打分结果（小 JSON）。 |
| `scripts/gpu_queue/gpuq7.py` | 作者用的 GPU 作业队列（7.1 节）。 |
| `training/MEGATRON_COMMIT`、`training/patches/`、`scripts/apply_megatron_full_validation_patch.sh` | Megatron-LM 的版本钉和一个本地补丁。 |
| `scripts/download_hf_assets.sh`、`download_weight.py` | 下载 UniSS 权重和 UniST 数据。 |
| `paper/bayes_simul_s2st_v19/` | 论文 LaTeX 源（147 个文件，1.4 MB）：`main.tex`、`sections/`、`tables/`、`figures/`、`generated/`、`data/*.dat`、`supplementary/*.csv`。可以直接编译（第 10 节）。 |
| `paper/bayes_simul_s2st_v14…v17_*plan*.md` | 历次修订计划（v18 的修订说明和 v19 的修订计划没有入库）。 |
| `docs/migration/new_server_run_guide.zh-CN.md` | 换服务器时写的运行说明（针对论文较早的版本；其中 s0 的训练命令和实际运行不一致，见 12.6）。 |

### 2.3 克隆里没有、但复现需要的

下表的“脚本期望的位置”都相对 `$R`，除非以 `$J` 开头。“代码和小文件”一表是写作时的状态：其中的文件后来都进了 git 或补充文件（2.5 节）；权重和训练数据现在多数在 HF 上（2.6 节）。现状以 12.0 节为准。

**代码和小文件（本应入库却没有入库的）**——完整清单和大小见 12.1：

| 内容 | 为什么需要 |
|---|---|
| `experiments/uniss_omni_s2st_v1/data/{__init__.py,wds_resolver.py,dual_source.py}` | Talker 训练和 `build_audio_index.py` 都 `import` 它们；缺了直接报错。 |
| `paper/bayes_simul_s2st_v11/scripts/`（32 个脚本）、`paper/bayes_simul_s2st_v4/scripts/` | 论文所有的 E1/E2、延迟档、校准、稳健性分析和制表脚本。`paper/bayes_simul_s2st_v2` 到 `v11` 各自是独立的嵌套 git 仓库，主仓库一个文件都没跟踪。 |
| `paper/bayes_simul_s2st_v12_baselines` … `v18` | `fill_paper_v12.py` … `fill_paper_v17_body.py` 读写的目录；v19 的表是从这些版本一路改过来的。 |
| `.tmp/pylib_jieba` | 所有 Thinker 作业的 `PYTHONPATH` 里都有它（一个指向 `uniss-eval` 环境里 `jieba` 包的目录，让 vLLM 环境能 `import jieba`）。 |
| 环境的锁定文件 | 已补（2026-12-21）：`docs/reproduce/envs/` 有 13 个环境的完整 `pip freeze` 和 conda 显式清单，见 3.2 节。 |

**第三方代码**：

| 内容 | 公开来源 | 脚本期望的位置 |
|---|---|---|
| Megatron-LM | GitHub `NVIDIA/Megatron-LM`，commit `4bf7fca050ae55ef58e299003fd12d769aac81e0`（包版本 0.19.0；钉在 `training/MEGATRON_COMMIT`），再打一个本地补丁：`bash scripts/apply_megatron_full_validation_patch.sh` | `third_party/Megatron-LM` |
| seamless_communication | GitHub `facebookresearch/seamless_communication`，commit `9a081e93…`（`SB/seamless/install_env.sh`） | 由 `SB/seamless/install_env.sh` 安装 |
| X-Translator、X-Voice | GitHub `zhaoyx239/X-Translator`（commit `dc6a59a`）、GitHub `sunnyxrxrx/X-Voice`（commit `817bcdd9f8173eb01c7d5c895858b1d93780d9d0`） | `$J/models/xtranslator/` 及安装脚本指定的位置（安装脚本未入库，见 12.1） |
| Hy-SimulMT / SimulInfer | GitHub `Tencent-Hunyuan/Hy-SimulMT`，commit `7efcb18c…`（SimulInfer 0.5.18） | 安装脚本未入库 |
| stopes（AutoPCP） | `facebookresearch/stopes`，commit `a4e75e8`（装进 `uniss-eval`，包版本 2.2.1） | Python 包 |

**模型权重**：

| 模型 | 公开来源 | 脚本期望的位置 | 用途 |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct | Hugging Face `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `pretrained_models/Qwen3-Omni-30B-A3B-Instruct`（`U/evaluation/si_thinker_stream.py` 第 59 行、`U/scripts/run_thinker_sd.sh`） | Thinker；适配器的底座；`tab:cvss` 的“own Talker”行 |
| UniSS | Hugging Face `cmots/UniSS`：`bash scripts/download_hf_assets.sh uniss` 或 `python download_weight.py` | `pretrained_models/UniSS`（Talker 的分词器和 BiCodec 前端，`U/evaluation/si_infer.py` 第 913 行） | Talker 的底座和前端 |
| UniSS（只含 LM 权重的副本） | 同上，`snapshot_download("cmots/UniSS", local_dir="pretrained_models/UniSS_full", allow_patterns=["*.json","*.txt","*.safetensors","merges.txt","vocab.json"])`（出处：作者会话命令历史） | `pretrained_models/UniSS_full`（`U/scripts/run_si.sh` 的 `ANCHOR_PATH`、`run_e2.sh` 的初始化） | R2 的初始化、T1b/T1c 的锚点 |
| Talker T1c | HF 模型仓库 `happyjason/simul-s2st-checkpoints` 的 `shared/talker_t1c`（3.5 GB，2.6 节）；或按 6.1–6.3 重新训练。 | `O/si_t1c_20261021T181440Z/autoext/export_1500/uniss` | 所有语音实验 |
| 5 个 adapted Thinker（合并后的模型，各 66 GB）和它们的 LoRA 检查点（s0 69 MB，其余各 18 MB） | LoRA（第 200 步）在 HF 模型仓库的 `qabc/thinker_lora/op_v3_s{0..4}/iter_0000200`；合并模型没有上传，按 R.2 第 2 步从 LoRA 重建。s0 的第 400/600/800 步也在 HF 上（`qabc/thinker_lora/op_v3_s0/iter_0000{400,600,800}`）。或按 6.5 重新训练。 | `O/thinker_op_v3_20261023T213631Z/thinker_merged_i200`、`O/thinker_op_v3s{1,2}_20261025T143042Z/thinker_merged`、`O/thinker_op_v3s{3,4}_20261031/thinker_merged_i200`；LoRA 在 `checkpoints/uniss_qwen3_omni_v1/thinker_op_v3*` | QABC、QABC_Δ |
| TTB 的先验头 `head_cons_all.pt`（167,560 字节） | 补充文件 `docs/reproduce/artifacts/qabc/data/unist_simul_thinker_v1/p1/heads/` 和 HF 模型仓库的 `qabc/prior_head`；或按 6.4 重新训练（初始化没有固定种子）。 | `data/unist_simul_thinker_v1/p1/heads/head_cons_all.pt` | TTB；适配器训练数据的滚动采样 |
| Whisper-large-v3 | Hugging Face `openai/whisper-large-v3`（`evaluation/asr_transcribe.py` 的默认 `--whisper-model`） | HF 缓存 | 英文 ASR |
| Paraformer-zh | ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`（默认 `--paraformer-model`） | ModelScope 缓存 | 中文 ASR |
| AutoPCP-multilingual-v2、wav2vec2-large-xlsr-53、wavlm-base-plus-sv | AutoPCP 比较器来自 stopes 的发布；`facebook/wav2vec2-large-xlsr-53`；`microsoft/wavlm-base-plus-sv` | `$J/evaluation_models/{AutoPCP-multilingual-v2,wav2vec2-large-xlsr-53,wavlm-base-plus-sv}`（`reports/uniss_si_v4/cvss_table1_metrics.py` 第 18 行） | `tab:cvss` 的 A.PCP 和 SIM-O |
| Qwen3-ASR-1.7B | Hugging Face `Qwen/Qwen3-ASR-1.7B` | 路径写死在 `U/data_clean/qwen3_asr_score.py` 第 29 行 | UniST 清洗；X-Translator 的 ASR |
| OmniAlign | Hugging Face `WPS-Qingqiu/OmniAlign` | 路径写死在 `U/data_clean/omni_align.py` 第 31 行 | 流式训练数据的字词对齐 |
| Qwen3-ForcedAligner-0.6B、GLM-4 语音分词器、bert-base-multilingual-cased | 各自的公开发布（版本见 `scripts/simul_uniss_subsecond_v2/setup_formal_alignment_env.sh` 和 `configs/experiments/simul_uniss_subsecond_v2/formal_15shard.env`） | 见配置文件 | UniST 源语音重建和对齐（5.1 节） |
| SeamlessStreaming | Hugging Face `facebook/seamless-streaming`（commit `82746da7…`） | `$J/models/seamless-streaming` | 基线 |
| X-Translator 的组件 | `Qwen/Qwen3-ASR-1.7B`、`NiuTrans/LMT-60-8B`、`XRXRX/X-Voice`（CC-BY-NC）、`charactr/vocos-mel-24khz`、ModelScope `iic/speech_campplus_sv_zh-cn_16k-common` | `$J/models/xtranslator/` | 基线 |
| Hy-SimulMT | Hugging Face `tencent/Hy-SimulMT-30B-A3B`（树 `56c233df…`） | 见 `experiments/baselines_hysimulmt_v1/serve_hy.sh` | 基线（文本） |
| Qwen3-TTS | Hugging Face `Qwen/Qwen3-TTS-12Hz-0.6B-Base`（修订 `5d839924…`） | 见 `experiments/baselines_hysimulmt_qwen3tts_v1/` | 把 Hy-SimulMT 的文本说出来 |
| Hy-MT2-30B-A3B-FP8 | 路径写死为作者单位内部的共享盘；公开来源没有查证 | `U/data_clean/translate_dev_refs.py` | spontaneous dev 的机器参考译文 |

**数据集**：

| 数据 | 公开来源 | 脚本期望的位置 | 用途 |
|---|---|---|---|
| UniST | Hugging Face 数据集 `cmots/UniST`（只有 codec token，198 个训练 parquet，CC-BY-NC-4.0）：`bash scripts/download_hf_assets.sh unist`。只用到 `train-00000` 到 `train-00014`（150 万行）。 | `data/raw/UniST/train-NNNNN.parquet` | Talker 训练；适配器训练的句子池；dev |
| RealSI | 论文引用 arXiv:2407.21646。公开发布在 GitHub `byteresearchcla/RealSI`（CC BY 4.0；只发布标注，音频用它的 `toolkits/download_audio.py` 从源视频下载，见 5.3 节）。作者当时是从内部存储拷的压缩包。 | `data/raw/realsi/RealSI_data/data/{en2zh,zh2en}/{audio,json,wav}`（474 MB；`U/evaluation/si_infer.py` 第 45 行） | 测试集 |
| ACL 60/60 dev | `https://aclanthology.org/attachments/2023.iwslt-1.2.dataset.zip` | `data/raw/acl6060/extracted/2/acl_6060/dev` → 处理后 `data/acl6060_dev_v1`（107 MB） | 测试集 |
| CVSS-T（zh↔en 测试） | `https://github.com/google-research-datasets/cvss`；源语音来自 Common Voice v4 zh-CN / CoVoST 2 | `$J/CVSS/canonical_16k/cvss_t_zh_en_test`（4,897 对）→ `data/cvss_t/si_items_v1/items_{d}.jsonl` | 离线评测 |
| GigaSpeech 测试集、WenetSpeech DEV | 各自的公开发布（需申请） | 源路径写死为作者单位内部的共享盘（`U/data_clean/build_spont_items.py`）→ `data/si_spont_v1` | spontaneous dev |

### 2.4 一句话结论

克隆得到的是：全部模型与解码代码、作业生成器、基线脚本、论文源文件和少量结果 JSON；补充文件（2.5 节）补上了分析脚本和小数据。Talker、适配器 LoRA 和先验头在作者的 HF 模型仓库里，Talker 和适配器的训练数据、论文全部解码输出的文本部分在作者的 HF 数据集里（2.6 节）。公开模型、UniST 的 codec parquet、测试集和第三方代码要另外准备。

### 2.5 随仓库补充的文件（写完本文后加入）

12.1 节列出的“需要但没有入库”的文件中，小于约 20 MB 的文本文件和先验头已经补进仓库：

- `experiments/uniss_omni_s2st_v1/data/{__init__.py,wds_resolver.py,dual_source.py}` 已放回原路径，clone 后直接可用。
- `paper/bayes_simul_s2st_v12_baselines` … `paper/bayes_simul_s2st_v18`、`paper/baselines_results/*` 已按原路径加入。
- 其余文件按仓库根目录的相对路径复制进 `docs/reproduce/artifacts/qabc/`（约 270 个文件、37 MB），包括：
  - 分析与制表脚本 `paper/bayes_simul_s2st_v11/{scripts,generated}`、`paper/bayes_simul_s2st_v4/scripts`；它们原来在嵌套 git 仓库里，主仓库无法直接跟踪；
  - `eval_outputs/s2st_baselines_v1/{paper_base_v12,paper_base_v13,qwen3omni_native_cvss}`；
  - X-Translator 与 Hy-SimulMT 的安装脚本；
  - 先验头 `data/unist_simul_thinker_v1/p1/heads/head_cons_all.pt`（含训练日志）；
  - `data/si_thinker_oracle_prefix_v1` 的验证集与 dev 条目、`data/unist_simul_thinker_v1/items_*.jsonl`、`data/acl6060_dev_v1/*.jsonl`（不含音频）、`data/cvss_t/si_items_v1`、各数据目录的 README/meta；
  - `bayesrisk_v1/dev_collect2/dump` 与 `qabc_v10/dev_rules/frozen_labels`。

clone 之后在仓库根目录执行一次，把它们放回原位（`-n` 不覆盖已有文件）：

```bash
cp -rn docs/reproduce/artifacts/qabc/eval_outputs docs/reproduce/artifacts/qabc/data docs/reproduce/artifacts/qabc/paper docs/reproduce/artifacts/qabc/logs .
```

没有进 git 的：`data/si_thinker_oracle_prefix_v1/rows_train.jsonl`（约 92 MB）和 `data/si_thinker_selfdistill_v2/rows_train.jsonl`（约 70 MB），两者都接近 GitHub 单文件 100 MB 上限——它们现在在 HF 数据集的 bundle `qabc/adapter_rows` 里（2.6 节），不必按第 5 节重建；12.1 节 C 部分的模型和大数据（多数现在在 HF 上，见 12.0）；`.tmp/pylib_jieba`（按 R.1 第 3 步自建）。下文 12.1 节保留写作时的状态，供核对。

### 2.6 权重与训练数据的下载（Hugging Face）

作者自训的模型在 Hugging Face 模型仓库 `happyjason/simul-s2st-checkpoints`；三篇论文的训练数据（以及不能从公开来源重建的测试集）在数据集仓库 `happyjason/simul-s2st-train-data`；MIST 用到的 AMI 中文数据在数据集仓库 `happyjason/simul-s2st-ami-zh`（本论文用不到）。三个仓库目前是 private，公开前下载需要作者授权的账号。仓库首页的 README（源文件 `scripts/hf/README_checkpoints.md`、`scripts/hf/README_train_data.md`）列出每个目录对应的内容和它在本仓库里应放的路径。

```bash
pip install -U "huggingface_hub>=0.36"
hf download happyjason/simul-s2st-checkpoints --local-dir hf_ckpt --include "shared/*" "qabc/*"
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data \
  --include "shared/stage_a_source_subset*" "qabc/unist_talker_index*" "qabc/adapter_rows*"     # 只有路线 B 需要
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data \
  --include "qabc/decode_outputs*"                                                              # 路线 C；0.24 GB，解开 6.92 GB
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data \
  --include "qabc/recovered_s3_text*" "qabc/calib_inputs*" "qabc/vote_rollouts*"                 # 2026-12-21 找回的原件（tab:calib、早期文本目录、滚动采样转储）
#  spontaneous dev（只用于挑延迟档表的适配器种子）：--include "qabc/spont_dev*"
#  读写时机的中间产物（时间表、对齐、ASR，5.1 第 5–6 步）：--include "qabc/unist_timing_intermediates*"
for t in hf_data/shared/*.tar hf_data/qabc/*.tar; do [ -e "$t" ] && tar -xf "$t"; done        # 在 $R 里执行
for t in hf_data/shared/*.tar.zst hf_data/qabc/*.tar.zst; do [ -e "$t" ] && zstd -dc "$t" | tar -xf -; done
```

（`--include` 和两个解包循环是本指南按 `scripts/hf/README_train_data.md` 写的，重构。）

本论文用到的内容：

| HF 路径 | 内容 | 在本仓库里的位置 | 本指南的小节 |
|---|---|---|---|
| 模型 `shared/talker_t1c/`（3.5 GB） | Talker T1c 的导出（`uniss/`、`added.pt`） | `eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/` | 6.3 |
| 模型 `qabc/thinker_lora/op_v3_s{0..4}/iter_0000200/`（各 18 MB，Megatron 分布式存档） | 五个适配器的第 200 步 LoRA | `checkpoints/uniss_qwen3_omni_v1/<RUN_ID>/iter_0000200/`（RUN_ID 见 6.5 节的表） | 6.5 |
| 模型 `qabc/thinker_lora/op_v3_s0/iter_0000{400,600,800}/`（各 18 MB） | s0 后面三个存档 | `checkpoints/uniss_qwen3_omni_v1/thinker_op_v3_20261023T213631Z/iter_0000{400,600,800}/` | 6.6、`tab:ablation` 的“4 ckpts”行 |
| 模型 `qabc/prior_head/head_cons_all.pt` | TTB 的先验头（和补充文件里的是同一个文件） | `data/unist_simul_thinker_v1/p1/heads/` | 6.4 |
| 模型 `shared/talker_r2/uniss/`、`shared/talker_t1b/uniss/`（各 3.75 GB） | Talker 链前两步的原始导出：R2（T1b、T1c 的冻结教师，也是 T1b 的初始化）和 T1b 第 1000 步（T1c 的初始化）（2026-12-21 从 S3 上的项目副本 `projects/UniSS` 找回原件并上传） | `eval_outputs/uniss_qwen3_omni_v1/e2_clean1_kl05_teacher_20261021T095400Z/full_iter2000_natclip_loop8_min30/export/uniss`、`eval_outputs/uniss_qwen3_omni_v1/si_t1b_20261021T164343Z/probe_iter0001000/export/uniss` | 6.1–6.3 |
| 模型 `qabc/consensus_lora/thinker_sd_v1_20261022T101727Z/iter_0000{200,400,600}/`、`qabc/consensus_lora/thinker_sd_v2_20261022T113337Z/iter_0000240/`（各 18 MB） | 两个共识标签适配器的原始 LoRA 存档（2026-12-21 从 S3 上的项目副本 `projects/UniSS` 找回原件并上传） | `checkpoints/uniss_qwen3_omni_v1/<RUN_ID>/iter_*/` | 6.5 节共识标签表、`tab:ablation` |
| 模型 `qabc/calib_prior_head/prior_oracle_noagree_v1_20261023T131754Z/`（71 KB） | `tab:calib` 用的先验网络的原始 Megatron 存档（2026-12-21 从 S3 上的项目副本 `projects/UniSS` 找回原件并上传）；用 `export_commit_head.py` 导出成 `.pt` | `checkpoints/uniss_qwen3_omni_v1/prior_oracle_noagree_v1_20261023T131754Z/` | 8.5 `tab:calib` |
| 数据集 `qabc/vote_rollouts-00000.tar`（3.94 GB，82 个文件） | 5.2 第 2 步的投票滚动采样转储 `data/unist_simul_thinker_v1/p1/shard{0..3}/`、DAgger 转储 `p1/dagger1/`、`p1/rows_v1.npz`、`p1/rows_v2_dagger1.npz`（2026-12-21 从 S3 上的项目副本 `projects/UniSS` 找回原件并上传） | 原位 | 5.2、6.4、6.5 |
| 数据集 `qabc/calib_inputs-00000.tar`（3.89 GB，70 个文件） | `tab:calib` 的输入和原始输出：`data/si_bayes_lr_v1/`（5.2 第 4 步的滚动采样转储 `dump_*`、`rows_v1.npz`、`table_v1.json`、句子表）和 `data/si_belief_v1/`（2026-12-21 从 S3 上的项目副本 `projects/UniSS` 找回原件并上传） | 原位 | 8.5 `tab:calib` |
| 数据集 `qabc/spont_dev-00000.tar`（4.12 GB，20,687 个文件） | spontaneous dev `data/si_spont_v1/`：句子表、机器参考译文、662 个 dev wav 和 20,000 个 train wav、`dump_*` 转储（5.6 节；2026-12-21 上传。音频来自需申请的 GigaSpeech、WenetSpeech，公开前要确认许可） | 仓库根目录 `tar -xf` |
| 数据集 `qabc/recovered_s3_text-00000.tar.zst`（zstd，18 MB，499 个文件） | 第一个共识标签适配器的训练行 `data/si_thinker_selfdistill_v1/`；早期 RealSI 文本目录 `O/realsi_thinker_stream_{virtual_v1,v2base,v2abl,bayeslr_v1,sd1,sd1_i200,sd2}` 和“4 ckpts”的 `O/realsi_thinker_stream_thinker_op_v3_20261023T213631Z_i{200,400,600,800}`（不含音频）（2026-12-21 从 S3 上的项目副本 `projects/UniSS` 找回原件并上传） | 原位 | 6.5、8.x 的 `tab:oracle`、`tab:ablation` |
| 数据集 `shared/stage_a_source_subset-*.tar` | 三篇论文训练行引用的 79,704 条 UniST 源语音（16 kHz FLAC，150 万条中的子集；清单 `scripts/hf/lists/stage_a_source_subset.txt`）。本论文的 `items_*.jsonl`（40,000 句）、`rows_train.jsonl`、`rows_val.jsonl`、dev 句子表和 `si_thinker_selfdistill_v2/rows_train.jsonl` 引用的音频全部在内（已逐行核对） | `data/processed/simul_uniss_subsecond_v1/pilot_15shard/stage_a_source/parts/train-NNNNN/source_audio/` | 5.1 第 3 步、5.2 |
| 数据集 `qabc/unist_talker_index-*.tar`（约 3.0 GB） | `data/unist_clean_v1/audio_index_clean_v1`、`data/unist_simul_v1`、`data/unist_simul_train_v1`、`data/unist_simul_train_v2` | 原位 | 5.1 第 5–7 步、6.1–6.3 |
| 数据集 `qabc/unist_timing_intermediates-00000.tar`（9.11 GB，823 个文件） | 读写时机的中间产物：`data/unist_clean_v1/{meta,asr,context_align_v3,omni_links_v1,simul_staging}`、`si_keys_v1.parquet`、`prefix_bounds_v1.parquet`、`scores.parquet`、`asr_items.parquet`（2026-12-21 上传） | 原位 | 5.1 第 5–6 步 |
| 数据集 `qabc/adapter_rows-*.tar`（约 0.24 GB） | `data/si_thinker_oracle_prefix_v1`（训练行、验证行、dev 句子表、README、`dev_eval_*/choice.json` 以及 6.6 节的 dev 解码输出 `dev_eval_*/{iter*,off_*}`）、`data/si_thinker_selfdistill_v2`（训练行、验证行）、`data/unist_simul_thinker_v1`（2×20,000 句） | 原位 | 5.2、6.5–6.7 |
| 数据集 `qabc/decode_outputs-00000.tar.zst`（zstd，0.24 GB，解开 6.92 GB，16,343 个文件） | 论文表图用到的全部解码输出的文本部分（文本块、`results.jsonl`、`asr_speech.jsonl`、`metrics.json`、`seg/*.seg.json`、转储、`*.score.json`、日志；不含 wav/flac/mp3/npy/pt），来自 `O/` 下的 `si_t1c_20261021T181440Z/full_iter0001500`、`qabc_v10`、`si_v4`、`realsi_thinker_stream_{v1,swbayes_v1,la2dense_v1,full_thinker_op_v3_20261023T213631Z_iter200}`、`acl6060_dev_v1{,_w15,_newserver15,_la2low}`、`acl6060_dev_v2_thinker_op_v3s{1,2}_20261025T143042Z`、`qabc_v19_results`、`bayesrisk_v1`、`v2_ca_latency`、`realsi_thinker_offline_check` | 原位（`eval_outputs/uniss_qwen3_omni_v1/`） | R.4、7–9 |

使用方法见 R.2 第 1 步（权重）、R.3 第 1 步（训练数据）和 R.4 第 2 步（解码输出）。合并后的 66 GB Thinker 没有上传，按 R.2 第 2 步用 LoRA 和公开的 Qwen3-Omni 重建。

---

## 3. 环境与硬件

### 3.1 硬件

作者的机器：8 张 NVIDIA H200（每张 143,771 MiB 显存），192 个 CPU 核，约 2 TB 内存。Thinker 用两张卡做张量并行（`--tp 2 --gpu-mem 0.3`，每张卡约占 43–55 GB），所以同一对卡上可以叠放几个作业。显存更小的卡需要改 `--gpu-mem`（它是 vLLM 的 `gpu_memory_utilization`，按整卡比例计）。

### 3.2 Python 环境

**完整的环境锁定清单（2026-12-21 补）**：13 个环境的完整 `pip freeze`、conda 显式清单（地址和 md5 已验证可下载）、venv 的叠加关系，以及作者机器的驱动和 CUDA 版本，都在 `docs/reproduce/envs/`，重建命令见那里的 README。所有公开模型的确切 revision 在 `docs/reproduce/envs/public_models.tsv`（已逐个向 HF 确认仍可下载）；不在 HF 上的 Paraformer、CAM++、AutoPCP 已镜像到 checkpoints 仓库的 `public_mirror/`。下表只列核心包。

仓库里没有这三个主环境的安装脚本或锁定文件。下表是在作者机器上用各环境自己的 Python 读出来的版本。

| 环境 | 位置 | Python | 关键包 | 用来做什么 |
|---|---|---|---|---|
| `uniss-eval` | `$J/conda_envs/uniss-eval`（conda） | 3.12.13 | torch 2.6.0、torchaudio 2.6.0、transformers 4.53.1、tokenizers 0.21.4、vllm 0.8.5.post1、funasr 1.3.29、modelscope 1.38.1、sacrebleu 2.5.1、jieba 0.42.1、opencc-python-reimplemented 0.1.7、numpy 2.2.6、soundfile 0.12.1、librosa 0.11.0、flash-attn 2.8.3.post1、transformer-engine 2.6.0.post1、accelerate 1.14.0、stopes 2.2.1、rapidfuzz 3.14.5、scipy 1.18.0、pyarrow 25.0.0、tensorboard 2.21.0 | ASR、BLEU、延迟指标（`si_metrics`）、AutoPCP、数据构建 |
| `qwen3omni` | `$J/conda_envs/qwen3omni`（在 `uniss-eval` 上用 `python -m venv --system-site-packages` 建的 venv） | 3.12.13 | 继承 `uniss-eval`，覆盖：transformers 5.19.0、tokenizers 0.23.3 | Megatron 训练（适配器、Talker）、合并 LoRA、导出、部分打分 |
| `vllm_omni_030` | `$J/venvs/vllm_omni_030`（用 `uniss-eval` 的 python3.12 建的独立 venv，不继承系统包） | 3.12 | torch 2.13.0+cu132、torchaudio 2.11.0+cpu、transformers 5.14.1、tokenizers 0.22.2、vllm 0.30.0、vllm-omni 0.30.0、openai-whisper 20250625、numpy 2.3.5、soundfile 0.14.0、librosa 1.0.0、peft 0.21.2、accelerate 1.12.0、pyarrow 26.0.0 | Thinker 解码（`si_thinker_stream`、`si_qabc_rules`）、Talker 合成（`si_infer`）、Qwen3-Omni 自带 Talker |
| `align_omni_v1`、`uniss-formal-align-v1` | `$J/venvs/` 下；后者由 `scripts/simul_uniss_subsecond_v2/setup_formal_alignment_env.sh` 建（qwen-asr==0.0.6、simalign==0.4、jieba==0.42.1） | — | — | 流式训练数据的对齐（5.1 节） |
| `s2st_baselines` | 由 `SB/seamless/install_env.sh` 建；冻结清单 `SB/seamless/pip_freeze.txt` | 3.11 | fairseq2==0.2.1、simuleval==1.1.4、torch==2.2.2 | SeamlessStreaming |
| `xtranslator` | 安装脚本未入库（12.1） | — | — | X-Translator |
| `hysimulmt` | 安装脚本未入库（12.1） | — | vllm[audio]==0.31.0、simulst==0.1.0 | Hy-SimulMT |
| `tts_schemes` | 安装命令没有查到 | — | qwen_tts 0.1.1、torch 2.6.0+cu124、transformers 4.57.3 | Qwen3-TTS |

`vllm_omni_030` 和 `tts_schemes` 的安装命令没有保存下来（12.5）。

### 3.3 所有作业共用的环境变量

Thinker 作业（出处：`reports/uniss_si_v4/make_p0_jobs.py` 的 `PY`）：

```bash
PATH=$J/venvs/vllm_omni_030/bin:$PATH \
CUDA_VISIBLE_DEVICES=<两张卡，逗号分隔> OMP_NUM_THREADS=16 \
VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 \
PYTHONPATH=.:.tmp/pylib_jieba \
$PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream --tp 2 --gpu-mem 0.3 ...
```

- `PATH` 里必须有 venv 的 `bin`，否则 vLLM 引擎启动时找不到 `ninja` 而退出。
- `.tmp/pylib_jieba` 要自己建：一个目录，里面放指向 `uniss-eval` 环境 `site-packages/jieba` 的符号链接（做法记在 `docs/migration/new_server_run_guide.zh-CN.md`；这个目录不在仓库里）。
- 同一对卡上连续启动多个 vLLM 引擎时要错开（作者的经验是至少隔 60 s），同时启动会在显存探测阶段失败。

训练作业（出处：`U/scripts/run_thinker_sd.sh`、`U/scripts/run_si.sh`）：

```bash
PYTHONPATH=$R:$R/third_party/Megatron-LM CUDA_DEVICE_MAX_CONNECTIONS=1 \
TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

这些由启动脚本自己设置；另外需要 `HF_HOME`、`MODELSCOPE_CACHE`、`TORCH_HOME` 指向可写的缓存目录。

### 3.4 大致的墙钟时间（作者的机器）

| 步骤 | 时间 |
|---|---|
| R2（Talker 第一步，4 卡，2000 步） | 2.36 小时 |
| T1c（Talker 第三步，4 卡，到第 1500 步） | 1.71 小时（6.8 GPU·小时） |
| 适配器的投票滚动采样（4 个分片，2 张卡） | 约 3 小时 |
| TTB 滚动采样（8 卡） | 约 23 分钟 |
| 适配器训练到第 200 步（8 卡） | 10.6–18.6 分钟（五个种子）；s0 跑满 800 步用了 42.2 分钟 |
| 一个方向、15 个窗口的 RealSI 文本解码 | 作业日志没有汇总，没有查证 |
| SeamlessStreaming 的 RealSI 网格 | 约 1 小时 |

---

## 4. 写死的绝对路径

很多脚本把 `$J` 的字面值写死了。按目录统计（`git grep -l` 的结果）：`U` 49 个文件，`reports/uniss_si_v4` 52 个，`reports/qabc_v10` 42 个，`SB` 32 个，`experiments/baselines_xtranslator_v1` 15 个，`scripts/gpu_queue` 5 个，`experiments/baselines_hysimulmt_v1` 4 个，`experiments/baselines_hysimulmt_qwen3tts_v1` 3 个，`reports/qabc_v19` 1 个。其中很多是 `jobs/*.json` 里已经展开的命令。

最省事的办法是让你的目录布局和作者一致：把仓库放在 `$J/projects/UniSS`，环境放在 `$J/conda_envs/` 和 `$J/venvs/`。否则先找出字面值，再整体替换：

```bash
# 在 $R 下执行；<LIT> 是 0.1 节说的那个字面值
git grep -l '<LIT>' -- experiments reports scripts evaluation | xargs sed -i 's#<LIT>#/你的/根目录#g'
```

（这条替换命令是本指南给的建议，不是作者跑过的命令。）

必须知道的几处：

| 位置 | 写死了什么 | 怎么改 |
|---|---|---|
| `reports/uniss_si_v4/make_*_jobs.py`、`reports/qabc_v10/make_v10_jobs.py` 的 `PY`/`PYE` 常量 | venv 的 Python 路径、`VLLM_CACHE_ROOT` | 改常量后重新生成作业表；不要直接用 `jobs/*.json` 里的旧命令 |
| `scripts/gpu_queue/gpuq7.py` 第 31、95 行 | 账本默认路径（可用环境变量 `GPUQ7_LEDGER` 覆盖）；子进程的 `cwd` | 改第 95 行的 `cwd` |
| `reports/qabc_v10/start_workers.sh`、`reports/qabc_v19/start_la2bw.sh` | `cd` 到仓库的绝对路径；`logs/gpu_coord/events.log` | 改 `cd` |
| `reports/uniss_si_v4/cvss_table1_metrics.py` 第 18–19 行 | `MODELS`（评测模型目录）、`CVSS`（规范化后的 CVSS 音频目录） | 改两个常量 |
| `reports/uniss_si_v4/run_cvss_table1.sh` | 卡号 0–3；调用作者机器上的占卡脚本 | 删掉占卡脚本的调用，改卡号 |
| `U/scripts/run_thinker_sd.sh`、`run_si.sh`、`run_e2.sh` | `ENV_ROOT` 默认值（`qwen3omni` 环境）、`HF_HOME` | 用同名环境变量覆盖 |
| `U/data_clean/qwen3_asr_score.py` 第 29 行、`omni_align.py` 第 31 行 | Qwen3-ASR、OmniAlign 的模型路径 | 改常量 |
| `U/data_clean/build_spont_items.py`、`translate_dev_refs.py` | 作者单位内部共享盘上的 GigaSpeech/WenetSpeech/Hy-MT2 路径 | 改成你自己的下载位置 |
| `data/unist_simul_thinker_v1/items_*.jsonl`、`data/acl6060_dev_v1/items.jsonl`、`data/si_thinker_oracle_prefix_v1/dev_items_*.jsonl`、`rows_*.jsonl` | 每行的 `audio` 字段是绝对路径 | 重新生成，或用 `sed` 换前缀 |
| `scripts/download_hf_assets.sh` | `USER_ROOT` 默认值 | 用环境变量 `USER_ROOT` 覆盖 |
| `paper/bayes_simul_s2st_v11/scripts/v11_offline.py` 第 45 行 | `MBERT`：`bert-base-multilingual-cased` 在作者 HF 缓存里的快照路径（算目标偏移的 1.49/0.73 个单位用） | 改成你下载的 `bert-base-multilingual-cased` 目录 |
| `reports/uniss_si_v4/make_speech_jobs.py`、`make_*_jobs.py`、`reports/qabc_v10/make_v10_jobs.py` 的 `PYE`/`PYV`/`VENV`/`PY` | 环境路径和 `VLLM_CACHE_ROOT` | 改常量后再生成作业表（R.2 第 4、5 步） |
| 补充文件和 HF bundle 里的 `items_*.jsonl`、`rows_*.jsonl`、`talks.jsonl` | 音频的绝对路径（两种前缀：仓库根目录、CVSS 根目录） | R.1 第 6 步的 sed |
| `SB/seamless/realsi_queue.py`、`experiments/baselines_hysimulmt_qwen3tts_v1/start_workers.sh` | 针对作者机器的占卡/让卡逻辑（会杀掉特定的占卡进程） | 删掉这部分逻辑后再用 |

---

## 5. 数据

本节按真实的先后顺序列出每个数据产物：5.1 是 Talker 的训练数据（来自 UniST）；5.2 是适配器的训练数据和 dev；5.3–5.6 是测试集和 spontaneous dev。

### 5.1 UniST → Talker 的训练数据

UniST 公开发布的只有 codec token，没有波形。Talker 训练本身不读音频，但数据清洗和“什么时候可以说哪个词”的对齐需要波形，所以要先把源语音和目标语音从 BiCodec token 解码回来。整个链条是 2026-07-30 到 2026-10-21 之间跑的。

**第 1 步：下载。**

```bash
bash scripts/download_hf_assets.sh unist      # → data/raw/UniST/train-NNNNN.parquet
bash scripts/download_hf_assets.sh uniss      # → pretrained_models/UniSS（含 bicodec/ 和 glm4_tokenizer/）
```

出处：`scripts/download_hf_assets.sh`。作者当时实际敲的下载命令没有日志可查。只用到 `train-00000` 到 `train-00014` 这 15 个 parquet。

**第 2 步：全量索引 `data/unist_omni_v1/audio_index_full`。** 后面的清洗索引从它拷贝文本、语言和 parquet 行号。作者的做法是从内部存储同步一份别人转换好的 UniST（`U/scripts/fetch_unist_full.sh`，源地址是内部存储，外部用不了），再建索引：

```bash
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.training.build_audio_index \
  --manifests "data/unist_omni_v1/manifests/manifest-train-*.jsonl" \
  --audio-root data/unist_omni_v1/speech --output data/unist_omni_v1/audio_index_full
```

出处：作者会话命令历史（未入库），2026-10-13。公开的重建途径是仓库里的 `third_party/liveinterpret_training_pipelines/dataset_maker/unist/run_unist_qwen3_conversion_8gpu.sh`（用 Spark-TTS 的 BiCodec 把 token 解码成 FLAC 并写 manifest），但作者自己没有跑过这条途径，它能否逐行重现 `audio_index_full` 没有验证（12.5）。

**第 3 步：源语音重建 `stage_a_source`（183 GB）。** 15 个分片、每个分片前 100,000 行，共 1,500,000 条 16 kHz FLAC。

```bash
bash scripts/simul_uniss_subsecond_v1/run_stage_ab_pipeline.sh
```

它依次调用 `python -m training.simul_uniss.subsecond_v1.stage_a prepare-part --input ${UNIST_ROOT}/train-NNNNN.parquet --output-dir ${STAGE_A_ROOT}/parts/train-NNNNN --bicodec-checkpoint ${BICODEC_CHECKPOINT} --device cuda:0 --side source --io-workers 4 --limit-records 100000`，然后 `stage_a assemble --parts-root ... --shard-start 0 --shard-count 15` 和 `stage_a validate --samples 32`。配置在 `configs/experiments/simul_uniss_subsecond_v1/stage_ab.env`（`SHARD_COUNT=15`、`STAGE_A_RECORDS_PER_SHARD=100000`）。出处：上述脚本和当时的启动日志（8 卡，1 小时）；顶层命令是谁敲的没有查到。输出：`data/processed/simul_uniss_subsecond_v1/pilot_15shard/stage_a_source/`。

**第 4 步：目标语音、词级时间和词对齐（内部名 a45、a68）。**

```bash
bash scripts/simul_uniss_subsecond_v2/setup_formal_alignment_env.sh   # 建对齐环境
bash scripts/simul_uniss_subsecond_v2/run_formal_stage_a_15shard.sh
```

配置 `configs/experiments/simul_uniss_subsecond_v2/formal_15shard.env`；15 个分片 × 2 块 × 50,000 条。`prepare_a45` 把目标 token 解码成 FLAC，用 Qwen3-ForcedAligner 给两侧打词级时间，并用 GLM-4 语音分词器重新给重建的源语音编码；`prepare_a68` 用 `bert-base-multilingual-cased` 做目标词分组和词对齐。输出：`data/processed/simul_uniss_subsecond_v2/formal_15shard_v1/{a45_parts,a68_parts}`。出处：上述脚本和启动日志（2026-07-31）。

**第 5 步：清洗索引 `data/unist_clean_v1/audio_index_clean_v1`。** 五条命令，出处都是作者会话命令历史（未入库，2026-10-21）；脚本都在 `U/data_clean/` 下：

```bash
# (1) 汇总 a45/a68 的元数据
$J/venvs/uniss-formal-align-v1/bin/python experiments/uniss_qwen3_omni_v1/data_clean/extract_meta.py \
  --out data/unist_clean_v1/meta --jobs 30
# (2) 生成待识别的条目（150 万行的源、目标语音，共 300 万条）
$J/venvs/uniss-formal-align-v1/bin/python experiments/uniss_qwen3_omni_v1/data_clean/make_items.py \
  --meta data/unist_clean_v1/meta --out data/unist_clean_v1
# (3) 用 Qwen3-ASR-1.7B 识别，8 个分片，每张卡一个（k = 0..7）
CUDA_VISIBLE_DEVICES=$k PYTHONPATH=. VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 \
  $PYV -m experiments.uniss_qwen3_omni_v1.data_clean.qwen3_asr_score \
  --items data/unist_clean_v1/asr_items.parquet --output data/unist_clean_v1/asr --shard $k --num-shards 8
# (4) 逐行打分
$PYE experiments/uniss_qwen3_omni_v1/data_clean/score_rows.py --meta data/unist_clean_v1/meta \
  --asr data/unist_clean_v1/asr --out data/unist_clean_v1/scores.parquet --jobs 30
# (5) 建清洗索引（默认 --max-tgt-err 0.05 --max-src-err 0.30 --codeswitch-weight 4）
$PYE experiments/uniss_qwen3_omni_v1/data_clean/build_clean_index.py \
  --scores data/unist_clean_v1/scores.parquet --out data/unist_clean_v1/audio_index_clean_v1
```

当时打印的结果：1,500,000 行打分，保留 1,364,103 行（90.9%）；索引共 1,396,332 行（10,743 条语码转换的行重复 4 次）；En→Zh 772,728 行，Zh→En 623,604 行。

**第 6 步：流式读写数据 `data/unist_simul_v1`。** 出处：作者会话命令历史（未入库，2026-10-21）。

作者的读写时机数据都已上传（2026-12-21），可以跳过第 5、6 步的重算直接检查或复用：最终的 `data/unist_simul_v1` 在 bundle `qabc/unist_talker_index` 里；中间产物在 bundle `qabc/unist_timing_intermediates`（823 个文件，9.11 GB），包括 `data/unist_clean_v1/` 下的 `meta`、`si_keys_v1.parquet`、`prefix_bounds_v1.parquet`、`scores.parquet`、`asr/`、`asr_items.parquet`，对齐结果 `context_align_v3`、`omni_links_v1`，以及读写时间表 `simul_staging/`（`supports_final_v1.parquet`、`segments_hybrid_v1.parquet`，另有 omni 规则的 `supports_omni_v1`、`segments_omni_v1` 和日志）。下载：`hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data --include "qabc/unist_timing_intermediates*"`，在仓库根目录 `tar -xf hf_data/qabc/unist_timing_intermediates-00000.tar`。

(1) 选出质量够高的行（一段内联 Python，不是入库脚本）：从 `scores.parquet` 里取满足 `(tgt_err <= .05) & tgt_script_ok & ~loop8 & (src_err <= .05) & a68_present & ((latin_words == 0) | (latin_missed == 0))` 的行，写成 `data/unist_clean_v1/si_keys_v1.parquet`。结果 1,074,450 行。

(2) OmniAlign 词对齐，8 个分片（环境 `align_omni_v1`：在 `qwen3omni` 上建 venv，再 `pip install --no-deps sentence-transformers nltk sentence-splitter faiss-cpu defusedxml`，并克隆 OmniAlign 模型卡链接的代码仓库）：

```bash
CUDA_VISIBLE_DEVICES=$k $J/venvs/align_omni_v1/bin/python experiments/uniss_qwen3_omni_v1/data_clean/omni_align.py \
  --meta data/unist_clean_v1/meta --keys data/unist_clean_v1/si_keys_v1.parquet \
  --out data/unist_clean_v1/omni_links_v1/shard$k.parquet --shard $k --num-shards 8 --memory-fraction 0.05
```

(3) 前缀边界：

```bash
$PYE experiments/uniss_qwen3_omni_v1/data_clean/prefix_bounds.py --meta data/unist_clean_v1/meta \
  --keys data/unist_clean_v1/si_keys_v1.parquet --out data/unist_clean_v1/prefix_bounds_v1.parquet --jobs 30
```

(4) 用 Thinker 做上下文对齐（只用文本，取 prompt 的对数概率），8 个分片，每张卡一个引擎：

```bash
CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=. VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 \
  $PYV -m experiments.uniss_qwen3_omni_v1.data_clean.context_align --meta data/unist_clean_v1/meta \
  --keys data/unist_clean_v1/si_keys_v1.parquet --bounds data/unist_clean_v1/prefix_bounds_v1.parquet \
  --out data/unist_clean_v1/context_align_v3/shard$k.parquet --shard $k --num-shards 8 --rows-per-call 512
```

(5) 生成读写时间表并写数据集（`D=experiments/uniss_qwen3_omni_v1/data_clean`，`ST=data/unist_clean_v1/simul_staging`）：

```bash
$PYE $D/timing_rules.py supports --meta data/unist_clean_v1/meta --keys data/unist_clean_v1/si_keys_v1.parquet \
  --ctx data/unist_clean_v1/context_align_v3 --omni data/unist_clean_v1/omni_links_v1 \
  --tol-cmn 1.386 --tol-eng 2.079 --out $ST/supports_final_v1.parquet
$PYE $D/simul_segments.py --meta data/unist_clean_v1/meta --keys data/unist_clean_v1/si_keys_v1.parquet \
  --support $ST/supports_final_v1.parquet --rule hybrid --out $ST/segments_hybrid_v1.parquet \
  --delta-ms 200 --chunk-ms 500 --min-seg-ms 800 --min-pause-ms 80 --jobs 90
$PYE $D/timing_rules.py score --segments $ST/segments_hybrid_v1.parquet --supports $ST/supports_final_v1.parquet --rule hybrid
$PYE $D/write_simul_dataset.py --rule hybrid --segments $ST/segments_hybrid_v1.parquet \
  --supports $ST/supports_final_v1.parquet --omni data/unist_clean_v1/omni_links_v1 \
  --ctx data/unist_clean_v1/context_align_v3 --out data/unist_simul_v1
```

结果：1,074,450 行，22 个 parquet 分片。每行的 `source_audio`、`target_audio` 是指向第 3、4 步输出的绝对路径。

**第 7 步：Talker 的流式训练索引。**

```bash
PYTHONPATH=. $PYE experiments/uniss_qwen3_omni_v1/data_clean/build_si_train_index.py --out data/unist_simul_train_v1   # T1b 用
PYTHONPATH=. $PYE experiments/uniss_qwen3_omni_v1/data_clean/build_si_train_index.py --out data/unist_simul_train_v2   # T1c 用
```

出处：作者会话命令历史（未入库）。默认参数 `--simul data/unist_simul_v1 --clean-index data/unist_clean_v1/audio_index_clean_v1 --max-nir 0.3 --lag-pct 90 --jobs 22`。两次之间脚本被改过：v2 多写了目标语音的词级起止时间（`word_start_ms`、`word_end_ms`）；入库的是 v2 版的脚本，所以现在跑出来的两个目录内容相同，v2 可以代替 v1。两个索引都是 780,997 行（从 1,074,450 行里去掉不在清洗索引里的 39,395 行和质量不够的 254,058 行）。

**这一小节各产物的现状**（作者磁盘上）：第 2–6 步的中间产物（`audio_index_full`、a45/a68、`meta`、`asr`、`scores.parquet`、`si_keys_v1.parquet`、`omni_links_v1`、`context_align_v3`、`simul_staging`）已经不存在；`stage_a_source` 只在作者的备份存储里（按分片打成 tar）。还在的有：15 个原始 parquet（2.3 GB）、`audio_index_clean_v1`（1.1 GB）、`unist_simul_v1`（1.1 GB）、`unist_simul_train_v1`（345 MB）、`unist_simul_train_v2`（458 MB）。重训 R2 → T1b → T1c 只需要这几样加模型目录，不需要音频（`pretrain_e2.py` 在 `GLM_SOURCE=teacher`、`NO_ADDED=1` 时从索引里取重新编码的 GLM token 和源时长，不解码音频）。后四样现在在 HF 数据集的 bundle `qabc/unist_talker_index` 里（2.6 节）；`stage_a_source` 里被适配器训练行和 dev 引用的 79,704 条在 bundle `shared/stage_a_source_subset` 里。

### 5.2 适配器的训练数据

适配器的训练行来自“让某个提交策略在训练句上真跑一遍，记下每次读入时的草稿，再用整句音频的译文给草稿标出稳定长度”。链条是：抽句 → 投票滚动采样 → 训练先验头（6.4 节）→ 两次带整句标签的滚动采样 → 组装训练行。

**第 1 步：抽句。** 每个方向从 `data/unist_simul_v1` 里抽 20,000 句（源语音 3–15 s，且在 `data/unist_simul_train_v2/keys.txt` 里）。这是一段内联 Python，不是入库脚本（出处：作者会话命令历史，2026-10-21）：

```python
# 在 $R 下，用 $PYE，PYTHONPATH=.
import glob, json, random, pyarrow.parquet as pq
from pathlib import Path
keys = set(Path("data/unist_simul_train_v2/keys.txt").read_text().split())
rows = {"zh2en": [], "en2zh": []}
for f in sorted(glob.glob("data/unist_simul_v1/rows/*.parquet")):
    for r in pq.read_table(f, columns=["key", "id", "src_lang", "tgt_lang", "source_audio", "source_duration_ms", "translation"]).to_pylist():
        if r["key"] in keys and 3000 <= r["source_duration_ms"] <= 15000:
            d = "zh2en" if r["tgt_lang"] == "eng" else "en2zh"
            rows[d].append(r)
out = Path("data/unist_simul_thinker_v1"); out.mkdir(parents=True)
rng = random.Random(20261021)
for d, rs in rows.items():           # 同一个 rng，先抽 zh2en，再抽 en2zh
    pick = rng.sample(rs, 20000)
    with open(out / f"items_{d}.jsonl", "w", encoding="utf-8") as fh:
        for r in pick:
            fh.write(json.dumps({"id": r["key"], "audio": r["source_audio"], "dur_ms": r["source_duration_ms"],
                                 "translation": r["translation"]}, ensure_ascii=False) + "\n")
```

输出 `data/unist_simul_thinker_v1/items_{en2zh,zh2en}.jsonl`（6.9 MB、7.3 MB）。`audio` 是指向 `stage_a_source` 的绝对路径，所以解码这些句子需要 5.1 第 3 步的音频。随后把每个方向按 `lines[k::4]` 切成 4 个分片：`data/unist_simul_thinker_v1/shards/items_{d}_{k}.jsonl`（k = 0..3，各 5,000 行；同样是内联代码）。

**第 2 步：投票滚动采样（内部名 p1）。** 用冻结的 Thinker、Vote 策略在全部 20,000 句上跑，转储每次读入的特征和“共识标签”。两张卡，每张卡串行跑 4 个分片（出处：作者会话命令历史，2026-10-21，临时脚本 `p1_dump.sh`）：

```bash
D=data/unist_simul_thinker_v1
# 对 d ∈ {zh2en, en2zh}、k ∈ {0,1,2,3}：
CUDA_VISIBLE_DEVICES=<一张卡> VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 PYTHONPATH=. \
  $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream \
  --direction $d --items-file $D/shards/items_${d}_$k.jsonl --windows 0.5,1 --policy vote --n 8 --gammas 0.6,0.8 \
  --out $D/p1/shard$k --dump $D/p1/shard$k/dumps
```

没有传 `--tp`、`--gpu-mem`、`--temperature`、`--seed`，即默认值：单卡、`--gpu-mem 0.85`、温度 0.7、种子 20261021（采样 n = 8，top_p 0.95）。

**第 3 步：训练 TTB 的先验头。** 见 6.4 节；输出 `data/unist_simul_thinker_v1/p1/heads/head_cons_all.pt`。

**第 4 步 (a)：TTB 滚动采样，带整句标签。** 每个方向取四分之一的句子（5,000 句），TTB 策略，窗口 0.5/1/2/4 s 各跑一遍；`--oracle` 让脚本另外用整句音频解码一次，得到每个草稿的稳定长度标签。8 张卡，每张卡一个（方向 × 窗口），相隔 60 s 启动（出处：作者会话命令历史，2026-10-23，临时脚本 `p37_dump.sh`）：

```bash
D=data/si_bayes_lr_v1; H=data/unist_simul_thinker_v1/p1/heads
for d in en2zh zh2en; do awk 'NR % 4 == 1' data/unist_simul_thinker_v1/items_$d.jsonl > $D/items_$d.jsonl; done
# 对 d ∈ {en2zh, zh2en}、w ∈ {0.5, 1, 2, 4}：
CUDA_VISIBLE_DEVICES=<一张卡> OMP_NUM_THREADS=16 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 PYTHONPATH=. \
  $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream --direction $d --windows $w \
  --policy head --head $H/head_cons_all.pt --taus 0.5 --agree-beta 4 --virtual-ms 500 --virtual-ms-list 250,500,1000 \
  --oracle --items-file $D/items_$d.jsonl --out $D/dump_${d}_w$w --dump $D/dump_${d}_w$w/dumps
```

**第 4 步 (b)：第二次滚动采样（内部名 belief）。** 全部 20,000 句，窗口 1 s，不用虚拟草稿（证据是上一次读入的草稿）。8 张卡，每张卡一个分片（出处：作者会话命令历史，2026-10-22，临时脚本 `p9_oracle_data.sh`）：

```bash
D=data/si_belief_v1; I=data/unist_simul_thinker_v1/shards; H=data/unist_simul_thinker_v1/p1/heads
# 对 d ∈ {zh2en, en2zh}、k ∈ {0,1,2,3}：
CUDA_VISIBLE_DEVICES=<一张卡> VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 PYTHONPATH=. \
  $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream --direction $d --windows 1 --policy head \
  --head $H/head_cons_all.pt --taus 0.5 --agree-beta 4 --items-file $I/items_${d}_$k.jsonl --oracle \
  --dump $D/shard_${d}_$k/dumps --out $D/shard_${d}_$k
```

**第 5 步：组装训练行。**

```bash
PYTHONPATH=. $PYQ -m experiments.uniss_qwen3_omni_v1.data_clean.build_thinker_oracle_prefix \
  --out data/si_thinker_oracle_prefix_v1
```

出处：作者会话命令历史（2026-10-23）；全部用默认参数：`--dumps "data/si_bayes_lr_v1/dump_*/dumps/*.jsonl,data/si_belief_v1/shard_*/dumps/*.jsonl"`、`--offline-share 0.2`、`--max-rows 240000`、`--val-every 50`、`--seed 20261023`。逻辑：40,000 个整句样本全取；其余 200,000 条从 528,998 条带标签的读入（448,998 条非句末 + 80,000 条句末）里洗牌后截取；句子 id 的 `crc32 % 50 == 0` 的句子进 `rows_val.jsonl`。

输出和核对数字（在作者磁盘上数过）：

| 文件 | 大小 | 内容 |
|---|---|---|
| `rows_train.jsonl` | 91.8 MB | 235,265 行：En→Zh 114,718，Zh→En 120,547；166,422 条以等待标记结尾、29,648 条句末、39,195 条整句 |
| `rows_val.jsonl` | 1.8 MB | 4,735 行 |
| `README.md` | 276 B | 构建时的统计（是去掉 dev 之前 240,000 行的统计） |

每行的格式：`{"id", "audio"（绝对路径）, "dir", "t_ms"（读到第几毫秒）, "dur_ms", "prefix"（已提交的译文）, "target"（这次应该输出的稳定部分）, "end": "wait"|..., "kind"}`。

**第 6 步：dev 句子。** 把 `rows_val.jsonl` 里出现的句子从 `items_{d}.jsonl` 里取出来（内联 Python；出处：作者会话命令历史，2026-10-23）：

```python
import json
D = "data/si_thinker_oracle_prefix_v1"
val = {json.loads(l)["id"] for l in open(f"{D}/rows_val.jsonl")}
train = {json.loads(l)["id"] for l in open(f"{D}/rows_train.jsonl")}
assert not (val & train)
for d in ("en2zh", "zh2en"):
    rows = [json.loads(l) for l in open(f"data/unist_simul_thinker_v1/items_{d}.jsonl")]
    keep = [r for r in rows if r["id"] in val]
    with open(f"{D}/dev_items_{d}.jsonl", "x") as fh:
        fh.writelines(json.dumps({k: r[k] for k in ("id", "audio", "dur_ms", "translation")}, ensure_ascii=False) + "\n" for r in keep)
```

得到 408 + 397 = 805 句。参考译文是 UniST 自带的译文。

**这一小节各产物的现状**：`items_*.jsonl`、`rows_*.jsonl`、`dev_items_*.jsonl` 在 HF 数据集的 bundle `qabc/adapter_rows` 里（`items_*`、`rows_val`、`dev_items_*` 也在补充文件里），它们引用的源语音在 bundle `shared/stage_a_source_subset` 里；第 2、4 步的转储（`p1/shard*`、`data/si_bayes_lr_v1`、`data/si_belief_v1`）和 `shards/` 已经丢失，只能重跑。重跑得到的训练行不保证和原来的逐行相同（12.4）。

### 5.3 RealSI

作者从内部存储拷来 `RealSI_data.zip`（354 MB）后解压（出处：作者会话命令历史，2026-09-03）：

```bash
cd data/raw/realsi && unzip -q -o RealSI_data.zip -d RealSI_data
```

目录布局：`data/raw/realsi/RealSI_data/data/{en2zh,zh2en}/{audio,json,wav}`，每个方向 10 个 mp3（`audio/`，48 kHz 双声道 192 kbps）、10 个 wav（`wav/`，16 kHz 双声道 16 位 PCM）和 10 个 json。脚本只读 `json/` 和 `wav/`。

**公开获取**：RealSI 公开在 GitHub `byteresearchcla/RealSI`（CC BY 4.0）。**现在那个仓库直接带音频**：最新提交（`65f3eff`，“add test wav files”）在 `data/<d>/wav/` 里放了 20 个 16 kHz wav，`data/<d>/json/` 里是标注；2026-12-20 逐个比较过，20 个 json 和 20 个 wav 都和作者用的 `RealSI_data` 逐字节相同（md5 见下表），所以不必再跑下面的视频下载和 mp3 转换，按 R.1 第 5 步的 `git clone` + `cp` 放好即可。脚本只读 `json/` 和 `wav/`，不需要 `audio/`（mp3）。以下是那个仓库较早的说明，只在它将来去掉 wav 时才需要：

```bash
pip3 install -r requirements.txt
mkdir data/en2zh/audio data/zh2en/audio
python3 toolkits/download_audio.py
```

然后把 `data/<d>/` 下的标注 json 和下好的音频放成上面的布局（`data/raw/realsi/RealSI_data/data/<d>/{json,audio}`），再把每个 mp3 转成同名的 16 kHz 双声道 wav 放进 `wav/`。作者的压缩包里 wav 已经转好，转换命令没有记录；下面这条是按文件头（16 kHz、双声道、16 位 PCM）写的（重构）：

```bash
for d in en2zh zh2en; do mkdir -p data/raw/realsi/RealSI_data/data/$d/wav
  for f in data/raw/realsi/RealSI_data/data/$d/audio/*.mp3; do
    ffmpeg -nostdin -i "$f" -ar 16000 -ac 2 -c:a pcm_s16le data/raw/realsi/RealSI_data/data/$d/wav/$(basename "$f" .mp3).wav
  done; done
```

从源视频重新下载的音频是否和作者的逐样本相同没有核对（仓库自带的 wav 是相同的，见上）；起止时间来自 json，只要时间轴一致，句子切分就一致。核对标注是否同一版本（作者文件的 md5）：

| 文件 | md5 | 文件 | md5 |
|---|---|---|---|
| `en2zh-01-tech.json` | `c075fc262e70d257497ce82dff8481c5` | `zh2en-01-tech.json` | `a3b10055a04e371923bedec4239a4efd` |
| `en2zh-02-health.json` | `6d942755eaa127ff3130590ba604a078` | `zh2en-02-health.json` | `45273ce2f78f6ada0f1b90ef0dc7b430` |
| `en2zh-03-edu.json` | `29cb6b374f7dff87354fd1a6a384ce7e` | `zh2en-03-edu.json` | `133518f40ee6b0913f196ddd6fad0496` |
| `en2zh-04-fin.json` | `4dbf40a5e06fff386b3e0e2f9d9f7df3` | `zh2en-04-fin.json` | `2803f21645c5251c8b3357d61eb12f59` |
| `en2zh-05-law.json` | `9d8ab9159aca4154d87f4401b068edfd` | `zh2en-05-law.json` | `f9677fe08b8ea11c9ee14c52698d91d8` |
| `en2zh-06-env.json` | `d519286cf102a321cd481e2654005563` | `zh2en-06-env.json` | `f54485d4ddf2fe94181eb5062972b4cc` |
| `en2zh-07-ent.json` | `1cce5b2deef74685c47dcb906bd83b04` | `zh2en-07-ent.json` | `a7f27ac99aed3548abaaef55ccdc809d` |
| `en2zh-08-sci.json` | `b1a94eb322e6331ed12ccf0c096ef90d` | `zh2en-08-sci.json` | `72068b631e829887a5f28a103d400bae` |
| `en2zh-09-sport.json` | `520a4a7babd544def9602d1709b576af` | `zh2en-09-sport.json` | `7015facfcd70d4cf301c6fe25e926502` |
| `en2zh-10-art.json` | `ded9a549141356a3f823a8e07c887ea4` | `zh2en-10-art.json` | `015683484b2600170b2b237e36539343` |

没有单独的准备脚本。句子表在读入时由 `U/evaluation/si_infer.py` 的 `realsi_items(direction)` 构造：按文件名排序读每个 json，保留 `trg_text` 非空且至少有一条 `sub_trg_text` 非空的片段，id 是 `<讲话>_<序号>`，起止时间取 `start_time`/`end_time`；音频两个声道取平均后按起止时间切出来。结果：En→Zh 346 句（42.6 分钟），Zh→En 431 句（48.3 分钟）。

### 5.4 ACL 60/60

出处：作者会话命令历史（未入库，2026-10-24）。

```bash
# (1) 下载、解压
mkdir -p data/raw/acl6060 && cd data/raw/acl6060 && \
  curl -sL -o acl6060_iwslt2023.zip https://aclanthology.org/attachments/2023.iwslt-1.2.dataset.zip && \
  unzip -q acl6060_iwslt2023.zip -d extracted
# (2) 参考句（→ refs.jsonl、talks.jsonl；468 条参考）
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.data_clean.build_acl6060_dev \
  --root data/raw/acl6060/extracted/2/acl_6060/dev --out data/acl6060_dev_v1
# (3) 每场报告按停顿切段（$t 是报告名；默认 --min-pause 300 --min-s 3.0 --max-s 15.0 --margin-db 6.0）
PYTHONPATH=. $PYE experiments/uniss_qwen3_omni_v1/evaluation/si_longform_demo.py segment \
  --audio data/raw/acl6060/extracted/2/acl_6060/dev/full_wavs/$t.wav --direction en2zh --out data/acl6060_dev_v1/seg/$t
```

(4) 合并是手工步骤：一段内联 Python 把 `seg/*/items.jsonl` 拼成 `data/acl6060_dev_v1/items.jsonl`，并给每行加 `talk` 字段。这段代码没有入库，原文也没有保存（12.2）。

结果：633 段，时长 0.6–14.84 s（其中 4 段短于 3 s）；`items.jsonl` 里的音频是绝对路径。

### 5.5 CVSS-T

1. 下载 CVSS-T 的 zh→en 包（`https://storage.googleapis.com/cvss/cvss_t_v1.0/cvss_t_zh_en_v1.0.tar.gz`）。作者的下载脚本在仓库之外。
2. 中文源语音是 Common Voice v4 zh-CN。按 `docs/uniss_training_reproduction/simuls2st_omni_cvss_t_data_preparation_and_evaluation_plan.md` 的记录，作者是从两个公开的 CoVoST 2 测试集 parquet 镜像里抽出 4,897 条并逐条比对校验和；抽取命令没有查到（12.5）。
3. 生成 manifest（出处：同一文档）：

   ```bash
   $PYE -m evaluation.cvss_manifest --cvss-root $J/CVSS/extracted/cvss_t_zh_en_v1.0 \
     --common-voice-root $J/CVSS/source/common_voice_v4_zh-CN --output-dir $J/CVSS/manifests/cvss_t_zh_en_v1
   ```

4. 规范化成 16 kHz 单声道（出处：脚本本身）：

   ```bash
   bash experiments/evaluation/cvss_t_zh_en_phase3_v1/prepare_canonical_audio.sh
   # → $J/CVSS/canonical_16k/cvss_t_zh_en_test：4,897 对，源 8.24 小时，目标 6.29 小时
   ```

5. 冻结 Thinker 的整句零样本翻译（`build_cvss_si_items` 要读它的合并结果；出处：作者会话命令历史，2026-10-12）。对 `D ∈ {zh2en, en2zh}`、`i ∈ 0..7`：

   ```bash
   C=$J/CVSS/canonical_16k/cvss_t_zh_en_test
   CUDA_VISIBLE_DEVICES=$i PYTHONPATH=. $PYQ -m experiments.uniss_qwen3_omni_v1.evaluation.qwen3_zeroshot_s2tt \
     --manifest $C/manifests/cvss_t_zh_en_test_pairs.jsonl --audio-root $C --direction $D \
     --batch-size 4 --shard $i --num-shards 8 --output eval_outputs/uniss_qwen3_omni_v1/phaseA_zeroshot/$D/shard_$i.json
   ```

   然后手工用内联 Python 把 `shard_*.json` 的 `rows` 拼接成 `merged.json`（代码没有入库）。

6. 生成解码用的句子表（出处：`U/data_clean/build_cvss_si_items.py` 的文档字符串；作者实际敲的命令没有查到）：

   ```bash
   python -m experiments.uniss_qwen3_omni_v1.data_clean.build_cvss_si_items --out data/cvss_t/si_items_v1
   # → items_{d}.jsonl、blocks_{d}_offline_zeroshot.jsonl，各 4,897 行（4.8 MB）
   ```

说明（依据 `reports/uniss_si_v4/cvss_table1_metrics.py` 的文档字符串）：En→Zh 方向用 CVSS-T 的英文目标语音作源，Common Voice 的中文录音一侧作参考。

### 5.6 spontaneous dev（`data/si_spont_v1`）

作者构建的结果已在 bundle `qabc/spont_dev`（2026-12-21 上传，私有）：`hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data --include "qabc/spont_dev*"`，再在仓库根目录 `tar -xf hf_data/qabc/spont_dev-00000.tar`。下面是从头重建的步骤。

```bash
PYTHONPATH=. $PYE -u -m experiments.uniss_qwen3_omni_v1.data_clean.build_spont_items --out data/si_spont_v1
```

出处：作者会话命令历史（2026-10-29）。脚本默认 `--n-train 10000 --n-dev 400 --giga-shards 8 --seed 20261029`；英文 dev 取自 GigaSpeech 测试集，中文 dev 取自 WenetSpeech DEV；过滤条件：3–15 s、至少 6 个词或字、不含非语音标记、不是有声书、每个录音最多 2 段。日志末行：英文 dev 262 句（不到 400），中文 dev 400 句。两个语料的路径在脚本里写死为作者单位的共享盘。

参考译文是机器译的（出处：`reports/uniss_si_v4/jobs/p1_jobs.json`，由 `make_p1_jobs.py` 生成）：

```bash
<3.3 节的 Thinker 环境变量> $PYV -m experiments.uniss_qwen3_omni_v1.data_clean.translate_dev_refs \
  --items data/si_spont_v1/dev_en2zh.jsonl --tgt zh --out data/si_spont_v1/dev_en2zh_ref.jsonl
# zh2en 同理：--items .../dev_zh2en.jsonl --tgt en --out .../dev_zh2en_ref.jsonl
```

翻译模型是 Hy-MT2-30B-A3B-FP8（路径写死），贪心，最多 256 个 token。这个目录现在只在作者的备份存储里。它和测试集有没有重叠，没有找到审计记录（12.5）。

---

## 6. 训练

一共训练四类东西：Talker（三步：R2 → T1b → T1c）、TTB 的先验头、五个 QABC 适配器，以及只用于一张消融表的两个“共识标签”适配器。除先验头外都用 Megatron-LM 训练，bf16。

训练前的准备：

```bash
git clone https://github.com/NVIDIA/Megatron-LM third_party/Megatron-LM
git -C third_party/Megatron-LM checkout "$(cat training/MEGATRON_COMMIT)"     # 4bf7fca050ae55ef58e299003fd12d769aac81e0
bash scripts/apply_megatron_full_validation_patch.sh
```

（`git clone`/`checkout` 两行是按 `training/MEGATRON_COMMIT` 写的，不是作者的命令记录；第三行是入库脚本。）Talker 训练要导入 `experiments/uniss_omni_s2st_v1/data/` 下的三个文件（12.1 第 1 条）；它们现在已经在 git 里（2.5 节），克隆后检查一下这三个文件在不在。

启动脚本里 Megatron 的结构参数（`--num-layers 24 --hidden-size 896 ...`）只是占位，真正的模型结构来自 `--uniss-path` / `--qwen3-path` 指向的 Hugging Face 模型目录。

### 6.1 Talker 第一步：R2（离线微调 UniSS）

- 目的：在清洗过的 UniST 上微调公开的 UniSS，不加任何新输入。损失是交叉熵加 0.5 倍对冻结的公开 UniSS 的 KL。源语音 token 用“从重建音频重新编码”的那一套（`GLM_SOURCE=teacher`）。
- 脚本：`U/scripts/run_e2.sh` → `U/training/pretrain_e2.py`。
- 初始化：`pretrained_models/UniSS_full`（公开权重）。
- 数据：`data/unist_clean_v1/audio_index_clean_v1`（5.1 第 5 步）和 `data/raw/UniST`。
- 命令（出处：作者会话命令历史，2026-10-21；参数已用该 run 的 TensorBoard 文本摘要核对）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 RUN_ID=e2_clean1_kl05_teacher_20261021T095400Z \
  AUDIO_INDEX=data/unist_clean_v1/audio_index_clean_v1 NO_ADDED=1 KL_WEIGHT=0.5 GLM_SOURCE=teacher \
  NPROC=4 MASTER_PORT=29784 LR=5e-6 MIN_LR=5e-7 WARMUP_ITERS=100 TRAIN_ITERS=2000 GBS=256 MBS=16 \
  SAVE_INTERVAL=1000 LOG_INTERVAL=10 bash experiments/uniss_qwen3_omni_v1/scripts/run_e2.sh
```

- 超参：全局批 256（每卡 16，4 卡，累积 4 步），学习率 5e-6 余弦降到 5e-7，预热 100 步，共 2000 步；AdamW β = (0.9, 0.95)，权重衰减 0.01，梯度裁剪 1.0；种子 20261020。2.36 小时。
- 输出：`checkpoints/uniss_qwen3_omni_v1/<RUN_ID>/iter_0002000`。
- 导出成 Hugging Face 目录（出处：`U/scripts/run_e2_probe.sh` 里的导出步骤）：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=".:third_party/Megatron-LM" $PYQ experiments/uniss_qwen3_omni_v1/training/export_e2.py \
  --checkpoint-dir checkpoints/uniss_qwen3_omni_v1/e2_clean1_kl05_teacher_20261021T095400Z/iter_0002000 \
  --output eval_outputs/uniss_qwen3_omni_v1/e2_clean1_kl05_teacher_20261021T095400Z/full_iter2000_natclip_loop8_min30/export
```

  输出目录名里的 `natclip_loop8_min30` 没有含义（是当时同一个脚本顺带做的离线评测的参数）；`run_si.sh` 的 `TEACHER_PATH` 默认值就指向这个目录下的 `uniss`，所以要保持这个名字，或者用环境变量覆盖。

### 6.2 Talker 第二步：T1b（分块流式训练）

- 目的：让 Talker 学会一块一块地接着说。教师是冻结的 R2（看整句源语音和整句译文，KL 权重 0.5）；30% 的步是离线回放，对公开 UniSS 做 KL（权重 0.5，中文目标的序列权重 2）。
- 脚本：`U/scripts/run_si.sh` → `U/training/pretrain_si.py`。
- 初始化和教师都是 R2 的导出（`run_si.sh` 的默认值）；锚点 `pretrained_models/UniSS_full`；数据 `data/unist_simul_train_v1`。
- 命令（出处：作者会话命令历史，临时脚本 `si_t1b_chain.sh`；参数已用 TensorBoard 核对）。分两段跑：

```bash
ENVS="RUN_ID=si_t1b_20261021T164343Z CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 MBS=16 GBS=256 TRAIN_ITERS=3000 WARMUP_ITERS=100 LR=1e-5 MIN_LR=1e-6 SAVE_INTERVAL=500 LOG_INTERVAL=10 MASTER_PORT=29743 INIT_WAIT_FROM_END=1 CLOSE_WEIGHT=3"
env $ENVS EXIT_INTERVAL=100 bash experiments/uniss_qwen3_omni_v1/scripts/run_si.sh    # 第一段：跑 100 步后退出
env $ENVS bash experiments/uniss_qwen3_omni_v1/scripts/run_si.sh                       # 第二段：正常续训（含优化器状态）
```

- 取的是**一个 3000 步余弦日程里的第 1000 步存档**（那一步的学习率是 8.03e-6），不是一个 1000 步的日程。训练在大约 1300 步时被手工停掉。
- 导出（出处：作者会话命令历史；`run_si_probe.sh` 先导出，再跑一次 RealSI 试听，后者复现不需要）：

```bash
CKPT=checkpoints/uniss_qwen3_omni_v1/si_t1b_20261021T164343Z/iter_0001000 \
  OUT=eval_outputs/uniss_qwen3_omni_v1/si_t1b_20261021T164343Z/probe_iter0001000 \
  GPUS="4 5 6 7" LIMIT=0 WINDOW=3 CVSS=0 bash experiments/uniss_qwen3_omni_v1/scripts/run_si_probe.sh
# 只要导出的话，等价于：export_e2.py --checkpoint-dir <CKPT> --output <OUT>/export
```

### 6.3 Talker 第三步：T1c（论文用的 Talker）

- 和 T1b 的区别：从 T1b 的导出初始化；数据换成带目标词级时间的 `data/unist_simul_train_v2`；一半的流式样本按“逐词释放”来切块（读窗口 1–3 s，每块 1–3 个词，`WORD_SHARE=0.5`）；每块一个语速 token（`BLOCK_SPEED=1`）。
- 命令（出处：作者会话命令历史，临时脚本 `si_t1c_chain.sh`、`si_t1c_resume.sh`；参数已用 TensorBoard 核对）：

```bash
INIT=$PWD/eval_outputs/uniss_qwen3_omni_v1/si_t1b_20261021T164343Z/probe_iter0001000/export/uniss
ENVS="RUN_ID=si_t1c_20261021T181440Z CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 MBS=16 GBS=256 TRAIN_ITERS=2000 WARMUP_ITERS=50 LR=1e-5 MIN_LR=1e-6 SAVE_INTERVAL=500 LOG_INTERVAL=10 MASTER_PORT=29745 UNISS_PATH=$INIT SI_INDEX=$PWD/data/unist_simul_train_v2 CLOSE_WEIGHT=3 WORD_SHARE=0.5 WORD_WINDOWS=1,2,3 WORD_MIN=1,2,3 BLOCK_SPEED=1"
env $ENVS EXIT_INTERVAL=100 bash experiments/uniss_qwen3_omni_v1/scripts/run_si.sh               # 第一段：100 步后存档退出
env $ENVS NO_SAVE_OPTIM=1 NO_LOAD_OPTIM=1 bash experiments/uniss_qwen3_omni_v1/scripts/run_si.sh   # 第二段：只载入权重续训
```

- **续训的副作用（要照做才能重现）**：第二段没有载入优化器和学习率调度器的状态，所以预热和余弦在第 100 步重新开始：TensorBoard 记录的学习率是第 110 步 2.0e-6、第 200 步 9.985e-6、第 500 步 9.30e-6、第 1000 步 6.40e-6、第 1500 步 2.94e-6。也就是说，第 100 步之后 Adam 的动量清零、日程整体后移 100 步，而迭代计数和数据顺序是接着走的。不间断地跑 2000 步是另一条学习率轨迹。
- 其余超参（TensorBoard）：流式样本占 0.7；读窗口上限 6 s；写入延后 200 ms；每块不读最后 12 个源 token（0.96 s）；块结束位置的损失权重 3；AdamW β = (0.9, 0.95)、权重衰减 0.01、梯度裁剪 1.0；序列长度 640；种子 20261021；全局批 256。
- 到第 1500 步用了 1.71 小时（4 卡，6.8 GPU·小时）。
- 导出（出处：作者会话命令历史，临时脚本 `si_autoextend.sh`）：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=".:third_party/Megatron-LM" $PYQ experiments/uniss_qwen3_omni_v1/training/export_e2.py \
  --checkpoint-dir checkpoints/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/iter_0001500 \
  --output eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500
```

- 为什么是第 1500 步：当时同一个脚本把第 1500 步和第 2000 步都导出、在 RealSI 上用参考译文试听，按事先写好的规则判断第 2000 步没有更好，就停在 1500。这是在跑任何提交策略之前定下的固定步数；注意这次比较用到了 RealSI 的音频（12.6）。
- 导出目录里的 `added.pt` 记录了来源：`{'added': {}, 'step': 1500, 'source': 'checkpoints/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/iter_0001500'}`。

### 6.4 TTB 的先验头

- 是什么：一个 17 维特征 → 64 → 64 → 1 的 MLP（GELU），输入是一份贪心草稿里每个 token 的特征（对数概率、前 5 个候选的间隔和熵、在草稿和所在单位里的位置、已听到多少源语音、已提交多少、上一次读入的草稿是否给出同一个单位、是否标点），输出“这个 token 所在的单位落在投票共识之内”的概率。一次读入提交的是所有 token 得分都不低于阈值的那些单位。它不是 Megatron 训练的。
- 数据：5.2 第 2 步的投票转储（两个窗口 × 两个 γ 的转储都用上），标签是“共识标签”（`--label cons`）。
- 命令（出处：作者会话命令历史，2026-10-22，临时脚本 `p1_full_head.sh`）：

```bash
P=data/unist_simul_thinker_v1/p1; H=$P/heads
CUDA_VISIBLE_DEVICES=<一张卡> PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_commit_head train \
  --dumps "$P/shard*/dumps/*.jsonl" --out $H/head_cons_all.pt --label cons --epochs 6
```

- 超参（`si_commit_head.py` 的默认值）：6 个 epoch，批 4096，学习率 2e-3（常数），AdamW 权重衰减 1e-4，按句子留出 10% 做验证，特征用训练集均值和方差标准化。网络初始化没有固定种子。
- 输出：`head_cons_all.pt`（167,560 字节）。`U/scripts/run_commit_head.sh`（Megatron 版）训练的是别的头，不是论文用的这个。

### 6.5 QABC 适配器（五个种子）

- 脚本：`U/scripts/run_thinker_sd.sh` → `U/training/pretrain_thinker_sd.py`；合并用 `U/training/merge_thinker_sd.py`。
- 底座：`pretrained_models/Qwen3-Omni-30B-A3B-Instruct`。可训练的只有 LoRA（秩 32、α 64、第 32–47 层的 q/k/v/o，B 矩阵初始化为 0）。
- 数据：`data/si_thinker_oracle_prefix_v1/rows_train.jsonl`（5.2 第 5 步）。
- 五个 run 共同的超参（TensorBoard 核对）：8 卡纯数据并行；全局批 256；学习率 1e-4 余弦降到 1e-5，预热 30 步，衰减到第 800 步；AdamW β = (0.9, 0.95)、ε = 1e-8、权重衰减 0、梯度裁剪 1.0；序列长度 640；`--no-save-optim --no-save-rng`。论文用的都是第 200 步（约 0.22 个 epoch）。

`run_thinker_sd.sh` 认的环境变量：`RUN_ID`（必填）、`ROWS`、`ENV_ROOT`、`HF_HOME`、`SAVE_DIR`、`TB_DIR`、`MERGED`（合并输出目录，默认 `O/$RUN_ID/thinker_merged`）、`NPROC`、`MBS`（每卡微批）、`GBS`（全局批）、`TRAIN_ITERS`、`LORA_RANK`、`LORA_ALPHA`、`LORA_FROM`、`LR`、`MIN_LR`、`WARMUP_ITERS`、`SAVE_INTERVAL`、`NUM_WORKERS`、`LOG_INTERVAL`、`MASTER_PORT`、`EXIT_INTERVAL`（跑到这一步就存档退出）、`TRAIN_SEED`（默认 20261022）、`SD_SEED`（数据顺序种子）、`DRY_RUN`。训练结束后脚本会自动把最新的存档合并到 `$MERGED`。

**s0**（出处：作者会话命令历史，2026-10-23，临时作业生成器 `p51_jobs.py`）：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 RUN_ID=thinker_op_v3_20261023T213631Z \
  ROWS=data/si_thinker_oracle_prefix_v1/rows_train.jsonl NPROC=8 MBS=32 GBS=256 NUM_WORKERS=12 \
  TRAIN_ITERS=800 SAVE_INTERVAL=200 WARMUP_ITERS=30 MASTER_PORT=29834 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_sd.sh
```

s0 **没有**设 `EXIT_INTERVAL`，跑满了 800 步（42.2 分钟），存了第 200/400/600/800 步四个存档；种子是脚本默认的 20261022。脚本自动把第 800 步合并到 `O/<RUN_ID>/thinker_merged`；第 200/400/600 步另外合并：

```bash
CUDA_VISIBLE_DEVICES='' $PYQ experiments/uniss_qwen3_omni_v1/training/merge_thinker_sd.py \
  --checkpoint-dir checkpoints/uniss_qwen3_omni_v1/thinker_op_v3_20261023T213631Z/iter_0000200 \
  --rank 32 --alpha 64 --out eval_outputs/uniss_qwen3_omni_v1/thinker_op_v3_20261023T213631Z/thinker_merged_i200
```

（出处：`run_thinker_sd.sh` 里的合并步骤和作者会话命令历史。）论文用的 s0 是 `thinker_merged_i200`。`run_thinker_sd.sh` 自己做合并时 `PYTHONPATH` 里有 `$R` 和 `third_party/Megatron-LM`（脚本开头 export）；单独合并时建议同样设 `PYTHONPATH=.:third_party/Megatron-LM`（R.2 第 2 步），`--base` 默认是 `pretrained_models/Qwen3-Omni-30B-A3B-Instruct`。

**s1、s2**（出处：作者会话命令历史，2026-10-25，临时作业生成器 `p70_jobs.py`）：

```bash
# s1：RUN_ID=thinker_op_v3s1_20261025T143042Z，种子 20261101，端口 29835
# s2：RUN_ID=thinker_op_v3s2_20261025T143042Z，种子 20261102，端口 29836
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 RUN_ID=<RUN_ID> ROWS=data/si_thinker_oracle_prefix_v1/rows_train.jsonl \
  NPROC=8 MBS=32 GBS=256 NUM_WORKERS=12 TRAIN_ITERS=800 SAVE_INTERVAL=200 EXIT_INTERVAL=200 WARMUP_ITERS=30 \
  MASTER_PORT=<端口> TRAIN_SEED=<种子> SD_SEED=<种子> bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_sd.sh
```

第 200 步退出后脚本自动合并到默认目录 `O/<RUN_ID>/thinker_merged`（所以 s1、s2 的合并目录名没有 `_i200`）。

**s3、s4**（出处：入库脚本 `reports/qabc_v10/train_seeds.sh`）：

```bash
# k = 3 或 4；RID=thinker_op_v3s${k}_20261031；O=eval_outputs/uniss_qwen3_omni_v1
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 RUN_ID=$RID ROWS=data/si_thinker_oracle_prefix_v1/rows_train.jsonl NPROC=8 \
  MBS=${MBS:-32} GBS=256 NUM_WORKERS=12 TRAIN_ITERS=800 SAVE_INTERVAL=200 EXIT_INTERVAL=200 WARMUP_ITERS=30 \
  TRAIN_SEED=2026110$k SD_SEED=2026110$k MASTER_PORT=2982$k MERGED=$PWD/$O/$RID/thinker_merged_i200 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_sd.sh
```

s4 实际是用每卡微批 16（`MBS=16`，全局批仍是 256，每步累积 2 个微批）跑的，日志和 TensorBoard 都这样显示；但 s4 当时实际敲的命令没有记录（12.5）。

五个 run 汇总：

| 种子 | RUN_ID | 训练种子 | MBS | 到第 200 步 | 合并目录（都是第 200 步） |
|---|---|---|---|---|---|
| s0 | `thinker_op_v3_20261023T213631Z` | 20261022 | 32 | 10.6 分钟 | `thinker_merged_i200` |
| s1 | `thinker_op_v3s1_20261025T143042Z` | 20261101 | 32 | 15.9 分钟 | `thinker_merged` |
| s2 | `thinker_op_v3s2_20261025T143042Z` | 20261102 | 32 | 10.8 分钟 | `thinker_merged` |
| s3 | `thinker_op_v3s3_20261031` | 20261103 | 32 | 12.8 分钟 | `thinker_merged_i200` |
| s4 | `thinker_op_v3s4_20261031` | 20261104 | 16 | 18.6 分钟 | `thinker_merged_i200` |

每个合并后的模型约 66 GB；LoRA 存档在 `checkpoints/uniss_qwen3_omni_v1/<RUN_ID>/iter_0000200`。

### 6.6 在 dev 上选 s0 的存档

对 s0 的四个存档（第 200/400/600/800 步），在 805 句 dev 上解码并比较（出处：作者会话命令历史，临时作业生成器 `p51_jobs.py`；最终的作业表已丢失，下面的选择命令是按生成器代码拼出来的）。

流式解码（每个存档 s、每个方向 d 一个作业；不带队列项）：

```bash
DEVO=data/si_thinker_oracle_prefix_v1/dev_eval_thinker_op_v3_20261023T213631Z
CUDA_VISIBLE_DEVICES=<一张卡> OMP_NUM_THREADS=16 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 PYTHONPATH=. \
  $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream --direction $d --windows 0.5,1 \
  --policy selfwait --thinker <第 s 步的合并模型> --thinker-tag op1 --wait-biases -2,-1,0,1,2 \
  --items-file data/si_thinker_oracle_prefix_v1/dev_items_$d.jsonl --out $DEVO/iter$s
```

整句解码（每个存档一次，另加冻结的 Thinker 一次；冻结的那次不带方括号里的参数）：

```bash
... si_thinker_stream --direction $d --windows 60 [--policy selfwait --thinker <合并模型> --thinker-tag op1 --wait-biases 0] \
  --items-file data/si_thinker_oracle_prefix_v1/dev_items_$d.jsonl --out $DEVO/off_<iter$s 或 base>
```

选择：

```bash
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_dev_select --items-dir data/si_thinker_oracle_prefix_v1 \
  --cand iter200=$DEVO/iter200:_swop1 --cand iter400=$DEVO/iter400:_swop1 --cand iter600=$DEVO/iter600:_swop1 --cand iter800=$DEVO/iter800:_swop1 \
  --offline iter200=$DEVO/off_iter200:_swop1 --offline iter400=$DEVO/off_iter400:_swop1 --offline iter600=$DEVO/off_iter600:_swop1 --offline iter800=$DEVO/off_iter800:_swop1 \
  --base-offline $DEVO/off_base: --out $DEVO/choice.json
```

规则（`si_dev_select.py` 的文档字符串）：对每个候选，算它的“文本 BLEU–文本 LAAL”曲线在固定延迟预算（1.5、2.0、2.5、3.0、3.5 s 里所有候选都能达到的那些；实际是 1.5 s 和 2.0 s）处的 BLEU（点与点之间线性插值），对预算和方向取平均，高者胜；任一方向的整句 BLEU 比冻结 Thinker 低 0.5 以上的存档不允许入选。结果（`$DEVO/choice.json`；它和四个存档、冻结 Thinker 的 dev 解码输出 `$DEVO/{iter200,iter400,iter600,iter800,off_*}` 一起在 HF bundle `qabc/adapter_rows` 里，所以这一步的选择可以不用 GPU 直接重算，见 R.4 第 6 步；要从解码开始重跑，s0 的第 400/600/800 步存档在 HF 模型仓库里，R.2 第 1–2 步）：第 200 步 44.08，第 400 步 43.49，第 600 步 43.47，第 800 步 43.67；整句 BLEU 冻结 Thinker 56.31 / 37.03。选第 200 步。s1–s4 直接用第 200 步，不再选。

### 6.7 “共识标签”适配器（只用于 `tab:ablation`）

论文的标签消融把“整句标签”和“共识标签”对比，共识标签一行写的是“两次训练的均值 ± 标准差”。这两次训练**不是同一配方的两个种子**，数据、步数和学习率都不同（12.6）。出处都是作者会话命令历史（2026-10-22）。

| | 第一次（内部名 sd1） | 第二次（内部名 sd2） |
|---|---|---|
| 数据构建 | `... -m experiments.uniss_qwen3_omni_v1.data_clean.build_thinker_selfdistill --out data/si_thinker_selfdistill_v1`（默认 `--configs w1_vote8g0.8,w0.5_vote8g0.8 --offline-share 0.2 --max-rows 240000 --val-items 400 --seed 20261022`） | `... build_thinker_selfdistill --p1 data/unist_simul_thinker_v1/p1/dagger1 --configs w1_headhead_cons_allt0.3 --offline-share 0.4 --out data/si_thinker_selfdistill_v2` |
| 标签来源 | 5.2 第 2 步的投票转储（γ = 0.8）里每次读入提交的内容 | 先验头策略（阈值 0.3，窗口 1 s）跑出的轨迹，再用 8 个样本的共识（γ = 0.8）重新标注：`si_thinker_stream --policy head --head $H/head_cons_all.pt --taus 0.3 --relabel-n 8 --relabel-gamma 0.8 --gpu-mem 0.6`，转储到 `p1/dagger1` |
| RUN_ID | `thinker_sd_v1_20261022T101727Z` | `thinker_sd_v2_20261022T113337Z` |
| 训练命令（都接 `bash .../run_thinker_sd.sh`） | `RUN_ID=... ROWS=data/si_thinker_selfdistill_v1/rows_train.jsonl MBS=96 GBS=768 NUM_WORKERS=24 TRAIN_ITERS=600 SAVE_INTERVAL=200 WARMUP_ITERS=20 LR=2e-4 MIN_LR=2e-5 MASTER_PORT=29815` | `RUN_ID=... ROWS=data/si_thinker_selfdistill_v2/rows_train.jsonl MBS=96 GBS=768 NUM_WORKERS=24 TRAIN_ITERS=240 SAVE_INTERVAL=240 WARMUP_ITERS=10 LR=5e-5 MIN_LR=5e-6 MASTER_PORT=29816` |
| 合并 | 脚本自动把最后一步合并到 `O/<RUN_ID>/thinker_merged` | 同左 |
| 现状 | 数据目录已丢失；两个适配器的存档和合并模型也都没有了 | `rows_train.jsonl`（69.7 MB，183,200 行）和 `rows_val.jsonl` 在 HF 数据集的 bundle `qabc/adapter_rows` 里；存档和合并模型没有了 |

`dagger1` 那次滚动采样的完整命令只有上表里的参数片段，没有完整保存（12.5）。

---

## 7. 解码与推理

所有“我们的系统”和 LA2/Hold/Vote/TTB 基线都分两步：先由 Thinker 解码出“提交的文本块”（文本侧，`si_thinker_stream`），再由 Talker 把文本块说出来（语音侧，`si_infer`）。RealSI 两步都做；ACL 60/60 只做文本侧；CVSS-T 是 60 s 窗口的整句解码加整句合成。

实验是分两个时期跑的，命令形式不同：

- **早期（2026-10-21 至 10-28，旧服务器）**：临时脚本，单卡、脚本默认值（`--tp 1 --gpu-mem 0.85`）。临时脚本和当时的队列脚本都已丢失，命令出处是作者会话命令历史。论文的主曲线（LA2、TTB、QABC_Δ、QABC 在 7 个窗口上的三个 talker 种子）大多是这个时期跑的。
- **后期（10-29 以后，新服务器）**：入库的作业生成器，两卡张量并行（`--tp 2 --gpu-mem 0.3`）。补齐 15 个窗口、s1–s4、各种对照。

两台服务器上的解码不是逐位相同的（12.4）。重新复现时建议全部用后期的形式跑；本节把两种形式都给出来，是为了说明论文里每个数字实际是怎么来的。

### 7.1 作业队列和作业生成器

后期的作业都由生成器写成 JSON 作业表，再交给队列执行：

```bash
python3 reports/uniss_si_v4/make_p0_jobs.py reports/uniss_si_v4/jobs/p0_jobs.json      # 生成（文件已存在时会拒绝覆盖）
GPUQ_CARDS=0,1,2,3,4,5,6,7 python scripts/gpu_queue/gpuq7.py reports/uniss_si_v4/jobs/p0_jobs.json logs/si_v4/p0
```

出处：`make_p0_jobs.py` 和 `gpuq7.py` 的文档字符串。作业表的格式是 `[{"id", "gpus", "vllm", "deps", "cmd", "mem"}]`：`cmd` 由 bash 执行，队列给它设好 `GPUS="a b"`、`GPU0`、`GPU1`；`deps` 是依赖的作业 id；`mem` 是每张卡声明的显存（MiB）。`gpuq7.py` 是为“和别人的作业共用显卡”设计的，默认只往已经有别人作业的卡上叠放；在自己独占的机器上要先 `touch <logdir>/allow_empty`，并按 3.1 节调 `OUR_MAX`、`CAP`。不想用队列的话，直接取作业表里每个作业的 `cmd`，自己设 `GPUS`、`GPU0` 后执行即可。

`reports/uniss_si_v4/jobs/` 和 `reports/qabc_v10/jobs/` 里入库的 JSON 是当时实际提交的作业表，命令里的路径是作者机器的绝对路径。

### 7.2 文本侧：`si_thinker_stream` 的输入输出

公共前缀见 3.3 节。主要参数（`U/evaluation/si_thinker_stream.py`）：

| 参数 | 含义 |
|---|---|
| `--direction en2zh` 或 `zh2en` | 方向。 |
| `--windows 0.5,1,...` | 读入窗口（秒），每个窗口写一个输出文件。 |
| `--policy`，取 `la2`、`hold`、`vote`、`head`、`selfwait`、`oracle`、`bayesrisk` 之一 | 提交策略（默认 `la2`）。`selfwait` 是适配器自己输出等待标记的策略。 |
| `--thinker <目录>` `--thinker-tag <名字>` | 用哪个 Thinker（默认是公开的 Qwen3-Omni）；`tag` 只进文件名。 |
| `--wait-biases=1` | b0，可以逗号分隔给多个，每个写一个文件。 |
| `--sw-queue-rate <r>` | 打开“看队列的阈值”，r 是每个目标单位的播放秒数。 |
| `--items-file <jsonl>` | 不给就是 RealSI；给了就解码这个句子表（dev、ACL、CVSS）。 |
| `--out <目录>` | 输出目录。 |
| `--tp`、`--gpu-mem`、`--seed` | 张量并行卡数（默认 1）、显存比例（默认 0.85）、种子（默认 20261021）。 |

输出文件名：`<out>/blocks_<方向>_w<窗口><后缀>.jsonl`，每行一句：`{"id", "translation"（参考译文）, "blocks": [{"write_ms"（提交时刻）, "text", "final"}, ...], "drafts": [{"t", "draft"}, ...]}`。后缀规则：

| 策略 | 后缀 |
|---|---|
| la2 | 无 |
| hold | `_hold` |
| vote | `_vote<n>g<γ>`，如 `_vote8g0.8` |
| selfwait | `_sw<tag>b<b0>`；带队列再加 `q<r>`，如 `_swop1b1q0.191`、`_sws0b1q0.339`；二值门控是 `qb<r>` |
| head（TTB） | `_head<头文件名>t<阈值>a<β>vr<虚拟前瞻ms>_look<n>`，论文用 `_headhead_cons_allt0.5a4vr500_look3` |
| oracle | `_oraclecommit` |
| la2 + `--ban-wait` | `_bw` |

s0 适配器在早期的文件里 tag 是 `op1`，在后期的文件里是 `s0`，是同一个模型（`thinker_merged_i200`）。

### 7.3 RealSI 文本侧：每个系统的命令

下面 `M0` = `O/thinker_op_v3_20261023T213631Z/thinker_merged_i200`，`H` = `data/unist_simul_thinker_v1/p1/heads/head_cons_all.pt`，`<r>` = 0.191（en2zh）或 0.339（zh2en），`W15` = `0.5,0.6,0.75,0.9,1,1.1,1.25,1.5,1.75,2,2.5,3,4,5,6`。每条命令都对两个方向各跑一次。

**早期运行**（单卡；出处：作者会话命令历史；前缀 `CUDA_VISIBLE_DEVICES=<一张卡> [OMP_NUM_THREADS=16] VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 PYTHONPATH=. $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream --direction <d>`）：

| 系统 | 参数（接在前缀后面） | 输出目录（`O/` 下） |
|---|---|---|
| LA2 | `--windows 2,3,4,5,6`；`--windows 0.5,1,1.5`；`--windows 0.75,1.25 --policy la2`（三次） | `realsi_thinker_stream_v1` |
| LA2（补密窗口） | `--windows 0.6,0.9,1.1,1.75,2.5` | `realsi_thinker_stream_la2dense_v1` |
| Hold-n | `--windows 1,2,3,4,5,6 --policy hold` | `realsi_thinker_stream_v1` |
| Hold-n 0.5 s | `--windows 0.5 --policy hold` | `realsi_thinker_stream_virtual_v1` |
| Vote | `--windows 0.5,1 --policy vote --n 8 --gammas 0.6,0.8`（论文用 γ = 0.8） | `realsi_thinker_stream_v1` |
| Vote 2 s | `--windows 2 --policy vote --n 8 --gammas 0.8` | `realsi_thinker_stream_v2base` |
| TTB | `--windows 1,2,3,4,5,6 --policy head --head H --taus 0.5 --agree-beta 4 --virtual-ms 500 --min-units 1 --look-units 3`；另有 `--windows 0.5,0.75 ... --taus 0.35,0.5 --agree-beta 4 --virtual-ms 500 --look-units 3` 和 `--windows 1.25,1.5,1.75 --policy head --head H --taus 0.5 --agree-beta 4 --virtual-ms 500 --look-units 3` | `realsi_thinker_stream_virtual_v1` |
| QABC_Δ（s0） | 对 w ∈ {0.5,1,2,3,4,5,6} 各一次：`--windows <w> --policy selfwait --thinker M0 --thinker-tag op1 --wait-biases=-1,0,1,2` | `realsi_thinker_stream_full_thinker_op_v3_20261023T213631Z_iter200` |
| QABC（s0） | `--windows 0.5,1,2 --policy selfwait --thinker M0 --thinker-tag op1 --wait-biases=0,1 --sw-queue-rate <r>`；`--windows 3,4` 和 `--windows 5,6`，`--wait-biases=0,1,2 --sw-queue-rate <r>`；`--windows 0.5 ... --wait-biases=-1 --sw-queue-rate <r>` | `realsi_thinker_stream_swbayes_v1` |
| 速率敏感性（`tab:rate`） | `--windows 0.5 --policy selfwait --thinker M0 --thinker-tag op1 --wait-biases=0,1 --sw-queue-rate <round(r×0.75,3) 或 round(r×1.25,3)>` | `realsi_thinker_stream_v2abl` |
| oracle（`tab:oracle`） | `--policy oracle`，窗口分三次：`--windows 0.5,0.75`、`--windows 1,2`、`--windows 3,4,6` | `realsi_thinker_stream_bayeslr_v1` |
| “4 ckpts”（`tab:ablation`） | 对 s ∈ {200,400,600,800}：`--windows 0.5,1,2 --policy selfwait --thinker <第 s 步的合并模型> --thinker-tag op1 --wait-biases -2,-1,0,1,2` | `realsi_thinker_stream_thinker_op_v3_20261023T213631Z_i<s>` |
| 共识标签适配器（`tab:ablation`） | 第一次：`--windows 1` 和 `--windows 0.5`，`--policy selfwait --thinker <合并模型> --thinker-tag sd1 --wait-biases -6,-3,0,3,6`，再补 `--wait-biases=-2.5,-2,-1.5,-1,-0.5`。第二次：`--thinker-tag sd2`，1 s 窗口用 `--wait-biases=-3,-2,-1.5,-1` 和 `-0.5,0,6`，0.5 s 窗口用 `-2,-1.5,-1` 和 `-0.5,0` | `realsi_thinker_stream_sd1`、`realsi_thinker_stream_sd2` |

TTB 的运行用了 `--look-units 3`（论文没有提这个参数）。

**后期运行**（入库的生成器；前缀见 3.3 节，`--tp 2 --gpu-mem 0.3`；输出在 `O/si_v4/` 或 `O/qabc_v10/` 下）：

| 内容 | 生成器 → 作业表 | 关键参数 | 输出目录 |
|---|---|---|---|
| s0 的 QABC 和 QABC_Δ 在早期没跑的 8 个窗口（0.6、0.75、0.9、1.1、1.25、1.5、1.75、2.5） | `make_p0_jobs.py` → `jobs/p0_jobs.json`（`grid_*`） | `--policy selfwait --thinker M0 --thinker-tag s0 --wait-biases=1`，带和不带 `--sw-queue-rate <r>` | `si_v4/realsi_grid_s0` |
| LA2 用适配后的 Thinker（`tab:adapted-la2` 的文本） | `make_c1_jobs.py` → `jobs/c1_jobs.json`（`la2bw`） | `--policy la2 --thinker M0 --ban-wait --windows W15` | `si_v4/realsi_la2_s0bw` |
| LA2 加队列门控（正文引用的 +0.01/+0.07） | 同上（`la2qg`） | `--policy la2 --queue-rate <r> --la2-queue-gate` | `si_v4/realsi_la2qg` |
| LA2 的 0.2/0.3/0.4 s 窗口（延迟档表里 LA2 的低延迟点） | 同上（`la2low`） | `--policy la2 --windows 0.2,0.3,0.4` | `si_v4/realsi_la2low` |
| s1 的 QABC（15 个窗口，b0 ∈ {−1,0,1,2}） | `make_tier2_jobs.py text` → `jobs/tier2_text_jobs.json` | `--policy selfwait --thinker <s1> --thinker-tag s1 --wait-biases=-1,0,1,2 --sw-queue-rate <r> --windows W15` | `si_v4/realsi_grid_s1` |
| s2、s3、s4 的 QABC（15 个窗口，b0 = 1） | `reports/qabc_v10/make_v10_jobs.py` 的 `text` 模式 → `reports/qabc_v10/jobs/p1_text_raw.json`（s1 的 ACL、s2）、`p2_text_s3.json`、`p2_text_s4.json` | `--policy selfwait --thinker <s> --thinker-tag <s> --wait-biases=1 --sw-queue-rate <r> --windows W15` | `qabc_v10/realsi_grid_<s>` |
| 部署规则的回放和转储（`tab:v10-calib`） | `make_v10_jobs.py <out> rules ...` → `reports/qabc_v10/jobs/p1_rules_dev.json`、`p1_rules_realsi.json` | 见 7.7 节 | `qabc_v10/dev_rules`、`qabc_v10/realsi_rules` |

生成命令的写法（各生成器的文档字符串）：

```bash
python3 reports/uniss_si_v4/make_c1_jobs.py   reports/uniss_si_v4/jobs/c1_jobs.json
python3 reports/uniss_si_v4/make_tier_jobs.py reports/uniss_si_v4/jobs/tier_jobs.json
python3 reports/uniss_si_v4/make_tier2_jobs.py text   reports/uniss_si_v4/jobs/tier2_text_jobs.json
python3 reports/uniss_si_v4/make_tier2_jobs.py speech reports/uniss_si_v4/jobs/tier2_speech_jobs.json
python3 reports/qabc_v10/make_v10_jobs.py <out_jobs.json> <text|speech|rules|devspeech> ...
```

`make_v10_jobs.py` 当时每次调用的完整参数没有单独保存，但它的产物 `reports/qabc_v10/jobs/*.json` 入库了，可以直接看每个作业的 `cmd`。

### 7.4 RealSI 语音侧：Talker 把文本块说出来

每个语音 run = 一个系统 × 一个窗口 × 一个方向 × 一个 talker 种子。合成由 `U/scripts/run_si_probe.sh` 完成：它把句子分成 2 个分片，各在一张卡上跑

```bash
$PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_infer --model <Talker 导出目录>/uniss --direction <d> --window <w> \
  --limit 0 --output <OUT>/realsi_<d> --shard <s> --num-shards 2 --text-policy file \
  --blocks-file <文本目录>/blocks_<d>_w<w><后缀>.jsonl --speed-policy block --history-ban 8
```

然后跑 `si_metrics --run <OUT>/realsi_<d>`（出处：`run_si_probe.sh`）。Talker 的采样设置是 `si_infer` 的默认值：温度 0.7、top_p 0.8、最多 1500 个 token、上下文 8192、种子 20261021；每个请求的种子是 `基础种子 + 1000 × 句子序号 + 重试次数`。`--speed-policy block` 是每块一个语速 token（上次写入以来的源时长比上这一块的自然时长，和 T1c 训练时一致）；`--history-ban 8` 禁止再生成前面的块已经说过的连续 8 个代码。

输出：`<OUT>/realsi_<d>/results.jsonl`（每句一行：各块的起播时刻 `start_ms`、时长、wav 路径）、wav 文件、`metrics.json`。

**后期的形式**（入库；出处：`reports/uniss_si_v4/make_speech_jobs.py`）。先写一个 spec，再生成作业表：

```bash
python3 reports/uniss_si_v4/make_speech_jobs.py <out_jobs.json> <spec.json>
# spec: [{"kind": "realsi", "name": 系统名, "dir": 方向, "window": 窗口, "blocks_dir": 文本目录, "suffix": 后缀, "seeds": [0, 1, 2]}, ...]
```

它生成的每个作业是：

```bash
env EXPORT_DIR=eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500 TALKER_GPU_MEM=0.15 \
  LIMIT=0 SPEED_POLICY=block HISTORY_BAN=8 EXTRA=0 REPORT=0 TEXT_POLICY=file BLOCKS_DIR=<文本目录> GPUS="$GPUS" \
  OUT=eval_outputs/uniss_qwen3_omni_v1/si_v4/speech/system_<名字>[-seed<k>]_m<w>/_<d> WINDOW=<w> BLOCKS_SUFFIX=<后缀> \
  DIRS=<d> [SEED=<k>] bash experiments/uniss_qwen3_omni_v1/scripts/run_si_probe.sh \
&& $PYE reports/uniss_si_v4/speech_only.py <OUT>/realsi_<d> > /dev/null \
&& CUDA_VISIBLE_DEVICES=$GPU0 PYTHONPATH=. $PYE -m evaluation.asr_transcribe \
     --input <OUT>/realsi_<d>/results_speechonly.jsonl --output <OUT>/realsi_<d>/asr_speech.jsonl --device cuda:0 --batch-size 4
```

talker 种子 0 不设 `SEED`（目录名无后缀），种子 1、2 设 `SEED=1`、`SEED=2`（目录名 `-seed1`、`-seed2`）。入库的 spec 和作业表：`reports/uniss_si_v4/jobs/s1_spec.json`、`s2_spec.json`、`s3_spec.json`、`tier2_speech_jobs_spec.json`、`tier_jobs_speech_spec.json`、`v8_jobs_speech_spec.json` 和同名的 `*_jobs.json`。

**早期的形式**（出处：作者会话命令历史；包装脚本 `sys_runs_dirs.sh` 从未入库，下面是它的等价内容）：

```bash
env EXPORT_DIR=$O/si_t1c_20261021T181440Z/autoext/export_1500 LIMIT=0 SPEED_POLICY=block HISTORY_BAN=8 EXTRA=0 \
  TEXT_POLICY=file BLOCKS_DIR=<文本目录> GPUS="<两张卡>" REPORT=0 DIRS=<d> [SEED=<1|2>] [MAX_MODEL_LEN=16384] \
  OUT=$O/si_t1c_20261021T181440Z/full_iter0001500/system_<名字>[-seed<k>]_m<w> WINDOW=<w> BLOCKS_SUFFIX=<后缀> \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_si_probe.sh
```

早期没有设 `TALKER_GPU_MEM`（`si_infer` 默认 0.35），ASR 用的是 `--batch-size 16`。后期由 `make_speech_jobs.py` 生成的作业里，入库的 `jobs/s1_jobs.json`、`s1_fix_jobs.json`、`s2_jobs.json`、`s3_jobs.json`（s0 补的 8 个窗口、离线和 CVSS 的语音）也是 `--batch-size 16`——生成器后来才改成 4；`tier*`、`v8*`、`r*` 和 `reports/qabc_v10/` 的作业是 4。0.5 s 窗口的个别运行因为 Talker 上下文溢出，加了 `MAX_MODEL_LEN=16384` 重跑（目录名带 `-r`、`-r2`）。

**论文系统 → 语音 run 的名字**（`E` = `O/si_t1c_20261021T181440Z/full_iter0001500`，早期；`SP` = `O/si_v4/speech`，后期；`O10` = `O/qabc_v10/speech`）。Zh→En 的名字带 `-zh`（例外：早期的 `la2`、`hold`、`vote8g0.8` 两个方向共用目录）：

| 论文系统 | run 名 | 文本目录和后缀 | 窗口 × talker 种子 | 在哪 |
|---|---|---|---|---|
| LA2 | `la2`、`la2-zh` | `realsi_thinker_stream_v1`、`_la2dense_v1`，无后缀 | 15 × 3 | `E` |
| LA2 低延迟点 | `la2low`、`la2low-zh` | `si_v4/realsi_la2low` | 0.2/0.3/0.4 s × 3 | `SP` |
| Hold-n | `hold`；0.5 s 是 `v2hold[-zh]` | `_hold` | 1–6 s × 3；0.5 s × 1 | `E` |
| Vote | `vote8g0.8`；`v2vote[-zh]` | `_vote8g0.8` | 0.5 s × 1；1、2 s × 1 | `E` |
| TTB | `vr-t0.5[-zh]`；`vr-w0.75-t0.5[-zh]` | `realsi_thinker_stream_virtual_v1`，`_headhead_cons_allt0.5a4vr500_look3` | 1、1.25、1.5、1.75、2、3、4、5、6 s × 3；0.75 s × 1 | `E` |
| QABC_Δ（s0） | `op4b-b1[-zh]`、`op4b-b0`、`op4b-bm1`、`op4b-b2` | `..._iter200`，`_swop1b<b>` | b1：En 0.5/1/2/3/6 s × 3、4/5 s × 1，Zh 0.5/1 s × 3、2–6 s × 1；b0：0.5/1 s × 3、2–6 s × 1；bm1：0.5 s × 3；b2：3–6 s × 1 | `E` |
| QABC（s0） | `swb-q-b1[-zh]`、`swb-q-b0`、`swb-q-bm1`、`swb-q-b2` | `realsi_thinker_stream_swbayes_v1`，`_swop1b<b>q<r>` | b1：7 个窗口 × 3；b0：0.5/1 s × 3；bm1：0.5 s × 3；b2：3–6 s × 1 | `E` |
| QABC、QABC_Δ（s0）补的 8 个窗口 | 同名（`swb-q-b1`、`op4b-b1`） | `si_v4/realsi_grid_s0`，`_sws0b1[q<r>]` | 8 × 3 | `SP`（spec：`jobs/s1_spec.json` 是 QABC_Δ，`jobs/s3_spec.json` 是 QABC） |
| 速率 ×0.75、×1.25 | `v2r0.75-b0[-zh]`、`v2r1.25-b0[-zh]` | `realsi_thinker_stream_v2abl` | 0.5 s × 1 | `E` |
| s1（延迟档表） | `v7s1-q-b<b>[-zh]` | `si_v4/realsi_grid_s1`，`_sws1b<b>q<r>` | talker 种子 0；b−1：0.5 s；b0：0.5/1 s；b1：其余窗口；b2：3–6 s | `SP` |
| s1–s4（五种子比较） | `v10s1-q-b1`、`v10s2-q-b1`、`v10s3-q-b1`、`v10s4-q-b1`（及 `-zh`） | `si_v4/realsi_grid_s1`、`qabc_v10/realsi_grid_s{2,3,4}` | 15 × 3（五种子统计只用 talker 种子 0 和 1） | `O10` |
| LA2（adapted Thinker） | `v19la2bw[-zh][-seed<k>]` | `si_v4/realsi_la2_s0bw`，`_bw` | 15 × 3（En→Zh 的 0.5 s 窗口失败，实际 87/90 个 run） | 见 7.6 |

分析脚本怎样把 run 归到系统：`V11S/realsi_speech.py` 在 `E` 和 `SP` 两个根目录下找 `system_<名字>[-seed<k>][r<n>]_m<w>`，只认有 `asr_speech.jsonl` 且覆盖 99% 句子的 run；同一（窗口，talker 种子）有多次运行时取 `asr_speech.jsonl` 最新的那次。

**s1–s4 的语音（v10 的工作进程形式）**。出处：`reports/qabc_v10/make_talker_tasks.py`、`start_workers.sh`：

```bash
python reports/qabc_v10/make_talker_tasks.py reports/qabc_v10/jobs/talker_tasks.jsonl
bash reports/qabc_v10/start_workers.sh reports/qabc_v10/jobs/talker_tasks.jsonl <gpu_mem> <卡号> [<卡号> ...]   # Talker 工作进程，每卡一个，相隔 75 s
bash reports/qabc_v10/start_workers.sh reports/qabc_v10/jobs/talker_tasks.jsonl asr <卡号>                      # 一个 ASR 工作进程
```

`reports/qabc_v10/jobs/` 里还有很多 `q*_*.json`：它们是同一批作业在队列被打断后重新排的剩余部分，不是另外的实验。`start_workers.sh` 会把进程放到后台（`setsid nohup`）并一直运行到任务表做完；它里面 `cd` 的仓库路径是写死的。工作进程 `talker_worker.py` 每个任务仍然是 `si_infer` 加 `speech_only.py` 加 `asr_transcribe`，输出在 `O/qabc_v10/speech/system_<名字>_m<w>/_<d>/realsi_<d>`。当时用的 `<gpu_mem>` 值没有查证。

### 7.5 ACL 60/60（只做文本）

句子表 `data/acl6060_dev_v1/items.jsonl`（633 段）；每场报告内各段顺序解码。ACL 没有 Talker，QABC 的队列是按速率 r 模拟的同一个队列。

**早期运行 → `O/acl6060_dev_v1`**（单卡；出处：作者会话命令历史，2026-10-24）。前缀后接 `--direction en2zh --items-file data/acl6060_dev_v1/items.jsonl --out $O/acl6060_dev_v1`，再接：

| 系统 | 参数 |
|---|---|
| LA2 | `--windows 0.5,0.75,1`；`--windows 1.5,2`；`--windows 3,4,6` |
| TTB | 同样三组窗口，加 `--policy head --head H --taus 0.5 --agree-beta 4 --virtual-ms 500 --look-units 3` |
| QABC_Δ / QABC（s0） | `--windows 0.5,1,2` 和 `--windows 3,4,6`，加 `--policy selfwait --thinker M0 --thinker-tag op1 --wait-biases=0,1,2`；各跑一遍不带和带 `--sw-queue-rate 0.191` |
| oracle | `--windows 0.5,1,2 --policy oracle` |

之后又补跑了 5 s 窗口（LA2、TTB、QABC_Δ 和 QABC 的 `--wait-biases=1`），写进同一个目录；那次的分数文件没有保留。

早期目录的打分（出处：作者会话命令历史；输出入库为 `reports/uniss_si_v4/scratch_inputs_v7/p64_scores.jsonl`，每行一个 blocks 文件的 `bleu`、`stream_laal_s`）：

```bash
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_streamlaal score --refs data/acl6060_dev_v1/refs.jsonl \
  --items data/acl6060_dev_v1/items.jsonl --blocks "$O/acl6060_dev_v1/blocks_en2zh_*.jsonl" \
  --dump $O/acl6060_dev_v1/seg --procs 48 > p64_scores.jsonl
```

**后期补的窗口 → `O/acl6060_dev_v1_w15`**（出处：`reports/uniss_si_v4/make_v8_jobs.py`，`python3 reports/uniss_si_v4/make_v8_jobs.py reports/uniss_si_v4/jobs/v8_jobs.json`）：LA2 `--windows 0.6,0.9,1.1,1.25,1.75,2.5`；QABC（s0）`--policy selfwait --thinker M0 --thinker-tag op1 --wait-biases=1 --sw-queue-rate 0.191 --windows 0.6,0.75,0.9,1.1,1.25,1.5,1.75,2.5`。另外：`O/acl6060_dev_v1_la2low`（LA2 的 0.2/0.3/0.4 s，`make_tier_jobs.py`）；`O/acl6060_dev_v1_newserver15`（两条曲线的 15 个窗口全部在新服务器上重跑，`jobs/v8_acl_ns15_jobs.json`）。

**论文 `tab:primary` 的 ACL 行（+2.63）用的是“混合”曲线**：早期目录的窗口加 `_w15` 目录补的窗口。全部用新服务器重跑的曲线给出 +1.97（12.6）。

**s1–s4 → `O/qabc_v10/acl_<s>`**（出处：`reports/qabc_v10/make_v10_jobs.py` 的 `text` 模式）：

```bash
<3.3 节的前缀> --policy selfwait --direction en2zh --items-file data/acl6060_dev_v1/items.jsonl \
  --thinker <s 的合并模型> --thinker-tag <s> --wait-biases=1 --sw-queue-rate 0.191 --windows W15 --out $O/qabc_v10/acl_<s> \
&& PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_streamlaal score \
     --refs data/acl6060_dev_v1/refs.jsonl --items data/acl6060_dev_v1/items.jsonl --procs 32 \
     --blocks '<out>/blocks_en2zh_*.jsonl' --dump <out>/seg > <out>/streamlaal.jsonl
```

延迟档表里 s1、s2 的 ACL 点来自更早的 `O/acl6060_dev_v2_thinker_op_v3s{1,2}_20261025T143042Z`（早期形式，`--wait-biases=0,1,2`，窗口 `0.5,1,2` 和 `3,4,6`，带和不带队列）。

### 7.6 LA2 用适配后的 Thinker 的语音对照（`tab:adapted-la2`）

文本在 7.3 节的 `la2bw` 作业里。语音（出处：`reports/qabc_v19/` 下的脚本）：

```bash
python reports/qabc_v19/make_la2bw_tasks.py reports/qabc_v19/la2bw_tasks_b.jsonl     # 90 个任务
DRY_RUN=1 bash reports/qabc_v19/start_la2bw.sh "<Talker 卡号>" "<ASR 卡号>"            # 只打印将要启动的命令
bash reports/qabc_v19/start_la2bw.sh "<Talker 卡号>" "<ASR 卡号>"                      # 启动后台工作进程
PYTHONPATH=. python reports/qabc_v19/la2bw_endpoints.py                               # → reports/qabc_v19/la2bw_endpoints.json
```

注意两点。第一，`make_la2bw_tasks.py` 把输出目录写死为 `/dev/shm/qabc_v19_la2bw_b`（内存盘），工作进程 `talker_worker_shm.py` 以 `--gpu-mem 0.10` 启动 Talker；要改输出位置得同时改 `make_la2bw_tasks.py` 和 `la2bw_endpoints.py`。第二，`la2bw_endpoints.py` 导入 `V11S` 下的 `realsi_speech.py` 和 `endpoints.py`（未入库，12.1）。En→Zh 的 0.5 s 窗口超出 Talker 的上下文长度，三个 talker 种子都没有结果，所以那条曲线是 14 个窗口。作者那次运行的文本结果（每个 run 的 `results.jsonl`、`asr_speech.jsonl`，不含 wav）后来从内存盘拷到了 `O/qabc_v19_results/speech/system_v19la2bw*`（约 140 MB，261 个文件；现在在 HF bundle `qabc/decode_outputs` 里；`O/qabc_v19_index/qabc_v19_la2bw_b.index.tsv` 是 wav 打包的索引，wav 没有发布）。要用这份拷贝重算，把 `la2bw_endpoints.py` 第 20 行的 `/dev/shm/qabc_v19_la2bw_b/speech` 和 `/dev/shm` 换成 `eval_outputs/uniss_qwen3_omni_v1/qabc_v19_results/speech` 和 `eval_outputs/uniss_qwen3_omni_v1/qabc_v19_results`（本指南的建议，重构），或者照 R.4 第 5 步把目录链到 `/dev/shm/qabc_v19_la2bw_b/speech`。

### 7.7 部署规则的回放与校准转储（`tab:v10-calib`、目标偏移、精确阈值对照）

`si_qabc_rules` 在 s0 的 Thinker 上重放决策规则，并把每次读入的 hazard、阈值和（加 `--label` 时）适配后 Thinker 的整句续写转储下来。dev 上的命令（出处：入库的 `reports/qabc_v10/jobs/p1_rules_dev.json`；En→Zh，Zh→En 把速率换成 0.339）：

```bash
<3.3 节的环境变量> $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_qabc_rules --tp 2 --gpu-mem 0.3 \
  --direction en2zh --windows 0.5,0.75,1,1.25,1.5,2,2.5,3 --rules p5,seq,seqb,glob \
  --thinker $O/thinker_op_v3_20261023T213631Z/thinker_merged_i200 --thinker-tag s0 --b0 1 --rate 0.191 \
  --out $O/qabc_v10/dev_rules --items-file data/si_thinker_oracle_prefix_v1/dev_items_en2zh.jsonl \
  --dump $O/qabc_v10/dev_rules/dump --label
```

RealSI 上的同类作业在 `reports/qabc_v10/jobs/p1_rules_realsi.json`（输出 `O/qabc_v10/realsi_rules`）。规则名：`p5` 是部署规则（带队列的阈值）的回放；`seq` 是“逐单位精确阈值”（正文说的 exact-threshold 对照，dev 上 E1 −0.36/−0.47）。

冻结 Thinker 对同一批读入的整句续写（算“标签不一致率”21.8%/16.0% 用；出处：`reports/qabc_v10/frozen_labels.py` 的文档字符串）：

```bash
python reports/qabc_v10/frozen_labels.py --out-dir <dir> --tp 2 <dump.jsonl> ...
```

当时实际的调用（哪些转储文件、输出目录的完整命令行）没有保存；日志显示处理了 16 个 `blocks_{d}_w{0.5..3}_qrp5s0b1q<r>.jsonl`，输出在 `O/qabc_v10/dev_rules/frozen_labels/`。

### 7.8 `tab:crossing` 的 dev 转储

出处：作者会话命令历史（2026-10-27，临时作业表 `br1_jobs.json`/`br2_jobs.json`）。`B` = `O/bayesrisk_v1`；对 (d, w, b) ∈ {(en2zh, 0.5, 0.5), (en2zh, 0.5, 1.5), (zh2en, 1, −1.5), (zh2en, 1, −0.5)}：

```bash
CUDA_VISIBLE_DEVICES=$GPU0 OMP_NUM_THREADS=16 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 \
  PYTHONPATH=.:.tmp/pylib_jieba $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream \
  --thinker $O/thinker_op_v3_20261023T213631Z/thinker_merged_i200 --thinker-tag op1 --policy bayesrisk \
  --direction <d> --windows <w> --wait-biases=<b> --items-file data/si_thinker_oracle_prefix_v1/dev_items_<d>.jsonl \
  --clean --br-cost-sil 0.5 --br-cost-frag 0.5 --br-cost-seam 0.3 --br-playback \
  --br-dump $B/dev_collect2/dump --out $B/dev_collect2
```

这里只用到 `--br-dump` 写出的每次读入的统计量（适配器的存活概率序列和稳定长度）；`bayesrisk` 策略本身不在论文里。表由 `V11S/v6_extras.py` 的 `crossing()` 从这 4 个转储文件算出。

### 7.9 CVSS-T 离线（`tab:cvss` 的“Ours”两行）

文本（出处：`make_p0_jobs.py` 的 `cvss_*` 作业）：60 s 窗口，一次读完整句。

```bash
<3.3 节的前缀> --policy la2 --direction <d> --windows 60 --items-file data/cvss_t/si_items_v1/items_<d>.jsonl --out $O/si_v4/cvss_off_base
<3.3 节的前缀> --policy selfwait --direction <d> --windows 60 --thinker M0 --thinker-tag s0 --wait-biases=0 \
  --items-file data/cvss_t/si_items_v1/items_<d>.jsonl --out $O/si_v4/cvss_off_s0
```

语音（出处：`make_speech_jobs.py` 的 `cvss` 类作业；冻结 Thinker 的那次在 `jobs/s2_jobs.json`，适配器的那次由 `run_cvss_table1.sh` 启动）：每个方向 2 个分片

```bash
CUDA_VISIBLE_DEVICES=<卡> <3.3 节的环境变量> $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_infer \
  --model $O/si_t1c_20261021T181440Z/autoext/export_1500/uniss --direction <d> --window 60 \
  --output $O/si_v4/speech/cvss_<base|s0>/cvss_<d> --text-policy file \
  --blocks-file $O/si_v4/cvss_off_<base|s0>/blocks_<d>_w60<后缀>.jsonl \
  --items-file data/cvss_t/si_items_v1/items_<d>.jsonl --speed-policy block --history-ban 8 --gpu-mem 0.25 \
  --shard <k> --num-shards 2
```

然后 `speech_only.py`、`asr_transcribe --batch-size 16`，再算 A.PCP 和 SIM-O（8.5 节）。`reports/uniss_si_v4/run_cvss_table1.sh` 把适配器这一行的合成、ASR、指标串在一起，但它写死了卡号并调用作者机器上的占卡脚本，要改过才能用。

### 7.10 Thinker 每次读入的计算时间（正文里的 57–59 / 72–76 / 132–136 / 107–135 ms）

出处：作者会话命令历史（2026-10-25）。`CA` = `O/v2_ca_latency`；每个系统取一个文本文件，只计前 100 句：

```bash
CUDA_VISIBLE_DEVICES=$GPU0 <环境变量> $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_ca_latency time \
  --blocks <blocks 文件> --direction <d> <kind 参数> --limit 100 --out $CA/<名字>_<d>_w<w>.timing.jsonl
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_ca_latency score \
  --timing $CA/<名字>_<d>_w<w>.timing.jsonl --run <对应的语音 run> --out $CA/<名字>_<d>_w<w>.score.json
```

`<kind 参数>`：LA2 用 `--kind greedy`（1 s 窗口）；TTB 用 `--kind head --head H --tau 0.5 --virtual-ms 500`（1 s）；QABC_Δ 和 QABC 用 `--kind selfwait --thinker M0 --wait-bias 1`（1 s）；Vote 用 `--kind vote --n 8`（0.5 s）。单卡，`--gpu-mem` 默认 0.85。`score` 之前要先对那个语音 run 跑 `si_extra_metrics --run <run> --gpu $GPU0`。结果是 10 个 `*.score.json`，连同 10 个 `*.timing.jsonl` 在 HF bundle `qabc/decode_outputs` 的 `O/v2_ca_latency/` 里（`time` 一步要 GPU，`score` 一步只读文件）。

### 7.11 外部基线

外部基线都在 RealSI 上跑（Qwen3-Omni 自带 Talker 的那一行在 CVSS-T 上），打分用和我们自己系统相同的流程（第 8 节）。每个基线的脚本目录里都有带机器专用逻辑的启动脚本；下面给出的是其中“每个作业实际执行的命令”，可以脱离那些启动脚本单独运行。

**SeamlessStreaming**（`SB/seamless/`，12 个入库文件）：

```bash
bash experiments/s2st_baselines_v1/seamless/install_env.sh       # 建 Python 3.11 的 venv，装 torch 2.2.2、fairseq2 0.2.1、seamless_communication
# 运行点：experiments/s2st_baselines_v1/seamless/grid_v1.json（每个方向 8 个点：
#   t{0.1,0.3,0.5,0.7,0.9}_w192_c50 和 t{0.1,0.3,0.5}_w32_c25，fp32）
source experiments/s2st_baselines_v1/seamless/env.sh
CUDA_VISIBLE_DEVICES=<卡> $PYS experiments/s2st_baselines_v1/seamless/run_seamless.py --direction <d> \
  --decision-threshold <τ> --min-starting-wait-w2vbert <W> --min-unit-chunk-size <C> --dtype fp32 \
  --out eval_outputs/s2st_baselines_v1/seamless/realsi/<tag>/realsi_<d> --shard <k> --num-shards <N> --resume
# 打分（rd = 上面的输出目录）：
$PYE experiments/s2st_baselines_v1/seamless/score_seamless.py <rd> && $PYE reports/uniss_si_v4/speech_only.py <rd> \
  && CUDA_VISIBLE_DEVICES=<卡> $PYE -m evaluation.asr_transcribe --input <rd>/results_speechonly.jsonl \
       --output <rd>/asr_speech.jsonl --device cuda:0 --batch-size 4 --resume \
  && $PYE experiments/s2st_baselines_v1/seamless/score_seamless.py <rd> --require-asr --out paper/baselines_results/seamless/<tag>_<d>.json
PYTHONPATH=. $PYE experiments/s2st_baselines_v1/seamless/summarize_seamless.py --grid experiments/s2st_baselines_v1/seamless/grid_v1.json
```

出处：`SB/seamless/realsi_queue.py` 的 `cmd()` 和作者会话命令历史。作者实际是用 `USE_TRAIN=1 bash experiments/s2st_baselines_v1/seamless/start_realsi.sh` 启动队列的，那个队列带作者机器专用的让卡逻辑。运行点网格是在 spontaneous dev 的前 60 句上校准的（`pilot_dev.sh`），不是在测试集上。解码是确定性的，每个点跑一次。

**X-Translator**（`experiments/baselines_xtranslator_v1/`，15 个入库文件）：

1. 环境和权重：安装脚本 `install_venv.sh`、`install_deepfilter.sh`、`download_weights.sh` 没有入库（12.1）。
2. 句子表（出处：作者会话命令历史）：用 `si_infer.realsi_items(d)` 把 RealSI 的句子写成 `eval_outputs/baselines_xtranslator_v1/items_{en2zh,zh2en}.jsonl`（每行 `json.dumps(x, ensure_ascii=False)`）。
3. 起服务（MT、流式 ASR、X-Voice 各一个或多个；出处：作者会话命令历史）：

   ```bash
   cd experiments/baselines_xtranslator_v1 && TAG=c3d CARD=3 MT=1 MT_PORT=18100 MT_KV=3G NASR=2 ASR_BASE=18001 ASR_KV=1536M \
     NTTS=2 TTS_BASE=18201 bash start_servers.sh
   ```

4. 四个运行点（`make_config.py`）：`xt-default`；`xt-c1280`（`paraformer_chunk_size 1280`）；`xt-c5120`（5120）；`xt-a1.6`（ASR 服务用 `ASR_CHUNK=1.6` 另起一组）。
5. 跑和打分：`QUEUE="xt-default:en2zh xt-default:zh2en ..." bash run_queue.sh`（内部对每个点执行 `run_point.sh` → `xt_realsi.py --direction --items ... --config <cfg> --point --out --shard --num-shards`）；打分 `POINT=<点> DIR=<d> CARD=<卡> bash score_run.sh`（`score_xt.py` → `speech_only.py` → `asr_transcribe` → `score_xt.py <rd> --require-asr --out paper/baselines_results/xtranslator/<点>_<d>.json`）；汇总 `PYTHONPATH=. $PYE experiments/baselines_xtranslator_v1/summarize_xt.py`。

当时中途有多次服务重启和队列改派，属于手工操作。X-Voice 的采样没有固定种子，每个点只跑了一次，所以 ASR-BLEU 不能逐位重现。

**Hy-SimulMT（文本）+ Qwen3-TTS（语音）**：

```bash
# (1) 起 Hy-SimulMT 服务（experiments/baselines_hysimulmt_v1/serve_hy.sh；vLLM 0.31，bf16，--max-model-len 16384）
GPU=4 PORT=18814 UTIL=0.55 bash experiments/baselines_hysimulmt_v1/serve_hy.sh
# (2) 文本：两个运行点 hy-std-w4、hy-sc-w4 × 两个方向，四个进程并行
URL=http://127.0.0.1:18814/v1 bash experiments/baselines_hysimulmt_v1/run_thinker.sh
#     → eval_outputs/baselines_hysimulmt_v1/thinker/<点>/...（文本块的入库副本：reports/s2st_baselines_v1/hysimulmt_results/blocks_*.jsonl）
# (3) 语音：Qwen3-TTS，三个种子
PYTHONPATH=. $J/venvs/tts_schemes/bin/python experiments/baselines_hysimulmt_qwen3tts_v1/make_jobs.py --batch 32 --root a1
CARDS="4 5 6 7" PER_CARD=3 bash experiments/baselines_hysimulmt_qwen3tts_v1/start_workers.sh
PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 $J/venvs/tts_schemes/bin/python \
  experiments/baselines_hysimulmt_qwen3tts_v1/assemble.py pipeline --asr-cards 4 5 6 7
# (4) 打分
PYTHONPATH=. $PYQ experiments/baselines_hysimulmt_qwen3tts_v1/score.py --out paper/baselines_results/hysimulmt_qwen3tts
```

出处：作者会话命令历史和各脚本。要点：(a) 起服务前要把下载的模型目录按 SimulInfer 的要求“暂存”一遍（建一个新目录，权重做符号链接、其余文件复制，再调用 `simulinfer.prepare_model.prepare`）。这段代码 2026-12-21 从作者 2026-11-12 的会话记录里找回，原样存为 `docs/reproduce/artifacts/qabc/recovered/stage_hysimulmt_model.sh`（只把写死的路径改成变量）：`J=$J bash docs/reproduce/artifacts/qabc/recovered/stage_hysimulmt_model.sh`，默认读 `$J/models/Hy-SimulMT-30B-A3B`，写 `$J/models/Hy-SimulMT-30B-A3B_simulinfer0518`；(b) `start_workers.sh` 会杀掉作者机器上的占卡进程，要删掉这段；(c) Qwen3-TTS 的设置在 `tts_worker.py`：只用说话人向量克隆（参考音是源语音截到第一次提交为止、至少 1 s），采样温度 0.9、top_k 50、重复惩罚 1.05，每批的种子 = 基数（种子 0：20261112；种子 1：1,000,000；种子 2：2,000,000）+ 批次序号；(d) 当时有部分批次失败，用 `repair_a1.py [--apply]` 修复后重跑了两轮，种子按批次序号设，所以重跑能否逐位重现没有验证；(e) `score.py` 还会读 `paper/baselines_results/hysimulmt`（克隆里没有，要从 `reports/s2st_baselines_v1/hysimulmt_results/` 拷过去）。

**Qwen3-Omni 自带 Talker（CVSS-T，`tab:cvss` 的“own Talker”行）**（出处：作者会话命令历史和脚本）：

```bash
ENGINES="5:4 7:4 6:6" bash experiments/s2st_baselines_v1/start_qwen3omni_native.sh   # 6 个分片；"a:b" 是两卡引擎，"a:a" 是单卡引擎
GPU=7 bash experiments/s2st_baselines_v1/score_qwen3omni_native.sh                    # speech_only → asr_transcribe → cvss_table1_metrics → summary.json
```

每个工作进程执行 `python -m experiments.s2st_baselines_v1.qwen3omni_native_cvss --out <OUT> --shard <k> --num-shards 6 --deploy-config <yaml>`。生成设置（`qwen3omni_native_cvss.py`）：说话人 `ethan`，Thinker 温度 0、最多 256 个 token、种子 20261020；Talker 温度 0.9、top_k 50、重复惩罚 1.05。当时有两个分片失败后手工改名重跑。输出 `eval_outputs/s2st_baselines_v1/qwen3omni_native_cvss/summary.json` 现在只在作者的备份存储里。

**把我们的文本块交给 Qwen3-Omni 自带 Talker 朗读（`tab:omnitalker`）**（`SB/qabc_omnitalker/`，9 个入库文件；出处：作者会话命令历史）：

```bash
D=experiments/s2st_baselines_v1/qabc_omnitalker
python3 $D/make_jobs.py realsi                                   # 3 个种子 × 8 个点 = 24 个分片
ENGINES="<Thinker 卡>:<Talker 卡>" ROOT=eval_outputs/s2st_baselines_v1/qabc_omnitalker_realsi bash $D/start_engines.sh   # 可给多个引擎；两个卡号相同就是单卡
PYTHONPATH=. $PYE $D/assemble.py finish --max-live 2             # 组装波形并做 ASR
PYTHONPATH=. $PYE $D/score.py all    --out paper/baselines_results/qabc_omnitalker
PYTHONPATH=. $PYE $D/score.py blocks --out paper/baselines_results/qabc_omnitalker
```

8 个点（`common.py`）：En→Zh m1 = `swb-q-bm1` 0.5 s，m2 = `swb-q-b1` 0.5 s，m3 = `swb-q-b1` 1 s，m4 = `swb-q-b1` 2 s；Zh→En m1 = `swb-q-bm1-zh` 0.5 s，m2 = `swb-q-b0-zh` 1 s，m3 = `swb-q-b1-zh` 1 s，m4 = `swb-q-b1-zh` 2 s。种子 20261020 + {0,1,2}。输入是 7.4 节早期目录 `E` 里已有的 QABC run，所以要先复现主实验。作者实际是通过 `auto_launch.sh` 启动的（依赖作者机器上的锁文件，并要手写一个 `GO` 文件）；`start_engines.sh` 也会杀占卡进程。

**只引用、没有运行的系统**：SimulS2ST-Omni 和 LiveInterpret 的曲线点、`tab:cvss` 里带 † 和 ‡ 的行，都是从对方论文里抄的或从图上读的数字，数据文件是 `paper/bayes_simul_s2st_v19/data/realsi_*_Omni.dat`、`realsi_*_LiveInterpret.dat`、`acl_omni_*.dat` 和 `reports/uniss_si_v4/scratch_inputs_v7/omni_acl6060_points.json`。

---

## 8. 打分与统计

### 8.1 只对语音段做 ASR

Talker 的输出放在一条带静音的时间线上；直接对时间线做 ASR 时，识别器会在静音处“幻听”出字。所以先把每句的语音段单独取出来，再识别：

```bash
$PYE reports/uniss_si_v4/speech_only.py <run>/realsi_<d>          # results.jsonl → results_speechonly.jsonl（audio_path 换成 speech_path）
CUDA_VISIBLE_DEVICES=<卡> PYTHONPATH=. $PYE -m evaluation.asr_transcribe \
  --input <run>/realsi_<d>/results_speechonly.jsonl --output <run>/realsi_<d>/asr_speech.jsonl --device cuda:0 --batch-size 4
```

出处：`reports/uniss_si_v4/speech_only.py`、`make_speech_jobs.py`。`asr_transcribe.py` 按目标语言选识别器：英文用 Whisper-large-v3（`openai/whisper-large-v3`，transformers 的 pipeline，fp16），中文用 Paraformer-zh（funasr 的 `AutoModel`，`iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`）。早期运行用 `--batch-size 16`，CVSS-T 也用 16；批大小会不会改变 Whisper 的个别转写没有验证。

### 8.2 BLEU 与 ASR-BLEU

统一用 `evaluation/text_metrics.py` 的 `corpus_bleu(hypotheses, references, language=...)`：先做归一化（NFKC、去标点、中文用 OpenCC 转简体），再调 `sacrebleu.corpus_bleu`，中文 `tokenize="zh"`，英文 `tokenize="13a"`。ASR-BLEU 是 ASR 转写对参考译文的 BLEU；Text-BLEU（或“committed-text BLEU”）是提交的文本对参考译文的 BLEU。RealSI 的参考是数据集自带的译文；dev 的参考是 UniST 的译文；ACL 60/60 的参考是数据集的人工译文。

### 8.3 延迟

- **segment LAAL（RealSI 语音）**：`U/evaluation/si_metrics.py` 的 `laal(delays, src_ms, ref_len)`。每个目标单位（中文一个字、英文一个词）的延迟取它所在语音块的起播时刻 `start_ms`（所以包含在播放队列里排队的时间）；`rate = src_ms / max(len(delays), ref_len, 1)`；对第 i 个单位累加 `d_i − i·rate`，直到第一个 `d_i ≥ src_ms` 为止，取平均。不计计算时间。
- **文本 LAAL（commit time）**：同一个公式，但每个单位的延迟取它所在文本块的提交时刻 `write_ms`（`si_text_eval.py`、`V11S/endpoints.py` 的 `text_run`）。
- **StreamLAAL（ACL 60/60）**：`U/evaluation/si_streamlaal.py`。把整场报告的输出（每个单位带它在整场时钟上的提交时刻）用最小编辑距离对齐重新切到参考句上（和 mwerSegmenter 的做法一样），每个参考句在自己的时钟上算 BLEU 和 LAAL，StreamLAAL 是各参考句的平均。命令见 7.5 节（`si_streamlaal score ... --dump <out>/seg`）；`--dump` 写出每个 blocks 文件的逐参考句结果 `*.seg.json`，后面的统计都读它。
- **word-level LAAL（正文里的 1.13/1.77/2.25 对 1.00/1.67/2.17）**：前一组是我们的 segment LAAL（内部名 D1），后一组是 SimulEval 的逐词 LAAL（内部名 D0w：每个输出单位按它所在块的发出时刻计时）。数字写死在 `SB/fill_paper_v12.py` 的 `QABC_REF`，注释指向 `eval_outputs/mist_w3po_v1/speech_laal_v1/analysis_20261112`（脚本 `laal_defs.py`、测试 `test_laal_defs.py`，D0 的实现逐位对上 SimulEval 1.1.4 的 `LAALScorer.compute`）和说明文档 `reports/mist_w3po_v1/laal_definitions_compare_v1.zh-CN.md`（入库，第 4、8 节）。脚本、测试和单说话人部分的输出（`laal_defs_v1/{single_runs.json,single_d0_chunks.json,summary.json}`）虽然在 `eval_outputs/` 下，但已经用 `git add -f` 入库；多说话人部分的输出没有入库。复现命令（出处：该文档第 8 节）：`$PYQ $D/test_laal_defs.py`；`$PYQ $D/laal_defs.py --out-dir <新目录> --jobs 16`（`D` 是上面的目录）。它读论文的 RealSI 语音 run（按 `collect_results.py` 的 `realsi_points` 选），也读 MIST 的输出；单说话人部分只需要本论文的 run。

### 8.4 预先规定的终点 E1、E2 和自助法区间

定义在 `V11S/endpoints.py`（未入库，12.1）：

- 一个系统是若干运行点（每个读入窗口一个点）；一个点是若干 run（talker 种子）。点的分数 = 各 run 的语料级 BLEU 的平均和平均 LAAL 的平均。
- 曲线 = 这些点的上包络（按延迟从小到大，只保留比所有更低延迟的点都好的点），包络点之间线性插值。
- **E1** = 在两条曲线都覆盖、且不超过 3.0 s 的延迟范围内，以 0.05 s 为步长取点，BLEU(我们) − BLEU(LA2) 的平均。
- **E2** = 对 LA2 包络上 3.0 s 以内的每个点 q，算 LAAL_LA2(q) − LAAL_我们(q)，其中 LAAL_我们(q) 是我们的曲线第一次达到质量 q 的延迟（起点就高于 q 时取第一个点；永远达不到时记 −(3.0 − LAAL_LA2(q))），取平均。
- 区间：对句子（ACL 上是参考句）有放回重采样 1000 次，每次对所有系统的所有 run 用同一组抽样，重新算每个点、每条曲线和终点；随机种子 `seed=20261029`（`endpoints(systems, ours, base, B=1000, seed=20261029)`）。

论文不报告 p 值，只报告 95% 区间。

对应的脚本和输出（都在 `paper/bayes_simul_s2st_v11/` 下；用法行抄自各脚本的文档字符串，文档字符串里的版本号是脚本最初所在的目录，v11 目录里是同一份脚本的最新拷贝）：

| 内容 | 命令 | 输出 |
|---|---|---|
| RealSI 语音，s0 对 LA2（`tab:primary` 的 seed 0 行） | `PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/realsi_speech.py` | `generated/realsi_speech.json` |
| RealSI 文本 | `PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/realsi_text.py` | `generated/realsi_text.json` |
| ACL，s0 对 LA2，三种取窗口的方式（`tab:primary` 的 ACL seed 0 行取 `mixed`） | `PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/acl_sensitivity.py` | `generated/acl_sensitivity.json` |
| 五个适配器种子（`tab:primary` 的 5 seeds 行） | `PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/v10_seeds.py`（调用 `v10_stats.multi_seed(..., B=1000, seed=20261031)`） | `generated/v10_seeds.json` |
| 去掉一场讲话、换延迟网格（`tab:v10-robust`） | `PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/v10_cluster.py` | `generated/v10_cluster.json` |
| 三条时间轴（`tab:timeaxes`） | `v10_decomp.py`（用法行没有在文档字符串里给出） | `generated/v10_decomp.json` |
| “LA2 用适配后的 Thinker”语音对照（`tab:adapted-la2`） | `PYTHONPATH=. python reports/qabc_v19/la2bw_endpoints.py` | `reports/qabc_v19/la2bw_endpoints.json`（入库） |

五种子的统计是两层自助法：有放回地抽适配器种子，再有放回地抽句子（对所有系统、种子、talker run 用同一组抽样），统计量是被抽到的种子的平均。`v10_seeds.py` 的文档字符串写明：五种子比较里每个适配器种子（包括 s0）只用 talker 种子 0 和 1，LA2 用三个（12.6）。

### 8.5 其他统计

**按延迟预算比较（`tab:range`）。** RealSI 用 `si_budget_bootstrap`：一个“族”是一个策略的全部运行点；对预算 x，族的分数是 segment LAAL ≤ x 的点里（talker 种子平均后）最高的 ASR-BLEU，不插值；句子有放回重采样（默认 `--seed 0`），报告和参照族的差及 95% 区间。出处：作者会话命令历史（2026-10-24/25，临时脚本 `p62_fixed.sh`、`p67_lowlat.sh`）。`E` 是 7.4 节的早期语音目录：

```bash
LA="$E/system_la2_m*,$E/system_la2-seed*_m*,$E/system_la2-r_m*,$E/system_la2-zh*_m*"
HD="$E/system_vr-t0.5*_m*,$E/system_vr-w0.75-t0.5*_m*"; Q="$E/system_swb-q-b1*_m*"; P="$E/system_op4b-b1*_m*"
# 预算 2–3 s（论文“Budgets 2–3 s”一栏取 --summary 2.0,3.0）
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_budget_bootstrap --direction <d> --ref LA2 \
  --family "LA2=$LA" --family "Head(t0.5,b4)=$HD" --family "4b+scheme1(b1)=$Q" --family "4b(b1)=$P" --family "Head+4b+scheme1=$HD,$Q" \
  --budgets <en2zh: 1.98,2.25,2.46,2.75,2.98,3.48,4.04,4.5 | zh2en: 1.92,2.25,2.4,2.75,2.98,3.62,4.24,4.5> \
  --summary 2.0,3.0 --summary 3.0,5.0 > p62final_fixed_<d>.jsonl
# 预算 2 s 以下
... 同样的族 ... --budgets <en2zh: 1.6,1.7,1.8,1.9,2.0 | zh2en: 1.8,1.9,2.0> --summary <en2zh: 1.6,2.0 | zh2en: 1.8,2.0> > p67_lowlat_<d>.jsonl
```

族名是内部名：`Head(t0.5,b4)` = TTB，`4b(b1)` = QABC_Δ，`4b+scheme1(b1)` = QABC。ACL 用 `si_streamlaal compare`（对参考句重采样）：

```bash
S=$O/acl6060_dev_v1/seg
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_streamlaal compare --refs data/acl6060_dev_v1/refs.jsonl --ref LA2 \
  --family "LA2=<窗口 0.5、0.75、1、1.5、2、3、4、6 的 LA2 seg 文件，逗号分隔>" \
  --family "Head(t0.5)=$S/blocks_en2zh_w*_headhead_cons_allt0.5a4vr500_look3.seg.json" \
  --family "4b(b1)=$S/blocks_en2zh_w*_swop1b1.seg.json" --family "4b+scheme1(b1)=$S/blocks_en2zh_w*_swop1b1q0.191.seg.json" \
  --family "4b+scheme1(all b)=$S/blocks_en2zh_w*_swop1b?q0.191.seg.json" --family "AllBayes=..." \
  --budgets 1.25,1.5,1.7,1.9,2.2,2.5,2.9,3.3 --summary 1.7,2.0 --summary 2.0,3.0 --summary 3.0,3.5 > p64_compare2.jsonl
```

（`AllBayes` 族的定义在历史记录里被截断，没有恢复；论文不用这一族。）这些输出文件入库在 `reports/uniss_si_v4/scratch_inputs_v7/`：`p62final_fixed_{d}.jsonl`、`p67_lowlat_{d}.jsonl`、`p64_compare2.jsonl`。所以 `tab:range` 是在**早期的 7 个窗口**上算的，不是 15 个窗口。

**同设置成对比较（`tab:queue`）。** `si_paired_bootstrap`（Koehn 2004；默认 `--seed 0`）：两个系统各三个 talker 种子，句子有放回重采样，比较种子平均的 ASR-BLEU。出处：作者会话命令历史：

```bash
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_paired_bootstrap \
  --a $E/system_op4b-b<b>[-zh]_m<w>/realsi_<d>   --a $E/system_op4b-b<b>[-zh]-seed1_m<w>/realsi_<d>   --a $E/system_op4b-b<b>[-zh]-seed2_m<w>/realsi_<d> \
  --b $E/system_swb-q-b<b>[-zh]_m<w>/realsi_<d>  --b $E/system_swb-q-b<b>[-zh]-seed1_m<w>/realsi_<d>  --b $E/system_swb-q-b<b>[-zh]-seed2_m<w>/realsi_<d>
```

对 (w, b) ∈ {(0.5, −1), (0.5, 0), (0.5, 1), (1, 0), (1, 1)}、两个方向各一次（b = −1 的 En→Zh 用的是重跑的目录 `op4b-bm1-seed1`、`op4b-bm1-r2`、`op4b-bm1-seed2r2`）。当时的三个输出日志已经丢失，解析后的数值只留在未入库的 `paper/bayes_simul_s2st_v11/generated/results.json` 的 `tests.paired_scheme1` 里（12.3）。

**延迟档（`tab:realsi-main`）。** 规则：每个方向、每个预算，取 segment LAAL（ACL 上是 StreamLAAL）不超过预算的点里 ASR-BLEU（ACL 上是 BLEU）最高的那个；没有点就写“--”。外部基线的档位由各自的 `summarize_*.py` 和 `fill_paper_v13.py` 按这条规则算。我们自己系统的行见第 9 节的说明。

**CVSS-T 的 A.PCP 和 SIM-O（`tab:cvss`）。**

```bash
PYTHONPATH=. $PYE reports/uniss_si_v4/cvss_table1_metrics.py <语音 run 目录> <输出目录> <卡号>
```

出处：脚本的文档字符串。A.PCP：AutoPCP-multilingual-v2，在 wav2vec2-large-xlsr-53 第 9 层特征上，对称化（`evaluation.autopcp_metrics ... --pick-layer 9 --symmetrize`），源语音对输出语音。SIM-O：输出语音和配对的真实目标语音之间的说话人余弦相似度，用的是 `wavlm-base-plus-sv`，不是被引用论文用的 WavLM-Large，所以和引用的数字不在同一个刻度上，论文里放在括号里。汇总成表由 `V11S/cvss_table.py` 做（→ `generated/cvss_table.json`、`tab_cvss.tex`）。

**后验校准（`tab:v10-calib`）。** `V11S/v10_calib.py <tag> <dump 目录> [--glob 'blocks_*_qrp5*'] [--frozen <冻结标签目录>]`（用法出自文档字符串；当时实际的两次调用的参数没有保存）：对 7.7 节的转储，算 ρ(u) = 1 − h(u) 对“第 u+1 个单位留存”的 NLL、ECE（15 个等宽分箱）等。输出 `generated/v10_calib_dev.json`、`v10_calib_realsi.json`。正文的“目标偏移”数字：标签不一致率 0.2183/0.1596 在 `v10_calib_dev.json` 的 `label_disagreement`；平均偏移 1.490/0.725 个单位在 `generated/v11_offline.json`（`V11S/v11_offline.py` 的 `m5()`）。

**`tab:calib`（测试时后验的校准）。** 出处：作者会话命令历史（2026-10-23，临时脚本 `p38_prior_fit.sh`）：

```bash
D=data/si_bayes_lr_v1; H=data/unist_simul_thinker_v1/p1/heads
PYTHONPATH=. $PYQ -m experiments.uniss_qwen3_omni_v1.evaluation.si_bayes_lr prep \
  --dumps "$D/dump_*/dumps/*.jsonl,data/si_belief_v1/shard_*/dumps/*.jsonl" --out $D/rows_v1.npz
CUDA_VISIBLE_DEVICES=0,1,2,3 RUN_ID=prior_oracle_noagree_v1_20261023T131754Z ROWS=$D/rows_v1.npz LABEL=final NPROC=4 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_commit_head.sh
PYTHONPATH=. $PYQ -m experiments.uniss_qwen3_omni_v1.evaluation.si_bayes_lr fit --rows $D/rows_v1.npz \
  --head $H/prior_oracle_noagree_v1_20261023T131754Z.pt --old-head $H/head_cons_all.pt --out $D/table_v1.json
```

表的三行对应 `table_v1.json` 的 `eval` 字段里的 `old_beta4`、`prior_only`、`post_fit`。表里的数字是手工写进 tex 的。原先以为这一步的输出全部丢失；2026-12-21 从 S3 上的项目副本找回了滚动采样转储、`rows_v1.npz`、`table_v1.json`（bundle `qabc/calib_inputs`）和先验网络的 Megatron 存档（模型 `qabc/calib_prior_head/`），可以从 `export_commit_head.py` 那一步起在 CPU 上重算并逐项核对（R.4 的 `tab:calib` 条，实测和原件一致）。

**文本侧汇总（`tab:oracle`、`tab:ablation` 的来源）。**

```bash
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_text_eval --dir <文本目录> > <目录名>.txt
```

每个早期文本目录的汇总入库在 `reports/uniss_si_v4/scratch_inputs_v7/p70_text/*.txt`。ACL 的逐文件分数入库在 `scratch_inputs_v7/p64_scores.jsonl`。

### 8.6 分析脚本的运行顺序

`V11S` 下的脚本之间有依赖。按文档字符串，顺序是：

```bash
cd $R
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/collect_results.py    # → generated/results.json、data/*.dat（要读三个已丢失的日志，见 12.3）
python paper/bayes_simul_s2st_v11/scripts/make_tables.py                     # results.json → tab_realsi_main、tab_acl_main、tab_appendix_* 等
python paper/bayes_simul_s2st_v11/scripts/v2_extras.py                       # 文本侧表、消融、计算时间、速率
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/offline.py
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/realsi_text.py
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/realsi_speech.py
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/select_seed.py        # 用 dev 选延迟档表的适配器种子
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/c1_points.py
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/acl_sensitivity.py
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/v10_seeds.py
PYTHONPATH=. python paper/bayes_simul_s2st_v11/scripts/v10_cluster.py
# 然后是出表的脚本：v5_extras.py、v6_extras.py、v7_extras.py、tiers.py、cvss_table.py、v10_tables.py、v11_tables.py
```

每一行的用法都出自对应脚本的文档字符串（把其中的版本号换成 v11）；`make_tables.py`、出表脚本的调用行文档字符串里没有给全，按 `python <脚本>` 写出（`python` 是 `uniss-eval` 的；那个环境没有 `python3`，见 R.4 第 1 步）。这个整体顺序是按脚本之间读写的文件推出来的，作者没有留下一条龙的驱动脚本（12.2）。`c1_points.py` 和 `realsi_speech_v4count.py` 还导入 `paper/bayes_simul_s2st_v4/scripts/` 里的模块。上面的顺序有一处和读写关系不符：`acl_sensitivity.py` 读 `generated/v7_extras.json`，应放在 `v7_extras.py` 之后（否则读到的是旧文件）。按依赖排好的完整顺序、两个丢失日志的补法和 `realsi_text_c1.json` 的生成，见 R.4 第 3–4 步；那里的命令用发布的解码输出就能跑，不需要 GPU。

---

## 9. 表和图 → 脚本 → 结果文件

v19 没有自己的 `scripts/` 目录。它的表有三种来源：(A) 由 `V11S` 的脚本生成到旧版本目录、再逐版拷贝到 v19 的 `generated/`；(B) 由 `SB/fill_paper_v1*.py` 从 (A) 的表和外部基线结果生成；(C) 在 v18/v19 里手工写的 `tables/*.tex` 和附录里的表，数字是从 (A)(B) 的表里抄的。**没有任何入库脚本写 v19 目录。** 所以“重新生成 v19 的表”目前做不到一键完成；能做的是重新算出下面“结果文件”一列里的数，再和 tex 里的数字核对。逐个编译进 PDF 的文件、写它的脚本、重跑命令和 2026-12-20 干净克隆里的核对结果见 9.1 节。

路径约定：`G11` = `paper/bayes_simul_s2st_v11/generated`（未入库）；`SI7` = `reports/uniss_si_v4/scratch_inputs_v7`（入库）；`P19` = `paper/bayes_simul_s2st_v19`。

| v19 里的表/图（标签；文件） | 内容 | 产生数字的脚本 | 结果文件 | tex 怎么来的 |
|---|---|---|---|---|
| `fig:curves`；`P19/figures/curves.tex` + `P19/data/*.dat` | RealSI 和 ACL 的质量–延迟曲线 | 我们的系统：`V11S/collect_results.py`（写 `data/realsi_<d>_{LA2,AmortRisk,AmortRisk-b0,AmortRisk-bm1}.dat`、`acl_{LA2,Amort,AmortRisk,Head}.dat`）。外部基线：`SB/fill_paper_v12.py`（SeamlessStreaming，以及引用的 Omni、LiveInterpret）、`fill_paper_v13.py`（XTranslator、HySimulMTQwen3TTS） | `G11/results.json`；`paper/baselines_results/*/…json`；引用点 `SI7/omni_acl6060_points.json` | `.dat` 逐版拷贝；图的 tex 手工改过 |
| `fig:queue`；`P19/figures/queue_effect.tex` | 队列阈值的增益 | 同 `tab:queue`、`tab:rate` | 同下 | 数字手工写在 tex 里 |
| `tab:cvss`；`P19/tables/offline_full.tex` | CVSS-T 离线 | “Ours”两行：7.9 节 + `cvss_table1_metrics.py` + `V11S/cvss_table.py`；“own Talker”行：7.11 节 + `fill_paper_v12.py`；其余行引用 | `G11/cvss_table.json`；`O/si_v4/cvss_table1/<m>_<d>/`；`eval_outputs/s2st_baselines_v1/qwen3omni_native_cvss/summary.json` | 手写（v18），数字来自 `generated/tab_cvss.tex` |
| `tab:realsi-main`；`P19/tables/tiers.tex` | 延迟档 | 外部基线三行：各基线的 `summarize_*.py`/`score.py` + `fill_paper_v13.py`。LA2、Hold-n、QABC 行：`V11S/collect_results.py` → `V11S/make_tables.py`（`tab_realsi_main.tex`：RealSI，三个 talker 种子平均；`tab_acl_main.tex`：ACL）→ `SB/fill_paper_v17_body.py`（`body_tiers.tex`）。QABC 的 RealSI 八个数等于 `reports/s2st_baselines_v1/qabc_omnitalker_results/summary.json` 里“论文 Talker”一侧的数（7.11 节列的那 8 个 s0 运行点） | `G11/results.json`；`reports/s2st_baselines_v1/*_results/` | 手写（v18），数字和 `P19/generated/body_tiers.tex`、`tab_realsi_main.tex`、`tab_acl_main.tex` 一致 |
| `tab:primary`；`P19/tables/primary.tex` | 主比较 E1/E2 | seed 0：`V11S/realsi_speech.py`（RealSI）、`V11S/acl_sensitivity.py` 的 `mixed`（ACL）；5 seeds：`V11S/v10_seeds.py` | `G11/realsi_speech.json`（键 `A0`）、`G11/acl_sensitivity.json`、`G11/v10_seeds.json`（键 `C1`） | 手写（v19） |
| `tab:range`；`P19/tables/range.tex` | 按预算的平均增益 | 8.5 节的 `si_budget_bootstrap`、`si_streamlaal compare`；汇总 `V11S/collect_results.py` → `V11S/v5_extras.py` → `SB/fill_paper_v17_body.py` | `SI7/p62final_fixed_{d}.jsonl`、`SI7/p67_lowlat_{d}.jsonl`、`SI7/p64_compare2.jsonl`；`G11/results.json` | 手写（v18），数字来自 `generated/body_range.tex` |
| `tab:adapted-la2`；`P19/tables/adapted_la2.tex` | LA2 用适配后的 Thinker | 7.6 节；`reports/qabc_v19/la2bw_endpoints.py` | `reports/qabc_v19/la2bw_endpoints.json`（`QABC_vs_LA2bw`：+1.92/+0.41） | 手写（v19） |
| `tab:crossing`；`P19/generated/tab_crossing.tex` | 短视规则对全局最优 | 7.8 节；`V11S/v6_extras.py` 的 `crossing()` | `O/bayesrisk_v1/dev_collect2/dump/*.jsonl`；`G11/v6_extras.json` | 生成后在 v18 手工改过表题 |
| `tab:scope`；`P19/generated/app_scope.tex` | 方法适用范围（文字表） | 无实验 | — | 手写 |
| `tab:omnitalker`；`P19/generated/app_omnitalker.tex` | 换成 Qwen3-Omni 自带 Talker | 7.11 节；`SB/qabc_omnitalker/score.py`；`fill_paper_v13.py` | `reports/s2st_baselines_v1/qabc_omnitalker_results/summary.json` | 生成后在 v18 手工改过 |
| `tab:oracle`；`P19/sections/appendix_v18.tex` | oracle 提交 | 7.3、7.5 节的 oracle 和 LA2/QABC 文本运行；`si_text_eval`、`si_streamlaal score` | `SI7/p70_text/realsi_thinker_stream_v1.txt`、`..._swbayes_v1.txt`；`SI7/p64_scores.jsonl`；RealSI 的 oracle 行来自 `O/realsi_thinker_stream_bayeslr_v1`：这个目录在现在的磁盘和 S3 备份里都找不到，但它的 `si_text_eval` 汇总保存在作者的会话记录里（2026-10-23 14:29 UTC，P41 的输出；`w0.5_oraclecommit`：En→Zh 31.88 @ 1.63 s，Zh→En 24.42 @ 1.93 s，和表一致；9.1 节） | 手写。各格用的运行点：RealSI “Whole utterance” = LA2 的 6 s 窗口；oracle = 0.5 s 窗口；LA2 = 0.75 s 窗口；QABC = En→Zh `w0.5 b1`、Zh→En `w1 b0`；ACL：LA2 4 s 窗口（最佳点）、oracle 1 s、LA2 0.75 s、QABC `w1 b1` |
| `tab:calib`；`appendix_v18.tex` | 测试时后验的校准 | 8.5 节的 `si_bayes_lr` | `rows_v1.npz`、`table_v1.json` 已丢失；`si_bayes_lr fit` 打印的结果保存在作者的会话记录里（2026-10-23 13:19 UTC，P38 的输出，见 9.1 节） | 手写；和会话记录里的打印结果逐格一致，但不能重算 |
| `tab:v10-calib`；`P19/generated/app_calib.tex` | 策略自己的读入上的校准 | 7.7 节；`V11S/v10_calib.py` | `G11/v10_calib_dev.json`、`G11/v10_calib_realsi.json` | 由 `V11S/v10_tables.py` 的 `tab_v10_calib.tex` 在 v18 手工删减而来 |
| `tab:ablation`；`appendix_v18.tex` | 整句标签对共识标签 | 6.7、7.3 节；`si_text_eval`；`V11S/v2_extras.py` | `SI7/p70_text/realsi_thinker_stream_{sd1,sd2}.txt`、`..._thinker_op_v3_20261023T213631Z_i{200,400,600,800}.txt`、`..._full_..._iter200.txt`；`G11/v2_extras.json` | 手写，数字来自 `generated/body_ablation.tex`（`fill_paper_v17_body.py` 在这里算均值和标准差） |
| `tab:timeaxes`；`P19/generated/app_timeaxes.tex` | 三条时间轴上的 E1 | `V11S/v10_decomp.py`（语音、“听到时”的文本）、`V11S/realsi_text.py`（提交时的文本） | `G11/v10_decomp.json`、`G11/realsi_text.json`；`V11S/v11_offline.py` 的 `axes()` 把三条轴汇总进 `G11/v11_offline.json` 的 `axes`（表里的区间是其中的 `E1_ci`） | 由 `V11S/v11_tables.py` 的 `tab_v11_axes.tex` 在 v18 手工改写，区间从 `v11_offline.json` 抄 |
| `tab:queue`；`appendix_v18.tex` | QABC − QABC_Δ，同设置 | 8.5 节的 `si_paired_bootstrap`；`V11S/collect_results.py` → `V11S/v6_extras.py` | `G11/results.json` 的 `tests.paired_scheme1`（原始日志已丢） | 手写，数字来自 `generated/body_queue.tex` |
| `tab:rate`；`appendix_v18.tex` | 速率 r 的敏感性 | 7.3、7.4 节的 `v2r*` 运行；`V11S/v2_extras.py` | `G11/v2_extras.json` | 手写，数字和 `G11/tab_v2_rate.tex`（`V11S/v2_extras.py` 写）、`body_ablation.tex` 的速率两行一致。`generated/body_rate.tex` 没有生成脚本（`fill_paper_v1*_body.py` 都不写它），也不编译 |
| `tab:v10-robust`；`P19/generated/app_robust.tex` | 留一场讲话、换网格 | `V11S/v10_cluster.py` | `G11/v10_cluster.json` | 由 `V11S/v10_tables.py` 的 `tab_v10_robust.tex` 在 v18 手工删减而来 |
| `tab:train-hparams`、`tab:infer-hparams`、`alg:qabc`；`P19/sections/appendix_train.tex` | 超参表和算法框 | 无实验；数字来自启动脚本、TensorBoard 和日志 | 第 6、7 节 | 手写 |
| 补充材料 `P19/supplementary/{realsi,acl6060}_operating_points.csv` | 全部运行点 | `SB/export_v14_supplement.py`（从 v13 的 `tab_appendix_full`、`tab_appendix_acl` 转出） | `G11/results.json` | 逐版拷贝 |
| 补充材料 `P19/supplementary/external_systems_operating_points.csv` | 外部基线的运行点 | `SB/export_v16_supplement.py --force` | `reports/s2st_baselines_v1/*_results/`、`paper/baselines_results/seamless/` | 逐版拷贝 |

正文里不在表中的数字：

| 数字 | 来源 |
|---|---|
| Thinker 每次读入的时间 57–59 / 72–76 / 132–136 / 107–135 ms | 7.10 节；`O/v2_ca_latency/*.score.json`；`G11/v2_extras.json` |
| 目标偏移 21.8% / 16.0%，1.49 / 0.73 个单位 | 8.5 节；`G11/v10_calib_dev.json`、`G11/v11_offline.json` |
| dev 上选存档 44.1 对 43.5–43.7 | 6.6 节；`data/si_thinker_oracle_prefix_v1/dev_eval_thinker_op_v3_20261023T213631Z/choice.json` |
| 逐单位精确阈值的 dev 对照 −0.36 / −0.47 | 7.7 节；`V11S/v10_devgate.py` → `G11/v10_devgate.json`（规则 `seq` 的文本 E1：−0.362 / −0.473） |
| LA2 加队列门控 +0.01 / +0.07；LA2 用适配后的 Thinker 的文本对照 +2.01 / +0.17 | 7.3 节的 `la2qg`、`la2bw`；`paper/bayes_simul_s2st_v4/scripts/realsi_text.py` 的输出被手工拷贝成 `G11/realsi_text_c1.json`（`V11S/v6_extras.py` 第 292 行的说明）→ `V11S/v6_extras.py` |
| word-level LAAL 1.13/1.77/2.25 对 1.00/1.67/2.17 | 8.3 节：`eval_outputs/mist_w3po_v1/speech_laal_v1/analysis_20261112/laal_defs.py`（入库）→ `laal_defs_v1/single_runs.json` → 手工写进 `SB/fill_paper_v12.py` 的 `QABC_REF` |
| 五个种子的 E1 都为正 | `G11/v10_seeds.json` 的 `C1.*.per_seed` |

外部基线的填表命令（出处：作者会话命令历史和脚本的文档字符串）：

```bash
$PYV experiments/s2st_baselines_v1/fill_paper_v12.py                 # 写 paper/bayes_simul_s2st_v12_baselines
$PYV experiments/s2st_baselines_v1/fill_paper_v13.py && $PYV experiments/s2st_baselines_v1/check_paper_v13.py
$PYV experiments/s2st_baselines_v1/fill_paper_v14_body.py --force    # v15、v16、v17 同样
$PYV experiments/s2st_baselines_v1/export_v14_supplement.py
$PYV experiments/s2st_baselines_v1/export_v16_supplement.py --force
```

这些脚本读写的 `paper/bayes_simul_s2st_v12_baselines` … `v18` 目录现在都在 git 里，`eval_outputs/s2st_baselines_v1/paper_base_v12`、`paper_base_v13` 快照和 `qwen3omni_native_cvss/summary.json` 在补充文件里（R.1 第 2 步放回），`paper/baselines_results/` 在 git 里，所以可以从克隆重跑；2026-12-20 在干净克隆上重跑的结果是全部逐字节相同（9.1 节）。`check_paper_v13.py` 要读 v13 编译出的 `main.log`，先编译 v13 才能跑，它只是检查，不写文件。

### 9.1 生成文件的来源（编译进 PDF 的每个文件）

`main.tex` 实际读入的文件按编译日志定（tectonic 的 `main.log` 里每个打开的文件都有记录；`\iffalse`、注释掉的 `\input` 不会出现），清单见第 10 节。`generated/` 下其余 50 多个 `tab_*.tex`、`body_*.tex` 都不编译，不影响 PDF。下表逐个列出编译进 PDF 的、带实验数字的文件；“干净克隆”一列是 2026-12-20 在只有 git、补充文件和 HF bundle 的克隆里实跑的结果（路径缩写同第 9 节，`SB` = `experiments/s2st_baselines_v1`）。

| 编译的文件 | 谁写的 | 读什么 | 干净克隆 |
|---|---|---|---|
| `data/realsi_<d>_{LA2,AmortRisk,AmortRisk-b0,AmortRisk-bm1,Omni}.dat`、`data/acl_{LA2,AmortRisk}.dat`、`data/acl_omni_Omni_Talker_{beam4,greedy}.dat`（目录里另有不画的 `Head`、`Amort`） | `V11S/collect_results.py`（R.4 第 4 步），写进 `paper/bayes_simul_s2st_v11/data/` | `qabc/decode_outputs` 里的语音 run 和 ACL 分数；SimulS2ST-Omni 的引用数：RealSI 写死在脚本的 `OMNI_SENT`，ACL 读 `SI7/omni_acl6060_points.json` | 重算的 `.dat` 和 `P19/data/` 的逐字节相同（v19 的是逐版拷贝） |
| `data/realsi_<d>_{SeamlessStreaming,HySimulMT}.dat` | `SB/fill_paper_v12.py`，写进 `paper/bayes_simul_s2st_v12_baselines/data/` | `paper/baselines_results/{seamless,hysimulmt}/*.json` | 逐字节相同 |
| `data/realsi_<d>_{XTranslator,HySimulMTQwen3TTS}.dat` | `SB/fill_paper_v13.py`，写进 `paper/bayes_simul_s2st_v13_baselines/data/` | `paper/baselines_results/{xtranslator,hysimulmt_qwen3tts}/*.json` | 逐字节相同 |
| `data/realsi_<d>_LiveInterpret.dat` | 手写（各一个点） | 引用 SimulS2ST-Omni 论文（`he2026simuls2st`）报告的 29.09 @ 3.12 s、22.19 @ 3.79 s | 和 `tab:tiers` 表题里的引用数相同 |
| `figures/curves.tex` | `SB/fill_paper_v13.py` 写出 v13 的版本（重跑逐字节相同），之后在 v14–v18 手工改过样式、去掉 TTB、QABC_Δ、Hy-SimulMT + Talker 三条线、加箭头和表题 | 上面的 `.dat`；正文数字只有 LiveInterpret 的引用点 | 曲线数据全部可重算 |
| `figures/queue_effect.tex` | 手写，坐标写在 tex 里 | (a) `G11/tab_queue.tex`：y = 增益，误差棒 = 区间上下端减增益，x = QABC 的 segment LAAL ∓ 0.02 s；(b) `G11/tab_v2_rate.tex` 的增益 | 10 个点和 6 个速率点逐个和重算的两张表核对过，全部一致 |
| `figures/{motivation,pipeline,threshold}.tex` | 手写示意图 | 不含测量值（`threshold` 按式 (threshold) 画，`motivation` 的例子是示意的） | — |
| `generated/tab_crossing.tex` | `V11S/v6_extras.py` 的 `crossing()` | `O/bayesrisk_v1/dev_collect2/dump/*.jsonl` | 和重算的 `G11/tab_crossing.tex` 只差表题从表尾挪到表头（v18 手工），数字相同 |
| `generated/app_calib.tex` | 手写（v14，v18 改表题） | `G11/tab_v10_calib.tex` 的 NLL、ECE 两列（`V11S/v10_tables.py`，源 `v10_calib_{dev,realsi}.json`） | 8 个数全部一致 |
| `generated/app_timeaxes.tex` | 手写 | `G11/v11_offline.json` 的 `axes.<d>.{commit,content,speech}.{E1,E1_ci}` | 6 个 E1、12 个区间端点全部一致 |
| `generated/app_robust.tex` | 手写 | `G11/tab_v10_robust.tex`（`V11S/v10_cluster.py` → `v10_tables.py`） | 全部一致 |
| `generated/app_omnitalker.tex` | 手写，从 v13 的 `generated/tab_omnitalker.tex`（`SB/fill_paper_v13.py`）删列而来 | `paper/baselines_results/qabc_omnitalker/summary.json`；表题的 99.1–99.9% 是各点 JSON 的 `thinker_fidelity.per_seed.*.exact_share` | 16 个 ASR-BLEU±sd 全部一致；`tab_omnitalker.tex` 重跑逐字节相同 |
| `generated/app_scope.tex` | 手写文字表 | 无实验数字 | — |
| `tables/primary.tex` | 手写（v19） | `generated/body_primary.tex`（`SB/fill_paper_v17_body.py`） | 27 个数按顺序和重跑的 `body_primary.tex` 相同 |
| `tables/tiers.tex` | 手写（v18） | `generated/body_tiers.tex` | 65 个数按顺序相同 |
| `tables/range.tex` | 手写（v18） | `generated/body_range.tex` | 54 个数按顺序相同 |
| `tables/offline_full.tex` | 手写（v18） | `generated/body_cvss.tex` | 109 个数按顺序相同 |
| `tables/adapted_la2.tex` | 手写（v19） | `reports/qabc_v19/la2bw_endpoints.json` 的 `QABC_vs_LA2bw`、`QABC_vs_LA2` 的 `E1` | 一致（R.4 第 5 步重算的 json 和入库的相同） |
| `sections/appendix_v18.tex` 里的 `tab:queue`、`tab:rate`、`tab:ablation` | 手写 | `G11/tab_queue.tex`；`G11/tab_v2_rate.tex`；`generated/body_ablation.tex` | 全部一致 |
| `sections/appendix_v18.tex` 里的 `tab:oracle` | 手写 | `SI7/p70_text/realsi_thinker_stream_v1.txt`（Whole utterance 32.66/24.48，LA2 29.86 (1.92)/21.76 (2.02)）、`..._swbayes_v1.txt`（QABC 29.68 (1.67)/20.99 (1.61)）、`SI7/p64_scores.jsonl`（ACL 四格）；RealSI 的 oracle 两格只在作者会话记录里（见下） | 除 oracle 两格外都在入库文件里找到 |
| `sections/appendix_v18.tex` 里的 `tab:calib` | 手写 | 只在作者会话记录里（见下） | 不能重算 |
| `sections/appendix_train.tex` 的数据量 | 手写 | HF bundle `qabc/adapter_rows`：`data/si_thinker_oracle_prefix_v1/rows_train.jsonl` 235,265 行（En→Zh 114,718、Zh→En 120,547；`read`+`wait` 166,422、`read`+`eos` 29,648、`offline` 39,195），`README.md` 的 `reads_all` 448,998 + `finals_all` 80,000 = 528,998 | 全部一致 |

**作者会话记录里保存的两组数。** `tab:calib` 和 `tab:oracle` 的 RealSI oracle 两格的原始输出已经丢失（12.3），但作者当时的会话记录（2026-10-23）保存了命令的打印输出，内容如下，和论文逐格一致。原样摘录在 `docs/reproduce/artifacts/qabc/recovered/recovered_p38_calib_table_v1.txt`（`tab:calib` 的拟合输出和 oracle units 一行）和 `recovered_p70_realsi_thinker_stream_bayeslr_v1.txt`（oracle 运行的 `si_text_eval` 汇总），这里也照录：

```text
# P38（8.5 节 tab:calib 的命令，13:19 UTC）：si_bayes_lr fit 的打印
{"posterior": "old_beta4", "nll": 1.4748, "ece": 0.2422, "auc": 0.7718, "units_at_risk": {"0.05": null, "0.1": null, "0.2": 2.314}}
{"posterior": "prior_only", "nll": 0.4928, "ece": 0.0073, "auc": 0.838, "units_at_risk": {"0.05": 1.225, "0.1": 1.925, "0.2": 2.895}}
{"posterior": "post_count", "nll": 0.5241, "ece": 0.0726, "auc": 0.8374, "units_at_risk": {"0.05": 1.304, "0.1": 1.963, "0.2": 2.995}}
{"posterior": "post_fit", "nll": 0.4872, "ece": 0.0217, "auc": 0.8441, "units_at_risk": {"0.05": 1.323, "0.1": 2.0, "0.2": 2.995}}
# 14:29 UTC：rows_v1.npz 的 oracle 稳定单位数（tab:calib 的 Oracle 行 4.28）
reads 408406 oracle-stable units/read mean 4.28 (en2zh 5.02, zh2en 3.58); draft units mean 8.58
# P41（7.3 节 oracle 运行的 si_text_eval 汇总，14:29 UTC），tab:oracle 用 w0.5 一行
en2zh | w0.5_oraclecommit | 31.88 | 0.50s | 1.63s | 6 |
zh2en | w0.5_oraclecommit | 24.42 | 1.00s | 1.93s | 5 |
```

表的对应：`old_beta4` → “TTB, β=4”，`prior_only` → “Prior only”，`post_fit` → “+ joint evidence likelihood”；Units@10% 是 `units_at_risk["0.1"]`（`null` 写成 “--”）。“61k 条留出读入”在保存的打印里没有直接对应的数，不能核对。

**从克隆重跑填表链**（命令出自各脚本的文档字符串；把输出先挪开、跑完用 `git status` 比较是本指南给的写法，重构）。前提是 R.4 第 1–4 步已经跑完。这些脚本只用标准库，`uniss-eval` 的 `python` 即可（文档字符串里写的是 `$PYV`，也可以）。`fill_paper_v12.py`、`fill_paper_v13.py` 读的不是重算的 `G11`，而是补充文件里的快照 `eval_outputs/s2st_baselines_v1/paper_base_v12`、`paper_base_v13`（作者当时 v12 的表加上“第 1 步”手工补的 LiveInterpret 列、CVSS 的引用行等）和 `paper/baselines_results/`；`fill_paper_v1{4,5,6,7}_body.py`、`export_v1{4,6}_supplement.py` 读 git 里的 `paper/bayes_simul_s2st_v13_baselines/generated`。`fill_paper_v1*_body.py` 和 `export_*` 不加 `--force` 时不覆盖已有文件，所以先挪开：

```bash
export PATH=$J/conda_envs/uniss-eval/bin:$PATH
for v in 14 15 16 17; do mkdir -p .tmp/fill_old/v$v
  mv paper/bayes_simul_s2st_v$v/generated/body_{cvss,tiers,primary,queue,range,ablation}.tex .tmp/fill_old/v$v/; done
for v in 14 16; do mkdir -p .tmp/fill_old/sup$v && mv paper/bayes_simul_s2st_v$v/supplementary/*.csv .tmp/fill_old/sup$v/; done
python experiments/s2st_baselines_v1/fill_paper_v12.py
python experiments/s2st_baselines_v1/fill_paper_v13.py
for v in 14 15 16 17; do python experiments/s2st_baselines_v1/fill_paper_v${v}_body.py; done
python experiments/s2st_baselines_v1/export_v14_supplement.py
python experiments/s2st_baselines_v1/export_v16_supplement.py
git status --short paper/bayes_simul_s2st_v1[2-7]*      # 没有输出 = 全部和入库的逐字节相同
```

2026-12-20 在干净克隆上跑的结果：54 个输出文件（v12、v13 的表、`.dat`、`curves.tex`、v13 的 `sections/`、`references.bib`，v14–v17 的 `body_*.tex`，v14、v16 的补充 CSV）全部逐字节相同，几秒钟跑完。`P19/supplementary/*.csv` 和 v16 的相同。

**把快照和重算的 `G11` 接起来。** 填表链的起点是快照，不是重算的表，所以还要比较一次：

```bash
for f in paper/bayes_simul_s2st_v13_baselines/generated/*.tex; do g=paper/bayes_simul_s2st_v11/generated/$(basename $f)
  [ -f "$g" ] && { cmp -s "$f" "$g" || echo "不同：$(basename $f)"; }; done
```

应当只列出 6 个文件，2026-12-20 的结果：`tab_appendix_full`、`tab_realsi_main` 是重算的多了 Vote 在 Zh→En m4 的一格（22.89，R.4 第 7 步；v19 编译的表都不含 Vote）；`tab_cvss`、`tab_range_tests` 只有表题措辞不同；`tab_tiers`、`tab_tiers_main`、`tab_realsi_main`、`tab_cvss` 在快照里带“第 1 步”的手工改动（LiveInterpret 列和表题、CVSS 的引用行），去掉 LiveInterpret 列后 `tab_tiers`、`tab_tiers_main` 的 19 行和重算的逐行相同。其余 44 个和重算的逐字节相同。

**PDF。** 用 tectonic 0.15.0 在克隆里编译 `P19/main.tex`（第 10 节），25 页，逐页抽出的文字和入库的 `main.pdf` 完全相同。

---

## 10. 编译 PDF

```bash
cd paper/bayes_simul_s2st_v19
tectonic main.tex            # 或者 pdflatex main && bibtex main && pdflatex main && pdflatex main
```

出处：`main.tex` 开头的注释。作者机器上用的是 tectonic 0.15.0，输出 25 页的 `main.pdf`。tectonic 是单个可执行文件，从它的 GitHub 发布页（`tectonic-typesetting/tectonic`，标签 `tectonic@0.15.0`）下载 Linux 版压缩包（`tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz`）解开即可，第一次编译会自动下载所需的 TeX 宏包（需要联网）。用 pdfLaTeX 代替时，TeX 发行版里要有 `eso-pic` 等 ICML 模板用到的宏包（2026-12-20 实测一个精简的 TinyTeX 缺 `eso-pic.sty`）。`main.tex` 实际引入的文件：`sections/{abstract,introduction,related,method,experiments,conclusion,appendix}_v18.tex`、`sections/appendix_train.tex`、`sections/impact.tex`、`sections/aiuse.tex`、`figures/{motivation,pipeline,threshold,curves,queue_effect}.tex`、`tables/{offline_full,tiers,primary,range,adapted_la2}.tex`、`generated/{tab_crossing,app_scope,app_omnitalker,app_calib,app_timeaxes,app_robust}.tex`、`data/*.dat`（pgfplots 读）。目录里其余的 `generated/tab_*.tex`、`generated/body_*.tex`、`sections/` 下不带 `_v18` 的旧文件是历史遗留，编译时不用。

编译不需要任何实验输出：全部数字已经在 tex 和 `.dat` 里。

---

## 11. 核对数字

重新跑出来的数字不会和论文逐位相同（原因见 12.4）。作者自己在两台服务器之间重跑同一个窗口时，ACL 60/60 的 633 段里只有约三分之二的段逐字相同，BLEU 相差约 0.2–0.4。所以下面的数字应当理解为“差几个十分位以内算复现成功”，而不是逐位核对。

### 11.1 中间产物（应当精确一致或非常接近）

| 检查点 | 目标值 | 出处 |
|---|---|---|
| 清洗索引 | 1,500,000 行打分，保留 1,364,103；索引 1,396,332 行（En→Zh 772,728 / Zh→En 623,604） | `data/unist_clean_v1/audio_index_clean_v1/meta.json` |
| 流式读写数据 | 1,074,450 行，22 个分片 | `data/unist_simul_v1/meta.json` |
| Talker 训练索引 | 780,997 行 | `data/unist_simul_train_v2/meta.json` |
| 适配器训练行 | 235,265 行（114,718 / 120,547；166,422 等待 / 29,648 句末 / 39,195 整句）；验证 4,735 行；dev 408 + 397 句 | 5.2 节 |
| T1c 的学习率（TensorBoard） | 第 200 步 9.985e-6，第 1000 步 6.40e-6，第 1500 步 2.94e-6 | 6.3 节 |
| 适配器的学习率 | 第 30 步 1.0e-4，第 100 步 9.818e-5，第 200 步 8.960e-5 | 6.5 节 |
| 合并 LoRA 时打印的统计 | `"adapted": 64`，`delta_norm_mean` 约 0.59–0.60（s2 0.5946，s3 0.6027，s4 0.6025） | `merge_thinker_sd.py` 的输出 |
| dev 上选存档 | 第 200/400/600/800 步：44.08 / 43.49 / 43.47 / 43.67；冻结 Thinker 整句 BLEU 56.31（En→Zh）/ 37.03（Zh→En） | `choice.json` |
| RealSI 句数 | En→Zh 346，Zh→En 431 | 5.3 节 |
| ACL 60/60 | 633 段，468 个参考句 | 5.4 节 |
| CVSS-T | 每个方向 4,897 句 | 5.5 节 |

### 11.2 单个运行点（RealSI，三个 talker 种子平均的 ASR-BLEU @ segment LAAL）

取自 `paper/bayes_simul_s2st_v19/supplementary/realsi_operating_points.csv`（En→Zh）：

| 系统 | 运行点（ASR-BLEU @ 秒） |
|---|---|
| LA2（15 个窗口，从小到大） | 27.17 @ 1.60，27.42 @ 1.84，28.35 @ 2.08，29.28 @ 2.41，29.75 @ 2.51，30.14 @ 2.76，30.15 @ 3.03，30.87 @ 3.42，… ，31.43 @ 7.03 |
| QABC，b0 = 1（早期的 7 个窗口） | 28.26 @ 1.77，30.33 @ 2.25，30.51 @ 2.75，30.72 @ 3.19，30.62 @ 3.65，31.06 @ 4.04，31.12 @ 4.56 |
| QABC，b0 = 0 | 26.52 @ 1.29，28.07 @ 1.70 |
| QABC，b0 = −1 | 25.33 @ 1.13 |
| QABC_Δ，b0 = 1 | 27.12 @ 1.77，29.89 @ 2.24，30.70 @ 2.75，30.84 @ 3.18 |
| QABC_Δ，b0 = −1 | 22.37 @ 1.17 |

talker 种子之间的标准差多在 0.02–0.2 BLEU（CSV 的第 4 列）。

### 11.3 论文的主要数字

| 表 | 数字 |
|---|---|
| `tab:primary`（E1，95% 区间，E2） | RealSI En→Zh：seed 0 +0.76 [+0.00, +1.54]，E2 +0.21 s；5 seeds +0.36 ± 0.32。RealSI Zh→En：seed 0 +0.78 [+0.12, +1.79]，+0.12 s；5 seeds +1.10 ± 0.40。ACL 60/60：seed 0 +2.63 [+1.54, +5.76]，+0.35 s；5 seeds +2.13 ± 0.45 |
| `tab:realsi-main`（QABC 行） | RealSI En→Zh m1–m4：25.33 / 28.26 / 30.33 / 30.51；Zh→En：17.83 / 21.42 / 22.46 / 22.65；ACL：43.94 / 48.76 / 50.98 / 51.49 |
| `tab:realsi-main`（LA2 行） | En→Zh：-- / 27.42 / 29.28 / 30.14；Zh→En：-- / 20.31 / 21.50 / 23.47；ACL：-- / 45.06 / 49.09 / 50.85 |
| `tab:realsi-main`（外部基线） | SeamlessStreaming：En→Zh -- / 13.21 / 15.09 / 15.09，Zh→En -- / 13.73 / 13.92 / 14.09。X-Translator：En→Zh 只有 m4 23.76；Zh→En m3 16.23、m4 16.36。Hy-SimulMT + Qwen3-TTS：En→Zh -- / 25.72 / 27.93 / 27.93；Zh→En -- / -- / 20.11 / 20.11 |
| `tab:cvss`（ASR-BLEU / Text-BLEU / A.PCP，En→Zh / Zh→En） | 冻结 Thinker + Talker：36.60 / 28.17，38.45 / 30.79，2.79 / 2.97。加适配器：37.10 / 29.07，38.91 / 31.05，2.78 / 2.98。Qwen3-Omni 自带 Talker：36.59 / 25.91，38.25 / 30.56，2.42 / 2.04 |
| `tab:range`（QABC，预算 2–3 s） | +0.78 [−0.22, +1.55] / +0.15 [−0.82, +1.14] / ACL +1.63 [+0.41, +2.85] |
| `tab:queue`（QABC − QABC_Δ） | Δ = 0.5 s：b0 = −1 +2.96 / +2.33；b0 = 0 +1.87 / +1.91；b0 = 1 +1.15 / +0.72。Δ = 1 s：b0 = 0 +0.48 / +0.85；b0 = 1 +0.44 / +0.58 |
| `tab:adapted-la2` | +1.92 / +0.41 |
| `tab:omnitalker`（论文 Talker / Qwen3-Omni Talker，En→Zh m1–m4） | 25.33 / 24.54，28.26 / 27.01，30.33 / 29.57，30.51 / 29.30 |
| `tab:v10-calib`（ECE） | RealSI 0.082 / 0.109；dev 0.083 / 0.092 |
| Thinker 每次读入的时间（1 s 窗口，前 100 句，En→Zh / Zh→En） | LA2 71.9 / 76.0 ms；QABC_Δ 57.4 / 58.6；QABC 59.2 / 58.2；TTB 131.6 / 135.8；Vote（0.5 s 窗口）134.7 / 106.6 |

---

## 12. 复现缺口

这一节如实列出：只拿到克隆的人，在哪里会卡住。作者没有在一个干净的克隆上把整条流程从头跑过一遍；本指南的内容来自读脚本、日志、TensorBoard 记录和会话命令历史。12.0 是加入补充文件和两个 HF 仓库之后的现状；12.1–12.3 保留写作时的状态，其中已经解决的条目在 12.0 里注明。

### 12.0 现状：补充文件和 HF 仓库覆盖了什么，还缺什么

**已经覆盖**（路线 A、B、C 用到的；最后一次更新 2026-12-20，HF 数据集上传完成并逐文件核对之后）：

| 原来的缺口（12.1/12.3） | 现在在哪里 |
|---|---|
| s0 的第 400/600/800 步存档（6.6 节选存档、`tab:ablation` 的“4 ckpts”行） | HF 模型仓库的 `qabc/thinker_lora/op_v3_s0/iter_0000{400,600,800}/`（各 18 MB；R.2 第 1 步）。6.6 节的 dev 解码输出也在 `qabc/adapter_rows` 里，选择本身不用 GPU 就能重算，重跑过，结果和 `choice.json` 相同（R.4 第 6 步） |
| 论文全部解码输出的文本部分（原来列在下面“仍然缺的”表里） | HF 数据集的 `qabc/decode_outputs`（zstd，1 个分片，0.24 GB，解开 6.92 GB，16,343 个文件；目录清单见 R.4 第 2 步）。分析脚本因此不用 GPU 就能全部重跑（路线 C，R.4） |
| `tab:queue` 的三个自助法日志、`tab:rate` 的 `p71_pair_rate.log`（12.3 第 1、7 条） | 原件仍然丢失，但它们的输入 run 都在 `qabc/decode_outputs` 里；按 R.4 第 3 步可以重新写出来（重构；试过的 4 对和作者的数逐位相同） |
| `experiments/uniss_omni_s2st_v1/data/` 的三个文件；`paper/bayes_simul_s2st_v12_baselines`…`v18`；`paper/baselines_results/*` | git（2.5 节） |
| 分析与制表脚本 `paper/bayes_simul_s2st_v11/scripts`、`v4/scripts`；`v11/generated`（含 `results.json`）；基线快照 `paper_base_v12/v13`、`qwen3omni_native_cvss/summary.json`；X-Translator、Hy-SimulMT 的安装脚本；dev/ACL/CVSS/X-Translator 的句子表；`tab:crossing` 和目标偏移的输入转储；`choice.json` | 补充文件 `docs/reproduce/artifacts/qabc/`（2.5 节） |
| Talker T1c、五个适配器的第 200 步 LoRA、TTB 先验头 | HF 模型仓库 `happyjason/simul-s2st-checkpoints`（2.6 节） |
| 适配器训练行 `rows_train.jsonl`、`rows_val.jsonl`、dev 句子表、2×20,000 句、第二个共识标签适配器的训练行 | HF 数据集 `happyjason/simul-s2st-train-data` 的 `qabc/adapter_rows` |
| 上面这些行引用的源语音（`stage_a_source` 里的 79,704 条） | 同一数据集的 `shared/stage_a_source_subset` |
| Talker 的训练索引 | 同一数据集的 `qabc/unist_talker_index` |
| RealSI 的公开来源 | GitHub `byteresearchcla/RealSI`（5.3 节）；仓库现在自带 16 kHz wav 和标注，和作者用的逐字节相同（2026-12-20 核对 40 个文件），不用再从视频下载 |
| 先验头的验证 AUC（12.3 第 3 条） | 补充文件里的 `head_cons_all.train.log`：6 个 epoch 的 `val_auc` 是 0.9438、0.9444、0.9446、0.9448、0.9450、0.9453（`val_n` 1,013,443），和论文的 0.945 一致 |
| word-level LAAL 的计算脚本（12.5） | 找到了：`eval_outputs/mist_w3po_v1/speech_laal_v1/analysis_20261112/laal_defs.py`，已在 git 里（8.3 节） |

**仍然缺的、可以补进 git 或 HF 的文件**（都在作者磁盘或备份里；补上之后对应的复现步骤就完整了。原来列在这里的 s0 第 400/600/800 步存档和解码输出已经发布，见上表）：

| 文件 | 大小 | 位置 | 补上之后能复现什么 |
|---|---|---|---|
| `data/si_spont_v1/{dev_en2zh.jsonl,dev_zh2en.jsonl,dev_en2zh_ref.jsonl,dev_zh2en_ref.jsonl,audit.json}` 和 `data/si_spont_v1/audio/{en_dev,zh_dev}/` | 约 0.46 MB；63.8 MB（262 个 wav）+ 76.3 MB（400 个 wav） | 已上传：bundle `qabc/spont_dev`（2026-12-21） | 延迟档表挑适配器种子的 spontaneous dev（5.6 节、`select_seed.py`）。音频取自 GigaSpeech 测试集和 WenetSpeech DEV，二者都要申请才能下载，能否再分发要先看它们的许可 |

**补不上的**（原件已丢失，只能重跑或无法核对）：

- `tab:calib` 的全部输出（`rows_v1.npz`、`table_v1.json`、训练日志）；5.2 节第 2、4 步的滚动采样转储；三个自助法日志和 `p71_pair_rate.log` 的原件（可以按 R.4 第 3 步从发布的解码输出重新生成，重构）；R2 和 T1b 的导出；第一个共识标签适配器的训练行；两个共识标签适配器的存档；共识标签适配器和“4 ckpts”的 RealSI 文本块（只剩入库的汇总 `p70_text/*.txt`；“4 ckpts”的存档已经发布，可以用 GPU 重新解码）。详见 12.3。
- 解码输出里没有的几个早期文本目录：`O/realsi_thinker_stream_{virtual_v1,v2base,v2abl,bayeslr_v1,sd1,sd2}`、`..._thinker_op_v3_20261023T213631Z_i{200,400,600,800}`（TTB、Hold 0.5 s、Vote 2 s、速率敏感性、oracle、共识标签、“4 ckpts”的 RealSI 文本块），以及 12.3 第 6 条说的 s1/s2 早期 RealSI 文本。它们只在较早的一份备份里或已经丢失；分析脚本读的是入库的汇总 `p70_text/*.txt`，所以路线 C 照样能出表，只是不能从文本块重算这些汇总。这些系统的语音 run 在 `qabc/decode_outputs` 里。
- 5.1 节第 2–6 步的中间数据（`audio_index_full`、a45/a68、`meta`、`asr`、`scores.parquet` 等）。路线 B 直接用它们的最终产物（`qabc/unist_talker_index`），不需要它们；但从 UniST 原始 parquet 重建 Talker 训练索引的那条链只有部分命令（5.1 节）。
- 早期临时脚本（`pNN_jobs.py`、`sys_runs_dirs.sh` 等）；本指南已经按会话命令历史给出它们生成的命令（12.2）。

### 12.1 需要但没有入库的文件

大小是在作者机器上量的（字节或约数）。“位置”一列：本地 = 作者磁盘上的仓库目录里有；备份 = 只在作者的备份存储里。

**A. 代码（缺了就跑不了）**

| 文件 | 大小 | 位置 | 说明 |
|---|---|---|---|
| `experiments/uniss_omni_s2st_v1/data/__init__.py` | 0 | 备份 | 被 `.gitignore` 的 `data/` 规则挡住，从没提交过。`experiments/uniss_omni_s2st_v1/training/stage2_data.py` 第 25 行和 `U/training/build_audio_index.py` 第 27 行导入 `wds_resolver`；Talker 的三步训练都经过它。需要 `git add -f`。 |
| `experiments/uniss_omni_s2st_v1/data/wds_resolver.py` | 3,762 | 备份 | 同上 |
| `experiments/uniss_omni_s2st_v1/data/dual_source.py` | 6,160 | 备份 | 同上 |
| `paper/bayes_simul_s2st_v11/scripts/`（32 个 `.py`） | 479,508 | 本地 | 论文全部的分析和制表脚本（第 8、9 节）。`paper/bayes_simul_s2st_v11` 是一个独立的嵌套 git 仓库，主仓库没有跟踪它的任何文件。要把脚本拷到一个被跟踪的位置。 |
| `paper/bayes_simul_s2st_v4/scripts/`（10 个 `.py`） | 126,133 | 本地 | `c1_points.py`、`realsi_speech_v4count.py` 导入；`realsi_text_c1.json` 由这里的 `realsi_text.py` 产生。同样在嵌套仓库里。 |
| `paper/bayes_simul_s2st_v12_baselines`、`v13_baselines`、`v14`、`v15`、`v16`、`v17`、`v18` | 各 0.7–1.0 MB | 本地 | `fill_paper_v12.py` … `fill_paper_v17_body.py`、`export_v1*_supplement.py` 读写的目录。 |
| `eval_outputs/s2st_baselines_v1/paper_base_v12`、`paper_base_v13` | 86,423、213,588 | 备份 | `fill_paper_v12.py`、`fill_paper_v13.py` 的输入快照。 |
| `eval_outputs/baselines_xtranslator_v1/logs/{download_weights.sh, install_venv.sh, install_deepfilter.sh}` | 1,095、2,544、1,065 | 本地 | X-Translator 的权重下载和环境安装脚本。被 `eval_outputs/` 规则挡住。 |
| `logs/baselines_hysimulmt/install_hysimulmt.sh` | 1,040 | 备份 | Hy-SimulMT 环境的安装脚本。 |
| `.tmp/pylib_jieba` | — | 哪里都没有 | 要自己建（3.3 节）。 |
| `uniss-eval`、`qwen3omni`、`vllm_omni_030`、`align_omni_v1`、`tts_schemes`、`xtranslator`、`hysimulmt` 的 `pip freeze` | 作者机器和 S3 备份 | 已补（2026-12-21） | `docs/reproduce/envs/<环境>/pip_freeze.txt` |

**B. 结果和小数据（不重跑就需要它们；重跑后可以自己生成）**

| 文件 | 大小 | 位置 | 说明 |
|---|---|---|---|
| `paper/bayes_simul_s2st_v11/generated/`（含 `results.json` 27,704 字节、`src/p90_*`） | 572,045 | 本地 | 所有分析脚本的输出。其中 `results.json` 是三个已丢失的自助法日志的唯一数值记录（12.3）。 |
| `paper/baselines_results/{xtranslator, hysimulmt, hysimulmt_qwen3tts, qabc_omnitalker}` | 43,475、29,726、30,948、100,839 | 本地 | `fill_paper_v13.py` 和 `score.py` 读这些路径。入库的相同副本在 `reports/s2st_baselines_v1/{xtranslator,hysimulmt,hysimulmt_qwen3tts,qabc_omnitalker}_results/`，克隆后拷回去即可。 |
| `eval_outputs/s2st_baselines_v1/qwen3omni_native_cvss/summary.json` | 339 | 备份 | `fill_paper_v12.py` 读它（`tab:cvss` 的“own Talker”行）。 |
| `data/si_thinker_oracle_prefix_v1/{rows_train.jsonl, rows_val.jsonl, dev_items_en2zh.jsonl, dev_items_zh2en.jsonl, README.md}` | 91,785,155、1,841,065、140,441、144,954、276 | 本地 | 适配器的训练行和 dev。生成它们的转储已丢失，重跑不保证逐行相同。`rows_train.jsonl` 接近 GitHub 的 100 MB 单文件上限。 |
| `data/si_thinker_oracle_prefix_v1/dev_eval_thinker_op_v3_20261023T213631Z/choice.json` | 6,778 | 本地 | dev 选存档的结果。 |
| `data/unist_simul_thinker_v1/{items_en2zh.jsonl, items_zh2en.jsonl, README.md}` | 6,875,017、7,337,429、334 | 本地 | 抽出的 20,000 句 × 2。 |
| `data/unist_simul_thinker_v1/p1/heads/{head_cons_all.pt, head_cons_all.train.log}` | 167,560、604 | 只在较早的一份备份里 | TTB 的先验头。`*.pt` 也被 `.gitignore` 挡住。 |
| `data/si_thinker_selfdistill_v2/rows_train.jsonl` | 69,744,655 | 本地 | 第二个共识标签适配器的训练行。 |
| `data/acl6060_dev_v1/{items.jsonl, refs.jsonl, talks.jsonl}`（整个目录 110,693,476，含切好的 wav） | 156,262、147,350、875 | 本地 | ACL 的句子表和参考；合并 `items.jsonl` 的那段代码没有保存。 |
| `data/cvss_t/si_items_v1/` | 4,977,574 | 本地 | CVSS-T 的句子表。 |
| `eval_outputs/baselines_xtranslator_v1/items_{en2zh,zh2en}.jsonl` | 197,575、229,883 | 本地 | X-Translator 的输入句子表。 |
| `data/unist_clean_v1/audio_index_clean_v1/meta.json`；`data/unist_simul_v1/{README.md, meta.json}`；`data/unist_simul_train_v1/README.md`；`data/unist_simul_train_v2/{README.md, meta.json}` | 781；3,005、320；1,442；1,545、563 | 本地 | 数据产物的统计，用来核对 11.1 节。 |
| `eval_outputs/uniss_qwen3_omni_v1/bayesrisk_v1/dev_collect2/dump/`（4 个文件） | 6,706,055 | 本地 | `tab:crossing` 的输入。 |
| `eval_outputs/uniss_qwen3_omni_v1/qabc_v10/dev_rules/frozen_labels/` | 6,935,271 | 本地 | 目标偏移数字的输入。 |
| `paper/bayes_simul_s2st_v18_revision_notes.zh-CN.md`、`paper/bayes_simul_s2st_v19_revision_plan.zh-CN.md` | 7,891、17,013 | 本地 | v18、v19 的修订记录（v14–v17 的入库了）。 |

**C. 模型和大数据（不适合放进 git，要另行发布）**

| 内容 | 大小 | 位置 |
|---|---|---|
| Talker T1c 的导出 `O/si_t1c_20261021T181440Z/autoext/export_1500` | 3.5 GB | 本地、备份 |
| 五个适配器的 LoRA 存档 `checkpoints/uniss_qwen3_omni_v1/thinker_op_v3*` | 69 MB + 4 × 18 MB | 本地 |
| 五个合并后的 adapted Thinker | 各约 66 GB | 本地 |
| Talker 的训练索引 `data/unist_clean_v1/audio_index_clean_v1`、`data/unist_simul_train_v{1,2}`、`data/unist_simul_v1` | 1.1 GB、345/458 MB、1.1 GB | 本地 |
| `stage_a_source`（适配器数据和 dev 的源音频） | 183 GB | 备份 |
| RealSI 数据 `data/raw/realsi` | 474 MB | 本地 |
| spontaneous dev `data/si_spont_v1` | 3.8 GB | 已上传：bundle `qabc/spont_dev`（2026-12-21） |
| 全部解码输出（文本块、语音 run、ASR 转写） | 很大 | 本地或备份；六个早期文本目录只在较早的一份备份里 |

只发布五个 LoRA 存档（共约 141 MB）加 T1c 的导出（3.5 GB），别人就可以跳过第 5.1、5.2、6 节，从第 7 节开始复现；合并模型可以用 6.5 节的合并命令从 LoRA 存档重建。（现状：T1c、五个第 200 步 LoRA、s0 的第 400/600/800 步 LoRA、先验头、Talker 训练索引、适配器训练行和它们引用的源语音、全部解码输出的文本部分（`qabc/decode_outputs`，不含 wav）已经发布在 HF 上，见 2.6、12.0；RealSI 是公开数据，见 5.3。解码输出里的 wav 没有发布，六个早期文本目录也不在里面。）

### 12.2 手工步骤（没有脚本）

1. UniST 质量筛选的那段内联 Python（5.1 第 6 步 (1)），只有筛选条件留了下来。
2. 抽 20,000 句、切 4 个分片、生成 dev 句子表的内联 Python（5.2 节；前后两段的代码本指南已照录，切分片的那段只有规则）。
3. ACL 60/60 合并 `items.jsonl` 的内联 Python（5.4 节），代码没有保存。（现状：合并结果 `data/acl6060_dev_v1/items.jsonl` 随补充文件入库，复现时只需重新切出音频片段，R.2 第 3 步。）
4. CVSS-T：Common Voice 中文源语音的抽取；`merged.json` 的合并。（现状：`build_cvss_si_items` 的输出 `data/cvss_t/si_items_v1` 随补充文件入库，`merged.json` 不再需要；Common Voice 源语音的抽取仍要自己做。）
5. ~~Hy-SimulMT 模型目录的“暂存”步骤（7.11 节）。~~ 已找回（2026-12-21）：`docs/reproduce/artifacts/qabc/recovered/stage_hysimulmt_model.sh`。
6. 早期所有的作业生成器、队列脚本和包装脚本（`pNN_jobs.py`、`sys_runs_dirs.sh`、`gpuq.py`–`gpuq5.py` 等）都在内存盘上丢了。本指南按会话命令历史给出了它们生成的每条命令，但作业的编排（哪张卡、什么顺序、失败后怎么重跑）要自己做。
7. 分析脚本之间没有驱动脚本（8.6 节）；v19 的 `tables/*.tex` 和附录里的手写表是人工从生成表里抄的数字；`generated/app_*.tex` 是人工从生成表删改的。
8. 多处中途的人工干预：T1b 手工停止；T1c 续训失败后改脚本重启；X-Translator 多次重启服务和改派队列；Qwen3-TTS 的失败批次用 `repair_a1.py` 修复重跑；Qwen3-Omni 自带 Talker 的失败分片手工改名重跑；个别语音 run 因上下文溢出加 `MAX_MODEL_LEN=16384` 重跑。

### 12.3 只在作者磁盘或备份里、且无法重新生成原件的东西

1. **三个自助法日志**（`p55_boot_fixed.log`、`p56_logs/bootstrap.log`、`p66_boot_bm1.log`）哪里都找不到。`V11S/collect_results.py` 要读它们来填 `tab:queue`，所以这个脚本现在原样重跑会失败。数值留在 `paper/bayes_simul_s2st_v11/generated/results.json` 里（现在随补充文件入库），和 v19 的表逐项一致。（现状：所需的 60 个语音 run 的 `results.jsonl`、`asr_speech.jsonl` 都在 HF bundle `qabc/decode_outputs` 里，按 R.4 第 3 步用 8.5 节的 `si_paired_bootstrap` 可以不用 GPU 重新写出这三个日志，重构；试过的两对和 `results.json` 逐位相同。）
2. **已解决（2026-12-21）**：原件在 bundle `qabc/calib_inputs` 和模型 `qabc/calib_prior_head/`，重算结果和原件一致（R.4）。以下是原来的说明：**`tab:calib` 的全部输出**（`rows_v1.npz`、`table_v1.json`、训练日志）已丢失，重跑需要先重跑 5.2 节的两次滚动采样。表里的 NLL/ECE/AUC 和 Units@10% 可以和作者会话记录里保存的 `si_bayes_lr fit` 打印结果对照（2026-12-20 找到，逐格一致，9.1 节）；“61k 条留出读入”在保存的打印里没有直接对应的数，不能核对。
3. ~~先验头训练日志里的验证 AUC~~ 已解决：日志随补充文件入库，最后一个 epoch 的 `val_auc` 是 0.9453，和论文的 0.945 一致（12.0）。
4. **已解决（2026-12-21）**：R2 和 T1b 的原始导出在 S3 上的项目副本里找到，已上传到模型仓库 `shared/talker_r2/`、`shared/talker_t1b/`（sha256 核对过）。原来的说明：**R2 和 T1b 的导出**（T1c 的初始化和教师）哪里都没有了，重训 T1c 必须先重训 R2 和 T1b。三步的原始 Megatron 参数和逐步学习率、loss 曲线已从较早的备份恢复（2026-12-21，`docs/reproduce/artifacts/qabc/talker_tensorboard/`），和 6.1–6.3 节的命令逐项一致，可以用来逐步核对重训；两个共识标签适配器的训练参数和曲线也在那里。
5. **5.2 节的滚动采样转储已找回（2026-12-21）**：bundle `qabc/vote_rollouts`（第 2 步）和 `qabc/calib_inputs`（第 4 步）。**5.1 节第 2–6 步的中间数据**仍未发布（S3 副本里有 `data/unist_omni_v1/audio_index_full` 等，但重训只需要已发布的最终索引）。
6. **已基本解决（2026-12-21）**：`realsi_thinker_stream_{virtual_v1,v2base,v2abl,bayeslr_v1,sd1,sd1_i200,sd2}` 和“4 ckpts”的 `..._i{200,400,600,800}` 在 bundle `qabc/recovered_s3_text` 里。原来的说明：**六个早期文本目录**（TTB、oracle、Vote 2 s、速率敏感性、s1/s2 的 RealSI 文本）只在较早的一份备份里；共识标签适配器和“4 ckpts”的 RealSI 文本块哪里都没有，只剩入库的汇总 `p70_text/*.txt`（“4 ckpts”用的 s0 第 400/600/800 步存档现在在 HF 上，可以用 GPU 重新解码；这些目录都不在 `qabc/decode_outputs` 里）。
7. `p79_acl_w5_scores.jsonl`、`p73_acl_scores_s{1,2}.jsonl`、`p71_pair_rate.log` 等早期打分输出没有保留。其中 `p71_pair_rate.log` 被 `V11S/v2_extras.py` 第 152 行读取（`tab:rate`），缺了它这个脚本原样会失败；它的输入 run 在 `qabc/decode_outputs` 里，按 R.4 第 3 步可以重新写出（重构；当时比较的是哪几对是推断的，试过的两对和 `generated/v2_extras.json` 逐位相同）。

### 12.4 不能逐位重现的原因

1. **vLLM 解码跨机器不是逐位确定的。** 作者换服务器后重跑 ACL 的 1 s 窗口，LA2 只有 66.7% 的段、QABC 只有 66.0% 的段逐字相同。同一台机器上重跑是否逐位相同没有系统地验证。
2. **代码版本。** 训练和解码代码第一次提交是 2026-10-26（commit `7d0b2fa83`），晚于 Talker 训练（10-21）、适配器数据构建和 s0–s2 训练（10-21 至 10-25）以及多数早期解码。那段时间 `si_thinker_stream.py` 等文件被就地改过很多次，当时跑的版本不在 git 里。现在入库的代码和当时的代码是否逐位等价没有验证。
3. **没有固定种子的地方**：先验头的参数初始化；X-Voice 的采样；Megatron 多卡 bf16 训练本身的非确定性。Qwen3-TTS 的种子按批次序号设，重跑的批次切分不同时结果不同。
4. **T1c 的两段式续训**（6.3 节）要照做，否则学习率轨迹不同。
5. **早期和后期运行的服务方式不同**（单卡对两卡张量并行），论文的一条曲线里两种运行混在一起（s0 的 15 个窗口里 7 个是早期的，8 个是后期的；ACL 的主结果同样是混合的）。
6. **ASR 批大小**：早期是 16；后期 `s1`/`s1_fix`/`s2`/`s3` 作业表（s0 补的 8 个窗口、离线和 CVSS 的语音）也是 16，其余后期作业是 4（7.4 节）。

### 12.5 没有查证的事项

- ~~RealSI 的公开下载地址~~（已查到：GitHub `byteresearchcla/RealSI`，5.3 节；那个仓库现在自带 wav，2026-12-20 核对过和作者的逐字节相同；从源视频重新下载的音频是否相同没有核对，也不再需要）。Qwen3-Omni 和 UniSS 的修订号已从作者 HF 缓存的元数据读出（R.1 第 4 步）；Qwen3-ASR、Qwen3-ForcedAligner 权重当时的下载来源和修订号；Hy-MT2 的公开来源；各外部模型的许可证条款（只确认了 UniST 和 X-Voice 是 CC-BY-NC-4.0）。
- SeamlessStreaming、Hy-SimulMT 权重下载时没有带修订号，记录的 commit 是否就是下到的版本没有独立核对。
- `vllm_omni_030`、`tts_schemes` 两个环境的安装命令。
- 公开的 UniST 转换途径能否重现 `audio_index_full`（作者没跑过）。
- CVSS-T：Common Voice 源语音的抽取命令；`build_cvss_si_items` 当时实际的调用。
- `stage_a_source` 和 a45/a68 顶层命令是谁、怎样启动的。
- s4 的实际启动命令（只知道它用了 `MBS=16`）；第二个共识标签适配器的 `dagger1` 滚动采样的完整命令。
- `frozen_labels.py` 和 `v10_calib.py` 当时的完整命令行；`v10_decomp.py`、`make_tables.py` 和各出表脚本的调用行。
- ACL 的 `_w15`、`_newserver15` 目录当时的 StreamLAAL 打分命令（7.5 节给的是 s1–s4 用的同一条命令模板）。
- ~~word-level LAAL 的计算脚本~~ 已找到，在 git 里（8.3 节）。
- s1–s4 语音工作进程当时用的 `--gpu-mem` 值；各文本解码作业的墙钟时间。
- spontaneous dev 和测试集有没有重叠的审计（备份里的 `data/si_spont_v1/audit.json` 只记录了过滤掉多少条、保留多少条和用了哪 8 个 GigaSpeech 分片，不是重叠审计）。
- 路线 A、B、C 里标“（重构）”的命令（R 节）：作者没有按那个形式跑过，没有在干净环境里试过（R.4 第 3 步的自助法只试过 4 对，第 6 步的 dev 选存档重跑过一次，都是在作者磁盘上的同一批文件上，不是在解开的 bundle 上）。
- ~~路线 C 的第 4 步整条在解开的 bundle 上跑通、并和补充文件里的 `generated/*.json` 逐个一致~~（2026-12-20 在干净克隆上验证过，差异见 R.4 第 7 步）；`v10_calib.py` 的两条命令是按输出内容推出来的（重跑结果和作者的 ECE 完全相同，AUC 只差第六位小数）。
- `tab:range` 的 `p71_range_base_*` 文件最终出自哪一次运行（当时同名输出被重跑过一次）。
- 补充材料 CSV 里的“TTB + queue risk”几行（内部族名 `HeadRisk`，run 名 `q-t0.35`、`q-t0.5-zh`；TTB 加 `--queue-rate`）：它们不出现在 PDF 的任何表和图里；RealSI 上的解码命令没有恢复，ACL 上的命令是 `--windows 0.5,1,2 --policy head --head H --taus 0.35,0.5 --agree-beta 4 --virtual-ms 500 --queue-rate 0.191 --look-units 3`。
- 整条流程能否在干净的克隆上跑通：2026-12-20 验证了路线 C 全程、路线 A 的合并 + 文本解码 + 语音合成和识别（部分格子，结果见 R.2 第 9 步）、路线 B 每一段训练的冒烟测试（R.3 第 8 步）。没有跑满任何一段训练，所以重训出的权重能否得到论文的数没有验证。

### 12.6 论文或文档的说法和脚本、日志不一致的地方

以下都以脚本、日志、TensorBoard 和命令历史为准。

| 说法 | 实际 |
|---|---|
| 论文：Thinker 用两卡张量并行提供服务 | 只对 10-29 以后由生成器产生的运行成立；早期运行（主曲线的大部分点）是单卡、`--gpu-mem 0.85`。 |
| 论文 `tab:primary` 的 ACL 行 +2.63 [+1.54, +5.76] | 这是“混合服务器”的曲线（旧服务器的窗口加新服务器补的窗口）。全部在新服务器上重跑的 15 个窗口给出 +1.97 [+0.97, +4.34]；只用旧服务器的窗口（LA2 9 个、QABC 7 个）给出 +2.40。三个数都在 `acl_sensitivity.json` 里。 |
| 论文 `tab:primary` 表题：三个 talker 种子 | seed 0 行是三个 talker 种子（`realsi_speech.py`）。5 seeds 行按 `v10_seeds.py` 的文档字符串，每个适配器种子只用 talker 种子 0 和 1（LA2 用三个）；该文件里 s0 的 En→Zh E1 是 0.737，和 seed 0 行的 0.76 不同，与此相符。 |
| 论文：`tab:range` 和主比较用同样的运行 | `tab:range` 是用早期的 7 个窗口和 `si_budget_bootstrap`（不插值、取预算内最好点）算的；主比较是 15 个窗口和 E1。 |
| 论文：ACL 切成 633 段，每段 3–15 s | 633 段里有 4 段短于 3 s（0.6、0.72、1.04、2.84 s）。 |
| 论文 `tab:ablation`：共识标签的两次训练（均值 ± 标准差） | 两次训练的数据、步数（600 对 240）、学习率（2e-4 对 5e-5）都不同，不是同一配方的两个种子（6.7 节）。 |
| 论文：T1c 用 2000 步余弦日程、预热 50 步 | 参数如此，但实际学习率是在第 100 步只载入权重续训后整体后移的日程（6.3 节）。 |
| 论文：T1b 训练了 1000 步 | 是一个 3000 步日程（预热 100 步）的第 1000 步存档。 |
| 论文：Talker 的步数是固定的（“fixed step”），测试集不用于任何选择 | 第 1500 步对第 2000 步的取舍，是让 Talker 朗读 RealSI 的参考译文后按事先写好的规则定的（6.3 节；依据是当时的会话命令历史和日志里的一行决定记录）。这一步不涉及任何提交策略，但它确实用到了 RealSI 的音频和参考译文。 |
| 论文：QABC 每次读入 57–59 ms | 这个范围合并了 QABC_Δ（57.4 / 58.6）和 QABC（59.2 / 58.2）两行。 |
| 论文没有提到的设置 | TTB 的所有运行用了 `--look-units 3`；先验头的训练数据包含 γ = 0.6 和 0.8 两套投票转储；`tab:oracle` 的 RealSI QABC 两格用的是不同的（窗口，b0）。 |
| `docs/migration/new_server_run_guide.zh-CN.md` §3.4：s0 用 `EXIT_INTERVAL=200`、`MERGED=.../thinker_merged_i200` 训练 | s0 没有设 `EXIT_INTERVAL`，跑满 800 步；自动合并的是第 800 步，第 200 步是另外合并的。按文档的命令得不到第 400/600/800 步的存档，6.6 节的选择和 `tab:ablation` 的“4 ckpts”行就无法复现（现在这三个存档已经发布在 HF 上，不用按那份文档重训，R.2 第 1 步）。 |
| 同一文档：滚动采样的转储“可不拷” | 它们现在已经丢失，适配器的训练行因此不能从原始转储重建。 |
| 合并目录的命名 | s0、s3、s4 是 `thinker_merged_i200`，s1、s2 是 `thinker_merged`；五个都是第 200 步。 |
| `reports/qabc_v10/train_seeds.sh` 的注释：s3、s4 用 s0 的配方 | s4 的每卡微批是 16（全局批相同，累积 2 步）。 |
| `data/unist_simul_v1/README.md`：对齐容差是 log 2 | 命令用的是 `--tol-cmn 1.386 --tol-eng 2.079`（log 4、log 8）。README 的那句话是脚本里的固定模板。 |
| `U/scripts/run_si.sh` 开头的注释：数据是 `unist_simul_train_v1`，从 R2 初始化 | 这是 T1b 的情况；T1c 用 `unist_simul_train_v2`，从 T1b 初始化，R2 只作教师。 |
| `run_si.sh`、`run_e2.sh`、`run_thinker_sd.sh` 里的 `--num-layers 24 --hidden-size 896 ...` | 占位参数；真实结构来自模型目录的 `config.json`（Talker：28 层、隐藏维 1536）。 |
| spontaneous dev：每个方向 400 句 | 英文只有 262 句。 |
| 基线运行计划：Hy-SimulMT 6 个运行点、`--gpu-memory-utilization 0.6`；Qwen3-Omni 自带 Talker 4 个分片 | 实际是 2 个运行点、0.55；6 个分片。 |
| 早期计划：Hy-SimulMT 还有一个“用我们的 Talker 说”的配置 | 从 v16 起已从论文里删掉；v19 里只有 Qwen3-TTS 的配置（`data/realsi_*_HySimulMT.dat` 是没被画出来的遗留文件）。 |
