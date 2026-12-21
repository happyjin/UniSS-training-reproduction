# MIST 论文复现指南（多说话人会议同声传译）

论文：*Who Said What, and When It Is Heard: A Playback-Queue CRF for Speaker-Attributed Simultaneous Meeting Interpretation*（简称 MIST）。
本指南对应的论文版本是 `paper/gstar_si_v22/`（ACL 模板，`main.pdf` 共 22 页），只覆盖这一版正文和附录里出现的实验。
仓库里还有很多更早版本的脚本和表格（`paper/gstar_si_v3` 到 `v21`、`paper/gstar_si_v22/generated/` 下旧版本的表），以及已经放弃的实验分支；它们不属于这篇论文，本指南不描述。

本指南的写法：

- 每条命令都抄自仓库里的脚本、作业文件、文档字符串或运行日志，命令后面标出它的出处（文件名，必要时带行号）。
- 凡是查不到实际运行方式的步骤，都不编造命令，而是写进第 12 节“复现缺口”。少数命令是按脚本代码、结果文件里记录的参数或 README 的对照表拼出来的（例如 HF 权重的放置、合并命令代入参数、按 `.pt.json` 还原的行构建），这些命令一律标“（重建）”，表示作者没有原样运行过；2026-12-20 为新发布的数据补写的命令（主要在 R.5 节）标“（重构）”，含义相同。
- 论文里的说法和脚本、日志不一致时，以脚本和日志为准，并在第 12.6 节列出。

目录：复现路线（推荐）；0 记号与术语；1 论文检验什么；2 克隆后有什么、缺什么；3 环境与硬件；4 写死的绝对路径；5 数据；6 训练；7 解码与推理；8 打分与统计；9 表图对应表；10 编译 PDF；11 核对数字；12 复现缺口。

---

## 复现路线（推荐）

这一节给出三条路线：A 用作者发布的权重直接解码、打分、出表、编译 PDF；B 用发布的数据重训全部可训的模型，再接路线 A；C 不用 GPU、不用权重，只用发布的解码文本输出重算打分、统计检验和表格（R.5 节）。
前提：已按第 3 节建好环境，并按 4.2 节让 `$J` 在你的机器上存在、把仓库克隆到 `$J/projects/UniSS`（记号见 0.1 节）。所有命令都在仓库根目录 `$R` 下运行。
标“（重建）”或“（重构）”的命令是按脚本末尾的命令、脚本里的函数、README 的目录对照表或日志里的形式拼出来的，作者没有原样敲过；其余命令都抄自脚本，出处见正文各节。

### R.1 Hugging Face 上有什么

三个仓库目前是 private，公开前需要作者授权的账号（`hf auth login`）。大小是 2026-12-20 从仓库文件列表加总的；train-data 在同一天上传完成并逐文件核对（92 个文件，含 `README.md` 和 `.gitattributes`，225.09 GB（2026-12-21 补了 6 个包：4 个从 S3 项目副本找回，加 QABC 的 spontaneous dev 和读写时机中间产物）；最后补的是 `sst_hsmm/ca_replay_wav`、`mist/v8_appendix_inputs` 和 `mist/provenance_extras`），下表里 bundle 的文件数和大小取自各自的 `<bundle>.index.tsv`。

| 仓库 | 类型 | MIST 用到的内容 | 大小 |
|---|---|---|---|
| `happyjason/simul-s2st-checkpoints` | model | `shared/talker_t1c/`（基础 Talker T1c，含 `uniss/` 和 `added.pt`）；`mist/thinker_lora/<run>/iter_*`（6 个 Thinker LoRA 加 deadline Thinker 的第 6000 步，Megatron 分布式检查点）；`mist/a_prime/<run>/step_*`（两个 A′ 的 `lora.pt`、`extra.pt`、`DONE`）；`mist/talker/<run>/export[_i0400]`（12 个 Talker 导出：PA × 2、quality-only × 2、预算扫描 × 6、只用局部项的教师 × 2） | 整个仓库 50.3 GB，其中 MIST 加 `shared/` 约 50 GB |
| `happyjason/simul-s2st-ami-zh` | dataset | 全部在 `ami_multispk_si_v1/` 下，对应仓库里的 `data/ami_multispk_si_v1/`：`annotations/ihm_all/`、`index/`、`shards/target_ihm_en_zh/`（VoxCPM2 合成语音）、`session_audio/zh_mix_v8/`（重配音的中文会议）、`zh_mix_v8/`、`zh_mix_v6/exclude.jsonl`、`zh_fa_v6/`、`diar/`（全部 Nemotron 后验）、`meetings.json`、`en_norm_v1.jsonl`；`e2e_v0`、`e2e_gstar_v1`、`e2e_gstar_zh2en_v1`、`e2e_gstar_stream_v1` 的行、参考窗口、`summary.json` 和打包的后验 `post.tar`；`e2e_gstar_stream_zh2en_v1`、`e2e_gstar_bidir_v2`、`e2e_gstar_stream_bidir_v2` 的行文件 | 31.2 GB，3,621 个文件 |
| `happyjason/simul-s2st-train-data` | dataset | 每个 bundle 切成最大 10 GB 的分片：以音频为主的 bundle 是普通 tar（`<bundle>-NNNNN.tar`），以文本为主的是 zstd 压缩的 tar（`<bundle>-NNNNN.tar.zst`）。每个 bundle 旁边有 `<bundle>.index.tsv`，三列是成员路径、所在分片、字节数（解压后），下载前可以先看它。成员路径都相对仓库根目录，在 `$R` 下解包：`tar -xf <分片>.tar`，或 `zstd -dc <分片>.tar.zst \| tar -xf -`（要装 `zstd`；写法来自数据集的 README）。MIST 用到下表 13 个 bundle | 整个仓库 74 个文件、203.55 GB（含 QABC、SST-HSMM 的 bundle）；MIST 的 13 个 bundle 下载量约 60 GB |

| bundle | 格式（分片数） | 内容 | 文件数 / 大小 | 用于 |
|---|---|---|---|---|
| `shared/stage_a_source_subset` | tar（1） | 79,704 条 UniST 源语句（16 kHz FLAC，`data/processed/simul_uniss_subsecond_v1/pilot_15shard/...`），也就是各 Thinker 行文件里单说话人行引用的音频（5.7 节） | 79,704 / 8.91 GB | 路线 B |
| `mist/ami_window_audio` | tar（3） | `data/ami_multispk_si_v1/{e2e_v0,e2e_gstar_v1,e2e_gstar_zh2en_v1}/audio/`：Thinker 训练行和 A′ 调度文件引用的切好的窗口音频 | 99,237 / 20.26 GB | 路线 B |
| `mist/windows` | tar（2） | `eval_outputs/mist_w3po_v1/data/windows_*`：train16、dev、dev5、三个测试集、`Eval_Ali` 的在线窗口和 chunk 窗口，带切好的音频和每窗口后验（同一个 bundle 里还有 SST-HSMM 的 OBSI 窗口）。窗口文件本身（`.jsonl`、`.json`）只有一百多 MB，但和音频混在同两个分片里：只要窗口文件时也得下完两个分片，解包时用 `--wildcards '*.jsonl' '*.json'` 只取它们（R.5 节） | 166,602 / 16.40 GB | 路线 A、B、C |
| `mist/windows_extra` | tar.zst（1） | `EO/detector_v1/windows_chunk_v1/`（Zh→En dev 的 chunk 窗口 `WZ_DEVC`）和 `EO/joint/windows_zh2en_chunk_dev5/`（它的 dev5 子集 `WZ_DEV5C`，带唯一记录手工过滤的 `README`） | 6 / 5.3 MB | 路线 A、C（dev 的延迟） |
| `mist/talker_crf_rows` | tar（1） | `EO/talker_crf/{rows,rows_en2zh,rows_budget}/` 下 PA Talker、quality-only、预算扫描（0.1/0.2/0.4）的训练行 `.pt` 和统计 `.pt.json` | 20 / 6.01 GB | 路线 B |
| `mist/a_prime_sched` | tar（1） | `EO/crf/sched_v1/`、`EO/crf/sched_en2zh_v1/`（A′ 的训练调度） | 102 / 0.15 GB | 路线 B |
| `mist/alimeeting_refs` | tar.zst（1） | `data/alimeeting_si_v1/` 和 `data/alimeeting_eval_si_v1/`，不含 `audio/`、`session_audio/` 和 `*.log`：会议表、`utts/`、说话人后验 `diar/` 和 `post/`、机器翻译条目 `mt_items.jsonl`、Hy-MT2 参考 `refs.jsonl` 及其审计 `refs_audit.json`、参考窗口 `windows_test_ref.jsonl`、`windows_summary.json`、`voices_offline_v6/`；`data/diarist_alimeeting_refs_v1/`：DiariST 的 `test.txt`、`dev.txt`，对齐后的人工参考窗口 `windows_{test,eval}_{ref,fullref}_human.jsonl`（即 `RT_ALI` 和锁定测试集的参考），`align_report*.json`，`SOURCE*.md` | 11,787 / 0.09 GB（压缩后 30 MB） | 路线 A、B、C |
| `mist/alimeeting_session_audio` | tar（1） | `data/alimeeting_{si,eval_si}_v1/session_audio/near_mix/`：20 + 8 场会议的近场混合音频 | 28 / 1.72 GB | 路线 A、B（Talker 输入准备）；路线 C 只有 `alieval_paper_json` 用它统计时长 |
| `mist/online_v6_windows` | tar（1） | `data/online_v6_20261031/`：重叠研究的在线窗口（En→Zh 3,387、Zh→En 3,365、AliMeeting 2,837 个，带音频 `audio/` 和后验 `post/`）、子集窗口和 `subset_meetings.json` | 19,189 / 2.78 GB | 路线 A（7.11 节）、C（从 `hyp.jsonl` 重算 8.6 节） |
| `mist/overlap_study` | tar.zst（1） | 重叠研究 6 个系统的最终 `hyp.jsonl`（`eval_outputs/uniss_qwen3_omni_v1/gstar_v7_20261101/on_{zh2en,en2zh,ali}_S2dl_full/`、`gstar_v8_20261103/runs/on_{zh2en,en2zh,ali}_S2dlnosd/`）和全部分数文件 `gstar_v8_20261103/scores_ov2/`（174 个） | 180 / 0.06 GB | 路线 C |
| `mist/provenance_extras` | tar.zst（1） | 几个冻结宏和不编译表的输入：`eval_outputs/uniss_qwen3_omni_v1/gstar_v6_20261031/causality/cuts_v2.jsonl`（`v6:caus:*`）、`logs/mist_w3po_v1/joint/wb/summary{,_base}.tsv`、`logs/mist_w3po_v1/joint_v2p{,l}_*.log`、`EO/joint/joint_v2p{,l}_*/selection.json`（`macros_v10.tex` 的其余键）、`gstar_v8_20261103/runs/on_ali_S2dllag2/`（`v8:lag:ali:*`） | 30 / 0.02 GB | 路线 C（第 9.1 节；PDF 不依赖它，只用来把这些文件重新生成到逐字节相同） |
| `mist/v8_appendix_inputs` | tar.zst（1） | 重叠研究附录的非音频输入 `eval_outputs/uniss_qwen3_omni_v1/gstar_v8_20261103/{b5,b6,b7,b8,c2,latency}/`（`make_tables_v8.py` 写 `macros_v8.tex` 时读它们） | 142 / 0.05 GB（压缩后 4.5 MB） | 路线 C（重新生成 `macros_v8.tex`，第 9.1 节） |
| `mist/decode_outputs` | tar.zst（3） | `EO/decode/` 和 `EO/speech/` 下全部非音频文件（去掉了 wav、flac、mp3、npy、pt）：各 run 的 Thinker 输出 `hyp*.jsonl`、`score_text.json`、`score_asr.json`、语音转写 `hyp_asr.jsonl`；Talker 输入 `talker_in/{items,blocks}.jsonl`，Talker 结果 `talker/results.jsonl`（每个语音块的文本、开始时刻和时长）、`asr_speech_merged.jsonl`；A′ 在训练会议上的解码 `decode/train16_*`，训练会议的 Talker 输入和候选 `speech/train16_*/{talker_in,talker_cands}`；`decode/dev_crf_v2p_s3000_finalpost_s8_c2g06/hyp.jsonl`；各作业的日志。也包含很多不属于本文的 run，可以忽略。98 个对照 run 的 `EO/speech/` 部分不在这里，在 `mist/control_speech_text` 里 | 43,880 / 27.23 GB（压缩后 2.0 GB） | 路线 B（6.7 节 (c) 重建 CRF 行、8.8 节）、C |
| `mist/control_speech_text` | tar.zst（1） | 98 个对照 run 的 `EO/speech/<run>/` 下全部非音频文件（`talker_in/`、`talker/results.jsonl`、ASR 转写、日志）：三个测试集上的固定偏移 `__rlc1q0s{2,3,4,6,8,10}`、预算扫描 `__rlplemk1b0{1,2,4}`、quality-only `__rlbonk1`、v22 不用的 `__rllocalk1`（各两个种子），两个 dev 集上的 `__rlc1q0s{2,3,4}`、`__rlplemk1b0{1,2,4}`、`__rlplemcrf{,2}`。作者本地磁盘上这些目录已删除，是从备份的 tar 里取出的 | 8,918 / 9.23 GB（压缩后 0.58 GB） | 路线 C（PA 对照的语音侧数字） |
| `mist/analysis_intermediates` | tar.zst（2） | 第 8 节后处理和分析的中间文件：`EO/joint/{v11f_analysis,alieval_analysis,post_review_v10,post_review_v11_s4000}/{lat,pauses,quality}/`、`EO/joint/table1_v14/lat/`（各行、各基线的延迟单元，停顿，UTMOS/SIM）；`EO/v11_metrics/{asr2,asr2_deloop,scores,scores_deloop,comet}/`（第二识别器转写、扩展打分、COMET）；`EO/crf/t_eval/`（文本延迟，含 `textlat*.json`） | 5,747 / 10.04 GB（压缩后 0.83 GB） | 路线 C（不重算就能用作者的中间结果；也用来核对自己重算的结果） |

HF 上**没有**的：Qwen3-Omni、UniSS 和第 2.4 节其余公开模型（从公开来源取）；AMI 的 `Mix-Headset` 会议音频（En→Zh 的 Talker 输入准备要用，见 R.2）；AliMeeting 的原始数据（只在从头重建 5.10、5.11 节的目录时需要）；所有 Talker 输出的 wav（重新转写、UTMOS、SIM 要用；仅 98 个对照 run（`mist/control_speech_text`）就有约 1.1 TB，不发布）；对照 run 中 PA 对照（固定偏移、预算扫描、quality-only）的 UTMOS/SIM（作者没有算过）。剩下的缺口见 12.1 节。

### R.2 路线 A、B 都要做的准备

（路线 C 只要第 3.2 节的两个环境和 4.2 节的目录布局，见 R.5 节。）

1. **环境和公开模型。** 第 3.2 节的六个环境；第 2.4 节的公开模型放到表里的“期望位置”；第 2.5 节的第三方代码。Megatron-LM 两条路线都要：除了训练，合并脚本 `merge_thinker_gstar.py` 导入的 `thinker_gstar_model.py` 第 27 行也 `from megatron.core...`，编排脚本的解码命令也带 `PYTHONPATH=.:third_party/Megatron-LM`；seamless_communication、X-Translator、DiariST 打分代码只有对应的基线和 DiariST 表才要。两个放在仓库里的公开模型可以这样取（2026-12-20 在干净环境里用过；当天 Qwen3-Omni 的 HF 版本合并出的 deadline Thinker 和作者磁盘上的逐字节相同，所以没有记录 revision 不影响复现）：

   ```bash
   hf download Qwen/Qwen3-Omni-30B-A3B-Instruct --revision 26291f793822fb6be9555850f06dfe95f2d7e695 --local-dir pretrained_models/Qwen3-Omni-30B-A3B-Instruct
   hf download cmots/UniSS --revision 3f71386f9035cfc81dea6ddc4e69fa5281cb7838 --local-dir pretrained_models/UniSS
   ```

   Megatron-LM（2.5 节）：`git clone https://github.com/NVIDIA/Megatron-LM.git third_party/Megatron-LM && git -C third_party/Megatron-LM checkout 4bf7fca050ae55ef58e299003fd12d769aac81e0 && git -C third_party/Megatron-LM apply ../../training/patches/megatron_full_validation_scalar_eval_iters.patch`。
2. **AMI 会议音频（`ihm_mix`）。** 只有 En→Zh 的 Talker 输入准备（`gstar_talker_v6 prep --session ihm_mix`，取说话人的音色提示）和第 5 节的数据构建要用。下面是 `data/ami_multispk_si_v1/tools/ami_download.sh` 里 `ihmmix` 部分的循环（重建：去掉了断点续传的大小比较；这个脚本的另一部分连作者的内部存储，所以没放进 git）。`meetings.json` 来自 ami-zh 数据集，也已在 git 里。

   ```bash
   D=data/ami_multispk_si_v1; out=$D/session_audio/ihm_mix; mkdir -p $out
   for m in $(python3 -c "import json;print(' '.join(sorted(json.load(open('$D/meetings.json')))))"); do
     f="$out/$m.Mix-Headset.wav"; [ -s "$f" ] && continue
     curl -sS --fail -C - --retry 20 --retry-delay 30 --max-time 3600 -o "$f.part" \
       "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/$m/audio/$m.Mix-Headset.wav" && mv "$f.part" "$f"
   done
   ls $out/*.Mix-Headset.wav | wc -l   # 应为 171；不够就再运行一遍循环
   ```

   2026-12-20 在干净环境里实测：AMI 镜像对连续请求经常返回 HTTP 503，不带重试的循环 171 场里只下到一小部分，所以上面加了 `--retry`（curl 对 503 默认按临时错误重试）和“已下载就跳过”；先写 `.part` 再改名，这样中断后留下的半个文件不会被当成已下载（再次运行时 `-C -` 从断点续传）。实测加重试后连续下载了 120 场，没有一场失败，但镜像限速，171 场要 2–3 小时。只复现路线 A 的测试集时，只需要 16 场测试会议（`meetings.json` 里值为 `test` 的键）。

3. **AliMeeting。** 直接用 HF 上的两个 bundle（A1 一起下载）：`mist/alimeeting_refs` 给出 `data/alimeeting_si_v1`、`data/alimeeting_eval_si_v1` 的文本部分和说话人后验，以及 `data/diarist_alimeeting_refs_v1`；`mist/alimeeting_session_audio` 给出会议音频 `session_audio/near_mix`。Talker 输入准备（会议音频和后验 `diar/nemotron_lowlat`）、打分参考（`RT_ALI`、`windows_eval_ref_human.jsonl`）和重叠研究的机器翻译参考就都是作者的原件。以前的一个缺口也随之消失：`Test_Ali` 的参考窗口按 Hy-MT2 译文的审计结果剔除话语（`build_alimeeting_test.py` 的 `windows` 阶段），而 Hy-MT2 在不公开的路径上，克隆者无法逐条重建；现在 `refs.jsonl`、`refs_audit.json` 和参考窗口都随 bundle 发布。AliMeeting 的 Thinker 解码只用 `mist/windows` 里现成的窗口。
   只有想从头重建这些目录时，才需要从 OpenSLR 119 下载 `Test_Ali`、`Eval_Ali` 到 `data/raw/alimeeting/`，按 5.10、5.11 节构建（DiariST 的 `test.txt`、`dev.txt` 已在 bundle 里，下载地址和 sha256 仍记在 git 里的 `SOURCE*.md`）；那样做时机器翻译参考仍然受 Hy-MT2 的限制。bundle 不含两个目录下的 `audio/`（参考窗口的切片音频）：本指南查过的 v22 解码、Talker 输入准备和打分脚本都不读它。
4. **路径前缀。** 行文件、窗口文件、A′ 调度文件、AliMeeting 的参考窗口、Talker 输入 `talker_in/items.jsonl` 里存的是作者机器上的绝对路径（`<作者的 $J>/projects/UniSS/...`，已打开文件确认）。如果你的 `$R` 不是这个路径，在解包之后统一替换（重建；作者 `$J` 的字面值取自 `joint_lib.sh` 第 3 行，本指南不重复它；不存在的目录 `grep` 会报一句错并跳过）：

   ```bash
   OLD=$(sed -n 3p experiments/mist_w3po_v1/scripts/joint_lib.sh | cut -d= -f2)/projects/UniSS
   [ "$OLD" = "$PWD" ] || grep -rlF --include='*.jsonl' "$OLD" data/ami_multispk_si_v1 eval_outputs/mist_w3po_v1/data \
     eval_outputs/mist_w3po_v1/crf data/alimeeting_si_v1 data/alimeeting_eval_si_v1 data/diarist_alimeeting_refs_v1 \
     data/online_v6_20261031 eval_outputs/mist_w3po_v1/detector_v1 eval_outputs/mist_w3po_v1/joint/windows_zh2en_chunk_dev5 \
     | xargs -r sed -i "s#$OLD#$PWD#g"
   ```

   复刻了 4.2 节的目录布局时 `OLD` 等于 `$PWD`，这一步什么也不做。脚本里写死的 `$J`、解释器路径等不受这一步影响（4.3 节）。`mist/decode_outputs` 解出的 `EO/speech/*/talker_in/items.jsonl` 也带这个前缀，只有拿它们重跑 Talker（例如 6.7 节 (b) 的采样）时才需要把 `eval_outputs/mist_w3po_v1/speech` 加进上面的目录列表；路线 C 的打分和分析只读文本和时间字段，不需要替换。

### R.3 路线 A：从发布的权重复现

**A1. 下载并解包**（`hf download` 的用法来自各仓库 README；`--include` 的写法是重建）：

```bash
pip install -U "huggingface_hub>=0.36"
hf download happyjason/simul-s2st-checkpoints --local-dir hf_ckpt --include "shared/*" "mist/*"
hf download happyjason/simul-s2st-ami-zh --repo-type dataset --local-dir data --include "ami_multispk_si_v1/*"
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_train \
  --include "mist/windows*" "mist/alimeeting_*" "mist/online_v6_windows*"   # mist/windows* 同时匹配 windows 和 windows_extra
for t in hf_train/mist/{windows,alimeeting_session_audio,online_v6_windows}-*.tar; do tar -xf "$t"; done
for t in hf_train/mist/{windows_extra,alimeeting_refs}-*.tar.zst; do zstd -dc "$t" | tar -xf -; done
for t in data/ami_multispk_si_v1/*/post.tar; do tar -xf "$t" -C "$(dirname "$t")"; done   # post.tar 的成员是 post/...
```

`--include` 只按 HF 上的文件名匹配，所以每个 pattern 都以 `*` 结尾，好同时匹配 `.tar`、`.tar.zst` 分片和 `.index.tsv`。`mist/online_v6_windows`（2.78 GB）只有重叠研究的重新解码（7.11 节）要用，不做可以去掉。然后做 R.2 第 4 步的路径替换。

**A2. 把权重放回脚本期望的路径**（重建；对照表在 `scripts/hf/README_checkpoints.md`，目录关系和 `scripts/hf/stage_checkpoints.sh` 相反）：

```bash
H=$PWD/hf_ckpt
mkdir -p eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext
ln -s $H/shared/talker_t1c eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500
for d in $H/mist/thinker_lora/thinker_gstar_*; do
  mkdir -p checkpoints/uniss_qwen3_omni_v1/$(basename $d); ln -s $d/iter_* checkpoints/uniss_qwen3_omni_v1/$(basename $d)/; done
mkdir -p checkpoints/mist_w3po_v1/joint_v8h6k_20261113T073658Z
ln -s $H/mist/thinker_lora/joint_v8h6k_20261113T073658Z/iter_0006000 checkpoints/mist_w3po_v1/joint_v8h6k_20261113T073658Z/
for d in $H/mist/a_prime/*; do
  mkdir -p eval_outputs/mist_w3po_v1/crf/train/$(basename $d)/ckpt; ln -s $d/step_* eval_outputs/mist_w3po_v1/crf/train/$(basename $d)/ckpt/; done
for d in $H/mist/talker/*; do
  mkdir -p eval_outputs/mist_w3po_v1/talker_crf/$(basename $d); ln -s $d/export* eval_outputs/mist_w3po_v1/talker_crf/$(basename $d)/; done
```

**A3. 合并 Thinker**（每个合并模型约 66 GB，只用 CPU）。前六条是 `U/scripts/run_thinker_gstar.sh` 末尾的合并命令代入各运行的 `BASE`（6.2–6.4 节）得到的（重建）；deadline Thinker 的合并和恒等检查点是 6.5 节的命令原样。

```bash
J=$(sed -n 3p experiments/mist_w3po_v1/scripts/joint_lib.sh | cut -d= -f2)   # 本指南命令里的 $J（0.1 节），下面各节同
export PYTHONPATH=.:third_party/Megatron-LM
PY=$J/conda_envs/qwen3omni/bin/python; MG=experiments/uniss_qwen3_omni_v1/training/merge_thinker_gstar.py
CK=checkpoints/uniss_qwen3_omni_v1; EU=eval_outputs/uniss_qwen3_omni_v1; Q=pretrained_models/Qwen3-Omni-30B-A3B-Instruct
merge() { CUDA_VISIBLE_DEVICES= $PY $MG --checkpoint-dir $CK/$1/$2 --rank 32 --alpha 64 --base $3 --out $EU/$1/thinker_merged; }
merge thinker_gstar_o2_20261029b             iter_0002000 $Q
merge thinker_gstar_o2nosd_20261029b         iter_0002000 $Q
merge thinker_gstar_s2dl_20261029b           iter_0003000 $EU/thinker_gstar_o2_20261029b/thinker_merged
merge thinker_gstar_s2dl_zh2en_3k_20261030   iter_0003000 $EU/thinker_gstar_o2_20261029b/thinker_merged
merge thinker_gstar_s2dlnosd_en2zh_v8        iter_0003000 $EU/thinker_gstar_o2nosd_20261029b/thinker_merged
merge thinker_gstar_s2dlnosd_zh2en_v8        iter_0003000 $EU/thinker_gstar_o2nosd_20261029b/thinker_merged
RUN_ID=joint_v8h6k_20261113T073658Z; O2=$EU/thinker_gstar_o2_20261029b/thinker_merged
CUDA_VISIBLE_DEVICES= $PY experiments/uniss_qwen3_omni_v1/training/merge_thinker_gstar.py \
  --checkpoint-dir checkpoints/mist_w3po_v1/$RUN_ID/iter_0006000 --rank 32 --alpha 64 --base $O2 \
  --out eval_outputs/mist_w3po_v1/joint/$RUN_ID/merged_s06000/thinker_merged
$PY -m experiments.mist_w3po_v1.joint.identity_ckpt \
  --base eval_outputs/mist_w3po_v1/joint/$RUN_ID/merged_s06000/thinker_merged \
  --out eval_outputs/mist_w3po_v1/joint/$RUN_ID/merged_s06000/identity
```

2026-12-20 实测：每个合并在 CPU 上约 1 分钟；用 HF 上的 LoRA 合并出的 deadline Thinker（`merged_s06000/thinker_merged`，15 个分片和 `sd_proj.pt` 等全部文件）和恒等检查点与作者磁盘上的逐字节相同（只有 `identity/DONE` 标记不同）。

各合并模型的用途：`o2` 和 deadline Thinker——主表的 B、MIST、消融、PA 对照、锁定测试集；`o2nosd` 和两个 `s2dlnosd`——Cascade 和重叠研究的说话人盲一侧；两个 `s2dl`——重叠研究的带说话人 token 一侧，以及 A′ 解码训练会议（只在重建 CRF 行时需要）。只复现主表和消融时，前两条加 deadline Thinker 就够了（另外 Cascade 需要 `o2nosd` 和两个 `s2dlnosd`）。

**A4. 两个替代作者机器状态的文件**（重建）。很多编排脚本通过 `joint_lib.sh` 的 `en2zh_talker()` 从 `logs/mist_w3po_v1/en2zh/after_select.log` 里读 En→Zh PA Talker 的导出目录（`e2_baseline_plem.sh`、`v11_p01_factorial.sh`、`v21_p_fixedrate.sh`、`v22_p.sh`、`joint_test.sh` 等）。作者的原始日志 2026-12-21 已从 S3 备份找回，放在 `docs/reproduce/artifacts/mist/logs/mist_w3po_v1/en2zh/`，用发布的 Talker 时可以直接 `cp -rn docs/reproduce/artifacts/mist/logs .` 放回（它的第 31 行就是下面这一行）；重训时按下面的格式写出你自己的目录。计算时间回放的启动脚本等待一个 v22 不用的标记文件（7.12 节）。按脚本解析的格式写出它们：

```bash
mkdir -p logs/mist_w3po_v1/en2zh logs/mist_w3po_v1/joint/wb
echo "EN2ZH_TALKER_SELECTED iteration 400 (eval_outputs/mist_w3po_v1/talker_crf/talker_plem_en2zh_20261114T045019Z/export_i0400)" \
  > logs/mist_w3po_v1/en2zh/after_select.log
touch logs/mist_w3po_v1/joint/wb/WB_TEST_S4000_DONE
```

**A5. 解码、合成、打分**，按下面的顺序（每一步的完整命令和参数在括号里的小节）。编排脚本都先用 `--dry` 或 `DRY_RUN=1` 看一遍要启动的作业，再用 `setsid nohup ... &` 脱离终端运行（7.0 节）。

1. deadline Thinker 的文本解码：三个测试集（7.2 节）和两个 dev（7.2 节末尾）。先核对 `$DEC/<文本run>/score_text.json` 的 tcpBLEU 接近 25.02 / 41.15 / 21.43（第 11 节）；重新解码不会和作者的输出逐比特相同，分数会有约 0.1 的出入（12.7 节）。
2. B（`__t1c`，7.5 节），两个方向的 dev 也跑一遍（`--set dev`）。
3. 读级合并和 MIST：`bash experiments/mist_w3po_v1/scripts/e2_baseline_plem.sh`（7.5 节；它对 dev 两个方向和三个测试集都做）。
4. 消融和 PA 对照：先跑 7.6 节 dev 那一行（确定 `--speed-shift 8`），再跑 7.6 节表里的各个测试调用。预算扫描和 quality-only 用发布的 Talker 时，跳过 `v21_budget_sweep.sh` 的 `PHASE=train` 和 `v22b_bon_en2zh.sh` 的训练部分，只跑评测部分（7.6 节表里给的就是评测调用）。
5. 锁定测试集（7.7 节）。
6. 三个外部和同数据基线：SeamlessStreaming（7.8 节）、X-Translator（7.9 节）、Cascade（7.10 节）。
7. 重叠研究（7.11 节；窗口在 bundle `mist/online_v6_windows`，A1 已下载）。不想重新解码时，用 bundle `mist/overlap_study` 里作者的最终 `hyp.jsonl` 直接打分（R.5 节）。
8. 因果性检查和计算时间回放（7.12 节）。
9. 延迟、停顿、质量的后处理（8.3、8.4 节），第二识别器和 COMET（8.5 节），重叠研究打分（8.6 节），DiariST 官方指标（8.7 节），CRF 的 CPU 检查（8.8 节；训练会议的候选文件在 bundle `mist/decode_outputs` 里，下载见 R.5 的 C1），最后是 8.9 节的全部分析。
10. 表格：第 9 节的生成链（`make_tables_v18.py`），然后和 `generated/v20`、`generated/v21` 里的手工文件逐个比较数字；编译 PDF（第 10 节）；核对第 11 节的数字。

**路线 A 的实测结果**（2026-12-20，干净环境，两张 H200，权重全部来自 HF，公开模型来自各自的 HF 仓库；编排器加了 `--exclude` 只用这两张卡）：

| 步骤 | 结果 |
|---|---|
| A1–A3 下载、链接、合并 | 检查点下载约 0.5 分钟，两个公开模型约 2 分钟（66 GB）；deadline Thinker 和恒等检查点与作者的逐字节相同（见 A3） |
| R.2 第 2 步 AMI `ihm_mix` | 加重试后 16 场测试会议都能下到，抽查的两场与作者的文件逐字节相同；En→Zh 语音 run 的 `talker_in/{blocks,items}.jsonl` 和 `DROPPED.txt` 与作者的相同（`items.jsonl` 只差路径里的 run 名） |
| 7.2 AMI Zh→En 文本解码（8 个分片，约 50 分钟） | tcpBLEU 24.93（论文 25.02）；3,973 个窗口里 2,109 个和作者的输出相同；同一台机器上重复运行逐比特相同（12.7 节） |
| 7.2 AliMeeting 文本解码（只跑了第 5 个分片，2 场会议、314 个窗口；全集在两张卡上要两个多小时） | 把这两场换成重新解码的结果，全集 tcpBLEU 21.42（论文 21.43） |
| 7.5 MIST，AMI Zh→En（`--speech-from` 发布的读级合并文本，两个 TTS 种子） | tcpASR-BLEU 20.51 / 20.46，平均 20.49（论文 20.34 / 20.36，平均 20.35）；EndOffset 3.126 / 3.123 s（作者 3.128 / 3.124）。6,163 个语音块里 4,753 个时长和作者的完全相同，其余是 Talker 采样的差别（12.7 节） |
| 7.5 MIST，En→Zh（只跑了 TTS 种子 1，`--seeds 1`） | tcpASR-BLEU 32.23（作者这个种子 32.23，论文两种子平均 32.23）；EndOffset 2.904 s（作者 2.908） |

### R.4 路线 B：从发布的数据重训

**B1. 下载并解包训练数据**（在 A1 的基础上再取四个 bundle；重建）：

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_train \
  --include "shared/stage_a_source_subset*" "mist/ami_window_audio*" "mist/talker_crf_rows*" "mist/a_prime_sched*"
for t in hf_train/shared/stage_a_source_subset-*.tar hf_train/mist/ami_window_audio-*.tar \
         hf_train/mist/talker_crf_rows-*.tar hf_train/mist/a_prime_sched-*.tar; do tar -xf "$t"; done
```

然后重做 R.2 第 4 步（新解出的调度文件也要替换路径）。要按 B2 第 5 步的第二种做法从作者的候选文件重建 CRF 行，再按 R.5 的 C1 取 `mist/decode_outputs`（压缩后 2.0 GB）。权重只取 `shared/talker_t1c`（基础 Talker 的训练属于 QABC 论文，复现 MIST 用发布的这一份，12.4 节）：`hf download happyjason/simul-s2st-checkpoints --local-dir hf_ckpt --include "shared/*"`，按 A2 的第一行链接。不要把 HF 上的 MIST 检查点链接进来：训练脚本发现目标目录已存在时会拒绝运行。

ami-zh 数据集里已经有第 5 节产出的全部 AMI 行、窗口和后验，所以 5.3–5.8 节的构建可以跳过；要从头重建它们，按第 5 节做（中文会议的重配音是采样结果，重做会得到不同的数据集，见 12.7 节）。

**B2. 按依赖顺序训练**（每一步的命令原样在括号里的小节；每个 Thinker 训练结束后启动脚本自动合并，deadline Thinker 例外）：

1. 离线 Thinker 和它的说话人 token 置零版（6.2 节），行 `$D/e2e_gstar_bidir_v2/rows_train.jsonl`。
2. 两个单方向同传 Thinker（6.3 节）和两个说话人盲 Thinker（6.4 节），分别从第 1 步的两个合并模型继续。
3. deadline Thinker（6.5 节，从离线 Thinker 继续，6000 步），然后合并第 6000 步并生成恒等检查点（6.5 节）。
4. 两个 A′ Thinker（6.6 节），基座是第 2 步的两个单方向同传 Thinker，调度文件来自 `mist/a_prime_sched`（或按 6.6 节第一步重建）。Zh→En 用第 3000 步，En→Zh 用第 2000 步。
5. PA Talker 的训练行（6.7 节）。三种做法：
   - 直接用 `mist/talker_crf_rows` 里作者的行文件（推荐；候选采样是随机的，重做采样得到的行不会和作者的相同）；
   - 用 `mist/decode_outputs` 里作者的候选文件（`EO/speech/train16_*/talker_cands/cands_*.jsonl`）只重做 6.7 节 (c)：`talker_rows` 只用 CPU、不读 wav、代码里没有随机数，可以用 git 里的 `.pt.json` 核对行数、λ* 和预算（2026-12-20 实测：两个方向的 `.pt.json` 和作者的相同，Zh→En 111,487 行、En→Zh 190,995 行；`.pt` 里的后验只在浮点最后一位不同，Zh→En 约 1.5 分钟、En→Zh 约 2.5 分钟 CPU）；
   - 或者按 6.7 节 (a)(b)(c) 全部重做：A′ 解码训练会议、基础 Talker 采样候选、`talker_rows` 算 CRF 后验。
6. PA Talker、quality-only Talker、预算扫描 Talker（6.8 节）；En→Zh 的三类都另外导出第 400 步（6.8 节）。

**B3. 接路线 A**：从 A4 开始（A3 的合并已经由训练脚本做完，deadline Thinker 由 B2 第 3 步合并）。

**路线 B 的实测结果**（2026-12-20，干净环境；只验证每个阶段的数据能解析、文档里的命令能启动并完成几步，没有完整重训）：B1 的四个 bundle 解包后，四个 Thinker 训练行文件（`e2e_gstar_bidir_v2`、`e2e_gstar_stream_v1`、`e2e_gstar_stream_zh2en_v1`、`e2e_gstar_stream_bidir_v2` 的 `rows_train.jsonl`）和两个 A′ 调度目录里引用的 `audio`、`post` 路径全部存在。各阶段用两张卡、自己的 `RUN_ID` 跑几步：

| 阶段 | 命令 | 结果 |
|---|---|---|
| 6.2 离线 Thinker | `run_thinker_gstar.sh`，`NPROC=2 MBS=2 GBS=4 TRAIN_ITERS=4 WARMUP_ITERS=1 NO_MERGE=1` | 4 步完成并保存检查点，每步约 1.4 s，每卡约 62 GB |
| 6.5 deadline Thinker | 6.5 节的命令，同样改成两卡、4 步 | 完成（`init_merged: true`） |
| 6.6 A′（两个方向） | `DRY_RUN=1` 打印出的 `train_crf_sft.py` 命令，`STEPS=3`；En→Zh 用上面重建的直接调用 | 完成；Zh→En 读到 27,953 个窗口、188,853 个读入行，En→Zh 21,581 个窗口、143,168 行 |
| 6.8 PA Talker（两个方向） | `run_talker_crf.sh`，`CARDS=2,3 TRAIN_ITERS=60` | 完成训练和导出，导出目录的结构和发布的相同。注意 `--lr-warmup-iters 50` 写死在脚本里，`TRAIN_ITERS` 小于 50 时 Megatron 的学习率调度会断言失败 |

### R.5 路线 C：只重算表格（不用 GPU）

bundle `mist/decode_outputs` 和 `mist/control_speech_text` 里有论文各 run 的全部文本输出：Thinker 的 `hyp.jsonl`，文本和语音的分数文件，Whisper / Paraformer 对 Talker 语音的转写 `hyp_asr.jsonl`，Talker 的 `talker/results.jsonl`（每个语音块的文本、开始时刻和时长）。`mist/analysis_intermediates` 里有第 8 节后处理的中间结果：延迟单元、停顿、UTMOS/SIM、第二识别器转写、COMET、文本延迟。第 8 节的打分和分析只读这些文件（已按脚本核对：延迟只读解码目录、`results.jsonl`、窗口和参考窗口，停顿和语速只读 `results.jsonl`，cpASR-BLEU、DiariST 只读 `hyp_asr.jsonl` 和参考，UTMOS/SIM 和第二识别器的统计读 `quality/`、`asr2/` 下的输出），所以不用 GPU、权重和任何音频，就能重跑论文的全部统计分析和表格，再和 git 里的结果 JSON（2.2 节）逐项比较。只有“从音频重新算”的几步（重新识别、UTMOS/SIM、COMET 推理）和计算时间回放做不到，表在 C3。
要的环境：第 3.2 节的 `uniss-eval`，以及编排脚本里 `$PY` 指向的 `qwen3omni`（它只是在 `uniss-eval` 上覆盖三个包的 venv，不需要 GPU）；DiariST 表另外要 `s2st_baselines` 环境和 DiariST 官方代码（2.5 节）。目录布局按 4.2 节复刻，因为 `joint_lib.sh` 和后处理脚本里写死了 `$J`。不需要 R.2 第 4 步的路径替换。

**C1. 下载并解包**（重构；`--include` 和解包写法同 A1，`--wildcards`、`--exclude` 是 GNU tar 的选项）：

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_train \
  --include "mist/decode_outputs*" "mist/control_speech_text*" "mist/analysis_intermediates*" \
            "mist/overlap_study*" "mist/alimeeting_refs*" "mist/windows*" "mist/v8_appendix_inputs*" "mist/provenance_extras*"
hf download happyjason/simul-s2st-ami-zh --repo-type dataset --local-dir data --include "ami_multispk_si_v1/index/*" \
  "ami_multispk_si_v1/zh_mix_v8/*" "ami_multispk_si_v1/e2e_gstar_v1/*" "ami_multispk_si_v1/e2e_gstar_zh2en_v1/*"
for t in hf_train/mist/{decode_outputs,control_speech_text,alimeeting_refs,windows_extra,v8_appendix_inputs,provenance_extras}-*.tar.zst; do zstd -dc "$t" | tar -xf -; done
for t in hf_train/mist/windows-*.tar; do tar -xf "$t" --wildcards '*.jsonl' '*.json'; done   # 只取窗口文件，跳过音频和后验
# 作者的中间结果（不解 v11_metrics/asr2_deloop：v11_asr2_deloop 要自己重新生成它，原因见 C3 的 8.5 第二识别器一行）
for t in hf_train/mist/analysis_intermediates-*.tar.zst; do zstd -dc "$t" | tar -xf - --exclude='*/v11_metrics/asr2_deloop/*'; done
zstd -dc hf_train/mist/overlap_study-00000.tar.zst | tar -xf -        # 要从 hyp 重算重叠研究的分数时跳过这一行，按 C3 后面的做法解包
cp -rn docs/reproduce/artifacts/mist/paper docs/reproduce/artifacts/mist/logs .
```

下载量约 21 GB（train-data 约 19.8 GB，其中 `mist/windows` 的两个分片占 16.4 GB；ami-zh 的四个目录约 1 GB），解包出的文件约 48 GB（`decode_outputs` 27.2 GB、`analysis_intermediates` 10.0 GB、`control_speech_text` 9.2 GB）。ami-zh 那四个目录是参考窗口（`RT_AMI`、`RE_TEST`、dev 参考、`windows_test_fullref_v8.jsonl`）和打分时“计分单元全集”的来源：`reports/gstar_si_v6/meeting_score.py` 的 `universe()` 对 Zh→En 读 `$D/zh_mix_v8/utts/`，对 En→Zh 读 `$D/index/source_ihm`，对 AliMeeting 读 `data/alimeeting_{si,eval_si}_v1/utts/`（在 `mist/alimeeting_refs` 里）。

**C2. 自己重算延迟和停顿（可选）**（8.3、8.4 节；CPU）。C1 已经解出作者的 `lat/`、`pauses/`，C3 的分析直接读它们，这一步只在想独立核对时做。后处理脚本对已有的输出直接跳过，所以这时要把 `analysis_intermediates` 解到另一个目录（例如 `mkdir -p ref_ai && zstd -dc <分片> | tar -xf - -C ref_ai`）而不是仓库里，重算后和 `ref_ai/` 下的同名文件比较（重构）。不要在没有 GPU 的机器上直接运行 `v11_p01_postproc.sh` 或 `alieval_postproc.sh`：它们每个 run 都会走到 quality 一步，用 `nvidia-smi` 找空闲卡，找不到就每 60 s 重试，永远等下去（`pick_card()` 和 `until` 循环）。改用下面的命令：

```bash
# 消融和 PA 对照各行（重构：v21_postproc.sh 的用法换成全部行。它只做延迟，latu() 和 v11_p01_postproc.sh 的逐字相同，
# 缺 Talker 结果的 run 记一行 "missing talker results" 后跳过）
SETS="devz deve ami ali en" ROWS="R0:__t1c R1:__rlt1c R2:__rlc1s2 R3:__rlc1b1s2 R3p:__rlc1b1s8 R4:__rlplemk1 R5:__rlplem R6:__rlplemf \
  F2:__rlc1q0s2 F3:__rlc1q0s3 F4:__rlc1q0s4 F6:__rlc1q0s6 F8:__rlc1q0s8 F10:__rlc1q0s10 \
  B01:__rlplemk1b01 B02:__rlplemk1b02 B04:__rlplemk1b04 BON:__rlbonk1" bash experiments/mist_w3po_v1/scripts/v21_postproc.sh
# 三个基线（table1_lat.sh 的用法；run 名取自 table1_v1.json 的 systems 字段）
C=cascade_blind_s03000_rel__t1c
bash experiments/mist_w3po_v1/scripts/table1_lat.sh ami jtest_ami_seamless_default jtest_ami_xtranslator_level jtest_ami_xtranslator_default jtest_ami_$C jtest_ami_${C}_tts2
bash experiments/mist_w3po_v1/scripts/table1_lat.sh en jtest_en_seamless_default jtest_en_xtranslator_level jtest_en_xtranslator_default jtest_en_$C jtest_en_${C}_tts2
bash experiments/mist_w3po_v1/scripts/table1_lat.sh ali jtest_ali_seamless_default jtest_ali_xtranslator_default jtest_ali_$C jtest_ali_${C}_tts2
# 停顿（重构：v11_p01_postproc.sh 里 pauses 一步的命令，作用于每个测试集的全部 Talker 目录；作者的文件分成
# block_pauses_<集合>.jsonl 和 block_pauses_<集合>_rows2.jsonl 两批，分析脚本两种文件名都读）
. experiments/mist_w3po_v1/scripts/joint_lib.sh; A=$JO/v11f_analysis; RT1=joint_v8h6k_20261113T073658Z_s06000; mkdir -p $A/pauses
for s in ami ali en; do
  $PY -m experiments.mist_w3po_v1.evaluation.talker_block_pauses $(printf -- '--talker %s ' $SPD/jtest_b${s}_${RT1}__*/talker) \
    > $A/pauses/block_pauses_$s.jsonl
done
# 锁定测试集（重构：alieval_postproc.sh 的 latu() 和 pauses 两步，去掉 quality）
A=$JO/alieval_analysis; CW=$DD/windows_alieval_c2g06_chunk_v1/windows_dev_online.jsonl
REF=data/diarist_alimeeting_refs_v1/windows_eval_ref_human.jsonl
NB=jaev_b_joint_v8h6k_20261113T073658Z_s06000; NM=jaev_m_joint_v2p_20261113T120415Z_s03500_wbzm1; NM4=jaev_m4_joint_v2p_20261113T120415Z_s04000_wbzm1
for rs in b:${NB}__t1c e2:${NB}__rlplem m:${NM}__rlplem m4:${NM4}__rlplem; do
  row=${rs%%:*}; n=${rs#*:}
  for k in 1 2; do
    [ $k = 1 ] && r=$n || r=${n}_tts2
    for mode in perword blockstart; do
      mkdir -p $A/lat/$mode
      env LATU_MODE=$mode CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.lat_units_dump \
        experiments.mist_w3po_v1.evaluation.on_refset --ref-win $REF --dr ali \
        experiments.mist_w3po_v1.evaluation.speech_latency_lit --run $DEC/$r --talker $SPD/$r/talker --win $CW \
        --out $A/lat/$mode/aev_${row}_s$k.json
    done
  done
done
mkdir -p $A/pauses
$PY -m experiments.mist_w3po_v1.evaluation.talker_block_pauses $(printf -- '--talker %s ' $SPD/jaev_*/talker) > $A/pauses/block_pauses_aev.jsonl
```

`post_review_v10_analysis` 的延迟输入 `$JO/post_review_v10/lat/<模式>/<集合>_<系统>_s<种子>.json` 已在 `mist/analysis_intermediates` 里（192 个文件），但没有找到生成它的启动脚本（12.5 节）。要自己重算时，它的文档字符串说参数和 `joint_lib.sh` 相同，所以按 8.3 节三个集合各自的命令，对系统 b（`__t1c`）、e2（`__rlplem`）、m0（`jtest_m<集合>_joint_v2p_20261113T120415Z_s03500__rlplem`）、m（同一前缀加 `_wbzm1em1__rlplem`）的两个种子各跑一遍、把 `--out` 换成上面的路径即可（重构；四个系统的 run 都在 bundle 里）。

**C3. 打分和分析能做到哪一步：**

| 步骤 | 路线 C | 说明 |
|---|---|---|
| 8.1 tcpBLEU、tcpASR-BLEU | 能 | 分数文件已在 bundle 里；`score_run` 不覆盖已有的 `score_<kind>.json`，要独立复算某个 run，在 8.1 节的命令后加 `--tag _re`，它会另写 `score_text_re.json`、`score_asr_re.json`（重构；`--tag` 是脚本已有的参数），再和原文件比较。tcpASR-BLEU 用的是已发布的转写，不重新识别 |
| 8.2 cpASR-BLEU | 能 | 只读 `hyp_asr.jsonl` |
| 8.3 延迟；8.4 语速、停顿 | 能 | 作者的结果在 `analysis_intermediates` 里；自己重算见 C2 |
| 8.4 UTMOS、SIM | 能用作者的输出，不能重新算 | `analysis_intermediates` 里有 `quality/<run>/quality.json` 和 `.items.jsonl`：`v11f_analysis` 下 23 个 run（消融各行，即内部 R0–R6 和 R3p，第一个 TTS 种子；En→Zh 没有 R6）、`post_review_v10` 下 b、e2、m 三个系统、`alieval_analysis` 下 b、e2、m、m4。固定偏移、预算扫描、quality-only 这些对照行作者没有算 UTMOS（`v22_test.json` 等只有 R2、R3p、R4、R5 有 `utmos`）。重新算要 Talker 的 wav 和 GPU |
| 8.5 第二识别器 | 能用作者的输出，不能重新识别 | `v11_metrics/asr2/` 里有 18 个语音 run 的 `asr2_speech.jsonl` 和 `hyp_asr2.jsonl`，`v11_summarize`、`v11_asr2_deloop`、`metricsv_paper_json` 都能重跑；重新识别要纯语音 wav。三点（2026-12-20 实测）：① 它们的输出 `EO/v11_metrics/summary_v11_p14{,_deloop}.json`、`EO/v11_paper/metricsv.json` 已在 git 里，而这些工具拒绝覆盖，先把 git 里的这三个文件挪到别处（之后拿来比较），再按 8.5 节第 4、5 步的顺序运行；② `v11_asr2_deloop` 只在 `asr2_deloop/<run>/asr2_speech.jsonl` 不存在时才去循环并统计 `changed_utts`，bundle 里有作者的 `asr2_deloop/`，解出来再跑，`changed_utts` 是空的，`metricsv_paper_json` 随后报 `KeyError: 'jtest_ben_..._s06000__t1c'`，所以 C1 解包时排除了它（已经解出的，挪走整个目录再跑）；③ 这样跑出的两个 summary 和 `metricsv.json` 与 git 里的逐项相同，重新生成的 `asr2_deloop/` 36 个文件和 bundle 里的逐字节相同 |
| 8.5 `v11_metrics run` | 能 | CPU；作者的输出在 `v11_metrics/scores/` |
| 8.5 COMET | 能用作者的输出，重新推理要 GPU | `v11_metrics/comet/` 有作者的结果；`v11_comet.py` 默认在 `cuda:0` 上跑 `wmt22-comet-da` |
| 8.6 重叠研究 | 能 | 只出表：`cd paper/gstar_si_v8 && $J/conda_envs/uniss-eval/bin/python scripts/make_tables_v8.py`（`after_v8.py` 的第三步），读 bundle 里的 `scores_ov2/` 和 `mist/v8_appendix_inputs` 的 `gstar_v8_20261103/{b5,b6,b7,b8,c2,latency}/`。脚本最后一步读的 `paper/gstar_si_v8/generated/v6_extras.json` 现在在补充文件里（`cp -rn docs/reproduce/artifacts/mist/paper .` 一并放回），脚本正常结束（退出码 0，686 个宏）。实测（2026-12-20，干净环境）：`tab_v8_overlap.tex`、`tab_v8_ovmain.tex`、`tab_v8_reg.tex`、`fig_v8_overlap.tex`、`tab_v8_latency.tex`、`tab_v8_sched.tex` 和 v22 的 `generated/` 下同名文件逐字节相同，`v8_tests.json` 和作者的相同，`tab_overlap` 的 18 个数字和论文一致；再解开 `mist/provenance_extras`（含 `gstar_v8_20261103/runs/on_ali_S2dllag2/`）后，`macros_v8.tex` 与 v22 的副本逐字节相同（2026-12-20 干净环境实测；不解开它时只有 `v8:lag:ali:done` 一个宏不同，重跑得 0，作者的是 1439）；没有 `mist/v8_appendix_inputs` 时 `macros_v8.tex` 缺 `v8:b5`–`v8:b8` 这些键。v22 编译时只 `\input` 这个文件，正文和附录里没有任何 `\num{v8:...}`（`v8:b5`–`v8:b8` 只出现在不编译的 `sections/appendix_v8.tex`、`appendix_v10.tex` 里），所以它不影响 PDF（第 9.1 节）。从 `hyp.jsonl` 重算分数：见下 |
| 8.7 DiariST 官方指标 | 能 | 要 DiariST 代码和 `s2st_baselines` 环境（`diarist_eval.py` 写死了这两个路径），CPU |
| 8.8 CRF 的 CPU 检查 | 能 | `--cands` 用 `EO/speech/train16_crf_v2p_s3000_finalpost_c2g06/talker_cands/cands_*.jsonl`（En→Zh 是 `train16_en2zh_v2p_20261112T204539Z_s02000`，加 `--lang cmn --units char`），`--win` 用 6.7 节 (c) 的两个训练窗口 |
| 8.9 `table1_analysis` | 能 | 用 8.9 节重建的命令 |
| 8.9 `v11_factorial_analysis` | 能 | 用 8.9 节还原的 `--rows`，并且**保留** `R6:__rlplemf`（它在 AMI Zh→En 和 AliMeeting 上的 run 在 bundle 里；En→Zh 的 R6 当时就没有跑，`factorial_test_v1.json` 里 en 的 R6 只有 run 名）。**在 `v11f_analysis/quality/` 已解出之后运行**（C1 的解包已包含它）：git 里的 `factorial_test_v1.json` 带各行的 `utmos`、`sim` 和 UTMOS 的配对检验；脚本在每个对比里把 UTMOS 的自助重采样插在其他指标之后，少了 quality 文件，后面各对比的 95% 区间和自助 p 值都会和作者的不同（2026-12-20 实测：没有 quality 时 571 个数值不同；有 quality 时和 git 里的文件逐项相同） |
| 8.9 `v21_rate_analysis`、`v21_budget_analysis`、`v22_analysis` | 能 | 对照 run 的 Talker 结果在 `mist/control_speech_text` 里，延迟、停顿和 quality 在 `analysis_intermediates` 里（C1 已解出）。`v22_analysis` 的 `--crf` 参数是 `none`（8.9 节） |
| 8.9 `post_review_v10_analysis` | 能 | 延迟、停顿、quality 都在 bundle 里（UTMOS 的重采样排在最后，有没有 quality 不影响其余数字） |
| 8.9 `alieval_analysis`、`alieval_paper_json` | 能 | 文本 LAAL 读的 `EO/crf/t_eval/<文本run>/textlat_chunk_<文本run>.json` 在 `analysis_intermediates` 里；`alieval_paper_json` 用 `soundfile` 统计 `data/alimeeting_eval_si_v1/session_audio/near_mix/*.wav` 的时长，要另外下载 `mist/alimeeting_session_audio`（1.72 GB）并解包 |
| 8.9 `factorial_paper_json`；7.12 节的 `wallclock_paper_json` | 前者能；后者不能 | 计算时间回放和因果性检查要 GPU 重跑，`EO/v11_paper/wallclock.json` 在 git 里。`factorial_paper_json`、`alieval_paper_json` 也拒绝覆盖 git 里的 `EO/v11_paper/{factorial,alieval}.json`，同样先挪走。实测 `factorial.json` 逐项相同；`alieval.json` 的所有数字相同，但 git 里那份的文字是生成后手工改过的（表里系统名更短、`v11:ae:verdict` 里 WA 那句被拆成单独的宏 `v11:ae:wa`），脚本重跑得到的是改之前的措辞 |
| 第 9 节表格、第 10 节 PDF | 能 | 生成链本身就是 CPU 脚本。论文的 `tab:pacontrols`、`fig:crf`、消融表的对照行、`tab:speech`、`tab:metricsv11`、`tab:alieval` 的所有列现在都能从 bundle 重新算到结果 JSON 这一级 |

**从 `hyp.jsonl` 重算重叠研究的分数**（重构；两条命令是 `after_v8.py` 的第二、三步，合并分片的第一步因为 `hyp.jsonl` 已存在会跳过）。`rescore_existing.py` 对已有的输出文件直接跳过，所以解包时先排除 `scores_ov2/`，作者的分数另放一处用来比较；它还要旧的在线窗口，多下一个 `mist/online_v6_windows`（2.78 GB，只取窗口文件）：

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_train --include "mist/online_v6_windows*"
tar -xf hf_train/mist/online_v6_windows-00000.tar --wildcards '*.jsonl' '*.json'
zstd -dc hf_train/mist/overlap_study-00000.tar.zst | tar -xf - --exclude='*/scores_ov2/*'
mkdir -p ref_ov2 && zstd -dc hf_train/mist/overlap_study-00000.tar.zst | tar -xf - -C ref_ov2 --wildcards '*/scores_ov2/*'
python reports/gstar_si_v8/rescore_existing.py --jobs 24
cp -rn ref_ov2/eval_outputs/uniss_qwen3_omni_v1/gstar_v8_20261103/scores_ov2/. eval_outputs/uniss_qwen3_omni_v1/gstar_v8_20261103/scores_ov2/
cd paper/gstar_si_v8 && python scripts/make_tables_v8.py
```

`rescore_existing.py` 只为 bundle 里有 `hyp.jsonl` 的 6 个系统重算（`tasks()` 跳过不存在的旧系统）；`cp -rn` 只把其余旧系统的作者分数补进来，不覆盖重算的结果。重算的文件可以和 `ref_ov2/` 下的同名文件直接比较（`<集合>_on_S2dl*.json`、`<集合>_on_<集合>_S2dlnosd*.json`）。2026-12-20 在干净环境里跑过：16 个重算文件的全部分数和作者的相同，唯一的差别是 `lag_values` 列表里几对相等时刻的条目先后互换（排序的并列顺序），`make_tables_v8.py` 的输出不变。所以 `scores_ov2/` 就是 `rescore_existing.py` 写的。

**路线 C 的实测结果**（2026-12-20，在只有 git 克隆和 HF 下载的干净环境里，按本节命令；比较时忽略 JSON 里的输出路径字段）：

| 步骤 | 和作者的输出比较 |
|---|---|
| 8.1 `score_run --tag _re`：三个文本 run，B 和 MIST 的两个种子，三个测试集 | 全部 tcpBLEU、tcpASR-BLEU 和逐会议的值相同（文本 25.02 / 41.15 / 21.43）；只有 `lag_values` 里相等值的先后不同。语音 run 目录自己的 `score_text.json` 指向未合并的文本 hyp，所以在语音目录上重算文本分得到的是读级合并后的值（例如 24.99），这是预期的 |
| 8.9 `table1_analysis` | `table1_v1.json` 逐项相同 |
| 8.9 `v11_factorial_analysis`（解出 quality 之后）、`v21_rate_analysis`、`v21_budget_analysis`、`v22_analysis`（test、test_b）、`post_review_v10_analysis`、`alieval_analysis` | 逐项相同 |
| 8.5 `v11_summarize`、`v11_asr2_deloop`、`metricsv_paper_json`；8.9 `factorial_paper_json` | 逐项相同（`alieval_paper_json` 数字相同、措辞不同，见上表） |
| 8.8 `local_teacher`、`grid_sensitivity`、`v21_rate_structure`（两个方向，输出 `EO/talker_crf/v23_local/{precheck,grid}_*.json`、`v21_check1/*.json`）；6.7 节 (c) `talker_rows` | 前三者的 JSON 逐项相同；重建的两个行文件 `.pt.json`（行数、λ*）相同，`.pt` 里的浮点数只在最后一位不同（求和顺序） |
| 8.3 延迟（R0、R5，种子 1，perword 和 blockstart，三个集合） | 12 个 JSON 的数值全部相同；`.units.jsonl` 内容相同、行序不同 |
| 8.6 重叠研究 | 见上表和上一段 |
| `generated/v21` 的三个手工文件 | `tab_ablation`、`tab_pacontrols` 的全部数字等于 `factorial_test_v1.json`、`v22_test.json`、`v22_test_b.json` 里的值四舍五入到两位（R2 在 AliMeeting 上的 17.485 写成 17.49，按 Python 的 `round` 是 17.48）；`tab_pacontrols` 的固定偏移 +2…+4 和预算各行等于 `v21_rate_final.json`、`v21_budget_v1.json` 的值，恰好落在 …5 上的几处舍入方向不一致（pace +4 的 19.845、17.485 写成 19.84、17.48，预算 −0.4 s 的 31.505、17.825 写成 31.50、17.82，而 R2 的 17.485 写成 17.49），差都不超过 0.005；`fig_crf` 的坐标是 `v22_test.json`、`v22_test_b.json` 里 `paired` 的配对差（例如 `F2` 的点 = `R4-R2` 减 `R4-F2`），逐点相同 |
| 第 9.1 节整条生成链：`make_tables_v8.py`、`make_tables_v10.py`、`make_tables_v11.py`、`make_tables_v14.py`、`make_tables_v18.py`，以及 `tab_data` 的 `data_stats()` | PDF 实际读入的每个生成文件都重新生成或核对过，结果见 9.1 节的表；把能重新生成的文件换成重跑的版本再编译，22 页 PDF 的文本和仓库里的 `main.pdf` 逐页相同 |
| 第 9 节 `make_tables_v18.py`；第 10 节 PDF | `generated/v18` 逐字节相同；pdfLaTeX 编出的 22 页 PDF 与仓库里的 `main.pdf` 文本逐页相同 |

**路线 C 做不到的**：从音频重新算的几步，即重新识别（Whisper、Paraformer、第二识别器）、UTMOS/SIM、COMET 推理（后者要 GPU）；只能用作者发布的这些输出。计算时间回放和因果性检查要 GPU 重跑。PA 对照行的 UTMOS 作者没有算过，论文里也没有。

---

## 0. 记号与术语

### 0.1 路径缩写

| 缩写 | 含义 |
|---|---|
| `$R` | 仓库根目录（克隆出来的目录）。 |
| `$J` | 脚本里写死的上层根目录。它的字面值在 `experiments/mist_w3po_v1/scripts/joint_lib.sh` 第 3 行（`J=...`）。作者机器上 `$R = $J/projects/UniSS`。本指南不重复这个字面值，一律写 `$J`。 |
| `M` | `experiments/mist_w3po_v1`（本论文的主代码目录；`mist_w3po` 是项目内部代号）。 |
| `U` | `experiments/uniss_qwen3_omni_v1`（模型定义、Megatron 训练入口、Talker 推理、数据构建脚本）。 |
| `SB` | `experiments/s2st_baselines_v1`（外部基线）。 |
| `EO` | `eval_outputs/mist_w3po_v1`（本论文几乎所有输出）。 |
| `DEC` | `EO/decode`（每个解码 run 一个子目录：文本假设 `hyp.jsonl`、语音转写假设 `hyp_asr.jsonl`、分数）。 |
| `SPD` | `EO/speech`（每个语音 run 一个子目录：`talker_in/` 输入、`talker/` 合成结果）。 |
| `D` | `data/ami_multispk_si_v1`（AMI 相关的全部数据）。 |

`gstar_si`、`gstar`、`mist_w3po`、`uniss_qwen3_omni` 都只是目录名里的历史代号，没有别的含义。

### 0.2 模型与组件：论文名称和仓库内部名称

| 论文里的名称 | 仓库内部名称 / run id | 说明 |
|---|---|---|
| Thinker | — | 文本侧模型：Qwen3-Omni-30B-A3B-Instruct 的音频编码器和文本 LLM，加 LoRA（秩 32，α 64，作用在 48 层的 q/k/v/o 上）。输入会议音频和说话人 token，输出“先说话人、后时间戳”的译文片段。 |
| speaker tokens（说话人 token） | `sd`、`sd_proj.pt` | 冻结的 Nemotron-3 流式说话人日志模型（diarizer）每 80 ms 输出 8 个说话人槽位的后验，经一个投影层加到 Thinker 的音频表示上。 |
| Talker | — | 语音侧模型：UniSS 的语言模型，生成 BiCodec 语义 token，再解码成波形。 |
| base Talker（基础 Talker） | `T1c`，目录 `eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss` | 所有语音实验的起点 Talker。不是公开模型（见 2.4 节）。 |
| offline Thinker（离线 Thinker） | `O2`，run `thinker_gstar_o2_20261029b` | 整窗离线训练的 Thinker，是其他 Thinker 的初始化。 |
| 离线、说话人 token 置零 | `O2-nosd`，run `thinker_gstar_o2nosd_20261029b` | 只用作“说话人盲 Thinker”的初始化。 |
| 单方向同传 Thinker | `S2-dl` 或 `v8`；run `thinker_gstar_s2dl_20261029b`（En→Zh）和 `thinker_gstar_s2dl_zh2en_3k_20261030`（Zh→En） | 重叠研究里“带说话人 token”的系统，也是 A′ 的初始化。 |
| speaker-blind Thinker（说话人盲 Thinker） | `s2dlnosd`；run `thinker_gstar_s2dlnosd_en2zh_v8`、`thinker_gstar_s2dlnosd_zh2en_v8` | 说话人 token 置零训练。重叠研究的对照，也是级联基线（Cascade）的 Thinker。 |
| deadline Thinker | run `joint_v8h6k_20261113T073658Z` 的第 6000 步 | 双向联合训练的同传 Thinker。系统 B 和 MIST 的文本都来自它。 |
| （论文附录只说“单独训练的单方向同传 Thinker”） | `A′`、`SerialCRF v2′`；run `crf_v2p_20261110T075131Z` 第 3000 步（Zh→En）、`en2zh_v2p_20261112T204539Z` 第 2000 步（En→Zh） | 只用来给 PA Talker 的训练会议解码文本。它是在单方向同传 Thinker 上再用 `serial_v2p` 目标训练得到的，见 6.6 节和 12.6 节。 |
| playback-queue CRF（播放队列 CRF） | `PL-EM`、`plem`、`playback_lattice` | 以“播放积压”为状态的线性链模型（80 ms 网格，积压上限 8 s，101 个状态）。它在延迟预算约束下给每个语音块的候选合成结果算后验，这个后验是 PA Talker 的训练目标。 |
| PA Talker | `plem` Talker；`EO/talker_crf/talker_plem_20261111T001759Z/export`（Zh→En）、`EO/talker_crf/talker_plem_en2zh_20261114T045019Z/export_i0400`（En→Zh） | 论文用名：在播放队列 CRF 后验上训练的 Talker，输入里多一个“积压 token”。 |
| quality-only Talker（λ=0） | `bon`；`EO/talker_crf/talker_bon_20261111T062620Z/export`、`EO/talker_crf/talker_bon_en2zh_v22/export_i0400` | 对照：训练目标里去掉延迟项。 |
| 预算扫描 Talker | `talker_plem_{zh2en,en2zh}_b0{1,2,4}_v21` | 对照：延迟预算改成 −0.1 / −0.2 / −0.4 s（主设置是 −0.3 s）。 |
| fidelity score f | `si_ctc_scorer` | wav2vec2 CTC 识别器对候选语音的打分，用于“二选一”（best of two）。 |

### 0.3 系统名称

| 论文里的系统 | 组成 |
|---|---|
| SeamlessStreaming | 外部基线（内部编号 E7）。 |
| X-Translator | 外部基线（内部编号 E8）：流式 ASR + MT + TTS 的级联。 |
| Cascade | 同数据级联基线（内部编号 E9）：说话人盲 Thinker + 因果重标说话人 + 基础 Talker。 |
| B | deadline Thinker 的文本 + 基础 Talker，固定语速，每块合成一次。也是消融表的 R0 行。 |
| MIST | deadline Thinker 的文本 + 读级合并 + 按积压调语速 + PA Talker + 二选一。也是消融表的 R4 行。 |

### 0.4 测试集、窗口和协议

| 名称 | 含义 |
|---|---|
| AMI Zh→En | AMI 的 16 场测试会议，源语音是重新合成的中文会议（5.3 节），目标是英文。run id 里写作 `ami`。 |
| AMI En→Zh | 同样 16 场测试会议的原始英文音频，目标是中文。run id 里写作 `en`。 |
| AliMeeting | AliMeeting 的 `Test_Ali`（20 场），Zh→En。run id 里写作 `ali`。 |
| locked test（锁定测试集） | AliMeeting 的 `Eval_Ali`（8 场），此前从未解码过，只跑一次。内部名 `AliEval`，run id 前缀 `jaev_`。 |
| dev | AMI 的验证会议。`devz` 是 Zh→En，`deve` 是 En→Zh。 |
| dev5 | 5 场验证会议（ES2011a、IB4003、IB4011、IS1008c、TS3004b），只用于快速检查和选检查点。 |
| 参考窗口（reference windows） | 按参考标注切的窗口（间隔 1.0 s，最长 20 s），用于训练和作为打分参考。 |
| 在线检测窗口，内部名 `c2g06` | 只用 diarizer 后验切的窗口：任一槽位后验超过 0.5 时开窗，静音 0.6 s 或满 20 s 时关窗。所有 dev 和 test 的解码都用它。 |
| chunk 协议窗口（`*_chunk_v1`） | 同一批窗口，但把“检测到”的时刻换成按块到达的时刻。只在算延迟时使用。 |
| 读级合并（read-level merge），后缀 `_rl` | 把同一次读入产生的同一说话人的相邻片段合并成一个语音块。 |
| TTS 种子 | 每个语音 run 合成两次：默认种子 20261021，第二次种子 20261109（后缀 `_tts2`）。表里的语音数字是两次的平均（或合并统计）。 |

### 0.5 run id 的命名

`DEC` 和 `SPD` 下的目录名形如 `jtest_b<集合>_joint_v8h6k_20261113T073658Z_s06000<后缀>`。

- `jtest_` 是测试集 run；`jdev_bz_`、`jdev_be_` 是 dev 的 Zh→En、En→Zh；`jaev_b_` 是锁定测试集。
- `b` 表示“deadline Thinker 直接解码”这一行（仓库里另有 `m` 行，不属于 v22）。
- `<集合>` 是 `ami`、`en` 或 `ali`。
- `_s06000` 是第 6000 步。
- 下文把 `jtest_b<集合>_joint_v8h6k_20261113T073658Z_s06000` 简写为 `<文本run>`。

语音层的变体用后缀区分。下表的“语速和选择”是相对 `si_infer` 的公共参数（7.3 节）而言的。前六行里除 `__rlt1c` 外的五种已经和对应 run 的 `talker/results.jsonl` 里记录的参数核对过；其余几行来自编排脚本的代码，它们的语音目录已经打包到作者的备份存储，没有逐个核对。

| 后缀 | 论文里的行 | 文本 | Talker | 语速和选择 |
|---|---|---|---|---|
| `__t1c` | R0 = B | 未合并 | 基础 | `--speed-policy fixed`，一个样本 |
| `__rlt1c` | R1 | 读级合并 | 基础 | 同上 |
| `__rlc1s2` | R2 | 读级合并 | 基础 | `--speed-policy queue --speed-shift 2`（论文的语速规则），一个样本 |
| `__rlplemk1` | R3 | 读级合并 | PA | 规则语速 + `--backlog-token`，一个样本 |
| `__rlplem` | R4 = MIST | 读级合并 | PA | 规则语速 + `--backlog-token --select-k 2`，按 f 二选一 |
| `__rlc1b1s8` | “rule tuned to MIST's rate, base Talker” | 读级合并 | 基础 | `--speed-shift 8 --select-k 2`（8 是在 dev 上选的） |
| `__rlc1q0s{2,3,4,6,8,10}` | pace +2 … +10 | 读级合并 | 基础 | `--queue-shift-per-s 0 --speed-shift N`（固定偏移，没有积压项） |
| `__rlbonk1` | quality only (λ=0) | 读级合并 | quality-only | 同 R3 |
| `__rlplemk1b0{1,2,4}` | budget −0.1 / −0.2 / −0.4 s | 读级合并 | 预算扫描 | 同 R3 |

---

## 1. 论文检验什么

### 1.1 任务和主张

任务是多说话人会议的同声传译（语音到语音）：系统边听边输出带说话人标签的译文语音，听众按一条播放队列顺序听到。论文检验三件事。

1. 把 diarizer 的说话人后验作为 token 喂给 Thinker，比“说话人盲模型 + 事后重标说话人”在重叠语音上更好（重叠研究，Table `tab:overlap`）。
2. 一个播放层（读级合并、按积压调语速、在播放队列 CRF 后验上训练的 PA Talker、二选一）在不改文本的前提下，同时提高 tcpASR-BLEU 并缩短听到译文的延迟（消融，Table `tab:ablation`、`tab:pacontrols`、Figure `fig:crf`）。
3. 整个系统 MIST 在三个测试集上优于两个外部基线、一个同数据级联和自己的基线 B（主表 `tab:main`），并在一个锁定测试集上复核（`tab:alieval`）。

### 1.2 系统、对照和测试集一览

| 实验 | 系统或变体 | 测试集 |
|---|---|---|
| 主表 `tab:main`、显著性 `tab:syssig`、`fig:tradeoff` | SeamlessStreaming、X-Translator、Cascade、B、MIST | AMI Zh→En、AMI En→Zh、AliMeeting |
| 重叠研究 `tab:overlap`、`tab:reg8` | 单方向同传 Thinker（带说话人 token）对说话人盲 Thinker + 重标；只比文本 | 同上三个集合（AliMeeting 用机器翻译参考） |
| 消融 `tab:ablation` | R0–R4，外加两个 R3 的对照 | 同上 |
| PA Talker 对照 `tab:pacontrols`、`fig:crf` | 固定偏移 +2…+10、quality-only、预算扫描、调到同语速的规则 | 同上 |
| 延迟分解 `fig:decomp`、`tab:decompfull` | B、MIST | 同上 |
| 语音质量 `tab:speech` | B、MIST（UTMOS、SIM、语速、停顿） | 同上 |
| 稳健性 `tab:robust`、`tab:metricsv` | B、MIST，用第二个识别器和 COMET 复核 | 同上 |
| 锁定测试集 `tab:alieval` | B、MIST | AliMeeting `Eval_Ali` 8 场 |
| DiariST 官方指标 `tab:diarist` | B、MIST、X-Translator | AliMeeting（DiariST 的 mini-session 切分） |
| SeamlessStreaming 细节 `tab:e7` | SeamlessStreaming、MIST | 三个集合 |
| 计算时间回放（附录 `app:online`） | MIST 的 Thinker 和 Talker 的实时率 | 每个集合抽取的会议 |

### 1.3 只测不训规则

RealSI、ACL 60/60 和 AliMeeting 只作测试集，任何时候都不能用于训练、改写或调参。
这篇论文实际用到的是 AliMeeting（`Test_Ali` 和 `Eval_Ali`）；RealSI 和 ACL 60/60 没有出现在 v22 里，但同一条规则适用于整个仓库。
所有训练数据都来自 AMI 的训练会议（外加每个行文件 4,285 行单说话人行，来自 UniST，见 5.7 节）；所有选择（检查点、`--speed-shift 8`、En→Zh Talker 的第 400 步）都在 AMI 的验证会议上做。

---

## 2. 克隆后有什么、缺什么

### 2.1 克隆里有的

| 内容 | 位置 |
|---|---|
| 全部代码：模型、训练入口、解码、打分、编排脚本 | `experiments/mist_w3po_v1/`、`experiments/uniss_qwen3_omni_v1/`、`experiments/s2st_baselines_v1/`、`experiments/baselines_xtranslator_v1/`、`evaluation/`、`training/`、`scripts/gpu_queue/` |
| 早期阶段的作业文件和流水线脚本 | `reports/gstar_si_paper_v1/`、`reports/gstar_si_v6/` 到 `reports/gstar_si_v9/` |
| 预注册文档、结果文档、运行日志（文字版） | `reports/mist_w3po_v1/`（其中 `LOG.zh-CN.md` 是按时间记录的工作日志） |
| 论文源文件、参考 PDF、`main.bbl` | `paper/gstar_si_v22/`（244 个文件，约 2.9 MB；`main.pdf` 621 KB） |
| 少量结果 JSON（强制加入 git 的） | 见 2.2 节 |
| Megatron 的一行补丁 | `training/patches/megatron_full_validation_scalar_eval_iters.patch` |
| Seamless 环境的安装脚本和 `pip freeze` | `experiments/s2st_baselines_v1/seamless/{install_env.sh,env.sh,pip_freeze.txt}` |
| diarizer 环境的安装脚本 | `experiments/uniss_qwen3_omni_v1/scripts/setup_nemo_diar.sh` |
| 恢复软链接的脚本和清单 | `docs/migration/restore_symlinks.sh` 和同目录下的 `symlinks_*.tsv` 清单 |

### 2.2 克隆里已有的结果文件

`.gitignore` 忽略了 `data/`、`checkpoints/`、`runs/`、`eval_outputs/`、`logs/`、`pretrained_models`、`third_party/*`（只留一个与本文无关的子目录），以及 `*.pt`、`*.safetensors`、`*.wav` 等。
下面这些结果文件是例外，已经在 git 里，可以直接用来核对数字或重建表格。

| 文件 | 内容 |
|---|---|
| `reports/mist_w3po_v1/table1_v14/table1_v1.json` | 主表的全部数字和配对检验（`EO/joint/table1_v14/table1_v1.json` 的逐字节副本）。 |
| `EO/joint/v11f_analysis/factorial_test_v1.json` | 消融 R0–R4 和“调到同语速的规则”行。 |
| `EO/joint/v11f_analysis/v21_budget_v1.json` | 预算扫描。 |
| `EO/joint/v11f_analysis/v21_rate_final.json` | 固定偏移 +2、+3、+4。 |
| `EO/joint/v11f_analysis/v23_test.json` | 最近一次分析（含 local-only 教师 Talker 一行；这一行没有进论文的表）。 |
| `EO/talker_crf/v22_crfsel/{zh2en,en2zh}.json`、`EO/talker_crf/v23_local/*.json` | CRF 相关的 CPU 检查。 |
| `EO/v11_paper/{alieval,factorial,metricsv,wallclock,...}.json` | 附录若干表的最终数字和 LaTeX 片段。 |
| `EO/v11_metrics/summary_v11_p14{,_deloop}.json` | 第二识别器和 COMET 的汇总。 |
| `EO/diarist_eval/diarist_eval_v1.json` | DiariST 官方指标。 |
| `reports/mist_w3po_v1/e8_xtranslator_results/{level_gain_v1.json,input_gate_stats_v1.json,e8_summary_v1.json}` | X-Translator 的输入增益和汇总。 |
| `EO/joint/table1_v14/table1_v1.json`、`EO/joint/v11f_analysis/{v22_test,v22_test_b,v22_dev}.json`、`EO/joint/{post_review_v10,alieval_analysis}/analysis_v1.json`、`EO/joint/{test,dev}_summary_v1.json` | 主表、PA 对照、语音表、锁定测试集的分析输出和文本分数汇总（和指南一起加入 git）。 |
| `EO/e7_seamless/e7_summary_v1.json`、`EO/e9_cascade/{e9_summary_v1,table1_analysis_with_e9_v1}.json`、`EO/diarist_eval/diarist_eval_v1_extra_jtest_ali_xtranslator_default.json` | 三个基线的汇总和 DiariST 表的 X-Translator 行。 |
| `EO/talker_crf/rows/{plem,bon}.pt.json`、`EO/talker_crf/rows_en2zh/*.pt.json`、`EO/talker_crf/v21_check1/{zh2en,en2zh}.json`、`EO/crf/sched_{v1,en2zh_v1}/summary.json` | CRF 训练行和 A′ 调度文件的统计（行本身在 HF bundle 里）。 |
| `data/ami_multispk_si_v1/{meetings.json,zh_mix_v6/exclude.jsonl,tools/ami_verify_audio.py,tools/ami_coverage.py}`、`data/ami_multispk_si_v1/e2e_gstar_stream_bidir_v2/rows_train.jsonl.manifest.json`、`data/alimeeting_si_v1/meetings.json`、`data/diarist_alimeeting_refs_v1/SOURCE{,_dev}.md` | AMI 划分、v6 排除表、检查脚本、deadline Thinker 行文件的 manifest、AliMeeting 会议表、DiariST 参考的下载记录。 |
| `paper/gstar_si_v14/scripts/*.py`、`paper/gstar_si_v22/build.out` | 表格生成链要导入的旧版本脚本；参考编译日志。 |
| `EO/crf/train/{crf_v2p_20261110T075131Z,en2zh_v2p_20261112T204539Z}/args.json`、`EO/talker_crf/rows_budget/*.pt.json`、`EO/e8_xtranslator/level_gain_v1.json`、`docs/reproduce/artifacts/mist/paper/gstar_si_v8/scripts/*.py` | 2026-12-20 补进 git：A′ 实际生效的参数、预算扫描行的统计、X-Translator 增益（`e8_level_queue.py` 读这个路径）、重叠研究打分要导入的 20 个脚本（用 `cp -rn docs/reproduce/artifacts/mist/paper .` 放回原位）。 |

### 2.3 克隆里没有的：数据

`data/` 整个不在 git 里。下表给出公开来源和脚本期望的位置；构建步骤见第 5 节。

| 数据 | 公开来源 | 期望位置 |
|---|---|---|
| AMI 会议的 IHM 混合音频（`<会议>.Mix-Headset.wav`，171 场） | AMI 语料镜像 `https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/<会议>/audio/` | `$D/session_audio/ihm_mix/` |
| AMI 人工标注 1.6.2（词级时间） | AMI 语料官网的 `ami_public_manual_1.6.2.zip` | `$D/annotations/ami_public_manual_1.6.2.zip` |
| AMI 中文译文、译文的合成语音及其质检结果、中文重配音会议、diarizer 后验、全部行文件和参考窗口 | 来自仓库之外的一条内部流水线（5.2 节）和第 5 节的构建；现在都在 HF 数据集 `happyjason/simul-s2st-ami-zh`（R.1 节） | `$D/shards/target_ihm_en_zh/`、`$D/annotations/ihm_all/`、`$D/index/`、`$D/session_audio/zh_mix_v8/`、`$D/diar/`、`$D/e2e_*` |
| AMI 逐句 16 kHz 源音频（`$D/shards/source_ihm`） | 没有上传；它只是 `edinburghcstr/ami` 的 `ihm` 配置转成 16 kHz 单声道，只在 5.4 节第 1 步切窗口音频时用到，而切好的窗口音频已在 HF bundle `mist/ami_window_audio` 里 | `$D/shards/source_ihm` |
| 切好的窗口音频（训练行和 A′ 调度引用） | HF 数据集 `happyjason/simul-s2st-train-data` 的 bundle `mist/ami_window_audio` | `$D/{e2e_v0,e2e_gstar_v1,e2e_gstar_zh2en_v1}/audio/` |
| 在线解码窗口（dev、test、train16、锁定测试集），带音频和后验 | 同一数据集的 bundle `mist/windows`；Zh→En dev 的 chunk 窗口在 `mist/windows_extra` | `EO/data/windows_*`、`EO/detector_v1/windows_chunk_v1/`、`EO/joint/windows_zh2en_chunk_dev5/` |
| 重叠研究的旧在线窗口 | bundle `mist/online_v6_windows` | `data/online_v6_20261031/` |
| 单说话人训练行的音频（UniST） | 原始来源是 Hugging Face 数据集 `cmots/UniST`（CC-BY-NC-4.0；仓库 `README.md` 里有链接）；行文件引用的 79,704 条已解码成 FLAC，在 bundle `shared/stage_a_source_subset` 里 | `data/processed/simul_uniss_subsecond_v1/pilot_15shard/`（行文件里是绝对路径，见 R.2 第 4 步） |
| AliMeeting `Test_Ali`、`Eval_Ali`（原始数据） | OpenSLR 119；只在从头重建下一行的目录时需要 | `data/raw/alimeeting/Test_Ali`、`data/raw/alimeeting/Eval_Ali` |
| 由 AliMeeting 构建的测试目录（会议表、`utts/`、后验、机器翻译参考及审计、参考窗口、会议音频） | bundle `mist/alimeeting_refs`（文本和后验）和 `mist/alimeeting_session_audio`（`session_audio/near_mix`）；构建步骤见 5.10、5.11 节 | `data/alimeeting_si_v1/`、`data/alimeeting_eval_si_v1/` |
| AliMeeting 的人工英文参考（DiariST 发布）和对齐后的参考窗口 | DiariST 项目发布的 `test.txt`、`dev.txt`（CC BY-SA 4.0），下载地址和 sha256 记录在 `data/diarist_alimeeting_refs_v1/SOURCE.md`、`SOURCE_dev.md`（已在 git 里）；这两个文件和对齐结果 `windows_*_human.jsonl` 都在 bundle `mist/alimeeting_refs` 里 | `data/diarist_alimeeting_refs_v1/` |

### 2.4 克隆里没有的：模型

| 模型 | 用途 | 公开来源 | 期望位置 |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct（约 66 GB） | Thinker 的基座 | Hugging Face `Qwen/Qwen3-Omni-30B-A3B-Instruct`（作者没有记录 revision） | `$R/pretrained_models/Qwen3-Omni-30B-A3B-Instruct` |
| UniSS（含 BiCodec、tokenizer；约 5.4 GB） | Talker 的编解码器和 tokenizer | Hugging Face `cmots/UniSS` | `$R/pretrained_models/UniSS` |
| 基础 Talker `T1c`（约 3.7 GB） | 所有语音实验 | HF 模型仓库 `happyjason/simul-s2st-checkpoints` 的 `shared/talker_t1c/`（R.1 节）；它的训练链属于 QABC 论文，见 12.4 节 | `$R/eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss` |
| Nemotron-3-Diarization | 说话人后验 | Hugging Face `nvidia/Nemotron-3-Diarization`（`setup_nemo_diar.sh` 会下载） | `$R/pretrained_models/Nemotron-3-Diarization` |
| Whisper-large-v3 | 英文输出的 ASR | Hugging Face `openai/whisper-large-v3`，snapshot `06f233fe06e710322aca913c1bc4249a0d71fce1` | `$J/cache/huggingface/hub/models--openai--whisper-large-v3` |
| Paraformer-zh | 中文输出的 ASR | ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | `$J/cache/modelscope/models/iic--speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` |
| wav2vec2 CTC（英文） | f 打分（Zh→En） | Hugging Face `facebook/wav2vec2-large-960h-lv60-self` | `$J/evaluation_models/wav2vec2-large-960h-lv60-self` |
| wav2vec2 CTC（中文） | f 打分（En→Zh） | Hugging Face `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`，revision `99ccb2737be22b8bb50dcfcc39ad4d567fb90cfd` | `$J/models/wav2vec2-large-xlsr-53-chinese-zh-cn` |
| Parakeet-TDT-0.6B-v2 | 第二识别器（英文） | Hugging Face `nvidia/parakeet-tdt-0.6b-v2` | Hugging Face 缓存（`v11_asr2.py` 用 `from_pretrained`） |
| COMET `wmt22-comet-da`（依赖 `xlm-roberta-large`） | COMET 复核 | Hugging Face `Unbabel/wmt22-comet-da`、`FacebookAI/xlm-roberta-large` | `$J/cache/huggingface/hub/` |
| UTMOS（`utmos22_strong`） | 语音自然度 | torch.hub `tarepan/SpeechMOS` v1.2.0 | `$J/cache/torch/hub/` |
| WavLM 说话人验证 | SIM | Hugging Face `microsoft/wavlm-base-plus-sv` | `$J/evaluation_models/wavlm-base-plus-sv` |
| SeamlessStreaming（约 7.5 GB） | 基线 | Hugging Face `facebook/seamless-streaming`，commit `82746da73c2927b962e53ad2f723babf1ae0e0b5` | `$J/models/seamless-streaming` |
| X-Translator 的五个模型（约 23 GB） | 基线 | Hugging Face `NiuTrans/LMT-60-8B`（`c77b9bf3`）、`Qwen/Qwen3-ASR-1.7B`（`7278e1e7`）、`XRXRX/X-Voice`（`7f24fe77`，CC-BY-NC-4.0）、`charactr/vocos-mel-24khz`；ModelScope `iic/speech_campplus_sv_zh-cn_16k-common` | `$J/models/xtranslator/{LMT-60-8B,Qwen3-ASR-1.7B,X-Voice,vocos-mel-24khz,campplus}` |
| Qwen2.5-1.5B-Instruct | AMI 英文参考的规范化 | Hugging Face `Qwen/Qwen2.5-1.5B-Instruct` | `$R/pretrained_models/Qwen2.5-1.5B-Instruct` |
| Hy-MT2-30B-A3B-FP8 | AliMeeting 的机器翻译参考（只用于重叠研究和数据表） | 腾讯 Hy-MT2；作者没有记录公开 id | 路径写死在 `U/data_clean/translate_zh2en_refs.py` 的 `MODEL=`，指向一个内部共享文件系统，需要改。它的输出 `refs.jsonl` 已在 bundle `mist/alimeeting_refs` 里，用发布的数据复现时不需要这个模型 |

所有训练出来的检查点（Thinker、A′、PA Talker 等）不在克隆里，但已经放在 Hugging Face 模型仓库 `happyjason/simul-s2st-checkpoints`（R.1 节），包括基础 Talker T1c；也可以按第 6 节重新训练（T1c 的训练不在本指南里，见 12.4 节）。

### 2.5 克隆里没有的：第三方代码

| 代码 | 版本 | 期望位置 |
|---|---|---|
| Megatron-LM | GitHub `NVIDIA/Megatron-LM` commit `4bf7fca050ae55ef58e299003fd12d769aac81e0`，再打上 `training/patches/megatron_full_validation_scalar_eval_iters.patch`（这个补丁在 `--eval-iters 0` 时不起作用） | `$R/third_party/Megatron-LM` |
| NeMo Speech | GitHub `NVIDIA-NeMo/Speech`；作者机器上是 commit `d6b28a9d1e05fba0ae4e8bd3f1a0bbc6df2051a8`，但安装脚本用 `--depth 1` 克隆，**没有固定 commit** | `$J/softwares/NeMo-Speech` |
| seamless_communication | GitHub `facebookresearch/seamless_communication` commit `9a081e935c29c6b1e0e05bcbf3fcb623ad306524` | `$J/src_baselines/seamless_communication` |
| X-Translator 和 X-Voice 的代码 | commit `dc6a59a` 和 `817bcdd`；仓库地址记录在 `reports/s2st_baselines_v1/baselines_run_plan_xtranslator_v1.md` | `$J/research_sources/baselines_20261112/{X-Translator,X-Voice}` |
| DiariST 官方打分代码 | commit `2a95bfbdbcd0722606c5f126f4af711c0b6602d5`；仓库地址记录在 `M/evaluation/diarist_eval.py` 开头和 `reports/mist_w3po_v1/diarist_eval_results.zh-CN.md` | `$J/research_sources/diarist_20261116/DiariST` |
| stopes | GitHub `facebookresearch/stopes` commit `a4e75e8cb5b8eed629ac0056f301d32d8f194db2`；本文指标不用它，但 `uniss-eval` 环境里以可编辑方式装了它 | `$J/evaluation_deps/stopes-a4e75e8` |

### 2.6 Hugging Face 上的权重和数据

作者自训的模型、AMI 中文数据和训练数据分别在 `happyjason/simul-s2st-checkpoints`、`happyjason/simul-s2st-ami-zh`、`happyjason/simul-s2st-train-data` 三个仓库。内容、大小、下载和放置命令见开头的“复现路线（推荐）”（R.1–R.5 节）。合并后的 66 GB Thinker 没有上传，用 LoRA 和公开的 Qwen3-Omni 按 R.3 的 A3 重建。

---

## 3. 环境与硬件

### 3.1 硬件

作者的全部实验在一台机器上完成：8 张 NVIDIA H200（每张 143,771 MiB 显存，驱动 595.91.07，CUDA 13.2），2 颗 Intel Xeon Platinum 8488C（192 个逻辑核），约 2 TB 内存，Amazon Linux 2023。

显存占用决定了能否在别的卡上复现，下面是日志和脚本注释里记录的数字。

| 任务 | 每卡显存 | 出处 |
|---|---|---|
| Thinker 训练，micro-batch 8 | 峰值 63.6 GiB | `M/scripts/joint_stage1.sh` 的注释 |
| Thinker 解码（HF 代码，batch 16） | 按 64 GiB 规划，`--max-gib 120` | `M/scripts/thinker_t_eval_orch.py` 的 `apply_cap135` |
| Talker 推理（vLLM） | 每个引擎占一张卡显存的 10%（`--gpu-mem 0.1`） | `M/scripts/talker_crf_orch.py` 的 `EVAL_COMMON` |
| SeamlessStreaming 一个分片 | 约 15.5 GiB | `reports/mist_w3po_v1/LOG.zh-CN.md` |
| X-Translator：LMT / ASR / X-Voice | 20.7 / 13.0 / 约 1.8 GiB | `SB/xtranslator_multispk/e8_servers.py` 和结果文档 |

显存小于 80 GB 的卡需要把 Thinker 的 micro-batch 降到 4（说话人盲 Thinker 就是这样在 4 张卡上训练的，见 6.4 节），这会改变每步时间但不改变全局 batch。

### 3.2 软件环境

**完整的环境锁定清单（2026-12-21 补）**：13 个环境的完整 `pip freeze`、conda 显式清单（地址和 md5 已验证可下载）、venv 的叠加关系，以及作者机器的驱动和 CUDA 版本，都在 `docs/reproduce/envs/`，重建命令见那里的 README。所有公开模型的确切 revision 在 `docs/reproduce/envs/public_models.tsv`（已逐个向 HF 确认仍可下载）；不在 HF 上的 Paraformer、CAM++、AutoPCP 已镜像到 checkpoints 仓库的 `public_mirror/`。下表只列核心包。

版本来自作者机器上各环境的 `python -V` 和 `pip list`。脚本里引用环境的变量名列在最后一列。

| 环境（位置） | Python | 关键包 | 用途 | 脚本变量 |
|---|---|---|---|---|
| `$J/conda_envs/uniss-eval`（conda 环境，下面三个环境都以它的解释器为基础） | 3.12.13 | torch 2.6.0、torchaudio 2.6.0、transformers 4.53.1、tokenizers 0.21.4、vllm 0.8.5.post1、funasr 1.3.29、modelscope 1.38.1、sacrebleu 2.5.1、jieba 0.42.1、opencc-python-reimplemented 0.1.7、numpy 2.2.6、scipy 1.18.0、librosa 0.11.0、soundfile 0.12.1、flash_attn 2.8.3.post1 | 打分、Whisper 和 Paraformer 转写、CPU 分析 | `PYE`、`EPY` |
| `$J/conda_envs/qwen3omni`（在 `uniss-eval` 上用 `--system-site-packages` 建的 venv） | 3.12.13 | 只覆盖三个包：transformers 5.19.0、tokenizers 0.23.3、huggingface_hub 2.2.0；其余继承 `uniss-eval` | Megatron 训练、LoRA 合并、Thinker 解码、所有编排脚本 | `PY`、`PYM`、`ENV_ROOT` |
| `$J/venvs/vllm_omni_030`（独立 venv） | 3.12.13 | torch 2.13.0+cu132、vllm 0.30.0、vllm-omni 0.30.0、transformers 5.14.1、peft 0.21.2、numpy 2.3.5 | Talker 的 vLLM 推理（`si_infer`） | `PYV`、`VPY` |
| `$J/venvs/nemo_diar`（独立 venv） | 3.12.13 | torch 2.11.0+cu128、torchaudio 2.11.0+cu128、nemo-toolkit 3.1.0（可编辑安装，指向 `$J/softwares/NeMo-Speech`）、lightning 2.4.0、lhotse 2.0.0a6 | Nemotron-3 说话人后验；Parakeet 第二识别器 | `NPY` |
| `$J/venvs/s2st_baselines`（基于另一个 conda 环境的 Python 3.11） | 3.11 | torch 2.2.2、torchaudio 2.2.2、fairseq2 0.2.1、simuleval 1.1.4、numpy 1.26.4、sacrebleu 2.6.0、fire 0.7.1、seamless_communication（本地克隆安装） | SeamlessStreaming；DiariST 官方打分（`diarist_eval.py` 里写死用这个解释器） | `PYS` |
| `$J/venvs/xtranslator` | 3.12.13 | `qwen-asr[vllm]==0.0.6`（带来 vllm 0.14.0、transformers 4.57.6）、X-Voice（`--no-deps` 安装）、espeak-ng（commit `b0b605c8`，编译到 venv 的 `opt/espeak-ng`）、deepfilternet 0.5.6（从源码包编译） | X-Translator | `V` |

建环境时能用的、已在 git 里的文件：

| 环境 | 文件 | 说明 |
|---|---|---|
| `uniss-eval` | `experiments/evaluation/uniss_full198_phase2_phase3/requirements-evaluation.txt`、同目录的 `setup_eval_environment.sh`、仓库根目录的 `requirements.txt` | 只固定了核心包（sacrebleu、opencc、vllm、funasr、modelscope、torch、transformers），不是完整清单。 |
| `nemo_diar` | `bash experiments/uniss_qwen3_omni_v1/scripts/setup_nemo_diar.sh` | 建 venv、克隆 NeMo Speech、装 torch 2.11.0 cu128、下载 Nemotron 权重。 |
| `s2st_baselines` | `bash experiments/s2st_baselines_v1/seamless/install_env.sh`，核对用 `pip_freeze.txt` | 脚本假定 `$J/conda_envs/multi_speaker/bin/python3.11` 存在，并从 `$J/src_baselines/seamless_communication` 安装。 |
| `xtranslator` | 文字说明：`reports/s2st_baselines_v1/baselines_run_plan_xtranslator_v1.md`；完整清单 `docs/reproduce/envs/xtranslator/pip_freeze.txt` | 没有安装脚本；`pip freeze` 已从 S3 备份补出（2026-12-21）。 |
| `qwen3omni`、`vllm_omni_030` | `docs/reproduce/envs/{qwen3omni,vllm_omni_030}/` | 完整 `pip freeze` 已补（2026-12-21），按 `docs/reproduce/envs/README.md` 重建。 |

两个运行时要求，来自脚本本身：

- 启动任何会拉起 vLLM 的作业之前，`$J/venvs/vllm_omni_030/bin` 必须在 `PATH` 里，否则引擎在编译阶段因为找不到 `ninja` 而退出。编排脚本的 `ENV` 字符串已经这样设置（`M/scripts/finalpost_dev_orch.py`），手工运行 `si_infer` 时要自己加（`M/scripts/v23_local.sh` 里是 `export PATH=$J/venvs/vllm_omni_030/bin:$PATH`）。
- Megatron 训练通过 `PYTHONPATH=$REPO:$REPO/third_party/Megatron-LM` 找到 Megatron；这一行由训练启动脚本自己导出（`U/scripts/run_thinker_gstar.sh`）。

### 3.3 耗时

下面是日志里记录的实际耗时（8 张 H200；解码时卡和别的作业共用，所以解码时间偏长）。

| 步骤 | 耗时 |
|---|---|
| 离线 Thinker，2000 步，8 卡 | 1 小时 22 分（约 2.4 s/步） |
| 离线、说话人 token 置零，2000 步，8 卡 | 1 小时 33 分 |
| 单方向同传 Thinker，3000 步，8 卡 | En→Zh 2 小时 34 分；Zh→En 2 小时 47 分 |
| 说话人盲 Thinker，3000 步，4 卡 | 每个方向 7 小时 03 分（约 8.3–8.6 s/步） |
| deadline Thinker，6000 步，8 卡 | 4 小时 18 分，合并 1.5 分钟 |
| 一个 PA Talker，1200 步，4 卡 | 约 36 分钟 |
| deadline Thinker 文本解码 | AMI Zh→En 30 分；AMI En→Zh 1 小时 29 分；AliMeeting 7 小时 09 分 |
| SeamlessStreaming 三个集合 | 约 3.4 小时 |
| X-Translator | 不加增益约 3.9 小时；加增益（两个 AMI 集合）约 1.6 小时 |
| Cascade 三个集合（4 卡） | 约 5.4 小时 |

每个语音变体（8 个 Talker 分片 × 2 个种子，再加 ASR 和打分）的耗时没有单独记录。

---

## 4. 写死的绝对路径

### 4.1 问题有多大

仓库里的脚本大量写死了作者机器上的根目录 `$J`。按目录统计含有这个路径的已跟踪文件数：

| 目录 | 含写死路径的文件数 | 行数 |
|---|---|---|
| `experiments/mist_w3po_v1`（其中 `scripts/` 200 个文件；`voicecond/` 179 个文件与本文无关） | 390 | 1014 |
| `experiments/uniss_qwen3_omni_v1` | 49 | 128 |
| `experiments/s2st_baselines_v1` | 32 | 68 |
| `experiments/baselines_xtranslator_v1` | 15 | 24 |
| `reports/gstar_si_paper_v1` | 47 | 872 |
| `reports/gstar_si_v6` 到 `reports/gstar_si_v9` | 154 | 1365 |
| `scripts/gpu_queue` | 5 | 10 |
| `paper/gstar_si_v22` | 0 | 0 |

### 4.2 推荐做法：复刻目录布局

逐个文件改路径不现实。最省事的做法是让 `$J` 这个路径在你的机器上存在（真实目录或指向你的存储的软链接），并在它下面复刻同样的子目录：

```text
$J/projects/UniSS                  # 克隆到这里，即 $R
$J/conda_envs/{uniss-eval,qwen3omni}
$J/venvs/{vllm_omni_030,nemo_diar,s2st_baselines,xtranslator}
$J/cache/{huggingface,torch,modelscope,vllm_omni_030}
$J/models/{seamless-streaming,xtranslator,wav2vec2-large-xlsr-53-chinese-zh-cn}
$J/evaluation_models/{wav2vec2-large-960h-lv60-self,wavlm-base-plus-sv}
$J/softwares/NeMo-Speech
$J/src_baselines/seamless_communication
$J/research_sources/{baselines_20261112,diarist_20261116}
$J/evaluation_deps/stopes-a4e75e8
$J/work/mist_w3po_v1/tmp           # 编排脚本的 TMPDIR 和锁文件所在目录
```

`$J` 的字面值用下面的命令查看（不会启动任何东西）：

```bash
sed -n 3p experiments/mist_w3po_v1/scripts/joint_lib.sh
```

### 4.3 如果不能复刻布局，需要改什么

Shell 脚本里携带根目录的变量（括号里是赋值出现的次数）：

- 根目录和仓库：`J=`（53）、`R=`（8）、`REPO=`、Python 里的 `cwd=`（5）。
- 解释器：`PY=`（48，`qwen3omni`）、`PYM=`（4）、`PYE=` 和 `EPY=`（21，`uniss-eval`）、`PYV=`、`VPY=`、`VENV=`（15，`vllm_omni_030`）、`NPY=`（`nemo_diar`）、`PYS=`（`s2st_baselines`）、`V=`（`xtranslator`）。
- 缓存和临时目录：`HF_HOME`、`TORCH_HOME`、`VLLM_CACHE_ROOT`、`MODELSCOPE_CACHE`、`FAIRSEQ2_CACHE_DIR`、`TMPDIR=$J/work/mist_w3po_v1/tmp`、`LOCK=$J/work/mist_w3po_v1/*.lock`。
- 可以用环境变量覆盖的只有 `ENV_ROOT`（训练启动脚本 `U/scripts/run_thinker_gstar.sh`、`M/scripts/run_talker_crf.sh` 等；默认是 `qwen3omni` 环境）。这些启动脚本的仓库根目录是从脚本自身位置推出来的，不用改。

Python 文件里不能用环境变量覆盖的常量：

- `REPO = Path(...)`（11 个文件）、`PY = "..."`（9 个）、`J = "..."`（5 个），主要在 `M/scripts/*_orch.py`。
- 模型路径常量：`CTC`、`CTC_ZH`（`M/evaluation/si_ctc_scorer.py`）、`WAVLM`、`HUB`（`M/talker/talker_quality.py`）、`MODEL`（Whisper 的 snapshot 路径；Hy-MT2 的路径）、`MODEL_DIR`（`SB/seamless_multispk/run_e7.py`）、`CAMPPLUS`、`DIARIST`（`M/evaluation/diarist_eval.py`）。
- GPU 账本 `LEDGER = "logs/mist_w3po_v1/locks/pending.jsonl"`（`M/scripts/thinker_t_eval_orch.py`）是相对仓库根目录的路径，不用改。

### 4.4 其他和机器绑定的东西

- 数据的行文件（`rows_train.jsonl`）、参考窗口和在线窗口文件、A′ 的调度文件里存的是音频和后验的绝对路径（字段 `audio`、`post`；已打开 `e2e_gstar_bidir_v2`、`e2e_gstar_stream_v1`、`e2e_gstar_stream_zh2en_v1` 的行文件、`windows_test_c2g06_v1` 的窗口和 `sched_v1` 确认）。按第 5 节在复刻的布局下重新构建数据，路径自然一致；用 HF 上的文件时按 R.2 第 4 步替换路径前缀。
- 作者的备份工具不跟随软链接。从备份恢复后要运行 `docs/migration/restore_symlinks.sh` 重建软链接（环境的 `bin/python`、Hugging Face 缓存的 `snapshots/` 等）。全新搭建的环境不需要这一步。
- 很多启动脚本带有作者机器专用的“占卡”逻辑：等待特定的卡空出来、按 PID 停掉作者自己的占位进程、写 slot 文件（`M/scripts/joint_stage1.sh`、`M/scripts/takeover_train.sh`、编排脚本里的 `YieldOrch`、环境变量 `EXCLUDE_CARDS`）。这些逻辑只影响作业放在哪张卡上，不影响结果。在别的机器上，建议直接运行本指南给出的“实际生效的命令”，不要运行这些外层脚本；确实要用外层脚本时，先用它们的 `DRY_RUN=1` 或 `--dry` 打印将要执行的命令。
- `scripts/gpu_queue/holder_on.sh`、`holder_off.sh` 以及各处的 workload、keeper 脚本是用来占住空闲显卡的，和实验无关，可以忽略。

---

## 5. 数据

### 5.0 总览

数据分三块：AMI（训练、验证、两个测试集）、AliMeeting `Test_Ali`（测试集）、AliMeeting `Eval_Ali`（锁定测试集）。
AMI 的 171 场会议按语料自带的划分分成 137 场训练、18 场验证、16 场测试；测试会议是 EN2002a–d、ES2004a–d、IS1009a–d、TS3003a–d。
划分记录在 `$D/meetings.json`，没有脚本生成它；这个文件现在已在 git 里，HF 数据集 `happyjason/simul-s2st-ami-zh` 里也有一份。

**只测不训规则**（1.3 节）在数据构建里的体现：AliMeeting 的任何音频、转写和译文都不进入任何训练行；AMI 的 16 场测试会议只用来建测试窗口和参考；所有“选择”都只读验证会议。

下面各小节按依赖顺序排列。第一代构建脚本大多是手工运行的，命令只留在各脚本的文档字符串里，实际参数记录在输出目录的 `summary.json`；凡是这种情况都会注明“文档字符串”。所有命令都在 `$R` 下运行，CPU 步骤用 `uniss-eval` 环境的 Python。

### 5.1 AMI 原始数据

1. **会议音频。** 下载脚本是 `$D/tools/ami_download.sh`（含作者内部存储的路径，有意不放进 git；R.2 第 2 步抄了它下载会议音频的循环）。它的 `ihmmix` 部分对每场会议用 `curl` 从 AMI 语料镜像（2.3 节的地址）取 `<会议>.Mix-Headset.wav`，放到 `$D/session_audio/ihm_mix/`，共 171 个文件。
2. **人工标注。** `$D/annotations/ami_public_manual_1.6.2.zip` 是 AMI 公开人工标注 1.6.2 版。下载命令没有记录，从 AMI 语料官网取。
3. **逐句音频和译文。** 同一个下载脚本的 `s3` 部分从作者的内部存储拷贝上游流水线的产物（5.2 节），克隆者无法执行这一步。
4. **检查。** `$D/tools/ami_verify_audio.py` 写 `$D/reports/audio_check_rows.jsonl`，`$D/tools/ami_coverage.py` 写 `$D/reports/coverage_*`。后面的 `build_ami_ms_rows` 需要 `audio_check_rows.jsonl`。这两个脚本现在已在 git 里；下载脚本 `ami_download.sh` 没有加入（它含作者内部存储的地址），它的 `ihmmix` 循环抄在 R.2 第 2 步。

### 5.2 上游的翻译、质检和合成（不在仓库里）

AMI 每句话的中文译文、译文的合成语音和质检结果来自仓库之外的一条内部流水线（内部名 `speech_chain_all_local_en_zh_v1`）。仓库里只有文字描述，在 `docs/multi_speaker_si_plan.zh-CN.md` 的 3.3 节：

- 源数据：Hugging Face 数据集 `edinburghcstr/ami` 的 `ihm` 配置，revision `46f28f25`，转成 16 kHz 单声道。
- 三个机器翻译候选：Hy-MT2-30B-A3B-FP8、NiuTrans LMT-60-4B、MiLMMT-46-4B。
- 选择：XCOMET-XL 和 xlm-roberta-xl 打分，加 chrF 交叉指标，每句选一个。
- 合成：VoxCPM2，用这句话自己的源音频克隆音色。
- 质检：ECAPA 相似度、UTMOS、faster-whisper-large-v3 可懂度。

仓库里没有运行这三个翻译系统、质检或 VoxCPM2 的脚本。本仓库只消费它的输出：`$D/shards/source_ihm`（逐句 16 kHz 音频）、`$D/shards/target_ihm_en_zh`（译文合成语音）、`$D/annotations/ihm_all/{mt,mt_selection,tts,tts_selection,tts_whisper_error_rates,tts_quality_metrics}`、`$D/index/{source_ihm,chain_en_zh_ihm}`。
这是整个数据链里最大的缺口（12.2 节）。上游的合成语音在本文里只用于 En→Zh 行的质检门槛；Zh→En 的中文会议是用 Talker 重新配音的（5.5 节）。

### 5.3 英文参考的规范化

```bash
python -m experiments.uniss_qwen3_omni_v1.data_clean.normalize_ami_en --out data/ami_multispk_si_v1/en_norm_v1.jsonl
```

出处：`U/data_clean/normalize_ami_en.py` 的文档字符串。默认 `--model pretrained_models/Qwen2.5-1.5B-Instruct`，用 vLLM 跑（`--gpu-mem 0.3`）。输出 `$D/en_norm_v1.jsonl`（约 22 MB）。

### 5.4 En→Zh 的参考窗口和训练行

三步，前两步是文档字符串里的命令，第三步在启动脚本里。

```bash
# 1. 逐句行（随机种子 20261026）
python -m experiments.uniss_qwen3_omni_v1.data_clean.build_ami_ms_rows --out data/ami_multispk_si_v1/e2e_v0 \
  --manual data/ami_multispk_si_v1/annotations/ami_public_manual_1.6.2.zip
# 2. 参考窗口和离线行（种子 20261026；--gap 1.0 --max-win 20 --inside 0.9 是默认值）
python -m experiments.uniss_qwen3_omni_v1.data_clean.build_ami_gstar_si_rows --out data/ami_multispk_si_v1/e2e_gstar_v1
# 3. 流式行（种子 20261027）
PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.data_clean.build_ami_gstar_stream_rows --out data/ami_multispk_si_v1/e2e_gstar_stream_v1
```

- 第 1 步的 `--manual` 默认值指向仓库外的一个路径，必须像上面这样显式传入（`docs/migration/new_server_run_guide.zh-CN.md` 4.4 节是这样写的）。
- 第 2 步写出 `windows_{train,validation,test}_ref.jsonl`、`slot_map.json` 和离线的 `rows_train.jsonl`。这些参考窗口是论文数据表里 En→Zh 的行（21,581 / 3,203 / 2,375 个窗口），也是 En→Zh 的 dev 和 test 参考（`M/scripts/joint_lib.sh` 里的 `RE_TEST`）。
- 第 3 步出自 `U/scripts/run_gstar_stream.sh` 第 46 行。默认参数是 `--window 1 --lag 1 --keep-empty 0.5 --offline-share 0.2 --sd-share 0.15`：每 1 s 读一次、标签滞后 1 s、加入读入行数 20% 的整窗行和 15% 的单说话人行。单说话人行从第 2 步离线行文件里 `inst == "sd"` 的行中抽（`build_ami_gstar_stream_rows.py` 第 146 行），而那里一共只有 4,285 行，所以实际只加了 4,285 行（约 3.3%，不是 15%；12.6 节）。输出 128,879 行。
- 第 2、3 步都需要 5.6 节的说话人后验（`offline` 和 `lowlat` 两种预设）先算好。

### 5.5 中文 AMI 会议（Zh→En 的源语音）

Zh→En 的源语音是把每句中文译文用基础 Talker 以原说话人的音色重新配音，再按原会议的时间线混合出来的。

```bash
# 1. 每个说话人一段音色提示，以及待合成的条目（文档字符串；--max-s 8）
python -m experiments.uniss_qwen3_omni_v1.data_clean.build_ami_zh_revoice prep --out data/ami_multispk_si_v1/zh_revoice_v1
# 2. 生成作业文件并运行（8 张卡，队列是 scripts/gpu_queue/gpuq6.py）
python reports/gstar_si_paper_v1/make_revoice_jobs.py > reports/gstar_si_paper_v1/jobs/revoice_jobs.json
bash reports/gstar_si_paper_v1/run_revoice.sh
# 3. 混合、审计、说话人后验、Zh→En 参考窗口和离线行
V=v8 bash reports/gstar_si_paper_v1/run_zh_data_final.sh
# 4. Zh→En 流式行（文档字符串；种子 20261030）
python -m experiments.uniss_qwen3_omni_v1.data_clean.build_ami_gstar_stream_rows_zh2en --out data/ami_multispk_si_v1/e2e_gstar_stream_zh2en_v1
```

- 第 2 步的作业是：8 个 Talker 分片（`si_infer --model <T1c> --direction en2zh --window 1 --text-policy file --speed-policy fixed --history-ban 8 --max-model-len 16384 --gpu-mem 0.8`）、`scripts/gpu_queue/p80_speechonly.py`（裁掉静音得到纯语音 wav）、8 个 Paraformer 转写分片（`evaluation.asr_transcribe`）。Talker 是采样解码，种子是 `si_infer` 的默认值。
- 第 3 步（`run_zh_data_final.sh` 第 16–26 行）依次执行：
  - `build_ami_zh_mix mix --out $D/zh_mix_v8 --name zh_mix_v8 --clips-from <重配音>/results.jsonl --tempo-max 1.5 --tempo-min 0.8 --exclude $D/zh_mix_v6/exclude.jsonl --procs 48`
  - `build_ami_zh_mix audit --out $D/zh_mix_v8 --recheck <重配音>/asr.jsonl`
  - `MIX=zh_mix_v8 TAG=zh8 CARDS="0 1 2 3 4 5 6 7" bash reports/gstar_si_paper_v1/run_nemotron_zh.sh`
  - `audit_zh_diar --mix zh_mix_v8 --tag zh8 --out $D/zh_mix_v8/audit_diar.json`
  - `build_ami_gstar_zh2en_rows --out $D/e2e_gstar_zh2en_v1 --mix zh_mix_v8 --recheck <重配音> --diar "nemotron_{}_zh8"`（种子 20261029）
- 第 3 步依赖 `$D/zh_mix_v6/exclude.jsonl`（1.4 MB）。它来自更早一轮（v6）的 `mix` 加 `audit --write-exclude`，那一轮的命令没有记录（12.2 节）；文件本身现在已在 git 里，HF 数据集里也有。
- 句子级门槛（`$D/zh_mix_v8/audit.json`）：重配音的转写 CER > 0.3、内部静音 > 1 s、时长超过英文原句 3 倍的句子被剔除。`docs/zh_ami_data_audit.zh-CN.md` 第 4 节记录的结果是 123,353 句里保留 104,272 句。
- 会议级门槛（`audit_diar.json`）：13 场会议没通过说话人日志检查而被整场去掉，其中 10 场是训练会议、3 场是验证会议，测试会议一场都没去掉。Zh→En 因此是 127 / 15 / 16 场。
- 第 4 步的实际参数由输出目录的 `summary.json` 确认：`lowlat` 预设、`window 1`、`lag 1`、`keep_empty 0.5`、`offline_share 0.2`、`sd_share 0.15`。输出 160,957 行。

### 5.6 说话人后验（diarizer）

先建环境并下载权重：`bash experiments/uniss_qwen3_omni_v1/scripts/setup_nemo_diar.sh`。

`U/data_clean/dump_nemotron_posteriors.py` 对每场会议写一个 `.rttm` 和一个 `.post.pt`（fp16，80 ms 一帧，8 个槽位）。它有两种预设（第 24–27 行）：`offline`（264, 40, 340, 40, 300）和 `lowlat`（264, 264, 9, 4, 222）。`lowlat` 是论文里延迟 1.04 s 的流式配置，所有同传训练行和所有在线窗口都用它；`offline` 只用于离线行。

| 音频 | 命令出处 | 输出 |
|---|---|---|
| AMI 英文 | `U/scripts/run_nemotron_dump.sh` | `$D/diar/nemotron_{offline,lowlat}` |
| AMI 中文 | `reports/gstar_si_paper_v1/run_nemotron_zh.sh`，`MIX=zh_mix_v8 TAG=zh8` | `$D/diar/nemotron_{offline,lowlat}_zh8` |
| AliMeeting `Test_Ali` | `reports/gstar_si_paper_v1/make_v3_jobs.py` 第 79–81 行的作业 `ali_nemo_{offline,lowlat}`（`--data data/alimeeting_si_v1 --audio near_mix`） | `data/alimeeting_si_v1/diar/` |
| AliMeeting `Eval_Ali` | 同一个脚本，手工运行（`reports/mist_w3po_v1/LOG.zh-CN.md`） | `data/alimeeting_eval_si_v1/diar/` |

### 5.7 单说话人训练行

各 Thinker 行文件里的单说话人行取自 `data/si_thinker_selfdistill_v2/rows_train.jsonl`（183,200 行）。参数是 `--sd-share 0.15`，但受第 5.4 节离线行文件里单说话人行总数的限制，每个文件实际都是 4,285 行（En→Zh 流式 3.3%、Zh→En 流式 2.7%、离线双向 6.3%；按字段 `post` 缺失的行数统计）。
它由 `U/data_clean/build_thinker_selfdistill.py` 从更早的单说话人解码结果构建，音频是 UniST。文档字符串里的命令写的是 `_v1`；`_v2` 这一版的构建命令没有找到（12.2 节）。离线行文件 `e2e_gstar_bidir_v2` 和两个单方向流式行文件里各有 4,285 行单说话人行（音频路径不在 AMI 目录下的行），它们引用的 UniST 音频（`data/processed/simul_uniss_subsecond_v1/pilot_15shard/stage_a_source/parts/*/source_audio/*.flac`）在 HF bundle `shared/stage_a_source_subset` 里；`si_thinker_selfdistill_v2/` 目录本身在 bundle `qabc/adapter_rows` 里（QABC 用的那份）。

### 5.8 各 Thinker 的训练行

| 模型 | 行文件 | 行数 | 怎么来的 |
|---|---|---|---|
| 离线 Thinker 和它的说话人 token 置零版 | `$D/e2e_gstar_bidir_v2/rows_train.jsonl` | 67,795（32,854 En→Zh + 34,941 Zh→En） | `reports/gstar_si_paper_v1/run_bidir_pipeline.sh` 第 36–51 行的内联 Python：把 5.4 节和 5.5 节的离线行合起来，Zh→En 的 diarizer 窗口行降采样到 En→Zh 的数量，`random.Random(20261029)` 打乱。 |
| 单方向同传和说话人盲，En→Zh | `$D/e2e_gstar_stream_v1/rows_train.jsonl` | 128,879 | 5.4 节第 3 步 |
| 单方向同传和说话人盲，Zh→En | `$D/e2e_gstar_stream_zh2en_v1/rows_train.jsonl` | 160,957 | 5.5 节第 4 步 |
| deadline Thinker | `$D/e2e_gstar_stream_bidir_v2/rows_train.jsonl` | 960,000 | 见下 |

deadline Thinker 的行文件把两个方向的流式行交错成“每 64 行里 32 行 Zh→En、32 行 En→Zh”：

```bash
python -m experiments.mist_w3po_v1.joint.build_joint_v8_rows \
  --a data/ami_multispk_si_v1/e2e_gstar_stream_zh2en_v1/rows_train.jsonl \
  --b data/ami_multispk_si_v1/e2e_gstar_stream_v1/rows_train.jsonl \
  --out data/ami_multispk_si_v1/e2e_gstar_stream_bidir_v2/rows_train.jsonl --per-dir 480000
```

命令的形式来自 `M/joint/build_joint_v8_rows.py` 的文档字符串；`--per-dir 480000` 来自 `reports/mist_w3po_v1/joint_bidir_plan_prereg_v1.zh-CN.md` 第 21 行和输出旁边的 `rows_train.jsonl.manifest.json`（种子 20261026、block 32、输出的 sha256 以 `182087785e` 开头）。实际执行的那一行 shell 没有留下记录。
文件有 960,000 行，是按 15,000 步的上限准备的；论文的 6,000 步训练按文件顺序读，只用到前 384,000 行。

### 5.9 在线检测窗口和 chunk 协议窗口

窗口规则（`M/data/build_windows_zh2en.py` 的 `online_windows`）：任一槽位的 `lowlat` 后验超过 0.5 时开窗，静音 0.6 s 或满 20 s 时关窗，音频取 [开窗 − 0.2 s，最后活动 + 0.3 s]。
构建脚本都是 CPU 脚本，命令来自各自的文档字符串和预注册文档。输出都在 `EO/data/` 下。

| 集合 | 命令（前缀 `python -m experiments.mist_w3po_v1.data.`） | 输出目录 | 窗口数 |
|---|---|---|---|
| AMI Zh→En 测试 | `build_test_windows_c2 --set zh2en --gap 0.6 --out <目录>` | `windows_test_c2g06_v1` | 3,973（5.90 小时） |
| AliMeeting 测试 | `build_test_windows_c2 --set ali --gap 0.6 --out <目录>` | `windows_test_c2g06_v1` | 4,065（10.31 小时） |
| AMI En→Zh 测试 | `build_online_windows_en2zh --split test --gap 0.6 --out <目录>` | `windows_test_en2zh_c2g06_v1` | 5,126（7.30 小时） |
| Zh→En dev | `build_windows_zh2en --splits validation --gap 0.6 --out <目录>` | `windows_zh2en_c2g06_v1` | 3,618（15 场） |
| En→Zh dev | `build_online_windows_en2zh --split validation --gap 0.6 --out <目录> --dev5 <目录>` | `windows_en2zh_c2g06_v1`（和 `_dev5`） | 4,996（dev5 1,248） |
| Zh→En，PA Talker 训练 | `build_windows_zh2en --splits train --gap 0.6 --limit-meetings 16`（`reports/mist_w3po_v1/talker_crf_prereg_v1.zh-CN.md` 第 87 行） | `windows_zh2en_c2g06_train16_v1` | 5,613（15 场，1 场被跳过） |
| En→Zh，PA Talker 训练 | `build_online_windows_en2zh --split train16` | `windows_en2zh_c2g06_train16_v1` | 7,600（16 场） |
| 锁定测试集 | `alieval_build c2win`（5.11 节） | `windows_alieval_c2g06_v1` | 1,502（4.06 小时） |

chunk 协议的副本（窗口相同，只改“检测到”的时刻），只在算延迟时用：

```bash
python -m experiments.mist_w3po_v1.data.chunk_windows_set --set zh2en|ali --base-win <上表的测试窗口> --out <目录>
python -m experiments.mist_w3po_v1.data.chunk_windows_en2zh --base-win <En→Zh 的窗口> --out <目录> [--dev5 <文件>]
```

输出是 `EO/data/windows_test_c2g06_chunk_v1/{zh2en,ali}/windows_dev_online.jsonl`、`EO/data/windows_test_en2zh_c2g06_chunk_v1/windows_dev_online.jsonl` 和 `EO/data/windows_en2zh_c2g06_chunk_v1/`（文件名里的 `dev` 是历史遗留，内容是测试窗口）。Zh→En dev 的 chunk 窗口在 `EO/detector_v1/windows_chunk_v1`（4.6 MB），它的 dev5 子集在 `EO/joint/windows_zh2en_chunk_dev5`（0.7 MB）；这两个目录在 HF bundle `mist/windows_extra` 里（不在 `mist/windows` 里），dev 的延迟（`tab:decompfull` 的 dev 列、7.6 节 dev 阶段的语速比较）要用。

解码和打分脚本通过 `M/scripts/joint_lib.sh` 第 22–39 行的变量找到这些文件：

| 变量 | 文件 |
|---|---|
| `WT_AMI`、`WT_ALI` | `EO/data/windows_test_c2g06_v1/windows_test_online_{zh2en,ali}.jsonl` |
| `WT_EN` | `EO/data/windows_test_en2zh_c2g06_v1/windows_test_online_en2zh.jsonl` |
| `WT_AMIC`、`WT_ALIC`、`WT_ENC` | 上面三个的 chunk 副本 |
| `RT_AMI` | `$D/e2e_gstar_zh2en_v1/windows_test_ref.jsonl` |
| `RT_ALI` | `data/diarist_alimeeting_refs_v1/windows_test_ref_human.jsonl` |
| `RE_TEST` | `$D/e2e_gstar_v1/windows_test_ref.jsonl` |

两个手工步骤没有脚本：Zh→En 的 dev5 窗口文件（1,092 个窗口）和它的 chunk 副本是按 5 个会议 id 过滤出来的，只有一个 README 记了这件事（`EO/joint/windows_zh2en_chunk_dev5/README`，在 bundle `mist/windows_extra` 里）。

### 5.10 AliMeeting 测试集和参考

```bash
# 1. 准备 20 场 Test_Ali（文档字符串，手工运行）
python -m experiments.uniss_qwen3_omni_v1.data_clean.build_alimeeting_test prep --raw data/raw/alimeeting/Test_Ali --out data/alimeeting_si_v1
# 2. 说话人后验、机器翻译参考、参考窗口：reports/gstar_si_paper_v1/make_v3_jobs.py 第 78–89 行的作业
#    ali_nemo_{offline,lowlat}、ali_mt、ali_windows
# 3. 把 DiariST 的人工译文对齐到参考窗口
python3 reports/gstar_si_v9/align_diarist_refs.py
```

- `ali_mt` 是 `translate_zh2en_refs --items data/alimeeting_si_v1/mt_items.jsonl --out data/alimeeting_si_v1/refs.jsonl`，用 Hy-MT2 贪心解码；模型路径写死，需要改（2.4 节）。
- `ali_windows` 是 `build_alimeeting_test audit` 然后 `build_alimeeting_test windows`，写出 `data/alimeeting_si_v1/windows_test_ref.jsonl`（4,243 个窗口，7.49 小时）。这份机器翻译参考只用于重叠研究和数据表里 AliMeeting 的一行。
- 这一节三步的全部产物（`data/alimeeting_si_v1` 去掉 `audio/` 和日志的部分、`data/diarist_alimeeting_refs_v1`）都在 bundle `mist/alimeeting_refs` 里，会议音频在 `mist/alimeeting_session_audio` 里，用发布的数据时不需要重做（R.2 第 3 步）；5.11 节的 `data/alimeeting_eval_si_v1` 同样在这两个 bundle 里。
- 主表、消融和其他所有 AliMeeting 结果用的是人工参考：第 3 步读 `data/diarist_alimeeting_refs_v1/test.txt`，写 `windows_test_ref_human.jsonl`、`windows_test_fullref_human.jsonl` 和 `align_report.json`（16,358 条全部匹配；4,243 个窗口里有 9,730 条计分的话语）。

### 5.11 锁定测试集（`Eval_Ali` 的 8 场）

按顺序（来源：`M/data/alieval_build.py` 的文档字符串和 `reports/mist_w3po_v1/LOG.zh-CN.md`）：

```bash
python -m experiments.uniss_qwen3_omni_v1.data_clean.build_alimeeting_test prep --raw data/raw/alimeeting/Eval_Ali --out data/alimeeting_eval_si_v1
# 说话人后验：5.6 节表格最后一行
python -m experiments.mist_w3po_v1.data.alieval_build refs
python -m experiments.mist_w3po_v1.data.alieval_build audit
python -m experiments.uniss_qwen3_omni_v1.data_clean.build_alimeeting_test windows --out data/alimeeting_eval_si_v1
python -m experiments.mist_w3po_v1.data.alieval_build align
python -m experiments.mist_w3po_v1.data.alieval_build c2win
python -m experiments.mist_w3po_v1.data.alieval_build chunk
```

两条 `build_alimeeting_test` 命令是把 5.10 节文档字符串里的形式换到 `Eval_Ali` 的目录上写出来的；作者针对 `Eval_Ali` 实际敲的那两行没有记录。
这个集合有 6,457 句、约 4.2 小时。和 `Test_Ali` 的两点不同是预先登记的：参考直接用 DiariST 的人工译文（`dev.txt`，6,457 句里匹配 6,451 句），并且不做参考审计过滤。参考窗口 1,539 个，在线窗口 1,502 个。

### 5.12 数据统计表

论文的数据表 `generated/tab_data.tex` 是旧生成器 `make_tables.py` 里 `data_stats()` 的输出（已跟踪的副本在 `paper/gstar_si_v11/scripts/make_tables.py`），输入是 `$D/{e2e_gstar_v1,e2e_gstar_zh2en_v1}/windows_{train,validation,test}_ref.jsonl` 和 `data/alimeeting_si_v1/windows_test_ref.jsonl`。
v22 里的文件是那次输出的冻结副本，只手改了一处（`\begin{table}[t]` 改成 `[!htbp]`）。整个 `make_tables.py` 还依赖大量早期版本的输出，实际上无法单独重跑。

---

## 6. 训练

### 6.0 训练图

```text
Qwen3-Omni ──► 离线 Thinker ──┬─► 单方向同传 Thinker (En→Zh, Zh→En) ──► A′ Thinker ──► 训练会议的文本
                              │                                                           │
                              └─► deadline Thinker (B 和 MIST 的文本)                      ▼
Qwen3-Omni ──► 离线(说话人 token 置零) ──► 说话人盲 Thinker (重叠研究, Cascade)     候选采样 + 播放队列 CRF
                                                                                          │
基础 Talker (T1c, 用发布的) ──────────────────────────────────────────────────────────► PA Talker / 对照 Talker
```

所有 Thinker 都没有做过断点续训；所有运行的日志里 `decoupled_lr` 都是 `None`。

### 6.1 Thinker 的公共设置

所有 Thinker 都用同一个启动脚本 `U/scripts/run_thinker_gstar.sh`。它调用 `torch.distributed.run` 运行 `U/training/pretrain_thinker_gstar.py`（Megatron-LM），训练结束后自动用 `U/training/merge_thinker_gstar.py` 把 LoRA 合并进基座。解释器是 `$ENV_ROOT/bin/python`，默认是 `qwen3omni` 环境。

公共超参数（启动脚本的默认值，已在每个运行的 Megatron 参数转储里确认）：

| 项 | 值 |
|---|---|
| LoRA | 秩 32、α 64，48 层文本层的 q/k/v/o（192 个适配器）；连同投影层和 259 个新 token 行，共 3414 万可训练参数 |
| 学习率 | 1e-4 余弦衰减到 1e-5，衰减步数等于总步数 |
| 优化器 | Adam，β = 0.9 / 0.95，权重衰减 0，梯度裁剪 1.0，bf16 |
| 批大小 | 全局 batch 64；序列长度 640 |
| 说话人后验扰动 | `--gstar-perturb 0.2`（N(0, 0.1²) 噪声，时间偏移不超过 1 帧，按样本序号设种子） |
| 损失权重 | 说话人 token ×2、时间 token ×1.5，写死在 `U/training/thinker_gstar_model.py` |
| 种子 | `--seed 20261026 --gstar-seed 20261026` |
| 保存间隔 | 每 250 步（deadline Thinker 每 500 步） |

启动脚本读取的环境变量。不读脚本就看不到这些设置，重跑时必须原样带上。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `RUN_ID` | — | 运行名；决定检查点目录和合并输出目录。目录已存在时脚本拒绝运行。 |
| `ROWS` | — | 训练行文件。 |
| `BASE` | `pretrained_models/Qwen3-Omni-30B-A3B-Instruct` | 基座模型路径（`--qwen3-path`）。 |
| `INIT_MERGED=1` | 不设 | 从 `BASE` 里继续使用已有的新 token 行和 `sd_proj.pt`。不设时投影层重新初始化为零。 |
| `NOSD=1` | 不设 | 说话人 token 置零（`--gstar-no-sd`）。 |
| `GSTAR_SEQUENTIAL=1` | 不设 | 按文件顺序读行。只有 deadline Thinker 用，为的是保持每个 batch 32 + 32。 |
| `TRAIN_ITERS` | 1000 | 总步数。 |
| `LR_DECAY_ITERS` | 等于 `TRAIN_ITERS` | 余弦衰减步数。 |
| `WARMUP_ITERS` | 50 | 预热步数。 |
| `NPROC`、`MBS`、`GBS` | 8、8、64 | 进程数（卡数）、每卡 micro-batch、全局 batch。 |
| `CUDA_VISIBLE_DEVICES`、`MASTER_PORT` | —、29815 | 用哪些卡；分布式端口。 |
| `SAVE_INTERVAL`、`SAVE_OPTIM`、`NO_MERGE` | 250、不保存优化器、自动合并 | deadline Thinker 设成 `500`、`' '`（一个空格，表示保存优化器和 RNG）、`1`（不自动合并）。 |
| `SAVE_DIR`、`TB_DIR`、`MERGED` | 由 `RUN_ID` 推出 | 检查点、TensorBoard、合并模型的位置。 |
| `TRAIN_SEED`、`GSTAR_SEED` | 20261026 | Megatron 种子；行顺序和扰动的种子。 |
| `LORA_RANK`、`LORA_ALPHA`、`LR`、`MIN_LR`、`NUM_WORKERS` | 32、64、1e-4、1e-5、8 | 见上表。 |
| `DRY_RUN=1` | 不设 | 只打印命令。 |

脚本自己导出的变量：`PYTHONPATH=$REPO:$REPO/third_party/Megatron-LM`、`CUDA_DEVICE_MAX_CONNECTIONS=1`、`TORCHDYNAMO_DISABLE=1`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`TOKENIZERS_PARALLELISM=false`、`OMP_NUM_THREADS=8`。

输出位置：LoRA 检查点在 `checkpoints/uniss_qwen3_omni_v1/<run>/iter_*`，合并后的模型（每个约 66 GB）在 `eval_outputs/uniss_qwen3_omni_v1/<run>/thinker_merged`。

### 6.2 离线 Thinker 和它的说话人 token 置零版

出处：`reports/gstar_si_paper_v1/run_bidir_pipeline.sh` 第 58–64 行和第 84 行（脚本里 `TS=20261029b`）。这个脚本还会等待数据流水线的标记、训练一个 v22 不用的模型，所以这里给出它实际生效的两条训练命令：

```bash
# 离线 Thinker：2000 步，8 卡，从原始 Qwen3-Omni 开始
env RUN_ID=thinker_gstar_o2_20261029b ROWS=data/ami_multispk_si_v1/e2e_gstar_bidir_v2/rows_train.jsonl TRAIN_ITERS=2000 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_gstar.sh > logs/multispk/thinker_gstar_o2_20261029b.log 2>&1
# 说话人 token 置零版：只多一个 NOSD=1
env RUN_ID=thinker_gstar_o2nosd_20261029b NOSD=1 ROWS=data/ami_multispk_si_v1/e2e_gstar_bidir_v2/rows_train.jsonl TRAIN_ITERS=2000 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_gstar.sh > logs/multispk/thinker_gstar_o2nosd_20261029b.log 2>&1
```

### 6.3 单方向同传 Thinker

En→Zh，出处 `reports/gstar_si_paper_v1/run_v3_eval3.sh` 第 13–15 行：

```bash
RUN_ID=thinker_gstar_s2dl_20261029b BASE=eval_outputs/uniss_qwen3_omni_v1/thinker_gstar_o2_20261029b/thinker_merged INIT_MERGED=1 \
  ROWS=data/ami_multispk_si_v1/e2e_gstar_stream_v1/rows_train.jsonl TRAIN_ITERS=3000 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_gstar.sh > logs/multispk/thinker_gstar_s2dl_20261029b.log 2>&1
```

Zh→En，出处 `reports/gstar_si_paper_v1/run_v5_train.sh` 第 32–33 行和第 39 行：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NPROC=8 MBS=8 GBS=64 RUN_ID=thinker_gstar_s2dl_zh2en_3k_20261030 \
  BASE=eval_outputs/uniss_qwen3_omni_v1/thinker_gstar_o2_20261029b/thinker_merged INIT_MERGED=1 \
  ROWS=data/ami_multispk_si_v1/e2e_gstar_stream_zh2en_v1/rows_train.jsonl TRAIN_ITERS=3000 MASTER_PORT=29861 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_gstar.sh
```

两个模型都训练 3000 步，直接用最后一步，没有选检查点。

### 6.4 说话人盲 Thinker

出处：作业文件 `reports/gstar_si_v8/jobs/c1_train.json`，由队列 `reports/gstar_si_v8/gpuq8.py` 运行。两个方向并排各占 4 张卡，micro-batch 4，从“离线、说话人 token 置零”的合并模型初始化：

```bash
env CUDA_VISIBLE_DEVICES=$CVD NPROC=4 MBS=4 GBS=64 RUN_ID=thinker_gstar_s2dlnosd_en2zh_v8 \
  BASE=eval_outputs/uniss_qwen3_omni_v1/thinker_gstar_o2nosd_20261029b/thinker_merged INIT_MERGED=1 NOSD=1 \
  ROWS=data/ami_multispk_si_v1/e2e_gstar_stream_v1/rows_train.jsonl TRAIN_ITERS=3000 TRAIN_SEED=20261026 GSTAR_SEED=20261026 \
  MASTER_PORT=29891 bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_gstar_v7.sh \
  > logs/multispk/v8/thinker_gstar_s2dlnosd_en2zh_v8.log 2>&1
```

Zh→En 把 `RUN_ID` 换成 `thinker_gstar_s2dlnosd_zh2en_v8`、`ROWS` 换成 `e2e_gstar_stream_zh2en_v1` 的行、端口换成 29892、卡换成 4–7。`run_thinker_gstar_v7.sh` 和 `run_thinker_gstar.sh` 相同，只多一个这里没用到的 `RESUME=1` 选项。

### 6.5 deadline Thinker

外层脚本是 `M/scripts/joint_stage1.sh`，作者的调用是 `S1_FULL=1 RUN_ID=joint_v8h6k_<UTC> CARDS=0,1,2,3,4,5,6,7 bash experiments/mist_w3po_v1/scripts/joint_stage1.sh`。
这个脚本带有作者机器专用的占卡逻辑（4.4 节），在别的机器上请直接运行它第 64–67 行拼出来的训练命令：

```bash
REPO=$PWD; RUN_ID=joint_v8h6k_$(date -u +%Y%m%dT%H%M%SZ)
O2=eval_outputs/uniss_qwen3_omni_v1/thinker_gstar_o2_20261029b/thinker_merged
env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 RUN_ID=$RUN_ID \
  ROWS=data/ami_multispk_si_v1/e2e_gstar_stream_bidir_v2/rows_train.jsonl BASE=$O2 INIT_MERGED=1 GSTAR_SEQUENTIAL=1 \
  NPROC=8 MBS=8 GBS=64 TRAIN_ITERS=6000 LR_DECAY_ITERS=6000 WARMUP_ITERS=100 SAVE_INTERVAL=500 SAVE_OPTIM=' ' NO_MERGE=1 \
  SAVE_DIR=$REPO/checkpoints/mist_w3po_v1/$RUN_ID TB_DIR=$REPO/runs/mist_w3po_v1/$RUN_ID \
  MERGED=$REPO/eval_outputs/mist_w3po_v1/joint/$RUN_ID/unused_final_merge MASTER_PORT=29817 \
  bash experiments/uniss_qwen3_omni_v1/scripts/run_thinker_gstar.sh
```

（原脚本里 `MERGED=$REPO/$RO/unused_final_merge`，`$RO` 是该运行在 `EO/joint/` 下的目录；`NO_MERGE=1` 时这个路径只是占位。）

不选检查点，固定用第 6000 步。然后合并，并生成一个“恒等检查点”（它让后面 CRF 系列的解码器能直接解码一个普通的合并模型）。出处：`joint_stage1.sh` 第 156–158 行。

```bash
CUDA_VISIBLE_DEVICES= $PY experiments/uniss_qwen3_omni_v1/training/merge_thinker_gstar.py \
  --checkpoint-dir checkpoints/mist_w3po_v1/$RUN_ID/iter_0006000 --rank 32 --alpha 64 --base $O2 \
  --out eval_outputs/mist_w3po_v1/joint/$RUN_ID/merged_s06000/thinker_merged
$PY -m experiments.mist_w3po_v1.joint.identity_ckpt \
  --base eval_outputs/mist_w3po_v1/joint/$RUN_ID/merged_s06000/thinker_merged \
  --out eval_outputs/mist_w3po_v1/joint/$RUN_ID/merged_s06000/identity
```

论文用的运行是 `joint_v8h6k_20261113T073658Z`。后面所有脚本都把这个 run id 写死在路径里，重训后要么沿用这个目录名，要么改 `M/scripts/joint_lib.sh` 和各脚本里的名字。

### 6.6 A′ Thinker（只为 PA Talker 提供训练文本）

PA Talker 的训练需要训练会议的同传译文。这些译文不是 deadline Thinker 解出来的，而是来自每个方向各一个 A′ Thinker：在 6.3 节的单方向同传 Thinker 上，用 `serial_v2p` 目标再训练。

第一步，构建它的训练调度文件（CPU）。出处：`M/crf/build_sched_windows.py` 的文档字符串。

```bash
# Zh→En
python -m experiments.mist_w3po_v1.crf.build_sched_windows --out eval_outputs/mist_w3po_v1/crf/sched_v1 --workers 32
# En→Zh
python -m experiments.mist_w3po_v1.crf.build_sched_windows --src data/ami_multispk_si_v1/e2e_gstar_stream_v1 \
  --v8-rows data/ami_multispk_si_v1/e2e_gstar_stream_v1/rows_train.jsonl --text-key zh --slot-key "" \
  --words-manual data/ami_multispk_si_v1/annotations/ami_public_manual_1.6.2.zip --piece-strip 0 --units char \
  --out eval_outputs/mist_w3po_v1/crf/sched_en2zh_v1
```

第二步，训练。Zh→En 的出处是 `M/scripts/run_crf_v2p.sh`（脚本会自己脱离终端在后台运行；`DRY_RUN=1` 只打印）：

```bash
CARDS=0,1,2,3,4,5,6,7 RUN_ID=crf_v2p_$(date -u +%Y%m%dT%H%M%SZ) bash experiments/mist_w3po_v1/scripts/run_crf_v2p.sh
```

它实际执行的是：

```bash
CUDA_VISIBLE_DEVICES=$CARDS $PY -m torch.distributed.run --nproc_per_node $N --master_port ${PORT:-29961} \
  experiments/mist_w3po_v1/crf/train_crf_sft.py --objective serial_v2p --tau 0.5 --final-read-full-post 1 \
  --out eval_outputs/mist_w3po_v1/crf/train/$RUN_ID --steps 3000 --save-every 500 --feat-per-row 1 --fast-moe-bwd 1 \
  --prefetch 1 --empty-cache 0 --tok-budget 32000 --mem-cap-gib 120 ${EXTRA}
```

实际生效的全部参数记在 `EO/crf/train/<run>/args.json`（两个 run 的都已读过，2026-12-20 加入 git），和下面的描述一致。`M/crf/train_crf_sft.py` 的默认值补全了其余设置：基座是 Zh→En 单方向同传 Thinker 的合并模型，调度文件是 `EO/crf/sched_v1`，种子 20261109，学习率 1e-4 到 1e-5，预热 50 步，每步 64 行，LoRA 32 / 64，后验扰动 0.2。Zh→En 用第 3000 步（`joint_lib.sh` 里的 `APRIME_CK`）。

En→Zh 的出处是 `M/scripts/en2zh_train_thinker.sh`，在 4 张卡上运行：

```bash
RUN_ID=en2zh_v2p_$(date -u +%Y%m%dT%H%M%SZ) CARDS=0,1,2,3 bash experiments/mist_w3po_v1/scripts/en2zh_train_thinker.sh
```

它把 `EXTRA="--sched eval_outputs/mist_w3po_v1/crf/sched_en2zh_v1 --base eval_outputs/uniss_qwen3_omni_v1/thinker_gstar_s2dl_20261029b/thinker_merged --dir en2zh"` 传给 `run_crf_v2p.sh`。这个外层脚本还带作者机器的占卡逻辑（等 `logs/mist_w3po_v1/slots/slotA.owner`、调用 `takeover_train.sh`，4.4 节），并且只接受 `CARDS=0,1,2,3` 或 `4,5,6,7`；别的机器上直接运行它第 36 行拼出的命令（重建）：

```bash
CARDS=0,1,2,3 RUN_ID=en2zh_v2p_$(date -u +%Y%m%dT%H%M%SZ) PORT=29993 \
  EXTRA="--sched eval_outputs/mist_w3po_v1/crf/sched_en2zh_v1 --base eval_outputs/uniss_qwen3_omni_v1/thinker_gstar_s2dl_20261029b/thinker_merged --dir en2zh" \
  bash experiments/mist_w3po_v1/scripts/run_crf_v2p.sh
```
En→Zh 用第 2000 步，是在 dev5 上用 `M/scripts/en2zh_ckpt_proxy.sh` 和 `M/scripts/en2zh_select.py` 选的；选择过程的日志只在作者的备份里（12.2 节）。

### 6.7 PA Talker 的训练数据：训练会议解码、候选采样、CRF 后验

这一步把“每个语音块有哪些候选合成结果、播放队列 CRF 给每个候选多大后验”算出来。

**(a) 解码训练会议并准备 Talker 输入。** Zh→En 的出处是 `M/scripts/talker_crf_orch.py` 的文档字符串：

```bash
python experiments/mist_w3po_v1/scripts/talker_crf_orch.py --stage traindec --run logs/mist_w3po_v1/talker_crf_v1/traindec [--dry]
```

它用 A′ Thinker 解码 `windows_zh2en_c2g06_train16_v1`（8 个分片，按会议分），合并出 `hyp.jsonl`，再做 Talker 输入准备（和 7.3 节的 `sprep` 相同，丢弃超过 400 块的流）。run 名是 `train16_crf_v2p_s3000_finalpost_c2g06`。
A′ 的检查点（`CKPT = eval_outputs/mist_w3po_v1/crf/train/crf_v2p_20261110T075131Z/ckpt/step_03000`）、窗口和 run 名都写死在 `talker_crf_orch.py` 第 37–39 行；解码命令是 `crf_pair_dev_orch.dec_cmd`，`--thinker` 是 Zh→En 单方向同传 Thinker 的合并模型（`joint_lib.sh` 的 `V8Z`）。`--run` 必须是上面这个目录：`sample` 阶段按写死的 `TRAINDEC_RUN = "logs/mist_w3po_v1/talker_crf_v1/traindec"`（第 409 行）等待这里的 `sprep` 完成。

**(b) 候选采样。** 同一个脚本的 `--stage sample`。每个语音块用基础 Talker 在两个语速（规则语速和再快 2 档）下各采 4 个样本，并把候选全部存盘；4 个 wav2vec2 CTC 打分服务（`M/evaluation/si_ctc_scorer.py`，端口从 `talker_crf_orch.py` 第 189 行的 `SCORER_PORT0 = 18771` 起；7.4 节解码链的默认 18801 是另一个常数）给每个候选打 f 分。脚本里的采样参数是：

```text
--speed-policy queue --history-ban 8 --max-model-len 32768 --gpu-mem 0.1 --speed-shift 2 --select-k 2
--cand-speeds 0,2 --cand-k 4 --dump-cands --cand-cover
```

输出是 `SPD/train16_crf_v2p_s3000_finalpost_c2g06/talker_cands/cands_*.jsonl`（8 个文件，共 107 MB；旁边还有 `part_*.jsonl` 和每个候选的 wav，wav 共约 3.6 GB，`talker_rows` 不读 wav）。除 wav 外的这些文件、`talker_in/` 和 (a) 的解码 `$DEC/train16_crf_v2p_s3000_finalpost_c2g06/` 都在 bundle `mist/decode_outputs` 里，所以可以跳过 (a)(b) 直接做 (c)（R.4 的 B2 第 5 步）。

`--stage sample` 的运行目录写死在同一脚本第 283 行（`SAMPLE_RUN = "logs/mist_w3po_v1/talker_crf_v1/sample"`，后面的 `precheck` 阶段读它），所以命令是（重建，按文档字符串的 `traindec` 形式换阶段名和目录）：

```bash
python experiments/mist_w3po_v1/scripts/talker_crf_orch.py --stage sample --run logs/mist_w3po_v1/talker_crf_v1/sample [--dry]
```

这个阶段除了训练会议，还在 dev5 上采样一遍（给 v22 不用的 precheck 用），它的第一个作业 `dev5_hyp` 要读 A′ 在 Zh→En dev 上的解码 `$DEC/dev_crf_v2p_s3000_finalpost_s8_c2g06/hyp.jsonl`（第 184、263 行；4.6 MB，在 bundle `mist/decode_outputs` 里，由 `M/scripts/c2_dev_orch.py --win <windows_zh2en_c2g06_v1 的 dev 窗口> --name dev_crf_v2p_s3000_finalpost_s8_c2g06 --talker-var c1+b1+s2 ...` 产生）。dev5 这条链失败不影响训练会议的 8 个采样作业（它们只依赖 `traindec` 的 `sprep`），但编排器最后会把它记成失败；要让它干净地结束，先从 bundle 解出这个文件。

En→Zh 用 `M/scripts/en2zh_talker_orch.py`，两个阶段相同，命令改写成 En→Zh（`--thinker` 换成 En→Zh 单方向同传 Thinker，Talker 输入用 `--session ihm_mix --diar nemotron_lowlat --sep ''`，打分服务加 `--lang zh`），没有 dev5 部分。`sample` 阶段必须给 `--traindec-run`。作者的调用（`M/scripts/en2zh_after_select.sh` 第 134–140 行，其中 `E=logs/mist_w3po_v1/en2zh`、`TN=train16_en2zh_v2p_20261112T204539Z_s02000`、`PORT0` 默认 18900）：

```bash
CK=eval_outputs/mist_w3po_v1/crf/train/en2zh_v2p_20261112T204539Z/ckpt/step_02000
TN=train16_en2zh_v2p_20261112T204539Z_s02000
python experiments/mist_w3po_v1/scripts/en2zh_talker_orch.py --stage traindec --run logs/mist_w3po_v1/en2zh/traindec --name $TN --ckpt $CK
python experiments/mist_w3po_v1/scripts/en2zh_talker_orch.py --stage sample --run logs/mist_w3po_v1/en2zh/sample --name $TN --ckpt $CK \
  --traindec-run logs/mist_w3po_v1/en2zh/traindec --scorer-port0 18900
```

En→Zh 的候选是 `SPD/$TN/talker_cands/cands_*.jsonl`（8 个文件共 180 MB，wav 约 5.1 GB）；和 Zh→En 一样，除 wav 外的候选、`talker_in/` 和 `$DEC/$TN/` 都在 bundle `mist/decode_outputs` 里。

作者是通过 `M/scripts/en2zh_after_select.sh`（`RUN=<A′ 的 run id> TALKER_CARDS=0,1,2,3 bash experiments/mist_w3po_v1/scripts/en2zh_after_select.sh`）一次跑完 En→Zh 的 (a)(b)(c) 和 6.8 节的训练的。这个脚本先等 `logs/mist_w3po_v1/en2zh/thinker_selection.json`（A′ 的检查点选择；作者的原件已找回，在 `docs/reproduce/artifacts/mist/logs/mist_w3po_v1/en2zh/`），还要做 dev 解码和占卡，所以建议按这里拆开的步骤运行。

**(c) 训练行（CPU）。** `M/talker/talker_rows.py` 读候选和窗口，建播放队列格（80 ms 网格、积压上限 8 s、101 个状态），对偶变量 λ 用二分法（区间 [0, 50]，40 次折半）求到满足延迟预算，然后把每个块的候选后验写成训练行。预算是“A′ 的规则路径的延迟减 0.3 s”（`BUDGET_DROP_S 0.3`）；其他常数是 `tau 0.5`、`beta 5`、`Q_MIN 0.01`。

```bash
# Zh→En（出处 M/scripts/start_talker_crf_scheme.sh 第 24–25、79 行）
$PY -m experiments.mist_w3po_v1.talker.talker_rows --mode plem \
  --cands 'eval_outputs/mist_w3po_v1/speech/train16_crf_v2p_s3000_finalpost_c2g06/talker_cands/cands_*.jsonl' \
  --win eval_outputs/mist_w3po_v1/data/windows_zh2en_c2g06_train16_v1/windows_train_online.jsonl \
  --out eval_outputs/mist_w3po_v1/talker_crf/rows/plem.pt
# En→Zh（出处 M/scripts/en2zh_after_select.sh 第 165 行；TN=train16_en2zh_v2p_20261112T204539Z_s02000）
$PY -m experiments.mist_w3po_v1.talker.talker_rows --mode plem --lang cmn --units char \
  --cands "eval_outputs/mist_w3po_v1/speech/$TN/talker_cands/cands_*.jsonl" \
  --win eval_outputs/mist_w3po_v1/data/windows_en2zh_c2g06_train16_v1/windows_train_online.jsonl \
  --out eval_outputs/mist_w3po_v1/talker_crf/rows_en2zh/plem_$TN.pt
```

用来核对的统计（每个 `.pt` 旁边的 `.pt.json`，主设置、quality-only 和预算扫描的都已在 git 里，也都在 HF bundle `mist/talker_crf_rows` 里）：

| 方向 | 流 | 块 | 训练行 | λ* | 预算（s） |
|---|---|---|---|---|---|
| Zh→En | 8,640 | 19,077 | 111,487 | 0.49717 | 1.9482（A′ 规则路径 2.2482） |
| En→Zh | 11,663 | 36,401 | 190,995 | 0.70274 | 1.6208 |

对照 Talker 的行只改一个参数：

| 对照 | 行的构建 | 出处 |
|---|---|---|
| quality-only（λ=0） | `--mode bon`，其余相同。Zh→En 119,464 行，En→Zh 220,649 行。 | `M/scripts/start_talker_crf_v2.sh`（Zh→En）、`M/scripts/v22b_bon_en2zh.sh` 第 50 行（En→Zh，加 `--lang cmn --units char`） |
| 预算扫描 | `--mode plem`，`--drop` 取 0.1、0.2 或 0.4，输出 `EO/talker_crf/rows_budget/plem_<方向>_d<标记>.pt` | 行是手工建的，命令不在任何脚本里（12.2 节）；`M/scripts/v21_budget_sweep.sh` 头部只写了“`talker_rows --drop`”，它只读这些文件（`v21_budget_analysis.py` 第 28 行定义了这个目录但没有使用）。各文件旁的 `.pt.json` 记录了 `cands`、`lang`、`units` 和得到的预算（例如 En→Zh `d01`：规则路径 1.9208 s，预算 1.8208 s，λ* 0.0593，219,843 行）。按这些记录拼出的命令（重建）：Zh→En 是上面 Zh→En 那条命令加 `--drop 0.1`（或 0.2、0.4），`--out .../rows_budget/plem_zh2en_d01.pt`；En→Zh 是 En→Zh 那条加 `--drop ...`，`--out .../rows_budget/plem_en2zh_d01.pt`。作者的行文件在 HF bundle `mist/talker_crf_rows` 里 |

### 6.8 PA Talker 和对照 Talker 的训练

所有这些 Talker 用同一个启动脚本 `M/scripts/run_talker_crf.sh`，只换行文件：

```bash
RUN_ID=talker_plem_$(date -u +%Y%m%dT%H%M%SZ) MODE=plem ROWS=eval_outputs/mist_w3po_v1/talker_crf/rows/plem.pt \
  CARDS=0,1,2,3 MASTER_PORT=29811 \
  setsid nohup bash experiments/mist_w3po_v1/scripts/run_talker_crf.sh > <日志> 2>&1 < /dev/null &
```

脚本固定的设置：

| 项 | 值 |
|---|---|
| 初始化和参照模型 | 都是基础 Talker（`--uniss-path T1C --ref-path T1C`） |
| 模型 | 24 层，隐层 896；脚本里没有 LoRA 相关的参数 |
| 损失权重 | `--crf-mode plem --crf-w-ref 0.5 --crf-w-speed 1.0 --crf-w-align 1.0 --crf-w-dur 0.1 --crf-close-weight 3`；`--crf-w-ref 0.5` 是对基础 Talker 的 KL 约束 |
| 批 | micro-batch 1，全局 batch 等于卡数（4）；`--crf-token-budget 24000` |
| 步数和学习率 | 1200 步；3e-5 余弦衰减到 3e-6，预热 50 步；权重衰减 0.01；bf16 |
| 保存 | 每 400 步，不保存优化器和 RNG |
| 种子 | 20261110 |

环境变量：`RUN_ID`、`MODE`、`ROWS`、`CARDS`、`MASTER_PORT` 必填；`ENV_ROOT`、`UNISS_PATH`、`REF_PATH`、`BUDGET`（token 预算）、`TRAIN_ITERS`、`SAVE_INTERVAL`、`NUM_WORKERS`、`OMP_NUM_THREADS`、`SAVE_DIR`、`TB_DIR`、`EXPORT_OUT` 可选；`DRY_RUN=1` 只打印。
训练结束后脚本自己用 `U/training/export_e2.py --checkpoint-dir <SAVE_DIR>/iter_0001200 --base <T1C> --output <EXPORT_OUT>` 导出第 1200 步。

各个 Talker 的运行：

| Talker | 行文件 | 导出的步 | 导出目录 | 启动出处 |
|---|---|---|---|---|
| PA，Zh→En | `rows/plem.pt` | 1200 | `EO/talker_crf/talker_plem_20261111T001759Z/export` | `M/scripts/start_talker_crf_scheme.sh`（`SCHEME=plem CARDS=0,1,2,3 PORT=29811`） |
| PA，En→Zh | `rows_en2zh/plem_<TN>.pt` | 400 | `EO/talker_crf/talker_plem_en2zh_20261114T045019Z/export_i0400` | `M/scripts/en2zh_after_select.sh`（`MASTER_PORT=29823`） |
| quality-only，Zh→En | `rows/bon.pt` | 1200 | `EO/talker_crf/talker_bon_20261111T062620Z/export` | `M/scripts/start_talker_crf_v2.sh` |
| quality-only，En→Zh | `rows_en2zh/bon_<TN>.pt` | 400 | `EO/talker_crf/talker_bon_en2zh_v22/export_i0400` | `M/scripts/v22b_bon_en2zh.sh`（`CARDS=4,5,6,7 MASTER_PORT=29931 OMP_NUM_THREADS=16`） |
| 预算扫描，两个方向 × 三个预算 | `rows_budget/plem_<方向>_d<标记>.pt` | Zh→En 1200，En→Zh 400 | `EO/talker_crf/talker_plem_{zh2en,en2zh}_b0{1,2,4}_v21/export`（En→Zh 是 `export_i0400`） | `PHASE=train DROPS="0.1 0.2 0.4" bash experiments/mist_w3po_v1/scripts/v21_budget_sweep.sh`（调用见 `M/scripts/v21_night.sh` 第 26 行） |

En→Zh 用第 400 步而不是 1200 步，是在 dev5 上按预先登记的规则选的：`en2zh_after_select.sh` 导出第 400 和 800 步，在 dev5 上各跑一遍，再由 `M/scripts/en2zh_select.py talker` 判定。导出第 400 步的命令（`v21_budget_sweep.sh` 第 52–53 行，其他脚本相同）：

```bash
CUDA_VISIBLE_DEVICES="" $PY experiments/uniss_qwen3_omni_v1/training/export_e2.py \
  --checkpoint-dir checkpoints/mist_w3po_v1/<run>/iter_0000400 --base <T1C> --output eval_outputs/mist_w3po_v1/talker_crf/<run>/export_i0400
```

En→Zh 的对照 Talker 沿用第 400 步，没有各自再选。

### 6.9 没有在论文表里出现、但脚本里会碰到的训练

`M/scripts/v23_local.sh` 训练了“只用局部项的教师”Talker（`talker_local_{zh2en,en2zh}_v23`），并和完整 CRF 对比。按作者的决定，这一行没有进 v22 的表，论文只保留了由 CPU 检查得到的几句话（`EO/talker_crf/v23_local/*.json`，命令见 8.8 节）。复现论文的表不需要训练它。

---

## 7. 解码与推理

### 7.0 两种推理和一条编排链

- **Thinker** 用 Hugging Face 代码在 `qwen3omni` 环境里解码，贪心（温度 0），不经过 vLLM。编排器按每个解码作业 64 GiB 显存来规划。
- **Talker** 在 `vllm_omni_030` 环境里由 `U/evaluation/si_infer.py` 驱动，这个脚本自己在进程内启动一个 vLLM 引擎（`--gpu-mem 0.1`）。采样温度 0.7、top-p 0.8；默认种子 20261021，每个块的种子由它和块序号推出（`args.seed + 1000*n_it + r + 7000003*j`）。
- 本文不使用常驻的 vLLM 服务；常驻服务只有两类：f 打分用的 4 个 CTC 打分服务（7.4 节），以及 X-Translator 基线自己的三个服务（7.9 节）。

一次“文本解码 + 语音合成 + 转写 + 打分”由编排脚本展开成一串带依赖的作业。编排脚本层层包装，最外层只换数据集或 Thinker：

```text
M/scripts/joint_orch.py                 换 Thinker 基座
  └─ final_test_orch.py（AMI Zh→En：--set test；AliMeeting：--set ali）或 en2zh_orch.py（En→Zh）
       └─ thinker_t_eval_orch.py        定义文本解码作业、Talker 种类（none / t1c / plem）
            └─ finalpost_dev_orch.py、crf_pair_dev_orch.py、talker_crf_orch.YieldOrch   作业放置和语音链
```

所有编排脚本都接受 `--dry`（只打印作业，不启动）。它们是长时间运行的进程，作者一律用 `setsid nohup ... &` 脱离终端启动。

### 7.1 作业放置和错峰规则

这些规则写在 `M/scripts/finalpost_dev_orch.py` 和 `M/scripts/thinker_t_eval_orch.py` 里，复现时不需要改，但需要知道它们存在：

| 规则 | 值 | 出处 |
|---|---|---|
| 启动互斥 | 每次启动作业前对 `$J/work/mist_w3po_v1/gpu_launch.lock` 加 `flock` | `finalpost_dev_orch.py` |
| 每卡显存上限 | `--cap135`：一张卡最多用到 135 GiB；一个 Thinker 解码按 64 GiB 规划，每卡最多 2 个；同一张卡上两个解码的启动间隔 60 s；OOM 的作业重试且不消耗重试次数 | `thinker_t_eval_orch.apply_cap135` |
| vLLM 引擎错峰 | 同一对卡上每 60 s 最多启动一个 Talker 引擎（`TALK_PAIR_GAP_S`，可用环境变量 `ORCH_TALK_PAIR_GAP_S` 改；另有 `ORCH_LEDGER_VLLM_GAP_S`）。同时启动多个引擎会在显存探测阶段失败。 | `finalpost_dev_orch.py` |
| 多个编排器之间的账本 | `logs/mist_w3po_v1/locks/pending.jsonl` 记录已预定但还没占上的显存 | `thinker_t_eval_orch.py` |
| 链与链之间 | 外层 shell 脚本在相邻两条链之间 `sleep 120` | `joint_test.sh`、`e2_baseline_plem.sh` |
| 排除某些卡 | `--exclude 0 1 2 3`（编排器参数）或环境变量 `EXCLUDE_CARDS="0 1 2"`（外层脚本） | `e9_test.sh`、`v23_local.sh` |

`YieldOrch` 还会按 PID 停掉作者机器上的占位进程；别的机器上没有这种进程，这一步什么也不做。

### 7.2 deadline Thinker 的文本解码

每个测试集一次调用。出处：`M/scripts/joint_test.sh` 第 63 行。

```bash
B2=eval_outputs/mist_w3po_v1/joint/joint_v8h6k_20261113T073658Z/merged_s06000
# AMI Zh→En
$PY experiments/mist_w3po_v1/scripts/joint_orch.py --dir zh2en --set test --base $B2/thinker_merged \
  --run logs/mist_w3po_v1/joint/test/bami --name jtest_bami_joint_v8h6k_20261113T073658Z_s06000 \
  --ckpt $B2/identity --talker none --window 1 --cap135
# AliMeeting：--dir zh2en --set ali，名字里换成 bali
# AMI En→Zh：--dir en2zh --set test，名字里换成 ben
```

作者当时是通过 `joint_test.sh`（`BASE_TALKER=t1c`）启动的；那个脚本还等待别的实验的标记并解码一个 v22 不用的系统，所以这里只给出它对 B 这一行拼出来的调用。

编排器展开出 8 个解码分片、文本打分和文本延迟。每个分片的命令（由 `M/scripts/crf_pair_dev_orch.py` 第 61–64 行和 `thinker_t_eval_orch.py` 第 199–201 行拼成）：

```bash
$PY -m experiments.mist_w3po_v1.crf.decode_crf_ckpt_finalpost --crf-ckpt $B2/identity --final-read-post close_detect \
  --thinker $B2/thinker_merged --windows <在线窗口文件> --out $DEC/<名字>/hyp_s<k>_a<尝试次数>.jsonl \
  --policy wait --lag-ms 2000 --context 0 --dir zh2en|en2zh --batch 16 --max-gib 120 \
  --shard <k> --num-shards 8 --shard-by meeting \
  --loop-guard-k 6 --loop-guard-maxp 12 --budget-tps 25 --budget-slack 50
```

- 读入间隔是解码器的默认值 1.0 s。
- `--final-read-post close_detect`：窗口的最后一次读入只能看到 min(t, 关窗检测时刻 − 1.04 s) 之前的说话人后验。
- `--lag-ms 2000` 在 `--policy wait` 下不起作用。论文里“滞后 1 s”是训练标签的设置（5.4 节的 `--lag 1`）。
- 最后四个参数是防止重复输出的保护（`finalpost_dev_orch.py` 的 `GUARD`）。
- chunk 协议不在解码器里实现，只在算延迟时通过换窗口文件实现（8.3 节）。

输出：`$DEC/<名字>/{hyp_s*_a*.jsonl,hyp.jsonl,score_text.json}` 和 `EO/crf/t_eval/<名字>/textlat*.json`。
dev 用同样的命令，窗口换成 5.9 节的 dev 窗口，名字是 `jdev_bz_...`、`jdev_be_...`（出处 `M/scripts/joint_dev.sh` 第 51–52 行）。`joint_dev.sh` 本身还等待训练阶段的标记、解码 v22 不用的模型，所以只取它对 B 这一行拼出的调用（`--set dev` 时编排器自己选 dev 窗口；`--run` 目录可以任取）：

```bash
$PY experiments/mist_w3po_v1/scripts/joint_orch.py --dir zh2en --set dev --base $B2/thinker_merged \
  --run logs/mist_w3po_v1/joint/dev/bz --name jdev_bz_joint_v8h6k_20261113T073658Z_s06000 --ckpt $B2/identity --talker none --window 1 --cap135
$PY experiments/mist_w3po_v1/scripts/joint_orch.py --dir en2zh --set dev --base $B2/thinker_merged \
  --run logs/mist_w3po_v1/joint/dev/be --name jdev_be_joint_v8h6k_20261113T073658Z_s06000 --ckpt $B2/identity --talker none --window 1 --cap135
```

dev 的 B（`__t1c`）照 7.5 节的 B 命令换成 `--set dev` 和上面的名字。dev 的文本和语音 run 是 7.5 节 `e2_baseline_plem.sh`（它也处理 `devz`、`deve`）、7.6 节 dev 阶段和 `tab:decompfull` 的 dev 列的输入。

### 7.3 一个语音 run 的作业链

给定一个文本 run，一个语音 run 由下面的作业组成（出处：`M/scripts/crf_pair_dev_orch.py` 的 `speech()`）。`$PYE`、`$PYV` 是 `uniss-eval` 和 `vllm_omni_030` 的 Python。

| 作业 | 命令 |
|---|---|
| `sprep`：准备 Talker 输入 | `GSTAR_DATA=data/ami_multispk_si_v1 $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.gstar_talker_v6 prep --hyp <hyp.jsonl> --windows <窗口> --causal --blocks --preset lowlat --session zh_mix_v8 --diar nemotron_lowlat_zh8 --sep ' ' --out $SPD/<名字>/talker_in_all`，然后 `python3 reports/gstar_si_v7/drop_long_streams.py ... 400`（丢弃超过 400 块的流） |
| `talk0`–`talk7`：合成，8 个分片 | `VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=16 $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_infer --model <Talker> --direction zh2en --window 1 --output $SPD/<名字>/talker --text-policy file --blocks-file ... --items-file ... --speed-policy fixed --history-ban 8 --max-model-len 32768 --gpu-mem 0.1 --shard <k> --num-shards 8`；第二个种子加 `--seed 20261109` |
| `asrprep`：裁出纯语音 | `speechonly_part.py` 和 `scripts/gpu_queue/p80_speechonly.py` |
| `asrp<k>_<s>`：转写 | `$PYE -m evaluation.asr_transcribe --input .../results_speechonly.t<k>.jsonl --output .../asr_speech.t<k>s<s>.jsonl --device cuda:0 --batch-size 8 --resume --num-shards 2 --shard-index <s>` |
| `asr`：合并 | `asr_merge ... 16 'asr_speech.t*s*.jsonl'` |
| `sscore`：打分 | `asr_hyp`（把转写拼成 `hyp_asr.jsonl`）和 `score_run --run $DEC/<名字> --windows <窗口> --ref-windows <参考窗口> --set zh2en --asr $DEC/<名字>/hyp_asr.jsonl` |

上表是 Zh→En、基础 Talker、固定语速的样子。En→Zh 的 `--sep` 是空串、`--direction en2zh`。`sprep` 的 `--causal` 表示音色提示只取自该说话人槽位第一次输出之前、只有他一个人说话的那些帧（`gstar_talker_v6.py` 的参数说明）。
转写只在纯语音 wav 上做：在带静音的整条时间线上转写会让识别器产生幻觉文本。

语音层各变体只改 `si_infer` 的少数参数（`M/scripts/talker_crf_orch.py` 的 `EVAL_COMMON` 和 `M/scripts/v11_factorial_orch.py`）：

| 变体 | 相对上表 `talk` 作业的改动 |
|---|---|
| 规则语速 | `--speed-policy queue --speed-shift 2`。`si_infer` 的规则：写出这个块时还有 q 秒语音在排队；q ≥ 0.5 时偏移 = min(6, round(3.0 × q))，否则为 0；句子的最后一个块偏移至少为 2；语速档位 = 基础档位 + 偏移，截到 35 个档位以内。 |
| PA Talker | `--model <PA Talker 的导出目录>/uniss`，加 `--backlog-token`（把积压量化成 0.5 s 一档、最多 7 档的 token 插进输入）。 |
| 二选一 | `--select-k 2`，并用 `--scorer-url` 指向 CTC 打分服务。 |
| 固定偏移 | `--speed-policy queue --queue-shift-per-s 0 --speed-shift N`。 |

### 7.4 CTC 打分服务

`--select-k 2` 需要 f 分。编排器在每个语音 run 里把 4 个打分服务当作作业启动（`thinker_t_eval_orch.py`：`N_SCORERS 4`，端口从 `--scorer-port0` 起，默认 18801），每个 Talker 分片等自己的端口就绪，其余作业结束后服务通过停止文件退出。
服务本身是 `python -m experiments.mist_w3po_v1.evaluation.si_ctc_scorer --port <端口>`，En→Zh 加 `--lang zh`。同时跑多条链时每条链要用不同的 `--scorer-port0`（下面各脚本的 `PORT0` 就是为此设的）。

### 7.5 B 和 MIST

**B（`__t1c`）。** 出处：`joint_test.sh` 第 65 行。

```bash
$PY experiments/mist_w3po_v1/scripts/joint_orch.py --dir zh2en --set test --base $B2/thinker_merged \
  --run logs/mist_w3po_v1/joint/test/bami_sp --name <文本run>__t1c --ckpt - --speech-from <文本run> \
  --talker t1c --window 1 --cap135
```

`--talker t1c` 就是 7.3 节表里的设置，两个 TTS 种子（`<名字>` 和 `<名字>_tts2`）。

**读级合并（`_rl`）。** 出处：`M/scripts/joint_lib.sh` 的 `read_merge()`。

```bash
$PY -m experiments.mist_w3po_v1.crf.merge_read_segments --src <文本run> --dst <文本run>_rl --sep ' '   # En→Zh 用 --sep ''
```

脚本随后检查合并前后配对的参考没有丢失（`pair_lost` 不超过 2 才继续）。

**MIST（`__rlplem`）。** 出处：`M/scripts/e2_baseline_plem.sh`。这个脚本对 dev 两个方向和三个测试集依次做读级合并和 `__rlplem[_tts2]`：

```bash
[PORT0=19800] [DRY_RUN=1] bash experiments/mist_w3po_v1/scripts/e2_baseline_plem.sh
```

它对每个集合执行的调用是：

```bash
$PY experiments/mist_w3po_v1/scripts/joint_orch.py --dir $D --set $K --base $B2/thinker_merged --run $R \
  --name <文本run>__rlplem --ckpt - --speech-from <文本run>_rl --talker plem $pe --window 1 --cap135 --scorer-port0 $p
```

`--talker plem` 的含义是 `--backlog-token --select-k 2` 加规则语速。Zh→En 默认用 `thinker_t_eval_orch.py` 里写死的 `PLEM = "eval_outputs/mist_w3po_v1/talker_crf/talker_plem_20261111T001759Z/export"`。
En→Zh 的 `$pe` 是 `--plem-export <En→Zh PA Talker 的导出目录>`；脚本通过 `joint_lib.sh` 的 `en2zh_talker()` 从 `logs/mist_w3po_v1/en2zh/after_select.log` 里解析这个目录（`sed` 取 `EN2ZH_TALKER_SELECTED iteration N (<目录>)` 一行）。作者的原始日志已找回（`docs/reproduce/artifacts/mist/logs/mist_w3po_v1/en2zh/`）。`e2_baseline_plem.sh`、`v11_p01_factorial.sh`、`v21_p_fixedrate.sh`、`v22_p.sh`、`joint_test.sh`、`joint_dev.sh` 都调用这个函数。两种办法：按 R.3 的 A4 写出只有这一行的日志（用发布的 Talker 时目录是 `eval_outputs/mist_w3po_v1/talker_crf/talker_plem_en2zh_20261114T045019Z/export_i0400`，重训时换成你的 `talker_plem_en2zh_<时间戳>/export_i0400`）；或者手工运行编排器时直接传 `--plem-export <这个目录>`。`v22_run.sh` 第 18 行另外把同一个目录写死在 `EN2ZH_PLEM` 里，`wallclock_v11_launch.py` 第 64 行也写死了它（加 `/uniss`）。

### 7.6 消融和对照的语音 run

这些 run 都以 `<文本run>_rl` 为文本，每个变体两个 TTS 种子。下面的脚本结构相同：每个（集合，变体）一条链，链之间错开；`PHASE` 只是标记文件的名字；`VARS_Z` 是 Zh→En 的集合（`devz ami ali`）用的变体，`VARS_E` 是 En→Zh 的集合（`deve en`）用的变体；都支持 `DRY_RUN=1`，都拒绝覆盖已有的运行目录。

| 论文里的行 | 调用 | 出处 |
|---|---|---|
| R1、R2、R3、“调到同语速的规则” | `PHASE=test SETS="ami ali en" VARS_Z="t1c c1s2 c1b1s2 c1b1s8 plemk1" VARS_E="t1c c1s2 c1b1s2 c1b1s8 plemk1" PORT0=21000 bash experiments/mist_w3po_v1/scripts/v11_p01_factorial.sh` | 脚本头部的用法，加 `reports/mist_w3po_v1/LOG.zh-CN.md` 里记录的测试启动（那里简写成 `VARS="t1c c1s2 c1b1s2 c1b1s8 plemk1"`） |
| pace +2、+3、+4 | `M/scripts/v21_p_fixedrate.sh`，变体 `c1q0s2 c1q0s3 c1q0s4`。它是上一个脚本换成 `v21_fixedrate_orch.py` 和运行根目录 `logs/mist_w3po_v1/joint/v21fr`。 | 脚本头部；实际敲的那一行没有记录 |
| pace +6、+8、+10 和 quality-only（Zh→En 的两个集合） | `PHASE=fx SETS="ami ali en" VARS_Z="c1q0s6 c1q0s8 c1q0s10 bonk1" VARS_E="c1q0s6 c1q0s8 c1q0s10" PORT0=21000 bash experiments/mist_w3po_v1/scripts/v22_p.sh` | `M/scripts/v22_run.sh`（整个脚本用 `setsid nohup bash experiments/mist_w3po_v1/scripts/v22_run.sh > logs/mist_w3po_v1/joint/v22_run.log 2>&1 < /dev/null 9>&- &` 启动） |
| quality-only（En→Zh） | `PHASE=bone SETS="en" VARS_Z="-" VARS_E="bonk1" PORT0=24000 bash experiments/mist_w3po_v1/scripts/v22_p.sh` | `M/scripts/v22b_bon_en2zh.sh` 第 69 行（这个脚本先训练并导出 En→Zh 的 quality-only Talker） |
| budget −0.1、−0.2、−0.4 | `PHASE=eval DROPS="0.1 0.2 0.4" bash experiments/mist_w3po_v1/scripts/v21_budget_sweep.sh` | `M/scripts/v21_night.sh` 第 27 行 |

变体名和 `si_infer` 参数的对应关系在 `v11_factorial_orch.py`、`v21_fixedrate_orch.py`、`v22_orch.py` 里，结果见 0.5 节的表。有一点要特别说明：

> 论文正文、`v22_orch.py` 的文档字符串和两份预注册文档都把 R3（`plemk1`）以及 quality-only、预算扫描这几行描述成“以 Talker 自己预测的语速解码”。实际代码不是这样：`plemk1` 是 `--talker plem` 去掉 `--select-k 2`，没有加 `--self-speed`；R3 的 run（`__rlplemk1`）的 `talker/results.jsonl` 里记录的也是 `speed_policy: queue`、`speed_shift: 2`、`backlog_token: True`、`self_speed: False`。quality-only 和预算扫描走的是同一个变体，只换 Talker 的导出目录（`--variant plemk1 --plem-export ...`）。也就是说这些行用的是规则语速加积压 token。照脚本重跑得到的就是论文表里的数字。

**“调到同语速的规则”里的 8 是怎么来的。** 在 dev 上跑 `PHASE=dev SETS="devz deve" VARS_Z="t1c c1s2 c1b1s2 c1b1s5 c1b1s8 plemk1" VARS_E="..." [PORT0=20000] bash experiments/mist_w3po_v1/scripts/v11_p01_factorial.sh`（脚本头部的用法），比较各个 `--speed-shift` 下的语速，取和 MIST 语速最接近的 N = 8（规则登记在 `reports/mist_w3po_v1/v11_p01_factorial_prereg.zh-CN.md`，dev 上的语速和选择结果记在 `reports/mist_w3po_v1/LOG.zh-CN.md`）。测试集上不做任何选择。

### 7.7 锁定测试集

```bash
[PORT0=20600] [DRY_RUN=1] bash experiments/mist_w3po_v1/scripts/alieval_run.sh
[DRY_RUN=1] bash experiments/mist_w3po_v1/scripts/alieval_postproc.sh
```

出处：两个脚本的头部。`alieval_run.sh` 通过 `M/scripts/alieval_orch.py`（只把 AliMeeting 的集合定义换成 `Eval_Ali`）跑文本解码、B 的 `__t1c` 和 `__rlplem`，各两个 TTS 种子，run 名前缀 `jaev_b_joint_v8h6k_20261113T073658Z_s06000`。窗口是 `windows_alieval_c2g06_v1`，参考是 `data/diarist_alimeeting_refs_v1/windows_eval_ref_human.jsonl`。
这个脚本还会跑另外两行（`jaev_m_`、`jaev_m4_`），它们需要 v22 不用的模型。只复现论文时，可以先用 `DRY_RUN=1` 打印出 B 这一行的三个 `alieval_orch.py` 调用（脚本第 50–59 行）再单独运行。这个集合只跑一次，不做任何选择。

### 7.8 SeamlessStreaming（内部编号 E7）

官方的 `SeamlessStreamingS2STAgent`，一个工作点，fp32，贪心，确定性，只跑一次。配置在 `SB/seamless_multispk/run_e7.py` 的 `OFFICIAL` 里：`source_segment_size=320, decision_threshold=0.5, min_starting_wait_w2vbert=192, min_unit_chunk_size=50, no_early_stop, max_len_a=0, max_len_b=100`。每个在线窗口的 16 kHz 音频是一个会话。

```bash
# 解码（出处 SB/seamless_multispk/e7_queue_v2.py 第 169 行；分片数 ami 6、ali 10、en 8）
source experiments/s2st_baselines_v1/seamless/env.sh
$PYS -u experiments/s2st_baselines_v1/seamless_multispk/run_e7.py --windows <WT_*> --tgt eng|cmn \
  --out eval_outputs/mist_w3po_v1/e7_seamless/raw/<集合> --shard <k> --num-shards <n> --resume
# 组装成本项目的格式并因果重标说话人（同一文件第 207 行）
build_e7.py --raw eval_outputs/mist_w3po_v1/e7_seamless/raw/<集合> --windows <WT_*> --name jtest_<集合>_seamless_default --tgt eng|cmn --src cmn|eng
```

`build_e7.py` 写出 `$DEC/jtest_<集合>_seamless_default{,_1spk}/hyp_seamless.jsonl` 和 `$SPD/<名字>/talker/results.jsonl`；每条流按 `start = max(写出时刻, 上一段结束)` 排进播放队列，直接用声码器输出的 16 kHz 音频。
之后的转写和打分与 7.3 节相同（4 个转写分片），再加 8.3 节的延迟。整套流程的启动脚本是 `bash experiments/s2st_baselines_v1/seamless_multispk/start_e7_v2.sh`，汇总是 `summarize_e7.py`，写 `EO/e7_seamless/e7_summary_v1.json`。

### 7.9 X-Translator（内部编号 E8）

三个服务（出处 `SB/xtranslator_multispk/e8_servers.py` 的 `_command`，与 `experiments/baselines_xtranslator_v1/start_servers.sh` 相同）：

```bash
# 翻译模型
python -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port <P> --trust-remote-code --model $J/models/xtranslator/LMT-60-8B \
  --tensor-parallel-size 1 --dtype bfloat16 --served-model-name lmt --gpu-memory-utilization 0.30 --kv-cache-memory-bytes 3G \
  --max-model-len 1024 --max-num-seqs 128
# 流式 ASR
serve_qwen3asr.py --model $J/models/xtranslator/Qwen3-ASR-1.7B --gpu-memory-utilization 0.12 --kv-cache-memory-bytes 1536M --port <P> --chunk-size-sec 0.6
# TTS（工作目录是 X-Voice 的代码目录）
serve_xvoice.py --host 127.0.0.1 --port <P> --stage 2 --no-auto-detect-lang --ckpt-file ... --srp-ckpt-file ... --device cuda
```

vLLM 引擎的启动至少间隔 60 s。一个“槽”是一个 ASR 加一个 X-Voice；作者在 0–3 号卡上每卡放 6 到 7 个槽。

客户端（出处 `SB/xtranslator_multispk/e8_level_queue.py` 第 304–306 行；分片数 ami 30、en 36、ali 50）：

```bash
$J/venvs/xtranslator/bin/python -u experiments/s2st_baselines_v1/xtranslator_multispk/run_e8.py --windows <WT_*> --direction zh2en|en2zh \
  --out <raw 目录>/<集合> --asr-port <P> --tts-port <P> --mt-port <P> --shard <k> --num-shards <n> --resume [--gain <g>]
```

`run_e8.py` 原样调用 X-Translator 自己的处理函数：一个窗口是一个新会话，按 512 个采样点一帧送入。

**输入增益。** X-Translator 的客户端会跳过 RMS 低于 0.01 的 0.16 s 音频块，AMI 的音量偏低，很多语音会被跳过。所以两个 AMI 集合另跑了一遍带增益的版本：g = clip(0.1 / m_dev, 1, 31.6)，m_dev 是 dev 窗口“最响音频块的 RMS”的中位数，只用 dev 算。

```bash
python experiments/s2st_baselines_v1/xtranslator_multispk/level_gain.py <输出.json>     # 算增益
python experiments/s2st_baselines_v1/xtranslator_multispk/gate_stats.py <输出.json>     # 输入统计
```

得到 AMI Zh→En 的 g = 1.8083（m_dev 0.0553），AMI En→Zh 的 g = 2.1567（m_dev 0.04637），AliMeeting 的 g = 1。
`e8_level_queue.py` 第 77 行从 `EO/e8_xtranslator/level_gain_v1.json` 读增益；这个文件已在 git 里（2026-12-20 加入，和 `reports/mist_w3po_v1/e8_xtranslator_results/level_gain_v1.json` 逐字节相同），也可以用上面的命令重新算。

启动脚本：`bash experiments/s2st_baselines_v1/xtranslator_multispk/start_e8.sh`（不加增益，三个集合，run 名 `jtest_{ami,en,ali}_xtranslator_default`）和 `start_e8_level.sh`（加增益，两个 AMI 集合，run 名 `jtest_{ami,en}_xtranslator_level`）。
主表用的是 `jtest_ami_xtranslator_level`、`jtest_en_xtranslator_level`、`jtest_ali_xtranslator_default`；两个 AMI 集合不加增益的结果在附录里。
每个集合只合成一次；X-Voice 的采样没有设种子，所以这个基线的语音不能逐比特复现。

### 7.10 Cascade（内部编号 E9）

```bash
[DRY_RUN=1] [SETS="ami ali en"] bash experiments/mist_w3po_v1/scripts/e9_test.sh
```

出处：脚本头部。三条链错开 120 s，用 4–7 号卡。每个集合依次做：

1. **解码**：`$PY experiments/mist_w3po_v1/scripts/e9_orch.py --dir zh2en|en2zh --set test|ali --base <说话人盲 Thinker 的合并模型> --run logs/mist_w3po_v1/e9_cascade/<集合> --name jtest_<集合>_cascade_blind_s03000 --ckpt - --plain-thinker --talker none --window 1 --cap135 --exclude 0 1 2 3`。
   `e9_orch.py` 是 `joint_orch.py` 换了两个模块：解码用 `online_decode_finalpost_zerosd`（说话人投影输出置零），Talker 输入准备用 `gstar_talker_v6_unk`。其余解码参数和 B 相同。
2. **因果重标说话人**：`python -m experiments.mist_w3po_v1.evaluation.relabel_causal_run --src <名字> --windows <WT_*>`，写出 `<名字>_rel`，然后文本打分。重标只用到该片段提交时刻为止的 `lowlat` 后验，定不下来时标成未知说话人。
3. **语音**：`e9_orch.py ... --name <名字>_rel__t1c --ckpt - --speech-from <名字>_rel --talker t1c --window 1 --cap135 --exclude 0 1 2 3`，基础 Talker、固定语速、两个 TTS 种子。
4. **延迟**：8.3 节。

汇总：`python -m experiments.mist_w3po_v1.evaluation.e9_summary --out eval_outputs/mist_w3po_v1/e9_cascade/e9_summary_v1.json`。

### 7.11 重叠研究的解码

重叠研究只比文本，用的是更早的解码器和更早的一批在线窗口（`data/online_v6_20261031/`，由 `reports/gstar_si_v6/build_online_windows.py --set en2zh|zh2en|ali --out <目录>` 构建，关窗静音是 1.0 s 而不是 0.6 s）。作者的这批窗口在 bundle `mist/online_v6_windows` 里，六个系统的最终 `hyp.jsonl` 在 bundle `mist/overlap_study` 里；只想复核打分和表格时不必重新解码（R.5 节）。

**说话人盲一侧。** 出处：作业文件 `reports/gstar_si_v8/jobs/b3b4c1_r.json`、`b3b4c1.json`，AliMeeting 的重跑在 `ali_nosd_s0_b16.json`、`ali_nosd_s1_resume.json`。例如：

```bash
CUDA_VISIBLE_DEVICES=$CVD PYTHONPATH=.:third_party/Megatron-LM $PY -m experiments.uniss_qwen3_omni_v1.evaluation.gstar_si_stream_online_v6s \
  --thinker eval_outputs/uniss_qwen3_omni_v1/thinker_gstar_s2dlnosd_en2zh_v8/thinker_merged \
  --windows data/online_v6_20261031/windows_test_online_en2zh.jsonl \
  --out eval_outputs/uniss_qwen3_omni_v1/gstar_v8_20261103/runs/on_en2zh_S2dlnosd/hyp_s0.jsonl --shard 0 --num-shards 2 \
  --policy wait --zero-sd --window 1 --post-key lowlat --dir en2zh --batch 32 --max-gib 34
```

队列的用法（`reports/gstar_si_v8/gpuq8.py` 的文档字符串）：`GPUQ_CARDS=0,1,2,3,4,5,6,7 CAP=120000 OUR_MAX=70000 python reports/gstar_si_v8/gpuq8.py <日志目录>`，作业文件放进 `<日志目录>/add/`。

**带说话人 token 一侧。** 用 6.3 节的两个单方向同传 Thinker，分两批解码：一部分会议在 `reports/gstar_si_v6/make_v6_jobs.py` 的队列里（模块 `gstar_si_stream_online_v6`），其余窗口在 `reports/gstar_si_v7/make_v7_jobs.py p1` 里（`--policy wait --window 1 --post-key lowlat --batch 32 --max-gib 34`），由 `reports/gstar_si_v7/after_v7.sh` 合并到 `eval_outputs/uniss_qwen3_omni_v1/gstar_v7_20261101/on_<集合>_S2dl_full/hyp.jsonl`。v6 那一批经过多次重启，最终结果出自哪一次没有查清（12.5 节）。

**合并和打分**：`python reports/gstar_si_v8/after_v8.py`（8.6 节）。v6 那一批到底用了哪一次尝试仍然没有查清，但发布的 `on_<集合>_S2dl_full/hyp.jsonl` 就是作者打分时用的合并结果（`scores_ov2/<集合>_on_S2dl.json` 里记录的 `hyp` 正是这个文件，文件时间也早于分数文件），所以从它开始打分不受这个问题影响。

### 7.12 因果性检查和计算时间回放

**因果性检查**（附录 `app:causal`；两个脚本的文档字符串，脚本内固定种子）：

```bash
CUDA_VISIBLE_DEVICES=3 $J/venvs/nemo_diar/bin/python reports/gstar_si_v6/causality_test.py --out <目录> [--per-meeting 3]
python reports/gstar_si_v6/causality_compare.py --dir eval_outputs/uniss_qwen3_omni_v1/gstar_v6_20261031/causality
```

**计算时间回放**（附录 `app:online`）：

```bash
python experiments/mist_w3po_v1/scripts/wallclock_v11_launch.py [--dry]
python -m experiments.mist_w3po_v1.evaluation.wallclock_paper_json
```

启动脚本对抽出的会议（AMI 的 IS1009b、TS3003b、EN2002a，两个方向；AliMeeting 的 R8008_M8014、R8005_M8008）用 batch 1、独占一张卡重跑测试解码，外面包一层计时（`experiments.mist_w3po_v1.evaluation.timed_reads --target ...decode_crf_ckpt_finalpost --reads-out ... --keep-free-gib 16 --`），Talker 同样计时；被别的作业干扰的尝试会重跑，最多 3 次。然后 `M/evaluation/wallclock_v11.py` 汇总，第二条命令写 `EO/v11_paper/wallclock.json`（已在 git 里；其中系统 `b` 就是论文的 MIST）。
启动脚本会等待一个 v22 不用的实验的标记文件（`logs/mist_w3po_v1/joint/wb/WB_TEST_S4000_DONE`），并读取已有的 `$SPD/<文本run>__rlplem/talker_in`，所以要在 7.5 节之后运行，并且需要手工处理那个标记：它只检查文件是否存在（第 47、192 行），按 R.3 的 A4 用 `touch logs/mist_w3po_v1/joint/wb/WB_TEST_S4000_DONE` 建一个空文件即可（重建）。

---

## 8. 打分与统计

### 8.0 指标一览

| 指标 | 含义 | 脚本 | 用到的模型 |
|---|---|---|---|
| tcpBLEU（文本）、tcpASR-BLEU（语音） | 整场会议、带时间约束和说话人归属的 BLEU。输出说话人和参考说话人按 chrF 做一对一匹配（匈牙利算法），片段按时间归到参考单元，时间容差 2 s。同时给出全部、重叠区（`ov`）、单人区（`1spk`）的分数和内容召回 CR。 | `M/evaluation/score_run.py` 调用 `reports/gstar_si_v8/overlap_score.py`（`online=True`） | sacreBLEU 2.5.1：英文 `13a`，中文 `zh` |
| cpASR-BLEU | 整场会议的“拼接最小置换 BLEU”：每个输出说话人的全部语音转写拼在一起，和参考说话人做最优匹配。不看时间。 | `M/evaluation/cp_asr_bleu.py` | 同上 |
| 语音转写 | tcpASR-BLEU 和 cpASR-BLEU 的输入 | `evaluation/asr_transcribe.py`、`M/evaluation/asr_merge.py`、`asr_hyp.py` | 英文输出 Whisper-large-v3，中文输出 Paraformer-zh |
| speech LAAL | 每个词按它所在语音块开始播放的时刻计延迟（内部名 `LAAL_block`）。另有按块内均匀摊开的版本（`LAAL_spread`）。 | `M/evaluation/speech_latency_lit.py`、`on_refset.py`、`en2zh_lat.py`、`lat_units_dump.py` | — |
| StartOffset、EndOffset | 从一个参考单元开始（结束）到它的译文第一个（最后一个）词被听到的时间 | 同上（`LATU_MODE=perword`） | — |
| UTMOS、SIM | 自然度；和源说话人的音色相似度 | `M/talker/talker_quality.py` | `utmos22_strong`；`wavlm-base-plus-sv` |
| 语速、停顿 | 每秒语音的输出单元数；每分钟语音里不短于 0.5 s 的块间停顿数 | `M/evaluation/talker_block_pauses.py`、`v11_factorial_analysis.py` 的 `rate_stats` | — |
| 第二识别器 ASR-BLEU | 换一个识别器重算，检查增益不依赖于 Whisper / Paraformer | `M/evaluation/v11_asr2.py`、`v11_asr2_deloop.py` | 英文 Parakeet-TDT-0.6B-v2；中文 Whisper-large-v3（`language=zh`，OpenCC 繁转简） |
| COMET | 单元级的 `wmt22-comet-da`，用自己重新实现的推理代码 | `M/evaluation/v11_comet.py` | `Unbabel/wmt22-comet-da` |
| SAgBLEU、SAtBLEU | DiariST 的官方指标 | `M/evaluation/diarist_eval.py` 调用 DiariST 官方打分代码 | sacreBLEU 2.6.0（官方固定的是 2.3.1；作者抽查 2.5.1 结果相同） |

语音指标都在两个 TTS 种子上算。表里的 BLEU 是把两个种子的每场会议的 n-gram 统计量合并后算的（不是两个 BLEU 的平均）；延迟、语速、UTMOS 是两个种子的平均。

### 8.1 tcpBLEU 和 tcpASR-BLEU

```bash
python -m experiments.mist_w3po_v1.evaluation.score_run --run $DEC/<名字> --windows <在线窗口> \
  --ref-windows <参考窗口> --set zh2en|ali|en2zh [--asr $DEC/<名字>/hyp_asr.jsonl]
```

出处：`score_run.py` 的文档字符串和 `crf_pair_dev_orch.py` 的 `sscore` 作业。它先把分片合并成 `hyp.jsonl`，写 `score_text.json`；带 `--asr` 时再写 `score_asr.json`。已有分数文件时拒绝覆盖。
在线打分时，每个片段的提交时刻被限制在窗口的检测时刻之后。参考窗口见 5.9 节的 `RT_AMI`、`RT_ALI`、`RE_TEST`。
编排器已经在每个 run 结束时跑了这一步，一般不需要手工运行。

### 8.2 cpASR-BLEU

```bash
python -m experiments.mist_w3po_v1.evaluation.cp_asr_bleu --set ami --run <语音 run> [--run <第二个种子的 run>] [--hyp hyp_asr.jsonl] [--out <json>]
```

出处：文档字符串。计分范围和 tcpBLEU 相同（去掉犹豫词和没有参考的话语）；标成未知说话人的输出不参与匹配。主表的 cpASR-BLEU 由 8.9 节的 `table1_analysis` 直接调用 `cp_asr_bleu.cp_stats` 算出。

### 8.3 延迟

延迟一律在 chunk 协议下算：把解码结果和 5.9 节的 chunk 窗口文件一起交给延迟脚本，不重新解码。延迟不含计算时间（计算时间另见 7.12 节）。

三个集合用的入口不同（出处 `M/scripts/v11_p01_postproc.sh` 的 `latu()` 和 `M/scripts/table1_lat.sh`）：

```bash
# AMI Zh→En 测试、AliMeeting：先用 on_refset 把计分单元限制在参考集合上（--dr：AMI 用 zh2en，AliMeeting 用 ali，同 v11_p01_postproc.sh 的 DR）
env LATU_MODE=<perword|blockstart> CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.lat_units_dump \
  experiments.mist_w3po_v1.evaluation.on_refset --ref-win <RT_AMI 或 RT_ALI> --dr <zh2en 或 ali> \
  experiments.mist_w3po_v1.evaluation.speech_latency_lit --run $DEC/<名字> --talker $SPD/<名字>/talker --win <WT_AMIC 或 WT_ALIC> --out <输出.json>
# AMI En→Zh
env LATU_MODE=<perword|blockstart> CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.lat_units_dump \
  experiments.mist_w3po_v1.evaluation.en2zh_lat --ref-win <RE_TEST> --work <输出.json>.work --run $DEC/<名字> \
  --talker $SPD/<名字>/talker --win <WT_ENC> --out <输出.json>
# Zh→En dev：直接 speech_latency_lit --run ... --talker ... --win <dev 的 chunk 窗口> --out ...
```

- `lat_units_dump` 是一层包装：它运行后面的模块，并把每个计分单元的延迟另存为 `<输出.json>.units.jsonl`，供配对检验用。
- `LATU_MODE=perword` 给出 `LAAL_spread`、StartOffset、EndOffset；`LATU_MODE=blockstart` 给出论文的 speech LAAL（`LAAL_block`）。
- 文本延迟把 `--talker <目录>` 换成 `--text-only`。

各批 run 的延迟、停顿、质量由下面的后处理脚本统一产出（都只补缺、不覆盖，都支持 `DRY_RUN=1`）：

| 脚本 | 调用 | 输出 |
|---|---|---|
| `M/scripts/v11_p01_postproc.sh` | `SETS="ami ali en" ROWS_Z="R0:__t1c R1:__rlt1c ..." ROWS_E="..." bash experiments/mist_w3po_v1/scripts/v11_p01_postproc.sh`（脚本头部的用法） | `EO/joint/v11f_analysis/{lat/<模式>/<集合>_<行>_s<种子>.json, pauses/block_pauses_<集合>*.jsonl, quality/<run>/quality.json}` |
| `M/scripts/v21_postproc.sh` | `SETS="devz deve ami ali en" ROWS="F2:__rlc1q0s2 F4:__rlc1q0s4" bash .../v21_postproc.sh`；`ROWS="B01:__rlplemk1b01 B02:__rlplemk1b02 B04:__rlplemk1b04"`；`SETS="en" ROWS="BON:__rlbonk1"`（`v21_night.sh` 第 20、29 行，`v22b_bon_en2zh.sh` 第 72 行） | 同一个目录，行名 `F2`…`F10`、`B01`…、`BON` |
| `M/scripts/table1_lat.sh` | `bash experiments/mist_w3po_v1/scripts/table1_lat.sh <集合> <run> [<run> ...]`（集合是 `ami`、`ali` 或 `en`） | `EO/joint/table1_v14/lat/{perword,blockstart}/<run>.json(.units.jsonl)`，用于三个基线 |
| `M/scripts/alieval_postproc.sh` | 见 7.7 节 | `EO/joint/alieval_analysis/` 下同样的三类文件 |

行名用的是内部编号，和论文的行差一位：内部 `R0`、`R1`、`R2` 同论文；内部 `R3p` 是“调到同语速的规则”；内部 `R4`（`__rlplemk1`）是论文的 R3；内部 `R5`（`__rlplem`）是论文的 R4，即 MIST。

### 8.4 语音质量和停顿

```bash
python -m experiments.mist_w3po_v1.talker.talker_quality --talker $SPD/<名字>/talker --items $SPD/<名字>/talker_in/items.jsonl --out <json>
python -m experiments.mist_w3po_v1.evaluation.talker_block_pauses --talker <talker 目录> [--talker ...] [--min-gap 0.5]
```

出处：两个模块的文档字符串；后处理脚本里的调用带 `TORCH_HOME=$J/cache/torch` 和一张空闲的卡（约 2 GiB）。质量只在第一个 TTS 种子上算，取所有语音不短于 0.5 s 的流。

### 8.5 第二识别器和 COMET

出处：各模块的文档字符串。按顺序：

```bash
# 1. 第二识别器，在已有的纯语音 wav 上转写
$J/venvs/nemo_diar/bin/python experiments/mist_w3po_v1/evaluation/v11_asr2.py --backend parakeet --runs <英文输出的语音 run ...>
$J/conda_envs/uniss-eval/bin/python experiments/mist_w3po_v1/evaluation/v11_asr2.py --backend whisper_zh --runs <中文输出的语音 run ...>
# 2. 扩展打分并导出计分单元
python -m experiments.mist_w3po_v1.evaluation.v11_metrics run --out <目录>
# 3. COMET
python experiments/mist_w3po_v1/evaluation/v11_comet.py check
python experiments/mist_w3po_v1/evaluation/v11_comet.py score --scores <第 2 步的 scores 目录> --out <目录>
# 4. 汇总和去循环
python -m experiments.mist_w3po_v1.evaluation.v11_summarize
python -m experiments.mist_w3po_v1.evaluation.v11_asr2_deloop
# 5. 写成论文用的 JSON
python -m experiments.mist_w3po_v1.evaluation.metricsv_paper_json
```

- 第 1 步读 `$SPD/<run>/talker/asr_speech_merged.jsonl`，写 `EO/v11_metrics/asr2/<run>/asr2_speech.jsonl`。
- 第 3 步的 `check` 用 COMET 官方包的例子核对重新实现的推理代码。
- 第 4 步的“去循环”规则在打分前定好，并对所有系统同样应用：1–6 个汉字（或 1–3 个英文词）连续重复不少于 4 次的只保留一次；含视频片尾套话的话语清空。原因是 Whisper 在短的中文片段上会循环输出，而且在 B 的音频上比在 MIST 的音频上多约四倍，不处理会夸大 En→Zh 的增益。论文报告的是去循环后的数字（`EO/v11_metrics/summary_v11_p14_deloop.json`）。
- 第 5 步写 `EO/v11_paper/metricsv.json`。这些工具都拒绝覆盖已有输出。

### 8.6 重叠研究的打分

```bash
python reports/gstar_si_v8/after_v8.py
```

它合并 7.11 节的分片，然后调用 `reports/gstar_si_v8/rescore_existing.py`。后者对每个系统运行 `overlap_score.score(dr, W, H, RW, U, online=True, split=..., relabel=k.endswith("nosd"))`：说话人盲的系统在打分前做因果重标，带说话人 token 的系统不重标。输出是 `eval_outputs/uniss_qwen3_omni_v1/gstar_v8_20261103/scores_ov2/<集合>_on_S2dl.json` 和 `<集合>_on_<集合>_S2dlnosd.json`。
参考：AMI 用 `$D/e2e_gstar[_zh2en]_v1/windows_test_ref.jsonl`，AliMeeting 用机器翻译的 `data/alimeeting_si_v1/windows_test_ref.jsonl`。

`rescore_existing.py` 用 `sys.path.insert` 从 `paper/gstar_si_v8/scripts` 导入 `systems_v7`，`after_v8.py` 调用 `paper/gstar_si_v8/scripts/make_tables_v8.py`。`paper/gstar_si_v8` 在作者机器上是一个嵌套的 git 仓库，没有进主仓库；这 20 个脚本已原样放进补充文件，在仓库根目录运行 `cp -rn docs/reproduce/artifacts/mist/paper .` 放回原位即可，不需要改路径。

不重新解码、只用发布的 `hyp.jsonl` 或 `scores_ov2/` 的做法见 R.5 节（C3 后面的“从 `hyp.jsonl` 重算重叠研究的分数”）；那里直接运行 `after_v8.py` 的后两步，因为 `after_v8.py` 把解释器写死成作者的 `uniss-eval` 路径。

显著性由 `make_tables_v8.py` 计算：会议级符号翻转检验，10,000 次自助重采样（带一个解码噪声项），`default_rng(20261103)`，12 个对比做 Holm 校正。

### 8.7 DiariST 官方指标

```bash
python -m experiments.mist_w3po_v1.evaluation.diarist_eval all
python -m experiments.mist_w3po_v1.evaluation.diarist_eval extra --sub test --key X-Translator:asr --run jtest_ali_xtranslator_default --hyp hyp_asr.jsonl
```

出处：模块的文档字符串和 `reports/mist_w3po_v1/diarist_eval_results.zh-CN.md` 第 5 节。`all` 用官方的 `generate_data_json.py` 生成参考、转换假设、原样运行官方的 `diarist/scoring/eval.py`。
我们的输出按 DiariST 的 mini-session 切开：每个片段的会议时刻是窗口起点加片段起点，归到包含这个时刻的 mini-session（重叠处归后一个）。测试 195 个 mini-session，dev（即 `Eval_Ali` 的 8 场）76 个。
输出是 `EO/diarist_eval/diarist_eval_v1.json`（已在 git 里）和 `diarist_eval_v1_extra_jtest_ali_xtranslator_default.json`（X-Translator 一行需要，也已在 git 里）。DiariST 论文里已发表的几行数字写死在表格生成脚本的 `PUBLISHED` 里。

### 8.8 播放队列 CRF 的 CPU 检查

这些检查只读候选文件，不用 GPU。出处：各模块的文档字符串。

```bash
# 只用局部项的教师与完整 CRF 的对比（论文方法一节里“局部教师的代价”那几句）
python -m experiments.mist_w3po_v1.talker.local_teacher --cands '<候选目录>/cands_*.jsonl' --win <训练窗口> [--lang cmn --units char] [--drop 0.3] --out <json>
# 网格和积压上限的敏感性
python -m experiments.mist_w3po_v1.talker.grid_sensitivity --cands '<glob>' --win <训练窗口> [--lang cmn --units char] --out <json>
# CRF 对更快候选的偏好是否随积压上升
python -m experiments.mist_w3po_v1.talker.v21_rate_structure --cands '<glob>' --win <训练窗口> --out <json> [--units char]
```

已有的输出：`EO/talker_crf/v23_local/{precheck,grid}_{zh2en,en2zh}.json`（在 git 里）和 `EO/talker_crf/v21_check1/{zh2en,en2zh}.json`（也在 git 里）。这些检查读的候选文件在 bundle `mist/decode_outputs` 里（`EO/speech/<训练会议 run>/talker_cands/`，两个 run 名见 6.7 节），训练窗口在 `mist/windows` 里；不用 GPU 时按 R.5 的 C1 下载即可。

### 8.9 汇总分析和统计检验

所有配对检验的做法相同（附录 `app:sig10`）：以会议为单位；对每场会议的差值做精确的双侧符号翻转检验（枚举全部 2^M 种翻转）；95% 区间来自 10,000 次会议级自助重采样；BLEU 的差值由每场会议的 n-gram 统计量求和后计算，两个 TTS 种子按会议合并；同一族内做 Holm 校正。随机数种子是固定的，见下表。

| 分析 | 命令 | 输出 | 种子 |
|---|---|---|---|
| 主表：五个系统、MIST 对每个系统的配对检验 | `python -m experiments.mist_w3po_v1.evaluation.table1_analysis --out <json> [--extra name=label:set=run[,run]...]` | `EO/joint/table1_v14/table1_v1.json` | `default_rng(20261116)`；cpASR 和 tcpASR 各一个 Holm 族，延迟不校正 |
| 消融 R0–R4 和“调到同语速的规则” | `python -m experiments.mist_w3po_v1.evaluation.v11_factorial_analysis --sets ami ali en --rows R0:__t1c R1:__rlt1c ... --out <新 json> --shift-z 8 --shift-e 8` | `EO/joint/v11f_analysis/factorial_test_v1.json` | 20261114 |
| 固定偏移 +2…+4 | `$PY -m experiments.mist_w3po_v1.evaluation.v21_rate_analysis --out $JO/v11f_analysis/v21_rate_final.json`（`v21_night.sh` 第 21 行） | `v21_rate_final.json` | — |
| 预算扫描 | `python -m experiments.mist_w3po_v1.evaluation.v21_budget_analysis --out <新 json>` | `v21_budget_v1.json` | — |
| 固定偏移 +6…+10、quality-only | `$PY -m experiments.mist_w3po_v1.evaluation.v22_analysis --stage test --crf $CH --out $A/v22_test.json`（`v22_run.sh` 第 60 行）；`... --stage test --crf none --bon-en --out $A/v22_test_b.json`（`v22b_bon_en2zh.sh` 第 73 行） | `v22_test.json`、`v22_test_b.json` | — |
| 延迟分解、语速、UTMOS 的配对差 | `python -m experiments.mist_w3po_v1.evaluation.post_review_v10_analysis --out <新 json>` | `EO/joint/post_review_v10/analysis_v1.json` | 20261114 |
| 锁定测试集 | `python -m experiments.mist_w3po_v1.evaluation.alieval_analysis --out <新 json>`，然后 `python -m experiments.mist_w3po_v1.evaluation.alieval_paper_json` | `EO/joint/alieval_analysis/analysis_v1.json`、`EO/v11_paper/alieval.json` | — |
| 消融表写成论文用的 JSON | `python -m experiments.mist_w3po_v1.evaluation.factorial_paper_json --analysis <分析 json>` | `EO/v11_paper/factorial.json` | — |

几点说明：

- 上表命令里的 `$JO` 是 `EO/joint`，`$A` 是 `EO/joint/v11f_analysis`（各脚本开头的定义）。
- `table1_analysis` 的 B 和 MIST 两行读 `EO/joint/v11f_analysis/lat/` 下内部行名 `R0`、`R5` 的延迟文件，其他系统读 `EO/joint/table1_v14/lat/`。所以要先跑完 8.3 节的后处理。
- 产生 `table1_v1.json` 的那一行完整命令没有记录（12.5 节）。JSON 的 `systems` 字段按顺序记了六个系统的 key、label、run 和 `exploratory` 标记，`systems()` 把 `--extra` 插在两个外部基线之后、B 之前，所以按 `--extra` 的语法（`[~]key=label:set=run,run;set=run,run`）还原出的命令是（重建；两个 `--extra` 的顺序决定自助重采样的随机数顺序，要保持这个顺序）：

  ```bash
  T=_blind_s03000_rel__t1c
  python -m experiments.mist_w3po_v1.evaluation.table1_analysis --out <新 json> \
    --extra "cascade=Cascade:ami=jtest_ami_cascade$T,jtest_ami_cascade${T}_tts2;en=jtest_en_cascade$T,jtest_en_cascade${T}_tts2;ali=jtest_ali_cascade$T,jtest_ali_cascade${T}_tts2" \
    --extra "~xtraw=X-Translator (no gain):ami=jtest_ami_xtranslator_default;en=jtest_en_xtranslator_default"
  ```
- `v11_factorial_analysis` 的 `--rows` 完整列表没有逐字记录，但 `factorial_test_v1.json` 里每一行都记了它读的两个 run，由此可以还原（重建）：`--sets ami ali en --rows R0:__t1c R1:__rlt1c R2:__rlc1s2 R3:__rlc1b1s2 'R3p:__rlc1b1s{N}' R4:__rlplemk1 R5:__rlplem R6:__rlplemf --shift-z 8 --shift-e 8 --out <新 json>`。`R6`（`__rlplemf`，一个 v22 不用的“限制停顿的 PA Talker”）不在 Holm 族里，它的 Talker 也没有发布；复现时去掉 `R6:__rlplemf`：各行的点估计和符号翻转检验的 p 值不变，只少了 `R6-R5` 这一个对比；但三个集合共用一个 `default_rng(20261114)`，少了 `R6-R5` 的自助重采样后，`ali`、`en` 两个集合的 95% 区间会有很小的差别。走路线 C（R.5 节）时不用去掉：R6 在 AMI Zh→En 和 AliMeeting 上的解码和 Talker 结果都在 bundle `mist/decode_outputs` 里（En→Zh 的 R6 当时就没有跑），保留它，并且先解出 `v11f_analysis/quality/`（R.5 的 C1），自助重采样的随机数顺序就和作者的相同（2026-12-20 实测逐项相同）。行名和后缀的对应见 8.3 节末尾。出处：模块文档字符串和 `reports/mist_w3po_v1/v11_p01_factorial_results.zh-CN.md`。
- `v22_analysis` 的 `--crf` 参数指的是一个只在 dev 上试过、没有被采用的选择方式；`v22_run.sh` 里 `$CH` 是 dev 阶段的结论，没有胜出者时是 `none`。
- `post_review_v10_analysis` 的文档字符串里还列了两个 v22 不用的系统（`m0`、`m`）；它需要这些系统的延迟文件才能原样运行（12.5 节）。这两个系统的 run 在 bundle `mist/decode_outputs` 里，作者的延迟文件在 `mist/analysis_intermediates` 里（也可以按 R.5 的 C2 末尾在 CPU 上重建）。
- `alieval_analysis` 会导入 `paper/gstar_si_v10/scripts` 下的表格代码（已跟踪）。

---

## 9. 表图对应表

v22 的 `main.tex` 实际 `\input` 的表和图如下。`generated/` 下还有很多旧版本的表（`tab_v10_*`、`generated/v14`–`v19` 里未被引用的文件等），它们不属于这一版。
“生成方式”一列里的“手工”表示这个 `.tex` 文件没有生成脚本，数字是从结果 JSON 里手工抄进去的。

| 论文里的表或图 | LaTeX 文件（在 `paper/gstar_si_v22/` 下） | 生成方式 | 结果文件 | 产生结果的步骤 |
|---|---|---|---|---|
| Figure `fig:motivation`、`fig:arch`、`fig:pa` | `figures/motivation.tex`、`figures/arch.tex`、`figures/pa_lattice.tex` | 手工绘制的 TikZ 示意图 | — | — |
| Table `tab:main`（主表） | `generated/v20/tab_systems.tex` | `scripts/make_tables_v18.py` 的 `tab_systems()`，生成后又手工改过 | `EO/joint/table1_v14/table1_v1.json`（已跟踪的副本在 `reports/mist_w3po_v1/table1_v14/`） | 7.5、7.8–7.10 节的语音 run；8.3 节的延迟；8.9 节的 `table1_analysis` |
| Table `tab:syssig`（MIST 对每个系统的检验） | `generated/v20/tab_syssig.tex` | `make_tables_v18.py` 的 `tab_syssig()` | 同上 | 同上 |
| Figure `fig:tradeoff`（质量–延迟平面） | `generated/v20/fig_tradeoff.tex` | `make_tables_v18.py` 的 `fig_tradeoff()`，生成后又手工改过 | `table1_v1.json` 和 `EO/joint/v11f_analysis/factorial_test_v1.json` | 同上，加 7.6 节 |
| Table `tab:overlap`（重叠研究） | `generated/v20/tab_overlap.tex` | `make_tables_v18.py` 的 `tab_overlap()`：每行六个数字写死在脚本里，只和 `generated/v14/tab_ovmain.tex` 核对 | `eval_outputs/uniss_qwen3_omni_v1/gstar_v8_20261103/scores_ov2/*.json` | 7.11、8.6 节；原始表由 `make_tables_v8.py` 生成 |
| Table `tab:reg8`（重叠研究的分区和检验） | `generated/clean/tab_v8_reg.tex` | `make_tables_v8.py` 生成，`paper/gstar_si_v11/scripts/make_tables_v10.py` 的 `sanitize_legacy()` 只改措辞和数字格式；之后手工改过两处（v17 把 `[t]` 改成 `[!t]`，v18 删掉“holds / tie / fails”一列和标题里定义它的那句，见 `paper/gstar_si_v18/CHANGELOG_v18.md`），数字没动 | 同上，加 `generated/v8_tests.json` | 同上 |
| Table `tab:ablation`（消融） | `generated/v21/tab_ablation.tex` | 手工 | R0–R4：`factorial_test_v1.json`；两行对照：`EO/joint/v11f_analysis/v22_test.json`、`v22_test_b.json` | 7.5、7.6 节；8.3 节；8.9 节的 `v11_factorial_analysis`、`v22_analysis` |
| Figure `fig:crf`（PA Talker 对固定偏移和 quality-only） | `generated/v21/fig_crf.tex` | 手工（坐标是各行相对 R2 的差） | `v22_test.json`、`v22_test_b.json` | 同上 |
| Table `tab:pacontrols`（PA Talker 的全部对照） | `generated/v21/tab_pacontrols.tex` | 手工 | `v21_rate_final.json`（+2…+4）、`v22_test.json` 和 `v22_test_b.json`（+6…+10、quality-only）、`v21_budget_v1.json`（预算）、`factorial_test_v1.json`（R2、R3、调到同语速的规则、R4） | 6.7、6.8 节的对照 Talker；7.6 节；8.9 节 |
| Table `tab:robust`（稳健性汇总） | `generated/v20/tab_robust.tex` | `make_tables_v18.py` 的 `tab_robust()`：数字写死，只和 v14 的四张表核对；生成后又手工改过标题 | 见 `tab:metricsv11`、`tab:speech`、`tab:alieval`、`tab:syssig` 各行 | 见各行 |
| Table `tab:speech`（B 和 MIST 的语音：延迟、语速、UTMOS、SIM） | `generated/v20/tab_speech.tex` | `make_tables_v18.py` 的 `fix_speech()` 改写 `generated/v14/tab_speech.tex`；后者是 `make_tables_v14.py` 对 `tab_v11_postreview.tex` 的改写，再往上是 `make_tables_v11.py`、`make_tables_v10.py` 的 `postreview()` | `EO/joint/post_review_v10/analysis_v1.json`（已跟踪；`make_tables_v10.py` 只从它取这张表的数字）。整条链在干净环境里逐字节重现（9.1 节） | 8.3、8.4 节；8.9 节的 `post_review_v10_analysis` |
| Figure `fig:decomp`（延迟分解） | `generated/v20/fig_decomp.tex` | 手工（数字取自 `generated/v20/tab_delay.tex`） | 同下一行 | 同下一行 |
| Table `tab:decompfull`（延迟分解，dev 和 test） | `generated/v20/tab_decompfull.tex` | `fix_decomp_full()` 改写 `generated/v14/tab_decomp.tex`；原始表来自 v10、v11 的生成器（`make_tables_v10.py` 写的 `tab_v10_decomp.tex`） | `EO/crf/t_eval/<语音run>/lat_chunk_<语音run>{,_tts2}.json` 的 `p_model_lag`、`p_detector_wait`、`p_queue_wait`、`p_last_block_dur` 等字段（bundle `mist/analysis_intermediates`）。整条链在干净环境里逐字节重现（9.1 节） | 7.5 节；8.3 节 |
| Table `tab:alieval`（锁定测试集） | `generated/v20/tab_alieval.tex` | `tab_alieval_single()`：数字写死，和 `generated/v14/tab_alieval.tex` 核对 | `EO/joint/alieval_analysis/analysis_v1.json`、`EO/v11_paper/alieval.json` | 5.11、7.7 节；8.9 节 |
| Table `tab:metricsv11`（第二识别器和 COMET） | `generated/v20/tab_metricsv.tex` | `rename_asr("tab_metricsv")` 改写 v14 的表；原始表来自 `EO/v11_paper/metricsv.json` 里的 LaTeX 片段 | `EO/v11_metrics/summary_v11_p14_deloop.json`、`EO/v11_paper/metricsv.json` | 8.5 节 |
| Table `tab:diarist`（DiariST 官方指标） | `generated/v20/tab_diarist.tex` | `make_tables_v14.py` 的 `diarist_table()`，再经 `fix_diarist()` 改措辞 | `EO/diarist_eval/diarist_eval_v1.json` 和 X-Translator 的 `..._extra_...json` | 8.7 节 |
| Table `tab:e7`（SeamlessStreaming 细节） | `generated/v20/tab_e7.tex` | `make_tables_v10.py` → `make_tables_v11.py` → `make_tables_v14.py` → `rename_asr("tab_e7")` | `$DEC/jtest_*_seamless_default/score_{text,asr}.json` 和延迟文件 | 7.8 节 |
| Table `tab:data`（数据统计） | `generated/tab_data.tex` | `paper/gstar_si_v11/scripts/make_tables.py` 的 `data_stats()` 输出的冻结副本，手改一处（`[t]` 改成 `[!htbp]`）；10 行数字可以从窗口文件重新算出（9.1 节） | 5.12 节 | 第 5 节 |
| Table `tab:hyper`、`tab:hyper2`，Algorithm 1–2 | `sections/appendix_v22.tex` | 手写 | — | 第 6 节的设置 |
| 正文和附录里的行内数字 | `generated/macros*.tex`、`generated/v14/macros_v14.tex`、`generated/switches_v11.tex`、`generated/v14/switches.tex` | 编译时用到的只有 27 个键：`v10:` 17 个（`make_tables_v10.py`），`v11:` 4 个（`make_tables_v11.py`，读 `EO/v11_paper/alieval.json` 和 `macros_v10.tex`），`v14:` 4 个（`make_tables_v14.py`，读 `table1_v1.json`），`v6:caus:cuts`、`v6:caus:maxabs`（`make_tables_v6.py`）；`macros.tex`、`macros_v7.tex`–`macros_v9.tex` 只被 `\input`，没有一个键出现在编译的文字里 | 见 9.1 节 | 8.5、8.9 节 |

表格生成链的事实：

- 链条是 `paper/gstar_si_v11/scripts/make_tables_v10.py` → `paper/gstar_si_v11/scripts/make_tables_v11.py` → `paper/gstar_si_v14/scripts/make_tables_v14.py` → `paper/gstar_si_v22/scripts/make_tables_v18.py`。每一级都读上一级写出的 `.tex`，并各自写进所在版本目录的 `generated/`。
- `make_tables_v18.py` 写的是 `generated/v18/`，对内容不同的已有文件拒绝覆盖（除非加 `--force`）。用法（脚本的文档字符串，那里的目录名是 v18）：`cd paper/gstar_si_v22 && python3 scripts/make_tables_v18.py`。
- v22 实际引用的是 `generated/v20/` 和 `generated/v21/`。`v20` 是把 `v18` 的输出拷到 `v19`、手工改了 `tab_systems`、`fig_tradeoff`、`tab_robust` 三个文件（只改了标题和浮动体位置，数字没动）、再拷到 `v20` 并加上手写的 `fig_decomp.tex` 得到的。`v21` 的三个文件全是手写的。git 里没有 `generated/v22/`。
- 所以，重跑生成器能逐字节得到 PDF 用的 8 个 `v20` 表，其余 4 个手改或手写的 `v20` 文件、3 个 `v21` 文件、`clean/tab_v8_reg.tex` 和 `tab_data.tex` 只能逐个核对数字；9.1 节逐个文件列出了结果。

### 9.1 生成文件的来源

下面逐个列出 PDF 实际读入的生成文件。清单来自 `pdflatex -recorder` 编译 v22 得到的 `main.fls`（2026-12-20）：除 `sections/` 下 8 个文件和 `figures/{motivation,arch,pa_lattice}.tex` 三个手绘 TikZ 图外，PDF 只读入下表的 27 个生成文件；`generated/v17`–`v19`、`generated/v18/`、`tab_v10_*` 等都不编译。`main.tex` 里所有 `\if` 开关（`switches_v11.tex`、`v14/switches.tex`）都是 true。宏文件只按编译的文字里出现的 `\num{...}` 键核对：一共 27 个键，见上表最后一行。

“结果”一列是 2026-12-20 在只有 git 克隆、HF 下载（C1，含 `mist/v8_appendix_inputs`、`mist/provenance_extras`）和补充文件的干净环境里按下面的命令重跑后，和 `paper/gstar_si_v22/` 下文件比较的结果。

| 文件（`paper/gstar_si_v22/generated/` 下） | 生成脚本 | 输入 | 结果 |
|---|---|---|---|
| `macros.tex`、`macros_v7.tex`、`macros_v9.tex` | 旧版本的 `make_tables.py`、`make_tables_v7.py`、`make_tables_v9.py`（冻结输出） | — | 编译的文字不用其中任何键，文件只需存在（在 git 里）；没有重跑 |
| `macros_v6.tex` | `paper/gstar_si_v11/scripts/make_tables_v6.py`（冻结输出） | 编译只用 `v6:caus:cuts`（156）和 `v6:caus:maxabs`（4.9e-04），两者读 `eval_outputs/uniss_qwen3_omni_v1/gstar_v6_20261031/causality/cuts_v2.jsonl` | 2026-12-20 补进数据包 `mist/provenance_extras` 后，干净环境里按脚本的公式（行数；`vs_dump.max_abs` 的最大值，`{:.1e}`）算出 156 和 4.9e-04，和论文相同（`make_tables_v6.py` 整个脚本的其余输入不全，只核对这两个编译用到的键） |
| `macros_v8.tex` | `paper/gstar_si_v8/scripts/make_tables_v8.py` | `gstar_v8_20261103/scores_ov2/`（`mist/overlap_study`）、`gstar_v8_20261103/{b5,b6,b7,b8,c2,latency}/`（`mist/v8_appendix_inputs`）、`generated/v6_extras.json`（补充文件）、`data/online_v6_20261031/`（`mist/online_v6_windows`） | 解开 `mist/provenance_extras` 后与 v22 的副本逐字节相同（2026-12-20 干净环境实测）；编译不用任何 `v8:` 键 |
| `macros_v10.tex` | `paper/gstar_si_v11/scripts/make_tables_v10.py` | `EO/decode/*/score_*.json`、`EO/crf/t_eval/`、`EO/joint/post_review_v10/analysis_v1.json`、`generated/v10_inputs/`（git）等，见脚本文档字符串 | 解开 `mist/provenance_extras` 后，`macros_v10.tex`、`tab_v10_{calib,drift,s2sel}.tex` 与 git 里的逐字节相同，`generated/v10_missing.json` 为 `{}`（2026-12-20 干净环境实测）。编译用的 17 个键里 14 个 `v10:c:*` 是脚本里写死的常数，3 个 UTMOS 差读 `analysis_v1.json` |
| `macros_v11.tex`、`switches_v11.tex` | `paper/gstar_si_v11/scripts/make_tables_v11.py` | `generated/macros_v10.tex`、`generated/tab_v10_*.tex`、`EO/v11_paper/*.json`（git） | 逐字节相同（连同不编译的 13 个 `tab_v11_*.tex`）。要用 git 里的 `EO/v11_paper/alieval.json`：用 `alieval_paper_json` 重新生成的那份措辞不同（C3 表），会让 `v11:ae:verdict` 和 `tab_v11_alieval.tex` 的文字变，但两者都不编译 |
| `v14/macros_v14.tex`、`v14/switches.tex` | `paper/gstar_si_v14/scripts/make_tables_v14.py` | `EO/joint/table1_v14/table1_v1.json`（git） | 逐字节相同 |
| `clean/tab_v8_reg.tex` | `make_tables_v8.py` 写 `tab_v8_reg.tex`，`make_tables_v10.py` 的 `sanitize_legacy()` 写 `clean/` 下的版本，之后手改 | `gstar_si_v11/generated/tab_v8_reg.tex`（git，和 `make_tables_v8.py` 重跑的输出逐字节相同） | `sanitize_legacy()` 的输出和 `gstar_si_v11/generated/clean/tab_v8_reg.tex` 逐字节相同；v22 的副本另外删了 holds 一列和标题里的一句、`[t]` 改成 `[!t]`（9 节表），12 行数字相同 |
| `tab_data.tex` | `paper/gstar_si_v11/scripts/make_tables.py` 的 `data_stats()`（冻结输出，`[t]` 手改成 `[!htbp]`） | `$D/{e2e_gstar_v1,e2e_gstar_zh2en_v1}/windows_{train,validation,test}_ref.jsonl`（ami-zh）、`data/alimeeting_si_v1/windows_test_ref.jsonl`（`mist/alimeeting_refs`） | 用下面的命令重算的 10 行和文件里的逐字相同 |
| `v20/tab_syssig.tex`、`tab_overlap.tex`、`tab_speech.tex`、`tab_decompfull.tex`、`tab_alieval.tex`、`tab_metricsv.tex`、`tab_diarist.tex`、`tab_e7.tex` | `paper/gstar_si_v22/scripts/make_tables_v18.py`（读 `generated/v14/*.tex`，后者由 `make_tables_v14.py` 从 `tab_v11_*.tex`、`clean/tab_v8_ovmain.tex`、`diarist_eval_v1*.json` 写出） | `table1_v1.json`、`factorial_test_v1.json`、`generated/v14/*.tex`（git） | `make_tables_v14.py` 重跑的 12 个 `v14/*.tex` 和 v22 的 `generated/v14/` 逐字节相同；`make_tables_v18.py` 重跑的 14 个 `v18/*.tex` 和 git 里的逐字节相同；这 8 个 `v20` 文件和 `v18` 的同名文件逐字节相同 |
| `v20/tab_systems.tex`、`fig_tradeoff.tex`、`tab_robust.tex` | `make_tables_v18.py`，之后手改 | 同上 | 和重跑的 `v18` 同名文件只差标题文字（`tab_robust` 另把 `[t]` 改成 `[!htbp]`），数字逐个相同 |
| `v20/fig_decomp.tex` | 手写 | `v20/tab_delay.tex`（= 重跑的 `v18/tab_delay.tex`） | 24 个条形长度和 6 个总数都等于 `tab_delay` 的值；标题里的 74–78% 是三个集合上 queue wait 减少的比例（0.40/0.54 = 74.1%、1.00/1.33 = 75.2%、0.51/0.65 = 78.5%，最后一个是截断而不是四舍五入） |
| `v21/tab_ablation.tex`、`tab_pacontrols.tex`、`fig_crf.tex` | 手写 | `factorial_test_v1.json`、`v22_test.json`、`v22_test_b.json`、`v21_rate_final.json`、`v21_budget_v1.json`（git；都能按 R.5 重算） | 数字全部对得上，几处 …5 的舍入方向不一致，见 R.5 的实测结果表 |

把能重新生成的文件（`macros_v8/v10/v11.tex`、`switches_v11.tex`、`v14/` 两个文件、上表 8 个 `v20` 文件）换成重跑的版本、其余保持原样后再编译，得到的 22 页 PDF 和仓库里的 `main.pdf` 逐页文本相同。

重新生成的命令（在仓库根目录；先完成 C1，包括 `cp -rn docs/reproduce/artifacts/mist/paper .`）。前四个脚本直接覆盖已有的同名输出，`make_tables_v18.py` 则拒绝覆盖内容不同的文件；要和作者的文件比较，先把 git 里的输出挪到别处（`paper/gstar_si_v8` 不在主仓库的 git 里，它的输出直接和 `paper/gstar_si_v22/generated/` 下的同名文件比较）：

```bash
PY=$J/conda_envs/uniss-eval/bin/python
(cd paper/gstar_si_v8 && $PY scripts/make_tables_v8.py)          # tab_v8_*.tex、fig_v8_overlap.tex、v8_tests.json、macros_v8.tex
(cd paper/gstar_si_v11 && $PY scripts/make_tables_v10.py && $PY scripts/make_tables_v11.py)
# gstar_si_v14 的 generated/ 不在 git 里；make_tables_v14.py 的输入和 gstar_si_v11 里的同名文件相同，从那里拷
mkdir -p paper/gstar_si_v14/generated/clean
cp -n paper/gstar_si_v11/generated/tab_v11_*.tex paper/gstar_si_v14/generated/
cp -n paper/gstar_si_v11/generated/clean/tab_v8_ovmain.tex paper/gstar_si_v14/generated/clean/
(cd paper/gstar_si_v14 && $PY scripts/make_tables_v14.py)        # 写 paper/gstar_si_v14/generated/v14/
for f in paper/gstar_si_v22/generated/v14/*; do cmp "$f" paper/gstar_si_v14/generated/v14/$(basename "$f"); done
(cd paper/gstar_si_v22 && $PY scripts/make_tables_v18.py)        # 写 generated/v18/（先把 git 里的 generated/v18/ 挪走）
# tab_data 的 10 行（用 make_tables.py 自己的 data_stats()；整个 make_tables.py 跑不起来，见 5.12 节）
$PY - <<'PYEOF'
import sys; sys.path.insert(0, "paper/gstar_si_v11/scripts")
import make_tables as mt
ds = {dr: mt.data_stats(dr) for dr in mt.DIRS}; ds["ali"] = mt.data_stats("ali", ("test",))
for dr, sp in [(d, s) for d in mt.DIRS for s in ("train", "validation", "test")] + [("ali", "test")]:
    d = ds[dr][sp]
    print(dr, sp, d["meetings"], mt.thousands(d["windows"]), f"{d['hours']:.1f}", f"{d['mean_s']:.1f}", mt.thousands(d["utts"]),
          f"{100 * d['multi'] / d['windows']:.1f}", f"{100 * d['overlap'] / d['windows']:.1f}")
PYEOF
```

`make_tables_v10.py` 里写死的 `/tmp/claude-0/...` 路径只在存在时才读（复制 `v10_inputs/`，那些文件已在 git 里），可以忽略。

---

## 10. 编译 PDF

`paper/gstar_si_v22/` 自带编译所需的全部文件（`main.tex`、`sections/`、`figures/`、`generated/`、`acl.sty`、`acl_natbib.bst`、`references.bib`、`main.bbl`），不依赖仓库里的其他东西，也不需要任何实验输出。整个目录约 2.9 MB。

- **参考编译。** 仓库里的 `main.pdf`（22 页，正文 8 页）是用 pdfLaTeX 加 BibTeX 编译的（TeX Live 2026，pdfTeX 1.40.29；`CHANGELOG_v22.md` 记的是“TinyTeX pdflatex + bibtex，无错误、无未定义引用、无 overfull box”）。
- **命令。** 作者没有把编译写成脚本，逐字的命令序列没有记录。按 LaTeX 的常规做法，在 `paper/gstar_si_v22/` 下依次运行 `pdflatex main`、`bibtex main`、`pdflatex main`、`pdflatex main`。因为 `main.bbl` 已经在 git 里，不装 BibTeX 时只运行两遍 `pdflatex main` 也能得到完整的参考文献。
- **Overleaf。** 把整个目录上传，编译器选 pdfLaTeX，主文档选 `main.tex`（`main.tex` 第一行的注释）。
- **tectonic。** 也能编译，但得到 23 页而不是 22 页，摘要里的一个连接号会因为缺字形而显示不出来。核对版面时请用 pdfLaTeX。
- **宏包。** 除常见宏包外还要 `dsfont`（TeX Live 包名 `doublestroke`）和 `CJKutf8` 加 `gbsn` 字体（包名 `cjk`、`arphic`）；2026-12-20 用一个缺 `doublestroke` 的 TeX Live 编译时停在 `dsfont.sty' not found`，TinyTeX 可以用 `tlmgr install doublestroke cjk arphic` 补上。
- **核对。** 编译结果应当是 22 页，没有未定义引用。`main.tex` 把未定义的数字键印成 **??** 并在日志里留下 `undefined number key` 警告，`grep -c 'undefined number' main.log` 应当是 0。

改了实验数字之后要更新 PDF 时：重新生成 `generated/v18/`（第 9 节），把变化同步到 `generated/v20/` 里对应的文件，并手工更新 `generated/v21/` 的三个文件和 `generated/v20/fig_decomp.tex`，再编译。

---

## 11. 核对数字

下面是论文表里的主要数字。重跑后应当接近这些值；不能逐比特一致的原因见 12.7 节。

**主表**（每格依次是 cpASR-BLEU / tcpASR-BLEU / speech LAAL，单位 s）：

| 系统 | AMI Zh→En | AMI En→Zh | AliMeeting |
|---|---|---|---|
| SeamlessStreaming | 12.10 / 8.48 / 2.73 | 13.79 / 11.31 / 2.50 | 13.59 / 9.42 / 3.24 |
| X-Translator | 12.05 / 8.64 / 2.69 | 23.31 / 19.96 / 2.74 | 19.46 / 13.77 / 2.77 |
| Cascade | 24.88 / 18.37 / 3.51 | 35.07 / 30.97 / 2.80 | 21.81 / 16.16 / 3.55 |
| B | 24.72 / 18.07 / 3.12 | 35.83 / 31.65 / 2.54 | 22.60 / 16.73 / 3.28 |
| MIST | 26.84 / 20.35 / 3.03 | 36.49 / 32.23 / 2.43 | 24.04 / 18.08 / 2.95 |

**文本**（deadline Thinker，tcpBLEU）：25.02 / 41.15 / 21.43（AMI Zh→En / AMI En→Zh / AliMeeting）。这是最先能核对的数字：7.2 节的文本解码跑完后看 `$DEC/<文本run>/score_text.json`。

**消融**（tcpASR-BLEU，三个集合；EndOffset，三个集合）：

| 行 | tcpASR-BLEU | EndOffset（s） |
|---|---|---|
| R0 = B | 18.07 / 31.65 / 16.73 | 4.08 / 3.48 / 4.57 |
| R1 + 读级合并 | 18.32 / 31.67 / 16.62 | 4.00 / 3.45 / 4.41 |
| R2 + 按积压调语速 | 19.88 / 31.91 / 17.49 | 3.31 / 3.05 / 3.47 |
| R3 + PA Talker | 20.17 / 31.93 / 17.82 | 3.13 / 2.90 / 3.24 |
| R4 + 二选一 = MIST | 20.35 / 32.23 / 18.08 | 3.13 / 2.91 / 3.23 |
| 对照：pace +10，基础 Talker | 19.86 / 31.83 / 17.55 | 3.20 / 2.93 / 3.23 |
| 对照：quality-only Talker | 20.25 / 31.98 / 17.74 | 3.22 / 2.98 / 3.37 |
| 对照：调到同语速的规则，基础 Talker，二选一 | 20.24 / 32.17 / 17.85 | 3.19 / 2.93 / 3.23 |

**重叠研究**（文本 tcpBLEU 全部 / 重叠区 / CR%）：

| Thinker | AMI Zh→En | AMI En→Zh | AliMeeting |
|---|---|---|---|
| 说话人盲 + 重标 | 19.33 / 9.06 / 54.4 | 35.22 / 27.17 / 65.5 | 12.67 / 8.55 / 63.0 |
| 带说话人 token | 24.53 / 17.73 / 80.2 | 40.09 / 35.71 / 82.3 | 11.47 / 9.18 / 80.2 |

**锁定测试集**（B → MIST）：tcpASR-BLEU 10.66 → 12.89（+2.23）；speech LAAL 3.39 → 3.02（−0.37 s）；EndOffset 4.79 → 3.35（−1.43 s）；文本 tcpBLEU 两者都是 14.58。

**其他可核对的中间量**：

| 量 | 值 | 在哪里看 |
|---|---|---|
| 在线窗口数 | 3,973 / 5,126 / 4,065 / 1,502（AMI Zh→En / AMI En→Zh / AliMeeting / 锁定） | 5.9 节 |
| PA Talker 训练行 | Zh→En 111,487 行，λ* = 0.497；En→Zh 190,995 行，λ* = 0.703 | `talker_rows` 输出旁的 `.pt.json` |
| UTMOS，B → MIST | 1.80 → 1.94（AMI Zh→En）、3.25 → 3.40（AMI En→Zh）、3.48 → 3.72（AliMeeting） | `tab:speech` |
| X-Translator 的输入增益 | 1.8083（AMI Zh→En）、2.1567（AMI En→Zh） | `level_gain.py` 的输出 |
| 计算时间回放的实时率 | Thinker 0.65 / 0.80 / 1.20，Talker 0.18 / 0.26 / 0.31 | `EO/v11_paper/wallclock.json` |

---

## 12. 复现缺口

这一节如实列出只凭克隆和 Hugging Face 上的三个仓库做不到的事。文件是否在 git 里都用 `git ls-files --error-unmatch <路径>` 逐个查过（2026-12-20），HF 上的内容按仓库文件列表、各 bundle 的 `.index.tsv` 和 `scripts/hf/` 下的打包脚本核对。

### 12.1 不在 git、也不在 Hugging Face 上的文件

和指南一起加入 git 的小文件见 2.2 节；Hugging Face 三个仓库的内容见 R.1 节。

**2026-12-20 已补齐的缺口。** 下面这些文件以前列在本节，现在已经发布（HF bundle 的文件清单按各自的 `.index.tsv` 核对过，git 里的按 `git ls-files` 核对过）：

| 以前的缺口 | 现在在哪里 |
|---|---|
| `data/alimeeting_si_v1/` 和 `data/alimeeting_eval_si_v1/` 的会议表、`utts/`、`diar/`、`post/`、`mt_items.jsonl`、Hy-MT2 参考 `refs.jsonl`、`refs_audit.json`、参考窗口、`windows_summary.json`（`Test_Ali` 的参考窗口按 Hy-MT2 的审计结果剔除话语，以前克隆者不能逐条重建） | bundle `mist/alimeeting_refs` |
| 两个 AliMeeting 目录的会议音频 `session_audio/near_mix` | bundle `mist/alimeeting_session_audio` |
| `data/diarist_alimeeting_refs_v1/`：DiariST 的 `test.txt`、`dev.txt`，`RT_ALI` 和锁定测试集的人工参考窗口，`align_report*.json` | bundle `mist/alimeeting_refs` |
| Zh→En dev 的 chunk 窗口 `EO/detector_v1/windows_chunk_v1/` 和它的 dev5 子集 `EO/joint/windows_zh2en_chunk_dev5/`（含 `README`） | bundle `mist/windows_extra` |
| 重叠研究的旧窗口 `data/online_v6_20261031/` | bundle `mist/online_v6_windows` |
| 重叠研究 6 个系统的最终 `hyp.jsonl` 和 `gstar_v8_20261103/scores_ov2/` | bundle `mist/overlap_study` |
| 训练会议的 Talker 输入和候选 `EO/speech/train16_*/{talker_in/,talker_cands/*.jsonl}`、A′ 在训练会议上的解码 `EO/decode/train16_*/`、`EO/decode/dev_crf_v2p_s3000_finalpost_s8_c2g06/hyp.jsonl` | bundle `mist/decode_outputs` |
| （原来列为可选）论文各 run 的解码文本：`$DEC/` 和 `$SPD/` 下除音频外的全部文件 | bundle `mist/decode_outputs` |
| 98 个对照 run（固定偏移、预算扫描、quality-only、`__rllocalk1`，dev 上的 `__rlplemcrf*` 等）的 `EO/speech/<run>/` 非音频文件，作者本地磁盘上已删除 | bundle `mist/control_speech_text`（从备份的 tar 里取出） |
| 分析中间文件：`EO/joint/*/{lat,pauses,quality}/`（含 `post_review_v10/lat/`，它的生成脚本没找到）、`EO/joint/table1_v14/lat/`、`EO/v11_metrics/{asr2,asr2_deloop,scores,scores_deloop,comet}/`、`EO/crf/t_eval/`（含 `alieval_analysis` 要的 `textlat_chunk_*.json`） | bundle `mist/analysis_intermediates` |
| `EO/crf/train/{crf_v2p_20261110T075131Z,en2zh_v2p_20261112T204539Z}/args.json`、`EO/talker_crf/rows_budget/*.pt.json`、`EO/e8_xtranslator/level_gain_v1.json` | git |
| `paper/gstar_si_v8/scripts/*.py`（20 个） | git 的 `docs/reproduce/artifacts/mist/`，用 `cp -rn docs/reproduce/artifacts/mist/paper .` 放回 |

**仍然缺的文件。** 复现需要、但 git 和 HF 都没有的文件如下表。第一项已经无法补（训练和解码的原始日志见 12.5 节）；第二项决定论文附录里两个因果性检查的数能否核对；第三项只影响不编译的宏和表。

| 文件 | 大小 | 谁需要它 | 建议 |
|---|---|---|---|
| `logs/mist_w3po_v1/en2zh/{after_select.log,thinker_selection.json,talker_selection.json}` | S3 备份 | En→Zh 检查点选择的记录（12.2 节） | 已补（2026-12-21）：`docs/reproduce/artifacts/mist/logs/mist_w3po_v1/en2zh/`，连同同目录的其余文本日志 |
| ~~`eval_outputs/uniss_qwen3_omni_v1/gstar_v6_20261031/causality/cuts_v2.jsonl`~~ | 80 KB | 论文里的 `v6:caus:cuts`、`v6:caus:maxabs` 两个数（9.1 节） | **已补**：数据包 `mist/provenance_extras` |
| ~~`logs/mist_w3po_v1/joint/wb/summary{,_base}.tsv`、`logs/mist_w3po_v1/joint_v2p_20261113T120415Z.log`、`logs/mist_w3po_v1/joint_v2pl_20261114T130043Z.log`、`EO/joint/joint_v2p{,l}_*/selection.json`、`eval_outputs/uniss_qwen3_omni_v1/gstar_v8_20261103/runs/on_ali_S2dllag2/`~~ | 共约 18 MB | 不编译的 `macros_v10.tex` 键、`tab_v10_{calib,drift,s2sel}.tex` 和 `v8:lag:ali:done`（9.1 节） | **已补**：数据包 `mist/provenance_extras` |

有意不补的：`data/ami_multispk_si_v1/tools/ami_download.sh`（2,613 字节）里有作者内部存储的路径，不放进 git；它的 `ihmmix` 部分已抄在 R.2 第 2 步，下载 AMI 会议音频用那个循环就够了。两个 AliMeeting 目录下的 `audio/`（参考窗口的切片音频，本指南查过的 v22 脚本都不读）；Talker 输出的 wav（体积太大；所有转写和块时间已经在 `mist/decode_outputs` 里）。

### 12.2 没有脚本或命令记录的步骤

| 步骤 | 情况 |
|---|---|
| AMI 的翻译、质检、合成（5.2 节） | 整条上游流水线不在仓库里。它的产物（译文、质检、VoxCPM2 合成语音、索引）现在在 HF 数据集里，所以 5.4 节以后的步骤可以开始；但上游流水线本身仍不能复现。 |
| AMI 标注 zip、`$D/index/` 的获取 | 标注 zip 没有下载命令（从 AMI 官网取）；`index/` 在 HF 数据集里。`meetings.json` 已在 git 里。 |
| `zh_mix_v6/exclude.jsonl` | v6 那一轮的 `mix` 和 `audit --write-exclude` 命令没有记录；文件已在 git 和 HF 里。 |
| `si_thinker_selfdistill_v2` 行文件 | 只找到 `_v1` 的命令；它还依赖更早的单说话人解码结果。目录本身在 bundle `qabc/adapter_rows` 里，它引用的音频在 `shared/stage_a_source_subset` 里。 |
| 第一代数据构建脚本 | 命令只有文档字符串里的示例；实际参数以各输出目录的 `summary.json` 为准（`e2e_*` 的 `summary.json` 在 HF 数据集里）。 |
| Zh→En dev5 窗口及其 chunk 副本 | 手工按会议 id 过滤（`windows_zh2en_chunk_dev5/README`）。dev5 窗口在 bundle `mist/windows` 里，chunk 副本和 `README` 在 bundle `mist/windows_extra` 里。 |
| deadline Thinker 行文件 | 实际执行的 shell 行没有记录；参数来自预注册文档和 manifest。文件本身在 HF 数据集里。 |
| 预算扫描的行文件（`rows_budget/*.pt`） | 用 `talker_rows --drop` 手工建的，完整命令不在任何脚本里；6.7 节给了按 `.pt.json` 重建的命令，文件本身在 bundle `mist/talker_crf_rows` 里。 |
| En→Zh 的检查点选择记录 | 已找回（2026-12-21，S3 备份）：`docs/reproduce/artifacts/mist/logs/mist_w3po_v1/en2zh/`。`thinker_selection.json` 按规则“延迟 ≤ 最后一步 + 0.1 时取 Q 最大”选了 A′ 第 2000 步（第 1500 步 Q 更高，但延迟 2.917 超过上限 2.898），`talker_selection.json` 选了 Talker 第 400 步，与本指南一致。 |
| `v21_p_fixedrate.sh` 的实际调用 | 只有脚本头部的用法。 |
| 说话人盲 Thinker 合并目录的补全 | 作者磁盘上这两个 `thinker_merged` 目录只有 15 个权重分片里的 13 个，其余文件和“离线、说话人 token 置零”模型的文件相同，当时是用手工软链接补上的。按 R.3 的 A3 或 6.4 节合并不会遇到这个问题。 |
| 论文的编译命令 | 没有编译脚本（第 10 节）。 |
| `generated/v20`、`generated/v21` 里的手工文件 | 没有生成器（第 9 节）。 |

### 12.3 环境

- ~~`qwen3omni`、`vllm_omni_030`、`xtranslator` 三个环境没有 requirements 或 `pip freeze` 文件。~~ 已补（2026-12-21）：13 个环境的完整清单在 `docs/reproduce/envs/`。
- `xtranslator` 环境没有安装脚本，只有文字说明；其中 espeak-ng 和 DeepFilterNet 需要从源码编译。
- NeMo Speech 的安装脚本没有固定 commit。
- `s2st_baselines`、`xtranslator` 两个环境以及 seamless_communication、X-Translator、X-Voice、DiariST 的代码克隆，现在只在作者的备份存储里，本地磁盘上没有，所以本指南没能检查它们的实际内容。
- 没有检查 `vllm`、`vllm-omni` 的 site-packages 是否被就地改过。

### 12.4 不公开或拿不到的模型和数据

- **基础 Talker（`T1c`）的训练。** 权重已经放在 HF（`shared/talker_t1c`），所有语音实验可以从它开始。它是 UniSS 经过 R2 → T1b → T1c 三步微调得到的（入口 `U/scripts/run_e2.sh`、`U/scripts/run_si.sh`、`U/training/pretrain_si.py`），这条链属于 QABC 论文：`docs/reproduce/QABC_reproduction.zh-CN.md` 的 6.1–6.3 节和它的复现路线记录了命令，训练索引在 train-data 的 bundle `qabc/unist_talker_index` 里，编解码 token 读公开的 UniST parquet。本指南没有核对那条链能否完整重跑；重训得到的 T1c 和发布的不会逐比特相同，而 MIST 的全部语音数字（以及中文会议的重配音，5.5 节）都建立在发布的这一份上，所以复现 MIST 请用 HF 上的 T1c。
- **Hy-MT2 等上游模型。** Hy-MT2 只在一个内部共享文件系统上，路径写死；上游流水线用的另外三个机器翻译模型和 VoxCPM2 合成也没有脚本。受影响的只有 AliMeeting 的机器翻译参考和 AMI 上游数据；两者的产物都已发布（`refs.jsonl` 和审计在 bundle `mist/alimeeting_refs` 里，AMI 的在 HF 数据集 `simul-s2st-ami-zh` 里），所以复现只是不能重新生成它们，不影响使用。
- **已发布的检查点。** 6 个 Thinker LoRA、deadline Thinker、2 个 A′、12 个 Talker 导出都在 `happyjason/simul-s2st-checkpoints`。没有发布的：合并后的 66 GB Thinker（R.3 的 A3 重建）、Talker 训练的 Megatron 检查点（只发布了导出）、En→Zh A′ 除第 2000 步以外的检查点和 En→Zh PA Talker 第 800 步的导出（选择过程用到，无法重看选择）、`R6`（`__rlplemf`）等 v22 不用的模型。
- **AMI 和 AliMeeting 的原始音频**需要各自从公开渠道下载并遵守其许可；UniST 和 X-Voice 是 CC-BY-NC-4.0，HF 上从 UniST 派生的文件同样只能用于非商业研究。
- **三个 HF 仓库目前都是 private**，公开之前克隆者无法下载。

### 12.5 没能核实的事

- 产生 `table1_v1.json` 的完整命令行（8.9 节给的是按 JSON 里的 `systems` 重建的命令）。`v11_factorial_analysis` 的 `--rows` 已按 JSON 里的 run 名还原（8.9 节）。
- `post_review_v10_analysis` 所需延迟文件（`EO/joint/post_review_v10/lat/...`）是哪个脚本生成的。它的文档字符串说输入由 `lat_units_dump` 按 `joint_lib.sh` 的参数生成，但没有找到对应的启动脚本；并且这个分析原样运行还需要两个 v22 不用的系统（`m0`、`m`）的文件。这两个系统的解码和 Talker 结果在 bundle `mist/decode_outputs` 里，作者的这些延迟文件本身已在 bundle `mist/analysis_intermediates` 里，所以分析可以原样重跑；只是生成它们的命令仍然只能按文档字符串重建（R.5 的 C2 末尾）。
- 重叠研究里“带说话人 token”一侧的最终结果出自 v6 队列的哪一次尝试（有多次重启）；以及 `scores_ov2/` 下的文件是 `overlap_score.py` 直接写的还是 `rescore_existing.py` 重算的。最终的 `hyp.jsonl` 和 `scores_ov2/` 现在都在 bundle `mist/overlap_study` 里，前一个问题不再影响复现；后一个问题可以按 R.5 节从 `hyp.jsonl` 重算后比较来回答，作者没有做这一步。
- `e2e_gstar_stream_bidir_v1/rows_train.jsonl`（384,000 行）是否就是 v2 文件的前 384,000 行。
- 各上游模型和代码的 commit、revision 没有到上游站点核对。
- 因果性检查和计算时间回放的运行日志没有读到。
- 11 月的训练和解码日志（`logs/multispk/`、`logs/mist_w3po_v1/joint/` 的大部分）只在作者的备份存储里；本指南引用的耗时和显存数字来自那里和 `LOG.zh-CN.md`，克隆者无法核对。
- 重跑 `table1_analysis`、`post_review_v10_analysis`、`alieval_analysis` 等分析脚本（路线 A 或 C）能否逐字节重现 git 里已有的 JSON。
- 路线 A、B、C 的命令没有在一台干净的机器上从头跑过；`hf download` 的 `--include` 写法、路径替换、链接脚本和路线 C 里标“重构”的命令只做过阅读核对（`tar --wildcards` 只取窗口文件的写法在一个小 tar 上试过）。HF bundle 的成员清单按 `.index.tsv` 核对，没有下载回来解包检查。
- 用 HF 上的 Thinker LoRA 合并出的模型和作者磁盘上的合并模型是否逐字节相同（合并是确定性的 CPU 运算，预期相同，但没有比对）。

### 12.6 论文或文档和脚本、日志不一致的地方

下面每一条都以脚本、日志和实际输出为准。

| 说法 | 实际情况 | 影响 |
|---|---|---|
| 论文、`v22_orch.py` 的文档字符串和两份预注册文档：R3、quality-only、预算扫描各行“以 Talker 自己预测的语速解码” | 代码没有传 `--self-speed`；`results.jsonl` 记录的是规则语速加积压 token（7.6 节） | 照脚本重跑就是论文的数字；论文的文字描述不准确 |
| 论文附录：PA Talker 的训练文本来自“单独训练的单方向同传 Thinker” | 来自 A′ Thinker，即在单方向同传 Thinker 上再用 `serial_v2p` 目标训练 3000 步的模型（En→Zh 取第 2000 步） | 要精确复现 PA Talker，必须走 6.6 节的训练 |
| 论文附录（`appendix_v22.tex` 第 103 行）：“whole-window (20%) and single-speaker (15%) rows are mixed in” | `--sd-share 0.15` 受可用的单说话人行总数（4,285）限制，实际是 En→Zh 流式行的 3.3%、Zh→En 流式行的 2.7%；整窗行确实是 20% | 照脚本重跑得到的就是论文用的行文件；论文的比例描述不准确 |
| 论文附录：中文 AMI “去掉了 13 场训练会议” | 审计文件显示是 10 场训练会议加 3 场验证会议 | 数据表里的会议数（127 / 15 / 16）是对的 |
| 论文：deadline Thinker 的行“交错成 960,000 行” | 文件有 960,000 行，但 6000 步只读了前 384,000 行 | 无 |
| 论文的超参数表：单方向 Thinker 只有一套设置 | 说话人盲的两个模型是 4 卡、micro-batch 4、从“离线、说话人 token 置零”的模型初始化 | 全局 batch 相同 |
| 论文：在线窗口在静音 0.6 s 后关闭 | 主表、消融、基线、DiariST 是这样；重叠研究用的是更早的窗口，静音 1.0 s 后关闭 | 重叠研究要用 7.11 节的窗口 |
| 编排器的文档字符串：“lag 2000” | `--lag-ms 2000` 在 `--policy wait` 下不起作用 | 无 |
| `joint_stage1.sh` 的头部说明和 `joint_bidir_plan_prereg_v1`：4 卡、上限 15,000 步、预热 50 步、dev5 早停 | 论文的模型是后来的 `S1_FULL=1` 变体：8 卡、6000 步、预热 100 步、不选检查点 | 用 6.5 节的命令 |
| `docs/migration/new_server_run_guide.zh-CN.md` 第 4 节 | 写的是更早的版本：Zh→En 单方向 Thinker 只有 1000 步、级联不训练、用旧队列解码；还说数据都在仓库目录里 | 不要按那份文档复现 v22 |
| Cascade 的结果文档：AliMeeting tcpASR-BLEU 15.91 | 主表是 16.16。前者是两个种子分数的平均，后者是合并统计量后的分数 | 全表统一用后一种算法 |
| SeamlessStreaming 的结果文档里引用的 MIST 数字（20.45 / 32.33） | 那是更早的 MIST 变体；v22 是 20.35 / 32.23 | 以 `table1_v1.json` 为准 |
| SeamlessStreaming 的预注册文档：代码在 `experiments/mist_w3po_v1/e7_seamless/` | 实际在 `experiments/s2st_baselines_v1/seamless_multispk/` | 无 |
| `make_tables_v18.py` 的文档字符串：输出到 `generated/v15`，用法里是 `paper/gstar_si_v18` | 代码写的是 `generated/v18`；v22 里的这份拷贝在 `paper/gstar_si_v22/scripts/` | 见第 9 节 |

### 12.7 随机性

- 所有训练都设了固定种子，但用了 8 个数据加载进程和多卡 bf16，不保证逐比特可复现；没有任何模型做过重复训练来量化波动。
- Talker 是采样解码（温度 0.7、top-p 0.8），种子固定，但 vLLM 的批处理顺序会影响结果；论文用两个 TTS 种子平均来降低这种波动。
- X-Voice（X-Translator 的 TTS）没有设种子。
- 中文会议的重配音（5.5 节）是一次采样的结果；重新配音会得到不同的源语音，因而得到不同的 Zh→En 数据集。要和论文的数字可比，需要作者的那一份 `session_audio/zh_mix_v8`（已在 HF 数据集 `happyjason/simul-s2st-ami-zh` 里）。同理，PA Talker 的训练行来自一次候选采样，重做会得到不同的行；作者的行在 bundle `mist/talker_crf_rows` 里。
- 统计检验的随机数种子是固定的，在作者的中间结果上重跑分析逐项相同（R.5 的实测结果表）。
- Thinker 解码是贪心的，在同一台机器、同一套环境里重复运行逐比特相同（2026-12-20 实测：AMI Zh→En 第 4 个分片单独跑和在编排器里与别的作业同卡跑，320 个窗口的输出全部相同），但和作者发布的 `hyp.jsonl` 不是逐比特相同：输入（窗口音频、说话人后验）和合并后的权重都逐字节相同，仍有约一半的窗口不同，多数只差一个时间戳 token（例如 `<|t2|>` 对 `<|t3|>`），这是 bf16 下接近相等的 logits 在不同的 GPU/驱动/库版本上翻转造成的（作者的解码在 2026-11-13 的机器上完成，那台机器的软件栈没有留下记录）。所以重新解码得到的文本分数和论文会有小的出入：同一天在干净环境里重跑 AMI Zh→En 的文本，tcpBLEU 是 24.93（论文 25.02）。要逐位核对论文的数字，用 bundle 里作者的 `hyp.jsonl` 走路线 C。
