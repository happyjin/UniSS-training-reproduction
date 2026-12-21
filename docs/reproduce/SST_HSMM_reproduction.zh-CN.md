# 复现指南：Commit What Will Survive（内部代号 `sst_hsmm`，ICLR 模板 v3）

本文说明如何从一份 `git clone` 出发，复现论文 *Commit What Will Survive: Anchored Survival Estimation for Simultaneous Speech Translation* 第三版（`paper/sst_hsmm_iclr_v3/`）正文和附录里的全部实验：原始数据、训练、解码、打分、统计、表图和 PDF。

写作依据是仓库里的脚本、作者机器上保留的运行日志和输出目录。每条命令后面都注明它出自哪个文件。凡是标了“重建”的命令，原始命令行没有留在任何脚本或日志里，是根据输出文件里的配置、脚本的用法说明或同类脚本推出来的；这些步骤在第 12 节“复现缺口”里再列一遍。

**先说结论（2026-12-20 更新）：** 只靠 clone 仍不能端到端复现，但加上作者的两个 Hugging Face 仓库（模型仓库 `happyjason/simul-s2st-checkpoints`、数据集仓库 `happyjason/simul-s2st-train-data`，目前 private，计划公开）和随仓库提供的小文件（12.4 节），现状是：

- **从发布的权重复现全部测试数字（路线 A）：可行。** 所有自训模型（Talker T1c、音色编码器、音色滤波器、编码器 adapter、LM adapter、verifier LoRA）都在模型仓库里；建好的测试集（OBSI 三个条件、RealSI 干净与加噪切片、OOD 单说话人切片）在数据集的 `sst_hsmm/test_dev_bench` 包里；滤波器参数、选点文件、手工生成的条目清单在 12.4 节的小文件里。读者不再需要非公开的 `bench/meta/stats.json`，也不需要自己下载 RealSI 或 CoVoST 2。2026-12-20 在一份新 clone 里实测了主系统（表 1 的 ASC 一行，两个方向，2 张卡 68.5 分钟）：ASR-BLEU 34.51 / 25.51（论文 34.69 / 25.68），LAAL 3.248 / 3.756 秒（论文 3.232 / 3.746），差异在作者自己重复运行的范围内（A8 后的核对）。
- **从训练数据重训（路线 B）：部分可行。** verifier、rollout、全部滤波器与估计器、反事实标签、音色滤波器可以只用数据集包重训；编码器 adapter、LM adapter、音色编码器仍不能重训，只能用发布的权重（训练加噪要读非公开的 `stats.json`）。Talker T1c 可以从公开的 UniSS 按 R2 → T1b → T1c 三步重训，命令和参数见 QABC 复现文档 6.1–6.3 节（2026-12-21 用备份里找到的原始 TensorBoard 参数逐项核对过，见 `docs/reproduce/artifacts/qabc/talker_tensorboard/`）。cvdev 与附录 B 开发集的音频已在数据包 `sst_hsmm/dev_audio` 里（2026-12-20 上传完成），所以开发集选点、`pfb0` 参照运行和 `v2_cf.sh` 的整条流程现在都可以重做（B3 第 10 步）。各步的冒烟或小子集已在新 clone 里实测（B3 后的表），h9、h14、`p1_train` 重拟合与发布的参数差在 1e-5 量级。
- **只重算统计、表格和图（路线 C，不用 GPU）：大部分可行。** 数据包 `sst_hsmm/v2_test_outputs`（30 个 `p3v2*` 测试目录的非音频输出）、`sst_hsmm/hk_test_outputs`（`p3hk`、`p3hk2`、`p3h8`、`p3x` 的非音频输出）、`sst_hsmm/test_robust_scoring`（测试条目和 B、N 的打分输入）、`sst_hsmm/analysis_inputs`（外部系统逐条结果、反事实解码结果、`seqs*.pkl`、pfb0 开发运行）以及 `sst_hsmm/v2rt_timing`（Talker 计时日志）让读者不跑任何解码就能重算论文的全部 bootstrap（表 1、表 2、图 1、图 3 和附录各表）、在策略校准、标签审计、全部滤波器拟合和 `zero.json`（2026-12-20 在一份新 clone 里实测：bootstrap 与 git 里的文件逐位相同，拟合与校准只有 1e-5 以下的浮点差，重新生成的表与 git 里的逐字相同）。仍不能不用 GPU 重算的是 COMET 打分（要 GPU 和 `comet` 环境）；计算表也能原样重算：Talker 计时日志在 `sst_hsmm/v2rt_timing` 里，`ca_latency.py` 的播放模拟要读的 `p3v2la2`、`p3v2lacv`、`p3hk` 重放子集 wav（2,400 个，0.42 GB）2026-12-20 补成了数据包 `sst_hsmm/ca_replay_wav`（“复现路线”C 节的表、12.1 节）。
- 仍然存在的障碍：没有环境安装脚本或锁定文件（第 3 节）；编排脚本写死了作者机器的绝对路径（第 4 节，最省事的办法是在同一路径下 clone）；若干条目清单是手工生成的（已随仓库提供，12.2 节）。

论文的表、图和 PDF 可以只用 clone 里的文件重新生成（第 9、10 节）。

---

## 复现路线（推荐）

路线 A、B 都假设：一台 8 张 80 GB 以上显存的 GPU 机器（作者用 8×H200；`test_abs_orch.sh` 和 `voice_onset_v1/p3_orch.sh` 只接受 4–7 号卡，所以至少要有 8 张卡的编号）；仓库 clone 在脚本写死的路径 `$J/projects/UniSS`（`$J` 是字面值 `/opt/dlami/nvme/jasonleeeli`，可以用符号链接指向自己的磁盘，第 4 节）；第 3 节的 Python 环境建在相同路径下。在这种布局下所有脚本都不用改，数据包里的绝对路径也直接有效，**不需要**下面提到的 `sed` 改写。

记号 `$J`、`$R`、`$D0`、`$T`、`<d>` 见 0.1 节。本节的命令分三类：注明“出处”的取自脚本或日志；注明“重建”的是按脚本的用法说明、配置文件或 README 推出来的；注明“本文给出”的是为把各步串起来新写的胶水命令（文件放置、目录准备），不是作者运行过的命令。所有编排脚本都会把任务用 `setsid nohup` 放到后台并立即返回，每一步要等上一步的 `DONE` 文件出现后再进行。

**先看：哪些数据包不能解进要跑路线 A / B 的那份 clone。** 2026-12-20 新上传的四个包装的是作者的**运行输出**，而对应的编排脚本发现输出目录已存在就拒绝运行（0.3 节）。它们只用于路线 C，或者解到另一份 clone 里核对；在路线 A、B 的 clone 里只解 `test_dev_bench`、`dev_audio` 和 B1 表里的训练数据包（`test_robust_scoring` 例外：可以按 A7 后面的“替代做法”代替 A6、A7）。

| 数据包 | 解进主 clone 后会挡住 | 怎么办 |
|---|---|---|
| `sst_hsmm/test_robust_scoring` | A6 的 `test_data_build.py`（`$T/data` 已存在）；A7 的 `test_orch.sh ARM=B`（`$T/B`）、`test_orch.sh ARM=UE`（`$T/UE`）、`test_abs_orch.sh`（`$T/UE_abs`）、`p3_orch.sh`（`$T/UE_mbr/mbr`） | 走 A6、A7 就不要解；或者改走 A7 下面的“替代做法”，此时 A6 只建垫片、A7 跳过 |
| `sst_hsmm/v2_test_outputs` | A8 里对应系统的 `p3<TAG>_report.sh`（`$D0/p3<TAG>` 已存在）；B3 第 10、11 步的 `pf_pipe2.sh … TEST=1`（同样检查 `$D0/p3<TAG>`） | 只用于路线 C |
| `sst_hsmm/hk_test_outputs` | A8 队列里的 `p3hk_report.sh`、`p3hk2_report.sh`（`$D0/p3hk`、`$D0/p3hk2` 已存在）；不在论文里的 `p3h8_report.sh` 等同理（`$D0/p3h8`、`$D0/p3x`） | 只用于路线 C |
| `sst_hsmm/analysis_inputs` | A9 的四个外部系统脚本（`$D0/ext/*`）；B3 第 10 步的 `pf_pipe2.sh TAG=pfb0`（`$D0/pfb0`）和 `v2_cf.sh`（`$D0/v2fit/cf`）；`v2_cfb.sh`（`$D0/v2fit/cfb`）；`v2fit build` 的默认输出（`seqs.pkl` 已存在） | 只用于路线 C；路线 B 想沿用作者的 pfb0 开发运行时，只解出其中的 `pfb0/` 一个目录（B3 第 10 步） |

### 路线 A：用发布的权重复现全部测试结果

**A0. 布局与环境**（本文给出）

```bash
J=/opt/dlami/nvme/jasonleeeli
mkdir -p $J/projects && cd $J/projects
git clone <本仓库的 GitHub 地址> UniSS && cd UniSS
mkdir -p logs/sst_hsmm_v1 logs/mist_w3po_v1/test_robust logs/mist_w3po_v1/test_abs logs/voice_onset_v1
# 环境（第 3 节）：$J/conda_envs/{uniss-eval,qwen3omni}、$J/venvs/{vllm_omni_030,nemo_diar,xtranslator,comet}；
# 外部基线另需 $J/venvs/{s2st_baselines,hysimulmt,tts_schemes}
pip install -U "huggingface_hub>=0.36"
```

**A1. 作者的权重，放回脚本期望的路径**（`hf download` 出处：2.5 节；放置路径出处：`scripts/hf/README_checkpoints.md` 和 `scripts/hf/stage_checkpoints.sh`；`ln`/`cp` 是本文给出的）

```bash
hf download happyjason/simul-s2st-checkpoints --local-dir $J/hf_ckpt --include "shared/*" "sst_hsmm/*"
C=$J/hf_ckpt; EM=eval_outputs/mist_w3po_v1
mkdir -p eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext $EM/voicecond_idea1/m2/ctrl \
         eval_outputs/voice_onset_v1/p1/train $EM/wave17 $EM/wave14 eval_outputs/sst_hsmm_v1/v/lora
ln -s $C/shared/talker_t1c eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500   # 脚本读 export_1500/uniss
cp $C/sst_hsmm/voice_encoder/encoder.pt $EM/voicecond_idea1/m2/ctrl/
cp $C/sst_hsmm/voice_filter/model.pt eval_outputs/voice_onset_v1/p1/train/
cp -r $C/sst_hsmm/enc_adapter/run_enc $C/sst_hsmm/enc_adapter/run_enc_wise05 $EM/wave17/
# 模型仓库的 run_enc_wise05/ 里只有 α=16 的 json；合并脚本按 <adapters>.pt 旁边的同名 .json 取 α，
# 所以要把同一份权重放进去（wave17_chain.sh 当时用的就是硬链接：ln run_enc/adapters_final.pt run_enc_wise05/）
ln $EM/wave17/run_enc/adapters_final.pt $EM/wave17/run_enc_wise05/adapters_final.pt
cp -r $C/sst_hsmm/lm_adapter/run_unist $EM/wave14/                       # 只有附录 B 的 LM adapter 行要用
cp -r $C/sst_hsmm/verifier_lora/a1.0000 eval_outputs/sst_hsmm_v1/v/lora/
```

**A2. 公开模型**（位置见 2.3 节；Qwen3-Omni 的修订号取自作者下载目录里的 `.cache/huggingface/download/*.metadata`，TitaNet / ECAPA2 的 `--cache-dir` 写法是按第 4 节写死的快照路径重建的）

```bash
hf download Qwen/Qwen3-Omni-30B-A3B-Instruct --revision 26291f793822fb6be9555850f06dfe95f2d7e695 \
    --local-dir pretrained_models/Qwen3-Omni-30B-A3B-Instruct                                            # 重建
hf download cmots/UniSS --revision 3f71386f9035cfc81dea6ddc4e69fa5281cb7838 --local-dir pretrained_models/UniSS                                               # 重建
hf download nvidia/speakerverification_en_titanet_large --revision 0dc382f40121a5fbd34db10a2bb04d826c2be6a8 \
    --cache-dir $J/cache/hf_v6                                                                            # 重建
hf download Jenthe/ECAPA2 --revision 207cb6d137c671a12ba820ebec3b719549b06c0f --cache-dir $J/cache/huggingface/hub   # 重建
# DeepFilterNet3 模型目录（config.ini + checkpoints/model_120.ckpt.best）放到 pretrained_models/DeepFilterNet3。
# 本文给出：取 DeepFilterNet v0.5.6 仓库里的模型包；解出的两个文件与作者机器上的逐字节相同
# （model_120.ckpt.best 8,714,073 字节，sha256 23b92884…6003；config.ini 2,067 字节，sha256 415eb925…4290）
mkdir -p $J/hf_data/dfn3 && curl -L -o $J/hf_data/dfn3/DeepFilterNet3.zip https://github.com/Rikorose/DeepFilterNet/raw/v0.5.6/models/DeepFilterNet3.zip
unzip -q $J/hf_data/dfn3/DeepFilterNet3.zip -d pretrained_models/                 # -> pretrained_models/DeepFilterNet3/
# SQUIM 权重放到 $J/cache/torch/hub/checkpoints/squim_objective_dns2020.pth；
# Whisper-large-v3、Paraformer-zh、wmt22-comet-da 在首次使用时下载到 HF_HOME=$J/cache/huggingface / ModelScope 缓存
```

**A3. 半强度合并编码器 adapter**（出处：`wave17_chain.sh` 调用的 `wave17_merge.py`，6.1 节；输出目录必须和 `pretrained_models/` 在同一文件系统上）

```bash
env PYTHONPATH=. $J/conda_envs/qwen3omni/bin/python experiments/mist_w3po_v1/voicecond/wave17_merge.py \
    --adapters eval_outputs/mist_w3po_v1/wave17/run_enc_wise05/adapters_final.pt \
    --out eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05
```

**A4. 随仓库的小文件**（本文给出。12.4 节原来写的 `cp -rn` 会把 `p3v2cf/summary.json`、`p3hk/summary.json`、`v2rt/`、`v2stats/`、`test_robust/UE/config.env` 也放回去，而 `p3v2cf_report.sh`、`p3hk_report.sh`、`v2_rt.sh`、`test_orch.sh ARM=UE` 发现输出目录已存在就拒绝运行，所以这五项要排除，核对时直接读 `docs/reproduce/artifacts/` 里的副本）

```bash
(cd docs/reproduce/artifacts/sst_hsmm && tar -cf - --exclude=eval_outputs/sst_hsmm_v1/p3v2cf --exclude=eval_outputs/sst_hsmm_v1/p3hk \
     --exclude=eval_outputs/sst_hsmm_v1/v2rt --exclude=eval_outputs/sst_hsmm_v1/v2stats \
     --exclude=eval_outputs/mist_w3po_v1/test_robust/UE eval_outputs data) | tar --skip-old-files -xf -
```

这一步放回：滤波器与估计器参数（`h9`、`h14`、`v2fit/m_*`）、全部 `<TAG>/dev/choice.json`、`h19_choice.json`、e1 / edev / cvdev / Seamless 的条目清单、附录 B 开发集的条目清单。

**A5. 测试集**（出处：`scripts/hf/README_train_data.md` 的“Use”一节）

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir $J/hf_data --include "sst_hsmm/test_dev_bench*"
for t in $J/hf_data/sst_hsmm/test_dev_bench-*.tar; do tar -xf "$t"; done      # 在仓库根目录执行
```

解出 `data/open_voicecond_v1/{bench,bench_dev,ood_single_v1,realsi_noisy_v1,raw_ood}`（24,510 个文件，13.87 GB，2 个分片）：OBSI 的三个条件、开发孪生、RealSI 的干净与加噪切片（RealSI 原音频按 CC BY 4.0 再分发，干净切片与原始采样逐位相同）、OOD 单说话人切片（含 OOD-3）。不含 `bench/meta/stats.json`；有了这些建好的文件，5.8 节第 1–3 步（以及第 5.3 节表里其他读 `stats.json` 的构建步骤）都跳过。git 里被跟踪的 `bench/HELDOUT_*.txt`、`ood_single_v1/*.json`、`realsi_noisy_v1/*.json` 会被同内容的文件覆盖。

`raw_ood/` 是从作者本地目录打包的，**不全**：DEMAND 的 5 个 zip 和 `fma/fma_metadata.zip` 在包里，`esc50/ESC-50-master.zip` 和 `fma/fma_small.zip` 不在，只有它们的 `.DONE` 标记（`test_dev_bench.index.tsv` 里可以查到）。路线 A、B 用不到这两个 zip（OBSI 实际用到的 ESC-50 / FMA 片段已切好放在 `bench/bgsrc/{esc50_sfx,fma_instrumental}/`），只有从零重建测试集时才需要。要补下载时注意：`scripts/voicecond_bench_download_ood.sh` 见到 `<文件>.DONE` 就跳过，所以要么在解包时不解出这两个标记（本文给出：在上面的 `tar -xf` 后加 `--exclude=data/open_voicecond_v1/raw_ood/esc50/ESC-50-master.zip.DONE --exclude=data/open_voicecond_v1/raw_ood/fma/fma_small.zip.DONE`），要么把它们挪开，再运行 5.1 节的下载脚本。另有一个 `demand/PCAFETER_16k.zip.partial_dup_instance`（43 MB）是下载时留下的残片，没有脚本读它。

**A6. 测试条目文件与符号链接目录**

```bash
# test_data_build.py 拒绝已存在的输出目录，而 git 跟踪了其中的 build.json；先把这个目录挪开（本文给出），建好后与之比对
mv eval_outputs/mist_w3po_v1/test_robust/data eval_outputs/mist_w3po_v1/test_robust/data.git
$J/conda_envs/qwen3omni/bin/python experiments/mist_w3po_v1/voicecond/test_data_build.py       # 出处：5.8 节第 4 步
diff eval_outputs/mist_w3po_v1/test_robust/data/build.json eval_outputs/mist_w3po_v1/test_robust/data.git/build.json
# AbS 搜索要的 einx / frozendict 垫片（重建，依据第 4 节的描述）
SP=$($J/venvs/vllm_omni_030/bin/python -c "import einx,os;print(os.path.dirname(os.path.dirname(einx.__file__)))")
mkdir -p .tmp/b_abs_pyshim && ln -s $SP/einx $SP/frozendict .tmp/b_abs_pyshim/
```

`build.json` 应当与 git 里的一致（en2zh 2,632 条、zh2en 4,143 条，含 OOD-3）。2026-12-20 在新 clone 里实测：`build.json` 与 git 里的逐字节相同，`items_*.jsonl` 与 meta 文件与 `test_robust_scoring` 包里的副本相同；垫片两行照写可用。

**A7. 基线 B 与流水线硬性依赖的三个运行**（命令与出处见 7.1 节；按顺序，每一步等对应的 `DONE`）

```bash
ARM=B TK=stream RUNS=b CARDS="0 1" setsid nohup bash experiments/mist_w3po_v1/voicecond/test_orch.sh \
    > logs/mist_w3po_v1/test_robust/B_orch.log 2>&1 < /dev/null 8>&- 9>&- &                       # -> $T/B/DONE
ARM=UE BASE=eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05 TK=combo SV=enh RUNS="b v1" CARDS="6 7" \
    setsid nohup bash experiments/mist_w3po_v1/voicecond/test_orch.sh \
    > logs/mist_w3po_v1/test_robust/UE_orch.log 2>&1 < /dev/null 8>&- 9>&- &                      # 重建；-> $T/UE/DONE，同时生成 $T/views
setsid nohup bash experiments/mist_w3po_v1/voicecond/test_abs_orch.sh \
    > logs/mist_w3po_v1/test_abs/orch.log 2>&1 < /dev/null 8>&- 9>&- &                            # -> $T/UE_abs/DONE（五条件条目、B 的 ECAPA2）
ARMS=mbr setsid nohup bash experiments/voice_onset_v1/p3_orch.sh \
    > logs/voice_onset_v1/p3_orch.log 2>&1 < /dev/null 8>&- 9>&- &                               # -> eval_outputs/voice_onset_v1/p3/DONE（系统 N）
```

**A6、A7 的替代做法：用数据包 `sst_hsmm/test_robust_scoring`（重构；2026-12-20 在新 clone 里走过，A8 的主系统就建立在它上面）。** 这个包（48,513 个文件，14.51 GB，2 个分片）装的正是测试流水线要读的 `$T` 文件：`data/*`（含 `build.json`）、`UE_abs/data/*`、`B/metrics`、`B/thinker_<d>`、`UE/thinker_<d>/blocks_<d>_w1.jsonl`、`UE_mbr/metrics`、`UE_abs/metrics`（含 B 的 ECAPA2），以及 `B/b/talker_<d>`、`UE_mbr/mbr/talker_<d>` 的 `{results.jsonl, asr_speech.jsonl, wav/, src/}`（7.1 节末尾的清单）。不含 `$T/views/`，也不含各运行的 `DONE`。解开后就不再需要 A6 的 `test_data_build.py` 和 A7 的四个 GPU 运行（它们反正会因输出已存在而拒绝运行），但测试脚本启动前要检查 `$T/views/en2zh/DONE.json`（`p3*_report.sh` 的 `inputs missing` 检查），所以增强视角要按 5.8 节第 5 步在 CPU 上单独生成：

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir $J/hf_data --include "sst_hsmm/test_robust_scoring*"
for t in $J/hf_data/sst_hsmm/test_robust_scoring-*.tar; do tar -xf "$t"; done     # 在仓库根目录执行；覆盖 git 里的 build.json
# 增强视角（出处：test_orch.sh 里的调用，5.8 节第 5 步；S1_DATA=$T/data，输出 $T/views/<d>）
for d in en2zh zh2en; do
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 S1_DATA=$PWD/eval_outputs/mist_w3po_v1/test_robust/data \
      $J/venvs/xtranslator/bin/python -I experiments/mist_w3po_v1/voicecond/wave15_enh_views.py \
      --direction $d --out eval_outputs/mist_w3po_v1/test_robust/views/$d --workers 24
done
# 仍要建 A6 里的 einx / frozendict 垫片
```

这样做时 A6 只执行垫片那两行，A7 整个跳过，直接进入 A8。包里的 `results.jsonl` 写的是作者机器上的绝对路径，所以只在 `$J/projects/UniSS` 布局下可用。如果先做过 A6，`tar -xf` 会因为 `data/` 已存在而覆盖其中的文件；不想覆盖就先把 A6 建出的 `data/` 挪开。增强视角在 32 个 CPU 进程上实测 en2zh 约 104 秒、zh2en 约 112 秒；`xtranslator` 环境的建法见 3.2 节末尾。

**A8. 全部被测系统的测试流水线**

```bash
# 主系统的测试脚本不在 git 里，用 v2_cf.sh 第 43 行同样的命令生成（出处：v2_cf.sh），再与随仓库的副本比对
(cd experiments/sst_hsmm_v1 && bash make_pf_report.sh v2cf experiments.sst_hsmm_v1.hsc31_si_thinker \
    eval_outputs/sst_hsmm_v1/v2fit/m_cf/params.json "" eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05)
cmp experiments/sst_hsmm_v1/p3v2cf_report.sh docs/reproduce/artifacts/sst_hsmm/experiments/sst_hsmm_v1/p3v2cf_report.sh
# 30 个测试脚本放进作者的队列执行器（队列格式出处：v2_queue.sh 文件头；每行的命令形式出处：作者的 queue.tsv；这几行是本文给出的）
mkdir -p logs/sst_hsmm_v1/v2q
for t in v2cf v2cf85 v2cf95 hk hk2 v2bla2 v2la2 v2base v2una v2la3 v2lacv v2hk1 v2hk2 v2hk3 v2gs v2gj v2taf \
         v2lr v2mlp v2gru v2disc v2nv v2ncv v2nt v2nc v2nr v2t85 v2lat v2orc v2off; do
  printf 'p3%s\tbash experiments/sst_hsmm_v1/p3%s_report.sh > logs/sst_hsmm_v1/p3%s_report.log 2>&1\n' $t $t $t
done > logs/sst_hsmm_v1/v2q/queue.tsv
touch logs/sst_hsmm_v1/v2q/CLOSED          # 全部完成后队列执行器自行退出
K=3 setsid nohup bash experiments/sst_hsmm_v1/v2_queue.sh > logs/sst_hsmm_v1/v2_queue.log 2>&1 &
```

路线 A 不跑开发集选点：每个测试脚本直接读 A4 放回的 `$D0/<TAG>/dev/choice.json`（选点结果见 7.2 节的表）。每个系统的输出在 `$D0/p3<TAG>/`，`summary.json` 可以与 `docs/reproduce/artifacts/sst_hsmm/eval_outputs/sst_hsmm_v1/{p3v2cf,p3hk}/summary.json` 比对。

**2026-12-20 的实测（只跑主系统 `p3v2cf`，2 张 H200）。** 在 A6、A7 替代做法之后，`make_pf_report.sh` 生成的 `p3v2cf_report.sh` 与随仓库的副本 `cmp` 相同；只跑一个系统时不必经过队列，直接 `POOL_CARDS="4 5" setsid nohup bash experiments/sst_hsmm_v1/p3v2cf_report.sh > logs/sst_hsmm_v1/p3v2cf_report.log 2>&1 &`（`POOL_CARDS` 是 `lib_pool.sh` 的卡池，默认 0–7；先用 `DRY_RUN=1` 看一遍）。两个方向从启动到 `DONE` 共 68.5 分钟：Thinker 8 个分片约 15 分钟，v1 音色 token 4 分钟，AbS 搜索 18 分钟，Talker 11 分钟，ASR 约 15 分钟（en2zh 的 Paraformer 最慢），说话人与音质指标 4 分钟，打分 2 分钟。`noplaceholder.sh` 在日志里反复打印 `/proc/<pid>/cmdline: No such file or directory`，无害。结果（用 C5 的 `boot_main_v3` 同一组系统跑 `v2_boot`，只把 `p3v2cf` 换成重跑的输出，条目数不变；括号里是论文表 1）：

| 方向 | ASR-BLEU | BLEU | LAAL（秒） | 相对 B 的 ASR-BLEU 差 |
|---|---|---|---|---|
| en2zh | 34.51（34.69） | 38.08（38.22） | 3.248（3.232） | +1.18（+1.36） |
| zh2en | 25.51（25.68） | 26.25（26.41） | 3.756（3.746） | +2.56（+2.74） |

ASR-BLEU 低 0.18，在作者两次重复运行的置信区间内（第 11 节开头）；LAAL 高 0.016 / 0.010 秒，en2zh 比第 11 节写的 0.015 秒略多一点。Thinker 的最终译文与发布的输出逐条比较，en2zh 四个分片各有 60%–77% 的条目完全相同；首读草稿约 88%–90% 相同。合并后的模型与作者的逐字节相同（A3），所以这些差异来自 vLLM 的批处理（12.7 节）。COMET 没有算（本机没有 `comet` 环境）。

**A9. 外部系统**：按 7.6 节的顺序（`ext_seam.sh` → `ext_seam_post.sh`；`ext_xt.sh` 会等 `ext/seam/DONE`；`ext_hy.sh` → `ext_hytts.sh` → `ext_hytts_post.sh`；`ext_omni2.sh` → `ext_omni_post.sh` → `ext_omni_post2.sh`）。

**A10. 统计**（命令见 8.4、8.5、8.7 节；输出写到新的 `*_repro` 目录，避免和随仓库的副本冲突）

1. 8.4 节的 8 个第三版 bootstrap（`boot_main_v3`、6 个 `ladder_ref_*`、`boot_rq3`）和 8.5 节的 4 个 `boot_final_*`。
2. 第二版附录表的 `boot_main`、`boot_abl` 和 COMET：**不要直接运行 `collect_v2.sh`**，它的输出目录 `paper/sst_hsmm_iclr_v2/data/` 在 git 里已有同名文件，脚本第一步就会退出；按 8.5 节把其中的 `v2_boot`、`v2_comet_dump`、`pf_comet_score` 三条命令单独执行。
3. 计算表：`v2_rt.sh`（等 `p3v2la2/DONE`、`p3v2lacv/DONE`）→ `ca_latency.py`（8.7 节）。
4. `heldout.json` 由 A4 放回的 `v2fit/*/heldout.json` 合并（`collect_v2.sh` 里的内联 Python，8.6 节），与 git 里的相同。`onpol.json` 路线 A 本身不产生它的输入（pfb0 的开发运行和 `v2fit/cfb/`），但这两样都在数据包 `sst_hsmm/analysis_inputs` 里，按路线 C 的 C3 在 CPU 上重算即可。`zero.json` 同样不由路线 A 产生全部输入（它还读 `p3h8`、`p3x` 这两个不在论文里的测试目录），但这两个目录连同 `p3hk`、`p3hk2` 都在数据包 `sst_hsmm/hk_test_outputs` 里，可以按路线 C 的 C5' 在 CPU 上重算；作者的副本也在 `analysis_inputs` 的 `v2stats/zero.json` 和 git 里。

**A11. 表、图、PDF**：把 A10 的结果复制进 `paper/sst_hsmm_iclr_v3/data/`（第三版 bootstrap 进 `data/v3/`），然后按第 10 节运行 `tables_v2.py`、`tables_v3.py` 和 `tectonic main.tex`，用 `git diff` 与仓库里的表比对。容差见第 11 节开头。

### 路线 B：从数据集包重训，再走路线 A

先做 A0、A2，以及 A1 里除 `verifier_lora` 和 `voice_filter` 以外的部分（这两个要重训，而训练脚本拒绝已存在的输出目录）；然后：

**B1. 下载并解开训练数据包**（`hf download` 与两个解包循环出处：`scripts/hf/README_train_data.md` 的“Use”一节；包名清单是本文按下表给出的）

数据集仓库 2026-12-20 上传完成并核对过：88 个文件（含 `README.md`、`.gitattributes`），共 211.84 GB（三篇论文合计，34 个包；2026-12-21 补了 `qabc/recovered_s3_text`、`qabc/calib_inputs`、`qabc/vote_rollouts`、`sst_hsmm/appendix_b_runs`）。文本为主的包是 zstd 压缩的分片 `<包名>-NNNNN.tar.zst`，音频包仍是 `<包名>-NNNNN.tar`；每个包另有 `<包名>.index.tsv`（列：`path`、`shard`、`size`）。**路线 B 只下载、只解下面这几个包**；不要用 `--include "sst_hsmm/*"` 一把全解，因为 `test_robust_scoring`、`v2_test_outputs`、`hk_test_outputs`、`analysis_inputs` 会挡住后面的编排脚本（见本节开头的表）。

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir $J/hf_data \
    --include "sst_hsmm/wave14_data*" "sst_hsmm/verifier_data*" "sst_hsmm/verifier_p4_premixed*" \
              "sst_hsmm/voice_filter_data*" "sst_hsmm/test_dev_bench*" "sst_hsmm/dev_audio*" \
              "shared/stage_a_source_subset*"
# 在仓库根目录执行
for b in wave14_data verifier_data verifier_p4_premixed voice_filter_data test_dev_bench dev_audio; do
  for t in $J/hf_data/sst_hsmm/$b-*.tar; do tar -xf "$t"; done
done
for t in $J/hf_data/shared/stage_a_source_subset-*.tar; do tar -xf "$t"; done
# 这几个包都是普通 tar；以后若有 .tar.zst 分片，按 README 用：
#   for t in $J/hf_data/<目录>/<包名>-*.tar.zst; do zstd -dc "$t" | tar -xf -; done
```

`hf download` 的 `--include` 是通配模式，`"sst_hsmm/<包名>*"` 同时匹配 `.tar`、`.tar.zst` 分片和 `.index.tsv`。下载前可以先只取 `--include "sst_hsmm/*.index.tsv"` 看每个包的成员。

| 包 | 格式 | 文件数 / 大小 / 分片 | 解出的路径 | 用于 |
|---|---|---|---|---|
| `sst_hsmm/wave14_data` | tar | 208,492 / 39.45 GB / 4 | `eval_outputs/mist_w3po_v1/wave14/data/{rows_en2zh.jsonl,rows_zh2en.jsonl,clips/,stats.json}`（早先的空包问题已修正，现在的内容取自作者备份） | 编码器 / LM adapter 的训练行（5.4 节）；两者能否重训见 B3 |
| `sst_hsmm/verifier_data` | tar | 4,036 / 0.87 GB / 1 | `eval_outputs/sst_hsmm_v1/data/`（verifier 训练行、留出集与 `heldout_wav/`，即 edev 的音频）、`eval_outputs/sst_hsmm_v1/h1/`（作者的 rollout 及其分片条目） | 5.5、6.3 节 |
| `sst_hsmm/verifier_p4_premixed` | tar | 16,056 / 68.55 GB / 8 | `eval_outputs/sst_hsmm_v1/p4/`（16,000 个混好的样本、`samples.jsonl`、rollout 分片条目） | verifier 训练；有了它就跳过 `risk_prep`（它间接依赖 `stats.json`） |
| `sst_hsmm/voice_filter_data` | tar | 16 / 0.39 GB / 1 | `eval_outputs/voice_onset_v1/p0/`、`eval_outputs/voice_onset_v1/p1/emb/` | 音色滤波器训练（6.6 节） |
| `sst_hsmm/test_dev_bench` | tar | 24,510 / 13.87 GB / 2 | 见 A5（`raw_ood/` 缺 ESC-50 和 FMA-small 的 zip，见 A5 的说明） | 测试集、开发孪生 |
| `sst_hsmm/dev_audio` | tar | 8,471 / 1.45 GB / 1 | `eval_outputs/mist_w3po_v1/wave1_K2K3K5/data/`（cvdev 与附录 B (a) 的音频 `audio/*.{clean,noisy,gap,bgonly,bgunder}.wav` 与 `*.post.npy` 各 600 个，`clips/`、`sep/`、`k7src/`，`manifest.jsonl`、`sel_<d>.jsonl` 等）、`eval_outputs/mist_w3po_v1/wave2_S1/data/`（附录 B (b) 的切片音频 `audio/` 和 `{items,meta}_<d>.jsonl`） | 开发集选点（cvdev，7.2 节）、pfb0、`v2_cf.sh` 与 `v2_cfb.sh` 的开发分片、附录 B 的解码（7.7 节） |
| `shared/stage_a_source_subset` | tar | 79,704 / 8.91 GB / 1 | `data/processed/simul_uniss_subsecond_v1/pilot_15shard/stage_a_source/parts/*/source_audio/*.flac` | 只在重跑 `data.py` / `risk_prep.py` 时需要（训练行里的 `audio` 指向这里） |

下面四个包是作者的运行输出，**只用于路线 C**（或解进另一份 clone 核对），路线 A、B 的 clone 里不要解：

| 包 | 格式 | 文件数 / 大小 / 分片 | 内容 |
|---|---|---|---|
| `sst_hsmm/test_robust_scoring` | tar | 48,513 / 14.51 GB / 2 | `$T` 下：`data/*`、`UE_abs/data/*`、`B/metrics`、`B/thinker_<d>`、`UE/thinker_<d>/blocks_<d>_w1.jsonl`、`UE_mbr/metrics`、`UE_abs/metrics`，以及 `B/b/talker_<d>`、`UE_mbr/mbr/talker_<d>` 的 `{results.jsonl, asr_speech.jsonl, wav/, src/}`；不含 `views/` 和 `DONE`。路线 A 也可以用它代替 A6、A7（见 A7 后的“替代做法”） |
| `sst_hsmm/v2_test_outputs` | tar.zst | 2,350 / 2.85 GB（解压后；压缩后 0.38 GB）/ 1 | `$D0/p3v2{base,bla2,cf,cf85,cf95,disc,gj,gru,gs,hk1,hk2,hk3,hysc,hystd,la2,la3,lacv,lat,lr,mlp,nc,ncv,nr,nt,nv,off,orc,t85,taf,una}/` 的全部非音频文件（`summary.json`、`play/`、`metrics/`、`thinker_<d>*/`、`new/talker_<d>/{results,asr_speech,results_speechonly}.jsonl`、`search/`、`tokens/` 等）。不含 `p3hk`、`p3hk2`，它们在下一行的包里 |
| `sst_hsmm/hk_test_outputs` | tar.zst | 320 / 0.36 GB（解压后；压缩后 46 MB）/ 1 | `$D0/{p3hk,p3hk2,p3h8,p3x}/` 的全部非音频文件，每个目录 80 个，取法与 `v2_test_outputs` 相同（含 `thinker_<d>_<k>/job_*.combo.json`，`v2_zero` 的 `heal` 项读它）。`p3hk`、`p3hk2` 是表 2、图 3、消融表和重复运行比较的参照；`p3h8`、`p3x` 只有 `zero.json` 读 |
| `sst_hsmm/analysis_inputs` | tar.zst | 2,230 / 0.75 GB（解压后；压缩后 0.04 GB）/ 1 | `$D0/ext/`（四个外部系统的输出，含各自的 `per_item.jsonl`，不含音频）、`$D0/v2fit/cf/`、`$D0/v2fit/cfb/`、`$D0/v2fit/seqs.pkl`、`$D0/v2fit/seqs_cf.pkl`、`$D0/v2stats/{onpol,ca_latency,zero}.json`、`$D0/pfb0/dev/`（edev、cvdev 的分片条目和 6 个 θ 的 blocks，`RUNS_DONE`，不含音频） |

如果仓库不在 `$J/projects/UniSS`，条目和行文件里的绝对路径要改写（README 的 `sed` 命令；用 `grep` 选文件是本文加的；但这种布局下所有编排脚本也要按第 4 节修改）：

```bash
OLD=/opt/dlami/nvme/jasonleeeli/projects/UniSS
grep -rlZ -F "$OLD" --include='*.jsonl' --include='*.json' data/open_voicecond_v1 eval_outputs | xargs -0 -r sed -i "s#$OLD#$PWD#g"
```

**B2. 只放回输入类的小文件**（本文给出）。重训会重新生成滤波器参数、开发选点和 verifier 的 LoRA，而对应脚本都拒绝已有输出，所以这些不能放回：

```bash
(cd docs/reproduce/artifacts/sst_hsmm && tar -cf - \
   --exclude=eval_outputs/sst_hsmm_v1/p3v2cf --exclude=eval_outputs/sst_hsmm_v1/p3hk --exclude=eval_outputs/sst_hsmm_v1/v2rt \
   --exclude=eval_outputs/sst_hsmm_v1/v2stats --exclude=eval_outputs/sst_hsmm_v1/v2fit --exclude=eval_outputs/sst_hsmm_v1/h9 \
   --exclude=eval_outputs/sst_hsmm_v1/h14 --exclude=eval_outputs/sst_hsmm_v1/pfb0 --exclude=eval_outputs/sst_hsmm_v1/v \
   --exclude=eval_outputs/sst_hsmm_v1/v2cf --exclude=eval_outputs/sst_hsmm_v1/v2lr --exclude=eval_outputs/sst_hsmm_v1/v2mlp \
   --exclude=eval_outputs/sst_hsmm_v1/v2gru --exclude=eval_outputs/sst_hsmm_v1/v2disc --exclude=eval_outputs/sst_hsmm_v1/v2nv \
   --exclude=eval_outputs/sst_hsmm_v1/v2ncv --exclude=eval_outputs/sst_hsmm_v1/v2nt --exclude=eval_outputs/sst_hsmm_v1/v2nc \
   --exclude=eval_outputs/sst_hsmm_v1/v2nr --exclude=eval_outputs/sst_hsmm_v1/v2ch \
   --exclude=eval_outputs/mist_w3po_v1/test_robust/UE eval_outputs data) | tar --skip-old-files -xf -
```

保留下来的是：e1 / edev / cvdev / Seamless 的条目清单、附录 B 的条目清单、`h19_choice.json`（测试脚本只读它的三个字段），以及固定设定系统的 `choice.json`（这些系统不经过开发选点）。

**B3. 按依赖顺序训练**

| 顺序 | 组件 | 做法 | 节 |
|---|---|---|---|
| 1 | 编码器 adapter（wave17）、LM adapter（wave14） | **不能重训**：训练采样器在每一步按 `bench/meta/stats.json` 的 444 个 BVR 值加噪（`wave1_data.bvr_values()`），该文件不发布。用 A1、A3 的发布权重与合并 | 6.1 |
| 2 | 支持度 verifier | `t_orch.sh`（读 `$D0/data/train_<d>.jsonl` 和 `$D0/p4/`），然后 `wave16_make_lora.py` 导出到 `$D0/v/lora/a1.0000` | 6.2 |
| 3 | 增强视角 | `wave15_enh_views.py`：e1（`S1_DATA=$D0/e1/data`）、edev（`S1_DATA=$D0/edev/data`）、cvdev（默认 `S1_DATA`，即 `wave2_S1/data`，输出 `eval_outputs/mist_w3po_v1/wave15/views`） | 5.6、5.7 |
| 4 | LA-2+CV rollout | `h1_orch.sh`；也可以直接用 `verifier_data` 包里作者的 `h1/`（解开后 `h1_orch.sh` 会因 `h1/run` 已存在而拒绝运行；要重跑就别解出 `eval_outputs/sst_hsmm_v1/h1`） | 6.3 |
| 5 | 最大似然滤波器 h9，再锚定滤波器 h14 | `hsmm_joint fit`，然后 `hsmm_anchor fit`（它的预检默认拿 `h9/params.json` 作参照，所以 h9 必须在前） | 6.3 |
| 6 | 其他估计器 | `mkdir -p logs/sst_hsmm_v1/v2fit logs/sst_hsmm_v1/v2q`；`v2fit build`；`v2_fits.sh` | 6.4 |
| 7 | 音色滤波器 | `p1_train`（读 `voice_filter_data` 包里的 `p1/emb`） | 6.6 |
| 8 | 音色编码器 V1 | **不能重训**，用发布权重（6.6 节）。Talker T1c 可以重训，见 QABC 复现文档 6.1–6.3 节 | 6.6 |
| 9 | 测试数据、B 和三个依赖运行 | 路线 A 的 A5–A7，或 A7 后面的“替代做法”（解 `test_robust_scoring`，只在 CPU 上生成 `$T/views`） | 7.1 |
| 10 | 开发参照 pfb0、反事实标签 `m_cf` 与主系统 | 按论文流程：先 `pf_pipe2.sh TAG=pfb0 ...`（7.2 节），再 `v2_cf.sh`（6.5 节，它做反事实解码、拟合 `m_cf`、开发选点和测试）。两步都要在 cvdev 上解码，cvdev 的音频现在由 B1 的 `dev_audio` 包提供；cvdev 的增强视角按第 3 步生成。pfb0 有两种做法：(a) 自己跑 pfb0（论文流程）；(b) 沿用作者的 pfb0 开发运行，只从 `analysis_inputs` 里解出 `pfb0/`（本文给出：`zstd -dc $J/hf_data/sst_hsmm/analysis_inputs-00000.tar.zst \| tar -xf - --wildcards 'eval_outputs/sst_hsmm_v1/pfb0/*'`，下载时 `--include "sst_hsmm/analysis_inputs*"`），这样 `$D0/pfb0/dev/RUNS_DONE` 已在，`v2_cf.sh` 里 `pf_pipe2.sh TAG=v2cf` 等参照的那一步会直接通过；但此时就不能再跑 `pf_pipe2.sh TAG=pfb0`（它拒绝已存在的 `$D0/pfb0`）。两种做法都**不要**解出 `analysis_inputs` 的其余部分（`v2fit/cf` 会让 `v2_cf.sh` 拒绝运行） | 7.2、6.5 |
| 11 | 全部测试、外部系统、统计、表图 | 路线 A 的 A8–A11。按论文流程，开发选点的 10 个系统（v2cf 与 `v2_fits.sh` 写进队列的 v2lr … v2nr）由各自的 `pf_pipe2.sh … TEST=1` 在选点后自动跑测试（7.5 节），A8 的队列里要去掉它们；沿用随仓库的选点时则全部按 A8 直接运行测试脚本 | 7.3–10 |

**2026-12-20 的实测（新 clone，2 张卡）。** 训练类各步都实际启动过，计算量大的只跑了前几步或一个小子集，用来确认配置和输入能载入、产物与作者的一致：

| 步骤 | 实测做法 | 结果 |
|---|---|---|
| B1 | 按上表下载并解开全部包 | 约 100 秒解完；wave14 行数 103,236 / 105,253，verifier 训练集 20,000 × 2，`p4` 样本 16,000 |
| 1 | `wave17_run.sh` 用 `DRY_RUN=1` 打印命令；直接调用 `wave1_data.bvr_values()` | 命令能生成；`bvr_values()` 报 `FileNotFoundError: .../bench/meta/stats.json`，与上表“不能重训”一致 |
| 2 | `train_sap` 冒烟：`t_orch.sh` 第 1 步的同一条命令，2 个进程，加 `--max-steps-run 3` | 3 步都有 16 个样本，第 0 步的 `grad_norm` 1.6576 对作者 `t/smoke` 的 1.6559，各项损失在第 3 位有效数字上一致；完整训练没有跑 |
| 3 | e1、edev、cvdev 三组增强视角（CPU） | e1 约 146 秒；下游 h9 / h14 / `v2fit build` 的结果见下面几行 |
| 4 | `h1` 式 rollout，20 条 cvdev en2zh | 与作者的 `h1` 相比，最终译文 15/20 相同、首读草稿 17/20 相同（vLLM 解码的运行间差异，12.7 节）；另用作者的 `h1` blocks 跑 `cf_decode`：132 行里反事实文本 104 行相同，`ok` 标签 132/132 相同 |
| 5 | `hsmm_joint fit`、`hsmm_anchor fit`（用重算的视角） | h9 参数与发布的最大差 2.3e-5（198 秒）；h14 预检 GO，参数最大差 9.9e-6，预检数值最大差 6.3e-7（共 341 秒） |
| 6 | `v2fit build` | 序列数 82,343 / 55,491 相同，数值与包里的 `seqs.pkl` 最大差 1.6e-5 |
| 7 | `p1_train` | 26 秒；权重与发布的最大差 3.6e-7，`summary` 与预登记数字相同（G1 +0.0015） |
| 10 | `pf_pipe2.sh` 式开发解码（hsc22，20 条 cvdev en2zh，θ = 0.60 / 0.75 / 0.85） | 与作者的 `pfb0` 相比，最终译文分别 19/20、18/20、16/20 相同，首读草稿 19/20 相同 |

### 路线 C：只重算统计、表格和图（不用 GPU）

用作者的解码输出（2026-12-20 上传的 `test_robust_scoring`、`v2_test_outputs`、`hk_test_outputs`、`analysis_inputs` 四个包）重算论文的统计量，不跑任何 Thinker、Talker 或外部系统。2026-12-20 在一份只含 git clone 和 Hugging Face 下载的新 clone 里按本节原样走过一遍（C1–C6，CPU，总共约 20 分钟，其中 `boot_main_v3` 最慢，约 16 分钟）：12 个 bootstrap 文件与 git / 小文件里的副本逐位相同；25 个 `heldout.json`、`m_cf/params.json` 与小文件的副本最大差 3e-6；`cf_audit.json` 逐位相同；`zero.json` 只有一个数在第 17 位有效数字上不同；`onpol.json` 的两个 AUC 在小数点后第 5、6 位不同（en2zh 0.769730 对 0.769709，zh2en 0.771688 对 0.771686），其余只有末位差异；按 C6 放进 `data/` 后，`tables_v2.py`、`tables_v3.py` 生成的 `generated/*.tex` 与 git 里逐字相同，`tectonic` 编出的 21 页 PDF 与 git 里的 `main.pdf` 文字逐页相同。

**能做与不能做。** 每个包的成员已经用 `*.index.tsv` 核对过：`v2_test_outputs` 里 28 个论文系统（`p3v2{base,bla2,cf,cf85,cf95,disc,gj,gru,gs,hk1,hk2,hk3,la2,la3,lacv,lat,lr,mlp,nc,ncv,nr,nt,nv,off,orc,t85,taf,una}`）各自都有 `v2_boot` 读的 14 个文件（每个方向：`play/{NEW,B_b,N}_<d>.jsonl`、`metrics/ecapa2_new_<d>_spksim.jsonl`、`metrics/new_<d>_squim.jsonl`、`new/talker_<d>/asr_speech.jsonl`、`thinker_<d>/blocks_<d>_w1.jsonl`；`p3v2hysc` 只有 3 个，论文不用它）；`hk_test_outputs` 里的 `p3hk`、`p3hk2`、`p3h8`、`p3x` 也各有这 14 个文件和 `new/talker_<d>/results.jsonl`；`test_robust_scoring` 有 `v2_boot` 读 B、N 时要的 `$T` 文件（7.1 节末尾的清单）和 `$T/data/{items,meta}_<d>.jsonl`；`analysis_inputs` 有五个外部系统的 `per_item.jsonl`。

| 结果 | 路线 C 能否重算 | 原因 |
|---|---|---|
| `m_cf` 与 12 个估计器、12 个数据效率拟合，`heldout.json`、`cf_audit.json`（校准表、图 4 左、正文的 11.3%） | 能 | 输入 `v2fit/seqs.pkl`、`seqs_cf.pkl` 在 `analysis_inputs`；`v2fit fit` 另读 `h14/params.json`（小文件） |
| `onpol.json`（图 4 右） | 能 | `v2_onpol` 只读 `v2fit/cfb/` 和 `pfb0/dev/*/run_<d>_*/blocks_*_0.75.jsonl`，都在 `analysis_inputs` |
| 全部 bootstrap：8.4 节的 `boot_main_v3`、6 个 `ladder_ref_*`、`boot_rq3`，8.5 节的 `boot_main`、`boot_abl`、4 个 `boot_final_*`（表 1、表 2、图 1、图 3、附录各表和正文引用） | 能 | 涉及的系统是 B、N、28 个 `p3v2*`、`p3hk`、`p3hk2` 和 5 个外部系统，所需文件在上面四个包里都查到了 |
| COMET（`comet.json`） | 只能做到逐条导出 | `v2_comet_dump` 只读文本（各系统的 ASR 转写、条目），可以在 CPU 上运行（2026-12-20 实测：153,062 行，系统、方向、条件、id 的顺序与 git 里的 `comet.json.rows.jsonl` 完全一致）；`pf_comet_score.py` 要跑 wmt22-comet-da，作者用 GPU（`collect_v2.sh`）和 `comet` 环境（3.2 节），本文没有试过 CPU |
| `ca_latency.json`（计算表） | 能（要 `sst_hsmm/ca_replay_wav` 包，clone 要在 `$J/projects/UniSS`） | `p3hk`、`p3v2la2`、`p3v2lacv` 的 Talker 结果、6 个 `v2rt/rt_*.jsonl` 和 Talker 单条计时日志 `$D0/v2rt/talk/*/log.txt` 都在包里（日志在 `sst_hsmm/v2rt_timing`，2026-12-20 补传，123 个文件，不含 wav）。但 `ca_latency.py` 的每个变体都要调用播放模拟器 `s0_apply`，而播放模拟器读 `results.jsonl` 里 `speech_path`、`source_audio_path` 指向的 Talker 语音和源语音 wav（`$D0/<系统>/new/talker_<d>/{wav/<id>_speech.wav,src/<id>.wav}`，用于找停顿点），这三个系统的 wav 原来不在任何包里，2026-12-20 第一次实测在第一个 `s0_apply` 处报 `FileNotFoundError`；现已补成数据包 `sst_hsmm/ca_replay_wav`（2,400 个文件、0.42 GB，普通 tar，C1 一并下载解开）。另外三点：`v2rt_timing` 包里带着作者的 `v2rt/ca/<策略>_<d>_<变体>/{results,play}.jsonl`，而 `ca_latency.py` 用 `mkdir(exist_ok=False)` 建这些目录，所以运行前要先 `command mv eval_outputs/sst_hsmm_v1/v2rt/ca eval_outputs/sst_hsmm_v1/v2rt/ca.pkg`；`results.jsonl` 里的 wav 路径是 `$J/projects/UniSS/...` 的绝对路径，所以这一步只在 clone 位于 `$J/projects/UniSS`（或者对 `results.jsonl` 做 B1 的 `sed` 改写）时才读得到路线 C 这份 clone 里的 wav；有了这些 wav，`ca_latency.py --out eval_outputs/sst_hsmm_v1/v2stats_repro/ca_latency.json` 的输出与 git 里的逐位相同（用作者备份里的 wav 试过，约 8 秒）。能做的核对：包里每个 `v2rt/ca/*/play.jsonl` 的 `D2` 均值（除以 1000）就是 `data/ca_latency.json` 里对应的 `D2`（18 个全部相同）；把 `ca_latency.py` 的 `play()` 换成“与包里的 `results.jsonl` 比对、再读包里的 `play.jsonl`”后整个脚本的输出与 git 里的 `ca_latency.json` 逐位相同，改写后的写出时刻也与包里的 `results.jsonl` 逐位相同（本文的核对，不是作者的流程） |
| `zero.json` | 能 | `v2_zero` 读 `p3h8`、`p3hk` 的 Thinker blocks 和 `job_*.combo.json`、`B_b`/`N`/`p3x`/`p3h8`/`p3hk` 的打分输入、pfb0 开发运行和 `seqs.pkl`，都在包里；`tok` 一项另要 Qwen3-Omni 的 tokenizer（`pretrained_models/Qwen3-Omni-30B-A3B-Instruct`，见 C5'） |
| `v2fit build`（重建 `seqs.pkl`） | 不在路线 C 里 | 它还要 e1 的增强视角（5.6 节，CPU 上的 DeepFilterNet3，输入是 68.55 GB 的 `verifier_p4_premixed`）；路线 C 直接用包里的 `seqs*.pkl`。2026-12-20 在路线 B 里实测重建过：序列数相同（82,343 / 55,491），数值与包里的 `seqs.pkl` 最大差 1.6e-5（增强视角在另一个 torch 版本上重算） |
| 表、图、PDF | 能 | 第 10 节，只用 clone 里的文件 |

**C0. 另开一份 clone**（本文给出）。上面四个包会挡住路线 A、B 的编排脚本，所以放进单独的目录。路线 C 只用 Python 模块：`v2_boot`、`p3_score`（两个）、`v2fit`、`v2_onpol` 按自身位置（`Path(__file__).resolve().parents[2]`）定位 `eval_outputs/`，两个制表脚本按自身位置定位 `data/`，这些模块和它们直接导入的打分模块（`combo_score`、`test_score`、`wave2_s1_score`、`wave3_v_score`、`test_abs_score`、`s_score`、`hsmm_commit2`、`hsmm_dep`）里都没有写死的绝对路径，所以这份 clone 放在哪里都可以（2026-12-20 实测放在别的目录里跑通了 C1–C6；唯一的例外是计算表的 `ca_latency.py`，它经由 `results.jsonl` 里的绝对路径读 wav，见上表）；不要在这里运行任何 `*.sh` 编排脚本（它们写死了 `cd $J/projects/UniSS`）。

```bash
J=/opt/dlami/nvme/jasonleeeli
git clone <本仓库的 GitHub 地址> $J/projects/UniSS_c && cd $J/projects/UniSS_c
PYQ=$J/conda_envs/qwen3omni/bin/python        # 与 8.4–8.6 节相同的环境
```

**C1. 下载并解开六个包，再放回小文件**（`hf download` 与解包循环出处：`scripts/hf/README_train_data.md`；`--exclude` 和最后的 `tar` 是本文给出的）

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir $J/hf_data \
    --include "sst_hsmm/test_robust_scoring*" "sst_hsmm/v2_test_outputs*" "sst_hsmm/hk_test_outputs*" "sst_hsmm/analysis_inputs*" "sst_hsmm/v2rt_timing*" "sst_hsmm/ca_replay_wav*"
# test_robust_scoring 的 14.51 GB 几乎全是 wav；路线 C 不读音频，解包时跳过 wav/ 和 src/
for t in $J/hf_data/sst_hsmm/test_robust_scoring-*.tar; do tar -xf "$t" --exclude='*/wav/*' --exclude='*/src/*'; done
for b in v2_test_outputs hk_test_outputs analysis_inputs v2rt_timing; do
  for t in $J/hf_data/sst_hsmm/$b-*.tar.zst; do zstd -dc "$t" | tar -xf -; done
done
# 计算表重放用的 2,400 个 wav（只有 ca_latency.py 读）
for t in $J/hf_data/sst_hsmm/ca_replay_wav-*.tar; do tar -xf "$t"; done
# 小文件：与 A4 相同的命令（h14/params.json、v2fit/m_*/heldout.json 等）
(cd docs/reproduce/artifacts/sst_hsmm && tar -cf - --exclude=eval_outputs/sst_hsmm_v1/p3v2cf --exclude=eval_outputs/sst_hsmm_v1/p3hk \
     --exclude=eval_outputs/sst_hsmm_v1/v2rt --exclude=eval_outputs/sst_hsmm_v1/v2stats \
     --exclude=eval_outputs/mist_w3po_v1/test_robust/UE eval_outputs data) | tar --skip-old-files -xf -
# 核对（本文给出）：p3hk、p3hk2、p3h8、p3x 各 80 个成员
for t in p3hk p3hk2 p3h8 p3x; do grep -c "^eval_outputs/sst_hsmm_v1/$t/" $J/hf_data/sst_hsmm/hk_test_outputs.index.tsv; done
```

**C2. 滤波器、估计器与标签审计**（重构：子命令和参数出自 `v2_cf.sh` 第 2 步和 `v2_fits.sh`，只把输出换到新目录 `v2fit_repro/`；不要运行 `v2_fits.sh` 本身，它会写 `$D0/v2fit/m_*`（已由小文件放回，会拒绝）并往队列追加测试）

```bash
F=eval_outputs/sst_hsmm_v1/v2fit; O=eval_outputs/sst_hsmm_v1/v2fit_repro; mkdir -p $O
fit() { OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit fit "$@"; }
# 反事实标签：审计（cf_audit.json）与主系统的滤波器 m_cf
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit audit --cache $F/seqs_cf.pkl --out $O/cf_audit.json
fit --cache $F/seqs_cf.pkl --kind hsmm --labels cf --out-dir $O/m_cf
# 记录标签上的 12 个模型（6.4 节的表）
for spec in "h14r|--kind hsmm" "ml|--kind hsmm --beta 0" "disc|--kind hsmm --lik-w 0" "ch|--kind hsmm --const-haz" \
            "lr|--kind lr" "mlp|--kind mlp" "gru|--kind gru" "nv|--kind hsmm --mask sq" "ncv|--kind hsmm --mask v" \
            "nt|--kind hsmm --mask a" "nc|--kind hsmm --mask qN" "nr|--kind hsmm --const-rel"; do
  fit --cache $F/seqs.pkl ${spec#*|} --out-dir $O/m_${spec%%|*}
done
# 数据效率
for fr in 0.05 0.1 0.25 0.5; do for k in hsmm gru mlp; do
  fit --cache $F/seqs.pkl --kind $k --frac $fr --no-final --out-dir $O/eff_${k}_$fr
done; done
```

每个 `$O/m_*/heldout.json`、`$O/eff_*/heldout.json` 与小文件放回的 `$F/` 下同名文件比对；`$O/cf_audit.json` 与 `paper/sst_hsmm_iclr_v3/data/cf_audit.json` 比对（总体分歧率 11.3%，6.5 节）。`$O/m_cf/params.json` 与 `$F/m_cf/params.json` 比对（CPU 拟合，线程数不同可能有末位差异，12.7 节）。

**C3. 在策略校准**（出处：`v2_onpol.py` 文件头；输出换到新目录，因为 `analysis_inputs` 已放回 `v2stats/onpol.json`）

```bash
mkdir -p eval_outputs/sst_hsmm_v1/v2stats_repro
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_onpol --out eval_outputs/sst_hsmm_v1/v2stats_repro/onpol.json
diff <($PYQ -m json.tool eval_outputs/sst_hsmm_v1/v2stats_repro/onpol.json) <($PYQ -m json.tool paper/sst_hsmm_iclr_v3/data/onpol.json)   # 本文给出
```

`v2_cfb.sh`（产生 `v2fit/cfb/` 的反事实解码）要 GPU，路线 C 直接用包里的结果。

**C4. 合并 `heldout.json`**（重构：`collect_v2.sh` 里的内联 Python，只把输入换成 C2 的 `v2fit_repro`、输出换到新文件）

```bash
$PYQ - <<'PY'
import json, glob, os
F = "eval_outputs/sst_hsmm_v1/v2fit_repro"
H = {os.path.basename(os.path.dirname(p)).replace("m_", "", 1): {k: v for k, v in json.load(open(p)).items() if k != "config"}
     for p in glob.glob(f"{F}/m_*/heldout.json") + glob.glob(f"{F}/eff_*/heldout.json")}
json.dump(H, open("eval_outputs/sst_hsmm_v1/v2stats_repro/heldout.json", "x"), indent=1)
print("heldout", sorted(H))
PY
```

结果与 `paper/sst_hsmm_iclr_v3/data/heldout.json` 比对，两者都应有 25 个键（13 个 `m_*` 加 12 个 `eff_*`）。`replace("m_", "", 1)` 会把 `eff_hsmm_0.05` 变成 `eff_hsm0.05`，git 里的文件就是这样的键名，比对时以此为准，不要“修正”。

**C5. bootstrap**（命令与 `boot` 函数见 8.4、8.5 节；`EXT` 同 8.4 节）

```bash
V=eval_outputs/sst_hsmm_v1/v2stats_repro
EXT=("ext:ext/seam/run_{d}" "ext:ext/xt" "ext:ext/hytts/hy-std-w4" "ext:ext/hytts/hy-sc-w4" "ext:ext/omni/run_{d}")
boot() { PYTHONPATH=. OMP_NUM_THREADS=8 $PYQ -m experiments.sst_hsmm_v1.v2_boot --unit pair --n 1000 "$@"; }
# 8.5 节的 4 个 boot_final_*（重建）
boot --ref p3hk2 --sys p3v2lat --out $V/boot_final_rep.json
boot --ref p3hk --sys p3v2lat --out $V/boot_final_rep2.json
boot --ref p3v2lacv --sys p3v2cf85 p3v2cf95 p3v2la3 p3v2taf --out $V/boot_final_lacv.json
boot --ref p3v2la3 --sys p3v2cf95 --out $V/boot_final_la3.json
# 第二版附录表的 boot_main、boot_abl（出处：collect_v2.sh，只换输出目录）
SYS=(B_b p3v2la2 p3v2la3 p3v2hk1 p3v2hk2 p3v2hk3 p3v2lacv p3v2gs p3v2gj p3v2taf p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3hk \
     p3v2t85 p3hk2 p3v2lat p3v2orc p3v2off p3v2cf85 p3v2cf95 "${EXT[@]}")
boot --ref p3v2cf --sys "${SYS[@]}" --out $V/boot_main.json
boot --ref p3hk --sys p3v2nv p3v2ncv p3v2nt p3v2nc p3v2nr --out $V/boot_abl.json
# 第三版的 8 个文件（重建，8.4 节）
V3=$V/v3main; mkdir -p $V3
boot --ref p3v2cf --sys B_b p3v2bla2 p3v2base p3v2la2 p3v2la3 p3v2hk1 p3v2hk2 p3v2hk3 p3v2lacv p3v2gs p3v2gj \
    p3v2taf p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3hk p3v2t85 p3hk2 p3v2lat p3v2orc p3v2off p3v2cf85 p3v2cf95 \
    "${EXT[@]}" --out $V3/boot_main_v3.json
L9=(B_b p3v2bla2 p3v2base p3v2la2 p3v2lacv p3v2una p3v2lr p3hk p3v2cf)
for R in B_b p3v2bla2 p3v2la2 p3v2una p3hk p3v2base; do
  S=(); for x in "${L9[@]}"; do [ $x = $R ] || S+=($x); done
  boot --ref $R --sys "${S[@]}" "${EXT[@]}" --out $V3/ladder_ref_$R.json
done
boot --ref p3hk --sys p3v2nv p3v2ncv p3v2nt p3v2nc p3v2nr p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3v2cf --out $V3/boot_rq3.json
```

比对对象：`boot_final_*` 与 `docs/reproduce/artifacts/sst_hsmm/eval_outputs/sst_hsmm_v1/v2stats/` 下的同名文件；`v3main/*` 与 `paper/sst_hsmm_iclr_v3/data/v3/` 和小文件的 `v2stats/v3main/`；`boot_main`、`boot_abl` 与 `paper/sst_hsmm_iclr_v3/data/` 下的同名文件。bootstrap 的种子固定（20261130），给定相同的逐条结果应当逐位相同（12.7 节）。`v2_boot` 读外部系统时用 `analysis_inputs` 解出的 `$D0/ext/*/per_item.jsonl`。

**C5'. `zero.json`**（出处：`v2_zero.py` 文件头；输出换到新目录）。`tok` 一项要加载 `pretrained_models/Qwen3-Omni-30B-A3B-Instruct` 的 tokenizer（`AutoTokenizer.from_pretrained`），在这份 clone 里先放好这个目录（本文给出：符号链接到路线 A 那份 clone 的同名目录，或按 A2 下载）：

```bash
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_zero --out eval_outputs/sst_hsmm_v1/v2stats_repro/zero.json
```

与 `paper/sst_hsmm_iclr_v3/data/zero.json` 比对。

**C5''. COMET 的逐条导出**（出处：`collect_v2.sh`，只换输出路径；打分一步要 GPU，见 8.5 节）：`PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_comet_dump --out $V/comet_dump.jsonl p3v2cf "${SYS[@]}"`。

**C6. 表、图、PDF**：把重算的结果复制进 `paper/sst_hsmm_iclr_v3/data/`（本文给出：`cp eval_outputs/sst_hsmm_v1/v2stats_repro/{heldout,onpol,zero,boot_main,boot_abl}.json eval_outputs/sst_hsmm_v1/v2fit_repro/cf_audit.json paper/sst_hsmm_iclr_v3/data/`；`cp eval_outputs/sst_hsmm_v1/v2stats_repro/v3main/*.json paper/sst_hsmm_iclr_v3/data/v3/`；`comet.json` 和 `ca_latency.json` 沿用 git 里的），然后按第 10 节运行 `tables_v2.py`、`tables_v3.py` 和 `tectonic main.tex`，用 `git diff` 比对。`boot_final_*` 不进 `data/`，它们的数字是手工写进附录正文的（第 9 节末尾的表）。

---

## 0. 约定与术语

### 0.1 路径记号

| 记号 | 含义 |
|---|---|
| `$R` | 仓库根目录（clone 的位置）。作者机器上是 `$J/projects/UniSS` |
| `$J` | 作者机器上的工作根目录，环境、模型、缓存都在它下面。它的字面值是 `/opt/dlami/nvme/jasonleeeli`，脚本里写死的就是这个字符串；本文其余地方一律写 `$J` |
| `$D0` | `$R/eval_outputs/sst_hsmm_v1`，本论文所有运行输出的根目录（被 `.gitignore` 忽略） |
| `$T` | `$R/eval_outputs/mist_w3po_v1/test_robust`，测试集和基线 B 的输出（被忽略） |
| `$L` | `$R/logs/sst_hsmm_v1`，本论文的运行日志（被忽略） |
| `<d>` | 翻译方向，`en2zh` 或 `zh2en` |

### 0.2 内部标签

论文正文不用这些标签，但脚本、目录和日志里到处都是。

| 标签 | 含义 |
|---|---|
| Thinker / drafter | Qwen3-Omni-30B-A3B-Instruct 的 thinker 部分，负责把语音译成文本草稿 |
| Talker / T1c | 把已提交文本块合成语音的流式模型，作者在 UniSS 上微调得到，内部名 T1c |
| wave17 | 抗噪编码器 adapter 的训练运行；`merged_enc_wise05` 是它以一半强度合并进 Thinker 后的模型目录 |
| wave14 | 对照用的“语言模型层 adapter”（论文附录 B 表里的 LM adapter 行） |
| SAP | supported-prefix，支持度 verifier 的训练方法；输出目录 `$D0/t`，供 vLLM 加载的 LoRA 在 `$D0/v/lora/a1.0000` |
| LA-2 | local agreement：提交连续两次草稿的公共前缀 |
| LA-2+CV（脚本里叫 N 策略、`la2cv`） | 在 LA-2 之上再要求原始视角与增强视角的草稿一致 |
| B（脚本里叫 `B_b`） | 论文的基线：原版 Thinker + LA-2，不加任何本文组件 |
| N | 更早一版系统（wave17 + LA-2+CV），不在论文里，但打分脚本会读它的输出 |
| h1 | 用 LA-2+CV 策略在训练音频上跑出的 rollout，用来训练滤波器 |
| h9 | 只用最大似然训练的潜状态滤波器参数（论文里的 max. likelihood） |
| h14 | 用记录标签（logged labels）锚定训练的滤波器参数 |
| `m_cf` | 用反事实标签（counterfactual labels）锚定训练的滤波器参数，论文主系统 ASC 用它 |
| `m_<x>` | `v2fit.py` 训练出的其他估计器：`h14r`（h14 的重训）、`ml`、`disc`、`ch`、`lr`、`mlp`、`gru`、`nv`、`ncv`、`nt`、`nc`、`nr` |
| `hscNN_si_thinker.py` | 在线 Thinker 脚本的历次版本。论文用到 `hsc15`、`hsc16`、`hsc22`、`hsc31`；`hsc31` 是最终版 |
| `heal@x` / `base@x` | Thinker 的一个运行设定：`heal` 开启边界愈合，`base` 不开；`x` 是阈值 θ（hold-k 策略下是 k） |
| `<TAG>` 与 `p3<TAG>` | `$D0/<TAG>` 放某个系统的开发集运行和选点结果，`$D0/p3<TAG>` 放它的测试运行 |
| edev / cvdev | 两个开发集：UniST 留出的自发语音；CoVoST 2 验证集的 300 句 |
| pfb0 | 开发集上的参照运行（wave17 + h14），其他系统的选点都相对它 |
| U1T3 | Talker 语速设定：每块快一档，源语音结束后写出的块快三档 |
| d2 / d1 | 两种 speech LAAL 口径。论文所有 LAAL 列都是 d2（见 8.2） |
| 格（cell） | 测试条件：`realsi/clean`、`realsi/noisy`、`obsi/clean`、`obsi/id2`、`obsi/ood1` |
| change N | 预登记文件 `reports/sst_hsmm_v1/prereg.zh-CN.md` 里的第 N 次登记 |
| 占位任务（placeholder） | 作者机器上占住空闲 GPU 的进程（`scripts/gpu_load/*`）。编排脚本启动任务前会按 PID 停掉它们；别的机器上没有这种进程，这段逻辑不起作用 |

### 0.3 编排脚本的共同行为

- 所有 `*_orch.sh`、`*_report.sh`、`*_chain.sh`、`pf_pipe2.sh`、`v2_*.sh` 都会把任务用 `setsid nohup` 放到后台，脚本退出后任务仍在运行。不要为了“试一下”去执行它们。
- 大多数脚本支持 `DRY_RUN=1`：只打印将要执行的命令，不启动任何东西。
- 脚本拒绝覆盖已有输出目录；要重跑必须换输出名或自己处理旧目录。
- `lib_pool.sh` 的 `launch` 用每张卡一个 `flock` 锁来分配 GPU，默认卡池是 0–7（环境变量 `POOL_CARDS`）。

---

## 1. 论文检验什么

### 1.1 问题与方法

论文研究重译式（re-translation）同声传译：每听 1 秒音频，离线语音大模型把整句重新起草一遍，再由提交规则决定哪一段前缀可以不可撤回地说出去。论文在一个“原版 Thinker + LA-2”的基线上加了三样东西，并逐步测量每一样的贡献：

1. **边界愈合（boundary healing）**：提交落在 subword token 中间时，下一读的提示退回到 token 边界，再用结构化解码把退回的那段补出来。与它一起加入的还有两项 Talker 设置（语速 U1T3、因果选择的音色提示），论文不把这两项算作贡献。
2. **仅编码器的抗噪 adapter**：只在音频编码器上加 LoRA，训练后以一半强度合并。
3. **存活提交模块**：四种证书（时间一致、跨视角一致、起草者置信度、支持度 verifier）经一个两状态潜状态滤波器合成“该位置最终会保留”的概率，超过阈值 θ 的最长前缀被提交。滤波器用存活标签锚定训练。

### 1.2 论文里出现的系统

下表列出论文第三版正文和附录用到的全部系统，以及它们对应的输出目录。`ext:` 开头的是外部系统。

| 论文里的名称 | 输出目录（`$D0` 下） | 出现位置 |
|---|---|---|
| B | `$T/B/b`（不在 `$D0` 下） | 表 1、表 2、图 1 |
| ASC（dev 选点 θ） | `p3v2cf` | 表 1、表 2、图 1、图 3 |
| ASC θ=0.85 / θ=0.95 | `p3v2cf85` / `p3v2cf95` | 表 1、图 1 |
| + 愈合、语速、音色（阶梯第 1 步） | `p3v2bla2` | 表 2、图 1 |
| + 编码器 adapter（阶梯第 2 步，即同流水线的 LA-2） | `p3v2la2` | 表 2、图 1、附录表 |
| 证书 + 潜状态模型，最大似然 | `p3v2una` | 表 2、图 3 |
| ASC，记录标签 | `p3hk` | 表 2、图 3 的参照 |
| 原版 Thinker 上的 ASC（阶梯换序） | `p3v2base` | 正文 RQ2、附录“Order of the ladder” |
| LA-3、LA-2+CV | `p3v2la3`、`p3v2lacv` | 图 1、附录表 |
| Hold-k 小 / 中 / 大 | `p3v2hk1`、`p3v2hk2`、`p3v2hk3` | 图 1、附录表 |
| 支持度硬门限、联合置信硬门限 | `p3v2gs`、`p3v2gj` | 图 1、附录表 |
| TAF（语音改编） | `p3v2taf` | 图 1、附录表 |
| 逻辑回归、MLP、GRU、只用判别项的滤波器 | `p3v2lr`、`p3v2mlp`、`p3v2gru`、`p3v2disc` | 图 3、附录表 |
| 证书消融：去 verifier / 跨视角 / 时间一致 / 置信度 / 可靠度输入 | `p3v2nv`、`p3v2ncv`、`p3v2nt`、`p3v2nc`、`p3v2nr` | 图 3、附录消融表 |
| ASC 记录标签 θ=0.85 | `p3v2t85` | 附录完整表 |
| ASC 记录标签的低时延点 | `p3hk2` | 附录“运行间波动”的被重复运行 |
| 重复运行 | `p3v2lat` | 附录“Run-to-run variation” |
| oracle 提交层 | `p3v2orc` | 正文 RQ1、附录 |
| 同一 drafter 读完整句再翻 | `p3v2off` | 表 1、图 1 |
| SeamlessStreaming | `ext/seam/run_<d>` | 表 1、图 1 |
| X-Translator | `ext/xt/<d>` | 表 1、图 1 |
| Hy-SimulMT 标准 / 短块模式 | `ext/hytts/hy-std-w4/<d>`、`ext/hytts/hy-sc-w4/<d>` | 表 1、图 1 |
| Qwen3-Omni 原生离线 | `ext/omni/run_<d>` | 表 1 |
| 计算重放（LA-2、LA-2+CV、ASC） | `v2rt/` | 附录计算表、RQ4 |
| 附录 B 的三个 drafter（原版、LM adapter、编码器 adapter） | `eval_outputs/mist_w3po_v1/{wave2_S1,wave14/eval_unist_wise05,wave17/eval_enc_wise05}` | 附录 B 表 |

实验目录里还有很多没有进入论文表图的分支（`P2*_NOGO`、`p3pf*`、`pv*`、`d3*`、`b1*`、`c1*`、`h20`–`h38` 等）。论文附录“Latency Anatomy”和“Development Log and Negative Results”用文字转述了其中一部分的结论和数字，没有对应的表或图。7.8 节给出这些条目各自对应的预登记编号、脚本和报告位置，但不展开逐步命令。

### 1.3 测试集

每个方向五个条件，论文所有主数字是五个条件的等权平均。

| 条件 | 语音来源 | 噪声 | 条数（en2zh / zh2en） |
|---|---|---|---|
| `realsi/clean` | RealSI 真实口译语音 | 无 | 346 / 431 |
| `realsi/noisy` | 同上 | 留出的 MUSAN 音乐、FSD50K 人群声和音效 | 346 / 431 |
| `obsi/clean` | OpenBroadcast-SI：CoVoST 2 测试语音拼成的 2–4 人广播式流，再切成单说话人窗口 | 无 | 585 / 678 |
| `obsi/id2` | 同一批语音 | 训练见过的噪声类型（留出片段） | 585 / 678 |
| `obsi/ood1` | 同一批语音 | 训练没见过的语料：FMA-small 纯音乐、DEMAND 拥挤环境、ESC-50 音效 | 585 / 678 |

实际参与打分的条目比上表少：打分时去掉一句 RealSI（`rsc__en2zh-02-health_003`）和一个与训练行重叠的 OBSI 窗口（`e031_0004`），主表再取所有系统都有输出的公共条目（见 8.4）。

---

## 2. clone 里有什么、没有什么

### 2.1 `.gitignore` 的效果

`.gitignore` 忽略了 `data/`、`checkpoints/`、`runs/`、`eval_outputs/`、`logs/`、`outputs/`、`third_party/*`（只保留一个与本文无关的子目录）、`pretrained_models`，以及所有 `*.pt`、`*.safetensors`、`*.npy`、`*.npz`、`*.parquet`、`*.wav`、`*.flac`、`*.log`。

规则 `data/` 不带前导斜杠，所以也匹配 `paper/*/data/`。`paper/sst_hsmm_iclr_v3/data/` 下现有的 21 个文件是强制加入（`git add -f`）的，已经被跟踪；以后往这个目录加新文件也必须用 `git add -f`。

### 2.2 clone 里有的

| 内容 | 位置 | 跟踪文件数 |
|---|---|---|
| 本论文的实验代码 | `experiments/sst_hsmm_v1/` | 482 |
| 上游代码：编码器 adapter、测试集、音色、Talker 推理 | `experiments/mist_w3po_v1/` | 953 |
| 音色滤波器、AbS 搜索、播放模拟器、底层打分 | `experiments/voice_onset_v1/` | 14 |
| Thinker 流式推理、Talker 推理与训练、UniST 清洗与对齐 | `experiments/uniss_qwen3_omni_v1/` | 207 |
| 外部基线的运行脚本 | `experiments/s2st_baselines_v1/`、`experiments/baselines_xtranslator_v1/`、`experiments/baselines_hysimulmt_v1/`、`experiments/baselines_hysimulmt_qwen3tts_v1/` | 54 / 15 / 7 / 6 |
| ASR 与 BLEU | `evaluation/asr_transcribe.py`、`evaluation/text_metrics.py` | — |
| 预登记、交接、结果报告 | `reports/sst_hsmm_v1/` | 78 |
| 论文源文件、生成的表、图、结果 JSON、PDF | `paper/sst_hsmm_iclr_v3/` | 67（共 27 MB） |

`paper/sst_hsmm_iclr_v3/` 被跟踪的 67 个文件是：`main.tex`、`main.pdf`、`math_commands.tex`、`references.bib`、4 个模板文件、`sections/` 9 个、`generated/` 12 个、`figures/` 10 个、`scripts/` 7 个、`data/` 21 个。其中 `data/comet.json.rows.jsonl` 有 24.2 MB，其余都小于 0.5 MB。`main.blg` 未跟踪，`main.log` 被 `*.log` 忽略，二者都是编译产物，不需要。

`eval_outputs/` 下只有 99 个文件被强制跟踪，与本论文有关的是 `eval_outputs/mist_w3po_v1/speech_laal_v1/analysis_20261112/laal_defs.py`（播放模拟器要导入它）、`eval_outputs/sst_hsmm_v1/edev/data/README.txt`，以及 `eval_outputs/mist_w3po_v1/test_robust/data/build.json`（测试条目的构建记录；它的存在会让 `test_data_build.py` 拒绝运行，见 A6）。`data/` 下被跟踪的 `data/open_voicecond_v1/{bench/HELDOUT_*.txt,bench/summary.json,ood_single_v1/*.json,realsi_noisy_v1/*.json}` 是测试集构建的记录，会被测试集数据包里的同名文件覆盖。

### 2.3 clone 里没有的：公开可得的部分

下表的“放置位置”是脚本里写死的路径。

**模型**

| 模型 | 公开来源 | 脚本期望的位置 | 引用它的文件 |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct（约 66 GB） | Hugging Face `Qwen/Qwen3-Omni-30B-A3B-Instruct`，修订 `26291f793822fb6be9555850f06dfe95f2d7e695`（仓库内没有记录下载命令；修订号读自作者下载目录的 `.cache/huggingface/download/*.metadata`，2026-12-20 按它下载的分片哈希与作者的相同，A3 合并出的第 1 个分片与作者的 `merged_enc_wise05` 逐字节相同） | `$R/pretrained_models/Qwen3-Omni-30B-A3B-Instruct` | `v2_mk_base.sh`、`si_thinker_stream.py` 等 |
| UniSS（含 BiCodec 和 GLM-4 语音 tokenizer） | Hugging Face `cmots/UniSS` | `$R/pretrained_models/UniSS`（BiCodec 在其下 `bicodec/`） | Talker 前端、`p3_search.py` |
| DeepFilterNet3 权重 | DeepFilterNet 官方发布（pip 包 `deepfilternet==0.5.6` 对应的 DeepFilterNet3 模型目录，含 `config.ini` 和 `checkpoints/`）：`https://github.com/Rikorose/DeepFilterNet/raw/v0.5.6/models/DeepFilterNet3.zip`（A2） | `$R/pretrained_models/DeepFilterNet3` | `wave15_enh_views.py`（`MODEL_DIR`） |
| Whisper-large-v3 | Hugging Face `openai/whisper-large-v3` | `HF_HOME` 缓存 | `evaluation/asr_transcribe.py` |
| Paraformer-zh | ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | ModelScope 缓存 | `evaluation/asr_transcribe.py` |
| wmt22-comet-da（连同 `xlm-roberta-large`） | Hugging Face `Unbabel/wmt22-comet-da` | `HF_HOME` 缓存 | `pf_comet_score.py` |
| TitaNet-large | Hugging Face `nvidia/speakerverification_en_titanet_large` | 写死的快照路径，见第 4 节 | `experiments/mist_w3po_v1/voicecond/idea1_spksim.py` |
| ECAPA2 | Hugging Face `Jenthe/ECAPA2` | 写死的快照路径，见第 4 节 | `experiments/mist_w3po_v1/voicecond/test_abs_ecapa2.py` |
| torchaudio SQUIM objective | torchaudio 自带的 `squim_objective_dns2020.pth` | `TORCH_HOME` 缓存 | `experiments/mist_w3po_v1/evaluation/game_muffle_analysis.py` |
| Qwen3-ASR-1.7B、Qwen3-ForcedAligner-0.6B | Hugging Face `Qwen/Qwen3-ASR-1.7B`；ForcedAligner 的 id 仓库内没有记录 | `$J/projects/multi_speaker_pipeline_share/multi_speaker_pipeline_share/model_weights/` | `data_clean/qwen3_asr_score.py`、`extract_meta.py`（只在 5.2 的上游数据处理里用） |
| OmniAlign | `https://github.com/MilkDargon/OmniAlign.git`，作者机器上的提交 `bf2687ef` | `$J/tools/OmniAlign/OmniAlign` | `data_clean/omni_align.py` |
| SeamlessStreaming 权重 | Hugging Face `facebook/seamless-streaming`，提交 `82746da73c2927b962e53ad2f723babf1ae0e0b5` | `$J/models/seamless-streaming/` | `experiments/s2st_baselines_v1/seamless/run_seamless.py`（`MODEL_DIR`） |
| X-Translator 的三个模型 | Hugging Face `Qwen/Qwen3-ASR-1.7B`（`7278e1e7`）、`NiuTrans/LMT-60-8B`（`c77b9bf3`）、`XRXRX/X-Voice`（`7f24fe77`，权重 CC-BY-NC-4.0）；另需 `charactr/vocos-mel-24khz`（`0feb3fdd`）和 ModelScope `iic/speech_campplus_sv_zh-cn_16k-common` | `$J/models/xtranslator/` | `experiments/baselines_xtranslator_v1/start_servers.sh`（`M=`） |
| Hy-SimulMT-30B-A3B | Hugging Face `tencent/Hy-SimulMT-30B-A3B`，树 `56c233df75bf09e386aa6282b01730b461afc83f` | `$J/models/Hy-SimulMT-30B-A3B`，另需一份按 SimulInfer 说明整理过的副本 `..._simulinfer0518` | `experiments/baselines_hysimulmt_v1/serve_hy.sh` |
| Qwen3-TTS-12Hz-0.6B-Base | Hugging Face `Qwen/Qwen3-TTS-12Hz-0.6B-Base`，修订 `5d83992436eae1d760afd27aff78a71d676296fc` | `$J/models/Qwen3-TTS-12Hz-0.6B-Base` | `experiments/baselines_hysimulmt_qwen3tts_v1/tts_worker.py`（`MODEL`） |

外部模型的 id 和修订号取自 `reports/s2st_baselines_v1/baselines_run_plan_*_v1.md`，没有对磁盘上的权重重新算过哈希。

**外部代码**

| 上游仓库 | 版本 | 脚本期望的位置 |
|---|---|---|
| `github.com/facebookresearch/seamless_communication` | 提交 `9a081e935c29c6b1e0e05bcbf3fcb623ad306524` | `$J/src_baselines/seamless_communication`，pip 安装进 `s2st_baselines` 环境 |
| `github.com/zhaoyx239/X-Translator` | 提交 `dc6a59a867bd20fc9bb7aa3b360256af8d89cc5c` | `$J/research_sources/baselines_20261112/X-Translator` |
| `github.com/sunnyxrxrx/X-Voice` | 提交 `817bcdd9f8173eb01c7d5c895858b1d93780d9d0` | `$J/research_sources/baselines_20261112/X-Voice` |
| espeak-ng（X-Voice 依赖） | 提交 `b0b605c8`，自行编译 | `xtranslator` 环境下的 `opt/espeak-ng` |
| `github.com/Tencent-Hunyuan/Hy-SimulMT`（SimulInfer 0.5.18） | 提交 `7efcb18c521a7025b37d4bc2230a1df8ade83950` | 安装进 `hysimulmt` 环境 |
| NeMo | `https://github.com/NVIDIA-NeMo/Speech.git`，提交 `d6b28a9d1e05fba0ae4e8bd3f1a0bbc6df2051a8`，可编辑安装 | `$J/softwares/NeMo-Speech` |

本论文的脚本不引用 `third_party/` 下的任何东西。

**数据集**

| 数据集 | 用途 | 公开来源 | 脚本期望的位置 |
|---|---|---|---|
| UniST（15 个 parquet 分片 `train-00000..00014`） | 全部训练数据、开发集 edev | Hugging Face 数据集 `cmots/UniST`（CC-BY-NC-4.0） | `$R/data/raw/UniST/` |
| CoVoST 2（validation 与 test，zh-CN↔en） | 开发集 cvdev、附录 B 的开发集、OBSI 测试语音 | CoVoST 2（`github.com/facebookresearch/covost`）。脚本读的是 parquet 布局 `s2tt/covost/hf/{en_zh-CN,zh-CN_en}/{validation,test}-*.parquet`；作者是从一份内部镜像包解出来的，仓库里没有公开下载脚本，Common Voice 版本号也没有记录。**路线 A、B 都不需要它**：OBSI 测试语音已切好放在 `test_dev_bench` 包的 `bench/src/` 里；cvdev 与附录 B (a)、(b) 的音频在 `dev_audio` 包里 | 测试：`$R/data/open_voicecond_v1/bench/covost_hf/`；验证：`$R/data/open_voicecond_v1/idea2/covost_train/` |
| RealSI | 测试集（只测试） | 论文引用 `cheng2024realsi`（arXiv:2407.21646）；CC BY 4.0，用它自己仓库 `github.com/byteresearchcla/RealSI` 里的下载脚本获取音频（本仓库里没有下载脚本）。**路线 A、B 都不需要单独下载**：切好的干净与加噪句子在 `test_dev_bench` 包的 `realsi_noisy_v1/` 里；只有想重跑 `realsi_noisy_build.py` 时才需要原始数据 | `$R/data/raw/realsi/RealSI_data/data/<d>/{json,wav}` |
| MUSAN | 训练噪声、id 噪声 | `https://www.openslr.org/resources/17/musan.tar.gz` | `$R/data/open_voicecond_v1/raw/musan` |
| FSD50K（eval 音频、标注、元数据） | 训练噪声、id 噪声 | `https://zenodo.org/records/4060432` | `$R/data/open_voicecond_v1/raw/fsd50k` |
| FMA-small（及 `fma_metadata.zip`） | ood 噪声 | `https://os.unil.cloud.switch.ch/fma/fma_small.zip` | `$R/data/open_voicecond_v1/raw_ood/fma` |
| DEMAND 16 kHz（PCAFETER、PRESTO、PSTATION、SPSQUARE、TMETRO） | ood 噪声 | `https://zenodo.org/records/1227121` | `$R/data/open_voicecond_v1/raw_ood/demand` |
| ESC-50 | ood 噪声（仅限非商业用途） | `https://github.com/karoldvl/ESC-50` | `$R/data/open_voicecond_v1/raw_ood/esc50` |
| LibriSpeech train-clean-100、AISHELL-1 | 音色滤波器和音色编码器的训练 | `openslr.org/resources/12`、`openslr.org/resources/33` | `$R/data/open_voicecond_v1/raw/` |

下载脚本（都被跟踪）：`experiments/mist_w3po_v1/scripts/voicecond_download.sh`（MUSAN、FSD50K、LibriSpeech、AISHELL-3）、`experiments/mist_w3po_v1/scripts/idea1_fetch_fsd50k_z01.sh`（FSD50K 的第二个分卷并合并）、`experiments/mist_w3po_v1/scripts/idea1_fetch_aishell1.sh`、`scripts/voicecond_bench_download_ood.sh`（FMA、DEMAND、ESC-50）。

这些噪声语料只有在从头构建测试集、开发集或训练加噪时才需要。测试与开发集里实际用到的背景片段已经切好放在 `test_dev_bench` 包的 `bench/bgsrc/`、`bench_dev/bgsrc/` 里；verifier 的训练加噪已经预先混好（`verifier_p4_premixed` 包）。

### 2.4 clone 里没有的：作者自训或自建的部分

下表最后一列是 2026-12-20 时的获取方式。“模型仓库”指 `happyjason/simul-s2st-checkpoints`，“数据包 X”指数据集仓库 `happyjason/simul-s2st-train-data` 里的包 X（2.5 节），“小文件”指随仓库提供的 `docs/reproduce/artifacts/sst_hsmm/`（12.4 节）。

| 产物 | 位置 | 大小 | 怎么来的 | 能否由读者重建 | 现在从哪里取得 |
|---|---|---|---|---|---|
| Talker T1c | `$R/eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss` | 3.5 GB | 在 UniSS 上多阶段微调（6.6 节） | 能：从公开 UniSS 按 R2 → T1b → T1c 三步重训（QABC 复现文档 6.1–6.3 节，约 4.1 小时 × 4 卡加 T1b 的 1,000 步） | 模型仓库 `shared/talker_t1c/`（含 `uniss/` 和 `added.pt`） |
| 音色编码器（内部名 V1） | `$R/eval_outputs/mist_w3po_v1/voicecond_idea1/m2/ctrl/encoder.pt` | 39.6 MB | 微调 BiCodec 的说话人编码器（6.6 节） | 不能：训练数据的混音强度取自非公开统计量 | 模型仓库 `sst_hsmm/voice_encoder/` |
| 音色滤波器（Kalman） | `$R/eval_outputs/voice_onset_v1/p1/train/model.pt` | 0.2 MB | `experiments/voice_onset_v1/p1_train.py`（6.6 节） | 可以只跑 `p1_train`：它的输入（TitaNet 嵌入）已经发布；更上游的训练音频用了非公开统计量 | 模型仓库 `sst_hsmm/voice_filter/`；输入在数据包 `sst_hsmm/voice_filter_data` |
| 抗噪编码器 adapter 及合并后的 Thinker | `$R/eval_outputs/mist_w3po_v1/wave17/{run_enc/adapters_final.pt, merged_enc_wise05/}` | adapter 21 MB；合并后只有 1 个分片与原版不同（5.0 GB） | 6.1 节 | adapter 不能重训（训练采样器读 `stats.json`）；合并可以 | 模型仓库 `sst_hsmm/enc_adapter/`，再用 6.1 节的合并命令 |
| LM adapter（附录 B 对照） | `$R/eval_outputs/mist_w3po_v1/wave14/run_unist/` | 53.6 MB | 6.1 节 | 同上 | 模型仓库 `sst_hsmm/lm_adapter/` |
| 支持度 verifier 的 LoRA | `$D0/v/lora/a1.0000/` | 53.5 MB | 6.2 节 | 可以（数据包 `sst_hsmm/verifier_data` + `sst_hsmm/verifier_p4_premixed`，加上合并后的 Thinker） | 模型仓库 `sst_hsmm/verifier_lora/` |
| 滤波器和其他估计器的参数 | `$D0/h9/params.json`、`$D0/h14/params.json`、`$D0/v2fit/m_*/params.json` | 每个 12–123 KB | 6.3、6.4 节 | 可以，CPU 上几分钟（输入是 rollout，数据包 `sst_hsmm/verifier_data` 里有作者的那一份） | 小文件 |
| 测试集构建参数 | `$R/data/open_voicecond_v1/bench/meta/stats.json` | 619 KB | `bench_build.py stats` 从非公开的电竞语音测量值和 AMI 训练集统计生成 | 不能：输入数据非公开 | **不发布**。读它的构建步骤的产物已经发布（5.3 节的表） |
| 建好的测试集与开发孪生 | `$R/data/open_voicecond_v1/{bench,bench_dev,ood_single_v1,realsi_noisy_v1}` | 13.87 GB（连同 `raw_ood/`） | 5.8 节 | 不能（要 `stats.json`） | 数据包 `sst_hsmm/test_dev_bench` |
| 测试条目、增强视角、基线 B 和依赖运行的输出 | `$T` | 108 GB（含 wav） | 5.8 节第 4–6 步、7.1 节 | 可以：条目由 `test_data_build.py` 从上一行重建；其余要跑 7.1 节的四个运行 | 打分要读的部分（条目、B 与 N 的输出和指标，含 wav）在数据包 `sst_hsmm/test_robust_scoring`；增强视角 `$T/views` 不在任何包里，要在 CPU 上重算（A7 后的“替代做法”）；或者按 A6、A7 全部重建 |
| cvdev 与附录 B 开发集 (a) 的音频 | `$R/eval_outputs/mist_w3po_v1/wave1_K2K3K5/data/`（`audio/` 下 clean、noisy、gap、bgonly、bgunder 五种 wav 与 `post.npy` 各 600 个，另有 `clips/`、`sep/`、`k7src/`、`manifest.jsonl`、`sel_<d>.jsonl`） | 连同 (b) 共 8,471 个文件，1.45 GB | `wave1_data.py select/mix`（5.7 节） | 不能：加噪版本按 `stats.json` 的 BVR 混音 | 数据包 `sst_hsmm/dev_audio` |
| 附录 B 开发集 (b) 的切片音频 | `$R/eval_outputs/mist_w3po_v1/wave2_S1/data/audio/`（2,086 个）与 `{items,meta}_<d>.jsonl` | 见上一行 | `wave2_s1_prep.py`（5.7 节） | (b) 部分是从 `bench_dev`（已发布）按参考时间切出来的；脚本同时读 (a) 的 `manifest.jsonl` 和音频，现在两者都已发布 | 数据包 `sst_hsmm/dev_audio`；条目清单也在小文件里 |
| 作者的测试与分析输出：30 个 `p3v2*` 和 `p3hk`、`p3hk2`、`p3h8`、`p3x` 测试目录的非音频文件，外部系统的 `per_item.jsonl`，`v2fit/{cf,cfb}`、`seqs*.pkl`，pfb0 的开发运行 | `$D0/p3v2*/`、`$D0/{p3hk,p3hk2,p3h8,p3x}/`、`$D0/ext/`、`$D0/v2fit/`、`$D0/pfb0/dev/` | 解压后 2.85 GB + 0.36 GB + 0.75 GB | 7.3–7.6、6.5、8.6 节 | 要 GPU 解码才能重跑；路线 C 直接用 | 数据包 `sst_hsmm/v2_test_outputs`、`sst_hsmm/hk_test_outputs`、`sst_hsmm/analysis_inputs`（只用于路线 C） |

### 2.5 权重与数据的下载（Hugging Face）

作者自训的模型在模型仓库 `happyjason/simul-s2st-checkpoints`；三篇论文的训练数据（以及不能从公开来源重建的测试集）在数据集仓库 `happyjason/simul-s2st-train-data`；MIST 用到的 AMI 中文数据在 `happyjason/simul-s2st-ami-zh`（本论文不用）。这些仓库目前是 private，公开后用下面的命令下载（公开前需要作者授权的账号）。两个仓库首页的 README（源文件是本仓库的 `scripts/hf/README_checkpoints.md`、`scripts/hf/README_train_data.md`）列出了每个目录或包对应的内容和它在本仓库里应放的路径。

```bash
pip install -U "huggingface_hub>=0.36"
hf download happyjason/simul-s2st-checkpoints --local-dir $J/hf_ckpt --include "shared/*" "sst_hsmm/*"
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir $J/hf_data --include "sst_hsmm/*" "shared/stage_a_source_subset*"
# 这一行会下载 11 个 sst_hsmm/* 包和 shared/stage_a_source_subset（下载量约 148 GB，三个 .tar.zst 按压缩后计）；各路线实际要哪些包、解进哪份 clone，见“复现路线”的 A5、B1、C1
```

**模型仓库里与本论文有关的目录**（放置命令见“复现路线”的 A1）：

| 模型仓库里的目录 | 放回本仓库的路径 |
|---|---|
| `shared/talker_t1c/`（`uniss/`、`added.pt`） | `eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/` |
| `sst_hsmm/voice_encoder/encoder.pt` | `eval_outputs/mist_w3po_v1/voicecond_idea1/m2/ctrl/encoder.pt` |
| `sst_hsmm/voice_filter/model.pt` | `eval_outputs/voice_onset_v1/p1/train/model.pt` |
| `sst_hsmm/enc_adapter/run_enc/{adapters_final.pt,.json}`、`sst_hsmm/enc_adapter/run_enc_wise05/adapters_final.json` | `eval_outputs/mist_w3po_v1/wave17/run_enc/`、`.../wave17/run_enc_wise05/`（后者还要放一份 `run_enc/adapters_final.pt` 的硬链接或副本，A1） |
| `sst_hsmm/lm_adapter/run_unist/` | `eval_outputs/mist_w3po_v1/wave14/run_unist/` |
| `sst_hsmm/verifier_lora/a1.0000/` | `eval_outputs/sst_hsmm_v1/v/lora/a1.0000/`（`adapter_config.json` 里的 `base_model_name_or_path` 是作者机器上的绝对路径，只是记录） |

合并后的 66 GB Thinker 没有上传，按 6.1 节（或 A3）的合并命令用 adapter 和公开的 Qwen3-Omni 重建。

**数据集仓库**（2026-12-20 上传完成并核对，2026-12-21 补包后：88 个文件，211.84 GB）：每个包是若干个不超过 10 GB 的分片，音频包是 tar 分片 `<包名>-NNNNN.tar`，文本为主的包是 zstd 压缩的 `<包名>-NNNNN.tar.zst`；另有 `<包名>.index.tsv`（列 `path`、`shard`、`size`）列出每个成员、所在分片和大小。成员按本仓库根目录的相对路径存放，在仓库根目录解包即可放回原位：`.tar` 用 `tar -xf`，`.tar.zst` 用 `zstd -dc <分片> | tar -xf -`（出处：`scripts/hf/README_train_data.md`）。**不要对本论文的目录一把全解**：`test_robust_scoring`、`v2_test_outputs`、`hk_test_outputs`、`analysis_inputs` 是作者的运行输出，会挡住路线 A、B 的编排脚本（“复现路线”开头的表）。行文件和条目文件里写的是作者机器上的绝对路径（`/opt/dlami/nvme/jasonleeeli/projects/UniSS/...`），仓库 clone 在同一路径时直接可用，否则要按“复现路线”B1 的 `sed` 改写。与本论文有关的包和用途见“复现路线”B1 的表。

---

## 3. 环境与硬件

### 3.1 硬件

作者的全部运行在一台机器上完成：8 张 NVIDIA H200（每张 143,771 MiB 显存），驱动 595.91.07（CUDA 13.2），2 颗 Xeon Platinum 8488C（192 个逻辑核），1,999 GiB 内存，Amazon Linux 2023。

显存需求决定了最低配置。一个在线 Thinker 进程用 `--gpu-mem 0.6` 启动（约占一张 H200 的 60%，即 86 GB 左右）；verifier 训练每张卡加载一份完整的 30B 模型；编码器 adapter 训练每张卡占约 82 GiB。显存明显小于这些数字的卡跑不了这些步骤的原始配置。卡数少于 8 张时，把分片数和卡池（`POOL_CARDS`）改小即可，只影响总时长。

### 3.2 各环境

**完整的环境锁定清单（2026-12-21 补）**：13 个环境的完整 `pip freeze`、conda 显式清单（地址和 md5 已验证可下载）、venv 的叠加关系，以及作者机器的驱动和 CUDA 版本，都在 `docs/reproduce/envs/`，重建命令见那里的 README。所有公开模型的确切 revision 在 `docs/reproduce/envs/public_models.tsv`（已逐个向 HF 确认仍可下载）；不在 HF 上的 Paraformer、CAM++、AutoPCP 已镜像到 checkpoints 仓库的 `public_mirror/`。下表只列核心包。

仓库里**没有**这些环境的安装脚本或锁定文件，下表的版本是从作者机器上的环境里读出来的。根目录的 `requirements.txt` 是上游 UniSS 推理用的，和这里的任何环境都不对应；`experiments/evaluation/uniss_full198_phase2_phase3/requirements-evaluation.txt` 与 `uniss-eval` 大体一致，可以作为起点。全部环境都是 CPython 3.12.13。

| 环境（脚本里的变量） | 作者机器上的路径 | 类型 | 关键包版本 | 用在哪里 |
|---|---|---|---|---|
| `uniss-eval`（`PYE`） | `$J/conda_envs/uniss-eval` | conda | torch 2.6.0、transformers 4.53.1、funasr 1.3.29、modelscope 1.38.1、sacrebleu 2.5.1、opencc-python-reimplemented 0.1.7、numpy 2.2.6 | ASR 转写、BLEU、`pf_analyze` |
| `qwen3omni`（`PYQ`） | `$J/conda_envs/qwen3omni` | 以 `uniss-eval` 为底、开了 system-site-packages 的 venv | transformers 5.19.0、tokenizers 0.23.3、huggingface_hub 2.2.0，其余继承 `uniss-eval` | 两个 adapter 的训练与合并、数据构建、滤波器拟合、打分、bootstrap |
| `vllm_omni_030`（`PYV`） | `$J/venvs/vllm_omni_030` | uv venv | torch 2.13.0+cu132、vllm 0.30.0、vllm-omni 0.30.0（未打本地补丁）、transformers 5.14.1、peft 0.21.2、xgrammar 0.2.8 | 所有 Thinker 解码、Talker 推理、Qwen3-Omni 原生基线 |
| `nemo_diar`（`PYN`） | `$J/venvs/nemo_diar` | venv | torch 2.11.0+cu128、nemo-toolkit 3.1.0（NeMo-Speech 提交 `d6b28a9d` 的可编辑安装）、transformers 5.21.0 | TitaNet 嵌入、音色滤波器、AbS 音色搜索、说话人相似度 |
| `comet` | `$J/venvs/comet` | venv | unbabel-comet 2.2.7、torch 2.15.0 | COMET |
| `xtranslator`（`PYX`） | `$J/venvs/xtranslator` | venv | deepfilternet 0.5.6、torch 2.9.1、vllm 0.14.0、matplotlib 3.11.2 | DeepFilterNet3 增强视角、X-Translator 基线 |
| `s2st_baselines`（`PYS`） | `$J/venvs/s2st_baselines` | venv，Python 3.11 | torch 2.2.2、fairseq2 0.2.1、simuleval 1.1.4 | SeamlessStreaming 基线。这是唯一有安装脚本的环境：`experiments/s2st_baselines_v1/seamless/install_env.sh` |
| `hysimulmt` | `$J/venvs/hysimulmt` | venv | vllm 0.31.0、SimulInfer 0.5.18 | Hy-SimulMT 基线的服务端与驱动 |
| `tts_schemes` | `$J/venvs/tts_schemes` | venv | qwen_tts 0.1.1 | Hy-SimulMT 文本输出的语音合成 |
| `align_omni_v1` | `$J/venvs/align_omni_v1` | venv | 未读取 | 只在 5.2 节上游数据的 OmniAlign 步骤里用 |

`comet`、`xtranslator`、`hysimulmt` 三个环境在作者当前的机器上已经不在本地盘，只在备份里。

**建 `xtranslator` 环境时要注意 DeepFilterNet 的原生库。** `deepfilternet==0.5.6` 依赖 `DeepFilterLib==0.5.6`（Rust 扩展 `libdf`），PyPI 上没有它的 CPython 3.12 轮子（2026-12-20 实测 `pip install deepfilterlib==0.5.6` 在 Python 3.12 上要从源码构建，没有 Rust 工具链时以 `metadata-generation-failed` 失败）。作者备份里的 `xtranslator` 环境用的是本地构建的轮子（`DeepFilterLib-0.5.6.dist-info/WHEEL`：`Generator: maturin (0.11.5)`，`Tag: cp312-cp312-linux_x86_64`），所以要先装 Rust 工具链和 maturin，再 `pip install deepfilterlib==0.5.6 deepfilternet==0.5.6`（或者用 DeepFilterNet 源码仓库 v0.5.6 的 `pyDF` 目录 `maturin build --release`）。增强视角只用到 `df.enhance` 和 `df.io.resample`：`wave15_enh_views.py` 自己给 `torchaudio.backend.common` 打了桩，所以 torch / torchaudio 的版本不必是 2.9.1；2026-12-20 用 torch 2.6.0 + 同样的 `libdf` 重算了测试集、e1、edev、cvdev 的增强视角，下游结果见“复现路线”A8 后的核对。

`lib.sh` 给 vLLM 进程设的环境变量（数组 `VENV`）需要原样保留，否则引擎在启动时找不到 `ninja` 而失败：

```bash
# 出处：experiments/sst_hsmm_v1/lib.sh
env PATH=$J/venvs/vllm_omni_030/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 \
    VLLM_CACHE_ROOT=$J/cache/vllm_omni_030 PYTHONPATH=. OMP_NUM_THREADS=8 \
    PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=$J/cache/huggingface
```

论文的制表脚本 `paper/sst_hsmm_iclr_v3/scripts/tables_v2.py`、`tables_v3.py` 只需要标准库加 matplotlib，任何装了 matplotlib 的 Python 3 都可以。作者运行它们时用的是哪个环境没有可靠记录（见第 12 节）。

论文 PDF 用 Tectonic 0.15.0 编译（单个静态可执行文件，首次运行联网下载 TeX 宏包）。

### 3.3 耗时（取自作者的日志，8 张 H200）

| 步骤 | 墙钟时间 | 证据 |
|---|---|---|
| 编码器 adapter 训练，2,300 步 | 约 2.5 小时，2 张卡 | `logs/mist_w3po_v1/wave17/w17_enc.log` |
| verifier 训练，1,000 步 | 约 57 分钟，8 张卡 | `$L/t_orch.log` |
| h1 rollout（两个方向各 3,000 句） | 约 12 分钟，8 张卡 | `$L/h1_orch.log` |
| 增强视角（3,000 句，CPU） | 约 139 秒 | `$L/e1/views_<d>.log` |
| 滤波器或其他估计器拟合 | 每个几分钟，CPU | `$L/v2fit/` |
| 基线 B（Thinker + Talker + 打分） | 约 53 分钟，2 张卡 | `logs/mist_w3po_v1/test_robust/B_orch.log` |
| 一个系统的测试流水线 | 约 2.3 小时（当时 3–5 条流水线共用 8 张卡） | `$L/p3v2cf_report.log` |
| 7.5 节两个队列里全部系统的开发与测试 | 约 10 小时 | `$L/v2_queue.log`、`$L/v2q/` |
| X-Translator 基线 | 约 3 小时 14 分钟，1 张卡 | `$L/ext_xt.log` |
| 计算重放 | 约 31 分钟 | `$L/v2_rt.log` |

---

## 4. 写死的绝对路径

仓库里凡是和本论文有关的目录都大量出现 `$J` 的字面值（见 0.1 节）。各目录里含这个前缀的被跟踪文件数：

| 目录 | 文件数 | 出现次数 |
|---|---|---|
| `experiments/sst_hsmm_v1/` | 276 | 618 |
| `experiments/mist_w3po_v1/` | 390 | 1,014 |
| `experiments/uniss_qwen3_omni_v1/` | 49 | 128 |
| `experiments/s2st_baselines_v1/` | 32 | 68 |
| `experiments/baselines_xtranslator_v1/` | 15 | 24 |
| `experiments/baselines_hysimulmt_v1/` | 4 | 13 |
| `experiments/baselines_hysimulmt_qwen3tts_v1/` | 3 | 7 |
| `experiments/voice_onset_v1/` | 3 | 21 |
| `reports/uniss_si_v4/`（其中的 `speech_only.py` 被流水线调用） | 52 | 635 |
| `paper/sst_hsmm_iclr_v3/scripts/` | 2 | 4 |

**最省事的做法**是在新机器上建同名目录或符号链接，让 `$J` 的字面路径指向自己的工作根目录，然后把仓库 clone 到 `$J/projects/UniSS`，把环境建在第 3 节列出的路径上。这样不用改任何脚本。

如果不想这样做，需要改的地方分五类：

| 类别 | 例子 | 位置 |
|---|---|---|
| 仓库根目录 | 每个编排脚本开头的 `cd <$J 的字面值>/projects/UniSS`；`wave15_enh_views.py` 里的 `REPO` | 所有 `*.sh`；少数 `.py` |
| 解释器 | `PYV`、`PYE`、`PYQ`、`PYN`、`PYX`、`PYS` | `experiments/sst_hsmm_v1/lib.sh` 以及每个自带一份定义的脚本 |
| 缓存 | `HF_HOME=$J/cache/huggingface`、`VLLM_CACHE_ROOT=$J/cache/vllm_omni_030` | `lib.sh` 的 `VENV` 数组等 |
| 模型快照的绝对路径 | TitaNet：`$J/cache/hf_v6/models--nvidia--speakerverification_en_titanet_large/snapshots/0dc382f40121a5fbd34db10a2bb04d826c2be6a8/speakerverification_en_titanet_large.nemo`；ECAPA2：`$J/cache/huggingface/hub/models--Jenthe--ECAPA2/snapshots/207cb6d137c671a12ba820ebec3b719549b06c0f/ecapa2.pt`；SQUIM：`$J/cache/torch/hub/checkpoints/squim_objective_dns2020.pth` | `experiments/mist_w3po_v1/voicecond/idea1_spksim.py:16`、`test_abs_ecapa2.py:19`、`experiments/mist_w3po_v1/evaluation/game_muffle_analysis.py:31` |
| 写进数据文件里的路径 | 条目文件 `items_<d>.jsonl` 的音频字段是绝对路径 | 所有由构建脚本写出的 `items_*.jsonl`、`jobs.jsonl`。换了根目录就必须重新构建，或者对这些文件做一次全局替换 |

另有两处和作者机器绑定、在别处应当删掉或忽略的逻辑：

- `experiments/sst_hsmm_v1/lib.sh` 的 `launch` 会在启动前停掉占位任务，并有一个写死的保护名单 `PROTECT=" 2726951 52045 1222453 $$ "`。这些 PID 在别的机器上没有意义。
- 测试流水线要求目录 `$R/.tmp/b_abs_pyshim/einx/__init__.py` 存在，否则拒绝启动。这个目录里是两个手工建的符号链接（`einx`、`frozendict`），指向 `vllm_omni_030` 环境 site-packages 里的同名包，作用是让 `nemo_diar` 环境里运行的 AbS 搜索能导入这两个包。它不在 git 里，需要自己建；或者直接把 `einx` 和 `frozendict` 装进 `nemo_diar` 环境，再建一个空壳目录满足检查。

---

## 5. 数据

本节按依赖顺序列出每个数据产物：谁生成它、读什么、写到哪里。所有构建脚本都拒绝覆盖已有输出，随机性一律来自字符串种子的哈希（例如 `sha1("20261122|hsmm|<d>|<id>")`），所以同样的输入会得到同样的输出。

### 5.1 下载原始数据

```bash
# 出处：experiments/mist_w3po_v1/scripts/voicecond_download.sh 的用法说明
# 下载 MUSAN、FSD50K eval、LibriSpeech、AISHELL-3 到 data/open_voicecond_v1/raw/
DRY_RUN=1 bash experiments/mist_w3po_v1/scripts/voicecond_download.sh   # 先看它要下载什么
NPAR=8 bash experiments/mist_w3po_v1/scripts/voicecond_download.sh

# FSD50K eval 音频的第二个分卷，以及 AISHELL-1
bash experiments/mist_w3po_v1/scripts/idea1_fetch_fsd50k_z01.sh
bash experiments/mist_w3po_v1/scripts/idea1_fetch_aishell1.sh

# 测试集 ood 条件的三个噪声语料：FMA-small、DEMAND、ESC-50 -> data/open_voicecond_v1/raw_ood/
bash scripts/voicecond_bench_download_ood.sh
```

UniST、CoVoST 2、RealSI 没有下载脚本，按 2.3 节的位置手工放置。

### 5.2 UniST 读写时间标注（上游项目的产物）

verifier 的训练标签（“每个译文词最早在第几秒有源语音支持”）和编码器 adapter 的训练行都来自一份更早建好的数据：`data/unist_simul_v1`（1,074,450 行）和它的质量筛选索引 `data/unist_simul_train_v2`（780,997 行）。它们由 `experiments/uniss_qwen3_omni_v1/data_clean/` 下的脚本生成，方法写在 `data/unist_simul_v1/README.md`（该文件在被忽略的 `data/` 下，不在 git 里）：

1. 取 UniST 15 个分片各前 10 万行，共 150 万行。用 BiCodec 把目标语音 token 解码成波形，用 Qwen3-ForcedAligner 得到两侧的词级时间。这一步是上游的 stage A：`scripts/simul_uniss_subsecond_v1/prepare_stage_a_pilot.sh --formal`，配置 `configs/experiments/simul_uniss_subsecond_v1/stage_ab.env`，输出在 `data/processed/simul_uniss_subsecond_v1/pilot_15shard/stage_a_source/parts/`。
2. 用 Qwen3-ASR-1.7B 转写两侧，保留目标语音确实说出了译文（CER/WER ≤ 5%）、源语音与 UniST 文本一致（错误率 ≤ 5%）的行。
3. 用 OmniAlign 求源词与目标词的对齐，用 Thinker 求每个目标词在各个源前缀下的对数概率。
4. 按 hybrid 规则给每个目标词定支持时间：最早的那个源前缀，使得该词的对数概率此后一直保持在最终值的 log 2 以内，并且不早于它的强对齐源词（置信度 ≥ 0.9）被听到的时刻。

各脚本文件头给出的用法如下。**这些只是用法示例；作者实际运行时的参数、分片方式和先后顺序没有留在任何编排脚本或日志里**（见第 12 节）。

```bash
# 出处：experiments/uniss_qwen3_omni_v1/data_clean/ 下各脚本的文件头
python extract_meta.py --out data/unist_clean_v1/meta [--jobs 30]
python -m experiments.uniss_qwen3_omni_v1.data_clean.qwen3_asr_score \
    --items items.parquet --output out_dir --shard 0 --num-shards 8
python score_rows.py --meta data/unist_clean_v1/meta --asr data/unist_clean_v1/asr \
    --out data/unist_clean_v1/scores.parquet [--keys pilot_rows.parquet]
python build_clean_index.py --scores data/unist_clean_v1/scores.parquet \
    --out data/unist_clean_v1/audio_index_clean_v1
python omni_align.py --meta data/unist_clean_v1/meta --keys keys.parquet --out links.parquet
python prefix_bounds.py --meta data/unist_clean_v1/meta --keys keys.parquet --out bounds.parquet
python -m experiments.uniss_qwen3_omni_v1.data_clean.context_align \
    --meta data/unist_clean_v1/meta --keys keys.parquet --out out.parquet [--shard i --num-shards n]
# timing_rules.py 计算四种规则（omni、argmax、suff、hybrid）的支持时间；simul_segments.py 切分片段
python write_simul_dataset.py --rule hybrid --segments seg.parquet --supports sup.parquet \
    --omni data/unist_clean_v1/omni_links_v1 [--ctx ctx_dir] --out data/unist_simul_v1
# build_si_train_index.py 生成质量筛选索引；本论文读的是 data/unist_simul_train_v2/keys.txt
```

需要注意，这份数据里的源语音是由 BiCodec token 重新合成的波形，不是原始录音。

### 5.3 噪声池与背景人声比（BVR）统计量

训练和测试的加噪都用同一套工具（`experiments/mist_w3po_v1/voicecond/bench_build.py` 里的 `bg_schedule`、`render_bg`、`mix`）。背景相对语音的强度记作 BVR（background-to-voice ratio，单位 dB）。

**留出规则。** 对每个 MUSAN music/noise 文件和每个 FSD50K eval 片段，`sha1("OpenBroadcast-SI-v1|" + 路径) % 1000 < 150` 的归测试（约 15%），其余可用于训练和开发。论文里说的 MUSAN 与 FSD50K 的“training splits”指的就是这个项目自己划出的非留出部分；FSD50K 用的始终是官方 **eval** 子集的音频。

```bash
# 出处：experiments/mist_w3po_v1/voicecond/bench_build.py 文件头
python -m experiments.mist_w3po_v1.voicecond.bench_build heldout --part fsd50k
python -m experiments.mist_w3po_v1.voicecond.bench_build heldout --part musan
# 写出 data/open_voicecond_v1/bench/HELDOUT_BACKGROUNDS.txt 和 HELDOUT_BACKGROUNDS_MUSAN.txt

# 出处：experiments/mist_w3po_v1/voicecond/idea2_index_sources.py 文件头
python -m experiments.mist_w3po_v1.voicecond.idea2_index_sources backgrounds
# 写出 data/open_voicecond_v1/idea2/index/backgrounds.jsonl（训练/开发可用的背景清单，带 split 字段）
```

**BVR 统计量。** `bench_build.py stats` 写出 `data/open_voicecond_v1/bench/meta/stats.json`。它包含两样东西：从 AMI 训练集（`data/ami_multispk_si_v1`）统计出的话轮时长、停顿和换人间隔；以及 444 个 BVR 值，取自作者另一个项目里对电竞直播语音的测量（`eval_outputs/mist_w3po_v1/game_muffle_v1/game_*.jsonl` 的 `prompt.bvr_db` 字段）。后者是**非公开数据**，所以这个文件不能由读者重建。它被下列步骤读取：

| 读取者 | 用途 |
|---|---|
| `bench_build.py plan`、`realsi_noisy_build.py` | 测试集每条音频的 BVR 目标值 |
| `bench_dev_build.py` | 开发集的 BVR；它写出的 60 个值又被 `experiments/sst_hsmm_v1/mix.py` 读取 |
| `wave1_data.bvr_values()` → `wave17_enc_train.py` | 编码器 adapter 训练时的 BVR |

也就是说，论文所有加噪（训练、开发、测试）的强度分布都源自这 444 个值。论文正文把它表述为取自“an open development benchmark”，这一点见第 12 节的说明。

**`stats.json` 不发布时，各步骤怎么办。** 作者决定不发布这个文件。下表列出直接或间接读它的每一步，以及发布物能否让读者跳过：

| 步骤 | 读法 | 产物 | 能否跳过 |
|---|---|---|---|
| `bench_build.py plan`、`mix`（OBSI 测试集，5.8 节第 1 步） | 直接 | `data/open_voicecond_v1/bench/` | 能：数据包 `sst_hsmm/test_dev_bench` |
| `realsi_noisy_build.py`（5.8 节第 2 步） | 直接 | `data/open_voicecond_v1/realsi_noisy_v1/` | 能：同上 |
| `ood_single_build.py`（5.8 节第 3 步） | 间接（切的是上面的混音） | `data/open_voicecond_v1/ood_single_v1/` | 能：同上（含 OOD-3，所以也不需要 AliMeeting / AMI） |
| `bench_dev_build.py`（开发孪生，5.7 节 (b)） | 直接 | `data/open_voicecond_v1/bench_dev/` | 能：同上 |
| `risk_prep.py` → `mix.py`（verifier 训练混音，5.5 节） | 间接（读开发孪生里的 60 个 BVR） | `$D0/p4/` | 能：数据包 `sst_hsmm/verifier_p4_premixed`。`bench_dev` 也已发布，所以 `risk_prep` 本身也能重跑，但还需要 `backgrounds.jsonl` 指向的 `data/open_voicecond_v1/idea2/src/` 背景文件布局（没有发布，要从 MUSAN / FSD50K 自己整理） |
| `wave17_enc_train.py`、`wave14_train.py`（两个 adapter 的训练，6.1 节） | 直接（`wave1_data.bvr_values()`，每一步在线混音） | adapter 权重 | 不能重训；用模型仓库里的权重 |
| `wave1_data.py mix`（cvdev 与附录 B (a) 的加噪版本，5.7 节） | 直接 | `eval_outputs/mist_w3po_v1/wave1_K2K3K5/data/audio/` | 能：产物在数据包 `sst_hsmm/dev_audio` 里（加噪版本本身仍不能由读者重建） |
| `idea1_build_train.py` 等（音色编码器与音色滤波器的训练音频，6.6 节） | 用电竞数据的五分位数分档 | `data/open_voicecond_v1/idea1/` | 音色编码器不能重训（用发布权重）；音色滤波器可以从已发布的嵌入（`p1/emb`）开始重训 |

### 5.4 编码器 adapter 的训练行

```bash
# 出处：experiments/mist_w3po_v1/voicecond/wave14_data.py 文件头
<uniss-eval python> -I experiments/mist_w3po_v1/voicecond/wave14_data.py --procs 96
```

输入：`data/unist_simul_v1`、`data/unist_simul_train_v2`、5.2 节 stage A 的音频。输出：`eval_outputs/mist_w3po_v1/wave14/data/{rows_<d>.jsonl, clips/, stats.json}`，en2zh 103,236 行，zh2en 105,253 行。

脚本排除两类行：`crc32(id) % 50 == 0` 的（留给开发集）；源文本与任何评测或测试来源重合的。为了做第二项排除，脚本启动时会断言每一类评测来源的目录都存在，其中包括非公开的电竞数据和 AMI 派生数据。没有这些目录的读者需要改 `wave14_data.py` 里 `harvest` 的来源清单才能运行，得到的行集合会和作者的略有不同。

**发布物：** 作者的输出整个目录在数据包 `sst_hsmm/wave14_data` 里（208,492 个文件，39.45 GB；行里的 `audio` 是相对路径，指向同一目录的 `clips/`），所以这一步不必重跑。

### 5.5 verifier 的训练数据

```bash
# 出处：experiments/sst_hsmm_v1/data.py 文件头
PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.data --procs 96
```

输入：`data/unist_simul_v1`（hybrid 支持时间）、`data/unist_simul_train_v2/keys.txt`、wave17 合并模型的 tokenizer。输出：`$D0/data/{train,heldout,items,meta}_<d>.jsonl`、`$D0/data/heldout_wav/`、`$D0/data/stats.json`。

选行规则：源语音 3–15 秒，在质量索引内，不与任何评测或测试来源的文本重合（复用 `wave14_data.harvest`）。每个方向的训练集是 `crc32(id) % 50 != 0` 的行里按 `sha1("20261122|hsmm|<d>|<id>")` 排序的前 20,000 行；留出集是 `crc32(id) % 50 == 0` 的行里的前 1,000 行，每行写出干净和加噪两份 16 kHz 音频。每一行记录参考译文的 Thinker token，以及每个 token 最早在第几个 1 秒读入之后才有支持。

```bash
# 出处：experiments/sst_hsmm_v1/risk_prep.py 文件头
OMP_NUM_THREADS=1 PYTHONPATH=. <qwen3omni python> -m experiments.sst_hsmm_v1.risk_prep \
    --out eval_outputs/sst_hsmm_v1/p4
```

这一步为训练的 1,000 步 × 每步 16 个槽位预先抽好样本并混好音：第 `s` 步第 `j` 槽的方向是 `("en2zh","zh2en")[j % 2]`，行号由 `sha1("20261123|risk|row|s|j")` 决定，混音由 `sha1("20261123|risk|mix|s|j")` 决定。输出 `$D0/p4/samples.jsonl`（16,000 行）、`$D0/p4/audio/<d>/s<s>_j<j>.wav`、`$D0/p4/items_<d>_<k>.jsonl`。

**发布物：** `$D0/data/`（含 `heldout_wav/`）在数据包 `sst_hsmm/verifier_data` 里，`$D0/p4/` 在数据包 `sst_hsmm/verifier_p4_premixed` 里（`samples.jsonl` 的 `wav` 是相对路径；`items_<d>_<k>.jsonl` 是绝对路径），两步都不必重跑。要重跑 `data.py`，需要数据包 `qabc/unist_talker_index`（含 `data/unist_simul_v1`、`data/unist_simul_train_v2`）和 `shared/stage_a_source_subset`，以及上面说的排除清单问题；要重跑 `risk_prep.py`，见 5.3 节表里的说明。

混音规则在 `experiments/sst_hsmm_v1/mix.py`：一半概率保持干净；否则在音乐、人群声、音效三种环境里等概率选一种，背景取自 5.3 节的训练池，BVR 取 `data/open_voicecond_v1/bench_dev/*/*/meetings.json` 里 60 个 `bvr_db` 值的一个分位数，分位点服从 U(0.05, 0.95)。因此这一步之前要先建好 5.7 节的开发集 (b)。

### 5.6 滤波器的 rollout 语料

滤波器在 3,000 句/方向的训练音频上拟合。条目文件 `$D0/e1/data/items_<d>.jsonl` 指向 5.5 节 `p4/audio` 下的前 6,000 个混音（每个方向 3,000 句）。**这两个文件是手工生成的，仓库里没有生成它们的脚本**（见第 12 节）。它们指向的句子同时也是 verifier 的训练样本。

增强视角（DeepFilterNet3 处理后的音频按 1 秒读入点切好的缓存）由下面的命令生成。命令的形式取自 `experiments/mist_w3po_v1/voicecond/test_orch.sh` 里对同一脚本的调用；e1 这一次的原始命令行没有留存，下面是按日志（3,000 条、17,761 个读入点、138.8 秒）重建的：

```bash
# 重建。脚本：experiments/mist_w3po_v1/voicecond/wave15_enh_views.py；调用形式出处：test_orch.sh
for d in en2zh zh2en; do
  env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
      S1_DATA=eval_outputs/sst_hsmm_v1/e1/data \
      $J/venvs/xtranslator/bin/python -I experiments/mist_w3po_v1/voicecond/wave15_enh_views.py \
      --direction $d --out eval_outputs/sst_hsmm_v1/e1/views/$d --workers 24
done
```

环境变量 `S1_DATA` 指定条目文件所在目录；`wave15_enh_views.py` 里的 `REPO` 和 `MODEL_DIR=pretrained_models/DeepFilterNet3` 是写死的。

**发布物：** `$D0/e1/data/items_<d>.jsonl` 在随仓库的小文件里（12.4 节）；增强视角没有发布（每套几 GB，可以在 CPU 上重算），要按上面的命令重建。数据包 `sst_hsmm/verifier_data` 里的 `h1/run/data/items_<d>_<k>.jsonl` 就是这两个文件切成的 4 个分片。

### 5.7 开发集

论文用到三套开发数据，全部来自训练侧或验证侧的语音，不含任何测试语音。

| 名称 | 内容 | 条数 | 生成方式 | 用途 |
|---|---|---|---|---|
| 附录 B 的 (a) | CoVoST 2 验证集句子，每句一份干净、一份加噪 | 每方向 300 句 × 2 | `wave1_data.py select`、`wave1_data.py mix` → `eval_outputs/mist_w3po_v1/wave1_K2K3K5/data` | 附录 B 表的 (a) 列；cvdev 的来源 |
| 附录 B 的 (b)，即 OBSI 的开发孪生 | CoVoST 2 验证集语音按测试集同样的配方拼成广播式流，再切成单说话人片段 | 见 `bench_dev/` | `bench_dev_build.py`（步骤与 `bench_build.py` 相同） → `data/open_voicecond_v1/bench_dev/` | 附录 B 表的 (b) 列；5.5 节混音的 BVR 值 |
| (a)+(b) 合并的条目文件 | — | — | `python experiments/mist_w3po_v1/voicecond/wave2_s1_prep.py --out eval_outputs/mist_w3po_v1/wave2_S1/data` | 附录 B 的解码与打分 |
| cvdev | (a) 的全部 600 条/方向 | 600 / 600 | 从 `wave2_S1/data/{items,meta}_<d>.jsonl` 里取出 id 以 `a_` 开头的行，写到 `$D0/cvdev/data/`。**手工完成，没有脚本** | 阈值选点 |
| edev | 5.5 节留出集里的自发语音子集：en2zh 只取 id 以 `EN_B` 或 `emilia` 开头的行，zh2en 取全部；每句干净、加噪各一份 | 646×2 / 1,000×2 | 从 `$D0/data/items_<d>.jsonl` 筛出，写到 `$D0/edev/data/`。**手工完成，没有脚本**；规则记在被跟踪的 `eval_outputs/sst_hsmm_v1/edev/data/README.txt` 和预登记 change 37-1 | 阈值选点 |

**发布情况：** edev 的条目在小文件里，音频（`$D0/data/heldout_wav/`）在数据包 `sst_hsmm/verifier_data` 里；cvdev 和附录 B 的条目在小文件里，音频（`eval_outputs/mist_w3po_v1/wave1_K2K3K5/data/` 与 `wave2_S1/data/` 两个目录，含 `manifest.jsonl`、`sel_<d>.jsonl`）在数据包 `sst_hsmm/dev_audio` 里（2026-12-20 起），所以 cvdev 上的开发运行、`pfb0`、`v2_cf.sh` / `v2_cfb.sh` 的开发分片和附录 B 的解码都可以重做（附录 B 的打分另有缺口，见 8.8 节）。cvdev 的增强视角 `wave15/views` 不在包里，按下一段在 CPU 上生成。开发孪生 `bench_dev/` 在数据包 `sst_hsmm/test_dev_bench` 里。

两套选点开发集的增强视角：cvdev 用 `eval_outputs/mist_w3po_v1/wave15/views`（对 `wave2_S1/data` 运行 `wave15_enh_views.py` 的结果），edev 用 `$D0/edev/views`（对 `$D0/edev/data` 运行同一脚本，日志 `$L/edev_views_<d>.log`）。两次运行的原始命令行都没有留存，形式与 5.6 节相同，只是换 `S1_DATA` 和 `--out`。

### 5.8 测试集

测试集根目录是 `$T/data`。构建顺序如下，全部在 CPU 上完成。

**有了数据包 `sst_hsmm/test_dev_bench`，第 1–3 步都跳过**，从第 4 步开始（路线 A 的 A5、A6）。第 1–3 步要读不发布的 `stats.json`，下面保留它们只是为了说明测试集是怎么来的。

**第 1 步：OpenBroadcast-SI（OBSI）的三个条件。**

```bash
# 出处：experiments/mist_w3po_v1/voicecond/bench_build.py 文件头（步骤清单与用法）。
# 实际运行的命令行没有留存；下面按文件头规定的顺序展开。
BB="python -m experiments.mist_w3po_v1.voicecond.bench_build"
$BB heldout --part fsd50k
$BB heldout --part musan
$BB stats                              # 需要非公开输入，见 5.3
for d in zh2en en2zh; do $BB src --dir $d; $BB plan --dir $d; done
$BB bgprep
for d in zh2en en2zh; do $BB mix --dir $d --phase clean; $BB mix --dir $d --phase bg; done
```

`src` 从 CoVoST 2 测试集取语音片段（16 kHz，切掉首尾静音，归一到 −26 dBFS）；`plan` 把它们排成 2–4 个说话人的流，话轮时长取自 AMI 统计；`bgprep` 准备五个背景池；`mix` 先写干净版本，再写 id2 和 ood1 两个加噪版本，三个版本的语音时间轴完全相同。文件头里还列了 `windows` 和 `summary` 两步：`windows` 需要说话人日志系统的输出，是给作者另一条多说话人研究线用的，本论文不需要。

输出在 `data/open_voicecond_v1/bench/{clean,id2,ood1}/<d>/`。

**第 2 步：RealSI 的干净与加噪版本。**

```bash
# 出处：experiments/mist_w3po_v1/voicecond/realsi_noisy_build.py 文件头
python experiments/mist_w3po_v1/voicecond/realsi_noisy_build.py build --procs 20
python experiments/mist_w3po_v1/voicecond/realsi_noisy_build.py verify
```

把 RealSI 的每个讲话按其标注切成句子（en2zh 346 句，zh2en 431 句），干净版本与原始采样逐位相同；加噪版本叠加留出的背景，每句的 BVR 目标值是 5.3 节统计量的分层分位数。输出 `data/open_voicecond_v1/realsi_noisy_v1/`。

**第 3 步：OBSI 的单说话人切片。**

```bash
# 出处：experiments/mist_w3po_v1/voicecond/ood_single_build.py 文件头
python experiments/mist_w3po_v1/voicecond/ood_single_build.py build
python experiments/mist_w3po_v1/voicecond/ood_single_build.py verify
```

从三个条件的混音里按参考时间切出每句话，只保留整条时间轴上没有其他说话人重叠的句子（en2zh 585 句，zh2en 678 句；三个条件一一对应）。输出 `data/open_voicecond_v1/ood_single_v1/`。

这个脚本的 `build` 还会无条件地构建另外三个子集（内部名 OOD-3：AMI 测试会议、AliMeeting 远场、中文配音的 AMI），它们需要 AliMeeting、AMI 和作者自建的数据，脚本没有跳过它们的开关。论文不报告这三个子集。没有这些数据的读者需要自己改脚本把 OOD-3 部分去掉。

**第 4 步：合并成一个条目文件。**

```bash
# 出处：experiments/mist_w3po_v1/voicecond/test_data_build.py（无参数）
python experiments/mist_w3po_v1/voicecond/test_data_build.py
```

输出 `$T/data/{items,meta}_<d>.jsonl` 和 `build.json`。作者的文件里 en2zh 有 2,632 条、zh2en 有 4,143 条，其中包含 OOD-3。RealSI 条目的 id 带前缀 `rsc__`（干净）或 `rsn__`（加噪）。在 fresh clone 里，git 跟踪了 `$T/data/build.json`，而脚本拒绝已存在的输出目录，所以要先把 `$T/data` 挪开（路线 A 的 A6）。脚本会断言每条音频文件存在，所以必须先解开测试集数据包，且路径与条目里写的绝对路径一致。

**第 5 步：增强视角。**

```bash
# 出处：experiments/mist_w3po_v1/voicecond/test_orch.sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 S1_DATA="$S1_DATA" "$PYX" -I \
    experiments/mist_w3po_v1/voicecond/wave15_enh_views.py \
    --direction "$d" --out "$M/views/$d" --workers "${WORKERS:-24}"
# 其中 S1_DATA=$T/data，M=$T，PYX=$J/venvs/xtranslator/bin/python
```

**第 6 步：论文实际使用的五个条件的条目文件。** `$T/UE_abs/data/items_<d>.jsonl`（en2zh 2,447 条，zh2en 2,896 条）只保留五个条件（内部名 `rsc`、`rsn`、`obclean`、`obid2`、`obood1`），由 `experiments/mist_w3po_v1/voicecond/test_abs_orch.sh` 里的一段内联 Python 写出。这个编排脚本同时还跑一个不在论文里的系统，并且要求另一个不在论文里的运行（`$T/UE`）已经完成；只想要条目文件的读者可以把那段内联 Python 单独拿出来执行：它从 `$T/data/items_<d>.jsonl` 里保留 id 前缀（`__` 之前的部分）属于 `{rsc, rsn, obclean, obid2, obood1}` 的行，原样写出。不过测试流水线还要读 B 的 ECAPA2 相似度文件 `$T/UE_abs/metrics/ecapa2_B_b_<d>_spksim.jsonl`，它也是这个编排脚本写的，所以一般还是完整运行它（7.1 节）。

### 5.9 测试数据只用于测试

RealSI、OBSI 测试部分，以及仓库里出现的 ACL 60/60 和 AliMeeting，在这个项目里的规定是只用于测试，不参与训练、改写或调参。核查结果如下：

- 构建脚本的文件头都写明 TEST ONLY。在训练侧，这些来源只以排除清单的形式出现（`wave14_data.harvest` 把它们的源文本收集起来，用来从训练行里剔除重合的句子）。没有发现任何训练、拟合或阈值选择读取测试音频或测试参考译文。
- 阈值 θ 在 5.7 节的开发集上选定（7.2 节）。Talker 语速设定 U1T3 沿用更早的实验，本文没有核查它当初是在哪份数据上定下来的。

有五件事涉及测试结果或测试侧的信息，读者应当知道：

1. **主系统的标签方案是看了测试结果后按预登记规则定的。** 论文主系统用反事实标签（`p3v2cf`）。把主系统从记录标签（`p3hk`）换成反事实标签的决定，依据的是一条事先登记的规则（`reports/sst_hsmm_v1/prereg.zh-CN.md` change 69-A），而这条规则的判据是两者在测试集上的比较。两者的测试差异很小（表 2：en2zh +0.02，zh2en +0.01 ASR-BLEU）。
2. **去掉一句 RealSI。** `experiments/voice_onset_v1/p3_score.py:28` 的 `DROP = {"rsc__en2zh-02-health_003"}` 是在看到结果之后加的。
3. **去掉一个 OBSI 窗口。** `experiments/mist_w3po_v1/voicecond/test_score.py:24` 的 `EXCL` 去掉 en2zh 的 `e031_0004`（与训练行重叠），所以 en2zh 的 OBSI 实际打分的是 584 对，而不是论文写的 585。
4. **OOD-3 三个子集是在看到估计值之后从报告里去掉的。**
5. **测试集的加噪强度和话轮统计来自测试集之外的数据，但不是公开数据**（5.3 节）。OBSI 的话轮结构取自 AMI 训练集的统计。

---

## 6. 训练

论文里可训练的东西有六样。下表给出依赖顺序；6.1–6.6 逐项说明。

| 顺序 | 组件 | 论文里的位置 | 输出 |
|---|---|---|---|
| 1 | 抗噪编码器 adapter 及半强度合并 | 方法第 3 节、附录 B | `eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05` |
| 1' | 语言模型层 adapter（对照） | 附录 B 表的 LM adapter 行 | `eval_outputs/mist_w3po_v1/wave14/merged_unist_wise05` |
| 2 | 支持度 verifier | 方法“Certificates” | `$D0/t/train/adapters_final.pt` → `$D0/v/lora/a1.0000` |
| 3 | LA-2+CV rollout 与最大似然滤波器 | 方法“Training”、表 2 | `$D0/h1/roll_<d>_<k>`、`$D0/h9/params.json` |
| 4 | 锚定滤波器（记录标签）及其他估计器 | 表 2、图 3、校准表 | `$D0/h14/params.json`、`$D0/v2fit/m_*/` |
| 5 | 反事实标签与主系统的滤波器 | 方法“Survival labels”、表 1 | `$D0/v2fit/m_cf/params.json` |
| — | Talker、音色编码器、音色滤波器 | 所有系统共用的管线部件，不作为贡献 | 见 6.6 |

用发布物时：顺序 1、1' 和 Talker、音色编码器**只能**用模型仓库里的权重（训练要读不发布的 `stats.json`，或训练命令没有留存）；顺序 2–5 和音色滤波器可以从数据包重训，也可以直接用模型仓库里的 verifier LoRA、音色滤波器和随仓库小文件里的滤波器参数跳过（“复现路线”B3）。

### 6.1 抗噪编码器 adapter（内部名 wave17）

**训练。** 在 Thinker 的音频编码器全部 32 层的 q/k/v/out_proj 上加 LoRA（秩 16，α 32，共 524 万参数），其余参数冻结。提示词与在线解码相同，目标是参考译文加结束符，损失是目标 token 上的交叉熵（不是蒸馏）。每步 64 句 = 8 个环境 × 8 句，8 个环境是两个方向 × {干净、音乐、人群声、音效}；第 `s` 步第 `j` 槽的行号由 `sha1("20261119|w5m|row|s|j")` 决定，混音由 `sha1("20261119|w5m|mix|s|j")` 决定，背景取自 5.3 节的训练池。AdamW，学习率 1e-4，余弦衰减，无热身，2,300 步，种子 20261119。

```bash
# 重建：启动脚本的用法行来自 experiments/mist_w3po_v1/voicecond/wave17_run.sh 文件头，
# 参数值取自输出目录里的 adapters_final.json 和训练日志；作者当时敲的那一行命令没有留存。
GPUS=6,7 STEPS=2300 OUT=eval_outputs/mist_w3po_v1/wave17/run_enc NAME=enc MB=32 \
    bash experiments/mist_w3po_v1/voicecond/wave17_run.sh
# DRY_RUN=1 时只打印它将执行的命令。它实际执行的是：
env CUDA_VISIBLE_DEVICES=6,7 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 \
    HF_HOME=$J/cache/huggingface PYTHONPATH=. \
    $J/conda_envs/qwen3omni/bin/python -m torch.distributed.run --nproc-per-node 2 --master-port 29657 \
    experiments/mist_w3po_v1/voicecond/wave17_enc_train.py --arm erm --steps 2300 \
    --out eval_outputs/mist_w3po_v1/wave17/run_enc --mb 32 --workers 12
```

输入：5.4 节的 `wave14/data/rows_<d>.jsonl`、5.3 节的 `backgrounds.jsonl` 和 `bench/meta/stats.json`、原版 Thinker。输出：`eval_outputs/mist_w3po_v1/wave17/run_enc/adapters_final.pt`（21,051,854 字节）及同名 `.json`。作者的运行用 2 张 H200，约 2.5 小时，每张卡占约 82 GiB。

**半强度合并。** 论文里的“merged at half strength”是把 LoRA 的 α 从 32 减半为 16 后合并进权重（等价于 W0 + 0.5·ΔW）。

```bash
# 出处：experiments/mist_w3po_v1/voicecond/wave17_chain.sh（文件头的启动方式与第 30–45 行）
TPID=<训练进程的 PID> setsid nohup bash experiments/mist_w3po_v1/voicecond/wave17_chain.sh \
    > logs/mist_w3po_v1/wave17/chain_r2.log 2>&1 < /dev/null 8>&- 9>&- &
```

这条链等训练进程退出，然后：把 `run_enc/adapters_final.pt` 硬链接到 `run_enc_wise05/`，写一份 α 改为 16 的 json；合并；跑附录 B 的开发集评测；最后打分。其中合并一步是：

```bash
# 出处：wave17_chain.sh 调用的 wave17_eval.sh / wave17_merge.py
env PYTHONPATH=. $J/conda_envs/qwen3omni/bin/python experiments/mist_w3po_v1/voicecond/wave17_merge.py \
    --adapters eval_outputs/mist_w3po_v1/wave17/run_enc_wise05/adapters_final.pt \
    --out eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05
```

用模型仓库的权重时，`run_enc_wise05/` 里只有 α=16 的 json，没有权重；合并脚本按 `--adapters` 同名的 `.json` 取 α，所以先 `ln eval_outputs/mist_w3po_v1/wave17/run_enc/adapters_final.pt eval_outputs/mist_w3po_v1/wave17/run_enc_wise05/adapters_final.pt`（与 `wave17_chain.sh` 的做法相同），再执行上面的合并命令。

合并只改写 15 个权重分片里的第 1 个（`model-00001-of-00015.safetensors`，音频编码器所在的分片），其余 14 个从原版模型目录硬链接过来，所以输出目录必须和 `pretrained_models/` 在同一个文件系统上。

**对照：语言模型层 adapter（内部名 wave14 的 `unist` 臂）。** 同样的数据和目标，LoRA 加在 Thinker 文本层上。

```bash
# 重建：用法行来自 experiments/mist_w3po_v1/voicecond/wave14_run.sh 文件头；参数值取自输出目录
GPUS=0,1,2,3 STEPS=2300 OUT=eval_outputs/mist_w3po_v1/wave14/run_unist NAME=unist MB=16 \
    bash experiments/mist_w3po_v1/voicecond/wave14_run.sh
# 之后的合并与评测由 experiments/mist_w3po_v1/voicecond/wave14_chain.sh 完成
```

`wave14_train.py` 的文件头写的是 8 个进程，作者实际用的是 4 个（以输出目录里的记录为准）。

### 6.2 支持度 verifier（内部名 SAP）

verifier 是加在 wave17 合并模型文本层 q/k/v/o 上的 LoRA（秩 16，α 32），两个方向共用。训练方式是对参考译文做 teacher forcing：对每个样本的每一读 c（只给前 c 秒音频），目标是参考译文里支持时间不晚于 c 的那些 token（支持时间来自 5.2 节），其后紧跟结束符；最后一读的目标是整句参考译文。损失是所有读、所有目标位置上的平均交叉熵。这样训练出的模型在只听到部分音频时，只写出已有语音支持的前缀就停下。超参数写在 `experiments/sst_hsmm_v1/train_sap.py` 开头：每步 16 个槽位、1,000 步、热身 50 步、学习率 1e-4、AdamW（β = 0.9, 0.999，无权重衰减）、余弦衰减、种子 20261125、每 250 步存一次。基础模型路径写死在 `experiments/sst_hsmm_v1/model.py`（`THINKER = eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05`）。

```bash
# 出处：experiments/sst_hsmm_v1/t_orch.sh（作者是通过 t_chain.sh 调用它的；t_chain.sh 之后的
# 两步是不在论文里的开发与测试运行，复现时直接运行 t_orch.sh 即可）
setsid nohup bash experiments/sst_hsmm_v1/t_orch.sh > logs/sst_hsmm_v1/t_orch.log 2>&1 < /dev/null 8>&- 9>&- &
```

`t_orch.sh` 依次做三件事：

```bash
# 1) 3 步冒烟测试；2) 正式训练（8 张卡，每卡一个进程）
env <lib.sh 的 QENV> CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    $J/conda_envs/qwen3omni/bin/python -m torch.distributed.run --nproc-per-node 8 --master-port 29626 \
    -m experiments.sst_hsmm_v1.train_sap --out eval_outputs/sst_hsmm_v1/t/train
# 3) 合并成一个完整模型目录（论文的流水线不用这个合并模型，用的是下面导出的 LoRA）
PYTHONPATH=. $PYQ experiments/sst_hsmm_v1/merge.py \
    --adapters eval_outputs/sst_hsmm_v1/t/train/adapters_final.pt --out eval_outputs/sst_hsmm_v1/t/merged
```

输入：5.5 节的 `$D0/data/train_<d>.jsonl` 和 `$D0/p4/samples.jsonl`。输出：`$D0/t/train/adapters_final.pt`。作者的训练用 8 张 H200，约 57 分钟。两项输入都在数据包里（5.5 节的“发布物”），所以 verifier 可以完整重训；`t_orch.sh` 拒绝已存在的 `$D0/t`。

**导出成 vLLM 能加载的 LoRA。** 在线 Thinker 用 `--verifier $D0/v/lora/a1.0000` 加载 verifier。这个目录由下面的命令生成：

```bash
# 重建：脚本和用法行来自 experiments/mist_w3po_v1/voicecond/wave16_make_lora.py 文件头；
# 参数值取自输出目录里的 adapter_config.json（wise_alpha 1.0，adapters 路径）。原始命令行没有留存。
$J/conda_envs/qwen3omni/bin/python experiments/mist_w3po_v1/voicecond/wave16_make_lora.py \
    --adapters eval_outputs/sst_hsmm_v1/t/train/adapters_final.pt --alphas 1 \
    --out eval_outputs/sst_hsmm_v1/v/lora
```

输出 `$D0/v/lora/a1.0000/{adapter_config.json, adapter_model.safetensors}`（53,531,992 字节）。`wave16_make_lora.py` 拒绝已存在的 `$D0/v/lora`，所以重训时不要先放模型仓库里的 verifier，也不要恢复小文件里的 `v/lora/a1.0000/adapter_config.json`。

### 6.3 rollout、最大似然滤波器、记录标签的锚定滤波器

**rollout。** 用 LA-2+CV 提交策略在 5.6 节的 3,000 句/方向上走一遍，每一读记录四种证书的取值和各位置的对数概率。

```bash
# 出处：experiments/sst_hsmm_v1/h1_orch.sh
setsid nohup bash experiments/sst_hsmm_v1/h1_orch.sh > logs/sst_hsmm_v1/h1_orch.log 2>&1 < /dev/null 8>&- 9>&- &
# 每个方向 4 个分片，每个分片一张卡：
"${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.hsc_si_thinker --mode rollout \
    --verifier $D0/v/lora/a1.0000 --second-view enh --views $D0/e1/views/$d \
    --thinker eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05 --direction $d --gpu-mem 0.6 \
    --items-file $D0/h1/run/data/items_${d}_$k.jsonl --out $D0/h1/roll_${d}_$k
```

输出 `$D0/h1/roll_<d>_<k>/blocks_<d>_w1.jsonl` 等。作者的运行约 12 分钟；得到的位置序列数是 en2zh 82,343、zh2en 55,491。脚本最后还会拟合一个 `h1/params.json`，论文不用它。作者的 `h1/`（rollout 和分片条目）整个在数据包 `sst_hsmm/verifier_data` 里，后面的拟合可以直接用它；`h1_orch.sh` 发现 `h1/run` 已存在就拒绝运行，要自己重跑 rollout 就不要解出这个目录。

**最大似然滤波器（h9）。** 论文表 2 里“certificates + latent-state model (max. likelihood)”一行的在线系统用它。

```bash
# 重建：模块的命令行参数来自 experiments/sst_hsmm_v1/hsmm_joint.py 的 argparse；
# 原始命令行没有留在脚本里（当时的日志是 logs/sst_hsmm_v1/h9/fit.log）。
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.hsmm_joint fit \
    --roots 'eval_outputs/sst_hsmm_v1/h1/roll_*' --out eval_outputs/sst_hsmm_v1/h9/params.json
```

Adam，学习率 1e-2，批大小 4,096，60 轮，种子 20261125。

**锚定滤波器，记录标签（h14）。** 目标函数是序列似然加上 β = 1 倍的存活标签交叉熵。标签实例只取“该位置在这一读没有被 rollout 策略提交”的读，并排除最后一读。

```bash
# 出处：experiments/sst_hsmm_v1/ha_chain.sh 第 17–18 行。
# ha_chain.sh 在这一步之后还会继续跑一串不在论文里的开发运行，复现时只执行这一条：
OMP_NUM_THREADS=32 PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.hsmm_anchor fit \
    --roots "eval_outputs/sst_hsmm_v1/h1/roll_*" \
    --pre-out eval_outputs/sst_hsmm_v1/h14/precheck.json --out eval_outputs/sst_hsmm_v1/h14/params.json
```

它先在 80/20 划分上做一次预检，通过后在全部数据上拟合；预检不通过时以退出码 3 结束。预检的参照默认是 `eval_outputs/sst_hsmm_v1/h9/params.json`（`hsmm_anchor.py` 的 `--ref`），所以必须先拟合 h9。优化设置与 h9 相同。三个拟合脚本都拒绝覆盖已有输出。

### 6.4 其他估计器、消融和数据效率（`v2fit.py`）

论文的校准表、图 3 和图 4 里的所有估计器都由 `experiments/sst_hsmm_v1/v2fit.py` 在同一份缓存、同一个 80/20 划分（`sha1(id) % 5 == 0` 的句子留出）上拟合，种子 20261125。

**第 1 步：把 rollout 整理成缓存。**

```bash
# 重建：子命令和参数来自 v2fit.py 的 argparse 与 v2_cf.sh 里对同一子命令的调用；
# 这一次的原始命令行没有留存（日志是 logs/sst_hsmm_v1/v2fit/build.log）。
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit build --out eval_outputs/sst_hsmm_v1/v2fit/seqs.pkl
```

**第 2 步：拟合 12 个模型和 12 个数据效率模型。**

```bash
# 出处：experiments/sst_hsmm_v1/v2_fits.sh
bash experiments/sst_hsmm_v1/v2_fits.sh
```

它对每个模型执行 `v2fit fit --cache $D0/v2fit/seqs.pkl <参数> --out-dir $D0/v2fit/m_<名字>`，每个输出目录里有 `params.json`、`heldout.json`（ECE、NLL、Brier、AUC 及其 bootstrap 区间）和 `pred.npz`：

| 名字 | 参数 | 论文里的名称 |
|---|---|---|
| `h14r` | `--kind hsmm` | 锚定滤波器（校准表的 anchored 行） |
| `ml` | `--kind hsmm --beta 0` | 最大似然（校准表） |
| `disc` | `--kind hsmm --lik-w 0` | 只用判别项的滤波器 |
| `ch` | `--kind hsmm --const-haz` | 常数 hazard（只比较留出 NLL，未进测试） |
| `lr` / `mlp` / `gru` | `--kind lr` / `mlp` / `gru` | 逻辑回归、MLP、GRU |
| `nv` / `ncv` / `nt` / `nc` | `--kind hsmm --mask sq` / `v` / `a` / `qN` | 去掉 verifier / 跨视角 / 时间一致 / 置信度证书 |
| `nr` | `--kind hsmm --const-rel` | 去掉可靠度输入 |
| `eff_<kind>_<frac>` | `--kind <kind> --frac <frac> --no-final`，kind 取 hsmm、gru、mlp，frac 取 0.05、0.1、0.25、0.5 | 数据效率（附录正文的 NLL 数字） |

`v2_fits.sh` 把每个拟合的日志写到 `logs/sst_hsmm_v1/v2fit/`，末尾还会把每个模型的“开发选点 + 测试”流水线作为一行追加到 `logs/sst_hsmm_v1/v2q/queue.tsv`，供 7.5 节的队列执行；这两个目录都要先 `mkdir -p`，脚本自己不建。它还会对每个要测试的模型调 `make_pf_report.sh`，因为这些测试脚本已在 git 里，这一步会报“exists”，但脚本没有开 `set -e`，会继续往下执行。

注意两个“最大似然”不是同一组参数：校准表用的是 `m_ml`（`v2fit` 的 `--beta 0`），在线系统 `p3v2una` 用的是 6.3 节的 h9。同样，校准表的 anchored 行是 `m_h14r`，在线系统 `p3hk` 用的是 h14。

### 6.5 反事实标签与主系统的滤波器（`m_cf`）

记录标签把“这个前缀是否出现在 rollout 策略自己的最终输出里”当作存活。反事实标签改为：对 rollout 的每一读，冻结这一读之后的已提交前缀，让 drafter 听完整句再贪心续写，看当时草稿的前缀是否仍在这个续写里。

```bash
# 出处：experiments/sst_hsmm_v1/v2_cf.sh（作者通过 7.5 节的队列执行它，队列里的那一行就是 bash .../v2_cf.sh）
bash experiments/sst_hsmm_v1/v2_cf.sh
```

它依次执行：

```bash
# 1) 反事实解码：h1 rollout 的 8 个分片，外加 pfb0 开发运行的 12 个分片（后者用于在策略校准，8.6 节）
"${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.cf_decode \
    --blocks $D0/h1/roll_${d}_$k/blocks_${d}_w1.jsonl --items $D0/h1/run/data/items_${d}_$k.jsonl \
    --direction $d --out $D0/v2fit/cf/h1_${d}_$k.jsonl
# 2) 带反事实标签的缓存、标签分歧审计、拟合
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit build --cf "$D0/v2fit/cf/h1_*.jsonl" --out $D0/v2fit/seqs_cf.pkl
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit audit --cache $D0/v2fit/seqs_cf.pkl --out $D0/v2fit/cf_audit.json
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit fit --cache $D0/v2fit/seqs_cf.pkl --kind hsmm --labels cf \
    --out-dir $D0/v2fit/m_cf
# 3) 生成测试脚本 p3v2cf_report.sh，然后进入开发选点与测试（7.2、7.3 节）
```

三点前提：

- 第 1 步的后 12 个分片读 `$D0/pfb0/dev/`，所以 7.2 节的 pfb0 开发运行要先完成。
- 第 3 步用 `make_pf_report.sh` 生成 `experiments/sst_hsmm_v1/p3v2cf_report.sh`，该文件已存在时脚本会中止。这个文件目前不在 git 里（见第 12 节），所以在 fresh clone 里这一步能正常执行。
- 作者得到的 `m_cf` 留出指标：ECE 0.077、NLL 0.627、AUC 0.748；`cf_audit.json` 里两种标签在 280,556 个实例上的总体分歧率是 11.3%（论文正文引用）。

### 6.6 Talker、音色编码器、音色滤波器

这三个模型是论文所有系统（包括基线 B）共用的管线部件，论文不把它们算作贡献，但没有它们任何一个语音指标都算不出来。它们都是作者自训的，权重已放在模型仓库（`shared/talker_t1c/`、`sst_hsmm/voice_encoder/`、`sst_hsmm/voice_filter/`，2.5 节）。

**Talker T1c。** 在公开的 UniSS 上做流式微调，训练数据是 UniST。启动脚本是 `experiments/uniss_qwen3_omni_v1/scripts/run_si.sh`（它在 Megatron-LM 下运行 `experiments/uniss_qwen3_omni_v1/training/pretrain_si.py`）；测试流水线用的是 `checkpoints/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/iter_0001500` 导出的模型。**可以重训，也可以直接用前两步的原件**：R2 和 T1b 的原始导出 2026-12-21 从 S3 上的项目副本找回，在模型仓库 `shared/talker_r2/`、`shared/talker_t1b/`。完整链条是公开 UniSS → R2（离线微调 2,000 步）→ T1b（分块流式，取 3,000 步日程的第 1,000 步）→ T1c（2,000 步日程、热身 50 步，取第 1,500 步），每一步的命令、环境变量覆盖值（例如 T1c 的 `TRAIN_ITERS=2000 WARMUP_ITERS=50`，覆盖了启动脚本默认的 3,000 / 100）和导出命令（`export_e2.py`）都写在 QABC 复现文档 6.1–6.3 节，数据在 HF 数据集的 `qabc/unist_talker_index` 包和公开的 UniST parquet 里。这三步的 Megatron 参数和逐步学习率、loss 曲线是 2026-12-21 从作者较早备份里的原始 TensorBoard 文件恢复的（`docs/reproduce/artifacts/qabc/talker_tensorboard/`），和 QABC 文档的命令逐项一致，可用来逐步核对重训。`third_party/Megatron-LM` 不在 git 里，按 QABC 文档的说明准备。

**音色编码器（内部名 V1）。** 微调 BiCodec 的说话人编码器，使它在有背景声的 1 秒片段上仍能给出接近干净语音的全局音色 token。训练流程脚本是 `experiments/mist_w3po_v1/scripts/idea1_m2_pipeline.sh`，输出 `eval_outputs/mist_w3po_v1/voicecond_idea1/m2/ctrl/encoder.pt`。测试流水线里 `wave5_m_v1tokens.py` 要加载它。本文没有逐步核对这条流程的每一步，只确认了脚本和输出文件的对应关系。

**音色滤波器。** 在 1 秒一块的 TitaNet 嵌入上做的卡尔曼式说话人后验，决定从第几秒开始用哪一段音频作音色提示。

```bash
# 出处：experiments/voice_onset_v1/p1_embed.py、p1_train.py 文件头（nemo_diar 环境，CPU）
python -m experiments.voice_onset_v1.p1_embed --out eval_outputs/voice_onset_v1/p1/emb --workers 48
python -m experiments.voice_onset_v1.p1_train --emb eval_outputs/voice_onset_v1/p1/emb \
    --out eval_outputs/voice_onset_v1/p1/train
```

Adam 1e-3，批大小 256，5 轮，种子 20261121。`p1_embed` 的输出 `eval_outputs/voice_onset_v1/p1/emb/` 在数据包 `sst_hsmm/voice_filter_data` 里，所以重训只需要第二条命令（`p1_train` 拒绝已存在的 `p1/train`，重训时不要先放模型仓库里的 `model.pt`）。训练数据是 `data/open_voicecond_v1/idea1/{train_en,train_zh}`（LibriSpeech train-clean-100 和 AISHELL-1 的 6 秒片段加背景，共 40,000 条），由 `experiments/mist_w3po_v1/voicecond/idea1_build_train.py` 等脚本生成；该脚本的文件头写明这批数据的 BVR 分档用的是电竞数据的五分位数，也就是同一类非公开统计量。

---

## 7. 解码与推理

### 7.1 基线 B，以及打分脚本硬性依赖的三个运行

**基线 B**（内部名 `B_b`）：原版 Thinker + LA-2，不做边界愈合，Talker 用默认语速和源语音作音色提示。

```bash
# 出处：experiments/mist_w3po_v1/voicecond/test_orch.sh 文件头
ARM=B TK=stream RUNS=b CARDS="0 1" setsid nohup bash experiments/mist_w3po_v1/voicecond/test_orch.sh \
    > logs/mist_w3po_v1/test_robust/B_orch.log 2>&1 < /dev/null 8>&- 9>&- &
```

它执行的两条核心命令（同一文件）：

```bash
# Thinker：每读入 1 秒重译一次，LA-2 提交
$PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_thinker_stream --thinker "${BASE:-$QWEN3}" \
    --direction "$d" --windows 1 --policy la2 --gpu-mem "${GPU_MEM:-0.85}" \
    --out "$R/thinker_$d" --items-file "$DATA/items_$d.jsonl"
# Talker：4 个分片
SI_KV_CACHE_GIB=7.73 $PYV -m experiments.uniss_qwen3_omni_v1.evaluation.si_infer --model "$TALKER" \
    --direction "$d" --window 1 --output "$R/b/talker_$d" --shard "$s" --num-shards 4 \
    --text-policy file --blocks-file <Thinker 的 blocks 文件> --speed-policy block --gpu-mem 0.1 \
    --items-file "$DATA/items_$d.jsonl"
```

Talker 的默认种子是 20261021，温度 0.7，top-p 0.8。输出 `$T/B/b/talker_<d>/`。作者的运行用 2 张卡，约 53 分钟。B 跑的是 `$T/data` 的全部条目（含 OOD-3），打分时只取五个条件。

**三个不在论文里、但流水线要求存在的运行。** 测试流水线的最后一步 `experiments/sst_hsmm_v1/p3_score.py` 无条件读取三套系统的输出：被测系统、B，以及一个更早的系统 N（`$T/UE_mbr/mbr/talker_<d>`）。五条件的条目文件和 B 的 ECAPA2 相似度又是由 `test_abs_orch.sh` 写出的。所以在跑任何一个 `p3<TAG>_report.sh` 之前，必须按下面的顺序把这条链跑完，或者改 `p3_score.py` 和各 `p3*_report.sh` 去掉对 N 的依赖：

| 顺序 | 运行 | 命令 | 出处 |
|---|---|---|---|
| 1 | 臂 B | 见上 | `test_orch.sh` 文件头 |
| 2 | 臂 UE（wave17 + LA-2+CV，源语音与 V1 两种音色） | 重建：`ARM=UE BASE=eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05 TK=combo SV=enh RUNS="b v1" CARDS="6 7" setsid nohup bash experiments/mist_w3po_v1/voicecond/test_orch.sh > logs/mist_w3po_v1/test_robust/UE_orch.log 2>&1 < /dev/null 8>&- 9>&- &` | 参数取自 `$T/UE/config.env`；这一步同时生成 5.8 节第 5 步的增强视角 |
| 3 | UE_abs（加 AbS 音色搜索）、五条件条目文件、B 的 ECAPA2 | `setsid nohup bash experiments/mist_w3po_v1/voicecond/test_abs_orch.sh > logs/mist_w3po_v1/test_abs/orch.log 2>&1 < /dev/null 8>&- 9>&- &` | `test_abs_orch.sh` 文件头；脚本只允许用 4–7 号卡 |
| 4 | UE_mbr（系统 N） | `ARMS=mbr setsid nohup bash experiments/voice_onset_v1/p3_orch.sh > logs/voice_onset_v1/p3_orch.log 2>&1 < /dev/null 8>&- 9>&- &` | `p3_orch.sh` 文件头；`ARMS=mbr` 取自脚本第 14 行的注释（“all onsets j = 0 -> UE_hmo == UE_mbr, run ARMS=mbr”），作者备份里的 `$T` 也只有 `UE_mbr/mbr`、没有 `UE_hmo/hmo` 的 Talker 输出，与此一致 |

第 3、4 步各约 45–48 分钟（4 张卡）。

打分时真正读到的 B 与 N 的文件是：`$T/B/b/talker_<d>/{results.jsonl,asr_speech.jsonl,wav/,src/}`、`$T/B/metrics/b_<d>_squim.jsonl`、`$T/B/thinker_<d>/blocks_<d>_w1.jsonl`、`$T/UE_abs/metrics/ecapa2_B_b_<d>_spksim.jsonl`；`$T/UE_mbr/mbr/talker_<d>/` 的同名文件、`$T/UE_mbr/metrics/`、`$T/UE/thinker_<d>/blocks_<d>_w1.jsonl`（播放模拟器读 `results.jsonl` 里 `speech_path` 和 `source_audio_path` 指向的音频）。这些文件现在都在数据包 `sst_hsmm/test_robust_scoring` 里（含 wav），可以不跑上表的四个运行，但增强视角 `$T/views` 不在包里，要在 CPU 上生成（路线 A 里 A7 后面的“替代做法”）。解了这个包就不能再跑上表的任何一步（它们拒绝已存在的输出目录）。

### 7.2 开发集上的阈值选点

**参照运行 pfb0。** 所有“开发集选点”的系统都拿它当参照。它是 wave17 + h14 参数、在线脚本 `hsc22_si_thinker`，在 edev 和 cvdev 上对 θ ∈ {0.85, 0.80, 0.75, 0.70, 0.65, 0.60} 各解码一次。

```bash
# 重建：环境变量取自 $D0/pfb0/config.txt；启动方式取自 pf_pipe2.sh 文件头。
# NOANALYZE=1 TEST=0 是推断（pfb0 没有 choice.json，也没有对应的测试目录 p3pfb0）。
TAG=pfb0 ONLINE=experiments.sst_hsmm_v1.hsc22_si_thinker XF=--shadow-final \
  GRID="0.85 0.80 0.75 0.70 0.65 0.60" NOANALYZE=1 TEST=0 \
  setsid nohup bash experiments/sst_hsmm_v1/pf_pipe2.sh > logs/sst_hsmm_v1/pfb0.log 2>&1 < /dev/null 8>&- 9>&- &
```

**每个被选点系统的开发运行。** `pf_pipe2.sh` 把每个开发集按方向切成 3 个分片，每个分片一个 Thinker 进程，一次解码同时产出网格上所有 θ 的结果（`--variants` 接受逗号分隔的多个设定）。en2zh 用 `heal@θ`，zh2en 用 `base@θ`：

```bash
# 出处：experiments/sst_hsmm_v1/pf_pipe2.sh
"${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m $ONLINE --mode hsc --variant n2 --samples 0 \
    --params $PRM --theta 0.75 --verifier $D0/v/lora/a1.0000 --second-view enh --views $VW/$d \
    --thinker $THINKER --direction $d --gpu-mem 0.6 --variants "$V" $XF \
    --items-file $D0/$TAG/dev/$ds/data/items_${d}_$k.jsonl --out $D0/$TAG/dev/$ds/run_${d}_$k
# 然后按规则选点：
PYTHONPATH=. $PYE -m experiments.sst_hsmm_v1.pf_analyze --root $D0/$TAG --ref $D0/pfb0 --out $D0/$TAG/dev/choice.json
```

开发运行只跑 Thinker，不跑 Talker；BLEU 是文本 BLEU，时延是由文本块时间推算的代理值。选点规则（`pf_analyze.py`，论文附录“Operating points”）：在两个开发集上 BLEU 都不低于参照（pfb0 在 θ = 0.75）0.30 以上的 θ 当中，取平均代理时延最低的；没有满足条件的就取 BLEU 最高的。

作者得到的选点如下（取自各 `$D0/<TAG>/dev/choice.json`）：

| TAG | en2zh | zh2en |
|---|---|---|
| `v2cf`（主系统） | `heal@0.70` | `base@0.65` |
| `v2lr` | `heal@0.70` | `base@0.75` |
| `v2mlp` | `heal@0.70` | `base@0.70` |
| `v2gru` | `heal@0.70` | `base@0.70` |
| `v2disc` | `heal@0.70` | `base@0.75` |
| `v2nv` | `heal@0.70` | `base@0.75` |
| `v2ncv` | `heal@0.70` | `base@0.60` |
| `v2nt` | `heal@0.65` | `base@0.65` |
| `v2nc` | `heal@0.80` | `base@0.85` |
| `v2nr` | `heal@0.75` | `base@0.75` |

论文附录“Operating points”一段写的“θ = 0.75 为质量点、en2zh 的 0.60 为时延点”说的是记录标签版本（`p3hk`、`p3hk2`）；表 1 的主系统 `p3v2cf` 用的是上表第一行。

### 7.3 测试流水线的构成

每个系统有一个测试脚本 `experiments/sst_hsmm_v1/p3<TAG>_report.sh`，它们都由 `make_pf_report.sh` 从同一个模板生成，只在 Thinker 一步的参数上不同。下面的命令取自 `p3v2cf85_report.sh`。

它需要的输入：

| 输入 | 路径 |
|---|---|
| 五条件条目文件 | `$T/UE_abs/data/items_<d>.jsonl` |
| 增强视角 | `$T/views/<d>` |
| verifier LoRA | `$D0/v/lora/a1.0000` |
| 该系统的设定 | `$D0/<TAG>/dev/choice.json`（各方向的 `spec`） |
| 全局选项文件 | `$D0/h19_choice.json`：脚本从中读 `best.variant`（= `n2`）、`best.theta`（= 0.75）、`best.params`（= `h14`）。它是更早一轮开发选择的产物，不在 git 里（第 12 节） |
| 音色滤波器、Talker | `eval_outputs/voice_onset_v1/p1/train/model.pt`、T1c 导出目录 |
| B 与 N 的输出 | `$T/B/b/talker_<d>`、`$T/UE_mbr/mbr/talker_<d>` |
| 符号链接目录 | `.tmp/b_abs_pyshim/`（第 4 节） |

七个步骤：

```bash
# (1) Thinker：每个方向 4 个分片，每个分片一张卡
"${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.hsc31_si_thinker --mode hsc \
    --variant $VAR --samples 0 --variants ${VSPEC[$d]} --params <该系统的 params.json> <该系统的额外参数> \
    --theta $THETA --verifier $D0/v/lora/a1.0000 --second-view enh --views $T/views/$d \
    --thinker <该系统的 Thinker> --direction $d --gpu-mem 0.6 \
    --items-file $R/data/items_${d}_$k.jsonl --out $R/thinker_${d}_$k

# (2) 音色：V1 token，以及音色滤波器给出的搜索目标
env PYTHONPATH=. S1_DATA="$S1_DATA" CUDA_VISIBLE_DEVICES=$g "$PYQ" -I \
    experiments/mist_w3po_v1/voicecond/wave5_m_v1tokens.py --dir "$d" \
    --blocks "$R/thinker_$d/blocks_${d}_w1.jsonl" --out-root "$R"
env CUDA_VISIBLE_DEVICES= PYTHONPATH=. S1_DATA=$S1_DATA $PYN -m experiments.sst_hsmm_v1.decide \
    --model eval_outputs/voice_onset_v1/p1/train/model.pt --blocks-root $R --out $R

# (3) AbS 搜索 BiCodec 全局 token：8 个分片
env CUDA_VISIBLE_DEVICES=$k PYTHONPATH=.:.tmp/b_abs_pyshim OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1 HF_HOME=... \
    $PYN -m experiments.voice_onset_v1.p3_search --tokens-root $R/tokens --targets $R \
    --dirs en2zh zh2en --shard $k --num-shards 8 --out $R/search --device cuda:0

# (4) Talker：每个方向 4 个分片，语速设定 U1T3
"${VENV[@]}" SI_KV_CACHE_GIB=7.73 CUDA_VISIBLE_DEVICES=$g $PYV \
    -m experiments.mist_w3po_v1.voicecond.idea1_si_infer_vo --voice-override $R/tokens/tokens_new_$d.jsonl \
    --model $TALKER --window 1 --text-policy file --speed-policy queue --queue-shift-per-s 0 \
    --speed-shift 1 --final-shift 3 --gpu-mem 0.1 --seed 20261021 \
    --direction $d --output $R/new/talker_$d --shard $s --num-shards 4 \
    --blocks-file $R/thinker_$d/blocks_${d}_w1.jsonl --items-file $T/UE_abs/data/items_$d.jsonl

# (5) 只保留语音段的音频 -> ASR；说话人相似度；SQUIM
$PYE reports/uniss_si_v4/speech_only.py "$O"
CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. $PYE -m evaluation.asr_transcribe \
    --input "$O/results_speechonly.jsonl" --output "$O/asr_speech.jsonl" --device cuda:0 --batch-size 4
#   另有 wave3_v_spksim（TitaNet）、test_abs_ecapa2（ECAPA2）、wave2_s1_score.py pesq（SQUIM）三条，论文不报告这些指标，
#   但第 (7) 步会读它们的输出

# (6) 播放模拟：被测系统、N、B 各一次
env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. $PYQ -m experiments.voice_onset_v1.s0_apply \
    --run $run --dir $d --policy dip --out $R/play/${name}_$d.jsonl --procs 32

# (7) 汇总
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.p3_score --root p3<TAG> --rules pareto --out $R/summary.json
```

第 (5) 步的 ASR 之所以在“只保留语音段”的音频上做，是因为在带长静音的时间轴音频上 ASR 会凭空生成文字。

作者的 `p3v2cf` 测试从开始到结束约 2 小时 18 分钟，期间 8 张卡上同时有 3–5 条流水线。

### 7.4 各系统的设定

下表给出每个系统的 Thinker 模型、参数文件、额外参数和设定。除特别说明外，在线脚本都是 `experiments.sst_hsmm_v1.hsc31_si_thinker`，Thinker 都是 wave17 合并模型。“h14”指 `$D0/h14/params.json`，“原版”指 `pretrained_models/Qwen3-Omni-30B-A3B-Instruct`。

| 测试目录 | 参数文件 | 额外参数 | en2zh / zh2en 设定 | 设定的来源 |
|---|---|---|---|---|
| `p3v2cf` | `v2fit/m_cf` | — | `heal@0.70` / `base@0.65` | 开发选点（`v2_cf.sh`） |
| `p3v2cf85`、`p3v2cf95` | `v2fit/m_cf` | — | 两个方向都是 `heal@0.85`、`heal@0.95` | 固定；`choice.json` 和测试脚本是手工生成的 |
| `p3hk` | h14 | 在线脚本 `hsc15_si_thinker`，`--variants heal` | θ = 0.75（来自 `h19_choice.json`） | 更早的开发选择 |
| `p3hk2` | h14 | 在线脚本 `hsc16_si_thinker` | `heal@0.60` / `pandora@0.75@0.10` | 写死在 `p3hk2_report.sh` 里 |
| `p3v2una` | `h9` | `--variant n1` | `heal@0.80` / `heal@0.80` | 固定（`v2_mk_fixed.sh`） |
| `p3v2la2` | h14（不参与决策） | `--policy la2` | `heal@0.75` 两个方向 | 固定 |
| `p3v2lacv` | h14 | `--policy la2cv` | `heal@0.75` | 固定 |
| `p3v2la3` | h14 | `--policy la3` | `heal@0.75` | 固定 |
| `p3v2hk1` / `hk2` / `hk3` | h14 | `--policy holdk` | `heal@3` / `heal@2`；`heal@6` / `heal@4`；`heal@9` / `heal@6`（数字是 k） | 固定 |
| `p3v2gs` | h14 | `--policy gate_sup` | `heal@0.75` | 固定 |
| `p3v2gj` | h14 | `--policy gate_joint` | `heal@0.75` | 固定 |
| `p3v2orc` | h14 | `--policy oracle` | `heal@0.75` | 固定 |
| `p3v2t85` | h14 | — | `heal@0.85` | 固定 |
| `p3v2lat` | h14 | — | `heal@0.60` / `heal@0.75` | 固定；作重复运行用（8.5 节） |
| `p3v2off` | h14 | `--policy holdk` | `heal@1000`（k = 1000，即读完整句才提交） | 固定（`v2_mk_ext.sh`） |
| `p3v2taf` | h14 | `--policy holdk --taf 8` | `heal@0` | 固定（`v2_mk_ext.sh`） |
| `p3v2bla2` | h14 | `--policy la2`，Thinker = 原版 | `heal@0.75` | 固定（`v2_mk_base.sh`） |
| `p3v2base` | h14 | Thinker = 原版 | `heal@0.75` | 固定（`v2_mk_base.sh`） |
| `p3v2lr` / `mlp` / `gru` / `disc` | `v2fit/m_lr` 等 | — | 见 7.2 | 开发选点 |
| `p3v2nv` / `ncv` / `nt` / `nc` | `v2fit/m_nv` 等 | `--mask-cert sq` / `v` / `a` / `qN` | 见 7.2 | 开发选点 |
| `p3v2nr` | `v2fit/m_nr` | `--const-rel` | 见 7.2 | 开发选点 |

在 fresh clone 里准备固定设定的系统时有一个陷阱。`v2_mk_fixed.sh`、`v2_mk_base.sh`、`v2_mk_ext.sh` 对每个系统做两件事：写 `$D0/<TAG>/dev/choice.json`，再调 `make_pf_report.sh` 生成测试脚本。因为这些测试脚本已经在 git 里，`make_pf_report.sh` 会以“exists”退出，而这三个脚本开了 `set -eu`，于是在第一个系统处就中止。正确做法是只执行其中写 `choice.json` 的那一行，例如：

```bash
# 出处：experiments/sst_hsmm_v1/v2_mk_fixed.sh 的 mk 函数
mkdir -p $D0/v2la2/dev
printf '{"en2zh": {"spec": "%s", "fixed": true}, "zh2en": {"spec": "%s", "fixed": true}, "prereg": "change 69"}\n' \
    "heal@0.75" "heal@0.75" > $D0/v2la2/dev/choice.json
```

`v2cf85`、`v2cf95` 的 `choice.json` 同样用这一行写出（设定分别是 `heal@0.85`、`heal@0.95`）；它们不在上述三个脚本里。

### 7.5 用队列跑完全部系统

作者用两个队列并行跑完所有 `v2*` 系统。队列文件是“名字 + 制表符 + 命令”的文本，队列执行器每次最多同时跑 K 条。

```bash
# 出处：experiments/sst_hsmm_v1/v2_queue.sh 文件头
setsid nohup bash experiments/sst_hsmm_v1/v2_queue.sh > logs/sst_hsmm_v1/v2_queue.log 2>&1 &
# 第二个队列（环境变量 Q、SD、K 来自 v2_queue.sh；作者这一行的原样没有留存）：
Q=logs/sst_hsmm_v1/v2q2/queue.tsv SD=logs/sst_hsmm_v1/v2q2 K=2 \
    setsid nohup bash experiments/sst_hsmm_v1/v2_queue.sh > logs/sst_hsmm_v1/v2_queue2.log 2>&1 &
```

队列里的命令有三种形式（取自作者的两个 `queue.tsv`）：

```bash
# a) 主系统：反事实标签、拟合、开发选点、测试一条龙
bash experiments/sst_hsmm_v1/v2_cf.sh
# b) 开发选点的系统（XF 按 7.4 的“额外参数”列填写；ch 那一行 TEST=0）
TAG=v2nv ONLINE=experiments.sst_hsmm_v1.hsc31_si_thinker PRM=eval_outputs/sst_hsmm_v1/v2fit/m_nv/params.json \
    XF="--mask-cert sq" GRID="0.85 0.80 0.75 0.70 0.65 0.60" TEST=1 bash experiments/sst_hsmm_v1/pf_pipe2.sh
# c) 固定设定的系统
bash experiments/sst_hsmm_v1/p3v2la2_report.sh
```

第一个队列（K = 3）的顺序：v2cf、v2la2、v2lacv、v2lr、v2gru、v2t85、v2gs、v2nv、v2nt、v2nr、v2ch、v2hk1、v2hk3、v2orc、v2base、v2taf、v2cf85、v2cf95。第二个队列（K = 2）：v2mlp、v2disc、v2off、v2una、v2gj、v2ncv、v2nc、v2la3、v2hk2、v2lat、v2bla2。两个队列从 2026-11-30 16:01 跑到 12-01 02:10（CET），约 10 小时。

`p3hk` 和 `p3hk2` 在队列之前已经跑完，直接执行各自的测试脚本即可：`bash experiments/sst_hsmm_v1/p3hk_report.sh > logs/sst_hsmm_v1/p3hk_report.log 2>&1`（日志名取自作者的日志目录；启动它们的那一行命令没有留存）。

### 7.6 外部系统

四个外部系统都在同样的五条件条目上运行，输出经同一个 ASR、同一个播放模拟器和同一个打分脚本处理。它们各有一个编排脚本，文件头标注 change 70。Seamless、Hy-SimulMT、Qwen3-Omni 三个系统都是“主脚本 + 补救脚本”两步：主脚本的后处理在作者的运行里出过错，最终结果由补救脚本产生。作者启动这些脚本的命令行没有留存；下面只写脚本名，实际运行时应当像其他编排脚本一样用 `setsid nohup ... > logs/sst_hsmm_v1/<脚本名>.log 2>&1 &` 放到后台（作者的日志就叫 `ext_seam.log`、`ext_xt.log`、`ext_hy.log`、`ext_hytts.log`、`ext_omni2.log`）。

**SeamlessStreaming。**

```bash
# 出处：experiments/sst_hsmm_v1/ext_seam.sh、ext_seam_post.sh
bash experiments/sst_hsmm_v1/ext_seam.sh        # 每个方向 6 个分片
bash experiments/sst_hsmm_v1/ext_seam_post.sh   # 把结果里的相对路径改成绝对路径，再做 ASR 和打分
# 每个分片执行：
$J/venvs/s2st_baselines/bin/python experiments/s2st_baselines_v1/seamless/run_seamless.py \
    --direction $d --items $D0/ext/seam/items_$d.jsonl --out $D0/ext/seam/$d --shard $k --num-shards 6
```

官方 agent 的默认设置：`source_segment_size` 320 ms，fp32，`min_starting_wait_w2vbert` 192，`decision_threshold` 0.5，`min_unit_chunk_size` 50。没有设随机种子。输入的条目文件 `$D0/ext/seam/items_<d>.jsonl` 是手工生成的，没有脚本（第 12 节）。输出 `$D0/ext/seam/run_<d>/per_item.jsonl`。

**X-Translator。**

```bash
# 出处：experiments/sst_hsmm_v1/ext_xt.sh（它调用 ext_xt_job.sh）
bash experiments/sst_hsmm_v1/ext_xt.sh
# ext_xt_job.sh 里：先在一张卡上起服务，再对两个方向各跑一次
TAG=v2xt CARD=$CARD MT=1 MT_PORT=18150 NASR=4 ASR_BASE=18051 NTTS=4 TTS_BASE=18251 \
    bash experiments/baselines_xtranslator_v1/start_servers.sh
POINT=xt-default DIR=$d ... bash experiments/baselines_xtranslator_v1/run_point.sh
```

用它发布的默认设置。TTS 没有设种子。作者的运行里有 47 条 en2zh、9 条 zh2en 没有产出，这些条目因此从主表的公共条目集里去掉（8.4 节）。输出 `$D0/ext/xt/<d>/per_item.jsonl`。约 3 小时 14 分钟，1 张卡。

**Hy-SimulMT（文本输出）+ Qwen3-TTS。**

```bash
# 出处：experiments/sst_hsmm_v1/ext_hy.sh（调用 ext_hy_job.sh）、ext_hytts.sh、ext_hytts_post.sh
bash experiments/sst_hsmm_v1/ext_hy.sh
bash experiments/sst_hsmm_v1/ext_hytts.sh
bash experiments/sst_hsmm_v1/ext_hytts_post.sh   # 给合成结果补上语言字段，再做 ASR 和打分
# ext_hy_job.sh 里：
GPU=... PORT=18816 UTIL=0.7 bash experiments/baselines_hysimulmt_v1/serve_hy.sh
$J/venvs/hysimulmt/bin/python experiments/sst_hsmm_v1/ext_hy.py --direction $d --point $p \
    --url http://127.0.0.1:18816/v1 --out $D0/ext/hy/$p
# ext_hytts.sh 里：
#   ext_hytts.py jobs -> 4 个 experiments/baselines_hysimulmt_qwen3tts_v1/tts_worker.py $R/jobs.jsonl --reserve-gib 10
#   -> ext_hytts.py assemble
```

两个工作点：`hy-std-w4`（标准模式，块长 1,600 ms，`st_wait_chunks` 4）和 `hy-sc-w4`（短块模式，块长 800 ms）。TTS 的种子是 20261112 加批次序号。输出 `$D0/ext/hytts/<工作点>/<d>/per_item.jsonl`。`ext_hy.sh` 末尾还会启动两个把 Hy-SimulMT 文本接到本文 Talker 上的测试（`p3v2hystd`、`p3v2hysc`），论文不使用它们。

**Qwen3-Omni 原生离线 S2ST。**

```bash
# 出处：experiments/sst_hsmm_v1/ext_omni2.sh、ext_omni_post.sh、ext_omni_post2.sh
bash experiments/sst_hsmm_v1/ext_omni2.sh       # 分离部署：thinker 一张卡，talker + code2wav 一张卡；2 个分片
bash experiments/sst_hsmm_v1/ext_omni_post.sh
bash experiments/sst_hsmm_v1/ext_omni_post2.sh  # 作者的打分分两次完成：第一次在 ext_score 处理浮点 WAV 时失败，修正后由这个脚本补完
```

部署配置 `experiments/s2st_baselines_v1/qwen3omni_native_split.yaml`；音色“Ethan”，种子 20261020，talker 温度 0.9。作者第一次用 `ext_omni.sh`（单卡部署）启动时因显存不足失败，论文的结果来自 `ext_omni2.sh`。输出 `$D0/ext/omni/run_<d>/per_item.jsonl`。

### 7.7 附录 B 的三个 drafter

附录 B 的表比较原版 Thinker、LM adapter、编码器 adapter 三个 drafter 在开发集 (a)、(b) 上的文本 BLEU。三者都用基线的解码方式（`si_thinker_stream --policy la2 --windows 1`），不涉及本文的提交模块。

- 编码器 adapter 一行由 6.1 节的 `wave17_chain.sh` 自动完成（它调用 `wave17_eval_orch.sh`，`ARM=enc_wise05`）。
- LM adapter 一行由 `wave14_chain.sh` 完成，输出 `eval_outputs/mist_w3po_v1/wave14/eval_unist_wise05`。
- 原版一行是更早的运行 `eval_outputs/mist_w3po_v1/wave2_S1`；本文没有找到它的启动命令。

三行解码的输入（`eval_outputs/mist_w3po_v1/wave2_S1/data/` 的条目与音频，以及它引用的 `wave1_K2K3K5/data/`）现在都在数据包 `sst_hsmm/dev_audio` 里，所以解码本身可以重做；三次原版运行和打分的缺口见 8.8 节。注意 `wave2_S1/` 既是原版一行的运行目录又是数据目录，`dev_audio` 只含其中的 `data/`。

### 7.8 附录里只用文字报告的旁支实验

附录“Voice and Talker Pipeline”“Latency Anatomy”“Development Log and Negative Results”三节里的数字来自主线之外的实验。下表给出每一条的出处，供需要核对或重跑的读者定位。表中的脚本都在 `experiments/sst_hsmm_v1/` 下（音色两条在 `experiments/voice_onset_v1/`），都已被 git 跟踪；输出目录都在 `$D0` 下，不在 git 里。“记录”一列里，iter 指 `reports/sst_hsmm_v1/iterations_20261125.zh-CN.md`，change N 指预登记文件里的第 N 次登记。

这些实验大多建立在主线更早的中间状态上（更早版本的在线脚本、更早的滤波器参数），各有自己的编排脚本；本文没有逐条核对它们的运行命令，只确认了脚本存在、报告里的数字与论文是否一致。

| 论文里的条目 | 登记 | 输出目录 | 主要脚本 | 数字所在的记录 | 与论文的数字是否一致 |
|---|---|---|---|---|---|
| 音色：Kalman 目标比整段提示的目标相似度低至多 0.01 | voice_onset 预登记，2026-11-21 | `$T/UE_mbr` 对 `$T/UE_abs` | `p1_embed.py`、`p1_train.py`、`p3_decide.py`、`p3_search.py`、`p3_orch.sh` | `reports/voice_onset_v1/P1_P3_prereg.zh-CN.md` 的“P3 测试结果” | 一致（ECAPA2 差值 −0.009 到 +0.007）。是在更早的测试流水线上测的 |
| 音色：起始门“学会了从不等待” | 同上 | `$T/UE_hmo` | 同上 | 同一文件的“P1 结果”与“变更” | 一致 |
| Latency Anatomy：单元在 0.07–0.15 秒内写对并稳定 | 无登记（诊断） | `p3h8` | `reports/sst_hsmm_v1/diag_p3h8/decomp3.py` | `diag_p3h8/decomp3.out.txt` 的 `gap_thk` 列；`failure_analysis_20261126.zh-CN.md` 第 1 节 | 一致 |
| Latency Anatomy：约一半单元再等一读 | 无登记 | — | 没有找到计算这个比例的脚本 | `method_plan_20261126.zh-CN.md` 1.1 节的表（48% / 42%） | 一致，但无法重算 |
| Latency Anatomy：半秒读入使 LAAL 降近 1 秒、BLEU 降 9–10 | change 43（P0-T） | `p0t` | `c43_orch.sh`、`p0t_analyze.py` | `p0t/p0t_result.json`；iter “change 43 结果” | 不完全一致，见 12.8 |
| 阻塞感知阈值（Weitzman） | change 45 | `p45`、`p3hk2` | `c45_orch.sh`、`hsc16_si_thinker.py`、`p45_analyze.py`、`p45_pandora_pre.py`、`p3hk2_report.sh` | iter “change 45 结果” | 一致（定性） |
| 按方向分开的无监督 HSMM | change 28–31 | `p3z`、`p3z2`、`p3s1`、`p3s2`、`p3n1` | `hs_chain.sh`、`hn_chain.sh`、`hsmm_commit3.py`、`hsmm_neural.py`、`hsmm_joint.py` | iter 第 310–360 行附近 | “都未校准”一句：只有联合模型有数字（ECE 0.310），分方向模型只有定性描述 |
| 相关性感知的发射分布 | change 32 | `h10/precheck.json` | `h5_chain.sh`、`hsmm_dep.py`、`hsc5_si_thinker.py` | iter “变更 32 CPU 预检查” | 一致（ECE 0.310 → 0.208，AUC 0.727 → 0.717） |
| 风险预算前缀规则 | change 35 | `h19r1`、`p3h8` | `he_chain.sh`、`hsc8_si_thinker.py`、`pick_h8.py`、`p3h8_report.sh` | iter “第 5 轮结果” | 一致（BLEU −2.6 到 −3.9） |
| 队列感知提交 | change 34-A | `h16s1`、`h16s2`、`p3h6s` | `hc_chain.sh`、`hsc6_si_thinker.py`、`pick_h6.py`、`p3h6s_report.sh` | iter “第 3 轮结果” | 一致（+0.22 / +0.13 秒） |
| 采样续写一致性（K = 6） | change 38 | `b38/decision.json`、`h25/precheck.json` | `h38_chain.sh`、`bench_orch.sh`、`bench_cons.py`、`hsc10_si_thinker.py`、`cons_precheck.py` | iter “change 38 结果” | AUC 一致；耗时一项不一致，见 12.8 |
| 基于后悔的提交 | change 43（P0-R） | `p0r/p0r_result.json` | `c43_orch.sh`、`hsc14_si_thinker.py`、`p0r_analyze.py`、`p0r_analyze_tok.py` | iter “change 43 结果” | BLEU 一致；AUC 的写法见 12.8 |
| 把 drafter 训练成在支持边界停下 | change 24 | `p2t`、`p3t` | `train_sap.py`、`p2t_orch.sh`、`p3t_report.sh` | iter “第 4 轮：SAP” | 0.6–0.8 秒来自第一版论文的主表；第三版的 `tab:main` 已没有这一行，见 12.8 |
| token 级强化学习、进化策略 | change 40–42 | `p0rl`、`es1`、`bi1`、`bi1b` | `p0rl_orch.sh`、`hsc11_si_thinker.py`、`es_orch.sh`、`es_make.py`、`es_analyze.py`、`bi_test_orch.sh` | iter 第 514–567 行附近 | “1.6–2.5%”的出处和含义见 12.8 |
| 字符精确的证据 | change 45（D1） | `p45` | `c45_orch.sh`、`hsc16_si_thinker.py`、`p45_analyze.py` | iter “change 45 结果” | 一致 |
| 源语未来 adapter | change 46–48、50、51 | `d3`、`d3s05`、`d3s05ff`、`d3cma`、`p3d3*` | `d3_orch.sh`、`train_d3.py`、`d3_dev.sh`、`d3_analyze.py`、`p3d3*_report.sh`、`drafter_pipe.sh`、`offline_ceiling.py` | iter 第 654–700 行附近 | 一致。0.31 / 0.34 秒只是 en2zh 的数字 |
| 前缀到整句的翻译 adapter | change 49 | `p2fx`、`p2fxff`、`p3p2fxff` | `train_p2f.py`、`chain_ff.sh`、`drafter_pipe2.sh`、`ff_pipe.sh` | iter “S3 结果” | 一致 |
| 把预判当作第五种证据 | change 54 | `aac`、`p3aac` | `s8_pipe.sh`、`hsc21_roll.py`、`hsmm_p2f.py`、`hsc21_si_thinker.py`、`p3aac_report.sh` | iter “S8 结果” | 一致 |
| 最小贝叶斯风险起草 | change 52、53 | `p3hkm`、`p3hkc` | `p3hkm_report.sh`、`p3hkc_report.sh`、`hsc19b_si_thinker.py`、`hsc20_si_thinker.py` | iter 第 724–745 行附近 | 基本一致（时延 +0.115 / +0.140 秒，论文写 0.12–0.14） |

---

## 8. 打分与统计

### 8.1 质量指标

| 指标 | 定义 | 实现 |
|---|---|---|
| ASR-BLEU | 对输出语音做 ASR，转写与参考译文算语料级 BLEU | ASR：`evaluation/asr_transcribe.py`（英文 `openai/whisper-large-v3`，中文 Paraformer-zh）；BLEU：`experiments/mist_w3po_v1/voicecond/wave2_s1_score.py` 的 `Bleu` 类 |
| BLEU（文本 BLEU） | Thinker 已提交文本与参考译文的语料级 BLEU | 同一个 `Bleu` 类 |
| COMET | wmt22-comet-da，输入是（源文本、ASR 转写、参考译文）。论文表里的 COMET 列是 ASR-COMET × 100 | `experiments/sst_hsmm_v1/pf_comet_score.py` |

BLEU 用 sacreBLEU 2.5.1，中文 tokenizer 为 `zh`，英文为 `13a`。计算前先做 `evaluation/text_metrics.py` 的 `normalize_for_bleu`：NFKC、英文小写、去标点（英文保留撇号）、中文用 OpenCC 转成简体。每个条件单独算语料级 BLEU，再对五个条件等权平均。

ASR 输入是只保留语音段的输出音频（`reports/uniss_si_v4/speech_only.py` 生成），见 7.3 节第 (5) 步。

### 8.2 时延

所有系统的输出块都交给同一个播放模拟器（`experiments/voice_onset_v1/s0_apply.py --policy dip`，底层是 `experiments/voice_onset_v1/playout.py`）：一个块要等写出时刻和前一块播放结束两者中较晚的那一个才开始播放。输出单元是英文词或中文字。两种 speech LAAL 都按 Papi et al. (2022) 的 LAAL 公式计算，区别在于每个单元的时刻怎么取（定义写在 `eval_outputs/mist_w3po_v1/speech_laal_v1/analysis_20261112/laal_defs.py` 的文件头，该文件被强制跟踪）：

- D1：单元所在语音块**开始播放**的时刻；
- D2：该单元**被说完**的时刻，一个块里的 n 个单元在这个块的播放时段内均匀分布（第 k 个单元取 (k+1)/n 处），函数 `laal_unitwise`。

**论文所有表和图里的 LAAL 都是 D2**（`v2_boot.py` 的指标名 `d2`）。论文正文和附录把它描述成“from each unit's playback start”，这与代码不一致，以代码为准（第 12 节）。

外部系统自己合成语音，没有“写出时刻”这个概念。`experiments/sst_hsmm_v1/ext_score.py` 先把它们的输出整理成同样的块格式（离线系统记为在源语音结束时写出一个块），再送进同一个模拟器：

```bash
# 出处：experiments/sst_hsmm_v1/ext_score.py 文件头
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ext_score --run <运行目录> --dir en2zh
```

### 8.3 剔除的条目

- `experiments/voice_onset_v1/p3_score.py:28`：`DROP = {"rsc__en2zh-02-health_003"}`（连同它的加噪版本）。
- `experiments/mist_w3po_v1/voicecond/test_score.py:24`：`EXCL = {"en2zh": {"e031_0004"}, "zh2en": set()}`，三个 OBSI 条件各去掉这一个窗口。

`v2_zero.py` 的 `drop` 项报告了保留与去掉 `health_003` 两种情况下的数字（`paper/sst_hsmm_iclr_v3/data/zero.json`）。

### 8.4 配对 bootstrap

论文所有带区间的差值都来自 `experiments/sst_hsmm_v1/v2_boot.py`：

```bash
# 出处：experiments/sst_hsmm_v1/v2_boot.py 文件头与 argparse
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_boot --ref <参照系统> --sys <系统 1> <系统 2> ... \
    --unit pair --n 1000 --out <json>
```

- 系统名的写法：`B_b`；`p3...`（`$D0` 下的测试目录）；`ext:<路径>`（外部系统，路径里可以带 `{d}`）。
- 条目集 = 命令里列出的所有系统都有输出的条目，再减去 8.3 节的剔除项。所以**同一个系统在不同的 bootstrap 文件里绝对数值可能略有不同**，取决于一起列出了哪些系统。
- 重采样单位（`--unit pair`）是“同一段源语音”：一句 RealSI 的干净版与加噪版是一个簇，一个 OBSI 窗口的三个条件是一个簇。每次重采样重新算每个条件的语料级 BLEU 和五条件平均。
- 1,000 次重采样，种子 20261130，报告 2.5% 和 97.5% 分位数。
- 脚本拒绝覆盖已有输出文件。

**第二版的 bootstrap 文件**（供附录各表使用）由 `paper/sst_hsmm_iclr_v3/scripts/collect_v2.sh` 生成。注意这个脚本写的是 `paper/sst_hsmm_iclr_v2/data/`；第三版的 `data/` 是从第二版复制过来再加上 `v3/` 子目录。它依次生成：

| 文件 | `--ref` | `--sys` |
|---|---|---|
| `boot_main.json` | `p3v2cf` | `B_b p3v2la2 p3v2la3 p3v2hk1 p3v2hk2 p3v2hk3 p3v2lacv p3v2gs p3v2gj p3v2taf p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3hk p3v2t85 p3hk2 p3v2lat p3v2orc p3v2off p3v2cf85 p3v2cf95` 加 5 个外部系统 |
| `boot_abl.json` | `p3hk` | `p3v2nv p3v2ncv p3v2nt p3v2nc p3v2nr` |
| `boot_base.json` | `p3v2bla2` | `p3v2base B_b`（第三版不用） |
| `boot_main_rec.json` | `p3v2cf`，`--unit rec` | `p3v2cf p3hk`（第三版不用） |

5 个外部系统的写法：`"ext:ext/seam/run_{d}" "ext:ext/xt" "ext:ext/hytts/hy-std-w4" "ext:ext/hytts/hy-sc-w4" "ext:ext/omni/run_{d}"`。

**在 fresh clone 里不能直接运行 `collect_v2.sh`**：`paper/sst_hsmm_iclr_v2/data/` 被 git 跟踪，已经有 `boot_main.json` 等文件，脚本开头的检查会让它立即退出。第三版需要的两个文件按脚本里的原命令单独执行（出处：`collect_v2.sh`；只把输出目录换成新目录，`boot` 函数和 `EXT` 见下面的代码块）：

```bash
P2=eval_outputs/sst_hsmm_v1/v2stats_repro; mkdir -p $P2
SYS=(B_b p3v2la2 p3v2la3 p3v2hk1 p3v2hk2 p3v2hk3 p3v2lacv p3v2gs p3v2gj p3v2taf p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3hk \
     p3v2t85 p3hk2 p3v2lat p3v2orc p3v2off p3v2cf85 p3v2cf95 "${EXT[@]}")
boot --ref p3v2cf --sys "${SYS[@]}" --out $P2/boot_main.json
boot --ref p3hk --sys p3v2nv p3v2ncv p3v2nt p3v2nc p3v2nr --out $P2/boot_abl.json
```

**第三版正文用的 bootstrap 文件**在 `$D0/v2stats/v3main/`，由 `paper/sst_hsmm_iclr_v3/scripts/collect_v3.sh` 复制到 `data/v3/`。生成它们的 `v2_boot` 命令**没有写在任何脚本里**（当时的日志在 `$L/v3ladder/`）。下面是根据各 JSON 文件里记录的 `ref` 和系统清单，以及 `collect_v3.sh` 文件头的说明重建的：

```bash
# 重建。系统清单读自各 JSON 的 ref 与 sys 字段（顺序与文件里一致），--unit / --n 读自 unit / n_boot 字段。
# 路线 A 里输出写到新目录，避免与随仓库的副本冲突（v2_boot 拒绝覆盖）。
V=eval_outputs/sst_hsmm_v1/v2stats/v3main_repro; mkdir -p $V
PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
EXT=("ext:ext/seam/run_{d}" "ext:ext/xt" "ext:ext/hytts/hy-std-w4" "ext:ext/hytts/hy-sc-w4" "ext:ext/omni/run_{d}")
boot() { PYTHONPATH=. OMP_NUM_THREADS=8 $PYQ -m experiments.sst_hsmm_v1.v2_boot --unit pair --n 1000 "$@"; }

# boot_main_v3.json：主表、图 1。参照 = ASC
boot --ref p3v2cf --sys B_b p3v2bla2 p3v2base p3v2la2 p3v2la3 p3v2hk1 p3v2hk2 p3v2hk3 p3v2lacv p3v2gs p3v2gj \
    p3v2taf p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3hk p3v2t85 p3hk2 p3v2lat p3v2orc p3v2off p3v2cf85 p3v2cf95 \
    "${EXT[@]}" --out $V/boot_main_v3.json

# ladder_ref_<R>.json：阶梯表每一步的差值。--sys = {B_b p3v2bla2 p3v2base p3v2la2 p3v2lacv p3v2una p3v2lr p3hk p3v2cf} 去掉 R，再加 5 个外部系统
L9=(B_b p3v2bla2 p3v2base p3v2la2 p3v2lacv p3v2una p3v2lr p3hk p3v2cf)
for R in B_b p3v2bla2 p3v2la2 p3v2una p3hk p3v2base; do
  S=(); for x in "${L9[@]}"; do [ $x = $R ] || S+=($x); done
  boot --ref $R --sys "${S[@]}" "${EXT[@]}" --out $V/ladder_ref_$R.json
done

# boot_rq3.json：图 3。参照 = 记录标签的 ASC，不含外部系统
boot --ref p3hk --sys p3v2nv p3v2ncv p3v2nt p3v2nc p3v2nr p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3v2cf --out $V/boot_rq3.json
```

`v2_boot` 读 B 和 N 时用的是命令里第一个 `p3*` 测试目录下的 `play/B_b_<d>.jsonl`、`play/N_<d>.jsonl`（每个测试流水线都会对 B 和 N 各跑一次播放模拟器），以及 7.1 节末尾列出的 B、N 文件；读外部系统时用 `$D0/<路径>/per_item.jsonl`。

因为主表和阶梯表的命令都带上了外部系统，它们的条目集是“所有系统共有的条目”：en2zh 五个条件各 345 / 345 / 573 / 566 / 567 条，zh2en 各 430 / 429 / 678 / 673 / 672 条，比 1.3 节的名义条数少，主要是因为 X-Translator 缺了一些条目。`boot_rq3.json` 不含外部系统，条目更多。

### 8.5 COMET、重复运行、正文里零散引用的数字

**COMET。**

```bash
# 出处：paper/sst_hsmm_iclr_v3/scripts/collect_v2.sh（S=$D0/v2stats，P=paper/sst_hsmm_iclr_v2/data，SYS 同上，g = 空闲最多的卡）。
# 路线 A 里把 S、P 换成上面的 $P2
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_comet_dump --out $S/comet_dump.jsonl p3v2cf "${SYS[@]}"
CUDA_VISIBLE_DEVICES=$g HF_HOME=$J/cache/huggingface $J/venvs/comet/bin/python \
    experiments/sst_hsmm_v1/pf_comet_score.py --dump $S/comet_dump.jsonl --out $P/comet.json
```

输出 `comet.json`（每个系统每个方向的 ASR-COMET 和文本 COMET）和 `comet.json.rows.jsonl`（逐条分数，24 MB）。第三版新增的两个系统（`p3v2bla2`、`p3v2base`）的 COMET 没有重新计算，所以阶梯表里没有 COMET 列。

**正文里引用、但数据文件不在 git 里的四个 bootstrap。** 它们在 `$D0/v2stats/` 下，生成命令没有留存；下表的 `ref` 和 `sys` 读自文件本身。

| 文件 | `--ref` | `--sys`（论文用到的） | 论文里的位置 |
|---|---|---|---|
| `boot_final_rep.json` | `p3hk2` | `p3v2lat` | 附录“Run-to-run variation”的 en2zh 数字（两者 en2zh 都是 `heal@0.60`） |
| `boot_final_rep2.json` | `p3hk` | `p3v2lat` | 同一段的 zh2en 数字（两者 zh2en 都是 θ = 0.75） |
| `boot_final_lacv.json` | `p3v2lacv` | `p3v2cf85 p3v2cf95 p3v2la3 p3v2taf` | 附录里 LA-2+CV 与 ASC θ = 0.85 / 0.95、LA-3、TAF 的比较 |
| `boot_final_la3.json` | `p3v2la3` | `p3v2cf95` | 附录里 LA-3 与 ASC θ = 0.95 的比较 |

重复运行与原运行的在线脚本版本不同（`hsc16`/`hsc15` 对 `hsc31`），提交逻辑相同；论文把两者的差当作运行间噪声的估计。

```bash
# 重建：ref 与 sys 读自四个文件本身（unit pair，n_boot 1000）；boot 函数见 8.4 节
S2=eval_outputs/sst_hsmm_v1/v2stats_repro; mkdir -p $S2
boot --ref p3hk2 --sys p3v2lat --out $S2/boot_final_rep.json
boot --ref p3hk --sys p3v2lat --out $S2/boot_final_rep2.json
boot --ref p3v2lacv --sys p3v2cf85 p3v2cf95 p3v2la3 p3v2taf --out $S2/boot_final_lacv.json
boot --ref p3v2la3 --sys p3v2cf95 --out $S2/boot_final_la3.json
```

### 8.6 校准、数据效率、标签审计

- **留出校准（校准表、图 4 左）。** 每个 `v2fit fit` 在留出的 20% 句子上写 `heldout.json`：ECE（10 个等宽箱）、NLL、Brier、AUC，以及按句聚类的 bootstrap 区间。`collect_v2.sh` 把 `$D0/v2fit/{m_*,eff_*}/heldout.json` 合并成 `data/heldout.json`。留出集共 54,285 个“位置 × 读”实例。
- **数据效率。** 同一文件里的 `eff_*` 条目。
- **标签分歧。** `data/cf_audit.json` 是 `$D0/v2fit/cf_audit.json` 的副本（6.5 节）。
- **在策略校准（图 4 右、正文 RQ3）。** 先对 pfb0 的开发运行（θ = 0.75）做“决策之前冻结”的反事实解码，再统计：

```bash
# 出处：experiments/sst_hsmm_v1/v2_cfb.sh；v2_onpol.py 文件头
bash experiments/sst_hsmm_v1/v2_cfb.sh          # cf_decode --before，12 个分片 -> $D0/v2fit/cfb/
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_onpol --out eval_outputs/sst_hsmm_v1/v2stats/onpol.json
```

  这一项评估的是 pfb0（h14 参数、θ = 0.75）在开发集上的行为，不是主系统 `p3v2cf` 在测试集上的行为。`v2_cfb.sh` 要 GPU，并读 pfb0 的开发运行（以及它们指向的 cvdev / edev 音频，分别在 `dev_audio`、`verifier_data` 包里）；它的输出 `v2fit/cfb/` 和 pfb0 的开发运行都在数据包 `sst_hsmm/analysis_inputs` 里，所以 `v2_onpol` 一步可以不用 GPU 单独重算（路线 C 的 C3）。

- **不需要 GPU 的几项统计**（提交落在 token 边界的比例、愈合触发次数、`health_003` 敏感性、后验的前缀单调性、rollout 的位置统计）：

```bash
# 出处：experiments/sst_hsmm_v1/v2_zero.py 文件头
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_zero --out eval_outputs/sst_hsmm_v1/v2stats/zero.json
```

  它读 `p3h8`、`p3x`、`p3hk` 等测试目录（`tok`、`heal`、`drop` 三项；`p3h8`、`p3x` 不在论文的表图里，只有这里用到），这些目录的非音频文件在数据包 `sst_hsmm/hk_test_outputs` 里（含 `heal` 读的 `p3hk/thinker_<d>_<k>/job_*.combo.json`）；`drop` 项另读 B、N 的打分输入（`test_robust_scoring`）。`mono` 读 pfb0 的开发运行，`book` 读 `v2fit/seqs.pkl`，两者在数据包 `sst_hsmm/analysis_inputs` 里。`tok` 项要加载 `pretrained_models/Qwen3-Omni-30B-A3B-Instruct` 的 tokenizer。所以有了这几个包，`v2_zero` 可以不用 GPU 原样运行（路线 C 的 C5'）。作者的 `zero.json` 也在 `analysis_inputs` 里（`v2stats/zero.json`），与 git 里的 `paper/sst_hsmm_iclr_v3/data/zero.json` 相同。

### 8.7 计入计算时间的时延（附录计算表、RQ4）

测试流水线里 Thinker 的各个请求是批量并发执行的，记录的时延不含计算时间。附录的计算表用单流重放来估计：

```bash
# 出处：experiments/sst_hsmm_v1/v2_rt.sh
bash experiments/sst_hsmm_v1/v2_rt.sh
# 对每个方向、三种策略各执行一次（一张卡、一条流、逐读重放已记录的轨迹）：
"${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.rt_bench \
    --root <p3v2la2 | p3v2lacv | p3hk> --policy <la2 | la2cv | asc> --direction $d \
    --out $D0/v2rt/rt_<策略>_$d.jsonl
# 另对每个方向 10 条（RealSI 干净的前 5 条、OBSI ood1 的前 5 条）单条运行 Talker，测合成的实时率

# 出处：experiments/sst_hsmm_v1/ca_latency.py 文件头
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ca_latency --out eval_outputs/sst_hsmm_v1/v2stats/ca_latency.json
```

重放的子集是每个方向 RealSI 干净条件和 OBSI ood1 条件各自按 id 排序的前 100 条。每一读记录生成耗时、滤波器耗时和 DeepFilterNet3 的 CPU 耗时；`ca_latency.py` 假设各读串行处理（慢的一读会推迟下一读），Talker 按实测实时率合成，把推迟后的写出时刻重新送进播放模拟器。

两点说明：表里“ASC”一行重放的是 **`p3hk`**（记录标签版本）的轨迹，不是主系统 `p3v2cf`；这些耗时是在作者的 H200 上、单流独占一张卡时测得的，换硬件后绝对数值会变。

### 8.8 附录 B 的表

```bash
# 出处：experiments/mist_w3po_v1/voicecond/wave17_chain.sh 的最后一步
$PYQ experiments/mist_w3po_v1/voicecond/wave17_score.py --out eval_outputs/mist_w3po_v1/wave17/summary.json
```

表里的 24 个数取自 `summary.json` 的 `[方向][a|b][clean|noisy]["text"]`，三行分别是其中的 `base`、`unist_wise05`、`enc_wise05`。这张表是手工填进 `sections/appendix_a.tex` 的，没有生成脚本。`wave17_score.py` 启动时会做一次自检，要求更早几轮实验（内部名 wave5、wave14）的输出和汇总文件存在：它读 `wave5/M/eval_erm_wise05`（另一个不在论文里的 adapter 的运行）、`wave5/base_rerun{1,2}`（原版的两次重复运行）、`wave2_S1` 的原版运行输出，并要求 `erm_wise05` 的结果与 `wave5/M/summary_erm_wise05.json`（小文件里有）逐位相同。**2026-12-21 起可以原样运行**：这些运行输出（`wave2_S1`、`wave5/M/eval_erm_wise05`、`wave5/base_rerun{1,2}`、`wave14/eval_unist_wise05`、`wave17/eval_enc_wise05`、`wave17/eval_enc` 的全部非音频文件）从 S3 上的项目副本找回，放在数据包 `sst_hsmm/appendix_b_runs`（zstd，7.2 MB，134 个文件）。S3 不保存软链接，解包后要补上评测脚本当时建的 `data` 链接，再跑：

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data --include "sst_hsmm/appendix_b_runs*"
zstd -dc hf_data/sst_hsmm/appendix_b_runs-00000.tar.zst | tar -xf -          # 在 $R 里
cd eval_outputs/mist_w3po_v1
ln -s ../../../wave2_S1/data wave5/M/eval_erm_wise05/data                      # 同 wave5_m_eval.sh 第 27 行
for r in wave14/eval_unist_wise05 wave17/eval_enc_wise05 wave17/eval_enc wave5/base_rerun1 wave5/base_rerun2; do
  [ -e $r/data ] || ln -s ../../wave2_S1/data $r/data; done                   # 同 wave14_eval.sh、wave17_eval.sh
cd $R
command mv -n eval_outputs/mist_w3po_v1/wave17/summary.json eval_outputs/mist_w3po_v1/wave17/summary.author.json   # 小文件里的原件留作对照
$PYQ experiments/mist_w3po_v1/voicecond/wave17_score.py --out eval_outputs/mist_w3po_v1/wave17/summary.json
```

自检用到的 `wave5/M/summary_erm_wise05.json`、`wave14/summary.json` 和 `wave17/summary.json` 在小文件 `docs/reproduce/artifacts/sst_hsmm/eval_outputs/` 里。2026-12-21 在只含 git 文件、小文件和这个数据包的目录里实测：两项自检都通过（各 180 个值），输出的 `summary.json` 和作者的原件完全相同。三个 drafter 的解码本身仍要 GPU（输入在 `dev_audio`）。

这张表的统计口径与正文不同：区间是对句子（或流）做 2,000 次重采样、随机种子 0 得到的，不是 8.4 节的簇配对 bootstrap；“原版”一行的点估计来自单次运行，而正文引用的区间是相对三次原版运行的平均值算的。

---

## 9. 表图对照

下表列出第三版 PDF 里实际出现的每一张表和图。“数据文件”一列的路径相对于 `paper/sst_hsmm_iclr_v3/`；“上游”一列是这些数据文件由什么生成。

| 编号 | LaTeX 标签 | 文件 | 制表脚本 | 数据文件 | 上游 |
|---|---|---|---|---|---|
| 表 1 | `tab:main` | `generated/tab_main_v3.tex` | `scripts/tables_v3.py` | `data/v3/boot_main_v3.json`、`data/comet.json` | 8.4 的 `boot_main_v3`；8.5 的 COMET |
| 表 2 | `tab:ladder` | `generated/tab_ladder_v3.tex` | `scripts/tables_v3.py` | `data/v3/ladder_ref_{B_b,p3v2bla2,p3v2la2,p3v2una,p3hk,p3v2base}.json`、`data/v3/boot_main_v3.json` | 8.4 的 `ladder_ref_*` |
| 图 1 | `fig:frontier` | `figures/teaser_v3.pdf` | `scripts/tables_v3.py` | `data/v3/boot_main_v3.json` | 同表 1 |
| 图 2 | `fig:overview` | `sections/method.tex` 里的 TikZ | — | — | 示意图，无数据 |
| 图 3 | `fig:forest` | `figures/rq3_forest_v3.pdf` | `scripts/tables_v3.py` | `data/v3/boot_rq3.json` | 8.4 的 `boot_rq3` |
| 表 3（附录 B） | `tab:enc` | 手工写在 `sections/appendix_a.tex` | 无 | `eval_outputs/mist_w3po_v1/wave17/summary.json`（随仓库提供，在 `docs/reproduce/artifacts/sst_hsmm/` 下） | 8.8 |
| 附录表 | `tab:cellsbb` | `generated/tab_cells_bb_v3.tex` | `scripts/tables_v3.py` | `data/v3/ladder_ref_*.json` | 8.4 |
| 附录表 | `tab:full` | `generated/tab_full.tex` | `scripts/tables_v2.py` | `data/boot_main.json`、`data/comet.json` | `scripts/collect_v2.sh` |
| 附录表 | `tab:delta` | `generated/tab_delta.tex` | `scripts/tables_v2.py` | `data/boot_main.json` | `scripts/collect_v2.sh` |
| 附录表 | `tab:cells` | `generated/tab_cells.tex` | `scripts/tables_v2.py` | `data/boot_main.json` | `scripts/collect_v2.sh` |
| 图 4 | `fig:rel` | `figures/reliability_v3.pdf` | `scripts/tables_v3.py` | `data/heldout.json`（键 `ml`、`h14r`、`lr`）、`data/onpol.json` | 6.4 的 `v2fit`；8.6 的 `v2_onpol` |
| 附录表 | `tab:calib` | `generated/tab_calib.tex` | `scripts/tables_v2.py` | `data/heldout.json` | 6.4 |
| 附录表 | `tab:abl` | `generated/tab_abl.tex` | `scripts/tables_v2.py` | `data/boot_abl.json` | `scripts/collect_v2.sh` |
| 附录表 | `tab:compute` | `generated/tab_compute.tex` | `scripts/tables_v2.py` | `data/ca_latency.json` | 8.7 |

正文和附录里不经制表脚本、直接写进 `.tex` 的数字，及其来源：

| 位置 | 内容 | 来源文件 |
|---|---|---|
| 附录“Additional Results”里讨论其他提交规则的一段 | ASC θ = 0.85 / 0.95 与 LA-2+CV、LA-3、TAF 的比较 | `$D0/v2stats/boot_final_lacv.json`、`boot_final_la3.json`（随仓库提供，在 `docs/reproduce/artifacts/sst_hsmm/eval_outputs/sst_hsmm_v1/v2stats/`） |
| 附录“Run-to-run variation” | 重复运行的差值 | `$D0/v2stats/boot_final_rep.json`、`boot_final_rep2.json`（随仓库提供，同上） |
| 附录“数据效率”一段 | 各训练比例下的留出 NLL | `data/heldout.json` 的 `eff_*` |
| 正文实验部分 | 两种标签的分歧率 11.3% | `data/cf_audit.json` |
| 附录各处 | token 边界比例、愈合次数、`health_003` 敏感性、位置统计 | `data/zero.json` |
| 附录 B 正文 | 编码器 adapter 相对原版的差值与区间 | `eval_outputs/mist_w3po_v1/wave17/summary.json`（随仓库提供，在 `docs/reproduce/artifacts/sst_hsmm/` 下） |

`paper/sst_hsmm_iclr_v3/` 里有一些第三版**不使用**的文件，是前两版留下的：`sections/appendix_v1_backup.tex`（`main.tex` 没有引入它）、`generated/tab_main.tex`、`generated/tab_cells_b.tex`、`generated/tab_rules_v3.tex`、`figures/frontier.pdf`、`figures/frontier_v2.pdf`、`data/results.json`、`data/boot_base.json`、`data/boot_main_rec.json`、`data/boot_lacvref_t85.json`，以及 `scripts/collect.py`、`scripts/frontier.py`、`scripts/tables.py`。

---

## 10. 重新生成表图并编译 PDF

**只用 clone 里的文件就能完成这一节。**

```bash
cd paper/sst_hsmm_iclr_v3

# 1) 重新生成表和图（任何装了 matplotlib 的 Python 3；脚本用自身位置定位 data/，在哪个目录运行都可以）
python scripts/tables_v2.py     # 写 generated/tab_{main,delta,cells,full,calib,abl,compute}.tex 和 figures/frontier_v2.{pdf,png}
python scripts/tables_v3.py     # 写 generated/tab_{main,ladder,cells_bb,rules}_v3.tex 和 figures/{teaser,rq3_forest,reliability}_v3.{pdf,png}

# 2) 编译
tectonic main.tex               # 作者用的是 Tectonic 0.15.0；输出 main.pdf，21 页
```

两个制表脚本直接覆盖 `generated/` 和 `figures/` 下的同名文件；运行后用 `git diff --stat paper/sst_hsmm_iclr_v3/generated` 可以确认生成的表与仓库里的一致。图是 PDF，matplotlib 版本不同会导致二进制差异，这不代表数值变了。

编译只需要 `main.tex`、`sections/`、`generated/`、`figures/`、`references.bib`、`math_commands.tex` 和四个模板文件；`data/` 和 `scripts/` 不参与编译。在一份只含被跟踪文件的干净副本上编译通过：21 页，没有未定义的引用，BibTeX 有一条警告。

如果是从头复现了全部实验，则在第 1 步之前要先把新结果放进 `data/`。作者当时用的是两个收集脚本：

```bash
bash paper/sst_hsmm_iclr_v3/scripts/collect_v2.sh    # 写 paper/sst_hsmm_iclr_v2/data/，并且会自己跑四个 v2_boot 和 COMET
bash paper/sst_hsmm_iclr_v3/scripts/collect_v3.sh    # 把 $D0/v2stats/v3main 的 8 个 JSON 复制到 paper/sst_hsmm_iclr_v3/data/v3/
```

两个脚本都拒绝覆盖已有文件，而它们的目标文件在 git 里都已存在，所以**在 clone 里两者都会立即退出**。按 8.4、8.5 节把结果写到 `*_repro` 目录后，直接复制（本文给出）：

```bash
P=paper/sst_hsmm_iclr_v3/data
cp eval_outputs/sst_hsmm_v1/v2stats/v3main_repro/*.json $P/v3/
cp eval_outputs/sst_hsmm_v1/v2stats_repro/{boot_main,boot_abl,comet}.json $P/
cp eval_outputs/sst_hsmm_v1/v2stats_repro/comet.json.rows.jsonl $P/        # pf_comet_score 在 comet.json 旁边写的逐条分数
cp eval_outputs/sst_hsmm_v1/v2stats/ca_latency.json $P/                     # 8.7 节
git diff --stat paper/sst_hsmm_iclr_v3/data
```

`heldout.json`、`cf_audit.json` 来自滤波器拟合（6.4、6.5 节），重训后用 `collect_v2.sh` 里那段内联 Python（把 `$D0/v2fit/{m_*,eff_*}/heldout.json` 合并，去掉 `config` 键）和 `cp` 生成；`onpol.json`、`zero.json` 的来源见 8.6 节（前者可按路线 C 的 C3 不用 GPU 重算）。`collect_v2.sh` 还会复制 `$D0/v2stats/boot_lacvref_t85.json`，第三版不用它，生成命令也没有留存。

---

## 11. 核对用的数字

复现后的结果应当与下面的数字接近。Thinker 是贪心解码，但 vLLM 的批处理使结果不是逐位可复现的；Talker 是采样解码。作者自己的重复运行给出的差异是 ASR-BLEU −0.10 [−0.29, +0.09] 和 −0.04 [−0.49, +0.39]，speech LAAL 不超过 0.015 秒（8.5 节），可以把这当作“复现成功”的容差。

**表 1（五条件平均；每个方向四列：ASR-BLEU / BLEU / COMET / LAAL 秒）。** 出处：`generated/tab_main_v3.tex`。

| 系统 | en2zh | zh2en |
|---|---|---|
| B | 33.33 / 37.03 / 77.1 / 3.36 | 22.95 / 24.04 / 74.1 / 3.76 |
| ASC（开发选点） | 34.69 / 38.22 / 78.5 / 3.23 | 25.68 / 26.41 / 76.3 / 3.75 |
| ASC θ = 0.85 | 35.53 / 38.94 / 78.9 / 3.63 | 26.09 / 27.14 / 76.6 / 4.14 |
| ASC θ = 0.95 | 35.85 / 39.41 / 79.5 / 4.09 | 26.43 / 27.52 / 77.0 / 4.53 |
| SeamlessStreaming | 23.74 / 27.06 / 62.6 / 3.33 | 16.17 / 16.68 / 68.3 / 3.93 |
| X-Translator | 28.84 / 31.20 / 74.1 / 4.19 | 19.08 / 20.48 / 72.3 / 4.06 |
| Hy-SimulMT 标准 | 30.00 / 31.29 / 76.9 / 3.33 | 19.62 / 22.71 / 75.3 / 3.74 |
| Hy-SimulMT 短块 | 28.24 / 29.46 / 75.0 / 2.99 | 18.35 / 20.53 / 73.3 / 3.54 |
| 同一 drafter，离线 | 36.59 / 40.03 / 80.4 / 6.32 | 27.02 / 27.94 / 77.7 / 6.14 |
| Qwen3-Omni 原生 | 36.40 / 39.64 / 80.5 / 6.29 | 25.09 / 26.92 / 75.9 / 6.12 |

**表 2（相对上一步的差值；ΔASR-BLEU [95% 区间]，ΔLAAL 秒）。** 出处：`generated/tab_ladder_v3.tex`。

| 步骤 | en2zh | zh2en |
|---|---|---|
| + 边界愈合、语速、音色 | +0.61 [+0.20, +0.99]，−0.04 | +0.07 [−0.49, +1.02]，+0.01 |
| + 编码器 adapter | +0.39 [−0.19, +1.04]，0.00 | +1.59 [+0.74, +2.38]，−0.07 |
| + 存活提交模块（替换 LA-2） | +0.37 [−0.16, +0.90]，−0.09 | +1.05 [+0.53, +1.64]，+0.06 |
| 　其中：证书 + 潜状态模型，最大似然 | +0.21，+0.09 | +0.72，+0.12 |
| 　其中：+ 锚定 | +0.14，−0.14 | +0.32，−0.02 |
| 　其中：+ 反事实标签 | +0.02，−0.04 | +0.01，−0.03 |
| 完整系统 − B | +1.36 [+0.73, +2.05]，−0.13 [−0.18, −0.07] | +2.71 [+1.90, +3.99]，0.00 [−0.07, +0.06] |

**校准表（留出集，54,285 个实例；ECE / NLL / Brier / AUC）。** 出处：`generated/tab_calib.tex`。

| 估计器 | 数值 |
|---|---|
| 最大似然 | 0.311 / 1.349 / 0.324 / 0.727 |
| 锚定滤波器 | 0.084 / 0.639 / 0.212 / 0.744 |
| 只用判别项的滤波器 | 0.017 / 0.594 / 0.202 / 0.751 |
| 逻辑回归 | 0.014 / 0.590 / 0.202 / 0.750 |
| MLP | 0.017 / 0.584 / 0.200 / 0.756 |
| GRU | 0.027 / 0.599 / 0.204 / 0.748 |

反事实标签版本（`m_cf`）的留出指标：ECE 0.077，NLL 0.627，AUC 0.748。

**计算表（每读计算耗时的中位数 / 95 分位，毫秒；Thinker 侧实时率；LAAL：不计计算 → 计 Thinker 计算 → 再计 Talker 合成，秒）。** 出处：`generated/tab_compute.tex`。

| 策略 | en2zh | zh2en |
|---|---|---|
| LA-2 | 72 / 114；3.19 → 3.27 → 3.82 | 78 / 123；3.67 → 3.75 → 4.53 |
| LA-2+CV | 259 / 550；3.55 → 3.77 → 4.40 | 280 / 550；4.03 → 4.29 → 5.23 |
| ASC | 270 / 571，实时率 0.29；3.15 → 3.38 → 3.91 | 364 / 679，实时率 0.38；3.79 → 4.12 → 4.99 |

**中间产物的核对点。**

| 产物 | 作者的数值 |
|---|---|
| `data/unist_simul_v1` 行数；质量索引行数 | 1,074,450；780,997 |
| 编码器 adapter 训练行数 | en2zh 103,236；zh2en 105,253 |
| verifier 训练混音数 | 16,000 |
| h1 rollout 的位置序列数 | en2zh 82,343；zh2en 55,491 |
| 标签审计的实例数；两种标签的分歧率（`data/cf_audit.json`） | 280,556；总体 11.33%，en2zh 11.47%，zh2en 11.13% |
| 测试条目（五条件，`$T/UE_abs/data`） | en2zh 2,447；zh2en 2,896 |
| 主表的公共条目数（五个条件） | en2zh 345 / 345 / 573 / 566 / 567；zh2en 430 / 429 / 678 / 673 / 672 |

---

## 12. 复现缺口

本节如实列出做不到或要多花功夫的事。2026-12-20 起，作者的模型仓库、数据集仓库（2.5 节）和随仓库的小文件（12.4 节）补上了原来的大部分缺口；下面的表按这个状态更新。12.1 是仍然存在的硬障碍（含 2026-12-20 新上传的 `dev_audio`、`test_robust_scoring`、`v2_test_outputs`、`hk_test_outputs`、`analysis_inputs` 五个包解决了什么、还缺什么），12.2–12.5 可以由作者补文件或由读者多花功夫解决，12.6–12.8 是需要知道的偏差。

### 12.1 依赖非公开数据或未发布产物

**已由发布物解决的（保留在这里供对照）：**

| 原来的缺口 | 现在 |
|---|---|
| Talker T1c、音色编码器 V1、音色滤波器、编码器 adapter、LM adapter、verifier LoRA 没有发布 | 都在模型仓库（2.5 节）。V1 和两个 adapter 仍然不能重训，见下表；T1c 现在可以重训（6.6 节） |
| `stats.json` 不在 git 里，测试集、开发孪生、verifier 混音都要读它 | 文件本身仍不发布；读它的构建步骤的产物（测试集、开发孪生、verifier 的 16,000 个混音）已在数据包里，这些步骤可以跳过（5.3 节的表） |
| `ood_single_build.py build` 要 AliMeeting、AMI 和自建数据 | 建好的 `ood_single_v1/`（含 OOD-3）在数据包 `sst_hsmm/test_dev_bench` 里 |
| `wave14_data.py`、`data.py` 的排除清单要非公开的评测数据目录 | 两者的输出在数据包 `sst_hsmm/wave14_data`、`sst_hsmm/verifier_data` 里，不必重跑 |
| RealSI、CoVoST 2 没有下载方式 | 测试用到的 RealSI 切片和 CoVoST 2 测试语音已在数据包里；RealSI 本身可从 `github.com/byteresearchcla/RealSI` 获取（CC BY 4.0） |
| cvdev 与附录 B 开发集 (a)、(b) 的音频没有发布 | 数据包 `sst_hsmm/dev_audio`（8,471 个文件，1.45 GB）：开发选点、pfb0、`v2_cf.sh`、`v2_cfb.sh` 和附录 B 的解码都可以重做 |
| `$T` 下 B、UE、UE_abs、UE_mbr 的打分输入要跑四个 GPU 运行才有 | 数据包 `sst_hsmm/test_robust_scoring`（含 Talker 的 wav）；只剩增强视角要在 CPU 上生成（A7 后的“替代做法”） |
| 外部系统的逐条结果 `per_item.jsonl` 没有发布 | 数据包 `sst_hsmm/analysis_inputs` 的 `ext/`：主表外部系统行的 bootstrap 不必重跑四个外部系统 |
| 30 个 `p3v2*` 测试目录、`p3hk`、`p3hk2`（以及 `zero.json` 读的 `p3h8`、`p3x`）、`v2fit/{cf,cfb}`、`seqs*.pkl`、pfb0 开发运行、`v2stats/{onpol,ca_latency,zero}.json` 没有发布 | 数据包 `sst_hsmm/v2_test_outputs`、`sst_hsmm/hk_test_outputs`、`sst_hsmm/analysis_inputs`：路线 C 可以不用 GPU 重算拟合、校准、标签审计、`zero.json` 和全部 bootstrap |
| 数据包 `sst_hsmm/wave14_data` 是空的 | 已修正：现在含 `rows_en2zh.jsonl`、`rows_zh2en.jsonl`、`clips/`、`stats.json`（208,492 个文件，39.45 GB，取自作者备份） |

**仍然存在的：**

| 缺口 | 影响范围 | 说明 |
|---|---|---|
| `data/open_voicecond_v1/bench/meta/stats.json`（619,274 字节）不发布 | 编码器 adapter、LM adapter 的重训；cvdev / 附录 B (a) 加噪音频的重建；从零重建测试集 | 其中 444 个 BVR 值来自非公开的电竞语音测量，话轮统计来自 AMI 训练集。路线 A 不受影响；路线 B 里两个 adapter 只能用发布的权重 |
| ~~Talker T1c 的训练~~ | — | **已解决（2026-12-21）**：可从公开 UniSS 按 R2 → T1b → T1c 重训，见 QABC 复现文档 6.1–6.3 节 和 `artifacts/qabc/talker_tensorboard/` |
| 音色编码器 V1 的训练 | 同上 | 训练数据的 BVR 分档取自电竞数据；只能用发布的权重 |
| 增强视角没有发布：测试集的 `$T/views`、cvdev 的 `wave15/views`、e1 的 `$D0/e1/views`、edev 的 `$D0/edev/views` | 测试流水线（检查 `$T/views/en2zh/DONE.json`）、开发选点、rollout、`v2fit build` | 不是障碍：都能用 `wave15_enh_views.py` 在 CPU 上重算（5.6、5.7、5.8 节；e1 那次的日志记录 3,000 条用了 138.8 秒），要先放好 DeepFilterNet3 权重 |
| ~~`$D0/v2rt/talk/`（Talker 单条计时日志）~~ | 计算表的 `ca_latency.py` | **已补**：数据包 `sst_hsmm/v2rt_timing`（`eval_outputs/sst_hsmm_v1/v2rt/` 的全部非音频文件，含 20 个 `talk/*/log.txt`）。注意它也会挡住路线 A 的 `v2_rt.sh`（输出目录已存在就拒绝运行），只在路线 C 解开 |
| ~~`p3v2la2`、`p3v2lacv`、`p3hk` 的 Talker 语音和源语音 wav（`$D0/<系统>/new/talker_<d>/{wav/<id>_speech.wav,src/<id>.wav}`；`ca_latency.py` 只用每个方向 RealSI 干净、OBSI ood1 各前 100 条，共 2,400 个文件，421,720,448 字节）~~ | 计算表的 `ca_latency.py` | **已补**：数据包 `sst_hsmm/ca_replay_wav`（2026-12-20，清单在 `scripts/hf/lists/sst_ca_replay_wav.txt`）。补包前的情况，2026-12-20 实测：`ca_latency.py` 的每个变体都调用播放模拟器，播放模拟器读 `results.jsonl` 里 `speech_path`、`source_audio_path` 指向的这两种 wav；它们不在任何数据包里（`v2_test_outputs`、`hk_test_outputs` 只装非音频文件）。作者备份里有这些文件；用备份里的这 2,400 个文件试过，`ca_latency.py` 的输出与 git 里的 `ca_latency.json` 逐位相同。补包之前，可以用 `v2rt_timing` 包里作者的播放结果 `v2rt/ca/*/play.jsonl` 核对（“复现路线”C 节的表） |
| COMET 打分 | `comet.json`（表 1 的 COMET 列、附录完整表） | 逐条导出 `v2_comet_dump` 只读文本，所需文件都在包里；`pf_comet_score.py` 跑 wmt22-comet-da，作者用 GPU。不是缺数据，只是要算力 |
| ~~附录 B 打分的自检输入（`wave5/M/eval_erm_wise05`、`wave5/base_rerun{1,2}`、原版 `wave2_S1` 运行输出）~~ | 附录 B 的表（8.8 节） | **已补（2026-12-21）**：数据包 `sst_hsmm/appendix_b_runs`，`wave17_score.py` 原样运行、输出和原件相同（8.8 节） |
| `test_dev_bench` 的 `raw_ood/` 缺 `esc50/ESC-50-master.zip`、`fma/fma_small.zip`（只有 `.DONE` 标记） | 只影响从零重建测试集（而这本来就要 `stats.json`） | 从公开来源下载（5.1 节），注意先去掉 `.DONE` 标记（A5 的说明） |

### 12.2 手工生成、没有脚本的文件

这些文件是作者在交互式会话里生成的，仓库里找不到生成它们的代码。除最后两行外，下表的文件都已随仓库提供（12.4 节），读者不必重写；规则保留在这里供核对。

| 文件 | 大小（字节） | 生成规则 |
|---|---|---|
| `$D0/e1/data/items_{en2zh,zh2en}.jsonl` | 435,381 / 435,401 | 指向 `$D0/p4/audio` 的前 6,000 个混音，每个方向 3,000 条（5.6 节）。确切的取法没有记录 |
| `$D0/edev/data/items_{en2zh,zh2en}.jsonl` | 386,106 / 622,292 | `$D0/data/items_<d>.jsonl` 的子集：en2zh 取 id 以 `EN_B` 或 `emilia` 开头的行，zh2en 取全部（被跟踪的 `README.txt`） |
| `$D0/cvdev/data/{items,meta}_{en2zh,zh2en}.jsonl` | 166,542 / 183,748 / 105,854 / 111,610 | `eval_outputs/mist_w3po_v1/wave2_S1/data/` 同名文件里 id 以 `a_` 开头的行 |
| `$D0/ext/seam/items_{en2zh,zh2en}.jsonl` | 903,045 / 1,073,940 | 五条件条目文件转成 Seamless 运行脚本要的格式 |
| `$D0/v2cf85/dev/choice.json`、`$D0/v2cf95/dev/choice.json` | 129 / 129 | 7.4 节末尾的 `printf` 一行 |
| `$D0/h19_choice.json` | 9,133 | 更早一轮开发选择（脚本 `he_chain.sh`）的输出；所有测试脚本只读其中三个字段：`best.variant` = `n2`、`best.theta` = 0.75、`best.params` = `h14`。手写一个只含这三个字段的 JSON 即可 |
| `.tmp/b_abs_pyshim/{einx,frozendict}` | 两个符号链接 | 第 4 节 |
| 附录 B 的表 | — | 手工从 `wave17/summary.json` 抄进 `sections/appendix_a.tex` |

### 12.3 原始命令行没有留存、本文按证据重建的步骤

| 步骤 | 重建依据 | 位置 |
|---|---|---|
| UniST 读写时间标注的整条上游流程 | 只有各脚本文件头的用法示例；参数、分片和顺序没有记录 | 5.2 |
| OBSI 的 `bench_build.py` 各步 | 文件头的步骤清单 | 5.8 |
| e1、edev、cvdev 的增强视角 | `test_orch.sh` 里对同一脚本的调用形式，加日志里的条数 | 5.6、5.7 |
| 编码器 adapter 和 LM adapter 的训练启动 | 启动脚本的用法行，加输出目录里的记录 | 6.1 |
| verifier LoRA 的导出 | `adapter_config.json` 里记录的参数 | 6.2 |
| h9 的拟合 | `hsmm_joint.py` 的 argparse | 6.3 |
| `v2fit build`（记录标签缓存） | `v2_cf.sh` 里的同类调用 | 6.4 |
| pfb0 开发参照运行 | `pfb0/config.txt` | 7.2 |
| 臂 UE、UE_mbr 的启动 | `UE/config.env`；`p3_orch.sh` 第 14 行注释 | 7.1 |
| `p3hk`、`p3hk2`、四个外部系统脚本的启动 | 只有日志文件名 | 7.5、7.6 |
| 第二个队列的启动 | `v2_queue.sh` 的环境变量 | 7.5 |
| 第三版的 8 个 bootstrap 文件 | JSON 里记录的 `ref` 和系统清单 | 8.4 |
| 四个 `boot_final_*.json` | 同上 | 8.5 |
| `ca_latency`、`v2_onpol`、`v2_zero` 的运行 | 文件头的用法行 | 8.6、8.7 |
| 路线 C 的拟合、合并与 bootstrap（输出换到 `*_repro` 目录） | `v2_cf.sh`、`v2_fits.sh` 的参数，`collect_v2.sh` 的内联 Python | “复现路线”C2–C5 |
| A7 的替代做法（解 `test_robust_scoring`，只生成 `$T/views`） | `test_orch.sh` 里对 `wave15_enh_views.py` 的调用 | “复现路线”A7 之后 |
| 原版 drafter 在附录 B 开发集上的运行（`wave2_S1`） | 没有找到启动命令 | 7.7 |
| Talker T1c 的训练与导出 | 已按原始 TensorBoard 参数重建（QABC 复现文档 6.1–6.3 节） | 6.6 |

### 12.4 随仓库提供的小文件（`docs/reproduce/artifacts/sst_hsmm/`）

下面的文件都很小，都不含音频或权重。它们原本在 `eval_outputs/` 和 `data/` 下（被 .gitignore 忽略，作者机器上一部分还是指向备份的软链接），现已按原相对路径复制进 `docs/reproduce/artifacts/sst_hsmm/`，共 121 个文件、约 11 MB。clone 之后先把它们放回原位，读者就可以跳过相应的生成步骤（尤其是 12.2 节那些手工生成的条目清单），或者用它们核对自己的结果：

```bash
cd UniSS                                   # 仓库根目录
cp -rn docs/reproduce/artifacts/sst_hsmm/eval_outputs docs/reproduce/artifacts/sst_hsmm/data .
```

`-n` 表示不覆盖已有文件。**注意：** 这样整体放回会把 `p3v2cf/summary.json`、`p3hk/summary.json`、`v2rt/`、`v2stats/`、`test_robust/UE/config.env` 也放回去，而 `p3v2cf_report.sh`、`p3hk_report.sh`、`v2_rt.sh`、`test_orch.sh ARM=UE` 发现输出目录已存在就拒绝运行；重训时还会挡住 `v2_cf.sh`、`pf_pipe2.sh`、`wave16_make_lora.py` 和各拟合脚本。按“复现路线”的 A4（路线 A）或 B2（路线 B）用带排除项的 `tar` 放回。目录里的 `experiments/sst_hsmm_v1/p3v2cf_report.sh` 只作核对用，**不要**复制回 `experiments/sst_hsmm_v1/`：`v2_cf.sh` 会自己生成这个文件，文件已存在时它会中止（6.5 节）；路线 A 用 `make_pf_report.sh` 生成它（A8）。这里**没有** `bench/meta/stats.json`（作者决定不发布）；模型权重和大的数据在 Hugging Face 上（2.5 节）。

下面两张表是这些文件的清单和原始大小。

**运行所必需的输入：**

| 文件 | 大小（字节） |
|---|---|
| `experiments/sst_hsmm_v1/p3v2cf_report.sh`（主系统的测试脚本；目前只在备份里。它与 `p3v2cf85_report.sh` 把 `v2cf85` 全部替换成 `v2cf` 后逐字节相同。注意：加入后 `v2_cf.sh` 的“生成测试脚本”一步会因文件已存在而中止，需要同时改 `v2_cf.sh`） | 13,965 |
| `eval_outputs/sst_hsmm_v1/h19_choice.json` | 9,133 |
| `eval_outputs/sst_hsmm_v1/h9/params.json`、`h14/params.json`、`h14/precheck.json` | 20,667 / 23,582 / 6,664 |
| `eval_outputs/sst_hsmm_v1/v2fit/m_<x>/params.json`，x = cf、h14r、ml、disc、ch、lr、mlp、gru、nv、ncv、nt、nc、nr | 19,657 / 19,568 / 19,563 / 19,675 / 12,441 / 13,455 / 32,166 / 122,991 / 18,123 / 18,835 / 19,208 / 19,046 / 19,770 |
| `eval_outputs/sst_hsmm_v1/<TAG>/dev/choice.json`：v2cf、v2lr、v2mlp、v2gru、v2disc、v2nv、v2ncv、v2nt、v2nc、v2nr（开发选点的结果） | 6,491 / 6,486 / 6,465 / 6,495 / 6,490 / 6,449 / 6,477 / 6,490 / 6,500 / 6,495 |
| 同上：v2cf85、v2cf95、v2base、v2bla2 | 各 129 |
| 同上：v2la2、v2la3、v2lacv、v2gs、v2gj、v2una、v2t85、v2lat、v2orc、v2off | 各 118 |
| 同上：v2hk1、v2hk2、v2hk3、v2taf | 各 112 |
| 12.2 节的各条目文件（e1、edev、cvdev、ext/seam） | 见 12.2 |
| 同上：v2ch（常数 hazard，只做了开发运行） | 6,493 |
| `eval_outputs/sst_hsmm_v1/pfb0/config.txt`、`eval_outputs/mist_w3po_v1/test_robust/UE/config.env` | 252 / 234 |
| `data/open_voicecond_v1/bench/bgsrc/pools.json`、`bench/meta/musan_members.txt` | 363,512 / 92,179 |
| `data/open_voicecond_v1/idea2/index/backgrounds.jsonl` | 415,057 |
| `eval_outputs/mist_w3po_v1/wave17/run_enc/adapters_final.json` | 221 |
| `eval_outputs/sst_hsmm_v1/v/lora/a1.0000/adapter_config.json` | 532 |

**论文数字的来源，用于核对：**

| 文件 | 大小（字节） |
|---|---|
| `eval_outputs/sst_hsmm_v1/v2stats/boot_final_rep.json`、`boot_final_rep2.json`、`boot_final_la3.json`、`boot_final_lacv.json` | 12,767 / 12,796 / 12,653 / 49,018 |
| `eval_outputs/sst_hsmm_v1/v2fit/m_<x>/heldout.json`（13 个）和 `v2fit/eff_*/heldout.json`（12 个） | 每个约 1.9–2.0 KB |
| `eval_outputs/sst_hsmm_v1/v2fit/cf_audit.json`、`v2fit/pfb0_selfchoice.json` | 2,051 / 6,242 |
| `eval_outputs/sst_hsmm_v1/p3v2cf/summary.json`、`p3hk/summary.json` | 71,890 / 71,693 |
| `eval_outputs/mist_w3po_v1/wave17/summary.json`、`wave17/mech.json`、`wave14/summary.json`、`wave5/M/summary_erm_wise05.json` | 50,548 / 4,332 / 33,787 / 16,233 |
| `eval_outputs/mist_w3po_v1/wave2_S1/data/{items,meta}_{en2zh,zh2en}.jsonl` | 309,234 / 516,862 / 206,608 / 322,602 |
| `eval_outputs/sst_hsmm_v1/v2rt/rt_*.jsonl`（6 个） | 每个约 184–196 KB |
| `data/unist_simul_v1/README.md`、`meta.json` | 3,005 / 320 |

**大文件的去向（2026-12-20）：** verifier LoRA（53,531,992 字节）、编码器 adapter（21,051,854 字节）、LM adapter（约 53.6 MB）、音色编码器（39,586,333 字节）、音色滤波器（203,744 字节）、Talker T1c 导出目录（3.5 GB）在模型仓库；`wave14/data/`（含 `rows_<d>.jsonl` 和 `clips/`）在数据包 `sst_hsmm/wave14_data`。原来列为“仍未发布”的 `v2fit/seqs.pkl`（37,048,350 字节）、`seqs_cf.pkl`（36,206,565 字节）、`v2fit/cf/`、`v2fit/cfb/`、pfb0 的开发运行（`pfb0/dev/`，含全部 6 个 θ 的 blocks 和分片条目）现在都在数据包 `sst_hsmm/analysis_inputs` 里；`m_cf` 的拟合和图 4 右的 `onpol.json` 可以不用 GPU 重算（路线 C）。

**原来建议作者补的内容，2026-12-20 的状态：**

| 内容 | 状态 |
|---|---|
| `eval_outputs/mist_w3po_v1/wave1_K2K3K5/data/`（cvdev 与附录 B (a) 的音频、`manifest.jsonl`、`sel_<d>.jsonl`） | 已补：数据包 `sst_hsmm/dev_audio` |
| `eval_outputs/mist_w3po_v1/wave2_S1/data/audio/` | 已补：同上 |
| `test_robust/data/{items,meta}_<d>.jsonl`、`test_robust/UE_abs/data/items_<d>.jsonl` | 已补：数据包 `sst_hsmm/test_robust_scoring`（连同 `build.json`） |
| B 与 N 的打分输入（7.1 节末尾的清单，含 `wav/`、`src/`） | 已补：同上（不含 `$T/views`） |
| 每个测试目录 `$D0/p3<TAG>/` 的打分子集；外部系统的 `per_item.jsonl` | 已补：30 个 `p3v2*` 在 `sst_hsmm/v2_test_outputs`，`p3hk`、`p3hk2`（连同 `zero.json` 读的 `p3h8`、`p3x`）在 `sst_hsmm/hk_test_outputs`（都是全部非音频文件），外部系统在 `sst_hsmm/analysis_inputs` |
| `$D0/v2fit/cf/`、`$D0/v2fit/cfb/`、pfb0 的开发运行 | 已补：`sst_hsmm/analysis_inputs` |
| `$D0/v2stats/{onpol,ca_latency,zero}.json` | 已补：同上（与 git 里 `paper/.../data/` 的副本相同） |

**仍建议作者补的内容**（按对复现的影响排序）：

| 内容 | 大小（估计） | 作用 |
|---|---|---|
| `$D0/v2rt/talk/`（Talker 单条计时日志及其 `out/part_0.jsonl`） | 小 | 已补：数据包 `sst_hsmm/v2rt_timing` |
| `$D0/{p3v2la2,p3v2lacv,p3hk}/new/talker_<d>/{wav/<id>_speech.wav,src/<id>.wav}`（计算表重放子集：`v2rt/rt_<策略>_<d>.jsonl` 里的 id，共 2,400 个文件） | 0.42 GB | 已补：数据包 `sst_hsmm/ca_replay_wav` |
| 增强视角 `$T/views`、`eval_outputs/mist_w3po_v1/wave15/views`、`$D0/{e1,edev}/views` | 未量 | 省掉 CPU 上的 DeepFilterNet3 重算；有了 `e1/views`，路线 C 还能重建 `seqs.pkl` |
| 附录 B 的三次原版运行和 `wave5/M/eval_erm_wise05` 的输出 | 未量 | `wave17_score.py` 的自检可以通过，附录 B 的表可以原样重算 |

另外，下列文件在 git 的 HEAD 里，但在作者当前的工作区里已被删除（`git status` 显示为 ` D`）；clone 里是有的，提交时注意不要把删除带进去：`data/open_voicecond_v1/bench/{HELDOUT_BACKGROUNDS.txt, HELDOUT_BACKGROUNDS_MUSAN.txt, HELDOUT_SPEECH.txt, summary.json}`、`data/open_voicecond_v1/ood_single_v1/{build_info,verify}.json`、`data/open_voicecond_v1/realsi_noisy_v1/{build_info,verify}.json`、`eval_outputs/mist_w3po_v1/test_robust/data/build.json`。

### 12.5 环境

- 版本锁定文件已补（2026-12-21）：`docs/reproduce/envs/` 有 13 个环境的完整 `pip freeze`、conda 显式清单和叠加关系（`comet`、`xtranslator`、`hysimulmt` 从 S3 备份读出）。安装脚本仍然只有 Seamless 的 `install_env.sh`。按清单重新安装时要注意：`vllm_omni_030`（torch 2.13.0+cu132、vllm 0.30.0、vllm-omni 0.30.0）和 `nemo_diar`（NeMo 的某个提交的可编辑安装）尤其如此。
- `comet`、`xtranslator`、`hysimulmt` 三个环境已不在作者当前的机器上，只在备份里。
- `xtranslator` 里的 `DeepFilterLib==0.5.6` 是作者本地用 maturin 构建的 cp312 轮子，PyPI 上没有，重建时要有 Rust 工具链（3.2 节末尾）。
- 仓库里的 `docs/migration/new_server_run_guide.zh-CN.md` 讲的是从作者自己的备份恢复环境，对外部读者没有用。
- 制表脚本需要 matplotlib，而作者机器上现存的环境里只有 `xtranslator` 装了它。交接文档写的是用 `uniss-eval` 运行制表脚本，但那个环境里没有 matplotlib；实际用的是哪个环境无法确定。这不影响结果，任何带 matplotlib 的 Python 都可以（2026-12-20 用 `uniss-eval` 加 `pip install --target` 装的 matplotlib 3.11.2 实测，生成的表逐字相同，只有图的 PDF 二进制不同）。

### 12.6 fresh clone 里脚本会出错或需要改的地方

1. 所有编排脚本写死了 `$J` 路径（第 4 节）。
2. `v2_mk_fixed.sh`、`v2_mk_base.sh`、`v2_mk_ext.sh` 会在第一个系统处中止，因为它们要生成的测试脚本已经在 git 里（7.4 节）。
3. `v2_cf.sh` 则相反，要求 `p3v2cf_report.sh` 不存在（6.5 节）。
4. 测试流水线依赖三个不在论文里的运行（7.1 节）。
5. `lib.sh` 的 `launch` 带有针对作者机器的占位任务处理逻辑和写死的 PID 名单（第 4 节）。
6. `collect_v2.sh` 写的是第二版论文目录（第 10 节）。
7. `wave17_merge.py` 用硬链接引用原版模型的分片，要求同一文件系统（6.1 节）。
8. `ext_seam.sh`、`ext_hytts.sh`、`ext_omni.sh` 的后处理在作者的运行里失败过，要接着跑对应的 `*_post.sh`；`ext_omni.sh` 本身应换成 `ext_omni2.sh`（7.6 节）。
9. `v2_zero.py` 和 `wave17_score.py` 会读更早几轮实验的输出目录（8.6、8.8 节）。
10. 条目文件里是绝对路径（第 4 节）。
11. git 跟踪了 `eval_outputs/mist_w3po_v1/test_robust/data/build.json`，所以 `test_data_build.py` 发现输出目录已存在就拒绝运行；要先把 `$T/data` 挪开（路线 A 的 A6）。
12. git 跟踪了 `paper/sst_hsmm_iclr_v2/data/` 和 `paper/sst_hsmm_iclr_v3/data/v3/` 下的同名文件，所以 `collect_v2.sh`、`collect_v3.sh` 都会立即退出；按第 10 节直接运行其中的命令并复制结果。
13. 把 12.4 节的小文件整体放回会让若干编排脚本因“输出已存在”而拒绝运行；按“复现路线”A4 / B2 带排除项放回。
14. 模型仓库的 `sst_hsmm/enc_adapter/run_enc_wise05/` 里没有权重文件，合并前要从 `run_enc/` 硬链接或复制（6.1 节）。
15. `v2_fits.sh` 不自己建日志目录 `logs/sst_hsmm_v1/v2fit/` 和队列目录 `logs/sst_hsmm_v1/v2q/`（6.4 节）。
16. 数据包 `sst_hsmm/verifier_data` 带有作者的 `h1/`（含 `h1/run`），解开后 `h1_orch.sh` 拒绝运行；要重跑 rollout 就不要解出这个目录（6.3 节）。
17. `test_abs_orch.sh` 和 `voice_onset_v1/p3_orch.sh` 写死只能用 4–7 号卡，`lib.sh` 的 `launch` 只接受 0–7 号卡（7.1 节）。
18. 数据包 `test_robust_scoring`、`v2_test_outputs`、`hk_test_outputs`、`analysis_inputs` 是作者的运行输出，解进主 clone 后 `test_data_build.py`、`test_orch.sh`、`test_abs_orch.sh`、`p3_orch.sh`、各 `p3<TAG>_report.sh`、`pf_pipe2.sh`、`v2_cf.sh`、`v2_cfb.sh` 和外部系统脚本都会因输出已存在而拒绝运行（“复现路线”开头的表）。
19. `test_dev_bench` 带着 `raw_ood/esc50/ESC-50-master.zip.DONE` 和 `raw_ood/fma/fma_small.zip.DONE`，但没有这两个 zip；`voicecond_bench_download_ood.sh` 见到 `.DONE` 就跳过，要补下载先去掉这两个标记（A5）。

### 12.7 随机性

| 环节 | 种子 | 是否可逐位复现 |
|---|---|---|
| 数据构建与混音 | 字符串种子的 sha1 / crc32 | 是（给定相同的输入文件和排除清单） |
| 编码器 adapter 训练 | 20261119 | 否（多卡、bf16） |
| verifier 训练 | 20261125 | 否 |
| 滤波器与估计器拟合 | 20261125 | 基本是（CPU；线程数不同可能有末位差异） |
| Thinker 解码 | 贪心 | 否。vLLM 的动态批处理使相同输入的 logits 有微小差异，偶尔改变 argmax |
| Talker | 20261021，温度 0.7，top-p 0.8 | 否（同上，采样对微小差异更敏感） |
| AbS 音色搜索 | `numpy.random.default_rng(0)`（`p3_search.py`、`test_abs_search.py` 第 68 行） | 否（GPU 上的搜索打分） |
| bootstrap | 20261130 | 是（给定相同的逐条结果） |
| SeamlessStreaming | 没有设种子 | 否 |
| X-Translator 的 TTS | 没有设种子 | 否 |
| Hy-SimulMT 的 TTS | 20261112 + 批次序号（`tts_worker.py` 每批 `torch.manual_seed`） | 否（GPU 采样） |
| Qwen3-Omni 原生 | 20261020，talker 温度 0.9 | 否 |

作者的两次重复运行给出的差异见第 11 节开头。

### 12.8 论文文字与代码、数据不一致的地方

下列各项本文都以脚本、日志和结果文件为准。

| # | 论文或文档的说法 | 脚本、日志或数据显示的情况 |
|---|---|---|
| 1 | 附录：BVR 取自“an open development benchmark”的分位数 | 编码器 adapter 训练直接读 `bench/meta/stats.json` 里来自非公开电竞数据的 444 个值；verifier 的混音读开发集的 60 个值，而这 60 个值本身是从同一份统计量抽出来的（5.3 节） |
| 2 | 附录：背景来自 MUSAN 和 FSD50K 的“training splits” | 是本项目自己按哈希划出的非留出部分；FSD50K 用的是官方 eval 子集 |
| 3 | 正文与附录：speech LAAL 取每个单元的“playback start” | 表和图用的是 D2（单元被说完的时刻）；“块开始播放”是 D1（8.2 节） |
| 4 | 附录“Operating points”：ASC 报告 θ = 0.75 和 en2zh 的 0.60 | 这是记录标签版本的工作点；表 1 的主系统是 en2zh 0.70、zh2en 0.65（7.2 节） |
| 5 | 1.3 节的名义条数（OBSI en2zh 585） | 打分时去掉 `e031_0004` 后是 584；主表再取公共条目后是 573 / 566 / 567（8.4 节） |
| 6 | 附录计算表的“ASC”行 | 重放的是 `p3hk`，不是主系统 `p3v2cf`（8.7 节） |
| 7 | 附录 B 的表 | 区间是 2,000 次按句重采样，不是附录“Statistics”描述的簇配对 bootstrap；原版一行是单次运行，区间却相对三次运行的平均（8.8 节） |
| 8 | 交接文档（`reports/sst_hsmm_v1/HANDOFF_*.zh-CN.md`）：`p3hk2` 是重复运行 | `p3hk2` 是记录标签版本的低时延点；重复运行是 `p3v2lat` |
| 9 | 交接文档：外部系统用 `ext_omni.sh`，Seamless 的打分目录是 `ext/seam/<d>` | 实际是 `ext_omni2.sh` 和 `ext/seam/run_<d>` |
| 10 | 基线运行计划：Hy-SimulMT 的显存比例 0.6，Seamless 4–5 个分片 | 实际是 0.7 和 6 个分片 |
| 11 | `wave14_train.py` 文件头：8 个进程 | 实际 4 个 |
| 12 | 作者另一篇论文的附录对 Talker T1c 的描述（2,000 步） | 启动脚本默认 3,000 步；原始 TensorBoard 参数证实当时用环境变量覆盖成 2,000 步、热身 50 步，和论文附录一致（已解决） |
| 13 | `docs/migration/new_server_run_guide.zh-CN.md`：`paper/*` 是独立仓库 | `paper/sst_hsmm_iclr_v3/` 是本仓库里的普通目录 |
| 14 | 附录 Development Log：采样续写一致性“per-read 95th-percentile overhead of 236–286 ms” | `b38/decision.json`：236 / 286 ms 是带采样时每读总耗时的 95 分位；相对不采样的额外耗时是 82 / 91 ms |
| 15 | 同上：强化学习预检中“null branches differ in 1.6–2.5% of units” | 这两个数（0.0247 / 0.0159）出自 change 43 的 `p0r/p0r_result.json`，含义是空操作分支里译文或时间轴发生变化的分支占比，不是单元占比；强化学习与进化策略预检自己记录的噪声是另一组数 |
| 16 | 同上：后悔的可预测性“AUC 0.69–0.74” | 合并 0.694；分方向是 en2zh 0.607、zh2en 0.738 |
| 17 | 附录 Latency Anatomy：半秒读入“cost 9–10 BLEU without retraining the estimator”、降低的是 speech LAAL | `p0t/p0t_result.json`：BLEU −10.46 / −9.17；时延是开发集上的代理值（−0.94 / −0.95 秒）；该运行是纯 LA-2，没有用到估计器 |
| 18 | 附录 Development Log：支持边界停下的 drafter 慢 0.6–0.8 秒“（`tab:main`）” | 第三版的 `tab:main` 没有这一行；数字来自第一版论文的主表（测试目录 `p3t`） |

另有三件关于实验设计的事实，论文没有明说，这里记录下来：

- 滤波器的 rollout 语料（每个方向 3,000 句）同时也是 verifier 的训练样本（5.6 节）。
- 编码器 adapter 这一轮实验（wave17）按它自己预登记的“不退化”规则判定是未通过的；论文里把它作为组件使用。
- 主系统改用反事实标签的决定用到了测试结果（5.9 节第 1 条）。

### 12.9 本文没有核实的事项

- 本文最初写成时没有重新运行任何训练、解码或打分。2026-12-20 在一份新 clone 里（只用 git clone、Hugging Face 下载和公开模型，机器上作者的其他文件全部屏蔽）实际走过：路线 C 全部（计算表除外，见 C 节的表）、路线 A 的 A1–A8（A7 用替代做法；A8 只跑主系统 `p3v2cf`）、路线 B 各步的冒烟或小子集（B3 后的表）和第 10 节的 PDF 编译。没有走过的：A7 的四个 GPU 运行、A8 的其余 29 个系统、A9 的外部系统（`s2st_baselines`、`hysimulmt`、`xtranslator` 环境不在本地）、COMET 打分（`comet` 环境不在本地）、verifier 的完整训练、附录 B。
- 模型的 Hugging Face id 和修订号取自仓库里的运行计划文档；`Qwen/Qwen3-Omni-30B-A3B-Instruct` 这个 id 是按模型名填写的，仓库里没有下载命令；2026-12-20 从作者下载目录的元数据读出修订号并核对了分片哈希（A2）。
- 7.8 节的对照表是通过检索报告和预登记文件整理的。本文确认了表中脚本都被 git 跟踪，并抽查了五处数字（`p0t`、`b38`、`h10`、`p0r` 的结果文件和 iter 里的两处）；其余条目的“是否一致”没有逐个对照结果文件复核，各旁支实验的运行命令也没有核对。
- 附录 Latency Anatomy 里“约一半单元再等一读”的比例，没有找到计算它的脚本。
- 音色编码器 V1 的训练流程（`idea1_m2_pipeline.sh`）只确认了脚本与输出的对应关系，没有逐步核对。
- UE_mbr 以 `ARMS=mbr` 启动：依据是 `p3_orch.sh` 第 14 行的注释和备份里的目录结构，没有找到启动命令行本身。
- Talker 语速设定 U1T3 当初是在哪份数据上选定的，没有核查。
- `$T` 的总大小取自作者备份 tar 的索引（108 GB，其中非 wav 文件约 7.8 GB），没有在磁盘上重新量。
- 数据集仓库 2026-12-20 上传完成，上传脚本按远端的文件大小逐个核对过（80 个文件，203.98 GB，没有不一致；2026-12-21 又补了 4 个包、核对后共 88 个文件、211.84 GB；`hk_test_outputs`、`v2rt_timing`、`ca_replay_wav`、`mist/v8_appendix_inputs`、`mist/provenance_extras` 是后补的，同样核对过）。本文写到的包名、成员路径、文件数和大小取自本地打包目录里的 `*.index.tsv`（与上传的相同）。2026-12-20 从 Hugging Face 重新下载并解开了全部 `sst_hsmm` 包和 `shared/stage_a_source_subset`，结果见上一条。
- 作者运行制表脚本时用的 Python 环境无法确定。
