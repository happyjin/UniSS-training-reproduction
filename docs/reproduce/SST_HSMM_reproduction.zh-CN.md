# 复现指南：Commit What Will Survive（内部代号 `sst_hsmm`，ICLR 模板 v3）

本文说明如何从一份 `git clone` 出发，复现论文 *Commit What Will Survive: Anchored Survival Estimation for Simultaneous Speech Translation* 第三版（`paper/sst_hsmm_iclr_v3/`）正文和附录里的全部实验：原始数据、训练、解码、打分、统计、表图和 PDF。

写作依据是仓库里的脚本、作者机器上保留的运行日志和输出目录。每条命令后面都注明它出自哪个文件。凡是标了“重建”的命令，原始命令行没有留在任何脚本或日志里，是根据输出文件里的配置、脚本的用法说明或同类脚本推出来的；这些步骤在第 12 节“复现缺口”里再列一遍。

**先说结论：** 目前只靠 clone 不能端到端复现。主要障碍有四个：

1. 作者自训的 Talker、音色编码器、音色滤波器没有公开发布，其中 Talker 的训练命令没有留存；测试集、开发集和训练加噪都要读的一个统计文件不在 git 里，它的输入是非公开数据（第 12.1 节）。
2. 除 SeamlessStreaming 基线外，没有任何环境的安装脚本或版本锁定文件；有三个环境只存在于作者的备份里（第 3 节）。
3. 全部编排脚本写死了作者机器的绝对路径（第 4 节）。
4. 若干小的输入文件（条目清单、选点文件）是手工生成的，没有生成脚本（第 12 节）。

论文的表、图和 PDF 可以只用 clone 里的文件重新生成（第 9、10 节）。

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

`eval_outputs/` 下只有 99 个文件被强制跟踪，与本论文有关的只有 `eval_outputs/mist_w3po_v1/speech_laal_v1/analysis_20261112/laal_defs.py`（播放模拟器要导入它）和 `eval_outputs/sst_hsmm_v1/edev/data/README.txt`。

### 2.3 clone 里没有的：公开可得的部分

下表的“放置位置”是脚本里写死的路径。

**模型**

| 模型 | 公开来源 | 脚本期望的位置 | 引用它的文件 |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct（约 66 GB） | Hugging Face `Qwen/Qwen3-Omni-30B-A3B-Instruct`（仓库内没有记录下载命令，id 按模型名填写） | `$R/pretrained_models/Qwen3-Omni-30B-A3B-Instruct` | `v2_mk_base.sh`、`si_thinker_stream.py` 等 |
| UniSS（含 BiCodec 和 GLM-4 语音 tokenizer） | Hugging Face `cmots/UniSS` | `$R/pretrained_models/UniSS`（BiCodec 在其下 `bicodec/`） | Talker 前端、`p3_search.py` |
| DeepFilterNet3 权重 | DeepFilterNet 官方发布（pip 包 `deepfilternet==0.5.6` 对应的 DeepFilterNet3 模型目录，含 `config.ini` 和 `checkpoints/`） | `$R/pretrained_models/DeepFilterNet3` | `wave15_enh_views.py`（`MODEL_DIR`） |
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
| CoVoST 2（validation 与 test，zh-CN↔en） | 开发集 cvdev、附录 B 的开发集、OBSI 测试语音 | CoVoST 2（`github.com/facebookresearch/covost`）。脚本读的是 parquet 布局 `s2tt/covost/hf/{en_zh-CN,zh-CN_en}/{validation,test}-*.parquet`；作者是从一份内部镜像包解出来的，仓库里没有公开下载脚本，Common Voice 版本号也没有记录 | 测试：`$R/data/open_voicecond_v1/bench/covost_hf/`；验证：`$R/data/open_voicecond_v1/idea2/covost_train/` |
| RealSI | 测试集（只测试） | 论文引用 `cheng2024realsi`（arXiv:2407.21646）；仓库里没有下载脚本或地址 | `$R/data/raw/realsi/RealSI_data/data/<d>/{json,wav}` |
| MUSAN | 训练噪声、id 噪声 | `https://www.openslr.org/resources/17/musan.tar.gz` | `$R/data/open_voicecond_v1/raw/musan` |
| FSD50K（eval 音频、标注、元数据） | 训练噪声、id 噪声 | `https://zenodo.org/records/4060432` | `$R/data/open_voicecond_v1/raw/fsd50k` |
| FMA-small（及 `fma_metadata.zip`） | ood 噪声 | `https://os.unil.cloud.switch.ch/fma/fma_small.zip` | `$R/data/open_voicecond_v1/raw_ood/fma` |
| DEMAND 16 kHz（PCAFETER、PRESTO、PSTATION、SPSQUARE、TMETRO） | ood 噪声 | `https://zenodo.org/records/1227121` | `$R/data/open_voicecond_v1/raw_ood/demand` |
| ESC-50 | ood 噪声（仅限非商业用途） | `https://github.com/karoldvl/ESC-50` | `$R/data/open_voicecond_v1/raw_ood/esc50` |
| LibriSpeech train-clean-100、AISHELL-1 | 音色滤波器和音色编码器的训练 | `openslr.org/resources/12`、`openslr.org/resources/33` | `$R/data/open_voicecond_v1/raw/` |

下载脚本（都被跟踪）：`experiments/mist_w3po_v1/scripts/voicecond_download.sh`（MUSAN、FSD50K、LibriSpeech、AISHELL-3）、`experiments/mist_w3po_v1/scripts/idea1_fetch_fsd50k_z01.sh`（FSD50K 的第二个分卷并合并）、`experiments/mist_w3po_v1/scripts/idea1_fetch_aishell1.sh`、`scripts/voicecond_bench_download_ood.sh`（FMA、DEMAND、ESC-50）。

### 2.4 clone 里没有的：作者自训或自建、目前无法从公开渠道取得的部分

| 产物 | 位置 | 大小 | 怎么来的 | 能否由读者重建 |
|---|---|---|---|---|
| Talker T1c | `$R/eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss` | 3.5 GB | 在 UniSS 上多阶段微调（6.6 节） | 训练代码在 git 里，但这次运行的环境变量和导出命令没有留存，它的初始化模型又是更早一轮自训的产物 |
| 音色编码器（内部名 V1） | `$R/eval_outputs/mist_w3po_v1/voicecond_idea1/m2/ctrl/encoder.pt` | 39.6 MB | 微调 BiCodec 的说话人编码器（6.6 节） | 训练数据的混音强度取自非公开统计量 |
| 音色滤波器（Kalman） | `$R/eval_outputs/voice_onset_v1/p1/train/model.pt` | 0.2 MB | `experiments/voice_onset_v1/p1_train.py`（6.6 节） | 同上 |
| 抗噪编码器 adapter 及合并后的 Thinker | `$R/eval_outputs/mist_w3po_v1/wave17/{run_enc/adapters_final.pt, merged_enc_wise05/}` | adapter 21 MB；合并后只有 1 个分片与原版不同（5.0 GB） | 6.1 节 | 训练的混音强度取自同一个非公开统计量文件 |
| 支持度 verifier 的 LoRA | `$D0/v/lora/a1.0000/` | 53.5 MB | 6.2 节 | 可以，前提是先有 wave17 和 5.2 节的上游数据 |
| 滤波器和其他估计器的参数 | `$D0/h9/params.json`、`$D0/h14/params.json`、`$D0/v2fit/m_*/params.json` | 每个 12–123 KB | 6.3、6.4 节 | 可以，CPU 上几分钟 |
| 测试集构建参数 | `$R/data/open_voicecond_v1/bench/meta/stats.json` | 619 KB | `bench_build.py stats` 从非公开的电竞语音测量值和 AMI 训练集统计生成 | 不能：输入数据非公开 |
| 全部测试音频、条目和基线 B 的输出 | `$T` | 未量 | 5.8 节、7.1 节 | 可以，前提是有上面的 `stats.json` |

这些产物目前只在作者的备份存储里。要让外部读者能复现，作者需要另行发布它们（模型权重适合放到模型托管站，小的 JSON 可以直接进 git）；第 12 节给出了建议进 git 的小文件清单。

---


### 权重与数据的下载（Hugging Face）

作者自训的模型都在 Hugging Face 模型仓库 `happyjason/simul-s2st-checkpoints`；MIST 用到的 AMI 中文数据在数据集仓库 `happyjason/simul-s2st-ami-zh`。两个仓库目前是 private，公开后用下面的命令下载（公开前需要作者授权的账号）。仓库首页的 README 列出了每个目录对应的模型和它在本仓库里应放的路径。

```bash
pip install -U "huggingface_hub>=0.36"
hf download happyjason/simul-s2st-checkpoints --local-dir hf_ckpt --include "shared/*" "sst_hsmm/*"
```

下载后按 README 的对照表把目录放回原路径（或建符号链接），例如 T1c：

```bash
mkdir -p eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext
ln -s "$PWD/hf_ckpt/shared/talker_t1c" eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500
```

有了这些权重就可以跳过训练，从“解码与推理”一节开始复现；本文“复现缺口”一节里“模型不公开”的条目以此为准。合并后的 66 GB Thinker 没有上传，按训练一节的合并命令用 LoRA 和公开的 Qwen3-Omni 重建。

## 3. 环境与硬件

### 3.1 硬件

作者的全部运行在一台机器上完成：8 张 NVIDIA H200（每张 143,771 MiB 显存），驱动 595.91.07（CUDA 13.2），2 颗 Xeon Platinum 8488C（192 个逻辑核），1,999 GiB 内存，Amazon Linux 2023。

显存需求决定了最低配置。一个在线 Thinker 进程用 `--gpu-mem 0.6` 启动（约占一张 H200 的 60%，即 86 GB 左右）；verifier 训练每张卡加载一份完整的 30B 模型；编码器 adapter 训练每张卡占约 82 GiB。显存明显小于这些数字的卡跑不了这些步骤的原始配置。卡数少于 8 张时，把分片数和卡池（`POOL_CARDS`）改小即可，只影响总时长。

### 3.2 各环境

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

### 5.4 编码器 adapter 的训练行

```bash
# 出处：experiments/mist_w3po_v1/voicecond/wave14_data.py 文件头
<uniss-eval python> -I experiments/mist_w3po_v1/voicecond/wave14_data.py --procs 96
```

输入：`data/unist_simul_v1`、`data/unist_simul_train_v2`、5.2 节 stage A 的音频。输出：`eval_outputs/mist_w3po_v1/wave14/data/{rows_<d>.jsonl, clips/, stats.json}`，en2zh 103,236 行，zh2en 105,253 行。

脚本排除两类行：`crc32(id) % 50 == 0` 的（留给开发集）；源文本与任何评测或测试来源重合的。为了做第二项排除，脚本启动时会断言每一类评测来源的目录都存在，其中包括非公开的电竞数据和 AMI 派生数据。没有这些目录的读者需要改 `wave14_data.py` 里 `harvest` 的来源清单才能运行，得到的行集合会和作者的略有不同。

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

### 5.7 开发集

论文用到三套开发数据，全部来自训练侧或验证侧的语音，不含任何测试语音。

| 名称 | 内容 | 条数 | 生成方式 | 用途 |
|---|---|---|---|---|
| 附录 B 的 (a) | CoVoST 2 验证集句子，每句一份干净、一份加噪 | 每方向 300 句 × 2 | `wave1_data.py select`、`wave1_data.py mix` → `eval_outputs/mist_w3po_v1/wave1_K2K3K5/data` | 附录 B 表的 (a) 列；cvdev 的来源 |
| 附录 B 的 (b)，即 OBSI 的开发孪生 | CoVoST 2 验证集语音按测试集同样的配方拼成广播式流，再切成单说话人片段 | 见 `bench_dev/` | `bench_dev_build.py`（步骤与 `bench_build.py` 相同） → `data/open_voicecond_v1/bench_dev/` | 附录 B 表的 (b) 列；5.5 节混音的 BVR 值 |
| (a)+(b) 合并的条目文件 | — | — | `python experiments/mist_w3po_v1/voicecond/wave2_s1_prep.py --out eval_outputs/mist_w3po_v1/wave2_S1/data` | 附录 B 的解码与打分 |
| cvdev | (a) 的全部 600 条/方向 | 600 / 600 | 从 `wave2_S1/data/{items,meta}_<d>.jsonl` 里取出 id 以 `a_` 开头的行，写到 `$D0/cvdev/data/`。**手工完成，没有脚本** | 阈值选点 |
| edev | 5.5 节留出集里的自发语音子集：en2zh 只取 id 以 `EN_B` 或 `emilia` 开头的行，zh2en 取全部；每句干净、加噪各一份 | 646×2 / 1,000×2 | 从 `$D0/data/items_<d>.jsonl` 筛出，写到 `$D0/edev/data/`。**手工完成，没有脚本**；规则记在被跟踪的 `eval_outputs/sst_hsmm_v1/edev/data/README.txt` 和预登记 change 37-1 | 阈值选点 |

两套选点开发集的增强视角：cvdev 用 `eval_outputs/mist_w3po_v1/wave15/views`（对 `wave2_S1/data` 运行 `wave15_enh_views.py` 的结果），edev 用 `$D0/edev/views`（对 `$D0/edev/data` 运行同一脚本，日志 `$L/edev_views_<d>.log`）。两次运行的原始命令行都没有留存，形式与 5.6 节相同，只是换 `S1_DATA` 和 `--out`。

### 5.8 测试集

测试集根目录是 `$T/data`。构建顺序如下，全部在 CPU 上完成。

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

输出 `$T/data/{items,meta}_<d>.jsonl` 和 `build.json`。作者的文件里 en2zh 有 2,632 条、zh2en 有 4,143 条，其中包含 OOD-3。RealSI 条目的 id 带前缀 `rsc__`（干净）或 `rsn__`（加噪）。

**第 5 步：增强视角。**

```bash
# 出处：experiments/mist_w3po_v1/voicecond/test_orch.sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 S1_DATA="$S1_DATA" "$PYX" -I \
    experiments/mist_w3po_v1/voicecond/wave15_enh_views.py \
    --direction "$d" --out "$M/views/$d" --workers "${WORKERS:-24}"
# 其中 S1_DATA=$T/data，M=$T，PYX=$J/venvs/xtranslator/bin/python
```

**第 6 步：论文实际使用的五个条件的条目文件。** `$T/UE_abs/data/items_<d>.jsonl`（en2zh 2,447 条，zh2en 2,896 条）只保留五个条件（内部名 `rsc`、`rsn`、`obclean`、`obid2`、`obood1`），由 `experiments/mist_w3po_v1/voicecond/test_abs_orch.sh` 里的一段内联 Python 写出。这个编排脚本同时还跑一个不在论文里的系统，并且要求另一个不在论文里的运行（`$T/UE`）已经完成；只想要条目文件的读者可以把那段内联 Python 单独拿出来执行。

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

输入：5.5 节的 `$D0/data/train_<d>.jsonl` 和 `$D0/p4/samples.jsonl`。输出：`$D0/t/train/adapters_final.pt`。作者的训练用 8 张 H200，约 57 分钟。

**导出成 vLLM 能加载的 LoRA。** 在线 Thinker 用 `--verifier $D0/v/lora/a1.0000` 加载 verifier。这个目录由下面的命令生成：

```bash
# 重建：脚本和用法行来自 experiments/mist_w3po_v1/voicecond/wave16_make_lora.py 文件头；
# 参数值取自输出目录里的 adapter_config.json（wise_alpha 1.0，adapters 路径）。原始命令行没有留存。
$J/conda_envs/qwen3omni/bin/python experiments/mist_w3po_v1/voicecond/wave16_make_lora.py \
    --adapters eval_outputs/sst_hsmm_v1/t/train/adapters_final.pt --alphas 1 \
    --out eval_outputs/sst_hsmm_v1/v/lora
```

输出 `$D0/v/lora/a1.0000/{adapter_config.json, adapter_model.safetensors}`（53,531,992 字节）。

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

输出 `$D0/h1/roll_<d>_<k>/blocks_<d>_w1.jsonl` 等。作者的运行约 12 分钟；得到的位置序列数是 en2zh 82,343、zh2en 55,491。脚本最后还会拟合一个 `h1/params.json`，论文不用它。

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

它先在 80/20 划分上做一次预检，通过后在全部数据上拟合；预检不通过时以退出码 3 结束。优化设置与 h9 相同。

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

`v2_fits.sh` 末尾还会把每个模型的“开发选点 + 测试”流水线作为一行追加到 `logs/sst_hsmm_v1/v2q/queue.tsv`（这个目录要先存在），供 7.5 节的队列执行。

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

这三个模型是论文所有系统（包括基线 B）共用的管线部件，论文不把它们算作贡献，但没有它们任何一个语音指标都算不出来。它们都是作者自训的，目前没有公开发布。

**Talker T1c。** 在公开的 UniSS 上做流式微调，训练数据是 UniST。启动脚本是 `experiments/uniss_qwen3_omni_v1/scripts/run_si.sh`（它在 Megatron-LM 下运行 `experiments/uniss_qwen3_omni_v1/training/pretrain_si.py`）；测试流水线用的是 `checkpoints/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/iter_0001500` 导出的模型。无法复现的原因有三个：训练初始化用的是更早一轮自训的导出模型；这次运行的环境变量没有留存，而作者另一篇论文附录对它的描述（共 2,000 步、用第 1,500 步）与启动脚本的默认值（3,000 步、热身 100 步）不一致，说明当时用环境变量覆盖过；从检查点导出成推理目录的命令没有留存。`third_party/Megatron-LM` 也不在 git 里。

**音色编码器（内部名 V1）。** 微调 BiCodec 的说话人编码器，使它在有背景声的 1 秒片段上仍能给出接近干净语音的全局音色 token。训练流程脚本是 `experiments/mist_w3po_v1/scripts/idea1_m2_pipeline.sh`，输出 `eval_outputs/mist_w3po_v1/voicecond_idea1/m2/ctrl/encoder.pt`。测试流水线里 `wave5_m_v1tokens.py` 要加载它。本文没有逐步核对这条流程的每一步，只确认了脚本和输出文件的对应关系。

**音色滤波器。** 在 1 秒一块的 TitaNet 嵌入上做的卡尔曼式说话人后验，决定从第几秒开始用哪一段音频作音色提示。

```bash
# 出处：experiments/voice_onset_v1/p1_embed.py、p1_train.py 文件头（nemo_diar 环境，CPU）
python -m experiments.voice_onset_v1.p1_embed --out eval_outputs/voice_onset_v1/p1/emb --workers 48
python -m experiments.voice_onset_v1.p1_train --emb eval_outputs/voice_onset_v1/p1/emb \
    --out eval_outputs/voice_onset_v1/p1/train
```

Adam 1e-3，批大小 256，5 轮，种子 20261121。训练数据是 `data/open_voicecond_v1/idea1/{train_en,train_zh}`（LibriSpeech train-clean-100 和 AISHELL-1 的 6 秒片段加背景，共 40,000 条），由 `experiments/mist_w3po_v1/voicecond/idea1_build_train.py` 等脚本生成；该脚本的文件头写明这批数据的 BVR 分档用的是电竞数据的五分位数，也就是同一类非公开统计量。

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
| 4 | UE_mbr（系统 N） | `setsid nohup bash experiments/voice_onset_v1/p3_orch.sh > logs/voice_onset_v1/p3_orch.log 2>&1 < /dev/null 8>&- 9>&- &` | `p3_orch.sh` 文件头。按预登记记录，作者这次运行带了 `ARMS=mbr`；本文没有从启动日志确认这一点 |

第 3、4 步各约 45–48 分钟（4 张卡）。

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
| `boot_base.json` | `p3v2bla2` | 见脚本 |
| `boot_main_rec.json` | 同 `boot_main`，`--unit rec` | 同上 |

5 个外部系统的写法：`"ext:ext/seam/run_{d}" "ext:ext/xt" "ext:ext/hytts/hy-std-w4" "ext:ext/hytts/hy-sc-w4" "ext:ext/omni/run_{d}"`。

**第三版正文用的 bootstrap 文件**在 `$D0/v2stats/v3main/`，由 `paper/sst_hsmm_iclr_v3/scripts/collect_v3.sh` 复制到 `data/v3/`。生成它们的 `v2_boot` 命令**没有写在任何脚本里**（当时的日志在 `$L/v3ladder/`）。下面是根据各 JSON 文件里记录的 `ref` 和系统清单，以及 `collect_v3.sh` 文件头的说明重建的：

```bash
# 重建。EXT 即上面 5 个外部系统。
V=eval_outputs/sst_hsmm_v1/v2stats/v3main
BOOT="PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_boot --unit pair --n 1000"

# boot_main_v3.json：主表、图 1。参照 = ASC
$BOOT --ref p3v2cf --sys B_b p3v2bla2 p3v2base p3v2la2 p3v2la3 p3v2hk1 p3v2hk2 p3v2hk3 p3v2lacv p3v2gs p3v2gj \
    p3v2taf p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3hk p3v2t85 p3hk2 p3v2lat p3v2orc p3v2off p3v2cf85 p3v2cf95 \
    "${EXT[@]}" --out $V/boot_main_v3.json

# ladder_ref_<R>.json：阶梯表每一步的差值。R 依次取 B_b p3v2bla2 p3v2la2 p3v2una p3hk p3v2base，
# --sys 是 {B_b p3v2bla2 p3v2base p3v2la2 p3v2lacv p3v2una p3v2lr p3hk p3v2cf} 里除 R 以外的系统，加 5 个外部系统
$BOOT --ref B_b --sys p3v2bla2 p3v2base p3v2la2 p3v2lacv p3v2una p3v2lr p3hk p3v2cf "${EXT[@]}" --out $V/ladder_ref_B_b.json

# boot_rq3.json：图 3。参照 = 记录标签的 ASC，不含外部系统
$BOOT --ref p3hk --sys p3v2nv p3v2ncv p3v2nt p3v2nc p3v2nr p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3v2cf \
    --out $V/boot_rq3.json
```

因为主表和阶梯表的命令都带上了外部系统，它们的条目集是“所有系统共有的条目”：en2zh 五个条件各 345 / 345 / 573 / 566 / 567 条，zh2en 各 430 / 429 / 678 / 673 / 672 条，比 1.3 节的名义条数少，主要是因为 X-Translator 缺了一些条目。`boot_rq3.json` 不含外部系统，条目更多。

### 8.5 COMET、重复运行、正文里零散引用的数字

**COMET。**

```bash
# 出处：paper/sst_hsmm_iclr_v3/scripts/collect_v2.sh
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

  这一项评估的是 pfb0（h14 参数、θ = 0.75）在开发集上的行为，不是主系统 `p3v2cf` 在测试集上的行为。

- **不需要 GPU 的几项统计**（提交落在 token 边界的比例、愈合触发次数、`health_003` 敏感性、后验的前缀单调性、rollout 的位置统计）：

```bash
# 出处：experiments/sst_hsmm_v1/v2_zero.py 文件头
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_zero --out eval_outputs/sst_hsmm_v1/v2stats/zero.json
```

  它读 `p3h8`、`p3x` 等更早的测试目录，这些运行不在本文的复现范围内；没有它们时需要删掉 `v2_zero.py` 里的对应项。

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

表里的 24 个数取自 `summary.json` 的 `[方向][a|b][clean|noisy]["text"]`，三行分别是其中的 `base`、`unist_wise05`、`enc_wise05`。这张表是手工填进 `sections/appendix_a.tex` 的，没有生成脚本。`wave17_score.py` 启动时会做一次自检，要求更早几轮实验（内部名 wave5、wave14）的输出和汇总文件存在。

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
| 表 3（附录 B） | `tab:enc` | 手工写在 `sections/appendix_a.tex` | 无 | 无（数值来自不在 git 里的 `eval_outputs/mist_w3po_v1/wave17/summary.json`） | 8.8 |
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
| 附录“Additional Results”里讨论其他提交规则的一段 | ASC θ = 0.85 / 0.95 与 LA-2+CV、LA-3、TAF 的比较 | `$D0/v2stats/boot_final_lacv.json`、`boot_final_la3.json`（不在 git 里） |
| 附录“Run-to-run variation” | 重复运行的差值 | `$D0/v2stats/boot_final_rep.json`、`boot_final_rep2.json`（不在 git 里） |
| 附录“数据效率”一段 | 各训练比例下的留出 NLL | `data/heldout.json` 的 `eff_*` |
| 正文实验部分 | 两种标签的分歧率 11.3% | `data/cf_audit.json` |
| 附录各处 | token 边界比例、愈合次数、`health_003` 敏感性、位置统计 | `data/zero.json` |
| 附录 B 正文 | 编码器 adapter 相对原版的差值与区间 | `eval_outputs/mist_w3po_v1/wave17/summary.json`（不在 git 里） |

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

如果是从头复现了全部实验，则在第 1 步之前要先把新结果放进 `data/`：

```bash
# 先按 8.4–8.7 生成 $D0/v2stats/ 和 $D0/v2stats/v3main/ 下的文件，然后：
bash paper/sst_hsmm_iclr_v3/scripts/collect_v2.sh    # 注意：它写的是 paper/sst_hsmm_iclr_v2/data/，并且会自己跑四个 v2_boot 和 COMET
bash paper/sst_hsmm_iclr_v3/scripts/collect_v3.sh    # 把 v3main 的 8 个 JSON 复制到 paper/sst_hsmm_iclr_v3/data/v3/
```

两个脚本都拒绝覆盖已有文件，并且写死了仓库路径。`collect_v2.sh` 的输出目录是第二版的论文目录，需要自己把结果复制到第三版的 `data/`（作者当时就是这样做的），或者改脚本里的 `P=`。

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

本节如实列出只靠 clone 做不到的事。按“严重程度”分组：12.1 是硬障碍，12.2–12.5 可以由作者补文件或由读者多花功夫解决，12.6–12.8 是需要知道的偏差。

### 12.1 依赖非公开数据或未发布模型

| 缺口 | 影响范围 | 说明 |
|---|---|---|
| `data/open_voicecond_v1/bench/meta/stats.json`（619,274 字节） | 测试集的全部加噪条件、开发集 (b)、编码器 adapter 训练、verifier 训练的混音 | 其中 444 个 BVR 值来自非公开的电竞语音测量，话轮统计来自 AMI 训练集。文件本身只含统计数值，不含音频；作者把它加进 git 就能消除这个障碍 |
| Talker T1c（3.5 GB） | 所有语音指标 | 自训模型，训练命令的环境变量和导出命令没有留存，初始化模型也是自训的（6.6 节）。需要作者发布权重 |
| 音色编码器 V1（39,586,333 字节） | 所有 ASC 系统的音色提示 | 自训；训练数据的 BVR 分档取自电竞数据。需要作者发布权重 |
| 音色滤波器（203,744 字节） | 同上 | 同上 |
| `wave14_data.py`、`data.py` 的排除清单 | 编码器 adapter 与 verifier 的训练行 | 脚本要求非公开的评测数据目录存在，用来剔除重合句子。没有这些目录时需要改脚本，得到的训练行集合会略有不同 |
| `ood_single_build.py build` | OBSI 单说话人切片 | 无条件构建三个需要 AliMeeting、AMI 和自建数据的子集，没有开关（5.8 节） |
| RealSI、CoVoST 2 的获取方式 | 测试集、开发集 | 仓库里没有下载脚本；CoVoST 2 用的是一份内部镜像的 parquet 布局，Common Voice 版本号没有记录 |

### 12.2 手工生成、没有脚本的文件

这些文件是作者在交互式会话里生成的，仓库里找不到生成它们的代码。要复现只能按下面的规则重写，或者由作者把文件加进 git。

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
| 臂 UE、UE_mbr 的启动 | `UE/config.env`；预登记记录 | 7.1 |
| `p3hk`、`p3hk2`、四个外部系统脚本的启动 | 只有日志文件名 | 7.5、7.6 |
| 第二个队列的启动 | `v2_queue.sh` 的环境变量 | 7.5 |
| 第三版的 8 个 bootstrap 文件 | JSON 里记录的 `ref` 和系统清单 | 8.4 |
| 四个 `boot_final_*.json` | 同上 | 8.5 |
| `ca_latency`、`v2_onpol`、`v2_zero` 的运行 | 文件头的用法行 | 8.6、8.7 |
| 原版 drafter 在附录 B 开发集上的运行（`wave2_S1`） | 没有找到启动命令 | 7.7 |
| Talker T1c 的训练与导出 | 无法重建 | 6.6 |

### 12.4 随仓库提供的小文件（`docs/reproduce/artifacts/sst_hsmm/`）

下面的文件都很小，都不含音频或权重。它们原本在 `eval_outputs/` 和 `data/` 下（被 .gitignore 忽略，作者机器上一部分还是指向备份的软链接），现已按原相对路径复制进 `docs/reproduce/artifacts/sst_hsmm/`，共 121 个文件、约 11 MB。clone 之后先把它们放回原位，读者就可以跳过相应的生成步骤（尤其是 12.2 节那些手工生成的条目清单），或者用它们核对自己的结果：

```bash
cd UniSS                                   # 仓库根目录
cp -rn docs/reproduce/artifacts/sst_hsmm/eval_outputs docs/reproduce/artifacts/sst_hsmm/data .
```

`-n` 表示不覆盖已有文件。目录里的 `experiments/sst_hsmm_v1/p3v2cf_report.sh` 只作核对用，**不要**复制回 `experiments/sst_hsmm_v1/`：`v2_cf.sh` 会自己生成这个文件，文件已存在时它会中止（6.5 节）。仍未提供的只有 12.1 节的 `bench/meta/stats.json` 和下文最后一张表里的二进制文件。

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
| `eval_outputs/sst_hsmm_v1/ext/xt/items_{en2zh,zh2en}.jsonl`（由 `ext_xt.sh` 生成，可不加） | 907,939 / 1,079,732 |
| `eval_outputs/sst_hsmm_v1/pfb0/config.txt`、`eval_outputs/mist_w3po_v1/test_robust/UE/config.env` | 252 / 234 |
| `data/open_voicecond_v1/bench/meta/stats.json` | 619,274 |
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
| 外部系统的 `per_item.jsonl`（10 个） | 每个约 0.7–1.0 MB |
| `data/unist_simul_v1/README.md`、`meta.json` | 3,005 / 320 |

**应作为发布资产另行托管、不适合进 git 的二进制：** verifier LoRA 的 `adapter_model.safetensors`（53,531,992 字节）；编码器 adapter 的 `adapters_final.pt`（21,051,854 字节）；LM adapter 的 `adapters_final.pt`（约 53.6 MB）；音色编码器（39,586,333 字节）；音色滤波器（203,744 字节）；Talker T1c 导出目录（3.5 GB）；`v2fit/seqs.pkl`（37,048,350 字节）和 `seqs_cf.pkl`（36,206,565 字节）；`wave14/data/rows_{en2zh,zh2en}.jsonl`（约 59 MB 和 62 MB）。

另外，下列文件在 git 的 HEAD 里，但在作者当前的工作区里已被删除（`git status` 显示为 ` D`）；clone 里是有的，提交时注意不要把删除带进去：`data/open_voicecond_v1/bench/{HELDOUT_BACKGROUNDS.txt, HELDOUT_BACKGROUNDS_MUSAN.txt, HELDOUT_SPEECH.txt, summary.json}`、`data/open_voicecond_v1/ood_single_v1/{build_info,verify}.json`、`data/open_voicecond_v1/realsi_noisy_v1/{build_info,verify}.json`、`eval_outputs/mist_w3po_v1/test_robust/data/build.json`。

### 12.5 环境

- 没有任何环境的安装脚本或版本锁定文件（唯一例外是 Seamless 的 `install_env.sh`）。第 3 节的版本表是从现有环境读出来的，不保证按这些版本号重新安装能得到可用的环境；`vllm_omni_030`（torch 2.13.0+cu132、vllm 0.30.0、vllm-omni 0.30.0）和 `nemo_diar`（NeMo 的某个提交的可编辑安装）尤其如此。
- `comet`、`xtranslator`、`hysimulmt` 三个环境已不在作者当前的机器上，只在备份里。
- 仓库里的 `docs/migration/new_server_run_guide.zh-CN.md` 讲的是从作者自己的备份恢复环境，对外部读者没有用。
- 制表脚本需要 matplotlib，而作者机器上现存的环境里只有 `xtranslator` 装了它。交接文档写的是用 `uniss-eval` 运行制表脚本，但那个环境里没有 matplotlib；实际用的是哪个环境无法确定。这不影响结果，任何带 matplotlib 的 Python 都可以。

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

### 12.7 随机性

| 环节 | 种子 | 是否可逐位复现 |
|---|---|---|
| 数据构建与混音 | 字符串种子的 sha1 / crc32 | 是（给定相同的输入文件和排除清单） |
| 编码器 adapter 训练 | 20261119 | 否（多卡、bf16） |
| verifier 训练 | 20261125 | 否 |
| 滤波器与估计器拟合 | 20261125 | 基本是（CPU；线程数不同可能有末位差异） |
| Thinker 解码 | 贪心 | 否。vLLM 的动态批处理使相同输入的 logits 有微小差异，偶尔改变 argmax |
| Talker | 20261021，温度 0.7，top-p 0.8 | 否（同上，采样对微小差异更敏感） |
| AbS 音色搜索 | 未核查 | 未核查 |
| bootstrap | 20261130 | 是（给定相同的逐条结果） |
| SeamlessStreaming | 没有设种子 | 否 |
| X-Translator 的 TTS | 没有设种子 | 否 |
| Hy-SimulMT 的 TTS | 20261112 + 批次序号 | 未核查 |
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
| 12 | 作者另一篇论文的附录对 Talker T1c 的描述（2,000 步） | 启动脚本默认 3,000 步，当时的覆盖值没有留存 |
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

- 没有重新运行任何训练、解码或打分；所有数字取自作者已有的结果文件和已生成的表。
- 模型的 Hugging Face id 和修订号取自仓库里的运行计划文档；没有对磁盘上的权重算哈希。`Qwen/Qwen3-Omni-30B-A3B-Instruct` 这个 id 是按模型名填写的，仓库里没有下载记录。
- 7.8 节的对照表是通过检索报告和预登记文件整理的。本文确认了表中脚本都被 git 跟踪，并抽查了五处数字（`p0t`、`b38`、`h10`、`p0r` 的结果文件和 iter 里的两处）；其余条目的“是否一致”没有逐个对照结果文件复核，各旁支实验的运行命令也没有核对。
- 附录 Latency Anatomy 里“约一半单元再等一读”的比例，没有找到计算它的脚本。
- 音色编码器 V1 的训练流程（`idea1_m2_pipeline.sh`）只确认了脚本与输出的对应关系，没有逐步核对。
- UE_mbr 是否确以 `ARMS=mbr` 启动，没有从启动日志确认。
- AbS 音色搜索和 Hy-SimulMT TTS 的随机性没有核查。
- Talker 语速设定 U1T3 当初是在哪份数据上选定的，没有核查。
- `$T`（测试音频与基线输出）的总大小没有量。
- 作者运行制表脚本时用的 Python 环境无法确定。
