# 运行环境与公开模型的锁定清单

三篇论文用到的 13 个 Python 环境、作者机器的系统信息，以及所有公开模型的确切版本。2026-12-21 从作者机器和 S3 备份导出。三篇复现指南第 3 节的版本表只列了核心包，以本目录为准。

## 作者机器

| 项 | 值 |
|---|---|
| GPU | 8 × NVIDIA H200（141 GB） |
| 驱动 | 595.91.07 |
| CUDA 工具链（`nvcc`） | 13.2 |
| 系统 | Amazon Linux 2023，x86_64 |
| 根目录 | `$J` = `/opt/dlami/nvme/jasonleeeli`（环境里的绝对路径都以它开头） |

## 13 个环境

每个子目录：
- `pip_freeze.txt`：Python 包的完整清单；
- `info.json`：来源、Python 版本、关键包版本、重复的 dist-info；
- venv 另有 `pyvenv.cfg`：它建在哪个解释器上，是否继承系统 site-packages；
- conda 环境另有 `conda_explicit.txt`（可直接 `conda create --file`）和 `conda_list.txt`。

"来源"一列：
- **实机**：本机仍在用的环境，`pip_freeze.txt` 是真实的 `pip freeze --all` 输出。`pip_metadata_scan.txt` 是按 dist-info 元数据扫出的对照清单，两者已交叉核对。
- **S3**：本机已不在的环境，从 S3 备份按 dist-info 元数据读出，没有运行备份里的解释器。同一包留了两份 dist-info 的，行尾会标 `DUPLICATE`，目前只有 `comet` 的 setuptools 一处。

| 环境 | 类型（建在哪个之上） | Python | 关键版本 | 来源 | 用在 |
|---|---|---|---|---|---|
| `uniss-eval` | conda | 3.12.13 | torch 2.6.0（cu124）、transformers 4.53.1、vllm 0.8.5.post1、flash_attn 2.8.3.post1、transformer_engine 2.6.0.post1、stopes（git `a4e75e8`） | 实机 | 三篇：打分、分析，也是多数 venv 的底座 |
| `qwen3omni` | venv，`--system-site-packages` 叠在 `uniss-eval` 上 | 3.12.13 | 只覆盖 8 个包，如 transformers 5.19.0 | 实机 | 三篇：Megatron 训练、导出、合并（指南里的 `$PYQ`） |
| `uniss-train` | conda | 3.12.13 | 与 `uniss-eval` 同一套 torch/TE/flash_attn | 实机 | `uniss-formal-align-v1` 的底座 |
| `uniss-formal-align-v1` | venv，`--system-site-packages` 叠在 `uniss-train` 上 | 3.12.13 | transformers 4.57.6 等 31 个包 | S3 | QABC |
| `vllm_omni_030` | venv，建在 `uniss-eval` 的解释器上（不继承） | 3.12.13 | torch 2.13.0+cu132、vllm 0.30.0、vllm-omni 0.30.0、transformers 5.14.1 | 实机 | 三篇：Thinker/Talker 推理 |
| `nemo_diar` | venv（同上） | 3.12.13 | torch 2.11.0+cu128、NeMo Speech（git `d6b28a9`） | 实机 | MIST、SST：说话人后验 |
| `align_omni_v1` | venv，`--system-site-packages` 叠在 `qwen3omni` 上 | 3.12.13 | sentence-transformers 6.1.0 等 6 个包 | S3 | QABC 数据：OmniAlign 对齐 |
| `tts_schemes` | venv（建在 `uniss-eval` 的解释器上） | 3.12.13 | torch 2.6.0+cu124、transformers 4.57.3 | S3 | QABC、SST：Qwen3-TTS 基线 |
| `comet` | venv（同上） | 3.12.13 | unbabel-comet 2.2.7、torch 2.15.0 | S3 | MIST、SST：COMET |
| `hysimulmt` | venv（同上） | 3.12.13 | vllm 0.31.0、torch 2.13.0、SimulInfer 0.5.18（`Tencent-Hunyuan/Hy-SimulMT` `7efcb18c`） | S3 | QABC、SST：Hy-SimulMT 基线 |
| `xtranslator` | venv（同上） | 3.12.13 | vllm 0.14.0、torch 2.9.1、qwen-asr 0.0.6、X-Voice（`817bcdd9`，editable） | S3 | 三篇：X-Translator 基线 |
| `multi_speaker` | conda | 3.11.15 | torch 2.11.0、vllm 0.24.0 | 实机 | `s2st_baselines` 的底座 |
| `s2st_baselines` | venv，建在 `multi_speaker` 的解释器上 | 3.11 | torch 2.2.2（cu121）、fairseq2 0.2.1、seamless_communication（`9a081e93`） | S3 | 三篇：SeamlessStreaming 基线（官方安装脚本 `experiments/s2st_baselines_v1/seamless/install_env.sh`） |

### 按清单重建

新机器上先装 conda 和 `hf` 命令行工具，下面的命令都假设它们已经在 PATH 里（2026-12-21 在一台没有 conda 的环境里验证过这一步）：

```bash
J=/opt/dlami/nvme/jasonleeeli
curl -sSL -o Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3.sh -b -p $J/softwares/miniforge3
export PATH=$J/softwares/miniforge3/bin:$PATH
pip install "huggingface_hub[hf_xet]"     # 提供 hf 命令
hf auth login                             # 私有仓库需要作者授权的账号
```

```bash
# conda 环境：基础包都来自 Anaconda pkgs/main，地址和 md5 已逐个验证可下载
conda create -p $J/conda_envs/uniss-eval --file docs/reproduce/envs/uniss-eval/conda_explicit.txt
$J/conda_envs/uniss-eval/bin/pip install -r <(grep -v -E '^-e |^#' docs/reproduce/envs/uniss-eval/pip_freeze.txt)
#   torch 2.6.0 用 PyPI 默认的 cu124 轮子；flash_attn、transformer_engine 要按 CUDA 版本编译或取官方轮子
#   stopes：pip install -e git+https://github.com/facebookresearch/stopes.git@a4e75e8cb5b8eed629ac0056f301d32d8f194db2#egg=stopes

# 叠加式 venv：照 pyvenv.cfg 的 home 和 include-system-site-packages 建
$J/conda_envs/uniss-eval/bin/python -m venv --system-site-packages $J/conda_envs/qwen3omni
$J/conda_envs/qwen3omni/bin/pip install --no-deps -r <(grep -v '^#' docs/reproduce/envs/qwen3omni/pip_freeze.txt)

# 带 +cuXXX 后缀的 torch 要加 PyTorch 的索引：
#   vllm_omni_030：--extra-index-url https://download.pytorch.org/whl/cu132
#   nemo_diar：    --extra-index-url https://download.pytorch.org/whl/cu128
#   tts_schemes：  --extra-index-url https://download.pytorch.org/whl/cu124
```

本地源码目录：`stopes`、`NeMo-Speech`、`X-Voice`、`X-Translator`、`Hy-SimulMT`、`seamless_communication` 都已核对过（2026-12-21，忽略文件权限位后跑 `git status`），相对上面记下的公开 commit **没有任何内容改动**，唯一的差异是 S3 同步丢掉的符号链接和两个从没初始化过的子模块（X-Voice 的 `F5-TTS`、`BigVGAN`）。所以按公开 commit 克隆即可。

行尾标 `# editable …` 或 `# local …` 的包是从本地源码装的，源码的 commit 见上表和各指南第 3 节，例如 SimulInfer、seamless_communication、X-Voice、NeMo。`multi_speaker` 里的 `vibevoice` 来自同事的项目目录，三篇论文都不用它。

### 重装后的检查

`scripts/hf/envs/smoke_env.py` 用环境自己的解释器逐个 import 关键包（不用 GPU），输出 `SMOKE_OK` 或 `SMOKE_FAIL`：

```bash
CUDA_VISIBLE_DEVICES= $J/conda_envs/uniss-eval/bin/python scripts/hf/envs/smoke_env.py uniss-eval
```

各环境要测的包列在脚本里。

## 公开模型和数据集的确切版本

`public_models.tsv`：三篇用到的 25 个 Hugging Face 公开模型和数据集，每个都有作者当时用的 revision 和它的出处（HF 缓存的 `refs/main`、`hf download --local-dir` 留下的元数据，或文件 sha256 比对）。2026-12-21 已逐个向 HF 确认这些 revision 仍可下载。下载时请都带上 `--revision <revision>`：

```bash
while IFS=$'\t' read kind id rev _; do [ "$kind" = kind ] && continue
  hf download "$id" --revision "$rev" $([ "$kind" = dataset ] && echo --repo-type dataset) --local-dir "<目标目录>"
done < docs/reproduce/envs/public_models.tsv
```

`nvidia/Nemotron-3-Diarization`：`setup_nemo_diar.sh` 用 `curl …/resolve/main/…` 下载，没有钉版本。作者那份 `.nemo` 的 sha256 是 `867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d`，2026-09-18 之后的 HF 版本（含 `52a43267`）都是这个文件，更早的版本不是。下载后请核对 sha256。

### 不在 Hugging Face 上的三个模型：私有镜像

ModelScope 只记了 `master` 分支，没有版本号；AutoPCP 来自 stopes 的发布。为防止上游更新导致分数变化，作者本机的原件已镜像到私有仓库 `happyjason/simul-s2st-checkpoints` 的 `public_mirror/` 下。sha256 见 `public_mirror_sha256.tsv`。

| 模型 | 用途 | 镜像路径 | 原件位置 |
|---|---|---|---|
| ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`（Apache-2.0） | 中文 ASR-BLEU | `public_mirror/modelscope/iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch/` | 放到 `$MODELSCOPE_CACHE/models/iic--speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch/snapshots/master/`（作者 `MODELSCOPE_CACHE=$J/cache/modelscope`） |
| ModelScope `iic/speech_campplus_sv_zh-cn_16k-common`（Apache-2.0） | X-Translator 的说话人向量 | `public_mirror/modelscope/iic/speech_campplus_sv_zh-cn_16k-common/` | `$J/models/xtranslator/campplus/` |
| stopes `AutoPCP-multilingual-v2` | 韵律保持分数 | `public_mirror/stopes/AutoPCP-multilingual-v2/` | `$J/evaluation_models/AutoPCP-multilingual-v2/` |

```bash
hf download happyjason/simul-s2st-checkpoints --local-dir hf_ckpt --include "public_mirror/*"
```

还有一个模型既不在 HF 也没有镜像：腾讯 Hy-MT2-30B-A3B-FP8，只用来给 AliMeeting 生成机器翻译参考。它的输出已经在 `mist/alimeeting_refs` 里，复现不需要它。
