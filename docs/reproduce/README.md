# 三篇论文的复现指南

| 论文 | 指南 | LaTeX 源码（可直接编译） | 补充文件 |
|---|---|---|---|
| When to Speak: Queue-Aware Amortized Bayesian Commitment for Simultaneous Speech-to-Speech Translation（QABC，ICML 模板） | [QABC_reproduction.zh-CN.md](QABC_reproduction.zh-CN.md) | `paper/bayes_simul_s2st_v19/` | `artifacts/qabc/` |
| Who Said What, and When It Is Heard: A Playback-Queue CRF for Speaker-Attributed Simultaneous Meeting Interpretation（MIST，ACL 模板） | [MIST_reproduction.zh-CN.md](MIST_reproduction.zh-CN.md) | `paper/gstar_si_v22/` | 多数已按原路径入库；`artifacts/mist/` |
| Commit What Will Survive: Anchored Survival Estimation for Simultaneous Speech Translation（SST-HSMM，ICLR 模板） | [SST_HSMM_reproduction.zh-CN.md](SST_HSMM_reproduction.zh-CN.md) | `paper/sst_hsmm_iclr_v3/` | `artifacts/sst_hsmm/` |

clone 之后先在仓库根目录把补充文件放回原位（不覆盖已有文件）：

```bash
cp -rn docs/reproduce/artifacts/qabc/eval_outputs docs/reproduce/artifacts/qabc/data docs/reproduce/artifacts/qabc/paper docs/reproduce/artifacts/qabc/logs .
cp -rn docs/reproduce/artifacts/mist/paper docs/reproduce/artifacts/mist/logs .
```

SST-HSMM 的补充文件不要整体 `cp -rn`：有些测试脚本发现输出已存在会拒绝运行。按 SST-HSMM 指南“复现路线”A4 步的带排除项的命令放回。

编译 PDF：QABC 和 SST-HSMM 在各自目录运行 `tectonic main.tex`；MIST 的参考 PDF 用 pdfLaTeX（`pdflatex main && bibtex main && pdflatex main && pdflatex main`）编译，tectonic 也能编译，但页数多一页。

每篇指南的第 12 节列出 clone 后仍无法复现的部分（未公开的自训模型、非公开数据、没有留存的命令行等）。

运行环境与公开模型版本在 `envs/`：13 个 Python 环境的完整 `pip freeze` 和 conda 显式清单、venv 的叠加关系、作者机器的驱动和 CUDA 版本；`envs/public_models.tsv` 是所有公开模型和数据集的确切 revision（已逐个确认仍可下载）；不在 HF 上的 Paraformer、CAM++、AutoPCP 镜像在 checkpoints 仓库的 `public_mirror/`。说明和重建命令见 [envs/README.md](envs/README.md)。

作者发布的数据和权重在三个 Hugging Face 仓库（目前都是 private）：

| 仓库 | 类型 | 内容 | 大小 |
|---|---|---|---|
| `happyjason/simul-s2st-checkpoints` | model | 三篇共用的 Talker T1c，加各篇的 LoRA、Talker、adapter（目录说明见 `scripts/hf/README_checkpoints.md`） | 338 个文件，58.9 GB（2026-12-21 补了 Paraformer、CAM++、AutoPCP 的镜像 `public_mirror/`，以及 R2、T1b 原始导出等） |
| `happyjason/simul-s2st-ami-zh` | dataset | MIST 的 AMI 中文数据：译文、合成语音、重配音会议、训练行和窗口（`scripts/hf/README_ami_zh.md`） | 3,621 个文件，31.2 GB |
| `happyjason/simul-s2st-train-data` | dataset | 三篇的训练数据、不能从公开来源重建的测试集，以及解码输出的文本部分，共 34 个包，每个包是若干个不超过 10 GB 的 tar 分片（文本包用 zstd 压缩成 `.tar.zst`）；包的列表见 `scripts/hf/README_train_data.md` | 88 个文件（含 `README.md`、`.gitattributes`），211.8 GB |

成员路径都相对仓库根目录，在根目录解开即可：

```bash
hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data --include "<包名>*"
for t in hf_data/<包名>-*.tar; do tar -xf "$t"; done
for t in hf_data/<包名>-*.tar.zst; do zstd -dc "$t" | tar -xf -; done
```

每篇指南开头的“复现路线”写明该论文要下载哪些包、哪些包要在跑测试之前解开、哪些只在重算表格时才解开。打包和上传脚本在 `scripts/hf/`。
