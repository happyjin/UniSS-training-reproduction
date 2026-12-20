# 三篇论文的复现指南

| 论文 | 指南 | LaTeX 源码（可直接编译） | 补充文件 |
|---|---|---|---|
| When to Speak: Queue-Aware Amortized Bayesian Commitment for Simultaneous Speech-to-Speech Translation（QABC，ICML 模板） | [QABC_reproduction.zh-CN.md](QABC_reproduction.zh-CN.md) | `paper/bayes_simul_s2st_v19/` | `artifacts/qabc/` |
| Who Said What, and When It Is Heard: A Playback-Queue CRF for Speaker-Attributed Simultaneous Meeting Interpretation（MIST，ACL 模板） | [MIST_reproduction.zh-CN.md](MIST_reproduction.zh-CN.md) | `paper/gstar_si_v22/` | 多数已按原路径入库；`artifacts/mist/` |
| Commit What Will Survive: Anchored Survival Estimation for Simultaneous Speech Translation（SST-HSMM，ICLR 模板） | [SST_HSMM_reproduction.zh-CN.md](SST_HSMM_reproduction.zh-CN.md) | `paper/sst_hsmm_iclr_v3/` | `artifacts/sst_hsmm/` |

clone 之后先在仓库根目录把补充文件放回原位（不覆盖已有文件）：

```bash
cp -rn docs/reproduce/artifacts/qabc/eval_outputs docs/reproduce/artifacts/qabc/data docs/reproduce/artifacts/qabc/paper docs/reproduce/artifacts/qabc/logs .
cp -rn docs/reproduce/artifacts/mist/paper .
```

SST-HSMM 的补充文件不要整体 `cp -rn`：有些测试脚本发现输出已存在会拒绝运行。按 SST-HSMM 指南“复现路线”A4 步的带排除项的命令放回。

编译 PDF：QABC 和 SST-HSMM 在各自目录运行 `tectonic main.tex`；MIST 的参考 PDF 用 pdfLaTeX（`pdflatex main && bibtex main && pdflatex main && pdflatex main`）编译，tectonic 也能编译，但页数多一页。

每篇指南的第 12 节列出 clone 后仍无法复现的部分（未公开的自训模型、非公开数据、没有留存的命令行等）。

自训模型在 Hugging Face 模型仓库 `happyjason/simul-s2st-checkpoints`（约 47 GB，三篇共用的 Talker T1c 加各篇的 LoRA、Talker、adapter），MIST 的 AMI 中文数据在数据集仓库 `happyjason/simul-s2st-ami-zh`（约 28 GB）。目前两者都是 private。下载和放置方法见每篇指南第 2 节末尾的“权重与数据的下载”；上传脚本在 `scripts/hf/`。
