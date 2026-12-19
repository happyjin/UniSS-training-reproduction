# SST-HSMM 复现用的小文件

这里的文件按仓库根目录的相对路径存放，原本位于 `eval_outputs/` 和 `data/` 下（被 `.gitignore` 忽略）。用途和清单见 `docs/reproduce/SST_HSMM_reproduction.zh-CN.md` 第 12.2 和 12.4 节。

放回原位（在仓库根目录执行，不覆盖已有文件）：

```bash
cp -rn docs/reproduce/artifacts/sst_hsmm/eval_outputs docs/reproduce/artifacts/sst_hsmm/data .
```

`experiments/sst_hsmm_v1/p3v2cf_report.sh` 只作核对用，不要复制回 `experiments/`：`v2_cf.sh` 会生成它，文件已存在时会中止。

不在这里的：`data/open_voicecond_v1/bench/meta/stats.json`，以及所有模型权重和大于几 MB 的中间文件。
