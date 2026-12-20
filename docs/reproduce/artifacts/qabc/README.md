# QABC 复现用的补充文件

这里的文件按仓库根目录的相对路径存放；原位置被 `.gitignore` 忽略、位于嵌套 git 仓库里，或只在作者的备份里。用途见 `docs/reproduce/QABC_reproduction.zh-CN.md` 第 2.5 和 12.1 节。

放回原位（在仓库根目录执行，不覆盖已有文件）：

```bash
cp -rn docs/reproduce/artifacts/qabc/eval_outputs docs/reproduce/artifacts/qabc/data docs/reproduce/artifacts/qabc/paper docs/reproduce/artifacts/qabc/logs .
```

## recovered/

Two tool outputs recovered on 2026-12-20 from the author's Claude session transcript (2026-10-23), because the run directories behind them are lost: the `si_bayes_lr` fit output behind `tab:calib` (plus the oracle-units line), and the `si_text_eval` summary of the RealSI oracle run behind two cells of `tab:oracle`. They are records to check the paper against, not inputs to any script; nothing needs to be restored from this folder.
