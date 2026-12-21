# QABC 复现用的补充文件

这里的文件按仓库根目录的相对路径存放；原位置被 `.gitignore` 忽略、位于嵌套 git 仓库里，或只在作者的备份里。用途见 `docs/reproduce/QABC_reproduction.zh-CN.md` 第 2.5 和 12.1 节。

放回原位（在仓库根目录执行，不覆盖已有文件）：

```bash
cp -rn docs/reproduce/artifacts/qabc/eval_outputs docs/reproduce/artifacts/qabc/data docs/reproduce/artifacts/qabc/paper docs/reproduce/artifacts/qabc/logs .
```

## recovered/

Two tool outputs recovered on 2026-12-20 from the author's Claude session transcript (2026-10-23), because the run directories behind them are lost: the `si_bayes_lr` fit output behind `tab:calib` (plus the oracle-units line), and the `si_text_eval` summary of the RealSI oracle run behind two cells of `tab:oracle`. They are records to check the paper against, not inputs to any script; nothing needs to be restored from this folder.

## talker_tensorboard/

Megatron training arguments (all ~830 `args` entries as written to TensorBoard) and the per-step `learning-rate` / `loss`
curves of the Talker chain and the two consensus-label adapters, extracted on 2026-12-21 from the original TensorBoard
event files in the author's older backup (`runs/uniss_qwen3_omni_v1/`). One JSON per event file
(`<run>.<pid>.json`); a run that was restarted has two files (first segment 100 steps, then the continuation).

| File | Run | Role |
|---|---|---|
| `e2_clean1_kl05_teacher_20261021T095400Z.3535301.json` | R2 | Talker step 1 (QABC guide §6.1); init `pretrained_models/UniSS_full`, 2000 steps |
| `si_t1b_20261021T164343Z.{3976500,3989151}.json` | T1b | Talker step 2 (§6.2); init and teacher = R2 export; checkpoint 1000 is used |
| `si_t1c_20261021T181440Z.{4123819,4142980}.json` | T1c | Talker step 3 (§6.3); `uniss_path` = T1b `probe_iter0001000` export, teacher = R2 export, 2000-step schedule, warm-up 50, step 1500 is used |
| `thinker_sd_v1_20261022T101727Z.1059706.json`, `thinker_sd_v2_20261022T113337Z.1684110.json` | consensus-label adapters 1 and 2 | ablation table only (§6.5 table) |

Use them to check a retrained run step by step: e.g. T1c's learning rate is 2.0e-6 at step 110, 9.985e-6 at 200,
2.94e-6 at 1500 (the restart without optimizer state re-warms from step 100), and T1b's is 8.03e-6 at step 1000.
Paths inside are the author's absolute paths.
