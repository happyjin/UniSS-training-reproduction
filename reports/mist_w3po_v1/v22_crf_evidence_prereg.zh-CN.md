# v22 CRF 证据实验预注册（2026-12-04，跑之前写）

目的：回应"PA 的收益只是说快了 / CRF 在测试时没用 / 延迟项不必要"。文本一律是 B 的 read-merged 文本（`_rl`），每个变体两个合成种子。
测试集（AMI、AliMeeting、AMI En→Zh）每个变体只跑一次，全部报告；设计选择只看 dev。检验：按会议配对、精确符号翻转，Holm 校正。

## 实验 1：匹配延迟的质量对比（纯推理）

- 新增固定加速行 F6 / F8 / F10（`c1q0s<N>`，基础 Talker 单样本，积压无关），只跑三个测试集，与已有 F2 / F3 / F4 连成对照曲线。
- 主检验：论文工作点 R4（PA 单样本）在每个测试集上，对 EndOffset 上相邻的两个 F 点（一个不快于 R4、一个不慢于 R4）的 tcpASR-BLEU 差，6 项 Holm。
  若 R4 的 EndOffset 低于所有 F 点，则只对最快的 F 点检验，并说明"对照曲线未覆盖"。
- 判定：某测试集上 R4 对两个相邻点 BLEU 都不低、且至少一个显著更高 → 该集上写"相同听到延迟下 PA 质量更高"。否则照实写持平或更低。
- 描述性：B01 / B02 / B04 同样处理；另报在 R4 的 EndOffset 处线性内插的 F 曲线 BLEU。

## 实验 2：测试时用 CRF 势函数选样本

- 势函数与训练一致：τ·lpbar + β·(−CTC NLL) − λ·m(q)·d·(W+1)/2；λ = 训练格在论文预算（A′ − 0.3 s）下的对偶值（0.497 / 0.703），
  m(q) = 训练格上按积压分箱的平均未来乘子（`v21_check1`），τ、β 同训练。没有新的可调参数。配置 `eval_outputs/mist_w3po_v1/talker_crf/v22_crfsel/`。
- 两个候选做法（每块都是两个样本，与 MIST 的推理代价相同）：
  `plemcrf` = MIST（R5）的两个同速样本，改用势函数选；`plemcrf2` = Talker 自选语速和自选语速 + 2 各一个样本，势函数选。
- dev 选择（devz、deve）：合格 = 两个 dev 集上 tcpASR-BLEU 都不显著低于 R5（差 ≥ 0，或 p ≥ 0.05）；
  合格者中取 EndOffset 相对 R5 的平均相对变化更低的一个；若没有合格者，或胜者在两个 dev 集上 EndOffset 都不低于 R5 → 不跑测试集，报告为无效。
- 测试主检验：胜者 − R5 的 EndOffset 与 tcpASR-BLEU，三个测试集，6 项 Holm。
- 判定：EndOffset 至少两个集显著更低、BLEU 无一显著更低 → "同一势函数用于测试时解码，进一步降低听到延迟"。
  BLEU 任一集显著更低 → 不采用（质量门槛），照实报告。

## 实验 3：延迟项的必要性（BoN Talker，Zh→En）

- `bonk1`：只按质量加权（λ = 0）的后验训练的 Talker（已有，`talker_bon_20261111T062620Z`，同候选、同步数），单样本、自选语速、无打分器，跑 AMI、AliMeeting。
- 主检验：R4 − BoN 的 EndOffset 与 tcpASR-BLEU，4 项 Holm。
- 判定：EndOffset 两个集都显著更低且 BLEU 不显著更低 → "CRF 的延迟项是延迟下降的来源，不是微调本身"。否则照实写。
- 限制：仅 Zh→En；一个训练种子。

## 卫生

卡 3–7（0–2 为他人任务，写入 `exclude_cards`）；跑前按 PID 停本人占卡程序，结束后重启 `rearm_workload_ckpt.sh`。输出打包到 S3。不删除任何文件。

## 补充（2026-12-08，结果出来前写下）：实验 3b —— En→Zh 的只按质量训练的 Talker

- 目的：把实验 3 补到 En→Zh。
- 训练：与 En→Zh PA Talker 完全相同（`run_talker_crf.sh`，T1c 起点，1200 步，4 卡，导出第 400 步），只把行文件换成
  `talker_rows --mode bon`（同一批候选，λ=0，无格）。运行名 `talker_bon_en2zh_v22`。
- 推理：En→Zh 测试集，B 的 read-merged 文本，变体 `bonk1`（单样本、Talker 自身语速），两个 TTS 种子，只跑一次。
- 比较：en 上 R4 − BoN 的 EndOffset 和 ASR-BLEU（配对，按会议）。预期方向：EndOffset 为负，BLEU 不低。
- 无论方向如何都报告；输出 `v22_test_b.json`。

## 补充（2026-12-09，结果出来前写下）：实验 4 —— local-only 教师的 Talker

- 目的：模拟审稿 W1，隔离 backward message。教师 `q_loc(c|h) ∝ exp φ^λ(h,c)`（节点势逐块归一，无 β），λ 二分到与 PA 相同的预算；
  预检见 `eval_outputs/mist_w3po_v1/talker_crf/v23_local/precheck_*.json`。
- 训练：两个方向，与 PA Talker 相同配方，只换行文件；运行名 `talker_local_{zh2en,en2zh}_v23`（En→Zh 导出第 400 步）。
- 推理：ami / ali / en，变体 `localk1`（与 R4、BoN 相同的解码），两个 TTS 种子，只跑一次。
- 比较：R4 − LOC 的 EndOffset 和 ASR-BLEU（配对，按会议）；LOC − BoN、LOC − R2 作参考。输出 `v23_test.json`。
- 预检给出的预期：EndOffset 相近或 LOC 略低，BLEU 差别很小。是否写入论文由用户在看到结果后决定；
  无论是否写入，论文中关于"未隔离 backward message"的陈述须与结果一致。
