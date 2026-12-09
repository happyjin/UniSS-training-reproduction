# v22 CRF 证据实验结果（2026-12-04）

预注册：`reports/mist_w3po_v1/v22_crf_evidence_prereg.zh-CN.md`。数据：`eval_outputs/mist_w3po_v1/joint/v11f_analysis/v22_dev.json`、`v22_test.json`。
检验：按会议配对符号翻转，Holm 校正。测试集每个变体只跑一次，全部列出。

## 结论

| 实验 | 结果 | 对 CRF |
|---|---|---|
| 1 匹配延迟的质量对比 | Zh→En：相同 EndOffset 下 PA 比固定加速 BLEU 高 0.26–0.31（Holm 显著）；En→Zh 不显著（+0.09） | Zh→En 有利；En→Zh 中性 |
| 2 测试时 CRF 势函数选样本 | dev 上 EndOffset 降 0.07–0.09 s，但 deve 的 BLEU 降 0.07–0.08（显著），未过质量门槛；按预注册未跑测试集 | 不成立，不能写成贡献 |
| 3 延迟项的必要性（Zh→En） | PA 比只按质量训练的 Talker EndOffset 低 0.085 / 0.128 s（Holm 显著），BLEU 无差异 | 有利 |

## 实验 1：固定加速曲线（F2–F10）对 PA

| 集合 | F2 | F4 | F6 | F8 | F10 | R4 (PA) |
|---|---|---|---|---|---|---|
| ami EndOffset (s) | 3.330 | 3.254 | 3.205 | 3.202 | 3.196 | 3.135 |
| ami ASR-BLEU | 19.86 | 19.84 | 19.87 | 19.82 | 19.86 | 20.17 |
| ali EndOffset (s) | 3.522 | 3.393 | 3.312 | 3.258 | 3.232 | 3.243 |
| ali ASR-BLEU | 17.48 | 17.48 | 17.56 | 17.55 | 17.55 | 17.82 |
| en EndOffset (s) | 3.060 | 2.997 | 2.963 | 2.943 | 2.926 | 2.902 |
| en ASR-BLEU | 31.89 | 31.91 | 31.88 | 31.90 | 31.83 | 31.93 |

预注册比较（R4 对相邻 F 点的 BLEU，Holm）：

| 比较 | BLEU 差 | 95% CI | Holm p |
|---|---|---|---|
| ami R4−F10 | +0.31 | [0.19, 0.45] | 0.002 |
| ali R4−F8 | +0.27 | [0.14, 0.39] | 0.004 |
| ali R4−F10 | +0.26 | [0.09, 0.39] | 0.018 |
| en R4−F10 | +0.09 | [−0.02, 0.23] | 0.17 |

- ami 和 en 上固定加速到 pace+10 仍达不到 R4 的 EndOffset（ami 在 3.20 s 附近饱和，R4 再低 0.061 s；en 低 0.024 s），所以这两个集合只有 F10 一个相邻点，共 4 个比较而非 6 个。
- ali 上 R4 落在 F8 与 F10 之间（EndOffset 差 −0.016 / +0.011 s，均不显著），是严格的匹配延迟对比。
- 固定加速的 BLEU 在整条曲线上不变（ami 19.82–19.87，ali 17.48–17.56）。
- 预算点：ami/ali 的 B01/B02/B04 对相邻 F 点 BLEU 均高 0.26–0.41；en 的 B02/B04 比 F 点低 0.24–0.40（显著）。

## 实验 2：测试时选择（dev）

| 集合 | 变体 | BLEU 差 (对 R5) | p | EndOffset 差 (s) |
|---|---|---|---|---|
| devz | plemcrf | +0.02 | 0.82 | −0.073 |
| devz | plemcrf2 | +0.02 | 0.88 | −0.086 |
| deve | plemcrf | −0.07 | 0.007 | −0.073 |
| deve | plemcrf2 | −0.08 | 0.020 | −0.081 |

两种做法在 deve 上 BLEU 显著下降，按预注册门槛均淘汰，未跑测试集。

## 实验 3：PA 对只按质量训练的 Talker（BoN，Zh→En）

| 集合 | R2 | BoN | R4 (PA) | R4−BoN EndOffset | R4−BoN BLEU |
|---|---|---|---|---|---|
| ami | 19.88 / 3.311 | 20.25 / 3.220 | 20.17 / 3.135 | −0.085 s (Holm p<0.001) | −0.08 (n.s.) |
| ali | 17.48 / 3.467 | 17.74 / 3.370 | 17.82 / 3.243 | −0.128 s (Holm p<0.001) | +0.07 (n.s.) |

（格内为 BLEU / EndOffset。）BoN−R2 的 BLEU 为 +0.37 / +0.25（显著）。

## 可写与不可写

可写：
- Zh→En 上，相同听到延迟下 PA 的 BLEU 高于固定加速 0.26–0.31；固定加速不改变 BLEU。
- 势函数中的延迟项在 BLEU 不变的情况下再降低 EndOffset 0.085–0.128 s（对只按质量训练的 Talker）。
- ami 上固定加速在 pace+10 内达不到 PA 的 EndOffset。

不可写：
- 实验 1 的 BLEU 优势来自延迟项：BoN 也有同样的 BLEU 增益，它来自势函数的可懂度项。
- 测试时用 CRF 势函数选样本是贡献（未过 dev 门槛）。
- En→Zh 上 PA 的质量优势（不显著；B02/B04 更低）。

附录（中性表述）：实验 2 的 dev 表；En→Zh 的实验 1 行。

## 实验 3b（2026-12-08）：En→Zh 的 PA 对只按质量训练的 Talker

数据：`eval_outputs/mist_w3po_v1/joint/v11f_analysis/v22_test_b.json`。训练 `talker_bon_en2zh_v22`（与 En→Zh PA 相同配方，第 400 步导出）。

| 集合 | R2 | BoN | R4 (PA) | R4−BoN EndOffset | R4−BoN BLEU |
|---|---|---|---|---|---|
| en | 31.91 / 3.051 | 31.98 / 2.984 | 31.93 / 2.902 | −0.083 s（95% CI [−0.090, −0.074]） | −0.07（CI [−0.17, 0.04]） |

（格内为 BLEU / EndOffset。）BoN−R2：EndOffset −0.066 s，BLEU +0.08。

三个测试集合并：延迟项使 EndOffset 再降 0.085 / 0.128 / 0.083 s（AMI / AliMeeting / En→Zh），BLEU 差 −0.08 / +0.07 / −0.07。
PA 相对 R2 的延迟下降中，延迟项占 48% / 57% / 56%（0.085/0.176、0.128/0.224、0.083/0.149）。

可写：两个方向上，势函数的延迟项都在 BLEU 基本不变的情况下降低 EndOffset 约 0.08–0.13 s，占 PA 延迟收益的一半左右。

## 实验 4（2026-12-09）：local-only 教师的 Talker（隔离 backward message）

数据：`eval_outputs/mist_w3po_v1/joint/v11f_analysis/v23_test.json`；预检 `eval_outputs/mist_w3po_v1/talker_crf/v23_local/precheck_*.json`。
训练 `talker_local_{zh2en,en2zh}_v23`（与 PA 相同配方与预算，教师不含 β；En→Zh 第 400 步）。格内 BLEU / EndOffset。

| 集合 | R2 | BoN (λ=0) | LOC (local-only) | R4 (PA, 完整 CRF) | R4−LOC EndOffset | R4−LOC BLEU |
|---|---|---|---|---|---|---|
| AMI Zh→En | 19.88 / 3.311 | 20.25 / 3.220 | 20.30 / 3.112 | 20.17 / 3.135 | +0.023 s [0.015, 0.032] | −0.13 [−0.23, −0.03] |
| AliMeeting | 17.48 / 3.467 | 17.74 / 3.370 | 17.91 / 3.218 | 17.82 / 3.243 | +0.025 s [0.014, 0.036] | −0.09 [−0.24, 0.05] |
| AMI En→Zh | 31.91 / 3.051 | 31.98 / 2.984 | 31.73 / 2.844 | 31.93 / 2.902 | +0.058 s [0.047, 0.070] | +0.20 [0.08, 0.33] |

- Zh→En 两个集合：local-only 略早（0.02–0.03 s）且 BLEU 不低，完整 CRF 没有优势。
- En→Zh：local-only 早 0.058 s，但 BLEU 低 0.20，并低于 R2（−0.18）；完整 CRF 保住了质量（R4−R2 +0.02）。
- 结论：训练后的 Talker 上，backward message 相对局部延迟惩罚的优势未在两个方向成立；仅 En→Zh 有"同预算下质量保留更好"的一面。
- 延迟项本身的结论（实验 3 / 3b）不受影响：LOC 与 R4 都比 BoN 早 0.08–0.15 s。
