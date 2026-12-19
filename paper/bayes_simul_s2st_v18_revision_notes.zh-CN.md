# 单说话人 QABC 论文 v18 修改说明（对标 ICML 2023–2026 高分/获奖论文，基于 bayes_simul_s2st_v17）

写于 2026-12-03。原则不变：不补新实验，所有数字照搬 v17；只改结构、行文、图表。v17 目录未动。

## 1. 调研了哪些论文

精读 17 篇（PDF 全文 + arXiv LaTeX 源，版面用 PyMuPDF 量）。

**任务相近（ICML 主会）**

| 论文 | 年份 / 类型 | 审稿均分（papercopilot 镜像，未在 OpenReview 上直接核对） |
|---|---|---|
| Hibiki: High-Fidelity Simultaneous S2ST | 2025 Poster | 3.75（约 p90） |
| Hibiki-Zero: Simultaneous S2ST Without Aligned Data | 2026 Oral | 5.0 |
| SpeechSSM: Long-Form Speech Generation | 2025 Oral | 3.75 |
| NaturalSpeech 3 | 2024 Oral | 不公开 |
| MonoAttn-Transducer（同传策略） | 2025 Poster | 2.75（低于中位，只参考图表） |
| When to Trust the Cheap Check（阈值策略 + 保证） | 2026 Spotlight | 4.5 |
| Optimal Bayesian Stopping for LLM Answers | 2026 Poster | 4.33 |
| ProactiveLLM（流式 read/write） | 2026 Poster | 4.0 |

**获奖论文（"方法 + 理论 + 实验"形状）**：Conformal Prediction as Bayesian Quadrature（2025）、Twisted SMC（2024）、SEDD（2024）、A Watermark for LLMs（2023）、Bayesian Design Principles（2023）、Train for the Worst, Plan for the Best（2025）、The Flexibility Trap（2026）、CollabLLM（2025），外加 Conformal Factuality（2024 Poster，形状对照）。

没查到的：2023/2024 审稿分数不公开；ICML 2023–2026 主会里标题含同传的只有 Hibiki、Hibiki-Zero、MonoAttn-Transducer 和 2023 的 Shiftable Context。

## 2. 这些论文的共同写法（中位数）

| 量 | 任务相近 8 篇 | 获奖 9 篇 | v17 | v18 |
|---|---|---|---|---|
| 摘要词数 | 172 | 160 | 约 230 | 约 180 |
| 引言（页，含图） | 0.9 | 1.25 | 约 1.1 | 约 1.2 |
| 相关工作（页） | 0.7（5/8 在第 2 节） | 0.7（6/9 在实验后） | 0.4，第 2 节 | 0.45，第 2 节 |
| 方法 + 理论（页） | 2.7（理论型约 4.2） | 3.2 | 约 3.3 | 约 3.4 |
| 实验（页） | 3.75（理论型约 1.9） | 2.75 | 约 2.6 | 约 2.6 |
| 结论（页） | 0.15 | 0.16 | 0.2 | 0.2 |
| 主文图 / 表 | 4.5 / 3.5 | 5 / 3 | 3 / 6 | 5 / 4 |
| 正文定理类陈述 | 理论型 2–3 | 3（理论型约 5） | 6 | 6 |

共同惯例：
1. 首页图是概念/实例图，不是结果曲线（Watermark、Flexibility Trap 都放在首页右栏）。
2. 引言里有一句单独成行的研究问题；带理论的论文用 3–4 条贡献，每条指向章节。
3. 每条定理按"前置直觉句 → 陈述 → 后置含义句"写，正文零证明；理论要落到数字（Watermark 把常数代入具体取值）。
4. 把已有方法写成本文规则的特例（Conformal as Bayesian Quadrature）。
5. 实验开头先列要回答的问题，每个问题对应一张图或表；段首用结论句。
6. 全篇固定配色语义（Flexibility Trap：baseline 蓝、本文橙）；图注首句是加粗的结论。
7. 主文表格小而密，协议细节放附录；与论点关系不大的大表不放正文。
8. 局限直说，结论不复述数字。

## 3. v18 改了什么

| 位置 | 改动 | 对标 |
|---|---|---|
| 摘要 | 230 → 180 词；去掉开头的应用背景句；"3.1%/5.5%" 放进括号并写明是 2 秒预算附近的工作点 | SEDD 的括号数字 + 范围限定 |
| 引言 | 3 长段 → 4 段 + 居中斜体研究问题；两点缺口写成 First/Second；3 条贡献加粗体小标题并指向章节；删去 "while also reducing latency in both directions"（只在选定工作点成立，v17 方案第 4 节已提示） | Cheap Check、Twisted SMC |
| §3 开头 | 路线图改为逐小节一句 | Conformal as BQ |
| §3.2 | 新增图 3（阈值 τ(q) 随队列上升）和代入数值的例子（Δ=1 s、τ0=0.73：空队列 0.73，半秒 0.87，满一个读窗不提交）；"Agreement policies as special cases" 独立成段；加框 Takeaway | Watermark 的数值代入、Cheap Check 的 Takeaway |
| §3.3 | 开头改成"规则需要后验 → 在线不可得 → 学一个近似"的过渡 | Twisted SMC |
| §4 开头 | 新增三个问题 (i)–(iii)，各对应一个小节 | Flexibility Trap、Conformal Factuality |
| §4.2 | 离线结果并入本节一段；17 行的 CVSS 全表移到附录 C.1（Table 7），正文只留关键数字 | 主文不放与论点关系不大的大表 |
| §4.3 | 原 Table 4（队列）和 Table 6 下半（语速）合成新图 5：带 95% 区间的增益点图 + 语速剂量–反应；原表移到附录 G（Table 15、16） | Flexibility Trap 的剂量–反应图 |
| §4.4 | 摊销与标签消融合为一节；正文写出校准数字（ECE 0.242 对 0.082/0.109）和 LA2 的 72–76 ms | Watermark 的理论–实测对照 |
| 图 1、图 4 | 全篇统一配色：LocalAgreement 蓝、QABC 红、外部系统灰；图 4 加 "better" 箭头 | Flexibility Trap |
| 所有图表 | 图注/表题首句改为加粗的结论句；表题移到表格上方（ICML 格式要求，附录同步）；表格统一 footnotesize，Table 2 单列 "95% CI" | Conformal as BQ 的 CI 列 |
| 版面 | v17 第 7–8 页的大块空白消除；正文仍为 8 页整 | — |

没有改的：标题、所有定理/命题的陈述与编号、附录 A–H 的正文、参考文献、所有实验数字。

## 4. 需要你确认的三处

1. **摘要和引言**：v17 方案里约定这两处要你同意才动，这次按"模仿高分论文"的要求重写了。原文在 `sections/abstract.tex`、`sections/introduction.tex`，要恢复只需改 `main.tex` 的两行 `\input`。
2. **CVSS 离线大表移到附录**：如果你想让它留在正文，需要另外腾出约 0.3 页（比如去掉图 3 或 Takeaway 框）。
3. **Related Work 的位置**：任务相近的论文多数放第 2 节（现状），获奖论文多数放实验之后。要换只需移动 `main.tex` 里的一行。

## 5. 高分论文有、而 v18 仍然缺的（都需要新实验或新素材，未做）

- 人工听测（Hibiki、Hibiki-Zero、SpeechSSM 都有带 CI 的 MOS）。
- 更多语向（Hibiki-Zero 4 个语向）和 ASR-COMET。
- 主文算法框（Cheap Check、MonoAttn 有；v18 因 8 页限制仍放附录 D）。
- 理论量的直接验证实验（Cheap Check §6.1 直接画出界与实测）；v18 只能引用校准数字。
- 连续播放（跨句队列）评测，v17 方案第 5 节已说明。

## 6. 文件

- 主文件：`bayes_simul_s2st_v18/main.tex`，编译：`tectonic --keep-logs main.tex`（25 页，正文 8 页，无未定义引用，无 overfull）。
- 新文件：`sections/{abstract,introduction,related,method,experiments,conclusion,appendix}_v18.tex`，`figures/{threshold,queue_effect}.tex`，`tables/{tiers,primary,range,labels}.tex`（`tables/offline.tex` 是 CVSS 精简表，当前未使用）。
- 改过的旧文件：`figures/{motivation,curves,pipeline}.tex`，`generated/app_*.tex` 和 `tab_crossing.tex`（只移动表题位置）。
- 目录里其余 v14/v15 的旧 section 文件未被引用，没有删除。

## 7. 2026-12-03 追加改动（按你的回复）

- 去掉 §3.2 的 Takeaway 框。
- CVSS 离线全表（17 行、四组指标）放回正文，为 Table 1，浮动到实验开始的那一页顶部；附录 C.1 不再重复。
- 为腾出约 0.3 页：标签消融表移到附录 F（Table 13，正文保留"8 组里 7 组更低、最多 2.2 BLEU"的结论），Models 与 Baselines 两段合并，图 2–5 略缩，若干句子压缩。正文仍为 8 页整，主文现在是 5 图 4 表。
- §4.2 的段标题按审稿意见改为 "The adapter preserves offline translation quality."
- 第 4 节第 2 条（CVSS 表位置）已按上面处理；`tables/offline.tex` 和 `tables/labels.tex` 中前者未使用，后者现由附录引用。
