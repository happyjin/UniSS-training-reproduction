# MIST v19：ACL 高分 / 获奖论文写作风格总结与逐节修改说明

日期：2026-12-03。v19 源码：`paper/gstar_si_v19/`；Overleaf 包：`paper/gstar_si_v19_overleaf.zip`。
本文是 `gstar_si_v18_acl_award_papers_analysis.zh-CN.md`（10 篇精读，偏结构）的补充：再读 8 篇，偏句子和段落层面的写法，并说明 v19 每一节怎样用上这些写法。v19 不含任何新实验，所有数字都来自 v18 已有的表。

## 1. 补充阅读的 8 篇论文

| 论文 | 会议 / 奖项 | 读的版本 | 与 MIST 的关系 |
|---|---|---|---|
| Why are Sensitive Functions Hard for Transformers?（Hahn & Rofin，2024.acl-long.800） | ACL 2024 Best Paper | arXiv HTML | 定理前后怎样写直觉句 |
| Causal Estimation of Memorisation Profiles（Lesci et al.，2024.acl-long.834） | ACL 2024 Best Paper | arXiv HTML | 新估计量的定义、假设的自我审查 |
| Fairness through Difference Awareness（Wang et al.，2025.acl-long.341） | ACL 2025 Best Paper | arXiv HTML | 新指标的定义和效度证据 |
| Semisupervised Neural Proto-Language Reconstruction（Lu et al.，2024.acl-long.788） | ACL 2024 Best Paper | Anthology PDF | 方法 + 实验类论文的结果叙述 |
| EDAtt（Papi et al.，2023.acl-long.745） | ACL 2023 主会 | Anthology PDF | 同传策略，质量–延迟叙述 |
| SimulS2S-LLM（Deng et al.，2025.acl-long.817） | ACL 2025 主会 | Anthology PDF | 同为 speech LLM 的 SimulS2ST |
| Direct S2ST with Discrete Units（Lee et al.，2022.acl-long.235） | ACL 2022 主会 | Anthology PDF | ASR-BLEU 的用法和局限说明 |
| Whisper-UT（Xiao et al.） | EMNLP 2025 SAC Highlight | arXiv v1 | 多模态翻译，结果段写法 |

说明：
- 获奖信息核对自 ACL 2023 / 2024 / 2025 官方获奖页；Whisper-UT 是 EMNLP 2025 的 SAC Highlight，不是 Best / Outstanding。
- 前三篇 Best Paper 读的是 arXiv 版，措辞可能与 camera-ready 略有不同，附录未读。
- EDAtt、SimulS2S-LLM、S2UT 不是获奖论文，作为同领域的写法参照。
- NAACL 2022 / 2024 / 2025 和 EMNLP 2022 的获奖页没有打开，这几届没有核对。

## 2. 提炼出的写作规则（18 篇合计）

**摘要**
1. 5–9 句，顺序是：领域事实 → 现有工作的一个具体失败 → 一句洞见（机制，不是组件清单）→ 方法 → 带条件的数字。
2. 数字只给一两个，写成差值或相对值，公平性条件紧跟数字（"committing identical text"、"at similar latency"）。
3. "first" 最多出现一次，并限定范围；"novel" 基本不用（S2UT 全文没有这两个词）。

**引言**
4. gap 写成后果，不写成"没人做过"："text emission is the smaller part of what a listener waits for"。
5. 先诊断、后开方：诊断用自己基线上的一个数字，加粗或独立成句（Lychee-FD、Sensitive Functions 的 Figure 1）。
6. 贡献 2–4 条，和引言里提出的问题一一对应（Lindemann、Gaido 的双问句）。

**方法**
7. 每个定义 / 命题之前有一句白话说明它做什么；之后依次是 "Informally, …"、它带来什么、证明指向附录（Sensitive Functions、Memorisation Profiles）。
8. 每个小节第一句讲上一个方案缺什么（TAED、Lindemann）。
9. 用读者熟悉的东西做类比（forward–backward 即 HMM；乘子即"价格"）。
10. 主动说明近似和假设在哪里不成立（Memorisation Profiles 的 "it might not hold in general"）。

**新指标**
11. 从已有可信指标推广而来，并写出退化情形；给出一句 "Intuitively"；再给独立指标的一致性和"只改变归属时指标是否变化"的证据（MuDA、Difference Awareness）。

**实验**
12. 结果段的段首是一个完整的论断句（Sensitive Functions、Difference Awareness）；段内顺序是论断 → 数字 → 机制。
13. 输的地方和打平的地方，用和赢的地方同样精确的数字写出来（EDAtt、S2UT、Whisper-UT 的 "narrowly trails"）。
14. 不受控的比较要明说（SimulS2S-LLM："the comparisons are not well-controlled"）。
15. 动词强度与证据匹配：prove / show / find / suggest / hypothesise，不升级。

**结论与局限**
16. 结论最后一句说这个领域应该怎样做，不用最高级。
17. Limitations 3–5 条，每条是"限制什么 → 因此不能推出什么"，尽量带附录里的数字；至少一条针对自己的基线或估计的方差。

## 3. v19 逐节修改

正文仍是 8 页（Limitations 从第 9 页开始），全文 21 页。五张表原来全部挤在第 8 页，现在表 1–2 在第 7 页、表 3–4 在第 8 页，各自靠近对应文字。

| 节 | v18 | v19 的改动 | 对应规则 |
|---|---|---|---|
| Abstract | 9 句、249 词，按组件罗列，结尾两个 "first" 加 "novel metrics" | 8 句、约 215 词。以标题的两个问题开头；第二句给诊断（62–72% 的延迟发生在文本提交之后）；方法按 "For attribution / For timing" 对应两个问题；CRF 用一句性质句交代；摘要里不再写 "first" | 1, 2, 3, 5 |
| Introduction | 两段都定义 SimulS2ST；诊断数字埋在句中；贡献与问题不对应 | 段 1 场景并提出两个问题；段 2 现有系统为什么都答不了，诊断句加粗，以 "a policy that times text cannot remove this delay, and a metric that times text cannot see it" 收尾；段 3 两个机制对应两个问题；3 条贡献以 Who said what / When it is heard / How to measure both 开头；"first" 只保留一处并加 "To our knowledge" | 4, 5, 6 |
| Related Work | 第 1、3 段只罗列 | 三段都以与 MIST 的差异收尾；点明输入设计沿用 G-STAR | 分析文档 P4 |
| Method 开头 | 一句路线图 | 三部分（Thinker / Talker / PA）的路线段 | 8 |
| 3.1 | heard time 夹在长句里 | 单独定义 heard time，并补一句 "Commit times bound heard times only from below" | 7 |
| 3.2–3.3 | — | 小节首句改成"上一方案缺什么"；3.3 末句点出反应式规则看不到未来，引出 3.4 | 8 |
| 3.4 | 对偶函数及一、二阶导数占一个三行公式 | 开头加 HMM 类比和 "price of delay"；对偶函数移到附录 D 的证明里（正文公式由 13 个减到 12 个）；命题后加 "Informally, …" 和它的实际用处 | 7, 9 |
| 3.5 | — | 首句说明 CRF 为什么不能在线运行；Decoding 段点明测试时是因果的 | 8, 10 |
| 3.6 指标 | 直接给定义 | 先说 ASR-BLEU 缺什么，再说 cpWER / tcpWER 怎样补上同样的缺口；加退化情形（单说话人时等于会议级拼接的 ASR-BLEU）；说明两个指标约束的是源端时间，听到的时间由延迟指标衡量 | 11 |
| 4.1 Setup | 基线先于 B 和 MIST | 先写 B 与 MIST 只差语音层，再写三个外部系统的定位 | 14 |
| 4.2–4.5 | 部分小节以问句开头 | 每段段首是论断句；写明 X-Translator 在两个测试集上早 0.2–0.3 s、SeamlessStreaming 在一个上更早；写明两个公开系统是 zero-shot、级联才控制了训练数据；指标效度单独成段（与 DiariST 官方指标排名一致；同一批文字只换说话人标签，分数从 10.9 / 24.4 / 11.4 变到 18.4 / 31.0 / 16.2）；PA Talker 对质量的作用如实写成"两个 Zh→En 集 +0.3，En→Zh 没有变化" | 12, 13, 14, 15 |
| Conclusion | 3 句 | 4 句，末句是对领域的建议（在"被听到"的位置优化和评测） | 16 |
| Limitations | 三块 | 每块补上"因此不能推出什么"或附录数字（网格取整的 0.28 s 漂移、Thinker 每秒会议 0.65–1.20 s 计算量）；说明外部系统未控制训练数据；说明 PA Talker 的质量增益要结合单次训练来读 | 17 |
| Figure 1 caption | — | 末尾加一句：三个测试集上 62–72% 的延迟在提交之后，这是播放层的动机 | 5 |
| Table 1 caption | 5 行 | 压到 4 行，去掉 "which favours them" | — |
| 附录 | — | 证明里补上对偶函数的定义；v18 正文的表 3（MIST − B 汇总）移到附录 E.2，正文改为引用 | — |

## 4. 没有采用的建议及原因

- **能力矩阵表**（分析文档 P4 ★）：需要给 Hibiki、StreamSpeech、STAC-ST 等系统逐项打勾，其中几项（例如 Hibiki 的音频与源同步生成，是否算"建模了听到的时间"）我无法从论文原文逐一核实，写错会被审稿人直接指出；同时要占约 0.25 页。改为在 Related Work 每段末尾写明差异。
- **把质量–延迟图提到正文**（P6 ★）：试排后正文超出约 0.25 页，而图里只有 5 个点，信息与表 1 重复，所以仍放在附录（图注补了结论句）。
- **恢复 `analysis.tex` 的误差分析**（P1 ★）：这一节的数字来自旧版离线 / 同传模型（宏 `tx:O-G1:*` 等），与 v18 的系统不对应，放回去会混入过时的数字。需要的话要先用当前系统重算。
- **Algorithm 框放进正文**：篇幅不够，仍在附录 B。

## 5. 需要你决定的地方

1. 摘要和引言是你之前定稿、v18 明确不动的部分，这次按"每个章节都改"重写了。v18 原文仍在 `paper/gstar_si_v18/sections/`，可以整段换回。
2. 摘要里去掉了 "first"（引言贡献第一条保留）。如果想在摘要里保留，建议只加一句并保留 "To our knowledge"。
3. 引言的诊断数字由"约三分之二"改成"62–72%"（三个测试集上 B 的 queue + last block 占 EndOffset 的比例：67% / 62% / 72%，由表 2 算出）。
4. 4.5 中 AliMeeting 重叠单元一句沿用 v18 的定稿措辞，只在前面加了 "AliMeeting qualifies the result"。
