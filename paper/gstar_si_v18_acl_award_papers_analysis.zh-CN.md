# ACL 主会获奖 / 高分论文写作结构分析：对照 MIST（gstar_si_v18）

> 用途：为 `paper/gstar_si_v18`（*Who Said What, and When It Is Heard: A Playback-Queue CRF for Speaker-Attributed Simultaneous Meeting Interpretation*）润色提供参照。
> 日期：2026-12-03。每篇论文都读的是 ACL Anthology 全文 PDF 或 arXiv 全文，不只看摘要；页码按 camera-ready 计。
> 计数说明：图、表、公式、参考文献数按人工加脚本统计，参考文献数是约数；无法确认的项已注明“未确认”。

---

## 0. 检索范围与结论

**检索范围**：ACL 2022–2026 主会的官方获奖页面。

- 2022.aclweb.org/best-paper-awards
- 2023 / 2024 / 2026 的 /program/best_papers/
- 2025.aclweb.org/program/awards/
- 再与 ACL Anthology 论文页上的 Award 标注交叉核对。

**结论**：五届官方名单里**没有任何同声传译 / simultaneous ST / 多说话人语音翻译方向的获奖论文**。因此按“与 MIST 的结构可比性”选了 10 篇精读，分五类：

| 类别 | 论文 | 年份 / 奖项 | 与 MIST 的对应点 |
|---|---|---|---|
| A 流式语音翻译方法 | **TAED**: Hybrid Transducer and Attention based Encoder-Decoder Modeling for Speech-to-Text Tasks（Tang et al.，2023.acl-long.695） | ACL 2023 Outstanding | forward-backward 对所有 read/write 对齐求和、训练与推理不一致、延迟旋钮 |
| A 同领域直接参照（非获奖） | **StreamSpeech**: Simultaneous S2ST with Multi-task Learning（Zhang et al.，2024.acl-long.485） | ACL 2024 main | 同为 SimulS2ST；ASR-BLEU + AL；文本到语音两级 |
| B 新在线任务 + 新延迟指标 | **Online Semantic Parsing for Latency Reduction in Task-Oriented Dialogue**（Zhou, Eisner et al.，2022.acl-long.110） | ACL 2022 Outstanding | “新同传类任务 + 新延迟指标 + 方法”同放一篇 |
| B 增量结构预测 | **Learned Incremental Representations for Parsing**（Kitaev, Lu, Klein，2022.acl-long.220） | ACL 2022 **Best Paper** | 流式输出的“何时承诺”；概念先行 |
| C 潜变量结构预测 / PR | **Compositional Generalization without Trees using Multiset Tagging and Latent Permutations**（Lindemann et al.，2023.acl-long.810） | ACL 2023 Outstanding | 潜变量、精确与松弛推断、posterior regularization；数学重但易读 |
| C 新评测指标 | **When Does Translation Require Context?**（Fernandes et al.，2023.acl-long.36） | ACL 2023 Special Award: Resource | 新指标如何推广已有指标、如何验证效度 |
| D 语音 LLM 系统 | **Let's Go Real Talk**: Spoken Dialogue Model for Face-to-Face Conversation（Park et al.，2024.acl-long.860） | ACL 2024 Outstanding | speech LLM + 离散 token + 带身份的语音生成 |
| D 流式语音 LM | **Lychee-FD**: Hierarchical (Intelligent) Acoustic-Semantic Modeling for Full-Duplex SLMs（Liu et al.，2026.acl-long.419） | ACL 2026 Outstanding（官方获奖页） | Thinker-Talker 范式对照；先诊断后设计 |
| E 多方会议说话人日志 | **Integrating Audio, Visual, and Semantic Information for Multimodal Speaker Diarization on Multi-party Conversation**（Cheng et al.，2025.acl-long.977） | ACL 2025 SAC Highlight | AliMeeting、冻结 diarizer、结构化推断、cpWER |
| E 语音翻译立场论文 | **Speech Translation with SFMs and LLMs: What is There and What is Missing?**（Gaido et al.，2024.acl-long.789） | ACL 2024 Outstanding + SAC Award (MT) | gap 论证、批评 BLEU、范围边界式 Limitations |

**其他相关获奖论文**（已核实获奖，未精读，供引用或扩展阅读）：

- ACL 2023 Outstanding：*Extrinsic Evaluation of MT Metrics*（2023.acl-long.730）、*Causes and Cures for Interference in Multilingual Translation*（2023.acl-long.883）。
- ACL 2023 Area Chair Award (Speech)：*Hearing Lips in Noise*（2023.acl-long.848）。
- ACL 2024 Outstanding：*Language Complexity and Speech Recognition Accuracy*（2024.acl-long.827）。
- ACL 2025 Outstanding：*IndicSynth*（2025.acl-long.1070）。ACL 2025 SAC Highlight：*Has MT Evaluation Achieved Human Parity?*（2025.acl-short.63）。
- ACL 2026 Best Resource：*Audio MultiChallenge*（2026.acl-long.1654）。ACL 2026 Outstanding：*MauBERT*（2026.acl-long.24）。

**同领域但未获奖的 ACL 主会论文**（背景）：

- EDAtt *Attention as a Guide for SimulST*（2023.acl-long.745）
- SimulS2S-LLM（2025.acl-long.817）
- *Direct S2ST with Discrete Units*（2022.acl-long.235）

---

## 1. MIST v18 自身结构画像（作对照基线）

数据来源：`main.aux` 中的标签页码，以及各 `sections/*.tex` 的词数（去掉注释）。

| 节 | 页 | 词数 | 内容 |
|---|---|---|---|
| Abstract | p1 | 197 词，9 句 | 场景 → 队列延迟问题 → 现有 gap → MIST → speaker token → PA-CRF → 训练 Talker → 新指标 → 数字 → 两个 “first” |
| 1 Introduction | p1–p2 | 481 词，4 段 + 3 条 bullet | 段 1 场景与评测缺口；段 2 现有系统的三个不足（含“三分之二延迟在提交后”）；段 3 MIST 概览加数字；贡献 3 条 |
| 2 Related Work | p2 | 232 词，3 个 run-in 段 | SimulST；latent timing / structured prediction；多说话人识别与翻译 |
| 3 Method（3.1–3.6） | p3–p6 | 约 2000 词 | 问题定义 → speaker token / speaker-first 输出 / 读写 → 队列与延迟 → PA-CRF（含 Proposition）→ 用后验训练 Talker → cp/tcpASR-BLEU |
| 4 Experiments（4.1–4.5） | p6–p8 | Setup 295 词 + Results 581 词 | 4.1 Setup；4.2 主结果；4.3 延迟来源分解；4.4 OOD / 鲁棒性；4.5 消融（overlap 加 playback 组件） |
| 5 Conclusion | p8 | 3 句 | |
| Limitations / Ethics | p9 | 3 个 run-in + 1 段 | Evaluation / Method / System |
| 附录 | p12–约 p32 | 21 页 | 数据、超参、在线推理、PA 证明、补充结果、评测协议、基线 |

- **正文 8 页**，图 2 张（Fig1 motivation，Fig2 架构），表 5 张（**全部在第 8 页**），编号公式 13 个，参考文献 53 条。
- 篇幅比例：Method ≈ 3.3 页，Experiments ≈ 2 页，而且其中文字只有约 880 词。`sections/analysis.tex`（误差分析）目前**没有被 `main.tex` 引入**。

---

## 2. 横向对比：10 篇论文的“骨架数字”

> 注意：获奖论文均为 camera-ready，正文上限 9 页；MIST 是投稿版，上限 8 页。对比篇幅比例时，应把它们的数字乘以约 8/9。

| 论文 | 正文页 | 正文图 | 正文表 | 编号公式 | Related Work 位置 | Intro 段数 | 贡献写法 | 实验/分析子节 |
|---|---|---|---|---|---|---|---|---|
| TAED（2023 OP） | 9 | 5 | 6 | 14 | §6（实验后）+ §4 定位节和定位表 | 4 | 4 条 bullet（3 方法 + 1 结果） | 5.1 setup / 5.2 offline / 5.3 streaming |
| StreamSpeech（2024） | 9 | 8 | 5 | 12 + Alg | §6（实验后） | 5 | 无显式列表 | 4.1–4.4 + 5.1–5.4（论断式标题） |
| Online SP（2022 OP） | 9 | 9 | 1 | 3 | §2 Background + §7 RW | 3 | 段内 First/Second/Third | 6.1–6.4（曲线为主） |
| Incremental Parsing（2022 BP） | 9 | 8 | 2 | 0 | §2 | 约 7 | 隐含在主题句中 | 4 Results + 5.1–5.5 Discussion（3.3 页） |
| Lindemann（2023 OP） | 约 8.5 | 3 | 5 | 11 + Alg + 2 Prop | §7 | 6 | 2 条，对应 2 个技术难点 | 6.1–6.4（每个数据集一节） |
| MuDA（2023 Resource） | 约 8.3 | 4 | 3 | 约 5（不编号） | §6 | 5 | 带 § 指针的叙事段 | §4 构建并验证 + §5 评测 |
| Real Talk（2024 OP） | 约 8.3 | 4 | 5 | 4 | §2 | 5 | 段内 (1)(2)(3) | 6.1–6.4 |
| Lychee-FD（2026 OP） | 9 | 5 | 2 | 7 | §2 | 6 | 3 条 bullet | 4.4–4.6 + §5 普适性 |
| Cheng SD（2025 SAC） | 约 8+ | 4 | 3 | 6 | §2 | 4 | 3 条 | 4.2 主结果 + 4.3 三个编号问题 |
| Gaido（2024 OP+SAC） | 约 8 | 1 | 2 | 0 | 无（全文即综述） | 4 | 两个加粗问句 | （无实验） |
| **MIST v18** | **8** | **2** | **5** | **13** | §2，0.4 页 | 4 | 3 条 bullet | 4.1–4.5 |

**规律**：

1. 获奖的方法类论文，**实验加分析约占正文的 35–45%**（3–4 页），方法约占 25–35%。MIST 的方法占约 41%（3.3/8），实验约占 25%，比例偏向方法。
2. 获奖论文正文**图 + 表合计约 6–11 个**。MIST 是 7 个，但只有 2 张图，而且 5 张表堆在同一页、离对应文字较远。
3. 一半以上的论文把 Related Work 放在实验之后，或拆成“前置 Background + 后置 RW”。把 RW 放在 §2 的论文，篇幅一般都在 0.6–1 页，且每段都以与本文的对比收尾。
4. 公式多的论文（TAED 14、Lindemann 11）都有**问题形式化或 Overview 小节**，并且至少采用以下一种降负担手段：Algorithm 框、running example 图、注明 “may be skipped on first reading”。

---

## 3. 跨论文提炼：各章节的“优秀写法”

### 3.1 Abstract

| 模式 | 代表 | 句链 |
|---|---|---|
| 两强互补 | TAED | 两框架各有长短 → 取 A 之长、保 B 之性 → 结构 → **性质句**（不写数字）→ 分场景结果，含持平 |
| 新任务 + 新指标 | Online SP | 标准做法 → 慢 → 机会 → **任务与指标同一句**（“inspired by simultaneous MT”）→ 方法 → **带条件的数字区间** |
| 先诊断后开方 | Lychee-FD | 问题 → **病因发现** → “Guided by this insight” → 两个设计 → 两个数字 → 首创 |
| 给挑战命名 | StreamSpeech | 任务 → “**double challenge** of translation and policy” → 一个机制对应两个挑战 |
| 结论升格 | Lindemann | 最后一句 “For the first time, we show that … trees are not needed” |

**共性**：6–9 句，140–220 词；方法用 1–2 个动词交代；至少有一句“性质句”或“洞见句”，而不只是罗列组件；数字给区间并写明条件。

**反例**：Real Talk 的结果句没有数字；Cheng 写了 “consistently outperforms”，但正文表格不支持。

### 3.2 Introduction

- **段落骨架**（出现频率最高的写法）：①场景/任务（1 段）→ ②现有方法及其**具体**失败（1–2 段，最好有数字或例子）→ ③洞见或诊断（1 段）→ ④方法加结果（1 段）→ ⑤贡献。
- **gap 写法**：
  - 对称对比（TAED：A 的长处 / B 的长处与短处）；
  - 先肯定再转折，最后 “For this reason”（Gaido）；
  - 缺口加根因（MuDA：缺口源于专家内省，而本文的数据驱动方法正好解决这个根因）；
  - 逐级阶梯（Cheng：单模态 → 双模态 → 仍缺统一）。
- **图 1**：放在 p1 右栏的有 Online SP（时间线）、Incremental Parsing（只差一个词的两棵树）、Lychee-FD（成本–准确率散点）、StreamSpeech（三路流式输出）。共同点是**画现象或权衡，不画架构**。架构图通常在 p2–p3。
- **贡献**：2–4 条，并且**与 intro 里提出的挑战或发现一一对应**（Lindemann 2 难点 ↔ 2 贡献；Lychee-FD 2 发现 ↔ 2 设计）。也可以改写成问句（Gaido）或带 § 指针的叙事段（MuDA）。
- **概念先行**：Incremental Parsing 先发明并精确定义 “non-speculative incrementality”，再给 desiderata，最后才是方法。

### 3.3 Related Work

- 每段的模板是“方法族 → 代表作 → 局限 → **本文差异**（However / By contrast / Unlike …）”。不对比、只罗列的段落（StreamSpeech 的前两段）是反例。
- **对比表或定位表能显著省字**：TAED 的 Table 1（sync/async × merge × R/W × train/infer）、MuDA 的 Table 1（前人覆盖面）、Real Talk 的 Table 1（数据集 ✓/✗）、Gaido 的 Table 1（9 篇系统的 building block 矩阵）。
- **放在后面的好处**：可以直接引用正文的公式或结果做精确对比（Lindemann 用复杂度 O(n⁴) 对 O(n³)；TAED 回指 Table 4）。

### 3.4 Method

- **顺序**：问题形式化或 Preliminary（TAED §2、Online SP §2 Preliminaries）→ 直觉性 Overview（Lindemann §2，带 “Setup.” 路线段）→ 各模块（按数据流顺序，Real Talk）→ 训练 → 推断（Algorithm 框）。
- **动机句**：每个子节第一句都是“上一个方案缺什么”，例如 TAED 的 “we encounter the same streaming read/write issue discussed in §2.1”，Lindemann 的“离散 → 松弛 → 熵正则”链条。
- **降低数学负担**：
  - 类比：熵正则就是 softmax，τ 就是温度。
  - 命题只陈述，证明放附录。
  - 标注 “This section may be skipped on first reading”。
  - 用一个 5 行的 Algorithm 框。
  - 用脚注把训练目标连到 PR 或 ELBO。
- **先诊断后设计**（Lychee-FD §3.1）：图注末尾直接写 “motivating our X”。
- **预先回应质疑**（Incremental Parsing）：“It should be noted that while … is bidirectional …”。

### 3.5 新指标的写法（MuDA、Online SP、Cheng、Gaido）

1. 从已有可信指标推广而来，并说明**退化情形会回到原指标**（P-CXMI → CXMI；Online SP 的 §4.3 “Relationship to Existing Metrics”）。
2. 给出一句 “Intuitively, X measures …”。
3. 有效性证据：
   - 收敛效度：与已有可信指标结论一致；
   - 区分度：旧指标分不出来的差异，新指标能定位；
   - 已知组对照：已知更差的系统得分确实更低；
   - 外部组件误差：做人工核验，或承认误差并给出理由。
4. 刻度：给出 oracle 上界和 offline 下界（Online SP 的 “Best Possible Reduction”；Incremental Parsing 用 CCG 熵作为 bit/词的参照）。

### 3.6 实验部分

- **Setup**：用 run-in 段首（Data / Systems / Implementation / Metrics），约 0.5–1 页；对基线做**预期管理**（Real Talk：“not to achieve SOTA but to assess …”）；**公平性声明**（StreamSpeech：“identical … for a fair comparison”）。
- **主结果**：用 run-in 分块（StreamSpeech：Offline / Simul / Direct vs Cascaded）；主结果用**质量–延迟曲线**（Online SP、TAED、StreamSpeech）；表内用 ∗∗ 标显著性。
- **消融**：多数不单独成节，而是作为主表的底部行（Lychee-FD、Lindemann、Real Talk 的累加行）或 ✔/✘ 矩阵（StreamSpeech）。
- **分析**：用论断式或问题式标题（“Superiority of …”“Effect of …”）；性质证明型（Incremental Parsing §5.1 的 finalization 分布）；受控注错（Cheng 翻转 5–25% 约束）；难度切分（Cheng 的 Easy/Hard，“越难增益越大”）；误差归因到具体阶段（Lindemann 的 Performance breakdown）。
- **叙述**：先结论，再数字，再机制解释；持平或输掉的情况**坦白写出并归因**（TAED、Cheng 对 DiariZen 的分析）；用 “We examine the outputs and find …” 这类行为诊断句。

### 3.7 Conclusion / Limitations

- Conclusion 1 段，3–8 句：复述“任务/洞见 → 方法 → 数字”，可选 1–2 条 future work。
- **Limitations 的好写法**：
  - “局限 + 缓解路径”两句式（MuDA）；
  - “没做 X，因为 Y”的范围边界（Gaido）；
  - 每条对应附录中的一个数字作为证据（Cheng）；
  - 主动削弱自己最强的结论（Lindemann：RoBERTa 可能隐式带有树结构）。
- **反例**：只写一条（StreamSpeech、Real Talk）。

---

## 4. 对 MIST v18 的具体润色建议（按优先级）

> 以下只是写作建议，不涉及新实验；标 ★ 的项需要你决定是否采用。

**P1：篇幅再平衡（影响最大）**

- Method 约 3.3 页，Experiments 约 2 页且 5 张表全部挤在第 8 页。建议：
  - 把 §3.4 中对偶函数的推导（Eq.10 及其上下文）压缩成一句，Proposition 只保留陈述（证明本来就在附录）。参照 Lindemann，在 §3.4 末段或脚注注明“the derivation is only needed for the bisection; see App.”。
  - 省出约 0.3–0.5 页，用来让表格就近排版，并恢复一小段 Analysis。
- ★ 把 `analysis.tex` 中 “Overlap is the hard case” 的说话人数分组结论压缩成 3–4 句，并入 §4.5。这是 Cheng 式的难度切分，也回答了审稿人最可能问的“剩余错误在哪”。

**P2：Introduction**

- 段 1 和段 2 都定义了 SimulS2ST，缩写出现两次，有重复。建议段 1 只写场景和两个现象（重叠导致归属问题、队列导致听感延迟），段 2 写现有系统和评测为何失效。
- 把“B 中约三分之二的完成延迟发生在文本提交之后”从段 2 的句中提升为一个**加粗或独立的诊断句**（Lychee-FD 式），并让图 1 的 caption 以 “motivating the playback layer” 收尾。
- ★ 采用 Gaido 或标题式的双问句骨架：“MIST answers two questions: *who said what* (§3.2) and *when it is heard* (§3.3–3.5)”。3 条贡献可以保留，但要与这两个问题加上新指标一一对应。
- 给挑战命名，例如 StreamSpeech 式的 “a three-way challenge of attribution, translation and playback”。可选。

**P3：Abstract**

- 当前 9 句、197 词，结构完整。可以改进的点：
  - 加一句 TAED 式的**性质句**，例如 “Because the CRF prices each rendering by the delay it imposes on later speech, the Talker learns to shorten renderings before a queue builds”。
  - 末句同时有两个 “first” 和 “novel metrics”。按 Cheng 的反例，避免过度宣称：保留一个 “first”，并压短句子。

**P4：Related Work**

- 当前 0.4 页、3 段，引用密集，但第 1 段和第 3 段没有以“本文差异”收尾。建议各补一句 “Unlike these, …”。
- ★ 参照 TAED、MuDA 或 Gaido 加一张小的能力矩阵表（SeamlessStreaming / Hibiki / StreamSpeech / DiariST / X-Translator / MIST × multi-talker / overlap / speech out / own voice / listener-side delay / speaker-attributed speech metric）。代价约 0.25 页，可以把 RW 文字压到 2 段。

**P5：Method 的可读性**

- §3 开头只有一句路线图。参照 Lindemann 的 “Setup.” 段或 Real Talk 的 “consists of three parts: 1)…2)…3)…”，把 Thinker → 队列 → PA-CRF → Talker 训练 → 指标五步写全，并点出 §3.4 是数学最重的一节。
- §3.4 引入 CRF 时加一个类比句：forward–backward 与 HMM 相同；λ 是“每 unit-second 延迟的价格”（v18 已有 “price”，可以前移到首句）。
- §3.6 指标：补一句**退化情形**（单说话人、无时间约束时 cpASR-BLEU 等于语料级 ASR-BLEU），作为收敛性论证（MuDA 和 Online SP 式）。§4.4 与 DiariST 官方指标排名一致，这是很好的效度证据，可以在 §3.6 末尾前向引用一句。

**P6：实验叙述**

- 小节已经采用问题式开头（4.2 “Does MIST …?”、4.4 “Do the gains …?”），这与获奖论文一致，建议 4.3 和 4.5 也统一用问句开头。
- 段落结构统一为“结论句 → 数字 → 机制”，B 输给外部系统的维度（例如外部系统延迟更低）要坦白归因（v18 的 4.2 已有 “lower delay is bought with content”，很好）。
- ★ 图：正文只有 2 张。附录的 `fig_tradeoff`（质量–延迟）是获奖论文最常见的主结果呈现方式（Online SP、TAED、StreamSpeech、Lychee-FD 都用）。如果篇幅允许，可以替换一张表（例如把 Table 3 并入附录）把它提到正文。

**P7：Limitations**

- v18 已经按 Evaluation / Method / System 分块，属于较好的写法。可以按 MuDA 句式给 1–2 条补上缓解路径（例如“no listening test → future MUSHRA-style study”），按 Cheng 的做法让条目指向附录中的数字。

---

## 5. 逐篇精读分析

#### A 类：流式语音翻译方法

### A1. Hybrid Transducer and Attention based Encoder-Decoder Modeling for Speech-to-Text Tasks（ACL 2023 long，Outstanding Paper，2023.acl-long.695，arXiv 2305.03101）

- **基本信息与本文的相似点**：Tang 等（Meta AI），共 15 页（Anthology 页码 12441–12455）。论文提出 TAED，把 Transducer 和 AED 合在一起：用 AED decoder 替代 predictor，用 chunk-based RNN-T synchronization 消除流式训练与推理之间的不一致，再用 fast AED alignment（λ）调节延迟。与 MIST 有三处相近：
  - 都用 forward-backward 对所有 read/write 对齐求和；MIST 求和的对象是播放队列的 CRF。
  - 都直接讨论 training/inference discrepancy。
  - 都有一个可调的延迟旋钮：TAED 是 λ 和 chunk size，MIST 是 latency budget。

- **整体结构表**

| 节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract + 1 Introduction | p1–p2 | 约 1.2 栏 | 两种框架各有长短，提出 TAED，列 4 条贡献 |
| 2 Preliminary（2.1 AED / 2.2 Transducer） | p2–p3 | 约 2 栏 | 用 Eq.1–8 形式化流式问题：对齐集合 A、AED 为什么难以流式、RNN-T 的 α 递推 |
| 3 Methods（3.1 TAED / 3.2 chunk-based sync / 3.3 fast alignment / 3.4 blank penalty） | p3–p5 | 约 3 栏 | 方法本身，Eq.9–14 |
| 4 Comparison of streaming algorithms | p5–p6 | 约 1 栏 + Table 1 | 定位节：用 sync/async 分类，把 TAED 放进方法族 |
| 5 Experiments（5.1 setup / 5.2 offline / 5.3 streaming） | p5–p8 | 约 5.5 栏 | Tab 2–6，Fig 3–5 |
| 6 Related work | p8–p9 | 约 0.8 栏 | 放在实验之后，两段 |
| 7 Conclusion / 8 Limitations | p9 | 各约 1/3 栏 | 收尾 |

正文约 9 页，有 Limitations。附录 A–C 约 1.3 页，之后是 Responsible NLP Checklist。正文有 5 张图（Fig1 含 a/b/c 三个子图，Fig3–5 是质量–延迟曲线）、6 张表（附录另有 Tab 7–14）、14 个编号公式，参考文献约 50 条。

- **Abstract 逻辑**：9 句，196 词。
  ① 背景：“Transducer and AED are two widely used frameworks”。
  ② 张力：“each has its own benefits and drawbacks”。
  ③ 方法：“In order to leverage strengths of both … we propose TAED”。
  ④ 核心思想：“leverages AED’s strength in non-monotonic … while retaining Transducer’s streaming property”。
  ⑤⑥ 设计：共享 encoder，“predictor … replaced by the decoder”。
  ⑦ 理论性质：“covering all possible read/write scenarios and creates a matched environment for streaming”。
  ⑧ 离线结果：significantly better。
  ⑨ 流式结果，并坦白有持平：“comparable results are achieved in another translation direction”。

  逻辑链：两强各有短板 → 取长补短 → 结构怎么接 → 为什么在流式上成立 → 分场景报结果。好在三点：句③④用 “leverage A’s strength while retaining B’s property” 一句话同时交代了动机和贡献；句⑦写的是性质而不是数字；句⑨主动承认持平，增加了可信度。

- **Introduction**：4 段加贡献列表，约 1.2 栏。
  - 段 1：领域背景，列出 AED、CTC、Transducer，落到 “designed with different purposes and have quite different behaviors”。
  - 段 2：AED 的长处，即通用、不受顺序约束。
  - 段 3：CTC/Transducer 的长处（天然流式），再用 “On the other hand … sub-optimal in dealing with non-monotonic” 转折。
  - 段 4：方法和结果。
  - 贡献 4 条：3 条方法加 1 条结果（SOTA）。
  - intro 里没有图；Fig 1 在 p3，三栏并列对比 (a) AED、(b) Transducer、(c) TAED。

  点评：段 2 与段 3 对称地写“A 的长处 / B 的长处和短处”，gap 从对比中自然出来，不必另写 “however, existing work …”。

- **Related Work**：放在实验之后的第 6 节，两段，每段都以 “Our method is different in two aspects. First … Second …” 或 “In our proposed solution …” 收尾，并回指实验表作为证据。真正承担定位功能的是第 4 节和 Table 1：用 Synchronization、Merge Module、R/W decision、Training/Inference 这几列，把 TAED（this work）放在最后一行。

  点评：把“方法族分类”提成独立小节并配表，比散写的 related work 更有论证力。

- **Method**：先写第 2 节问题形式化（Eq.1–2 的对齐求和），再介绍两个基线模型，即 2.1 AED 的痛点（“how do we decide the write/read strategy for the decoder?”）和 2.2 RNN-T 的 α 递推，然后依次是 3.1 结构、3.2 流式训练、3.3 辅助损失、3.4 推理技巧。
  - 公式密度高：约 3.5 页里有 14 个公式。
  - 每个子节都先讲为什么、再讲怎么做。3.2 开头是 “we encounter the same streaming read/write issue discussed in §2.1”，接着用 “There are two reasons behind this modification. First … Second …” 论证设计，最后分析计算量从 T 倍降到 1/N。
  - Fig 2 用“4 帧一个 chunk”的具体例子讲同步规则。

- **实验部分**：
  - 5.1 Setup 约 1.5 栏，用粗体 run-in 分为 Data、Evaluation、Model configuration、Hyper-parameter setting。
  - 5.2 Offline 回答“离线是否更好、AED 权重是否敏感”，对应 Tab 2（ST）、Tab 3（ASR）和 Tab 4（AED 权重 0/0.5/1/2，充当消融）。
  - 5.3 Streaming 回答“λ 如何影响质量和延迟”，对应 Tab 5/6 和 Fig 3–5（BLEU/WER 对 AL）。
  - 全部延迟指标（AL/LAAL/AP/DAL）放在附录 B。
  - 叙述模式是“表格描述 → 数字 → 解释”，会用 “One surprising finding is …”“We hypothesize …”“We examine the decoding and find …” 这类行为诊断句，并坦白写出 “on par … We expect … when more latency budget is given”。
  - 消融不单独成节，嵌在主结果里，用来回答一个具体问题。

- **Conclusion / Limitations**：Conclusion 1 段 5 句。Limitations 2 段：①参数略多，流式训练约 3 倍时间（16×A100）；②只测了 EN→ES（SVO）和 EN→DE（SOV），并顺势说明两种语序都已覆盖。

- **可借鉴到 MIST 的写法**
  1. 摘要用“取 A 之长、保 B 之性”的句式：“To leverage … of diarization while retaining the streaming property of a speech LLM, we …”。
  2. 摘要加一句性质陈述，不写数字，例如：“The CRF sums over all playback plans, so the Talker is trained toward the delay its renderings impose on later blocks”。
  3. 设一个 Preliminary 或问题形式化小节，先写出“播放计划集合”和目标，让 CRF 自然成为“对该集合求和”的解法。
  4. 做一张定位表，列为 Speaker attribution / Overlap / Speech output / Queue-aware timing / Listener-side metric，最后一行写 MIST (this work)。这张表可以替代一半 related work。
  5. 关键改动用 “There are two reasons … First … Second …” 论证，并给出复杂度（MIST 已有 O(I|H|max|C_i|)）。
  6. 结果叙述加入行为诊断句（“We examine the outputs and find …”），持平的情况也坦白写出。
  7. 贡献写成“3 条方法 + 1 条结果”的格式。
  8. Limitations 写具体数字，例如训练时长和语言覆盖面的理由。

### A2. StreamSpeech: Simultaneous Speech-to-Speech Translation with Multi-task Learning（ACL 2024 main long，2024.acl-long.485，arXiv 2406.03049；非获奖，作为同领域直接参照）

- **基本信息与本文的相似点**：Zhang 等（ICT/CAS），共 23 页。模型是 chunk-based Conformer，加上 AR text decoder 和 NAR T2U 两级，再用 ASR、NAR-S2TT、unit 三个 CTC 头学对齐，并由对齐导出 READ/WRITE 策略。与 MIST 同为 Simul-S2ST，同样用 ASR-BLEU 加 AL 评测，同样是“文本 → 语音”两级（对应 MIST 的 Thinker/Talker），也同样报告 computation-aware latency。

- **整体结构表**

| 节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract + 1 Introduction | p1–p2 | 约 1.6 栏 | 任务、double challenge、以文本为桥的洞见；Fig1 teaser，Fig2 全宽架构图 |
| 2 Background（S2ST / CTC） | p2–p3 | 约 0.7 栏 | 符号与 CTC 损失 Eq.1 |
| 3 StreamSpeech（3.1 Architecture；3.2 Training 含 Multi-chunk；3.3 Inference） | p3–p5 | 约 4.5 栏 | Eq.2–12，Fig3，Algorithm 1 |
| 4 Experiments（4.1 Setup / 4.2 Systems / 4.3 Evaluation / 4.4 Main Results） | p5–p7 | 约 4.5 栏 | Tab1–2，Fig4–5 |
| 5 Analyses（5.1–5.4） | p7–p9 | 约 3 栏 | Tab3–5，Fig6–8 |
| 6 Related Work | p9 | 约 0.9 栏 | 靠后 |
| 7 Conclusion | p9 | 3 句 | |
| Limitations | p10 | 约 0.4 栏 | 只写了 voice cloning 一点 |

正文 9 页，参考文献约 66 条。附录约 10 页，A–J 共 10 节，包括延迟指标、基线细节、case study 和完整数值。正文有 8 张图、5 张表、1 个 Algorithm、12 个编号公式。

- **Abstract 逻辑**：6 句，146 词。
  ① 任务定义加意义（“critical for real-time communication”）。
  ② 难点命名：“double challenge of translation and policy”。
  ③ 方法：“jointly learns translation and simultaneous policy in a unified framework of multi-task learning”。
  ④ 能力：offline 和 simultaneous 的 “All-in-One” 模型。
  ⑤ SOTA 结果。
  ⑥ 附加价值：高质量的中间结果。

  好在给挑战起了一个短名，方法句与挑战一一对应。弱点是没有任何数字。

- **Introduction**：5 段，没有显式贡献列表。
  - 段 1：任务与应用（国际会议、直播）。
  - 段 2：现有方法与 gap，即级联有误差累积，所以 “developing a direct Simul-S2ST model is imperative”。
  - 段 3：难点，“Direct S2ST is already highly challenging, and … simultaneously further exacerbates”，收束到 double challenges。
  - 段 4：核心洞见，把文本作为桥梁，READ 对应 source 对齐，WRITE 对应 target 对齐。
  - 段 5：方法和结果。
  - Fig 1 是 p1 的 teaser，同时展示三路流式输出；Fig 2 是 p2 顶部的全宽架构图，caption 有 4 行，自成一份方法摘要。

  点评：段 3 到段 4 是“挑战 → 洞见”的直接映射；缺点是没有贡献列表，结构略松。

- **Related Work**：放在第 6 节，用 run-in 分为 Simul-T2TT 和 Simul-S2TT，末段与 SeamlessStreaming 对比。前两段只罗列、不对比，偏单薄，是反例。

- **Method**：按组件逐个展开，每个组件都先讲动机（“Conformer … struggles to model the streaming speech inputs … To this end …”）。设计取舍放在脚注，再到 5.1 用实验验证，形成“方法里断言、分析里证明”的闭环。推理过程写成 Algorithm 1，正文按行号引用。约 2.3 页 12 个公式。

- **实验部分**：
  - Setup（4.1–4.3）约 2 栏：基线为公平起见设为 identical，实现部分只有一个超参 r，质量看 ASR-BLEU，延迟看 AL 加 computation-aware。
  - 4.4 Main Results 用粗体 run-in 分为 Offline S2ST（Tab1，带 ∗∗ 显著性）、Speedup、Simul-S2ST（Fig4，空心点表示 computation-aware）、Direct vs Cascaded（Fig5）。
  - 5 Analyses 的标题是论断式：Effect of Multi-task Learning（✔/✘ 消融表）、Superiority of Multi-chunk Training、Analysis on Policy、Performance on Auxiliary Tasks。
  - 段落一律先结论、后数字、再解释。case study 放在附录。

- **Conclusion / Limitations**：Conclusion 3 句；Limitations 只写一点，是“写得太短”的反例。

- **可借鉴到 MIST 的写法**
  1. 给挑战起名，例如 “meeting interpretation poses a triple challenge: who (attribution), what (translation) and when (playback)”，方法句再逐一对应。
  2. p1 放 teaser，p2 顶部放全宽架构图，caption 写成 3–4 行的自足方法摘要。
  3. intro 用一个“洞见段”，例如 “we use the diarizer's speaker stream as a bridge between who spoke and which output stream speaks it”。
  4. 设计取舍先用脚注或一句话预告，再在分析节验证。
  5. 推理过程写成 Algorithm，正文按行号引用。
  6. Main Results 用 run-in 粗体分块，表中用 ∗∗ 标显著性。
  7. 分析节用论断式标题，消融用 ✔/✘ 矩阵；另设一节评测“中间产物”（说话人归属准确率、时间戳文本）。
  8. 学它把大量内容移到附录，但避开它的弱点：Related Work 每段都要以与本文的对比收尾，Limitations 至少写 2–3 点。

#### B 类：新在线任务 / 增量结构预测

### B1. Online Semantic Parsing for Latency Reduction in Task-Oriented Dialogue（ACL 2022 长文，Outstanding Paper；Anthology 2022.acl-long.110）

- **基本信息与本文的相似点**：Zhou, Eisner, Newman, Platanios, Thomson（Harvard / Microsoft Semantic Machines），论文集第 1554–1576 页，共 23 页。论文提出一个新的在线任务（用户还在说话时就预测并预执行函数调用），配一个新的延迟指标 FLR（Final Latency Reduction），再给出两种方法和一个阈值选择启发式。“新同传类任务 + 新延迟指标 + 方法”三件事放进同一篇长文，结构上和 MIST 最接近。

- **整体结构表**

| 编号+标题 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract | p1 | 6 句 | — |
| 1 Introduction | p1–2 | 约 1 页 | 动机、命名任务、提出指标、三条贡献 |
| 2 Background（加粗段首：Simultaneous Translation / Executable Programs as Semantic Graphs / Preliminaries） | p2–3 | 约 1 页 | 借用同传 MT 的概念；用 G=(V,E)、u[m]、t_m 形式化；区分 offline p(G\|c,u) 与 online 两种设定 |
| 3 Methods（3.1 Graph Generation Model；3.2 Approach 1: PREFIXTOGRAPH；3.3 Approach 2: LMCOMPLETE then FULLTOGRAPH；3.4 Subgraph Selection） | p3–5 | 约 2 页 | propose/select 两步框架 |
| 4 Evaluation（4.1 Program Execution Process；4.2 Final Latency Reduction；4.3 Relationship to Existing Metrics） | p5–6 | 约 1 页 | 指标单独成节，含 Eq.1–3 |
| 5 Experimental Setup（加粗段首：Data / Model Training / Model Details / Model Evaluation / Online Parsing Evaluation） | p6 | 约 0.6 页 | 实验设置 |
| 6 Results and Analysis（6.1–6.4） | p6–9 | 约 2.5 页 | 结果与分析 |
| 7 Related Work | p9 | 约 0.6 页 | 放在文末 |
| 8 Conclusion | p9 | 1 段 | — |
| Ethical Considerations | p10 | 约 0.5 页 | — |

- 正文 9 页（camera-ready 允许 8+1）。没有 Limitations 节（ACL 2022 尚未强制），有 Ethical Considerations。
- 附录 p13–23，共 11 页 6 节：A Graph Generation Model、B Prefix Data Length Distribution、C Real Utterance Timing from ASR、D FLR Evaluation with Extrinsic Timings、E Implementation Details、F Example（F.1/F.2）。
- 图：正文 9 张（Fig.1–9），附录 3 张。表：正文只有 Table 1，附录 Table 2–4。
- 正文编号公式 3 个（Eq.1 返回时间递归式、Eq.2 makespan、Eq.3 FLR），另有若干行内概率分解式。
- 参考文献约 40 条。正文脚注 16 个，很多注意事项和细节都放进了脚注。

- **Abstract 逻辑**：6 句，约 145 词。
  ① 背景：“Standard conversational semantic parsing maps a complete user utterance into an executable program”。
  ② 问题：“This could be slow when the program contains expensive function calls.”
  ③ 机会/研究问题：“reduce latency by predicting and executing function calls while the user is still speaking”。
  ④ 新任务与新指标：“We introduce the task of online semantic parsing … with a formal latency reduction metric inspired by simultaneous machine translation”。
  ⑤ 方法：prefix-to-program 模块加一个 “simple yet effective thresholding heuristic”。
  ⑥ 结果：两个数据集上 “30%–63% latency reduction depending on function execution time and allowed cost”。

  逻辑链是：标准做法 → 慢 → 边听边做的机会 → 任务+指标 → 方法 → 带条件的数字。好在任务和指标合成一句交代，并用 “inspired by simultaneous MT” 一句话借来读者已有的直觉。结果写成区间，同时点明它依赖什么条件，显得诚实。

- **Introduction**（3 段，约 1 页）
  - P1，问题与研究问题。主题句 “In task-oriented dialogue systems, a software agent typically translates a user’s intent into a program…”。先讲等到用户说完再处理会有明显延迟，再用数据集事实（最多嵌套 7 个慢调用）把问题量化，段尾抛出加粗式的研究问题：“How much can latency be reduced by interpreting and executing early, before the user finishes speaking?”
  - P2，借图 1 定义任务。主题句 “In general, an agent could begin speculatively executing any subprogram at any instant…”。先指向图 1，再把问题抽象为 “an online decision problem”，然后命名 “online semantic parsing”，指出两个难点（没有对齐数据时识别已说出的意图；“even harder” 预测尚未说出的意图），最后提出指标（相对 offline agent 的延迟减少）。
  - P3，方法、结果、贡献。“We propose two approaches.” 两种方法各用一句话概括，然后 “We make three main contributions: First… Second… Third…”，以段内行文形式列出，不用 bullet。
  - 图 1 位于 p1 右栏：一句真实话语下的执行时间线（FindPerson 在 “Obama” 后执行），caption 很长，本身就能讲清机制。
  - 点评：intro 很短，但任务、指标、方法、贡献四件事都在第一页半内交代完。图 1 画的是“时间线”而不是模型架构，直接把延迟收益画了出来。

- **Related Work**：第 2 节 Background 只放理解本文必需的内容（同传 MT 延迟指标 AP/CW/AL/DAL 与方法谱系、语义图）。真正的 Related Work 放到第 7 节，约 0.6 页，共 3 段：
  - 第 1 段辨析 incremental 与 online 两个概念，并说明本文的 “online” 其实是 online interpretation：早执行，但不提前承诺 parse，也不提前输出；
  - 第 2 段逐点对比 wait-k（prefix-to-prefix 对 prefix-to-full、可重解析、MASK 复制）；
  - 第 3 段对比 Prefix-to-SQL（对方省用户输入，本文降延迟）。
  - 点评：前置 Background、后置 Related Work 的拆法很省正文空间。后置段落每段都是“相似点 → 本文差异”。

- **Method**：开头先用编号列表给出 propose/select 两步（Fig.2），并解释为什么不合并为一步（gold fragment 无定义）。然后路线图句 “We first describe … (3.1), followed by two … (3.2–3.3), and finally … (3.4)”。
  - 3.1 graph-as-action-sequence 表示，细节放附录 A；
  - 3.2 由 train-test mismatch 引出 prefix 训练，再用 MASK 复制解决未见字符串（Fig.3 给出三种训练样本对照）；
  - 3.3 先补全再解析；
  - 3.4 用动作概率乘积近似子图边际概率，加阈值 τ 和三条例外（side-effect 函数不预执行）。
  - 方法部分几乎没有编号公式，公式全部留给 Evaluation。每个设计都按“问题 → 补丁”的方式引出，局限放在脚注 6 里直说（“this strategy is not optimal”）。

- **实验部分**
  - Setup 用加粗段首分 5 块，并区分两种时间：intrinsic（t_m=token 数）和 extrinsic（300 条真人录音的 ASR 时间戳），再扫执行时间 Δ。
  - 6.1 FULLTOGRAPH and LMCOMPLETE（Table 1）：基座够不够强（offline SOTA，补全 BLEU 38→53）。
  - 6.2 PREFIXTOGRAPH Quality（Fig.4）：prefix 混合训练能否提升预判能力。
  - 6.3 FLR and Cost（Fig.5，2 数据集×3 种 Δ；Fig.6，真实时间）：扫 τ 画收益–代价曲线，左上角最好，并标出 oracle “Best Possible Reduction”。
  - 6.4 Analysis 分三个加粗小题：解析例子（Fig.7）、动作概率校准（Fig.8，为 3.4 的近似提供实证）、按函数类型拆解的延迟减少（Fig.9）。
  - 正文只有 1 张表，主结果全部用 tradeoff 曲线呈现。消融没有单列，而是融在曲线里：“offline parser 直接跑 prefix” 作为 baseline，prefix 混合比例作为训练消融，product 与 min 的比较放在脚注 16。
  - 叙述模式：先说图在比什么、哪个区域更好，再给 1)/2) 两条观察，最后折算成 “50–65% of the best possible”。

- **Conclusion / Ethics**：Conclusion 1 段约 110 词，复述任务+指标+数字，并给出两条 future work（学习 select；以执行状态为条件）。Ethics 约 0.5 页，讨论误执行有副作用调用的风险和隐私泄露（MASK 抑制幻觉），把一个方法设计包装成了伦理优势。

- **可借鉴到 MIST 论文的具体写作手法**
  1. 指标单独成节，放在 Method 之后、Setup 之前，按“执行过程模型 → 指标定义 → 与已有指标关系”三小节写。MIST 可以把 cpASR-BLEU/tcpASR-BLEU 写成一节，最后一小节专门讲与 ASR-BLEU、cpWER、AL/LAAL 的关系（是推广还是特例）。
  2. 用递归或 max 式给出“何时被听到”的时间定义（对应 Eq.1 的 r(v)=max(g, max r(w))+e）。播放队列的到达/开始/结束时间正好可以写成同样的递归式，并给出 oracle 上界和 offline 下界，让指标有可解释的刻度。
  3. Background 放到第 2 节，并在其中加一段 “Preliminaries” 统一记号（u[m]、t_m、offline 与 online）；Related Work 移到结论前压缩到半页，节省前文空间。
  4. 图 1 画成时间线：多说话人音频、带 speaker token 的输出、播放队列、听众实际听到的时刻，直接展示 “who said what, and when it is heard”，而不是画架构图。
  5. 主结果用质量–延迟 tradeoff 曲线，扫延迟预算或阈值，标出 offline 点和 oracle 上界；同时报告 token/帧级的 intrinsic 时间和真实毫秒级的 extrinsic 时间。
  6. 对方法里的近似（例如 CRF 后验或预算松弛）配一个校准或诊断图来证明近似合理（对应 Fig.8）。
  7. 不太关键的注意事项和设计理由放脚注（全文 16 个），正文保持主线流畅。
  8. 贡献写成段内 “First/Second/Third”，第三条以 “setting up a good benchmark for future explorations” 收尾，强调这个新任务会留下来供后人使用。

### B2. Learned Incremental Representations for Parsing（ACL 2022 长文，Best Paper；Anthology 2022.acl-long.220）

- **基本信息与本文的相似点**：Kitaev, Lu, Klein（UC Berkeley），第 3086–3095 页，共 10 页。论文用单向 GPT-2 给每个词打一个离散标签（经 VQ 信息瓶颈，5–8 bit/词），由双向 read-out 网络把标签序列确定性地解码成句法树，核心概念是 “non-speculative incrementality”。和 MIST 的相通之处在于：流式结构预测里“何时承诺”的问题，以及“离散 token 序列作为接口”。

- **整体结构表**

| 编号+标题 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract | p1 | 4 句 | — |
| 1 Introduction | p1–2 | 约 1.4 页 | 概念定义与动机 |
| 2 Related Work | p2–3 | 约 0.6 页，5 段 | 与相关路线逐段对比 |
| 3 Approach | p3–4 | 约 1 页，无子节、无公式 | 模型与训练 |
| 4 Results | p4–5 | 约 1.2 页 | Table 1–2 |
| 5 Discussion（5.1 Incremental Behavior；5.2 Entropy of Symbol Distribution；5.3 Learned Token-Level Features；5.4 Clause Separation；5.5 Ambiguity Resolution） | p6–9 | 约 3.3 页 | 全文分量最重的部分 |
| 6 Conclusion | p9 | 1 段 | — |

- 正文 9 页，没有 Limitations、Ethics 和附录，有 Acknowledgments。
- 图 8 张（7 张为树形示例，另有 1 张直方图和 1 张熵曲线），表 2 张，编号公式 0 个，参考文献 26 条。

- **Abstract 逻辑**：4 句，约 175 词。
  ① 方法即定义：“assigning a single discrete label to each word … predicted using strictly incremental processing … fully determines a parse tree”。
  ② 目标与 gap：“commits to syntactic choices only as they are incrementally revealed by the input, in contrast with standard representations that must make output choices … speculatively and later throw out conflicting analyses”。
  ③ 结果：“93.72 F1 … with as few as 5 bits per word … 8 bits … 94.97 F1”。
  ④ 分析：可解释特征与 “deferred resolution of syntactic ambiguities”。

  好在句子少但信息密：gap 嵌在目标句的对比从句里，结果用“比特数–F1”双数字同时体现紧凑和准确，最后一句预告分析部分是本文卖点。

- **Introduction**（约 7 段，没有编号贡献列表）
  - P1，人类类比引出动机。主题句 “Language comprehension in humans is, to a non-trivial extent, an incremental process.” 强 parser 依赖全句和双向处理，而人类能力说明增量 parser 可行。
  - P2，提出新概念。主题句 “Incrementality in NLP has often been equated with left-to-right processing.” 先否定通常理解，再定义 “non-speculative incrementality”（“We say that a representation is speculative when…”），用图 1 的 “on Monday / on taxes” PP 歧义说明 shift-reduce、attach-juxtapose、CCG supertag 都是 speculative。
  - P3，后果。“The speculative nature … makes it impractical…”：需要 beam，真正的表示是 belief state，而 beam 无穷大时就退化为非增量。这一论证很漂亮。
  - P4，设计要求。“Our goal in this work is to design a representation for parsing that is maximally speculation free.” 列出三条要求：确定性映射、只依赖表示本身、离散符号序列。
  - P5，方法。“We propose to arrive at such a representation through end-to-end learning” 两阶段模型，不预设符号含义。
  - P6，评测维度。“Important properties that we evaluate … quality … compactness” 并给出数字。
  - P7，分析预告；P8 代码链接。
  - 图 1 在 p1 右栏，是两棵只差最后一个词的树，直观展示“过早承诺会走进死胡同”。
  - 点评：intro 的核心是“发明一个概念并精确定义”，先概念，再要求，最后方法。贡献隐含在 goal/propose/evaluate/analysis 四段的主题句里。

- **Related Work**：放在第 2 节，约 0.6 页，无小标题，5 段，按研究路线组织：增量 parsing 渊源；信息瓶颈（Li & Eisner）；shift-reduce/CCG 需要 beam；离散特征分析；RNNG attention 分析。几乎每段都以 “However / By contrast, our…” 收尾，一句话划清界限。点评：很短，只与真正会被拿来比较的路线对比。

- **Method**：Approach 一节约 1 页，没有子节也没有公式，按段推进：
  - 基座（Kitaev & Klein 2018 chart decoder，换成 GPT-2 保证单向）；
  - 离散瓶颈，并引用 UID 假说解释为什么每词一个符号；
  - VQ 具体做法，给出直观比较（5 bit 只是原表示的 0.03%）；
  - 双向 read-out 网络加 CKY；
  - 预先回应“read-out 双向是否破坏增量”的质疑（产物是符号序列，每个符号都不含未来信息）；
  - 训练技巧（前两 epoch 不量化、streaming k-means 初始化、第三 epoch 插值），附负面经验（随机初始化会出现死码）。
  - 点评：方法简单，就不硬造公式，篇幅留给分析。

- **实验部分**
  - Setup 极简，只交代 PTB/WSJ，超参写在 Approach 末尾。
  - 第 4 节 Results：
    - Table 1：表示类型（span / attach-juxtapose / learned）× 编码器（BERT 双向 / GPT-2 双向 / GPT-2 单向）。回答的问题是：单向条件下，学到的表示是否明显优于人工表示。†标注了作者自己复现的数字。
    - Table 2：符号集大小 2–256 × 上下文（单向 / 双向 / 聚类词表 baseline），回答需要多少 bit。
    - 文字部分把 8 bit 与 CCG top-3/4 supertag 的熵对比，给“bit/词”这个新维度建立参照系。
  - 第 5 节 Discussion 才是重点：
    - 5.1 “Having achieved high F1 scores, we must next demonstrate that our representation is, in fact, incremental.” 对前缀运行 read-out（Fig.2），定义 span 何时 “finalized” 和 split point，用直方图（Fig.3）展示约一半 span 在 split point 附近就定下，同时存在指数尾；Fig.4 展示并列歧义的延迟消解。
    - 5.2 熵随训练变化（Fig.5）。
    - 5.3 随 bit 数增加依次出现的 7 类特征（编号列表）。
    - 5.4 主句、从句、关系从句使用不同符号（Fig.6）。
    - 5.5 先报告一个失败尝试（PCFG 复现只有 76.18 F1，说明局部性假设不成立），再用最小对（Fig.7、Fig.8）展示后续符号如何改写 PP 挂接。
  - 消融没有单独成节，由 bit 数扫描、单向与双向、lexicon baseline 充当。叙述模式是“提出一个要证明的性质 → 设计探针 → 图 → 解释”。

- **Conclusion / Limitations**：Conclusion 1 段约 150 词，复述表示定义、F1 与瓶颈，并点出 “the locations of these tags serve to concretely define the location at which syntactic decisions can be committed”，最后泛化到其他增量场景。无 Limitations。

- **可借鉴到 MIST 论文的具体写作手法**
  1. 先造一个可定义的概念，再写方法。MIST 可以把 “when it is heard” 提炼成一个形式概念（例如 heard-time 或 commit point），用 “We say that an output is … when …” 这样的句式给出定义，并用图 1 的反例说明现有级联或同传系统违反这一性质。
  2. 论证“现有替代方案的极限会退化”：如 “infinite beam ⇒ non-incremental”。MIST 可以论证无限等待或无限缓冲会退化为 offline，从而凸显延迟预算的必要性。
  3. 在 intro 里用一段话列出 desiderata（确定性映射、只依赖输出 token 序列等），后文的方法设计逐条对应。
  4. 把“流式”写成一个可测量的性质：仿照 5.1 的 finalization 统计，MIST 可以报告每段译语在源语结束后多久进入队列或开始播放，画分布图并用对数轴展示长尾，证明系统确实在增量工作。
  5. 预先回应质疑：像 “It should be noted that while the encoder is unidirectional, our read-out network is bidirectional” 那样，在方法节主动说明哪些组件不受因果约束、为什么无妨。适用于 MIST 中 diarizer 前瞻或 Talker 后处理等可能被质疑的环节。
  6. 给新维度建立参照系：用 CCG supertag 熵作为 bit/词的标尺。MIST 的新指标可以报告人类口译员或 oracle 的数值作为标尺。
  7. 用最小对和 case study 展示机制：两句只差一个词，对应两种输出。MIST 可以展示仅说话人切换不同的两段输入，对比 speaker token 和播放队列的差异。
  8. 方法简单时不要硬凑公式，把篇幅留给“证明性质”的分析；如果有失败的替代解释尝试（如 PCFG 76 F1），也可以写进来以增强可信度。

#### C 类：潜变量结构预测 / 新评测指标

### C1. Compositional Generalization without Trees using Multiset Tagging and Latent Permutations（ACL 2023 Long，Outstanding Paper，2023.acl-long.810，arXiv 2305.16954）

- **基本信息与本文的相似点**：Lindemann, Koller, Titov。Proceedings 第 14488–14506 页，PDF 共 19 页。方法分两段：先做 multiset tagging（潜变量对齐，用精确边际似然训练），再预测 latent permutation（NP-hard，松弛成熵正则化 LP，用 Bregman 投影求解并对它反向传播）。permutation 的训练按 EM 式做 KL 投影，脚注明确说这是 **posterior regularization**（Ganchev et al. 2010），也可以推成 ELBO。与 MIST 的相似点：结构化潜变量、精确/近似推断、posterior regularization、两阶段流水线。

- **整体结构表**（页码是 PDF 页序）

| 节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract | 1 | 约 0.4 栏 | 问题、方法、结果 |
| 1 Introduction | 1–2 | 约 0.7 页 | 问题、现有方案（树）的代价、本文思路、两个技术难点、结果、2 条贡献 |
| 2 Overview and Motivation（含 "Setup." 段） | 2 | 约 0.6 页 | 不写公式，结合图 1 讲清整个流程，并给出第 3/4/5 节的路线 |
| 3 Learning Multisets | 2–3 | 约 0.6 页 | 参数化、训练、为排列阶段做准备；Eq.1–4 |
| 4 Relaxed Permutations（4.1 Parametrization，4.2 Learning Permutations） | 3–5 | 约 1.6 页 | 打分函数 → 松弛 → 熵正则 → 测试时解码；EM 式训练；Eq.5–8，图 2 |
| 5 Inference for Relaxed Permutations（5.1 Bregman's Method，5.2 Bregman's Method for Eq.(6)） | 5–6 | 约 1 页 | 求解器；Prop.1–2、Algorithm 1；Eq.9–11 |
| 6 Evaluation（6.1 Doubling，6.2 COGS，6.3 ATIS，6.4 Okapi） | 6–8 | 约 2.3 页 | 数据集从合成到真实依次排列；表 1–5，图 3 |
| 7 Related Work | 8–9 | 约 0.8 页 | 两个加粗小标题，共 3 段 |
| 8 Conclusion + Limitations | 9–10 | 约 0.3 栏 + 0.5 栏 | 总结与局限 |

正文约 8.5 页（第 1–9 页），有 Limitations（3 段）。附录在第 12–17 页，约 5.5 页，共 7 节：
- A Math Details A.1–A.4：NP-hard 证明、Prop.2 证明、Eq.8 归约、ELBO 推导；
- B 附加结果，含 BART 排列基线；
- C 模型细节；D 数据；E 指标；F 超参；G 参数量与算力。

正文图 3 张（附录另有 2 张），正文表 5 张（附录另有 4 张），正文编号公式 11 个（附录 Eq.12–19），另有 Algorithm 1 和 2 个 Proposition。参考文献约 46 条。

- **Abstract 逻辑**：共 8 句，约 155 词。
  - ① 问题："Seq2seq models have been shown to struggle with compositional generalization"，随后用 i.e. 当场给出定义。
  - ②③ 方法分两步："we first tag each input token with a multiset… Then we arrange the tokens…"。
  - ④ 技术核心："formulate predicting a permutation as solving a regularized linear program and we backpropagate through the solver"。
  - ⑤ 和前人的差别："In contrast to prior work… does not place a priori restrictions"。
  - ⑥⑦ 结果按真实任务、COGS 的顺序给出。
  - ⑧ 首创性："For the first time, we show that a model without an inductive bias provided by trees…"。

  逻辑链是：问题 → 两步方法 → 技术手段 → 差异 → 结果 → 更大的结论。好处在于第一句就把术语定义掉，方法用两个动词说清，最后一句把结论升到"树不是必需的"，这个结论本身就是卖点。

- **Introduction**：共 6 段，约 0.7 页。
  - P1 "Sequence-to-sequence models have been very successfully applied… However…"：先说成功，再转折到组合泛化，并用 'Mary knew that Jim slept' 演示更深的递归。
  - P2 "it has to identify reusable 'fragments'"：主流做法依赖树，代价是树得先获得或诱导出来。
  - P3 "we propose a two-step sequence-based approach… that does not rely on trees"：给出方法，指出排列不受约束，并声称能超出 synchronous CFG。
  - P4 "We overcome two key technical challenges"：难点一是对应关系没有监督，所以训练时去诱导；难点二是无约束排列难算，所以设计了可微、适合 GPU 的算法。
  - P5 报结果。
  - P6 列 2 条贡献，一条是模型，一条是算法。

  图 1 放在第 1 页右栏顶部，是一张完整的例子图：虚线框表示 multiset，红边表示 jump。正文第 2、3、4 节都回头引用它，比如 "z3,sleep = 1"、"a(6)=3"。点评：贡献只有 2 条，而且和"两个技术难点"一一对应，结构非常干净；intro 里一个公式也没有。

- **Related Work**：放在实验之后（第 7 节），分两个小标题。
  - "Predicting permutations"：Sinkhorn 是 Bregman 方法的特例，不加 W 项就表达不了 jump；ITG 方法 O(n⁵) 且会排除一些排列。
  - "Compositional generalization"：2 段，最后一段讲"把输出 token 的有无与顺序解耦"这条线。

  每一段都落到"和我们的区别"，例如"considerably weaker than ours since it cannot capture our notion of 'jumps'"，还给出复杂度对比（O(n⁴) 对 O(n³)）。点评：放在后面写，可以直接引用正文里的 Eq.(6)，对比也更精确。

- **Method**：顺序是 Overview（直觉）→ 第 3 节阶段 1 → 第 4 节阶段 2 的模型和学习 → 第 5 节推断。小节内部固定按 "Parametrization / Training / Preparation / Predicting" 这几个加粗段头来写。易读的关键手法有以下几条。
  1. 先写 Section 2，用文字和图 1 走一遍 "jump" 的过程，结尾的 "Setup." 段说清楚每个难点在哪一节解决。
  2. 每次引入新的数学都先说明为什么需要：V* 离散所以没有导数 → 松弛成 bistochastic；目标是二次的而求解器要线性 → 引入辅助变量 W；argmax 仍然几乎处处导数为零 → 加熵正则。
  3. 用类比降低门槛：熵正则相当于把 argmax 换成 softmax，τ 就是温度；只有单个约束时，Bregman 方法就是 softmax。
  4. 第 5 节开头直接写 "This section may be skipped on the first reading as it is not required to understand the experiments"。
  5. Prop.1 引自前人，Prop.2 只给闭式解，证明放在附录 A.2；NP-hard 正文只用一句话加附录指针；ELBO 解释放在脚注 2 并指向附录 A.4。
  6. 用 Algorithm 1 把整个求解器压缩成 5 行。
  7. 图 2 用 agent/theme 的语言学例子说明"同一个输出对应多个排列，而只有一个能泛化"，以此引出潜变量和 EM 训练。

  公式密度大约每页 2–3 个，集中在第 4、5 节。

- **实验部分**：没有统一的 Setup 节，每个数据集小节自带动机、设置和结果。
  - 6.1 Doubling：合成任务，检验超出 SCFG 的表达力，图 3。
  - 6.2 COGS：结构泛化。表 1 为精确匹配；表 2 不计合取项顺序，因为 OS 输出语义等价但顺序不同。
  - 6.3 ATIS：真实数据。表 3 含 iid 和 length 两个划分；表 4 为 "Performance breakdown"，用 Freq/Seq/Seq-Freq 区分误差来自哪个阶段。
  - 6.4 Okapi：众包噪声数据，表 5。

  其他写法要点：
  - 消融不单独成节，以表内行的形式出现："-Lex"、RoBERTa 换成 LSTM、有无 grammar-based decoding；BART 排列基线放在附录 B。
  - 结果报 10 个或 5 个 seed 的 mean±std，并主动解释高方差（某次运行只有 18%，第二差的是 44%）。
  - 用加粗段头写结论式小结，例如 "Structural generalization without trees."。
  - 效率用一句话交代："12 hours… only takes around 2 hours"。

- **Conclusion / Limitations**：Conclusion 1 段约 8 句，重述两步方法、"无先验限制"和"树不是必需的"。Limitations 3 段：
  - 独立性假设导致不能用于摘要这类任务；
  - 超过 100 token 时推断偏慢；
  - RoBERTa 可能隐式带有树结构。这一条主动削弱了自己最强的结论，显得诚实。

- **可借鉴到 MIST 论文的具体写作手法**
  1. 在形式化之前加一节约半页的 "Overview and Motivation"，配一张 running example 图（播放队列上的说话人 token 和时间戳），并在结尾用一段 "Setup." 指明 CRF 定义、学习、推断分别在哪一小节。
  2. 引入每个数学对象时都按"上一个方案缺什么 → 所以引入 X"的句式：先说时间戳为什么不能直接回归，再说为什么用 linear-chain CRF，为什么要 posterior regularization，为什么 Lagrange 乘子就是 delay price。
  3. 用读者熟悉的东西做类比：forward-backward 就是 HMM 的标准算法；PR 的 KL 投影相当于"把 posterior 推到满足延迟预算的集合里"，和他们的 E-step 写法同构；乘子可类比为"价格"或温度。
  4. 推断/对偶这一小节可以注明 "may be skipped on first reading"，正文只留命题陈述、闭式更新和一个 Algorithm 框，证明放附录，并在命题后写 "Proof in App. X"。他们在脚注里把训练目标连到 posterior regularization 和 ELBO 的做法可以直接照搬。
  5. 准备一个"为什么需要潜变量"的反例：同一条参考音频，可以对应两种队列切分或排序，只有一种在延迟上合理。图的数量受限时，可以和图 1 合并，或者改成一个小表或文字例子。
  6. 实验增加一个 "Performance breakdown" 表，把误差归到各阶段（说话人归属、翻译、队列调度）。用条件指标的写法，对应他们的 Seq/Freq，即"说话人归属正确时的 ASR-BLEU"。
  7. 贡献只写 2–3 条，并和 intro 里的 "key technical challenges" 一一对应；摘要最后一句给出一个更大的结论（"for the first time…"）。
  8. 消融以表内行的形式出现（如 "−CRF"、"−PR"），用 mean±std 并解释异常 seed，省下单独的消融小节。

### C2. When Does Translation Require Context? A Data-driven, Multilingual Exploration（ACL 2023 Long，Special Award: Resource，2023.acl-long.36，arXiv 2109.07446）

- **基本信息与本文的相似点**：Fernandes, Yin, Liu, Martins, Neubig。Proceedings 第 606–626 页，PDF 共 21 页。论文先提出一个度量 P-CXMI（把语料级的 CXMI 推广到句级和词级），用它做数据驱动的现象发现，再据此做 MuDA 标注器和 benchmark，并评测 4 类系统。与 MIST 的相似点：在现有指标（BLEU/COMET，对应 MIST 这边的 ASR-BLEU）之外提出更细的新指标，并且必须论证它有效、有区分度。

- **整体结构表**

| 节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract | 1 | 约 0.4 栏 | |
| 1 Introduction（含表 1） | 1–2 | 约 1 页 | 重要性 → 指标缺口 → 前人覆盖不足及根因 → 用 § 指针串起的方法流水线 → 发现 |
| 2 Measuring Context Usage（2.1 CXMI，2.2 Context Usage Per Sentence and Word） | 2–3 | 约 0.8 页 | 定义新度量 |
| 3 Which Translation Phenomena Benefit from Context?（3.1 Data & Model，3.2 Analysis Procedure，3.3 Identified Phenomena 3.3.1–3.3.5） | 3–4 | 约 1.2 页 | 用度量发现现象；表 2 |
| 4 Cross-phenomenon MT Evaluation（4.1 框架，4.2 Automatic Tagging，4.3 Evaluation of Automatic Tags，4.4 Extension to New Languages） | 4–6 | 约 1.7 页 | benchmark 的构建与验证；图 1、表 3 |
| 5 Exploring Context-aware MT（5.1 Trained Models，5.2 Commercial Models，5.3 Results and Discussion） | 6–8 | 约 1.8 页 | 用 benchmark 评测系统；图 2–4 |
| 6 Related Work | 8 | 约 0.5 页 | 2 段 |
| 7 Conclusions and Future Work + Limitations | 8–9 | 约 0.5 栏 + 0.5 栏 | |

正文约 8.3 页，有 Limitations（3 段）。附录在第 12–19 页，约 8 页，共 8 节，大部分是表格：A 工具用法；B 语言属性；C 按 POS 和 MuDA tag 的 P-CXMI；D 标签计数；E 其他数据集；F 标注器细节；G 训练细节；H 完整结果表。

正文图 4 张（附录另有 2 张），正文表 3 张（附录表 4–12）。正文公式约 5 个，全部不编号：CXMI 及其估计式、句级 P-CXMI、词级 P-CXMI、对齐集合。参考文献约 39 条。

- **Abstract 逻辑**：共 7 句，约 150 词。
  - ① "Although proper handling of discourse significantly contributes to… quality…, these improvements are not adequately measured in common… metrics"：一句话同时交代重要性和指标缺口。
  - ② 前人工作 "not in a fully systematic way"。
  - ③ "we develop the… (MuDA) benchmark, a series of taggers"。
  - ④ "inspired by a novel methodology to systematically identify translations requiring context"。值得注意的是，摘要没有点出 P-CXMI 这个名字，只把它当作方法论。
  - ⑤ "We confirm the difficulty of previously studied phenomena while uncovering others"：先说与已知一致，再说有新发现。
  - ⑥ 对现有模型的负面发现："only marginal improvements"。
  - ⑦ 发布 14 个语言对的资源，并号召社区跟进。

  逻辑链是：指标缺口 → 前人做法不系统 → 资源 → 方法 → 有效性（复现已知、发现新的）→ 发现 → 发布。

- **Introduction**：共 5 段，约 1 页。
  - P1 "In order to properly translate discourse phenomena… a MT model must use information from previous utterances"：为什么重要，只用一句话。
  - P2 "they represent a small portion of words… Therefore, common metrics such as BLEU cannot be used"：现有指标为什么失效，论证的核心是"稀疏"。
  - P3 "only a limited set of discourse phenomena for a few language pairs have been studied (see summary in Table 1). The difficulty… stems from the reliance… on introspection"：不只指出缺口，还说明缺口的根因（依赖专家内省），而根因正好由本文的数据驱动方法去解决。
  - P4 "we identify sentences that contain discourse phenomena through a data-driven, semi-automatic methodology"：用 "First (§2)… Then (§3)… Finally (§4)(§5)" 把整篇的路线写成一段话，代替 bullet 形式的 contributions。
  - P5 给出主要发现：context-aware 模型只在部分现象上显著，DeepL 文档级优于句级，最后以号召收尾。

  第一页没有 teaser 图，用表 1（前人在数据集、语言对、现象上的覆盖对比 "Our Work"）承担"一眼看出差异"的作用。点评：没有 bullet 贡献，用 § 指针把方法链写成叙事，适合资源/评测类论文。

- **Related Work**：放在第 6 节，2 段。
  - 第一段讲依赖先验知识的评测（Hardmeier、Jwalapuram），落脚到 "whereas we take a systematic, data-driven approach"。
  - 第二段讲 contrastive 数据集，引用 Yin et al. 说明"区分两个候选"和"直接翻译"是两回事，借此为本文测直接翻译的 f-measure 辩护。

  这一节很短，因为 intro 里的表 1 已经承担了大部分对比。

- **Method（度量与 benchmark 的定义）**：第 2 节采用"从已有可信度量出发推广"的写法。
  - 2.1 复述 CXMI 及其估计式，并强调"用同一个模型同时充当有上下文和无上下文两种模型，可以保证差异只来自上下文"，这是一个内部效度论证。随后指出 CXMI "defined only at a corpus level"，以此引出 2.2。
  - 2.2 借 P-MI 和 MI 的关系（MI 是 P-MI 的期望）定义句级 P-CXMI，紧接一句 "Intuitively, P-CXMI measures how much more (or less) likely…"，再利用自回归解码推广到词级，最后加一句通用性声明（"can… be applied to any conditional language modelling problem"）。
  - 第 3 节把用度量发现现象写成可复现的三步程序（按 POS 均值 → 按词表项均值 → 看单个 token），并引用质性研究方法 thematic analysis（Braun & Clarke），主动讨论 confirmation bias。
  - 第 4.2 节每个 tagger 一段，统一用"条件 + 阈值"的规则式描述，细节放附录 F。

- **实验部分（指标/benchmark 的验证链）**
  - (a) **收敛效度**：4.3 节说明带 MuDA tag 的 token，其 P-CXMI 高于无 tag 的 token（附录 C），形成"度量 → 现象 → 标注 → 回到度量"的闭环。
  - (b) **人工精度**：在 8 种语言、每种 50 句上请母语者核验（表 3）。ellipsis 精度低（0.26–0.78），作者正面承认并给出两个理由：这些词的 P-CXMI 仍然显著偏高；误标不会大幅冤枉系统（脚注 5）。
  - (c) **可扩展性**：4.4 节给出 4 步迁移流程。
  - (d) **区分度**：5.3 节先说 BLEU 和 COMET 的结论互相矛盾，"It is therefore difficult to see which system performs the best… using only corpus-level metrics"，再说 MuDA 能把差异定位到 ellipsis/formality 等具体现象，"This demonstrates how MuDA allows us to clarify…"。
  - (e) **已知组对照**：DeepL 文档级对句级，已知用了上下文的系统在 MuDA 上得分更高。

  系统设置覆盖三个层级：base（no-context/context/context-gold 三种条件）、large 预训练模型、商业系统。显著性用 * 标在图上，完整数值放在附录表 10–12，只用了单个 seed（附录 G 说明了这一点）。没有传统意义上的消融。

- **Conclusion / Limitations**：Conclusion 1 段，重申系统性、可扩展、不需要语言先验，以及主要发现。Limitations 3 段：
  - tagger 依赖会出错的外部系统（共指、对齐）；
  - 表层形式匹配会冤枉同义表达；
  - 结论未必适用于 LLM。

  每条局限后面都跟一句缓解办法，这个句式值得学。

- **可借鉴到 MIST 论文的具体写作手法**
  1. 定义 cpASR-BLEU / tcpASR-BLEU 时，按"已有可信度量（ASR-BLEU、cpWER）→ 它缺什么（不计说话人、不计时间）→ 推广定义 → 一句 'Intuitively, … measures…' → 退化情形回到原指标"的顺序写。可以补一句"单说话人且不加时间窗时，它等于 ASR-BLEU"，作为收敛性论证。
  2. 用"稀疏性"论证旧指标失效："说话人切换处只占少量词，语料级 ASR-BLEU 对归属错误几乎不敏感"。最好配一个量化例子：交换说话人标签后 ASR-BLEU 不变，cpASR-BLEU 下降。
  3. 区分度论证照搬 5.3 的写法：先展示 ASR-BLEU 无法区分两个系统，再展示新指标能定位差异。
  4. 已知组效度：构造一个必然更差的对照，比如打乱说话人 token、去掉时间戳，或用 oracle diarization 对比预测 diarization，证明新指标的排序符合预期，对应他们的 DeepL doc vs sent。
  5. 对指标依赖的外部组件（ASR、diarizer）的错误要主动量化，或者做小规模人工核验，并像他们处理 ellipsis 那样，正面承认弱点再给出理由。
  6. intro 用一张对比表（前人 SST/SI 工作 × 是否多说话人 / 是否语音输出 / 是否时间戳 / 用什么指标）代替大段文字的 related work，把 Related Work 压到半页，省出篇幅给方法。
  7. 贡献可以写成带 § 指针的叙事段（First §3… Then §4… Finally §5），比 bullet 更省空间，适合同时有方法和评测两条主线的论文。
  8. Limitations 每条写成"局限 + 可缓解路径"两句式；完整数值表放附录，正文用带显著性标记的图或精简表。

#### D 类：语音 LLM 系统

### D1. Let's Go Real Talk: Spoken Dialogue Model for Face-to-Face Conversation（ACL 2024 长文，Outstanding Paper，2024.acl-long.860，arXiv 2406.07867）

- **基本信息与本文的相似点**：KAIST（Park, Kim 等）。论文同时贡献了数据集 MultiDialog（340 h 视听对话）和一个视听对话模型：把 AV-HuBERT 离散 token 当作 pseudo text 接入 OPT-1.3B，再用 speech/face decoder 生成说话人脸。和 MIST 的相似点有三处：都是“speech LLM + 离散 token + 带说话人身份的语音生成”系统论文；都要同时评语义质量（转写后算 BLEU）和生成质量（SIM）；都在 token 序列里插入角色或说话人前缀。

- **整体结构表**（共 15 页）

| 节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract + 1 Introduction | p1–p2 | 约 1 页 | 动机、数据缺口、方法概览、3 条贡献；Table 1 放在 p2 顶部，起 teaser 作用 |
| 2 Related Work（2.1 Dataset / 2.2 Models） | p2–p3 | 约 0.8 页 | 两段，各以本文定位收尾 |
| 3 MultiDialog Dataset（3.1–3.3） | p3–p4 | 约 1 页 | 数据采集，Table 2 为统计 |
| 4 AV Spoken Dialogue System（4.1 Encoding / 4.2 LM / 4.3 Generation） | p4–p6 | 约 2 页 | 方法，Fig 1–3 |
| 5 Experimental Setup（5.1 Metrics / 5.2 Implementation / 5.3 Baselines） | p6–p7 | 约 1 页 | |
| 6 Results（6.1 Semantic / 6.2 Ablation on Pretraining / 6.3 Audio and Visual / 6.4 Robustness to Noise） | p7–p9 | 约 2 页 | Table 3–5，Fig 4 |
| 7 Conclusion and Limitation | p9 | 约半栏 | |

正文约 8.3 页，没有独立的 Limitations 节。附录约 2 页（数据集细节、指标）。正文图 4 张、表 5 张、公式 4 个，参考文献约 70 条。

- **Abstract 逻辑**：7 句，约 159 词。依次是：①产物（“a novel Face-to-Face spoken dialogue model”）；②意义（“avatar chatbot … without relying on intermediate text”）；③数据，全是数字（“first large-scale … 340 hours”）；④数据的额外价值；⑤方法，只用一句；⑥结果，泛泛的 “extensive experiments … validate”；⑦链接。优点是短，“first” 和规模数字放在最显眼的位置。弱点是结果句没有给任何数字。

- **Introduction**：5 段，约 600 词，范围逐段收窄：
  - P1：任务定义与应用；
  - P2：用 “However” 引出模态缺口（面对面交流也依赖视觉）；
  - P3：数据缺口（带视觉的数据集 “less than 15 hours”），由此推出 MultiDialog；
  - P4：方法一段讲完；
  - P5：段内编号 “Our contributions are in three folds: (1)…(2)…(3)”，第 3 条是一个可以验证的经验结论。

  intro 里放的是 Table 1（数据集对比，用 ✓/✗ 标出 Audio/Text/Video/Emotion），不是图；架构图放在方法节。

- **Related Work**：第 2 节，两小节，每节约半栏，均以本文定位收尾。2.2 用 “In contrast” 区分了“视觉作为辅助信息（visual grounding）”和“视觉本身就是语音的一部分”。

- **Method**：开头一句 “1) Encoding … 2) … language modeling … 3) Projecting …” 预告三部分，4.1–4.3 严格按数据流的顺序展开。4.2 是重点（Eq 1–4），讲两阶段预训练；Fig 2 用 4 种 token 序列样例直观展示训练格式，比公式更好懂。每个设计都给“一个动机加一句引文”。公式密度低。

- **实验部分**：
  - 5.1 把指标分成两族：语义（转写后的 PPL/BLEU/METEOR 等）和生成（FID、LSE、SIM），细节放附录。
  - 5.3 说明选择基线的理由，并对级联系统做了预期管理：“not to achieve state-of-the-art … but to assess the extent …”。
  - 第 6 节：6.1 语义质量（Table 3 上半）；6.2 预训练消融（同一张 Table 3 的下半，逐行累加 Scratch → +LLM init → +AVSR/TTS → +Mixed）；6.3 生成质量（Table 4 加定性样例 Fig 4）；6.4 噪声鲁棒性（Table 5，按 SNR 分档，回答“视觉有没有用”）。
  - 没有人工 MOS。叙述模式是“结果 → because… → 意义”，不利结果也给出解释。
  - 瑕疵：正文写 “Figure 5”，实际是 Figure 4。

- **Conclusion / Limitations**：合成一节，limitation 只写了一点（情感标签尚未利用），并顺势转成 future work。

- **可借鉴到 MIST 的写法**
  1. 方法节开头用一句话预告 Thinker / playback layer（PA）/ Talker 的分工，子节按数据流的顺序排列，用模块名作标题。
  2. 用 token 序列样例图（或在架构图里加一条小样例）展示“音频 token + speaker token 交错”和 speaker-first 时间戳输出的格式。
  3. 指标分成“语义（cp/tcpASR-BLEU）”和“生成（UTMOS、SIM）”两族。
  4. 累加式消融放在一张表里（MIST 的 Table 5 已经是这种做法）。
  5. 对级联或外部基线做预期管理：说明它们是零样本运行、使用的是我们 diarizer 的标签。
  6. 加一个“按难度分档”的鲁棒性分析，例如按重叠比例或说话人数分档。
  7. 反面教训：摘要的结果句一定要给数字；Limitations 单独成节；投稿前核对图表编号的交叉引用。

### D2. Hierarchical Intelligent Acoustic-Semantic Modeling: Modality Separation and Alignment for Full-Duplex SLMs（Lychee-FD；ACL 2026 长文，2026.acl-long.419，arXiv 2607.06540）

> 奖项说明：ACL 2026 官方获奖页把它列为 Outstanding Paper（官方页标题与 Anthology PDF 标题略有出入），但 Anthology PDF 本身没有获奖标注。

- **基本信息与本文的相似点**：HIT-SZ / CUHK-SZ（Liu、Haizhou Li、Min Zhang 等），基座是 Step-Audio-2-mini。模型浅层共享，深层拆成 Semantic、Acoustic、Control 三个 head，另加一条连续文本的 semantic alignment channel。与 MIST 的相似点：要处理“文本语义流和声学生成流的分工”，文中明确拿 Thinker-Talker 作对照范式，也同样报告延迟、UTMOS 和转写后的准确率。

- **整体结构表**（共 17 页）

| 节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract + 1 Introduction | p1–p3 上 | 约 1.6 页（含 Fig 1） | 范式困境、research question、诊断发现、方法、3 条 bullet 贡献 |
| 2 Related Work（2.1 SLM：Thinker-Talker / Native E2E；2.2 Full Duplex：三类） | p3 | 约 0.8 页 | 按范式分类，每小节末段写本文定位 |
| 3 Method：3.1 Optimization Dynamics of Modality Interference（诊断）；3.2 Core Architectural Innovations | p3–p6 | 约 2.3 页 | 先诊断、后开方；Fig 2–3，Eq 1–7 |
| 4 Experiments：4.1 Baselines / 4.2 Data / 4.3 Implementation / 4.4 Spoken QA / 4.5 Full-duplex Chatting / 4.6 Speech Generation | p6–p9 | 约 3 页 | Table 1–2，Fig 4 |
| 5 Geometric Analysis Extension | p9 | 约 0.5 页 | 把诊断推广到 Moshi，说明现象普遍 |
| 6 Conclusion | p9 | 约 0.4 栏 | |
| Limitations | p10 | 约半栏 | |

正文 9 页。附录约 4.5 页，共 6 节：层数消融、case study、error analysis、梯度分析、实时推理算法、数据合成。正文图 5 张、表 2 张、编号公式 7 个，参考文献约 45 条。

- **Abstract 逻辑**：7 句，约 219 词。依次是：①宏大目标；②问题（modality interference）；③**诊断发现**（“arises from inherent gradient conflicts”）；④“Guided by this key insight, we introduce …”；⑤两个设计；⑥两个量化结果（+7.4%、+28.5%）；⑦“first to … identify and rigorously explain the root cause”。逻辑链是“问题 → 病因 → 由病因推出的方法 → 数字 → 首创”。把诊断性发现放在方法之前，让架构选择显得是被证据推出来的。缺点是形容词过多。

- **Introduction**：6 段，约 870 词。
  - P1：half-duplex 与人类对话的差距；
  - P2：研究目标；
  - P3：现有方法的困境，配 Fig 1 和外部证据（Moshi 掉 12.7%），并用斜体写出 research question；
  - P4：“To uncover the root cause …”，用 First/Second 给出两条诊断发现；
  - P5：两个设计与两条发现一一对应，并提前给出数字；
  - P6：3 条 bullet 贡献（insight / framework / SOTA+开源）。

  Fig 1 是“推理成本 vs 准确率”的散点图，用几个范式点加本文的点，一张图讲清楚“两难，而本文同时占优”。这是最值得学的 intro 骨架：范式困境 → RQ → 诊断 → 对症设计。

- **Related Work**：第 2 节，按范式分类，每类写成“代表作 + 一句缺点”，两个小节都以 “Crucially… / Unlike previous works…” 收尾。

- **Method**：3.1 是诊断（Eq 1–4，Fig 2）：逐层计算梯度余弦和模长比，得到两个加粗发现，Fig 2 的图注末尾直接写 “motivating our …”。3.2 是设计：Fig 3 把三种范式的架构并排对比，然后分三段写三个设计。公式都是简短的定义式。注意文中有两处自相矛盾（附录引用错误、消融描述与 3.1 相反），不要模仿。

- **实验部分**：Setup 很简短（3 个种子取平均，层数消融放附录）。主实验按能力维度分节，每节内部固定用 “Metrics. / Result. / Ablation. / Discussion. / Latency.” 加粗段首。消融放在主表的底部两行，并逐条说明它验证了哪个发现。4.6 用 UTMOS 柱状图说明声学质量也受干扰。第 5 节把分析推广到另一个模型，证明现象的普适性。正文只有 2 张表加 1 张结果图。没有人工 MOS，且 4.6 声称报告了 WER 却没给出数值，属于缺口。

- **Conclusion / Limitations**：Limitations 采用“范围限定 + 指向附录错误样例”的写法，原因归到数据而不是架构。

- **可借鉴到 MIST 的写法**
  1. 先诊断、后设计：MIST 已经有“B 中三分之二的延迟发生在文本提交之后”这一诊断（图 1）。可以把它写成 intro 里的一个加粗发现，图注末尾直接写 “motivating the playback layer”。
  2. 发现与设计一一对应：(i) speaker-blind 翻译会合并并发贡献 → speaker token；(ii) 延迟主要来自队列 → backlog-aware rate + PA。
  3. Fig 1 也可以做成范式对比的 trade-off 散点（MIST 附录已有 fig_tradeoff），视篇幅考虑把它提到正文或 intro。
  4. 实验小节固定用 Metrics / Result / Ablation 段首，读者扫一眼就能找到。
  5. 语音生成质量至少给 UTMOS、SIM、转写一致性三项。
  6. 普适性验证：MIST 的 4.4（另一套 ASR、locked test）正是这一功能，可以在标题里写明。
  7. 避免 “pioneering / elegantly” 这类夸张措辞。

#### E 类：多方会议说话人日志 / 语音翻译立场论文

### E1. Integrating Audio, Visual, and Semantic Information for Enhanced Multimodal Speaker Diarization on Multi-party Conversation（ACL 2025 long，SAC Highlight，2025.acl-long.977，arXiv 2408.12102）

- **基本信息与本文的相似点**：Cheng et al.（Tongyi Lab）。方法建立在 clustering-based SD 上：把视觉线索（face tracking、ASD）和语义线索（dialogue detection、speaker-turn detection）统一写成 must-link / cannot-link 约束，再用 E2CP 做约束传播。和 MIST 的相似点有三处：都处理多方会议（AliMeeting）；都把 diarizer 当作冻结模块，基本保留原有框架（"largely preserving the overall system framework"）；都在流程中加一层结构化推断（这里是约束传播，MIST 是 CRF），并报告 cpWER 类指标。

- **整体结构表**（共 15 页）

| 章节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract | 1 | 约 0.45 栏 | |
| 1 Introduction | 1–2 | 约 1.1 页 | 动机阶梯、贡献 |
| 2 Related Work（2.1 Multimodal SD：三个 run-in；2.2 Pairwise Constrained Clustering） | 2–3 | 约 1 页 | 按模态分段；2.2 交代技术来源 |
| 3 Methodology（总述；3.1 Joint Pairwise Constraint Propagation；3.2 Visual；3.3 Semantic） | 3–5 | 约 1.6 页 | 先给通用框架，再写两个具体约束源 |
| 4 Experiments（4.1 Setup；4.2 Main Results；4.3 Analysis and Discussion） | 5–8 | 约 3.3 页 | |
| 5 Conclusions | 9 | 4 句 | |
| Limitations | 9 | 约 130 词 | 3 条 |

正文约 8 页多。附录约 3.3 页，共 6 节：数据集、实现、约束统计、参数分析、敏感性、case 与可视化。图 7 张（正文 4 张），表 5 张（正文 3 张），正文公式 6 个，全部集中在 3.1。参考文献约 70 条。

- **Abstract 逻辑**：7 句，约 150 词。顺序是：定义 → 主流只用声学 → 近期多模态工作在多方自发对话中仍然吃力 → 提出三模态联合 → 用 "into a cohesive format known as pairwise constraints" 一句点明统一机制 → 结果加工程卖点 → 开源。gap 层层递进，“统一格式”一词就说清了创新。反面教训：摘要写了 "consistently outperforms state-of-the-art"，但正文表里 DiariZen 在两个集上的 DER 更低，属于过度宣称。

- **Introduction**：4 段，约 640 词，没有 teaser 图。
  - P1：定义 SD（"who spoke when"）。
  - P2：长段，先做谱系分类（clustering / EEND / 混合），逐类指出缺点，再讲单辅助模态的工作，最后落到 gap："no effective approach to integrate information from all three modalities"。
  - P3：方法加两个卖点。一是不受多模态数据缺乏的限制；二是保持传统框架的结构完整。
  - P4：3 条贡献。

  点评：动机阶梯清楚，但缺少一个具体的会议失败例子。Fig 1 直到第 3 页才出现。

- **Related Work**：在 intro 之后，约 1 页。2.1 的三个 run-in 段都是“方法类别 → 代表作 → 局限”，各段指出的局限恰好对应本文的卖点：无需多模态训练数据、即插即用。2.2 讲约束聚类的发展史，结尾是 "In this paper, we employ E2CP"，为方法选型铺垫。缺点是几乎没有与本文直接对比的句子。

- **Method**：总述段先对照 Fig 1 讲清数据流。3.1 给出通用框架，约 1 页，Eq.1–6：定义约束 → 编码成矩阵 → 多模态冲突时由声学仲裁 → 传播 → 修正 affinity。结尾强调 "there is no limit to the number of constraint types"，说明框架可扩展。3.2 和 3.3 不写公式，用 (1)(2)(3) 列步骤，Fig 2 用一段对话示意约束如何构造。整体是先通用、后实例化，公式集中在一个子节。

- **实验部分**：
  - 4.1 用 Datasets / Implementation / Metrics 三个 run-in 段。自建数据集的理由只用一句交代。
  - 4.2 按模态组合分三个 run-in：Audio-Text（Table 1）、Audio-Visual（Table 2）、A+V+T（Table 1 末块兼作模态消融）。消融嵌在主表里。输给 DiariZen 时，作者用对方训练集与测试集同源来解释。
  - 4.3 写了三个编号问题：
    1. 约束质量：人为翻转 5–25% 的约束（Fig 3）；
    2. 约束数量和比例（Fig 4）；
    3. 按 ASR WER 把测试集切成 Easy/Hard，结论是 Hard 上的相对增益更大（17.4% vs 8.9%，Table 3）。
  - 弱点：没有显著性检验，基线指标列不齐，正文有拼写错误。

- **Conclusion / Limitations**：Conclusion 只有 4 句，比较空泛。Limitations 列了 3 条具体技术局限，并与附录中的数字呼应（例如约束 coverage 只有 0.49%）。

- **可借鉴到 MIST 的写法**
  1. 动机阶梯写成：级联（diarize→ASR→MT→TTS）→ speaker-attributed ASR/ST（离线或纯文本）→ 单说话人 SimulS2ST → 仍然没有系统同时回答 who-said-what 和 when-heard。每一级用一句话写代价。
  2. 把“冻结 diarizer”写成卖点：diarizer 一进步，MIST 无需重训就能受益。
  3. 和 diarization 管线对比时诚实归因：外部系统某项占优就写明原因；摘要不写 "consistently"。
  4. 受控注错分析：向 speaker token 注入 5–25% 的错误标签或延迟，画 cp/tcpASR-BLEU 的退化曲线。
  5. 难度切分表：按重叠率或说话人数切 Easy/Hard，主张“越难增益越大”。MIST 的 analysis.tex 已有按说话人数分组的分析，可以考虑放回正文。
  6. 指标谱系：用一句话交代 cp/tcpASR-BLEU 由 cpWER/tcpWER 改造而来（MIST 已有）。
  7. 方法采用“先通用后实例”的写法，公式集中在一个子节，再用小图演示两人重叠时的流程。
  8. Limitations 每条尽量对应一个附录数字作为证据。

### E2. Speech Translation with Speech Foundation Models and Large Language Models: What is There and What is Missing?（ACL 2024 long，Outstanding Paper + SAC Award (MT)，2024.acl-long.789，arXiv 2402.12025）

- **基本信息与本文的相似点**：Gaido, Papi, Negri, Bentivogli（FBK）。这是一篇立场兼综述论文：梳理 9 篇 SFM+LLM 做 ST 的工作，抽象出 5 个 building blocks，指出这些工作之间比较不公平、评测不可靠。体裁和 MIST 不同，但其中“如何构造 gap 论证”以及“批评 BLEU、主张新评测”的写法，与 MIST 为什么要提出新指标直接相关。

- **整体结构表**（共 19 页）

| 章节 | 页 | 篇幅 | 作用 |
|---|---|---|---|
| Abstract | 1 | 约 0.5 栏 | 范围、方法、两个发现 |
| 1 Introduction | 1–2 | 约 0.8 页 | 范式背景、两个核心问题 |
| 2 What is There?（2.1 Architectural Building Blocks；2.2 Training and Evaluation） | 2–7 | 约 4.6 页 | 现状，Table 1–2 |
| 3 What is Missing? | 7–8 | 约 1.5 页 | 4 个盲点与建议 |
| 4 Conclusions | 8–9 | 约 0.4 页 | |
| Limitations | 9 | 约 330 词 | 范围边界 |

正文约 8 页，参考文献约 140 条，附录约 1.2 页（缩写表、数据集清单）。图 1 张，正文表 2 张，没有公式。**没有独立的 Related Work 节**（全文本身就是相关工作），排除哪些工作则写在 Limitations 里。

- **Abstract 逻辑**：6 句，约 140 词，“大 → 中 → 小”的漏斗：foundation models → SFM+LLM → 聚焦 ST → 提出统一视角 → "not only organize … but also show how diverse settings and evaluation approaches hinder the identification of the best-performing solution" → 建议。"not only … but also" 这个句式把一个负面发现（无法比较）升格成了贡献。

- **Introduction**：4 段，约 490 词。
  - P1：范式转移，三句话，句句有引用。
  - P2：用 "on the one hand … on the other" 讲 SFM 与 LLM 各自的分工。
  - P3：先肯定（"have the merit of demonstrating the viability"），再转折（"methodological inconsistencies hinder a fair comparison"），最后 "For this reason, we provide …"。
  - P4："At its core, this paper addresses two key questions"，两个加粗问句同时充当路线图和贡献列表。

  Fig 1 画的是 5 个 building blocks 的抽象图，作为全文的概念坐标系。

- **核心论证章节**：
  - 2.1 每个 block 一段，模板固定为：功能定义 → 看表 1 的现状（"there is no consensus"）→ 已有对比及其适用条件 → 收尾 gap 句（"This calls for a dedicated contrastive evaluation"）。
  - 2.2 大量使用计数（"5 out of 9"），并点出混杂因素（"may be partially attributed to domain adaptation"）。
  - 3 讲 4 个盲点，每个都按"问题 → 为什么重要 → 具体建议（点名数据集或指标）→ 预先回应反驳（"Notice that, by advocating …, we do not imply …"）"展开，其中包括批评 BLEU 对 LLM 意译的惩罚、建议报告 COMET，以及与 simultaneous/效率相关的比较。

- **证据组织**：证据全部来自对 9 篇论文的编码，汇总在两张大表里。正文用三类证据：计数、引用原文、指出某个结论成立的边界条件。措辞克制，常用 "it is unclear whether"、"cannot be taken for granted"。

- **Conclusion / Limitations**：Conclusion 两段，没有新内容。Limitations 分 4 块写范围边界，每块都是“没做 X，因为 Y；X 由某某工作覆盖或值得专门研究”，把局限写成了有理由的取舍。

- **可借鉴到 MIST 的写法**
  1. **用两个问句搭 intro 骨架**：MIST 的标题本身就是两问。intro 末尾可以写 "At its core, MIST addresses two questions: **Who said what?**（§3.2）**When is it heard?**（§3.3–3.5）"，比 bullet 列表更好记。
  2. **先肯定、再转折、最后 "For this reason"** 的 gap 句式。
  3. **能力矩阵表**：列出代表系统（SeamlessStreaming、Hibiki、StreamSpeech、DiariST、X-Translator、STAC-ST），列为 multi-talker / overlap / simultaneous / speech output / own voice / listener-side delay。MIST 是唯一全部打勾的一行，再配一句计数（"none of the k systems …"）。
  4. 用一张抽象图把各个竞争者放进同一个坐标系，例如 diarize → translate → schedule → synthesize 四个块。
  5. **按它批评 BLEU 的方式论证新指标**：先指出盲区，再给出机制性理由，最后点名先例（cpWER/tcpWER）。
  6. **预先回应反驳**："Note that we do not claim … rather …"。
  7. **主动写出混杂因素**（例如 diarizer 在 AMI/AliMeeting 训练集上训练过，MIST 的 Setup 已经写了）。
  8. **Limitations 写成有理由的范围边界**。
