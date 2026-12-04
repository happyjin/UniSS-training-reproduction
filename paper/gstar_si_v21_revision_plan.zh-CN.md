# MIST v21 修改方案（针对 v20 模拟审稿意见）

日期：2026-12-03。输入：`MIST_v20_ACL_Independent_Review_CN.pdf`（Weak Reject 3/5，置信度 4/5）、`paper/gstar_si_v20/`、
`paper/gstar_si_v17_crf_evidence_and_negatives.zh-CN.md`、`reports/mist_w3po_v1/v11_p01_factorial_results.zh-CN.md`、
`reports/mist_w3po_v1/talker_crf_results_v2/v3.zh-CN.md`、`eval_outputs/mist_w3po_v1/joint/v11f_analysis/factorial_test_v1.json`。

本文件只是方案：没有跑新实验，也没有改 v20 的 LaTeX。

---

## 1. 结论先行

1. 审稿人最重的两条意见（W1 CRF 的因果证据、W2 计算时间）都成立，而且都不是改措辞能解决的。
2. **CRF 的贡献确实偏弱，审稿人的判断基本正确。** 播放层整体的收益很扎实（EndOffset −16–29%），但其中属于"训练过的 Talker"的只有 17–26%，
   属于"CRF 的未来代价（backward message）"的部分目前**没有任何实验能证明**；已有的两个对照都显示它很小。
3. 前两项缺的证据（质量–延迟曲线、CRF 贡献的对照）**都可以补**：候选、行文件、训练和评测脚本都在本机，8 张卡空闲。
   估计 2–3 天（估计值，未实测解码时间）。
4. v21 的标题和第二条贡献怎么写，取决于对照实验的结果。方案里给了两个分支。
5. 更正：我在 `gstar_si_v20_figures_and_experiments.zh-CN.md` 里写"R3 − R2 没有单独的显著性检验"是错的，
   v11 的析因分析里已经有（见 §3.1），该文件已改。

---

## 2. 审稿意见按重要性排序

| 优先级 | 审稿意见 | 是否成立 | 能否只改文字 | v21 的处理 |
|---|---|---|---|---|
| **P0** | **W1**：标题和贡献是 playback-queue CRF，但没有实验隔离"未来代价"；增益可能只是 best-of-N 蒸馏或语速规则 | 成立 | 不能 | 新对照实验 E-A（§4.1）；结果决定分支 A / B（§5） |
| **P0** | **W2**：延迟不含计算；系统不实时（Thinker 0.65–1.20 s / s） | 成立 | 部分 | 把已有的墙钟回放写进正文；补 B 的同条件回放 E-C（§4.3）；收紧"simultaneous"的说法 |
| P1 | 没有质量–延迟曲线，只有一个工作点 | 成立 | 不能 | 新实验 E-B（§4.2），图放正文 |
| P1 | **W4**：AliMeeting 上重叠收益很小（9.18 vs 8.55），全部单元还低 1.2 | 成立 | 能 | 摘要、贡献 1、4.4 节的说法限定到 AMI；AliMeeting 写成"召回升、精度降" |
| P1 | **W3**：没有人工听测 | 成立 | 不能（要人） | 需要你决定是否做小规模听测（§6）；不做就保留在 Limitations 并删掉正文里所有"listener"体验类的措辞 |
| P2 | **W5**：指标是 cpWER / tcpWER 的改写，不算新指标；基线是零样本、条件不等 | 成立 | 能 | 贡献 3 改成"评测协议"；表 1 标注零样本和输入条件 |
| P2 | 措辞（"first"、"entire reduction"、"removes more"） | 成立 | 能 | §5.3 的逐句清单 |

---

## 3. CRF 的贡献到底有多大（已有证据核对）

### 3.1 四个已有对照（测试集除非注明；同一文本；两个 TTS 种子；配对 sign-flip）

顺序：AMI Zh→En / AMI En→Zh / AliMeeting。

| 对照 | 它回答的问题 | tcpASR-BLEU 差 | EndOffset 差 (s) | 判断 |
|---|---|---|---|---|
| ① R3 − R2：PA Talker vs **未微调的基础 Talker**，同一语速规则，单样本 | 训练有没有用 | **+0.29\*\*** / +0.02 n.s. / **+0.33\*\*** | **−0.18 / −0.15 / −0.22**（均 p<0.001） | 显著，但对照是没训练的模型 |
| ② R5 − R3a：两边都 best-of-two | 去掉候选选择后还剩多少 | +0.07 n.s. / −0.03 n.s. / **+0.27\*\*\*** | −0.18 / −0.14 / −0.22（\*\*\*） | 质量增益只剩 AliMeeting |
| ③ R5 − R3′：基础 Talker + 在 dev 上调到同样语速的规则（预登记的主对照） | 一个调过的规则能不能替代 | +0.11 n.s. / +0.05 n.s. / **+0.23\*\*** | **−0.06\*\*\* / −0.03\*\*\* / −0.00 n.s.** | Holm 校正后只有 AliMeeting 的质量显著；延迟优势基本消失 |
| ④ PA − BoN（λ=0，无格，只按质量加权）；**dev，仅 Zh→En，旧文本** | 格有没有用 | +0.14 n.s.（P(≤0)=0.91 的反向表述） | −0.10；每流 LAAL −0.02；单通道 LAAL −0.44 | 每流设定下不显著；只在单通道（长积压）下有差别 |

预登记时写下的结论原文（`v11_p01_factorial_results`）："播放层的收益主要来自积压相关的语速规则和候选选择；语速匹配后，学到的 Talker 只在 AliMeeting 上有显著增益"。
`talker_crf_results_v2` 的登记结论："PL-EM 在每条流设定下的收益可由 best-of-N 蒸馏解释"。

### 3.2 占比

EndOffset 总下降（R0 → R4）：0.95 / 0.57 / 1.34 s。其中：

- 语速规则（R2 − R1）：0.69 / 0.40 / 0.94 s，约 **70–73%**；
- PA Talker（R3 − R2）：0.18 / 0.15 / 0.23 s，约 **17–26%**；
- 其中能归到"CRF 未来代价"的：上界约 0.10 s（④，dev），下界 0（③）。

### 3.3 判断

- **强的部分**：诊断（62–72% 的延迟在文本提交之后）、播放层整体、PA Talker 相对未训练 Talker 的延迟下降（显著、三个集合一致）。
- **弱的部分**：论文现在的句子"as expected if the backward messages favour shorter renderings where later blocks would wait"没有证据。
  ① 混了三件事：任何微调、朝短候选偏、未来代价。③ 和 ④ 把前两件拿掉后，剩下的很小。
- **还没做的关键对照**：β≡1 的"局部代价"后验（同一预算、同一平均时长，只是不看后面的块）。没有它，既不能说 CRF 有用，也不能说没用。
- 一个对 CRF 有利但目前没写的事实：格上的 Viterbi **选择**本身很有效（dev 预检，单通道 LAAL 7.80 → 5.48 s，`talker_crf_results_v3` §2）；
  问题在于蒸馏进 Talker 后留下多少。这说明 E-A 里要同时报"oracle 选择"和"蒸馏后"两层。

---

## 4. 新实验

共同规则：先写预登记（假设、主指标、检验、分支）再跑；所有设计选择只用 dev；测试集（AMI test、AliMeeting）每个变体只跑一次，全部报告；
AliMeeting 不参与任何调参。延迟类改动的门槛：tcpASR-BLEU 不低于当前 MIST。

### 4.1 E-A：CRF 未来代价的因果对照（回应 W1，最重要）

同一批候选（19077 块 × 8 候选）、同一基础 Talker、同样 1200 步、同一积压 token、同一语速规则、同一推理设置，只换训练目标：

| 变体 | 训练目标 | 隔离的因素 | 现状 |
|---|---|---|---|
| PA-full | CRF 后验，α·β，预算 b | 完整方法 | 已有（`rows/plem.pt`，Zh→En；En→Zh 另有） |
| **PA-local** | 同样的势函数，但 β≡1（每块只为自己的时长 / 自己的等待付费）；λ 重新二分到**同一预算 b** | **未来代价** | 需新增 `talker_rows --mode plem --no-backward`（改 `playback_lattice.py` 的后向消息，约几十行） |
| BoN | λ=0，只按质量加权 | 延迟项整体 | Zh→En 已有（`rows/bon.pt`、`talker_bon_20261111T062620Z`）；En→Zh 要补 |
| Shortest（可选） | 总选最短且 f 过阈值的候选 | 最朴素的规则蒸馏 | 新增，简单 |

- 种子：每个变体 3 个训练种子 × 2 个方向；测试解码 2 个 TTS 种子。
- 评测：R3 设定（单样本）和 R4 设定（best of two）各一遍。
- 主指标：PA-full − PA-local 的 EndOffset 和 tcpASR-BLEU，配对 sign-flip，Holm 校正。
- 分层：按块到达时的积压分 3 层（0、0–2 s、>2 s）报 EndOffset；另报单通道（全会议一条队列）LAAL，④ 里差别出现在这里。
- **零成本的预检（先做，CPU）**：比较 PA-full 与 PA-local 两种后验的 TV 距离、按积压分层的 E_q[时长]。
  如果两种后验几乎一样（TV < 0.05），实验不必跑，直接走分支 B。已知 PA-full 与 BoN 的 TV 是 0.172。
- 成本（估计）：训练 4 变体 × 3 种子 × 2 方向 = 24 次，每次约 23 分钟 / 4 卡，8 卡并行两路约 5 小时；测试解码和 ASR 打分未实测，估 1–1.5 天。

### 4.2 E-B：质量–延迟曲线（回应"只有一个工作点"）

- 纯推理扫描：语速规则的 κ_h、τ_0 取 5 档，分别作用在 B+rate（R2）和 MIST 上，三个测试集。不需要训练。
- 预算扫描：b ∈ {A′−0.1, −0.3（现用）, −0.5}，各重训一个 PA Talker（每个约 23 分钟）。
- 画法：x = EndOffset（另一版 x = 语音 LAAL），y = tcpASR-BLEU；每个系统一条线，公开系统是单点。
  替换附录里的 `generated/v20/fig_tradeoff.tex`，移到正文。
- 判读：如果 MIST 的曲线整体在 B+rate 的左上，"PA Talker 移动了前沿"就成立，这比单点的 0.15–0.23 s 更有说服力；
  如果两条线重合，就是 ③ 的结论，必须照实写。
- 成本（估计）：约 1 天。

### 4.3 E-C：计算时间（回应 W2）

- 已有数据（`v11_p11`）：Thinker 0.65 / 0.80 / 1.20 s 每秒音频，PA Talker 0.18 / 0.26 / 0.31；
  计入计算后，块结束时间的中位数推迟 3.4 / 2.9 / 52.8 s。AliMeeting 上 RTF > 1，延迟发散。
- 要补的：对 B 用同一份计算时间轨迹做同样的回放（CPU，纯重放）。B 和 MIST 共用 Thinker，
  所以要看的是"计入计算后播放层的差值还在不在"。预期在 AMI 上保留，AliMeeting 上两者都发散。
- 不在 v21 范围内（工程量大，单列）：前缀 KV 缓存 / 流式编码把 Thinker 降到 RTF < 1。
  如果要投主会且审稿人坚持，这是唯一能真正消掉 W2 的办法；需要你决定。

---

## 5. LaTeX 修改方案（基于 `paper/gstar_si_v20/`，复制为 `paper/gstar_si_v21/`）

### 5.1 不依赖新实验、现在就能改的

| 文件 | 修改 |
|---|---|
| `generated/v21/tab_ablation.tex` | 改成 2×2：{基础 Talker, PA Talker} × {单样本, best of two}，加入 R3a（20.28 / 32.26 / 17.81；EndOffset 3.30 / 3.04 / 3.44）和 R3′（语速匹配规则）；每个差值标显著性。注意 En→Zh 上 R3a 32.26 高于 MIST 32.23，照实保留 |
| `sections/results.tex` §消融 | 段首句改为"语速规则贡献约 70% 的延迟下降；训练过的 Talker 再贡献 17–26%"。删掉"as expected if the backward messages…"。加一句：对语速匹配的规则，PA Talker 的延迟优势 ≤ 0.06 s，质量只在 AliMeeting 上显著（+0.23） |
| `sections/results.tex` §4.3 | "The entire reduction comes from the queue and the last block" 保留（这是分解的事实），但加一句归因属于播放层整体 |
| `sections/abstract.tex` | "so overlapping contributions are translated separately" 后加限定；结果句分开写 AMI 和 AliMeeting；加一句"latencies exclude computation; the implementation is not real time" |
| `sections/introduction.tex` | 贡献 1 的 "first" 限定为"据我们所知，且在输出语音这一条件下"；贡献 3 从"We introduce cpASR-BLEU and tcpASR-BLEU"改成"把 cpWER / tcpWER 的匹配搬到翻译语音上的评测协议" |
| `sections/setup.tex` | 表 1 的公开系统标"zero-shot，未在会议数据上训练"，注明输入条件（单通道混合）；LAAL 的单位（按块）写清 |
| `sections/results.tex` §4.4 | AliMeeting：写成"召回 +17 点，重叠单元 9.18 vs 8.55，全部单元 −1.2"，并明说重叠上的优势在 AliMeeting 上没有得到确认 |
| `sections/appendix_v21.tex` | 计算感知一段移一部分进正文（约 4 行 + 一个小表）；附录保留完整数字，含 52.8 s |
| `sections/conclusion.tex` Limitations | 加两条：CRF 相对简单对照的增益有限 / 未隔离（按 E-A 结果改写）；AliMeeting 上不实时 |

### 5.2 依赖新实验的

| 结果 | 修改 |
|---|---|
| E-A | 表 3 加 PA-local、BoN 两行（均值 ± 种子标准差）；正文一段，标题用发现句；附录放积压分层表和后验 TV 距离 |
| E-B | 新的正文图（单栏，pgfplots），替换附录的 trade-off 图；4.5 节引用 |
| E-C | 正文小表：B 与 MIST 的计算感知 EndOffset（AMI 两个方向给数，AliMeeting 标"发散"） |

版面：正文要多出约 0.35 栏（一张图 + 两行表 + 一段）。来源：图 3（延迟分解）缩成单栏窄图或并回表格；
4.2、4.6 节各压 3–4 行；指标效度一段移到附录只留两句。正文仍须 8 页，Limitations 从第 9 页开始。

### 5.3 两个分支（由 E-A 决定）

**分支 A：PA-full 显著优于 PA-local（至少在高积压层或 AliMeeting 上）。**
- 标题、贡献 2 保留；摘要里把 CRF 的句子落到具体数字（"比不看后续块的同预算目标再早 x s"）。
- 方法节不动；结果节新增"未来代价有用，而且集中在积压长的流上"一段。

**分支 B：PA-full 与 PA-local 无显著差别。**
- 标题去掉 CRF，改为突出两个问题和播放队列，例如
  "MIST: Who Said What and When It Is Heard in Simultaneous Meeting Interpretation"。
- 贡献 2 改成："指出播放队列是听者侧延迟的主要来源（62–72%），并给出一个积压感知的播放层（语速规则 + 带延迟预算的后验蒸馏）"。
- 方法 3.3：CRF 保留为"精确求解预算的方式"，篇幅减半，命题和证明留附录；明确写"训练时的未来代价没有带来可测的额外收益"，并给出对照表。
- 这个分支下论文的卖点是：任务、诊断、评测协议、一个诚实的消融。负结果写清楚比被审稿人指出来要好。

我的建议：先做 E-A 的 CPU 预检（半小时内可得），再决定是否跑完整的 E-A。按现有证据，分支 B 的可能性更大。

### 5.4 逐句措辞清单

| 现在 | 改成 |
|---|---|
| "the PA Talker removes more" | "the trained Talker removes a further 0.15–0.23 s relative to the untrained one" |
| "as expected if the backward messages … favour shorter renderings" | 删除；E-A 有结果后再写 |
| "both mechanisms contribute"（贡献 3） | "attribution and the playback layer both contribute" |
| "first SimulS2ST system to translate overlapping meeting speech…" | 加 "to our knowledge" 和 "into speech"，并在相关工作里与 DiariST、X-Translator 的差别保持一致 |
| "We introduce cpASR-BLEU and tcpASR-BLEU" | "We adapt cpWER / tcpWER matching to translated speech (cpASR-BLEU, tcpASR-BLEU)" |
| "what listeners hear" | "what is played"（没有听测时不用 listener 体验的说法） |

---

## 6. 需要你决定的事

1. 是否现在跑 E-A / E-B / E-C（8 张卡空闲；我建议跑，顺序：E-A 预检 → E-A → E-B → E-C）。
2. 分支 B 出现时，是否接受改标题。
3. 是否做小规模人工听测（W3）。我做不了招募；可以准备材料：20–30 个重叠片段，B vs MIST 配对，问"谁说了什么是否能分清"和偏好。
4. 是否投入工程把 Thinker 做到 RTF < 1（W2 的根本解法，不在 v21 内）。

## 7. 顺序

1. v21-a（约半天，纯文字）：§5.1 和 §5.4，2×2 消融表，计算感知进正文。
2. E-A 预检 → 预登记 → E-A、E-B、E-C（2–3 天，估计）。
3. v21-b：按分支 A / B 写入结果，调版面到 8 页，Overleaf 包。

---

## 附：2026-12-04 更新 —— "CRF 作为框架"的写法（取代上文分支 A/B 中关于 CRF 的部分）

依据：`reports/mist_w3po_v1/v21_rate_checks_results.zh-CN.md`、`v21_budget_sweep_results.zh-CN.md`。

**正文可写（有数据支持）**

1. 播放对齐（PA）把诊断出的排队延迟建模成一个线性链 CRF：状态是积压，势函数是可懂度加听到延迟。
2. **延迟预算是一个以秒计的旋钮，不需要在 dev 上调参**：四个预算点（drop 0.1–0.4 s），相邻 EndOffset 差 9 项中 8 项为负且 Holm 显著；
   Zh→En 两个测试集全范围单调，En→Zh 在 0.2–0.4 s 单调。新增一张小图或小表（预算 → EndOffset / tcpASR-BLEU）。
   措辞用"单调地控制"，不写"保证"：收紧 0.3 s，实测下降 0.10–0.15 s。
3. **把搜索蒸馏进 Talker**：PA 单样本对未训练 Talker 的规则单样本（R4 − R2）BLEU +0.29 / +0.33（Zh→En，p ≤ 0.002），EndOffset −0.18 / −0.22 / −0.15 s（p < 0.001）；
   Zh→En 上四个预算点的 EndOffset 都低于最快的固定偏移、BLEU 高约 0.3。测试时不跑 CRF、不需要打分器。
4. PA 单样本与"dev 调参规则 + 二选一"在 Zh→En 上质量持平、延迟不差，推理代价减半。

**放附录，中性措辞，不删**

- 积压规则与固定偏移在相同平均语速下 EndOffset、BLEU 基本相同（规则的收益来自平均语速）。正文把规则降为"简单的语速基线"，不再称为机制。
- R4 − R3p 在 En→Zh 上 BLEU −0.25（显著）；En→Zh 上 B02 / B04 的 BLEU 比 R4 低 0.33 / 0.42。
- 预算 En→Zh 0.1→0.2 一步不单调（+0.016 s，不显著）；每个预算一个训练种子。

**不能写**

- "未来代价带来因果增益"、"规则是 CRF 的一部分 / 由 CRF 推出"、"长积压块上的优势"、"CRF 下归因也变好"。

**LaTeX 改动**

- `abstract.tex` / `introduction.tex`：去掉 "sets each block's speaking rate from its queue's backlog" 作为机制的表述；
  PA 一句改为"在一个以秒计的延迟预算下求精确后验并作为 Talker 的训练目标；预算单调地控制听到延迟"。
- 贡献第二条：加"a latency budget in seconds that sets the operating point without tuning on development data"。
- 实验节：新增预算扫描小表；消融表里规则行标注"rate baseline"，固定偏移对照放附录。

## 附 2：2026-12-04 v22 结果后的更新

结果：`reports/mist_w3po_v1/v22_crf_evidence_results.zh-CN.md`。

- "一个势函数用在三处"改为**两处**：(1) 训练后验，(2) 以 CRF 状态（积压）为条件的 Talker。测试时选择未过 dev 质量门槛，不作为贡献，dev 表放附录。
- 正文新增一张图：EndOffset–BLEU 平面上固定加速曲线（F2–F10）与 PA 点（R4、B01–B04）及 BoN 点，Zh→En 两个测试集；En→Zh 放附录。
- 正文新增一行消融：BoN（势函数去掉延迟项）对 PA，EndOffset −0.085 / −0.128 s，BLEU 不变。
- 归因写法：BLEU 增益归可懂度项（BoN 也有），延迟增益归延迟项；不写"延迟项提高质量"。
- En→Zh 的 BoN 未训练，实验 3 只报 Zh→En，正文注明。
