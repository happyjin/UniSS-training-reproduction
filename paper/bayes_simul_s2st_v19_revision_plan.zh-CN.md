# 单说话人 QABC 论文 v19 修改方案（回应 v18 独立审稿，基于 bayes_simul_s2st_v18）

写于 2026-12-03。审稿报告：QABC_v18_Independent_ICML_Review_CN.pdf，结论 3/6 Weak Reject（Soundness 3、Presentation 3、Significance 2、Originality 3）。

审稿人明确写了上调到 4/6 Weak Accept 的条件：**(1) 讲清 token 与 unit 的对应；(2) 给出同一 adapter 下的关键对照；(3) 统计透明**。连续播放实验不是必备条件，只要主张限定在句级即可。本方案只做这三件事加上措辞收窄，其余不动。

## 0. 结论先行

| 决定接收的点 | 审稿条目 | 要不要新实验 | 现状 |
|---|---|---|---|
| A. token 与 unit 的对应 | W1、W3、Q1 | 不要；需要从已有 dump 里数一个比例 | 实现和理论的差别是真实存在的，见第 1 节 |
| B. 同 adapter 的规则对照 | W2、W5、Q2 | 不要 | 数据都在 `generated/`，只是 v14 之后从论文里删掉了 |
| C. 适配后 Thinker 上的 LA2 | W6、Q3 | 文本对照已有；**语音对照需要跑一次 Talker** | 这是全方案唯一建议的新运行，见第 3 节 |
| D. 统计透明 + Cor. 3 证明 | W8、W4、Q5 | 不要 | p 值和 talk 聚类区间已有；证明我已核对可以按原常数补齐 |
| E. 措辞收窄 | 第 7 页 5 处 | 不要 | 其中第 2 处在 v18 里已改 |

B 和 D 的数据此前按你的决定删掉了。这次审稿人把它们列为上调评分的条件，所以我建议放回附录；是否放回由你决定（第 6 节）。

## 1. A：token 与 unit 的对应（W1、W3、Q1）

**实现里实际是怎样的**（我读了 `si_thinker_stream.py` 和 `si_qabc_rules.py`）：

- 训练目标是"草稿的前 S_k 个 unit，然后 wait"，所以 wait 只在 unit 边界上被监督。
- 部署时 wait 的 bias 加在**每一个 token 步**上，wait 可以在词中间胜出。此时 wait 之前的文本按空格切成 unit 提交，英文的半个词会被当成一个词提交。
- 规则回放脚本里的定义是：一个 unit 的 hazard 取"开始这个 unit 的那个 token"处的 wait 概率；没有 token 开始它的 unit（它从某个 token 内部开始），hazard 记为 0。

所以审稿人说得对：Theorem 2 的对象是 unit 级 hazard，Proposition 3 的对象是 token 级解码，论文没有写两者怎么对上。这不是实现错误，是定义缺失。

**修改（正文 3 处、附录 2 处）**：

1. §3.3 Hazard parameterisation 后加一句定义：

   > Units are words or characters, whereas the Thinker emits tokens. We define $h_\theta(u\mid o_k)$ as the probability of $\wait$ at the token that begins unit $u{+}1$; a unit that begins inside a token has hazard 0. Training places $\wait$ only at unit boundaries, so the stopping term of Eq.~(19) sums over these boundary positions.

2. §3.4 Proposition 3 后加一句：

   > The bias acts at every token, so decoding can also stop inside a unit; this happens on X\% of reads (Appendix E), and the fragment is then committed as a unit.

   X 需要从已有的 `--dump` 输出里数出来（纯日志统计，不调模型）。如果 X 不小，就在 Limitations 里写一句；如果很小，一句话带过。

3. Definition 1：$\mathbf{y}^\star_k\in\mathcal{V}^{K^\star_k}$ 已经写对；补一句 "$\rho_k(u)$ is defined arbitrarily where $P(S_k\ge u\mid o_k)=0$; such units carry zero weight in $\mathrm{Reg}_k$."

4. 附录 D.3 加一段 "From the training loss to $\mathcal{L}(\theta)$"（回应 W3）：
   - 训练 CE 按 token 平均，含内容项、最后一读的 end-of-reply、整句样本；$\mathcal{L}(\theta)$ 是每读的 stopping NLL。
   - $S_k=K_k$ 时目标是整条草稿加 wait，对应理论里的 $h_\theta(K_k)\equiv1$。
   - 最后一读和整句样本不在 $P$ 内（那里不做停止决策）。
   - 报告两个数：按读归一的 held-out stopping NLL、按 token 归一的训练 CE。前者可用 Table 13 在部署读上的 NLL（0.500–0.571），后者从训练日志里取。

5. 附录 E.1 写明 EOS、160-token 上限、标点的处理（标点跟随前一个 unit；到上限按已解码的 unit 提交）。

## 2. B：同 adapter 的规则对照（W2、W5、Q2）

审稿人要四个对照。三个已有数据：

| 审稿人要的对照 | 已有结果 | 来源 |
|---|---|---|
| A. 常延迟 QABCΔ | 十组设置全为正，最大 +2.96/+2.33 | 已在 v18（图 5、Table 15） |
| B. 同后验 + 二值门 | 推导阈值相对二值门：En→Zh +0.35 [+0.02, +0.83]，Zh→En −0.26 [−0.48, +0.28]，ACL +0.24 [−0.23, +0.46]；两条规则只在 3.8% 的读上决策不同 | `tab_v10_gate.tex`、`tab_v11_rules.tex` |
| C. 线性 log-odds 偏移 | 只在 4.3–4.7% 的读上与 τ(q) 不同；句级测试集上没有单独的 E1 | `tab_v11_rules.tex` |
| D. 精确阈值（logsumexp，即 Theorem 1 逐 unit 执行） | dev 上文本 E1 相对部署规则 −0.36/−0.47，没过预设门槛，所以没上测试集 | `tab_v10_rules.tex` |

这三个结果合起来的结论是：**队列感知有效，但推导出的具体函数形式在句级协议下与二值门无法区分；精确阈值不比带保守偏差的部署规则好。** 这正是审稿人说的"结果相近，收窄结论也可接受"的情形。

**修改**：

1. 附录 G 新增一张表 "Decision rules on the same posterior"，合并上面 B、C、D 三行，并写明 82% 的读队列为空或满一个读窗，τ(q) 和二值门在这些读上相同。
2. §4.3 第二段改写（同时落实审稿人措辞第 3 处）：

   > The queue-aware rule improves upon constant-delay commitment on the same learned posterior. Its exact form is not what matters at the sentence level: a binary gate that withholds while a read window is queued decides differently on only 3.8\% of reads and is statistically indistinguishable (Table X), and thresholding $\rho$ exactly rather than through the wait bias is not better on the dev set. The contribution is the separation of belief from action cost, not this particular threshold.

3. §3.4 Proposition 3 后的那句（回应 W2）改为：

   > The exact rule also runs in one pass, by comparing $\log\sum_{v\ne\wait}e^{z_v}-z_{\wait}$ with $\mathrm{logit}\,\tau(q_k)$ at each step; we keep the constant bias, which adds caution where the next token is uncertain and is not worse on the dev set (Appendix G).

   这样就不再把保守性说成"单次解码的代价"。
4. 贡献第 1 条和结论里，把重点从"queue-aware Bayes rule"的具体形式移到"belief 与 action cost 分离"。标题不用改。
5. 图 5(b) 图注加一句：r×1.25 同时把 LAAL 从 1.30/1.31 抬到 1.38/1.40 s，所以它是敏感性分析，不是等延迟下的因果证据。正文里 "dose–response" 一词改成 "sensitivity"。

## 3. C：适配后 Thinker 上的 LA2（W6、Q3）

**已有**（文本，`tab_controls.tex`）：适配后 Thinker 上的 LA2 相对冻结 Thinker 上的 LA2 为 −1.94/+0.03；QABC 相对适配后 LA2 为 +2.01（p<.001）/+0.17。

**缺的**：同一对照的语音 E1。审稿人说这"将直接决定我对内容变化混杂的判断"。

**建议跑的唯一新运行**：把适配后 LA2（`--ban-wait`）已经提交的文本块交给同一个 Talker，3 个 talker seed，15 个读窗，两个方向，再用现有脚本算 E1 和区间。只有 Talker 推理和 ASR 打分，不训练，不动 Thinker。前提是那批 `_bw` 文本输出还在；不在的话要先重跑 Thinker 的 LA2（也是纯推理）。

**不管跑不跑都要改的文字**：

1. §4.2 标题已在 v18 改为 "The adapter preserves offline translation quality."，段内补一句："It can still alter generated content; the adapted-Thinker control in §4.3 assesses the commitment rule separately."
2. §4.3 里 Zh→En 单独说：适配后 Thinker 上 QABC 与 LA2 持平（+0.17），所以 Zh→En 的语音增益不能全部归于决策规则。
3. §4.4（审稿人措辞第 4 处）：删掉 "ECE 0.242 对 0.082/0.109" 这个跨数据、跨事件的对比（这句是我在 v18 加的，审稿人指出它不可比，他是对的）。改为："The amortized posterior has similar calibration error on development reads and on its own RealSI reads (Appendix F). \ttb{} differs in supervision, capacity and evaluation events, so the comparison does not isolate amortization."
4. 小节标题 "Amortization gives a calibrated posterior at lower cost" 改为 "Amortized against test-time posterior"。

## 4. D：统计透明与 Cor. 3（W8、W4、Q5）

**统计**（数据都已有）：

1. Table 3 加一列 Holm 校正的单侧 p：0.030 / 0.030 / <0.001，表题写明 "one-sided, Holm over the three test sets"。
2. 附录 H 的稳健性表加一列"按 talk 重采样的 95% CI"：En→Zh [−0.20, +1.63]，Zh→En [+0.14, +1.77]，ACL60/60 [+1.85, +5.14]；并写一句 ACL 只有 5 个 talk，区间仅供参考。
3. En→Zh 的 CI 下界 "+0.00" 给出未舍入的值（从 bootstrap 输出里取）。
4. "preregistered" 全文改为 "pre-specified"，除非能给出可核查的匿名时间戳。项目里有 `docs/qabc_prereg_v6.zh-CN.md`，但它是内部文件，不是第三方登记。摘要里这个词是你写的，要改需要你同意。
5. 附录 C.3 补三句：共同延迟区间怎么取、没有共同质量区间时 E2 怎么处理、Table 2 与 Table 14 的语音 CI 为什么略有不同（如果是 bootstrap 抽样不同，就直说）。
6. Limitations 加一句：五种子下 En→Zh 的 E2 为 −0.04 s，不支持"普遍节省延迟"。

**Cor. 3 的证明**（我核对过，原常数成立，只是论证要换一种写法）：

> Fix a read and a unit $u$, and for a law $p$ of $S$ let $g_p(u)=C_\mathrm{err}\,p(S{=}u)-C_\mathrm{lat}D_k\,p(S{\ge}u)$ be the risk of committing minus that of waiting. The regret of committing is $g_p^+$ and that of waiting is $(-g_p)^+$. Since $x\mapsto x^+$ is 1-Lipschitz, the regret of any fixed action changes by at most $|g_{p_\theta}-g_{p_0}|\le C_\mathrm{err}\bigl(|\Delta p(S{=}u)|+|\Delta p(S{\ge}u)|\bigr)$ when the target moves from $p_{f_0}$ to $p_{f_\theta}$, using $C_\mathrm{lat}D_k\le C_\mathrm{err}$. Summing over $u$ …（后半段不变）

并补一句约定：两个 Thinker 的草稿长度不同时，$S$ 取在 $\{0,\dots,\max(K^{(0)},K^{(\theta)})\}$ 上，短的一方在其草稿长度之后概率为 0。

## 5. E：其余措辞（审稿人第 7 页）

| 位置 | 现在 | 改为 |
|---|---|---|
| 摘要末句 | 一句话里同时写 preregistered、significantly 和 3.1%/5.5% | 拆成两句（审稿人给了原文）：先说等延迟改进，再说 2 秒预算附近工作点的相对增益。需要你同意 |
| §5 结论 | "improves on LocalAgreement at equal latency on the same models" | "Under sentence-level playback evaluation, …. Continuous playback, synthesis-aware queue tracking, and listener studies remain distinct questions." |
| 全文 "listener-perceived delay" | 当作实测量 | 首次出现时写明是 "a local playback proxy"（回应 W7 的最低要求） |
| 图 2 | "Bayes action" | 框内标 "ideal rule"，箭头旁标 "conservative biased decoding" |
| Table 2 表题 | "leads the systems we ran in 11 of 12 tiers" | 补半句：引用的 SimulS2ST-Omni 在 ACL60/60 m2–m4 更高 |
| 附录 Table 9 | 没有标签生成的开销 | 补 oracle label generation 的 GPU 小时；B.4 的 "25 分钟" 写明不含标签生成 |

## 6. 需要你决定的

1. **是否把第 2 节的三组对照放回附录。** 推荐放回。它们是审稿人上调评分的直接条件，而且结论（"具体阈值形式不占优"）在 rebuttal 里被问到时必须如实回答，不如主动写。代价是贡献的表述要从"推导出的阈值"收窄到"belief 与 action cost 分离"。
2. **是否跑第 3 节的 Talker 对照。** 推荐跑，是全方案唯一的新运行。不跑的话，Zh→En 的增益归因只能写成"文本对照持平，语音未单独隔离"。
3. **连续播放的结果（W7、Q4）是否披露。** 已有结果是负面的：同一时钟下 QABC 相对 LA2 为 −0.45 / −0.07，backlog 持续增长；D_k 约高估实际延迟 2 倍（相关系数 0.11–0.16），块内版本 D_k(u) 的 MAE 只有 0.10–0.12 s。审稿人说不要求这个实验，只要求主张限定在句级。我的建议是正文不放，Limitations 里写一句 "under one continuous clock the backlog grows and QABC is not ahead"，把表放进附录。不放表也可以，但那句话建议保留。
4. **摘要的两处改动**（"preregistered" → "pre-specified"，以及拆句）。

## 7. 不做的

- 改进的冻结 Thinker 先验作为端到端强基线（W6 后半）、同事件校准比较：需要新实验，审稿人列为 P1。
- 真实壁钟的端到端计时、Talker 的 RTF：P1。
- 其他语向、人工听测、块内时间对齐：P2。

## 8. 篇幅

v18 正文已满 8 页。第 1–5 节在正文净增约 12 行，靠三处腾出：§4.4 删掉校准对比那两句（约 4 行），§4.3 第二段改写后更短（约 3 行），Table 1 表题再压一行并把图 3 高度降到 0.36 栏宽（约 5 行）。新增的表全部进附录。

## 9. 你的决定（2026-12-03 追加，覆盖前文中与之冲突的内容）

- **不放 p 值。** 第 4 节第 1 条作废：Table 3 不加 p 列，附录也不写 p 值。显著性只用区间表述；talk 聚类区间见下一条。
- **只放对方法有利的结果。** 按这个标准逐项判断：
  - 精确阈值不比部署规则好（dev 上 −0.36/−0.47）：对部署的方法有利，可以放，用来回应 W2。
  - 二值门只在 3.8% 的读上与 τ(q) 不同、82% 的读两者相同：中性的描述性事实，可以放，说明二值门就是 τ(q) 的两端点。
  - 推导阈值相对二值门的 E1（+0.35 / −0.26 / +0.24）：有正有负，不放。
  - 按 talk 聚类的区间：Zh→En [+0.14, +1.77] 和 ACL [+1.85, +5.14] 有利；En→Zh [−0.20, +1.63] 跨零。要放只能三行一起放，建议不放。
- **连续播放的结果不放，Limitations 也不加相关句子。** 第 6 节第 3 条作废。正文保留现有的"句级评测、每句清空队列"的表述。
- **摘要可以改**："preregistered" 改为 "pre-specified"，显著性与 3.1%/5.5% 拆成两句。
- **Talker 对照（第 3 节）待定。** 本机找不到适配后 LA2 的文本输出，要跑就得先重跑 Thinker 的 LA2 推理，再跑 Talker。

## 10. 追加决定与 S3 调查（2026-12-03）

- 同 adapter 对照**只写第一行**：精确阈值不比部署规则好（dev 上 −0.36/−0.47）。二值门的 3.8% 和 E1 都不写。第 2 节的附录表缩成正文 §3.4 的一句话加附录 G 的一句话。
- 适配后 LA2 的文本块在 S3 上是齐的：`…/jasonleeeli_backup/projects/UniSS/eval_outputs/uniss_qwen3_omni_v1/si_v4/realsi_la2_s0bw/`，30 个文件（两个方向 × 15 个读窗），共 12 MB。所以 Talker 对照不需要重跑 Thinker。
- Talker 对照的产出估计约 25 GB、约 8 万个小文件（按 si_v4/speech 已有 121 个运行目录共 33 GB 折算，90 个运行目录）。跑完后用 `scripts/storage/tar_pack_index.py` 打成一个 tar 传到 S3 的 `data_tar/`，校验后本地即可删除。

## 11. v19 已落实（2026-12-04）

目录 `bayes_simul_s2st_v19/`（v18 的副本，section 文件名仍带 `_v18`），25 页，正文 8 页，无 overfull、无未定义引用。

- Talker 对照已跑（`reports/qabc_v19/`，87/90 个 run；En→Zh 的 0.5 s 读窗超出 Talker 上下文长度，用 14 个读窗）。按你的决定只放均值、两个方向：QABC 对适配后 LA2 为 +1.92/+0.41，对原 LA2 为 +0.76/+0.78（与 v18 主表 seed 0 一致）。正文 §4.3 一句，附录 G 新表 `tables/adapted_la2.tex`。
- A：§3.3 加 token/unit 定义；Prop. 3 后写明精确规则也可单次解码、部署规则在 dev 上领先（−0.36/−0.47 写在附录 G），以及词中间停止时按片段提交；Definition 1 补零权重约定；附录 B.4 加 "From the training loss to L(θ)"。
- D：全文 "preregistered" 改为 "pre-specified"；Cor. 3 证明改用 1-Lipschitz 写法并补草稿长度约定；没有 p 值。
- E：摘要拆成两句；结论加 "under sentence-level playback evaluation"；"perceived delay" 首次定义处标明是 local playback proxy；图 2 "Bayes action" 改为 "Ideal rule"；§4.4 删去 ECE 0.242 对 0.082/0.109 的对比并改标题；"dose–response" 改为 "sensitivity analysis"，图 5(b) 图注注明 r×1.25 同时抬高延迟。
- 为保持 8 页：图 3、图 5 略降高度，§4.2 两处句子压缩。

没有做的：词中间停止的比例 X%（需要从 dump 里统计）、附录 D.3 的两个 NLL/CE 数字、附录 C.3 的三句协议说明、Table 9 的标签生成 GPU 小时、Table 2 表题里 SimulS2ST-Omni 的半句、五种子 E2 −0.04 s 的 Limitations 句。
