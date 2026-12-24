# 论文写作 Skills（基于刘壮实验室开源的写作体系）

把普林斯顿刘壮（Zhuang Liu）实验室在 GitHub 组织 `zlab-princeton-internal` 下开源的写作与审查资料，
做成 Claude Code 可以自动调用的 5 个 skill。在本仓库根目录打开 Claude Code，说"帮我检查这篇论文的写作"
"画一张符合规范的图""给论文打分"等，就会自动触发对应的 skill。

## 上游仓库与对应的 skill

| 上游仓库 | 内容 | 许可证 | 对应 skill | 本地做法 |
|---|---|---|---|---|
| [writing-guide](https://github.com/zlab-princeton-internal/writing-guide) | 写作规则 G/S/L/F/LA/C/AP/P/LLM/SUB/CR/D | CC BY 4.0 | `paper-writing-guide` | 中英文原文放在 `references/`，加 `lint_paper.py` 自动检查 |
| [figure-guide](https://github.com/zlab-princeton-internal/figure-guide) | 字体、矢量图、配色、无竖线表格、图表布局 | CC BY 4.0 | `paper-figure-guide` | 中英文原文 + `check_figures.py` + matplotlib 样式 + 表格宏 + 图示模板 |
| [ai-paper-checking](https://github.com/zlab-princeton-internal/ai-paper-checking) | 给 Claude Code 的 6 阶段论文审查 prompt | MIT | `paper-check` | 原 prompt 原样放在 `references/`，SKILL.md 把流程接到本地规则和脚本上 |
| [paper-rating](https://github.com/zlab-princeton-internal/paper-rating) | 与 10 篇标杆论文对比打分（总分 + 7 个维度） | **无许可证** | `paper-rating` | 不复制原文，按同样流程用自己的话重写；加了盲评和"每次打分都用全新评审" |
| writing-guide 的 SUB/CR/D 部分 | 投稿、开源代码、宣传 | CC BY 4.0 | `paper-release-kit` | `presubmit_check.py` + README、推文、博客、讲稿草稿 |
| [peer-review](https://github.com/zlab-princeton-internal/peer-review) | 两人两小时当面互审流程 | 无许可证 | 不做成 skill | 这是人和人之间的流程，按原文执行即可 |

## 每个 skill 做什么

- **paper-writing-guide**：先跑 `scripts/lint_paper.py main.tex`，机械检查缩写形式（L.8）、
  自夸用词（L.2）、AI 腔词汇（L.6）、啰嗦表达（L.1）、`e.g.,`（L.10）、破折号数量（F.2）、
  拼写一致性（F.1）、小数位数（F.6）、缩写首次出现（L.9）、`\citet`/`\citep` 和引用空格（C.5、C.8）、
  章节结构（S.8、S.9、S.12）、摘要和段落长度（S.2、S.3）、未定义引用（AP.4）、BibTeX
  重复、缺失、会议名、多余字段、arXiv 条目（C.2–C.9）。然后由模型通读全文，判断脚本查不了的内容：
  贡献是否 2–3 句话讲清（G.2）、引言是否有冲突（G.3）、是否过度声称（G.5）等。
  默认只给修改建议、不直接改稿（遵循指南 LLM.1），用户明确要求时才动手改。
- **paper-figure-guide**：`scripts/check_figures.py` 检查 PDF 图里嵌入的字体（衬线体、Type 3 字体）、
  位图格式的曲线图、TikZ 没设无衬线字体、表格竖线、整行加粗、图注过短、图表未被引用、表格扎堆；
  `assets/paper_plot_style.py` 一行代码套用 Arial、横向画幅、整数刻度、虚线网格、推荐配色、矢量 PDF；
  `assets/table_macros.tex` 是 MAE 的表格宏；`assets/diagram_template.html` 是干净的图示模板。
- **paper-check**：完整的 6 阶段审查。准备 → Python 检查（先跑上面两个脚本，再补写本论文专用脚本）→
  按每批最多 5 条规则并行调用子代理 → 每个章节一个子代理做审稿人式评审 → 并行上网核实每条参考文献 →
  中英文报告。结果写在论文目录下的 `paper_check/`，上传 arXiv 前记得删除。会启动很多子代理，消耗较大。
- **paper-rating**：`scripts/prepare_rating.py` 下载 10 篇标杆论文，和你的 PDF 一起随机改名为
  `paper_A…K`，对照表单独存放；由没有任何对话历史的新子代理打分（总分、标题、摘要、Figure 1、
  图表、引言、方法、实验）；`scripts/unblind.py` 揭盲，并计算与同类型论文（方法、实证、benchmark）
  平均分的差距。只评写作与呈现，不评创新性。同一会话里改稿后不能再打分。
- **paper-release-kit**：`scripts/presubmit_check.py main.tex --abstract` 检查遗留批注、`%` 注释、
  项目里没用到的文件，并把摘要转成纯文本，方便贴到 OpenReview 或 arXiv；另外起草代码仓库 README、
  X 推文串、LinkedIn、博客、5 分钟讲稿大纲，按指南要求不夸大。

所有脚本只用 Python 标准库（`paper_plot_style.py` 需要 matplotlib），不联网
（`prepare_rating.py` 需要从 arXiv 下载论文）。

## 用法示例

```text
在仓库根目录：claude
> 用 paper-writing-guide 检查 paper/gstar_si_v22 的写作，只给建议
> 按图表规范检查 paper/gstar_si_v22 的所有图和表
> 对 paper/gstar_si_v22 做完整的 paper-check
> 用 paper-rating 给 paper/gstar_si_v22/main.pdf 打分，类型是 method
> 投稿前检查一下，并把摘要转成纯文本
```

也可以直接跑脚本：

```bash
python3 .claude/skills/paper-writing-guide/scripts/lint_paper.py paper/<proj>/main.tex
python3 .claude/skills/paper-figure-guide/scripts/check_figures.py paper/<proj>/main.tex
python3 .claude/skills/paper-release-kit/scripts/presubmit_check.py paper/<proj>/main.tex --abstract
```

想在所有项目里都能用，把这 5 个文件夹复制到 `~/.claude/skills/`。

## 更新上游

上游指南还在更新。`references/` 里每个文件开头都注明了来源 commit。更新时重新下载
`README.md` / `README_CN.md` / `PROMPT*.md`，替换正文并保留文件头，再用 `git diff` 看规则编号是否有变化；
如果有，同步修改 SKILL.md 和脚本里引用的规则编号。

## 许可与署名

- writing-guide、figure-guide：© Zhuang Liu，CC BY 4.0（全文见 `LICENSE-zlab-guides-CC-BY-4.0.txt`）。
  `references/` 中为原文，只加了来源说明；脚本和 SKILL.md 是在原文基础上的改编。
  `paper-figure-guide/assets/diagram_template.html` 与 `table_macros.tex` 改编自 figure-guide 的示例。
- ai-paper-checking：© 2025 Zhuang Liu，MIT（见 `paper-check/references/LICENSE-ai-paper-checking-MIT.txt`）。
- paper-rating、peer-review：上游没有许可证，本目录不包含其原文，只链接原仓库，并引用标杆论文的标题和 arXiv 编号。
