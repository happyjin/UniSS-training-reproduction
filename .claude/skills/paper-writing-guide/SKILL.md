---
name: paper-writing-guide
description: Review, polish or draft the text of an ML research paper (LaTeX) by the Zhuang Liu Lab (Princeton) writing guide, rules G/S/L/F/LA/C/AP/SUB with IDs such as L.8 or C.5. Use when the user asks to check, polish, tighten or proofread a paper, abstract, introduction, related work, conclusion, captions or BibTeX, to remove AI-sounding wording, or to draft a section of a paper. For figures and tables use paper-figure-guide; for a full multi-phase audit use paper-check; for scoring against reference papers use paper-rating.
---

# Paper writing guide (Zhuang Liu Lab rules)

`SKILL_DIR` is the folder of this file. The full rules live in
`SKILL_DIR/references/writing-guide.md` (English) and `writing-guide.zh-CN.md` (Chinese),
vendored from github.com/zlab-princeton-internal/writing-guide (CC BY 4.0, by Zhuang Liu).
Read the English file in full before the first review in a session; quote rule IDs from it.

## Ground rules

- **Suggest, do not rewrite (LLM.1).** By default report findings with a proposed minimal
  revision and let the author decide. Edit the `.tex` only when the user explicitly asks for
  edits, and then change as little as possible, keep the author's voice, and never introduce
  dashes, bold, contractions or AI-sounding words while editing.
- Every finding carries a rule ID, a location (`file:line`), and a **searchable quote** of the
  exact text (line numbers shift as the paper is edited).
- Answer in the user's language; quote the paper in its own language.
- The guide itself says its rules may be broken with good reason. Flag, explain, do not insist.
- Never invent citations or results. If a fix needs a fact you do not have, ask.

## Review workflow

1. **Find the project.** Locate the `.tex` with `\begin{document}`, the `.bib` files, and the
   compiled PDF if present.
2. **Mechanical pass.** Run
   `python3 SKILL_DIR/scripts/lint_paper.py <main.tex>` (add `--json` for machine output,
   `--min warn` to hide heuristics). It follows `\input`, reads labels from `main.aux`, and
   checks contractions (L.8), self-praise words (L.2), AI-sounding words (L.6), wordiness (L.1),
   `e.g.,`/`i.e.,` (L.10), uncited "widely believed" claims (L.5), dash count (F.2), spelling
   consistency (F.1), number precision (F.6), first use of abbreviations (L.9), citation spacing
   and `\citet`/`\citep` misuse (C.5, C.8), subsubsections and lone subsections (S.12), related
   work placement and form (S.8, S.9), abstract and paragraph length (S.2, S.3), undefined refs
   (AP.4), and BibTeX duplicates, missing keys, venue names, extra fields, arXiv entries and
   citation order (C.2, C.3, C.6, C.7, C.9). Hints are heuristics: confirm each one by reading
   the text before reporting it.
3. **Judgement pass.** Read the full text (and the PDF, if there is one, for layout) and check
   what a script cannot:
   - G.1 written for readers; new terms only when necessary (most good papers coin one).
   - G.2 the main contribution is stated explicitly in 2-3 sentences in abstract and intro,
     and restated later.
   - G.3 the intro builds a real conflict (a shortfall, two goals in tension, or a belief the
     evidence contradicts) that the work resolves.
   - G.4 most experiments support the core claims, with the essential baselines.
   - G.5 no overclaiming; conditions added where needed.
   - S.1 one point per paragraph, summarisable in one short sentence; S.4 no method details in
     the intro; S.5 the core-contribution section is long and detailed enough; S.6 failure
     cases; S.7 limitations; S.10 the conclusion adds implications beyond the abstract;
     S.11 specific method/analysis section titles.
   - L.4 sentence rhythm, overuse of "which/that/and/-ing"; L.7 consistent present tense.
   - F.3 bold overuse; F.4 capitalisation after colons, dashes, list numbers, in table headers.
   - C.1 each citation is relevant and the most relevant; C.4 citation density.
   - AP.1-AP.8 appendix held to the same standard; LA.1-LA.4 layout only once content is final.
4. **Report.** Group by severity: must fix (clear rule violations, errors) / should fix /
   consider. One line per item: `rule | location | "quote" | problem | suggested revision`.
   End with the 3-5 highest-leverage changes (usually G.2, G.3, S.1, S.4 issues).
5. Suggest a second run in a fresh session or with another model (LLM.4): each run finds new
   problems.

## Drafting a section

When asked to draft or restructure (not just review):
- Abstract under ~18 single-column lines; state the conflict, the resolution and the key result.
- Intro: problem, conflict, the work as resolution, contributions in plain words; no method
  details. Related work before the conclusion by default, 2-4 `\paragraph{}` topics.
- Conclusion titled "Conclusion and Discussion", with implications and outlook.
- Present tense, no contractions, no "novel/critical/delve/underscore", at most a couple of
  dashes, `\citet` when the citation is the subject, `\citep` otherwise, `~\cite` spacing.
- Use `\newcommand{\method}{Name\xspace}` for the method name (P.3).
- Mark the draft as a draft and list the facts you assumed so the author can verify them.

## Useful LaTeX preamble (from the guide)

```latex
\usepackage{microtype}                         % fewer widow lines (LA.1)
\usepackage{xspace}\newcommand{\method}{MethodName\xspace}
\usepackage{xcolor}
\usepackage[pagebackref=false,breaklinks=true,colorlinks,citecolor=citecolor,linkcolor=linkcolor,bookmarks=false]{hyperref}
\definecolor{citecolor}{HTML}{0071BC}\definecolor{linkcolor}{HTML}{ED1C24}
\renewcommand{\paragraph}[1]{\vspace{1.25mm}\noindent\textbf{#1}}
\newif\ifcomments \commentstrue                % \commentsfalse hides all author comments
\newcommand{\ab}[1]{\ifcomments{\color{orange}[AB: #1]}\fi}
```
