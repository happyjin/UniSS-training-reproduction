---
name: paper-check
description: Exhaustive multi-phase audit of an ML paper's LaTeX project (Zhuang Liu's ai-paper-checking process) - Python checks of .tex/.bib, parallel LLM review in batches of at most 5 rules, section-by-section reviewer-style critique, web verification of every reference, and a full English + Chinese report. Use when the user asks for a full or thorough check/audit of a paper before submission or arXiv, or says "check this paper" in a paper project. Costly - spawns many subagents. For a quick text review use paper-writing-guide.
---

# Paper check (6 phases, after ai-paper-checking)

`SKILL_DIR` is this folder; `SKILLS` is its parent (`.claude/skills`). The original prompt is
`SKILL_DIR/references/PROMPT.md` (+ `PROMPT_CN.md`), MIT, by Zhuang Liu. Read both in full
first: they are the specification. This file only adapts them to this repository.

**Core principle (from the prompt): exhaustive, no sampling, no "top 3".** Every rule, every
paragraph, every caption, every figure, every bib entry.

## Before starting

- Tell the user the scale (roughly: rules/5 + sections + bib entries/10 subagents) and run it at
  the highest effort available. Proceed unless they object.
- **Never edit the paper.** Output is reports only.
- Work directory: `<paper>/paper_check/` (create it). All phase files go there, so the Overleaf
  project stays clean; remind the user to delete it before uploading sources to arXiv (SUB.3).
- If the paper lives on a network/S3 mount, copy it to local disk first and compile there.
- Every issue needs a searchable quote (`Search: "..."`), line numbers only as a supplement.
- Re-read files at each phase; the author may be editing meanwhile.

## Phase 1 - Preparation

Find the `.tex` with `\begin{document}`; read all `.tex` and `.bib`. If no current PDF exists,
compile (`pdflatex`/`bibtex`/`pdflatex`x2, `-interaction=nonstopmode -shell-escape`); if TeX is
not installed, use the newest existing PDF and say how old it is; if there is none, stop and
report.

## Phase 2 - Guides, plan, Python checks

1. Read in full the four guides bundled with the sibling skills (same content as the URLs in the
   prompt): `SKILLS/paper-writing-guide/references/writing-guide.md` and `.zh-CN.md`,
   `SKILLS/paper-figure-guide/references/figure-guide.md` and `.zh-CN.md`. If network access
   works, also fetch the upstream raw README URLs from PROMPT.md and note any rule that changed.
2. Write `paper_check/plan.md`: every rule, classified Python-checkable vs LLM-judgement.
3. Run the bundled checkers first:
   `python3 SKILLS/paper-writing-guide/scripts/lint_paper.py <main.tex> --json` and
   `python3 SKILLS/paper-figure-guide/scripts/check_figures.py <main.tex> --json`.
   Then write `paper_check/extra_checks.py` for every Python-group rule they do not cover (and
   anything specific to this paper), run it, and write all results as PASS/FAIL/WARN with
   searchable strings to `paper_check/phase2_results.md` immediately.

## Phase 3 - LLM review, at most 5 rules per subagent, in parallel

Split all LLM-group rules (and the Python-group rules, as a double check) into batches of at most
5. Launch one subagent per batch, all in one message. Give each: the batch of rule texts, the
paths of the `.tex` files, the PDF, and the figure files, and the searchable-quote requirement.
Text rules are checked on the source; visual/layout/paragraph-length rules on the PDF, **every
page including the appendix**; figures on the original files from `\includegraphics`, not the
shrunken page. Append each result to `paper_check/phase3_results.md` as it arrives.

## Phase 4 - Section-by-section review, one subagent per section, in parallel

One subagent per main-body section (abstract, introduction, each method/experiment section,
related work, conclusion, ...) and one for the whole appendix. Each acts as an ICML/NeurIPS
reviewer and a general reader, and returns weaknesses ranked most critical first (quoted) and
strengths ranked. Guides are the floor, not the ceiling: logic gaps, missing experiments a
reviewer would ask for, unsupported claims, clarity, redundancy. Write
`paper_check/phase4_results.md` as results arrive.

## Phase 5 - Reference verification, many parallel subagents

Split the cited bib entries into groups of about 10; one subagent per group, all in parallel. For
each entry: web-search that the paper exists with this title, authors and year; whether an arXiv
entry has a published version (suggest the updated entry); a verification URL. Never rely on
memory for publication status. If web search is unavailable, say so and mark every entry
"unverified" rather than guessing. Write `paper_check/phase5_results.md`.

## Phase 6 - Report (merge only, no new checks)

Merge phase files into `paper_check/PAPER_CHECK_REPORT.md`, then translate it completely (never
shortened) into `paper_check/PAPER_CHECK_REPORT_CN.md`. Structure, severity marks (🔴 FAIL /
🟡 WARN / 🟢 PASS / 🔵 INFO) and the opening disclaimer (every item must be verified by hand)
follow PROMPT.md: summary with counts and all FAIL/WARN items, phase 2-5 results, action items
(must fix / should fix / nice to have). Make the PDFs with the pandoc commands in PROMPT.md if
`pandoc` and `xelatex` exist (substitute installed fonts, e.g. `fc-list`); otherwise deliver the
Markdown and say the PDFs were skipped.

Finish with a short chat summary: counts, the must-fix list, and the report paths. Suggest a
second run in a fresh session or with another model; each run finds new problems.
