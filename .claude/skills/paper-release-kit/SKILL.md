---
name: paper-release-kit
description: Final steps of a paper by the Zhuang Liu Lab writing guide - pre-submission and arXiv checks (comments removed, unused files, page limit, plain-text abstract for OpenReview/arXiv), code release README, and dissemination drafts (X/Twitter thread, LinkedIn post, blog or project page outline, 5-minute talk outline) without hype. Use when the user is about to submit, upload to arXiv, release code, or announce a paper.
---

# Paper release kit

`SKILL_DIR` is this folder. Rules come from the Submission, Code Release and Dissemination
sections of the writing guide: `../paper-writing-guide/references/writing-guide.md`
(SUB.1-4, CR.1-4, D.1-6). Read those sections first.

## Before submission / arXiv upload

1. `python3 SKILL_DIR/scripts/presubmit_check.py <main.tex> --abstract` - visible author
   comments and `\commentstrue`, TODO/FIXME, number of `%` comment lines, files the paper does
   not use (old versions, unused figures), appendix heading, and the abstract converted to plain
   text (LaTeX commands removed, macros such as `\method` expanded).
2. Manual items to walk through with the user:
   - SUB.1 conference version fills the page limit exactly (arXiv need not).
   - SUB.2 the abstract on OpenReview/arXiv equals the final PDF; paste the plain text from step 1
     and check math symbols and links.
   - SUB.3 author comments hidden, `%` comments and unused files removed from the source
     (suggest `arxiv_latex_cleaner` on a copy, never on the working project).
   - LLM.2 the venue's LLM-use policy and any required disclosure.
   - LA.1-LA.4 widows, spacing, figure positions once content is final; AP.2 no near-empty pages.
   - SUB.4 after acceptance, venue in the arXiv comments field.
   For a full audit first, use the `paper-check` skill.

## Code release (CR.1-CR.4)

Draft or review the repository README: title, authors, institutions, arXiv link, license,
acknowledgement, BibTeX; the most important commands to run (install, data, train, evaluate,
pretrained models); clickable links; venue after acceptance. Offer to tidy file names and
structure, but change code only if asked.

## Dissemination (D.1-D.6)

Goal: help the work reach the people who need it. **No hype** (G.1): no "breakthrough",
"game-changer", emoji walls or exaggerated claims; the same claim discipline as the paper (G.5).
Draft, for the author to edit:
- **X/Twitter thread** (D.2): tweet 1 states the conflict and the main result with a key figure
  or first-page screenshot; 4-8 tweets, one idea each, one figure per tweet where possible; the
  last tweet links paper, code and project page and credits coauthors.
- **LinkedIn post** (D.3): one paragraph, plain, with the key figure and links.
- **Blog / project page** (D.4): if only one, a blog; include the story behind the work.
- **~5-minute talk** (D.5): 6-8 slide outline: problem and conflict, key idea in one figure,
  main result, one analysis, limitations, takeaway.
- **Talks** (D.6): suggest seminars and reading groups that fit the topic.
Take every number and claim from the paper; never invent results.
