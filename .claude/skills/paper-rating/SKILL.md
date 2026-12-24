---
name: paper-rating
description: Blind writing-quality score of a nearly finished paper draft against ten reference papers chosen by Zhuang Liu (ConvNeXt, DenseNet, DyT, Wanda, MAE, Deconstructing Diffusion, Dataset Bias, Massive Activations, Eyes Wide Shut, Thinking in Space) - 0-100 on overall, title, abstract, Figure 1, figures and tables, introduction, method and experiment design. Use when the user asks to rate, score or benchmark the writing of their paper, or how it compares with top papers. Writing and presentation only, not novelty or impact.
---

# Paper rating (writing self-review against reference papers)

Idea and reference set: github.com/zlab-princeton-internal/paper-rating by Zhuang Liu. That repo
has no license file, so its text is not copied here; read it there for the original prompt.
This skill implements the same procedure, with blinding and fresh raters added.

`SKILL_DIR` is this folder.

## When

The draft should be mostly complete (all sections, real figures). It rates **writing and
presentation only**, not novelty, impact or technical merit. Say so in the result.

## Procedure

1. **Get the draft PDF** (compile if needed; on a network mount compile in a local copy). Ask
   the type if it is not obvious: method, empirical study, or benchmark.
2. **Prepare a blind folder** (downloads ~10 arXiv PDFs once, then cached):
   `python3 SKILL_DIR/scripts/prepare_rating.py --draft <draft.pdf> --type <method|empirical|benchmark> --out <workdir>/rating_<date>_<n>`
   The key file `<out>.key.json` lands next to the folder; never pass it or its contents to a rater.
3. **Rate with fresh raters.** Each rater is a new subagent that has seen nothing of this
   conversation, the key, or earlier scores (the original's rule: every rating in a brand-new
   session). Brief each rater with only: the folder path, the rubric below, and the output
   format. Two layouts:
   - *One rater, all papers* (the original setup), if its context can hold all 11 PDFs.
   - *Default when context is limited:* one rater per paper, in parallel, each reading one
     PDF's main text (skip references; skim the appendix) against the same rubric. Scores are
     less cross-calibrated, so prefer 2-3 independent repetitions and average.
   Rubric to give the rater, in your own words: read the paper in full; judge only writing and
   presentation; score 0-100 on overall, title, abstract, Figure 1, figures and tables,
   introduction, method description, experiment design; score each paper on its own; give
   one or two sentences of justification per dimension. Ask for JSON keyed by the anonymized
   file name with the keys `overall, title, abstract, figure1, figures_tables, introduction,
   method, experiments` (plus `notes`).
4. Save the raters' JSON to `<out>/scores.json` (one file per repetition: `scores_r2.json`, ...).
5. **Unblind:** `python3 SKILL_DIR/scripts/unblind.py <out>/scores*.json` prints the table
   sorted by overall and the draft's gap per dimension to the average of the same-type
   references. Target: at least the same-type average.
6. **Report** the table, the weakest dimensions with the raters' justifications, and where to
   look first. Improving the paper is the author's job; do not rewrite it here.

## Rules that keep the score meaningful

- **Never edit the paper and re-score in the same session.** The model would optimize toward
  its own taste and the score would overfit. For a re-score: new folder (new shuffle), new
  raters, no access to earlier scores.
- Reference papers are famous, so raters may recognize them; blinding mainly hides which file is
  the draft. Do not tell raters that one file is a draft.
- Treat scores as noisy. Differences of a few points are not meaningful; repeat and average
  before drawing conclusions.
