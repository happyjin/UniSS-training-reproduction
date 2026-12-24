---
name: paper-figure-guide
description: Make or review figures, plots, diagrams and tables for an ML research paper by the Zhuang Liu Lab (Princeton) figure guide - Arial text near caption size, vector PDF, landscape plots with round ticks, no vertical table rules, detailed captions, figures near their references. Use when the user asks to plot results, draw a method diagram or Figure 1, format a LaTeX table, or check the figures, tables, captions or figure layout of a paper.
---

# Paper figure & table guide (Zhuang Liu Lab rules)

`SKILL_DIR` is the folder of this file. The full guide is
`SKILL_DIR/references/figure-guide.md` (English) / `figure-guide.zh-CN.md` (Chinese),
vendored from github.com/zlab-princeton-internal/figure-guide (CC BY 4.0, by Zhuang Liu).
Its example images are in the upstream repo (`examples/`), not copied here.

**Overall test:** a reader should get the core claims from the key figures and tables alone,
glancing at captions at most.

## Reviewing a paper's figures and tables

1. Run `python3 SKILL_DIR/scripts/check_figures.py <main.tex>`. It resolves every
   `\includegraphics`, reads fonts out of PDF figures (serif fonts, Type 3 fonts), flags raster
   plots, TikZ pictures without `\sffamily`, vertical rules and bold rows in tables, short
   captions, captions above tables, unreferenced figure/table labels, caption size setup, and
   runs of 4+ tables or figures.
2. Look at each figure file itself (Read the PDF/PNG; do not judge from the shrunken page) and
   the compiled PDF at page level. Check the judgement items:
   - Font: Arial/Helvetica; legend, tick, label text close to caption size (most common issue).
   - Content: concrete examples (data samples, outputs); generation samples for generative work;
     pseudocode or short PyTorch code for the core algorithm.
   - Diagrams: one simple figure for the core idea (full pipeline later/appendix); side-by-side
     old-vs-ours comparison; pure black text, borders and thin sharp arrows; no bold, no
     ALL-CAPS, gray not the darkest color; thin black box borders; text fits boxes; short arrows;
     colored background blocks instead of dividing lines.
   - Plots: landscape, round tick values, chosen colors (#483e8c, #1b76d2, #dc8969), faint dashed
     grid, sharp bars, blue-orange (not red-green) heatmaps.
   - Tables: no vertical lines, enough row spacing, equal numeric column widths with centered
     headers, bold only the best per column.
   - Captions: detailed for key results, 1-2 sizes below body text, below the float, sensible
     spacing.
   - Layout: key figures full width, one concept per row; within half a page of first reference;
     side-by-side figures centered and vertically aligned; every float referenced.
   - Variety & rhythm: mixed figure types, figures and tables interleaved, no two consecutive
     pages without a float.
3. Report per figure/table with a searchable locator (`Figure 3, p.5, caption "..."`), the rule,
   the problem and the concrete fix.

## Making plots

Use the helper (needs matplotlib and numpy):

```python
import sys; sys.path.insert(0, "SKILL_DIR/assets")
import paper_plot_style as ps
ps.apply(font_size=9)                 # ~ caption size of the venue
fig, ax = ps.figure()                 # single column, landscape; ps.figure(ps.FULL_W) for full width
ax.plot(steps, acc, label="ours", marker="o")
ps.round_ticks(ax, y_step=5)          # 70, 75, 80 instead of 71.3, 76.9
ax.set_xlabel("training steps (k)"); ax.set_ylabel("top-1 acc. (%)"); ax.legend()
ps.save(fig, "figures/acc_steps")     # vector PDF, cropped, TrueType fonts
```

Labels in lower case except the first letter where needed (F.4 of the writing guide). For
heatmaps use `cmap=ps.BLUE_ORANGE`. If Arial is not installed the helper warns and falls back;
install Arial or Liberation Sans before producing final figures. Keep the plotting script next
to the PDF.

## Making diagrams

- Prefer HTML/SVG or Python written with the agent over slides; keep the source next to the PDF.
  Start from `SKILL_DIR/assets/diagram_template.html` (the guide's clean example: Arial, black
  thin arrows, thin borders, colored boxes with white text).
- Export to PDF as vector via Chrome print-to-PDF (headless:
  `chrome --headless --print-to-pdf=out.pdf --no-pdf-header-footer file.html`), never HTML -> PNG -> PDF.
  Crop with `pdfcrop` if available.
- Offer 3-4 layout options side by side in one HTML page and let the author pick, instead of
  tweaking one design step by step.
- Avoid the AI-generated look: bold everywhere, ALL-CAPS, gray text and lines, shadows, curved
  gray arrows.
- For TikZ figures add `font=\sffamily` (and `\usepackage[scaled]{helvet}` or similar) so text
  matches the Arial rule.

## Making tables

Use `SKILL_DIR/assets/table_macros.tex` (MAE's `x{}` column, `\shline`, `\tablestyle`, caption
size) and the example at its end. One decimal place for most numbers; bold only the best result
per column; caption below with enough detail to read the table alone.
