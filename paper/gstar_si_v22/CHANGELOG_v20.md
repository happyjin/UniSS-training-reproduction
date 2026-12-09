# v20 (2026-12-03), from v19

Figures redrawn in LaTeX (TikZ / pgfplots) after the figures of the reference papers; text unchanged except where it
points to a figure. No new experiments: every plotted number is in the v18/v19 tables. Notes:
../gstar_si_v20_figures_and_experiments.zh-CN.md.

- Figure 1 (figures/motivation.tex): the three-card PDF is replaced by a single-column TikZ timeline at the top of
  the right column of page 1. Top, schematic on one time axis: source overlap; (1) speaker-blind stream loses B1;
  (2) attributed, fixed-rate speech queues, EndOffset bar split before / after text commitment; (3) MIST. Bottom,
  measured: B's EndOffset before / after commitment on the three test sets (1.33+2.75, 1.33+2.15, 1.28+3.29 s;
  67 / 62 / 72 %). The results strip of the old figure (duplicated Table 1 numbers) is gone.
- Figure 2 (figures/arch.tex): three panels on the example of Figure 1: (a) who said what (inference), (b) when it is
  heard (one queue per speaker, release time and backlog), (c) training only: candidates, backlog lattice with
  backward messages, posterior as the Talker's target. The CRF is now drawn in the body; the detailed lattice stays in
  Appendix D. Module colours: grey = frozen, green = trained; blue / amber = speakers A / B; red = delay after commit.
- Figure 3 (generated/v20/fig_decomp.tex, new): stacked bars of the EndOffset decomposition for B and MIST replace
  v19 Table 2; load, UTMOS and SIM are given in the text with pointers to Tables 9 and 11 (appendix).
- main.tex: tikz library patterns; five colours (spkA, spkB, dpre, dqueue, dlast).
- figures/MIST_Figure1_Motivation_Redesigned.pdf is no longer used (kept in the folder, not in the Overleaf zip).

Body: 8 pages, 3 figures and 3 tables; 21 pages in total. Build: TinyTeX pdflatex + bibtex, no errors, no undefined
references, no overfull boxes.
