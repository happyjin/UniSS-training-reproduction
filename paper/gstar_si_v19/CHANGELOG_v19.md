# v19 (2026-12-03), from v18

Writing revision after reading 18 ACL award / main-conference papers (analysis:
../gstar_si_v18_acl_award_papers_analysis.zh-CN.md; style rules and per-section map:
../gstar_si_v19_writing_style_and_revision.zh-CN.md). No new experiments; every number comes from v18 tables.

- Abstract: rewritten around the two questions of the title; diagnosis (62-72% of the delay after text commitment)
  before the method; one property sentence for the CRF; no "first" claim in the abstract.
- Introduction: scenario and two questions; why existing systems answer neither, with the diagnosis in bold; two
  mechanisms mapped to the two questions; three contributions headed by the questions.
- Related work: every paragraph ends with the difference to MIST.
- Method: roadmap paragraph; heard time defined on its own; motivation-first openings; HMM analogy and "price of
  delay" in 3.4; the dual function moved to the proof in Appendix D (12 numbered equations in the body, was 13);
  "Informally" sentence after Proposition 1; 3.6 starts from ASR-BLEU and cpWER/tcpWER and states the single-speaker
  degenerate case.
- Experiments: finding-style paragraph heads; losses in LAAL against the public systems stated with numbers;
  zero-shot comparison marked as uncontrolled; a metric-validity paragraph (agreement with DiariST's official metric,
  response to attribution alone); the PA Talker's quality effect stated as +0.3 / +0.3 / none.
- v18 Table 3 (MIST - B summary) moved to Appendix E.2; body tables are now 1-2 on page 7 and 3-4 on page 8.
- Conclusion: closing sentence on optimising and evaluating where the translation is heard. Limitations: each block
  states what cannot be concluded, with appendix numbers.
- Figure 1 caption: closing sentence on the 62-72% share; Figure 2 scaled to 0.77 textwidth; Table 1 caption shortened.

Body: 8 pages; 21 pages in total. Build: TinyTeX pdflatex + bibtex, no errors, no undefined references, no overfull
boxes.
