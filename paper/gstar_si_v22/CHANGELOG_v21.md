# v21 (2026-12-08), from v20

Evidence for the CRF in both translation directions (v21 / v22 experiments), written into the body; body still 8 pages.
Sources: reports/mist_w3po_v1/v22_crf_evidence_results.zh-CN.md, v21_budget_sweep_results.zh-CN.md,
v21_rate_checks_results.zh-CN.md; eval_outputs/mist_w3po_v1/joint/v11f_analysis/v22_test.json, v22_test_b.json.

- Figure 3 (generated/v21/fig_crf.tex, new, body): differences to R2 on the three test sets; fixed offsets over the
  pace (+2..+10, base Talker), the quality-only Talker (lambda = 0) and the PA Talker; arrows = the delay term.
- Table 3 (generated/v21/tab_ablation.tex): two control rows (pace +10; quality-only Talker); R3's caption corrected
  (one sample at the rate the Talker predicts).
- Ablation text (sections/results.tex): three paragraphs replace one. PA Talker: a further 0.18 / 0.15 / 0.22 s,
  BLEU not lower; not the gain of speaking faster; the delay term accounts for about half of the reduction in both
  directions (0.08 / 0.08 / 0.13 s). The sentence on backward messages favouring shorter renderings is removed.
- Appendix E.3 (new, sections/appendix_v21.tex, generated/v21/tab_pacontrols.tex): all six fixed offsets, four budgets,
  the quality-only Talker, the rate-matched rule with best of two, and the development result of selecting by the CRF
  potential at test time (not adopted).
- v20 Figure 3 (delay decomposition) moves to Appendix E next to its table; the body gives the numbers in text.
- Abstract, introduction, conclusion: one clause each on the delay term in both directions; "we introduce
  cpASR-BLEU / tcpASR-BLEU" becomes "we adapt cpWER / tcpWER matching"; "what listeners hear" becomes "what is played".
- Limitations (Method): the backward messages alone are not isolated; the PA Talker's quality gain is confined to
  Zh->En; tighter budgets on En->Zh cost up to 0.4 tcpASR-BLEU.
- Metric-validity paragraph shortened in the body; its cascade example moves to Appendix E.

Build: TinyTeX pdflatex + bibtex (tools/tinytex_v2), no errors, no undefined references, no overfull boxes; 22 pages.
