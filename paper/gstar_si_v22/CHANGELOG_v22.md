# v22 (2026-12-09), from v21 — after the v21 mock review

No new speech runs; two CPU analyses on the training streams and wording.
Sources: eval_outputs/mist_w3po_v1/talker_crf/v23_local/{precheck,grid}_{zh2en,en2zh}.json
(experiments/mist_w3po_v1/talker/local_teacher.py, grid_sensitivity.py); v22_test_b.json for the intervals.

- W1 (partly): Appendix E.3, "A local-only target at the same budget": price 1.02 / 2.59 against 0.50 / 0.70, KL from
  the quality-only posterior 0.29 / 0.59 against 0.22 / 0.38, recogniser loss 1.144 / 1.691 against 1.140 / 1.669.
  No Talker was trained on the local target (stated there and in Limitations).
- W2: "computation-excluded" in the abstract and at the first latency claim of the introduction.
- W4: 95% meeting-bootstrap intervals for R3 - quality-only and R3 - R2 (Appendix E.3).
- W8: Appendix D, "Sensitivity to the backlog grid" (40 / 80 / 160 ms; cap hit rate).
- W9: rate conditions made consistent in §3.5, Table 3's caption and Appendix B.3 (R3 and the quality-only Talker:
  one sample at the rate the Talker predicts; MIST: two samples at the rule's rate).

Build: TinyTeX pdflatex + bibtex, no errors, no undefined references, no overfull boxes; body 8 pages, 22 in total.

2026-12-09 (later): the two sentences saying that no Talker was trained on the local-only target are removed (one was
trained afterwards: reports/mist_w3po_v1/v22_crf_evidence_results.zh-CN.md, experiment 4; not reported in the paper by
the author's decision). Limitations keeps "controls isolate the delay term but not its backward messages".
