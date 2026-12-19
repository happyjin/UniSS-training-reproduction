The SI trainer's index over data/unist_simul_v1: which rows, and what a batch needs of each.

Nothing is re-timed or re-cut. A row of the read/write data is kept when its
timeline is usable for simultaneous training, and stored as flat arrays the
dataloader reads without JSON:

  * quality, every tier: no abrupt cut, silence ratio <= 0.3, at most one long
    gap, OmniAlign inversion rate <= 0.3 (recomputed from word_links; the data's
    nir column was measured on support times, where it is always 0), end lag
    within the 90th percentile of its target language;
  * tier A2: source >= 3 s and at least two writes before the source ends
    (under the data's own rule, 500 ms chunks); A1: one such write; B: the
    rest -- short sources, or everything written after the end;
  * read: the source comes from a read-speech corpus (CommonVoice, LibriSpeech,
    VCTK), down-weighted for English sources by the dataset, not here.

Per row: its row in the clean training index (codes, voice, source GLM and the
translation come from there, as Plan 1 read them), the tier, the target
language, the source duration; per target word, where it starts in the
translation (so a segment's text is a slice of it), its support time under
each rule and when it is said in the target speech (so a block may also end
between two words, its codes cut there); per segment, its last word and its
last code. Rows whose words
cannot all be found in the translation are dropped and counted.

    python build_si_train_index.py --out data/unist_simul_train_v1
