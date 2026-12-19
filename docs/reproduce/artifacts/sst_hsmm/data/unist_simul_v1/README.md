# UniST read/write timing data (v1)

Simultaneous speech-to-speech translation data, zh<->en, built automatically from the
1.5M UniST rows whose target speech was decoded from its BiCodec codes (UniST
train-00000..00014, first 100k rows each). Timestamps and indices only: no audio is cut or copied.

## Rows kept
Qwen3-ASR-1.7B transcribed both sides. A row is kept when the target says the translation
(CER/WER <= 5%), every Latin word of a code-switched Chinese target is heard, the transcript is
in the target's script, the target codes do not loop, the source matches the UniST transcript
(error <= 5%: the word times and the alignment rest on it), and the a68 word grouping exists.

## Timing (hybrid)
- support: each target word's moment of evidence. The earliest prefix after which the Thinker's log-probability of the word stays within log 2 of its final value, and never before its strong OmniAlign links (confidence >= 0.9) have been heard.
- tau = max(previous tau, support + 200 ms), monotonic.
- cut points only in real pauses of the target speech (energy 40.0 dB under the peak for
  >= 80 ms between two words), at the pause's middle; never inside a word or across
  connected speech. Segments are closed at the first cut point once >= 800 ms long.
- source chunks of 500 ms: a segment is written in the first chunk whose end reaches its tau;
  chunks before it are reads.

## Columns
key, id, dataset, src_lang, tgt_lang, transcription, translation
source_audio, source_duration_ms        the source speech (16 kHz FLAC)
target_audio, target_duration_ms        the target speech decoded from the label codes
source_parquet, source_row_index        data/raw/UniST: target_bicodec (labels), bicodec_global (voice)
source_words, target_words              JSON word timings (Qwen3-ForcedAligner); targets grouped (a68)
word_links                              JSON OmniAlign links (target_index, source_index, confidence)
context_align                           JSON contextual alignment (source unit per target word), if computed
support_ms                              JSON per target word, the rule's support time
support_<rule>_ms                       the same under every rule computed (omni, argmax, suff, hybrid), to
                                        switch rule or train several latency tiers without recomputing
segments                                JSON list: w0,w1 (target words), tau_ms, code0,code1 (target code
                                        slice), cut_ms, pause_ms, cut_class (1: pause >= 150 ms), chunk,
                                        pause_start_ms, fall_ms
first_write_ms, end_lag_ms, silence_ratio, long_gaps, mean_word_delay_ms, nir   timeline statistics
                                        (first sound = first_write_ms + the target's lead silence,
                                        target_words[0].start_ms: about 0.8 s on English targets)
tgt_err, src_err, latin_words, latin_missed, rate, dur_ratio                    label scores
