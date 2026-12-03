#!/usr/bin/env python
"""v21 check 1b (prereg reports/mist_w3po_v1/v21_rate_checks_prereg.zh-CN.md §1b): candidates over a wide range of
rates that does not depend on the backlog, so that the playback CRF itself can choose the rate at each backlog.

talker_crf_orch's framework (placement, lock, scorers) with one stage "wide": the 5 precheck dev meetings (A''s talker
input, eval_outputs/mist_w3po_v1/speech/plcrf_dev5_cands/talker_in), base Talker T1c, 8 shards,
    --speed-policy block --speed-shift 0 --cand-speeds 0,2,4,6,8 --cand-k 2 --dump-cands --cand-cover
(the block pace + {0,2,4,6,8} steps, 2 samples each = 10 candidates a block; history = the pace path), 4 CTC scorers.
Output: eval_outputs/mist_w3po_v1/speech/v21_dev5_widecands/talker/cands_*.jsonl. No ASR chain (not needed).

    python v21_widecands_orch.py --stage wide --run logs/mist_w3po_v1/v21_widecands/run [--dry]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalpost_dev_orch as fo  # noqa: E402
import talker_crf_orch as T  # noqa: E402

NAME = "v21_dev5_widecands"
TIN = "eval_outputs/mist_w3po_v1/speech/plcrf_dev5_cands/talker_in"
FLAGS = ("--speed-policy block --history-ban 8 --max-model-len 32768 --gpu-mem 0.1 --speed-shift 0 "
         "--select-k 2 --cand-speeds 0,2,4,6,8 --cand-k 2 --dump-cands --cand-cover")


def build(run: str = "") -> list:
    jobs: list = []

    def add(*a, **k):
        jobs.append(fo.Job(*a, **k))
        jobs[-1].order = len(jobs)

    T.scorer_jobs(add, run)
    for k in range(8):
        add(f"wide__talk{k}", "talk", 1, [],
            lambda att, k=k: T.talk_cmd(T.T1C_PATH, f"{T.SPD}/{NAME}", "talker", k, FLAGS,
                                        T.SCORER_PORT0 + k % T.N_SCORERS, tin=TIN), retries=5)
    return jobs


T.STAGES["wide"] = (build, lambda: [f"{T.SPD}/{NAME}/talker"])

if __name__ == "__main__":
    T.main()
