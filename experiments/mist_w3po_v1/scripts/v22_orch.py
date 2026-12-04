#!/usr/bin/env python
"""v22 CRF evidence runs (prereg reports/mist_w3po_v1/v22_crf_evidence_prereg.zh-CN.md): joint_orch.py, unchanged,
speaking an existing read-merged text with one more speech-layer variant.

  c1q0s<N>   v21_fixedrate_orch.py verbatim (backlog-blind pace + N, one sample, base Talker)        [experiment 1]
  plemcrf    --talker plem (PA Talker, backlog token, rule rate, two samples) with the CTC selection replaced by
             the playback-CRF potential: " --select-crf <cfg>" added                                 [experiment 2a]
  plemcrf2   --talker plem with " --select-k 2" -> " --self-speed --select-speeds 0,2 --select-crf <cfg>": the Talker's
             own rate and that rate + 2, one sample each (two samples a block as in plem), the CRF potential picks [2b]
  bonk1      v11_factorial_orch's plemk1 (backlog token, the Talker's own rate, one sample, no scorer) with the Talker
             trained on the quality-only posterior (lambda = 0; zh2en only)                          [experiment 3]
<cfg> = eval_outputs/mist_w3po_v1/talker_crf/v22_crfsel/<dir>.json.  --plem-export <dir> as in v21_budget_orch.py
(en2zh: passed on; zh2en: replaces thinker_t_eval_orch.PLEM).

    python v22_orch.py --variant <v> [--plem-export D] <joint_orch.py arguments without --talker> [--dry]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_orch as J  # noqa: E402
import thinker_t_eval_orch as T  # noqa: E402
import v11_factorial_orch as F  # noqa: E402
import v21_fixedrate_orch as FR  # noqa: E402

CFG = "eval_outputs/mist_w3po_v1/talker_crf/v22_crfsel/{d}.json"
BON = "eval_outputs/mist_w3po_v1/talker_crf/talker_bon_20261111T062620Z/export"


def rewrite(cmd: str, v: str, cfg: str) -> str:
    if ".si_infer " not in cmd:
        return cmd
    assert cmd.count(" --select-k 2") == 1 and "--backlog-token" in cmd and "--select-crf" not in cmd and "--self-speed" not in cmd, cmd
    new = f" --select-k 2 --select-crf {cfg}" if v == "plemcrf" else f" --self-speed --select-speeds 0,2 --select-crf {cfg}"
    return cmd.replace(" --select-k 2", new, 1)


def main() -> None:
    argv = list(sys.argv[1:])
    i = argv.index("--variant")
    v = argv[i + 1]
    d = argv[argv.index("--dir") + 1]
    if re.fullmatch(r"c1q0s\d+", v):
        return FR.main(argv)
    if "--plem-export" in argv and d == "zh2en":
        k = argv.index("--plem-export")
        T.PLEM = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
        i = argv.index("--variant")
    if v == "bonk1":
        assert d == "zh2en" and Path(BON, "uniss", "model.safetensors").exists()
        T.PLEM = BON
        argv[i + 1] = "plemk1"
        return F.main(argv)
    if v not in ("plemcrf", "plemcrf2"):
        raise SystemExit(f"unknown --variant {v}")
    cfg = CFG.format(d=d)
    assert Path(cfg).exists(), cfg
    argv = argv[:i] + argv[i + 2:] + ["--talker", "plem"]
    orig = J.check
    J.check = lambda cmd, base: rewrite(orig(cmd, base), v, cfg)
    J.main(argv)


if __name__ == "__main__":
    main()
