#!/usr/bin/env python
"""v21 check 2 (prereg reports/mist_w3po_v1/v21_rate_checks_prereg.zh-CN.md): v11_factorial_orch.py with one more
speech-layer variant, the backlog-blind rate control:

  c1q0s<N>   c1s2 (queue rate rule, one sample, base Talker T1c, no CTC selection) with the backlog term switched off
             (" --queue-shift-per-s 0" added: the queue never raises the rate) and "--speed-shift 2" -> "--speed-shift N".
             The rate is the block pace + N, plus the unchanged final-block floor (--final-shift 2): everything of R2
             (c1s2) except that the rate does not depend on the backlog.

Every other variant is passed to v11_factorial_orch unchanged.

    python v21_fixedrate_orch.py --variant c1q0s3 <joint_orch.py arguments without --talker> [--dry]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import joint_orch as J  # noqa: E402
import talker_crf_orch as tc  # noqa: E402
import v11_factorial_orch as F  # noqa: E402


def rewrite(cmd: str, shift: int) -> str:
    if ".si_infer " not in cmd:
        return cmd
    cmd = F.rewrite(cmd, "nosel", 0)
    assert cmd.count("--speed-shift 2 ") == 1 and cmd.count("--speed-policy queue ") == 1 and "--queue-shift-per-s" not in cmd, cmd
    cmd = cmd.replace("--speed-shift 2 ", f"--speed-shift {shift} ", 1)
    return cmd.replace("--speed-policy queue ", "--speed-policy queue --queue-shift-per-s 0 ", 1)


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    i = argv.index("--variant")
    m = re.fullmatch(r"c1q0s(\d+)", argv[i + 1])
    if not m:
        return F.main(argv)
    shift = int(m.group(1))
    argv = argv[:i] + argv[i + 2:] + ["--talker", "c1b1s2"]
    tc.scorer_jobs = lambda add, run: []
    orig = J.check
    J.check = lambda cmd, base: rewrite(orig(cmd, base), shift)
    J.main(argv)


if __name__ == "__main__":
    main()
