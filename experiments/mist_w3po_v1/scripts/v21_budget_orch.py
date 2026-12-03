#!/usr/bin/env python
"""v21 budget sweep (prereg reports/mist_w3po_v1/v21_budget_sweep_prereg.zh-CN.md): v11_factorial_orch.py's variant
plemk1 (PA Talker, backlog token, the Talker picks its own rate, one sample, no CTC selection) with another PA Talker
export, the one trained on the posterior of a different latency budget.

  --plem-export <dir>   zh2en: replaces thinker_t_eval_orch.PLEM (the default Zh->En PA Talker);
                        en2zh: passed on to en2zh_orch.py unchanged (as v11_p01_factorial.sh does).

    python v21_budget_orch.py --variant plemk1 --plem-export <export> <joint_orch.py arguments without --talker> [--dry]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thinker_t_eval_orch as T  # noqa: E402
import v11_factorial_orch as F  # noqa: E402


def main() -> None:
    argv = list(sys.argv[1:])
    i = argv.index("--plem-export")
    exp = argv[i + 1]
    if not Path(exp, "uniss", "model.safetensors").exists():
        raise SystemExit(f"no export at {exp}")
    if argv[argv.index("--dir") + 1] == "zh2en":
        argv = argv[:i] + argv[i + 2:]
        T.PLEM = exp
    assert argv[argv.index("--variant") + 1] == "plemk1", argv
    F.main(argv)


if __name__ == "__main__":
    main()
