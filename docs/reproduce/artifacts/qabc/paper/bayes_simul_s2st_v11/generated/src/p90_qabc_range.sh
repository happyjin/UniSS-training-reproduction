#!/bin/bash
# v5: pre-registered 2-3 s range test of QABC (ABC+SDR, swb-q-b1) against LA2, Hold-n and Vote (the v2 protocol, family
# Q of p71_jobs.py without the post-hoc union with TTB). CPU only; new output files.
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
L=/tmp/claude-0/-opt-dlami-nvme-jasonleeeli-projects-UniSS/88583ca0-585a-4fad-ada7-4b193b743b50/scratchpad
PYE=/opt/dlami/nvme/jasonleeeli/conda_envs/uniss-eval/bin/python
E=eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/full_iter0001500
for d in en2zh zh2en; do
  z=""; [ $d = zh2en ] && z="-zh"
  [ $d = en2zh ] && BUD=1.98,2.25,2.46,2.75,2.98 || BUD=1.92,2.25,2.4,2.75,2.98
  LA="$E/system_la2_m*,$E/system_la2-seed*_m*,$E/system_la2-r_m*,$E/system_la2-zh*_m*"
  HOLD="$E/system_hold_m*,$E/system_hold-seed*_m*,$E/system_v2hold${z}_m*"
  VOTE="$E/system_vote8g0.8_m0.5,$E/system_v2vote${z}_m*"
  Q="$E/system_swb-q-b1*_m*"
  for ref in Hold Vote; do
    out=$L/p90_range_qabc_${ref}_$d.jsonl; [ -e $out ] && continue
    PYTHONPATH=. $PYE -m experiments.uniss_qwen3_omni_v1.evaluation.si_budget_bootstrap --direction $d --ref $ref \
      --family "LA2=$LA" --family "Hold=$HOLD" --family "Vote=$VOTE" --family "QABC=$Q" --budgets $BUD --summary 2.0,3.0 2>/dev/null > $out &
  done
done
wait; echo P90_DONE
