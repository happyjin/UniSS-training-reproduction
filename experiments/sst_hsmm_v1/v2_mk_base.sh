#!/usr/bin/env bash
# change 69 addendum 2: v2base (ASC, stock Qwen3-Omni thinker) and v2bla2 (LA-2 + healing, stock thinker); fixed specs, U1T3 talker.
set -eu
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
D0=eval_outputs/sst_hsmm_v1; ON=experiments.sst_hsmm_v1.hsc31_si_thinker; TH=pretrained_models/Qwen3-Omni-30B-A3B-Instruct
for x in "v2base|" "v2bla2|--policy la2"; do
  T=${x%%|*}; X=${x#*|}
  [ -e $D0/$T ] && { echo "exists $D0/$T" >&2; exit 1; }
  mkdir -p $D0/$T/dev
  printf '{"en2zh": {"spec": "heal@0.75", "fixed": true}, "zh2en": {"spec": "heal@0.75", "fixed": true}, "prereg": "change 69 addendum 2"}\n' > $D0/$T/dev/choice.json
  (cd experiments/sst_hsmm_v1 && bash make_pf_report.sh $T $ON $D0/h14/params.json "$X" $TH > /dev/null)
  printf '%s\tbash experiments/sst_hsmm_v1/p3%s_report.sh\n' $T $T >> logs/sst_hsmm_v1/v2q/queue.tsv
  echo "queued $T"
done
