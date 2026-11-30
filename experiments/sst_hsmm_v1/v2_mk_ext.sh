#!/usr/bin/env bash
# change 70: fixed-spec tests v2off (offline: no non-final commitment) and v2taf (TAF: cut = max(n, majority vote of 8 futures)).
set -eu
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
D0=eval_outputs/sst_hsmm_v1; ON=experiments.sst_hsmm_v1.hsc31_si_thinker; TH=eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05
for x in "v2off|--policy holdk|heal@1000" "v2taf|--policy holdk --taf 8|heal@0"; do
  IFS='|' read -r T X S <<< "$x"
  [ -e $D0/$T ] && { echo "exists $D0/$T" >&2; exit 1; }
  mkdir -p $D0/$T/dev
  printf '{"en2zh": {"spec": "%s", "fixed": true}, "zh2en": {"spec": "%s", "fixed": true}, "prereg": "change 70"}\n' "$S" "$S" > $D0/$T/dev/choice.json
  (cd experiments/sst_hsmm_v1 && bash make_pf_report.sh $T $ON $D0/h14/params.json "$X" $TH > /dev/null)
  echo "made $T ($X, $S)"
done
