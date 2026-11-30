#!/usr/bin/env bash
# change 69 (P0-C): fixed-spec test scripts p3<TAG>_report.sh (make_pf_report.sh = p3d3 template, U1T3 talker) + <TAG>/dev/choice.json.
set -eu
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
D0=eval_outputs/sst_hsmm_v1
ON=experiments.sst_hsmm_v1.hsc31_si_thinker
TH=eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05
mk() {  # TAG PRM "XF" en2zh_spec zh2en_spec
  local T=$1 P=$2 X=$3 E=$4 Z=$5
  [ -e $D0/$T ] && { echo "exists $D0/$T" >&2; exit 1; }
  mkdir -p $D0/$T/dev
  printf '{"en2zh": {"spec": "%s", "fixed": true}, "zh2en": {"spec": "%s", "fixed": true}, "prereg": "change 69"}\n' "$E" "$Z" > $D0/$T/dev/choice.json
  (cd experiments/sst_hsmm_v1 && bash make_pf_report.sh $T $ON $P "$X" $TH >/dev/null)
  echo "$T: $E / $Z  $X"
}
H14=$D0/h14/params.json
mk v2la2  $H14 "--policy la2"        heal@0.75 heal@0.75
mk v2lacv $H14 "--policy la2cv"      heal@0.75 heal@0.75
mk v2una  $D0/h9/params.json "--variant n1" heal@0.80 heal@0.80
mk v2t85  $H14 ""                    heal@0.85 heal@0.85
mk v2gs   $H14 "--policy gate_sup"   heal@0.75 heal@0.75
mk v2gj   $H14 "--policy gate_joint" heal@0.75 heal@0.75
mk v2la3  $H14 "--policy la3"        heal@0.75 heal@0.75
mk v2hk1  $H14 "--policy holdk"      heal@3 heal@2
mk v2hk2  $H14 "--policy holdk"      heal@6 heal@4
mk v2hk3  $H14 "--policy holdk"      heal@9 heal@6
mk v2lat  $H14 ""                    heal@0.60 heal@0.75
mk v2orc  $H14 "--policy oracle"     heal@0.75 heal@0.75
