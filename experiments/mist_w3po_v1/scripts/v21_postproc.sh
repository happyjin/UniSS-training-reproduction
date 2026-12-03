#!/usr/bin/env bash
# v21 check 2 post-processing (prereg reports/mist_w3po_v1/v21_rate_checks_prereg.zh-CN.md §2.3): the latency unit dumps
# of v11_p01_postproc.sh (its latu(), verbatim) for the backlog-blind rows, CPU only, into the same analysis tree
# ($JO/v11f_analysis/lat/<mode>/<set>_<row>_s<k>.json). Existing files are kept; nothing is overwritten.
#   SETS="devz deve ami ali en" ROWS="F2:__rlc1q0s2 F3:__rlc1q0s3 F4:__rlc1q0s4" bash v21_postproc.sh
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
. experiments/mist_w3po_v1/scripts/joint_lib.sh
A=$JO/v11f_analysis
SETS=${SETS:?}
ROWS=${ROWS:?}
RT1=joint_v8h6k_20261113T073658Z_s06000
setvars() {
  case $1 in
    devz) N=jdev_bz_$RT1;   D=zh2en; WIN=$WZ_DEV; CW=$WZ_DEVC; REF="";      DR="";    SP=dev;;
    deve) N=jdev_be_$RT1;   D=en2zh; WIN=$WE_DEV; CW=$WE_DEVC; REF=$RE_DEV;  DR="";    SP=dev;;
    ami)  N=jtest_bami_$RT1; D=zh2en; WIN=$WT_AMI; CW=$WT_AMIC; REF=$RT_AMI; DR=zh2en; SP=test;;
    ali)  N=jtest_bali_$RT1; D=zh2en; WIN=$WT_ALI; CW=$WT_ALIC; REF=$RT_ALI; DR=ali;   SP=test;;
    en)   N=jtest_ben_$RT1;  D=en2zh; WIN=$WT_EN;  CW=$WT_ENC;  REF=$RE_TEST; DR="";   SP=test;;
    *) echo "bad set $1"; exit 1;;
  esac
}
latu() {   # <set> <row> <run> <k> <mode>
  local s=$1 row=$2 n=$3 k=$4 mode=$5 f
  setvars $s
  f=$A/lat/$mode/${s}_${row}_s$k.json
  [ -e $f ] && return 0
  mkdir -p $A/lat/$mode
  if [ $D = zh2en ] && [ $SP = dev ]; then
    env LATU_MODE=$mode CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.lat_units_dump \
      experiments.mist_w3po_v1.evaluation.speech_latency_lit --run $DEC/$n --talker $SPD/$n/talker --win $CW --out $f
  elif [ $D = zh2en ]; then
    env LATU_MODE=$mode CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.lat_units_dump \
      experiments.mist_w3po_v1.evaluation.on_refset --ref-win $REF --dr $DR \
      experiments.mist_w3po_v1.evaluation.speech_latency_lit --run $DEC/$n --talker $SPD/$n/talker --win $CW --out $f
  else
    env LATU_MODE=$mode CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.lat_units_dump \
      experiments.mist_w3po_v1.evaluation.en2zh_lat --ref-win $REF --work $f.work --run $DEC/$n \
      --talker $SPD/$n/talker --win $CW --out $f
  fi > $f.log 2>&1 || log "lat_units_dump failed: $f"
}
for s in $SETS; do
  setvars $s
  for rs in $ROWS; do
    row=${rs%%:*}; sfx=${rs#*:}; n=$N$sfx
    for k in 1 2; do
      [ $k = 1 ] && r=$n || r=${n}_tts2
      [ -s $SPD/$r/talker/results.jsonl ] || { log "missing talker results: $r"; continue; }
      for mode in perword blockstart; do latu $s $row $r $k $mode & done
    done
  done
  wait
  log "v21 postproc $s done"
done
log "V21_POSTPROC_DONE $SETS"
