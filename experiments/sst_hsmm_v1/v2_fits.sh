#!/usr/bin/env bash
# change 69-B/F: CPU fits on the logged labels (v2fit/seqs.pkl), in parallel; then data-efficiency fits (held-out only); then the
# test scripts + pf_pipe2 items appended to the v2 queue (tests: lr, gru, disc, the better of mlp / ch by held-out NLL, 5 ablations).
set -o pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
D0=eval_outputs/sst_hsmm_v1; F=$D0/v2fit; LOGD=logs/sst_hsmm_v1/v2fit
PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
log() { echo "$(TZ=Europe/Prague date '+%F %T %Z') $*"; }
run() { local n=$1; shift; OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit fit --cache $F/seqs.pkl "$@" --out-dir $F/m_$n > $LOGD/fit_$n.log 2>&1 & }
run h14r --kind hsmm
run ml   --kind hsmm --beta 0
run disc --kind hsmm --lik-w 0
run ch   --kind hsmm --const-haz
run lr   --kind lr
run mlp  --kind mlp
run gru  --kind gru
run nv   --kind hsmm --mask sq
run ncv  --kind hsmm --mask v
run nt   --kind hsmm --mask a
run nc   --kind hsmm --mask qN
run nr   --kind hsmm --const-rel
wait
log "main fits done"
for m in h14r ml disc ch lr mlp gru nv ncv nt nc nr; do log "$m $(grep heldout $LOGD/fit_$m.log | cut -c1-230)"; [ -s $F/m_$m/params.json ] || log "MISSING params $m"; done
for fr in 0.05 0.1 0.25 0.5; do for k in hsmm gru mlp; do
  OMP_NUM_THREADS=10 PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit fit --cache $F/seqs.pkl --kind $k --frac $fr --no-final --out-dir $F/eff_${k}_$fr > $LOGD/eff_${k}_$fr.log 2>&1 &
done; done
# tests and dev pipelines -> queue (decided before any dev / test number of these models)
better=$(python3 -c "import json;a=json.load(open('$F/m_mlp/heldout.json'))['nll'];b=json.load(open('$F/m_ch/heldout.json'))['nll'];print('mlp' if a<=b else 'ch')")
log "better of mlp / ch by held-out NLL: $better"
ON=experiments.sst_hsmm_v1.hsc31_si_thinker; TH=eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05; Q=logs/sst_hsmm_v1/v2q/queue.tsv
for spec in "lr|" "gru|" "disc|" "mlp|" "ch|" "nv|--mask-cert sq" "ncv|--mask-cert v" "nt|--mask-cert a" "nc|--mask-cert qN" "nr|--const-rel"; do
  m=${spec%%|*}; X=${spec#*|}; T=v2$m; TEST=1
  if [ $m = mlp ] || [ $m = ch ]; then [ $m = $better ] || TEST=0; fi
  [ $TEST = 1 ] && (cd experiments/sst_hsmm_v1 && bash make_pf_report.sh $T $ON $F/m_$m/params.json "$X" $TH > /dev/null)
  printf '%s\tTAG=%s ONLINE=%s PRM=%s XF="%s" GRID="0.85 0.80 0.75 0.70 0.65 0.60" TEST=%s bash experiments/sst_hsmm_v1/pf_pipe2.sh\n' $T $T $ON $F/m_$m/params.json "$X" $TEST >> $Q
  log "queued $T TEST=$TEST XF=$X"
done
wait
log "efficiency fits done"
