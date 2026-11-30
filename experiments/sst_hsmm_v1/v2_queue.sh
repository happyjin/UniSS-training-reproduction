#!/usr/bin/env bash
# change 69: queue runner. Lines of $Q = "<name><TAB><command>" (appendable while running); at most $K items run at once; an item runs
# once (state files in $SD: <name>.started / <name>.rc). Stops when $SD/STOP exists and nothing runs, or when every listed item is
# finished and $SD/CLOSED exists.  setsid nohup bash experiments/sst_hsmm_v1/v2_queue.sh > logs/sst_hsmm_v1/v2_queue.log 2>&1 &
set -o pipefail   # no -u: empty associative arrays (bash 4.2)
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
Q=${Q:-logs/sst_hsmm_v1/v2q/queue.tsv}; SD=${SD:-logs/sst_hsmm_v1/v2q}; K=${K:-3}
mkdir -p $SD; touch $Q
log() { echo "$(TZ=Europe/Prague date '+%F %T %Z') $*"; }
declare -A PID
while true; do
  for n in "${!PID[@]}"; do
    if ! kill -0 "${PID[$n]}" 2>/dev/null; then wait "${PID[$n]}"; rc=$?; echo $rc > $SD/$n.rc; log "finished $n rc=$rc"; unset "PID[$n]"; fi
  done
  [ -e $SD/STOP ] && [ ${#PID[@]} = 0 ] && { log "STOP"; exit 0; }
  pending=0
  while IFS=$'\t' read -r n cmd; do
    [ -z "$n" ] && continue; case "$n" in \#*) continue;; esac
    [ -e $SD/$n.started ] && continue
    pending=1
    if [ ${#PID[@]} -lt $K ] && [ ! -e $SD/STOP ]; then
      touch $SD/$n.started
      setsid nohup bash -c "$cmd" > $SD/$n.log 2>&1 < /dev/null 8>&- 9>&- &
      PID[$n]=$!; log "started $n pid ${PID[$n]}"
    fi
  done < $Q
  [ $pending = 0 ] && [ ${#PID[@]} = 0 ] && [ -e $SD/CLOSED ] && { log "all done"; exit 0; }
  sleep 30
done
