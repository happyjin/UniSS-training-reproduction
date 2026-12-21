#!/bin/bash
# Usage: cleanroom.sh <command...>
# "New machine" view for the 2026-12-21 full reproduction run. In a private mount
# namespace, every author-machine location the guides use is replaced by a fresh
# directory under work/repro_full (start empty, filled only by following the guides):
# the repo path shows the fresh GitHub clone; conda_envs/venvs/models/caches/tools are
# the fresh ones; S3 mounts, tar indexes and HF staging dirs are empty.
set -e
J=/opt/dlami/nvme/jasonleeeli; R=$J/work/repro_full
[ -d "$R/UniSS/.git" ] || { echo "no clone" >&2; exit 2; }
exec unshare --mount --propagation private bash -c '
set -e
J=/opt/dlami/nvme/jasonleeeli; R=$J/work/repro_full; E=$R/empty
mount --bind $R/UniSS $J/projects/UniSS
for d in conda_envs venvs local_models models evaluation_models evaluation_deps datasets CVSS cache softwares tools; do
  mount --bind $R/$d $J/$d
done
mount --bind $R/root_cache /root/.cache
for d in $J/s3_ro $J/data_tar_index $J/work/hf_stage_spont $J/work/hf_stage_timing $J/work/hf_logs $J/work/mist_w3po_v1 $J/work/repro_clean $J/claude_backup $J/s3_live_sync $J/logs_restore_20261203 $J/logs_mount_s3 $J/UniSS; do
  [ -d "$d" ] && mount --bind $E "$d"
done
cd $J/projects/UniSS
exec "$@"' cleanroom "$@"
