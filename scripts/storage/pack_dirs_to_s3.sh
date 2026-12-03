#!/usr/bin/env bash
# Pack small-file directories of the UniSS project into tars streamed straight from local
# nvme to S3 (no local tar file), into the project's data_tar/ folder on S3, then verify
# end to end through the read-only S3 mount.
#
#   LIST=scripts/storage/pack_list_A.txt DRY_RUN=0 PAR=4 bash scripts/storage/pack_dirs_to_s3.sh
#
# LIST lines:  REL [SHARD_SIZE]      (# comments allowed)
#   REL         directory relative to the UniSS project root
#   SHARD_SIZE  0 or omitted -> data_tar/REL.tar (one tar, for archives)
#               e.g. 3G      -> data_tar/REL/shard-00000.tar ... (for training data)
# Outputs
#   S3     $S3_ROOT/REL.tar  or  $S3_ROOT/REL/shard-*.tar,  index  $S3_ROOT/_index/REL.index.tsv
#   mount  $MOUNT_ROOT/...   (same paths, read-only)
#   local  $IDX_ROOT/REL.index.tsv, REL.log, REL.VERIFY_OK
# Never deletes or changes the source; never overwrites an S3 object or a local index.
# Deleting the local copy is left to the user, only for directories with a .VERIFY_OK marker.
set -euo pipefail

PROJ=/opt/dlami/nvme/jasonleeeli/projects/UniSS
S5=/opt/dlami/nvme/jasonleeeli/s3_live_sync/s5cmd
PY=/usr/bin/python3.12
S3_ROOT=s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/jasonleeeli_backup/projects/UniSS/data_tar
MOUNT_ROOT=/opt/dlami/nvme/jasonleeeli/s3_ro/jasonleeeli_backup/projects/UniSS/data_tar
IDX_ROOT=${IDX_ROOT:-/opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS}
LIST=${LIST:?set LIST=path/to/list.txt}
DRY_RUN=${DRY_RUN:-1}
PAR=${PAR:-4}
SAMPLE=${SAMPLE:-300}

pack_one() {
  local rel=$1 shard=${2:-0}
  local src=$PROJ/$rel idx=$IDX_ROOT/$rel.index.tsv log=$IDX_ROOT/$rel.log target
  if [ "$shard" = 0 ]; then target=$S3_ROOT/$rel.tar; else target=$S3_ROOT/$rel/; fi
  if [ ! -d "$src" ] || [ -L "$src" ]; then echo "SKIP not a real dir: $rel"; return 0; fi
  if [ -e "$IDX_ROOT/$rel.VERIFY_OK" ]; then echo "SKIP already verified: $rel"; return 0; fi
  if [ -e "$idx" ]; then echo "REFUSE local index exists (earlier attempt?): $idx"; return 1; fi
  if [ "$shard" = 0 ]; then
    if "$S5" ls "$target" >/dev/null 2>&1; then echo "REFUSE S3 object exists: $target"; return 1; fi
  else
    if "$S5" ls "${target}*" >/dev/null 2>&1; then echo "REFUSE S3 prefix not empty: $target"; return 1; fi
  fi
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN would pack $src (shard=$shard) -> $target"; return 0; fi
  mkdir -p "$(dirname "$idx")"
  echo "START $(date -Is) $rel shard=$shard" >> "$log"
  "$PY" "$PROJ/scripts/storage/tar_pack_index.py" --root "$PROJ" --name "$rel" --dest "$S3_ROOT" \
      --index "$idx" --shard-size "$shard" --s5cmd "$S5" >>"$log" 2>&1
  "$S5" cp -n "$idx" "$S3_ROOT/_index/$rel.index.tsv" >>"$log" 2>&1
  if "$PY" "$PROJ/scripts/storage/tar_index_tool.py" verify "$MOUNT_ROOT" "$idx" "$PROJ" "$rel" --sample "$SAMPLE" >>"$log" 2>&1; then
    date -Is > "$IDX_ROOT/$rel.VERIFY_OK"; echo "OK $rel"
  else
    echo "VERIFY_FAILED $rel (see $log)"; return 1
  fi
}
export -f pack_one
export PROJ S5 PY S3_ROOT MOUNT_ROOT IDX_ROOT DRY_RUN SAMPLE

grep -vE '^\s*(#|$)' "$LIST" | xargs -r -P "$PAR" -L 1 bash -c 'pack_one "$@"' _
