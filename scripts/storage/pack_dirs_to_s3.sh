#!/usr/bin/env bash
# Pack directories of many small files into one tar each, streamed straight to S3
# (no local tar file, so it needs no nvme space), then verify through the read-only mount.
#
#   LIST=scripts/storage/pack_list_A.txt DRY_RUN=0 PAR=4 bash scripts/storage/pack_dirs_to_s3.sh
#
# LIST: one directory per line, relative to the UniSS project root (# comments allowed).
# For each DIR it writes
#   s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/packed_tars/UniSS/DIR.tar
#   s3://.../packed_tars/UniSS/DIR.index.tsv
#   local index  $IDX_ROOT/DIR.index.tsv, log $IDX_ROOT/DIR.log, marker $IDX_ROOT/DIR.VERIFY_OK
# It never deletes or changes the source and never overwrites an S3 object (s5cmd pipe -n,
# plus an explicit existence check). Deleting the local copy is left to the user, and only
# for directories that have a .VERIFY_OK marker.
set -euo pipefail

PROJ=/opt/dlami/nvme/jasonleeeli/projects/UniSS
S5=/opt/dlami/nvme/jasonleeeli/s3_live_sync/s5cmd
PY=/usr/bin/python3.12
S3_PREFIX=s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/packed_tars/UniSS
MOUNT_PREFIX=/opt/dlami/nvme/jasonleeeli/s3_ro/packed_tars/UniSS
IDX_ROOT=${IDX_ROOT:-/opt/dlami/nvme/jasonleeeli/packed_tars_index/UniSS}
LIST=${LIST:?set LIST=path/to/list.txt}
DRY_RUN=${DRY_RUN:-1}
PAR=${PAR:-4}
SAMPLE=${SAMPLE:-300}

pack_one() {
  local rel=$1
  local src=$PROJ/$rel parent name idx log key
  parent=$(dirname "$src"); name=$(basename "$src")
  idx=$IDX_ROOT/$rel.index.tsv; log=$IDX_ROOT/$rel.log; key=$S3_PREFIX/$rel.tar
  if [ ! -d "$src" ] || [ -L "$src" ]; then echo "SKIP not a real dir: $rel"; return 0; fi
  if [ -e "$IDX_ROOT/$rel.VERIFY_OK" ]; then echo "SKIP already verified: $rel"; return 0; fi
  if [ -e "$idx" ]; then echo "REFUSE local index exists (earlier attempt?): $idx"; return 1; fi
  if "$S5" ls "$key" >/dev/null 2>&1; then echo "REFUSE S3 object exists: $key"; return 1; fi
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN would pack $src -> $key"; return 0; fi
  mkdir -p "$(dirname "$idx")"
  echo "START $(date -Is) $rel" >> "$log"
  "$PY" "$PROJ/scripts/storage/tar_pack_index.py" --root "$parent" --name "$name" --index "$idx" 2>>"$log" \
    | "$S5" pipe -n -p 256 -c 16 "$key" >>"$log" 2>&1
  "$S5" cp -n "$idx" "$S3_PREFIX/$rel.index.tsv" >>"$log" 2>&1
  # end-to-end check: tree vs index, then sampled members read back from S3 via the mount
  if "$PY" "$PROJ/scripts/storage/tar_index_tool.py" verify "$MOUNT_PREFIX/$rel.tar" "$idx" "$parent" --sample "$SAMPLE" >>"$log" 2>&1; then
    date -Is > "$IDX_ROOT/$rel.VERIFY_OK"; echo "OK $rel"
  else
    echo "VERIFY_FAILED $rel (see $log)"; return 1
  fi
}
export -f pack_one
export PROJ S5 PY S3_PREFIX MOUNT_PREFIX IDX_ROOT DRY_RUN SAMPLE

grep -vE '^\s*(#|$)' "$LIST" | xargs -r -P "$PAR" -I{} bash -c 'pack_one "$@"' _ {}
