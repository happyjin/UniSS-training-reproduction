#!/usr/bin/env bash
# Read-only mount of the S3 backup (speech_model_backup/jasonleeeli/) at /opt/dlami/nvme/jasonleeeli/s3_ro.
# Large, rarely used files (old checkpoints, baseline models, old eval outputs) are read from here instead of copied.
# Not for envs (no exec bits/symlinks on S3) or for writes. Rerun after a reboot.
#   bash scripts/backup/mount_s3_ro.sh          # mount
#   umount /opt/dlami/nvme/jasonleeeli/s3_ro     # unmount
set -euo pipefail
MNT=/opt/dlami/nvme/jasonleeeli/s3_ro
LOG=/opt/dlami/nvme/jasonleeeli/logs_mount_s3
mkdir -p "$MNT" "$LOG"
if mountpoint -q "$MNT"; then echo "already mounted: $MNT"; exit 0; fi
mount-s3 --read-only --region ap-southeast-3 --prefix speech_model_backup/jasonleeeli/ \
  --metadata-ttl 300 --log-directory "$LOG" stevehguo-ap-southeast-3 "$MNT"
echo "mounted: $MNT"
