#!/usr/bin/env bash
# Stage the AMI Chinese data used by MIST (translations, QC, synthesized Chinese speech, Talker-redubbed Chinese
# meetings, diarization, training rows and test windows) for a private Hugging Face dataset repo. Only what cannot be
# rebuilt from the public AMI release is staged: no AMI source audio, no cut window audio (the build scripts in
# docs/reproduce/MIST_reproduction.zh-CN.md §5 regenerate those). Local files are hard-linked, backup files copied,
# packed run dirs are extracted from their backup tars without audio.
# Usage: STAGE=<dir> bash scripts/hf/stage_ami_zh.sh      (re-run safe; never overwrites a staged file)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
J=$(cd "$REPO/../.." && pwd)
B=$J/s3_ro/jasonleeeli_backup/projects/UniSS
TARS=$B/data_tar
STAGE=${STAGE:?set STAGE}
D=data/ami_multispk_si_v1
cd "$REPO"; mkdir -p "$STAGE"

src_of() { if [ -e "$1" ]; then echo "$1"; elif [ -e "$B/$1" ]; then echo "$B/$1"; else echo "MISSING $1" >&2; return 1; fi; }
put() {   # put <src rel. to repo> <dst rel. to stage>
  local s; s=$(src_of "$1"); local d=$STAGE/$2
  if [ -d "$s" ]; then
    (cd "$s" && find -L . -type f -print0) | while IFS= read -r -d '' f; do
      [ -e "$d/$f" ] && continue; mkdir -p "$(dirname "$d/$f")"; ln "$s/$f" "$d/$f" 2>/dev/null || cp -pL "$s/$f" "$d/$f"; done
  else
    [ -e "$d" ] && return 0; mkdir -p "$(dirname "$d")"; ln "$s" "$d" 2>/dev/null || cp -pL "$s" "$d"
  fi
  echo "staged $2"
}
tarx_noaudio() {   # tarx_noaudio <run dir name>: non-audio members of the packed run dir -> stage (uses the tar index)
  local n=$1 d=$STAGE/ami_multispk_si_v1/$1 idx=$J/data_tar_index/UniSS/$D/$1.index.tsv
  [ -e "$d/.complete" ] && { echo "staged $n (tar, done before)"; return 0; }
  local tmp=$STAGE/.tarx_tmp/$n; mkdir -p "$tmp"
  awk -F'\t' -v a="$D/$n/audio/" 'NR>1 && $7=="file" && index($1,a)!=1 && $1 !~ /\.(wav|flac)$/ {print $2"\t"$1}' "$idx" \
    | sort > "$tmp.members.tsv"
  for sh in $(cut -f1 "$tmp.members.tsv" | sort -u); do
    # exclude patterns are cheap; a -T member list of 50k+ names makes tar match quadratically
    tar -xf "$TARS/$sh" -C "$tmp" --wildcards --exclude="$D/$n/audio/*" --exclude='*.wav' --exclude='*.flac'
  done
  # post/ holds one small posterior file per window (50k-230k files): ship it as one post.tar instead
  mkdir -p "$d"
  for x in "$tmp/$D/$n"/*; do
    b=$(basename "$x")
    if [ "$b" = post ]; then tar -cf "$d/post.tar" -C "$tmp/$D/$n" post; else command mv -f "$x" "$d/"; fi
  done
  touch "$d/.complete"
  echo "staged $n (from tar, $(wc -l < "$tmp.members.tsv") non-audio files; post/ packed as post.tar)"
}
O=ami_multispk_si_v1
put $D/meetings.json                 $O/meetings.json
put $D/en_norm_v1.jsonl              $O/en_norm_v1.jsonl
put $D/annotations/ihm_all           $O/annotations/ihm_all
put $D/index                         $O/index
put $D/shards/target_ihm_en_zh       $O/shards/target_ihm_en_zh
put $D/session_audio/zh_mix_v8       $O/session_audio/zh_mix_v8
put $D/zh_mix_v8                     $O/zh_mix_v8
put $D/zh_mix_v6/exclude.jsonl       $O/zh_mix_v6/exclude.jsonl
put $D/zh_fa_v6                      $O/zh_fa_v6
put $D/diar                          $O/diar
put $D/e2e_gstar_bidir_v2            $O/e2e_gstar_bidir_v2
put $D/e2e_gstar_stream_zh2en_v1     $O/e2e_gstar_stream_zh2en_v1
put $D/e2e_gstar_stream_bidir_v2/rows_train.jsonl               $O/e2e_gstar_stream_bidir_v2/rows_train.jsonl
put $D/e2e_gstar_stream_bidir_v2/rows_train.jsonl.manifest.json $O/e2e_gstar_stream_bidir_v2/rows_train.jsonl.manifest.json
for n in e2e_v0 e2e_gstar_v1 e2e_gstar_zh2en_v1 e2e_gstar_stream_v1; do tarx_noaudio $n; done
echo "STAGE_DONE $(du -sh "$STAGE" | cut -f1)"
