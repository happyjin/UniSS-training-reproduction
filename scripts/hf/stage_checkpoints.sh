#!/usr/bin/env bash
# Stage every self-trained model used by the three papers (QABC v19, MIST v22, SST-HSMM v3) into one folder laid out
# like the Hugging Face repo, then upload it (scripts/hf/upload_folder.py). Local NVMe files are hard-linked, files on
# the backup mount are copied, five MIST Talker exports are extracted from their backup tars.
# Usage: STAGE=<dir> bash scripts/hf/stage_checkpoints.sh      (refuses to overwrite a staged file; re-run safe)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
J=$(cd "$REPO/../.." && pwd)                                # workspace root
B=$J/s3_ro/jasonleeeli_backup/projects/UniSS                # read-only backup mount
TARS=$B/data_tar
STAGE=${STAGE:?set STAGE}
cd "$REPO"
mkdir -p "$STAGE"

src_of() { if [ -e "$1" ]; then echo "$1"; elif [ -e "$B/$1" ]; then echo "$B/$1"; else echo "MISSING $1" >&2; return 1; fi; }
# put <src path rel. to repo> <dst rel. to stage>: dir or file; hard link when on the same fs, else copy
put() {
  local s; s=$(src_of "$1"); local d=$STAGE/$2
  if [ -d "$s" ]; then
    (cd "$s" && find . -type f ! -name '*.pyc' ! -path '*/__pycache__/*' -print0) | while IFS= read -r -d '' f; do
      [ -e "$d/$f" ] && continue; mkdir -p "$(dirname "$d/$f")"; ln "$s/$f" "$d/$f" 2>/dev/null || cp -p "$s/$f" "$d/$f"; done
  else
    [ -e "$d" ] && return 0; mkdir -p "$(dirname "$d")"; ln "$s" "$d" 2>/dev/null || cp -p "$s" "$d"
  fi
  echo "staged $2"
}
# tarx <tar rel. to data_tar> <member dir inside tar> <dst rel. to stage>
tarx() {
  local d=$STAGE/$3
  [ -e "$d/.complete" ] && { echo "staged $3 (tar, done before)"; return 0; }
  local tmp=$STAGE/.tarx_tmp; mkdir -p "$tmp"
  tar -xf "$TARS/$1" -C "$tmp" "$2"
  mkdir -p "$(dirname "$d")"; command mv -f "$tmp/$2" "$d"; touch "$d/.complete"
  echo "staged $3 (from tar)"
}

CK=checkpoints/uniss_qwen3_omni_v1; CM=checkpoints/mist_w3po_v1
EU=eval_outputs/uniss_qwen3_omni_v1; EM=eval_outputs/mist_w3po_v1; TC=$EM/talker_crf

# shared: base Talker T1c
put $EU/si_t1c_20261021T181440Z/autoext/export_1500 shared/talker_t1c

# QABC: five adapter LoRAs (step 200), prior head
put $CK/thinker_op_v3_20261023T213631Z/iter_0000200  qabc/thinker_lora/op_v3_s0/iter_0000200
put $CK/thinker_op_v3_20261023T213631Z/iter_0000400  qabc/thinker_lora/op_v3_s0/iter_0000400   # dev checkpoint selection / 4-ckpt ablation
put $CK/thinker_op_v3_20261023T213631Z/iter_0000600  qabc/thinker_lora/op_v3_s0/iter_0000600   # dev checkpoint selection / 4-ckpt ablation
put $CK/thinker_op_v3_20261023T213631Z/iter_0000800  qabc/thinker_lora/op_v3_s0/iter_0000800   # dev checkpoint selection / 4-ckpt ablation
put $CK/thinker_op_v3s1_20261025T143042Z/iter_0000200 qabc/thinker_lora/op_v3_s1/iter_0000200
put $CK/thinker_op_v3s2_20261025T143042Z/iter_0000200 qabc/thinker_lora/op_v3_s2/iter_0000200
put $CK/thinker_op_v3s3_20261031/iter_0000200          qabc/thinker_lora/op_v3_s3/iter_0000200
put $CK/thinker_op_v3s4_20261031/iter_0000200          qabc/thinker_lora/op_v3_s4/iter_0000200
put docs/reproduce/artifacts/qabc/data/unist_simul_thinker_v1/p1/heads/head_cons_all.pt qabc/prior_head/head_cons_all.pt

# MIST: Thinker LoRAs (last step of each run), deadline Thinker, A' Thinkers (LoRA + extra, no optimizer)
put $CK/thinker_gstar_o2_20261029b/iter_0002000            mist/thinker_lora/thinker_gstar_o2_20261029b/iter_0002000
put $CK/thinker_gstar_o2nosd_20261029b/iter_0002000        mist/thinker_lora/thinker_gstar_o2nosd_20261029b/iter_0002000
put $CK/thinker_gstar_s2dl_20261029b/iter_0003000          mist/thinker_lora/thinker_gstar_s2dl_20261029b/iter_0003000
put $CK/thinker_gstar_s2dl_zh2en_3k_20261030/iter_0003000  mist/thinker_lora/thinker_gstar_s2dl_zh2en_3k_20261030/iter_0003000
put $CK/thinker_gstar_s2dlnosd_en2zh_v8/iter_0003000       mist/thinker_lora/thinker_gstar_s2dlnosd_en2zh_v8/iter_0003000
put $CK/thinker_gstar_s2dlnosd_zh2en_v8/iter_0003000       mist/thinker_lora/thinker_gstar_s2dlnosd_zh2en_v8/iter_0003000
put $CM/joint_v8h6k_20261113T073658Z/iter_0006000          mist/thinker_lora/joint_v8h6k_20261113T073658Z/iter_0006000
for f in lora.pt extra.pt DONE; do
  put $EM/crf/train/crf_v2p_20261110T075131Z/ckpt/step_03000/$f   mist/a_prime/crf_v2p_20261110T075131Z/step_03000/$f
  put $EM/crf/train/en2zh_v2p_20261112T204539Z/ckpt/step_02000/$f mist/a_prime/en2zh_v2p_20261112T204539Z/step_02000/$f
done

# MIST: Talker exports (Zh->En step 1200 = export, En->Zh step 400 = export_i0400)
put $TC/talker_plem_20261111T001759Z/export             mist/talker/talker_plem_20261111T001759Z/export
put $TC/talker_plem_en2zh_20261114T045019Z/export_i0400 mist/talker/talker_plem_en2zh_20261114T045019Z/export_i0400
put $TC/talker_bon_20261111T062620Z/export              mist/talker/talker_bon_20261111T062620Z/export
put $TC/talker_plem_zh2en_b01_v21/export                mist/talker/talker_plem_zh2en_b01_v21/export
put $TC/talker_plem_en2zh_b01_v21/export_i0400          mist/talker/talker_plem_en2zh_b01_v21/export_i0400
put $TC/talker_local_zh2en_v23/export                   mist/talker/talker_local_zh2en_v23/export
put $TC/talker_local_en2zh_v23/export_i0400             mist/talker/talker_local_en2zh_v23/export_i0400
tarx $TC/talker_bon_en2zh_v22.tar      $TC/talker_bon_en2zh_v22/export_i0400      mist/talker/talker_bon_en2zh_v22/export_i0400
for b in b02 b04; do
  tarx $TC/talker_plem_zh2en_${b}_v21.tar $TC/talker_plem_zh2en_${b}_v21/export      mist/talker/talker_plem_zh2en_${b}_v21/export
  tarx $TC/talker_plem_en2zh_${b}_v21.tar $TC/talker_plem_en2zh_${b}_v21/export_i0400 mist/talker/talker_plem_en2zh_${b}_v21/export_i0400
done

# SST-HSMM: voice encoder, voice filter, encoder adapter (+ the wise05 json), LM adapter, verifier LoRA
put $EM/voicecond_idea1/m2/ctrl/encoder.pt                sst_hsmm/voice_encoder/encoder.pt
put eval_outputs/voice_onset_v1/p1/train/model.pt          sst_hsmm/voice_filter/model.pt
for f in adapters_final.pt adapters_final.json; do put $EM/wave17/run_enc/$f sst_hsmm/enc_adapter/run_enc/$f; done
put $EM/wave17/run_enc_wise05/adapters_final.json          sst_hsmm/enc_adapter/run_enc_wise05/adapters_final.json
for f in adapters_final.pt adapters_final.json; do put $EM/wave14/run_unist/$f sst_hsmm/lm_adapter/run_unist/$f; done
put eval_outputs/sst_hsmm_v1/v/lora/a1.0000                sst_hsmm/verifier_lora/a1.0000

# .complete markers and .tarx_tmp stay in the stage; the uploader ignores them
echo "STAGE_DONE $(du -sh "$STAGE" | cut -f1)"
