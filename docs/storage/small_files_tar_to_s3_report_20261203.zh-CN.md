# UniSS 小文件打包上 S3：执行报告（2026-12-03）

方案见 [small_files_tar_to_s3_plan.zh-CN.md](small_files_tar_to_s3_plan.zh-CN.md)。本次只做了打包、上传和校验，**没有删除任何本地文件**；删除由你按 §5 手动执行。

## 1. 结果

| 项 | 数值 |
|---|---|
| 时间 | 冒烟测试 18:55 UTC；正式运行 18:56 → 22:34 UTC（约 3 小时 38 分，`PAR=8`） |
| 目录 | 41 个（A 类 32 个，B 类 9 个），**41/41 校验通过（`VERIFY_OK`）**，0 个失败 |
| 文件 | 3,501,381 个，529.6 GB |
| S3 对象 | 108 个 tar 加 41 个索引，共 149 个对象，`s5cmd du` 显示 499.9 GiB |
| S3 位置 | `s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/jasonleeeli_backup/projects/UniSS/data_tar/` |
| 只读挂载 | `/opt/dlami/nvme/jasonleeeli/s3_ro/jasonleeeli_backup/projects/UniSS/data_tar/` |
| 本地索引和日志 | `/opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS/`（共 684 MB，是本次唯一写到 nvme 的内容） |
| 总日志 | `/opt/dlami/nvme/jasonleeeli/data_tar_index/run_AB.log`（`RUN_EXIT=0`） |

| 类 | 目录数 | 文件数 | 大小 | tar 数 |
|---|---:|---:|---:|---:|
| A（三篇论文都没用到，可以删本地） | 32 | 2,652,192 | 488.3 GB | 91 |
| B（训练数据或旧版本，本地暂留，由你决定） | 9 | 849,189 | 41.4 GB | 17 |

## 2. 校验方式

每个目录都做了两步校验：

1. **文件对账**：遍历本地源目录，每个普通文件都要在索引里出现，大小相同，并且索引里没有多出来的文件。41 个目录的结果都是 `problems=0 extra_in_index=0`。
2. **内容抽查**：通过 S3 只读挂载，从 tar 里随机读回 300 个文件（不足 300 个的目录读全部），和本地源文件逐个比对 sha256，全部一致。

每个目录的结果记在 `data_tar_index/UniSS/<目录>.log` 里，通过后写一个 `<目录>.VERIFY_OK` 标记。

## 3. 每个目录的明细

| 类 | 目录 | 文件数 | 大小 (GB) | tar 数 | S3 对象 |
|---|---|---:|---:|---:|---|
| A | `data/processed/simul_uniss_subsecond_v1/pilot_15shard` | 1,500,065 | 192.5 | 60 | `data_tar/data/processed/simul_uniss_subsecond_v1/pilot_15shard/shard-*.tar` |
| A | `eval_outputs/mist_w3po_v1/test_robust` | 419,222 | 108.1 | 1 | `data_tar/eval_outputs/mist_w3po_v1/test_robust.tar` |
| B | `data/ami_multispk_si_v1/e2e_gstar_zh2en_v1` | 291,357 | 11.7 | 4 | `data_tar/data/ami_multispk_si_v1/e2e_gstar_zh2en_v1/shard-*.tar` |
| B | `data/ami_multispk_si_v1/e2e_gstar_turns_v6` | 267,852 | 10.2 | 4 | `data_tar/data/ami_multispk_si_v1/e2e_gstar_turns_v6/shard-*.tar` |
| A | `eval_outputs/mist_w3po_v1/e8_xtranslator` | 168,846 | 16.8 | 1 | `data_tar/eval_outputs/mist_w3po_v1/e8_xtranslator.tar` |
| B | `data/ami_multispk_si_v1/e2e_gstar_v1` | 81,400 | 1.8 | 1 | `data_tar/data/ami_multispk_si_v1/e2e_gstar_v1/shard-*.tar` |
| A | `eval_outputs/mist_w3po_v1/combo` | 80,677 | 20.6 | 1 | `data_tar/eval_outputs/mist_w3po_v1/combo.tar` |
| B | `data/ami_multispk_si_v1/e2e_gstar_stream_v1` | 54,326 | 0.2 | 1 | `data_tar/data/ami_multispk_si_v1/e2e_gstar_stream_v1/shard-*.tar` |
| A | `eval_outputs/mist_w3po_v1/k5` | 50,333 | 12.6 | 1 | `data_tar/eval_outputs/mist_w3po_v1/k5.tar` |
| A | `eval_outputs/mist_w3po_v1/b_abs_seed2` | 49,359 | 12.3 | 1 | `data_tar/eval_outputs/mist_w3po_v1/b_abs_seed2.tar` |
| A | `eval_outputs/mist_w3po_v1/voice_seeds34` | 44,612 | 8.9 | 1 | `data_tar/eval_outputs/mist_w3po_v1/voice_seeds34.tar` |
| B | `data/turns_v9_20261104/audio` | 41,156 | 3.0 | 1 | `data_tar/data/turns_v9_20261104/audio.tar` |
| B | `data/turns_v9_20261104/post` | 41,156 | 0.0 | 1 | `data_tar/data/turns_v9_20261104/post.tar` |
| A | `data/game_esports_si_v1` | 38,023 | 1.7 | 1 | `data_tar/data/game_esports_si_v1.tar` |
| A | `eval_outputs/mist_w3po_v1/abs_c` | 36,205 | 8.9 | 1 | `data_tar/eval_outputs/mist_w3po_v1/abs_c.tar` |
| A | `eval_outputs/mist_w3po_v1/wave15` | 36,203 | 11.6 | 1 | `data_tar/eval_outputs/mist_w3po_v1/wave15.tar` |
| A | `eval_outputs/mist_w3po_v1/wave17` | 32,925 | 23.6 | 1 | `data_tar/eval_outputs/mist_w3po_v1/wave17.tar` |
| B | `data/ami_multispk_si_v1/e2e_v0` | 32,066 | 7.6 | 3 | `data_tar/data/ami_multispk_si_v1/e2e_v0/shard-*.tar` |
| A | `eval_outputs/mist_w3po_v1/d1` | 28,002 | 6.5 | 1 | `data_tar/eval_outputs/mist_w3po_v1/d1.tar` |
| A | `eval_outputs/mist_w3po_v1/wave2_S1` | 26,340 | 6.8 | 1 | `data_tar/eval_outputs/mist_w3po_v1/wave2_S1.tar` |
| A | `eval_outputs/mist_w3po_v1/b_abs` | 23,039 | 5.4 | 1 | `data_tar/eval_outputs/mist_w3po_v1/b_abs.tar` |
| B | `data/si_spont_v1` | 20,687 | 4.1 | 1 | `data_tar/data/si_spont_v1.tar` |
| A | `eval_outputs/mist_w3po_v1/wallclock_v11` | 20,135 | 4.9 | 1 | `data_tar/eval_outputs/mist_w3po_v1/wallclock_v11.tar` |
| B | `data/online_v6_20261031` | 19,189 | 2.8 | 1 | `data_tar/data/online_v6_20261031.tar` |
| A | `eval_outputs/mist_w3po_v1/oracle_voice` | 18,099 | 4.3 | 1 | `data_tar/eval_outputs/mist_w3po_v1/oracle_voice.tar` |
| A | `eval_outputs/mist_w3po_v1/k2` | 16,464 | 4.2 | 1 | `data_tar/eval_outputs/mist_w3po_v1/k2.tar` |
| A | `eval_outputs/mist_w3po_v1/k3` | 16,458 | 4.2 | 1 | `data_tar/eval_outputs/mist_w3po_v1/k3.tar` |
| A | `data/open_voicecond_v1/bench` | 12,765 | 7.6 | 1 | `data_tar/data/open_voicecond_v1/bench.tar` |
| A | `eval_outputs/mist_w3po_v1/voicecond_idea1` | 7,022 | 1.7 | 1 | `data_tar/eval_outputs/mist_w3po_v1/voicecond_idea1.tar` |
| A | `eval_outputs/mist_w3po_v1/wave1_K2K3K5` | 6,830 | 1.6 | 1 | `data_tar/eval_outputs/mist_w3po_v1/wave1_K2K3K5.tar` |
| A | `data/open_voicecond_v1/bench_dev` | 6,442 | 5.1 | 1 | `data_tar/data/open_voicecond_v1/bench_dev.tar` |
| A | `data/open_voicecond_v1/ood_single_v1` | 5,238 | 1.5 | 1 | `data_tar/data/open_voicecond_v1/ood_single_v1.tar` |
| A | `eval_outputs/mist_w3po_v1/wave1_K1K4` | 2,268 | 0.4 | 1 | `data_tar/eval_outputs/mist_w3po_v1/wave1_K1K4.tar` |
| A | `data/open_voicecond_v1/realsi_noisy_v1` | 1,564 | 0.7 | 1 | `data_tar/data/open_voicecond_v1/realsi_noisy_v1.tar` |
| A | `eval_outputs/mist_w3po_v1/devU` | 1,208 | 0.2 | 1 | `data_tar/eval_outputs/mist_w3po_v1/devU.tar` |
| A | `eval_outputs/mist_w3po_v1/game_muffle_v1` | 1,099 | 0.3 | 1 | `data_tar/eval_outputs/mist_w3po_v1/game_muffle_v1.tar` |
| A | `eval_outputs/mist_w3po_v1/idea6_test` | 711 | 0.3 | 1 | `data_tar/eval_outputs/mist_w3po_v1/idea6_test.tar` |
| A | `eval_outputs/mist_w3po_v1/k5.superseded_a` | 679 | 0.2 | 1 | `data_tar/eval_outputs/mist_w3po_v1/k5.superseded_a.tar` |
| A | `eval_outputs/mist_w3po_v1/idea6_e2e` | 519 | 1.7 | 1 | `data_tar/eval_outputs/mist_w3po_v1/idea6_e2e.tar` |
| A | `eval_outputs/mist_w3po_v1/voicecond_bench` | 427 | 0.2 | 1 | `data_tar/eval_outputs/mist_w3po_v1/voicecond_bench.tar` |
| A | `eval_outputs/mist_w3po_v1/voicecond_idea2` | 413 | 13.0 | 1 | `data_tar/eval_outputs/mist_w3po_v1/voicecond_idea2.tar` |

说明：
- 分片目录（`pilot_15shard`、`ami_multispk_si_v1/e2e_*`）每片约 3 GiB，命名为 `shard-00000.tar` 起。小于 3 GiB 的训练集也只有 1 片，但用的仍是分片的目录结构。
- 索引在 S3 上的位置是 `data_tar/_index/<目录>.index.tsv`，本地另有一份。

## 4. 执行中的情况

- **速度比预期慢**：每个打包进程大多时间处于 D 状态，只有 20–30 MB/s。原因是同一时间有 vLLM 进程（24 个处于 D 状态）和 umount 在争用 nvme，整卷只有约 1,100 次读/秒，单次读延迟偏高。`pilot_15shard`（150 万个文件）一个目录就用了 3 小时 37 分，其余 40 个目录在 2 小时内完成。
- **nvme 用量没有增加**：tar 只在内存里流式上传。nvme 上只多了 684 MB 的索引和日志，比预计的 350 MB 多，因为另外还写了日志。
- **没有改动你正在删的目录**：`wave5/7/10/11/12/13/14/16`、`wave6_disen`、`wave3_combos`、`data/open_voicecond_v1/idea2` 不在打包清单里。这些目录在 S3 的 `jasonleeeli_backup/projects/UniSS/` 下还有迁移时的逐文件备份，已确认 11 个目录都在。
- 磁盘状态：开始时 28T 中可用 3.7T（87%）。结束时（22:40 UTC）可用 5.6T（79%），inode 使用 42%。这期间可用空间的增加来自你和其他人的删除，打包本身不释放空间。

## 5. 下一步（由你手动执行）

### 5.1 删除 A 类本地副本（约 265 万个文件、488 GB）

先确认 A 类目录没有被正在运行的任务使用，然后执行：

```bash
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
IDX=/opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS
grep -vE '^\s*(#|$)' scripts/storage/pack_list_A.txt | awk '{print $1}' > /opt/dlami/nvme/jasonleeeli/data_tar_index/delete_A.txt
echo eval_outputs/mist_w3po_v1/k5.superseded_a >> /opt/dlami/nvme/jasonleeeli/data_tar_index/delete_A.txt
while read d; do [ -e "$IDX/$d.VERIFY_OK" ] || { echo "NOT VERIFIED: $d"; continue; }; echo "$d"; done < /opt/dlami/nvme/jasonleeeli/data_tar_index/delete_A.txt   # 先看一眼
while read d; do
  [ -e "$IDX/$d.VERIFY_OK" ] || continue
  find "$d" -mindepth 1 -maxdepth 1 -print0 | xargs -0 -r -P 32 -n 1 rm -rf --
  rm -rf -- "$d"
done < /opt/dlami/nvme/jasonleeeli/data_tar_index/delete_A.txt
```

B 类本地目前先保留。要删时把清单换成 `pack_list_B.txt`，用同样的命令。

### 5.2 打包后怎么读

```bash
TR=/opt/dlami/nvme/jasonleeeli/s3_ro/jasonleeeli_backup/projects/UniSS/data_tar
I=/opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS
python3.12 scripts/storage/tar_index_tool.py ls  $I/eval_outputs/mist_w3po_v1/k5.index.tsv | head
python3.12 scripts/storage/tar_index_tool.py cat $TR $I/eval_outputs/mist_w3po_v1/k5.index.tsv eval_outputs/mist_w3po_v1/k5/<文件> > /tmp/x.wav
```

在 Python 里读：`TarIndex(TR, index).read(relpath)`。只解出一部分用 `extract`。整个目录还原：在项目根目录对每个 tar 执行 `tar -xf`。详见方案 §7。

### 5.3 可以继续做的

1. **`eval_outputs/mist_w3po_v1/speech`**（1.39 TB，527 万个文件）里有 89 个子目录，论文材料和正在跑的实验都没用到，共 115 万个文件、352 GB。清单已经写好：`scripts/storage/pack_list_C_speech.txt`，可以用同一个脚本打包（`LIST=scripts/storage/pack_list_C_speech.txt DRY_RUN=0 PAR=8`）。
2. **自己的大文件，已和 S3 核对、可以直接删**：175 个，约 490 GB。主要是 `r1/r5/r7/r10/models` 下合并后的模型，加 8 个 `talker_*` ckpt。清单是 `/opt/dlami/nvme/jasonleeeli/data_tar_index/own_bigfiles_delete_ready.txt`，删除命令：`tr '\n' '\0' < 清单 | xargs -0 rm -f --`。
3. **`speech_model_backup` 里剩下的大文件，已和 S3 核对**：348 个，约 1.35 TB，是别人的数据。清单是 `/opt/dlami/nvme/jasonleeeli/data_tar_index/speech_model_backup_verified_in_s3.txt`，删之前先通知 stevehguo 和 zezhongjin。

## 6. nvme 整体占用（22:00 UTC 前后的 du 结果）

| 顶层目录 | TB | 说明 |
|---|---:|---|
| `zezhongjin` | 4.16 | `same_lang_s5_full_1118` 2.09、`p4_data` 1.43 |
| `zezhong` | 3.71 | `s5_data_create` 2.08、`simalign` 0.82、`hy3-tpu-h200` 0.56 |
| `jasonleeeli` | 3.03 | `projects` 2.81 |
| `speech_model_backup` | 2.56 | 统计时的值，之后有人删过 |
| `s5_ready_merged` | 1.52 | |
| `output` | 1.37 | zezhongjin 0.79、stevehguo 0.58 |
| `kenxsong.hostbak` | 0.95 | |
| `zeyangsong_share` | 统计未完成 | 没有大于 2 GB 的文件，全是小文件 |

其他人目录里大于 2 GB 的文件还有约 3.33 TB，都没有和 S3 核对过，处理前要先和本人确认。
