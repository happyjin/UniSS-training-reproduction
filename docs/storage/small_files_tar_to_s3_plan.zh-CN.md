# UniSS 小文件打包上 S3 方案（2026-12-03）

目的：把 nvme 上不再频繁使用的小文件目录，按目录打成 tar，**直接流式写到 S3**（打包过程不在 nvme 落盘），校验无误后再由你本人删除本地副本。以后需要时通过 S3 只读挂载按索引读取单个文件，或者只解出需要的子集。

脚本都在 `scripts/storage/`：打包和读取的 Python 脚本已在本地小目录上测试通过；驱动脚本只做过 `DRY_RUN`（见 §5）。**脚本里没有任何删除操作**，删除命令见 §6，由你手动执行。

---

## 1. 现状

| 项 | 数值 |
|---|---|
| nvme 容量 / 已用 / 可用 | 28T / 23T / 3.7T（86%，18:40 UTC） |
| inode 已用 | 1.897 亿 / 4.64 亿（41%） |
| kubelet 驱逐阈值 | `nodefs.available < 10%`（约 2.8T）、`nodefs.inodesFree < 5%` |

- 当前可用 3.7T，已经高于 10% 的阈值。但 DiskPressure 解除前，kubelet 还要等一个恢复周期。
- 小文件的问题主要在删除和遍历：本机删一个文件约需 1 ms 级的元数据操作，600 万个文件单线程 `rm` 要数小时。打包成 tar 后，S3 上一个目录只对应 1 个对象。
- UniSS 下各目录的 mtime 都是 12-03，因为是从 S3 恢复的，**不能用 mtime 判断目录新旧**。下面的分类按引用关系判断。

## 2. 三篇论文用到的数据

判断方法：在三篇论文最新版的源文件、作表脚本、revision plan 里，grep `data/…`、`eval_outputs/…` 路径；再结合正文里出现的数据集名。
论文里的数字已经固化在 `paper/<论文>/data/` 和 `paper/<论文>/generated/` 里，文件都很小、数量也少，不在打包范围内。

### 2.1 gstar_si（ACL，《Who Said What, and When It Is Heard》，当前 v20 / v21 计划）

- 数据集：AliMeeting、AMI，多说话人 SI。
- `data/`：`ami_multispk_si_v1`（评测部分是 `diar/`、`session_audio/`）、`alimeeting_si_v1`、`alimeeting_eval_si_v1`、`diarist_alimeeting_refs_v1`；旧版 v6–v14 的作表脚本还用到 `online_v6_20261031`。
- `eval_outputs/mist_w3po_v1/`：`joint`、`crf`、`talker_crf`、`decode`、`speech`、`data`、`diarist_eval`、`e7_seamless`、`rl`、`v11_paper`、`speech_laal_v1`。
  - 这些目录多为大文件。v21 的 rate checks 还要用，**全部保留在本地**。

### 2.2 bayes_simul_s2st（ICML，当前 v17）

- 数据集：RealSI、ACL60/60、CVSS（另外还提到 UniST 和 spontaneous）。
- `data/`：`raw/realsi`、`acl6060_dev_v1`、`cvss_t`、`raw/UniST`；baseline 计划还用到 `si_spont_v1`、`si_thinker_oracle_prefix_v1`。
- `eval_outputs/`：`baselines_hysimulmt_v1`、`baselines_hysimulmt_qwen3tts_v1`、`baselines_xtranslator_v1`、`s2st_baselines_v1`、`mist_w3po_v1/speech_laal_v1`，以及 `uniss_qwen3_omni_v1`（已经是指向 S3 挂载的软链）。

### 2.3 sst_hsmm_iclr（ICLR，《Commit What Will Survive》，当前 v3）

- 数据集：UniST、CoVoST、RealSI。
- `eval_outputs/sst_hsmm_v1`：子目录已经是指向 S3 挂载的软链，不占 nvme。另外 `experiments/sst_hsmm_v1` 和 `data/raw/UniST` 也要用到。

> RealSI / ACL / AliMeeting 只能用作测试集（见 memory）。打包只是换一种存放方式，不改动这些数据的用途。

## 3. 小文件目录清单（文件数 ≥ 2000，扫描时间 12-03 18:20 UTC）

### A 类：三篇论文都没有引用，打包上 S3 后可以删除本地（列表 `scripts/storage/pack_list_A.txt`）

| 目录 | 文件数 | 大小 | 归属 / 引用方 |
|---|---:|---:|---|
| `data/processed/simul_uniss_subsecond_v1/pilot_15shard` | 1,500,065 | 192 GB | voicecond 脚本（wave14 / devU / wave6_disen） |
| `eval_outputs/mist_w3po_v1/test_robust` | 419,222 | 108 GB | robust r1 / r4 预注册 |
| `eval_outputs/mist_w3po_v1/e8_xtranslator` | 168,846 | 17 GB | |
| `eval_outputs/mist_w3po_v1/combo` | 80,677 | 21 GB | |
| `eval_outputs/mist_w3po_v1/k5`, `k2`, `k3`, `k5.superseded_a` | 83,957 | 21 GB | |
| `eval_outputs/mist_w3po_v1/b_abs_seed2`, `b_abs`, `abs_c` | 108,603 | 27 GB | |
| `eval_outputs/mist_w3po_v1/voice_seeds34`, `oracle_voice` | 62,711 | 13 GB | |
| `eval_outputs/mist_w3po_v1/wave15`, `wave17`, `wave2_S1`, `wave1_*` | 104,566 | 44 GB | |
| `eval_outputs/mist_w3po_v1/d1`, `wallclock_v11`, `devU`, `game_muffle_v1` | 50,444 | 12 GB | |
| `eval_outputs/mist_w3po_v1/voicecond_*`, `idea6_*` | 9,092 | 17 GB | |
| `data/open_voicecond_v1/{bench,bench_dev,ood_single_v1,realsi_noisy_v1}` | 26,009 | 15 GB | voicecond |
| `data/game_esports_si_v1` | 38,023 | 1.7 GB | 游戏 demo |
| **A 类合计** | **约 270 万** | **约 490 GB** | |

`wave5/7/10/11/12/13/14/16`、`wave6_disen`、`wave3_combos`、`data/open_voicecond_v1/idea2` 你正在删除，所以没有放进列表。如果想先留一份 tar 备份，可以停掉 `rm`，把它们加进列表。
另外这些目录在服务器迁移时已经有一份逐文件的 S3 备份，位置是 `s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/jasonleeeli_backup/projects/UniSS/…`，那是迁移时的状态。

### B 类：与论文相关的训练数据 / 旧版本数据，打包上 S3，本地暂时保留，由你决定（列表 `scripts/storage/pack_list_B.txt`）

| 目录 | 文件数 | 大小 | 说明 |
|---|---:|---:|---|
| `data/ami_multispk_si_v1/e2e_gstar_zh2en_v1` | 291,357 | 11.7 GB | gstar 的训练数据 |
| `data/ami_multispk_si_v1/e2e_gstar_turns_v6` | 267,852 | 10.2 GB | gstar 的训练数据 |
| `data/ami_multispk_si_v1/e2e_gstar_v1` | 81,400 | 1.8 GB | gstar 的训练数据 |
| `data/ami_multispk_si_v1/e2e_gstar_stream_v1` | 54,326 | 0.2 GB | |
| `data/ami_multispk_si_v1/e2e_v0` | 32,066 | 7.6 GB | |
| `data/turns_v9_20261104/{audio,post}` | 82,312 | 3.0 GB | 同目录下的 `windows_test_turns_*.jsonl` 不打包 |
| `data/si_spont_v1` | 20,687 | 4.1 GB | bayes seamless baseline |
| `data/online_v6_20261031` | 19,189 | 2.8 GB | gstar v6–v14 旧表 |
| **B 类合计** | **约 85 万** | **约 41 GB** | |

### C 类：保留在本地，不打包

- 三篇论文的 `paper/*`、`experiments/*`、`reports/*`、`scripts/*`。
- `checkpoints/*`：都是大文件。
- `eval_outputs/mist_w3po_v1/{joint,crf,talker_crf,decode,speech,data,rl,diarist_eval,e7_seamless,v11_paper,speech_laal_v1}`。
- `eval_outputs/baselines_*`、`s2st_baselines_v1`：bayes 论文的 baseline，每个 2–3 万个文件。也可以按 B 类处理。
- 测试集：`data/raw/*`、`acl6060_dev_v1`、`alimeeting_*`、`ami_multispk_si_v1/{diar,session_audio}`。
- `eval_outputs/mist_w3po_v1/rl`（187 GB，多为大文件 ckpt）：不属于小文件问题，要腾空间可以单独处理。

## 4. S3 布局

```
s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/packed_tars/UniSS/<相对路径>.tar
s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/packed_tars/UniSS/<相对路径>.index.tsv
```

- 只读挂载 `s3_ro` 的前缀是 `speech_model_backup/jasonleeeli/`，所以上传后不用改挂载，直接就能在下面这个位置看到：
  `/opt/dlami/nvme/jasonleeeli/s3_ro/packed_tars/UniSS/<相对路径>.tar`
- 本地只保留索引和日志（每 100 万个文件约 100 MB）：`/opt/dlami/nvme/jasonleeeli/packed_tars_index/UniSS/<相对路径>.{index.tsv,log,VERIFY_OK}`。
- tar 不压缩：wav 本身压不动，而不压缩才能按偏移量随机读取。tar 格式是标准 PAX，GNU `tar -xf` 可以直接解开。

## 5. 打包步骤

### 5.1 脚本

| 脚本 | 作用 |
|---|---|
| `scripts/storage/tar_pack_index.py` | 把一个目录流式打成 tar 输出到 stdout，同时写索引（`path, offset_data, size, mtime, mode, type`）。只读源目录，索引文件已存在时拒绝覆盖。 |
| `scripts/storage/pack_dirs_to_s3.sh` | 按列表并行处理每个目录，依次执行：<br>1. `tar_pack_index.py \| s5cmd pipe -n -p 256 -c 16 s3://…tar`（不落盘，`-n` 不覆盖已有对象）<br>2. 上传索引<br>3. 通过挂载做端到端校验：源目录的文件数、每个文件大小与索引一致，再从 S3 随机读回 300 个成员比对 sha256<br>4. 通过后写 `VERIFY_OK` 标记<br>S3 对象或本地索引已存在时拒绝执行。默认 `DRY_RUN=1`。 |
| `scripts/storage/tar_index_tool.py` | 读取工具，有 `cat` / `ls` / `extract` / `verify` 四个子命令，另有 Python 类 `TarIndex`。 |

已做的测试：用 `paper/gstar_si_v8_slides`（654 个文件）在本地打包。`verify` 结果是 `VERIFY_OK`；GNU `tar -xf` 解出的内容与原目录 `diff -r` 一致；按索引 `extract` 解出的内容也一致。驱动脚本只跑过 `DRY_RUN`，32 个 A 类目录的源路径和 S3 目标路径都正确，还没有真正上传过。

### 5.2 执行（由你启动，要脱离会话运行）

```bash
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
# 1) 先看计划
LIST=scripts/storage/pack_list_A.txt DRY_RUN=1 bash scripts/storage/pack_dirs_to_s3.sh
# 2) 正式跑 A 类（4 个目录并行；每个目录内部是单线程读小文件）
mkdir -p /opt/dlami/nvme/jasonleeeli/packed_tars_index
setsid nohup env LIST=scripts/storage/pack_list_A.txt DRY_RUN=0 PAR=4 \
  bash scripts/storage/pack_dirs_to_s3.sh > /opt/dlami/nvme/jasonleeeli/packed_tars_index/run_A.log 2>&1 &
# 3) 看进度
grep -E '^(OK|VERIFY_FAILED|REFUSE|SKIP)' /opt/dlami/nvme/jasonleeeli/packed_tars_index/run_A.log
ls /opt/dlami/nvme/jasonleeeli/packed_tars_index/UniSS/**/*.VERIFY_OK 2>/dev/null | wc -l
```

- B 类用同样的方式跑，把 `LIST` 换成 `pack_list_B.txt`。
- 吞吐估计：读小文件是瓶颈，单个目录约 2–5 千个文件/秒。`pilot_15shard`（150 万个文件、192 GB）单独约 10–30 分钟，A 类全部（270 万个文件、490 GB）预计 0.5–2 小时，取决于小文件读取速度和到 S3 的带宽。可以把 `PAR` 调到 8 以上；只有 tar 流式经过内存，不占 nvme 空间。
- 打包期间不要往这些目录写东西。正在被任务写入的目录先不要打包。
- 校验失败的目录不会写 `VERIFY_OK`。要重试的话，需要你先手动移走对应的本地索引，S3 上的对象也换个名字或移走，因为脚本拒绝覆盖。

## 6. 删除本地副本（你手动执行，只删有 `VERIFY_OK` 的目录）

```bash
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
IDX=/opt/dlami/nvme/jasonleeeli/packed_tars_index/UniSS
# 列出已验证的目录
find $IDX -name '*.VERIFY_OK' | sed "s#^$IDX/##; s#\.VERIFY_OK\$##" > /tmp/claude-verified_dirs.txt
cat /tmp/claude-verified_dirs.txt
# 并行删除：每个目录按二级子目录拆成多路，32 路并发
while read d; do
  find "$d" -mindepth 1 -maxdepth 1 -print0 | xargs -0 -r -P 32 -n 1 rm -rf --
  rm -rf -- "$d"
done < /tmp/claude-verified_dirs.txt
```

- 如果某个目录下直接平铺着大量文件，并行粒度太粗，可以改成：`find "$d" -type f -print0 | xargs -0 -r -P 32 -n 1000 rm -f --`，然后再删目录。
- 如果原路径还有脚本要读，可以在删除后放一个说明文件或软链指向挂载里的 tar，例如 `ln -s /opt/dlami/nvme/jasonleeeli/s3_ro/packed_tars/UniSS/<路径>.tar <路径>.tar`。这样旧路径不会出现"找不到文件"却没有任何提示的情况。

## 7. 打包后怎么用

1. **读单个文件**（tar 在 S3 上，每次读取是一个 ranged GET）：
   ```bash
   M=/opt/dlami/nvme/jasonleeeli/s3_ro/packed_tars/UniSS
   I=/opt/dlami/nvme/jasonleeeli/packed_tars_index/UniSS
   python3.12 scripts/storage/tar_index_tool.py ls  $I/eval_outputs/mist_w3po_v1/k5.index.tsv k5/ | head
   python3.12 scripts/storage/tar_index_tool.py cat $M/eval_outputs/mist_w3po_v1/k5.tar \
       $I/eval_outputs/mist_w3po_v1/k5.index.tsv k5/<某个文件> > /tmp/x.wav
   ```
   在 Python 里读：
   ```python
   import sys; sys.path.insert(0, "scripts/storage")
   from tar_index_tool import TarIndex
   ti = TarIndex(M + "/eval_outputs/mist_w3po_v1/k5.tar", I + "/eval_outputs/mist_w3po_v1/k5.index.tsv")
   wav_bytes = ti.read("k5/xxx/yyy.wav")      # 可配合 soundfile.read(io.BytesIO(wav_bytes))
   ```
2. **只解出一部分到本地**（目标目录必须不存在，不会覆盖）：
   ```bash
   python3.12 scripts/storage/tar_index_tool.py extract $M/<路径>.tar $I/<路径>.index.tsv /opt/dlami/nvme/jasonleeeli/work/restore_<名字> --prefix <子目录>/
   ```
3. **整个目录恢复**（会占 nvme 空间，确实需要时再用）：
   ```bash
   mkdir /opt/dlami/nvme/jasonleeeli/work/restore_k5 && \
   /opt/dlami/nvme/jasonleeeli/s3_live_sync/s5cmd cat s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/packed_tars/UniSS/eval_outputs/mist_w3po_v1/k5.tar \
     | tar -xf - -C /opt/dlami/nvme/jasonleeeli/work/restore_k5
   ```
4. **训练时顺序读**：一个 tar 本身就是一个 WebDataset 风格的 shard，可以 `s5cmd cat … | tar` 流式读，或者用 `tarfile.open(mode="r|")` 读。
5. 如果想把 tar 当目录来浏览：可以装 `ratarmount`。需要你同意后，在专用 venv 里安装（memory 规定只能用你允许的 env）。

## 8. 注意事项

- 打包不改变源目录。只有通过校验（写了 `VERIFY_OK`）并且由你手动删除后，才会真正腾出空间。
- 要解决的主要是 inode 和删除速度的问题。A 和 B 两类合计约 355 万个文件、530 GB；只做 A 类，能减少约 270 万个 inode、490 GB。
- 如果还要再腾空间，最大的单项仍然是 `/opt/dlami/nvme/speech_model_backup/` 里已经和 S3 核对过的约 3.09 TB 大文件，清单在 `/tmp/claude-0/s/558829918686/scratchpad/verified_in_s3_delete_list.txt`，是会话临时目录，重启后可能丢失。这部分是别人的数据，删之前先通知 stevehguo 和 zezhongjin。
- 分类是根据 grep 引用关系得出的。只靠 `$VAR` 拼接路径的代码引用，可能被漏判为"未引用"。所以 A 类数据删掉后仍然能从 S3 读回来，不会丢失。
