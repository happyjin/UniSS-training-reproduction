# UniSS 小文件打包上 S3 方案（2026-12-03，v2）

目的：把 nvme 上不再频繁使用的小文件目录，从本地 nvme **直接流式打包写到 S3 项目目录下的 `data_tar/`**（打包过程不在 nvme 落盘），校验无误后再由你本人删除本地副本。存档目录一个目录一个 tar，训练数据切成约 3 GiB 的分片；以后通过 S3 只读挂载按索引读取单个文件，或者只解出需要的部分。

脚本都在 `scripts/storage/`：打包和读取的 Python 脚本已在本地小目录上测试通过（一个 tar 和分片两种模式）；驱动脚本只做过 `DRY_RUN`（见 §5）。**脚本里没有任何删除操作**，删除命令见 §6，由你手动执行。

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

## 4. 设计决定（v2，2026-12-03 修订）

### 4.1 不是把所有数据都切成小分片

只处理 §3 中 A、B 两类小文件目录。三篇论文正在使用的数据（C 类）保留在本地不动。在 A、B 两类里，按用途决定打包方式：

| 用途 | 打包方式 | 原因 |
|---|---|---|
| 评测输出 / 存档，例如 `test_robust`、`k5`、`combo`、`si_spont_v1` | **一个目录一个 tar**：`data_tar/<REL>.tar` | 以后只会偶尔读几个文件，或解出一部分。按索引随机读和 tar 大小无关（一次 ranged GET）。 |
| 以后可能再训练的数据，例如 `pilot_15shard`、`ami_multispk_si_v1/e2e_*` | **约 3 GiB 一个分片**：`data_tar/<REL>/shard-00000.tar …` | 多 rank、多 worker 可以各读不同分片，能做分片级打乱，失败后只需重传单个分片。每个分片都是完整的标准 tar。 |

列表格式是 `REL [SHARD_SIZE]`，不写或写 0 表示一个 tar。目前 `pilot_15shard`（192 GB，约 64 片）和 B 类的 5 个 `e2e_*` 训练集设为 `3G`，其余都是一个目录一个 tar。

### 4.2 放在 S3 对应项目目录下的 `data_tar/`

```
s3://stevehguo-ap-southeast-3/speech_model_backup/jasonleeeli/jasonleeeli_backup/projects/UniSS/data_tar/<REL>.tar
s3://…/projects/UniSS/data_tar/<REL>/shard-NNNNN.tar
s3://…/projects/UniSS/data_tar/_index/<REL>.index.tsv
```

- `data_tar/` 下保持和项目相同的相对路径。tar 内部的成员路径也是从项目根开始的完整相对路径，例如 `eval_outputs/mist_w3po_v1/k5/…`。所以在项目根目录执行 `tar -xf` 就能原样还原。
- 上传后会直接出现在只读挂载下，不用改挂载：`/opt/dlami/nvme/jasonleeeli/s3_ro/jasonleeeli_backup/projects/UniSS/data_tar/`。
- 本地只保留索引、日志和校验标记（每 100 万个文件约 100 MB）：`/opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS/<REL>.{index.tsv,log,VERIFY_OK}`。索引另外在 S3 的 `_index/` 下存一份。
- 索引的列是 `path  shard  offset_data  size  mtime  mode  type`。用 `shard` 加 `offset_data` 定位，读一个文件就是一次 `pread`。

### 4.3 从本地 nvme 打包，不从 S3 上已有的逐文件备份打包

实测同一目录（`eval_outputs/mist_w3po_v1/k3`，每个文件约 300 KB），12-03 18:50 UTC：

| 读取方式 | 文件/秒 | MB/s |
|---|---:|---:|
| 本地 nvme，1 线程 | 2,470 | 768 |
| 本地 nvme，32 线程 | 13,875 | 4,316 |
| S3 挂载，1 线程 | 14 | 4 |
| S3 挂载，64 线程 | 71 | 22 |

- 从 S3 打包的话，每个小文件都要先 GET 一次（每次几十毫秒的延迟），打完再上传。速度慢 35–170 倍：A 类 270 万个文件要 10 小时以上，而本地打包是分钟到小时级。
- S3 不能在服务端把多个对象拼成 tar，所以这一步必须由本机下载再上传。
- S3 上的逐文件备份是迁移时的状态，本地才是当前版本。
- 只有一种情况需要从 S3 打包：目录在本地已经删掉了，例如你正在删的 `wave*`。但这些目录在 S3 上本来就有逐文件备份，随时能读，**没必要再打包**。

### 4.4 打包过程不占 nvme

- **tar 不落盘**：数据流是 `本地小文件 → Python tarfile（内存缓冲 8 MB）→ 管道 → s5cmd pipe（内存中分块上传）→ S3`，nvme 上不会生成 tar 文件，也不需要中间文件。
- **占用的是内存**：每个打包流约 `part 64 MiB × 并发 8 ≈ 0.5 GB`，`PAR=6` 时总共约 3–4 GB。机器空闲内存充足（查看用 `free -g`）。单个对象的上限是 64 MiB × 10000 片 ≈ 625 GB，最大的单个 tar `test_robust` 是 108 GB，够用。
- **唯一写到 nvme 的是索引和日志**：每 100 万个文件约 100 MB，A、B 两类合计约 350 MB，相比现在的 3.7T 可用空间可以忽略。如果一点都不想写，可以把 `IDX_ROOT` 设到内存盘，例如 `IDX_ROOT=/dev/shm/data_tar_index/UniSS`。索引在打包完成后会上传到 S3 的 `_index/`，重启丢了也能从 S3 取回。
- 读源文件只会进入页缓存，页缓存是内存，不占磁盘。
- 所以打包过程中 nvme 的已用空间基本不变；只有在你删除本地副本（§6）之后，可用空间才会变多。

## 5. 打包步骤

### 5.1 脚本（`scripts/storage/`）

| 脚本 | 作用 |
|---|---|
| `tar_pack_index.py` | 用 `--root 项目根 --name REL --dest s3://…/data_tar --index … [--shard-size 3G]` 把一个目录流式打成一个 tar 或多个分片。每个分片单独起一个 `s5cmd pipe -n -p 64 -c 8`，不在本地落盘、不覆盖已有对象；同时写索引。`--dest` 给本地目录时用于测试。只读源目录。 |
| `pack_dirs_to_s3.sh` | 按列表并行处理（`PAR` 个目录同时跑）。对每个目录：先检查（S3 上已有对象或本地已有索引就拒绝），然后打包上传、上传索引，最后通过挂载做端到端 `verify`，通过后写 `VERIFY_OK`。默认 `DRY_RUN=1`。 |
| `tar_index_tool.py` | 读取工具，有 `ls` / `cat` / `extract` / `verify` 子命令，另有 Python 类 `TarIndex`（线程安全，可以在 DataLoader worker 里用）。 |

已做的测试（`paper/gstar_si_v8_slides`，654 个文件，在本地运行）：
- 一个 tar 模式和分片模式（2M 一片，共 7 片）都通过了 `verify`，结果为 `VERIFY_OK`。
- 7 个分片依次用 GNU `tar -xf` 解开，和原目录 `diff -r` 一致。按索引 `extract` 解出的结果也一致。
- 目标文件已存在时，脚本会拒绝写入。
- 驱动脚本只跑过 `DRY_RUN`，A、B 两个列表的源路径、目标路径和分片设置都正确；还没有真正上传过。

### 5.2 执行（由你启动，要脱离会话运行）

```bash
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
mkdir -p /opt/dlami/nvme/jasonleeeli/data_tar_index
# 1) 先看计划
LIST=scripts/storage/pack_list_A.txt DRY_RUN=1 bash scripts/storage/pack_dirs_to_s3.sh
# 2) 正式跑 A 类
setsid nohup env LIST=scripts/storage/pack_list_A.txt DRY_RUN=0 PAR=6 \
  bash scripts/storage/pack_dirs_to_s3.sh > /opt/dlami/nvme/jasonleeeli/data_tar_index/run_A.log 2>&1 &
# 3) 看进度
grep -E '^(OK|VERIFY_FAILED|REFUSE|SKIP)' /opt/dlami/nvme/jasonleeeli/data_tar_index/run_A.log
find /opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS -name '*.VERIFY_OK' | wc -l
```

- B 类用同样的方式跑，把 `LIST` 换成 `pack_list_B.txt`。
- 时间估计：单个目录是单线程读，约 2,500 个文件/秒；多个目录之间由 `PAR` 并行。`pilot_15shard`（150 万个文件、192 GB）约 10–30 分钟，A 类全部（270 万个文件、490 GB）约 0.5–2 小时，取决于到 S3 的带宽。
- 打包期间不要往这些目录写东西。
- 某个目录校验失败时不会写 `VERIFY_OK`。重试前需要你手动把它的本地索引和 S3 上的对象移走或改名，因为脚本拒绝覆盖。

## 6. 删除本地副本（你手动执行，只删有 `VERIFY_OK` 的目录）

```bash
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
IDX=/opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS
find $IDX -name '*.VERIFY_OK' | sed "s#^$IDX/##; s#\.VERIFY_OK\$##" > /opt/dlami/nvme/jasonleeeli/data_tar_index/verified_dirs.txt
cat /opt/dlami/nvme/jasonleeeli/data_tar_index/verified_dirs.txt
while read d; do
  find "$d" -mindepth 1 -maxdepth 1 -print0 | xargs -0 -r -P 32 -n 1 rm -rf --
  rm -rf -- "$d"
done < /opt/dlami/nvme/jasonleeeli/data_tar_index/verified_dirs.txt
```

如果某个目录下直接平铺着大量文件，改成 `find "$d" -type f -print0 | xargs -0 -r -P 32 -n 1000 rm -f --`，再删目录。

## 7. 打包后怎么读

```bash
TR=/opt/dlami/nvme/jasonleeeli/s3_ro/jasonleeeli_backup/projects/UniSS/data_tar   # tar 根（只读挂载）
I=/opt/dlami/nvme/jasonleeeli/data_tar_index/UniSS                               # 本地索引
```

1. **读单个文件**：
   ```bash
   python3.12 scripts/storage/tar_index_tool.py ls  $I/eval_outputs/mist_w3po_v1/k5.index.tsv eval_outputs/mist_w3po_v1/k5/ | head
   python3.12 scripts/storage/tar_index_tool.py cat $TR $I/eval_outputs/mist_w3po_v1/k5.index.tsv eval_outputs/mist_w3po_v1/k5/<文件> > /tmp/x.wav
   ```
2. **训练时随机读**（按现有 jsonl 清单里的相对路径读）：
   ```python
   import io, sys, soundfile as sf
   sys.path.insert(0, "scripts/storage"); from tar_index_tool import TarIndex
   ti = TarIndex(TR, I + "/data/processed/simul_uniss_subsecond_v1/pilot_15shard.index.tsv")
   wav, sr = sf.read(io.BytesIO(ti.read("data/processed/simul_uniss_subsecond_v1/pilot_15shard/stage_a_source/xxx.wav")))
   ```
   loader 只需要把 `open(path)` 换成 `ti.read(relpath)`。每读一个样本就是一次 S3 GET，DataLoader 要开足 worker，比如 16–32 个，才能撑住吞吐。
3. **训练时顺序流式读**：把各个分片分给不同的 rank 和 worker，先打乱分片顺序，再在缓冲区里局部打乱，用 `tarfile.open(fileobj=open(TR + '/…/shard-00012.tar','rb'), mode='r|')` 顺序读。注意：同一个样本的文件如果分在 `audio/`、`post/` 这样的不同子目录里，在 tar 中不会挨在一起。这种读法需要先按清单把同一样本的文件排在一起，现在的脚本还不支持。
4. **只解出一部分到本地**（目标目录必须不存在）：
   ```bash
   python3.12 scripts/storage/tar_index_tool.py extract $TR $I/<REL>.index.tsv /opt/dlami/nvme/jasonleeeli/work/restore_<名字> --prefix <REL>/<子目录>/
   ```
5. **整个目录还原到原位置**（会占 nvme 空间；原目录必须已经不存在）：
   ```bash
   cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
   tar -xf $TR/eval_outputs/mist_w3po_v1/k5.tar                                     # 一个 tar 的情况
   for t in $TR/data/ami_multispk_si_v1/e2e_gstar_v1/shard-*.tar; do tar -xf "$t"; done   # 分片的情况
   ```
   GNU tar 解包时会覆盖同名文件，所以执行前先确认原目录已经不存在。
6. 如果想把 tar 当目录来浏览，可以装 `ratarmount`，需要你同意后在专用 venv 里安装。

## 8. 注意事项

- 打包不改变源目录。只有通过校验（写了 `VERIFY_OK`）并且由你手动删除后，才会真正腾出空间。
- 要解决的主要是 inode 和删除速度的问题。A 和 B 两类合计约 355 万个文件、530 GB；只做 A 类，能减少约 270 万个 inode、490 GB。
- 如果还要再腾空间，最大的单项仍然是 `/opt/dlami/nvme/speech_model_backup/` 里已经和 S3 核对过的约 3.09 TB 大文件，清单在 `/tmp/claude-0/s/558829918686/scratchpad/verified_in_s3_delete_list.txt`，是会话临时目录，重启后可能丢失。这部分是别人的数据，删之前先通知 stevehguo 和 zezhongjin。
- 分类是根据 grep 引用关系得出的。只靠 `$VAR` 拼接路径的代码引用，可能被漏判为"未引用"。所以 A 类数据删掉后仍然能从 S3 读回来，不会丢失。
