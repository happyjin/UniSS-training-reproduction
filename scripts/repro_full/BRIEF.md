# Full new-machine reproduction run (2026-12-21) — shared brief

Goal: prove, by running, that someone holding only the GitHub repo
(happyjin/UniSS-training-reproduction, commit a953f460) + the private HF repos
(happyjason/simul-s2st-checkpoints [model], simul-s2st-train-data and simul-s2st-ami-zh
[datasets]) + public internet downloads can reproduce all three papers by following
docs/reproduce/ only: environments rebuilt from docs/reproduce/envs/ lock files,
route C (recompute tables), route A (released weights -> inference -> scores),
route B (retraining; short runs, see below), paper PDF compile.
An earlier round (2026-12-20, work/repro_clean/BRIEF.md) already passed route C and route A
within vLLM noise using the author's existing envs; this round differs: everything is fresh
(no conda on the machine at start, all envs/models/data/caches start empty) and route B gets a
real loss comparison.

## The "new machine"
Root: /opt/dlami/nvme/jasonleeeli/work/repro_full  (= $R)
- Run EVERY reproduction command through `$R/cleanroom.sh <cmd...>`. In its private mount
  namespace: /opt/dlami/nvme/jasonleeeli/projects/UniSS is the fresh clone $R/UniSS;
  $J/{conda_envs,venvs,local_models,models,evaluation_models,evaluation_deps,datasets,CVSS,cache,
  softwares,tools} are fresh dirs $R/<same> (start empty); /root/.cache is $R/root_cache (only
  the HF login token); S3 mounts, tar indexes, HF staging dirs, work/mist_w3po_v1, work/repro_clean
  are empty. Children of setsid nohup inside the wrapper inherit it.
  Long job example: `setsid nohup $R/cleanroom.sh bash -c '<cmd>' > $R/logs/<name>.log 2>&1 < /dev/null &`
- Miniforge is installed at $J/softwares/miniforge3 (conda 26.9.4, `hf` CLI 2.8.0 in its base).
  Gap already noted: the guides never say to install conda / hf (see $R/notes/gaps.md).
- HF downloads (already started, detached): $R/hf/hf_ckpt, $R/hf/hf_data, $R/hf/hf_ami_zh
  (logs $R/logs/dl_*.log end with CKPT_DONE / DATA_DONE / AMI_DONE; $R/logs/dl_hf.log ends ALL_DL_DONE).
  Use them as the guide's hf_ckpt / hf_data / AMI-zh download; do not re-download these repos.
  Public models/data: download for real from the public source with the guide's pinned revision
  (docs/reproduce/envs/public_models.tsv) into the location the guide says.
- The ORIGINAL repo/envs/data stay visible OUTSIDE the wrapper. Read them only to diagnose a
  failure (and to read the author's original training logs for loss comparison). Never copy
  author files to make a step pass: anything a step needs must come from git, the HF repos, or a
  documented public download. If something is missing, that is a finding.
- Environment status file: $R/notes/envs_status.md (written by the env builder: one line per env,
  READY / FAILED + smoke result). Wait for the env you need to be READY.

## GPUs
8 × H200 (141 GB). Another user's training job currently holds ~55 GB and 90–100% util on every
card; it is not ours — never touch it. ~85 GB per card is free for us.
- Every GPU job goes through `$R/gpurun.sh <cards|all> <cmd...>` (inside the wrapper is fine:
  `$R/cleanroom.sh $R/gpurun.sh 0,1 <cmd>`). It takes a per-card flock so jobs from the three
  papers never share a card; 8-card training uses `all`. Don't hold cards idle; release by exiting.
- vLLM: start engines >= 60 s apart, at most one per GPU pair at a time; size gpu-memory-utilization
  to fit in the ~85 GB free (e.g. <= 0.55); vLLM jobs need the vllm venv's bin on PATH.
- If memory runs out because of the other job, reduce batch / micro-batch, note it, go on.

## Route B: short-run loss comparison
For each training stage of your paper: run the documented command with the documented config
(same GBS; if memory forces a smaller micro-batch, keep GBS via accumulation and say so) for
~50–100 optimizer steps (or the first logging points for short stages), then stop it (kill own
PIDs). Compare the first logged losses (and lr, grad-norm if logged) step by step with the
author's original log for that stage (original repo logs/, docs/reproduce/artifacts/, or
the HF bundles). Expect close but not bit-identical numbers. State per stage: steps run,
our vs author loss at matching steps, verdict. If a stage needs outputs of an earlier stage
that you only ran briefly, start it from the released checkpoint of the earlier stage
(checkpoints repo) as the guide allows.

## Route A
Re-run inference + scoring with the FRESH envs: at least one full main-table cell per test
set/direction (more if cheap), compare against the author's released hyp files / paper numbers.
The 2026-12-20 round saw route A within vLLM noise with the old envs; the point now is the new
envs (vLLM/torch versions from the lock files).

## Hard rules
- Never delete anything: no rm, no `git clean`, no overwriting files you didn't create. To set
  something aside, `command mv -f` into $R/<paper>/.trash/.
- Kill only processes you started, by PID from ps fields (never pkill -f / pattern kill).
- Long jobs: setsid nohup with a log; your background tasks die with you.
- Don't run launcher scripts that themselves setsid/disown jobs just to see; read them, use
  DRY_RUN / bash -n, or run the inner command directly.
- /tmp is RAM-backed: big temp files go under $R.
- RealSI, ACL 60/60, AliMeeting are test-only: never train or tune on them.
- No git commit/push, no HF upload, no changes in the ORIGINAL repo except your paper's guide (below).
- You MAY edit your paper's guide in the ORIGINAL repo
  (/opt/dlami/nvme/jasonleeeli/projects/UniSS/docs/reproduce/<GUIDE>.md; the env builder:
  docs/reproduce/envs/README.md) to fix wrong commands/paths/missing steps. Don't commit (the
  coordinator commits). Keep style: Simplified Chinese prose, commands/paths/metrics as is. Never
  write credentials, tokens, emails or S3 bucket names. Script changes / new git files / new HF
  data: don't do them, report them.
- Append every gap you find to $R/notes/gaps.md (one line, with your tag).

## Report (English, final message)
1. Per route and stage: ran? pass/fail, wall time, notes.
2. Numbers: recomputed vs paper (C), re-decoded vs released/paper (A), loss comparison (B).
3. Guide edits made (file, section, one line each).
4. BLOCKERS: missing files (exact paths, where they live in the original repo/S3, size), script
   bugs, upload needs.
5. What remains unverified and why.
