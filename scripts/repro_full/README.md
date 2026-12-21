# Full new-machine reproduction run (kit)

Started 2026-12-21 on the author machine, stopped the same day before results (the machine was released).
Only one gap was found by then (`gaps_20261221.md`, fixed in `docs/reproduce/envs/README.md`). To resume on a new
machine, recreate `$J/work/repro_full` (clone this repo into `UniSS/`, create the empty dirs `cleanroom.sh` binds), install
Miniforge as `docs/reproduce/envs/README.md` says, run `dl_hf.sh` inside `cleanroom.sh`, then follow `BRIEF.md`
(env rebuild from the lock files; per paper: route C, route A with the fresh envs, route B 50–100-step loss comparison
against the author's logs, PDF). `gpurun.sh` gives each GPU job per-card locks. On a machine without the author's
directories, `cleanroom.sh` is not needed: the machine itself is the clean room.
