# MIST supplementary files

`paper/gstar_si_v8/` is a nested git repository in the author's tree and is not tracked here, but
`reports/gstar_si_v8/rescore_existing.py` (line 16) and `reports/gstar_si_v8/after_v8.py` use its `scripts/` (path hard-coded). Restore it from the repo root:

```bash
cp -rn docs/reproduce/artifacts/mist/paper .
```

## logs/mist_w3po_v1/en2zh/

Recovered 2026-12-21 from the S3 sync backup (it was missing from the working tree, and `logs/` is git-ignored):
the En→Zh checkpoint-selection records `thinker_selection.json` (A′ step 2000), `talker_selection.json`
(Talker iteration 400) and `after_select.log`, whose `EN2ZH_TALKER_SELECTED` line `joint_lib.sh`'s
`en2zh_talker()` parses, plus the other top-level text logs of that directory (training, export, schedule and
window builds). The per-job sub-directories (pid / rc / card scaffolding of the dev decodes) are left out.

```bash
cp -rn docs/reproduce/artifacts/mist/logs .
```
