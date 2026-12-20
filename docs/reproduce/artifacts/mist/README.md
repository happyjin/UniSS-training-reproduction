# MIST supplementary files

`paper/gstar_si_v8/` is a nested git repository in the author's tree and is not tracked here, but
`reports/gstar_si_v8/rescore_existing.py` (line 16) and `reports/gstar_si_v8/after_v8.py` use its `scripts/` (path hard-coded). Restore it from the repo root:

```bash
cp -rn docs/reproduce/artifacts/mist/paper .
```
