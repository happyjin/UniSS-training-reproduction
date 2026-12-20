---
license: other
---

# Claude Code session history (private)

Snapshot of `~/.claude` (conversation transcripts, memory, file history, settings, skills, plugins) from the machine on
which the three papers were developed. Login credentials (`.credentials.json`) and caches are excluded.
Keep this repository private: transcripts contain internal paths, machine details and working notes.

Restore on a new machine (project checked out at the same path `/opt/dlami/nvme/jasonleeeli/projects/UniSS`):

```bash
cd ~ && zstd -dc claude_sessions_<date>.tar.zst | tar -xf -     # writes ~/.claude/...
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS && claude --resume   # pick a session
```

Transcripts are JSONL files under `.claude/projects/-opt-dlami-nvme-jasonleeeli-projects-UniSS/`; memory notes are in
its `memory/` folder.
