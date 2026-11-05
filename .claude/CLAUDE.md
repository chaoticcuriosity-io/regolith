# CLAUDE.md

If the person wants to learn this course, read **[../AGENTS.md](../AGENTS.md)** (the repo root
`AGENTS.md`) and follow it. It applies to Claude Code exactly as written.

## Repo conventions (for editing, not teaching)

- Chapters live in `docs/reports/NN-kebab-name.md`. Every number in a chapter ties to a committed
  artifact (`docs/reports/assets/*.json`, `outputs/runs_v3/RESULTS.md`); keep it that way.
- Datasets, checkpoints (`.pt`) and full-resolution renders never go in git. Only small figures
  and previews under `docs/reports/assets/` are committed.
- Pipeline steps run on the DGX Spark inside Docker
  (`ssh spark "docker exec <container> bash -lc '...'"`). Check `free -h` or run
  `scripts/free_memory.sh` before heavy runs; unified-memory OOM can hang the machine.
- New text: no em dashes (older docs have some; leave them).
