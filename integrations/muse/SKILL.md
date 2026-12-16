---
name: muse-memory
description: "Use muse-memory (`mboost` CLI or MCP tools) for read-only multilingual/Japanese hybrid search, citation section reads, and freshness/health auditing over Muse's native Markdown memory (`MEMORY.md`, `memory/YYYY-MM-DD.md`, `memory/bank/`, `memory/people/`)."
---

# muse-memory — Read-Only Companion for Muse Native Memory

Use `muse-memory` alongside Muse's native memory. Keep ownership split cleanly:
- **Muse native memory owns writes & standing context**: continue using Muse's normal memory writes, `MEMORY.md` updates, and consolidation.
- **`muse-memory` owns high-precision recall & auditing**: strictly read-only on source Markdown; all state stays in `.mboost/`.

## When to Use `muse-memory`

1. **Multilingual / Japanese / identifier recall** (short CJK terms like `税`, mixed-script tokens like `AI会議`, symbols like `C++` / `--help`, paraphrases, or cross-tier lookups across `MEMORY.md`, `memory/bank/`, `memory/people/`, and daily logs):
   - Prefer `mboost search "<query>" --json` (or MCP `memory_search`).
   - Add filters when scope is known: `--tier entity`, `--tier bank`, `--since YYYY-MM-DD`, `--until YYYY-MM-DD`, `--path people/`, `--max-per-file 2`.
   - Use `--fts-only` for instant zero-model lexical lookups.

2. **Two-stage citation expansion** (never answer from a truncated snippet when full context matters):
   - Take the `citation` field (`path#Lstart-Lend`) returned by `search` and inspect its full section:
     ```bash
     mboost get "memory/people/alex-rivera.md#L6-L11" --section --json
     ```
   - Or call MCP `memory_get` with `target` and `section: true` (or `context: 8`).

3. **Freshness, deadline, and memory health checks** (e.g. daily review, before planning, or when `MEMORY.md` grows large):
   - Actionable overdue / due-today `⏳ OPEN` items:
     ```bash
     mboost lint --only-action --json
     ```
   - Full lint + Muse health check (`MEMORY.md` context-budget truncation risk & consolidation lag):
     ```bash
     mboost status --json
     mboost lint --json
     ```
   - Silence or snooze a known item without editing Markdown:
     ```bash
     mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31
     ```

## Operational Rules

- Never write `--out` reports inside `memory/` or overwrite `MEMORY.md`; write reports to `.mboost/` or stdout.
- `mboost search` incrementally refreshes changed files automatically before ranking (hybrid mode). Run `mboost index` explicitly after switching embedding models or upgrading schema versions.
- When citing recalled facts to the user, include the returned `citation` (e.g. `memory/2026-11-25.md#L5-L9`).
