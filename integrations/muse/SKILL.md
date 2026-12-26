---
name: muse-memory
description: "Use muse-memory (single-binary Rust `mboost` CLI or MCP tools) for read-only multilingual/Japanese hybrid search, two-stage citation reads, 6-category memory health auditing (`mboost doctor` / `memory_doctor`), default-on secret redaction, and freshness linting over Muse's native Markdown memory (`MEMORY.md`, `memory/YYYY-MM-DD.md`, `memory/bank/`, `memory/people/`)."
---

# muse-memory (v1.1.1) — Read-Only Companion for Muse Native Memory

Use the single-binary Rust `mboost` alongside Muse's native memory. Keep ownership split cleanly:
- **Muse native memory owns writes & standing context**: continue using Muse's normal memory writes, `MEMORY.md` updates, and consolidation.
- **`muse-memory` owns high-precision recall, graph navigation, diagnostics & auditing**: strictly read-only on source Markdown; all state stays in `.mboost/`.

## Quick Setup (1-Command or 1-Prompt)

Bootstrap a workspace (use `--fts-only` for instant zero-download offline dual-FTS5 indexing) and write local Muse integration files:

```bash
mboost init --fts-only                 # instant offline FTS5 index (0 MiB downloaded)
# or: mboost init                      # full hybrid ONNX index
mboost connect --target muse           # dry-run preview
mboost connect --target muse --apply   # write files under .mboost/integrations/muse/
```

If you initialized with `--fts-only`, pass `--fts-only` to `mboost search` (or `fts_only: true` in MCP `memory_search`). Run `mboost index` without `--fts-only` later to upgrade to the hybrid ONNX index.

Or paste this **1-prompt Muse setup snippet** directly into Muse:

> Set up `muse-memory` for this workspace: run `mboost init` and `mboost connect --target muse`, then run `mboost doctor --json` and summarize any high-priority findings without modifying my `MEMORY.md` or `memory/` files unless I approve.

If your MCP host does not include `~/.local/bin` on `PATH`, set `"command"` in `mcp-config.example.json` to the full path of `mboost` (for example `/Users/<you>/.local/bin/mboost`).

## When to Use `muse-memory`

1. **Multilingual / Japanese / identifier recall** (short CJK terms like `税`, mixed-script tokens like `AI会議`, symbols like `C++` / `--help`, paraphrases, or cross-tier lookups across `MEMORY.md`, `memory/bank/`, `memory/people/`, and daily logs):
   - Prefer `mboost search "<query>" --json` (or MCP `memory_search`).
   - Add filters when scope is known: `--tier entity`, `--tier bank`, `--since YYYY-MM-DD`, `--until YYYY-MM-DD`, `--path people/`, `--max-per-file 2`.
   - Use `--fts-only` for instant zero-model lexical lookups (required on `mboost search`, or `fts_only: true` in MCP `memory_search`, after `mboost init --fts-only`; run `mboost index` without `--fts-only` to upgrade to hybrid ONNX).

2. **Two-stage citation expansion** (never answer from a truncated snippet when full context matters):
   - Take the `citation` field (`path#Lstart-Lend`) returned by `search` and inspect its full section:
     ```bash
     mboost get "memory/people/alex-rivera.md#L7-L13" --section --json
     ```
   - Or call MCP `memory_get` with `target` and `section: true` (or `context: 8`).

3. **Memory graph & backlinks (`mboost graph` / MCP `memory_graph`)**:
   - Inspect Markdown links, wikilinks, line citations, and entity title/alias mentions (read-only, secret-redacted snippets by default):
     ```bash
     mboost graph --note "アレックス" --depth 1 --json
     mboost graph --note "アレックス" --mermaid
     ```

4. **6-category memory health audit (`mboost doctor` / MCP `memory_doctor`)** (run during periodic reviews, before planning, or when memory quality drifts):
   - Inspect all 6 health categories in one read-only pass (cross-language semantic duplicate detection runs automatically when a hybrid `index.db` exists; pass `--no-index` for purely offline 3-gram mode):
     ```bash
     mboost doctor --json
     ```
   - Categories checked by `mboost doctor` / `memory_doctor`:
     1. **Context budget & bloat** — `MEMORY.md`, `AGENTS.md`, `USER.md`, and `SOUL.md` approaching or exceeding `context_budget_chars`.
     2. **Consolidation lag** — daily logs accumulating without updates to `MEMORY.md` or `memory/bank/`.
     3. **Safety leak / rule drift** — conflicting rules, standing-instruction drift, or safety boundaries leaking across files.
     4. **Secret exposure** — API keys, access tokens, or credentials accidentally written into Markdown notes.
     5. **Broken links** — dangling relative Markdown links or missing target files/anchors.
     6. **Duplicates & dormant notes** — near-duplicate entries and long-untouched dormant notes.

5. **Freshness & deadline linting (`mboost lint` / `mboost lint-ack` / `mboost status`)**:
   - Actionable overdue / due-today `⏳ OPEN` items:
     ```bash
     mboost lint --only-action --json
     ```
   - Index freshness and corpus diagnostics:
     ```bash
     mboost status --json
     mboost lint --json
     ```
   - Silence or snooze a known item without editing Markdown:
     ```bash
     mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31
     ```

## Secret Redaction & Operational Rules

- **Default-on secret redaction**: `mboost search`, `mboost get`, `mboost graph`, and MCP responses (`memory_search`, `memory_get`, `memory_graph`) redact detected secrets automatically (`redact: true` by default, including graph node metadata and edge snippets). Only opt out with `--no-redact` (CLI) or `redact: false` (MCP) when the user explicitly requests raw text.
- Never write `--out` reports inside `memory/` or overwrite `MEMORY.md`; write reports to `.mboost/` or stdout.
- `mboost search` incrementally refreshes changed files automatically before ranking (hybrid mode). Run `mboost index` explicitly after switching embedding models or upgrading schema versions.
- When citing recalled facts to the user, include the returned `citation` (e.g. `memory/2026-11-25.md#L5-L9`).
