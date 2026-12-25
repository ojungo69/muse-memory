## Memory Recall, Health & Safety (`muse-memory` v1.0.0)

- Keep `MEMORY.md` and `memory/` writes managed by Muse natively; `mboost` (single-binary Rust CLI / MCP server) is strictly read-only on source Markdown and stores all state in `.mboost/`.
- Bootstrap new workspaces with `mboost init` and `mboost connect --target muse`.
- For Japanese, multilingual, alias-based entity lookups (`memory/people/`), or structured knowledge (`memory/bank/`), search with `mboost search "<query>" --json` (or MCP `memory_search`) and expand exact sections with `mboost get "<citation>" --section` (or MCP `memory_get`).
- Run `mboost doctor --json` (or MCP `memory_doctor`) for 6-category memory health checks: context budget & bloat, consolidation lag, safety leak / rule drift, secret exposure, broken links, and duplicates & dormant notes.
- Check overdue `⏳ OPEN` items with `mboost lint --only-action --json` (or MCP `memory_lint`), and inspect index health with `mboost status --json` (or MCP `memory_status`).
- Secret redaction is on by default (`redact: true`); keep it enabled unless the user explicitly asks for raw output (`--no-redact` / `redact: false`).
- Always cite recalled memory lines using the returned `path#Lstart-Lend` citation.
