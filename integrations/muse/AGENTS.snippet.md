## Memory Recall & Freshness (`muse-memory`)

- Keep `MEMORY.md` and `memory/` writes managed by Muse natively; never let `muse-memory` modify source Markdown.
- For Japanese, multilingual, alias-based entity lookups (`memory/people/`), or structured knowledge (`memory/bank/`), search with `mboost search "<query>" --json` (or MCP `memory_search`) and expand exact sections with `mboost get "<citation>" --section`.
- Check overdue `⏳ OPEN` items with `mboost lint --only-action --json`, and watch `mboost status --json` for `MEMORY.md` context-budget or consolidation-lag warnings.
- Always cite recalled memory lines using the returned `path#Lstart-Lend` citation.
