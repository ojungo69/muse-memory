# Changelog

## 0.3.1 (2026-12-17)

- **New embedding model preset: `embeddinggemma-300m`** (`google/embeddinggemma-300m` via `onnx-community/embeddinggemma-300m-ONNX`, 768d, 100+ languages, retrieval-tuned):
  - Uses the model's built-in `sentence_embedding` output (pooling + dense projections) via the new `pooling = "sentence"` mode, with the official retrieval prefixes (`task: search result | query: ` / `title: none | text: `). A graph without that output fails loudly instead of silently falling back to mean pooling.
  - `ModelSpec` gained `onnx_data_file` for external-weights sidecars (`.onnx_data`), downloaded alongside the ONNX graph and counted as a required file in cache health checks, and `revision` for pinning Hugging Face downloads to a fixed revision so multi-file downloads cannot mix revisions.
  - Quality on a real-world Muse memory corpus (frozen 34-query holdout, both systems freshly indexed): MRR@10 0.872 / Hit@1 29 vs. 0.860 / 28 for the previous production configuration — equal or slightly better.

## 0.3.0 (2026-12-16)

- **Muse native memory layout support (schema v5)**:
  - `memory/bank/` (`world.md`, `experience.md`, `opinions.md`) is now indexed and searchable by default while remaining excluded from `mboost lint` by default (preventing duplicate task alerts; opt in with `lint --include-bank`).
  - YAML frontmatter (`title`, `summary`/`description`, `aliases`, `tags`, `role`) is separated from chunk body text and injected into chunk search metadata so entity notes (`memory/people/`, `memory/groups/`) match by alias and summary across all sections.
  - Every chunk records exact `end_line` and Muse memory `tier` (`evergreen`, `bank`, `entity`, `daily`, `other`), with automatic staged rebuild from schema v4 and preserved `embed_cache`.
- **Tier- and recency-aware hybrid ranking & filters**:
  - Gentle curated-tier priority boost (`evergreen`, `bank`, `entity`) and `daily`-only soft recency decay (half-life configurable via `recency_half_life_days`; disable with `--no-recency` / `--no-tier-boost`).
  - Added `--until YYYY-MM-DD`, `--tier`, and `--max-per-file` filters plus Muse-compatible `citation` (`path#Lstart-Lend`), `end_line`, `tier`, and extended `--explain` boost telemetry.
- **Two-stage read-only retrieval (`mboost get`)**:
  - Fetch exact citations (`path#Lstart-Lend`, `path:line`), `--context N` windows, or fence-aware `--section` / `--heading` spans strictly within the read-only corpus (rejecting traversal, escaping symlinks, excluded dirs, and non-Markdown paths).
- **Muse memory health diagnostics**:
  - `mboost status` and `mboost lint` now monitor standing context-file character budgets (`MEMORY.md`, `AGENTS.md`, `USER.md`, `SOUL.md`) and daily-to-curated consolidation lag.
- **Zero-dependency stdio MCP server (`mboost mcp`) & Muse templates**:
  - Added stdlib JSON-RPC 2.0 MCP server (`memory_search`, `memory_get`, `memory_lint`, `memory_status`) reusing the warm in-process ONNX session across queries.
  - Bundled `integrations/muse/` (`SKILL.md`, `AGENTS.snippet.md`, `mcp-config.example.json`).
- **Runtime compatibility**:
  - Added dual support for `tokenizers >= 1.0` (`CompiledTokenizer` + `Padding`/`Truncation`) alongside `tokenizers 0.20–0.22`.

## 0.2.1 (2026-12-11)

- **Search auto-refresh**: `mboost search` now refreshes changed files
  incrementally (under the index lock) before ranking when the index is
  behind the corpus, instead of only warning. The new `--no-refresh` flag
  keeps the previous warn-only behavior; `--no-stale-check` still skips the
  staleness probe entirely. A refresh never turns into a full rebuild (a
  model/schema mismatch is reported instead), a missing corpus directory is
  treated as an error rather than "everything deleted", and `--fts-only`
  searches stay zero-download — they warn on a stale index instead of
  refreshing it.
- **Faster refresh**: unchanged chunks stay in place during incremental
  indexing (only position columns are updated), FTS deletes are ordered to
  avoid per-file segment flushes, interactive connections defer WAL
  checkpointing to the explicit `index` run, and tokenization uses
  `encode_batch_fast` when available.
- **New model preset**: `static-embedding-japanese-1024` — the full 1024-dim
  variant of `hotchpotch/static-embedding-japanese`, sharing the 512
  preset's model cache download.
- Embedder cache keys now include the vector dimension, so two specs that
  share an ONNX file with different dims can never share an embedder.

## 0.2.0 (2026-12-09)

- Multilingual support: configurable embedding presets
  (`multilingual-e5-small` default, `static-multilingual`,
  `static-embedding-japanese`, `ruri-v3-30m`), dual FTS5 (trigram +
  unicode61) with NFKC/literal-punctuation routing, schema v4.

## 0.1.0 (2026-12-09)

- Initial release: read-only offline hybrid search (dual FTS5 + local ONNX)
  and freshness lint for Markdown memories.
