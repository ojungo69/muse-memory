# Changelog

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
