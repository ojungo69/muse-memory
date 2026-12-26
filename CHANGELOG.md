# Changelog

## 1.1.1 (2026-12-26)

- **TOML document parsing for `mboost.toml` (#7)**: Fixed config loading under `toml` 1.2.3 by parsing config files as TOML tables (`toml::from_str::<toml::Table>`) instead of single-value `toml::Value::from_str`, so valid `mboost.toml` files (including `mboost.toml.example`) load cleanly.
- **Linux release glibc compatibility (#8)**: Pinned `x86_64-unknown-linux-gnu` release builds to `ubuntu-24.04` and added a CI glibc ceiling check (`<= 2.39`).
- **TLS CA trust for model downloads (#9)**: Model downloads now trust the native OS CA store and honor `SSL_CERT_FILE` for corporate / TLS-intercepting proxy environments.
- **Model-mismatch guard & visibility (#10)**: Incremental `mboost index` now refuses silent model mismatches without `--full`, prints preset-aware remediation hints, and prominently shows the active embedding model in `mboost status` and `mboost index`.
- **Calibrated `mboost doctor` scoring rubric (#11)**: `info` findings are now advisory only (`0` penalty) and `warn` deductions (`-5` each) are capped at `-15` per category (`error` remains `-15` uncapped, starting from `100` floored at `0`), preventing healthy large corpora from collapsing to `0/100 (grade F)`; Markdown reports now include the `- Rubric:` summary line.

## 1.1.0 (2026-12-25)

- **True zero-model offline mode (`--fts-only` indexing)**:
  - Added `mboost init --fts-only` and `mboost index --fts-only`, building a full dual-FTS5 SQLite v5 index (`model_name = "fts-only"`, `dim = 0`, `pooling = "none"`) with zero ONNX calls and zero Hugging Face downloads.
  - Refuses accidental incremental downgrade of a hybrid index without `--full`; seamlessly upgrades `fts-only` → hybrid when running `mboost index` without `--fts-only`.
  - `mboost status` suppresses false `model-cache missing` warnings for `fts-only` indexes and displays `(fts-only, no model)`.
  - MCP `memory_search` with `fts_only: true` and `refresh: true` auto-initializes and incrementally refreshes offline `fts-only` indexes without requiring ONNX.
- **Read-only Markdown memory graph (`mboost graph` & MCP `memory_graph`)**:
  - Zero-dependency graph builder (`src/graph.rs`) extracting Markdown `link`, `wikilink`, `citation` (`path.md#Lstart-Lend`), and entity `mention` edges (with CJK >= 2 / ASCII >= 3 word-boundary guards).
  - Focus any note by path, stem, title, or YAML alias (`--note "アレックス" --depth 1|2`), inspect hubs/orphans, export Mermaid (`--mermaid`) or JSON (`--json`), with default-on secret redaction on edge snippets.
- **Semantic cached-embedding duplicate detection in `mboost doctor`**:
  - Wired `DoctorOptions.use_index` and `similarity_threshold` (default `0.92`) to detect cross-language semantic duplicates from cached `index.db` vectors (read-only, capped at 2,000 chunks, masked/redacted previews, graceful skip on missing/`fts-only`/locked DBs).
- **Ecosystem & Showcase**:
  - Added native Meta Muse Code plugin manifest (`.muse-plugin/plugin.json`, also packaged inside release tarballs).
  - Added self-contained dark terminal showcase SVG (`assets/demo.svg`) and updated `README.md` / `README.ja.md` / `server.json` / `integrations/muse/SKILL.md`.

## 1.0.1 (2026-12-25)

- **Official MCP Registry & MCPB bundles**:
  - Added `.mcpb` desktop extension bundles (manifest v0.4) alongside `.tar.gz` archives for `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu`, verified in `SHA256SUMS.txt`.
  - Added `server.json` (Official MCP Registry manifest) and `glama.json` (Glama ownership manifest).
  - Updated `release.yml` to publish `io.github.ojungo69/muse-memory` to the Official MCP Registry via SHA-256-verified pinned `mcp-publisher v1.8.42` and GitHub OIDC.
  - Enabled first-search auto-initialization in MCP `memory_search` (`refresh: true`, `fts_only: false`) so fresh MCP/MCPB workspaces build `.mboost/index.db` automatically without requiring `mboost` on `PATH` (missing roots, `refresh: false`, and `fts_only: true` still fail without creating `.mboost/`).

## 1.0.0 (2026-12-25)

- **Full Rust rewrite — single static binary (`mboost` + `muse-memory`)**:
  - Replaced Python runtime/venv dependency with a single Rust binary (`edition = 2024`, `rust-version = 1.92`) statically linking ONNX Runtime (`ort 2.0.0-rc.15`), bundled SQLite with dual FTS5 (`rusqlite 0.44`), and Hugging Face `tokenizers 1.0.1` (`convert` feature enabled).
  - Includes all 6 model presets including `embeddinggemma-300m` (ported from `0.3.1`: `pooling = "sentence"` selecting `sentence_embedding`, `.onnx_data` external-weights sidecar downloads/cache checks, and pinned Hugging Face revisions).
  - Measured speedups on Apple M1 Max (`examples/corpus`, 10-run median CLI wall time vs Python v0.3.0): `search --fts-only` 50.1 → 17.7 ms (2.83×), hybrid `search` (cached) 80.7 → 12.5 ms (6.46×), `lint` 58.2 → 15.4 ms (3.78×), `get --section` 57.5 → 16.0 ms (3.59×), `status` 61.2 → 15.5 ms (3.95×). In-process / MCP p50: 0.10–1.66 ms.
  - Preserved 100% compatibility with existing SQLite schema v5 indexes, `mboost.toml`, `lint-ack.json` v2 SHA-256 keys, CLI flags, and MCP JSON-RPC 2.0 protocol (`2025-11-25`..`2024-11-05`).
- **New `mboost doctor` & MCP `memory_doctor`**:
  - Read-only 6-category memory health audit (`context_budget`/`entry_bloat`, `consolidation_lag`, `rule_drift`/safety leaks, `secret_exposure`, `broken_links`, duplicates & dormant notes + `dreams/` residue) returning a 0–100 score, grade, summary, and non-destructive fix hints.
- **Default-on secret redaction (`src/redact.rs`)**:
  - Detects high-precision credentials (GitHub, Anthropic, OpenAI, AWS, Slack, Google API, PEM private keys, credentialed URLs, JWT, Bearer tokens). Redacts `search`, `get`, and MCP `memory_search` / `memory_get` outputs to `[REDACTED:<kind>]` by default (`--no-redact` / `redact: false` opts out); `doctor` reports masked previews only.
- **New onboarding & benchmarking commands**:
  - `mboost init [--fts-only]`: detects corpus, builds index, and runs initial `doctor` audit.
  - `mboost connect [--target muse|claude|cursor|codex|all] [--apply]`: dry-run preview and safe workspace-local setup with embedded Muse templates and 1-prompt chat snippet.
  - `mboost bench [--iterations N] [--hybrid]`: in-process latency benchmark (`p50`/`p95`/`mean`/`min`/`max`).
- **Distribution, CI/Release, and documentation**:
  - Added POSIX `install.sh` (SHA-256 verified, HTTPS-only, no `sudo`), multi-platform release workflow (`aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`), cross-platform CI (SHA-pinned Actions, `fmt` + `clippy -D warnings` + `test`), `CONTRIBUTING.md`, GitHub issue templates, 2:1 banner (`assets/banner.png`), and refreshed EN/JA READMEs.
- **Breaking**: Removed the Python package (`mboost/`, `memory_boost.py`, `pyproject.toml`, `tests/test_*.py`). Install via `install.sh`, GitHub Releases, or `cargo install`.
- **Migration note (v0.3.1 `embeddinggemma-300m` users)**: v1.0.0 defaults to `multilingual-e5-small` (384d). If your existing `.mboost/index.db` was indexed with `embeddinggemma-300m` (768d), set `model = "embeddinggemma-300m"` under `[search]` in `mboost.toml` or pass `--model embeddinggemma-300m` (`MBOOST_MODEL=embeddinggemma-300m`) to keep using it without rebuilding.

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
