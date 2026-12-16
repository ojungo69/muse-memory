# muse-memory v0.3.0 Muse Companion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Optimize `muse-memory` as a strictly read-only companion to Meta Muse's native memory with full Muse corpus support, tier/recency-aware hybrid search, citation-based `get`, context-budget & consolidation-lag auditing, a zero-dependency stdio MCP server, and ready-to-use Muse integration templates.

**Architecture:** Bump SQLite schema to v5 (`end_line`, `tier`) with automatic staged rebuilds from v4. Extend `config.py` / `chunking.py` / `db.py` / `search.py` / `lint.py` / `cli.py` cleanly, add focused `mboost/retrieve.py` and `mboost/mcp_server.py` modules with zero new runtime dependencies, and bundle `integrations/muse/`.

**Tech Stack:** Python 3.11+ (tested on 3.13), SQLite FTS5, ONNX Runtime, NumPy, PyYAML, pytest, stdlib JSON-RPC 2.0.

**Spec:** `docs/superpowers/specs/2026-12-16-muse-companion-design.md`

## Global Constraints

- Strictly read-only on all corpus Markdown files; all tool state stays in `<data_dir>` (`.mboost/`).
- Zero new third-party runtime dependencies in `pyproject.toml`.
- All offline tests run in seconds with no network access.
- Preserve existing CLI flags and backward-compatible JSON fields (`path`, `heading`, `heading_path`, `doc_date`, `start_line`, `text`, `score`, `explain`).

## Review Focus

1. `mboost get` / MCP `memory_get` must reject path traversal (`../`), symlink escape, non-`.md` files, and files inside `.mboost` / `.git` / `index`.
2. Frontmatter-only entity files (e.g. `people/stub.md` with `aliases` + `summary` and empty body) must still index and be searchable without crashing.
3. Schema v4 -> v5 automatic rebuild must migrate `embed_cache` rows and reject v4 DBs on read-only search with a clear rebuild message.
4. `mboost mcp` must never leak non-JSON-RPC output to stdout (even during auto-refresh or model cache warnings) and must return `isError: true` for invalid tool arguments rather than crashing the loop.
5. `search --since` / `--until` / `--tier` / `--max-per-file` / `--no-recency` must handle edge cases (`since > until`, invalid tier name, future-dated daily note, undated chunks) deterministically.

---

### Task 1: Config, Corpus Tiers, Frontmatter Metadata, and Schema v5

**Files:**
- Modify: `mboost/__init__.py`, `pyproject.toml`, `mboost/config.py`, `mboost/chunking.py`, `mboost/db.py`
- Test: `tests/test_config.py`, `tests/test_chunking.py`, `tests/test_db_and_index.py`

**Interfaces:**
- Produces:
  - `config.SCHEMA_VERSION = 5`, `config.DEFAULT_EXCLUDED_DIRS = frozenset({"index", ".mboost", ".git"})`, `config.DEFAULT_LINT_EXCLUDED_DIRS = frozenset({"bank"})`, `config.VALID_TIERS`
  - `AppConfig.lint_excluded_dirs`, `AppConfig.context_budget_chars`, `AppConfig.consolidation_lag_days`, `AppConfig.consolidation_min_daily`, `AppConfig.recency_half_life_days`
  - `chunking.classify_tier(rel_path: str, *, memory_file_rel: str | None = None) -> str`
  - `chunking.extract_frontmatter_meta(lines: Sequence[str]) -> dict[str, object]`
  - `chunking.format_citation(path: str, start_line: int, end_line: int | None = None) -> str`
  - `chunk_file(...)` returning chunks with `end_line` and `fm_meta`, separating frontmatter from body
  - `chunks` table with `end_line` and `tier` + `idx_chunks_tier`

- [ ] **Step 1:** Add/update tests in `tests/test_config.py`, `tests/test_chunking.py`, and `tests/test_db_and_index.py` for bank inclusion, lint exclusion, tier classification, frontmatter extraction/body separation, `end_line`, and schema v4 -> v5 migration.
- [ ] **Step 2:** Implement `config.py`, `chunking.py`, and `db.py` changes and bump version to `0.3.0`.
- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_config.py tests/test_chunking.py tests/test_db_and_index.py -v` and confirm PASS.

---

### Task 2: Tier/Recency-Aware Ranking, Citations, and Filters

**Files:**
- Modify: `mboost/search.py`, `mboost/cli.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Consumes: `chunks.end_line`, `chunks.tier`, `chunking.format_citation`, `config.VALID_TIERS`, `AppConfig.recency_half_life_days`
- Produces:
  - `search.hybrid_search(..., until=None, tiers=None, max_per_file=None, recency=True, recency_today=None, recency_half_life_days=None, tier_boost=True)`
  - Result dicts include `end_line`, `tier`, `citation`, and extended `explain` (`tier`, `tier_boost`, `recency_boost`, `raw_rrf`)
  - CLI `search` flags: `--until`, `--tier`, `--max-per-file`, `--no-recency`, `--no-tier-boost`

- [ ] **Step 1:** Add unit tests in `tests/test_search.py` covering tier boost, daily-only recency decay, `--no-recency`, `--until`, `--tier`, `--max-per-file`, citations, frontmatter alias search, and edge cases (`since > until`, invalid tier, future date).
- [ ] **Step 2:** Implement `search.py` ranking/filtering updates and `cli.py` `search` flags/rendering.
- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_search.py -v` and confirm PASS.

---

### Task 3: Safe Read-Only Retrieval (`mboost get`)

**Files:**
- Create: `mboost/retrieve.py`
- Modify: `mboost/cli.py`
- Test: `tests/test_retrieve.py`

**Interfaces:**
- Consumes: `config.AppConfig`, `chunking.classify_tier`, `chunking.extract_frontmatter_meta`, `chunking.format_citation`, `chunking.match_fence_opener`, `chunking.is_fence_closer`
- Produces:
  - `retrieve.parse_target(target: str) -> tuple[str, int | None, int | None]`
  - `retrieve.resolve_corpus_file(path_str: str, cfg: config.AppConfig) -> tuple[Path, str]`
  - `retrieve.get_memory(target: str, *, cfg: config.AppConfig, start_line: int | None = None, end_line: int | None = None, context: int = 0, section: bool = False, heading: str | None = None, max_chars: int = 24_000) -> dict`
  - CLI subcommand `mboost get`

- [ ] **Step 1:** Write `tests/test_retrieve.py` testing citation parsing (`#L10-L25`, `:10`, plain path), `--context`, `--section` (fence-aware), `--heading`, truncation, and security rejections (traversal, symlink escape, excluded dirs, non-md).
- [ ] **Step 2:** Implement `mboost/retrieve.py` and wire `cmd_get` into `mboost/cli.py`.
- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_retrieve.py -v` and confirm PASS.

---

### Task 4: Muse Health Auditing (`context_budget` & `consolidation_lag` + `bank/` Lint Exclusion)

**Files:**
- Modify: `mboost/lint.py`, `mboost/cli.py`
- Test: `tests/test_lint_and_ack.py`, `tests/test_cli_and_examples.py`

**Interfaces:**
- Consumes: `config.AppConfig`, `chunking.target_files`, `chunking.classify_tier`
- Produces:
  - `lint.collect_health(cfg: config.AppConfig, *, today: datetime.date | None = None, files: Sequence[Path] | None = None) -> dict`
  - `lint.collect_lint(..., include_bank: bool = False)` excluding `cfg.lint_excluded_dirs` by default and attaching `health`
  - CLI `lint --include-bank` and `status` health reporting + warnings

- [ ] **Step 1:** Add tests in `tests/test_lint_and_ack.py` for `bank/` default exclusion vs `include_bank=True`, context budget thresholds (`ok`/`warn`/`over_budget`), and consolidation lag detection.
- [ ] **Step 2:** Implement `collect_health`, `lint` bank filtering, and `status` integration in `mboost/lint.py` and `mboost/cli.py`.
- [ ] **Step 3:** Run `.venv/bin/pytest tests/test_lint_and_ack.py tests/test_cli_and_examples.py -v` and confirm PASS.

---

### Task 5: Zero-Dependency Stdio MCP Server & Muse Integration Assets

**Files:**
- Create: `mboost/mcp_server.py`, `tests/test_mcp.py`, `integrations/muse/SKILL.md`, `integrations/muse/AGENTS.snippet.md`, `integrations/muse/mcp-config.example.json`
- Modify: `mboost/cli.py`, `mboost.toml.example`, `README.md`, `README.ja.md`, `CHANGELOG.md`, `examples/corpus/memory/bank/world.md`, `examples/corpus/memory/people/alex-rivera.md`

**Interfaces:**
- Consumes: `config.AppConfig`, `db.open_db`, `db.index_files`, `search.hybrid_search`, `retrieve.get_memory`, `lint.collect_lint`, `lint.collect_health`, `db.inspect_index_status`
- Produces:
  - `mcp_server.MCPServer` and `mcp_server.serve_stdio(cfg: config.AppConfig, ...)`
  - CLI subcommand `mboost mcp`
  - Bundled Muse integration assets and updated documentation

- [ ] **Step 1:** Write `tests/test_mcp.py` exercising `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call` for all 4 tools, stdout purity (no stray prints), error handling (`isError: true`, invalid JSON, unknown method/tool), and subprocess stdio round-trip.
- [ ] **Step 2:** Implement `mboost/mcp_server.py`, wire `cmd_mcp` into `mboost/cli.py`, add `integrations/muse/*`, and update docs/examples.
- [ ] **Step 3:** Run full pytest suite and CLI/MCP smoke checks; dispatch fresh reviewer subagent for whole-branch review and fix any findings.
