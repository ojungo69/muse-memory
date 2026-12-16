# muse-memory v0.3.0 — Muse Native Memory Companion Design

Date: 2026-12-16
Status: Approved (Option A — Read-Only Companion)

## Intent & Why

Meta Muse maintains native Markdown memories (`MEMORY.md`, `memory/YYYY-MM-DD.md`, `memory/people/`, `memory/groups/`, `memory/bank/{world,experience,opinions}.md`, `memory/index/`) and runs its own writes, prompt injection, and background `memory.consolidate`. Replacing native writes creates split-brain conflicts with Muse's runtime and internal claim tracking.

`muse-memory` therefore stays **strictly read-only on source Markdown** and optimizes for the exact gaps in Muse's native memory layer:
1. Multilingual/Japanese hybrid retrieval over the full Muse memory layout (including `memory/bank/` and entity frontmatter metadata).
2. Tier- and recency-aware ranking with two-stage `search` -> `get` citation workflow.
3. Deterministic freshness & context-budget auditing (`MEMORY.md` truncation risk, consolidation lag, `⏳ OPEN` tracking).
4. Zero-extra-dependency stdio MCP server (`mboost mcp`) for hot in-process ONNX reuse alongside ready-to-drop Muse `SKILL.md` / `AGENTS.md` templates.

## Goals / Non-Goals / Anti-Goals

- **Goals**:
  - Strictly read-only on all corpus Markdown files; tool state remains isolated in `.mboost/`.
  - Schema v5 (`end_line`, `tier`) with seamless automatic staged rebuild from v4 and preserved `embed_cache`.
  - Include `memory/bank/` in search by default while excluding it from `lint` by default to prevent duplicate task alerts.
  - Extract YAML frontmatter (`summary`, `description`, `title`, `aliases`, `tags`, `role`) into chunk search metadata while keeping frontmatter out of chunk body text.
  - Add `tier_boost`, `daily`-only soft recency decay, `--until`, `--tier`, `--max-per-file`, `--no-recency`, `--no-tier-boost`, `end_line`, and `citation` (`path#Lstart-Lend`).
  - Add safe read-only `mboost get` supporting `path#Lstart-Lend`, `path:line`, `--context N`, `--section`, and `--heading`.
  - Add deterministic Muse health checks: context file budget (`MEMORY.md`, `AGENTS.md`, `USER.md`, `SOUL.md`) and daily-to-curated consolidation lag.
  - Add zero-dependency stdio MCP server (`mboost mcp`) exposing `memory_search`, `memory_get`, `memory_lint`, and `memory_status`.
  - Bundle `integrations/muse/` (`SKILL.md`, `AGENTS.snippet.md`, `mcp-config.example.json`).
- **Non-Goals**:
  - Writing or mutating Markdown memory files, running LLM consolidation, or duplicating Muse's claim/provenance DB.
  - Adding third-party MCP SDK dependencies or background daemons.
- **Anti-Goals**:
  - Breaking existing offline CI tests, read-only `--out` guarantees, or existing `mboost search --json` / `mboost lint --json` consumers.
  - Allowing `mboost get` or MCP `memory_get` to read outside the configured corpus or follow escaping symlinks.

## Approaches Considered

- **Option A (Chosen — Read-Only Companion)**: Keep source Markdown strictly read-only; optimize indexing, ranking, two-stage retrieval, health auditing, and MCP/Skill integration around Muse's native memory layout. Clean separation of duties with zero split-brain risk.
- **Option B (Full Read/Write Replacement)**: Add `write`, `supersede`, and `consolidate`. Rejected because Meta Muse's runtime cannot be disabled from mutating `MEMORY.md` / `memory/` / `bank/`, causing dual-writer divergence.
- **Option C (Minimal CLI-Only Tuning)**: Skip MCP and `get`. Rejected because agents still suffer per-query ONNX cold starts in MCP-capable clients and lack section-level citation retrieval.

## Architecture & Component Contracts

### 1. Config & Corpus Layout (`mboost/config.py`)
- `SCHEMA_VERSION = 5`
- `DEFAULT_EXCLUDED_DIRS = frozenset({"index", ".mboost", ".git"})` (removes `"bank"` so `memory/bank/` is searchable by default).
- `DEFAULT_LINT_EXCLUDED_DIRS = frozenset({"bank"})` (configured via `[lint] exclude_dirs` / `MBOOST_LINT_EXCLUDE_DIRS`).
- `DEFAULT_CONTEXT_BUDGET_CHARS = 6000` (configured via `[lint] context_budget_chars` / `MBOOST_CONTEXT_BUDGET_CHARS`).
- `DEFAULT_CONSOLIDATION_LAG_DAYS = 7`, `DEFAULT_CONSOLIDATION_MIN_DAILY = 3`.
- `DEFAULT_RECENCY_HALF_LIFE_DAYS = 60.0` (configured via `[search] recency_half_life_days` / `MBOOST_RECENCY_HALF_LIFE_DAYS`).
- `VALID_TIERS = ("evergreen", "bank", "entity", "daily", "other")`.

### 2. Chunking, Frontmatter Metadata & Tiers (`mboost/chunking.py`)
- `classify_tier(rel_path: str, *, memory_file_rel: str | None = None) -> str`:
  - `evergreen`: matches `memory_file_rel` or basename `MEMORY.md` at root.
  - `bank`: `memory/bank/...` or top-level `bank/...`.
  - `entity`: `memory/people/...`, `memory/groups/...`, `memory/projects/...` (or flat `people/...`, `groups/...`, `projects/...`).
  - `daily`: basename matches `YYYY-MM-DD.md`.
  - `other`: fallback.
- `extract_frontmatter_meta(lines: Sequence[str]) -> dict[str, object]`: parses YAML frontmatter and extracts normalized `title`, `summary`, `aliases: list[str]`, `tags: list[str]`, `role`.
- `chunk_file(...)`:
  - Excludes YAML frontmatter lines (`1..fm_end`) from body chunks (if a file has only frontmatter and non-empty extracted metadata, emits one summary chunk starting at line 1 so the entity remains searchable).
  - Tracks exact `end_line` (1-based inclusive) on every chunk.
  - Attaches `frontmatter_meta` summary/aliases/tags into `format_chunk_meta()` so FTS5 `meta` and embedding headers make entity aliases/summaries searchable across all sub-sections.
- `format_citation(path: str, start_line: int, end_line: int | None = None) -> str`: `path#Lstart` if single-line else `path#Lstart-Lend`.

### 3. Storage (`mboost/db.py`)
- `chunks` table adds `end_line INTEGER NOT NULL DEFAULT 0` and `tier TEXT NOT NULL DEFAULT 'other'`, plus `CREATE INDEX IF NOT EXISTS idx_chunks_tier ON chunks(tier)`.
- `require_current_schema` enforces `SCHEMA_VERSION == 5` and presence of `end_line` and `tier`.
- `index_files` populates `end_line` and `tier` (derived via `classify_tier`), keeps unchanged chunks in place while updating changed position/tier columns, and preserves `embed_cache` across v4 -> v5 staged rebuilds.

### 4. Ranking & Filtering (`mboost/search.py`)
- `TIER_BOOSTS = {"evergreen": 1.12, "bank": 1.10, "entity": 1.06, "daily": 1.0, "other": 1.0}`.
- Soft recency multiplier for `daily` tier only (when `recency=True` and `doc_date` valid and `<= ref_today`):
  - `0.85 + 0.15 * (0.5 ** (age_days / half_life_days))` (range `[0.85, 1.0]`).
  - Non-daily tiers always use `1.0`.
- New `hybrid_search` parameters (all backward-compatible defaults):
  - `until: str | datetime.date | None = None`
  - `tiers: Sequence[str] | None = None`
  - `max_per_file: int | None = None`
  - `recency: bool = True`, `recency_today: datetime.date | None = None`, `recency_half_life_days: float | None = None`
  - `tier_boost: bool = True`
- Result dict adds `end_line`, `tier`, `citation`. When `explain=True`, `explain` adds `tier`, `tier_boost`, `recency_boost`, `raw_rrf`.

### 5. Safe Read-Only Retrieval (`mboost/retrieve.py`)
- `parse_target(target: str) -> tuple[str, int | None, int | None]`: supports `path#L10-L25`, `path#L10`, `path:10-25`, `path:10`, and plain `path`.
- `resolve_corpus_file(path_str: str, cfg: config.AppConfig) -> tuple[Path, str]`: resolves realpath, rejects symlinks escaping corpus, rejects non-Markdown files, rejects files outside `memory_file` / `memory_dir`, and rejects top-level `excluded_dirs` (`.mboost`, `.git`, `index`).
- `get_memory(target, *, cfg, start_line=None, end_line=None, context=0, section=False, heading=None, max_chars=24000) -> dict`:
  - Returns exact line slice, expanded `--context N` window, or full fence-aware Markdown section (`--section` / `--heading`).
  - Returns structured dict with `path`, `citation`, `tier`, `heading`, `heading_path`, `start_line`, `end_line`, `total_lines`, `truncated`, `frontmatter`, `text`.

### 6. Health Auditing (`mboost/lint.py` + `mboost/cli.py`)
- `collect_lint` excludes `cfg.lint_excluded_dirs` (default `{"bank"}`) unless `include_bank=True` (or explicit `files` passed).
- `collect_health(cfg, *, today=None, files=None) -> dict`:
  - Measures `MEMORY.md`, `AGENTS.md`, `USER.md`, `SOUL.md` character counts against `cfg.context_budget_chars` (`ok` / `warn` >=85% / `over_budget` >100%).
  - Computes consolidation lag: counts daily logs newer than the newest curated file (`MEMORY.md` / `memory/bank/*.md`) and days since last curated update; flags `lagging` when `days >= 7` and `daily_since_curated >= 3`.
- Surfaced in `mboost status [--json]` (`health` object + actionable entries in `warnings`) and `mboost lint` (Markdown health summary + JSON `health` key when `not only_action`).

### 7. Zero-Dependency Stdio MCP Server (`mboost/mcp_server.py`)
- New CLI subcommand: `mboost mcp` (inherits common `--root`, `--config`, `--model`, etc.).
- Line-delimited JSON-RPC 2.0 over stdin/stdout; all logs/warnings strictly to stderr.
- Methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`.
- Tools (all annotated `readOnlyHint: true`): `memory_search`, `memory_get`, `memory_lint`, `memory_status`.
- Reuses in-process `_EMBEDDER_CACHE` across tool calls and performs incremental auto-refresh on `memory_search` when enabled.

### 8. Muse Integration Templates (`integrations/muse/`)
- `integrations/muse/SKILL.md`: concise playbook for Meta Muse VM and Muse Code.
- `integrations/muse/AGENTS.snippet.md`: short routing rules for `AGENTS.md`.
- `integrations/muse/mcp-config.example.json`: stdio MCP server registration snippet.
