# muse-memory

**English** | [日本語](README.ja.md)

A lightweight, **read-only**, offline-first CLI toolkit that adds **multilingual SQLite hybrid search (dual FTS5 + script-aware IDF + local ONNX embeddings)** and **convention-first freshness linting** to file-based Markdown memories (personal knowledge bases, daily logs, Obsidian vaults, or coding-agent memory folders).

- **Strictly read-only on source files**: Your Markdown files remain the single source of truth and are never modified. All generated state (`index.db`, `lint-ack.json`, `model-cache/`) lives inside a tool-owned directory (`.mboost/` by default).
- **Multilingual (100+ languages) out of the box**: Defaults to `intfloat/multilingual-e5-small` (MIT ONNX, 100 languages) paired with dual external-content FTS5 (`unicode61 remove_diacritics 2` + `trigram`) for accurate retrieval across English, accented European languages, Japanese, Chinese, Korean, and mixed-script notes without heavy morphological analyzers.
- **Single SQLite file, zero daemons**: Stores raw chunks, normalized float32 embedding BLOBs (scored via in-memory NumPy dot product), dual external-content FTS5 tables, and a query embedding cache in one SQLite database—no background services, no external vector DB, and no native SQLite extension loading required.
- **100% local and offline**: Runs directly on `onnxruntime` + `tokenizers` with zero API keys or cloud dependencies.

---

## Quickstart (Using the Bundled Example Corpus)

```bash
# 1. Install in a virtual environment (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate
pip install .

# 2. Inspect available embedding presets and local cache status
mboost models --root examples/corpus

# 3. Index the bundled synthetic example corpus
#    (On first run, downloads the default ~129 MiB MIT ONNX model atomically with a 1-line stderr notice)
mboost index --root examples/corpus

# 4. Multilingual hybrid search, tier/date filters, frontmatter aliases, --explain, and two-stage `get`
mboost search "Go CI pipeline" --root examples/corpus
mboost search "cafe munchen" --fts-only --root examples/corpus
mboost search "北風クラウド 構成" --root examples/corpus
mboost search "AI회의" --fts-only --root examples/corpus
mboost search "アレックス" --tier entity --fts-only --root examples/corpus
mboost search "Aurora release checklist" --explain --no-stale-check --root examples/corpus
mboost search "Project Beacon" --since 2026-11-20 --until 2026-12-31 --path people/ --max-per-file 2 --root examples/corpus
mboost get "memory/people/alex-rivera.md#L7-L13" --section --root examples/corpus

# 5. Run read-only freshness lint (convention-first by default; deterministic --today override)
mboost lint --root examples/corpus
mboost lint --today 2026-12-09 --only-open --root examples/corpus
mboost lint --only-action --json --root examples/corpus
mboost lint --heuristics --root examples/corpus

# 6. Acknowledge or snooze items without editing Markdown files
mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31 --root examples/corpus
mboost lint-ack list --root examples/corpus

# 7. Inspect corpus, index freshness, dual FTS5 integrity, model cache, acks, and Muse health
mboost status --check-fts --json --root examples/corpus

# 8. Optional: run zero-dependency stdio MCP server (keeps ONNX session warm across calls)
mboost mcp --root examples/corpus
```

> Both `mboost` (short primary command) and `muse-memory` are installed as console scripts. You can also run directly from a repository checkout via `python memory_boost.py ...` without installing.

---

## Directory Layout & Configuration

With zero configuration, `muse-memory` looks relative to the current working directory:

```text
your-workspace/
├── MEMORY.md                 # Optional evergreen overview (included if present)
├── memory/                   # Read-only Markdown corpus
│   ├── 2026-11-25.md         # Daily logs named YYYY-MM-DD.md (auto-dated)
│   ├── 2026-11-29.md
│   ├── 2026-12-02.md
│   ├── bank/                 # Optional Muse curated bank (world.md, experience.md, opinions.md)
│   │   └── world.md          # Indexed for search by default; excluded from `lint` by default
│   ├── people/               # Optional nested topic/contact notes (frontmatter aliases/summary indexed)
│   │   └── alex-rivera.md
│   └── ...                   # Any nested *.md files
├── mboost.toml               # Optional config file (see mboost.toml.example)
└── .mboost/                  # Tool-owned state (gitignored)
    ├── index.db              # Single-file SQLite index (chunks + BLOBs + dual FTS5 + embed_cache)
    ├── lint-ack.json         # Tool-side ignore/snooze entries
    └── model-cache/          # Local ONNX model + tokenizer cache
```

**Flat layout**: If you explicitly pass `--root ./my-notes` (or set `MBOOST_ROOT`) to a directory that has no `memory/` subdirectory but contains top-level `*.md` files, `muse-memory` automatically treats `<root>` itself as `memory_dir` while deduplicating `MEMORY.md` and excluding `.mboost/` and `.git/`.

### Configuration Precedence

`CLI flags` > `Environment variables (MBOOST_*)` > `mboost.toml` > `Zero-config defaults`

| Option | CLI Flag | Env Var | `mboost.toml` Key | Default |
|---|---|---|---|---|
| Config file | `--config PATH` | `MBOOST_CONFIG` | — | Auto-discovers `<root>/mboost.toml` then `./mboost.toml` |
| Corpus root | `--root DIR` | `MBOOST_ROOT` | `[corpus] root` | Current working directory (`.`) |
| Memory dir | `--memory-dir DIR` | `MBOOST_MEMORY_DIR` | `[corpus] memory_dir` | `<root>/memory` (or `<root>` in flat mode) |
| Root summary | `--memory-file FILE` | `MBOOST_MEMORY_FILE` | `[corpus] memory_file` | `<root>/MEMORY.md` (if present; `""` disables) |
| Exclusions (search) | `--exclude DIR` | `MBOOST_EXCLUDE_DIRS` | `[corpus] exclude_dirs` | `["index", ".mboost", ".git"]` (merged) |
| Exclusions (lint) | `--include-bank` | `MBOOST_LINT_EXCLUDE_DIRS` | `[lint] exclude_dirs` | `["bank"]` |
| Context budget | — | `MBOOST_CONTEXT_BUDGET_CHARS` | `[lint] context_budget_chars` | `6000` |
| Consolidation lag | — | `MBOOST_CONSOLIDATION_LAG_DAYS` | `[lint] consolidation_lag_days` | `7` |
| Max chunk chars | — | `MBOOST_MAX_CHUNK_CHARS` | `[corpus] max_chunk_chars` | `1200` |
| Tool data dir | `--data-dir DIR` | `MBOOST_DATA_DIR` | `[storage] data_dir` | `<root>/.mboost` |
| Model cache | — | `MBOOST_MODEL_CACHE` | `[storage] model_cache` | `<data_dir>/model-cache` |
| Embedding model | `--model KEY` | `MBOOST_MODEL` | `[search] model` | `"multilingual-e5-small"` |
| ONNX threads | — | `MBOOST_LOCAL_THREADS` | `[search] local_threads` | `min(2, cpu_count)` |
| Recency half-life | `--no-recency` | `MBOOST_RECENCY_HALF_LIFE_DAYS` | `[search] recency_half_life_days` | `60` |

See [`mboost.toml.example`](mboost.toml.example) for a commented template. Common config flags (`--root`, `--config`, `--model`, etc.) may be placed before or after the subcommand.

---

## Embedding Models

Run `mboost models` (or `mboost models --json`) to inspect all built-in presets, active selection, and local cache status:

| Preset Key | Model / Source | Languages | Dim / Max Len | Approx Size | Pooling / Prefixes | License | Best For |
|---|---|---|---:|---:|---|---|---|
| **`multilingual-e5-small`** *(default)* | `intfloat/multilingual-e5-small` | 100 languages | 384 / 512 | ~129 MiB | Mean / `query: `, `passage: ` | MIT | General multilingual asymmetric search & paraphrases |
| `static-multilingual` | `sentence-transformers/static-similarity-mrl-multilingual-v1` | 50+ languages | 512 / 512 | ~106 MiB | Pre-pooled 2D / none | Apache-2.0 | Fast CPU multilingual indexing & low-latency queries |
| `static-embedding-japanese` | `hotchpotch/static-embedding-japanese` | JA, EN | 512 / 512 | ~34 MiB | Pre-pooled 2D / none | MIT | Ultra-fast lightweight JA+EN CPU search (auto-selects SIMD quantization) |
| `static-embedding-japanese-1024` | `hotchpotch/static-embedding-japanese` | JA, EN | 1024 / 512 | ~34 MiB | Pre-pooled 2D / none | MIT | Same download as the 512 preset (shared cache), full 1024-dim vectors |
| `ruri-v3-30m` | `cl-nagoya/ruri-v3-30m` (`sirasagi62/ruri-v3-30m-ONNX`) | JA | 256 / 512 | ~42 MiB | Mean / `検索クエリ: `, `検索文書: ` | Apache-2.0 | Deep Japanese paraphrase retrieval |

- **First-run atomic acquisition**: On first run (`mboost index` or hybrid `mboost search`), `muse-memory` prints a 1-line download notice to `stderr`, downloads the ONNX weights and `tokenizer.json` from Hugging Face Hub into a temporary staging directory, validates the tokenizer, and atomically moves files into `<data_dir>/model-cache/<model-key>/`. The `static-embedding-japanese-1024` preset shares the `static-embedding-japanese` directory (same files, wider vectors), so pre-seeding that one directory covers both.
- **100% offline after cache population**: Subsequent runs make zero network requests. Point `MBOOST_MODEL_CACHE` to a shared directory to reuse one model cache across multiple corpora.
- **Switching models**: Select a preset via `--model <key>`, `MBOOST_MODEL=<key>`, or `[search] model = "<key>"`. Switching models automatically triggers an atomic staged full rebuild on the next `mboost index`.

---

## Hybrid Search Architecture

### 1. Dual External-Content FTS5 + Script-Aware Routing (Schema v5)

Single-tokenizer FTS5 fails on either unspaced Asian scripts or Latin/European languages. `muse-memory` maintains **two external-content FTS5 virtual tables** backed by the single `chunks` table (zero duplicated text storage):

- **`chunks_fts_words` (`tokenize='unicode61 remove_diacritics 2'`)**: Handles space-delimited languages (English, European, Cyrillic, Greek, Arabic, Korean, etc.) in O(log N) with exact word boundaries and native diacritic folding (`cafe` ↔ `café`, `munchen` ↔ `München`, `öl` ↔ `ÖL`). Short English technical terms (`Go`, `CI`, `DB`, `AI`) match cleanly without substring false positives (`waiting`/`going`/`decision`) or stopword table scans.
- **`chunks_fts` (`tokenize='trigram'`)**: Handles unspaced CJK/Southeast Asian scripts (with overlapping 3-char expansion) and whole-token non-CJK substring/identifier hits (`auth` → `oauth_token`) without shattering long Latin words (`configuration`) into noisy 3-char fragments.
- **Script-aware 1–2 char corpus IDF**: Always extracts 1–2 char CJK/Hangul tokens (`"税"`, `"修正"`, `"会議"`, `"회의"`) and mixed-script compounds (`"AI会議"` → `["ai", "会議"]`, `"AI회의"` → `["ai", "회의"]`), applying an ASCII word-boundary regex `(?<![a-z0-9])t(?![a-z0-9])` to short ASCII segments and a `1.5x` weight to heading metadata. Surrounding query punctuation (`API?`, `Go,`, `(CI)`) is trimmed while preserving inner punctuation (`v2.0`, `utf-8`, `c++`).
- **Zero-download `--fts-only`**: Runs the full dual-FTS5 + script-aware IDF pipeline without importing `onnxruntime` or `numpy`.

### 2. Confidence-Gated RRF, Cosine Margin, `--explain` & Fast Path

- **Confidence-gated RRF with vector cosine margin**: Scales lexical weight dynamically from per-unit lexical score density (`max_lex = max(fts_bm25 + fts_short_idf)` across lexical candidates) while incorporating relative cosine similarity margins:
  - `conf = min(1.0, (max_lex / n_units) / 3.0)`
  - `w_FTS = 0.35 + 1.45 * conf` (range `[0.35, 1.80]`), `k = 20`, `0.30` relative lexical factor (`lex / max_lex`)
  - Vector contribution scales by `0.75 + 0.25 * (cos / max_cos)` (`HYBRID_REL_VEC_MIX = 0.25`)
  - Exact keyword matches keep full lexical priority, while weak/incidental lexical overlap yields cleanly to strong semantic paraphrase matches.
- **Ranking diagnostics (`--explain`)**: Pass `mboost search "..." --explain` (or `--explain --json`) to inspect per-result `rrf`, `fts`, `vec`, `fts_weight`, `fts_bm25`, `fts_short_idf` (covering 1–2 char IDF and normalized fallback IDF when FTS5 misses), `fts_rank`, `vec_sim`, and `vec_rank`.
- **Self-refreshing search**: `mboost search` probes corpus staleness with a lightweight `files` table check; when the index is behind, it refreshes the changed files incrementally under the index lock before ranking, so results never come silently from a stale index. Pass `--no-refresh` to keep the previous warn-only behavior, or `--no-stale-check` in tight agent loops to skip the per-query corpus `stat()` walk entirely.
- **Muse tiers, frontmatter metadata, and soft recency**: Every chunk is classified into a Muse tier (`evergreen`, `bank`, `entity`, `daily`, `other`) with exact `end_line` and `citation` (`path#Lstart-Lend`). YAML frontmatter (`summary`, `aliases`, `tags`, `role`) is stripped from body snippets and injected into `[rel_path | H1 > H2 | aliases/summary | YYYY-MM-DD]`. Curated tiers get a gentle boost (`--no-tier-boost` disables) and `daily` logs get a gentle recency decay (`--no-recency` disables). `--since`, `--until`, `--path`, `--tier`, and `--max-per-file` pre-filter or diversify results.
- **Two-stage citation retrieval (`mboost get`)**: Follow up any search hit with `mboost get "path#Lstart-Lend" --section` (or `--context N` / `--heading "..."`). Strictly rejects path traversal, escaping symlinks, excluded dirs, and non-Markdown files.
- **Muse health diagnostics (`status` / `lint`)**: Tracks standing context-file character budgets (`MEMORY.md`, `AGENTS.md`, `USER.md`, `SOUL.md` against `context_budget_chars`) and daily-to-curated consolidation lag without touching source files.
- **Zero-dependency stdio MCP server (`mboost mcp`) & Muse integration**: Exposes read-only `memory_search`, `memory_get`, `memory_lint`, and `memory_status` over stdlib JSON-RPC 2.0 while reusing the warm in-process ONNX session. Drop-in templates live in `integrations/muse/` (`SKILL.md`, `AGENTS.snippet.md`, `mcp-config.example.json`).
- **Query embedding cache (`embed_cache`)**: Repeated queries reuse cached normalized vectors inside `index.db` (preserved across `index --full` staged rebuilds for the same model).

---

## Freshness Lint, `--out` Guard & `lint-ack`

### Convention-First `mboost lint`

By default (`mode=conventions`), `mboost lint` is language-agnostic and focuses strictly on explicit markers:

- **Explicit markers**: Leading `⏳ OPEN (due: YYYY-MM-DD)` (also supports `deadline:`, `期限:`, `締切:`, and `YYYY年M月D日`) and `✅ DONE` / `✔ DONE` / `DONE`.
- **Three `⏳ OPEN` buckets**:
  1. **Overdue / Due Today** (`priority = 0`) — actionable items surfaced by `--only-action`.
  2. **No Deadline** (`priority = 1`, `date = null`) — undated `⏳ OPEN` lines (including standalone `## ⏳ OPEN — ...` headings) are always preserved without being misclassified as overdue.
  3. **Upcoming** — future due dates separated into a reference section.
- **Deterministic date override (`--today YYYY-MM-DD`)**: Pin the evaluation date for reproducible CI pipelines, timezone-independent runs, or historical reviews.
- **Opt-in `--heuristics`**: Adds English + Japanese past-date + pending-wording detection (protecting negated completions like `not yet completed`, `unresolved`, `未完了`, `送信していない`) and a 30-day stale-note scan. Combine with `--only-open` to restrict output to explicit `⏳ OPEN` lines.
- **Machine-readable output**: `--only-action --json` emits compact JSON with stable `ack_id` values on every item.

### `--out` Read-Only Corpus Protection Guard

When writing a report via `mboost lint --out PATH`, `muse-memory` resolves targets with `os.path.realpath`, rejects symlinks, refuses to overwrite `memory_file` or write anywhere inside `memory_dir`, and writes atomically via a same-directory temp file + `os.replace`. In flat layouts (`memory_dir == root`), writing inside an excluded tool directory (`.mboost/`) is permitted while corpus files remain strictly protected.

### Tool-Side Acknowledgements (`mboost lint-ack`)

Silence or snooze items in `<data_dir>/lint-ack.json` without touching your Markdown files:

```bash
mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31
mboost lint-ack add --id <ack_id> --reason "Known archive entry"
mboost lint-ack list [--all] [--json]
mboost lint-ack remove <ack_id>
mboost lint-ack remove --expired
```

Identity keys use the deterministic v2 format `sha256("v2\0<norm_posix_path>\0<heading_path>\0<occurrence>\0<stripped_line>")[:16]`. Expired entries (`until < today`) automatically stop suppressing items so snoozed tasks resurface.

---

## Date & Timezone Semantics

| Surface | Rule |
|---|---|
| `mboost lint` | `open_overdue`, `open_today`, `upcoming_open`, and the 30-day `stale` cutoff are evaluated against the **host machine's local calendar date** (respects the `TZ` environment variable). Override deterministically with `--today YYYY-MM-DD`. |
| `mboost lint-ack` | `created_at`, active snooze evaluation (`until >= today`, inclusive), and `remove --expired` use the **host local calendar date**. |
| `mboost status` & `embed_cache` | Status report headers and `embed_cache.updated_at` audit stamps use the **host local calendar date** (no timezone offset suffix). |
| Markdown date extraction | Extracts **naive calendar dates** (`YYYY-MM-DD` and `YYYY年M月D日`) in priority order: filename > heading > body > YAML frontmatter. ISO timestamps with offsets (`2026-11-16T08:34:19Z`, `2026-12-08T23:30:00-05:00`) keep the literal calendar date written in the note (no timezone conversion). Time-of-day on deadlines (`2026-12-11 13:00`) is ignored (date granularity only). Ambiguous slash dates (`01/02/2026`) and prose dates (`Dec 9, 2026`) are intentionally not parsed. |
| `search --since YYYY-MM-DD` | Lexicographical comparison on naive ISO dates (`doc_date >= since`). Chunks with no extractable date (`doc_date == ""`) are excluded when `--since` is set. |
| File staleness (`index` / `search` / `status`) | Compares OS POSIX `st_mtime` epoch float seconds (timezone-independent UTC epoch) and byte size. |

---

## Optional: Scheduled Indexing

`muse-memory` is intentionally non-resident. To keep your index fresh automatically, run `mboost index` from cron or a systemd user timer:

**cron** (daily at 01:00):

```cron
0 1 * * * /path/to/.venv/bin/mboost index --root /path/to/your-notes >/dev/null 2>&1
```

**systemd user units** (`~/.config/systemd/user/mboost-index.service` and `.timer`):

```ini
# mboost-index.service
[Unit]
Description=Update muse-memory search index

[Service]
Type=oneshot
ExecStart=/path/to/.venv/bin/mboost index --root /path/to/your-notes
```

```ini
# mboost-index.timer
[Unit]
Description=Daily muse-memory incremental index

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
```

Reload and enable the `mboost-index.timer` unit through your systemd user manager.

---

## Limitations & Upgrading

- **Upgrading from schema v2/v3/v4 or switching models**: `mboost index` automatically detects schema version (v2/v3/v4 → v5), missing pooling metadata, or model/dimension/pooling changes and executes an atomic staged full rebuild. `mboost search` prints a clear rebuild instruction until `mboost index` is run. Query cache rows (`embed_cache`) migrate automatically from schema v2 (mean-pooled) and pooling-marked v3 indexes, while unmarked v3 caches (whose original pooling cannot be verified) are invalidated and recomputed on demand.
- **Chunk sizing (`max_chunk_chars`)**: Defaults to `1200` characters. For dense CJK or code-heavy corpora indexed with 512-token Transformer models (`multilingual-e5-small`, `ruri-v3-30m`), setting `max_chunk_chars = 900` (or `1000`) in `mboost.toml` avoids tail token truncation.
- **Heuristics language coverage**: Default `mboost lint` (`mode=conventions`, `⏳ OPEN` / `✅ DONE`) is language-agnostic. Opt-in `--heuristics` covers English and Japanese pending/completion/stale wordings.
- **Single-user local UTF-8 POSIX scope**: Designed for plain local filesystem paths on single-user machines (not remote SQLite URI/VFS paths or multi-tenant shared filesystems).
- **Corpus scale target (~50,000 chunks)**: Exact in-memory NumPy dot-product scoring at 384d–512d float32 uses ~73–98 MiB and completes in tens of milliseconds up to ~50k chunks; `mboost status` warns if a corpus exceeds this design limit.
- **First-run model download**: Requires network access to Hugging Face Hub once to fetch the chosen ONNX model unless `MBOOST_MODEL_CACHE` is pre-populated. Use `--fts-only` for zero-download lexical search.
- **`lint-ack` duplicate-line shift**: Under a single ATX heading (`#`–`######`), identical lines are distinguished by 1-based occurrence order; deleting an earlier identical line shifts subsequent occurrences.
- **`--out` guard scope**: Protects against accidental corpus overwrites and symlinks via `os.path.realpath` for single-user CLI workflows; it is not designed as a multi-user kernel-level TOCTOU defense.

---

## License

MIT — see [`LICENSE`](LICENSE).
