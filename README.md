# memory-boost

**English** | [日本語](README.ja.md)

A lightweight, **read-only**, offline-first CLI toolkit that adds **SQLite hybrid search (FTS5 trigram + always-on 1–2 char IDF + local ONNX embeddings)** and **convention-first freshness linting** to file-based Markdown memories (personal knowledge bases, daily logs, Obsidian vaults, or coding-agent memory folders).

- **Strictly read-only on source files**: Your Markdown files remain the single source of truth and are never modified. All generated state (`index.db`, `lint-ack.json`, `model-cache/`) lives inside a tool-owned directory (`.mboost/` by default).
- **Single SQLite file, zero daemons**: Stores raw chunks, normalized float32 embedding BLOBs (scored via in-memory NumPy dot product), external-content FTS5 `trigram`, and a query embedding cache in one SQLite database—no background services, no external vector DB, and no native SQLite extension loading required.
- **100% local and offline**: Runs directly on `onnxruntime` + `tokenizers` with zero API keys or cloud dependencies.
- **Bilingual (Japanese/CJK + English)**: High lexical and semantic recall on Japanese, English, and mixed-script notes without heavy morphological analyzers.

---

## Quickstart (Using the Bundled Example Corpus)

```bash
# 1. Install in a virtual environment (Python 3.11+)
python3 -m venv .venv
source .venv/bin/activate
pip install .

# 2. Index the bundled synthetic example corpus
#    (On first run, downloads the default ~34 MiB MIT ONNX model atomically from Hugging Face Hub)
mboost index --root examples/corpus

# 3. Hybrid search, mixed 3+2 char Japanese queries, --fts-only, and pre-filters
mboost search "Aurora release checklist" --root examples/corpus
mboost search "北風クラウド 構成" --root examples/corpus
mboost search "税" --fts-only --root examples/corpus --limit 3
mboost search "Project Beacon" --since 2026-11-20 --path people/ --root examples/corpus

# 4. Run read-only freshness lint (convention-first by default)
mboost lint --root examples/corpus
mboost lint --only-open --root examples/corpus
mboost lint --only-action --json --root examples/corpus
mboost lint --heuristics --root examples/corpus

# 5. Acknowledge or snooze items without editing Markdown files
mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31 --root examples/corpus
mboost lint-ack list --root examples/corpus

# 6. Inspect corpus, index freshness, FTS5 integrity, model cache, and acks
mboost status --check-fts --json --root examples/corpus
```

> You can also run directly from a repository checkout via `python memory_boost.py ...` without installing.

---

## Directory Layout & Configuration

With zero configuration, `memory-boost` looks relative to the current working directory:

```text
your-workspace/
├── MEMORY.md                 # Optional evergreen overview (included if present)
├── memory/                   # Read-only Markdown corpus
│   ├── 2026-11-25.md         # Daily logs named YYYY-MM-DD.md (auto-dated)
│   ├── 2026-11-29.md
│   ├── people/               # Optional nested topic/contact notes
│   │   └── alex-rivera.md
│   └── ...                   # Any nested *.md files
├── mboost.toml               # Optional config file (see mboost.toml.example)
└── .mboost/                  # Tool-owned state (gitignored)
    ├── index.db              # Single-file SQLite index (chunks + BLOBs + FTS5 + embed_cache)
    ├── lint-ack.json         # Tool-side ignore/snooze entries
    └── model-cache/          # Local ONNX model + tokenizer cache
```

**Flat layout**: If you explicitly pass `--root ./my-notes` (or set `MBOOST_ROOT`) to a directory that has no `memory/` subdirectory but contains top-level `*.md` files, `memory-boost` automatically treats `<root>` itself as `memory_dir` while deduplicating `MEMORY.md` and excluding `.mboost/` and `.git/`.

### Configuration Precedence

`CLI flags` > `Environment variables (MBOOST_*)` > `mboost.toml` > `Zero-config defaults`

| Option | CLI Flag | Env Var | `mboost.toml` Key | Default |
|---|---|---|---|---|
| Config file | `--config PATH` | `MBOOST_CONFIG` | — | Auto-discovers `<root>/mboost.toml` then `./mboost.toml` |
| Corpus root | `--root DIR` | `MBOOST_ROOT` | `[corpus] root` | Current working directory (`.`) |
| Memory dir | `--memory-dir DIR` | `MBOOST_MEMORY_DIR` | `[corpus] memory_dir` | `<root>/memory` (or `<root>` in flat mode) |
| Root summary | `--memory-file FILE` | `MBOOST_MEMORY_FILE` | `[corpus] memory_file` | `<root>/MEMORY.md` (if present; `""` disables) |
| Exclusions | `--exclude DIR` | `MBOOST_EXCLUDE_DIRS` | `[corpus] exclude_dirs` | `["bank", "index", ".mboost", ".git"]` (merged) |
| Max chunk chars | — | `MBOOST_MAX_CHUNK_CHARS` | `[corpus] max_chunk_chars` | `1200` |
| Tool data dir | `--data-dir DIR` | `MBOOST_DATA_DIR` | `[storage] data_dir` | `<root>/.mboost` |
| Model cache | — | `MBOOST_MODEL_CACHE` | `[storage] model_cache` | `<data_dir>/model-cache` |
| Embedding model | `--model KEY` | `MBOOST_MODEL` | `[search] model` | `"static-embedding-japanese"` |
| ONNX threads | — | `MBOOST_LOCAL_THREADS` | `[search] local_threads` | `min(2, cpu_count)` |

See [`mboost.toml.example`](mboost.toml.example) for a commented template. Common config flags (`--root`, `--config`, `--model`, etc.) may be placed before or after the subcommand.

---

## Hybrid Search & Local Embeddings

### 1. Local ONNX Models & First-Run Acquisition

- **Default model**: [`hotchpotch/static-embedding-japanese`](https://huggingface.co/hotchpotch/static-embedding-japanese) (512-dim Matryoshka, ~34 MiB, MIT License).
  - On first run (`mboost index` or hybrid `mboost search`), `memory-boost` **atomically downloads** the ONNX weights and `tokenizer.json` from Hugging Face Hub into `<data_dir>/model-cache/static-embedding-japanese/` via a temporary staging directory, validating the tokenizer before moving files into place.
  - Automatically selects the optimal quantized ONNX variant for your CPU (`arm64`, `avx512_vnni`, `avx512`, `avx2`, or standard `onnx/model.onnx` fallback).
  - Once cached, all subsequent indexing and searching run **100% offline** with zero network requests. Point `MBOOST_MODEL_CACHE` to a shared directory to reuse one cache across multiple corpora.
- **Optional higher-capacity model**: `ruri-v3-30m` (`cl-nagoya/ruri-v3-30m` via `sirasagi62/ruri-v3-30m-ONNX`, 256-dim, Apache-2.0, with asymmetric query/passage prefixes). Select via `--model ruri-v3-30m`, `MBOOST_MODEL=ruri-v3-30m`, or `[search] model = "ruri-v3-30m"`. Switching models automatically triggers a staged atomic rebuild on the next `mboost index`.

### 2. FTS5 `trigram` + Always-On 1–2 Char Corpus IDF + `--fts-only`

Standard SQLite FTS5 `trigram` cannot index 1–2 character tokens (such as `"税"`, `"AI"`, `"修正"`, or `"会議"`). Rather than only falling back when FTS5 returns zero rows, `memory-boost` **always** extracts 1–2 character terms—including mixed-script boundary segments like `"AI会議"` → `["ai", "会議"]` while never mechanically splitting pure Japanese phrases—and scores them with corpus IDF (giving heading metadata a `1.5x` weight).

Pass `--fts-only` to run pure lexical search (`FTS5 trigram + 1–2 char IDF`) without importing `onnxruntime` or `numpy` at all—ideal for ultra-fast keyword lookups or air-gapped environments before any model is downloaded.

### 3. Confidence-Gated RRF, Metadata Injection & Query Cache

- **Confidence-gated RRF**: Fixed-weight Reciprocal Rank Fusion (`FTS 2.0 : Vec 1.0`, `k = 60`, pool = 50) suffers from mathematical lock-out where weak FTS rank #50 (`2.0 / 109 = 0.01835`) outscores vector rank #1 (`1.0 / 60 = 0.01667`). `memory-boost` dynamically scales FTS weight from per-unit lexical BM25 density:
  - `conf = min(1.0, (max_score / n_units) / 3.0)`
  - `w_FTS = 0.6 + 1.2 * conf` (range `[0.6, 1.8]`) with `k = 20` and a `0.30` relative-score factor.
  - Strong exact keyword matches stay at the top, while paraphrase queries with weak trigram overlap yield cleanly to semantic vector matches.
- **Metadata prefixing without polluting snippets**: `[rel_path | H1 > H2 | YYYY-MM-DD]` is prepended to embedded text and indexed in the `meta` column of `chunks_fts(meta, text)`, while `chunks.text` stays completely raw for clean CLI snippets.
- **Exact pre-filtering (`--since`, `--path`)**: Filters are resolved against `chunks` *before* FTS5 and NumPy dot-product scoring so narrow date/path slices never return empty due to post-filter truncation.
- **Query embedding cache (`embed_cache`)**: Repeated search queries reuse cached normalized vectors inside `index.db` (and survive `index --full` staged rebuilds for the same model).

---

## Freshness Lint, `--out` Guard & `lint-ack`

### Convention-First `mboost lint`

By default (`mode=conventions`), `mboost lint` focuses strictly on explicit markers for high signal-to-noise output:

- **Explicit markers**: Leading `⏳ OPEN (due: YYYY-MM-DD)` (also supports `deadline:`, `期限:`, `締切:`, and `YYYY年M月D日`) and `✅ DONE` / `✔ DONE` / `DONE`.
- **Three `⏳ OPEN` buckets**:
  1. **Overdue / Due Today** (`priority = 0`) — actionable items surfaced by `--only-action`.
  2. **No Deadline** (`priority = 1`, `date = null`) — explicitly tracked so undated `⏳ OPEN` lines (including standalone `## ⏳ OPEN — ...` headings or lines mentioning a historical log date) are never silently dropped or misclassified as overdue.
  3. **Upcoming** — future due dates separated into a reference section.
- **Opt-in `--heuristics`**: Adds bilingual (English + Japanese) past-date + pending-wording detection (protecting negated completion phrases like `not yet completed`, `unresolved`, `未完了`, `送信していない`) and a 30-day stale-note scan. Combine with `--only-open` to inspect only explicit `⏳ OPEN` lines.
- **Machine-readable output**: `--only-action --json` emits compact JSON with stable `ack_id` values on every item.

### `--out` Read-Only Corpus Protection Guard

When writing a report via `mboost lint --out PATH`, `memory-boost` resolves targets with `os.path.realpath`, rejects symlinks, refuses to overwrite `memory_file` or write anywhere inside `memory_dir`, and writes atomically via a same-directory temp file + `os.replace`. In flat layouts (`memory_dir == root`), writing inside the excluded tool directory (`.mboost/`) is permitted while corpus files remain strictly protected.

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

## Optional: Scheduled Indexing

`memory-boost` is intentionally non-resident. To keep your index fresh automatically, run `mboost index` from cron or a user timer:

**cron** (daily at 01:00):

```cron
0 1 * * * /path/to/.venv/bin/mboost index --root /path/to/your-notes >/dev/null 2>&1
```

**systemd user units** (`~/.config/systemd/user/mboost-index.service` and `.timer`):

```ini
# mboost-index.service
[Unit]
Description=Update memory-boost search index

[Service]
Type=oneshot
ExecStart=/path/to/.venv/bin/mboost index --root /path/to/your-notes
```

```ini
# mboost-index.timer
[Unit]
Description=Daily memory-boost incremental index

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
```

Reload and enable the `mboost-index.timer` unit through your systemd user manager.

---

## Limitations

- **Single-user local UTF-8 POSIX scope**: Designed for plain local filesystem paths on single-user machines (not remote SQLite URI/VFS paths or multi-tenant shared filesystems).
- **Corpus scale target (~50,000 chunks)**: Exact in-memory NumPy dot-product scoring at 512d float32 uses ~98 MiB and completes in tens of milliseconds up to ~50k chunks; `mboost status` emits a warning if a corpus exceeds this design limit.
- **First-run model download**: Requires network access to Hugging Face Hub once to fetch the ~34 MiB ONNX model unless `MBOOST_MODEL_CACHE` is pre-populated. Use `--fts-only` for zero-download lexical search.
- **Static embedding trade-off**: `static-embedding-japanese` prioritizes tiny footprint and instant CPU startup; for deeply paraphrased multi-clause queries, switch to `--model ruri-v3-30m`.
- **`lint-ack` duplicate-line shift**: Under a single ATX heading (`#`–`######`), identical lines are distinguished by 1-based occurrence order; deleting an earlier identical line shifts subsequent occurrences.
- **`--out` guard scope**: Protects against accidental corpus overwrites and symlinks via `os.path.realpath` for single-user CLI workflows; it is not designed as a multi-user kernel-level TOCTOU defense.

---

## License

MIT — see [`LICENSE`](LICENSE).
