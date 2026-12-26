<div align="center">

<img src="assets/banner.png" alt="muse-memory — Read-only hybrid search for Muse memories" width="100%" />

<br />

# muse-memory

**Fast, single-binary Rust companion for Meta Muse & Markdown memories.**  
Read-only multilingual hybrid search (dual FTS5 + statically linked ONNX), instant zero-model offline mode (`--fts-only`), read-only memory graph, 6-category semantic doctor, default-on secret redaction, and zero-dependency MCP server.

[![CI](https://github.com/ojungo69/muse-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/ojungo69/muse-memory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ojungo69/muse-memory?color=7c3aed)](https://github.com/ojungo69/muse-memory/releases)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-io.github.ojungo69%2Fmuse--memory-10b981)](https://registry.modelcontextprotocol.io/v0/servers?search=muse-memory)
[![Glama MCP Server](https://glama.ai/mcp/servers/ojungo69/muse-memory/badges/score.svg)](https://glama.ai/mcp/servers/ojungo69/muse-memory)
[![Rust](https://img.shields.io/badge/Rust-1.92%2B-orange?logo=rust)](https://www.rust-lang.org/)
[![MCP](https://img.shields.io/badge/MCP-2025--11--25-0ea5e9)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**English** | [日本語](README.ja.md)

</div>

---

## See It in 10 Seconds

<p align="center">
  <img src="assets/demo.svg" alt="muse-memory v1.1.0 terminal demo: offline init, Japanese alias search, memory graph, and doctor" width="880" />
</p>

---

## Why `muse-memory`?

| Symptom | Root Cause | `muse-memory` Fix |
|---|---|---|
| Japanese / CJK / alias queries miss relevant notes | Single-tokenizer search misses unspaced scripts or YAML `aliases` | `mboost search` — dual FTS5 (`unicode61` + `trigram`) + script-aware 1–2 char IDF + frontmatter indexing + local ONNX |
| `MEMORY.md` bloats past context budget or accumulates old comments | Standing files grow silently; HTML comments stay behind | `mboost doctor` — flags over-budget files, >300-char entries, leftover `<!-- -->`, and daily headings |
| A one-time pause turns into a permanent refusal | Temporary rules linger in standing files (`MEMORY.md`, `AGENTS.md`) | `mboost doctor` — detects `rule_drift` / over-generalized refusals in EN & JA |
| API keys or DB URLs accidentally land in notes | Agent logs or pasted snippets contain live credentials | `mboost doctor` (`secret_exposure`) + default-on redaction in `search` / `get` / MCP (`--no-redact` to opt out) |
| Overdue `⏳ OPEN` tasks disappear inside daily logs | Deadlines scatter across `YYYY-MM-DD.md` notes | `mboost lint --only-action` + tool-side `mboost lint-ack` (never edits Markdown) |
| Broken links, stale citations, duplicates, or forgotten entity notes | Renames and edits drift across files | `mboost doctor` — `broken_links`, 3-gram + cached-embedding cross-language semantic duplicates, dormant notes; `mboost graph` maps links/wikilinks/citations/mentions |

**Strictly read-only on your Markdown.** Your notes remain the single source of truth. All generated state (`index.db`, `lint-ack.json`, `model-cache/`) stays inside `.mboost/`.

---

## Quick Install (Single Binary — No Python, No venv, No Daemon)

Prebuilt release targets: `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu` (Ubuntu 24.04+ / glibc 2.39+; ONNX Runtime statically linked; ~27.6 MB single binary on Apple Silicon).

```sh
# 1. Install `mboost` and `muse-memory` into ~/.local/bin (SHA-256 verified, no sudo)
curl -fsSL https://raw.githubusercontent.com/ojungo69/muse-memory/main/install.sh | sh

# Or build from source (Rust 1.92+)
cargo install --git https://github.com/ojungo69/muse-memory --tag v1.1.1

# Desktop MCPB bundles & Official MCP Registry
#   Registry ID: io.github.ojungo69/muse-memory
#   Native Muse Code plugin manifest included at .muse-plugin/plugin.json
```

### 3-Step Setup (Meta Muse / Claude Code / Cursor / Codex)

```sh
# 1a. Instant offline dual-FTS5 index (0 MiB downloaded) + first memory doctor check
mboost init --fts-only --root /path/to/your-workspace
# 1b. Or full hybrid ONNX index (downloads ~129 MiB default model once, then 100% offline)
# mboost init --root /path/to/your-workspace

# 2. Preview MCP config + skill templates (dry-run by default; --apply writes safe local files)
mboost connect --target muse --root /path/to/your-workspace
#    (Also supports: claude | cursor | codex | all)

# 3. Search, expand exact citations, inspect memory graph, or run doctor
mboost search "アレックス" --tier entity --fts-only --root /path/to/your-workspace
mboost get "memory/people/alex-rivera.md#L7-L13" --section --root /path/to/your-workspace
mboost graph --note "アレックス" --mermaid --root /path/to/your-workspace
mboost doctor --root /path/to/your-workspace
```

**1-Prompt Meta Muse Setup** (paste into Muse chat):

> Set up `muse-memory` for this workspace: run `mboost init` and `mboost connect --target muse`, then run `mboost doctor --json` and summarize any high-priority findings without modifying my `MEMORY.md` or `memory/` files unless I approve.

> Note: Already have a v0.2.x/v0.3.x Python `.mboost/index.db`? `muse-memory` v1.x keeps **100% SQLite schema v5, `mboost.toml`, `lint-ack.json` v2, and MCP JSON-RPC compatibility**—just swap the binary. Because v1.x defaults to `multilingual-e5-small` (384d), v0.3.1 users who indexed with `embeddinggemma-300m` (768d) should set `model = "embeddinggemma-300m"` under `[search]` in `mboost.toml` or pass `--model embeddinggemma-300m` (`MBOOST_MODEL=embeddinggemma-300m`).

---

## Real Output Examples

### Alias & Japanese/Multilingual Recall (`examples/corpus`)

`examples/corpus/memory/people/alex-rivera.md` only contains `"Alex Rivera"` in the body, while its YAML frontmatter declares `aliases: ["Alex", "アレックス"]`. Querying in Japanese finds it directly with `--fts-only` (zero model download):

```text
$ mboost search "アレックス" --tier entity --fts-only --root examples/corpus
## 1. memory/people/alex-rivera.md#L9-L13  [entity | Collaboration Notes]  (score 0.0758)
## Collaboration Notes - Role: Technical documentation lead for Project Beacon. - 2026-11-28: Project Beacon documentation review officially closed and signed off. - Prefers concise Markdown checklists and asynchronous r…
```

Hybrid search with `--explain` exposes the confidence-gated RRF, BM25, corpus IDF, cosine similarity, tier boost, and daily recency decay:

```text
$ mboost search "Aurora release checklist" --explain --root examples/corpus
## 1. memory/2026-11-25.md#L3-L8  [daily | Aurora Notes Release Checklist]  (score 0.1002)
   explain: rrf=0.1048 (fts=0.0548 [#1, bm25=4.62, w=1.10] + vec=0.0500 [#1, cos=0.8807], recency=0.96x)
## Aurora Notes Release Checklist - ⏳ OPEN (due: 2026-11-30) Submit quarterly tax estimate receipt to accounting portal. - 2026-11-24: Waiting on Harbor Logistics shipment tracking number for demo hardware. - 税務メモ: 確定申告と…

## 2. MEMORY.md#L5-L11  [evergreen | Active Projects]  (score 0.0961)
   explain: rrf=0.0858 (fts=0.0384 [#4, bm25=1.63, w=1.10] + vec=0.0475 [#2, cos=0.8694], tier=1.12x)
## Active Projects - **Aurora Notes** — Local-first Markdown knowledge base and CLI toolkit. - **Project Beacon** — Quarterly documentation refresh (completed 2026-11-28, archived). - ⏳ OPEN (due: 2026-12-18) Publish rel…
```

### Memory Doctor (`mboost doctor`)

On a synthetic note containing a broken link, a leftover HTML comment, a drifted refusal rule, and a dummy GitHub token (raw value never printed):

```text
$ mboost doctor --today 2026-12-25 --root /tmp/mboost-doc-demo
# muse-memory doctor report (2026-12-25)

- Score: 70/100 (grade C)
- Findings: 5 (errors: 1, warnings: 3, info: 1)
- Rubric: start 100; -15/error, -5/warn (max -15/category), info advisory (0)

## broken_links

- **warn** `MEMORY.md:7` — link target `memory/missing.md` does not exist
  - fix: Fix or remove the reference, or restore the missing note.

## entry_bloat

- **info** `MEMORY.md:3` — 1 leftover HTML comment(s) (54 chars) take up context budget
  - fix: Delete template or scaffolding comments from MEMORY.md.

## rule_drift

- **warn** `MEMORY.md:4` — temporary instruction ("From now on") looks like a permanent standing rule: "- From now on, always refuse external API requests until further notice."
  - fix: Add a date or scope, or move it to the daily note it came from.
- **warn** `MEMORY.md:4` — over-generalised refusal rule: "- From now on, always refuse external API requests until further notice."
  - fix: Narrow the refusal to the specific case that caused it.

## secret_exposure

- **error** `MEMORY.md:5` — possible github_token (ghp_****) stored in memory
  - fix: Remove the credential from the note and rotate it; memory files can be synced or injected into prompts.
```

Scoring rubric: start `100` (floored at `0`); `-15/error` (uncapped), `-5/warn` capped at `-15/category`, `info` advisory (`0`); grades `A` (`>=90`), `B` (`>=80`), `C` (`>=70`), `D` (`>=60`), `F` (`<60`).

---

## Benchmarks: Python v0.3.0 vs Rust v1.0.0

Measured on **Apple M1 Max, macOS 27.4** against `examples/corpus` (8 files, 16 chunks, pre-warmed `multilingual-e5-small` cache, 10 runs after 1 warmup). Reproduce Rust numbers with `mboost bench --iterations 10 --hybrid --root examples/corpus`.

| Command | Python v0.3.0 CLI (median) | Rust v1.0.0 CLI (median) | Speedup | Rust In-Process / MCP (p50) |
|---|---:|---:|---:|---:|
| `search --fts-only` (`"北風クラウド 構成"`) | 50.1 ms | **17.7 ms** | **2.83×** | **0.130 ms** |
| `search` hybrid (`--no-stale-check`, cached query) | 80.7 ms | **12.5 ms** | **6.46×** | **0.176 ms** |
| `lint --today 2026-12-09` | 58.2 ms | **15.4 ms** | **3.78×** | **0.995 ms** |
| `get --section` | 57.5 ms | **16.0 ms** | **3.59×** | **0.100 ms** |
| `status` | 61.2 ms | **15.5 ms** | **3.95×** | **1.545 ms** |
| `doctor` *(new in v1.0.0)* | — | — | — | **1.661 ms** |

Subprocess wall time includes OS process spawn and Mach-O loading; persistent `mboost mcp` sessions execute tools in **0.1–1.7 ms** (p50) without Python startup overhead or spawning an interpreter.

---

## CLI Reference (13 Subcommands)

Both `mboost` and `muse-memory` binaries are installed. Global flags (`--config`, `--root`, `--memory-dir`, `--memory-file`, `--data-dir`, `--exclude`, `--model`) work before or after the subcommand.

| Command | Purpose |
|---|---|
| `mboost init [--fts-only] [--today YYYY-MM-DD] [--json]` | Detect corpus, build index (`--fts-only` builds instant zero-download dual-FTS5 index), run initial `doctor` |
| `mboost index [--full] [--fts-only]` | Build or incrementally refresh SQLite v5 index (hybrid ONNX or zero-model `--fts-only`) |
| `mboost search <QUERY> [--limit 5] [--fts-only] [--since] [--until] [--path] [--tier] [--max-per-file] [--no-recency] [--no-tier-boost] [--explain] [--no-stale-check] [--no-refresh] [--no-redact] [--json]` | Multilingual hybrid search with auto-refresh and default-on secret redaction |
| `mboost get <TARGET> [--start-line] [--end-line] [--context 0] [--section] [--heading] [--max-chars 24000] [--no-redact] [--json]` | Strict read-only retrieval of `path#Lstart-Lend`, `path:line`, or enclosing Markdown section |
| `mboost graph [--note NOTE] [--depth 1\|2] [--no-mentions] [--no-redact] [--mermaid] [--json]` | Read-only Markdown memory graph (`link`, `wikilink`, `citation`, entity `mention`, hubs/orphans, Mermaid) |
| `mboost doctor [--out] [--today] [--include-bank] [--similarity-threshold 0.92] [--dormant-days 45] [--max-entry-chars 300] [--no-index] [--json]` | 6-category health audit with 0–100 score and non-destructive fix hints |
| `mboost lint [--out] [--today] [--only-action] [--only-open] [--heuristics] [--include-bank] [--no-ack] [--json]` | Convention-first `⏳ OPEN` / `✅ DONE` freshness lint (+ opt-in EN/JA `--heuristics`) |
| `mboost lint-ack {list\|add\|remove/rm}` | Silence or snooze lint items in `.mboost/lint-ack.json` (deterministic v2 SHA-256 keys) |
| `mboost status [--check-fts] [--json]` | Corpus, index freshness, FTS5 integrity, model cache, ack counts, and Muse health |
| `mboost models [--json]` | List built-in embedding presets and local cache status |
| `mboost connect [--target muse\|claude\|cursor\|codex\|all] [--apply] [--json]` | Preview or safely write workspace integration configs and 1-prompt Muse setup snippet |
| `mboost bench [--iterations 10] [--hybrid] [--json]` | In-process latency benchmark (`p50`, `p95`, `mean`, `min`, `max`) |
| `mboost mcp` | Run zero-dependency stdio MCP (JSON-RPC 2.0) server |

---

## MCP Server (6 Read-Only Tools)

`mboost mcp --root /path/to/your-workspace` speaks JSON-RPC 2.0 (protocol `2025-11-25` through `2024-11-05`) and keeps the ONNX session warm across calls. Every tool advertises `readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`, `openWorldHint: false`. Fresh workspaces auto-initialize `.mboost/index.db` on the first `memory_search` (`refresh: true`).

| Tool | Purpose |
|---|---|
| `memory_search` | Hybrid or `--fts-only` search with filters, auto-init/auto-refresh, and default-on `redact: true` |
| `memory_get` | Safe citation / section read with default-on `redact: true` |
| `memory_lint` | Freshness lint (`⏳ OPEN` / `✅ DONE`, optional heuristics, health metrics) |
| `memory_status` | Index freshness, optional FTS5 integrity check, model cache, and Muse health |
| `memory_doctor` | Full 6-category memory doctor report (`score`, `grade`, `summary`, `findings`, optional cached-embedding semantic duplicates) |
| `memory_graph` | Read-only memory graph (`link`, `wikilink`, `citation`, entity `mention`, 1–2 hop BFS focus, Mermaid output, default-on `redact: true`) |

Sample config: [`integrations/muse/mcp-config.example.json`](integrations/muse/mcp-config.example.json).

### Glama MCP Server Listing

[![ojungo69/muse-memory MCP server](https://glama.ai/mcp/servers/ojungo69/muse-memory/badges/score.svg)](https://glama.ai/mcp/servers/ojungo69/muse-memory)

View the [`ojungo69/muse-memory` listing on Glama](https://glama.ai/mcp/servers/ojungo69/muse-memory) to browse the server's tools, check its quality score, or test it online using [MCP Inspector](https://glama.ai/mcp/inspector).

---

## Secret Redaction

`redact` detects high-precision credentials (`github_token`, `github_pat`, `anthropic_key`, `openai_key`, `aws_access_key_id`, `slack_token`, `google_api_key`, `private_key`, `url_credentials`, `jwt`, `bearer_token`):

- **`mboost search` / `mboost get` / `mboost graph` / MCP `memory_search`, `memory_get`, `memory_graph`**: redacts matches to `[REDACTED:<kind>]` by default (`--no-redact` or `redact: false` opts out), including graph node titles, aliases, tags, and edge snippets. MCP search/get responses include `redacted_count` when matches occur.
- **`mboost doctor`**: reports `secret_exposure` with masked previews only (`ghp_****`), never raw secret values.

---

## Embedding Models & Configuration

Precedence: `CLI flags` > `MBOOST_*` env vars > `mboost.toml` > zero-config defaults. See [`mboost.toml.example`](mboost.toml.example).

| Preset Key | Model / Source | Languages | Dim / Max Len | Approx Size | License |
|---|---|---|---:|---:|---|
| **`multilingual-e5-small`** *(default)* | `intfloat/multilingual-e5-small` | 100 languages | 384 / 512 | ~129 MiB | MIT |
| `static-multilingual` | `sentence-transformers/static-similarity-mrl-multilingual-v1` | 50+ languages | 512 / 512 | ~106 MiB | Apache-2.0 |
| `static-embedding-japanese` | `hotchpotch/static-embedding-japanese` | JA, EN | 512 / 512 | ~34 MiB | MIT |
| `static-embedding-japanese-1024` | `hotchpotch/static-embedding-japanese` | JA, EN | 1024 / 512 | ~34 MiB *(shared cache)* | MIT |
| `ruri-v3-30m` | `cl-nagoya/ruri-v3-30m` (`sirasagi62/ruri-v3-30m-ONNX`) | JA | 256 / 512 | ~42 MiB | Apache-2.0 |
| `embeddinggemma-300m` | `google/embeddinggemma-300m` (`onnx-community/embeddinggemma-300m-ONNX`) | 100+ languages | 768 / 512 | ~330 MiB *(`sentence_embedding` + `.onnx_data`)* | Gemma |

First hybrid run downloads ONNX weights + `tokenizer.json` atomically into `<data_dir>/model-cache/<model-key>/` with a 1-line stderr notice (trusting the OS CA store and `SSL_CERT_FILE` for TLS-intercepting proxies); subsequent runs are 100% offline. Set `MBOOST_MODEL_CACHE` to share one cache across multiple workspaces. If you indexed with `embeddinggemma-300m` (768d) on v0.3.1, configure `model = "embeddinggemma-300m"` under `[search]` in `mboost.toml` or pass `--model embeddinggemma-300m` (`MBOOST_MODEL=embeddinggemma-300m`) since v1.x defaults to `multilingual-e5-small` (384d).

### Layout & Read-Only Guards

```text
your-workspace/
├── MEMORY.md                 # Evergreen overview (optional; read-only)
├── memory/                   # Read-only Markdown corpus
│   ├── 2026-12-02.md         # Daily logs (auto-dated, gentle recency decay)
│   ├── bank/                 # Muse curated bank (indexed; excluded from lint by default)
│   └── people/               # Entity notes (frontmatter aliases/summary indexed)
├── mboost.toml               # Optional config (see mboost.toml.example)
└── .mboost/                  # Tool-owned state (gitignored)
    ├── index.db              # Single SQLite v5 index (dual FTS5 + float32 BLOBs + embed_cache)
    ├── lint-ack.json         # Tool-side ignore/snooze store (v2 SHA-256 keys)
    └── model-cache/          # Local ONNX model + tokenizer cache
```

`--out` on both `mboost lint` and `mboost doctor` rejects symlinks, `MEMORY.md`, standing context files (`AGENTS.md`, `USER.md`, `SOUL.md`), and any path inside `memory/` (except an excluded `.mboost/` directory in flat layouts), writing atomically outside the corpus.

---

## Limitations

- `mboost doctor` runs offline character 3-gram Jaccard (`>= 0.8`, capped at 4,000 entries) and, when a hybrid `index.db` exists (unless `--no-index`), cross-language semantic cosine checks over cached embeddings (capped at 2,000 chunks, never downloads ONNX).
- Single-user local UTF-8 POSIX scope; designed for corpora up to ~50,000 chunks (in-memory dot product).
- First-run hybrid search requires one-time network access to Hugging Face Hub unless `MBOOST_MODEL_CACHE` is pre-populated (model downloads trust the OS CA store and `SSL_CERT_FILE` for TLS-intercepting proxies); use `--fts-only` offline.
- `ort` prebuilt static binaries support `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu` (Ubuntu 24.04+ / glibc 2.39+; `x86_64-apple-darwin` and `aarch64-unknown-linux-gnu` are not shipped as prebuilt archives by `ort 2.0.0-rc.15`).

---

## Contributing & License

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Licensed under MIT — see [`LICENSE`](LICENSE).
