<div align="center">

<img src="assets/banner.png" alt="muse-memory — Read-only hybrid search for Muse memories" width="100%" />

<br />

# muse-memory

**Meta Muse と Markdown 長期メモリ向けの、高速な単一バイナリ Rust コンパニオン。**  
読み取り専用・多言語ハイブリッド検索（デュアル FTS5 ＋ 静的リンク ONNX）・ゼロモデル完全オフライン（`--fts-only`）・メモリグラフ・6 カテゴリ意味的ドクター・既定オンの機密マスク・ゼロ依存 MCP サーバー。

[![CI](https://github.com/ojungo69/muse-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/ojungo69/muse-memory/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ojungo69/muse-memory?color=7c3aed)](https://github.com/ojungo69/muse-memory/releases)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-io.github.ojungo69%2Fmuse--memory-10b981)](https://registry.modelcontextprotocol.io/v0/servers?search=muse-memory)
[![Glama MCP Server](https://glama.ai/mcp/servers/ojungo69/muse-memory/badges/score.svg)](https://glama.ai/mcp/servers/ojungo69/muse-memory)
[![Rust](https://img.shields.io/badge/Rust-1.92%2B-orange?logo=rust)](https://www.rust-lang.org/)
[![MCP](https://img.shields.io/badge/MCP-2025--11--25-0ea5e9)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

[English](README.md) | **日本語**

</div>

---

## 10 秒デモ

<p align="center">
  <img src="assets/demo.svg" alt="muse-memory v1.1.0 ターミナルデモ: オフライン初期化・日本語別名検索・メモリグラフ・ドクター" width="880" />
</p>

---

## 解決できる課題（Symptom → Fix）

| 困りごと | よくある原因 | `muse-memory` の解決策 |
|---|---|---|
| 日本語・CJK・別名（alias）の検索が取りこぼされる | 単一トークナイザでは無空白文字や YAML `aliases` を拾えない | `mboost search` — デュアル FTS5（`unicode61`＋`trigram`）＋1〜2 文字 IDF＋フロントマター索引＋ローカル ONNX |
| `MEMORY.md` がコンテキスト予算を超え、コメントが残る | 常駐ファイルの肥大化・HTML コメント放置 | `mboost doctor` — 予算超過・300 文字超エントリ・`<!-- -->` 放置・日次見出し混入を検出 |
| 一度だけの「今は止めて」が恒久ルール化する | 一時指示や安全拒否の過剰一般化が常駐ファイルに残る | `mboost doctor` — 日英の `rule_drift` / 過剰拒否パターンを検出 |
| API キーや DB URL がメモに誤って保存される | エージェントログや貼り付け断片に機密値が混入 | `mboost doctor`（`secret_exposure`）＋ `search` / `get` / MCP の既定オン自動マスク（`--no-redact` で解除） |
| 期限超過の `⏳ OPEN` が日次ログに埋もれる | 期限タスクが `YYYY-MM-DD.md` 各地に散らばる | `mboost lint --only-action` ＋ ツール側 `mboost lint-ack`（Markdown は一切編集しない） |
| リンク切れ・引用ずれ・重複・休眠メモの蓄積 | ファイル移動や更新で参照が陳腐化 | `mboost doctor`（`broken_links`・3-gram ＋ キャッシュ埋め込み意味的重複・休眠メモ）＋ `mboost graph`（リンク/wikilink/引用/言及グラフ） |

**正本 Markdown に対して完全読み取り専用です。** 索引 DB（`index.db`）・`lint-ack.json`・モデルキャッシュ（`model-cache/`）はすべて `.mboost/` 配下に隔離します。

---

## インストール（単一バイナリ — Python・venv・デーモン不要）

ビルド済み配布ターゲット: `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`（Linux 向けは Ubuntu 24.04+ / glibc 2.39+ 対応。ONNX Runtime 静的リンク済み、Apple Silicon で約 27.6 MB の単一バイナリ）。

```sh
# 1. ~/.local/bin へ mboost と muse-memory を導入（SHA-256 検証付き・sudo 不要）
curl -fsSL https://raw.githubusercontent.com/ojungo69/muse-memory/main/install.sh | sh

# ソースからビルド（Rust 1.92+）
cargo install --git https://github.com/ojungo69/muse-memory --tag v1.1.1

# デスクトップ向け MCPB バンドル & 公式 MCP Registry
#   Registry ID: io.github.ojungo69/muse-memory
#   ネイティブ Muse Code プラグイン定義: .muse-plugin/plugin.json
```

### 3 ステップ導入（Meta Muse / Claude Code / Cursor / Codex）

```sh
# 1a. 即時オフライン FTS5 索引構築（モデル取得 0 MiB）＋初回 doctor 診断
mboost init --fts-only --root /path/to/your-workspace
# 1b. フルハイブリッド ONNX 索引（初回 ~129 MiB 取得、以降は完全オフライン）
# mboost init --root /path/to/your-workspace

# 2. MCP 設定とスキル配置を確認（既定は dry-run。--apply で安全にローカル配置）
mboost connect --target muse --root /path/to/your-workspace
#    （対応: muse | claude | cursor | codex | all）

# 3. 検索・引用読み出し・メモリグラフ・総合診断
mboost search "アレックス" --tier entity --fts-only --root /path/to/your-workspace
mboost get "memory/people/alex-rivera.md#L7-L13" --section --root /path/to/your-workspace
mboost graph --note "アレックス" --mermaid --root /path/to/your-workspace
mboost doctor --root /path/to/your-workspace
```

**Meta Muse チャット用 1 プロンプト導入**:

> Set up `muse-memory` for this workspace: run `mboost init` and `mboost connect --target muse`, then run `mboost doctor --json` and summarize any high-priority findings without modifying my `MEMORY.md` or `memory/` files unless I approve.

> 旧 Python 版（v0.2.x / v0.3.x）の `.mboost/index.db` がそのまま動きます。**SQLite スキーマ v5・`mboost.toml`・`lint-ack.json` v2・MCP JSON-RPC 完全互換**です。v1.x の既定モデルは `multilingual-e5-small`（384 次元）のため、v0.3.1 で `embeddinggemma-300m`（768 次元）を使用していた場合は `mboost.toml` の `[search]` に `model = "embeddinggemma-300m"` を設定するか、`--model embeddinggemma-300m`（`MBOOST_MODEL=embeddinggemma-300m`）を指定してください。

---

## 実出力例

### 日本語別名（frontmatter alias）検索（`examples/corpus`）

`examples/corpus/memory/people/alex-rivera.md` の本文は英語の `"Alex Rivera"` のみですが、YAML フロントマターに `aliases: ["Alex", "アレックス"]` があるため、モデル未取得の `--fts-only` でも日本語検索で一発ヒットします。

```text
$ mboost search "アレックス" --tier entity --fts-only --root examples/corpus
## 1. memory/people/alex-rivera.md#L9-L13  [entity | Collaboration Notes]  (score 0.0758)
## Collaboration Notes - Role: Technical documentation lead for Project Beacon. - 2026-11-28: Project Beacon documentation review officially closed and signed off. - Prefers concise Markdown checklists and asynchronous r…
```

`--explain` で信頼度ゲート付き RRF・BM25・IDF・コサイン類似度・記憶層ブースト・日次減衰の内訳を確認できます。

```text
$ mboost search "Aurora release checklist" --explain --root examples/corpus
## 1. memory/2026-11-25.md#L3-L8  [daily | Aurora Notes Release Checklist]  (score 0.1002)
   explain: rrf=0.1048 (fts=0.0548 [#1, bm25=4.62, w=1.10] + vec=0.0500 [#1, cos=0.8807], recency=0.96x)
## Aurora Notes Release Checklist - ⏳ OPEN (due: 2026-11-30) Submit quarterly tax estimate receipt to accounting portal. - 2026-11-24: Waiting on Harbor Logistics shipment tracking number for demo hardware. - 税務メモ: 確定申告と…

## 2. MEMORY.md#L5-L11  [evergreen | Active Projects]  (score 0.0961)
   explain: rrf=0.0858 (fts=0.0384 [#4, bm25=1.63, w=1.10] + vec=0.0475 [#2, cos=0.8694], tier=1.12x)
## Active Projects - **Aurora Notes** — Local-first Markdown knowledge base and CLI toolkit. - **Project Beacon** — Quarterly documentation refresh (completed 2026-11-28, archived). - ⏳ OPEN (due: 2026-12-18) Publish rel…
```

### メモリ総合ドクター（`mboost doctor`）

リンク切れ・放置 HTML コメント・一時指示の恒久化・過剰拒否・ダミー GitHub トークンを含むサンプルでの実出力（生の秘密値は絶対に表示されません）:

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

採点基準: 100 点から減点（下限 `0`）。`error` は `-15`（上限なし）、`warn` は `-5`（カテゴリあたり最大 `-15`）、`info` は `0`（参考情報のみ）。グレードは `A`（`>=90`）・`B`（`>=80`）・`C`（`>=70`）・`D`（`>=60`）・`F`（`<60`）。

---

## ベンチマーク: Python v0.3.0 vs Rust v1.0.0

**Apple M1 Max / macOS 27.4** 上で `examples/corpus`（8 ファイル・16 チャンク、`multilingual-e5-small` キャッシュ済み、ウォームアップ 1 回＋10 回中央値）を同一条件で実測しました。Rust 側の再現は `mboost bench --iterations 10 --hybrid --root examples/corpus`。

| コマンド | Python v0.3.0 CLI（中央値） | Rust v1.0.0 CLI（中央値） | 高速化 | Rust プロセス内 / MCP（p50） |
|---|---:|---:|---:|---:|
| `search --fts-only`（`"北風クラウド 構成"`） | 50.1 ms | **17.7 ms** | **2.83×** | **0.130 ms** |
| `search` ハイブリッド（`--no-stale-check`・キャッシュ済） | 80.7 ms | **12.5 ms** | **6.46×** | **0.176 ms** |
| `lint --today 2026-12-09` | 58.2 ms | **15.4 ms** | **3.78×** | **0.995 ms** |
| `get --section` | 57.5 ms | **16.0 ms** | **3.59×** | **0.100 ms** |
| `status` | 61.2 ms | **15.5 ms** | **3.95×** | **1.545 ms** |
| `doctor` *（v1.0.0 新機能）* | — | — | — | **1.661 ms** |

サブプロセス時間は OS のプロセス起動・ロードを含みます。常駐する `mboost mcp` サーバー経由なら **0.1〜1.7 ms**（p50）で応答します。

---

## CLI サブコマンド一覧（全 13 個）

`mboost` と `muse-memory` の両バイナリを提供します。共通設定フラグ（`--config`, `--root`, `--memory-dir`, `--memory-file`, `--data-dir`, `--exclude`, `--model`）はサブコマンド前後どちらにも指定できます。

| コマンド | 用途 |
|---|---|
| `mboost init [--fts-only] [--today YYYY-MM-DD] [--json]` | コーパス検出・索引構築（`--fts-only` はモデル取得ゼロのデュアル FTS5 索引を構築）・初回 `doctor` 実行 |
| `mboost index [--full] [--fts-only]` | SQLite v5 索引の差分更新（ハイブリッド ONNX またはモデル不要の `--fts-only`） |
| `mboost search <QUERY> [--limit 5] [--fts-only] [--since] [--until] [--path] [--tier] [--max-per-file] [--no-recency] [--no-tier-boost] [--explain] [--no-stale-check] [--no-refresh] [--no-redact] [--json]` | 多言語ハイブリッド検索（自動リフレッシュ＋既定オンの機密マスク） |
| `mboost get <TARGET> [--start-line] [--end-line] [--context 0] [--section] [--heading] [--max-chars 24000] [--no-redact] [--json]` | `path#Lstart-Lend`・`path:line`・見出しセクションの安全な読み取り専用取得 |
| `mboost graph [--note NOTE] [--depth 1\|2] [--no-mentions] [--no-redact] [--mermaid] [--json]` | 読み取り専用メモリグラフ（`link`/`wikilink`/`citation`/エンティティ `mention`・ハブ/孤立・Mermaid） |
| `mboost doctor [--out] [--today] [--include-bank] [--similarity-threshold 0.92] [--dormant-days 45] [--max-entry-chars 300] [--no-index] [--json]` | 6 カテゴリ総合診断・0〜100 スコア・非破壊の修正提案 |
| `mboost lint [--out] [--today] [--only-action] [--only-open] [--heuristics] [--include-bank] [--no-ack] [--json]` | 規約ベース `⏳ OPEN` / `✅ DONE` 鮮度リント（日英 `--heuristics` 対応） |
| `mboost lint-ack {list\|add\|remove/rm}` | `.mboost/lint-ack.json` で候補を無視・スヌーズ（v2 SHA-256 キー） |
| `mboost status [--check-fts] [--json]` | コーパス・索引鮮度・FTS5 整合性・モデルキャッシュ・ack・健全性確認 |
| `mboost models [--json]` | 埋め込みモデルプリセットとローカルキャッシュ状況表示 |
| `mboost connect [--target muse\|claude\|cursor\|codex\|all] [--apply] [--json]` | MCP 設定・スキル配置のプレビュー／安全書き込み＋Muse 1 プロンプト案内 |
| `mboost bench [--iterations 10] [--hybrid] [--json]` | プロセス内レイテンシ計測（`p50`, `p95`, `mean`, `min`, `max`） |
| `mboost mcp` | ゼロ追加依存 stdio MCP（JSON-RPC 2.0）サーバー起動 |

---

## MCP サーバー（読み取り専用 6 ツール）

`mboost mcp --root /path/to/your-workspace` は JSON-RPC 2.0（プロトコル `2025-11-25`〜`2024-11-05`）に対応し、プロセス内で ONNX セッションを再利用します。全ツールが `readOnlyHint: true`・`destructiveHint: false`・`idempotentHint: true`・`openWorldHint: false` を宣言します。未初期化ワークスペースでも初回 `memory_search`（`refresh: true`）で `.mboost/index.db` を自動生成します。

| ツール | 用途 |
|---|---|
| `memory_search` | ハイブリッド / FTS のみ検索（フィルタ・自動初期化/自動リフレッシュ・既定 `redact: true`） |
| `memory_get` | 安全な引用・セクション読み出し（既定 `redact: true`） |
| `memory_lint` | 鮮度リント（`⏳ OPEN` / `✅ DONE`、任意ヒューリスティック、健全性指標） |
| `memory_status` | 索引鮮度・任意 FTS5 整合性検査・キャッシュ・Muse 健全性 |
| `memory_doctor` | 6 カテゴリ総合ドクター（`score`, `grade`, `summary`, `findings`、キャッシュ済み埋め込み意味的重複対応） |
| `memory_graph` | 読み取り専用メモリグラフ（`link`/`wikilink`/`citation`/エンティティ `mention`・1〜2 ホップ BFS・Mermaid・既定 `redact: true`） |

設定例: [`integrations/muse/mcp-config.example.json`](integrations/muse/mcp-config.example.json)。

### Glama MCP サーバー掲載ページ

[![ojungo69/muse-memory MCP server](https://glama.ai/mcp/servers/ojungo69/muse-memory/badges/score.svg)](https://glama.ai/mcp/servers/ojungo69/muse-memory)

[Glama の `ojungo69/muse-memory` 掲載ページ](https://glama.ai/mcp/servers/ojungo69/muse-memory)から、公開ツール一覧・品質スコアの確認や [MCP Inspector](https://glama.ai/mcp/inspector) によるオンライン検証を行えます。

---

## 機密情報の自動検出・マスク

`redact` は高精度パターン（`github_token`, `github_pat`, `anthropic_key`, `openai_key`, `aws_access_key_id`, `slack_token`, `google_api_key`, `private_key`, `url_credentials`, `jwt`, `bearer_token`）を検出します。

- **`mboost search` / `mboost get` / `mboost graph` / MCP `memory_search`, `memory_get`, `memory_graph`**: 既定で `[REDACTED:<kind>]` にマスクします（`--no-redact` または `redact: false` で解除。グラフのノード名・別名・タグ・エッジ断片も対象。MCP の search/get はマスク発生時に `redacted_count` を付与）。
- **`mboost doctor`**: `secret_exposure` はマスク済みプレビュー（`ghp_****`）のみを報告し、生の秘密値を出力しません。

---

## 埋め込みモデルと設定

設定優先順位: `CLI 引数` ＞ `MBOOST_*` 環境変数 ＞ `mboost.toml` ＞ ゼロコンフィグ既定値（[`mboost.toml.example`](mboost.toml.example) 参照）。

| プリセットキー | モデル / 取得元 | 対応言語 | 次元 / 最大長 | 目安サイズ | ライセンス |
|---|---|---|---:|---:|---|
| **`multilingual-e5-small`** *（既定）* | `intfloat/multilingual-e5-small` | 100 言語 | 384 / 512 | 約 129 MiB | MIT |
| `static-multilingual` | `sentence-transformers/static-similarity-mrl-multilingual-v1` | 50+ 言語 | 512 / 512 | 約 106 MiB | Apache-2.0 |
| `static-embedding-japanese` | `hotchpotch/static-embedding-japanese` | JA, EN | 512 / 512 | 約 34 MiB | MIT |
| `static-embedding-japanese-1024` | `hotchpotch/static-embedding-japanese` | JA, EN | 1024 / 512 | 約 34 MiB *（キャッシュ共有）* | MIT |
| `ruri-v3-30m` | `cl-nagoya/ruri-v3-30m`（`sirasagi62/ruri-v3-30m-ONNX`） | JA | 256 / 512 | 約 42 MiB | Apache-2.0 |
| `embeddinggemma-300m` | `google/embeddinggemma-300m`（`onnx-community/embeddinggemma-300m-ONNX`） | 100+ 言語 | 768 / 512 | 約 330 MiB *（`sentence_embedding` + `.onnx_data`）* | Gemma |

初回ハイブリッド実行時に ONNX 重みと `tokenizer.json` を `<data_dir>/model-cache/<model-key>/` へ原子的ダウンロード（stderr に 1 行通知。OS の CA ストアと TLS 復号プロキシ向けの `SSL_CERT_FILE` を信頼）し、以降は完全オフライン動作します。`MBOOST_MODEL_CACHE` で複数ワークスペース間のキャッシュ共有が可能です。v0.3.1 で `embeddinggemma-300m`（768 次元）を使用していた場合は、v1.x 既定の `multilingual-e5-small`（384 次元）と異なるため、`mboost.toml` の `[search]` に `model = "embeddinggemma-300m"` を設定するか `--model embeddinggemma-300m`（`MBOOST_MODEL=embeddinggemma-300m`）を指定してください。

### 既知の制限

- `mboost doctor` の重複検出はオフラインの文字 3-gram Jaccard（`>= 0.8`、上限 4,000 エントリ）に加え、ハイブリッド `index.db` が存在する場合はキャッシュ済み埋め込みによる多言語コサイン重複検査を実行します（`--no-index` で無効、上限 2,000 チャンク、ONNX 取得なし）。
- 単一ユーザー・ローカル UTF-8 POSIX 環境・最大約 50,000 チャンクを想定しています。
- 初回ハイブリッド検索時は Hugging Face Hub へのアクセスが必要です（モデル取得は OS の CA ストアおよび `SSL_CERT_FILE` を信頼します）。オフラインでは `--fts-only` または事前配置した `MBOOST_MODEL_CACHE` を利用してください。
- 事前ビルド済みバイナリの静的リンク ONNX ランタイム対象は `aarch64-apple-darwin`・`x86_64-unknown-linux-gnu`（Ubuntu 24.04+ / glibc 2.39+）です（`ort 2.0.0-rc.15` は `x86_64-apple-darwin` / `aarch64-unknown-linux-gnu` 向け事前ビルドを配布していません）。

---

## コントリビュート・ライセンス

[`CONTRIBUTING.md`](CONTRIBUTING.md) を参照してください。MIT ライセンス（[`LICENSE`](LICENSE)）。
