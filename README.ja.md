# muse-memory

[English](README.md) | **日本語**

Markdown ベースの長期メモリ（個人ナレッジベース、日次ログ、Obsidian Vault、AI エージェント用メモリ等）に対し、**多言語対応の単一 SQLite ハイブリッド検索（デュアル FTS5 ＋ スクリプト対応 IDF ＋ ローカル ONNX 埋め込み）**と**規約ベースの鮮度リント**を提供する、**読み取り専用・完全オフライン**の軽量 CLI ツールです。

- **正本 Markdown への完全読み取り専用**: メモリ本文は一切書き換えません。索引 DB（`index.db`）、`lint-ack.json`、モデルキャッシュ（`model-cache/`）はすべてツール専用領域（既定 `.mboost/`）に格納します。
- **標準で 100 言語以上に対応**: 既定モデルに `intfloat/multilingual-e5-small`（MIT ライセンス・ONNX・100 言語）を採用し、デュアル外部コンテンツ FTS5（`unicode61 remove_diacritics 2` ＋ `trigram`）と組み合わせることで、英語・欧州ダイアクリティカル語・日本語・中国語・韓国語・混在テキストを形態素解析器なしで高精度検索します。
- **単一 SQLite・非常駐**: チャンク本文、正規化済み float32 埋め込み BLOB（インメモリ NumPy 内積）、デュアル外部コンテンツ FTS5、クエリ埋め込みキャッシュを 1 ファイルに集約。常駐デーモン・外部ベクトル DB・ネイティブ SQLite 拡張のロードは不要です。
- **完全ローカル・オフライン動作**: `onnxruntime` + `tokenizers` を直接利用し、API キーや外部クラウドサービスなしで完結します。

---

## クイックスタート（同梱サンプルコーパスで試す）

```bash
# 1. 仮想環境を作成してインストール（Python 3.11 以上）
python3 -m venv .venv
source .venv/bin/activate
pip install .

# 2. 利用可能な埋め込みモデルプリセットとキャッシュ状態を確認
mboost models --root examples/corpus

# 3. 同梱の合成サンプルコーパスを索引化
#    （初回実行時のみ、既定の約 129 MiB MIT ONNX モデルを stderr に 1 行通知しつつ原子的ダウンロード）
mboost index --root examples/corpus

# 4. 多言語ハイブリッド検索・層/期間フィルタ・フロントマター別名検索・--explain・2段階 `get`
mboost search "Go CI pipeline" --root examples/corpus
mboost search "cafe munchen" --fts-only --root examples/corpus
mboost search "北風クラウド 構成" --root examples/corpus
mboost search "AI회의" --fts-only --root examples/corpus
mboost search "アレックス" --tier entity --fts-only --root examples/corpus
mboost search "Aurora release checklist" --explain --no-stale-check --root examples/corpus
mboost search "Project Beacon" --since 2026-11-20 --until 2026-12-31 --path people/ --max-per-file 2 --root examples/corpus
mboost get "memory/people/alex-rivera.md#L7-L13" --section --root examples/corpus

# 5. 読み取り専用の鮮度リント（既定は規約ベース・--today で基準日を固定可能）
mboost lint --root examples/corpus
mboost lint --today 2026-12-09 --only-open --root examples/corpus
mboost lint --only-action --json --root examples/corpus
mboost lint --heuristics --root examples/corpus

# 6. Markdown を編集せずに既知項目を無視・期限付きスヌーズ
mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31 --root examples/corpus
mboost lint-ack list --root examples/corpus

# 7. コーパス・索引鮮度・デュアル FTS5 整合性・モデルキャッシュ・ack・Muse 健全性を検査
mboost status --check-fts --json --root examples/corpus

# 8. 任意: ゼロ追加依存の stdio MCP サーバーを起動（プロセス内で ONNX セッションを再利用）
mboost mcp --root examples/corpus
```

> コンソールスクリプトとして短縮コマンド `mboost` とエイリアス `muse-memory` の両方が入ります。インストールせずリポジトリ直下から `python memory_boost.py ...` で直接実行することも可能です。

---

## ディレクトリ構成と設定優先順位

設定ファイルなし（ゼロコンフィグ）の場合、カレントディレクトリ基準で以下の構成を想定します。

```text
your-workspace/
├── MEMORY.md                 # 任意のトップ要約ファイル（存在時のみ対象）
├── memory/                   # 読み取り専用の Markdown コーパス
│   ├── 2026-11-25.md         # YYYY-MM-DD.md 形式の日次ログ（日付自動抽出）
│   ├── 2026-11-29.md
│   ├── 2026-12-02.md
│   ├── bank/                 # 任意の Muse 統合バンク（world.md, experience.md, opinions.md）
│   │   └── world.md          # 検索では既定対象、`lint` では二重通知防止のため既定除外
│   ├── people/               # 任意のネストされたトピック・人物メモ（フロントマターの別名/要約を索引化）
│   │   └── alex-rivera.md
│   └── ...                   # 任意の階層下の *.md
├── mboost.toml               # 任意の設定ファイル（mboost.toml.example 参照）
└── .mboost/                  # ツール管理データ（gitignore 対象）
    ├── index.db              # 単一 SQLite 索引（chunks + BLOB + デュアル FTS5 + embed_cache）
    ├── lint-ack.json         # ツール側の無視・スヌーズ記録
    └── model-cache/          # ローカル ONNX モデルおよびトークナイザキャッシュ
```

**フラット配置**: `--root ./my-notes`（または `MBOOST_ROOT`）を明示指定したディレクトリに `memory/` サブディレクトリがなく直下に `*.md` が置かれている場合、`<root>` 自体を `memory_dir` として自動認識します（`MEMORY.md` の二重収集防止、`.mboost/`・`.git/` の自動除外付き）。

### 設定の優先順位

`CLI 引数` ＞ `環境変数 (MBOOST_*)` ＞ `mboost.toml` ＞ `ゼロコンフィグ既定値`

| 設定項目 | CLI フラグ | 環境変数 | `mboost.toml` キー | 既定値 |
|---|---|---|---|---|
| 設定ファイル | `--config PATH` | `MBOOST_CONFIG` | — | `<root>/mboost.toml` → `./mboost.toml` を自動探索 |
| コーパスルート | `--root DIR` | `MBOOST_ROOT` | `[corpus] root` | カレントディレクトリ（`.`） |
| メモリディレクトリ | `--memory-dir DIR` | `MBOOST_MEMORY_DIR` | `[corpus] memory_dir` | `<root>/memory`（フラット配置時は `<root>`） |
| トップ要約ファイル | `--memory-file FILE` | `MBOOST_MEMORY_FILE` | `[corpus] memory_file` | `<root>/MEMORY.md`（存在時のみ。`""` で無効化） |
| 除外ディレクトリ（検索） | `--exclude DIR` | `MBOOST_EXCLUDE_DIRS` | `[corpus] exclude_dirs` | `["index", ".mboost", ".git"]`（統合） |
| 除外ディレクトリ（lint） | `--include-bank` | `MBOOST_LINT_EXCLUDE_DIRS` | `[lint] exclude_dirs` | `["bank"]` |
| コンテキスト予算 | — | `MBOOST_CONTEXT_BUDGET_CHARS` | `[lint] context_budget_chars` | `6000` |
| 未統合遅延閾値 | — | `MBOOST_CONSOLIDATION_LAG_DAYS` | `[lint] consolidation_lag_days` | `7` |
| 最大チャンク文字数 | — | `MBOOST_MAX_CHUNK_CHARS` | `[corpus] max_chunk_chars` | `1200` |
| ツールデータ領域 | `--data-dir DIR` | `MBOOST_DATA_DIR` | `[storage] data_dir` | `<root>/.mboost` |
| モデルキャッシュ | — | `MBOOST_MODEL_CACHE` | `[storage] model_cache` | `<data_dir>/model-cache` |
| 埋め込みモデル | `--model KEY` | `MBOOST_MODEL` | `[search] model` | `"multilingual-e5-small"` |
| ONNX スレッド数 | — | `MBOOST_LOCAL_THREADS` | `[search] local_threads` | `min(2, cpu_count)` |
| 鮮度減衰半減期 | `--no-recency` | `MBOOST_RECENCY_HALF_LIFE_DAYS` | `[search] recency_half_life_days` | `60` |

テンプレートは [`mboost.toml.example`](mboost.toml.example) を参照してください。共通設定フラグ（`--root`, `--config`, `--model` 等）はサブコマンドの前後どちらにも指定できます。

---

## 埋め込みモデルプリセット

`mboost models`（または `mboost models --json`）で全プリセットの仕様・現在の選択・ローカルキャッシュ状態を確認できます。

| プリセットキー | モデル / 取得元 | 対応言語 | 次元 / 最大長 | 目安サイズ | プーリング / プレフィックス | ライセンス | 用途 |
|---|---|---|---:|---:|---|---|---|
| **`multilingual-e5-small`** *(既定)* | `intfloat/multilingual-e5-small` | 100 言語 | 384 / 512 | 約 129 MiB | Mean / `query: `, `passage: ` | MIT | 多言語非対称検索・言い換え検索の標準モデル |
| `static-multilingual` | `sentence-transformers/static-similarity-mrl-multilingual-v1` | 50+ 言語 | 512 / 512 | 約 106 MiB | 事前プーリング 2D / なし | Apache-2.0 | 高速 CPU 向け多言語モデル |
| `static-embedding-japanese` | `hotchpotch/static-embedding-japanese` | JA, EN | 512 / 512 | 約 34 MiB | 事前プーリング 2D / なし | MIT | 超軽量・高速な日英 CPU 検索（SIMD 量子化自動選択） |
| `static-embedding-japanese-1024` | `hotchpotch/static-embedding-japanese` | JA, EN | 1024 / 512 | 約 34 MiB | 事前プーリング 2D / なし | MIT | 512 プリセットとダウンロードを共有（キャッシュ共用）、1024 次元フルベクトル |
| `ruri-v3-30m` | `cl-nagoya/ruri-v3-30m`（`sirasagi62/ruri-v3-30m-ONNX`） | JA | 256 / 512 | 約 42 MiB | Mean / `検索クエリ: `, `検索文書: ` | Apache-2.0 | 日本語の深い言い換え検索 |

- **初回原子的取得**: 初回実行時（`mboost index` またはハイブリッド `mboost search`）に `stderr` へ 1 行のダウンロード通知を出力し、Hugging Face Hub から一時ステージディレクトリ経由で ONNX モデルと `tokenizer.json` を取得・検証した後に `<data_dir>/model-cache/<model-key>/` へ原子配置します。`static-embedding-japanese-1024` プリセットは `static-embedding-japanese` のディレクトリを共有します（同一ファイル、ベクトルの次元だけが違います）。
- **キャッシュ構築後は完全オフライン**: 2 回目以降は一切ネットワーク通信を行いません。複数コーパスでモデルを共有する場合は `MBOOST_MODEL_CACHE` を設定してください。
- **モデル切替**: `--model <key>`・`MBOOST_MODEL=<key>`・`[search] model = "<key>"` で切替でき、次回 `mboost index` 時に自動で原子的ステージ再構築されます。

---

## ハイブリッド検索の仕組み

### 1. デュアル外部コンテンツ FTS5 ＋ スクリプト対応ルーティング（スキーマ v5）

単一トークナイザの FTS5 では日本語・中国語と欧米語を両立できません。`muse-memory` は単一の `chunks` テーブルを参照する **2 つの外部コンテンツ FTS5 仮想テーブル**を本文重複ゼロで併用します。

- **`chunks_fts_words`（`tokenize='unicode61 remove_diacritics 2'`）**: 英語・欧州語・キリル文字・韓国語などのスペース区切り言語を O(log N) かつ厳密な単語境界で検索し、ダイアクリティカル記号も正規化します（`cafe` ↔ `café`、`munchen` ↔ `München`、`öl` ↔ `ÖL`）。`Go`・`CI`・`DB`・`AI` のような短い英単語で `waiting`/`going`/`decision` を誤爆せず、英語ストップワードの全表スキャンも発生しません。
- **`chunks_fts`（`tokenize='trigram'`）**: スペース区切りのない CJK・東南アジア文字では 3 文字展開を行い（日本語 4B の再現率を 100% 維持）、非 CJK 語は単語全体のみを照合して識別子の部分一致（`auth` → `oauth_token`）を拾いつつ長い英単語（`configuration`）のノイズ断片化を防ぎます。
- **スクリプト対応 1〜2 文字語コーパス IDF**: 1〜2 文字の CJK・ハングル語（「税」「修正」「会議」「회의」）および異スクリプト複合語（`AI会議` → `["ai", "会議"]`、`AI회의` → `["ai", "회의"]`）を常時抽出し、短い ASCII セグメントには単語境界正規表現 `(?<![a-z0-9])t(?![a-z0-9])`、見出しメタデータには `1.5x` の重みを適用します。トークン前後の句読点（`API?`, `Go,`, `(CI)`）は自動トリムし、内部記号（`v2.0`, `utf-8`, `c++`）は保持します。
- **モデル未取得でも使える `--fts-only`**: `onnxruntime` と `numpy` を一切インポートせず、デュアル FTS5 ＋ スクリプト対応 IDF の語彙検索のみを高速実行します。

### 2. 信頼度ゲート付き RRF・コサインマージン・`--explain`・高速パス

- **信頼度ゲート付き RRF ＋ ベクトル相対コサインマージン**: 語彙候補の最大統合スコア密度（`max_lex = max(fts_bm25 + fts_short_idf)`）から語彙信頼度を推定し、さらにベクトル類似度の相対マージンを加味します。
  - `conf = min(1.0, (max_lex / n_units) / 3.0)`
  - `w_FTS = 0.35 + 1.45 * conf`（`[0.35, 1.80]`、`k = 20`、語彙スコア相対係数 `0.30`（`lex / max_lex`））
  - ベクトル側は `0.75 + 0.25 * (cos / max_cos)`（`HYBRID_REL_VEC_MIX = 0.25`）で重み付け
  - 正確なキーワード一致を上位に保ちつつ、弱い偶発的語彙一致が言い換えベクトル一致を押し出す現象を防ぎます。
- **スコア内訳表示（`--explain`）**: `mboost search "..." --explain`（または `--explain --json`）で、各結果の `rrf`・`fts`・`vec`・`fts_weight`・`fts_bm25`・`fts_short_idf`（1〜2 文字語 IDF および FTS5 未ヒット時の正規化フォールバック IDF を含む）・`fts_rank`・`vec_sim`・`vec_rank` を確認できます。
- **自動リフレッシュ検索**: `mboost search` は `files` テーブルの軽量チェックで鮮度を確認し、索引が古ければ検索前に変更ファイルをロックの下で差分更新します。古い索引から黙って答えることはありません。従来の警告のみの動作は `--no-refresh`、鮮度チェック自体の省略は `--no-stale-check` で指定できます。
- **Muse 記憶層・フロントマター別名索引・穏やかな鮮度減衰**: 各チャンクを記憶層（`evergreen`, `bank`, `entity`, `daily`, `other`）へ自動分類し、正確な `end_line` と `citation`（`path#Lstart-Lend`）を付与します。YAML フロントマター（`summary` / `aliases` / `tags` / `role`）は本文スニペットから分離しつつ検索用 `meta` へ注入します。キュレーション層には穏やかな優先係数（`--no-tier-boost` で無効化）、`daily` 層には穏やかな時間減衰（`--no-recency` で無効化）を適用し、`--since` / `--until` / `--path` / `--tier` / `--max-per-file` で絞り込み・多様化できます。
- **2段階引用読み出し（`mboost get`）**: 検索結果の `citation` に対し `mboost get "path#Lstart-Lend" --section`（または `--context N` / `--heading "..."`）で前後の文脈・見出しセクション全文を安全に読み出せます（パストラバーサル・脱出シンボリックリンク・除外ディレクトリ・非 Markdown を厳格拒否）。
- **Muse 健全性チェック（`status` / `lint`）**: 常時注入コンテキストファイル（`MEMORY.md`, `AGENTS.md`, `USER.md`, `SOUL.md`）の文字数予算超過リスクと、日次ログに対する `MEMORY.md` / `bank/` の未統合遅延を読み取り専用で監視します。
- **ゼロ追加依存の stdio MCP サーバー（`mboost mcp`）と Muse 連携テンプレート**: 標準ライブラリのみの JSON-RPC 2.0 で読み取り専用ツール（`memory_search`, `memory_get`, `memory_lint`, `memory_status`）を公開し、プロセス内 ONNX セッションを再利用します。Muse 用テンプレートは `integrations/muse/`（`SKILL.md`, `AGENTS.snippet.md`, `mcp-config.example.json`）に同梱しています。
- **クエリキャッシュ**: 計算済みクエリベクトルは `embed_cache` に保存されます（同一モデルでの `index --full` 再構築時も引き継ぎ）。

---

## 鮮度リント規約・`--out` 正本保護・`lint-ack`

### 規約既定の `mboost lint`

既定モード（`mode=conventions`）は言語に依存せず明示マーカーのみを対象とします。

- **規約マーカー**: 行頭の `⏳ OPEN (due: YYYY-MM-DD)`（`deadline:` / `期限:` / `締切:` / `YYYY年M月D日` 対応）および `✅ DONE` / `✔ DONE` / `DONE`。
- **3 分類**:
  1. **期限超過・本日期限（`priority = 0`）**: `--only-action` で抽出される要対応項目。
  2. **期限未設定（`priority = 1`, `date = null`）**: 期限の無い `⏳ OPEN` 行（単独見出し `## ⏳ OPEN — ...` を含む）を脱落・誤分類せず保持。
  3. **期限未到来**: 将来日付の `⏳ OPEN` を参考表示セクションへ分離。
- **基準日の明示指定（`--today YYYY-MM-DD`）**: CI パイプラインやタイムゾーン非依存の検証、過去時点の振り返り向けに評価基準日を固定できます。
- **オプトイン `--heuristics`**: 英語・日本語の過去日付＋未完了表現検出（`未完了`・`送信していない`・`not yet completed`・`unresolved` 等の否定完了形を保護）および 30 日以上の陳腐化候補（`stale`）スキャンを追加します。`--only-open` は明示 `⏳ OPEN` のみに絞ります。
- **機械可読出力**: `--only-action --json` は全項目に安定した `ack_id` を付与したコンパクトな JSON を出力します。

### `--out` 正本保護ガード

`mboost lint --out PATH` は `os.path.realpath` で出力先を解決し、シンボリックリンクの指定および `memory_file`・`memory_dir` 配下への書き込みを拒否（exit 2）したうえで、同ディレクトリ一時ファイルからの `os.replace` により原子出力します。フラット配置（`memory_dir == root`）では、コーパス探索から除外されているツール管理ディレクトリ（`.mboost/`）内への出力のみ許可します。

### ツール側無視・スヌーズ（`mboost lint-ack`）

Markdown ファイルを編集せずに `<data_dir>/lint-ack.json` で候補を無視・スヌーズできます。

```bash
mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31
mboost lint-ack add --id <ack_id> --reason "Known archive entry"
mboost lint-ack list [--all] [--json]
mboost lint-ack remove <ack_id>
mboost lint-ack remove --expired
```

同一性キーは v2 形式 `sha256("v2\0<正規化POSIXパス>\0<見出しパス>\0<出現順>\0<行テキスト>")[:16]` です。期限切れ（`until < 今日`）エントリは自動的に無効化され、スヌーズ項目が再浮上します。

---

## 日付・タイムゾーン仕様（Date & Timezone Semantics）

| 箇所 | 仕様 |
|---|---|
| `mboost lint` | `open_overdue`・`open_today`・`upcoming_open` および 30 日 `stale` 判定は **実行ホストのローカル暦日**（環境変数 `TZ` に従う）で評価します。`--today YYYY-MM-DD` で明示固定できます。 |
| `mboost lint-ack` | `created_at`・有効期間判定（`until >= today`、当日含む）・`remove --expired` は **実行ホストのローカル暦日** を使用します。 |
| `mboost status` / `embed_cache` | ステータスヘッダーおよび `embed_cache.updated_at` の監査日付は **実行ホストのローカル暦日**（タイムゾーン接尾辞なし）を使用します。 |
| Markdown 日付抽出 | ファイル名 ＞ 見出し ＞ 本文 ＞ YAML フロントマターの優先順位で **ナイーブ暦日**（`YYYY-MM-DD`・`YYYY年M月D日`）を抽出します。タイムゾーン付き ISO 時刻（`2026-11-16T08:34:19Z`、`2026-12-08T23:30:00-05:00`）はタイムゾーン変換せずノートに記載された暦日をそのまま保持します。期限の時刻部分（`2026-12-11 13:00`）は無視（日単位）し、曖昧なスラッシュ表記（`01/02/2026`）や英文月名表記（`Dec 9, 2026`）は意図的に対象外としています。 |
| `search --since YYYY-MM-DD` | ナイーブ ISO 日付文字列の辞書順比較（`doc_date >= since`）を行います。日付を抽出できないチャンク（`doc_date == ""`）は `--since` 指定時に除外されます。 |
| ファイル鮮度判定（`index` / `search` / `status`） | OS の POSIX `st_mtime` エポック秒（タイムゾーン非依存の UTC エポック）とファイルサイズで比較します。 |

---

## 任意: 定期インデックス更新の例

`muse-memory` は非常駐設計です。自動更新したい場合は `cron` または `systemd --user` のタイマーから `mboost index` を呼び出します。

**cron**（毎日 01:00 実行）:

```cron
0 1 * * * /path/to/.venv/bin/mboost index --root /path/to/your-notes >/dev/null 2>&1
```

**systemd ユーザーユニット**（`~/.config/systemd/user/mboost-index.service` と `.timer`）:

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

配置後、systemd のユーザーマネージャで `mboost-index.timer` を有効化してください。

---

## 既知の制限とアップグレード（Limitations & Upgrading）

- **スキーマ v2/v3/v4 からの移行・モデル切替**: `mboost index` はスキーマバージョン（v2/v3/v4 → v5）・プーリング情報欠落・モデル／次元／プーリング設定の差異を自動検知し、原子的ステージ再構築を実行します。再構築前に `mboost search` を実行した場合は明確な再構築案内メッセージを表示します。`embed_cache` はスキーマ v2（mean プーリング）およびプーリング記録済み v3 索引から自動移行され、プーリング未記録の v3 キャッシュ（元のプーリングを証明できないもの）は安全のため無効化・再計算されます。
- **チャンク長（`max_chunk_chars`）の目安**: 既定は `1200` 文字です。日本語・中国語など密度の高いテキストを 512 トークン上限の Transformer モデル（`multilingual-e5-small`, `ruri-v3-30m`）で索引化する場合は、`mboost.toml` で `max_chunk_chars = 900`〜`1000` とすると末尾トークン切り捨てを防げます。
- **`--heuristics` の言語範囲**: 既定の `mboost lint`（`mode=conventions`、`⏳ OPEN` / `✅ DONE`）は言語非依存です。オプトインの `--heuristics` は英語・日本語の未完了・完了・陳腐化表現に対応しています。
- **単一ユーザー・ローカル UTF-8 POSIX 環境対象**: ローカルファイルシステム上の通常パスを前提としています（ネットワークパスや特殊な SQLite URI/VFS 指定は対象外）。
- **設計規模上限（50,000 チャンク）**: インメモリ NumPy 内積計算（384〜512 次元 float32 で約 73〜98 MiB）の設計上限は 50,000 チャンクです。超過時は `mboost status` で警告を表示します。
- **初回モデル取得**: `MBOOST_MODEL_CACHE` が未整備の場合、初回のみ Hugging Face Hub からのモデル取得にネットワーク接続が必要です。モデル未取得時は `--fts-only` で語彙検索を利用できます。
- **`lint-ack` 重複行の出現順ずれ**: 同一 ATX 見出し（`#`〜`######`）配下に完全同一文言の行が複数あり先頭行を削除すると、後続行の `occurrence` がずれます。
- **`--out` ガードの前提**: 単一ユーザー CLI での誤上書き・シンボリックリンク経由破壊を防ぐ `os.path.realpath` ベースのガードであり、マルチユーザー環境におけるカーネルレベル TOCTOU 対策は範囲外です。

---

## ライセンス

MIT — [`LICENSE`](LICENSE) を参照してください。
