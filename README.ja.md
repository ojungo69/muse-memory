# memory-boost

[English](README.md) | **日本語**

Markdown ベースの長期メモリ（個人ナレッジベース、日次ログ、Obsidian Vault、AI エージェント用メモリ等）に対し、**単一 SQLite ハイブリッド検索（FTS5 `trigram` ＋ 常時 1〜2 文字語 IDF ＋ ローカル ONNX 埋め込み）**と**規約ベースの鮮度リント**を提供する、**読み取り専用・完全オフライン**の軽量 CLI ツールです。

- **正本 Markdown への完全読み取り専用**: メモリ本文は一切書き換えません。索引 DB（`index.db`）、`lint-ack.json`、モデルキャッシュ（`model-cache/`）はすべてツール専用領域（既定 `.mboost/`）に格納します。
- **単一 SQLite・非常駐**: チャンク本文、正規化済み float32 埋め込み BLOB（インメモリ NumPy 内積）、外部コンテンツ FTS5 `trigram`、クエリ埋め込みキャッシュを 1 ファイルに集約。常駐デーモン・外部ベクトル DB・ネイティブ SQLite 拡張のロードは不要です。
- **完全ローカル・オフライン動作**: `onnxruntime` + `tokenizers` を直接利用し、API キーや外部クラウドサービスなしで完結します。
- **日英バイリンガル対応**: 重い形態素解析器を入れず、日本語・英語・混在テキストの検索と鮮度チェックを軽快に処理します。

---

## クイックスタート（同梱サンプルコーパスで試す）

```bash
# 1. 仮想環境を作成してインストール（Python 3.11 以上）
python3 -m venv .venv
source .venv/bin/activate
pip install .

# 2. 同梱の合成サンプルコーパスを索引化
#    （初回実行時のみ、既定の約 34 MiB MIT ONNX モデルを Hugging Face Hub から原子的ダウンロード）
mboost index --root examples/corpus

# 3. ハイブリッド検索・3文字+2文字混在検索・--fts-only・事前フィルタ
mboost search "Aurora release checklist" --root examples/corpus
mboost search "北風クラウド 構成" --root examples/corpus
mboost search "税" --fts-only --root examples/corpus --limit 3
mboost search "Project Beacon" --since 2026-11-20 --path people/ --root examples/corpus

# 4. 読み取り専用の鮮度リント（既定は規約ベース）
mboost lint --root examples/corpus
mboost lint --only-open --root examples/corpus
mboost lint --only-action --json --root examples/corpus
mboost lint --heuristics --root examples/corpus

# 5. Markdown を編集せずに既知項目を無視・期限付きスヌーズ
mboost lint-ack add memory/2026-11-25.md:5 --reason "Handled offline" --until 2026-12-31 --root examples/corpus
mboost lint-ack list --root examples/corpus

# 6. コーパス・索引鮮度・FTS5 整合性・モデルキャッシュ・ack 状態を検査
mboost status --check-fts --json --root examples/corpus
```

> インストールせずリポジトリ直下から `python memory_boost.py ...` で直接実行することも可能です。

---

## ディレクトリ構成と設定優先順位

設定ファイルなし（ゼロコンフィグ）の場合、カレントディレクトリ基準で以下の構成を想定します。

```text
your-workspace/
├── MEMORY.md                 # 任意のトップ要約ファイル（存在時のみ対象）
├── memory/                   # 読み取り専用の Markdown コーパス
│   ├── 2026-11-25.md         # YYYY-MM-DD.md 形式の日次ログ（日付自動抽出）
│   ├── 2026-11-29.md
│   ├── people/               # 任意のネストされたトピック・人物メモ
│   │   └── alex-rivera.md
│   └── ...                   # 任意の階層下の *.md
├── mboost.toml               # 任意の設定ファイル（mboost.toml.example 参照）
└── .mboost/                  # ツール管理データ（gitignore 対象）
    ├── index.db              # 単一 SQLite 索引（chunks + BLOB + FTS5 + embed_cache）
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
| 除外ディレクトリ | `--exclude DIR` | `MBOOST_EXCLUDE_DIRS` | `[corpus] exclude_dirs` | `["bank", "index", ".mboost", ".git"]`（統合） |
| 最大チャンク文字数 | — | `MBOOST_MAX_CHUNK_CHARS` | `[corpus] max_chunk_chars` | `1200` |
| ツールデータ領域 | `--data-dir DIR` | `MBOOST_DATA_DIR` | `[storage] data_dir` | `<root>/.mboost` |
| モデルキャッシュ | — | `MBOOST_MODEL_CACHE` | `[storage] model_cache` | `<data_dir>/model-cache` |
| 埋め込みモデル | `--model KEY` | `MBOOST_MODEL` | `[search] model` | `"static-embedding-japanese"` |
| ONNX スレッド数 | — | `MBOOST_LOCAL_THREADS` | `[search] local_threads` | `min(2, cpu_count)` |

テンプレートは [`mboost.toml.example`](mboost.toml.example) を参照してください。共通設定フラグ（`--root`, `--config`, `--model` 等）はサブコマンドの前後どちらにも指定できます。

---

## ハイブリッド検索とローカル埋め込みの仕組み

### 1. 埋め込みモデルと初回自動取得

- **既定モデル**: [`hotchpotch/static-embedding-japanese`](https://huggingface.co/hotchpotch/static-embedding-japanese)（512 次元 Matryoshka、約 34 MiB、MIT ライセンス）。
  - 初回実行時（`mboost index` またはハイブリッド `mboost search`）に、Hugging Face Hub から一時ステージディレクトリ経由で ONNX モデルと `tokenizer.json` を**原子的ダウンロード**し、トークナイザ検証後に `<data_dir>/model-cache/static-embedding-japanese/` へ配置します。
  - CPU に応じて最適な量子化 ONNX バリアント（`arm64` / `avx512_vnni` / `avx512` / `avx2` / 標準 `onnx/model.onnx`）を自動選択します。
  - キャッシュ構築後は**完全オフライン**で動作します。複数コーパスでキャッシュを共有したい場合は `MBOOST_MODEL_CACHE` を指定してください。
- **任意切替モデル**: `ruri-v3-30m`（`cl-nagoya/ruri-v3-30m` の ONNX 版 `sirasagi62/ruri-v3-30m-ONNX`、256 次元、Apache-2.0、クエリ／文書プレフィックス付き）。`--model ruri-v3-30m`・`MBOOST_MODEL=ruri-v3-30m`・`mboost.toml` で切替でき、次回 `mboost index` 時に自動でステージ再構築されます。

### 2. FTS5 `trigram` ＋ 常時 1〜2 文字語コーパス IDF ＋ `--fts-only`

SQLite FTS5 の `trigram` は 1〜2 文字の語（「税」「AI」「修正」「会議」等）を単独では拾えません。`memory-boost` は FTS5 が 0 件のときだけでなく**常時** 1〜2 文字語（`AI会議` のような異スクリプト境界の `["ai", "会議"]` を含み、純日本語句の機械分割は行わない）を抽出し、コーパス IDF（見出しメタデータ `1.5x` 重み）で加点します。

`--fts-only` を付けると `onnxruntime` と `numpy` を一切ロードせずに語彙検索のみを高速実行でき、モデル未取得環境での検索にも使えます。

### 3. 信頼度ゲート付き RRF・メタデータ前置・クエリキャッシュ

- **信頼度ゲート付き RRF**: 固定重みの RRF（`FTS 2.0 : Vec 1.0`, `k = 60`, 候補 50 件）では、弱い FTS 50 位（`2.0 / 109 = 0.01835`）がベクトル 1 位（`1.0 / 60 = 0.01667`）を数学的に締め出す問題が起きます。`memory-boost` はクエリ単位あたりの BM25 密度から語彙信頼度を推定し、
  - `conf = min(1.0, (max_score / n_units) / 3.0)`
  - `w_FTS = 0.6 + 1.2 * conf`（`[0.6, 1.8]`、`k = 20`、相対スコア係数 `0.30`）
  で重みを動的調整します。正確なキーワード一致を上位に保ちつつ、言い換えクエリではベクトル一致が自然に浮上します。
- **スニペットを汚さないメタデータ前置**: `[相対パス | H1 > H2 | YYYY-MM-DD]` を埋め込み入力と `chunks_fts(meta, text)` の `meta` 列へ付与する一方、`chunks.text` は生本文のまま保持します。
- **正確な事前フィルタ（`--since`, `--path`）**: 日付・パス条件を FTS5 検索と NumPy 内積計算の前に適用し、事後フィルタによる空結果を防ぎます。
- **クエリ埋め込みキャッシュ（`embed_cache`）**: 一度計算したクエリベクトルを `index.db` 内に保存し、同一モデルでの `index --full` ステージ再構築時も引き継ぎます。

---

## 鮮度リント規約・`--out` 正本保護・`lint-ack`

### 規約既定の `mboost lint`

既定モード（`mode=conventions`）は明示マーカーのみを対象とし、ノイズを抑えた実用的なレポートを生成します。

- **規約マーカー**: 行頭の `⏳ OPEN (due: YYYY-MM-DD)`（`deadline:` / `期限:` / `締切:` / `YYYY年M月D日` 対応）および `✅ DONE` / `✔ DONE` / `DONE`。
- **3 分類**:
  1. **期限超過・本日期限（`priority = 0`）**: `--only-action` で抽出される要対応項目。
  2. **期限未設定（`priority = 1`, `date = null`）**: 期限の無い `⏳ OPEN` 行（単独見出し `## ⏳ OPEN — ...` や行内に過去日付を含む無期限タスクを含む）を脱落・誤分類せず保持。
  3. **期限未到来**: 将来日付の `⏳ OPEN` を参考表示セクションへ分離。
- **オプトイン `--heuristics`**: 過去日付＋未完了表現の日英バイリンガル検出（`未完了`・`送信していない`・`not yet completed`・`unresolved` 等の否定完了形を誤除外しない）および 30 日以上の陳腐化候補（`stale`）スキャンを追加。`--only-open` は明示 `⏳ OPEN` のみに絞ります。
- **機械可読出力**: `--only-action --json` は全項目に安定した `ack_id` を付与したコンパクトな JSON を出力します。

### `--out` 正本保護ガード

`mboost lint --out PATH` は `os.path.realpath` で出力先を解決し、シンボリックリンクの指定、および `memory_file`・`memory_dir` 配下への書き込みを拒否（exit 2）したうえで、同ディレクトリ一時ファイルからの `os.replace` により原子出力します。フラット配置（`memory_dir == root`）では、コーパス探索から除外されているツール管理ディレクトリ（`.mboost/`）内への出力のみ許可します。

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

## 任意: 定期インデックス更新の例

`memory-boost` は非常駐設計です。自動更新したい場合は `cron` または `systemd --user` のタイマーから `mboost index` を呼び出します。

**cron**（毎日 01:00 実行）:

```cron
0 1 * * * /path/to/.venv/bin/mboost index --root /path/to/your-notes >/dev/null 2>&1
```

**systemd ユーザーユニット**（`~/.config/systemd/user/mboost-index.service` と `.timer`）:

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

配置後、systemd のユーザーマネージャで `mboost-index.timer` を有効化してください。

---

## 既知の制限（Limitations）

- **単一ユーザー・ローカル UTF-8 POSIX 環境対象**: ローカルファイルシステム上の通常パスを前提としています（ネットワークパスや特殊な SQLite URI/VFS 指定は対象外）。
- **設計規模上限（50,000 チャンク）**: インメモリ NumPy 内積計算（512 次元 float32 で約 98 MiB）の設計上限は 50,000 チャンクです。超過時は `mboost status` で警告を表示します。
- **初回モデル取得**: `MBOOST_MODEL_CACHE` が未整備の場合、初回のみ Hugging Face Hub からのモデル取得（約 34 MiB）にネットワーク接続が必要です。モデル未取得時は `--fts-only` で語彙検索を利用できます。
- **静的埋め込みモデルの特性**: 既定の `static-embedding-japanese` は超軽量・高速な一方、複雑な複文の言い換え検索では変換器型に劣る場合があります。必要に応じて `--model ruri-v3-30m` へ切り替えてください。
- **`lint-ack` 重複行の出現順ずれ**: 同一 ATX 見出し（`#`〜`######`）配下に完全同一文言の行が複数あり先頭行を削除すると、後続行の `occurrence` がずれます。
- **`--out` ガードの前提**: 単一ユーザー CLI での誤上書き・シンボリックリンク経由破壊を防ぐ `os.path.realpath` ベースのガードであり、マルチユーザー環境におけるカーネルレベル TOCTOU 対策は範囲外です。

---

## ライセンス

MIT — [`LICENSE`](LICENSE) を参照してください。
