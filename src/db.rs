//! Single-file SQLite storage (chunks.embedding BLOB + dual FTS5 + chunks_nfkc + embed_cache).
//! Mirrors Python `mboost/db.py` v0.3.0; SQLite schema v5 is byte-compatible with Python-created `index.db` files.
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rusqlite::backup::{Backup, StepResult};
use rusqlite::config::DbConfig;
use rusqlite::{Connection, ErrorCode, OptionalExtension, params};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use unicode_normalization::UnicodeNormalization;

use crate::chunking;
use crate::config::{
    AppConfig, DEFAULT_MODEL, MAX_RECOMMENDED_CHUNKS, ModelSpec, SCHEMA_VERSION, active_model_spec,
    align_permissions, get_model_specs, resolve_lenient, with_file_lock,
};
use crate::embeddings::{self, EmbedFn, Role};
use crate::error::{Error, Result};

pub const BUSY_TIMEOUT_MS: u64 = 10_000;
pub const WAL_DEFER_PAGES: u32 = 4000;
pub const FTS_ONLY_MODEL_NAME: &str = "fts-only";

/// Full Unicode casefolding (matches Python `str.casefold()`).
pub fn casefold(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let cp = c as u32;
        if (0x13A0..=0x13F5).contains(&cp) {
            out.push(c);
            continue;
        }
        if (0x13F8..=0x13FD).contains(&cp) {
            if let Some(m) = char::from_u32(cp - 8) {
                out.push(m);
            }
            continue;
        }
        if (0xAB70..=0xABBF).contains(&cp) {
            if let Some(m) = char::from_u32(cp - 0x97D0) {
                out.push(m);
            }
            continue;
        }
        let special: Option<&str> = match c {
            '\u{b5}' => Some("\u{3bc}"),
            '\u{df}' | '\u{1e9e}' => Some("ss"),
            '\u{149}' => Some("\u{2bc}n"),
            '\u{17f}' => Some("s"),
            '\u{1f0}' => Some("j\u{30c}"),
            '\u{345}' | '\u{1fbe}' => Some("\u{3b9}"),
            '\u{390}' | '\u{1fd3}' => Some("\u{3b9}\u{308}\u{301}"),
            '\u{3b0}' | '\u{1fe3}' => Some("\u{3c5}\u{308}\u{301}"),
            '\u{3c2}' => Some("\u{3c3}"),
            '\u{3d0}' => Some("\u{3b2}"),
            '\u{3d1}' => Some("\u{3b8}"),
            '\u{3d5}' => Some("\u{3c6}"),
            '\u{3d6}' => Some("\u{3c0}"),
            '\u{3f0}' => Some("\u{3ba}"),
            '\u{3f1}' => Some("\u{3c1}"),
            '\u{3f5}' => Some("\u{3b5}"),
            '\u{587}' => Some("\u{565}\u{582}"),
            '\u{1c80}' => Some("\u{432}"),
            '\u{1c81}' => Some("\u{434}"),
            '\u{1c82}' => Some("\u{43e}"),
            '\u{1c83}' => Some("\u{441}"),
            '\u{1c84}' | '\u{1c85}' => Some("\u{442}"),
            '\u{1c86}' => Some("\u{44a}"),
            '\u{1c87}' => Some("\u{463}"),
            '\u{1c88}' => Some("\u{a64b}"),
            '\u{1e96}' => Some("h\u{331}"),
            '\u{1e97}' => Some("t\u{308}"),
            '\u{1e98}' => Some("w\u{30a}"),
            '\u{1e99}' => Some("y\u{30a}"),
            '\u{1e9a}' => Some("a\u{2be}"),
            '\u{1e9b}' => Some("\u{1e61}"),
            '\u{1f50}' => Some("\u{3c5}\u{313}"),
            '\u{1f52}' => Some("\u{3c5}\u{313}\u{300}"),
            '\u{1f54}' => Some("\u{3c5}\u{313}\u{301}"),
            '\u{1f56}' => Some("\u{3c5}\u{313}\u{342}"),
            '\u{1f80}' | '\u{1f88}' => Some("\u{1f00}\u{3b9}"),
            '\u{1f81}' | '\u{1f89}' => Some("\u{1f01}\u{3b9}"),
            '\u{1f82}' | '\u{1f8a}' => Some("\u{1f02}\u{3b9}"),
            '\u{1f83}' | '\u{1f8b}' => Some("\u{1f03}\u{3b9}"),
            '\u{1f84}' | '\u{1f8c}' => Some("\u{1f04}\u{3b9}"),
            '\u{1f85}' | '\u{1f8d}' => Some("\u{1f05}\u{3b9}"),
            '\u{1f86}' | '\u{1f8e}' => Some("\u{1f06}\u{3b9}"),
            '\u{1f87}' | '\u{1f8f}' => Some("\u{1f07}\u{3b9}"),
            '\u{1f90}' | '\u{1f98}' => Some("\u{1f20}\u{3b9}"),
            '\u{1f91}' | '\u{1f99}' => Some("\u{1f21}\u{3b9}"),
            '\u{1f92}' | '\u{1f9a}' => Some("\u{1f22}\u{3b9}"),
            '\u{1f93}' | '\u{1f9b}' => Some("\u{1f23}\u{3b9}"),
            '\u{1f94}' | '\u{1f9c}' => Some("\u{1f24}\u{3b9}"),
            '\u{1f95}' | '\u{1f9d}' => Some("\u{1f25}\u{3b9}"),
            '\u{1f96}' | '\u{1f9e}' => Some("\u{1f26}\u{3b9}"),
            '\u{1f97}' | '\u{1f9f}' => Some("\u{1f27}\u{3b9}"),
            '\u{1fa0}' | '\u{1fa8}' => Some("\u{1f60}\u{3b9}"),
            '\u{1fa1}' | '\u{1fa9}' => Some("\u{1f61}\u{3b9}"),
            '\u{1fa2}' | '\u{1faa}' => Some("\u{1f62}\u{3b9}"),
            '\u{1fa3}' | '\u{1fab}' => Some("\u{1f63}\u{3b9}"),
            '\u{1fa4}' | '\u{1fac}' => Some("\u{1f64}\u{3b9}"),
            '\u{1fa5}' | '\u{1fad}' => Some("\u{1f65}\u{3b9}"),
            '\u{1fa6}' | '\u{1fae}' => Some("\u{1f66}\u{3b9}"),
            '\u{1fa7}' | '\u{1faf}' => Some("\u{1f67}\u{3b9}"),
            '\u{1fb2}' => Some("\u{1f70}\u{3b9}"),
            '\u{1fb3}' | '\u{1fbc}' => Some("\u{3b1}\u{3b9}"),
            '\u{1fb4}' => Some("\u{3ac}\u{3b9}"),
            '\u{1fb6}' => Some("\u{3b1}\u{342}"),
            '\u{1fb7}' => Some("\u{3b1}\u{342}\u{3b9}"),
            '\u{1fc2}' => Some("\u{1f74}\u{3b9}"),
            '\u{1fc3}' | '\u{1fcc}' => Some("\u{3b7}\u{3b9}"),
            '\u{1fc4}' => Some("\u{3ae}\u{3b9}"),
            '\u{1fc6}' => Some("\u{3b7}\u{342}"),
            '\u{1fc7}' => Some("\u{3b7}\u{342}\u{3b9}"),
            '\u{1fd2}' => Some("\u{3b9}\u{308}\u{300}"),
            '\u{1fd6}' => Some("\u{3b9}\u{342}"),
            '\u{1fd7}' => Some("\u{3b9}\u{308}\u{342}"),
            '\u{1fe2}' => Some("\u{3c5}\u{308}\u{300}"),
            '\u{1fe4}' => Some("\u{3c1}\u{313}"),
            '\u{1fe6}' => Some("\u{3c5}\u{342}"),
            '\u{1fe7}' => Some("\u{3c5}\u{308}\u{342}"),
            '\u{1ff2}' => Some("\u{1f7c}\u{3b9}"),
            '\u{1ff3}' | '\u{1ffc}' => Some("\u{3c9}\u{3b9}"),
            '\u{1ff4}' => Some("\u{3ce}\u{3b9}"),
            '\u{1ff6}' => Some("\u{3c9}\u{342}"),
            '\u{1ff7}' => Some("\u{3c9}\u{342}\u{3b9}"),
            '\u{fb00}' => Some("ff"),
            '\u{fb01}' => Some("fi"),
            '\u{fb02}' => Some("fl"),
            '\u{fb03}' => Some("ffi"),
            '\u{fb04}' => Some("ffl"),
            '\u{fb05}' | '\u{fb06}' => Some("st"),
            '\u{fb13}' => Some("\u{574}\u{576}"),
            '\u{fb14}' => Some("\u{574}\u{565}"),
            '\u{fb15}' => Some("\u{574}\u{56b}"),
            '\u{fb16}' => Some("\u{57e}\u{576}"),
            '\u{fb17}' => Some("\u{574}\u{56d}"),
            _ => None,
        };
        if let Some(s) = special {
            out.push_str(s);
        } else {
            for lc in c.to_lowercase() {
                out.push(lc);
            }
        }
    }
    out
}

/// Space-joined NFKC+casefolded tokens that differ from ASCII-lowercased raw text.
pub fn nfkc_diff_text(text: &str) -> String {
    if text.is_empty() || text.is_ascii() {
        return String::new();
    }
    let folded = casefold(&text.nfkc().collect::<String>());
    if folded == text.to_ascii_lowercase() {
        return String::new();
    }
    let mut parts = Vec::new();
    for tok in text.split_whitespace() {
        if tok.is_ascii() {
            continue;
        }
        let ft = casefold(&tok.nfkc().collect::<String>());
        if ft != tok.to_ascii_lowercase() {
            parts.push(ft);
        }
    }
    parts.join(" ")
}

pub fn sha256_hex(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    let digest = h.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

pub fn cache_model_key(spec: &ModelSpec) -> String {
    format!(
        "{}|{}d|{}|{}",
        spec.name, spec.dim, spec.pooling, spec.query_prefix
    )
}

fn legacy_cache_model_key(spec: &ModelSpec) -> String {
    format!("{}|{}d|{}", spec.name, spec.dim, spec.query_prefix)
}

fn can_migrate_legacy_cache(old_schema: Option<&str>, spec: &ModelSpec) -> bool {
    // Only schema v2 predates CLS pooling; unmarked v3 caches have unprovable pooling and are invalidated.
    old_schema == Some("2") && spec.pooling == "mean"
}

pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn blob_to_vec(blob: &[u8]) -> Option<Vec<f32>> {
    let (chunks, rem) = blob.as_chunks::<4>();
    if !rem.is_empty() {
        return None;
    }
    Some(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

fn is_fs_db(path: &Path) -> bool {
    let raw = path.to_string_lossy();
    !raw.is_empty() && raw != ":memory:" && !raw.starts_with("file:")
}

pub fn is_write_contention(err: &rusqlite::Error) -> bool {
    if let Some(code) = err.sqlite_error_code()
        && matches!(
            code,
            ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked | ErrorCode::ReadOnly
        )
    {
        return true;
    }
    let msg = err.to_string().to_lowercase();
    msg.contains("locked") || msg.contains("busy") || msg.contains("readonly")
}

fn is_readonly_error(err: &rusqlite::Error) -> bool {
    err.sqlite_error_code() == Some(ErrorCode::ReadOnly)
        || err.to_string().to_lowercase().contains("readonly")
}

pub fn is_corrupt_db_error(err: &rusqlite::Error) -> bool {
    if let Some(code) = err.sqlite_error_code()
        && matches!(code, ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase)
    {
        return true;
    }
    let msg = err.to_string().to_lowercase();
    msg.contains("not a database") || msg.contains("malformed") || msg.contains("corrupt")
}

/// Open `path` with `busy_timeout`; `write == true` also sets WAL + synchronous=NORMAL.
pub fn open_db(path: &Path, write: bool) -> Result<Connection> {
    open_db_with_timeout(path, write, BUSY_TIMEOUT_MS)
}

pub fn open_db_with_timeout(path: &Path, write: bool, timeout_ms: u64) -> Result<Connection> {
    let conn = Connection::open(path)?;
    conn.execute_batch(&format!("PRAGMA busy_timeout={timeout_ms};"))?;
    if write {
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
    }
    Ok(conn)
}

/// Leave WAL checkpointing to the explicit `index` run (interactive connections).
pub fn defer_checkpoints(conn: &Connection) {
    let _ = conn.execute_batch(&format!("PRAGMA wal_autocheckpoint={WAL_DEFER_PAGES};"));
    let _ = conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true);
}

/// Fold the WAL back into the main file without blocking on live readers.
pub fn checkpoint_wal(conn: &Connection) {
    let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
}

struct RollbackGuard<'a>(&'a Connection);
impl Drop for RollbackGuard<'_> {
    fn drop(&mut self) {
        if !self.0.is_autocommit() {
            let _ = self.0.execute_batch("ROLLBACK;");
        }
    }
}

/// Run `f` inside a pinned deferred read transaction (no-op wrapper when a transaction is already open).
pub fn read_snapshot<T>(conn: &Connection, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if !conn.is_autocommit() {
        return f();
    }
    conn.execute_batch("BEGIN DEFERRED;")?;
    let _guard = RollbackGuard(conn);
    f()
}

fn table_names(conn: &Connection) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare("SELECT name FROM sqlite_master WHERE type='table'")?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
    let mut out = HashSet::new();
    for r in rows {
        out.insert(r?);
    }
    Ok(out)
}

fn table_cols(conn: &Connection, table: &str) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
    let mut out = HashSet::new();
    for r in rows {
        out.insert(r?);
    }
    Ok(out)
}

fn has_all(set: &HashSet<String>, req: &[&str]) -> bool {
    req.iter().all(|c| set.contains(*c))
}

fn resolve_preset_key(model_name: &str, dim: usize, pooling: &str) -> Option<String> {
    get_model_specs()
        .into_iter()
        .find(|s| s.name == model_name && s.dim == dim && s.pooling == pooling)
        .map(|s| s.key)
}

/// Err(`Error::Schema`) on schema/model/dim/pooling mismatch. Returns `index_meta` key/values.
pub fn require_current_schema(
    conn: &Connection,
    spec: Option<&ModelSpec>,
    check_model: bool,
    allow_empty: bool,
) -> Result<HashMap<String, String>> {
    let tables = table_names(conn)?;
    if tables.is_empty() {
        if allow_empty {
            return Ok(HashMap::new());
        }
        return Err(Error::Schema(
            "Index DB is empty. Run `mboost index --full`.".into(),
        ));
    }
    if !tables.contains("index_meta") || !tables.contains("chunks") {
        return Err(Error::Schema(
            "Unsupported or legacy index schema detected. Run `mboost index --full` to rebuild."
                .into(),
        ));
    }
    let mut meta = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT key, value FROM index_meta")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        for r in rows {
            let (k, v) = r?;
            meta.insert(k, v);
        }
    }
    let expected_ver = SCHEMA_VERSION.to_string();
    if meta.get("schema_version").map(String::as_str) != Some(expected_ver.as_str()) {
        return Err(Error::Schema(format!(
            "Index schema version mismatch ({:?}). Run `mboost index --full` to rebuild.",
            meta.get("schema_version")
        )));
    }
    let ccols = table_cols(conn, "chunks")?;
    let req_chunks = [
        "id",
        "path",
        "heading",
        "heading_path",
        "doc_date",
        "start_line",
        "end_line",
        "tier",
        "meta",
        "text",
        "embedding",
    ];
    let fcols = if tables.contains("chunks_fts") {
        table_cols(conn, "chunks_fts")?
    } else {
        HashSet::new()
    };
    let wcols = if tables.contains("chunks_fts_words") {
        table_cols(conn, "chunks_fts_words")?
    } else {
        HashSet::new()
    };
    let ncols = if tables.contains("chunks_nfkc") {
        table_cols(conn, "chunks_nfkc")?
    } else {
        HashSet::new()
    };
    if !has_all(&ccols, &req_chunks)
        || !has_all(&fcols, &["meta", "text"])
        || !has_all(&wcols, &["meta", "text"])
        || !has_all(&ncols, &["chunk_id", "meta_fold", "text_fold"])
    {
        return Err(Error::Schema(
            "Unsupported or legacy index schema detected. Run `mboost index --full` to rebuild."
                .into(),
        ));
    }
    if check_model {
        let owned;
        let sp = match spec {
            Some(s) => s,
            None => {
                owned = active_model_spec(None)?;
                &owned
            }
        };
        let stored_model = meta.get("model_name").map(String::as_str);
        let stored_dim = meta.get("dim").map(String::as_str);
        let stored_pooling = meta.get("pooling").map(String::as_str);
        let expected_dim = sp.dim.to_string();
        if stored_model != Some(sp.name.as_str())
            || stored_dim != Some(expected_dim.as_str())
            || stored_pooling != Some(sp.pooling.as_str())
        {
            let existing_preset = stored_model
                .zip(stored_dim.and_then(|d| d.parse::<usize>().ok()))
                .zip(stored_pooling)
                .and_then(|((m, d), p)| resolve_preset_key(m, d, p));
            let existing_desc = match &existing_preset {
                Some(key) => format!(
                    "{key}: {}, {}d, {}",
                    stored_model.unwrap_or("?"),
                    stored_dim.unwrap_or("?"),
                    stored_pooling.unwrap_or("missing"),
                ),
                None => format!(
                    "{}, {}d, {}",
                    stored_model.unwrap_or("?"),
                    stored_dim.unwrap_or("?"),
                    stored_pooling.unwrap_or("missing"),
                ),
            };
            let default_note = if sp.key == DEFAULT_MODEL {
                " (default)"
            } else {
                ""
            };
            let current_desc = format!(
                "{}{default_note}: {}, {}d, {}",
                sp.key, sp.name, sp.dim, sp.pooling
            );
            let fix = match &existing_preset {
                Some(key) => format!(
                    "Pass `--model {key}` (or set `model = \"{key}\"` under `[search]` in `mboost.toml`) to keep using the existing index, or run `mboost index --full --model {}` (keeping any `--root`/`--config` flags) to rebuild with `{}`.",
                    sp.key, sp.key
                ),
                None => format!(
                    "Run `mboost index --full --model {}` (keeping any `--root`/`--config` flags) to rebuild with `{}`.",
                    sp.key, sp.key
                ),
            };
            return Err(Error::Schema(format!(
                "Index model/dim/pooling ({existing_desc}) does not match current config ({current_desc}). {fix}"
            )));
        }
    }
    Ok(meta)
}

pub fn init_db(
    conn: &Connection,
    spec: &ModelSpec,
    full: bool,
    preserve_journal_mode: bool,
) -> Result<()> {
    init_db_with_meta(
        conn,
        &spec.name,
        spec.dim,
        &spec.pooling,
        full,
        preserve_journal_mode,
    )
}

fn init_db_with_meta(
    conn: &Connection,
    model_name: &str,
    dim: usize,
    pooling: &str,
    full: bool,
    preserve_journal_mode: bool,
) -> Result<()> {
    if conn.is_autocommit() && !preserve_journal_mode {
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
    }
    if full {
        conn.execute_batch(
            "DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS chunks_fts; \
             DROP TABLE IF EXISTS chunks_fts_words; DROP TABLE IF EXISTS chunks_nfkc; \
             DROP TABLE IF EXISTS files; DROP TABLE IF EXISTS index_meta;",
        )?;
    }
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);\
         CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);\
         CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,\
          heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,\
          end_line INTEGER NOT NULL DEFAULT 0, tier TEXT NOT NULL DEFAULT 'other',\
          meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);\
         CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);\
         CREATE INDEX IF NOT EXISTS idx_chunks_doc_date ON chunks(doc_date);\
         CREATE INDEX IF NOT EXISTS idx_chunks_tier ON chunks(tier);\
         CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');\
         CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_words USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');\
         CREATE TABLE IF NOT EXISTS chunks_nfkc(chunk_id INTEGER PRIMARY KEY, meta_fold TEXT NOT NULL, text_fold TEXT NOT NULL);\
         CREATE TABLE IF NOT EXISTS embed_cache(model TEXT NOT NULL, text_hash TEXT NOT NULL, embedding BLOB NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (model, text_hash));",
    )?;
    let in_tx = !conn.is_autocommit();
    if !in_tx {
        conn.execute_batch("BEGIN;")?;
    }
    let _guard = (!in_tx).then_some(RollbackGuard(conn));
    let mut stmt = conn.prepare("INSERT OR REPLACE INTO index_meta(key, value) VALUES (?,?)")?;
    for (k, v) in [
        ("schema_version", SCHEMA_VERSION.to_string()),
        ("model_name", model_name.to_string()),
        ("dim", dim.to_string()),
        ("pooling", pooling.to_string()),
    ] {
        stmt.execute(params![k, v])?;
    }
    drop(stmt);
    if !in_tx {
        conn.execute_batch("COMMIT;")?;
    }
    Ok(())
}

fn has_table(conn: &Connection, name: &str) -> Result<bool> {
    Ok(conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            [name],
            |_| Ok(()),
        )
        .optional()?
        .is_some())
}

fn valid_vec(v: &[f32], dim: usize) -> bool {
    v.len() == dim
        && v.iter().all(|x| x.is_finite())
        && v.iter().map(|x| x * x).sum::<f32>().sqrt() > 0.0
}

pub fn store_cached_query_embedding(
    conn: &Connection,
    query: &str,
    normed: &[f32],
    spec: &ModelSpec,
) -> Result<bool> {
    if !conn.is_autocommit() || !valid_vec(normed, spec.dim) {
        return Ok(false);
    }
    match (|| -> rusqlite::Result<bool> {
        let exists = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='embed_cache'",
                [],
                |_| Ok(()),
            )
            .optional()?
            .is_some();
        if !exists {
            return Ok(false);
        }
        let mkey = cache_model_key(spec);
        let qhash = sha256_hex(query);
        let today = chrono::Local::now()
            .date_naive()
            .format("%Y-%m-%d")
            .to_string();
        conn.execute(
            "INSERT OR REPLACE INTO embed_cache(model, text_hash, embedding, updated_at) VALUES (?,?,?,?)",
            params![mkey, qhash, vec_to_blob(normed), today],
        )?;
        Ok(true)
    })() {
        Ok(saved) => Ok(saved),
        Err(e) if is_write_contention(&e) => {
            if !conn.is_autocommit() {
                let _ = conn.execute_batch("ROLLBACK;");
            }
            Ok(false)
        }
        Err(e) => Err(Error::Sqlite(e)),
    }
}

/// Returns `(normalized_vector, cache_hit)`. Persists a miss when `persist` and no transaction is open.
pub fn get_cached_query_embedding(
    conn: &Connection,
    query: &str,
    cfg: &AppConfig,
    embed_fn: Option<EmbedFn>,
    persist: bool,
) -> Result<(Vec<f32>, bool)> {
    let spec = cfg.model_spec()?;
    get_cached_query_embedding_with_spec(conn, query, &spec, Some(cfg), embed_fn, persist)
}

/// `get_cached_query_embedding` with an explicit `ModelSpec` (for custom specs / offline tests).
pub fn get_cached_query_embedding_with_spec(
    conn: &Connection,
    query: &str,
    spec: &ModelSpec,
    cfg: Option<&AppConfig>,
    embed_fn: Option<EmbedFn>,
    persist: bool,
) -> Result<(Vec<f32>, bool)> {
    let mkey = cache_model_key(spec);
    let qhash = sha256_hex(query);
    let exp = spec.dim * 4;
    let has_cache = has_table(conn, "embed_cache")?;
    if has_cache
        && let Some(blob) = conn
            .query_row(
                "SELECT embedding FROM embed_cache WHERE model=? AND text_hash=?",
                params![mkey, qhash],
                |r| r.get::<_, Vec<u8>>(0),
            )
            .optional()?
        && blob.len() == exp
        && let Some(v) = blob_to_vec(&blob)
        && valid_vec(&v, spec.dim)
    {
        return Ok((v, true));
    }

    let q_slice = [query.to_string()];
    let vecs = match embed_fn {
        Some(f) => f(&q_slice)?,
        None => {
            let owned;
            let cfg_ref = match cfg {
                Some(c) => c,
                None => {
                    owned = crate::config::load_config(&Default::default())?;
                    &owned
                }
            };
            embeddings::embed_texts(&q_slice, Role::Query, cfg_ref)?
        }
    };
    if vecs.len() != 1 {
        return Err(Error::invalid(format!(
            "embed_fn returned {} vectors for 1 query",
            vecs.len()
        )));
    }
    let normed = embeddings::normalize_vector(&vecs[0]);
    if persist && has_cache && conn.is_autocommit() {
        let _ = store_cached_query_embedding(conn, query, &normed, spec)?;
    }
    Ok((normed, false))
}

fn sidecar_path(base: &Path, suffix: &str) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn unlink_sqlite(base: &Path, include_main: bool) {
    if include_main {
        let _ = std::fs::remove_file(base);
    }
    for s in ["-wal", "-shm", "-journal"] {
        let _ = std::fs::remove_file(sidecar_path(base, s));
    }
}

/// Online SQLite backup bounded by `dst`'s `PRAGMA busy_timeout`.
pub fn backup_with_deadline(src: &Connection, dst: &mut Connection) -> Result<()> {
    let timeout_ms: i64 = dst
        .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
        .unwrap_or(BUSY_TIMEOUT_MS as i64);
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(0) as u64);
    let step_ms = if timeout_ms > 0 {
        timeout_ms.min(50)
    } else {
        0
    };
    let sleep_dur = if timeout_ms > 0 {
        Duration::from_secs_f64((timeout_ms as f64 / 4000.0).clamp(0.005, 0.025))
    } else {
        Duration::ZERO
    };
    let _ = dst.execute_batch(&format!("PRAGMA busy_timeout={step_ms};"));
    let res = (|| -> Result<()> {
        let backup = Backup::new(src, dst)?;
        loop {
            match backup.step(-1)? {
                StepResult::Done => return Ok(()),
                StepResult::More => {
                    if !sleep_dur.is_zero() {
                        std::thread::sleep(sleep_dur);
                    }
                }
                StepResult::Busy | StepResult::Locked => {
                    if Instant::now() >= deadline {
                        return Err(Error::Sqlite(rusqlite::Error::SqliteFailure(
                            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
                            Some("database is locked (backup deadline exceeded)".into()),
                        )));
                    }
                    if !sleep_dur.is_zero() {
                        std::thread::sleep(sleep_dur);
                    }
                }
                _ => {}
            }
        }
    })();
    let _ = dst.execute_batch(&format!("PRAGMA busy_timeout={timeout_ms};"));
    res
}

/// Move a corrupt SQLite DB + sidecars into a temp quarantine dir, atomically swap `stage_path` into `target_path`,
/// and remove quarantine on success (or roll back / retain quarantine with diagnostic path on failure).
pub fn quarantine_and_replace(stage_path: &Path, target_path: &Path) -> Result<()> {
    quarantine_and_replace_with(stage_path, target_path, |a, b| std::fs::rename(a, b))
}

pub fn quarantine_and_replace_with(
    stage_path: &Path,
    target_path: &Path,
    mut rename_fn: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> Result<()> {
    let targets = [
        target_path.to_path_buf(),
        sidecar_path(target_path, "-wal"),
        sidecar_path(target_path, "-shm"),
        sidecar_path(target_path, "-journal"),
    ];
    for src in &targets {
        if let Ok(m) = std::fs::symlink_metadata(src)
            && !m.file_type().is_symlink()
            && m.is_dir()
        {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::IsADirectory,
                format!(
                    "Refusing to quarantine directory at SQLite path: {}",
                    src.display()
                ),
            )));
        }
    }
    align_permissions(stage_path, target_path);
    let parent = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = target_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let qdir = tempfile::Builder::new()
        .prefix(&format!(".{name}.corrupt-"))
        .tempdir_in(parent)?
        .keep();
    let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
    let publish = (|| -> std::io::Result<()> {
        for src in &targets {
            if std::fs::symlink_metadata(src).is_ok() {
                let dst = qdir.join(src.file_name().unwrap_or_default());
                rename_fn(src, &dst)?;
                moved.push((src.clone(), dst));
            }
        }
        rename_fn(stage_path, target_path)
    })();
    if let Err(err) = publish {
        let mut restore_failed = Vec::new();
        for (src, dst) in moved.iter().rev() {
            if let Err(re) = rename_fn(dst, src) {
                restore_failed.push(format!(
                    "{}: {re}",
                    src.file_name().unwrap_or_default().to_string_lossy()
                ));
            }
        }
        if !restore_failed.is_empty() {
            return Err(Error::Io(std::io::Error::other(format!(
                "Failed to replace {} and failed to restore quarantined files ({}); quarantined copies retained at {}",
                target_path.display(),
                restore_failed.join("; "),
                qdir.display(),
            ))));
        }
        let _ = std::fs::remove_dir(&qdir);
        return Err(Error::Io(err));
    }
    for (_, dst) in &moved {
        let _ = std::fs::remove_file(dst);
    }
    let _ = std::fs::remove_dir(&qdir);
    Ok(())
}

fn file_mtime_size(p: &Path) -> std::io::Result<(f64, i64)> {
    let m = std::fs::metadata(p)?;
    #[cfg(unix)]
    let mtime = {
        use std::os::unix::fs::MetadataExt;
        // Matches CPython's posixmodule.c `(double)sec + 1e-9 * (double)nsec`.
        (m.mtime() as f64) + 1e-9 * (m.mtime_nsec() as f64)
    };
    #[cfg(not(unix))]
    let mtime = m
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    Ok((mtime, m.len() as i64))
}

pub struct IndexOptions<'a> {
    pub cfg: &'a AppConfig,
    pub full: bool,
    pub verbose: bool,
    /// Incremental refresh only; never turns into a rebuild (schema/model mismatch is returned as `Error::Schema`).
    pub refresh_only: bool,
    /// Build or update a lexical-only index (`model_name = "fts-only"`, empty embeddings) without ONNX or network access.
    pub fts_only: bool,
    /// Test/offline injection point; `None` uses the local ONNX embedder.
    pub embed_fn: Option<EmbedFn<'a>>,
}

/// Optional overrides for tests and custom callers (`index_files_ext`).
#[derive(Default)]
pub struct IndexOverrides<'a> {
    pub db_path: Option<&'a Path>,
    pub files: Option<&'a [PathBuf]>,
    pub spec: Option<&'a ModelSpec>,
    pub busy_timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct IndexSummary {
    pub model: String,
    pub model_key: String,
    pub dim: usize,
    pub files_total: usize,
    pub files_indexed: usize,
    pub files_deleted: usize,
    pub new_chunks: usize,
    pub reused_chunks: usize,
    pub total_chunks: i64,
}

struct PreparedChunk {
    heading: String,
    heading_path: String,
    doc_date: String,
    start_line: i64,
    end_line: i64,
    tier: String,
    meta: String,
    text: String,
    digest: String,
}

struct OldRow {
    id: i64,
    heading: String,
    heading_path: String,
    doc_date: String,
    start_line: i64,
    end_line: i64,
    tier: String,
    meta: String,
    text: String,
}

struct StageCleanup {
    path: PathBuf,
    moved: bool,
}
impl Drop for StageCleanup {
    fn drop(&mut self) {
        unlink_sqlite(&self.path, !self.moved);
    }
}

fn fts_only_downgrade_err(existing_model: &str) -> Error {
    Error::Schema(format!(
        "Existing index uses hybrid model '{existing_model}'; pass `--full` to rebuild as fts-only or omit `--fts-only` to keep hybrid vectors."
    ))
}

pub fn index_files(opts: &IndexOptions) -> Result<IndexSummary> {
    index_files_ext(opts, &IndexOverrides::default())
}

pub fn index_files_ext(opts: &IndexOptions, ov: &IndexOverrides) -> Result<IndexSummary> {
    let owned_spec;
    let sp: Option<&ModelSpec> = if opts.fts_only {
        None
    } else {
        Some(match ov.spec {
            Some(s) => s,
            None => {
                owned_spec = opts.cfg.model_spec()?;
                &owned_spec
            }
        })
    };
    let owned_db = opts.cfg.db_path();
    let target_db = ov.db_path.unwrap_or(&owned_db);
    let display_root = &opts.cfg.root;
    let chunk_limit = opts.cfg.max_chunk_chars;
    let timeout_ms = ov.busy_timeout_ms.unwrap_or(BUSY_TIMEOUT_MS);

    let run = || -> Result<IndexSummary> {
        // Dedupe input files by resolved path so aliases don't plan duplicate FTS deletes/inserts.
        let owned_files;
        let raw_files: &[PathBuf] = match ov.files {
            Some(f) => f,
            None => {
                owned_files = chunking::target_files_checked(opts.cfg)?;
                &owned_files
            }
        };
        let mut seen_resolved = HashSet::new();
        let mut file_list = Vec::with_capacity(raw_files.len());
        for p in raw_files {
            let key = std::fs::canonicalize(p).unwrap_or_else(|_| resolve_lenient(p));
            if seen_resolved.insert(key) {
                file_list.push(p.clone());
            }
        }

        let fs_db = is_fs_db(target_db);
        if opts.refresh_only && !display_root.is_dir() && fs_db && target_db.exists() {
            return Err(Error::Schema(format!(
                "corpus directory not found: {} (refusing to refresh)",
                display_root.display()
            )));
        }

        let mut full = opts.full;
        if !full && fs_db && target_db.exists() {
            let probe = open_db_with_timeout(target_db, false, timeout_ms)?;
            if opts.fts_only {
                match require_current_schema(&probe, None, false, true) {
                    Ok(meta) => {
                        if !meta.is_empty() {
                            let existing_model =
                                meta.get("model_name").map(String::as_str).unwrap_or("");
                            if existing_model != FTS_ONLY_MODEL_NAME {
                                return Err(fts_only_downgrade_err(existing_model));
                            }
                            if meta.get("dim").map(String::as_str) != Some("0")
                                || meta.get("pooling").map(String::as_str) != Some("none")
                            {
                                let msg = "Index fts-only metadata mismatch. Run `mboost index --fts-only --full` to rebuild.".to_string();
                                drop(probe);
                                if opts.refresh_only {
                                    return Err(Error::Schema(msg));
                                }
                                if opts.verbose {
                                    println!("index: {msg} -> switching to staged full rebuild");
                                }
                                full = true;
                            }
                        }
                    }
                    Err(Error::Schema(msg)) => {
                        if has_table(&probe, "index_meta").unwrap_or(false)
                            && let Ok(Some(existing_model)) = probe
                                .query_row(
                                    "SELECT value FROM index_meta WHERE key='model_name'",
                                    [],
                                    |r| r.get::<_, String>(0),
                                )
                                .optional()
                            && !existing_model.is_empty()
                            && existing_model != FTS_ONLY_MODEL_NAME
                        {
                            return Err(fts_only_downgrade_err(&existing_model));
                        }
                        drop(probe);
                        if opts.refresh_only {
                            return Err(Error::Schema(msg));
                        }
                        if opts.verbose {
                            println!("index: {msg} -> switching to staged full rebuild");
                        }
                        full = true;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                match require_current_schema(&probe, sp, false, true) {
                    Ok(meta) => {
                        if !meta.is_empty() {
                            match require_current_schema(&probe, sp, true, true) {
                                Ok(_) => {}
                                Err(Error::Schema(msg)) => {
                                    let existing_model =
                                        meta.get("model_name").map(String::as_str).unwrap_or("");
                                    drop(probe);
                                    // Never silently overwrite an existing v5 hybrid index with a different model.
                                    if existing_model != FTS_ONLY_MODEL_NAME || opts.refresh_only {
                                        return Err(Error::Schema(msg));
                                    }
                                    if opts.verbose {
                                        println!(
                                            "index: {msg} -> switching to staged full rebuild"
                                        );
                                    }
                                    full = true;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                    }
                    Err(Error::Schema(msg)) => {
                        drop(probe);
                        if opts.refresh_only {
                            return Err(Error::Schema(msg));
                        }
                        if opts.verbose {
                            println!("index: {msg} -> switching to staged full rebuild");
                        }
                        full = true;
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        let mut stage_guard: Option<StageCleanup> = None;
        let mut target_path: Option<PathBuf> = None;
        let mut target_page_size: Option<i64> = None;
        if full && fs_db {
            let tp = resolve_lenient(target_db);
            if let Some(parent) = tp.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
                if tp.exists()
                    && let Ok(pconn) = open_db_with_timeout(&tp, false, timeout_ms)
                    && let Ok(ps) = pconn.query_row("PRAGMA page_size", [], |r| r.get::<_, i64>(0))
                    && ps > 0
                {
                    target_page_size = Some(ps);
                }
                let name = tp
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let spath = tempfile::Builder::new()
                    .prefix(&format!(".{name}.rebuild-"))
                    .suffix(".tmp")
                    .tempfile_in(parent)?
                    .into_temp_path()
                    .keep()
                    .map_err(|e| Error::Io(e.error))?;
                stage_guard = Some(StageCleanup {
                    path: spath,
                    moved: false,
                });
                target_path = Some(tp);
            }
        }

        let existing_fs_db = fs_db && target_db.exists();
        let conn = if let Some(sg) = &stage_guard {
            let c = open_db_with_timeout(&sg.path, false, timeout_ms)?;
            if let Some(ps) = target_page_size {
                c.execute_batch(&format!("PRAGMA page_size={ps};"))?;
            }
            c.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
            c
        } else if existing_fs_db {
            let c = open_db_with_timeout(target_db, false, timeout_ms)?;
            let jm: String = c
                .query_row("PRAGMA journal_mode", [], |r| r.get(0))
                .unwrap_or_default();
            if jm.eq_ignore_ascii_case("wal") {
                c.execute_batch("PRAGMA synchronous=FULL;")?;
            }
            c
        } else {
            open_db_with_timeout(target_db, true, timeout_ms)?
        };

        let mut need_init = full;
        if !full {
            let meta = if opts.fts_only {
                let m = require_current_schema(&conn, None, false, true)?;
                if !m.is_empty() {
                    let existing_model = m.get("model_name").map(String::as_str).unwrap_or("");
                    if existing_model != FTS_ONLY_MODEL_NAME {
                        return Err(fts_only_downgrade_err(existing_model));
                    }
                }
                m
            } else {
                require_current_schema(&conn, sp, true, true)?
            };
            if meta.is_empty() {
                need_init = true;
            } else {
                let tables = table_names(&conn)?;
                if !tables.contains("files") || !tables.contains("embed_cache") {
                    need_init = true;
                }
            }
        }
        if need_init {
            if opts.fts_only {
                init_db_with_meta(
                    &conn,
                    FTS_ONLY_MODEL_NAME,
                    0,
                    "none",
                    full,
                    existing_fs_db && stage_guard.is_none(),
                )?;
            } else {
                init_db(
                    &conn,
                    sp.expect("model spec required for hybrid index"),
                    full,
                    existing_fs_db && stage_guard.is_none(),
                )?;
            }
        }

        let memory_file_rel = opts
            .cfg
            .memory_file
            .as_ref()
            .map(|m| chunking::rel_display(m, Some(display_root)));
        let mem_dir_rel = chunking::memory_dir_rel(opts.cfg, Some(display_root));

        let mut known: HashMap<String, (f64, i64)> = HashMap::new();
        {
            let mut stmt = conn.prepare("SELECT path, mtime, size FROM files")?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, f64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })?;
            for r in rows {
                let (p, mt, sz) = r?;
                known.insert(p, (mt, sz));
            }
        }
        let mut known_tiers: HashMap<String, HashSet<String>> = HashMap::new();
        if !full {
            let mut stmt = conn.prepare("SELECT DISTINCT path, tier FROM chunks")?;
            let rows =
                stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            for r in rows {
                let (p, t) = r?;
                known_tiers.entry(p).or_default().insert(t);
            }
        }

        let mut current_paths = HashSet::new();
        let mut todo: Vec<(PathBuf, String, f64, i64)> = Vec::new();
        for p in &file_list {
            let rp = chunking::rel_display(p, Some(display_root));
            let (mtime, size) = match file_mtime_size(p) {
                Ok(ms) => ms,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(Error::Io(e)),
            };
            current_paths.insert(rp.clone());
            let exp_tier =
                chunking::classify_tier(&rp, memory_file_rel.as_deref(), mem_dir_rel.as_deref());
            let tier_drifted = known_tiers
                .get(&rp)
                .is_some_and(|s| s.len() != 1 || !s.contains(exp_tier));
            if full || known.get(&rp) != Some(&(mtime, size)) || tier_drifted {
                todo.push((p.clone(), rp, mtime, size));
            }
        }

        let mut gone_candidates: Vec<String> = known
            .keys()
            .filter(|k| !current_paths.contains(*k))
            .cloned()
            .collect();
        gone_candidates.sort();
        let mut gone_paths = Vec::new();
        for gone in gone_candidates {
            let gp = if Path::new(&gone).is_absolute() {
                PathBuf::from(&gone)
            } else {
                display_root.join(&gone)
            };
            match std::fs::metadata(&gp) {
                Ok(_) => gone_paths.push(gone),
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
                {
                    gone_paths.push(gone);
                }
                Err(e) => eprintln!("index: warning: keeping unverifiable path ({gone}): {e}"),
            }
        }

        let mut prepared = Vec::with_capacity(todo.len());
        let mut miss_keys: Vec<String> = Vec::new();
        let mut miss_texts: HashMap<String, String> = HashMap::new();
        for (p, rp, mtime, size) in &todo {
            let tier =
                chunking::classify_tier(rp, memory_file_rel.as_deref(), mem_dir_rel.as_deref())
                    .to_string();
            let raw_chunks = chunking::chunk_file(p, chunk_limit)?;
            let mut chs = Vec::with_capacity(raw_chunks.len());
            for c in raw_chunks {
                let meta = chunking::format_chunk_meta(
                    rp,
                    &c.heading_path,
                    c.doc_date.as_deref(),
                    Some(&c.fm_meta),
                );
                let idx_txt = chunking::format_indexed_text(&meta, &c.text);
                let digest = sha256_hex(&idx_txt);
                let sl = c.start_line as i64;
                let el = if c.end_line > 0 {
                    c.end_line as i64
                } else {
                    sl
                };
                chs.push((
                    PreparedChunk {
                        heading: c.heading,
                        heading_path: c.heading_path,
                        doc_date: c.doc_date.unwrap_or_default(),
                        start_line: sl,
                        end_line: el,
                        tier: tier.clone(),
                        meta,
                        text: c.text,
                        digest,
                    },
                    idx_txt,
                ));
            }
            let mut old_rows = Vec::new();
            let mut old_vecs: HashMap<String, Vec<u8>> = HashMap::new();
            if !full {
                let mut stmt = conn.prepare(
                    "SELECT id, heading, heading_path, doc_date, start_line, end_line, tier, meta, text, embedding \
                     FROM chunks WHERE path=?",
                )?;
                let rows = stmt.query_map([rp.as_str()], |r| {
                    Ok((
                        OldRow {
                            id: r.get(0)?,
                            heading: r.get(1)?,
                            heading_path: r.get(2)?,
                            doc_date: r.get(3)?,
                            start_line: r.get(4)?,
                            end_line: r.get(5)?,
                            tier: r.get(6)?,
                            meta: r.get::<_, Option<String>>(7)?.unwrap_or_default(),
                            text: r.get(8)?,
                        },
                        r.get::<_, Vec<u8>>(9)?,
                    ))
                })?;
                for r in rows {
                    let (orow, blob) = r?;
                    let key = sha256_hex(&chunking::format_indexed_text(&orow.meta, &orow.text));
                    old_vecs.insert(key, blob);
                    old_rows.push(orow);
                }
            }
            for (c, idx_txt) in &chs {
                if !old_vecs.contains_key(&c.digest) && !miss_texts.contains_key(&c.digest) {
                    miss_keys.push(c.digest.clone());
                    miss_texts.insert(c.digest.clone(), idx_txt.clone());
                }
            }
            let chunks_only: Vec<PreparedChunk> = chs.into_iter().map(|(c, _)| c).collect();
            prepared.push((rp.clone(), *mtime, *size, chunks_only, old_vecs, old_rows));
        }

        let mut new_blobs: HashMap<String, Vec<u8>> = HashMap::new();
        if !miss_keys.is_empty() {
            if opts.fts_only {
                for k in &miss_keys {
                    new_blobs.insert(k.clone(), Vec::new());
                }
            } else {
                let sp = sp.expect("model spec required for hybrid index");
                let texts: Vec<String> = miss_keys.iter().map(|k| miss_texts[k].clone()).collect();
                let vecs = match opts.embed_fn {
                    Some(f) => f(&texts)?,
                    None => embeddings::embed_texts(&texts, Role::Passage, opts.cfg)?,
                };
                if vecs.len() != miss_keys.len() {
                    return Err(Error::invalid(format!(
                        "embed_fn returned {} vectors for {} chunks",
                        vecs.len(),
                        miss_keys.len()
                    )));
                }
                for (k, v) in miss_keys.iter().zip(vecs) {
                    let normed = embeddings::normalize_vector(&v);
                    if normed.len() != sp.dim {
                        return Err(Error::invalid(format!(
                            "Embedding dimension mismatch: expected {}, got {}",
                            sp.dim,
                            normed.len()
                        )));
                    }
                    new_blobs.insert(k.clone(), vec_to_blob(&normed));
                }
            }
        }

        let (mut n_new, mut n_reused) = (0usize, 0usize);
        if !gone_paths.is_empty() || !prepared.is_empty() {
            if opts.refresh_only {
                defer_checkpoints(&conn);
            }
            let mut fts_del: Vec<(i64, String, String)> = Vec::new();
            let mut del_ids: Vec<i64> = Vec::new();
            let mut updates: Vec<(String, String, String, i64, i64, String, i64)> = Vec::new();
            let mut inserts: Vec<(String, PreparedChunk, Vec<u8>)> = Vec::new();
            let mut file_rows: Vec<(String, f64, i64)> = Vec::new();
            let mut per_file: Vec<(String, usize, usize)> = Vec::new();

            for gone in &gone_paths {
                let mut stmt = conn.prepare("SELECT id, meta, text FROM chunks WHERE path=?")?;
                let rows = stmt.query_map([gone.as_str()], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                        r.get::<_, String>(2)?,
                    ))
                })?;
                for r in rows {
                    let (cid, m, tx) = r?;
                    fts_del.push((cid, m, tx));
                    del_ids.push(cid);
                }
            }
            for (rp, mtime, size, chs, old_vecs, old_rows) in prepared {
                let mut keep: HashMap<(String, String), VecDeque<OldRow>> = HashMap::new();
                for r in old_rows {
                    keep.entry((r.meta.clone(), r.text.clone()))
                        .or_default()
                        .push_back(r);
                }
                let f_new = chs
                    .iter()
                    .filter(|c| !old_vecs.contains_key(&c.digest))
                    .count();
                let f_reused = chs.len() - f_new;
                for c in chs {
                    if let Some(q) = keep.get_mut(&(c.meta.clone(), c.text.clone()))
                        && let Some(r) = q.pop_front()
                    {
                        if (
                            r.heading,
                            r.heading_path,
                            r.doc_date,
                            r.start_line,
                            r.end_line,
                            r.tier,
                        ) != (
                            c.heading.clone(),
                            c.heading_path.clone(),
                            c.doc_date.clone(),
                            c.start_line,
                            c.end_line,
                            c.tier.clone(),
                        ) {
                            updates.push((
                                c.heading,
                                c.heading_path,
                                c.doc_date,
                                c.start_line,
                                c.end_line,
                                c.tier,
                                r.id,
                            ));
                        }
                    } else {
                        let blob = old_vecs
                            .get(&c.digest)
                            .or_else(|| new_blobs.get(&c.digest))
                            .unwrap()
                            .clone();
                        inserts.push((rp.clone(), c, blob));
                    }
                }
                for rows in keep.into_values() {
                    for r in rows {
                        fts_del.push((r.id, r.meta, r.text));
                        del_ids.push(r.id);
                    }
                }
                file_rows.push((rp.clone(), mtime, size));
                per_file.push((rp, f_new, f_reused));
            }
            // Ascending FTS5 delete order before inserts avoids per-file segment flushes.
            fts_del.sort();

            conn.execute_batch("BEGIN;")?;
            let _tx_guard = RollbackGuard(&conn);
            {
                let mut s_ftsd = conn.prepare("INSERT INTO chunks_fts(chunks_fts, rowid, meta, text) VALUES('delete', ?, ?, ?)")?;
                let mut s_ftsw = conn.prepare("INSERT INTO chunks_fts_words(chunks_fts_words, rowid, meta, text) VALUES('delete', ?, ?, ?)")?;
                let mut s_nfkcd = conn.prepare("DELETE FROM chunks_nfkc WHERE chunk_id=?")?;
                for (cid, m, tx) in &fts_del {
                    s_ftsd.execute(params![cid, m, tx])?;
                    s_ftsw.execute(params![cid, m, tx])?;
                    s_nfkcd.execute(params![cid])?;
                }
                let mut s_del = conn.prepare("DELETE FROM chunks WHERE id=?")?;
                for cid in &del_ids {
                    s_del.execute(params![cid])?;
                }
                let mut s_fdel = conn.prepare("DELETE FROM files WHERE path=?")?;
                for gone in &gone_paths {
                    s_fdel.execute(params![gone])?;
                }
                let mut s_upd = conn.prepare(
                    "UPDATE chunks SET heading=?, heading_path=?, doc_date=?, start_line=?, end_line=?, tier=? WHERE id=?",
                )?;
                for (h, hp, dd, sl, el, tr, cid) in &updates {
                    s_upd.execute(params![h, hp, dd, sl, el, tr, cid])?;
                }
                let mut s_ins = conn.prepare(
                    "INSERT INTO chunks(path, heading, heading_path, doc_date, start_line, end_line, tier, meta, text, embedding) \
                     VALUES (?,?,?,?,?,?,?,?,?,?)",
                )?;
                let mut s_ftsi =
                    conn.prepare("INSERT INTO chunks_fts(rowid, meta, text) VALUES (?,?,?)")?;
                let mut s_ftswi =
                    conn.prepare("INSERT INTO chunks_fts_words(rowid, meta, text) VALUES (?,?,?)")?;
                let mut s_nfkci = conn.prepare(
                    "INSERT INTO chunks_nfkc(chunk_id, meta_fold, text_fold) VALUES (?,?,?)",
                )?;
                for (rp, c, blob) in &inserts {
                    s_ins.execute(params![
                        rp,
                        c.heading,
                        c.heading_path,
                        c.doc_date,
                        c.start_line,
                        c.end_line,
                        c.tier,
                        c.meta,
                        c.text,
                        blob
                    ])?;
                    let rid = conn.last_insert_rowid();
                    s_ftsi.execute(params![rid, c.meta, c.text])?;
                    s_ftswi.execute(params![rid, c.meta, c.text])?;
                    let (mf, tf) = (nfkc_diff_text(&c.meta), nfkc_diff_text(&c.text));
                    if !mf.is_empty() || !tf.is_empty() {
                        s_nfkci.execute(params![rid, mf, tf])?;
                    }
                }
                let mut s_file =
                    conn.prepare("INSERT OR REPLACE INTO files(path, mtime, size) VALUES (?,?,?)")?;
                for (rp, mtime, size) in &file_rows {
                    s_file.execute(params![rp, mtime, size])?;
                }
            }
            conn.execute_batch("COMMIT;")?;
            for (rp, f_new, f_reused) in &per_file {
                n_new += f_new;
                n_reused += f_reused;
                if opts.verbose && !full {
                    println!("  indexed: {rp} ({f_new} new / {f_reused} reused chunks)");
                }
            }
            if opts.verbose && !full {
                for gone in &gone_paths {
                    println!("  deleted: {gone}");
                }
            }
        }

        let total: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;

        if let (Some(sg), Some(tp)) = (stage_guard.as_mut(), target_path.as_ref()) {
            let target_exists = tp.exists();
            if target_exists && let Some(sp) = sp {
                let (mkey, legacy_mkey, exp) =
                    (cache_model_key(sp), legacy_cache_model_key(sp), sp.dim * 4);
                let _ = (|| -> Result<()> {
                    let old = open_db_with_timeout(tp, false, timeout_ms)?;
                    let old_tables = table_names(&old)?;
                    let mut old_meta = HashMap::new();
                    if old_tables.contains("index_meta") {
                        let mut st = old.prepare("SELECT key, value FROM index_meta")?;
                        for r in st.query_map([], |r| {
                            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                        })? {
                            let (k, v) = r?;
                            old_meta.insert(k, v);
                        }
                    }
                    let old_schema = old_meta.get("schema_version").map(String::as_str);
                    if old_tables.contains("embed_cache") {
                        let mut rows: Vec<(String, String, Vec<u8>, String)> = Vec::new();
                        let mut st = old.prepare("SELECT text_hash, embedding, updated_at FROM embed_cache WHERE model=?")?;
                        for r in st.query_map([mkey.as_str()], |r| {
                            Ok((
                                r.get::<_, String>(0)?,
                                r.get::<_, Vec<u8>>(1)?,
                                r.get::<_, String>(2)?,
                            ))
                        })? {
                            let (th, emb, upd) = r?;
                            if emb.len() == exp {
                                rows.push((mkey.clone(), th, emb, upd));
                            }
                        }
                        if can_migrate_legacy_cache(old_schema, sp) {
                            for r in st.query_map([legacy_mkey.as_str()], |r| {
                                Ok((
                                    r.get::<_, String>(0)?,
                                    r.get::<_, Vec<u8>>(1)?,
                                    r.get::<_, String>(2)?,
                                ))
                            })? {
                                let (th, emb, upd) = r?;
                                if emb.len() == exp {
                                    rows.push((mkey.clone(), th, emb, upd));
                                }
                            }
                        }
                        if !rows.is_empty() {
                            conn.execute_batch("BEGIN;")?;
                            let _g = RollbackGuard(&conn);
                            let mut ins = conn.prepare(
                                "INSERT OR IGNORE INTO embed_cache(model, text_hash, embedding, updated_at) VALUES (?,?,?,?)",
                            )?;
                            for (m, th, emb, upd) in &rows {
                                ins.execute(params![m, th, emb, upd])?;
                            }
                            drop(ins);
                            conn.execute_batch("COMMIT;")?;
                        }
                    }
                    Ok(())
                })();
            }
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA journal_mode=DELETE;")?;
            if target_exists {
                let publish_res = (|| -> Result<()> {
                    let mut dst = open_db_with_timeout(tp, false, timeout_ms)?;
                    backup_with_deadline(&conn, &mut dst)?;
                    Ok(())
                })();
                match publish_res {
                    Ok(()) => drop(conn),
                    Err(Error::Sqlite(e)) if is_corrupt_db_error(&e) => {
                        drop(conn);
                        quarantine_and_replace(&sg.path, tp)?;
                        sg.moved = true;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                drop(conn);
                align_permissions(&sg.path, tp);
                std::fs::rename(&sg.path, tp)?;
                sg.moved = true;
            }
        } else {
            if !opts.refresh_only {
                checkpoint_wal(&conn);
            }
            drop(conn);
        }

        let (model, model_key, dim) = if opts.fts_only {
            (
                FTS_ONLY_MODEL_NAME.to_string(),
                FTS_ONLY_MODEL_NAME.to_string(),
                0,
            )
        } else {
            let sp = sp.expect("model spec required for hybrid index");
            (sp.name.clone(), sp.key.clone(), sp.dim)
        };
        if opts.verbose {
            let model_info = if opts.fts_only {
                format!("model={FTS_ONLY_MODEL_NAME}")
            } else {
                format!("model={model_key} ({dim}d)")
            };
            if todo.is_empty() && gone_paths.is_empty() {
                println!(
                    "index: up to date ({} files, {model_info})",
                    current_paths.len()
                );
            } else if todo.is_empty() {
                println!(
                    "index: deleted {} file(s) (no modified files). {total} chunks total ({model_info})",
                    gone_paths.len()
                );
            } else {
                let dn = if gone_paths.is_empty() {
                    String::new()
                } else {
                    format!(", deleted {} file(s)", gone_paths.len())
                };
                println!(
                    "index: indexed {} file(s){dn}, {n_new} new / {n_reused} reused chunks. {total} chunks total ({model_info})",
                    todo.len()
                );
            }
        }
        Ok(IndexSummary {
            model,
            model_key,
            dim,
            files_total: current_paths.len(),
            files_indexed: todo.len(),
            files_deleted: gone_paths.len(),
            new_chunks: n_new,
            reused_chunks: n_reused,
            total_chunks: total,
        })
    };

    if is_fs_db(target_db) {
        with_file_lock(target_db, true, |_| run())
    } else {
        run()
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Staleness {
    pub indexed_files: usize,
    pub stale_files: Vec<String>,
    pub deleted_files: Vec<String>,
}

impl Staleness {
    pub fn is_stale(&self) -> bool {
        !self.stale_files.is_empty() || !self.deleted_files.is_empty()
    }
}

pub fn inspect_staleness(conn: &Connection, cfg: &AppConfig) -> Result<Staleness> {
    let files = chunking::target_files_checked(cfg)?;
    inspect_staleness_for(conn, cfg, &files)
}

pub fn inspect_staleness_for(
    conn: &Connection,
    cfg: &AppConfig,
    files: &[PathBuf],
) -> Result<Staleness> {
    let display_root = &cfg.root;
    let memory_file_rel = cfg
        .memory_file
        .as_ref()
        .map(|m| chunking::rel_display(m, Some(display_root)));
    let mem_dir_rel = chunking::memory_dir_rel(cfg, Some(display_root));

    let mut known: HashMap<String, (f64, i64)> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT path, mtime, size FROM files")?;
        for r in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, f64>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })? {
            let (p, mt, sz) = r?;
            known.insert(p, (mt, sz));
        }
    }
    let mut known_tiers: HashMap<String, HashSet<String>> = HashMap::new();
    {
        let mut stmt = conn.prepare("SELECT DISTINCT path, tier FROM chunks")?;
        for r in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (p, t) = r?;
            known_tiers.entry(p).or_default().insert(t);
        }
    }

    let mut cur_paths = HashSet::new();
    let mut stale_files = Vec::new();
    for p in files {
        let rp = chunking::rel_display(p, Some(display_root));
        let (mtime, size) = match file_mtime_size(p) {
            Ok(ms) => ms,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(Error::Io(e)),
        };
        cur_paths.insert(rp.clone());
        let exp_tier =
            chunking::classify_tier(&rp, memory_file_rel.as_deref(), mem_dir_rel.as_deref());
        let tier_drifted = known_tiers
            .get(&rp)
            .is_some_and(|s| s.len() != 1 || !s.contains(exp_tier));
        if known.get(&rp) != Some(&(mtime, size)) || tier_drifted {
            stale_files.push(rp);
        }
    }
    let deleted_files: Vec<String> = known
        .keys()
        .filter(|k| !cur_paths.contains(*k))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    Ok(Staleness {
        indexed_files: known.len(),
        stale_files,
        deleted_files,
    })
}

/// JSON payload with the same keys as Python `inspect_index_status`
/// (`exists`, `path`, `size_bytes`, `schema_version`, `model_name`, `dim`, `pooling`, `indexed_files`, `chunks`,
/// `embed_cache`, `stale_files`, `deleted_files`, `fts_ok`, `fts_skip_reason`, `over_chunk_limit`).
pub fn inspect_index_status(cfg: &AppConfig, files: &[PathBuf], check_fts: bool) -> Result<Value> {
    let spec = cfg.model_spec()?;
    inspect_index_status_with_spec(
        cfg,
        &cfg.db_path(),
        files,
        &spec,
        check_fts,
        MAX_RECOMMENDED_CHUNKS,
    )
}

pub fn inspect_index_status_with_spec(
    cfg: &AppConfig,
    db_path: &Path,
    files: &[PathBuf],
    spec: &ModelSpec,
    check_fts: bool,
    max_recommended_chunks: i64,
) -> Result<Value> {
    if !db_path.exists() {
        return Ok(json!({"exists": false, "path": db_path.to_string_lossy()}));
    }
    let conn = open_db(db_path, false)?;
    let (meta, staleness, n_chunks, n_cache) = read_snapshot(&conn, || {
        let meta = require_current_schema(&conn, Some(spec), false, false)?;
        if meta.get("model_name").map(String::as_str) != Some(FTS_ONLY_MODEL_NAME) {
            require_current_schema(&conn, Some(spec), true, false)?;
        }
        let st = inspect_staleness_for(&conn, cfg, files)?;
        let nc: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0))?;
        let ncache: i64 = if has_table(&conn, "embed_cache")? {
            conn.query_row("SELECT COUNT(*) FROM embed_cache", [], |r| r.get(0))?
        } else {
            0
        };
        Ok((meta, st, nc, ncache))
    })?;
    let mut fts_ok: Option<bool> = None;
    let mut fts_skip: Option<&'static str> = None;
    if check_fts {
        let chk = conn
            .execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES('integrity-check', 1)", [])
            .and_then(|_| conn.execute("INSERT INTO chunks_fts_words(chunks_fts_words, rank) VALUES('integrity-check', 1)", []));
        match chk {
            Ok(_) => fts_ok = Some(true),
            Err(e) if is_write_contention(&e) => {
                fts_skip = Some(if is_readonly_error(&e) {
                    "readonly"
                } else {
                    "locked"
                });
            }
            Err(_) => fts_ok = Some(false),
        }
    }
    let size_bytes = std::fs::metadata(db_path)?.len();
    Ok(json!({
        "exists": true,
        "path": db_path.to_string_lossy(),
        "size_bytes": size_bytes,
        "schema_version": meta.get("schema_version").and_then(|s| s.parse::<i64>().ok()).unwrap_or(0),
        "model_name": meta.get("model_name").map(String::as_str).unwrap_or(""),
        "dim": meta.get("dim").and_then(|s| s.parse::<i64>().ok()).unwrap_or(0),
        "pooling": meta.get("pooling").map(String::as_str).unwrap_or("mean"),
        "indexed_files": staleness.indexed_files,
        "chunks": n_chunks,
        "embed_cache": n_cache,
        "stale_files": staleness.stale_files,
        "deleted_files": staleness.deleted_files,
        "fts_ok": fts_ok,
        "fts_skip_reason": fts_skip,
        "over_chunk_limit": n_chunks > max_recommended_chunks,
    }))
}

/// `Note: index (index.db) is behind the corpus (N modified / M deleted). Run `mboost index` to update.`
pub fn format_staleness_notice(db_path: &Path, st: &Staleness) -> Option<String> {
    if !st.is_stale() {
        return None;
    }
    let name = db_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "index.db".into());
    Some(format!(
        "Note: index ({name}) is behind the corpus ({} modified / {} deleted). Run `mboost index` to update.",
        st.stale_files.len(),
        st.deleted_files.len()
    ))
}
