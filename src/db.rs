//! Contract stub (implemented by `core-search`). Mirrors Python `mboost/db.py` v0.3.0; SQLite schema v5 must stay
//! byte-compatible with existing `index.db` files created by the Python release.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rusqlite::Connection;
use serde::Serialize;
use serde_json::Value;

use crate::config::{AppConfig, ModelSpec};
use crate::embeddings::EmbedFn;
use crate::error::Result;

pub const BUSY_TIMEOUT_MS: u64 = 10_000;

/// Open `path` with `busy_timeout`; `write == true` also sets WAL + synchronous=NORMAL.
pub fn open_db(path: &Path, write: bool) -> Result<Connection> {
    todo!()
}
/// Leave WAL checkpointing to the explicit `index` run (interactive connections).
pub fn defer_checkpoints(conn: &Connection) {
    todo!()
}
/// Run `f` inside a pinned deferred read transaction (no-op wrapper when a transaction is already open).
pub fn read_snapshot<T>(conn: &Connection, f: impl FnOnce() -> Result<T>) -> Result<T> {
    todo!()
}
/// Err(`Error::Schema`) on schema/model/dim/pooling mismatch. Returns `index_meta` key/values.
pub fn require_current_schema(
    conn: &Connection,
    spec: Option<&ModelSpec>,
    check_model: bool,
    allow_empty: bool,
) -> Result<HashMap<String, String>> {
    todo!()
}

pub struct IndexOptions<'a> {
    pub cfg: &'a AppConfig,
    pub full: bool,
    pub verbose: bool,
    /// Incremental refresh only; never turns into a rebuild (schema/model mismatch is returned as `Error::Schema`).
    pub refresh_only: bool,
    /// Test/offline injection point; `None` uses the local ONNX embedder.
    pub embed_fn: Option<EmbedFn<'a>>,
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

pub fn index_files(opts: &IndexOptions) -> Result<IndexSummary> {
    todo!()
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
    todo!()
}

/// JSON payload with the same keys as Python `inspect_index_status`
/// (`exists`, `path`, `size_bytes`, `schema_version`, `model_name`, `dim`, `pooling`, `indexed_files`, `chunks`,
/// `embed_cache`, `stale_files`, `deleted_files`, `fts_ok`, `fts_skip_reason`, `over_chunk_limit`).
pub fn inspect_index_status(cfg: &AppConfig, files: &[PathBuf], check_fts: bool) -> Result<Value> {
    todo!()
}

/// `Note: index (index.db) is behind the corpus (N modified / M deleted). Run `mboost index` to update.`
pub fn format_staleness_notice(db_path: &Path, st: &Staleness) -> Option<String> {
    todo!()
}

/// Returns `(normalized_vector, cache_hit)`. Persists a miss when `persist` and no transaction is open.
pub fn get_cached_query_embedding(
    conn: &Connection,
    query: &str,
    cfg: &AppConfig,
    embed_fn: Option<EmbedFn>,
    persist: bool,
) -> Result<(Vec<f32>, bool)> {
    todo!()
}
pub fn store_cached_query_embedding(conn: &Connection, query: &str, normed: &[f32], spec: &ModelSpec) -> Result<bool> {
    todo!()
}
