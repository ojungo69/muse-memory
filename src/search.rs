//! Contract stub (implemented by `core-search`). Mirrors Python `mboost/search.py` v0.3.0.
use std::collections::BTreeSet;

use chrono::NaiveDate;
use rusqlite::Connection;
use serde_json::Value;

use crate::config::AppConfig;
use crate::embeddings::EmbedFn;
use crate::error::Result;

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub limit: usize,
    pub fts_only: bool,
    pub since: Option<String>,
    pub until: Option<String>,
    pub path_filter: Option<String>,
    pub tiers: Vec<String>,
    pub max_per_file: Option<usize>,
    pub recency: bool,
    pub recency_today: Option<NaiveDate>,
    pub tier_boost: bool,
    pub explain: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            limit: 5,
            fts_only: false,
            since: None,
            until: None,
            path_filter: None,
            tiers: vec![],
            max_per_file: None,
            recency: true,
            recency_today: None,
            tier_boost: true,
            explain: false,
        }
    }
}

/// `YYYY-MM-DD` validation (Err(`Error::Invalid`) otherwise); empty -> `None`.
pub fn norm_date(v: &str) -> Result<Option<String>> {
    todo!()
}
/// Comma-split, lower-cased, validated against `config::VALID_TIERS`.
pub fn norm_tiers(tiers: &[String]) -> Result<Option<BTreeSet<String>>> {
    todo!()
}
/// Result rows are JSON objects with Python-identical keys:
/// `path, heading, heading_path, doc_date, start_line, end_line, tier, citation, text, score` (+ `explain` object).
pub fn hybrid_search(
    conn: &Connection,
    query: &str,
    opts: &SearchOptions,
    cfg: &AppConfig,
    embed_fn: Option<EmbedFn>,
) -> Result<Vec<Value>> {
    todo!()
}
