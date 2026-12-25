//! Zero-dependency stdio MCP (Model Context Protocol) JSON-RPC 2.0 server for `muse-memory`.
//!
//! 100% compatible with Python `mboost/mcp_server.py` v0.3.0 plus v1.0.0/v1.1.0 additions:
//! - Default-on secret redaction (`redact: true`) in `memory_search`, `memory_get`, and `memory_graph`.
//! - `memory_doctor` tool exposing the 6-category read-only memory health audit.
//! - `memory_graph` tool exposing the read-only Markdown memory graph (links, wikilinks, citations, mentions).

use std::collections::HashSet;
use std::io::{self, BufRead, Write};

use serde_json::{Map, Value, json};

use crate::ack;
use crate::config::{AppConfig, VALID_TIERS};
use crate::db::{self, IndexOptions};
use crate::doctor::{self, DoctorOptions};
use crate::embeddings::EmbedFn;
use crate::error::{Error, Result};
use crate::graph::{self, GraphOptions};
use crate::lint::{self, LintOptions};
use crate::redact;
use crate::retrieve::{self, DEFAULT_MAX_CHARS, GetOptions};
use crate::search::{self, SearchOptions};

pub const SUPPORTED_PROTOCOL_VERSIONS: [&str; 4] =
    ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
pub const LATEST_PROTOCOL_VERSION: &str = SUPPORTED_PROTOCOL_VERSIONS[0];

fn read_only_annotations() -> Value {
    json!({
        "readOnlyHint": true,
        "destructiveHint": false,
        "idempotentHint": true,
        "openWorldHint": false,
    })
}

/// JSON schemas for all 6 read-only MCP tools.
pub fn tool_definitions() -> Vec<Value> {
    let ann = read_only_annotations();
    let tiers: Vec<&str> = VALID_TIERS.to_vec();
    vec![
        json!({
            "name": "memory_search",
            "title": "Search Muse Memory",
            "description": "Read-only offline multilingual hybrid search (dual FTS5 + local ONNX embeddings) over Muse Markdown memories (MEMORY.md, memory/bank/, memory/people/, daily logs). Returns ranked chunks with citations (`path#Lstart-Lend`) for follow-up via `memory_get`. Secret redaction is enabled by default.",
            "annotations": ann,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in any language (Japanese, English, etc.)."},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                    "fts_only": {"type": "boolean", "default": false, "description": "Lexical-only search without loading ONNX."},
                    "since": {"type": "string", "description": "Lower bound date filter (YYYY-MM-DD)."},
                    "until": {"type": "string", "description": "Upper bound date filter (YYYY-MM-DD)."},
                    "path": {"type": "string", "description": "Case-insensitive relative path substring filter (e.g. 'people/')."},
                    "tier": {
                        "oneOf": [
                            {"type": "string", "enum": tiers},
                            {"type": "array", "items": {"type": "string", "enum": tiers}},
                        ],
                        "description": "Filter by memory tier: evergreen, bank, entity, daily, other.",
                    },
                    "max_per_file": {"type": "integer", "minimum": 1, "description": "Cap results returned per file."},
                    "recency": {"type": "boolean", "default": true, "description": "Apply gentle recency decay to daily logs."},
                    "tier_boost": {"type": "boolean", "default": true, "description": "Apply gentle priority boost to curated tiers."},
                    "explain": {"type": "boolean", "default": false, "description": "Include per-result score breakdown."},
                    "refresh": {"type": "boolean", "default": true, "description": "Auto-refresh stale files incrementally before searching, and initialize a missing local index on first search (offline fts-only when fts_only is true, hybrid otherwise)."},
                    "redact": {"type": "boolean", "default": true, "description": "Redact detected secrets in returned snippets (default: true)."},
                },
                "required": ["query"],
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "memory_get",
            "title": "Read Muse Memory Section",
            "description": "Strictly read-only retrieval of an exact citation (`path#Lstart-Lend` or `path:line`), line range, surrounding context window, or full Markdown heading section from the memory corpus. Secret redaction is enabled by default.",
            "annotations": ann,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Corpus-relative path or citation (e.g. 'memory/2026-11-25.md#L10-L25')."},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                    "context": {"type": "integer", "minimum": 0, "default": 0, "description": "Extra lines before and after range."},
                    "section": {"type": "boolean", "default": false, "description": "Return the enclosing Markdown heading section."},
                    "heading": {"type": "string", "description": "Extract a specific Markdown heading section by title or heading path."},
                    "max_chars": {"type": "integer", "minimum": 100, "default": DEFAULT_MAX_CHARS},
                    "redact": {"type": "boolean", "default": true, "description": "Redact detected secrets in returned text (default: true)."},
                },
                "required": ["target"],
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "memory_lint",
            "title": "Audit Memory Freshness & Health",
            "description": "Read-only freshness lint (`⏳ OPEN` / `✅ DONE`, optional bilingual heuristics) and Muse memory health diagnostics (MEMORY.md context budget and consolidation lag).",
            "annotations": ann,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "today": {"type": "string", "description": "Override calendar date (YYYY-MM-DD)."},
                    "only_action": {"type": "boolean", "default": false},
                    "only_open": {"type": "boolean", "default": false},
                    "heuristics": {"type": "boolean", "default": false},
                    "no_ack": {"type": "boolean", "default": false},
                    "include_bank": {"type": "boolean", "default": false, "description": "Include memory/bank/ in lint scan."},
                },
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "memory_status",
            "title": "Inspect Memory Index & Health Status",
            "description": "Inspect corpus file counts, SQLite index freshness, optional FTS5 integrity, ONNX model cache status, lint-ack counts, and Muse context-budget / consolidation health.",
            "annotations": ann,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "check_fts": {"type": "boolean", "default": false},
                },
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "memory_doctor",
            "title": "Run 6-Category Memory Health Doctor",
            "description": "Read-only 6-category memory health audit covering context budget & entry bloat, consolidation lag, safety leak / rule drift, secret exposure, broken links, and duplicates & dormant notes.",
            "annotations": ann,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "today": {"type": "string", "description": "Override calendar date (YYYY-MM-DD)."},
                    "include_bank": {"type": "boolean", "default": false, "description": "Include memory/bank/ in bloat, duplicate, and dormant checks."},
                    "similarity_threshold": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0, "default": 0.92},
                    "dormant_days": {"type": "integer", "minimum": 1, "default": 45},
                    "max_entry_chars": {"type": "integer", "minimum": 1, "default": 300},
                    "use_index": {"type": "boolean", "default": true, "description": "Use cached embeddings from index.db for cross-language semantic duplicate detection when available."},
                },
                "additionalProperties": false,
            },
        }),
        json!({
            "name": "memory_graph",
            "title": "Inspect Markdown Memory Graph",
            "description": "Strictly read-only relationship graph over Muse Markdown memories (links, wikilinks, line citations, and entity title/alias mentions). Supports focusing a note with 1–2 hop BFS neighborhood and optional Mermaid output. Secret redaction is enabled by default.",
            "annotations": ann,
            "inputSchema": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "Optional note query (relative path, stem, title, or alias) to focus."},
                    "depth": {"type": "integer", "minimum": 1, "maximum": 2, "default": 1},
                    "include_mentions": {"type": "boolean", "default": true, "description": "Infer mention edges from entity-tier note titles and aliases."},
                    "mermaid": {"type": "boolean", "default": false, "description": "Include Mermaid flowchart LR syntax in the response."},
                    "redact": {"type": "boolean", "default": true, "description": "Redact detected secrets in returned edge snippets (default: true)."},
                },
                "additionalProperties": false,
            },
        }),
    ]
}

fn jsonrpc_result(req_id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": req_id, "result": result})
}

fn jsonrpc_error(req_id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message.into()},
    })
}

fn is_valid_jsonrpc_id(val: &Value) -> bool {
    val.is_null() || val.is_string() || val.is_i64() || val.is_u64()
}

fn tool_ok(payload: Value) -> Result<Value> {
    let text = serde_json::to_string_pretty(&payload)?;
    Ok(json!({
        "content": [{"type": "text", "text": text}],
        "structuredContent": payload,
        "isError": false,
    }))
}

fn tool_error(message: impl Into<String>) -> Value {
    json!({
        "content": [{"type": "text", "text": message.into()}],
        "isError": true,
    })
}

fn validate_keys(args: &Map<String, Value>, allowed: &[&str]) -> Result<()> {
    let allow: HashSet<&str> = allowed.iter().copied().collect();
    let mut extra: Vec<&str> = args
        .keys()
        .map(String::as_str)
        .filter(|k| !allow.contains(k))
        .collect();
    extra.sort_unstable();
    if !extra.is_empty() {
        return Err(Error::invalid(format!(
            "Unexpected parameter(s): {}",
            extra.join(", ")
        )));
    }
    Ok(())
}

fn as_opt_str(args: &Map<String, Value>, name: &str) -> Result<Option<String>> {
    match args.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        _ => Err(Error::invalid(format!(
            "Parameter '{name}' must be a string"
        ))),
    }
}

fn as_bool(args: &Map<String, Value>, name: &str, default: bool) -> Result<bool> {
    match args.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err(Error::invalid(format!(
            "Parameter '{name}' must be a boolean"
        ))),
    }
}

fn as_opt_int(
    args: &Map<String, Value>,
    name: &str,
    default: Option<i64>,
    min_val: Option<i64>,
    max_val: Option<i64>,
) -> Result<Option<i64>> {
    let v = match args.get(name) {
        None | Some(Value::Null) => return Ok(default),
        Some(val) => val
            .as_i64()
            .ok_or_else(|| Error::invalid(format!("Parameter '{name}' must be an integer")))?,
    };
    if let Some(lo) = min_val
        && v < lo
    {
        return Err(Error::invalid(format!(
            "Parameter '{name}' must be >= {lo}"
        )));
    }
    if let Some(hi) = max_val
        && v > hi
    {
        return Err(Error::invalid(format!(
            "Parameter '{name}' must be <= {hi}"
        )));
    }
    Ok(Some(v))
}

fn as_opt_f64(
    args: &Map<String, Value>,
    name: &str,
    default: f64,
    min_exclusive: f64,
    max_inclusive: f64,
) -> Result<f64> {
    let v = match args.get(name) {
        None | Some(Value::Null) => return Ok(default),
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|f| f.is_finite())
            .ok_or_else(|| Error::invalid(format!("Parameter '{name}' must be a finite number")))?,
        _ => {
            return Err(Error::invalid(format!(
                "Parameter '{name}' must be a number"
            )));
        }
    };
    if v <= min_exclusive || v > max_inclusive {
        return Err(Error::invalid(format!(
            "Parameter '{name}' must be in ({min_exclusive}, {max_inclusive}]"
        )));
    }
    Ok(v)
}

fn parse_opt_today(args: &Map<String, Value>) -> Result<Option<chrono::NaiveDate>> {
    match as_opt_str(args, "today")? {
        None => Ok(None),
        Some(raw) => ack::parse_iso_date(&raw).map(Some).ok_or_else(|| {
            Error::invalid(format!("Invalid 'today' date (expected YYYY-MM-DD): {raw}"))
        }),
    }
}

/// Read-only stdio MCP server bound to a resolved [`AppConfig`].
pub struct McpServer<'a> {
    cfg: &'a AppConfig,
    embed_fn: Option<EmbedFn<'a>>,
}

impl<'a> McpServer<'a> {
    pub fn new(cfg: &'a AppConfig) -> Self {
        McpServer {
            cfg,
            embed_fn: None,
        }
    }

    /// Inject a custom embedding callback (for offline tests without ONNX downloads).
    pub fn with_embed_fn(mut self, embed_fn: EmbedFn<'a>) -> Self {
        self.embed_fn = Some(embed_fn);
        self
    }

    fn call_memory_search(&self, args: &Map<String, Value>) -> Result<Value> {
        validate_keys(
            args,
            &[
                "query",
                "limit",
                "fts_only",
                "since",
                "until",
                "path",
                "tier",
                "max_per_file",
                "recency",
                "tier_boost",
                "explain",
                "refresh",
                "redact",
            ],
        )?;
        let query = match args.get("query") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            _ => {
                return Err(Error::invalid(
                    "Parameter 'query' must be a non-empty string",
                ));
            }
        };
        let limit = as_opt_int(args, "limit", Some(5), Some(1), Some(50))?.unwrap_or(5) as usize;
        let fts_only = as_bool(args, "fts_only", false)?;
        let since = as_opt_str(args, "since")?;
        let until = as_opt_str(args, "until")?;
        let path_filter = as_opt_str(args, "path")?;
        let tiers: Vec<String> = match args.get("tier") {
            None | Some(Value::Null) => vec![],
            Some(Value::String(s)) => s
                .split(',')
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect(),
            Some(Value::Array(arr)) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item.as_str().ok_or_else(|| {
                        Error::invalid("Parameter 'tier' must be a string or list of strings")
                    })?;
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        out.push(trimmed.to_string());
                    }
                }
                out
            }
            _ => {
                return Err(Error::invalid(
                    "Parameter 'tier' must be a string or list of strings",
                ));
            }
        };
        let max_per_file =
            as_opt_int(args, "max_per_file", None, Some(1), None)?.map(|v| v as usize);
        let recency = as_bool(args, "recency", true)?;
        let tier_boost = as_bool(args, "tier_boost", true)?;
        let explain = as_bool(args, "explain", false)?;
        let refresh = as_bool(args, "refresh", true)?;
        let redact_enabled = as_bool(args, "redact", true)?;

        // Validate dates and tiers up front before opening the DB or refreshing.
        if let Some(ref s) = since {
            search::norm_date(s)?;
        }
        if let Some(ref u) = until {
            search::norm_date(u)?;
        }
        search::norm_tiers(&tiers)?;

        let db_path = self.cfg.db_path();
        let mut refreshed = false;
        let mut stale_notice = None;
        if !db_path.exists() {
            if !refresh {
                return Err(Error::NotFound(format!(
                    "Index not found ({}). Run `mboost index` or call `memory_search` with `refresh: true` to initialize it.",
                    db_path.display()
                )));
            }
            if !self.cfg.root.is_dir() {
                return Err(Error::NotFound(format!(
                    "Corpus root not found ({}).",
                    self.cfg.root.display()
                )));
            }
            db::index_files(&IndexOptions {
                cfg: self.cfg,
                full: false,
                verbose: false,
                refresh_only: false,
                fts_only,
                embed_fn: self.embed_fn,
            })?;
            refreshed = true;
        }

        let spec = self.cfg.model_spec()?;
        let mut conn = db::open_db(&db_path, false)?;
        db::defer_checkpoints(&conn);

        if !refreshed {
            let (is_stale, is_fts_only_db, notice) = db::read_snapshot(&conn, || {
                let meta = db::require_current_schema(&conn, Some(&spec), !fts_only, false)?;
                let fts_db =
                    meta.get("model_name").map(String::as_str) == Some(db::FTS_ONLY_MODEL_NAME);
                let st = db::inspect_staleness(&conn, self.cfg)?;
                let notice = db::format_staleness_notice(&db_path, &st);
                Ok((st.is_stale(), fts_db, notice))
            })?;
            stale_notice = notice;

            if is_stale && refresh && (!fts_only || is_fts_only_db) {
                drop(conn);
                db::index_files(&IndexOptions {
                    cfg: self.cfg,
                    full: false,
                    verbose: false,
                    refresh_only: true,
                    fts_only: fts_only && is_fts_only_db,
                    embed_fn: self.embed_fn,
                })?;
                refreshed = true;
                stale_notice = None;
                conn = db::open_db(&db_path, false)?;
                db::defer_checkpoints(&conn);
            }
        }

        let opts = SearchOptions {
            limit,
            fts_only,
            since,
            until,
            path_filter,
            tiers,
            max_per_file,
            recency,
            recency_today: None,
            tier_boost,
            explain,
        };
        let mut results = search::hybrid_search(&conn, &query, &opts, self.cfg, self.embed_fn)?;

        let mut redacted_count = 0usize;
        if redact_enabled {
            for item in &mut results {
                if let Some(obj) = item.as_object_mut() {
                    redacted_count +=
                        redact::redact_json_fields(obj, &["text", "heading", "heading_path"]);
                }
            }
        }

        let mut payload = Map::new();
        payload.insert("query".into(), Value::String(query));
        payload.insert("count".into(), json!(results.len()));
        payload.insert("refreshed".into(), Value::Bool(refreshed));
        payload.insert("results".into(), Value::Array(results));
        if let Some(notice) = stale_notice {
            payload.insert("stale_notice".into(), Value::String(notice));
        }
        if redacted_count > 0 {
            payload.insert("redacted_count".into(), json!(redacted_count));
        }
        Ok(Value::Object(payload))
    }

    fn call_memory_get(&self, args: &Map<String, Value>) -> Result<Value> {
        validate_keys(
            args,
            &[
                "target",
                "start_line",
                "end_line",
                "context",
                "section",
                "heading",
                "max_chars",
                "redact",
            ],
        )?;
        let target = match args.get("target") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            _ => {
                return Err(Error::invalid(
                    "Parameter 'target' must be a non-empty string",
                ));
            }
        };
        let start_line = as_opt_int(args, "start_line", None, Some(1), None)?.map(|v| v as usize);
        let end_line = as_opt_int(args, "end_line", None, Some(1), None)?.map(|v| v as usize);
        let context = as_opt_int(args, "context", Some(0), Some(0), None)?.unwrap_or(0) as usize;
        let section = as_bool(args, "section", false)?;
        let heading = as_opt_str(args, "heading")?;
        let max_chars = as_opt_int(
            args,
            "max_chars",
            Some(DEFAULT_MAX_CHARS as i64),
            Some(100),
            None,
        )?
        .unwrap_or(DEFAULT_MAX_CHARS as i64) as usize;
        let redact_enabled = as_bool(args, "redact", true)?;

        let mut res = retrieve::get_memory(
            &target,
            self.cfg,
            &GetOptions {
                start_line,
                end_line,
                context,
                section,
                heading: heading.as_deref(),
                max_chars,
            },
        )?;

        let mut redacted_count = 0usize;
        if redact_enabled {
            for slot in [&mut res.text, &mut res.heading, &mut res.heading_path] {
                let (clean, n) = redact::redact_text(slot);
                if n > 0 {
                    redacted_count += n;
                    *slot = clean;
                }
            }
            redacted_count += redact::redact_json_value(&mut res.frontmatter);
        }
        let mut val = serde_json::to_value(&res)?;
        if redacted_count > 0
            && let Some(obj) = val.as_object_mut()
        {
            obj.insert("redacted_count".into(), json!(redacted_count));
        }
        Ok(val)
    }

    fn call_memory_lint(&self, args: &Map<String, Value>) -> Result<Value> {
        validate_keys(
            args,
            &[
                "today",
                "only_action",
                "only_open",
                "heuristics",
                "no_ack",
                "include_bank",
            ],
        )?;
        let today = parse_opt_today(args)?;
        let only_action = as_bool(args, "only_action", false)?;
        let only_open = as_bool(args, "only_open", false)?;
        let heuristics = as_bool(args, "heuristics", false)?;
        let no_ack = as_bool(args, "no_ack", false)?;
        let include_bank = as_bool(args, "include_bank", false)?;

        let ack_file = self.cfg.lint_ack_file();
        let data = lint::collect_lint(&LintOptions {
            cfg: Some(self.cfg),
            today,
            files: None,
            root: None,
            ack_file: if no_ack { None } else { Some(&ack_file) },
            no_ack,
            heuristics,
            only_open,
            include_bank,
        })?;
        let rendered = lint::render_lint_json(&data, only_action, only_open)?;
        Ok(serde_json::from_str(&rendered)?)
    }

    fn call_memory_status(&self, args: &Map<String, Value>) -> Result<Value> {
        validate_keys(args, &["check_fts"])?;
        let check_fts = as_bool(args, "check_fts", false)?;
        lint::collect_status(self.cfg, check_fts, None)
    }

    fn call_memory_doctor(&self, args: &Map<String, Value>) -> Result<Value> {
        validate_keys(
            args,
            &[
                "today",
                "include_bank",
                "similarity_threshold",
                "dormant_days",
                "max_entry_chars",
                "use_index",
            ],
        )?;
        let today = parse_opt_today(args)?;
        let include_bank = as_bool(args, "include_bank", false)?;
        let similarity_threshold = as_opt_f64(args, "similarity_threshold", 0.92, 0.0, 1.0)?;
        let dormant_days = as_opt_int(args, "dormant_days", Some(45), Some(1), None)?.unwrap_or(45);
        let max_entry_chars =
            as_opt_int(args, "max_entry_chars", Some(300), Some(1), None)?.unwrap_or(300) as usize;
        let use_index = as_bool(args, "use_index", true)?;

        let report = doctor::run_doctor(
            self.cfg,
            &DoctorOptions {
                today,
                include_bank,
                similarity_threshold,
                dormant_days,
                max_entry_chars,
                use_index,
            },
        )?;
        Ok(serde_json::to_value(&report)?)
    }

    fn call_memory_graph(&self, args: &Map<String, Value>) -> Result<Value> {
        validate_keys(
            args,
            &["note", "depth", "include_mentions", "mermaid", "redact"],
        )?;
        let note = as_opt_str(args, "note")?;
        let depth = as_opt_int(args, "depth", Some(1), Some(1), Some(2))?.unwrap_or(1) as usize;
        let include_mentions = as_bool(args, "include_mentions", true)?;
        let mermaid = as_bool(args, "mermaid", false)?;
        let redact_enabled = as_bool(args, "redact", true)?;

        let report = graph::build_graph(
            self.cfg,
            &GraphOptions {
                note,
                depth,
                include_mentions,
                redact: redact_enabled,
            },
        )?;
        let mut val = serde_json::to_value(&report)?;
        if mermaid && let Some(obj) = val.as_object_mut() {
            obj.insert(
                "mermaid".into(),
                Value::String(graph::render_graph_mermaid(&report)),
            );
        }
        Ok(val)
    }

    /// Handle a single decoded JSON-RPC 2.0 message; returns `None` for notifications.
    pub fn handle_message(&self, msg: Value) -> Option<Value> {
        let Some(obj) = msg.as_object() else {
            return Some(jsonrpc_error(Value::Null, -32600, "Invalid Request"));
        };
        let is_notification = !obj.contains_key("id");
        let req_id = obj.get("id").cloned().unwrap_or(Value::Null);
        if !is_notification && !is_valid_jsonrpc_id(&req_id) {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                "Invalid Request: invalid id",
            ));
        }
        let version_ok = obj.get("jsonrpc").and_then(Value::as_str) == Some("2.0");
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return (!is_notification).then(|| jsonrpc_error(req_id, -32600, "Invalid Request"));
        };
        if !version_ok {
            return (!is_notification).then(|| jsonrpc_error(req_id, -32600, "Invalid Request"));
        }

        let empty_params = Map::new();
        let params: &Map<String, Value> = match obj.get("params") {
            None | Some(Value::Null) => &empty_params,
            Some(Value::Object(m)) => m,
            _ => {
                return (!is_notification)
                    .then(|| jsonrpc_error(req_id, -32602, "Invalid params: expected object"));
            }
        };

        if matches!(
            method,
            "notifications/initialized" | "notifications/cancelled"
        ) {
            return None;
        }
        if method == "initialize" {
            if is_notification {
                return None;
            }
            let chosen = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
                .unwrap_or(LATEST_PROTOCOL_VERSION);
            return Some(jsonrpc_result(
                req_id,
                json!({
                    "protocolVersion": chosen,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {"name": "muse-memory", "version": crate::VERSION},
                }),
            ));
        }
        if method == "ping" {
            return (!is_notification).then(|| jsonrpc_result(req_id, json!({})));
        }
        if method == "tools/list" {
            return (!is_notification)
                .then(|| jsonrpc_result(req_id, json!({"tools": tool_definitions()})));
        }
        if method == "tools/call" {
            if is_notification {
                return None;
            }
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    "Invalid params: missing tool name",
                ));
            };
            let empty_args = Map::new();
            let arguments = match params.get("arguments") {
                None | Some(Value::Null) => &empty_args,
                Some(Value::Object(m)) => m,
                _ => {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "Invalid params: tool arguments must be an object",
                    ));
                }
            };

            let res = match name {
                "memory_search" => self.call_memory_search(arguments),
                "memory_get" => self.call_memory_get(arguments),
                "memory_lint" => self.call_memory_lint(arguments),
                "memory_status" => self.call_memory_status(arguments),
                "memory_doctor" => self.call_memory_doctor(arguments),
                "memory_graph" => self.call_memory_graph(arguments),
                _ => {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        format!("Unknown tool: {name}"),
                    ));
                }
            };
            let tool_result = match res {
                Ok(payload) => match tool_ok(payload) {
                    Ok(v) => v,
                    Err(e) => tool_error(format!("{name} error: {e}")),
                },
                Err(e) => tool_error(format!("{name} error: {e}")),
            };
            return Some(jsonrpc_result(req_id, tool_result));
        }

        if is_notification {
            return None;
        }
        Some(jsonrpc_error(
            req_id,
            -32601,
            format!("Method not found: {method}"),
        ))
    }

    /// Run line-delimited JSON-RPC 2.0 loop over arbitrary `BufRead` / `Write` streams.
    pub fn serve_io(&self, reader: impl BufRead, mut writer: impl Write) -> Result<()> {
        for raw_line in reader.lines() {
            let line = raw_line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let resp = match serde_json::from_str::<Value>(trimmed) {
                Ok(msg) => self.handle_message(msg),
                Err(e) => Some(jsonrpc_error(
                    Value::Null,
                    -32700,
                    format!("Parse error: {e}"),
                )),
            };
            if let Some(resp) = resp {
                let encoded = serde_json::to_string(&resp)?;
                if let Err(e) = writeln!(writer, "{encoded}").and_then(|()| writer.flush()) {
                    if e.kind() == io::ErrorKind::BrokenPipe {
                        return Ok(());
                    }
                    return Err(e.into());
                }
            }
        }
        Ok(())
    }
}

/// Serve MCP over process stdin/stdout.
pub fn serve_stdio(cfg: &AppConfig) -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    McpServer::new(cfg).serve_io(stdin.lock(), stdout.lock())
}
