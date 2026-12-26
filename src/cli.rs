//! CLI entry point (`mboost` / `muse-memory`):
//! index / search / get / graph / models / lint / lint-ack / status / doctor / init / connect / bench / mcp
//! + shared `--out` read-only corpus guard.

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use clap::{ArgAction, Args, Parser, Subcommand};
use serde_json::{Value, json};

use crate::ack::{self, AckEntry, AddAckOpts};
use crate::bench::{self, BenchOptions};
use crate::chunking;
use crate::config::{self, AppConfig, LoadOpts};
use crate::connect::{self, ConnectOptions, Target};
use crate::db::{self, IndexOptions};
use crate::doctor::{self, DoctorOptions};
use crate::embeddings;
use crate::error::{Error, Result};
use crate::graph::{self, GraphOptions};
use crate::lint::{self, LintOptions};
use crate::mcp;
use crate::redact;
use crate::retrieve::{self, DEFAULT_MAX_CHARS, GetOptions};
use crate::search::{self, SearchOptions};

#[derive(Args, Debug, Clone)]
struct CommonConfigArgs {
    /// Path to mboost.toml config file
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<String>,
    /// Corpus root directory (default: cwd)
    #[arg(long, global = true, value_name = "DIR")]
    root: Option<String>,
    /// Markdown memory directory (default: <root>/memory)
    #[arg(long, global = true, value_name = "DIR")]
    memory_dir: Option<String>,
    /// Optional top-level summary file (default: <root>/MEMORY.md; empty string disables)
    #[arg(long, global = true, value_name = "FILE")]
    memory_file: Option<String>,
    /// Tool storage directory (default: <root>/.mboost)
    #[arg(long, global = true, value_name = "DIR")]
    data_dir: Option<String>,
    /// Top-level directory name to exclude (repeatable)
    #[arg(long, global = true, value_name = "DIR", action = ArgAction::Append)]
    exclude: Vec<String>,
    /// Embedding model key (default: multilingual-e5-small)
    #[arg(long, global = true, value_name = "KEY")]
    model: Option<String>,
}

#[derive(Parser, Debug)]
#[command(
    name = "mboost",
    version = crate::VERSION,
    about = "muse-memory: single-binary, read-only offline multilingual SQLite hybrid search (dual FTS5 + local ONNX), memory doctor, freshness lint, and MCP server."
)]
struct Cli {
    #[command(flatten)]
    common: CommonConfigArgs,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Build or differentially update the local search index
    Index {
        /// Rebuild the index from scratch via atomic staging
        #[arg(long)]
        full: bool,
        /// Build/update an offline FTS5-only index with zero model downloads
        #[arg(long)]
        fts_only: bool,
    },
    /// Hybrid search (dual FTS5 + script-aware IDF + local ONNX embeddings)
    Search {
        query: String,
        /// Max results to return (default: 5)
        #[arg(long, default_value_t = 5)]
        limit: usize,
        /// Lexical-only search without loading ONNX
        #[arg(long)]
        fts_only: bool,
        /// Only return chunks dated on or after YYYY-MM-DD
        #[arg(long, value_name = "YYYY-MM-DD")]
        since: Option<String>,
        /// Only return chunks dated on or before YYYY-MM-DD
        #[arg(long, value_name = "YYYY-MM-DD")]
        until: Option<String>,
        /// Only return chunks whose relative path contains SUBSTR
        #[arg(long, value_name = "SUBSTR")]
        path: Option<String>,
        /// Filter by memory tier (repeatable or comma-separated: evergreen, bank, entity, daily, other)
        #[arg(long, value_name = "TIER", action = ArgAction::Append)]
        tier: Vec<String>,
        /// Cap results returned from any single file
        #[arg(long, value_name = "N")]
        max_per_file: Option<usize>,
        /// Disable daily-log recency decay boost
        #[arg(long)]
        no_recency: bool,
        /// Disable curated-tier priority boost
        #[arg(long)]
        no_tier_boost: bool,
        /// Include per-result lexical/vector/RRF/boost breakdown
        #[arg(long)]
        explain: bool,
        /// Skip corpus file stat() staleness check before searching
        #[arg(long)]
        no_stale_check: bool,
        /// Warn about a stale index instead of refreshing it before searching
        #[arg(long)]
        no_refresh: bool,
        /// Disable default secret redaction in output
        #[arg(long)]
        no_redact: bool,
        /// Output search results as JSON
        #[arg(long)]
        json: bool,
    },
    /// Read a citation (`path#Lstart-Lend`), line range, or Markdown section (read-only)
    Get {
        /// Corpus-relative path or citation (e.g. memory/2026-11-25.md#L10-L25)
        target: String,
        /// Explicit 1-based start line
        #[arg(long, value_name = "N")]
        start_line: Option<usize>,
        /// Explicit 1-based inclusive end line
        #[arg(long, value_name = "N")]
        end_line: Option<usize>,
        /// Extra lines before and after range (default: 0)
        #[arg(long, default_value_t = 0, value_name = "N")]
        context: usize,
        /// Return the entire enclosing Markdown heading section
        #[arg(long)]
        section: bool,
        /// Extract a specific Markdown heading section by title or path
        #[arg(long, value_name = "TEXT")]
        heading: Option<String>,
        /// Maximum characters to return (default: 24000)
        #[arg(long, default_value_t = DEFAULT_MAX_CHARS, value_name = "N")]
        max_chars: usize,
        /// Disable default secret redaction in output
        #[arg(long)]
        no_redact: bool,
        /// Output retrieved section as JSON
        #[arg(long)]
        json: bool,
    },
    /// List built-in embedding model presets and local cache status
    Models {
        /// Output model presets as JSON
        #[arg(long)]
        json: bool,
    },
    /// Freshness lint (default: ⏳ OPEN / ✅ DONE conventions)
    Lint {
        /// Write report atomically to a file outside the read-only corpus
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
        /// Override local calendar date (YYYY-MM-DD) for deterministic checks
        #[arg(long, value_name = "YYYY-MM-DD")]
        today: Option<String>,
        /// Return only actionable items
        #[arg(long)]
        only_action: bool,
        /// Return only explicit ⏳ OPEN items
        #[arg(long)]
        only_open: bool,
        /// Include legacy date+pending heuristics and 30d stale scan
        #[arg(long)]
        heuristics: bool,
        /// Include memory/bank/ files in lint scan (excluded by default)
        #[arg(long)]
        include_bank: bool,
        /// Ignore lint-ack.json suppressions
        #[arg(long)]
        no_ack: bool,
        /// Output lint results as JSON
        #[arg(long)]
        json: bool,
    },
    /// Manage tool-side ignore/snooze entries (lint-ack.json)
    LintAck {
        #[command(subcommand)]
        action: LintAckCommand,
    },
    /// Inspect corpus, index, model-cache, lint-ack, and Muse health
    Status {
        /// Run SQLite FTS5 external-content integrity-check
        #[arg(long)]
        check_fts: bool,
        /// Output status as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run 6-category read-only memory health doctor
    Doctor {
        /// Write report atomically to a file outside the read-only corpus
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
        /// Override local calendar date (YYYY-MM-DD)
        #[arg(long, value_name = "YYYY-MM-DD")]
        today: Option<String>,
        /// Include memory/bank/ in bloat, duplicate, and dormant checks
        #[arg(long)]
        include_bank: bool,
        /// Similarity threshold for duplicate detection (default: 0.92)
        #[arg(long, default_value_t = 0.92)]
        similarity_threshold: f64,
        /// Days since last update before flagging a note dormant (default: 45)
        #[arg(long, default_value_t = 45)]
        dormant_days: i64,
        /// Max characters for a single standing-context entry (default: 300)
        #[arg(long, default_value_t = 300)]
        max_entry_chars: usize,
        /// Skip index/embedding hints (use purely offline checks)
        #[arg(long)]
        no_index: bool,
        /// Output doctor report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Bootstrap workspace: inspect corpus, build index (hybrid or --fts-only), and run doctor
    Init {
        /// Build an offline FTS5-only index with zero model downloads instead of hybrid ONNX
        #[arg(long)]
        fts_only: bool,
        /// Override local calendar date (YYYY-MM-DD) for doctor check
        #[arg(long, value_name = "YYYY-MM-DD")]
        today: Option<String>,
        /// Output onboarding summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Generate (dry-run) or write (--apply) MCP and skill integration configs
    Connect {
        /// Target client: muse, claude, cursor, codex, or all (default: muse)
        #[arg(long, value_enum, default_value_t = Target::Muse)]
        target: Target,
        /// Write workspace-local config files (dry-run by default)
        #[arg(long)]
        apply: bool,
        /// Output connection plan/results as JSON
        #[arg(long)]
        json: bool,
    },
    /// Benchmark in-process search, lint, doctor, get, and status latencies
    Bench {
        /// Timed iterations per benchmark after 1 warmup (default: 10)
        #[arg(long, default_value_t = 10)]
        iterations: usize,
        /// Also benchmark hybrid (ONNX) search if index and model are available
        #[arg(long)]
        hybrid: bool,
        /// Output benchmark results as JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect read-only Markdown memory graph (links, wikilinks, citations, entity mentions)
    Graph {
        /// Focus subgraph around a note (rel path, stem, title, or alias)
        #[arg(long, value_name = "NOTE")]
        note: Option<String>,
        /// BFS hop radius when --note is set (1 or 2)
        #[arg(long, default_value_t = 1)]
        depth: usize,
        /// Disable inferred entity-title / alias mention edges
        #[arg(long)]
        no_mentions: bool,
        /// Disable default secret redaction on edge snippets
        #[arg(long)]
        no_redact: bool,
        /// Output Mermaid flowchart LR syntax
        #[arg(long)]
        mermaid: bool,
        /// Output graph report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run read-only stdio MCP (Model Context Protocol) JSON-RPC server
    Mcp,
}

#[derive(Subcommand, Debug)]
enum LintAckCommand {
    /// List registered acknowledgements
    List {
        /// Include expired acknowledgements
        #[arg(long)]
        all: bool,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Acknowledge or snooze a candidate
    Add {
        /// path:line or ack_id
        target: Option<String>,
        #[arg(long)]
        path: Option<String>,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        heading: Option<String>,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        line: Option<usize>,
        #[arg(long)]
        occurrence: Option<usize>,
        /// Reason for acknowledging/snoozing
        #[arg(short = 'r', long)]
        reason: String,
        /// Optional inclusive expiry date (YYYY-MM-DD)
        #[arg(long, value_name = "YYYY-MM-DD")]
        until: Option<String>,
    },
    /// Remove an acknowledgement
    #[command(visible_alias = "rm")]
    Remove {
        /// path:line or ack_id
        target: Option<String>,
        #[arg(long)]
        path: Option<String>,
        #[arg(long)]
        text: Option<String>,
        #[arg(long)]
        heading: Option<String>,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        line: Option<usize>,
        #[arg(long)]
        occurrence: Option<usize>,
        /// Prune all expired acknowledgements
        #[arg(long)]
        expired: bool,
    },
}

struct CliExit {
    code: i32,
    message: Option<String>,
}

impl CliExit {
    fn err(code: i32, msg: impl Into<String>) -> Self {
        CliExit {
            code,
            message: Some(msg.into()),
        }
    }
    fn from_io(e: io::Error) -> Self {
        if e.kind() == io::ErrorKind::BrokenPipe {
            CliExit {
                code: 0,
                message: None,
            }
        } else {
            CliExit::err(1, e.to_string())
        }
    }
}

type CliResult = std::result::Result<(), CliExit>;

fn write_stdout(text: &str) -> CliResult {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes()).map_err(CliExit::from_io)?;
    out.flush().map_err(CliExit::from_io)
}

fn writeln_stdout(text: &str) -> CliResult {
    let mut out = io::stdout().lock();
    writeln!(out, "{text}").map_err(CliExit::from_io)?;
    out.flush().map_err(CliExit::from_io)
}

fn expanduser_path(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if (s == "~" || s.starts_with("~/"))
        && let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty())
    {
        let mut out = PathBuf::from(home);
        if let Some(rest) = s.strip_prefix("~/") {
            out.push(rest);
        }
        return out;
    }
    p.to_path_buf()
}

fn absolutize(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(p)
    }
}

/// Strictly guarded atomic write shared by `lint --out` and `doctor --out`.
///
/// Rejects symlinks, directories, `memory_file`, all `STANDING_CONTEXT_FILES` under `root`,
/// and anything inside `memory_dir` except an excluded tool `data_dir` in flat layouts.
pub fn safe_write_output(out_path: &Path, content: &str, cfg: &AppConfig) -> Result<PathBuf> {
    let target = expanduser_path(out_path);
    if let Ok(meta) = std::fs::symlink_metadata(&target)
        && meta.file_type().is_symlink()
    {
        return Err(Error::invalid(format!(
            "--out cannot target a symlink: {}",
            target.display()
        )));
    }
    let abs_target = absolutize(&target);
    let real = config::resolve_lenient(&abs_target);
    if target.is_dir() || real.is_dir() {
        return Err(Error::invalid(format!(
            "--out path is a directory, not a file: {}",
            target.display()
        )));
    }
    if let Some(mf) = &cfg.memory_file
        && real == config::resolve_lenient(mf)
    {
        return Err(Error::invalid(format!(
            "--out cannot overwrite read-only memory file: {} (-> {})",
            target.display(),
            real.display()
        )));
    }
    for ctx_name in config::STANDING_CONTEXT_FILES {
        let ctx_path = cfg.root.join(ctx_name);
        if real == config::resolve_lenient(&ctx_path) {
            return Err(Error::invalid(format!(
                "--out cannot overwrite read-only context file: {} (-> {})",
                target.display(),
                real.display()
            )));
        }
    }
    let md_real = config::resolve_lenient(&cfg.memory_dir);
    if real == md_real || real.starts_with(&md_real) {
        let mut in_excluded_data_dir = false;
        let dd_real = config::resolve_lenient(&cfg.data_dir);
        if dd_real != md_real
            && dd_real.starts_with(&md_real)
            && real != dd_real
            && real.starts_with(&dd_real)
            && let Ok(rel) = dd_real.strip_prefix(&md_real)
            && let Some(first) = rel.components().next()
        {
            in_excluded_data_dir = cfg
                .excluded_dirs
                .contains(&first.as_os_str().to_string_lossy().into_owned());
        }
        if !in_excluded_data_dir {
            return Err(Error::invalid(format!(
                "--out cannot write inside read-only memory directory: {} (-> {})",
                target.display(),
                real.display()
            )));
        }
    }
    config::atomic_write_text(&target, content)?;
    Ok(target)
}

fn parse_strict_today(raw: Option<&str>) -> std::result::Result<Option<NaiveDate>, CliExit> {
    match raw {
        None => Ok(None),
        Some(s) => ack::parse_iso_date(s).map(Some).ok_or_else(|| {
            CliExit::err(
                2,
                format!("Invalid --today date (expected YYYY-MM-DD): {s}"),
            )
        }),
    }
}

fn fmt_ack_loc(path: &str, heading_path: Option<&str>, occurrence: Option<u64>) -> String {
    let mut s = path.to_string();
    if let Some(hp) = heading_path
        && !hp.is_empty()
    {
        s.push_str(&format!(" [{hp}]"));
    }
    if let Some(occ) = occurrence
        && occ > 1
    {
        s.push_str(&format!(" (#{occ})"));
    }
    s.trim().to_string()
}

fn load_cfg(common: &CommonConfigArgs) -> std::result::Result<AppConfig, CliExit> {
    let opts = LoadOpts {
        config_file: common.config.clone(),
        root: common.root.clone(),
        memory_dir: common.memory_dir.clone(),
        memory_file: common.memory_file.clone(),
        data_dir: common.data_dir.clone(),
        excluded_dirs: (!common.exclude.is_empty()).then(|| common.exclude.clone()),
        model: common.model.clone(),
        ..Default::default()
    };
    config::load_config(&opts).map_err(|e| CliExit::err(2, format!("config error: {e}")))
}

fn cmd_index(full: bool, fts_only: bool, cfg: &AppConfig) -> CliResult {
    db::index_files(&IndexOptions {
        cfg,
        full,
        verbose: true,
        refresh_only: false,
        fts_only,
        embed_fn: None,
    })
    .map(|_| ())
    .map_err(|e| CliExit::err(1, format!("index error: {e}")))
}

#[allow(clippy::too_many_arguments)]
fn cmd_search(
    query: String,
    limit: usize,
    fts_only: bool,
    since: Option<String>,
    until: Option<String>,
    path_filter: Option<String>,
    raw_tiers: Vec<String>,
    max_per_file: Option<usize>,
    no_recency: bool,
    no_tier_boost: bool,
    explain: bool,
    no_stale_check: bool,
    no_refresh: bool,
    no_redact: bool,
    json_out: bool,
    cfg: &AppConfig,
) -> CliResult {
    let db_path = cfg.db_path();
    if !db_path.exists() {
        return Err(CliExit::err(
            1,
            format!(
                "Index not found ({}). Run `mboost index` first.",
                db_path.display()
            ),
        ));
    }
    if limit == 0 {
        return Err(CliExit::err(2, "--limit must be >= 1."));
    }
    let since_val = match since {
        Some(ref s) if !s.is_empty() => Some(
            search::norm_date(s)
                .map_err(|_| {
                    CliExit::err(
                        2,
                        format!("Invalid --since date (expected YYYY-MM-DD): {s}"),
                    )
                })?
                .unwrap_or_default(),
        ),
        _ => None,
    };
    let until_val = match until {
        Some(ref u) if !u.is_empty() => Some(
            search::norm_date(u)
                .map_err(|_| {
                    CliExit::err(
                        2,
                        format!("Invalid --until date (expected YYYY-MM-DD): {u}"),
                    )
                })?
                .unwrap_or_default(),
        ),
        _ => None,
    };
    if max_per_file == Some(0) {
        return Err(CliExit::err(2, "--max-per-file must be >= 1."));
    }
    if !raw_tiers.is_empty() {
        search::norm_tiers(&raw_tiers)
            .map_err(|e| CliExit::err(2, format!("search error: {e}")))?;
    }

    let spec = cfg
        .model_spec()
        .map_err(|e| CliExit::err(1, format!("search error: {e}")))?;
    let mut conn =
        db::open_db(&db_path, false).map_err(|e| CliExit::err(1, format!("search error: {e}")))?;
    db::defer_checkpoints(&conn);

    if !no_stale_check {
        let (stale, notice) = db::read_snapshot(&conn, || {
            db::require_current_schema(&conn, Some(&spec), !fts_only, false)?;
            match db::inspect_staleness(&conn, cfg) {
                Ok(st) => Ok((st.is_stale(), db::format_staleness_notice(&db_path, &st))),
                Err(Error::Io(e)) => {
                    eprintln!("warning: could not check index staleness: {e}");
                    Ok((false, None))
                }
                Err(e) => Err(e),
            }
        })
        .map_err(|e| CliExit::err(1, format!("search error: {e}")))?;

        if stale {
            if no_refresh || fts_only {
                if let Some(msg) = notice {
                    if json_out {
                        eprintln!("{msg}");
                    } else {
                        writeln_stdout(&format!("{msg}\n"))?;
                    }
                }
            } else {
                drop(conn);
                db::index_files(&IndexOptions {
                    cfg,
                    full: false,
                    verbose: false,
                    refresh_only: true,
                    fts_only: false,
                    embed_fn: None,
                })
                .map_err(|e| {
                    CliExit::err(
                        1,
                        format!("search auto-refresh error: {e} (use --no-refresh to search the existing index)"),
                    )
                })?;
                conn = db::open_db(&db_path, false)
                    .map_err(|e| CliExit::err(1, format!("search error: {e}")))?;
                db::defer_checkpoints(&conn);
            }
        }
    } else if query.trim().is_empty() {
        db::read_snapshot(&conn, || {
            db::require_current_schema(&conn, Some(&spec), !fts_only, false)
        })
        .map_err(|e| CliExit::err(1, format!("search error: {e}")))?;
    }

    let sopts = SearchOptions {
        limit,
        fts_only,
        since: since_val,
        until: until_val,
        path_filter,
        tiers: raw_tiers,
        max_per_file,
        recency: !no_recency,
        recency_today: None,
        tier_boost: !no_tier_boost,
        explain,
    };
    let mut results = search::hybrid_search(&conn, &query, &sopts, cfg, None)
        .map_err(|e| CliExit::err(1, format!("search error: {e}")))?;

    if !no_redact {
        for r in &mut results {
            if let Some(obj) = r.as_object_mut() {
                redact::redact_json_fields(obj, &["text", "heading", "heading_path"]);
            }
        }
    }

    if json_out {
        let encoded =
            serde_json::to_string_pretty(&results).map_err(|e| CliExit::err(1, e.to_string()))?;
        writeln_stdout(&encoded)
    } else if results.is_empty() {
        writeln_stdout("No matches.")
    } else {
        let mut buf = String::new();
        for (idx, r) in results.iter().enumerate() {
            let text = r.get("text").and_then(Value::as_str).unwrap_or("");
            let snip: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
            let mut exp_line = String::new();
            if explain && let Some(ex) = r.get("explain").and_then(Value::as_object) {
                let fr = ex
                    .get("fts_rank")
                    .and_then(Value::as_i64)
                    .map(|n| format!("#{n}"))
                    .unwrap_or_else(|| "-".into());
                let vr = ex
                    .get("vec_rank")
                    .and_then(Value::as_i64)
                    .map(|n| format!("#{n}"))
                    .unwrap_or_else(|| "-".into());
                let vs = ex
                    .get("vec_sim")
                    .and_then(Value::as_f64)
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "-".into());
                let idf_val = ex
                    .get("fts_short_idf")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let idf_part = if idf_val > 0.0 {
                    format!(", idf={idf_val:.2}")
                } else {
                    String::new()
                };
                let mut boosts: Vec<String> = Vec::new();
                let tb = ex.get("tier_boost").and_then(Value::as_f64).unwrap_or(1.0);
                if (tb - 1.0).abs() > 1e-9 {
                    boosts.push(format!("tier={tb:.2}x"));
                }
                let rb = ex
                    .get("recency_boost")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0);
                if (rb - 1.0).abs() > 1e-9 {
                    boosts.push(format!("recency={rb:.2}x"));
                }
                let boost_part = if boosts.is_empty() {
                    String::new()
                } else {
                    format!(", {}", boosts.join(" "))
                };
                exp_line = format!(
                    "   explain: rrf={:.4} (fts={:.4} [{fr}, bm25={:.2}{idf_part}, w={:.2}] + vec={:.4} [{vr}, cos={vs}]{boost_part})\n",
                    ex.get("rrf").and_then(Value::as_f64).unwrap_or(0.0),
                    ex.get("fts").and_then(Value::as_f64).unwrap_or(0.0),
                    ex.get("fts_bm25").and_then(Value::as_f64).unwrap_or(0.0),
                    ex.get("fts_weight").and_then(Value::as_f64).unwrap_or(0.0),
                    ex.get("vec").and_then(Value::as_f64).unwrap_or(0.0),
                );
            }
            let path = r.get("path").and_then(Value::as_str).unwrap_or("");
            let start_line = r.get("start_line").and_then(Value::as_i64).unwrap_or(1);
            let cite = r
                .get("citation")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| format!("{path}:{start_line}"));
            let tier = r.get("tier").and_then(Value::as_str).unwrap_or("");
            let tier_tag = if tier.is_empty() {
                String::new()
            } else {
                format!("{tier} | ")
            };
            let heading = r.get("heading").and_then(Value::as_str).unwrap_or("");
            let score = r.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            let preview = if snip.chars().count() > 220 {
                format!("{}…", snip.chars().take(220).collect::<String>())
            } else {
                snip
            };
            buf.push_str(&format!(
                "## {}. {cite}  [{tier_tag}{heading}]  (score {score:.4})\n{exp_line}{preview}\n\n",
                idx + 1
            ));
        }
        write_stdout(&buf)
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_get(
    target: String,
    start_line: Option<usize>,
    end_line: Option<usize>,
    context: usize,
    section: bool,
    heading: Option<String>,
    max_chars: usize,
    no_redact: bool,
    json_out: bool,
    cfg: &AppConfig,
) -> CliResult {
    let mut res = retrieve::get_memory(
        &target,
        cfg,
        &GetOptions {
            start_line,
            end_line,
            context,
            section,
            heading: heading.as_deref(),
            max_chars,
        },
    )
    .map_err(|e| match e {
        Error::Invalid(m) => CliExit::err(2, format!("get error: {m}")),
        other => CliExit::err(1, format!("get error: {other}")),
    })?;

    let mut redacted_count = 0usize;
    if !no_redact {
        for slot in [&mut res.text, &mut res.heading, &mut res.heading_path] {
            let (clean, n) = redact::redact_text(slot);
            if n > 0 {
                redacted_count += n;
                *slot = clean;
            }
        }
        redacted_count += redact::redact_json_value(&mut res.frontmatter);
    }

    if json_out {
        let mut val = serde_json::to_value(&res).map_err(|e| CliExit::err(1, e.to_string()))?;
        if redacted_count > 0
            && let Some(obj) = val.as_object_mut()
        {
            obj.insert("redacted_count".into(), json!(redacted_count));
        }
        let encoded =
            serde_json::to_string_pretty(&val).map_err(|e| CliExit::err(1, e.to_string()))?;
        return writeln_stdout(&encoded);
    }

    let loc = if res.heading_path.is_empty() {
        &res.heading
    } else {
        &res.heading_path
    };
    let mut out = format!(
        "# {}  [{} | {loc}]  (lines {}-{}/{})\n",
        res.citation, res.tier, res.start_line, res.end_line, res.total_lines
    );
    if !res.text.is_empty() {
        out.push_str(&res.text);
        out.push('\n');
    }
    if res.truncated {
        out.push_str("… (truncated)\n");
    }
    write_stdout(&out)
}

fn cmd_models(json_out: bool, cfg: &AppConfig) -> CliResult {
    let specs = config::get_model_specs();
    let mut items: Vec<Value> = Vec::with_capacity(specs.len());
    for sp in &specs {
        let (_mdir, onnx_p, tok_p) = embeddings::model_cache_paths(sp, cfg);
        let data_p = embeddings::onnx_data_path(sp, &onnx_p);
        let mut watched: Vec<&Path> = vec![&onnx_p, &tok_p];
        if let Some(dp) = data_p.as_deref() {
            watched.push(dp);
        }
        let mut missing: Vec<String> = Vec::new();
        let mut size_bytes: u64 = 0;
        for p in watched {
            match std::fs::metadata(p) {
                Ok(m) if m.is_file() && m.len() > 0 => size_bytes += m.len(),
                _ => {
                    if let Some(name) = p.file_name() {
                        missing.push(name.to_string_lossy().into_owned());
                    }
                }
            }
        }
        items.push(json!({
            "key": sp.key,
            "name": sp.name,
            "repo_id": sp.repo_id,
            "onnx_file": sp.onnx_file,
            "onnx_data_file": sp.onnx_data_file,
            "tokenizer_file": sp.tokenizer_file,
            "revision": sp.revision,
            "dim": sp.dim,
            "max_length": sp.max_length,
            "pooling": sp.pooling,
            "query_prefix": sp.query_prefix,
            "passage_prefix": sp.passage_prefix,
            "languages": sp.languages,
            "approx_size_mb": sp.approx_size_mb,
            "license": sp.license,
            "default": sp.key == config::DEFAULT_MODEL,
            "active": sp.key == cfg.model_key,
            "cached": missing.is_empty(),
            "cache_size_bytes": size_bytes,
            "missing": missing,
        }));
    }

    if json_out {
        let payload = json!({
            "default_model": config::DEFAULT_MODEL,
            "active_model": cfg.model_key,
            "cache_dir": cfg.model_cache.to_string_lossy(),
            "models": items,
        });
        let encoded =
            serde_json::to_string_pretty(&payload).map_err(|e| CliExit::err(1, e.to_string()))?;
        return writeln_stdout(&encoded);
    }

    let mut out = format!(
        "# muse-memory models (active: {}, cache: {})\n",
        cfg.model_key,
        cfg.model_cache.display()
    );
    for it in &items {
        let mut tags: Vec<&str> = Vec::new();
        if it.get("default").and_then(Value::as_bool).unwrap_or(false) {
            tags.push("default");
        }
        if it.get("active").and_then(Value::as_bool).unwrap_or(false) {
            tags.push("active");
        }
        let tag_s = if tags.is_empty() {
            String::new()
        } else {
            format!(" [{}]", tags.join(", "))
        };
        let cached = it.get("cached").and_then(Value::as_bool).unwrap_or(false);
        let size_bytes = it
            .get("cache_size_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_s = if cached {
            format!("cached ({:.1} MiB)", size_bytes as f64 / (1024.0 * 1024.0))
        } else {
            "not downloaded".into()
        };
        let approx = it
            .get("approx_size_mb")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let size_s = if approx > 0 {
            format!("~{approx} MiB")
        } else {
            "n/a".into()
        };
        let max_len = it
            .get("max_length")
            .and_then(Value::as_u64)
            .map(|n| n.to_string())
            .unwrap_or_else(|| "None".into());
        let license = it
            .get("license")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("n/a");
        let langs = it
            .get("languages")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("n/a");
        out.push_str(&format!(
            "- {}{tag_s} — {}\n  {}d | max_len={max_len} | pool={} | {size_s} | {license} | {langs} | {cache_s}\n",
            it.get("key").and_then(Value::as_str).unwrap_or(""),
            it.get("name").and_then(Value::as_str).unwrap_or(""),
            it.get("dim").and_then(Value::as_u64).unwrap_or(0),
            it.get("pooling").and_then(Value::as_str).unwrap_or(""),
        ));
    }
    write_stdout(&out)
}

#[allow(clippy::too_many_arguments)]
fn cmd_lint(
    out_path: Option<PathBuf>,
    today_raw: Option<String>,
    only_action: bool,
    only_open: bool,
    heuristics: bool,
    include_bank: bool,
    no_ack: bool,
    json_out: bool,
    cfg: &AppConfig,
) -> CliResult {
    let today = parse_strict_today(today_raw.as_deref())?;
    let ack_file = cfg.lint_ack_file();
    let data = lint::collect_lint(&LintOptions {
        cfg: Some(cfg),
        today,
        files: None,
        root: None,
        ack_file: if no_ack { None } else { Some(&ack_file) },
        no_ack,
        heuristics,
        only_open,
        include_bank,
    })
    .map_err(|e| CliExit::err(1, format!("lint error: {e}")))?;

    let rendered = if json_out {
        lint::render_lint_json(&data, only_action, only_open)
            .map_err(|e| CliExit::err(1, format!("lint error: {e}")))?
    } else {
        lint::render_lint_report(&data, only_action, only_open)
    };

    if let Some(ref p) = out_path {
        let written = safe_write_output(p, &rendered, cfg).map_err(|e| match e {
            Error::Invalid(m) => CliExit::err(2, format!("lint error: {m}")),
            other => CliExit::err(1, format!("lint write error: {other}")),
        })?;
        let summary = format!(
            "lint: saved report to {} (mode={}, candidates={}, upcoming={})",
            written.display(),
            data.mode,
            data.candidates.len(),
            data.upcoming_open.len()
        );
        if json_out {
            eprintln!("{summary}");
            Ok(())
        } else {
            writeln_stdout(&summary)
        }
    } else if rendered.ends_with('\n') {
        write_stdout(&rendered)
    } else {
        writeln_stdout(&rendered)
    }
}

struct AckTargetArgs {
    target: Option<String>,
    path: Option<String>,
    text: Option<String>,
    heading: Option<String>,
    id: Option<String>,
    line: Option<usize>,
    occurrence: Option<usize>,
}

fn resolve_ack_target(
    a: &AckTargetArgs,
    cfg: &AppConfig,
    require_match: bool,
) -> Result<(String, String, String, String, Option<usize>)> {
    let mut aid = a.id.clone();
    let mut ap = a.path.clone();
    let mut al = a.line;
    if let Some(ref t) = a.target
        && aid.is_none()
        && ap.is_none()
    {
        if let Some((left, right)) = t.rsplit_once(':')
            && !right.is_empty()
            && right.chars().all(|c| c.is_ascii_digit())
            && let Ok(n) = right.parse::<usize>()
        {
            ap = Some(left.to_string());
            al = Some(n);
        } else {
            aid = Some(t.clone());
        }
    }
    if let (Some(p), Some(line_no)) = (&ap, al) {
        let r = ack::resolve_line_ack(&cfg.root, p, line_no)?;
        return Ok((
            r.id,
            r.path,
            r.text.trim().to_string(),
            r.heading_path.unwrap_or_default(),
            Some(r.occurrence),
        ));
    }
    if let (Some(p), Some(txt)) = (&ap, &a.text) {
        let r = ack::resolve_text_ack(
            &cfg.root,
            p,
            txt,
            a.heading.as_deref(),
            a.occurrence,
            require_match,
        )?;
        return Ok((
            r.id,
            r.path,
            r.text.trim().to_string(),
            r.heading_path.unwrap_or_default(),
            Some(r.occurrence),
        ));
    }
    if let Some(id) = aid {
        return Ok((
            id.trim().to_string(),
            ap.unwrap_or_default().trim().to_string(),
            a.text.clone().unwrap_or_default().trim().to_string(),
            a.heading.clone().unwrap_or_default().trim().to_string(),
            a.occurrence,
        ));
    }
    Err(Error::invalid(
        "Specify a target (e.g. `path:line`, `--path` + `--line`, `--path` + `--text`, or `--id`).",
    ))
}

fn cmd_lint_ack(action: LintAckCommand, cfg: &AppConfig) -> CliResult {
    let today = ack::today_local();
    let ack_file = cfg.lint_ack_file();
    match action {
        LintAckCommand::List {
            all,
            json: json_out,
        } => {
            let entries = ack::load_acks(&ack_file, true)
                .map_err(|e| CliExit::err(2, format!("lint-ack list error: {e}")))?;
            let items: Vec<(&String, &AckEntry, bool)> = entries
                .iter()
                .map(|(k, e)| (k, e, ack::is_ack_active(e, today)))
                .filter(|(_, _, active)| all || *active)
                .collect();
            if json_out {
                let arr: Vec<Value> = items
                    .iter()
                    .map(|(k, e, active)| {
                        let mut v = serde_json::to_value(e).unwrap_or_else(|_| json!({}));
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("id".into(), Value::String((*k).clone()));
                            obj.insert("active".into(), Value::Bool(*active));
                        }
                        v
                    })
                    .collect();
                let encoded = serde_json::to_string_pretty(&arr)
                    .map_err(|e| CliExit::err(1, e.to_string()))?;
                writeln_stdout(&encoded)
            } else if items.is_empty() {
                writeln_stdout("lint-ack: no entries")
            } else {
                let mut out = String::new();
                for (k, e, active) in items {
                    let loc = fmt_ack_loc(&e.path, e.heading_path.as_deref(), e.occurrence);
                    let loc_s = if loc.is_empty() {
                        String::new()
                    } else {
                        format!(" {loc}")
                    };
                    let state = if active { "active" } else { "expired" };
                    let until = e
                        .until
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("indefinite");
                    out.push_str(&format!(
                        "- [{k}] ({state}, until={until}){loc_s} — {}\n",
                        e.reason
                    ));
                    if !e.text.is_empty() {
                        let preview: String = e.text.chars().take(160).collect();
                        out.push_str(&format!("  > {preview}\n"));
                    }
                }
                write_stdout(&out)
            }
        }
        LintAckCommand::Add {
            target,
            path,
            text,
            heading,
            id,
            line,
            occurrence,
            reason,
            until,
        } => {
            let args = AckTargetArgs {
                target,
                path,
                text,
                heading,
                id,
                line,
                occurrence,
            };
            let (aid, rp, txt, hp, occ) = resolve_ack_target(&args, cfg, true)
                .map_err(|e| CliExit::err(2, format!("lint-ack add error: {e}")))?;
            let entry = ack::add_ack(
                &ack_file,
                &aid,
                &AddAckOpts {
                    reason: &reason,
                    until: until.as_deref(),
                    path: &rp,
                    text: &txt,
                    heading_path: &hp,
                    occurrence: occ,
                    today: Some(today),
                },
            )
            .map_err(|e| CliExit::err(2, format!("lint-ack add error: {e}")))?;
            let loc = fmt_ack_loc(&entry.path, entry.heading_path.as_deref(), entry.occurrence);
            let until_s = entry
                .until
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or("indefinite");
            writeln_stdout(&format!(
                "lint-ack: added [{}] (until={until_s}) {loc} — {}",
                entry.id, entry.reason
            ))
        }
        LintAckCommand::Remove {
            target,
            path,
            text,
            heading,
            id,
            line,
            occurrence,
            expired,
        } => {
            if expired {
                let pruned = ack::prune_expired_acks(&ack_file, Some(today))
                    .map_err(|e| CliExit::err(2, format!("lint-ack remove error: {e}")))?;
                return writeln_stdout(&format!("lint-ack: pruned {pruned} expired entry(s)"));
            }
            let args = AckTargetArgs {
                target,
                path,
                text,
                heading,
                id,
                line,
                occurrence,
            };
            let (aid, ..) = resolve_ack_target(&args, cfg, false)
                .map_err(|e| CliExit::err(2, format!("lint-ack remove error: {e}")))?;
            let removed = ack::remove_ack(&ack_file, &aid)
                .map_err(|e| CliExit::err(2, format!("lint-ack remove error: {e}")))?;
            match removed {
                None => Err(CliExit::err(1, format!("lint-ack: entry not found: {aid}"))),
                Some(entry) => writeln_stdout(&format!("lint-ack: removed [{aid}] {}", entry.path)),
            }
        }
    }
}

fn cmd_status(check_fts: bool, json_out: bool, cfg: &AppConfig) -> CliResult {
    let payload = lint::collect_status(cfg, check_fts, None)
        .map_err(|e| CliExit::err(1, format!("status error: {e}")))?;
    if json_out {
        let encoded =
            serde_json::to_string_pretty(&payload).map_err(|e| CliExit::err(1, e.to_string()))?;
        return writeln_stdout(&encoded);
    }

    let today = payload.get("today").and_then(Value::as_str).unwrap_or("");
    let corpus = &payload["corpus"];
    let model_info = &payload["model"];
    let idx_st = &payload["index"];
    let cache_st = &payload["model_cache"];
    let ack_info = &payload["lint_ack"];
    let health = &payload["health"];
    let warnings = payload["warnings"].as_array().cloned().unwrap_or_default();

    let mut out = String::new();
    out.push_str(&format!("# muse-memory status ({today})\n"));
    out.push_str(&format!(
        "corpus: {} files ({:.1} KiB, read-only, root={})\n",
        corpus["files"].as_u64().unwrap_or(0),
        corpus["bytes"].as_u64().unwrap_or(0) as f64 / 1024.0,
        cfg.root.display()
    ));
    let default_tag = if model_info["is_default"].as_bool().unwrap_or(false) {
        " [default]"
    } else {
        ""
    };
    out.push_str(&format!(
        "model: {} ({}, {}d, pooling={}){default_tag}\n",
        model_info["key"].as_str().unwrap_or(""),
        model_info["name"].as_str().unwrap_or(""),
        model_info["dim"].as_u64().unwrap_or(0),
        model_info["pooling"].as_str().unwrap_or(""),
    ));

    if let Some(err) = idx_st.get("error").and_then(Value::as_str) {
        out.push_str(&format!("index: ERROR ({err})\n"));
    } else if !idx_st
        .get("exists")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        out.push_str(&format!(
            "index: not built ({})\n",
            idx_st.get("path").and_then(Value::as_str).unwrap_or("")
        ));
    } else {
        let ns = idx_st["stale_files"].as_array().map_or(0, Vec::len);
        let nd = idx_st["deleted_files"].as_array().map_or(0, Vec::len);
        let fresh = if ns == 0 && nd == 0 {
            "up to date".to_string()
        } else {
            format!("stale={ns}, deleted={nd}")
        };
        let fts_p = if !check_fts {
            String::new()
        } else if idx_st.get("fts_ok") == Some(&Value::Bool(true)) {
            ", FTS=OK".into()
        } else if idx_st.get("fts_ok") == Some(&Value::Bool(false)) {
            ", FTS=NG".into()
        } else {
            let reason = idx_st
                .get("fts_skip_reason")
                .and_then(Value::as_str)
                .unwrap_or("locked");
            format!(", FTS=SKIP({reason})")
        };
        let model_label = if idx_st["model_name"].as_str() == Some(db::FTS_ONLY_MODEL_NAME) {
            "fts-only, no model".to_string()
        } else {
            format!(
                "{} {}d",
                idx_st["model_name"].as_str().unwrap_or(""),
                idx_st["dim"].as_u64().unwrap_or(0)
            )
        };
        out.push_str(&format!(
            "index: {} chunks ({model_label}, {:.1} MiB, query-cache={}{fts_p}) — {fresh}\n",
            idx_st["chunks"].as_i64().unwrap_or(0),
            idx_st["size_bytes"].as_u64().unwrap_or(0) as f64 / (1024.0 * 1024.0),
            idx_st["embed_cache"].as_i64().unwrap_or(0),
        ));
    }

    let is_fts_only_idx =
        idx_st.get("model_name").and_then(Value::as_str) == Some(db::FTS_ONLY_MODEL_NAME);
    if is_fts_only_idx {
        out.push_str("model-cache: skipped (fts-only index; no model required)\n");
    } else {
        let missing: Vec<&str> = cache_st["missing"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let residue_len = cache_st["residue"].as_array().map_or(0, Vec::len);
        let mut cn: Vec<String> = Vec::new();
        if !missing.is_empty() {
            cn.push(format!("missing={}", missing.join(",")));
        }
        if residue_len > 0 {
            cn.push(format!("residue={residue_len}"));
        }
        let cn_s = if cn.is_empty() {
            String::new()
        } else {
            format!(" ({})", cn.join("; "))
        };
        out.push_str(&format!(
            "model-cache: {} ({}, {:.1} MiB){cn_s}\n",
            if cache_st["ok"].as_bool().unwrap_or(false) {
                "OK"
            } else {
                "WARN"
            },
            cache_st["model_key"].as_str().unwrap_or(""),
            cache_st["size_bytes"].as_u64().unwrap_or(0) as f64 / (1024.0 * 1024.0),
        ));
    }

    if ack_info["ok"].as_bool().unwrap_or(false) {
        out.push_str(&format!(
            "lint-ack: {} active ({} expired)\n",
            ack_info["active"].as_u64().unwrap_or(0),
            ack_info["expired"].as_u64().unwrap_or(0),
        ));
    } else {
        out.push_str(&format!(
            "lint-ack: ERROR ({})\n",
            ack_info.get("error").and_then(Value::as_str).unwrap_or("")
        ));
    }

    let ctx_bad = health["context_files"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter(|c| c.get("status").and_then(Value::as_str) != Some("ok"))
                .count()
        })
        .unwrap_or(0);
    let ctx_summary = if ctx_bad == 0 {
        "OK".into()
    } else {
        format!("WARN({ctx_bad})")
    };
    let cons = &health["consolidation"];
    let cons_summary = if cons["lagging"].as_bool().unwrap_or(false) {
        "LAG"
    } else if cons["status"].as_str() == Some("no_curated_baseline") {
        "NO_BASELINE"
    } else {
        "OK"
    };
    out.push_str(&format!(
        "health: context={ctx_summary} (budget={}c), consolidation={cons_summary} (daily={}, curated={}, lag={}d)\n",
        health["context_budget_chars"].as_u64().unwrap_or(0),
        cons["daily_files"].as_u64().unwrap_or(0),
        cons["curated_files"].as_u64().unwrap_or(0),
        cons["lag_days"].as_i64().unwrap_or(0),
    ));

    write_stdout(&out)?;
    for w in warnings {
        if let Some(s) = w.as_str() {
            eprintln!("Warning: {s}");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_doctor(
    out_path: Option<PathBuf>,
    today_raw: Option<String>,
    include_bank: bool,
    similarity_threshold: f64,
    dormant_days: i64,
    max_entry_chars: usize,
    no_index: bool,
    json_out: bool,
    cfg: &AppConfig,
) -> CliResult {
    let today = parse_strict_today(today_raw.as_deref())?;
    if !similarity_threshold.is_finite()
        || similarity_threshold <= 0.0
        || similarity_threshold > 1.0
    {
        return Err(CliExit::err(
            2,
            "--similarity-threshold must be in (0.0, 1.0].",
        ));
    }
    if dormant_days < 1 {
        return Err(CliExit::err(2, "--dormant-days must be >= 1."));
    }
    if max_entry_chars < 1 {
        return Err(CliExit::err(2, "--max-entry-chars must be >= 1."));
    }
    let report = doctor::run_doctor(
        cfg,
        &DoctorOptions {
            today,
            include_bank,
            similarity_threshold,
            dormant_days,
            max_entry_chars,
            use_index: !no_index,
        },
    )
    .map_err(|e| CliExit::err(1, format!("doctor error: {e}")))?;

    let rendered = if json_out {
        doctor::render_doctor_json(&report)
    } else {
        doctor::render_doctor_markdown(&report)
    };

    if let Some(ref p) = out_path {
        let written = safe_write_output(p, &rendered, cfg).map_err(|e| match e {
            Error::Invalid(m) => CliExit::err(2, format!("doctor error: {m}")),
            other => CliExit::err(1, format!("doctor write error: {other}")),
        })?;
        let msg = format!(
            "doctor: saved report to {} (score={}/100 grade={}, findings={})",
            written.display(),
            report.score,
            report.grade,
            report.summary.total
        );
        if json_out {
            eprintln!("{msg}");
            Ok(())
        } else {
            writeln_stdout(&msg)
        }
    } else if rendered.ends_with('\n') {
        write_stdout(&rendered)
    } else {
        writeln_stdout(&rendered)
    }
}

fn cmd_init(
    fts_only: bool,
    today_raw: Option<String>,
    json_out: bool,
    cfg: &AppConfig,
) -> CliResult {
    let today = parse_strict_today(today_raw.as_deref())?;
    let files = chunking::target_files(cfg);

    let summary = db::index_files(&IndexOptions {
        cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only,
        embed_fn: None,
    })
    .map_err(|e| CliExit::err(1, format!("init index error: {e}")))?;
    let index_summary = Some(summary);
    let index_note: Option<String> = fts_only.then(|| {
        "Offline FTS5-only index built with zero model download. Run `mboost index` when ready for hybrid ONNX search.".to_string()
    });

    let report = doctor::run_doctor(
        cfg,
        &DoctorOptions {
            today,
            ..Default::default()
        },
    )
    .map_err(|e| CliExit::err(1, format!("init doctor error: {e}")))?;

    let next_step = format!("mboost connect --target muse --root {}", cfg.root.display());
    if json_out {
        let payload = json!({
            "root": cfg.root.to_string_lossy(),
            "memory_dir": cfg.memory_dir.to_string_lossy(),
            "data_dir": cfg.data_dir.to_string_lossy(),
            "corpus_files": files.len(),
            "fts_only": fts_only,
            "index": index_summary,
            "index_note": index_note,
            "doctor": report,
            "next_step": next_step,
        });
        let encoded =
            serde_json::to_string_pretty(&payload).map_err(|e| CliExit::err(1, e.to_string()))?;
        return writeln_stdout(&encoded);
    }

    let mut out = vec![
        format!("# muse-memory init (root={})", cfg.root.display()),
        format!(
            "corpus: {} markdown file(s) detected (read-only)",
            files.len()
        ),
    ];
    if let Some(ref s) = index_summary {
        if s.model_key == db::FTS_ONLY_MODEL_NAME {
            out.push(format!(
                "index: built {} chunks across {} file(s) (fts-only; zero model download)",
                s.total_chunks, s.files_total
            ));
        } else {
            out.push(format!(
                "index: built {} chunks across {} file(s) (model={})",
                s.total_chunks, s.files_total, s.model_key
            ));
        }
    } else if let Some(ref note) = index_note {
        out.push(format!("index: {note}"));
    }
    out.push(format!(
        "doctor: score {}/100 (grade {}), findings={} (errors={}, warnings={}, info={})",
        report.score,
        report.grade,
        report.summary.total,
        report.summary.error,
        report.summary.warn,
        report.summary.info
    ));
    out.push(format!(
        "next: run `{next_step}` (add `--apply` to write workspace integration files)"
    ));
    writeln_stdout(&out.join("\n"))
}

fn cmd_connect(target: Target, apply: bool, json_out: bool, cfg: &AppConfig) -> CliResult {
    let report = connect::run_connect(&ConnectOptions {
        cfg,
        target,
        apply,
        json: json_out,
    })
    .map_err(|e| match e {
        Error::Invalid(m) => CliExit::err(2, format!("connect error: {m}")),
        other => CliExit::err(1, format!("connect error: {other}")),
    })?;
    if json_out {
        writeln_stdout(&connect::render_connect_json(&report))
    } else {
        write_stdout(&connect::render_connect_text(&report))
    }
}

fn cmd_bench(iterations: usize, hybrid: bool, json_out: bool, cfg: &AppConfig) -> CliResult {
    let report = bench::run_bench(&BenchOptions {
        cfg,
        iterations,
        hybrid,
    })
    .map_err(|e| match e {
        Error::Invalid(m) => CliExit::err(2, format!("bench error: {m}")),
        other => CliExit::err(1, format!("bench error: {other}")),
    })?;
    if json_out {
        writeln_stdout(&bench::render_bench_json(&report))
    } else {
        write_stdout(&bench::render_bench_table(&report))
    }
}

fn cmd_graph(
    note: Option<String>,
    depth: usize,
    no_mentions: bool,
    no_redact: bool,
    mermaid: bool,
    json_out: bool,
    cfg: &AppConfig,
) -> CliResult {
    let report = graph::build_graph(
        cfg,
        &GraphOptions {
            note,
            depth,
            include_mentions: !no_mentions,
            redact: !no_redact,
        },
    )
    .map_err(|e| match e {
        Error::Invalid(m) => CliExit::err(2, format!("graph error: {m}")),
        Error::NotFound(m) => CliExit::err(1, format!("graph error: {m}")),
        other => CliExit::err(1, format!("graph error: {other}")),
    })?;
    let rendered = if json_out {
        graph::render_graph_json(&report)
    } else if mermaid {
        graph::render_graph_mermaid(&report)
    } else {
        graph::render_graph_markdown(&report)
    };
    if rendered.ends_with('\n') {
        write_stdout(&rendered)
    } else {
        writeln_stdout(&rendered)
    }
}

fn cmd_mcp(cfg: &AppConfig) -> CliResult {
    mcp::serve_stdio(cfg).map_err(|e| match e {
        Error::Io(ioe) => CliExit::from_io(ioe),
        other => CliExit::err(1, format!("mcp error: {other}")),
    })
}

/// Parse CLI args, execute, and return the exit code (0 = ok, 1 = runtime error, 2 = usage/input error).
pub fn run_args<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let code = e.exit_code();
            let _ = e.print();
            return code;
        }
    };

    let cfg = match load_cfg(&cli.common) {
        Ok(c) => c,
        Err(exit) => {
            if let Some(m) = exit.message {
                eprintln!("{m}");
            }
            return exit.code;
        }
    };

    let res = match cli.command {
        Command::Index { full, fts_only } => cmd_index(full, fts_only, &cfg),
        Command::Search {
            query,
            limit,
            fts_only,
            since,
            until,
            path,
            tier,
            max_per_file,
            no_recency,
            no_tier_boost,
            explain,
            no_stale_check,
            no_refresh,
            no_redact,
            json,
        } => cmd_search(
            query,
            limit,
            fts_only,
            since,
            until,
            path,
            tier,
            max_per_file,
            no_recency,
            no_tier_boost,
            explain,
            no_stale_check,
            no_refresh,
            no_redact,
            json,
            &cfg,
        ),
        Command::Get {
            target,
            start_line,
            end_line,
            context,
            section,
            heading,
            max_chars,
            no_redact,
            json,
        } => cmd_get(
            target, start_line, end_line, context, section, heading, max_chars, no_redact, json,
            &cfg,
        ),
        Command::Models { json } => cmd_models(json, &cfg),
        Command::Lint {
            out,
            today,
            only_action,
            only_open,
            heuristics,
            include_bank,
            no_ack,
            json,
        } => cmd_lint(
            out,
            today,
            only_action,
            only_open,
            heuristics,
            include_bank,
            no_ack,
            json,
            &cfg,
        ),
        Command::LintAck { action } => cmd_lint_ack(action, &cfg),
        Command::Status { check_fts, json } => cmd_status(check_fts, json, &cfg),
        Command::Doctor {
            out,
            today,
            include_bank,
            similarity_threshold,
            dormant_days,
            max_entry_chars,
            no_index,
            json,
        } => cmd_doctor(
            out,
            today,
            include_bank,
            similarity_threshold,
            dormant_days,
            max_entry_chars,
            no_index,
            json,
            &cfg,
        ),
        Command::Init {
            fts_only,
            today,
            json,
        } => cmd_init(fts_only, today, json, &cfg),
        Command::Connect {
            target,
            apply,
            json,
        } => cmd_connect(target, apply, json, &cfg),
        Command::Bench {
            iterations,
            hybrid,
            json,
        } => cmd_bench(iterations, hybrid, json, &cfg),
        Command::Graph {
            note,
            depth,
            no_mentions,
            no_redact,
            mermaid,
            json,
        } => cmd_graph(note, depth, no_mentions, no_redact, mermaid, json, &cfg),
        Command::Mcp => cmd_mcp(&cfg),
    };

    match res {
        Ok(()) => 0,
        Err(exit) => {
            if let Some(m) = exit.message {
                eprintln!("{m}");
            }
            exit.code
        }
    }
}

/// Parse `std::env::args_os`, run, and return the process exit code.
pub fn main_entry() -> i32 {
    run_args(std::env::args_os())
}
