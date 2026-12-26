//! Convention-first freshness lint (`⏳ OPEN` / `✅ DONE`) with opt-in bilingual `--heuristics`,
//! plus read-only Muse health diagnostics (context budget + consolidation lag) and the unified status payload.
//!
//! Port of Python `mboost/lint.py`. Python lookaround-free: every regex here is a plain `regex` crate pattern.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use chrono::NaiveDate;
use regex::{Captures, Regex};
use serde::{Serialize, Serializer};
use serde_json::{Value, json};

use crate::ack::{self, AckEntry};
use crate::chunking;
use crate::config::{self, AppConfig};
use crate::error::{Error, Result};

pub const CONTEXT_FILES: [&str; 4] = config::STANDING_CONTEXT_FILES;
pub const CONTEXT_WARN_PCT: usize = 85;

static OPEN_DEADLINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:due|deadline|期限|締切|締め切り)\s*[:：]\s*(\d{4}-\d{2}-\d{2}|\d{4}年\d{1,2}月\d{1,2}日)").unwrap()
});
const DEADLINE_WORDS: [&str; 10] = [
    "due",
    "deadline",
    "by ",
    "期限",
    "まで",
    "締切",
    "締め切り",
    "納期",
    "必着",
    "〆",
];
static PENDING_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:待ち|予定|未確認|未完了|未提出|未回答|未返信|未定|まだ|要確認|必要|期限|\b(?:pending|waiting|todo|tbd|unconfirmed|not\s+yet|due|deadline|overdue|follow(?:-|\s+)?up|needs\s+review)\b)",
    )
    .unwrap()
});
static STALE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:現在|まだ|未確認|未定|現状|\b(?:still|currently|unconfirmed|not\s+yet)\b)")
        .unwrap()
});
const COMPLETION_MARKERS: [&str; 19] = [
    "完了",
    "済み",
    "終了",
    "辞退",
    "却下",
    "クローズ",
    "送信済み",
    "提出済み",
    "公開済み",
    "解決",
    "対応済み",
    "削除済み",
    "中止",
    "キャンセル",
    "不採用",
    "見送り",
    "取り下げ",
    "✅",
    "DONE",
];
static EN_COMPLETION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:done|completed|resolved|closed|submitted|sent|published|cancell?ed|declined|archived)\b").unwrap()
});
static PAST_TENSE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(しました|した)(。|）|\)|、|$)").unwrap());
static CHECK_DONE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"✔\s*DONE").unwrap());
static NEGATED_COMPLETION_RE: LazyLock<Regex> = LazyLock::new(|| {
    let mut stems: Vec<&str> = COMPLETION_MARKERS
        .iter()
        .copied()
        .filter(|w| *w != "✅" && *w != "DONE")
        .collect();
    stems.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
    let j = stems
        .iter()
        .map(|w| regex::escape(w))
        .collect::<Vec<_>>()
        .join("|");
    let pat = format!(
        "未(?:{j})(?:済み)?|(?:{j})(?:済み)?(?:\
[はも]?(?:まだ)?(?:して|されて|できて|には?なって|には?至って)[はも]?(?:い?(?:ない|ません(?:でした)?|なかった)|おらず)\
|[はも]?(?:まだ)?(?:し|され|でき)(?:ない|ません(?:でした)?|なかった)|[はも]?(?:まだ)?(?:され|でき|せ)ず\
|[はも]?(?:まだ)?(?:には?な|には?至)(?:らない|りません(?:でした)?|らなかった|らず)\
|(?:では|で|じゃ)(?:なく|ない|ありません(?:でした)?|なかった)|[はも]まだ\
|(?:確認|連絡|報告|通知|承認|返信|回答)?待ち|を待(?:つ|って|ち)|(?:する|の)?(?:予定|見込み|前|まで)|に向け(?:て)?|未定|次第|なし|無し)"
    );
    Regex::new(&pat).unwrap()
});
static EN_NEGATED_COMPLETION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:not\s+(?:yet\s+)?(?:done|completed|resolved|closed|submitted|sent|published)|un(?:resolved|completed|submitted|sent|closed)|incomplete|(?:waiting|pending)\s+(?:for\s+)?(?:completion|resolution|confirmation))\b",
    )
    .unwrap()
});

fn ser_date<S: Serializer>(d: &NaiveDate, s: S) -> std::result::Result<S::Ok, S::Error> {
    s.serialize_str(&d.format("%Y-%m-%d").to_string())
}

fn ser_opt_date<S: Serializer>(
    d: &Option<NaiveDate>,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    match d {
        Some(d) => ser_date(d, s),
        None => s.serialize_none(),
    }
}

fn iso(d: NaiveDate) -> String {
    d.format("%Y-%m-%d").to_string()
}

fn blank_matches(re: &Regex, s: &str) -> String {
    re.replace_all(s, |c: &Captures| " ".repeat(c[0].chars().count()))
        .into_owned()
}

/// True when `line` (after hiding negated completions like `未完了` / `not yet done`) still contains a completion
/// marker. `after_pos` is a *character* offset into `line` (matches before it are ignored).
pub fn is_completed_line(line: &str, after_pos: usize) -> bool {
    let scrubbed = blank_matches(
        &EN_NEGATED_COMPLETION_RE,
        &blank_matches(&NEGATED_COMPLETION_RE, line),
    );
    let tail: String = scrubbed.chars().skip(after_pos).collect();
    COMPLETION_MARKERS.iter().any(|w| tail.contains(w))
        || EN_COMPLETION_RE.is_match(&tail)
        || PAST_TENSE_RE.is_match(&tail)
}

fn char_idx(s: &str, byte_pos: usize) -> usize {
    let mut b = byte_pos.min(s.len());
    while !s.is_char_boundary(b) {
        b -= 1;
    }
    s[..b].chars().count()
}

pub fn is_lint_excluded(path: &Path, cfg: &AppConfig, include_bank: bool) -> bool {
    let excluded: BTreeSet<&String> = cfg
        .lint_excluded_dirs
        .iter()
        .filter(|d| !(include_bank && d.as_str() == "bank"))
        .collect();
    if excluded.is_empty() {
        return false;
    }
    let md_real = config::resolve_lenient(&cfg.memory_dir);
    let p_real = config::resolve_lenient(path);
    let Ok(rel) = p_real.strip_prefix(&md_real) else {
        return false;
    };
    let parts: Vec<_> = rel.components().collect();
    parts.len() >= 2 && excluded.contains(&parts[0].as_os_str().to_string_lossy().into_owned())
}

pub fn latest_curated_date(path: &Path, ref_today: NaiveDate) -> Option<NaiveDate> {
    let lines = chunking::read_note_lines(path).unwrap_or_default();
    let fm_end = chunking::frontmatter_end_line(&lines);
    let mut candidates: Vec<NaiveDate> = vec![];
    if let Some(d) = chunking::extract_path_date(path)
        .and_then(|p| ack::parse_iso_date(&p))
        .filter(|d| *d <= ref_today)
    {
        candidates.push(d);
    }
    if fm_end > 0
        && let Some(d) = chunking::extract_frontmatter_date(&lines[..fm_end], true)
            .and_then(|s| ack::parse_iso_date(&s))
            .filter(|d| *d <= ref_today)
    {
        candidates.push(d);
    }
    let body = lines[fm_end.min(lines.len())..]
        .iter()
        .filter(|l| !chunking::open_marker_match(l))
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    candidates.extend(
        chunking::parse_dates(&body, true)
            .into_iter()
            .map(|(d, _)| d)
            .filter(|d| *d <= ref_today),
    );
    if let Some(m) = candidates.iter().max() {
        return Some(*m);
    }
    let mtime = std::fs::metadata(path).ok()?.modified().ok()?;
    let d = chrono::DateTime::<chrono::Local>::from(mtime).date_naive();
    (d <= ref_today).then_some(d)
}

/// One row of the context-budget table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ContextFileRow {
    pub path: String,
    pub chars: usize,
    pub bytes: u64,
    pub budget_chars: usize,
    pub ratio: f64,
    /// `ok` | `warn` | `over_budget`.
    pub status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Consolidation {
    /// `ok` | `lagging` | `no_curated_baseline`.
    pub status: String,
    pub daily_files: usize,
    pub curated_files: usize,
    pub latest_daily_date: Option<String>,
    pub latest_curated_date: Option<String>,
    pub daily_since_curated: usize,
    pub lag_days: i64,
    pub lag_threshold_days: i64,
    pub min_daily_threshold: i64,
    pub lagging: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HealthReport {
    pub context_budget_chars: usize,
    pub context_files: Vec<ContextFileRow>,
    pub consolidation: Consolidation,
    pub warnings: Vec<String>,
}

fn read_text_lossy(path: &Path) -> std::io::Result<String> {
    // Python `read_text()` uses universal newlines, so CRLF counts as one character.
    let raw = std::fs::read(path)?;
    Ok(String::from_utf8_lossy(&raw)
        .replace("\r\n", "\n")
        .replace('\r', "\n"))
}

/// Read-only Muse memory health metrics (context budget + consolidation lag).
pub fn collect_health(
    cfg: &AppConfig,
    today: Option<NaiveDate>,
    files: Option<&[PathBuf]>,
) -> Result<HealthReport> {
    let ref_today = today.unwrap_or_else(ack::today_local);
    let budget = cfg.context_budget_chars;
    let mut warnings: Vec<String> = vec![];

    let mut candidates_ctx: Vec<PathBuf> = vec![];
    if let Some(mf) = &cfg.memory_file {
        candidates_ctx.push(mf.clone());
    }
    candidates_ctx.extend(CONTEXT_FILES.iter().map(|n| cfg.root.join(n)));
    let mut seen_real: BTreeSet<PathBuf> = BTreeSet::new();
    let mut ctx_paths: Vec<PathBuf> = vec![];
    for cp in candidates_ctx {
        if cp.is_file() && seen_real.insert(config::resolve_lenient(&cp)) {
            ctx_paths.push(cp);
        }
    }

    let mut context_rows = vec![];
    for cp in &ctx_paths {
        let text = read_text_lossy(cp)?;
        let n_chars = text.chars().count();
        let n_bytes = std::fs::metadata(cp)?.len();
        let ratio = if budget > 0 {
            ((n_chars as f64 / budget as f64) * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        let rel = chunking::rel_display(cp, Some(&cfg.root));
        let status = if n_chars > budget {
            warnings.push(format!(
                "context-budget: {rel} is {n_chars} chars (exceeds {budget}-char budget; Muse may truncate the middle)"
            ));
            "over_budget"
        } else if budget > 0 && n_chars * 100 >= budget * CONTEXT_WARN_PCT {
            warnings.push(format!(
                "context-budget: {rel} is {n_chars} chars ({}% of {budget}-char budget)",
                (ratio * 100.0).round_ties_even() as i64
            ));
            "warn"
        } else {
            "ok"
        };
        context_rows.push(ContextFileRow {
            path: rel,
            chars: n_chars,
            bytes: n_bytes,
            budget_chars: budget,
            ratio,
            status: status.into(),
        });
    }

    let all_files: Vec<PathBuf> = match files {
        Some(f) => f.to_vec(),
        None => chunking::target_files(cfg),
    };
    let mem_file_rel = cfg
        .memory_file
        .as_ref()
        .filter(|m| m.exists())
        .map(|m| chunking::rel_display(m, Some(&cfg.root)));
    let mem_dir_rel = chunking::memory_dir_rel(cfg, None);
    let (mut daily_dates, mut curated_dates, mut curated_count) = (vec![], vec![], 0usize);
    for p in &all_files {
        let rel = chunking::rel_display(p, Some(&cfg.root));
        match chunking::classify_tier(&rel, mem_file_rel.as_deref(), mem_dir_rel.as_deref()) {
            "daily" => {
                if let Some(d) = chunking::extract_path_date(p)
                    .and_then(|s| ack::parse_iso_date(&s))
                    .filter(|d| *d <= ref_today)
                {
                    daily_dates.push(d);
                }
            }
            "evergreen" | "bank" => {
                curated_count += 1;
                if let Some(cd) = latest_curated_date(p, ref_today) {
                    curated_dates.push(cd);
                }
            }
            _ => {}
        }
    }

    let latest_daily = daily_dates.iter().max().copied();
    let latest_curated = curated_dates.iter().max().copied();
    let daily_since = match latest_curated {
        Some(lc) => daily_dates.iter().filter(|d| **d > lc).count(),
        None => daily_dates.len(),
    };
    let lag_days = match latest_curated {
        Some(lc) if daily_since > 0 => (ref_today - lc).num_days().max(0),
        _ => 0,
    };
    let lagging = latest_curated.is_some()
        && lag_days >= cfg.consolidation_lag_days
        && daily_since as i64 >= cfg.consolidation_min_daily;
    let no_baseline =
        latest_curated.is_none() && daily_dates.len() as i64 >= cfg.consolidation_min_daily;
    let cons_status = if lagging && let Some(lc) = latest_curated {
        warnings.push(format!(
            "consolidation-lag: {daily_since} daily log(s) across {lag_days}d since last MEMORY.md/bank update ({})",
            iso(lc)
        ));
        "lagging"
    } else if no_baseline {
        warnings.push(format!(
            "consolidation-lag: {} daily log(s) with no MEMORY.md/bank baseline date",
            daily_dates.len()
        ));
        "no_curated_baseline"
    } else {
        "ok"
    };

    Ok(HealthReport {
        context_budget_chars: budget,
        context_files: context_rows,
        consolidation: Consolidation {
            status: cons_status.into(),
            daily_files: daily_dates.len(),
            curated_files: curated_count,
            latest_daily_date: latest_daily.map(iso),
            latest_curated_date: latest_curated.map(iso),
            daily_since_curated: daily_since,
            lag_days,
            lag_threshold_days: cfg.consolidation_lag_days,
            min_daily_threshold: cfg.consolidation_min_daily,
            lagging,
        },
        warnings,
    })
}

/// Unified status payload shared by CLI `status` and MCP `memory_status` (keys identical to Python).
pub fn collect_status(cfg: &AppConfig, check_fts: bool, today: Option<NaiveDate>) -> Result<Value> {
    let files = chunking::target_files(cfg);
    let total_bytes: u64 = files
        .iter()
        .filter(|p| p.exists())
        .filter_map(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .sum();
    let ref_today = today.unwrap_or_else(ack::today_local);
    let mut warnings: Vec<String> = vec![];
    let (mut idx_err, mut idx_st): (Option<String>, Option<Value>) = (None, None);
    match crate::db::inspect_index_status(cfg, &files, check_fts) {
        Ok(v) => idx_st = Some(v),
        Err(e @ (Error::Sqlite(_) | Error::Schema(_) | Error::Invalid(_) | Error::Other(_))) => {
            warnings.push(format!("index: {e}"));
            idx_err = Some(e.to_string());
        }
        Err(e) => return Err(e),
    }
    if let Some(st) = &idx_st
        && st.get("fts_ok") == Some(&Value::Bool(false))
    {
        warnings.push("index: FTS5 integrity-check failed; run `mboost index --full`".into());
    }
    let cache_st = crate::embeddings::inspect_model_cache(cfg)?;
    let str_list = |k: &str| -> Vec<String> {
        cache_st
            .get(k)
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    };
    let (missing, residue) = (str_list("missing"), str_list("residue"));
    let is_fts_only_idx = idx_st
        .as_ref()
        .and_then(|st| st.get("model_name"))
        .and_then(Value::as_str)
        == Some(crate::db::FTS_ONLY_MODEL_NAME);
    if !missing.is_empty() && !is_fts_only_idx {
        warnings.push(format!("model-cache missing: {}", missing.join(", ")));
    }
    if !residue.is_empty() {
        warnings.push(format!(
            "model-cache residue detected: {}",
            residue.join(", ")
        ));
    }
    let ack_info = match ack::load_acks(&cfg.lint_ack_file(), true) {
        Ok(acks) => {
            let act = acks
                .values()
                .filter(|e| ack::is_ack_active(e, ref_today))
                .count();
            json!({"ok": true, "active": act, "expired": acks.len() - act})
        }
        Err(e) => {
            warnings.push(format!("lint-ack: {e}"));
            json!({"ok": false, "error": e.to_string()})
        }
    };
    if let Some(st) = &idx_st
        && st
            .get("over_chunk_limit")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    {
        warnings.push(format!(
            "chunk count ({}) exceeds recommended limit ({})",
            st.get("chunks").map(|c| c.to_string()).unwrap_or_default(),
            config::MAX_RECOMMENDED_CHUNKS
        ));
    }
    let spec = cfg.model_spec()?;
    let health = collect_health(cfg, Some(ref_today), Some(&files))?;
    warnings.extend(health.warnings.iter().cloned());
    Ok(json!({
        "today": iso(ref_today),
        "corpus": {"root": cfg.root.to_string_lossy(), "files": files.len(), "bytes": total_bytes},
        "model": {
            "key": spec.key,
            "name": spec.name,
            "dim": spec.dim,
            "pooling": spec.pooling,
            "is_default": spec.key == config::DEFAULT_MODEL,
        },
        "index": match idx_st { Some(v) => v, None => json!({"error": idx_err}) },
        "model_cache": cache_st,
        "lint_ack": ack_info,
        "health": serde_json::to_value(&health)?,
        "warnings": warnings,
    }))
}

/// One lint finding (candidate / upcoming OPEN / stale).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LintRecord {
    pub ack_id: String,
    pub path: String,
    pub line: usize,
    pub doc_date: Option<String>,
    pub heading: String,
    pub heading_path: String,
    pub occurrence: usize,
    pub text: String,
    /// `open_overdue` | `open_today` | `open_no_deadline` | `upcoming_open` | `heuristic_deadline` |
    /// `heuristic_pending` | `stale`.
    pub kind: String,
    pub priority: Option<i64>,
    #[serde(serialize_with = "ser_opt_date")]
    pub date: Option<NaiveDate>,
    pub why: String,
    /// Set on records moved to `acked_*` by [`ack::apply_acks`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ack: Option<AckEntry>,
}

/// Result of [`collect_lint`].
#[derive(Debug, Clone, Serialize)]
pub struct LintData {
    #[serde(serialize_with = "ser_date")]
    pub today: NaiveDate,
    /// `conventions` | `heuristics`.
    pub mode: String,
    pub only_open: bool,
    pub excluded_done: usize,
    pub acked_count: usize,
    pub acked_candidates: Vec<LintRecord>,
    pub acked_upcoming_open: Vec<LintRecord>,
    pub acked_stale: Vec<LintRecord>,
    pub candidates: Vec<LintRecord>,
    pub upcoming_open: Vec<LintRecord>,
    pub stale: Vec<LintRecord>,
    pub health: Option<HealthReport>,
}

/// Inputs of [`collect_lint`]. At least one of `cfg` / `files` is required.
#[derive(Debug, Clone, Default)]
pub struct LintOptions<'a> {
    pub cfg: Option<&'a AppConfig>,
    pub today: Option<NaiveDate>,
    pub files: Option<&'a [PathBuf]>,
    /// Display root for relative paths (defaults to `cfg.root`).
    pub root: Option<&'a Path>,
    pub ack_file: Option<&'a Path>,
    pub no_ack: bool,
    pub heuristics: bool,
    pub only_open: bool,
    pub include_bank: bool,
}

/// Scan the corpus and classify lint candidates (see Python `collect_lint`).
pub fn collect_lint(opts: &LintOptions) -> Result<LintData> {
    let app_cfg = opts.cfg;
    if app_cfg.is_none() && opts.files.is_none() {
        return Err(Error::invalid(
            "collect_lint requires a config or an explicit file list",
        ));
    }
    let display_root: Option<&Path> = opts.root.or(app_cfg.map(|c| c.root.as_path()));
    let all_files: Vec<PathBuf> = match (opts.files, app_cfg) {
        (Some(f), _) => f.to_vec(),
        (None, Some(c)) => chunking::target_files(c),
        (None, None) => vec![],
    };
    let file_list: Vec<&PathBuf> = match (opts.files, app_cfg) {
        (None, Some(c)) => all_files
            .iter()
            .filter(|p| !is_lint_excluded(p, c, opts.include_bank))
            .collect(),
        _ => all_files.iter().collect(),
    };
    let today = opts.today.unwrap_or_else(ack::today_local);
    let run_heur = opts.heuristics && !opts.only_open;
    let (mut excluded_done, mut candidates, mut upcoming_open, mut stale) =
        (0usize, vec![], vec![], vec![]);

    for p in file_list {
        let rp = chunking::rel_display(p, display_root);
        let lines = chunking::read_note_lines(p)?;
        let ctx_date = p
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(chunking::daily_file_date);
        let path_date = ctx_date.map(iso).or_else(|| chunking::extract_path_date(p));
        let fm_end = chunking::frontmatter_end_line(&lines);
        let fm_date = if fm_end > 0 {
            chunking::extract_frontmatter_date(&lines[..fm_end], false)
        } else {
            None
        };

        for c in ack::iter_line_ack_contexts(&lines) {
            let line = c.line.as_str();
            if line.contains('✅')
                || CHECK_DONE_RE.is_match(line)
                || (chunking::done_marker_search(line) && !EN_NEGATED_COMPLETION_RE.is_match(line))
            {
                excluded_done += 1;
                continue;
            }
            let doc_date = path_date
                .clone()
                .or_else(|| chunking::extract_heading_date(&c.heading_path))
                .or_else(|| fm_date.clone());
            let base = LintRecord {
                ack_id: ack::ack_key(&rp, line, Some(&c.heading_path), c.occurrence)?,
                path: rp.clone(),
                line: c.line_no,
                doc_date: doc_date.clone(),
                heading: c.heading.clone(),
                heading_path: c.heading_path.clone(),
                occurrence: c.occurrence,
                text: line.to_string(),
                kind: String::new(),
                priority: None,
                date: None,
                why: String::new(),
                ack: None,
            };
            if chunking::open_marker_match(line) {
                let dl = OPEN_DEADLINE_RE
                    .captures(line)
                    .and_then(|m| chunking::parse_dates(&m[1], false).first().map(|(d, _)| *d));
                if let Some(dl) = dl {
                    if dl <= today {
                        let is_today = dl == today;
                        candidates.push(LintRecord {
                            kind: if is_today {
                                "open_today"
                            } else {
                                "open_overdue"
                            }
                            .into(),
                            priority: Some(0),
                            date: Some(dl),
                            why: format!(
                                "⏳ OPEN {} ({})",
                                if is_today { "due today" } else { "overdue" },
                                iso(dl)
                            ),
                            ..base
                        });
                    } else {
                        upcoming_open.push(LintRecord {
                            kind: "upcoming_open".into(),
                            date: Some(dl),
                            why: format!(
                                "⏳ OPEN (due {}, {}d left)",
                                iso(dl),
                                (dl - today).num_days()
                            ),
                            ..base
                        });
                    }
                } else {
                    let age_note = match &doc_date {
                        Some(dd) => match ack::parse_iso_date(dd) {
                            Some(d) => format!(", logged {dd} / {}d ago", (today - d).num_days()),
                            None => format!(", logged {dd}"),
                        },
                        None => String::new(),
                    };
                    candidates.push(LintRecord {
                        kind: "open_no_deadline".into(),
                        priority: Some(1),
                        why: format!("⏳ OPEN (no deadline{age_note})"),
                        ..base
                    });
                }
                continue;
            }
            if !run_heur {
                continue;
            }
            let clean_dated = chunking::parse_dates(line, true);
            let clean_past: Vec<(NaiveDate, usize)> = clean_dated
                .iter()
                .copied()
                .filter(|(d, _)| *d < today)
                .collect();
            if !clean_past.is_empty() && PENDING_RE.is_match(line) {
                if is_completed_line(line, 0) {
                    excluded_done += 1;
                    continue;
                }
                let chars: Vec<char> = line.chars().collect();
                let near = clean_past.iter().any(|(_, pos)| {
                    let pc = char_idx(line, *pos);
                    let slice: String = chars
                        [pc.saturating_sub(40).min(chars.len())..(pc + 40).min(chars.len())]
                        .iter()
                        .collect();
                    let low = slice.to_lowercase();
                    DEADLINE_WORDS.iter().any(|w| low.contains(w))
                });
                let d_min = clean_past.iter().map(|(d, _)| *d).min().unwrap_or(today);
                candidates.push(LintRecord {
                    kind: if near {
                        "heuristic_deadline"
                    } else {
                        "heuristic_pending"
                    }
                    .into(),
                    priority: Some(if near { 2 } else { 3 }),
                    date: Some(d_min),
                    why: format!(
                        "Past date {} + pending wording{}",
                        iso(d_min),
                        if near { " (deadline nearby)" } else { "" }
                    ),
                    ..base
                });
                continue;
            }
            let obs = clean_dated
                .iter()
                .map(|(d, _)| *d)
                .filter(|d| *d <= today)
                .max();
            let reference = match (ctx_date, obs) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            if let Some(r) = reference
                && (today - r).num_days() >= 30
            {
                let last = STALE_RE.find_iter(line).last();
                if let Some(m) = last
                    && !is_completed_line(line, char_idx(line, m.start()))
                {
                    stale.push(LintRecord {
                        kind: "stale".into(),
                        doc_date: Some(iso(r)),
                        why: format!("Context date {} (>=30d old) + ongoing wording", iso(r)),
                        ..base
                    });
                }
            }
        }
    }

    candidates.sort_by_key(|c: &LintRecord| {
        (
            c.priority.unwrap_or(99),
            c.date.unwrap_or(NaiveDate::MAX),
            c.doc_date.clone().unwrap_or_default(),
            c.path.clone(),
            c.line,
        )
    });
    upcoming_open
        .sort_by_key(|c: &LintRecord| (c.date.unwrap_or(NaiveDate::MAX), c.path.clone(), c.line));
    let health = match app_cfg {
        Some(c) => Some(collect_health(c, Some(today), Some(&all_files))?),
        None => None,
    };
    let data = LintData {
        today,
        mode: if run_heur {
            "heuristics"
        } else {
            "conventions"
        }
        .into(),
        only_open: opts.only_open,
        excluded_done,
        acked_count: 0,
        acked_candidates: vec![],
        acked_upcoming_open: vec![],
        acked_stale: vec![],
        candidates,
        upcoming_open,
        stale,
        health,
    };
    let resolved_ack: Option<PathBuf> = if opts.no_ack {
        None
    } else {
        opts.ack_file
            .map(Path::to_path_buf)
            .or_else(|| app_cfg.map(|c| c.lint_ack_file()))
    };
    match resolved_ack {
        Some(f) => Ok(ack::apply_acks(
            data,
            &ack::load_acks(&f, false)?,
            Some(today),
        )),
        None => Ok(data),
    }
}

fn select_items(data: &LintData, only_action: bool, only_open: bool) -> Vec<&LintRecord> {
    let items: Vec<&LintRecord> = data
        .candidates
        .iter()
        .filter(|c| !only_open || c.kind.starts_with("open_"))
        .collect();
    if only_action && (data.mode == "conventions" || only_open) {
        items
            .into_iter()
            .filter(|c| c.priority.unwrap_or(99) == 0)
            .collect()
    } else {
        items
    }
}

fn ser_record(c: &LintRecord, with_prio: bool) -> Value {
    let mut row = json!({
        "ack_id": c.ack_id,
        "path": c.path,
        "line": c.line,
        "date": c.date.map(iso),
        "doc_date": c.doc_date,
        "kind": c.kind,
        "heading": c.heading,
        "why": c.why,
        "text": c.text.trim(),
    });
    if with_prio {
        row["priority"] = json!(c.priority);
    }
    row
}

/// Render the JSON payload (`json.dumps(..., ensure_ascii=False, indent=2)`-compatible key order).
pub fn render_lint_json(data: &LintData, only_action: bool, only_open: bool) -> Result<String> {
    let stale: &[LintRecord] = if only_open { &[] } else { &data.stale };
    let selected = select_items(data, only_action, only_open);
    let cands = &data.candidates;
    let count_kind = |kinds: &[&str]| {
        cands
            .iter()
            .filter(|c| kinds.contains(&c.kind.as_str()))
            .count()
    };
    let mut payload = json!({
        "today": iso(data.today),
        "mode": data.mode,
        "only_action": only_action,
        "only_open": only_open || data.only_open,
        "summary": {
            "mode": data.mode,
            "excluded_done": data.excluded_done,
            "acked_count": data.acked_count,
            "candidates_total": cands.len(),
            "returned_items": selected.len(),
            "open_overdue_or_today": count_kind(&["open_overdue", "open_today"]),
            "open_no_deadline": count_kind(&["open_no_deadline"]),
            "upcoming_open_count": data.upcoming_open.len(),
            "stale_count": stale.len(),
        },
        "items": selected.iter().map(|c| ser_record(c, true)).collect::<Vec<_>>(),
    });
    if !only_action {
        payload["upcoming_open"] = Value::Array(
            data.upcoming_open
                .iter()
                .map(|u| ser_record(u, false))
                .collect(),
        );
        payload["stale"] = Value::Array(
            stale
                .iter()
                .map(|s| {
                    json!({
                        "ack_id": s.ack_id,
                        "path": s.path,
                        "line": s.line,
                        "doc_date": s.doc_date,
                        "kind": if s.kind.is_empty() { "stale" } else { s.kind.as_str() },
                        "why": s.why,
                        "text": s.text.trim(),
                    })
                })
                .collect(),
        );
        if let Some(h) = &data.health {
            payload["health"] = serde_json::to_value(h)?;
        }
    }
    Ok(serde_json::to_string_pretty(&payload)?)
}

fn push_section(out: &mut Vec<String>, title: &str, rows: &[&LintRecord]) {
    out.push(title.to_string());
    out.push(String::new());
    if rows.is_empty() {
        out.push("(none)".into());
    }
    for r in rows {
        let snippet: String = r.text.trim().chars().take(200).collect();
        out.push(format!(
            "- `{}:{}` [{}] — {}\n  > {}",
            r.path, r.line, r.ack_id, r.why, snippet
        ));
    }
    out.push(String::new());
}

/// Render the Markdown report (identical to Python `render_lint_report`).
pub fn render_lint_report(data: &LintData, only_action: bool, only_open: bool) -> String {
    let mode = data.mode.as_str();
    let cands = &data.candidates;
    let upcoming: Vec<&LintRecord> = data.upcoming_open.iter().collect();
    let stale: Vec<&LintRecord> = if only_open {
        vec![]
    } else {
        data.stale.iter().collect()
    };
    let selected = select_items(data, only_action, only_open);
    let count_kind = |kinds: &[&str]| {
        cands
            .iter()
            .filter(|c| kinds.contains(&c.kind.as_str()))
            .count()
    };
    let mut out: Vec<String> = vec![
        format!(
            "# muse-memory lint report ({} / mode={mode})",
            iso(data.today)
        ),
        String::new(),
        format!(
            "- ⏳ OPEN overdue / due today: {}",
            count_kind(&["open_overdue", "open_today"])
        ),
        format!(
            "- ⏳ OPEN no deadline: {}",
            count_kind(&["open_no_deadline"])
        ),
        format!("- ⏳ OPEN upcoming: {}", upcoming.len()),
    ];
    if mode == "heuristics" && !only_open {
        let n_heur = cands
            .iter()
            .filter(|c| c.kind.starts_with("heuristic_"))
            .count();
        out.push(format!(
            "- Heuristic candidates: {n_heur} / Stale candidates: {}",
            stale.len()
        ));
    }
    if data.acked_count > 0 {
        out.push(format!("- Suppressed by lint-ack: {}", data.acked_count));
    }
    out.push(String::new());

    let of_kind = |kinds: &[&str]| -> Vec<&LintRecord> {
        selected
            .iter()
            .copied()
            .filter(|c| kinds.contains(&c.kind.as_str()))
            .collect()
    };
    push_section(
        &mut out,
        "## 1. ⏳ OPEN — Overdue / Due Today",
        &of_kind(&["open_overdue", "open_today"]),
    );
    let heur: Vec<&LintRecord> = selected
        .iter()
        .copied()
        .filter(|c| c.kind.starts_with("heuristic_"))
        .collect();
    if !only_action {
        push_section(
            &mut out,
            "## 2. ⏳ OPEN — No Deadline",
            &of_kind(&["open_no_deadline"]),
        );
        if !upcoming.is_empty() {
            push_section(&mut out, "## 3. ⏳ OPEN — Upcoming (Reference)", &upcoming);
        }
        if !heur.is_empty() {
            push_section(
                &mut out,
                "## 4. Heuristic Candidates (Historical Review)",
                &heur,
            );
        }
        if !stale.is_empty() {
            push_section(
                &mut out,
                "## 5. Stale Candidates (Context >=30d Old + Ongoing Wording)",
                &stale,
            );
        }
    } else if !heur.is_empty() {
        push_section(&mut out, "## 2. Heuristic Candidates", &heur);
    }
    if !only_action
        && let Some(h) = &data.health
        && !h.warnings.is_empty()
    {
        out.push("## Health Warnings".into());
        out.push(String::new());
        out.extend(h.warnings.iter().map(|w| format!("- {w}")));
        out.push(String::new());
    }
    format!("{}\n", out.join("\n").trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_logic_protects_negations() {
        assert!(is_completed_line(
            "- 2026-10-10 の件は送信済みで完了しました。",
            0
        ));
        assert!(!is_completed_line(
            "- 2026-10-10 までに提出予定（未完了）",
            0
        ));
        assert!(!is_completed_line(
            "- Beacon checklist NOT DONE yet (waiting on Alex)",
            0
        ));
        assert!(!is_completed_line(
            "Audit report is not yet completed (pending review)",
            0
        ));
        assert!(is_completed_line(
            "Harbor invoice was submitted and closed.",
            0
        ));
        assert!(!is_completed_line(
            "- 2026-10-10 の件はまだ送信していないので未確認",
            0
        ));
    }

    #[test]
    fn negated_regex_compiles_and_blanks() {
        assert_eq!(blank_matches(&NEGATED_COMPLETION_RE, "未完了"), "   ");
    }
}
