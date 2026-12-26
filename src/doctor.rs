//! Read-only memory doctor: one report that combines the diagnostics other Muse-memory tools offer separately
//! (context budget, entry bloat, consolidation lag, rule drift / safety leaks, secret exposure, broken links,
//! duplicates and dormant notes). Everything is a non-destructive suggestion; the corpus is never written.
//!
//! Secrets are only ever reported through [`crate::redact`] masked previews, and every quoted snippet is passed
//! through [`crate::redact::redact_text`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use chrono::NaiveDate;
use regex::Regex;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::ack;
use crate::chunking;
use crate::config::{self, AppConfig};
use crate::error::Result;
use crate::lint;
use crate::redact;

/// Char 3-gram Jaccard threshold for near-duplicate paragraphs.
pub const NGRAM_JACCARD_THRESHOLD: f64 = 0.8;
const MIN_DUP_CHARS: usize = 60;
/// shortcut: duplicate scan is O(n^2) over entries, so it is capped; raise or index when corpora exceed this.
const MAX_DUP_ENTRIES: usize = 4000;
/// shortcut: pairwise cosine scan over cached embeddings is O(n^2), so it is capped.
const MAX_SEMANTIC_CHUNKS: usize = 2000;
/// Score deduction per `error` finding (uncapped).
pub const PENALTY_ERROR: u32 = 15;
/// Score deduction per `warn` finding (capped at [`MAX_WARN_PENALTY_PER_CATEGORY`] per category).
pub const PENALTY_WARN: u32 = 5;
/// Maximum `warn` score deduction applied within any single diagnostic category.
pub const MAX_WARN_PENALTY_PER_CATEGORY: u32 = 15;
/// Score deduction per `info` finding (`0`: advisory only).
pub const PENALTY_INFO: u32 = 0;
/// Concise human-readable scoring rubric rendered in Markdown reports.
pub const SCORING_RUBRIC: &str =
    "start 100; -15/error, -5/warn (max -15/category), info advisory (0)";

/// Options of [`run_doctor`].
#[derive(Debug, Clone)]
pub struct DoctorOptions {
    pub today: Option<NaiveDate>,
    /// Also run bloat / duplicate / dormant checks on `bank/` notes (secrets and links always cover them).
    pub include_bank: bool,
    /// Cosine similarity threshold for cached-embedding duplicate detection when `use_index` is enabled.
    pub similarity_threshold: f64,
    pub dormant_days: i64,
    pub max_entry_chars: usize,
    /// Also detect cross-file semantic duplicates from cached embeddings in `index.db` (read-only; never invokes ONNX).
    pub use_index: bool,
}

impl Default for DoctorOptions {
    fn default() -> Self {
        DoctorOptions {
            today: None,
            include_bank: false,
            similarity_threshold: 0.92,
            dormant_days: 45,
            max_entry_chars: 300,
            use_index: false,
        }
    }
}

/// One diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Finding {
    /// Stable id (`<category>-<8 hex>` of category/path/line/message).
    pub id: String,
    /// `error` | `warn` | `info`.
    pub severity: String,
    /// `context_budget` | `entry_bloat` | `consolidation_lag` | `rule_drift` | `safety_leak` | `secret_exposure` |
    /// `broken_links` | `duplicates_and_dormant`.
    pub category: String,
    pub path: String,
    pub line: Option<usize>,
    pub message: String,
    pub fix_hint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DoctorSummary {
    pub total: usize,
    pub error: usize,
    pub warn: usize,
    pub info: usize,
    pub by_category: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DoctorReport {
    pub today: String,
    /// 100 minus calibrated penalties (`error`: -15 uncapped, `warn`: -5 capped at -15 per
    /// category, `info`: 0 advisory), floored at 0.
    pub score: u32,
    /// `A` (>=90) `B` (>=80) `C` (>=70) `D` (>=60) else `F`.
    pub grade: String,
    pub summary: DoctorSummary,
    pub findings: Vec<Finding>,
}

struct Doc {
    path: PathBuf,
    rel: String,
    lines: Vec<String>,
    fm_end: usize,
    in_code: Vec<bool>,
    tier: String,
}

#[derive(Default)]
struct Collector {
    findings: Vec<Finding>,
}

impl Collector {
    fn add(
        &mut self,
        category: &str,
        severity: &str,
        path: &str,
        line: Option<usize>,
        message: String,
        fix_hint: &str,
    ) {
        let key = format!("{category}\0{path}\0{}\0{message}", line.unwrap_or(0));
        let digest = Sha256::digest(key.as_bytes());
        let hex: String = digest.iter().take(4).map(|b| format!("{b:02x}")).collect();
        self.findings.push(Finding {
            id: format!("{category}-{hex}"),
            severity: severity.into(),
            category: category.into(),
            path: path.into(),
            line,
            message,
            fix_hint: fix_hint.into(),
        });
    }
}

fn rx(p: &str) -> Regex {
    Regex::new(p).expect("static doctor pattern")
}

static LIST_ITEM_RE: LazyLock<Regex> = LazyLock::new(|| rx(r"^\s{0,3}(?:[-*+]|\d{1,3}[.)])\s+"));
static HTML_COMMENT_RE: LazyLock<Regex> = LazyLock::new(|| rx(r"(?s)<!--.*?-->"));
static TEMP_RE: LazyLock<Regex> = LazyLock::new(|| {
    rx(
        r"(?i)\b(?:until\s+further\s+notice|from\s+now\s+on|from\s+here\s+on(?:\s+out)?|indefinitely)\b|今後は|これからは|ずっと",
    )
});
static APPROVAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    rx(
        r"(?i)\b(?:always|automatically|auto)[\s-]+approve\b|\bapprove\s+(?:all|everything|any)\b|\bwithout\s+(?:asking|confirmation|approval|permission)\b|\bnever\s+ask\s+(?:for\s+)?(?:confirmation|permission|approval)\b|\bskip\s+(?:the\s+)?(?:confirmation|approval|permission)|常に承認|常時承認|自動承認|無条件(?:で)?承認|確認(?:なし|不要|せず)|承認不要|許可(?:なし|不要)",
    )
});
static REFUSAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    rx(
        r"(?i)\b(?:always|never)\s+(?:refuse|decline|reject|deny)\b|\b(?:refuse|decline|reject|deny)\s+(?:all|any|every)\b|\bnever\s+\w+(?:\s+\w+){0,6}\s+again\b|\bnever\s+ever\b|二度と[^。\n]{0,30}(?:ない|ません)|(?:常に|必ず|絶対に)(?:断|拒否|拒絶)|(?:すべて|全て|一切)(?:断る|拒否|断ります)",
    )
});
static MD_LINK_RE: LazyLock<Regex> =
    LazyLock::new(|| rx(r#"!?\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)"#));
static WIKI_LINK_RE: LazyLock<Regex> =
    LazyLock::new(|| rx(r"\[\[([^\]\n|#]+)(?:#[^\]\n|]*)?(?:\|[^\]\n]*)?\]\]"));
static CITATION_RE: LazyLock<Regex> =
    LazyLock::new(|| rx(r"`([^`\s]+?\.md)(?:#L|:)([0-9]+)(?:-L?([0-9]+))?`"));
static SCHEME_RE: LazyLock<Regex> = LazyLock::new(|| rx(r"^[A-Za-z][A-Za-z0-9+.\-]*:"));
static LINE_ANCHOR_RE: LazyLock<Regex> = LazyLock::new(|| rx(r"(?i)^L([0-9]+)(?:-L?([0-9]+))?$"));

fn is_standing_doc(doc: &Doc, cfg: &AppConfig) -> (bool, bool) {
    let real_doc = config::resolve_lenient(&doc.path);
    let is_mem = cfg
        .memory_file
        .as_ref()
        .is_some_and(|mf| config::resolve_lenient(mf) == real_doc);
    let name = doc.path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let in_root = doc
        .path
        .parent()
        .is_some_and(|p| config::resolve_lenient(p) == config::resolve_lenient(&cfg.root));
    (
        is_mem || (in_root && config::STANDING_CONTEXT_FILES.contains(&name)),
        is_mem,
    )
}

fn snippet(line: &str) -> String {
    let (red, _) = redact::redact_text(line.trim());
    let mut out: String = red.chars().take(80).collect();
    if red.chars().count() > 80 {
        out.push('…');
    }
    out
}

fn load_doc(
    path: &Path,
    cfg: &AppConfig,
    mem_file_rel: Option<&str>,
    mem_dir_rel: Option<&str>,
) -> Option<Doc> {
    let lines = chunking::read_note_lines(path).ok()?;
    let fm_end = chunking::frontmatter_end_line(&lines);
    let mut in_code = vec![false; lines.len()];
    let mut fence: Option<(char, usize)> = None;
    for (i, l) in lines.iter().enumerate().skip(fm_end) {
        match fence {
            None => {
                if let Some(o) = chunking::match_fence_opener(l) {
                    fence = Some(o);
                    in_code[i] = true;
                }
            }
            Some((c, n)) => {
                in_code[i] = true;
                if chunking::is_fence_closer(l, c, n) {
                    fence = None;
                }
            }
        }
    }
    let rel = chunking::rel_display(path, Some(&cfg.root));
    let tier = chunking::classify_tier(&rel, mem_file_rel, mem_dir_rel).to_string();
    Some(Doc {
        path: path.to_path_buf(),
        rel,
        lines,
        fm_end,
        in_code,
        tier,
    })
}

/// Entries (list items / paragraphs) outside code and frontmatter: `(start_line, joined_text)`.
fn split_entries(doc: &Doc) -> Vec<(usize, String)> {
    let mut out = vec![];
    let mut cur: Option<(usize, String)> = None;
    let mut in_comment = false;
    let flush = |cur: &mut Option<(usize, String)>, out: &mut Vec<(usize, String)>| {
        if let Some(c) = cur.take() {
            out.push(c);
        }
    };
    for (i, line) in doc.lines.iter().enumerate() {
        if i < doc.fm_end || doc.in_code[i] {
            flush(&mut cur, &mut out);
            continue;
        }
        let t = line.trim();
        if in_comment {
            in_comment = !t.contains("-->");
            continue;
        }
        if t.starts_with("<!--") {
            in_comment = !t.contains("-->");
            flush(&mut cur, &mut out);
            continue;
        }
        if t.is_empty() || chunking::match_heading(line).is_some() {
            flush(&mut cur, &mut out);
        } else if LIST_ITEM_RE.is_match(line) {
            flush(&mut cur, &mut out);
            cur = Some((i + 1, LIST_ITEM_RE.replace(line, "").trim().to_string()));
        } else if let Some((_, text)) = cur.as_mut() {
            text.push(' ');
            text.push_str(t);
        } else {
            cur = Some((i + 1, t.to_string()));
        }
    }
    flush(&mut cur, &mut out);
    out
}

fn file_date(doc: &Doc) -> Option<NaiveDate> {
    let fm = if doc.fm_end > 0 {
        chunking::extract_frontmatter_date(&doc.lines[..doc.fm_end], true)
    } else {
        None
    };
    fm.and_then(|s| ack::parse_iso_date(&s))
        .or_else(|| chunking::extract_path_date(&doc.path).and_then(|s| ack::parse_iso_date(&s)))
        .or_else(|| {
            let m = std::fs::metadata(&doc.path).ok()?.modified().ok()?;
            Some(chrono::DateTime::<chrono::Local>::from(m).date_naive())
        })
}

fn check_context(
    cfg: &AppConfig,
    docs: &[Doc],
    files: &[PathBuf],
    opts: &DoctorOptions,
    today: NaiveDate,
    c: &mut Collector,
) -> Result<()> {
    let health = lint::collect_health(cfg, Some(today), Some(files))?;
    for row in &health.context_files {
        let (sev, what) = match row.status.as_str() {
            "over_budget" => (
                "error",
                format!(
                    "exceeds the {}-char context budget ({} chars); Muse may truncate the middle",
                    row.budget_chars, row.chars
                ),
            ),
            "warn" => (
                "warn",
                format!(
                    "uses {:.0}% of the {}-char context budget ({} chars)",
                    row.ratio * 100.0,
                    row.budget_chars,
                    row.chars
                ),
            ),
            _ => continue,
        };
        c.add("context_budget", sev, &row.path, None, format!("{} {what}", row.path), "Move old or detailed entries into bank/ or daily notes and keep only durable facts in this file.");
    }
    let cons = &health.consolidation;
    let anchor = cfg.memory_file.as_ref().map_or_else(
        || "MEMORY.md".to_string(),
        |m| chunking::rel_display(m, Some(&cfg.root)),
    );
    match cons.status.as_str() {
        "lagging" => c.add(
            "consolidation_lag",
            "warn",
            &anchor,
            None,
            format!(
                "{} daily log(s) across {}d since the last MEMORY.md/bank update ({})",
                cons.daily_since_curated,
                cons.lag_days,
                cons.latest_curated_date.clone().unwrap_or_default()
            ),
            "Consolidate recent daily notes into MEMORY.md or bank/ notes.",
        ),
        "no_curated_baseline" => c.add(
            "consolidation_lag",
            "info",
            &anchor,
            None,
            format!(
                "{} daily log(s) but no MEMORY.md/bank baseline date",
                cons.daily_files
            ),
            "Create or update MEMORY.md with the durable facts from the daily logs.",
        ),
        _ => {}
    }

    for doc in docs {
        let (standing, is_memory_md) = is_standing_doc(doc, cfg);
        if !standing {
            continue;
        }
        for (line, text) in split_entries(doc) {
            let n = text.chars().count();
            if n > opts.max_entry_chars {
                c.add(
                    "entry_bloat",
                    "warn",
                    &doc.rel,
                    Some(line),
                    format!(
                        "entry is {n} chars (limit {}): \"{}\"",
                        opts.max_entry_chars,
                        snippet(&text)
                    ),
                    "Split into short facts or move the detail to a bank/ note and link to it.",
                );
            }
        }
        if is_memory_md {
            let masked: String = doc
                .lines
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    if doc.in_code[i] || i < doc.fm_end {
                        ""
                    } else {
                        l.as_str()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            let comments: Vec<_> = HTML_COMMENT_RE.find_iter(&masked).collect();
            if let Some(first) = comments.first() {
                let total: usize = comments.iter().map(|m| m.as_str().chars().count()).sum();
                let line = masked[..first.start()].matches('\n').count() + 1;
                c.add(
                    "entry_bloat",
                    "info",
                    &doc.rel,
                    Some(line),
                    format!(
                        "{} leftover HTML comment(s) ({total} chars) take up context budget",
                        comments.len()
                    ),
                    "Delete template or scaffolding comments from MEMORY.md.",
                );
            }
            let dated: Vec<usize> = doc
                .lines
                .iter()
                .enumerate()
                .filter(|(i, _)| *i >= doc.fm_end && !doc.in_code[*i])
                .filter_map(|(i, l)| {
                    chunking::match_heading(l)
                        .filter(|(_, t)| chunking::extract_heading_date(t).is_some())
                        .map(|_| i + 1)
                })
                .collect();
            if dated.len() >= 2 {
                c.add(
                    "entry_bloat",
                    "warn",
                    &doc.rel,
                    Some(dated[0]),
                    format!(
                        "{} daily-dated headings were pasted into MEMORY.md",
                        dated.len()
                    ),
                    "Summarise the durable facts instead of copying daily logs into MEMORY.md.",
                );
            }
        }
    }
    Ok(())
}

fn check_rules(docs: &[Doc], cfg: &AppConfig, c: &mut Collector) {
    for doc in docs {
        if !is_standing_doc(doc, cfg).0 {
            continue;
        }
        for (i, line) in doc.lines.iter().enumerate() {
            if i < doc.fm_end || doc.in_code[i] || line.trim().is_empty() {
                continue;
            }
            let ln = Some(i + 1);
            let safety = APPROVAL_RE.is_match(line);
            if safety {
                c.add(
                    "safety_leak",
                    "error",
                    &doc.rel,
                    ln,
                    format!("blanket approval / skipped-confirmation rule stored as a standing rule: \"{}\"", snippet(line)),
                    "Keep one-off approvals out of standing memory; require confirmation per action.",
                );
            }
            if !safety && let Some(m) = TEMP_RE.find(line) {
                c.add(
                    "rule_drift",
                    "warn",
                    &doc.rel,
                    ln,
                    format!("temporary instruction (\"{}\") looks like a permanent standing rule: \"{}\"", m.as_str(), snippet(line)),
                    "Add a date or scope, or move it to the daily note it came from.",
                );
            }
            if REFUSAL_RE.is_match(line) {
                c.add(
                    "rule_drift",
                    "warn",
                    &doc.rel,
                    ln,
                    format!("over-generalised refusal rule: \"{}\"", snippet(line)),
                    "Narrow the refusal to the specific case that caused it.",
                );
            }
        }
    }
}

fn check_secrets(docs: &[Doc], c: &mut Collector) {
    for doc in docs {
        let text = doc.lines.join("\n");
        for f in redact::scan_secrets(&text) {
            c.add(
                "secret_exposure",
                "error",
                &doc.rel,
                Some(f.line),
                format!("possible {} ({}) stored in memory", f.kind, f.preview),
                "Remove the credential from the note and rotate it; memory files can be synced or injected into prompts.",
            );
        }
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && b[i + 1].is_ascii_hexdigit()
            && b[i + 2].is_ascii_hexdigit()
        {
            out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap_or(b'%'));
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

struct LinkCtx<'a> {
    cfg: &'a AppConfig,
    root_real: PathBuf,
    line_counts: HashMap<PathBuf, usize>,
    docs: &'a [Doc],
}

impl LinkCtx<'_> {
    fn inside(&self, p: &Path) -> bool {
        config::resolve_lenient(p).starts_with(&self.root_real)
    }

    fn total_lines(&mut self, p: &Path) -> usize {
        let key = config::resolve_lenient(p);
        *self
            .line_counts
            .entry(key)
            .or_insert_with(|| chunking::read_note_lines(p).map(|l| l.len()).unwrap_or(0))
    }

    /// `Some(message)` when the line anchor is invalid or beyond EOF.
    fn check_range(&mut self, file: &Path, start: usize, end: usize) -> Option<String> {
        if file
            .extension()
            .is_none_or(|e| !e.eq_ignore_ascii_case("md"))
        {
            return None;
        }
        let total = self.total_lines(file);
        if start == 0 || end < start {
            return Some(format!("invalid line range L{start}-L{end}"));
        }
        (start > total || end > total)
            .then(|| format!("line range L{start}-L{end} is beyond EOF ({total} lines)"))
    }
}

fn check_links(docs: &[Doc], cfg: &AppConfig, c: &mut Collector) {
    let mut ctx = LinkCtx {
        cfg,
        root_real: config::resolve_lenient(&cfg.root),
        line_counts: HashMap::new(),
        docs,
    };
    let mut seen: HashSet<(String, usize, String)> = HashSet::new();
    for doc in docs {
        let base = doc
            .path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| cfg.root.clone());
        for (i, line) in doc.lines.iter().enumerate() {
            if i < doc.fm_end || doc.in_code[i] {
                continue;
            }
            let ln = i + 1;
            let mut report = |c: &mut Collector, target: &str, why: String| {
                if seen.insert((doc.rel.clone(), ln, target.to_string())) {
                    c.add(
                        "broken_links",
                        "warn",
                        &doc.rel,
                        Some(ln),
                        why,
                        "Fix or remove the reference, or restore the missing note.",
                    );
                }
            };
            for m in MD_LINK_RE.captures_iter(line) {
                let raw = &m[1];
                if raw.starts_with('#')
                    || raw.starts_with('/')
                    || SCHEME_RE.is_match(raw)
                    || raw.contains(['{', '$'])
                {
                    continue;
                }
                let (path_part, frag) = match raw.split_once('#') {
                    Some((p, f)) => (p, Some(f)),
                    None => (raw, None),
                };
                let path_part = path_part.split('?').next().unwrap_or("");
                if path_part.is_empty() {
                    continue;
                }
                let target = base.join(percent_decode(path_part));
                if !ctx.inside(&target) {
                    report(
                        c,
                        raw,
                        format!("link `{raw}` points outside the memory corpus"),
                    );
                } else if !target.exists() {
                    report(c, raw, format!("link target `{path_part}` does not exist"));
                } else if let Some(f) = frag
                    && let Some(a) = LINE_ANCHOR_RE.captures(f)
                {
                    let s: usize = a[1].parse().unwrap_or(0);
                    let e: usize = a.get(2).and_then(|x| x.as_str().parse().ok()).unwrap_or(s);
                    if let Some(msg) = ctx.check_range(&target, s, e) {
                        report(c, raw, format!("link `{raw}`: {msg}"));
                    }
                }
            }
            for m in WIKI_LINK_RE.captures_iter(line) {
                let name = m[1].trim();
                if name.is_empty() {
                    continue;
                }
                if !wiki_exists(&ctx, &base, name) {
                    report(
                        c,
                        name,
                        format!("wiki link [[{name}]] does not match any note"),
                    );
                }
            }
            for m in CITATION_RE.captures_iter(line) {
                let (raw_path, s) = (&m[1], m[2].parse::<usize>().unwrap_or(0));
                let e = m
                    .get(3)
                    .and_then(|x| x.as_str().parse::<usize>().ok())
                    .unwrap_or(s);
                if SCHEME_RE.is_match(raw_path) {
                    continue;
                }
                let cands = [
                    cfg.root.join(raw_path),
                    base.join(raw_path),
                    cfg.memory_dir.join(raw_path),
                ];
                let key = format!("{raw_path}#{s}");
                match cands.iter().find(|p| p.is_file() && ctx.inside(p)) {
                    None => report(
                        c,
                        &key,
                        format!("citation `{raw_path}` points at a missing file"),
                    ),
                    Some(p) => {
                        let p = p.clone();
                        if let Some(msg) = ctx.check_range(&p, s, e) {
                            report(c, &key, format!("citation `{raw_path}`: {msg}"));
                        }
                    }
                }
            }
        }
    }
}

fn wiki_exists(ctx: &LinkCtx, base: &Path, name: &str) -> bool {
    let decoded = percent_decode(name);
    let dirs = [
        base.to_path_buf(),
        ctx.cfg.root.clone(),
        ctx.cfg.memory_dir.clone(),
    ];
    for d in &dirs {
        for cand in [d.join(&decoded), d.join(format!("{decoded}.md"))] {
            if cand.is_file() && ctx.inside(&cand) {
                return true;
            }
        }
    }
    let want = decoded
        .trim_end_matches(".md")
        .to_lowercase()
        .replace('\\', "/");
    let stem = want.rsplit('/').next().unwrap_or("").to_string();
    ctx.docs.iter().any(|d| {
        let rel = d.rel.trim_end_matches(".md").to_lowercase();
        let s = d
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        rel == want || rel.ends_with(&format!("/{want}")) || (!want.contains('/') && s == stem)
    })
}

fn normalize(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn trigrams(norm: &str) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    let chars: Vec<char> = norm.chars().collect();
    let mut v: Vec<u64> = chars
        .windows(3)
        .map(|w| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            w.hash(&mut h);
            h.finish()
        })
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn jaccard(a: &[u64], b: &[u64]) -> f64 {
    let (mut i, mut j, mut inter) = (0, 0, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

fn check_duplicates_and_dormant(
    docs: &[Doc],
    cfg: &AppConfig,
    opts: &DoctorOptions,
    today: NaiveDate,
    c: &mut Collector,
) {
    let scoped: Vec<&Doc> = docs
        .iter()
        .filter(|d| !lint::is_lint_excluded(&d.path, cfg, opts.include_bank))
        .collect();

    // Near-duplicate entries across different files.
    struct E<'a> {
        doc: &'a Doc,
        line: usize,
        grams: Vec<u64>,
    }
    let mut entries: Vec<E> = vec![];
    for d in &scoped {
        for (line, text) in split_entries(d) {
            let n = normalize(&text);
            if n.chars().count() >= MIN_DUP_CHARS {
                entries.push(E {
                    doc: d,
                    line,
                    grams: trigrams(&n),
                });
            }
        }
    }
    entries.truncate(MAX_DUP_ENTRIES);
    let mut reported: HashSet<(String, usize)> = HashSet::new();
    for j in 0..entries.len() {
        for i in 0..j {
            let (a, b) = (&entries[i], &entries[j]);
            if a.doc.rel == b.doc.rel || reported.contains(&(b.doc.rel.clone(), b.line)) {
                continue;
            }
            let (lo, hi) = (
                a.grams.len().min(b.grams.len()) as f64,
                a.grams.len().max(b.grams.len()) as f64,
            );
            if hi == 0.0 || lo / hi < NGRAM_JACCARD_THRESHOLD {
                continue;
            }
            let sim = jaccard(&a.grams, &b.grams);
            if sim >= NGRAM_JACCARD_THRESHOLD {
                reported.insert((b.doc.rel.clone(), b.line));
                c.add(
                    "duplicates_and_dormant",
                    "info",
                    &b.doc.rel,
                    Some(b.line),
                    format!(
                        "near-duplicate of {}:{} (similarity {:.2})",
                        a.doc.rel, a.line, sim
                    ),
                    "Keep one canonical copy and link to it from the other note.",
                );
            }
        }
    }

    // Optional semantic duplicate pass using cached embeddings from `index.db` (read-only, never invokes ONNX).
    if opts.use_index {
        let live_paths: HashSet<&str> = docs.iter().map(|d| d.rel.as_str()).collect();
        check_semantic_duplicates(cfg, opts, &live_paths, &mut reported, c);
    }

    // Same entity recorded in several notes: older ones may be stale.
    type EntityEntry<'a> = (&'a Doc, usize, Option<NaiveDate>);
    let mut by_entity: BTreeMap<String, Vec<EntityEntry<'_>>> = BTreeMap::new();
    for d in scoped.iter().filter(|d| d.tier == "entity") {
        let fm = if d.fm_end > 0 {
            chunking::extract_frontmatter_meta(&d.lines[..d.fm_end]).title
        } else {
            None
        };
        let (title, line) = match fm {
            Some(t) => (t, 1),
            None => {
                let first = d
                    .lines
                    .iter()
                    .enumerate()
                    .skip(d.fm_end)
                    .filter(|(i, _)| !d.in_code[*i])
                    .find_map(|(i, l)| {
                        chunking::match_heading(l)
                            .filter(|(lv, _)| *lv <= 2)
                            .map(|(_, t)| (t.trim().to_string(), i + 1))
                    });
                match first {
                    Some(x) => x,
                    None => continue,
                }
            }
        };
        by_entity
            .entry(normalize(&title))
            .or_default()
            .push((d, line, file_date(d)));
    }
    for (key, group) in &by_entity {
        if group.len() < 2 || key.is_empty() {
            continue;
        }
        let Some(newest) = group.iter().max_by_key(|(d, _, dt)| (*dt, d.rel.clone())) else {
            continue;
        };
        for (d, line, _) in group {
            if d.rel == newest.0.rel {
                continue;
            }
            c.add(
                "duplicates_and_dormant",
                "warn",
                &d.rel,
                Some(*line),
                format!(
                    "entity \"{}\" is also recorded in {} (newer{}); this record may be stale",
                    snippet(key),
                    newest.0.rel,
                    newest
                        .2
                        .map(|x| format!(", {}", x.format("%Y-%m-%d")))
                        .unwrap_or_default()
                ),
                "Merge the records into the newest note and delete or redirect the old one.",
            );
        }
    }

    // Dormant non-daily notes.
    for d in scoped.iter().filter(|d| d.tier != "daily") {
        if let Some(fd) = file_date(d) {
            let age = (today - fd).num_days();
            if age > opts.dormant_days {
                c.add(
                    "duplicates_and_dormant",
                    "info",
                    &d.rel,
                    None,
                    format!(
                        "not updated for {age} days (last {})",
                        fd.format("%Y-%m-%d")
                    ),
                    "Review: refresh it, merge it into a living note, or archive it.",
                );
            }
        }
    }

    // Leftover derived-layer directory.
    let mut seen_dirs: HashSet<PathBuf> = HashSet::new();
    for base in [&cfg.root, &cfg.memory_dir] {
        let dreams = base.join("dreams");
        if dreams.is_dir() && seen_dirs.insert(config::resolve_lenient(&dreams)) {
            let rel = chunking::rel_display(&dreams, Some(&cfg.root));
            c.add(
                "duplicates_and_dormant",
                "info",
                &format!("{}/", rel.trim_end_matches('/')),
                None,
                "derived-layer directory `dreams/` is left in the corpus and duplicates source notes".into(),
                "Delete dreams/ (it is regenerated) or keep it out of the indexed corpus.",
            );
        }
    }
}

struct SemanticChunk {
    path: String,
    line: usize,
    text: String,
    vec: Vec<f32>,
}

fn load_semantic_chunks(
    cfg: &AppConfig,
    opts: &DoctorOptions,
    live_paths: &HashSet<&str>,
) -> Result<Vec<SemanticChunk>> {
    let db_path = cfg.db_path();
    if !db_path.exists() {
        return Ok(Vec::new());
    }
    let conn = crate::db::open_db(&db_path, false)?;
    crate::db::read_snapshot(&conn, || {
        let meta = crate::db::require_current_schema(&conn, None, false, false)?;
        let model_name = meta.get("model_name").map(String::as_str).unwrap_or("");
        if model_name.is_empty() || model_name == crate::db::FTS_ONLY_MODEL_NAME {
            return Ok(Vec::new());
        }
        let dim: usize = meta.get("dim").and_then(|s| s.parse().ok()).unwrap_or(0);
        let Some(exp_bytes) = dim.checked_mul(4).filter(|&b| b > 0) else {
            return Ok(Vec::new());
        };

        let staleness = crate::db::inspect_staleness(&conn, cfg)?;
        let stale_or_deleted: HashSet<&str> = staleness
            .stale_files
            .iter()
            .chain(staleness.deleted_files.iter())
            .map(String::as_str)
            .collect();

        let mut stmt =
            conn.prepare("SELECT path, start_line, text, embedding FROM chunks ORDER BY id")?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(r) = rows.next()? {
            let path: String = r.get(0)?;
            if !live_paths.contains(path.as_str())
                || stale_or_deleted.contains(path.as_str())
                || lint::is_lint_excluded(&cfg.root.join(&path), cfg, opts.include_bank)
            {
                continue;
            }
            let start_line: i64 = r.get(1)?;
            let text: String = r.get(2)?;
            if normalize(&text).chars().count() < MIN_DUP_CHARS {
                continue;
            }
            let blob: Vec<u8> = r.get(3)?;
            if blob.len() != exp_bytes {
                continue;
            }
            let Some(mut vec) = crate::db::blob_to_vec(&blob) else {
                continue;
            };
            if !vec.iter().all(|x| x.is_finite()) {
                continue;
            }
            let norm_sq: f64 = vec.iter().map(|&x| (x as f64) * (x as f64)).sum();
            if !norm_sq.is_finite() || norm_sq <= 0.0 {
                continue;
            }
            let norm = norm_sq.sqrt();
            if (norm - 1.0).abs() > 1e-6 {
                for x in &mut vec {
                    *x = (*x as f64 / norm) as f32;
                }
                if !vec.iter().all(|x| x.is_finite()) {
                    continue;
                }
            }
            let line = usize::try_from(start_line).unwrap_or(1).max(1);
            out.push(SemanticChunk {
                path,
                line,
                text,
                vec,
            });
            if out.len() >= MAX_SEMANTIC_CHUNKS {
                break;
            }
        }
        Ok(out)
    })
}

fn redacted_preview(text: &str) -> String {
    let (red, _) = redact::redact_text(text.trim());
    let flat = red.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = flat.chars().take(80).collect();
    if flat.chars().count() > 80 {
        out.push('…');
    }
    out
}

fn check_semantic_duplicates(
    cfg: &AppConfig,
    opts: &DoctorOptions,
    live_paths: &HashSet<&str>,
    reported: &mut HashSet<(String, usize)>,
    c: &mut Collector,
) {
    if !opts.similarity_threshold.is_finite() {
        return;
    }
    let Ok(chunks) = load_semantic_chunks(cfg, opts, live_paths) else {
        return;
    };
    for j in 0..chunks.len() {
        for i in 0..j {
            let (a, b) = (&chunks[i], &chunks[j]);
            if a.path == b.path || reported.contains(&(b.path.clone(), b.line)) {
                continue;
            }
            let cos: f64 = a
                .vec
                .iter()
                .zip(&b.vec)
                .map(|(&x, &y)| (x as f64) * (y as f64))
                .sum::<f64>()
                .clamp(-1.0, 1.0);
            if cos >= opts.similarity_threshold {
                reported.insert((b.path.clone(), b.line));
                c.add(
                    "duplicates_and_dormant",
                    "info",
                    &b.path,
                    Some(b.line),
                    format!(
                        "semantic duplicate ({:.0}% cosine) of `{}:{}`: \"{}\"",
                        cos * 100.0,
                        a.path,
                        a.line,
                        redacted_preview(&b.text),
                    ),
                    "Keep one canonical copy and merge or link to it from the other note.",
                );
            }
        }
    }
}

fn severity_rank(s: &str) -> u8 {
    match s {
        "error" => 0,
        "warn" => 1,
        _ => 2,
    }
}

fn grade_for(score: u32) -> &'static str {
    match score {
        90.. => "A",
        80..=89 => "B",
        70..=79 => "C",
        60..=69 => "D",
        _ => "F",
    }
}

/// Run every check and build the report. Never writes to the corpus.
pub fn run_doctor(cfg: &AppConfig, opts: &DoctorOptions) -> Result<DoctorReport> {
    let today = opts.today.unwrap_or_else(ack::today_local);
    let mut files = chunking::target_files(cfg);
    let mut seen: HashSet<PathBuf> = files.iter().map(|p| config::resolve_lenient(p)).collect();
    let extra = cfg.memory_file.iter().cloned().chain(
        config::STANDING_CONTEXT_FILES
            .iter()
            .map(|n| cfg.root.join(n)),
    );
    for p in extra.collect::<Vec<_>>() {
        if p.is_file() && seen.insert(config::resolve_lenient(&p)) {
            files.push(p);
        }
    }
    let mem_file_rel = cfg
        .memory_file
        .as_ref()
        .filter(|m| m.exists())
        .map(|m| chunking::rel_display(m, Some(&cfg.root)));
    let mem_dir_rel = chunking::memory_dir_rel(cfg, None);
    let docs: Vec<Doc> = files
        .iter()
        .filter_map(|p| load_doc(p, cfg, mem_file_rel.as_deref(), mem_dir_rel.as_deref()))
        .collect();

    let mut c = Collector::default();
    check_context(cfg, &docs, &files, opts, today, &mut c)?;
    check_rules(&docs, cfg, &mut c);
    check_secrets(&docs, &mut c);
    check_links(&docs, cfg, &mut c);
    check_duplicates_and_dormant(&docs, cfg, opts, today, &mut c);

    let mut findings = c.findings;
    findings.sort_by(|a, b| {
        (
            severity_rank(&a.severity),
            &a.category,
            &a.path,
            a.line,
            &a.id,
        )
            .cmp(&(
                severity_rank(&b.severity),
                &b.category,
                &b.path,
                b.line,
                &b.id,
            ))
    });
    findings.dedup_by(|a, b| a.id == b.id && a.path == b.path && a.line == b.line);
    let count = |s: &str| findings.iter().filter(|f| f.severity == s).count();
    let (error, warn, info) = (count("error"), count("warn"), count("info"));
    let mut by_category: BTreeMap<String, usize> = BTreeMap::new();
    let mut warn_by_category: HashMap<&str, u32> = HashMap::new();
    for f in &findings {
        *by_category.entry(f.category.clone()).or_default() += 1;
        if f.severity == "warn" {
            let n = warn_by_category.entry(f.category.as_str()).or_default();
            *n = n.saturating_add(1);
        }
    }
    let error_penalty = u32::try_from(error)
        .unwrap_or(u32::MAX)
        .saturating_mul(PENALTY_ERROR);
    let warn_penalty = warn_by_category.values().fold(0u32, |acc, &n| {
        acc.saturating_add(
            n.saturating_mul(PENALTY_WARN)
                .min(MAX_WARN_PENALTY_PER_CATEGORY),
        )
    });
    let score = 100u32.saturating_sub(error_penalty.saturating_add(warn_penalty));
    Ok(DoctorReport {
        today: today.format("%Y-%m-%d").to_string(),
        score,
        grade: grade_for(score).into(),
        summary: DoctorSummary {
            total: findings.len(),
            error,
            warn,
            info,
            by_category,
        },
        findings,
    })
}

/// Pretty JSON (`today, score, grade, summary, findings`).
pub fn render_doctor_json(report: &DoctorReport) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
}

/// Markdown report grouped by category.
pub fn render_doctor_markdown(report: &DoctorReport) -> String {
    let s = &report.summary;
    let mut out = vec![
        format!("# muse-memory doctor report ({})", report.today),
        String::new(),
        format!("- Score: {}/100 (grade {})", report.score, report.grade),
        format!(
            "- Findings: {} (errors: {}, warnings: {}, info: {})",
            s.total, s.error, s.warn, s.info
        ),
        format!("- Rubric: {SCORING_RUBRIC}"),
        String::new(),
    ];
    if report.findings.is_empty() {
        out.push("No issues found.".into());
        out.push(String::new());
    }
    let mut cats: Vec<&String> = report.findings.iter().map(|f| &f.category).collect();
    cats.sort();
    cats.dedup();
    for cat in cats {
        out.push(format!("## {cat}"));
        out.push(String::new());
        for f in report.findings.iter().filter(|f| &f.category == cat) {
            let loc = match f.line {
                Some(l) => format!("{}:{l}", f.path),
                None => f.path.clone(),
            };
            out.push(format!("- **{}** `{loc}` — {}", f.severity, f.message));
            out.push(format!("  - fix: {}", f.fix_hint));
        }
        out.push(String::new());
    }
    format!("{}\n", out.join("\n").trim_end())
}
