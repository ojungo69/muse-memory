//! Read-only memory file discovery, date extraction, and Markdown chunking.
//! Mirrors Python `mboost/chunking.py` v0.3.0 exactly (line numbers are 1-based, paths are POSIX-relative).
//! All length arithmetic is in Unicode scalar values (Python `len(str)` semantics).
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use chrono::NaiveDate;
use regex::Regex;
use serde::Serialize;
use serde_yaml_ng::Value as Yaml;

use crate::config::{AppConfig, MAX_EMBED_META_CHARS, resolve_lenient};
use crate::error::Result;

/// YAML frontmatter metadata (title, summary|description, role, aliases|alias|aka, tags|tag).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct FmMeta {
    pub title: Option<String>,
    pub summary: Option<String>,
    pub role: Option<String>,
    pub aliases: Vec<String>,
    pub tags: Vec<String>,
}

impl FmMeta {
    pub fn is_empty(&self) -> bool {
        self.title.is_none()
            && self.summary.is_none()
            && self.role.is_none()
            && self.aliases.is_empty()
            && self.tags.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub heading: String,
    pub heading_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
    /// ISO `YYYY-MM-DD` when known.
    pub doc_date: Option<String>,
    pub fm_meta: FmMeta,
}

fn re(p: &str) -> Regex {
    Regex::new(p).expect("static regex")
}

static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^ {0,3}(#{1,6})\s+(.*)$"));
static FENCE_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^( {0,3})(`{3,}|~{3,})(.*)$"));
static DATE_ISO_RE: LazyLock<Regex> = LazyLock::new(|| re(r"(\d{4})-(\d{2})-(\d{2})"));
static DATE_ISO_FULL_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^\d{4}-\d{2}-\d{2}$"));
static DATE_JA_RE: LazyLock<Regex> = LazyLock::new(|| re(r"(\d{4})年(\d{1,2})月(\d{1,2})日"));
static DAILY_FILE_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^(\d{4})-(\d{2})-(\d{2})\.md$"));
// The `(?:\b|_{1,3}(?![A-Za-z0-9_]))` tail after `OPEN` is checked by `open_tail_ok` (no lookaround in `regex`).
static OPEN_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"^\s*(?:(?:[-*+]|\d+[.)]|#+)\s+)?(?:\[\s*\]\s+)?(?:\*{1,3}|_{1,3})?⏳\s*OPEN")
});
static DONE_MARKER_RE: LazyLock<Regex> = LazyLock::new(|| re(r"✅|✔\s*DONE|\bDONE\b"));
// _FM_MD_RE split into lookaround-free branches.
static FM_MD_CHECK_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^\s*(?:(?:[-*+]|\d+[.)])\s+\[(?:\s*|[xX])\]\s+|\[[ xX]\]\s+)"));
static FM_MD_OPEN_A_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\*{1,3}|_{1,3})?⏳\s*OPEN"));
static FM_MD_OPEN_B_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^\s*(?:#+\s+)?(?:\[(?:\s*|[xX])\]\s+)?(?:\*{1,3}|_{1,3})?⏳\s*OPEN"));
static TASK_CHECKBOX_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^\[(?:\s*|[xX])\]\s+"));
// PyYAML (YAML 1.1) implicit resolvers for plain scalars that do NOT become `str`.
static YAML11_NONSTR_RE: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"^(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF",
        r"|~|null|Null|NULL",
        r"|[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+",
        r"|[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?",
        r"|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ))
});
static YAML11_TIMESTAMP_RE: LazyLock<Regex> = LazyLock::new(|| {
    re(concat!(
        r"^(?:([0-9]{4})-([0-9]{2})-([0-9]{2})",
        r"|([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})(?:[Tt]|[ \t]+)[0-9]{1,2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]*)?",
        r"(?:[ \t]*(?:Z|[-+][0-9]{1,2}(?::[0-9]{2})?))?)$"
    ))
});
static YAML_KV_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^([^\s#:\-\[\]{},][^:]*?|-[^\s:][^:]*?)\s*:(?:\s+(.*))?$"));

const FM_TIERS: [&[&str]; 3] = [
    &["date"],
    &[
        "updated",
        "updated_at",
        "last_updated",
        "lastmod",
        "modified",
        "modified_at",
    ],
    &["created", "created_at"],
];
const FM_FRESHNESS_TIERS: [&[&str]; 3] = [
    &[
        "updated",
        "updated_at",
        "last_updated",
        "lastmod",
        "modified",
        "modified_at",
    ],
    &["date"],
    &["created", "created_at"],
];

// ---------------------------------------------------------------------------------------------------------------
// small Python-compat helpers

fn clen(s: &str) -> usize {
    s.chars().count()
}

/// Python `s[a:b]` for non-negative char indices.
fn cslice(s: &str, a: usize, b: usize) -> String {
    s.chars().skip(a).take(b.saturating_sub(a)).collect()
}

fn is_ascii_word(c: Option<char>) -> bool {
    matches!(c, Some(c) if c.is_ascii_alphanumeric() || c == '_')
}

fn is_py_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_nd(c: char) -> bool {
    matches!(
        unicode_general_category::get_general_category(c),
        unicode_general_category::GeneralCategory::DecimalNumber
    )
}

/// Decimal value of a Unicode `Nd` character (Nd digits come in contiguous runs of ten).
fn digit_val(c: char) -> i64 {
    if let Some(d) = c.to_digit(10) {
        return d as i64;
    }
    let mut n = 0i64;
    let mut cp = c as u32;
    while cp > 0 {
        match char::from_u32(cp - 1) {
            Some(p) if is_nd(p) => {
                n += 1;
                cp -= 1;
            }
            _ => break,
        }
    }
    n % 10
}

fn py_int(s: &str) -> i64 {
    s.chars().fold(0i64, |a, c| {
        a.saturating_mul(10).saturating_add(digit_val(c))
    })
}

fn safe_date(y: &str, m: &str, d: &str) -> Option<NaiveDate> {
    let (y, m, d) = (py_int(y), py_int(m), py_int(d));
    if !(1..=9999).contains(&y) || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    NaiveDate::from_ymd_opt(y as i32, m as u32, d as u32)
}

fn iso(d: NaiveDate) -> String {
    d.format("%Y-%m-%d").to_string()
}

/// Python `str.splitlines()` (no keepends).
pub fn py_splitlines(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\r' => {
                if it.peek() == Some(&'\n') {
                    it.next();
                }
                out.push(std::mem::take(&mut cur));
            }
            '\n' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => {
                out.push(std::mem::take(&mut cur));
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Python `" ".join(s.split())`.
fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn posix(p: &Path) -> String {
    let s = p.to_string_lossy().replace('\\', "/");
    if s.is_empty() { ".".to_string() } else { s }
}

// ---------------------------------------------------------------------------------------------------------------
// dates

/// All dates found in `text` with their byte offsets (ISO `YYYY-MM-DD` and `YYYY年M月D日`).
/// `exclude_slugs` drops dates that look like part of an identifier (e.g. `v2026-12-09-build`).
pub fn parse_dates(text: &str, exclude_slugs: bool) -> Vec<(NaiveDate, usize)> {
    let iso_hits: Vec<(NaiveDate, usize, usize)> = DATE_ISO_RE
        .captures_iter(text)
        .filter_map(|c| {
            let m = c.get(0)?;
            safe_date(&c[1], &c[2], &c[3]).map(|d| (d, m.start(), m.end()))
        })
        .collect();
    let mut out = Vec::new();
    if exclude_slugs {
        let mut groups: Vec<Vec<(NaiveDate, usize, usize)>> = Vec::new();
        for it in iso_hits {
            let join = groups
                .last()
                .and_then(|g| g.last())
                .is_some_and(|last| last.2 + 1 == it.1 && text.as_bytes()[it.1 - 1] == b'-');
            if join {
                groups.last_mut().unwrap().push(it);
            } else {
                groups.push(vec![it]);
            }
        }
        for g in groups {
            let start = g[0].1;
            let end = g[g.len() - 1].2;
            let bef = if start > 0 {
                text[..start].chars().next_back().unwrap_or(' ')
            } else {
                ' '
            };
            let aft: Vec<char> = text[end..].chars().take(3).collect();
            let slug_before = bef.is_ascii_alphanumeric() || matches!(bef, '_' | '/' | '-');
            let slug_after = match (aft.first(), aft.get(1)) {
                (Some('.'), Some(c)) => c.is_ascii_alphabetic(),
                (Some('-' | '_'), Some(c)) => c.is_ascii_alphanumeric(),
                _ => false,
            };
            if !(slug_before || slug_after) {
                out.extend(g.iter().map(|(d, s, _)| (*d, *s)));
            }
        }
    } else {
        out.extend(iso_hits.iter().map(|(d, s, _)| (*d, *s)));
    }
    for c in DATE_JA_RE.captures_iter(text) {
        if let Some(d) = safe_date(&c[1], &c[2], &c[3]) {
            out.push((d, c.get(0).unwrap().start()));
        }
    }
    out
}

fn max_date(dates: &[(NaiveDate, usize)]) -> Option<String> {
    dates.iter().map(|(d, _)| *d).max().map(iso)
}

pub fn extract_path_date(path: &Path) -> Option<String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if let Some(c) = DAILY_FILE_RE.captures(&name) {
        return safe_date(&c[1], &c[2], &c[3]).map(iso);
    }
    let stem = Path::new(&name)
        .file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    max_date(&parse_dates(&stem, false))
}

fn heading_date_from_segments<S: AsRef<str>>(segs: &[S]) -> Option<String> {
    for seg in segs.iter().rev() {
        let seg = seg.as_ref();
        if !seg.is_empty()
            && seg != "(no heading)"
            && let Some(d) = max_date(&parse_dates(seg, true))
        {
            return Some(d);
        }
    }
    None
}

/// `heading_path` is the `" > "`-joined heading stack (or a single title).
pub fn extract_heading_date(heading_path: &str) -> Option<String> {
    if heading_path.is_empty() || heading_path == "(no heading)" {
        return None;
    }
    heading_date_from_segments(&heading_path.split(" > ").collect::<Vec<_>>())
}

/// Python `extract_chunk_date` with explicit heading titles (filename > heading > body > fallback).
pub fn extract_chunk_date(
    path: &Path,
    heading_titles: &[String],
    text: &str,
    doc_date_fallback: Option<&str>,
) -> Option<String> {
    extract_path_date(path)
        .or_else(|| heading_date_from_segments(heading_titles))
        .or_else(|| max_date(&parse_dates(text, true)))
        .or_else(|| {
            doc_date_fallback
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
}

/// `YYYY-MM-DD.md` -> date.
pub fn daily_file_date(file_name: &str) -> Option<NaiveDate> {
    DAILY_FILE_RE
        .captures(file_name)
        .and_then(|c| safe_date(&c[1], &c[2], &c[3]))
}

// ---------------------------------------------------------------------------------------------------------------
// tiers / formatting

pub fn memory_dir_rel(cfg: &AppConfig, root: Option<&Path>) -> Option<String> {
    let base = root.unwrap_or(&cfg.root);
    let md_real = resolve_lenient(&cfg.memory_dir);
    let base_real = resolve_lenient(base);
    if let Ok(rel) = md_real.strip_prefix(&base_real) {
        let s = posix(rel);
        return Some(if s == "." { String::new() } else { s });
    }
    Some(rel_display(&cfg.memory_dir, Some(base)))
}

fn strip_dot_slash(s: &str) -> String {
    let mut n = s.replace('\\', "/").trim().to_string();
    while let Some(rest) = n.strip_prefix("./") {
        n = rest.to_string();
    }
    n
}

/// One of `evergreen|bank|entity|daily|other`.
pub fn classify_tier(
    rel_path: &str,
    memory_file_rel: Option<&str>,
    memory_dir_rel: Option<&str>,
) -> &'static str {
    let norm = strip_dot_slash(rel_path);
    if let Some(mf) = memory_file_rel.filter(|s| !s.is_empty())
        && norm == strip_dot_slash(mf)
    {
        return "evergreen";
    }
    if norm == "MEMORY.md" {
        return "evergreen";
    }
    let parts: Vec<&str> = norm.split('/').filter(|p| !p.is_empty()).collect();
    let dir_parts: Vec<String> = match memory_dir_rel {
        None => vec!["memory".to_string()],
        Some(md) => {
            let md = md.replace('\\', "/");
            md.trim()
                .trim_matches('/')
                .split('/')
                .filter(|p| !p.is_empty() && *p != ".")
                .map(str::to_string)
                .collect()
        }
    };
    let sub: &[&str] = if !dir_parts.is_empty()
        && parts.len() > dir_parts.len()
        && parts[..dir_parts.len()]
            .iter()
            .zip(&dir_parts)
            .all(|(a, b)| a == b)
    {
        &parts[dir_parts.len()..]
    } else {
        &parts
    };
    if sub.len() >= 2 && sub[0] == "bank" {
        return "bank";
    }
    if sub.len() >= 2 && matches!(sub[0], "people" | "groups" | "projects") {
        return "entity";
    }
    if parts.last().is_some_and(|p| DAILY_FILE_RE.is_match(p)) {
        return "daily";
    }
    "other"
}

pub fn format_citation(path: &str, start_line: usize, end_line: Option<usize>) -> String {
    match end_line {
        Some(e) if e > start_line => format!("{path}#L{start_line}-L{e}"),
        _ => format!("{path}#L{start_line}"),
    }
}

pub fn format_frontmatter_summary(fm: &FmMeta) -> String {
    let mut parts = Vec::new();
    if let Some(t) = fm.title.as_deref().filter(|s| !s.is_empty()) {
        parts.push(format!("title: {t}"));
    }
    if !fm.aliases.is_empty() {
        parts.push(format!("aliases: {}", fm.aliases.join(", ")));
    }
    if let Some(r) = fm.role.as_deref().filter(|s| !s.is_empty()) {
        parts.push(format!("role: {r}"));
    }
    if !fm.tags.is_empty() {
        parts.push(format!("tags: {}", fm.tags.join(", ")));
    }
    if let Some(s) = fm.summary.as_deref().filter(|s| !s.is_empty()) {
        parts.push(format!("summary: {s}"));
    }
    parts.join(" | ")
}

pub fn format_chunk_meta(
    rel_path: &str,
    heading_path: &str,
    doc_date: Option<&str>,
    fm: Option<&FmMeta>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    let rp = rel_path.trim();
    if !rp.is_empty() {
        parts.push(rp.to_string());
    }
    let hp = heading_path.trim();
    if !hp.is_empty() && hp != "(no heading)" {
        parts.push(hp.to_string());
    }
    if let Some(fm) = fm {
        let s = format_frontmatter_summary(fm);
        if !s.is_empty() {
            parts.push(s);
        }
    }
    let dd = doc_date.unwrap_or("").trim();
    if !dd.is_empty() {
        parts.push(dd.to_string());
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("[{}]", parts.join(" | "))
    }
}

fn cap_mid(s: &str, n: i64) -> String {
    let l = clen(s) as i64;
    if l <= n {
        return s.to_string();
    }
    if n <= 5 {
        return if n <= 1 {
            cslice(s, 0, n.max(0) as usize)
        } else {
            cslice(s, 0, (n - 1) as usize) + "…"
        };
    }
    let h = (n - 3).div_euclid(2);
    let tail = (n - 3 - h) as usize;
    let lu = l as usize;
    format!(
        "{} … {}",
        cslice(s, 0, h as usize).trim_end(),
        cslice(s, lu - tail.min(lu), lu).trim_start()
    )
}

pub fn format_indexed_text(meta: &str, text: &str) -> String {
    format_indexed_text_with(meta, text, MAX_EMBED_META_CHARS)
}

/// `format_indexed_text` with an explicit `max_meta_chars` (Python keyword argument).
pub fn format_indexed_text_with(meta: &str, text: &str, max_meta_chars: usize) -> String {
    if meta.is_empty() {
        return text.to_string();
    }
    let mut meta = meta.to_string();
    let mx = max_meta_chars as i64;
    if mx > 0 && clen(&meta) as i64 > mx {
        if meta.starts_with('[') && meta.ends_with(']') && mx >= 4 {
            let inner = meta[1..meta.len() - 1].to_string();
            let parts: Vec<&str> = inner.split(" | ").collect();
            if parts.len() >= 2 {
                let last = parts[parts.len() - 1];
                let has_d = parts.len() >= 3 && DATE_ISO_FULL_RE.is_match(last);
                let (dp, hp) = if has_d {
                    (last.to_string(), parts[1..parts.len() - 1].join(" | "))
                } else {
                    (String::new(), parts[1..].join(" | "))
                };
                let dlen = if dp.is_empty() {
                    0
                } else {
                    3 + clen(&dp) as i64
                };
                let pp = cap_mid(
                    parts[0],
                    16.max((mx - 2 - if hp.is_empty() { 0 } else { 3 } - dlen).div_euclid(3)),
                );
                let rem = mx - 2 - clen(&pp) as i64 - dlen;
                let mut items = vec![pp];
                if !hp.is_empty() && rem > 6 {
                    items.push(cap_mid(&hp, rem - 3));
                }
                if !dp.is_empty() {
                    items.push(dp);
                }
                let cand = format!("[{}]", items.join(" | "));
                meta = if clen(&cand) as i64 <= mx {
                    cand
                } else {
                    format!("[{}]", cap_mid(&inner, mx - 2))
                };
            } else {
                meta = format!("[{}]", cap_mid(&inner, mx - 2));
            }
        } else {
            meta = cap_mid(&meta, mx);
        }
    }
    format!("{meta}\n{text}")
}

// ---------------------------------------------------------------------------------------------------------------
// line-level Markdown matchers

pub fn match_fence_opener(line: &str) -> Option<(char, usize)> {
    let c = FENCE_RE.captures(line)?;
    let fence = &c[2];
    let ch = fence.chars().next()?;
    if ch == '`' && c[3].contains('`') {
        return None;
    }
    Some((ch, fence.len()))
}

pub fn is_fence_closer(line: &str, fence_char: char, fence_len: usize) -> bool {
    FENCE_RE.captures(line).is_some_and(|c| {
        c[2].starts_with(fence_char) && c[2].len() >= fence_len && c[3].trim().is_empty()
    })
}

/// ATX heading: returns `(level, title)` (up to 3 leading spaces allowed).
pub fn match_heading(line: &str) -> Option<(usize, String)> {
    HEADING_RE
        .captures(line)
        .map(|c| (c[1].len(), c[2].trim().to_string()))
}

/// `(?:\b|_{1,3}(?![A-Za-z0-9_]))` right after `OPEN`.
fn open_tail_ok(rest: &str) -> bool {
    let mut it = rest.chars();
    match it.next() {
        None => true,
        Some('_') => {
            let k = 1 + rest[1..].chars().take_while(|&c| c == '_').count();
            k <= 3 && !is_ascii_word(rest.chars().nth(k))
        }
        Some(c) => !is_py_word(c),
    }
}

fn prefix_then_open_tail(rx: &Regex, line: &str) -> bool {
    rx.find(line)
        .is_some_and(|m| open_tail_ok(&line[m.end()..]))
}

/// Python `OPEN_MARKER_RE.match(line)` (`⏳ OPEN` task marker at line start, optional list/heading/checkbox/emphasis prefix).
pub fn open_marker_match(line: &str) -> bool {
    prefix_then_open_tail(&OPEN_PREFIX_RE, line)
}

/// Python `DONE_MARKER_RE.search(line)` (`✅`, `✔ DONE`, `\bDONE\b`).
pub fn done_marker_search(line: &str) -> bool {
    DONE_MARKER_RE.is_match(line)
}

fn fm_md_match(line: &str) -> bool {
    FM_MD_CHECK_RE.is_match(line)
        || prefix_then_open_tail(&FM_MD_OPEN_A_RE, line)
        || prefix_then_open_tail(&FM_MD_OPEN_B_RE, line)
}

fn run_len(c: &[char], p: usize, ch: char) -> usize {
    c.get(p..)
        .map(|s| s.iter().take_while(|&&x| x == ch).count())
        .unwrap_or(0)
}

fn word_at(c: &[char], p: usize, w: &str) -> bool {
    let wc: Vec<char> = w.chars().collect();
    c.get(p..p + wc.len()).is_some_and(|s| s == wc.as_slice())
}

fn skip_ws(c: &[char], mut p: usize) -> usize {
    while p < c.len() && c[p].is_whitespace() {
        p += 1;
    }
    p
}

/// `(?:\*{1,3}|_{1,3})?(?![A-Za-z0-9_])` starting at `r` (greedy, with backtracking).
fn emph_then_boundary(c: &[char], r: usize) -> Option<usize> {
    for ch in ['*', '_'] {
        for k in (1..=run_len(c, r, ch).min(3)).rev() {
            if !is_ascii_word(c.get(r + k).copied()) {
                return Some(r + k);
            }
        }
    }
    (!is_ascii_word(c.get(r).copied())).then_some(r)
}

/// `(?<![A-Za-z0-9_])(?:\*{1,3}|_{1,3})?⏳\s*OPEN(?:\*{1,3}|_{1,3})?(?![A-Za-z0-9_])` at `p`.
fn task_open_at(c: &[char], p: usize) -> Option<usize> {
    if p > 0 && is_ascii_word(Some(c[p - 1])) {
        return None;
    }
    let rest = |q: usize| -> Option<usize> {
        if c.get(q) != Some(&'⏳') {
            return None;
        }
        let r = skip_ws(c, q + 1);
        if !word_at(c, r, "OPEN") {
            return None;
        }
        emph_then_boundary(c, r + 4)
    };
    for ch in ['*', '_'] {
        for k in (1..=run_len(c, p, ch).min(3)).rev() {
            if let Some(e) = rest(p + k) {
                return Some(e);
            }
        }
    }
    rest(p)
}

/// `✅|☑\ufe0f?|✔\s*DONE|(?<![A-Za-z0-9_])(?:\*{1,3}DONE\*{1,3}|_{1,3}DONE_{1,3}|DONE)(?![A-Za-z0-9_])` at `p`.
fn task_done_at(c: &[char], p: usize) -> Option<usize> {
    match c.get(p) {
        Some('✅') => return Some(p + 1),
        Some('☑') => {
            return Some(if c.get(p + 1) == Some(&'\u{fe0f}') {
                p + 2
            } else {
                p + 1
            });
        }
        Some('✔') => {
            let r = skip_ws(c, p + 1);
            if word_at(c, r, "DONE") {
                return Some(r + 4);
            }
        }
        _ => {}
    }
    if p > 0 && is_ascii_word(Some(c[p - 1])) {
        return None;
    }
    for ch in ['*', '_'] {
        for k in (1..=run_len(c, p, ch).min(3)).rev() {
            if word_at(c, p + k, "DONE") {
                let r = p + k + 4;
                for j in (1..=run_len(c, r, ch).min(3)).rev() {
                    if !is_ascii_word(c.get(r + j).copied()) {
                        return Some(r + j);
                    }
                }
            }
        }
    }
    (word_at(c, p, "DONE") && !is_ascii_word(c.get(p + 4).copied())).then_some(p + 4)
}

/// Python `rx.sub(" ", s)` for a hand-written matcher; returns `None` when nothing matched.
fn sub_all(s: &str, at: impl Fn(&[char], usize) -> Option<usize>) -> Option<String> {
    let c: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let (mut p, mut hit) = (0usize, false);
    while p < c.len() {
        match at(&c, p) {
            Some(e) if e > p => {
                out.push(' ');
                hit = true;
                p = e;
            }
            _ => {
                out.push(c[p]);
                p += 1;
            }
        }
    }
    hit.then_some(out)
}

fn is_task_heading(line: &str) -> bool {
    let Some(c) = HEADING_RE.captures(line) else {
        return false;
    };
    let mut rem = c[2].trim().to_string();
    if rem.is_empty() {
        return false;
    }
    let mut marked = false;
    if TASK_CHECKBOX_RE.is_match(&rem) {
        marked = true;
        rem = TASK_CHECKBOX_RE.replace(&rem, " ").into_owned();
    }
    if let Some(r) = sub_all(&rem, task_open_at) {
        marked = true;
        rem = r;
    }
    if let Some(r) = sub_all(&rem, task_done_at) {
        marked = true;
        rem = r;
    }
    marked && rem.chars().any(|c| c.is_alphanumeric())
}

// ---------------------------------------------------------------------------------------------------------------
// frontmatter

fn indent_of(s: &str) -> usize {
    s.chars().take_while(|&c| c == ' ').count()
}

/// Strip a YAML comment (`#` at start or preceded by whitespace) from a plain scalar.
fn strip_yaml_comment(v: &str) -> &str {
    let b = v.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'#' && (i == 0 || b[i - 1] == b' ' || b[i - 1] == b'\t') {
            return v[..i].trim_end();
        }
    }
    v.trim_end()
}

fn is_plain_start(v: &str) -> bool {
    !v.is_empty() && !v.starts_with(['"', '\'', '[', '{', '|', '>', '&', '*', '!', '%', '@', '`'])
}

/// The value part of a mapping entry or sequence item (`key: v`, `- v`, `- key: v`).
fn yaml_line_value(line: &str) -> Option<&str> {
    let mut s = line.trim_start();
    while let Some(r) = s.strip_prefix("- ").or_else(|| s.strip_prefix("-\t")) {
        s = r.trim_start();
    }
    if let Some(c) = YAML_KV_RE.captures(s) {
        return Some(c.get(2).map(|m| m.as_str()).unwrap_or(""));
    }
    (s.len() != line.trim_start().len()).then_some(s)
}

/// Line indices (0-based) inside multi-line block (`|`, `>`) or quoted scalars (PyYAML exempt ranges).
fn exempt_lines(norm: &[String]) -> HashSet<usize> {
    static BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^[|>][0-9+-]*\s*(?:#.*)?$"));
    let mut out = HashSet::new();
    let mut block: Option<usize> = None;
    let mut quote: Option<char> = None;
    for (i, line) in norm.iter().enumerate() {
        if let Some(ind) = block {
            if line.trim().is_empty() || indent_of(line) > ind {
                out.insert(i);
                continue;
            }
            block = None;
        }
        if let Some(q) = quote {
            out.insert(i);
            if quote_closes(line, q) {
                quote = None;
            }
            continue;
        }
        let Some(v) = yaml_line_value(line) else {
            continue;
        };
        let v = v.trim();
        if BLOCK_RE.is_match(v) {
            block = Some(indent_of(line));
        } else if let Some(q) = v.chars().next().filter(|c| *c == '"' || *c == '\'')
            && !quote_closes(&v[1..], q)
        {
            quote = Some(q);
        }
    }
    out
}

fn quote_closes(s: &str, q: char) -> bool {
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < c.len() {
        if q == '"' && c[i] == '\\' {
            i += 2;
            continue;
        }
        if c[i] == q {
            if q == '\'' && c.get(i + 1) == Some(&'\'') {
                i += 2;
                continue;
            }
            return true;
        }
        i += 1;
    }
    false
}

/// PyYAML raises `ValueError` (=> not frontmatter) when a plain timestamp-looking scalar is not a real date.
fn has_invalid_plain_timestamp(norm: &[String], exempt: &HashSet<usize>) -> bool {
    norm.iter().enumerate().any(|(i, line)| {
        if exempt.contains(&i) {
            return false;
        }
        let Some(v) = yaml_line_value(line) else {
            return false;
        };
        let v = strip_yaml_comment(v.trim());
        if !is_plain_start(v) {
            return false;
        }
        YAML11_TIMESTAMP_RE.captures(v).is_some_and(|c| {
            let (y, m, d) = match (c.get(1), c.get(4)) {
                (Some(y), _) => (y.as_str(), &c[2], &c[3]),
                (None, Some(y)) => (y.as_str(), &c[5], &c[6]),
                _ => return false,
            };
            safe_date(y, m, d).is_none()
        })
    })
}

fn parse_yaml_frontmatter(block: &[String]) -> Option<serde_yaml_ng::Mapping> {
    if block.is_empty() {
        return None;
    }
    let norm: Vec<String> = block
        .iter()
        .map(|r| r.trim_end_matches(['\r', '\n']).to_string())
        .collect();
    let Ok(Yaml::Mapping(map)) = serde_yaml_ng::from_str::<Yaml>(&norm.join("\n")) else {
        return None;
    };
    let exempt = exempt_lines(&norm);
    if norm
        .iter()
        .enumerate()
        .any(|(i, r)| !exempt.contains(&i) && fm_md_match(r))
    {
        return None;
    }
    if has_invalid_plain_timestamp(&norm, &exempt) {
        return None;
    }
    let keys_ok = map
        .keys()
        .all(|k| matches!(k, Yaml::String(s) if !s.trim().is_empty()));
    (!map.is_empty() && keys_ok).then_some(map)
}

fn find_frontmatter(lines: &[String]) -> (usize, Option<serde_yaml_ng::Mapping>) {
    if lines.is_empty() || lines[0].trim_end() != "---" {
        return (0, None);
    }
    for idx in 1..lines.len() {
        if lines[idx].trim_end() == "---" {
            return match parse_yaml_frontmatter(&lines[1..idx]) {
                Some(m) => (idx + 1, Some(m)),
                None => (0, None),
            };
        }
    }
    (0, None)
}

/// Number of leading lines occupied by valid YAML frontmatter (0 when none/invalid).
pub fn frontmatter_end_line(lines: &[String]) -> usize {
    find_frontmatter(lines).0
}

fn yaml_key(k: &Yaml) -> Option<String> {
    match k {
        Yaml::String(s) => Some(s.trim().to_lowercase()),
        _ => None,
    }
}

pub fn extract_frontmatter_date(
    frontmatter_lines: &[String],
    prefer_updated: bool,
) -> Option<String> {
    let (fm_end, data) = find_frontmatter(frontmatter_lines);
    let data = data?;
    if fm_end <= 2 || data.is_empty() {
        return None;
    }
    let mut found: Vec<(String, Vec<NaiveDate>)> = Vec::new();
    for (k, v) in &data {
        let Some(key) = yaml_key(k) else { continue };
        if !FM_TIERS.iter().any(|t| t.contains(&key.as_str())) {
            continue;
        }
        // Plain YAML timestamps arrive as strings here; parse_dates yields the same date PyYAML would construct.
        if let Yaml::String(s) = v {
            let ds: Vec<NaiveDate> = parse_dates(s, true).into_iter().map(|(d, _)| d).collect();
            match found.iter_mut().find(|(fk, _)| *fk == key) {
                Some((_, v)) => v.extend(ds),
                None => found.push((key, ds)),
            }
        }
    }
    let tiers = if prefer_updated {
        FM_FRESHNESS_TIERS
    } else {
        FM_TIERS
    };
    for tier in tiers {
        let ds: Vec<NaiveDate> = tier
            .iter()
            .flat_map(|k| {
                found
                    .iter()
                    .filter(move |(fk, _)| fk == k)
                    .flat_map(|(_, v)| v.iter().copied())
            })
            .collect();
        if let Some(d) = ds.into_iter().max() {
            return Some(iso(d));
        }
    }
    None
}

fn yaml_scalar_str(v: &Yaml) -> Option<String> {
    match v {
        Yaml::String(s) => Some(s.clone()),
        Yaml::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn norm_str_list(v: Option<&Yaml>) -> Vec<String> {
    let raw: Vec<String> = match v {
        Some(Yaml::String(s)) => {
            if s.contains(',') {
                s.split(',').map(|x| x.trim().to_string()).collect()
            } else {
                vec![s.trim().to_string()]
            }
        }
        Some(Yaml::Sequence(seq)) => seq
            .iter()
            .filter_map(yaml_scalar_str)
            .map(|s| s.trim().to_string())
            .collect(),
        _ => vec![],
    };
    let mut out: Vec<String> = Vec::new();
    for it in raw {
        if !it.is_empty() && !out.contains(&it) {
            out.push(it);
        }
    }
    out
}

/// Python `isinstance(v, str)` for a top-level key, honouring PyYAML's YAML 1.1 typing of single-line plain scalars.
fn fm_str_value(lines: &[String], data: &serde_yaml_ng::Mapping, key: &str) -> Option<String> {
    let v = data
        .iter()
        .filter(|(k, _)| yaml_key(k).as_deref() == Some(key))
        .map(|(_, v)| v)
        .last()?;
    let raw = lines
        .iter()
        .filter(|l| !l.starts_with([' ', '\t']))
        .filter_map(|l| YAML_KV_RE.captures(l))
        .filter(|c| c[1].trim().to_lowercase() == key)
        .map(|c| strip_yaml_comment(c.get(2).map(|m| m.as_str()).unwrap_or("").trim()).to_string())
        .next_back();
    if let Some(raw) = raw.filter(|r| is_plain_start(r)) {
        if YAML11_NONSTR_RE.is_match(&raw) || YAML11_TIMESTAMP_RE.is_match(&raw) {
            return None;
        }
        if !matches!(v, Yaml::String(_))
            && matches!(v, Yaml::Number(_) | Yaml::Bool(_) | Yaml::Null)
        {
            return Some(raw);
        }
    }
    match v {
        Yaml::String(s) => Some(s.clone()),
        _ => None,
    }
}

pub fn extract_frontmatter_meta(frontmatter_lines: &[String]) -> FmMeta {
    let (fm_end, data) = find_frontmatter(frontmatter_lines);
    let Some(data) = data else {
        return FmMeta::default();
    };
    if fm_end <= 2 || data.is_empty() {
        return FmMeta::default();
    }
    let body = &frontmatter_lines[1..fm_end - 1];
    let get = |key: &str| {
        fm_str_value(body, &data, key)
            .map(|s| collapse_ws(&s))
            .filter(|s| !s.is_empty())
    };
    let lowered = |key: &str| {
        data.iter()
            .filter(|(k, _)| yaml_key(k).as_deref() == Some(key))
            .map(|(_, v)| v)
            .last()
    };
    let mut out = FmMeta {
        title: get("title"),
        role: get("role"),
        ..Default::default()
    };
    for key in ["summary", "description"] {
        if let Some(s) = get(key) {
            out.summary = Some(s);
            break;
        }
    }
    for key in ["aliases", "alias", "aka"] {
        for a in norm_str_list(lowered(key)) {
            if !out.aliases.contains(&a) {
                out.aliases.push(a);
            }
        }
    }
    for key in ["tags", "tag"] {
        for t in norm_str_list(lowered(key)) {
            if !out.tags.contains(&t) {
                out.tags.push(t);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// discovery

/// True when `anchor` is a symlink inside `root` pointing outside `root`.
pub fn is_escaping_default_anchor(anchor: &Path, root: Option<&Path>) -> bool {
    let Some(root) = root else { return false };
    if !anchor.is_symlink() {
        return false;
    }
    let root_real = resolve_lenient(root);
    let parent_real = resolve_lenient(anchor.parent().unwrap_or(Path::new(".")));
    if !parent_real.starts_with(&root_real) {
        return false;
    }
    let target_real = std::fs::canonicalize(anchor).unwrap_or_else(|_| {
        std::fs::read_link(anchor)
            .map(|t| resolve_lenient(&anchor.parent().unwrap_or(Path::new(".")).join(t)))
            .unwrap_or_else(|_| resolve_lenient(anchor))
    });
    !target_real.starts_with(&root_real)
}

fn collect_target_files(cfg: &AppConfig, strict: bool) -> Result<Vec<PathBuf>> {
    let root = Some(cfg.root.as_path());
    let mut files = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    if let Some(mf) = &cfg.memory_file
        && !is_escaping_default_anchor(mf, root)
        && mf.is_file()
    {
        files.push(mf.clone());
        seen.insert(resolve_lenient(mf));
    }
    let mdir = &cfg.memory_dir;
    if is_escaping_default_anchor(mdir, root) || !mdir.is_dir() {
        return Ok(files);
    }
    let mdir_real = resolve_lenient(mdir);
    let mut found: Vec<PathBuf> = Vec::new();
    let mut stack = vec![(mdir.clone(), true)];
    while let Some((cur, is_root)) = stack.pop() {
        let rd = match std::fs::read_dir(&cur) {
            Ok(rd) => rd,
            Err(_) if !strict => continue,
            Err(e) => return Err(crate::error::Error::Io(e)),
        };
        for entry in rd {
            let e = match entry {
                Ok(e) => e,
                Err(_) if !strict => continue,
                Err(e) => return Err(crate::error::Error::Io(e)),
            };
            let name = e.file_name().to_string_lossy().into_owned();
            if is_root && cfg.excluded_dirs.contains(&name) {
                continue;
            }
            let ft = match e.file_type() {
                Ok(ft) => ft,
                Err(_) if !strict => continue,
                Err(e) => return Err(crate::error::Error::Io(e)),
            };
            if ft.is_dir() {
                stack.push((e.path(), false));
            } else if name.to_lowercase().ends_with(".md") {
                let fp = e.path();
                if ft.is_symlink() {
                    let target =
                        std::fs::canonicalize(&fp).unwrap_or_else(|_| resolve_lenient(&fp));
                    if !target.starts_with(&mdir_real) {
                        continue;
                    }
                }
                if fp.is_file() && seen.insert(resolve_lenient(&fp)) {
                    found.push(fp);
                }
            }
        }
    }
    found.sort();
    files.extend(found);
    Ok(files)
}

/// Sorted Markdown corpus files, propagating directory enumeration errors so callers
/// never mistake an unlistable directory (e.g. mode `0111`) for deleted files.
pub fn target_files_checked(cfg: &AppConfig) -> Result<Vec<PathBuf>> {
    collect_target_files(cfg, true)
}

/// Sorted Markdown corpus files (MEMORY.md first, then memory_dir recursively; no symlink escape, excluded top-level dirs skipped).
/// Skips unreadable directories because the signature has no `Result`; indexing/staleness paths use `target_files_checked`.
pub fn target_files(cfg: &AppConfig) -> Vec<PathBuf> {
    collect_target_files(cfg, false).unwrap_or_default()
}

/// POSIX path relative to `root` (falls back to resolved relative, then absolute).
pub fn rel_display(p: &Path, root: Option<&Path>) -> String {
    let Some(root) = root else { return posix(p) };
    if let Ok(r) = p.strip_prefix(root) {
        return posix(r);
    }
    if let Ok(r) = resolve_lenient(p).strip_prefix(resolve_lenient(root)) {
        return posix(r);
    }
    posix(p)
}

/// File lines with BOM stripped and `\r\n`/`\n` split (like Python `str.splitlines()`).
pub fn read_note_lines(path: &Path) -> Result<Vec<String>> {
    let bytes = std::fs::read(path)?;
    let text = String::from_utf8_lossy(&bytes);
    Ok(py_splitlines(
        text.strip_prefix('\u{feff}').unwrap_or(&text),
    ))
}

// ---------------------------------------------------------------------------------------------------------------
// chunking

const LINE_SPLIT_TIERS: [&[&str]; 3] = [
    &["。", ". ", "! ", "? ", "！", "？"],
    &["; ", "、", ", "],
    &[" "],
];

fn rfind_chars(hay: &[char], needle: &str) -> Option<usize> {
    let n: Vec<char> = needle.chars().collect();
    if n.len() > hay.len() {
        return None;
    }
    (0..=hay.len() - n.len())
        .rev()
        .find(|&i| hay[i..i + n.len()] == n[..])
}

/// Split one over-long line at sentence/clause/space boundaries (Python `_split_long_line`).
pub fn split_long_line(line: &str, max_chars: usize) -> Vec<String> {
    let c: Vec<char> = line.chars().collect();
    let n = c.len();
    let min_cut = (max_chars as f64 * 0.75) as usize;
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    while pos < n {
        let mut end = n.min(pos + max_chars.max(1));
        if end < n {
            let ws = (pos + min_cut).min(end);
            let window = &c[ws..end];
            for seps in LINE_SPLIT_TIERS {
                if let Some(cut) = seps.iter().filter_map(|s| rfind_chars(window, s)).max() {
                    end = ws + cut + 1;
                    break;
                }
            }
        }
        let piece: String = c[pos..end].iter().collect();
        let piece = piece.trim();
        if !piece.is_empty() {
            pieces.push(piece.to_string());
        }
        pos = end;
    }
    pieces
}

struct Section {
    heading: String,
    heading_path: String,
    titles: Vec<String>,
    start: usize,
    lines: Vec<String>,
    has_heading: bool,
}

struct Unit {
    lno: usize,
    end: usize,
    txt: String,
    dtxt: String,
    fb: Option<String>,
    solo: bool,
}

pub fn chunk_file(path: &Path, max_chunk_chars: usize) -> Result<Vec<Chunk>> {
    let lines = read_note_lines(path)?;
    let fm_end = frontmatter_end_line(&lines);
    let fm_date = if fm_end > 0 {
        extract_frontmatter_date(&lines[..fm_end], false)
    } else {
        None
    };
    let fm_meta = if fm_end > 0 {
        extract_frontmatter_meta(&lines[..fm_end])
    } else {
        FmMeta::default()
    };

    let mut sections: Vec<Section> = Vec::new();
    let mut cur = Section {
        heading: "(no heading)".into(),
        heading_path: String::new(),
        titles: vec![],
        start: fm_end + 1,
        lines: vec![],
        has_heading: false,
    };
    let mut stack: Vec<(usize, String)> = Vec::new();
    let (mut in_f, mut fc, mut fl) = (false, '`', 0usize);
    for (idx, line) in lines.iter().enumerate() {
        let i = idx + 1;
        if i <= fm_end {
            continue;
        }
        if !in_f && let Some((c, l)) = match_fence_opener(line) {
            (in_f, fc, fl) = (true, c, l);
            cur.lines.push(line.clone());
        } else if in_f {
            if is_fence_closer(line, fc, fl) {
                in_f = false;
            }
            cur.lines.push(line.clone());
        } else if let Some((level, title)) = match_heading(line) {
            while stack.last().is_some_and(|(l, _)| *l >= level) {
                stack.pop();
            }
            stack.push((level, title.clone()));
            let titles: Vec<String> = stack.iter().map(|(_, t)| t.clone()).collect();
            let next = Section {
                heading: title,
                heading_path: titles.join(" > "),
                titles,
                start: i,
                lines: vec![line.clone()],
                has_heading: true,
            };
            let prev = std::mem::replace(&mut cur, next);
            if !prev.lines.is_empty() {
                sections.push(prev);
            }
        } else {
            cur.lines.push(line.clone());
        }
    }
    if !cur.lines.is_empty() {
        sections.push(cur);
    }

    let path_date = extract_path_date(path);
    let mut chunks: Vec<Chunk> = Vec::new();
    for s in &sections {
        let nb = s.lines.iter().filter(|l| !l.trim().is_empty()).count();
        let keep_h = s.has_heading && is_task_heading(&s.lines[0]);
        if nb == 0 || (s.has_heading && nb == 1 && !keep_h) {
            continue;
        }
        let mut emit =
            |lno: Option<usize>, end: Option<usize>, txt: &str, dtxt: &str, fb: Option<&str>| {
                if txt.trim().is_empty() {
                    return;
                }
                let Some(lno) = lno else { return };
                if !keep_h && s.has_heading && lno == s.start {
                    let non_b: Vec<String> = py_splitlines(txt)
                        .into_iter()
                        .filter(|l| !l.trim().is_empty())
                        .collect();
                    if non_b.len() == 1 && HEADING_RE.is_match(&non_b[0]) {
                        return;
                    }
                }
                let doc_date = path_date
                    .clone()
                    .or_else(|| heading_date_from_segments(&s.titles))
                    .or_else(|| max_date(&parse_dates(dtxt, true)))
                    .or_else(|| fb.filter(|x| !x.is_empty()).map(str::to_string));
                chunks.push(Chunk {
                    heading: s.heading.clone(),
                    heading_path: s.heading_path.clone(),
                    start_line: lno,
                    end_line: end.unwrap_or(lno),
                    text: txt.to_string(),
                    doc_date,
                    fm_meta: fm_meta.clone(),
                });
            };

        let mut units: Vec<Unit> = Vec::new();
        let mut p_lines: Vec<&String> = Vec::new();
        let mut p_start: Option<usize> = None;
        let empty = String::new();
        for (off, ln) in s.lines.iter().chain(std::iter::once(&empty)).enumerate() {
            if !ln.trim().is_empty() {
                p_start.get_or_insert(s.start + off);
                p_lines.push(ln);
            } else if let (false, Some(ps)) = (p_lines.is_empty(), p_start) {
                let p_end = ps + p_lines.len() - 1;
                let pt = p_lines
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join("\n");
                if clen(&pt) <= max_chunk_chars {
                    units.push(Unit {
                        lno: ps,
                        end: p_end,
                        txt: pt.clone(),
                        dtxt: pt,
                        fb: fm_date.clone(),
                        solo: false,
                    });
                } else {
                    for (o, x) in p_lines.iter().enumerate() {
                        let lno = ps + o;
                        if clen(x) <= max_chunk_chars {
                            units.push(Unit {
                                lno,
                                end: lno,
                                txt: (*x).clone(),
                                dtxt: (*x).clone(),
                                fb: fm_date.clone(),
                                solo: false,
                            });
                        } else {
                            let lfb = max_date(&parse_dates(x, true)).or_else(|| fm_date.clone());
                            for pc in split_long_line(x, max_chunk_chars) {
                                units.push(Unit {
                                    lno,
                                    end: lno,
                                    txt: pc.clone(),
                                    dtxt: pc,
                                    fb: lfb.clone(),
                                    solo: true,
                                });
                            }
                        }
                    }
                }
                p_lines.clear();
                p_start = None;
            }
        }

        let (mut ct, mut cd, mut cl, mut ce, mut cfb) = (
            String::new(),
            String::new(),
            None::<usize>,
            None::<usize>,
            fm_date.clone(),
        );
        for u in &units {
            if u.solo || (!ct.is_empty() && clen(&ct) + clen(&u.txt) + 1 > max_chunk_chars) {
                emit(cl, ce, &ct, &cd, cfb.as_deref());
                (ct, cd, cl, ce, cfb) = (String::new(), String::new(), None, None, fm_date.clone());
            }
            if u.solo {
                emit(Some(u.lno), Some(u.end), &u.txt, &u.dtxt, u.fb.as_deref());
            } else {
                cl.get_or_insert(u.lno);
                ce = Some(u.end);
                ct = if ct.is_empty() {
                    u.txt.clone()
                } else {
                    format!("{ct}\n{}", u.txt)
                };
                cfb = u.fb.clone();
                if !u.dtxt.is_empty() {
                    cd = if cd.is_empty() {
                        u.dtxt.clone()
                    } else {
                        format!("{cd}\n{}", u.dtxt)
                    };
                }
            }
        }
        emit(cl, ce, &ct, &cd, cfb.as_deref());
    }

    if chunks.is_empty() && fm_end > 0 {
        let fm_s = format_frontmatter_summary(&fm_meta);
        if !fm_s.is_empty() {
            let title = fm_meta
                .title
                .clone()
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| "(frontmatter)".to_string());
            chunks.push(Chunk {
                heading: title.clone(),
                heading_path: if title != "(frontmatter)" {
                    title
                } else {
                    String::new()
                },
                start_line: 1,
                end_line: fm_end,
                text: fm_s,
                doc_date: path_date.or(fm_date),
                fm_meta,
            });
        }
    }
    Ok(chunks)
}
