//! Safe, strictly read-only citation and section retrieval (`mboost get` / MCP `memory_get`).
//!
//! Port of Python `mboost/retrieve.py`.
//!
//! Symlink policy: the target is first resolved with `realpath` and must lie inside the configured corpus. The final
//! read opens the resolved file with `O_NOFOLLOW` (`0x100` on macOS, `0o400000` on Linux, libc-free via
//! `OpenOptionsExt::custom_flags`) and also verifies `lstat` + `fstat` (`dev`/`ino`), matching Python's `O_NOFOLLOW`
//! semantics and preventing TOCTOU symlink-replacement races.

use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::chunking::{self, FmMeta};
use crate::config::{self, AppConfig};
use crate::error::{Error, Result};

static HASH_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^L([0-9]+)(?:-L?([0-9]+))?$").unwrap());
static COLON_LINE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r":([0-9]+)(?:-([0-9]+))?$").unwrap());

/// Default `max_chars` for [`get_memory`].
pub const DEFAULT_MAX_CHARS: usize = 24_000;

/// Optional selectors of [`get_memory`].
#[derive(Debug, Clone)]
pub struct GetOptions<'a> {
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
    /// Extra lines on both sides of an explicit line range.
    pub context: usize,
    /// Expand to the enclosing Markdown section.
    pub section: bool,
    /// Heading title / heading path to read (exact then substring, case-insensitive).
    pub heading: Option<&'a str>,
    pub max_chars: usize,
}

impl Default for GetOptions<'_> {
    fn default() -> Self {
        GetOptions {
            start_line: None,
            end_line: None,
            context: 0,
            section: false,
            heading: None,
            max_chars: DEFAULT_MAX_CHARS,
        }
    }
}

/// Result of [`get_memory`]; serialises to the same JSON keys as Python.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemoryResult {
    pub path: String,
    pub citation: String,
    pub tier: String,
    pub heading: String,
    pub heading_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub truncated: bool,
    /// `{}` or an object with any of `title, summary, role, aliases, tags`.
    pub frontmatter: Value,
    pub text: String,
}

fn parse_num(s: &str, raw: &str) -> Result<usize> {
    s.parse::<usize>()
        .map_err(|_| Error::invalid(format!("Invalid line range in target: {raw:?}")))
}

fn range_of(start: &str, end: Option<&str>, raw: &str) -> Result<(usize, usize)> {
    let s = parse_num(start, raw)?;
    let e = match end {
        Some(e) => parse_num(e, raw)?,
        None => s,
    };
    if s < 1 || e < s {
        return Err(Error::invalid(format!(
            "Invalid line range in target: {raw:?}"
        )));
    }
    Ok((s, e))
}

/// Parse `path`, `path#L10`, `path#L10-L25`, `path:10`, or `path:10-25`.
pub fn parse_target(target: &str) -> Result<(String, Option<usize>, Option<usize>)> {
    let raw = target.trim();
    if raw.is_empty() {
        return Err(Error::invalid("Target path cannot be empty"));
    }
    if let Some((path_part, frag)) = raw.rsplit_once('#') {
        let Some(m) = HASH_LINE_RE.captures(frag.trim()) else {
            return Err(Error::invalid(format!(
                "Invalid line anchor in target: {raw:?} (expected #L<n> or #L<start>-L<end>)"
            )));
        };
        let (s, e) = range_of(&m[1], m.get(2).map(|x| x.as_str()), raw)?;
        if path_part.trim().is_empty() {
            return Err(Error::invalid(format!(
                "Missing file path in target: {raw:?}"
            )));
        }
        return Ok((path_part.trim().to_string(), Some(s), Some(e)));
    }
    if let Some(m) = COLON_LINE_RE.captures(raw) {
        let path_part = &raw[..m.get(0).map_or(0, |x| x.start())];
        // Avoid confusing a single-letter Windows drive prefix (e.g. C:10) with a path.
        let drive = path_part.chars().count() == 1 && path_part.chars().all(char::is_alphabetic);
        if !path_part.is_empty() && !drive {
            let (s, e) = range_of(&m[1], m.get(2).map(|x| x.as_str()), raw)?;
            return Ok((path_part.trim().to_string(), Some(s), Some(e)));
        }
    }
    Ok((raw.to_string(), None, None))
}

fn expanduser(raw: &str) -> PathBuf {
    if (raw == "~" || raw.starts_with("~/"))
        && let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty())
    {
        return PathBuf::from(home).join(raw[1..].trim_start_matches('/'));
    }
    PathBuf::from(raw)
}

/// Read `path` as UTF-8 (lossy), refusing symlinks; BOM stripped, split like Python `str.splitlines()`.
fn read_lines_nofollow(path: &Path) -> Result<Vec<String>> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let refuse = || Error::invalid(format!("Refusing to follow symlink while reading: {name}"));
    if std::fs::symlink_metadata(path)?.file_type().is_symlink() {
        return Err(refuse());
    }
    let mut oo = std::fs::OpenOptions::new();
    oo.read(true);
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        oo.custom_flags(0x100); // O_NOFOLLOW on macOS
    }
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        oo.custom_flags(0o100000); // O_NOFOLLOW on Linux ARM/AArch64
    }
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "aarch64", target_arch = "arm"))
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        oo.custom_flags(0o400000); // O_NOFOLLOW on Linux x86_64/other
    }
    let mut file = match oo.open(path) {
        Ok(f) => f,
        #[cfg(target_os = "macos")]
        Err(e) if e.raw_os_error() == Some(62) => return Err(refuse()), // ELOOP
        #[cfg(target_os = "linux")]
        Err(e) if e.raw_os_error() == Some(40) => return Err(refuse()), // ELOOP
        Err(e) => return Err(e.into()),
    };
    let (opened, at_path) = (file.metadata()?, std::fs::symlink_metadata(path)?);
    if at_path.file_type().is_symlink()
        || opened.dev() != at_path.dev()
        || opened.ino() != at_path.ino()
    {
        return Err(refuse());
    }
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    Ok(split_lines(text.strip_prefix('\u{feff}').unwrap_or(&text)))
}

/// `str.splitlines()` for `\n`, `\r\n`, `\r` (the separators that occur in Markdown notes).
fn split_lines(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut it = text.chars().peekable();
    let mut pending = false;
    while let Some(c) = it.next() {
        match c {
            '\n' => {
                out.push(std::mem::take(&mut cur));
                pending = false;
            }
            '\r' => {
                if it.peek() == Some(&'\n') {
                    it.next();
                }
                out.push(std::mem::take(&mut cur));
                pending = false;
            }
            _ => {
                cur.push(c);
                pending = true;
            }
        }
    }
    if pending {
        out.push(cur);
    }
    out
}

/// Resolve `path_str` strictly inside the configured read-only Markdown corpus. Returns `(real_path, rel_path)`.
pub fn resolve_corpus_file(path_str: &str, cfg: &AppConfig) -> Result<(PathBuf, String)> {
    let cleaned = path_str.trim();
    if cleaned.is_empty() {
        return Err(Error::invalid("Target path cannot be empty"));
    }
    let raw_p = expanduser(cleaned);
    let cand = if raw_p.is_absolute() {
        raw_p
    } else {
        cfg.root.join(raw_p)
    };
    let real = config::resolve_lenient(&cand);
    let root_real = config::resolve_lenient(&cfg.root);
    let mut allowed = false;
    let memory_file_ok = cfg.memory_file.as_ref().is_some_and(|mf| {
        !chunking::is_escaping_default_anchor(mf, Some(&cfg.root))
            && real == config::resolve_lenient(mf)
    });
    if memory_file_ok {
        allowed = true;
    } else if !chunking::is_escaping_default_anchor(&cfg.memory_dir, Some(&cfg.root)) {
        let md_real = config::resolve_lenient(&cfg.memory_dir);
        if let Ok(rel_in_md) = real.strip_prefix(&md_real) {
            let parts: Vec<String> = rel_in_md
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            let mut in_excluded = parts.len() >= 2 && cfg.excluded_dirs.contains(&parts[0]);
            if !in_excluded {
                in_excluded = cfg.excluded_dirs.iter().any(|ex| {
                    let ex_dir = cfg.memory_dir.join(ex);
                    ex_dir.exists() && real.starts_with(config::resolve_lenient(&ex_dir))
                });
            }
            allowed = !in_excluded;
        }
    }
    if !allowed {
        return Err(Error::invalid(format!(
            "Refusing to read path outside configured memory corpus: {cleaned}"
        )));
    }
    if !real
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("md"))
    {
        return Err(Error::invalid(format!(
            "Only Markdown (.md) corpus files can be read: {cleaned}"
        )));
    }
    if !real.exists() {
        return Err(Error::NotFound(format!("Memory file not found: {cleaned}")));
    }
    if !real.is_file() {
        return Err(Error::invalid(format!(
            "Target path is not a regular file: {cleaned}"
        )));
    }
    let rel = chunking::rel_display(&real, Some(&root_real));
    Ok((real, rel))
}

#[derive(Debug, Clone)]
struct Heading {
    line: usize,
    level: usize,
    title: String,
    path: String,
}

/// All ATX headings outside fences (after frontmatter) with their heading paths.
fn scan_headings(lines: &[String], fm_end: usize) -> Vec<Heading> {
    let mut out = vec![];
    let mut stack: Vec<(usize, String)> = vec![];
    let mut fence: Option<(char, usize)> = None;
    for (idx, line) in lines.iter().enumerate() {
        let i = idx + 1;
        if i <= fm_end {
            continue;
        }
        match fence {
            None => {
                if let Some(opened) = chunking::match_fence_opener(line) {
                    fence = Some(opened);
                    continue;
                }
            }
            Some((fc, fl)) => {
                if chunking::is_fence_closer(line, fc, fl) {
                    fence = None;
                }
                continue;
            }
        }
        if let Some((level, title)) = chunking::match_heading(line) {
            let title = title.trim().to_string();
            while stack.last().is_some_and(|(l, _)| *l >= level) {
                stack.pop();
            }
            stack.push((level, title.clone()));
            let path = stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");
            out.push(Heading {
                line: i,
                level,
                title,
                path,
            });
        }
    }
    out
}

fn heading_at_line(headings: &[Heading], line_no: usize) -> (String, String) {
    let mut best = ("(no heading)".to_string(), String::new());
    for h in headings {
        if h.line <= line_no {
            best = (h.title.clone(), h.path.clone());
        } else {
            break;
        }
    }
    best
}

/// `(start, end, title, heading_path)` of the section opened by `headings[idx]`.
fn bounds_of(headings: &[Heading], idx: usize, total: usize) -> (usize, usize, String, String) {
    let h = &headings[idx];
    let end = headings[idx + 1..]
        .iter()
        .find(|n| n.level <= h.level)
        .map_or(total, |n| n.line - 1);
    (h.line, end.max(h.line), h.title.clone(), h.path.clone())
}

fn section_by_heading(
    headings: &[Heading],
    total: usize,
    query: &str,
) -> Result<(usize, usize, String, String)> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return Err(Error::invalid("--heading cannot be empty"));
    }
    let idx = headings
        .iter()
        .position(|h| h.path.to_lowercase() == q || h.title.to_lowercase() == q)
        .or_else(|| {
            headings.iter().position(|h| {
                h.path.to_lowercase().contains(&q) || h.title.to_lowercase().contains(&q)
            })
        });
    match idx {
        Some(i) => Ok(bounds_of(headings, i, total)),
        None => Err(Error::invalid(format!("Heading not found: {query:?}"))),
    }
}

fn section_by_line(
    headings: &[Heading],
    total: usize,
    fm_end: usize,
    anchor: usize,
) -> (usize, usize, String, String) {
    let idx = headings.iter().rposition(|h| h.line <= anchor);
    match idx {
        Some(i) => bounds_of(headings, i, total),
        None => {
            if fm_end > 0 && (fm_end >= total || anchor <= fm_end) {
                return (1, fm_end, "(frontmatter)".into(), String::new());
            }
            let start = if total > 0 { total.min(fm_end + 1) } else { 1 };
            let end = headings.first().map_or(total, |h| h.line - 1);
            (start, end.max(start), "(no heading)".into(), String::new())
        }
    }
}

fn fm_to_value(fm: &FmMeta) -> Value {
    let mut m = Map::new();
    if let Some(t) = &fm.title {
        m.insert("title".into(), Value::String(t.clone()));
    }
    if let Some(s) = &fm.summary {
        m.insert("summary".into(), Value::String(s.clone()));
    }
    if let Some(r) = &fm.role {
        m.insert("role".into(), Value::String(r.clone()));
    }
    if !fm.aliases.is_empty() {
        m.insert(
            "aliases".into(),
            Value::Array(fm.aliases.iter().cloned().map(Value::String).collect()),
        );
    }
    if !fm.tags.is_empty() {
        m.insert(
            "tags".into(),
            Value::Array(fm.tags.iter().cloned().map(Value::String).collect()),
        );
    }
    Value::Object(m)
}

/// Read a citation, line range, context window, or Markdown section from the corpus.
pub fn get_memory(target: &str, cfg: &AppConfig, opts: &GetOptions) -> Result<MemoryResult> {
    if opts.max_chars == 0 {
        return Err(Error::invalid("max_chars must be >= 1, got 0"));
    }
    let (path_part, parsed_start, parsed_end) = parse_target(target)?;
    let eff_start = opts.start_line.or(parsed_start);
    let mut eff_end = opts.end_line.or(if opts.start_line.is_none() {
        parsed_end
    } else {
        opts.start_line
    });
    let mut eff_start = eff_start;
    if eff_start.is_none() && eff_end.is_some() {
        eff_start = Some(1);
    }
    if let Some(s) = eff_start
        && s < 1
    {
        return Err(Error::invalid(format!("start_line must be >= 1, got {s}")));
    }
    if let Some(e) = eff_end {
        if e < 1 {
            return Err(Error::invalid(format!("end_line must be >= 1, got {e}")));
        }
        if let Some(s) = eff_start
            && e < s
        {
            return Err(Error::invalid(format!(
                "end_line ({e}) cannot be less than start_line ({s})"
            )));
        }
    }

    let (real, rel) = resolve_corpus_file(&path_part, cfg)?;
    let lines = read_lines_nofollow(&real)?;
    let total = lines.len();
    let fm_end = chunking::frontmatter_end_line(&lines);
    let fm_meta = if fm_end > 0 {
        chunking::extract_frontmatter_meta(&lines[..fm_end])
    } else {
        FmMeta::default()
    };
    let frontmatter = fm_to_value(&fm_meta);
    let headings = scan_headings(&lines, fm_end);

    let real_root = config::resolve_lenient(&cfg.root);
    let memory_file_rel = cfg
        .memory_file
        .as_ref()
        .filter(|m| m.exists())
        .map(|m| chunking::rel_display(&config::resolve_lenient(m), Some(&real_root)));
    let mem_dir_rel = chunking::memory_dir_rel(cfg, Some(&real_root));
    let tier = chunking::classify_tier(&rel, memory_file_rel.as_deref(), mem_dir_rel.as_deref())
        .to_string();

    if total == 0 {
        if let Some(s) = eff_start {
            return Err(Error::invalid(format!(
                "{rel} is empty (requested line {s})"
            )));
        }
        return Ok(MemoryResult {
            path: rel.clone(),
            citation: rel,
            tier,
            heading: "(no heading)".into(),
            heading_path: String::new(),
            start_line: 0,
            end_line: 0,
            total_lines: 0,
            truncated: false,
            frontmatter,
            text: String::new(),
        });
    }

    let too_long =
        |n: usize| Error::invalid(format!("{rel} has only {total} lines (requested: {n})"));
    let (s_line, e_line, h_title, h_path);
    if let Some(h) = opts.heading {
        (s_line, e_line, h_title, h_path) = section_by_heading(&headings, total, h)?;
    } else if opts.section {
        let anchor = eff_start.unwrap_or(if fm_end < total {
            total.min(fm_end + 1)
        } else {
            1
        });
        if anchor > total {
            return Err(too_long(anchor));
        }
        (s_line, e_line, h_title, h_path) = section_by_line(&headings, total, fm_end, anchor);
    } else if let Some(es) = eff_start {
        if es > total {
            return Err(too_long(es));
        }
        let raw_end = eff_end.take().unwrap_or(es);
        s_line = es.saturating_sub(opts.context).max(1);
        e_line = total.min(raw_end + opts.context);
        (h_title, h_path) = heading_at_line(&headings, es);
    } else {
        s_line = 1;
        e_line = total;
        (h_title, h_path) = heading_at_line(&headings, total.min(fm_end + 1));
    }

    let mut selected: Vec<&String> = lines[s_line - 1..e_line.min(total)].iter().collect();
    // Trim trailing blank lines for section reads without collapsing explicit line ranges.
    if opts.section || opts.heading.is_some() {
        while selected.len() > 1 && selected.last().is_some_and(|l| l.trim().is_empty()) {
            selected.pop();
        }
    }

    let (mut truncated, mut kept, mut acc): (bool, Vec<String>, usize) = (false, vec![], 0);
    for (idx, ln) in selected.iter().enumerate() {
        let n = ln.chars().count();
        let add_len = n + usize::from(idx > 0);
        if !kept.is_empty() && acc + add_len > opts.max_chars {
            truncated = true;
            break;
        }
        if kept.is_empty() && n > opts.max_chars {
            kept.push(ln.chars().take(opts.max_chars).collect());
            truncated = true;
            break;
        }
        kept.push((*ln).clone());
        acc += add_len;
    }
    let actual_end = if kept.is_empty() {
        s_line
    } else {
        s_line + kept.len() - 1
    };
    Ok(MemoryResult {
        path: rel.clone(),
        citation: chunking::format_citation(&rel, s_line, Some(actual_end)),
        tier,
        heading: h_title,
        heading_path: h_path,
        start_line: s_line,
        end_line: actual_end,
        total_lines: total,
        truncated,
        frontmatter,
        text: kept.join("\n"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_lines_matches_python() {
        assert_eq!(split_lines("a\r\nb\nc"), vec!["a", "b", "c"]);
        assert_eq!(split_lines("a\n"), vec!["a"]);
        assert_eq!(split_lines(""), Vec::<String>::new());
        assert_eq!(split_lines("\n\n"), vec!["", ""]);
    }

    #[test]
    fn parse_target_variants() {
        assert_eq!(
            parse_target("MEMORY.md").unwrap(),
            ("MEMORY.md".into(), None, None)
        );
        assert_eq!(
            parse_target("a.md#L10-L25").unwrap(),
            ("a.md".into(), Some(10), Some(25))
        );
        assert_eq!(
            parse_target("a.md#l4-8").unwrap(),
            ("a.md".into(), Some(4), Some(8))
        );
        assert_eq!(
            parse_target("a.md:5-12").unwrap(),
            ("a.md".into(), Some(5), Some(12))
        );
        for bad in [
            "",
            "  ",
            "a.md#bad",
            "a.md#L0",
            "a.md#L10-L5",
            "a.md:10-5",
            "#L1",
        ] {
            assert!(parse_target(bad).is_err(), "{bad}");
        }
    }
}
