//! Tool-side lint acknowledgement / snooze store (v2 key compatible, read-only on corpus).
//!
//! Port of Python `mboost/ack.py`. The store is a JSON file
//! `{"version":1,"entries":{id:{id,path,text,reason,until,created_at,[heading_path],[occurrence>1]}}}`.
//! Writes are atomic and guarded by an exclusive advisory lock; symlinked store files are rejected.

use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::chunking;
use crate::config;
use crate::error::{Error, Result};
use crate::lint::{LintData, LintRecord};

/// Today's local date (Python `datetime.date.today()`).
pub fn today_local() -> NaiveDate {
    chrono::Local::now().date_naive()
}

/// Strict `YYYY-MM-DD` parse (Python `date.fromisoformat`; no unpadded fields).
pub fn parse_iso_date(s: &str) -> Option<NaiveDate> {
    if s.len() != 10 || !s.is_ascii() {
        return None;
    }
    NaiveDate::parse_from_str(s, "%Y-%m-%d").ok()
}

/// One stored acknowledgement. Unknown keys found in an existing store are preserved in `extra`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AckEntry {
    pub id: String,
    pub path: String,
    pub text: String,
    pub reason: String,
    pub until: Option<String>,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occurrence: Option<u64>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Acknowledgements keyed by ack id (sorted, as written to disk).
pub type Acks = BTreeMap<String, AckEntry>;

fn lenient_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn opt_string(m: &mut Map<String, Value>, k: &str) -> Option<String> {
    match m.remove(k) {
        None | Some(Value::Null) => None,
        Some(v) => Some(lenient_string(&v)),
    }
}

impl AckEntry {
    fn from_map(id: &str, mut m: Map<String, Value>) -> AckEntry {
        let entry_id = opt_string(&mut m, "id").unwrap_or_else(|| id.to_string());
        let path = opt_string(&mut m, "path").unwrap_or_default();
        let text = opt_string(&mut m, "text").unwrap_or_default();
        let reason = opt_string(&mut m, "reason").unwrap_or_default();
        let until = opt_string(&mut m, "until");
        let created_at = opt_string(&mut m, "created_at").unwrap_or_default();
        let heading_path = opt_string(&mut m, "heading_path");
        let occurrence = m.remove("occurrence").and_then(|v| v.as_u64());
        AckEntry {
            id: entry_id,
            path,
            text,
            reason,
            until,
            created_at,
            heading_path,
            occurrence,
            extra: m,
        }
    }
}

/// `until` is inclusive; an unparsable date makes the entry inactive; no/empty `until` is always active.
pub fn is_ack_active(entry: &AckEntry, today: NaiveDate) -> bool {
    match entry.until.as_deref() {
        None | Some("") => true,
        Some(u) => parse_iso_date(u).is_some_and(|d| d >= today),
    }
}

/// Lexical equivalent of Python `os.path.normpath`.
pub fn normpath(p: &str) -> String {
    if p.is_empty() {
        return ".".into();
    }
    let initial_slashes = if p.starts_with("//") && !p.starts_with("///") {
        2
    } else {
        usize::from(p.starts_with('/'))
    };
    let mut out: Vec<&str> = vec![];
    for comp in p.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp != ".." || (initial_slashes == 0 && out.is_empty()) || out.last() == Some(&"..") {
            out.push(comp);
        } else if !out.is_empty() {
            out.pop();
        }
    }
    let res = format!("{}{}", "/".repeat(initial_slashes), out.join("/"));
    if res.is_empty() { ".".into() } else { res }
}

fn norm_rel(path: &str) -> String {
    let raw = path.trim();
    if raw.is_empty() {
        String::new()
    } else {
        normpath(raw).replace('\\', "/")
    }
}

/// v2 ack key: `hex(sha256("v2\0<norm path>\0<heading_path>\0<occurrence>\0<stripped line>"))[:16]`.
pub fn ack_key(
    path: &str,
    text: &str,
    heading_path: Option<&str>,
    occurrence: usize,
) -> Result<String> {
    if occurrence < 1 {
        return Err(Error::invalid(format!(
            "occurrence must be >= 1, got {occurrence}"
        )));
    }
    let hp = heading_path.map(str::trim).unwrap_or("");
    let payload = format!(
        "v2\0{}\0{}\0{}\0{}",
        norm_rel(path),
        hp,
        occurrence,
        text.trim()
    );
    let digest = Sha256::digest(payload.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    Ok(hex[..16].to_string())
}

/// Context of one non-blank, non-frontmatter line for ack identity.
#[derive(Debug, Clone, PartialEq)]
pub struct LineAckContext {
    pub line_no: usize,
    pub line: String,
    pub heading: String,
    pub heading_path: String,
    pub occurrence: usize,
    pub heading_levels: Vec<String>,
}

/// Walk `lines` (skipping frontmatter and blank lines) tracking a fence-aware heading stack and a
/// per-`(heading_path, stripped line)` occurrence counter.
pub fn iter_line_ack_contexts(lines: &[String]) -> Vec<LineAckContext> {
    let fm_end = chunking::frontmatter_end_line(lines);
    let (mut heading, mut hp) = (String::new(), String::new());
    let mut levels: Vec<String> = vec![];
    let mut stack: Vec<(usize, String)> = vec![];
    let mut fence: Option<(char, usize)> = None;
    let mut seen: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut out = vec![];
    for (idx, line) in lines.iter().enumerate() {
        let i = idx + 1;
        let stripped = line.trim();
        if i <= fm_end || stripped.is_empty() {
            continue;
        }
        let mut is_fence_line = false;
        match fence {
            None => {
                if let Some(opened) = chunking::match_fence_opener(line) {
                    fence = Some(opened);
                    is_fence_line = true;
                }
            }
            Some((fc, fl)) => {
                if chunking::is_fence_closer(line, fc, fl) {
                    fence = None;
                    is_fence_line = true;
                }
            }
        }
        if fence.is_none()
            && !is_fence_line
            && let Some((level, title)) = chunking::match_heading(line)
        {
            let title = title.trim().to_string();
            while stack.last().is_some_and(|(l, _)| *l >= level) {
                stack.pop();
            }
            stack.push((level, title.clone()));
            heading = title;
            levels = stack.iter().map(|(_, t)| t.clone()).collect();
            hp = levels.join(" > ");
        }
        let counter = seen.entry((hp.clone(), stripped.to_string())).or_insert(0);
        *counter += 1;
        out.push(LineAckContext {
            line_no: i,
            line: line.clone(),
            heading: heading.clone(),
            heading_path: hp.clone(),
            occurrence: *counter,
            heading_levels: levels.clone(),
        });
    }
    out
}

/// `None` -> `None`; empty -> `Error::Invalid`; otherwise a validated ISO date string.
pub fn parse_until_date(until: Option<&str>) -> Result<Option<String>> {
    let Some(u) = until else { return Ok(None) };
    let raw = u.trim();
    if raw.is_empty() {
        return Err(Error::invalid(
            "--until cannot be empty (specify YYYY-MM-DD)",
        ));
    }
    match parse_iso_date(raw) {
        Some(d) => Ok(Some(d.format("%Y-%m-%d").to_string())),
        None => Err(Error::invalid(format!("Invalid isoformat string: '{raw}'"))),
    }
}

fn reject_symlink(path: &Path) -> Result<()> {
    if path.is_symlink() {
        return Err(Error::AckLoad(format!(
            "Symlinks are not allowed for lint-ack file: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Load the ack store. Missing file -> empty. `strict == false` prints `Warning: ...` to stderr and returns what
/// could be read; `strict == true` returns `Error::AckLoad`.
pub fn load_acks(path: &Path, strict: bool) -> Result<Acks> {
    let fail = |msg: String| -> Result<Acks> {
        if strict {
            Err(Error::AckLoad(msg))
        } else {
            eprintln!("Warning: {msg}");
            Ok(Acks::new())
        }
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Acks::new()),
        Err(e) => return fail(format!("Failed to read lint-ack ({}): {e}", path.display())),
    };
    let raw: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => return fail(format!("Failed to read lint-ack ({}): {e}", path.display())),
    };
    let entries = match &raw {
        Value::Object(m) => match m.get("entries") {
            Some(e) => e.as_object(),
            None => Some(m),
        },
        _ => None,
    };
    let Some(entries) = entries else {
        return fail(format!(
            "Invalid lint-ack format ({}): entries is not an object",
            path.display()
        ));
    };
    let mut out = Acks::new();
    for (k, v) in entries {
        match v {
            Value::Object(m) => {
                out.insert(k.clone(), AckEntry::from_map(k, m.clone()));
            }
            _ => {
                let msg = format!(
                    "Invalid lint-ack format ({}): entry {k:?} is not an object",
                    path.display()
                );
                if strict {
                    return Err(Error::AckLoad(msg));
                }
                eprintln!("Warning: {msg}");
            }
        }
    }
    Ok(out)
}

/// Atomically write the store (sorted by id). Rejects a symlinked store path.
pub fn save_acks(entries: &Acks, path: &Path) -> Result<()> {
    reject_symlink(path)?;
    let payload = serde_json::json!({"version": 1, "entries": entries});
    config::atomic_write_text(path, &(serde_json::to_string_pretty(&payload)? + "\n"))
}

/// Lock, strictly load, apply `f`, and save when `f` reports a change. `None` when the store directory is missing and
/// `create_parent` is false.
fn mutate_acks<T>(
    target: &Path,
    create_parent: bool,
    f: impl FnOnce(&mut Acks) -> (bool, T),
) -> Result<Option<T>> {
    reject_symlink(target)?;
    config::with_file_lock(target, create_parent, |locked| {
        if !locked {
            return Ok(None);
        }
        let mut entries = load_acks(target, true)?;
        let (changed, result) = f(&mut entries);
        if changed {
            save_acks(&entries, target)?;
        }
        Ok(Some(result))
    })
}

/// Inputs for [`add_ack`] (everything except the id).
#[derive(Debug, Clone, Default)]
pub struct AddAckOpts<'a> {
    pub reason: &'a str,
    pub until: Option<&'a str>,
    pub path: &'a str,
    pub text: &'a str,
    pub heading_path: &'a str,
    /// Stored only when `> 1`.
    pub occurrence: Option<usize>,
    pub today: Option<NaiveDate>,
}

/// Add or replace an acknowledgement. Returns the stored entry.
pub fn add_ack(ack_file: &Path, ack_id: &str, opts: &AddAckOpts) -> Result<AckEntry> {
    let (aid, reason) = (ack_id.trim(), opts.reason.trim());
    if aid.is_empty() || reason.is_empty() {
        return Err(Error::invalid("ack_id and reason cannot be empty"));
    }
    let hp = opts.heading_path.trim();
    let entry = AckEntry {
        id: aid.to_string(),
        path: norm_rel(opts.path),
        text: opts.text.trim().to_string(),
        reason: reason.to_string(),
        until: parse_until_date(opts.until)?,
        created_at: opts
            .today
            .unwrap_or_else(today_local)
            .format("%Y-%m-%d")
            .to_string(),
        heading_path: (!hp.is_empty()).then(|| hp.to_string()),
        occurrence: opts.occurrence.filter(|o| *o > 1).map(|o| o as u64),
        extra: Map::new(),
    };
    let stored = entry.clone();
    mutate_acks(ack_file, true, move |entries| {
        entries.insert(entry.id.clone(), entry);
        (true, ())
    })?;
    Ok(stored)
}

/// Remove an acknowledgement; `Ok(None)` when it (or the store) does not exist.
pub fn remove_ack(ack_file: &Path, ack_id: &str) -> Result<Option<AckEntry>> {
    let aid = ack_id.trim().to_string();
    Ok(mutate_acks(ack_file, false, |entries| {
        let removed = entries.remove(&aid);
        (removed.is_some(), removed)
    })?
    .flatten())
}

/// Delete all expired acknowledgements; returns how many were removed.
pub fn prune_expired_acks(ack_file: &Path, today: Option<NaiveDate>) -> Result<usize> {
    let reference = today.unwrap_or_else(today_local);
    Ok(mutate_acks(ack_file, false, |entries| {
        let expired: Vec<String> = entries
            .iter()
            .filter(|(_, v)| !is_ack_active(v, reference))
            .map(|(k, _)| k.clone())
            .collect();
        for k in &expired {
            entries.remove(k);
        }
        (!expired.is_empty(), expired.len())
    })?
    .unwrap_or(0))
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(x), Ok(y)) => x.dev() == y.dev() && x.ino() == y.ino(),
        _ => false,
    }
}

fn canon(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf())
}

fn canon_rel(p: &Path, root: &Path) -> String {
    let nr = PathBuf::from(normpath(&root.to_string_lossy()));
    let np = PathBuf::from(normpath(&p.to_string_lossy()));
    if p.exists() {
        if np.exists() && same_file(p, &np) && np.is_absolute() == nr.is_absolute() {
            return chunking::rel_display(&np, Some(&nr));
        }
        return chunking::rel_display(&canon(p), Some(&canon(root)));
    }
    chunking::rel_display(&np, Some(&nr))
}

/// Result of resolving a `path:line` / `path + text` selector to a stable ack identity.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedAck {
    pub id: String,
    /// Corpus-relative POSIX path.
    pub path: String,
    pub text: String,
    pub heading_path: Option<String>,
    pub occurrence: usize,
}

fn join_target(root: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

/// Resolve a 1-based `line_no` of `target_path` (relative to `root` or absolute) to its ack key.
pub fn resolve_line_ack(root: &Path, target_path: &str, line_no: usize) -> Result<ResolvedAck> {
    if line_no == 0 {
        return Err(Error::invalid(format!(
            "line number must be >= 1, got {line_no}"
        )));
    }
    let p = join_target(root, target_path.trim());
    if !p.is_file() {
        return Err(Error::NotFound(format!(
            "Target file not found: {}",
            p.display()
        )));
    }
    let lines = chunking::read_note_lines(&p)?;
    if line_no > lines.len() {
        return Err(Error::invalid(format!(
            "{target_path} has only {} lines (requested: {line_no})",
            lines.len()
        )));
    }
    let rp = canon_rel(&p, root);
    for c in iter_line_ack_contexts(&lines) {
        if c.line_no == line_no {
            let id = ack_key(&rp, &c.line, Some(&c.heading_path), c.occurrence)?;
            return Ok(ResolvedAck {
                id,
                path: rp,
                text: c.line,
                heading_path: Some(c.heading_path),
                occurrence: c.occurrence,
            });
        }
    }
    Err(Error::invalid(format!(
        "{rp}:{line_no} is blank or inside YAML frontmatter and cannot be acknowledged"
    )))
}

/// Resolve a line by its text (optionally disambiguated by heading / occurrence).
/// With `require_match == false` a missing file or line yields a synthetic id (for cleaning stale acks).
pub fn resolve_text_ack(
    root: &Path,
    target_path: &str,
    text: &str,
    heading_path: Option<&str>,
    occurrence: Option<usize>,
    require_match: bool,
) -> Result<ResolvedAck> {
    let (t_text, r_path) = (text.trim(), target_path.trim());
    if t_text.is_empty() || r_path.is_empty() {
        return Err(Error::invalid("path and text cannot be empty"));
    }
    if occurrence == Some(0) {
        return Err(Error::invalid("occurrence must be >= 1, got 0"));
    }
    let p = join_target(root, r_path);
    let rp = canon_rel(&p, root);
    let want_h = heading_path.map(|h| h.trim().to_string());
    let synthetic = |hp: Option<String>, occ: usize| -> Result<ResolvedAck> {
        Ok(ResolvedAck {
            id: ack_key(&rp, t_text, hp.as_deref(), occ)?,
            path: rp.clone(),
            text: t_text.to_string(),
            heading_path: hp,
            occurrence: occ,
        })
    };
    if !p.is_file() {
        if require_match {
            return Err(Error::NotFound(format!(
                "Target file not found: {}",
                p.display()
            )));
        }
        return synthetic(want_h, occurrence.unwrap_or(1));
    }
    let matches: Vec<LineAckContext> = iter_line_ack_contexts(&chunking::read_note_lines(&p)?)
        .into_iter()
        .filter(|c| c.line.trim() == t_text)
        .collect();
    let mut filt: Vec<&LineAckContext> = match &want_h {
        None => matches.iter().collect(),
        Some(h) => {
            let by_path: Vec<_> = matches.iter().filter(|m| &m.heading_path == h).collect();
            if !by_path.is_empty() {
                by_path
            } else if !h.is_empty() {
                matches.iter().filter(|m| &m.heading == h).collect()
            } else {
                vec![]
            }
        }
    };
    if let Some(o) = occurrence {
        filt.retain(|m| m.occurrence == o);
    }
    if filt.len() == 1 {
        let c = filt[0];
        let id = ack_key(&rp, &c.line, Some(&c.heading_path), c.occurrence)?;
        return Ok(ResolvedAck {
            id,
            path: rp.clone(),
            text: c.line.clone(),
            heading_path: Some(c.heading_path.clone()),
            occurrence: c.occurrence,
        });
    }
    if filt.len() > 1 {
        let locs: Vec<String> = filt
            .iter()
            .map(|c| {
                let hp = if c.heading_path.is_empty() {
                    "(no heading)"
                } else {
                    c.heading_path.as_str()
                };
                format!("{rp}:{} [{hp} #{}]", c.line_no, c.occurrence)
            })
            .collect();
        return Err(Error::invalid(format!(
            "Multiple lines match ({}). Specify `path:line`, `--heading`, `--occurrence`, or `--id`.",
            locs.join(", ")
        )));
    }
    if require_match {
        return Err(Error::invalid(format!(
            "No matching line found in {rp}. Check `path:line` or use `--id` from lint output."
        )));
    }
    synthetic(want_h, occurrence.unwrap_or(1))
}

/// Move acknowledged records out of `candidates` / `upcoming_open` / `stale` into the `acked_*` lists.
pub fn apply_acks(mut data: LintData, entries: &Acks, today: Option<NaiveDate>) -> LintData {
    let reference = today.unwrap_or(data.today);
    let active: BTreeMap<&String, &AckEntry> = entries
        .iter()
        .filter(|(_, v)| is_ack_active(v, reference))
        .collect();
    let split = |records: Vec<LintRecord>| -> (Vec<LintRecord>, Vec<LintRecord>) {
        let (mut kept, mut acked) = (vec![], vec![]);
        for mut rec in records {
            let aid = if rec.ack_id.is_empty() {
                ack_key(
                    &rec.path,
                    &rec.text,
                    Some(&rec.heading_path),
                    rec.occurrence,
                )
                .unwrap_or_default()
            } else {
                rec.ack_id.clone()
            };
            match active.get(&aid) {
                Some(m) => {
                    rec.ack = Some((*m).clone());
                    acked.push(rec);
                }
                None => kept.push(rec),
            }
        }
        (kept, acked)
    };
    let (kc, ac) = split(std::mem::take(&mut data.candidates));
    let (ku, au) = split(std::mem::take(&mut data.upcoming_open));
    let (ks, asx) = split(std::mem::take(&mut data.stale));
    data.acked_count = ac.len() + au.len() + asx.len();
    data.candidates = kc;
    data.upcoming_open = ku;
    data.stale = ks;
    data.acked_candidates = ac;
    data.acked_upcoming_open = au;
    data.acked_stale = asx;
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normpath_matches_python() {
        assert_eq!(normpath("memory/./a.md"), "memory/a.md");
        assert_eq!(normpath("a/b/../c"), "a/c");
        assert_eq!(normpath("../a"), "../a");
        assert_eq!(normpath("/a/../.."), "/");
        assert_eq!(normpath("./"), ".");
        assert_eq!(normpath("a//b"), "a/b");
    }

    #[test]
    fn iso_date_is_strict() {
        assert!(parse_iso_date("2026-12-08").is_some());
        assert!(parse_iso_date("2026-1-8").is_none());
        assert!(parse_iso_date("2026-13-01").is_none());
        assert!(parse_iso_date("0001-01-01").is_some());
    }
}
