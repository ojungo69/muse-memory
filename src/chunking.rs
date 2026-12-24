//! Contract stub (signatures are the cross-worker API; bodies are implemented by `core-search`).
//! Mirrors Python `mboost/chunking.py` v0.3.0 exactly (line numbers are 1-based, paths are POSIX-relative).
use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use serde::Serialize;

use crate::config::AppConfig;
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
        self.title.is_none() && self.summary.is_none() && self.role.is_none() && self.aliases.is_empty() && self.tags.is_empty()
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

/// All dates found in `text` with their byte offsets (ISO `YYYY-MM-DD` and `YYYY年M月D日`).
/// `exclude_slugs` drops dates that look like part of an identifier (e.g. `v2026-12-09-build`).
pub fn parse_dates(text: &str, exclude_slugs: bool) -> Vec<(NaiveDate, usize)> {
    todo!()
}
pub fn extract_path_date(path: &Path) -> Option<String> {
    todo!()
}
/// `heading_path` is the `" > "`-joined heading stack (or a single title).
pub fn extract_heading_date(heading_path: &str) -> Option<String> {
    todo!()
}
/// `YYYY-MM-DD.md` -> date.
pub fn daily_file_date(file_name: &str) -> Option<NaiveDate> {
    todo!()
}
pub fn memory_dir_rel(cfg: &AppConfig, root: Option<&Path>) -> Option<String> {
    todo!()
}
/// One of `evergreen|bank|entity|daily|other`.
pub fn classify_tier(rel_path: &str, memory_file_rel: Option<&str>, memory_dir_rel: Option<&str>) -> &'static str {
    todo!()
}
pub fn format_citation(path: &str, start_line: usize, end_line: Option<usize>) -> String {
    todo!()
}
pub fn format_frontmatter_summary(fm: &FmMeta) -> String {
    todo!()
}
pub fn format_chunk_meta(rel_path: &str, heading_path: &str, doc_date: Option<&str>, fm: Option<&FmMeta>) -> String {
    todo!()
}
pub fn format_indexed_text(meta: &str, text: &str) -> String {
    todo!()
}
pub fn match_fence_opener(line: &str) -> Option<(char, usize)> {
    todo!()
}
pub fn is_fence_closer(line: &str, fence_char: char, fence_len: usize) -> bool {
    todo!()
}
/// ATX heading: returns `(level, title)` (up to 3 leading spaces allowed).
pub fn match_heading(line: &str) -> Option<(usize, String)> {
    todo!()
}
/// Python `OPEN_MARKER_RE.match(line)` (`⏳ OPEN` task marker at line start, optional list/heading/checkbox/emphasis prefix).
pub fn open_marker_match(line: &str) -> bool {
    todo!()
}
/// Python `DONE_MARKER_RE.search(line)` (`✅`, `✔ DONE`, `\bDONE\b`).
pub fn done_marker_search(line: &str) -> bool {
    todo!()
}
/// Number of leading lines occupied by valid YAML frontmatter (0 when none/invalid).
pub fn frontmatter_end_line(lines: &[String]) -> usize {
    todo!()
}
pub fn extract_frontmatter_date(frontmatter_lines: &[String], prefer_updated: bool) -> Option<String> {
    todo!()
}
pub fn extract_frontmatter_meta(frontmatter_lines: &[String]) -> FmMeta {
    todo!()
}
/// True when `anchor` is a symlink inside `root` pointing outside `root`.
pub fn is_escaping_default_anchor(anchor: &Path, root: Option<&Path>) -> bool {
    todo!()
}
/// Sorted Markdown corpus files (MEMORY.md first, then memory_dir recursively; no symlink escape, excluded top-level dirs skipped).
pub fn target_files(cfg: &AppConfig) -> Vec<PathBuf> {
    todo!()
}
/// POSIX path relative to `root` (falls back to resolved relative, then absolute).
pub fn rel_display(p: &Path, root: Option<&Path>) -> String {
    todo!()
}
/// File lines with BOM stripped and `\r\n`/`\n` split (like Python `str.splitlines()`).
pub fn read_note_lines(path: &Path) -> Result<Vec<String>> {
    todo!()
}
pub fn chunk_file(path: &Path, max_chunk_chars: usize) -> Result<Vec<Chunk>> {
    todo!()
}
