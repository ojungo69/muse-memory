//! Hybrid search: dual FTS5 (unicode61 remove_diacritics 2 + trigram) + script-aware short-term IDF
//! + normalized literal-term matching + cosine dot product + confidence-gated RRF + tier & daily recency boosts.
//!
//! Mirrors Python `mboost/search.py` v0.3.0.
use std::collections::{BTreeSet, HashMap, HashSet};

use chrono::NaiveDate;
use rusqlite::{Connection, OptionalExtension, params_from_iter};
use serde_json::{Value, json};
use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

use crate::chunking;
use crate::config::{AppConfig, ModelSpec, VALID_TIERS};
use crate::db::{self, casefold};
use crate::embeddings::{self, EmbedFn};
use crate::error::{Error, Result};

pub const HYBRID_FTS_BASE: f64 = 0.35;
pub const HYBRID_FTS_SPAN: f64 = 1.45;
pub const HYBRID_BM25_TAU: f64 = 3.0;
pub const HYBRID_REL_BM25_MIX: f64 = 0.30;
pub const HYBRID_REL_VEC_MIX: f64 = 0.25;
pub const HYBRID_VEC_WEIGHT: f64 = 1.0;
pub const HYBRID_RRF_K: usize = 20;
pub const SHORT_TERM_WEIGHT: f64 = 2.5;
pub const RECENCY_FLOOR: f64 = 0.85;
pub const RECENCY_SPAN: f64 = 0.15;

const TRIM_PUNCT: &str = ".,!?;:()[]{}\"'<>、。！？「」『』（）【】《》“”‘’";
const BOUNDARY_SEPS: &str = ".,!?;:()[]{}\"'<>、。！？「」『』（）【】《》“”‘’-_/\\・·—–~";
const NON_ASCII_GLOB: &str = "*[^\x01-\x7f]*";
const EN_SHORT_STOPWORDS: &[&str] = &[
    "a", "an", "as", "at", "be", "by", "do", "he", "if", "in", "is", "it", "me", "my", "no", "of",
    "on", "or", "so", "to", "up", "us", "we",
];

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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedQuery {
    pub trigram_phrases: Vec<String>,
    pub word_terms: Vec<String>,
    pub short_terms: Vec<String>,
    pub folded: Vec<String>,
    pub literal_terms: Vec<String>,
}

// ---------------------------------------------------------------------------------------------------------------
// Unicode & normalization helpers

fn is_unspaced(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x0E00..=0x0E7F
            | 0x0E80..=0x0EFF
            | 0x1000..=0x109F
            | 0x1780..=0x17FF
    )
}

fn is_mixed_script(c: char) -> bool {
    is_unspaced(c) || matches!(c as u32, 0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F)
}

fn is_unicode_word_char(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::LowercaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::UppercaseLetter
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

fn is_word_char(c: char) -> bool {
    c == '_' || is_unicode_word_char(c)
}

fn is_non_mixed_word_char(c: char) -> bool {
    is_unicode_word_char(c) && !is_mixed_script(c)
}

fn is_punct_or_sym(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
            | GeneralCategory::MathSymbol
            | GeneralCategory::CurrencySymbol
            | GeneralCategory::ModifierSymbol
            | GeneralCategory::OtherSymbol
    )
}

fn is_punct_sensitive(token: &str) -> bool {
    let mut it = token.chars();
    let Some(first) = it.next() else { return false };
    let last = it.next_back().unwrap_or(first);
    if is_punct_or_sym(first) || is_punct_or_sym(last) {
        return true;
    }
    token
        .chars()
        .any(|c| is_punct_or_sym(c) && c != '\'' && c != '’')
}

fn is_trim_char(ch: char, chars: &str) -> bool {
    if chars.contains(ch) {
        return true;
    }
    let nch: String = ch.nfkc().collect();
    !nch.is_empty() && nch.chars().all(|c| chars.contains(c))
}

fn strip_chars_nfkc<'a>(s: &'a str, chars: &str, left: bool, right: bool) -> &'a str {
    let mut start = 0;
    let mut end = s.len();
    if left {
        for (i, c) in s.char_indices() {
            if is_trim_char(c, chars) {
                start = i + c.len_utf8();
            } else {
                break;
            }
        }
    }
    if right && start < end {
        for (i, c) in s[start..end].char_indices().rev() {
            if is_trim_char(c, chars) {
                end = start + i;
            } else {
                break;
            }
        }
    }
    &s[start..end]
}

fn strip_exact<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c| chars.contains(c))
}

fn clen(s: &str) -> usize {
    s.chars().count()
}

/// NFKC + full Unicode casefold.
pub fn fold(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    casefold(&text.nfkc().collect::<String>())
}

/// NFKC + casefold + strip combining diacritical marks (U+0300..=U+036F), preserving kana dakuten (U+3099/U+309A).
pub fn fold_literal(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let folded = fold(text);
    if folded.is_ascii() {
        return folded;
    }
    folded
        .nfd()
        .filter(|&c| !(0x0300..=0x036F).contains(&(c as u32)))
        .nfc()
        .collect()
}

fn unicode_word_runs(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in s.char_indices() {
        if is_unicode_word_char(c) {
            start.get_or_insert(i);
        } else if let Some(st) = start.take() {
            out.push(&s[st..i]);
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

fn unspaced_runs(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in s.char_indices() {
        if is_unspaced(c) {
            start.get_or_insert(i);
        } else if let Some(st) = start.take() {
            out.push(&s[st..i]);
        }
    }
    if let Some(st) = start {
        out.push(&s[st..]);
    }
    out
}

/// Equivalent to `(MIXED_SCRIPT_RE.split(s), MIXED_SCRIPT_RE.findall(s))`.
fn split_mixed_script(s: &str) -> (Vec<&str>, Vec<&str>) {
    let mut parts = Vec::new();
    let mut runs = Vec::new();
    let mut last = 0usize;
    let mut in_run: Option<usize> = None;
    for (i, c) in s.char_indices() {
        if is_mixed_script(c) {
            if in_run.is_none() {
                parts.push(&s[last..i]);
                in_run = Some(i);
            }
        } else if let Some(rs) = in_run.take() {
            runs.push(&s[rs..i]);
            last = i;
        }
    }
    if let Some(rs) = in_run {
        runs.push(&s[rs..]);
        parts.push("");
    } else {
        parts.push(&s[last..]);
    }
    (parts, runs)
}

// ---------------------------------------------------------------------------------------------------------------
// Validation & scoring multipliers

/// `YYYY-MM-DD` validation (Err(`Error::Invalid`) otherwise); empty -> `None`.
pub fn norm_date(v: &str) -> Result<Option<String>> {
    let raw = v.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    let bytes = raw.as_bytes();
    let strict_shape = bytes.len() == 10 && bytes[4] == b'-' && bytes[7] == b'-';
    if strict_shape && let Ok(d) = NaiveDate::parse_from_str(raw, "%Y-%m-%d") {
        return Ok(Some(d.format("%Y-%m-%d").to_string()));
    }
    Err(Error::invalid(format!(
        "Invalid ISO date: {raw:?} (expected YYYY-MM-DD)"
    )))
}

/// Comma-split, lower-cased, validated against `config::VALID_TIERS`.
pub fn norm_tiers(tiers: &[String]) -> Result<Option<BTreeSet<String>>> {
    if tiers.is_empty() {
        return Ok(None);
    }
    let mut out = BTreeSet::new();
    for raw in tiers {
        for part in raw.split(',') {
            let t = part.trim().to_lowercase();
            if t.is_empty() {
                continue;
            }
            if !VALID_TIERS.contains(&t.as_str()) {
                return Err(Error::invalid(format!(
                    "Unsupported memory tier: {t:?} (available: {})",
                    VALID_TIERS.join(", ")
                )));
            }
            out.insert(t);
        }
    }
    Ok(if out.is_empty() { None } else { Some(out) })
}

fn tier_boost_value(tier: &str) -> f64 {
    match tier {
        "evergreen" => 1.12,
        "bank" => 1.10,
        "entity" => 1.06,
        _ => 1.0,
    }
}

fn recency_multiplier(
    tier: &str,
    doc_date: Option<&str>,
    ref_today: NaiveDate,
    half_life_days: f64,
) -> f64 {
    if tier != "daily" || half_life_days <= 0.0 {
        return 1.0;
    }
    let Some(ds) = doc_date.filter(|s| !s.is_empty()) else {
        return 1.0;
    };
    let Ok(d) = NaiveDate::parse_from_str(ds, "%Y-%m-%d") else {
        return 1.0;
    };
    let age_days = (ref_today - d).num_days();
    if age_days <= 0 {
        return 1.0;
    }
    RECENCY_FLOOR + RECENCY_SPAN * 0.5f64.powf(age_days as f64 / half_life_days)
}

// ---------------------------------------------------------------------------------------------------------------
// Query parser

pub fn parse_query(query: &str) -> ParsedQuery {
    let mut pq = ParsedQuery::default();
    let (mut seen_p, mut seen_w, mut seen_s, mut seen_l) = (
        HashSet::<String>::new(),
        HashSet::<String>::new(),
        HashSet::<String>::new(),
        HashSet::<String>::new(),
    );

    let mut add_tri = |item: &str| {
        if clen(item) >= 3 && seen_p.insert(item.to_string()) {
            pq.trigram_phrases.push(item.to_string());
        }
    };
    let mut add_word = |tok: &str| {
        if tok.is_empty() || !tok.chars().any(is_word_char) || is_punct_sensitive(tok) {
            return;
        }
        let ftok = casefold(tok);
        let ltok = tok.to_lowercase();
        if seen_w.insert(tok.to_string()) {
            pq.word_terms.push(tok.to_string());
        }
        if ftok != ltok && seen_w.insert(ftok.clone()) {
            pq.word_terms.push(ftok);
        }
    };
    let mut add_short = |term: &str| {
        if !term.is_empty() && seen_s.insert(term.to_string()) {
            pq.short_terms.push(term.to_string());
        }
    };
    let mut add_literal = |term: &str| {
        if !term.is_empty() && seen_l.insert(term.to_string()) {
            pq.literal_terms.push(term.to_string());
        }
    };

    for raw_tok in query.split_whitespace() {
        let t = strip_chars_nfkc(raw_tok, TRIM_PUNCT, true, true);
        if t.is_empty() {
            continue;
        }
        let nfkc_t: String = t.nfkc().collect();
        let nt = strip_exact(&nfkc_t, TRIM_PUNCT);
        if nt.is_empty() {
            continue;
        }
        let ft = casefold(nt);
        if ft.is_empty() {
            continue;
        }
        pq.folded.push(ft.clone());
        let has_unspaced = nt.chars().any(is_unspaced);
        let has_mixed_script = nt.chars().any(is_mixed_script);
        let nt_len = clen(nt);
        let t_len = clen(t);
        let ft_len = clen(&ft);

        if !has_mixed_script {
            if is_punct_sensitive(nt) {
                if nt_len >= 3 {
                    add_literal(nt);
                    add_tri(nt);
                    if t != nt && t_len >= 3 {
                        add_tri(t);
                    }
                } else if t_len >= 3 {
                    add_literal(nt);
                    add_tri(t);
                } else if (1..=2).contains(&ft_len) && nt.chars().any(is_word_char) {
                    add_literal(nt);
                    add_short(&ft);
                }
            } else {
                add_word(nt);
                if nt_len >= 3 {
                    add_tri(nt);
                    if t != nt && t_len >= 3 {
                        add_tri(t);
                    }
                } else if t_len >= 3 {
                    add_tri(t);
                }
            }
            continue;
        }

        let (raw_parts, mixed_runs) = split_mixed_script(nt);
        let last_part = raw_parts.len().saturating_sub(1);
        let non_mixed_parts: Vec<&str> = raw_parts
            .iter()
            .enumerate()
            .filter_map(|(i, raw)| {
                let p = strip_chars_nfkc(raw, BOUNDARY_SEPS, i > 0, i < last_part);
                (!p.is_empty()).then_some(p)
            })
            .collect();

        if !non_mixed_parts.iter().any(|p| p.chars().any(is_word_char)) {
            if is_punct_sensitive(nt) {
                add_literal(nt);
            }
            if !has_unspaced {
                add_word(nt);
            }
            if nt_len >= 3 {
                add_tri(nt);
                if t != nt && t_len >= 3 {
                    add_tri(t);
                }
                if has_unspaced {
                    for run in unspaced_runs(nt) {
                        let rc: Vec<char> = run.chars().collect();
                        if rc.len() >= 3 {
                            for w in rc.windows(3) {
                                let tri: String = w.iter().collect();
                                add_tri(&tri);
                            }
                        }
                    }
                }
            } else if t_len >= 3 {
                add_tri(t);
            }
            if (1..=2).contains(&ft_len) {
                add_short(&ft);
            }
            continue;
        }

        // Mixed-script token (e.g. "eleve会議", "eleve-会議", "AI会議", "AI회의", "C++会議", "--help会議")
        for &part in &non_mixed_parts {
            if !part.chars().any(is_word_char) {
                continue;
            }
            if is_punct_sensitive(part) {
                add_literal(part);
                let plen = clen(part);
                if plen >= 3 {
                    add_tri(part);
                } else if (1..=2).contains(&plen) {
                    add_short(&casefold(part));
                }
            } else {
                add_word(part);
            }
        }
        if !has_unspaced {
            for &run in &mixed_runs {
                add_word(run);
            }
        }
        if nt_len >= 3 {
            add_tri(nt);
            if t != nt && t_len >= 3 {
                add_tri(t);
            }
            if has_unspaced {
                for run in unspaced_runs(nt) {
                    let rc: Vec<char> = run.chars().collect();
                    if rc.len() >= 3 {
                        add_tri(run);
                        for w in rc.windows(3) {
                            let tri: String = w.iter().collect();
                            add_tri(&tri);
                        }
                    }
                }
            }
        } else if t_len >= 3 {
            add_tri(t);
        }
        for &run in &mixed_runs {
            let fr = casefold(run);
            if (1..=2).contains(&clen(&fr)) {
                add_short(&fr);
            }
        }
        for &part in &non_mixed_parts {
            if is_punct_sensitive(part) {
                continue;
            }
            let fp = casefold(part);
            for seg in unicode_word_runs(&fp) {
                if seg.is_ascii()
                    && (1..=2).contains(&seg.len())
                    && !EN_SHORT_STOPWORDS.contains(&seg)
                {
                    add_short(seg);
                }
            }
        }
    }
    pq
}

// ---------------------------------------------------------------------------------------------------------------
// Boundary-aware term matching (no lookaround regex needed)

fn term_is_substring_mode(term: &str) -> bool {
    term.chars().any(is_mixed_script)
}

fn boundary_ok(hay: &str, start: usize, end: usize) -> bool {
    let left_bad = hay[..start]
        .chars()
        .next_back()
        .is_some_and(is_non_mixed_word_char);
    let right_bad = hay[end..]
        .chars()
        .next()
        .is_some_and(is_non_mixed_word_char);
    !left_bad && !right_bad
}

fn has_term(term: &str, hay: &str, substr_mode: bool) -> bool {
    if term.is_empty() {
        return false;
    }
    if substr_mode {
        return hay.contains(term);
    }
    let mut pos = 0;
    while let Some(rel) = hay[pos..].find(term) {
        let start = pos + rel;
        let end = start + term.len();
        if boundary_ok(hay, start, end) {
            return true;
        }
        pos = start + hay[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn count_term(term: &str, hay: &str, substr_mode: bool) -> usize {
    if term.is_empty() {
        return 0;
    }
    if substr_mode {
        return hay.matches(term).count();
    }
    let mut count = 0;
    let mut pos = 0;
    while let Some(rel) = hay[pos..].find(term) {
        let start = pos + rel;
        let end = start + term.len();
        if boundary_ok(hay, start, end) {
            count += 1;
            pos = end;
        } else {
            pos = start + hay[start..].chars().next().map_or(1, char::len_utf8);
        }
    }
    count
}

fn escape_like(t: &str) -> String {
    let mut out = String::with_capacity(t.len() + 2);
    out.push('%');
    for c in t.chars() {
        if matches!(c, '\\' | '%' | '_') {
            out.push('\\');
        }
        out.push(c);
    }
    out.push('%');
    out
}

// ---------------------------------------------------------------------------------------------------------------
// Lexical & vector scoring

fn has_table(conn: &Connection, name: &str) -> Result<bool> {
    Ok(conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            [name],
            |_| Ok(()),
        )
        .optional()?
        .is_some())
}

fn score_terms_idf(
    conn: &Connection,
    terms: &[String],
    since_str: Option<&str>,
    allowed_ids: Option<&HashSet<i64>>,
    allow_nfkc_fallback: bool,
    weight: f64,
    mut matched_by_term: Option<&mut HashMap<String, HashSet<i64>>>,
) -> Result<HashMap<i64, f64>> {
    let n_docs: usize = match allowed_ids {
        Some(ids) => ids.len(),
        None => conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))? as usize,
    };
    if n_docs == 0 || terms.is_empty() {
        return Ok(HashMap::new());
    }

    let modes: Vec<bool> = terms.iter().map(|t| term_is_substring_mode(t)).collect();
    let fetch_folded = |sql: &str, params: &[String]| -> Result<Vec<(i64, String, String)>> {
        let mut stmt = conn.prepare(sql)?;
        let rows = stmt.query_map(params_from_iter(params.iter()), |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (cid, m, tx) = r?;
            if allowed_ids.is_none_or(|ids| ids.contains(&cid)) {
                out.push((cid, fold(&m), fold(&tx)));
            }
        }
        Ok(out)
    };

    let like_or =
        vec!["(text LIKE ? ESCAPE '\\' OR meta LIKE ? ESCAPE '\\')"; terms.len()].join(" OR ");
    let mut params = Vec::with_capacity(terms.len() * 2 + 1);
    for t in terms {
        let pat = escape_like(t);
        params.push(pat.clone());
        params.push(pat);
    }
    let mut sql = format!("SELECT id, meta, text FROM chunks WHERE ({like_or})");
    if let Some(s) = since_str {
        sql.push_str(" AND doc_date != '' AND doc_date >= ?");
        params.push(s.to_string());
    }
    let mut cands = fetch_folded(&sql, &params)?;

    let compute_df = |cs: &[(i64, String, String)]| -> Vec<usize> {
        terms
            .iter()
            .zip(&modes)
            .map(|(t, &sm)| {
                cs.iter()
                    .filter(|(_, ml, tl)| has_term(t, tl, sm) || has_term(t, ml, sm))
                    .count()
            })
            .collect()
    };
    let mut df = compute_df(&cands);

    if !df.iter().any(|&c| c > 0) && allow_nfkc_fallback {
        if has_table(conn, "chunks_nfkc")? {
            let n_like = vec![
                "(n.text_fold LIKE ? ESCAPE '\\' OR n.meta_fold LIKE ? ESCAPE '\\')";
                terms.len()
            ]
            .join(" OR ");
            let mut n_params = Vec::with_capacity(terms.len() * 2 + 1);
            for t in terms {
                let pat = escape_like(t);
                n_params.push(pat.clone());
                n_params.push(pat);
            }
            let mut n_sql = format!(
                "SELECT c.id, c.meta, c.text FROM chunks_nfkc n JOIN chunks c ON c.id = n.chunk_id WHERE ({n_like})"
            );
            if let Some(s) = since_str {
                n_sql.push_str(" AND c.doc_date != '' AND c.doc_date >= ?");
                n_params.push(s.to_string());
            }
            cands = fetch_folded(&n_sql, &n_params)?;
        } else {
            let mut fb_params = vec![NON_ASCII_GLOB.to_string(), NON_ASCII_GLOB.to_string()];
            let mut fb_sql =
                "SELECT id, meta, text FROM chunks WHERE (text GLOB ? OR meta GLOB ?)".to_string();
            if let Some(s) = since_str {
                fb_sql.push_str(" AND doc_date != '' AND doc_date >= ?");
                fb_params.push(s.to_string());
            }
            cands = fetch_folded(&fb_sql, &fb_params)?;
        }
        df = compute_df(&cands);
    }

    let idfs: Vec<Option<f64>> = df
        .iter()
        .map(|&cnt| (cnt > 0).then(|| ((n_docs as f64 + 1.0) / (cnt as f64 + 0.5)).ln() + 1.0))
        .collect();
    if idfs.iter().all(Option::is_none) {
        return Ok(HashMap::new());
    }
    let mut out = HashMap::new();
    for (cid, ml, tl) in &cands {
        let mut sc = 0.0f64;
        for ((t, &sm), idf) in terms.iter().zip(&modes).zip(&idfs) {
            let Some(idf) = idf else { continue };
            if has_term(t, tl, sm) || has_term(t, ml, sm) {
                if let Some(ref mut map) = matched_by_term {
                    map.entry(t.clone()).or_default().insert(*cid);
                }
                let tf = count_term(t, tl, sm) as f64 + 1.5 * count_term(t, ml, sm) as f64;
                sc += idf * tf.ln_1p();
            }
        }
        if sc != 0.0 {
            out.insert(*cid, weight * sc);
        }
    }
    Ok(out)
}

fn query_fts(
    conn: &Connection,
    table: &str,
    terms: &[String],
    lim: usize,
    allowed_ids: Option<&HashSet<i64>>,
) -> HashMap<i64, f64> {
    if terms.is_empty() || lim == 0 {
        return HashMap::new();
    }
    let fq = terms
        .iter()
        .map(|p| format!("\"{}\"", p.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ");
    let mut out = HashMap::new();
    let res: rusqlite::Result<()> = match allowed_ids {
        None => (|| {
            let sql = format!(
                "SELECT rowid, rank FROM {table} WHERE {table} MATCH ? ORDER BY rank LIMIT ?"
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map((&fq, lim as i64), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?))
            })?;
            for r in rows {
                let (cid, rank) = r?;
                out.insert(cid, (-rank).max(0.0));
            }
            Ok(())
        })(),
        Some(allowed) => (|| {
            let sql =
                format!("SELECT rowid, rank FROM {table} WHERE {table} MATCH ? ORDER BY rank");
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map([&fq], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?)))?;
            for r in rows {
                let (cid, rank) = r?;
                if allowed.contains(&cid) {
                    out.insert(cid, (-rank).max(0.0));
                    if out.len() >= lim {
                        break;
                    }
                }
            }
            Ok(())
        })(),
    };
    if res.is_err() {
        out.clear();
    }
    out
}

fn score_literal_terms_normalized(
    conn: &Connection,
    literal_terms: &[String],
    lim: usize,
    since_str: Option<&str>,
    allowed_ids: Option<&HashSet<i64>>,
    short_matched: &HashMap<String, HashSet<i64>>,
) -> Result<HashMap<i64, f64>> {
    if literal_terms.is_empty() {
        return Ok(HashMap::new());
    }
    let n_docs: usize = match allowed_ids {
        Some(ids) => ids.len(),
        None => conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))? as usize,
    };
    if n_docs == 0 {
        return Ok(HashMap::new());
    }

    let mut term_entries: Vec<(String, String, String, bool)> = Vec::new();
    let mut seen_flit = HashSet::new();
    for lit in literal_terms {
        let flit = fold_literal(lit);
        if flit.is_empty() || !seen_flit.insert(flit.clone()) {
            continue;
        }
        let sm = term_is_substring_mode(&flit);
        term_entries.push((lit.clone(), fold(lit), flit, sm));
    }
    if term_entries.is_empty() {
        return Ok(HashMap::new());
    }

    let has_nfkc = has_table(conn, "chunks_nfkc")?;
    let mut cand_ids = BTreeSet::<i64>::new();

    // 1. Diacritic-folding phrase candidates from chunks_fts_words
    for (lit, _, flit, _) in &term_entries {
        let mut phrases = Vec::new();
        for form in [lit.as_str(), flit.as_str()] {
            let runs = unicode_word_runs(form);
            if !runs.is_empty() {
                let p = runs.join(" ");
                if !phrases.contains(&p) {
                    phrases.push(p);
                }
            }
        }
        if !phrases.is_empty() {
            for cid in query_fts(conn, "chunks_fts_words", &phrases, lim, allowed_ids).into_keys() {
                cand_ids.insert(cid);
            }
        }
    }

    // 2. Compatibility-folded candidates from sparse chunks_nfkc
    if has_nfkc {
        let mut like_terms = Vec::new();
        let mut seen_lt = HashSet::new();
        for (_, nlit, flit, _) in &term_entries {
            for form in [nlit, flit] {
                if !form.is_empty() && seen_lt.insert(form.clone()) {
                    like_terms.push(form.clone());
                }
            }
        }
        if !like_terms.is_empty() {
            let n_like = vec![
                "(n.text_fold LIKE ? ESCAPE '\\' OR n.meta_fold LIKE ? ESCAPE '\\')";
                like_terms.len()
            ]
            .join(" OR ");
            let mut n_params = Vec::with_capacity(like_terms.len() * 2 + 1);
            for t in &like_terms {
                let pat = escape_like(t);
                n_params.push(pat.clone());
                n_params.push(pat);
            }
            let mut sql = format!(
                "SELECT c.id FROM chunks_nfkc n JOIN chunks c ON c.id = n.chunk_id WHERE ({n_like})"
            );
            if let Some(s) = since_str {
                sql.push_str(" AND c.doc_date != '' AND c.doc_date >= ?");
                n_params.push(s.to_string());
            }
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(n_params.iter()), |r| r.get::<_, i64>(0))?;
            for r in rows {
                let cid = r?;
                if allowed_ids.is_none_or(|ids| ids.contains(&cid)) {
                    cand_ids.insert(cid);
                }
            }
        }
    }

    if cand_ids.is_empty() {
        return Ok(HashMap::new());
    }

    let id_list: Vec<i64> = cand_ids.into_iter().collect();
    let mut rows: Vec<(i64, String, String, String, String)> = Vec::with_capacity(id_list.len());
    for batch in id_list.chunks(500) {
        let ph = vec!["?"; batch.len()].join(",");
        let mut sql = format!("SELECT id, meta, text FROM chunks WHERE id IN ({ph})");
        let mut params: Vec<rusqlite::types::Value> = batch.iter().map(|&id| id.into()).collect();
        if let Some(s) = since_str {
            sql.push_str(" AND doc_date != '' AND doc_date >= ?");
            params.push(s.to_string().into());
        }
        let mut stmt = conn.prepare(&sql)?;
        let qrows = stmt.query_map(params_from_iter(params.iter()), |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                r.get::<_, String>(2)?,
            ))
        })?;
        for r in qrows {
            let (cid, m, tx) = r?;
            let (ml, tl) = (fold_literal(&m), fold_literal(&tx));
            rows.push((cid, m, tx, ml, tl));
        }
    }
    if rows.is_empty() {
        return Ok(HashMap::new());
    }

    let mut out = HashMap::new();
    for (lit, _, flit, sm) in &term_entries {
        let raw_ascii_lit = lit.to_ascii_lowercase();
        let lit_len = clen(lit);
        let short_hits = if lit_len < 3 {
            short_matched.get(&casefold(lit))
        } else {
            None
        };
        let mut matched_rows = Vec::new();
        let mut has_norm_only = false;
        for row in &rows {
            let (cid, m_s, tx_s, ml, tl) = row;
            if has_term(flit, tl, *sm) || has_term(flit, ml, *sm) {
                matched_rows.push(row);
                if !has_norm_only {
                    let raw_hit = if lit_len >= 3 {
                        tx_s.to_ascii_lowercase().contains(&raw_ascii_lit)
                            || m_s.to_ascii_lowercase().contains(&raw_ascii_lit)
                    } else {
                        short_hits.is_some_and(|s| s.contains(cid))
                    };
                    if !raw_hit {
                        has_norm_only = true;
                    }
                }
            }
        }
        if matched_rows.is_empty() || !has_norm_only {
            continue;
        }
        let idf = ((n_docs as f64 + 1.0) / (matched_rows.len() as f64 + 0.5)).ln() + 1.0;
        for (cid, _, _, ml, tl) in matched_rows {
            if lit_len < 3 && short_hits.is_some_and(|s| s.contains(cid)) {
                continue;
            }
            let sc = idf
                * (count_term(flit, tl, *sm) as f64 + 1.5 * count_term(flit, ml, *sm) as f64)
                    .ln_1p();
            if sc > 0.0 {
                *out.entry(*cid).or_insert(0.0) += sc;
            }
        }
    }
    Ok(out)
}

type LexicalRow = (i64, f64, f64, f64);

fn lexical_search(
    conn: &Connection,
    query: &str,
    pool: usize,
    since_str: Option<&str>,
    allowed_ids: Option<&HashSet<i64>>,
) -> Result<(Vec<LexicalRow>, usize)> {
    let pq = parse_query(query);
    let lim = if !pq.short_terms.is_empty() || !pq.literal_terms.is_empty() {
        (pool * 4).max(240)
    } else {
        pool
    };
    let word_pos = query_fts(conn, "chunks_fts_words", &pq.word_terms, lim, allowed_ids);
    let tri_pos = query_fts(conn, "chunks_fts", &pq.trigram_phrases, lim, allowed_ids);

    let mut fts_pos = word_pos;
    for (cid, sc) in tri_pos {
        let e = fts_pos.entry(cid).or_insert(0.0);
        if sc > *e {
            *e = sc;
        }
    }

    let mut short_matched: HashMap<String, HashSet<i64>> = HashMap::new();
    let short_only_pos = if !pq.short_terms.is_empty() {
        score_terms_idf(
            conn,
            &pq.short_terms,
            since_str,
            allowed_ids,
            fts_pos.is_empty(),
            SHORT_TERM_WEIGHT,
            Some(&mut short_matched),
        )?
    } else {
        HashMap::new()
    };
    let lit_pos = if !pq.literal_terms.is_empty() {
        score_literal_terms_normalized(
            conn,
            &pq.literal_terms,
            lim,
            since_str,
            allowed_ids,
            &short_matched,
        )?
    } else {
        HashMap::new()
    };

    let is_fallback = pq.short_terms.is_empty() && fts_pos.is_empty() && lit_pos.is_empty();
    let mut fallback_terms = Vec::new();
    if is_fallback {
        let mut seen = HashSet::new();
        for f in &pq.folded {
            if seen.insert(f.clone()) {
                fallback_terms.push(f.clone());
                if fallback_terms.len() >= 5 {
                    break;
                }
            }
        }
    }
    let fallback_pos = if !fallback_terms.is_empty() {
        score_terms_idf(
            conn,
            &fallback_terms,
            since_str,
            allowed_ids,
            true,
            1.0,
            None,
        )?
    } else {
        HashMap::new()
    };

    let mut short_pos = short_only_pos;
    for extra in [lit_pos, fallback_pos] {
        for (cid, sc) in extra {
            *short_pos.entry(cid).or_insert(0.0) += sc;
        }
    }

    let mut combined = fts_pos.clone();
    for (&cid, &sc) in &short_pos {
        *combined.entry(cid).or_insert(0.0) += sc;
    }
    let mut ranked: Vec<(i64, f64)> = combined.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(pool);

    let n_units = if is_fallback && !fallback_terms.is_empty() {
        fallback_terms.len().max(1)
    } else {
        let mut units = HashSet::new();
        for x in &pq.trigram_phrases {
            units.insert(fold(x));
        }
        for x in &pq.word_terms {
            units.insert(fold(x));
        }
        for x in &pq.short_terms {
            units.insert(x.clone());
        }
        units.len().max(1)
    };
    let rows = ranked
        .into_iter()
        .map(|(cid, sc)| {
            (
                cid,
                sc,
                fts_pos.get(&cid).copied().unwrap_or(0.0),
                short_pos.get(&cid).copied().unwrap_or(0.0),
            )
        })
        .collect();
    Ok((rows, n_units))
}

/// Top-`pool` cosine similarity scan over `chunks.embedding` BLOBs (skips corrupt blobs; pre-filtered by `since_str`/`allowed_ids`).
pub fn vec_search(
    conn: &Connection,
    qemb: &[f32],
    pool: usize,
    since_str: Option<&str>,
    allowed_ids: Option<&HashSet<i64>>,
) -> Result<Vec<(i64, f64)>> {
    if pool == 0 || qemb.is_empty() {
        return Ok(vec![]);
    }
    let qnorm = qemb.iter().map(|x| x * x).sum::<f32>().sqrt();
    if qnorm <= 0.0 || !qnorm.is_finite() {
        return Ok(vec![]);
    }
    let exp = qemb.len() * 4;
    let sql = if since_str.is_some() {
        "SELECT id, embedding FROM chunks WHERE doc_date != '' AND doc_date >= ?"
    } else {
        "SELECT id, embedding FROM chunks"
    };
    let mut stmt = conn.prepare(sql)?;
    let params: Vec<&str> = since_str.into_iter().collect();
    let rows = stmt.query_map(params_from_iter(params.iter()), |r| {
        Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
    })?;
    let mut scored: Vec<(i64, f64)> = Vec::new();
    for r in rows {
        let (cid, blob) = r?;
        if allowed_ids.is_some_and(|ids| !ids.contains(&cid)) || blob.len() != exp {
            continue;
        }
        let (chunks, _) = blob.as_chunks::<4>();
        let mut dot = 0.0f32;
        for (c, &q) in chunks.iter().zip(qemb) {
            dot += f32::from_le_bytes(*c) * q;
        }
        scored.push((cid, dot as f64));
    }
    if scored.is_empty() {
        return Ok(vec![]);
    }
    let cmp = |a: &(i64, f64), b: &(i64, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if pool < scored.len() {
        scored.select_nth_unstable_by(pool, cmp);
        scored.truncate(pool);
    }
    scored.sort_by(cmp);
    Ok(scored)
}

fn round_dp(x: f64, dp: i32) -> f64 {
    let f = 10f64.powi(dp);
    (x * f).round() / f
}

// ---------------------------------------------------------------------------------------------------------------
// Public hybrid_search

/// Result rows are JSON objects with Python-identical keys:
/// `path, heading, heading_path, doc_date, start_line, end_line, tier, citation, text, score` (+ `explain` object).
pub fn hybrid_search(
    conn: &Connection,
    query: &str,
    opts: &SearchOptions,
    cfg: &AppConfig,
    embed_fn: Option<EmbedFn>,
) -> Result<Vec<Value>> {
    let spec = cfg.model_spec()?;
    hybrid_search_with_spec(conn, query, opts, Some(cfg), &spec, None, embed_fn)
}

/// `hybrid_search` with explicit `ModelSpec` and optional precomputed `query_emb` (for custom specs / offline tests).
pub fn hybrid_search_with_spec(
    conn: &Connection,
    query: &str,
    opts: &SearchOptions,
    cfg: Option<&AppConfig>,
    spec: &ModelSpec,
    query_emb: Option<&[f32]>,
    embed_fn: Option<EmbedFn>,
) -> Result<Vec<Value>> {
    if opts.max_per_file == Some(0) {
        return Err(Error::invalid("max_per_file must be >= 1, got 0"));
    }
    let since_str = match &opts.since {
        Some(s) => norm_date(s)?,
        None => None,
    };
    let until_str = match &opts.until {
        Some(u) => norm_date(u)?,
        None => None,
    };
    let tier_set = norm_tiers(&opts.tiers)?;
    if query.trim().is_empty() || opts.limit == 0 {
        return Ok(vec![]);
    }
    let path_sub = opts
        .path_filter
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(fold);
    let ref_today = opts
        .recency_today
        .unwrap_or_else(|| chrono::Local::now().date_naive());
    let hl_days = cfg
        .map(|c| c.recency_half_life_days)
        .unwrap_or(crate::config::DEFAULT_RECENCY_HALF_LIFE_DAYS);

    let mut pending_cache: Option<(String, Vec<f32>)> = None;
    let out = db::read_snapshot(conn, || {
        db::require_current_schema(conn, Some(spec), !opts.fts_only, false)?;
        if let (Some(s), Some(u)) = (&since_str, &until_str)
            && s > u
        {
            return Ok(vec![]);
        }

        let allowed_ids: Option<HashSet<i64>> = if since_str.is_some()
            || until_str.is_some()
            || path_sub.is_some()
            || tier_set.is_some()
        {
            let mut clauses = Vec::new();
            let mut params = Vec::new();
            if let Some(s) = &since_str {
                clauses.push("doc_date != '' AND doc_date >= ?".to_string());
                params.push(s.clone());
            }
            if let Some(u) = &until_str {
                clauses.push("doc_date != '' AND doc_date <= ?".to_string());
                params.push(u.clone());
            }
            if let Some(ts) = &tier_set {
                let ph = vec!["?"; ts.len()].join(",");
                clauses.push(format!("tier IN ({ph})"));
                for t in ts {
                    params.push(t.clone());
                }
            }
            let sql = if clauses.is_empty() {
                "SELECT id, path FROM chunks".to_string()
            } else {
                format!(
                    "SELECT id, path FROM chunks WHERE {}",
                    clauses.join(" AND ")
                )
            };
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(params.iter()), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            })?;
            let mut ids = HashSet::new();
            for r in rows {
                let (cid, p) = r?;
                if path_sub.as_ref().is_none_or(|sub| fold(&p).contains(sub)) {
                    ids.insert(cid);
                }
            }
            Some(ids)
        } else {
            None
        };

        let empty_corpus = match &allowed_ids {
            Some(ids) => ids.is_empty(),
            None => conn
                .query_row("SELECT 1 FROM chunks LIMIT 1", [], |_| Ok(()))
                .optional()?
                .is_none(),
        };
        if empty_corpus {
            return Ok(vec![]);
        }

        let qemb: Option<Vec<f32>> = if opts.fts_only {
            None
        } else if let Some(raw) = query_emb {
            Some(embeddings::normalize_vector(raw))
        } else {
            let (vec, hit) =
                db::get_cached_query_embedding_with_spec(conn, query, spec, cfg, embed_fn, false)?;
            if !hit {
                pending_cache = Some((query.to_string(), vec.clone()));
            }
            Some(vec)
        };

        let rank_with_pool = |cur_pool: usize| -> Result<(Vec<Value>, bool)> {
            let (fts_rows, n_units) = lexical_search(
                conn,
                query,
                cur_pool,
                since_str.as_deref(),
                allowed_ids.as_ref(),
            )?;
            let vec_rows = match &qemb {
                Some(q) if !opts.fts_only => vec_search(
                    conn,
                    q,
                    cur_pool,
                    since_str.as_deref(),
                    allowed_ids.as_ref(),
                )?,
                _ => vec![],
            };
            let saturated = fts_rows.len() >= cur_pool || vec_rows.len() >= cur_pool;

            let mut scores: HashMap<i64, f64> = HashMap::new();
            let mut fts_w = 0.0f64;
            let mut fts_rrf_map = HashMap::new();
            let mut fts_bm_map = HashMap::new();
            let mut fts_idf_map = HashMap::new();
            let mut fts_rank_map = HashMap::new();
            let mut vec_rrf_map = HashMap::new();
            let mut vec_sim_map = HashMap::new();
            let mut vec_rank_map = HashMap::new();

            if !fts_rows.is_empty() {
                let bms: Vec<f64> = fts_rows.iter().map(|(_, sc, _, _)| sc.max(0.0)).collect();
                let max_bm = bms.iter().copied().fold(0.0f64, f64::max);
                let max_bm = if max_bm > 0.0 { max_bm } else { 1.0 };
                fts_w = HYBRID_FTS_BASE
                    + HYBRID_FTS_SPAN * ((max_bm / n_units as f64) / HYBRID_BM25_TAU).min(1.0);
                for (rank, (&(cid, _, bm_only, short_idf), &bm_pos)) in
                    fts_rows.iter().zip(&bms).enumerate()
                {
                    let contrib = (fts_w
                        * ((1.0 - HYBRID_REL_BM25_MIX) + HYBRID_REL_BM25_MIX * (bm_pos / max_bm)))
                        / (HYBRID_RRF_K + rank) as f64;
                    *scores.entry(cid).or_insert(0.0) += contrib;
                    if opts.explain {
                        fts_rrf_map.insert(cid, contrib);
                        fts_bm_map.insert(cid, bm_only.max(0.0));
                        fts_idf_map.insert(cid, short_idf.max(0.0));
                        fts_rank_map.insert(cid, rank + 1);
                    }
                }
            }

            if !vec_rows.is_empty() {
                let sims: Vec<f64> = vec_rows.iter().map(|(_, s)| s.max(0.0)).collect();
                let max_sim = sims.iter().copied().fold(0.0f64, f64::max);
                let max_sim = if max_sim > 0.0 { max_sim } else { 1.0 };
                for (rank, (&(cid, raw_sim), &sim_pos)) in vec_rows.iter().zip(&sims).enumerate() {
                    let rel_vec =
                        (1.0 - HYBRID_REL_VEC_MIX) + HYBRID_REL_VEC_MIX * (sim_pos / max_sim);
                    let contrib = (HYBRID_VEC_WEIGHT * rel_vec) / (HYBRID_RRF_K + rank) as f64;
                    *scores.entry(cid).or_insert(0.0) += contrib;
                    if opts.explain {
                        vec_rrf_map.insert(cid, contrib);
                        vec_sim_map.insert(cid, raw_sim);
                        vec_rank_map.insert(cid, rank + 1);
                    }
                }
            }

            if scores.is_empty() {
                return Ok((vec![], saturated));
            }

            let cand_ids: Vec<i64> = scores.keys().copied().collect();
            struct ChunkRow {
                path: String,
                heading: String,
                heading_path: String,
                doc_date: Option<String>,
                start_line: usize,
                end_line: usize,
                tier: String,
                text: String,
            }
            let mut by_id: HashMap<i64, ChunkRow> = HashMap::with_capacity(cand_ids.len());
            for batch in cand_ids.chunks(500) {
                let ph = vec!["?"; batch.len()].join(",");
                let sql = format!(
                    "SELECT id, path, heading, heading_path, doc_date, start_line, end_line, tier, text \
                     FROM chunks WHERE id IN ({ph})"
                );
                let mut stmt = conn.prepare(&sql)?;
                let qrows = stmt.query_map(params_from_iter(batch.iter()), |r| {
                    let cid: i64 = r.get(0)?;
                    let path: String = r.get(1)?;
                    let heading: String = r.get(2)?;
                    let hp_raw: String = r.get(3)?;
                    let dd_raw: String = r.get(4)?;
                    let sl: i64 = r.get(5)?;
                    let el: i64 = r.get(6)?;
                    let tr_raw: String = r.get(7)?;
                    let text: String = r.get(8)?;
                    let sl_u = sl.max(0) as usize;
                    let el_u = if el >= sl { el as usize } else { sl_u };
                    Ok((
                        cid,
                        ChunkRow {
                            path,
                            heading_path: if hp_raw.is_empty() {
                                heading.clone()
                            } else {
                                hp_raw
                            },
                            heading,
                            doc_date: if dd_raw.is_empty() {
                                None
                            } else {
                                Some(dd_raw)
                            },
                            start_line: sl_u,
                            end_line: el_u,
                            tier: if tr_raw.is_empty() {
                                "other".to_string()
                            } else {
                                tr_raw
                            },
                            text,
                        },
                    ))
                })?;
                for r in qrows {
                    let (cid, row) = r?;
                    by_id.insert(cid, row);
                }
            }

            let mut boosted: Vec<(i64, f64, f64, f64, f64)> = Vec::with_capacity(scores.len());
            for (cid, raw_rrf) in scores {
                let Some(r) = by_id.get(&cid) else { continue };
                let t_b = if opts.tier_boost {
                    tier_boost_value(&r.tier)
                } else {
                    1.0
                };
                let r_b = if opts.recency {
                    recency_multiplier(&r.tier, r.doc_date.as_deref(), ref_today, hl_days)
                } else {
                    1.0
                };
                boosted.push((cid, raw_rrf * t_b * r_b, raw_rrf, t_b, r_b));
            }
            boosted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let mut ranked_out = Vec::with_capacity(opts.limit.min(boosted.len()));
            let mut per_file_counts: HashMap<&str, usize> = HashMap::new();
            for (cid, final_sc, raw_rrf, t_b, r_b) in boosted {
                let r = &by_id[&cid];
                if let Some(mpf) = opts.max_per_file {
                    let cnt = per_file_counts.entry(r.path.as_str()).or_insert(0);
                    if *cnt >= mpf {
                        continue;
                    }
                    *cnt += 1;
                }
                let citation = chunking::format_citation(&r.path, r.start_line, Some(r.end_line));
                let mut obj = serde_json::Map::new();
                obj.insert("path".into(), json!(r.path));
                obj.insert("heading".into(), json!(r.heading));
                obj.insert("heading_path".into(), json!(r.heading_path));
                obj.insert("doc_date".into(), json!(r.doc_date));
                obj.insert("start_line".into(), json!(r.start_line));
                obj.insert("end_line".into(), json!(r.end_line));
                obj.insert("tier".into(), json!(r.tier));
                obj.insert("citation".into(), json!(citation));
                obj.insert("text".into(), json!(r.text));
                obj.insert("score".into(), json!(final_sc));
                if opts.explain {
                    obj.insert(
                        "explain".into(),
                        json!({
                            "fts": round_dp(fts_rrf_map.get(&cid).copied().unwrap_or(0.0), 6),
                            "vec": round_dp(vec_rrf_map.get(&cid).copied().unwrap_or(0.0), 6),
                            "raw_rrf": round_dp(raw_rrf, 6),
                            "rrf": round_dp(raw_rrf, 6),
                            "score": round_dp(final_sc, 6),
                            "tier": r.tier,
                            "tier_boost": round_dp(t_b, 4),
                            "recency_boost": round_dp(r_b, 4),
                            "fts_weight": round_dp(fts_w, 4),
                            "fts_bm25": round_dp(fts_bm_map.get(&cid).copied().unwrap_or(0.0), 4),
                            "fts_short_idf": round_dp(fts_idf_map.get(&cid).copied().unwrap_or(0.0), 4),
                            "fts_rank": fts_rank_map.get(&cid).copied(),
                            "vec_sim": vec_sim_map.get(&cid).map(|&v| round_dp(v, 4)),
                            "vec_rank": vec_rank_map.get(&cid).copied(),
                        }),
                    );
                }
                ranked_out.push(Value::Object(obj));
                if ranked_out.len() >= opts.limit {
                    break;
                }
            }
            Ok((ranked_out, saturated))
        };

        let pool = (opts.limit * 10).max(60);
        let (mut res, saturated) = rank_with_pool(pool)?;
        if opts.max_per_file.is_some() && res.len() < opts.limit && saturated {
            let total_cands: usize = match &allowed_ids {
                Some(ids) => ids.len(),
                None => conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get::<_, i64>(0))?
                    as usize,
            };
            if total_cands > pool {
                (res, _) = rank_with_pool(total_cands)?;
            }
        }
        Ok(res)
    })?;

    if let Some((q, vec)) = pending_cache
        && conn.is_autocommit()
    {
        let _ = db::store_cached_query_embedding(conn, &q, &vec, spec)?;
    }
    Ok(out)
}
