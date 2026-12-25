//! Secret detection and masking (high-precision patterns; raw secret values are never returned).
//!
//! `scan_secrets` reports findings with a *masked* preview only (`ghp_****`); `redact_text` replaces every match with
//! `[REDACTED:<kind>]`. Nothing in this module logs, formats or serialises a raw secret value.

use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;

/// A detected secret. Contains no raw secret material.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SecretFinding {
    /// Pattern id, e.g. `github_token`, `aws_access_key_id`.
    pub kind: String,
    /// 1-based line.
    pub line: usize,
    /// 1-based column in characters.
    pub col: usize,
    /// Masked form such as `ghp_****` (at most the first 4 characters of the match, then `****`).
    pub preview: String,
}

#[derive(Clone, Copy)]
enum Preview {
    /// First N characters of the match, then `****`.
    Chars(usize),
    /// `<scheme>://****` for URL credentials (never any part of user or password).
    Scheme,
    /// Constant mask.
    Fixed(&'static str),
}

struct Pattern {
    kind: &'static str,
    re: Regex,
    preview: Preview,
    /// Post-filter on the matched text (placeholders and documentation examples are not secrets).
    accept: fn(&str) -> bool,
}

fn always(_: &str) -> bool {
    true
}

fn not_aws_example(m: &str) -> bool {
    !m.ends_with("EXAMPLE")
}

fn real_url_password(m: &str) -> bool {
    let Some(after_scheme) = m.split_once("://").map(|(_, r)| r) else {
        return false;
    };
    let Some((userinfo, _host)) = after_scheme.rsplit_once('@') else {
        return false;
    };
    let Some((_user, pw)) = userinfo.split_once(':') else {
        return false;
    };
    let lower = pw.to_ascii_lowercase();
    const PLACEHOLDERS: [&str; 11] = [
        "password", "pass", "passwd", "pwd", "secret", "changeme", "example", "xxxx", "xxxxxx",
        "redacted", "token",
    ];
    !(pw.is_empty()
        || pw.starts_with(['<', '{', '$', '%', '*', '['])
        || pw.chars().all(|c| c == '*' || c == 'x' || c == 'X')
        || PLACEHOLDERS.contains(&lower.as_str()))
}

fn has_digit(m: &str) -> bool {
    m.chars().any(|c| c.is_ascii_digit())
}

fn pat(kind: &'static str, re: &str, preview: Preview, accept: fn(&str) -> bool) -> Pattern {
    // ASCII word boundaries: Unicode `\b` would not split a token from adjacent CJK text.
    let re = re.replace(r"\b", r"(?-u:\b)");
    Pattern {
        kind,
        re: Regex::new(&re).expect("static secret pattern"),
        preview,
        accept,
    }
}

// Order matters: more specific patterns first (an earlier pattern wins overlapping spans).
static PATTERNS: LazyLock<Vec<Pattern>> = LazyLock::new(|| {
    vec![
        pat(
            "github_token",
            r"\bgh[pousr]_[A-Za-z0-9]{36}\b",
            Preview::Chars(4),
            always,
        ),
        pat(
            "github_pat",
            r"\bgithub_pat_[A-Za-z0-9_]{22,}",
            Preview::Chars(4),
            always,
        ),
        pat(
            "anthropic_key",
            r"\bsk-ant-[A-Za-z0-9_\-]{20,}",
            Preview::Chars(4),
            always,
        ),
        pat(
            "openai_key",
            r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{20,}",
            Preview::Chars(3),
            always,
        ),
        pat(
            "aws_access_key_id",
            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
            Preview::Chars(4),
            not_aws_example,
        ),
        pat(
            "slack_token",
            r"\bxox[baprs]-[A-Za-z0-9\-]{10,}",
            Preview::Chars(4),
            always,
        ),
        pat(
            "google_api_key",
            r"\bAIza[0-9A-Za-z_\-]{35}",
            Preview::Chars(4),
            always,
        ),
        pat(
            "private_key",
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
            Preview::Chars(4),
            always,
        ),
        pat(
            "url_credentials",
            r#"\b[A-Za-z][A-Za-z0-9+.\-]*://[^\s/:@]+:[^\s/@]+@[^\s/)\]"'`>]+"#,
            Preview::Scheme,
            real_url_password,
        ),
        pat(
            "jwt",
            r"\beyJ[A-Za-z0-9_\-]{5,}\.eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}",
            Preview::Chars(3),
            always,
        ),
        pat(
            "bearer_token",
            r"(?i)\bBearer\s+[A-Za-z0-9._~+/\-]{20,}=*",
            Preview::Fixed("Bearer ****"),
            has_digit,
        ),
    ]
});

struct Span {
    kind: &'static str,
    start: usize,
    end: usize,
    preview: String,
}

fn mask(matched: &str, mode: Preview) -> String {
    match mode {
        Preview::Chars(n) => format!("{}****", matched.chars().take(n).collect::<String>()),
        Preview::Scheme => format!(
            "{}://****",
            matched.split_once("://").map_or("", |(s, _)| s)
        ),
        Preview::Fixed(s) => s.to_string(),
    }
}

fn extend_pem_block(text: &str, m_start: usize, m_end: usize) -> usize {
    let header = &text[m_start..m_end];
    let Some(label) = header
        .strip_prefix("-----BEGIN ")
        .and_then(|s| s.strip_suffix("-----"))
    else {
        return m_end;
    };
    let rest = &text[m_end..];
    let end_marker = format!("-----END {label}-----");
    let Some(end_off) = rest.find(&end_marker) else {
        return m_end;
    };
    if rest[..end_off].contains("-----BEGIN ") {
        return m_end;
    }
    m_end + end_off + end_marker.len()
}

fn find_spans(text: &str) -> Vec<Span> {
    let mut spans: Vec<Span> = vec![];
    for p in PATTERNS.iter() {
        for m in p.re.find_iter(text) {
            if !(p.accept)(m.as_str()) {
                continue;
            }
            let end = if p.kind == "private_key" {
                extend_pem_block(text, m.start(), m.end())
            } else {
                m.end()
            };
            if spans.iter().any(|s| m.start() < s.end && s.start < end) {
                continue;
            }
            spans.push(Span {
                kind: p.kind,
                start: m.start(),
                end,
                preview: mask(m.as_str(), p.preview),
            });
        }
    }
    spans.sort_by_key(|s| s.start);
    spans
}

/// Find secrets in `text`; results are ordered by position and carry masked previews only.
pub fn scan_secrets(text: &str) -> Vec<SecretFinding> {
    find_spans(text)
        .into_iter()
        .map(|s| {
            let before = &text[..s.start];
            let line = before.matches('\n').count() + 1;
            let col = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
            SecretFinding {
                kind: s.kind.to_string(),
                line,
                col,
                preview: s.preview,
            }
        })
        .collect()
}

/// Replace every detected secret with `[REDACTED:<kind>]`; returns the new text and the number of replacements.
pub fn redact_text(text: &str) -> (String, usize) {
    let spans = find_spans(text);
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for s in &spans {
        out.push_str(&text[last..s.start]);
        out.push_str(&format!("[REDACTED:{}]", s.kind));
        last = s.end;
    }
    out.push_str(&text[last..]);
    (out, spans.len())
}

/// Redact named string fields in a JSON object in place; returns total replacements.
pub fn redact_json_fields(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    fields: &[&str],
) -> usize {
    let mut total = 0usize;
    for &field in fields {
        if let Some(serde_json::Value::String(s)) = obj.get(field) {
            let (clean, n) = redact_text(s);
            if n > 0 {
                total += n;
                obj.insert(field.into(), serde_json::Value::String(clean));
            }
        }
    }
    total
}

/// Recursively redact every string leaf inside a JSON value (used for frontmatter objects).
pub fn redact_json_value(val: &mut serde_json::Value) -> usize {
    match val {
        serde_json::Value::String(s) => {
            let (clean, n) = redact_text(s);
            if n > 0 {
                *s = clean;
            }
            n
        }
        serde_json::Value::Array(items) => items.iter_mut().map(redact_json_value).sum(),
        serde_json::Value::Object(map) => map.values_mut().map(redact_json_value).sum(),
        _ => 0,
    }
}

/// All pattern ids this module can report (stable; useful for docs and tests).
pub fn secret_kinds() -> Vec<&'static str> {
    PATTERNS.iter().map(|p| p.kind).collect()
}
