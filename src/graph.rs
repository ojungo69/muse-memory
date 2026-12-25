//! Read-only Markdown memory graph: links, wiki-links, line citations, and entity mentions.
//!
//! Strictly read-only over the corpus discovered by [`crate::chunking::target_files_checked`].
//! Edge snippets are redacted by default through [`crate::redact::redact_text`] before truncation.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};
use serde::Serialize;

use crate::chunking;
use crate::config::{self, AppConfig};
use crate::error::{Error, Result};
use crate::redact;

const MAX_SNIPPET_CHARS: usize = 160;
const MAX_HUBS: usize = 10;

/// Options for [`build_graph`].
#[derive(Debug, Clone)]
pub struct GraphOptions {
    /// Optional note query (rel path, stem, title, or alias) to focus a neighborhood subgraph.
    pub note: Option<String>,
    /// BFS hop radius when `note` is set (`1` or `2`).
    pub depth: usize,
    /// Infer `"mention"` edges from `entity`-tier note titles and aliases.
    pub include_mentions: bool,
    /// Pass edge snippets through [`crate::redact::redact_text`] before truncation.
    pub redact: bool,
}

impl Default for GraphOptions {
    fn default() -> Self {
        Self {
            note: None,
            depth: 1,
            include_mentions: true,
            redact: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphNode {
    pub path: String,
    pub tier: String,
    pub title: String,
    pub aliases: Vec<String>,
    pub tags: Vec<String>,
    pub in_degree: usize,
    pub out_degree: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub kind: String,
    pub line: usize,
    pub snippet: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphReport {
    pub focus: Option<String>,
    pub depth: usize,
    pub node_count: usize,
    pub edge_count: usize,
    pub by_kind: BTreeMap<String, usize>,
    pub by_tier: BTreeMap<String, usize>,
    pub hubs: Vec<GraphNode>,
    pub orphans: Vec<String>,
    pub backlinks: Vec<GraphEdge>,
    pub outgoing: Vec<GraphEdge>,
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
}

fn rx(p: &str) -> Regex {
    Regex::new(p).expect("static graph pattern")
}

static MD_LINK_RE: LazyLock<Regex> =
    LazyLock::new(|| rx(r#"!?\[[^\]\n]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)"#));
static WIKI_LINK_RE: LazyLock<Regex> =
    LazyLock::new(|| rx(r"\[\[([^\]\n|#]+)(?:#[^\]\n|]*)?(?:\|[^\]\n]*)?\]\]"));
static CITATION_RE: LazyLock<Regex> =
    LazyLock::new(|| rx(r#"([^\s`"'()\[\]<>]+?\.md)#L([0-9]+)(?:-L?([0-9]+))?"#));
static SCHEME_RE: LazyLock<Regex> = LazyLock::new(|| rx(r"^[A-Za-z][A-Za-z0-9+.\-]*:"));

struct Doc {
    path: PathBuf,
    rel: String,
    tier: String,
    title: String,
    aliases: Vec<String>,
    tags: Vec<String>,
    lines: Vec<String>,
    fm_end: usize,
    in_code: Vec<bool>,
}

struct MentionMatcher {
    target_rel: String,
    re: Regex,
    ascii_only: bool,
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

fn format_snippet(line: &str, do_redact: bool) -> String {
    let base = if do_redact {
        redact::redact_text(line.trim()).0
    } else {
        line.trim().to_string()
    };
    let collapsed = base.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= MAX_SNIPPET_CHARS {
        return collapsed;
    }
    let mut out: String = collapsed.chars().take(MAX_SNIPPET_CHARS - 1).collect();
    out.push('…');
    out
}

fn is_ascii_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn normalize_query_path(s: &str) -> String {
    let mut n = s.trim().replace('\\', "/");
    while let Some(rest) = n.strip_prefix("./") {
        n = rest.to_string();
    }
    n.to_lowercase()
}

fn strip_md_ext(s: &str) -> &str {
    s.strip_suffix(".md").unwrap_or(s)
}

fn file_stem_lower(rel: &str) -> String {
    Path::new(rel)
        .file_stem()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

fn load_doc(
    path: &Path,
    cfg: &AppConfig,
    mem_file_rel: Option<&str>,
    mem_dir_rel: Option<&str>,
) -> Result<Doc> {
    let lines = chunking::read_note_lines(path)?;
    let fm_end = chunking::frontmatter_end_line(&lines);
    let fm_meta = if fm_end > 0 {
        chunking::extract_frontmatter_meta(&lines[..fm_end])
    } else {
        chunking::FmMeta::default()
    };

    let mut in_code = vec![false; lines.len()];
    let mut fence: Option<(char, usize)> = None;
    for (i, line) in lines.iter().enumerate().skip(fm_end) {
        match fence {
            None => {
                if let Some(o) = chunking::match_fence_opener(line) {
                    fence = Some(o);
                    in_code[i] = true;
                }
            }
            Some((c, n)) => {
                in_code[i] = true;
                if chunking::is_fence_closer(line, c, n) {
                    fence = None;
                }
            }
        }
    }

    let first_h1 = lines
        .iter()
        .enumerate()
        .skip(fm_end)
        .filter(|(i, _)| !in_code[*i])
        .find_map(|(_, line)| {
            chunking::match_heading(line)
                .filter(|(level, t)| *level == 1 && !t.trim().is_empty())
                .map(|(_, t)| t.trim().to_string())
        });
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let title = fm_meta
        .title
        .filter(|t| !t.trim().is_empty())
        .or(first_h1)
        .unwrap_or(stem);

    let rel = chunking::rel_display(path, Some(&cfg.root));
    let tier = chunking::classify_tier(&rel, mem_file_rel, mem_dir_rel).to_string();

    Ok(Doc {
        path: path.to_path_buf(),
        rel,
        tier,
        title,
        aliases: fm_meta.aliases,
        tags: fm_meta.tags,
        lines,
        fm_end,
        in_code,
    })
}

struct CorpusIndex {
    by_real_path: HashMap<PathBuf, String>,
    by_no_ext_lower: HashMap<String, String>,
    by_stem_lower: HashMap<String, Vec<String>>,
    all_no_ext_lower: Vec<(String, String)>,
}

impl CorpusIndex {
    fn build(docs: &[Doc]) -> Self {
        let mut by_real_path = HashMap::with_capacity(docs.len());
        let mut by_no_ext_lower = HashMap::with_capacity(docs.len());
        let mut by_stem_lower: HashMap<String, Vec<String>> = HashMap::new();
        let mut all_no_ext_lower = Vec::with_capacity(docs.len());

        for doc in docs {
            by_real_path.insert(config::resolve_lenient(&doc.path), doc.rel.clone());
            let rel_lower = doc.rel.to_lowercase();
            let no_ext = strip_md_ext(&rel_lower).to_string();
            by_no_ext_lower
                .entry(no_ext.clone())
                .or_insert_with(|| doc.rel.clone());
            all_no_ext_lower.push((no_ext, doc.rel.clone()));
            by_stem_lower
                .entry(file_stem_lower(&doc.rel))
                .or_default()
                .push(doc.rel.clone());
        }

        Self {
            by_real_path,
            by_no_ext_lower,
            by_stem_lower,
            all_no_ext_lower,
        }
    }

    fn resolve_path_candidates(&self, base: &Path, cfg: &AppConfig, raw: &str) -> Option<String> {
        let decoded = percent_decode(raw);
        for dir in [base, cfg.root.as_path(), cfg.memory_dir.as_path()] {
            let cand = dir.join(&decoded);
            if let Some(rel) = self.by_real_path.get(&config::resolve_lenient(&cand)) {
                return Some(rel.clone());
            }
        }
        None
    }

    fn resolve_wikilink(&self, base: &Path, cfg: &AppConfig, raw: &str) -> Option<String> {
        let decoded = percent_decode(raw.trim());
        if decoded.is_empty() {
            return None;
        }
        for dir in [base, cfg.root.as_path(), cfg.memory_dir.as_path()] {
            for cand in [dir.join(&decoded), dir.join(format!("{decoded}.md"))] {
                if let Some(rel) = self.by_real_path.get(&config::resolve_lenient(&cand)) {
                    return Some(rel.clone());
                }
            }
        }

        let norm = normalize_query_path(&decoded);
        let want = strip_md_ext(&norm);
        if want.is_empty() {
            return None;
        }
        if let Some(rel) = self.by_no_ext_lower.get(want) {
            return Some(rel.clone());
        }

        let suffix = format!("/{want}");
        let mut suffix_hits = self
            .all_no_ext_lower
            .iter()
            .filter(|(no_ext, _)| no_ext.ends_with(&suffix))
            .map(|(_, rel)| rel);
        if let Some(first) = suffix_hits.next()
            && suffix_hits.next().is_none()
        {
            return Some(first.clone());
        }

        if !want.contains('/')
            && let Some(stems) = self.by_stem_lower.get(want)
            && stems.len() == 1
        {
            return Some(stems[0].clone());
        }

        None
    }
}

fn build_mention_matchers(docs: &[Doc]) -> Vec<MentionMatcher> {
    let mut matchers = Vec::new();
    for doc in docs.iter().filter(|d| d.tier == "entity") {
        let mut seen_terms: HashSet<String> = HashSet::new();
        for raw_term in
            std::iter::once(doc.title.as_str()).chain(doc.aliases.iter().map(String::as_str))
        {
            let term = raw_term.trim();
            if term.is_empty() {
                continue;
            }
            let ascii_only = term.is_ascii();
            let char_len = term.chars().count();
            if ascii_only {
                if char_len < 3 {
                    continue;
                }
            } else if char_len < 2 {
                continue;
            }
            if !seen_terms.insert(term.to_lowercase()) {
                continue;
            }
            if let Ok(re) = RegexBuilder::new(&regex::escape(term))
                .case_insensitive(true)
                .build()
            {
                matchers.push(MentionMatcher {
                    target_rel: doc.rel.clone(),
                    re,
                    ascii_only,
                });
            }
        }
    }
    matchers
}

fn matcher_hits_line(m: &MentionMatcher, line: &str) -> bool {
    for hit in m.re.find_iter(line) {
        if !m.ascii_only {
            return true;
        }
        let before_ok = line[..hit.start()]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ascii_word_char(c));
        let after_ok = line[hit.end()..]
            .chars()
            .next()
            .is_none_or(|c| !is_ascii_word_char(c));
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

fn resolve_focus_note(nodes: &[GraphNode], query: &str) -> Result<String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(Error::invalid("graph note query must not be empty"));
    }
    let q_path = normalize_query_path(trimmed);
    let q_no_md = strip_md_ext(&q_path);
    let q_lower = trimmed.to_lowercase();

    if let Some(n) = nodes.iter().find(|n| n.path.to_lowercase() == q_path) {
        return Ok(n.path.clone());
    }
    if let Some(n) = nodes
        .iter()
        .find(|n| strip_md_ext(&n.path.to_lowercase()) == q_no_md)
    {
        return Ok(n.path.clone());
    }
    if let Some(n) = nodes.iter().find(|n| file_stem_lower(&n.path) == q_no_md) {
        return Ok(n.path.clone());
    }
    if let Some(n) = nodes.iter().find(|n| n.title.to_lowercase() == q_lower) {
        return Ok(n.path.clone());
    }
    if let Some(n) = nodes
        .iter()
        .find(|n| n.aliases.iter().any(|a| a.to_lowercase() == q_lower))
    {
        return Ok(n.path.clone());
    }

    Err(Error::NotFound(format!("note not found: {trimmed}")))
}

fn spans_overlap(spans: &[(usize, usize)], start: usize, end: usize) -> bool {
    spans.iter().any(|&(s, e)| start < e && s < end)
}

fn record_edge(
    edge_map: &mut BTreeMap<(String, String, &'static str), GraphEdge>,
    from: &str,
    to: String,
    kind: &'static str,
    line: usize,
    raw_line: &str,
    do_redact: bool,
) {
    if from == to {
        return;
    }
    edge_map
        .entry((from.to_string(), to.clone(), kind))
        .or_insert_with(|| GraphEdge {
            from: from.to_string(),
            to,
            kind: kind.to_string(),
            line,
            snippet: format_snippet(raw_line, do_redact),
        });
}

/// Build the read-only Markdown memory graph (full corpus or focused neighborhood).
pub fn build_graph(cfg: &AppConfig, opts: &GraphOptions) -> Result<GraphReport> {
    if opts.note.is_some() && !(1..=2).contains(&opts.depth) {
        return Err(Error::invalid(format!(
            "graph depth must be 1 or 2, got {}",
            opts.depth
        )));
    }

    let files = chunking::target_files_checked(cfg)?;
    let mem_file_rel = cfg
        .memory_file
        .as_ref()
        .filter(|m| m.exists())
        .map(|m| chunking::rel_display(m, Some(&cfg.root)));
    let mem_dir_rel = chunking::memory_dir_rel(cfg, None);

    let mut docs: Vec<Doc> = Vec::with_capacity(files.len());
    for file in &files {
        docs.push(load_doc(
            file,
            cfg,
            mem_file_rel.as_deref(),
            mem_dir_rel.as_deref(),
        )?);
    }
    docs.sort_by(|a, b| a.rel.cmp(&b.rel));

    let index = CorpusIndex::build(&docs);
    let mention_matchers = if opts.include_mentions {
        build_mention_matchers(&docs)
    } else {
        Vec::new()
    };

    // Deduplicate per (from, to, kind), keeping the earliest line number.
    let mut edge_map: BTreeMap<(String, String, &'static str), GraphEdge> = BTreeMap::new();
    let do_redact = opts.redact;

    for doc in &docs {
        let base = doc
            .path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| cfg.root.clone());

        for (idx, line) in doc.lines.iter().enumerate() {
            if idx < doc.fm_end || doc.in_code[idx] || line.trim().is_empty() {
                continue;
            }
            let ln = idx + 1;
            let mut covered_spans: Vec<(usize, usize)> = Vec::new();

            for cap in MD_LINK_RE.captures_iter(line) {
                if let Some(m) = cap.get(0) {
                    covered_spans.push((m.start(), m.end()));
                }
                let raw = &cap[1];
                if raw.starts_with('#')
                    || raw.starts_with('/')
                    || SCHEME_RE.is_match(raw)
                    || raw.contains(['{', '$'])
                {
                    continue;
                }
                let path_part = raw
                    .split_once('#')
                    .map_or(raw, |(p, _)| p)
                    .split('?')
                    .next()
                    .unwrap_or("");
                if path_part.is_empty() {
                    continue;
                }
                if let Some(target) = index.resolve_path_candidates(&base, cfg, path_part) {
                    record_edge(&mut edge_map, &doc.rel, target, "link", ln, line, do_redact);
                }
            }

            for cap in WIKI_LINK_RE.captures_iter(line) {
                if let Some(m) = cap.get(0) {
                    covered_spans.push((m.start(), m.end()));
                }
                let raw = cap[1].trim();
                if raw.is_empty() {
                    continue;
                }
                if let Some(target) = index.resolve_wikilink(&base, cfg, raw) {
                    record_edge(
                        &mut edge_map,
                        &doc.rel,
                        target,
                        "wikilink",
                        ln,
                        line,
                        do_redact,
                    );
                }
            }

            for cap in CITATION_RE.captures_iter(line) {
                let Some(m) = cap.get(0) else { continue };
                if spans_overlap(&covered_spans, m.start(), m.end()) {
                    continue;
                }
                if line[m.end()..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric())
                {
                    continue;
                }
                let raw_path = &cap[1];
                if raw_path.starts_with('/') || SCHEME_RE.is_match(raw_path) {
                    continue;
                }
                if let Some(target) = index.resolve_path_candidates(&base, cfg, raw_path) {
                    record_edge(
                        &mut edge_map,
                        &doc.rel,
                        target,
                        "citation",
                        ln,
                        line,
                        do_redact,
                    );
                }
            }

            if opts.include_mentions {
                for matcher in &mention_matchers {
                    if matcher.target_rel == doc.rel {
                        continue;
                    }
                    if edge_map.contains_key(&(
                        doc.rel.clone(),
                        matcher.target_rel.clone(),
                        "mention",
                    )) {
                        continue;
                    }
                    if matcher_hits_line(matcher, line) {
                        record_edge(
                            &mut edge_map,
                            &doc.rel,
                            matcher.target_rel.clone(),
                            "mention",
                            ln,
                            line,
                            do_redact,
                        );
                    }
                }
            }
        }
    }

    let mut all_edges: Vec<GraphEdge> = edge_map.into_values().collect();
    all_edges
        .sort_by(|a, b| (&a.from, a.line, &a.to, &a.kind).cmp(&(&b.from, b.line, &b.to, &b.kind)));

    let mut in_deg: HashMap<&str, usize> = HashMap::new();
    let mut out_deg: HashMap<&str, usize> = HashMap::new();
    for edge in &all_edges {
        *out_deg.entry(edge.from.as_str()).or_default() += 1;
        *in_deg.entry(edge.to.as_str()).or_default() += 1;
    }

    let all_nodes: Vec<GraphNode> = docs
        .iter()
        .map(|d| GraphNode {
            path: d.rel.clone(),
            tier: d.tier.clone(),
            title: d.title.clone(),
            aliases: d.aliases.clone(),
            tags: d.tags.clone(),
            in_degree: in_deg.get(d.rel.as_str()).copied().unwrap_or(0),
            out_degree: out_deg.get(d.rel.as_str()).copied().unwrap_or(0),
        })
        .collect();

    let (focus, mut nodes, edges, backlinks, outgoing) = if let Some(ref query) = opts.note {
        let focus_path = resolve_focus_note(&all_nodes, query)?;

        let mut backlinks: Vec<GraphEdge> = all_edges
            .iter()
            .filter(|e| e.to == focus_path)
            .cloned()
            .collect();
        backlinks.sort_by(|a, b| (&a.from, a.line, &a.kind).cmp(&(&b.from, b.line, &b.kind)));

        let mut outgoing: Vec<GraphEdge> = all_edges
            .iter()
            .filter(|e| e.from == focus_path)
            .cloned()
            .collect();
        outgoing.sort_by(|a, b| (a.line, &a.to, &a.kind).cmp(&(b.line, &b.to, &b.kind)));

        let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
        for edge in &all_edges {
            adj.entry(edge.from.as_str())
                .or_default()
                .push(edge.to.as_str());
            adj.entry(edge.to.as_str())
                .or_default()
                .push(edge.from.as_str());
        }

        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, usize)> = VecDeque::new();
        visited.insert(focus_path.clone());
        queue.push_back((focus_path.clone(), 0));

        while let Some((cur, dist)) = queue.pop_front() {
            if dist >= opts.depth {
                continue;
            }
            if let Some(neighbors) = adj.get(cur.as_str()) {
                for &nb in neighbors {
                    if visited.insert(nb.to_string()) {
                        queue.push_back((nb.to_string(), dist + 1));
                    }
                }
            }
        }

        let sub_nodes: Vec<GraphNode> = all_nodes
            .into_iter()
            .filter(|n| visited.contains(&n.path))
            .collect();
        let sub_edges: Vec<GraphEdge> = all_edges
            .into_iter()
            .filter(|e| visited.contains(&e.from) && visited.contains(&e.to))
            .collect();

        (Some(focus_path), sub_nodes, sub_edges, backlinks, outgoing)
    } else {
        (None, all_nodes, all_edges, Vec::new(), Vec::new())
    };

    let mut by_kind: BTreeMap<String, usize> = BTreeMap::new();
    for edge in &edges {
        *by_kind.entry(edge.kind.clone()).or_default() += 1;
    }

    let mut by_tier: BTreeMap<String, usize> = BTreeMap::new();
    for node in &nodes {
        *by_tier.entry(node.tier.clone()).or_default() += 1;
    }

    let mut hubs: Vec<GraphNode> = nodes
        .iter()
        .filter(|n| n.in_degree + n.out_degree > 0)
        .cloned()
        .collect();
    hubs.sort_by(|a, b| {
        (b.in_degree + b.out_degree)
            .cmp(&(a.in_degree + a.out_degree))
            .then_with(|| b.in_degree.cmp(&a.in_degree))
            .then_with(|| a.path.cmp(&b.path))
    });
    hubs.truncate(MAX_HUBS);

    let mut orphans: Vec<String> = nodes
        .iter()
        .filter(|n| n.tier != "daily" && n.in_degree == 0 && n.out_degree == 0)
        .map(|n| n.path.clone())
        .collect();
    orphans.sort();

    if opts.redact {
        let redact_node = |n: &mut GraphNode| {
            n.title = redact::redact_text(&n.title).0;
            for a in &mut n.aliases {
                *a = redact::redact_text(a).0;
            }
            for t in &mut n.tags {
                *t = redact::redact_text(t).0;
            }
        };
        for n in &mut nodes {
            redact_node(n);
        }
        for h in &mut hubs {
            redact_node(h);
        }
    }

    Ok(GraphReport {
        focus,
        depth: opts.depth,
        node_count: nodes.len(),
        edge_count: edges.len(),
        by_kind,
        by_tier,
        hubs,
        orphans,
        backlinks,
        outgoing,
        nodes,
        edges,
    })
}

/// Pretty JSON representation of a [`GraphReport`].
pub fn render_graph_json(report: &GraphReport) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
}

fn format_counts(map: &BTreeMap<String, usize>) -> String {
    map.iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Human-readable Markdown summary of a [`GraphReport`].
pub fn render_graph_markdown(report: &GraphReport) -> String {
    let mut out = Vec::new();
    match &report.focus {
        Some(f) => out.push(format!(
            "# muse-memory graph: `{f}` (depth {})",
            report.depth
        )),
        None => out.push("# muse-memory graph".to_string()),
    }
    out.push(String::new());

    if report.by_tier.is_empty() {
        out.push(format!("- Nodes: {}", report.node_count));
    } else {
        out.push(format!(
            "- Nodes: {} ({})",
            report.node_count,
            format_counts(&report.by_tier)
        ));
    }
    if report.by_kind.is_empty() {
        out.push(format!("- Edges: {}", report.edge_count));
    } else {
        out.push(format!(
            "- Edges: {} ({})",
            report.edge_count,
            format_counts(&report.by_kind)
        ));
    }
    out.push(String::new());

    if let Some(ref focus) = report.focus {
        out.push(format!("## Backlinks ({})", report.backlinks.len()));
        out.push(String::new());
        if report.backlinks.is_empty() {
            out.push("None.".to_string());
        } else {
            for e in &report.backlinks {
                out.push(format!(
                    "- `{}:{}` [{}] — {}",
                    e.from, e.line, e.kind, e.snippet
                ));
            }
        }
        out.push(String::new());

        out.push(format!("## Outgoing ({})", report.outgoing.len()));
        out.push(String::new());
        if report.outgoing.is_empty() {
            out.push("None.".to_string());
        } else {
            for e in &report.outgoing {
                out.push(format!(
                    "- `{}` (line {}, [{}]) — {}",
                    e.to, e.line, e.kind, e.snippet
                ));
            }
        }
        out.push(String::new());

        let other_edges: Vec<&GraphEdge> = report
            .edges
            .iter()
            .filter(|e| e.from != *focus && e.to != *focus)
            .collect();
        if !other_edges.is_empty() {
            out.push(format!("## Other Edges ({})", other_edges.len()));
            out.push(String::new());
            for e in other_edges {
                out.push(format!(
                    "- `{}:{}` --[{}]--> `{}` — {}",
                    e.from, e.line, e.kind, e.to, e.snippet
                ));
            }
            out.push(String::new());
        }
    }

    if !report.hubs.is_empty() {
        out.push("## Hubs".to_string());
        out.push(String::new());
        for n in &report.hubs {
            out.push(format!(
                "- `{}` ({}, in: {}, out: {}) — {}",
                n.path, n.tier, n.in_degree, n.out_degree, n.title
            ));
        }
        out.push(String::new());
    }

    if !report.orphans.is_empty() {
        out.push("## Orphans".to_string());
        out.push(String::new());
        for p in &report.orphans {
            out.push(format!("- `{p}`"));
        }
        out.push(String::new());
    }

    if report.focus.is_none() && !report.edges.is_empty() {
        out.push("## Edges".to_string());
        out.push(String::new());
        for e in &report.edges {
            out.push(format!(
                "- `{}:{}` --[{}]--> `{}` — {}",
                e.from, e.line, e.kind, e.to, e.snippet
            ));
        }
        out.push(String::new());
    }

    format!("{}\n", out.join("\n").trim_end())
}

fn escape_mermaid_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("#quot;"),
            '[' => out.push_str("#91;"),
            ']' => out.push_str("#93;"),
            '<' => out.push_str("#lt;"),
            '>' => out.push_str("#gt;"),
            '\r' | '\n' => out.push(' '),
            _ => out.push(ch),
        }
    }
    out
}

/// Valid Mermaid `flowchart LR` representation with deterministic node IDs and escaped labels.
pub fn render_graph_mermaid(report: &GraphReport) -> String {
    let mut out = vec!["flowchart LR".to_string()];
    let mut ids: HashMap<&str, String> = HashMap::with_capacity(report.nodes.len());

    for (idx, node) in report.nodes.iter().enumerate() {
        let id = format!("n{idx}");
        let raw_label = if node.title.is_empty() || node.title == node.path {
            node.path.clone()
        } else {
            format!("{} ({})", node.title, node.path)
        };
        let label = escape_mermaid_label(&raw_label);
        out.push(format!("    {id}[\"{label}\"]"));
        ids.insert(node.path.as_str(), id);
    }

    for edge in &report.edges {
        if let (Some(from_id), Some(to_id)) =
            (ids.get(edge.from.as_str()), ids.get(edge.to.as_str()))
        {
            out.push(format!("    {from_id} -->|{}| {to_id}", edge.kind));
        }
    }

    format!("{}\n", out.join("\n"))
}
