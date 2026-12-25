//! Tests for `mboost::graph` (links, wikilinks, citations, entity mentions, BFS depth, redaction, renderers).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mboost::config::{self, AppConfig, LoadOpts};
use mboost::error::Error;
use mboost::graph::{self, GraphOptions};
use serde_json::Value;

fn write(p: &Path, s: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, s).unwrap();
}

fn cfg_for(root: &Path, cwd: &Path) -> AppConfig {
    let opts = LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(cwd.to_path_buf()),
        ..Default::default()
    };
    config::load_config(&opts).unwrap()
}

fn gh_token() -> String {
    format!("{}{}{}", "gh", "p_", "A1".repeat(18))
}

fn snapshot(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(dir: &Path, base: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, base, out);
            } else {
                out.insert(
                    p.strip_prefix(base).unwrap().to_string_lossy().into_owned(),
                    std::fs::read(&p).unwrap(),
                );
            }
        }
    }
    let mut m = BTreeMap::new();
    walk(root, root, &mut m);
    m
}

#[test]
fn examples_corpus_alias_focus_and_read_only() {
    let corpus = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/corpus");
    let before = snapshot(&corpus);
    let cfg = cfg_for(&corpus, &corpus);

    let full = graph::build_graph(&cfg, &GraphOptions::default()).unwrap();
    assert!(full.focus.is_none());
    assert_eq!(full.node_count, full.nodes.len());
    assert_eq!(full.edge_count, full.edges.len());
    assert!(full.edge_count >= 3, "{full:#?}");

    let focused = graph::build_graph(
        &cfg,
        &GraphOptions {
            note: Some("アレックス".into()),
            depth: 1,
            include_mentions: true,
            redact: true,
        },
    )
    .unwrap();

    assert_eq!(
        focused.focus.as_deref(),
        Some("memory/people/alex-rivera.md")
    );
    assert!(focused.outgoing.is_empty());
    let backlink_sources: Vec<&str> = focused.backlinks.iter().map(|e| e.from.as_str()).collect();
    assert_eq!(
        backlink_sources,
        vec!["memory/2026-10-20.md", "memory/2026-11-29.md"]
    );
    assert!(focused.backlinks.iter().all(|e| e.kind == "mention"));
    assert_eq!(focused.node_count, 3);
    assert_eq!(focused.edge_count, 2);

    assert_eq!(before, snapshot(&corpus), "graph must remain read-only");
}

#[test]
fn extracts_all_four_edge_kinds_with_guards_and_dedup() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");

    write(
        &root.join("MEMORY.md"),
        "---\ntitle: Workspace Hub\n---\n\
         # Workspace Hub\n\
         - Markdown link: [World](memory/bank/world%20facts.md#intro)\n\
         - Duplicate markdown link on later line: [World again](memory/bank/world%20facts.md)\n\
         - External link skipped: [Docs](https://example.com/memory/bank/world.md)\n\
         - Anchor skipped: [Top](#workspace-hub)\n\
         - Mailto skipped: [Mail](mailto:test@example.com)\n\
         - Self link skipped: [Self](MEMORY.md)\n\
         - Wiki link with alias: [[kenji-sato|Kenji]]\n\
         - Wiki link with heading: [[project-alpha#roadmap]]\n\
         - Citation inline: see `memory/2026-12-01.md#L4-L6` and https://example.com/a.md#L1\n\
         - Mention entity with boundary check: Alex worked on the launch.\n\
         - Non-match boundary: Alexander and alex_smith and Al should not trigger.\n\
         - CJK 2-char alias match: 佐藤さんと相談した。\n\
         - CJK 1-char alias should not match: 山を見た。\n\
         ```markdown\n\
         [Ignored in fence](memory/people/alex-rivera.md)\n\
         [[alex-rivera]]\n\
         memory/2026-12-01.md#L1\n\
         Alex Rivera\n\
         ```\n",
    );
    write(
        &root.join("memory/bank/world facts.md"),
        "# World Facts\n- Durable notes.\n",
    );
    write(
        &root.join("memory/people/alex-rivera.md"),
        "---\naliases: [Alex, Al, 山]\ntags: [team]\n---\n# Alex Rivera\n- Self mention Alex Rivera.\n",
    );
    write(
        &root.join("memory/people/kenji-sato.md"),
        "---\naliases: [佐藤]\n---\n# Kenji Sato\n- Works on search.\n",
    );
    write(
        &root.join("memory/projects/project-alpha.md"),
        "# Project Alpha\n- Bare citation memory/2026-12-01.md#L3.\n",
    );
    write(
        &root.join("memory/2026-12-01.md"),
        "# 2026-12-01\n\nLine 3 note.\nLine 4: Alexander met Al near 山.\nLine 5: nothing else.\nLine 6: end.\n",
    );

    let cfg = cfg_for(&root, tmp.path());
    let report = graph::build_graph(&cfg, &GraphOptions::default()).unwrap();

    let find_edge = |from: &str, to: &str, kind: &str| {
        report
            .edges
            .iter()
            .find(|e| e.from == from && e.to == to && e.kind == kind)
    };

    // 1. Markdown link (percent-decoded, fragment stripped, earliest line kept, no duplicates)
    let link_edge = find_edge("MEMORY.md", "memory/bank/world facts.md", "link").unwrap();
    assert_eq!(link_edge.line, 5);
    assert_eq!(
        report
            .edges
            .iter()
            .filter(|e| e.from == "MEMORY.md"
                && e.to == "memory/bank/world facts.md"
                && e.kind == "link")
            .count(),
        1
    );

    // 2. Wikilinks (|label and #heading)
    assert!(find_edge("MEMORY.md", "memory/people/kenji-sato.md", "wikilink").is_some());
    assert!(find_edge("MEMORY.md", "memory/projects/project-alpha.md", "wikilink").is_some());

    // 3. Citations (both backticked and bare inline)
    assert!(find_edge("MEMORY.md", "memory/2026-12-01.md", "citation").is_some());
    assert!(
        find_edge(
            "memory/projects/project-alpha.md",
            "memory/2026-12-01.md",
            "citation"
        )
        .is_some()
    );

    // 4. Mentions (Alex matched on line 14; 佐藤 matched on line 16; Alexander / Al / 山 NOT matched)
    let alex_mention = find_edge("MEMORY.md", "memory/people/alex-rivera.md", "mention").unwrap();
    assert_eq!(alex_mention.line, 14);
    assert!(find_edge("MEMORY.md", "memory/people/kenji-sato.md", "mention").is_some());
    assert!(
        find_edge(
            "memory/2026-12-01.md",
            "memory/people/alex-rivera.md",
            "mention"
        )
        .is_none(),
        "Alexander, Al, and 1-char CJK must not false-positive"
    );

    // No self-loops
    assert!(report.edges.iter().all(|e| e.from != e.to));

    // include_mentions: false suppresses mention edges
    let no_mentions = graph::build_graph(
        &cfg,
        &GraphOptions {
            include_mentions: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(no_mentions.edges.iter().all(|e| e.kind != "mention"));
    assert!(!no_mentions.by_kind.contains_key("mention"));
}

#[test]
fn depth_one_vs_depth_two_and_self_consistent_counts() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");

    write(&root.join("MEMORY.md"), "# Hub\n- [[b]]\n");
    write(&root.join("memory/bank/b.md"), "# B\n- [[c]]\n");
    write(&root.join("memory/bank/c.md"), "# C\n- [[d]]\n");
    write(&root.join("memory/bank/d.md"), "# D\n- Leaf.\n");

    let cfg = cfg_for(&root, tmp.path());

    let d1 = graph::build_graph(
        &cfg,
        &GraphOptions {
            note: Some("MEMORY.md".into()),
            depth: 1,
            include_mentions: false,
            redact: true,
        },
    )
    .unwrap();
    let d1_paths: Vec<&str> = d1.nodes.iter().map(|n| n.path.as_str()).collect();
    assert_eq!(d1_paths, vec!["MEMORY.md", "memory/bank/b.md"]);
    assert_eq!(d1.node_count, 2);
    assert_eq!(d1.edge_count, 1);
    assert_eq!(d1.by_kind.get("wikilink"), Some(&1));
    assert_eq!(d1.by_tier.values().sum::<usize>(), d1.node_count);

    let d2 = graph::build_graph(
        &cfg,
        &GraphOptions {
            note: Some("MEMORY.md".into()),
            depth: 2,
            include_mentions: false,
            redact: true,
        },
    )
    .unwrap();
    let d2_paths: Vec<&str> = d2.nodes.iter().map(|n| n.path.as_str()).collect();
    assert_eq!(
        d2_paths,
        vec!["MEMORY.md", "memory/bank/b.md", "memory/bank/c.md"]
    );
    assert_eq!(d2.node_count, 3);
    assert_eq!(d2.edge_count, 2);
    assert_eq!(d2.by_kind.get("wikilink"), Some(&2));
    assert_eq!(d2.by_tier.values().sum::<usize>(), d2.node_count);
}

#[test]
fn hubs_and_orphans_ranking_and_daily_exclusion() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");

    write(
        &root.join("MEMORY.md"),
        "# Hub\n- [[target]]\n- [[second]]\n",
    );
    write(&root.join("memory/bank/target.md"), "# Target\n- Core.\n");
    write(
        &root.join("memory/bank/second.md"),
        "# Second\n- [[target]]\n",
    );
    write(
        &root.join("memory/bank/orphan-bank.md"),
        "# Orphan Bank\n- Disconnected.\n",
    );
    write(
        &root.join("memory/2026-12-05.md"),
        "# 2026-12-05\n- Disconnected daily note should not be listed as orphan.\n",
    );

    let cfg = cfg_for(&root, tmp.path());
    let report = graph::build_graph(&cfg, &GraphOptions::default()).unwrap();

    assert_eq!(report.orphans, vec!["memory/bank/orphan-bank.md"]);
    // target: in=2, out=0 (total 2); second: in=1, out=1 (total 2); MEMORY.md: in=0, out=2 (total 2)
    // tie-breaker is in_degree desc, then path asc
    let hub_paths: Vec<&str> = report.hubs.iter().map(|n| n.path.as_str()).collect();
    assert_eq!(
        hub_paths,
        vec![
            "memory/bank/target.md",
            "memory/bank/second.md",
            "MEMORY.md"
        ]
    );
}

#[test]
fn redacts_secrets_by_default_and_truncates_utf8_safely() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let secret = gh_token();
    let long_ja = "あ".repeat(180);

    write(
        &root.join("MEMORY.md"),
        &format!(
            "# Notes\n- Check `memory/bank/ref.md#L1` using token {secret}\n- Long: [Ref](memory/bank/ref.md) {long_ja}\n"
        ),
    );
    write(&root.join("memory/bank/ref.md"), "# Ref\n- Reference.\n");

    let cfg = cfg_for(&root, tmp.path());

    let redacted = graph::build_graph(&cfg, &GraphOptions::default()).unwrap();
    let cite_edge = redacted
        .edges
        .iter()
        .find(|e| e.kind == "citation")
        .unwrap();
    assert!(!cite_edge.snippet.contains(&secret));
    assert!(cite_edge.snippet.contains("[REDACTED:github_token]"));

    let link_edge = redacted.edges.iter().find(|e| e.kind == "link").unwrap();
    assert!(link_edge.snippet.chars().count() <= 160);
    assert!(link_edge.snippet.ends_with('…'));

    let unredacted = graph::build_graph(
        &cfg,
        &GraphOptions {
            redact: false,
            ..Default::default()
        },
    )
    .unwrap();
    let raw_cite = unredacted
        .edges
        .iter()
        .find(|e| e.kind == "citation")
        .unwrap();
    assert!(raw_cite.snippet.contains(&secret));
}

#[test]
fn renderers_escape_mermaid_and_produce_valid_json_and_markdown() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");

    write(
        &root.join("MEMORY.md"),
        "---\ntitle: 'Hub \"Quoted\" [v1] <script>'\n---\n# Ignored\n- [[target]]\n",
    );
    write(
        &root.join("memory/bank/target.md"),
        "# Target [A] > <B>\n- Body.\n",
    );

    let cfg = cfg_for(&root, tmp.path());
    let report = graph::build_graph(&cfg, &GraphOptions::default()).unwrap();

    let mermaid = graph::render_graph_mermaid(&report);
    assert!(mermaid.starts_with("flowchart LR\n"));
    assert!(mermaid.contains("n0[\""));
    assert!(mermaid.contains("n1[\""));
    assert!(mermaid.contains("n0 -->|wikilink| n1"));
    assert!(!mermaid.contains("<script>"));
    assert!(!mermaid.contains("<B>"));
    assert!(mermaid.contains("#quot;"));
    assert!(mermaid.contains("#91;"));
    assert!(mermaid.contains("#93;"));
    assert!(mermaid.contains("#lt;"));
    assert!(mermaid.contains("#gt;"));

    let md = graph::render_graph_markdown(&report);
    assert!(md.starts_with("# muse-memory graph\n"));
    assert!(md.contains("Nodes: 2"));
    assert!(md.contains("Edges: 1"));

    let json_str = graph::render_graph_json(&report);
    let parsed: Value = serde_json::from_str(&json_str).unwrap();
    assert_eq!(parsed["node_count"], 2);
    assert_eq!(parsed["edge_count"], 1);
    assert_eq!(parsed["by_kind"]["wikilink"], 1);
}

#[test]
fn invalid_depth_and_unknown_note_return_typed_errors() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(&root.join("MEMORY.md"), "# Memory\n- Hello.\n");
    let cfg = cfg_for(&root, tmp.path());

    for bad_depth in [0, 3, 99] {
        let err = graph::build_graph(
            &cfg,
            &GraphOptions {
                note: Some("MEMORY.md".into()),
                depth: bad_depth,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(err, Error::Invalid(_)),
            "expected Invalid for depth {bad_depth}, got {err:?}"
        );
    }

    let missing = graph::build_graph(
        &cfg,
        &GraphOptions {
            note: Some("nonexistent-note".into()),
            depth: 1,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(missing, Error::NotFound(_)),
        "expected NotFound, got {missing:?}"
    );
}

#[test]
fn redacts_secrets_in_node_title_aliases_and_tags() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let tok = format!("{}_{}", "ghp", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8");
    write(
        &root.join("MEMORY.md"),
        &format!(
            "---\ntitle: Main {tok}\naliases: [\"alias-{tok}\"]\ntags: [\"tag-{tok}\"]\n---\n# Main\n- See [[target]].\n"
        ),
    );
    write(&root.join("memory/bank/target.md"), "# Target\n- Info.\n");
    let cfg = cfg_for(&root, tmp.path());

    let redacted = graph::build_graph(&cfg, &GraphOptions::default()).unwrap();
    let json_s = graph::render_graph_json(&redacted);
    let md_s = graph::render_graph_markdown(&redacted);
    let mermaid_s = graph::render_graph_mermaid(&redacted);
    for out in [&json_s, &md_s, &mermaid_s] {
        assert!(!out.contains(&tok), "node metadata leaked secret: {out}");
        assert!(
            out.contains("REDACTED:github_token"),
            "missing marker: {out}"
        );
    }
    assert!(json_s.contains("[REDACTED:github_token]"));
    assert!(mermaid_s.contains("#91;REDACTED:github_token#93;"));

    let raw = graph::build_graph(
        &cfg,
        &GraphOptions {
            redact: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(graph::render_graph_json(&raw).contains(&tok));
}
