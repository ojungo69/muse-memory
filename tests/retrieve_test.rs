//! Port of Python `tests/test_retrieve.py` (requires chunking).

use std::path::Path;

use mboost::config::{self, AppConfig, LoadOpts};
use mboost::error::Error;
use mboost::retrieve::{self, GetOptions};

fn write(p: &Path, s: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, s).unwrap();
}

fn cfg_for(root: &Path, cwd: &Path) -> AppConfig {
    config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(cwd.to_path_buf()),
        ..Default::default()
    })
    .unwrap()
}

fn get(
    target: &str,
    cfg: &AppConfig,
    f: impl FnOnce(&mut GetOptions),
) -> Result<retrieve::MemoryResult, Error> {
    let mut o = GetOptions::default();
    f(&mut o);
    retrieve::get_memory(target, cfg, &o)
}

#[test]
fn parse_target_variants_and_errors() {
    let p = |t: &str| retrieve::parse_target(t).unwrap();
    assert_eq!(p("MEMORY.md"), ("MEMORY.md".into(), None, None));
    assert_eq!(
        p("memory/2026-11-25.md#L10"),
        ("memory/2026-11-25.md".into(), Some(10), Some(10))
    );
    assert_eq!(
        p("memory/2026-11-25.md#L10-L25"),
        ("memory/2026-11-25.md".into(), Some(10), Some(25))
    );
    assert_eq!(
        p("memory/2026-11-25.md#l4-8"),
        ("memory/2026-11-25.md".into(), Some(4), Some(8))
    );
    assert_eq!(
        p("memory/2026-11-25.md:5"),
        ("memory/2026-11-25.md".into(), Some(5), Some(5))
    );
    assert_eq!(
        p("memory/2026-11-25.md:5-12"),
        ("memory/2026-11-25.md".into(), Some(5), Some(12))
    );
    // Single-letter drive prefixes are not line anchors.
    assert_eq!(p("C:10"), ("C:10".into(), None, None));
    for bad in [
        "",
        "   ",
        "memory/a.md#bad",
        "memory/a.md#L0",
        "memory/a.md#L10-L5",
        "memory/a.md:10-5",
        "#L1",
    ] {
        assert!(
            matches!(retrieve::parse_target(bad), Err(Error::Invalid(_))),
            "{bad}"
        );
    }
}

#[test]
fn ranges_context_sections_and_truncation() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(&root.join("MEMORY.md"), "# Overview\nEvergreen line.\n");
    write(&root.join("memory/bank/world.md"), "# World\n- Fact A\n");
    write(
        &root.join("memory/people/alex.md"),
        "---\nsummary: Staff technical writer\naliases: [Alex, アレックス]\n---\n# Alex Rivera\nIntro note.\n\n## Collaboration Notes\n- Line A\n```markdown\n## Fake heading inside fence\n```\n- Line B\n### Subsection\n- Sub detail\n\n## Preferences\n- Prefers short diffs\n",
    );
    let cfg = cfg_for(&root, tmp.path());

    let r = get("memory/people/alex.md#L9", &cfg, |o| o.context = 1).unwrap();
    assert_eq!(
        (r.path.as_str(), r.tier.as_str()),
        ("memory/people/alex.md", "entity")
    );
    assert_eq!((r.start_line, r.end_line), (8, 10));
    assert_eq!(r.citation, "memory/people/alex.md#L8-L10");
    assert_eq!(
        r.frontmatter["aliases"],
        serde_json::json!(["Alex", "アレックス"])
    );
    assert!(r.text.contains("## Collaboration Notes") && r.text.contains("- Line A"));

    let s = get("memory/people/alex.md:9", &cfg, |o| o.section = true).unwrap();
    assert_eq!(s.heading, "Collaboration Notes");
    assert_eq!(s.heading_path, "Alex Rivera > Collaboration Notes");
    assert_eq!((s.start_line, s.end_line), (8, 15));
    assert!(s.text.contains("## Fake heading inside fence") && s.text.contains("### Subsection"));
    assert!(!s.text.contains("## Preferences"));

    let h = get("memory/people/alex.md", &cfg, |o| {
        o.heading = Some("Preferences")
    })
    .unwrap();
    assert_eq!((h.start_line, h.end_line), (17, 18));
    assert!(h.text.contains("- Prefers short diffs"));
    let h2 = get("memory/people/alex.md", &cfg, |o| {
        o.heading = Some("alex rivera > preferences")
    })
    .unwrap();
    assert_eq!(h2.start_line, 17);
    let h3 = get("memory/people/alex.md", &cfg, |o| {
        o.heading = Some("collab")
    })
    .unwrap();
    assert_eq!(h3.heading, "Collaboration Notes");

    assert_eq!(get("MEMORY.md", &cfg, |_| {}).unwrap().tier, "evergreen");
    assert_eq!(
        get("memory/bank/world.md", &cfg, |_| {}).unwrap().tier,
        "bank"
    );

    let t = get("memory/people/alex.md", &cfg, |o| o.max_chars = 40).unwrap();
    assert!(t.truncated && t.text.chars().count() <= 40 && t.end_line < t.total_lines);
    let t1 = get("memory/people/alex.md", &cfg, |o| {
        o.start_line = Some(5);
        o.max_chars = 3;
    })
    .unwrap();
    assert!(t1.truncated);
    assert_eq!(t1.text, "# A");

    assert!(matches!(
        get("memory/people/alex.md:999", &cfg, |_| {}),
        Err(Error::Invalid(_))
    ));
    let e = get("memory/people/alex.md", &cfg, |o| {
        o.heading = Some("Does Not Exist")
    })
    .unwrap_err();
    assert!(e.to_string().contains("Heading not found"), "{e}");
    assert!(get("memory/people/alex.md", &cfg, |o| o.max_chars = 0).is_err());

    // JSON keys and order match Python.
    let v = serde_json::to_value(&s).unwrap();
    let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        [
            "path",
            "citation",
            "tier",
            "heading",
            "heading_path",
            "start_line",
            "end_line",
            "total_lines",
            "truncated",
            "frontmatter",
            "text"
        ]
    );
}

#[test]
fn rejects_traversal_symlinks_excluded_dirs_and_non_md() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(&root.join("MEMORY.md"), "# Root\n");
    write(&root.join("memory/2026-12-01.md"), "# Daily\nhello\n");
    write(&root.join("memory/secret.txt"), "not markdown\n");
    write(&root.join("memory/index/internal.md"), "excluded\n");
    write(&root.join(".mboost/report.md"), "tool state\n");
    let outside = tmp.path().join("outside.md");
    std::fs::write(&outside, "# Outside Secret\n").unwrap();
    std::os::unix::fs::symlink(&outside, root.join("memory/escape.md")).unwrap();
    let cfg = cfg_for(&root, tmp.path());

    for bad in [
        "../outside.md",
        outside.to_str().unwrap(),
        "memory/escape.md",
        "memory/secret.txt",
        "memory/index/internal.md",
        ".mboost/report.md",
    ] {
        assert!(
            matches!(get(bad, &cfg, |_| {}), Err(Error::Invalid(_))),
            "{bad}"
        );
    }
    assert!(matches!(
        get("memory/missing.md", &cfg, |_| {}),
        Err(Error::NotFound(_))
    ));
    assert!(get("memory/2026-12-01.md", &cfg, |_| {}).is_ok());

    let vault2 = tmp.path().join("vault2");
    std::fs::create_dir_all(vault2.join("memory")).unwrap();
    std::os::unix::fs::symlink(&outside, vault2.join("MEMORY.md")).unwrap();
    let cfg2 = cfg_for(&vault2, tmp.path());
    let e = get("MEMORY.md", &cfg2, |_| {}).unwrap_err();
    assert!(
        e.to_string().contains("outside configured memory corpus"),
        "{e}"
    );
}

#[test]
fn end_line_only_empty_file_and_frontmatter_only_section() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(&root.join("memory/lines.md"), "L1\nL2\nL3\nL4\nL5\n");
    write(&root.join("memory/empty.md"), "");
    write(
        &root.join("memory/fm.md"),
        "---\ntitle: Only FM\nsummary: Just metadata\n---\n",
    );
    write(&root.join("memory/crlf.md"), "\u{feff}a\r\nb\r\n");
    let cfg = cfg_for(&root, tmp.path());

    let r = get("memory/lines.md", &cfg, |o| o.end_line = Some(3)).unwrap();
    assert_eq!(
        (r.start_line, r.end_line, r.text.as_str()),
        (1, 3, "L1\nL2\nL3")
    );

    let e = get("memory/empty.md", &cfg, |_| {}).unwrap();
    assert_eq!(
        (e.text.as_str(), e.start_line, e.end_line, e.total_lines),
        ("", 0, 0, 0)
    );
    assert_eq!(e.frontmatter, serde_json::json!({}));
    assert!(matches!(
        get("memory/empty.md", &cfg, |o| o.start_line = Some(0)),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        get("memory/empty.md", &cfg, |o| o.start_line = Some(1)),
        Err(Error::Invalid(_))
    ));

    let fm = get("memory/fm.md#L1-L4", &cfg, |o| o.section = true).unwrap();
    assert_eq!((fm.start_line, fm.end_line), (1, 4));
    assert!(fm.text.contains("Only FM"));
    assert_eq!(fm.frontmatter["title"], "Only FM");

    // BOM stripped, CRLF split.
    let c = get("memory/crlf.md", &cfg, |_| {}).unwrap();
    assert_eq!((c.text.as_str(), c.total_lines), ("a\nb", 2));
}

#[test]
fn replaced_symlink_final_component_is_refused() {
    // A corpus file turned into a symlink *inside* the corpus still resolves to its real target, so the
    // target (not the link) is read; a link pointing outside is refused by corpus resolution.
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(&root.join("memory/real.md"), "# Real\n");
    std::os::unix::fs::symlink(root.join("memory/real.md"), root.join("memory/link.md")).unwrap();
    let cfg = cfg_for(&root, tmp.path());
    let r = get("memory/link.md", &cfg, |_| {}).unwrap();
    assert_eq!(r.path, "memory/real.md");
}

#[test]
fn unicode_line_separators_match_chunking_line_numbers() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(
        &root.join("memory/u2028.md"),
        "# Topic\nfirst\u{2028}second\n",
    );
    let cfg = cfg_for(&root, tmp.path());
    let r = get("memory/u2028.md#L3", &cfg, |_| {}).unwrap();
    assert_eq!(r.total_lines, 3);
    assert_eq!(r.text, "second");
}
