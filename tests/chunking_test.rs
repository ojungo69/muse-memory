//! Port of tests/test_chunking.py plus a golden check against the Python v0.3.0 output for examples/corpus.
use std::fs;
use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use mboost::chunking::{self, Chunk};
use mboost::config::{self, AppConfig, LoadOpts};
use serde_json::{Value, json};

fn s(lines: &[&str]) -> Vec<String> {
    lines.iter().map(|x| x.to_string()).collect()
}

fn load(
    root: &Path,
    cwd: &Path,
    memory_dir: Option<&Path>,
    memory_file: Option<&str>,
) -> AppConfig {
    config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        memory_dir: memory_dir.map(|p| p.to_string_lossy().into_owned()),
        memory_file: memory_file.map(str::to_string),
        cwd: Some(cwd.to_path_buf()),
        ..Default::default()
    })
    .unwrap()
}

fn rels(cfg: &AppConfig) -> Vec<String> {
    chunking::target_files(cfg)
        .iter()
        .map(|p| chunking::rel_display(p, Some(&cfg.root)))
        .collect()
}

fn tmp() -> (tempfile::TempDir, PathBuf) {
    let t = tempfile::tempdir().unwrap();
    let p = fs::canonicalize(t.path()).unwrap();
    (t, p)
}

fn d(y: i32, m: u32, dd: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, dd).unwrap()
}

#[test]
fn target_files_exclusions_broken_symlinks_and_flat_dedup() {
    let (_t, root) = tmp();
    let mem = root.join("memory");
    fs::write(root.join("MEMORY.md"), "# Memory\nOverview\n").unwrap();
    for sub in ["bank", "index", ".mboost", "notes/bank"] {
        fs::create_dir_all(mem.join(sub)).unwrap();
    }
    fs::write(mem.join("2026-11-25.md"), "# Log\nentry\n").unwrap();
    for f in ["bank/skip.md", "index/skip.md", ".mboost/skip.md"] {
        fs::write(mem.join(f), "skip").unwrap();
    }
    fs::write(mem.join("notes/bank/keep.md"), "nested bank kept").unwrap();
    std::os::unix::fs::symlink(root.join("does-not-exist.md"), mem.join("broken.md")).unwrap();
    let cfg = load(&root, &root, None, None);
    assert_eq!(
        rels(&cfg),
        [
            "MEMORY.md",
            "memory/2026-11-25.md",
            "memory/bank/skip.md",
            "memory/notes/bank/keep.md"
        ]
    );

    // Flat layout: memory_dir == root must not duplicate MEMORY.md
    let flat = root.join("flat-vault");
    fs::create_dir(&flat).unwrap();
    fs::write(flat.join("MEMORY.md"), "# Summary\n").unwrap();
    fs::write(flat.join("project-beacon.md"), "# Beacon\n").unwrap();
    let cfg_flat = load(&flat, &root, None, None);
    assert_eq!(rels(&cfg_flat), ["MEMORY.md", "project-beacon.md"]);
}

#[test]
fn parse_dates_slug_exclusion_and_ranges() {
    let text = "2026-11-01-2026-11-05 の期間、release-check-2026-10-03、memory/2026-11-02.md、2026-11-16T08:34:19Z、2026年12月5日";
    let dates: Vec<NaiveDate> = chunking::parse_dates(text, true)
        .into_iter()
        .map(|(x, _)| x)
        .collect();
    assert_eq!(
        dates,
        [
            d(2026, 11, 1),
            d(2026, 11, 5),
            d(2026, 11, 16),
            d(2026, 12, 5)
        ]
    );
    assert!(chunking::parse_dates("2026-02-30 and 2026年2月31日", false).is_empty());
    // offsets are byte offsets into the text
    let hits = chunking::parse_dates("日付 2026-01-02", false);
    assert_eq!(hits, [(d(2026, 1, 2), "日付 ".len())]);
    // Unicode decimal digits behave like Python int()
    assert_eq!(
        chunking::parse_dates("２０２６-１２-０１", false)[0].0,
        d(2026, 12, 1)
    );
    assert!(chunking::parse_dates("0000-01-01", false).is_empty());
    assert_eq!(
        chunking::extract_path_date(Path::new("x/release-2026-03-04-notes.md")).as_deref(),
        Some("2026-03-04")
    );
    assert_eq!(
        chunking::extract_heading_date("A (2026-01-01) > B v2026-02-02-build"),
        Some("2026-01-01".into())
    );
    assert_eq!(chunking::daily_file_date("2026-02-29.md"), None);
}

#[test]
fn frontmatter_date_tiers_and_markdown_rejection() {
    let lines = s(&[
        "---",
        "created: 2026-10-01",
        "updated: 2026-11-10",
        "title: Aurora",
        "---",
        "# H1",
        "Body",
    ]);
    assert_eq!(chunking::frontmatter_end_line(&lines), 5);
    assert_eq!(
        chunking::extract_frontmatter_date(&lines, false).as_deref(),
        Some("2026-11-10")
    );

    let lines_date = s(&[
        "---",
        "date: 2026-12-01",
        "updated: 2026-12-05",
        "---",
        "Body",
    ]);
    assert_eq!(
        chunking::extract_frontmatter_date(&lines_date, false).as_deref(),
        Some("2026-12-01")
    );

    // Markdown checklist between horizontal rules is NOT YAML frontmatter
    let not_fm = s(&["---", "- [ ] ⏳ OPEN (due: 2026-12-01) task", "---", "Body"]);
    assert_eq!(chunking::frontmatter_end_line(&not_fm), 0);
    assert_eq!(
        chunking::frontmatter_end_line(&s(&["---", "- [ ] not yaml", "---"])),
        0
    );

    // Explicit YAML block scalar containing markdown-looking line IS valid frontmatter
    let scalar_fm = s(&[
        "---",
        "date: 2026-12-02",
        "note: |",
        "  - [ ] inside scalar",
        "---",
        "Body",
    ]);
    assert_eq!(chunking::frontmatter_end_line(&scalar_fm), 5);
    assert_eq!(
        chunking::extract_frontmatter_date(&scalar_fm, false).as_deref(),
        Some("2026-12-02")
    );

    // Comment after a date; PyYAML rejects impossible plain timestamps (ValueError => not frontmatter)
    let commented = s(&[
        "---",
        "title: Beacon",
        "updated: 2026-11-15 # comment",
        "---",
        "Body",
    ]);
    assert_eq!(chunking::frontmatter_end_line(&commented), 4);
    assert_eq!(
        chunking::extract_frontmatter_date(&commented, false).as_deref(),
        Some("2026-11-15")
    );
    assert_eq!(
        chunking::frontmatter_end_line(&s(&["---", "date: 2026-02-30", "---"])),
        0
    );
    assert_eq!(
        chunking::frontmatter_end_line(&s(&["---", "date: \"2026-02-30\"", "---"])),
        3
    );
    // Non-mapping / blank-key documents are not frontmatter
    assert_eq!(
        chunking::frontmatter_end_line(&s(&["---", "just text", "---"])),
        0
    );
    assert_eq!(chunking::frontmatter_end_line(&s(&["---", "---"])), 0);
}

#[test]
fn frontmatter_meta_yaml11_typing() {
    let fm = s(&[
        "---",
        "title: yes",
        "role: 2026-01-02",
        "summary: 1e3",
        "aliases: a, b, a",
        "tags: [x, 2, true]",
        "---",
    ]);
    let m = chunking::extract_frontmatter_meta(&fm);
    assert_eq!(m.title, None); // PyYAML: bool
    assert_eq!(m.role, None); // PyYAML: date
    assert_eq!(m.summary.as_deref(), Some("1e3")); // PyYAML: str (YAML 1.1 floats need a dot)
    assert_eq!(m.aliases, ["a", "b"]);
    assert_eq!(m.tags, ["x", "2"]);
    let desc = s(&[
        "---",
        "Description: \"  multi   space \"",
        "AKA: [Al]",
        "---",
    ]);
    let m = chunking::extract_frontmatter_meta(&desc);
    assert_eq!(m.summary.as_deref(), Some("multi space"));
    assert_eq!(m.aliases, ["Al"]);
}

#[test]
fn markers_and_headings() {
    assert!(chunking::open_marker_match("- [ ] ⏳ OPEN task"));
    assert!(chunking::open_marker_match("**⏳ OPEN** (due: 2026-01-01)"));
    assert!(chunking::open_marker_match("## ⏳OPEN_ x"));
    assert!(!chunking::open_marker_match("⏳ OPENED"));
    assert!(!chunking::open_marker_match("⏳ OPEN____"));
    assert!(!chunking::open_marker_match("text ⏳ OPEN"));
    assert!(chunking::done_marker_search("x ✅ y"));
    assert!(chunking::done_marker_search("✔DONE"));
    assert!(chunking::done_marker_search("is DONE."));
    assert!(!chunking::done_marker_search("UNDONE"));
    assert_eq!(
        chunking::match_heading("   ### Title  "),
        Some((3, "Title".into()))
    );
    assert_eq!(chunking::match_heading("    # code"), None);
    assert_eq!(chunking::match_heading("####### seven"), None);
}

#[test]
fn commonmark_fences_headings_and_date_priority() {
    assert_eq!(chunking::match_fence_opener("    ```python"), None);
    assert_eq!(chunking::match_fence_opener("```code``` inline"), None);
    assert_eq!(chunking::match_fence_opener("````md"), Some(('`', 4)));
    assert!(!chunking::is_fence_closer("```", '`', 4));
    assert!(chunking::is_fence_closer("````  ", '`', 4));
    assert!(!chunking::is_fence_closer("~~~", '`', 3));

    let (_t, dir) = tmp();
    let note = dir.join("note.md");
    fs::write(
        &note,
        "\u{feff}# Aurora (2026-12-01)\nIntro paragraph.\n\n## Empty Heading\n\n## ⏳ OPEN — Standalone Task Heading\n\n\
         ## Code Section\n```python\n# Not a heading inside fence\nx = 1\n```\n~~~bash\n## Also not a heading\n~~~\n\
         ```inline``` text with backtick in info string\n### Real Subheading\nSub content.\n",
    )
    .unwrap();
    let chunks = chunking::chunk_file(&note, config::DEFAULT_MAX_CHUNK_CHARS).unwrap();
    let hps: Vec<&str> = chunks.iter().map(|c| c.heading_path.as_str()).collect();
    assert!(!hps.contains(&"Aurora (2026-12-01) > Empty Heading"));
    assert!(hps.contains(&"Aurora (2026-12-01) > ⏳ OPEN — Standalone Task Heading"));
    assert!(hps.contains(&"Aurora (2026-12-01) > Code Section"));
    assert!(hps.contains(&"Aurora (2026-12-01) > Code Section > Real Subheading"));
    let code = chunks.iter().find(|c| c.heading == "Code Section").unwrap();
    assert!(code.text.contains("# Not a heading inside fence"));
    assert_eq!(code.doc_date.as_deref(), Some("2026-12-01"));

    // Priority: filename > heading > body > frontmatter
    let daily = dir.join("2026-12-01.md");
    fs::write(
        &daily,
        "---\ndate: 2026-10-01\n---\n# H (2026-11-01)\n2026-11-20 body\n",
    )
    .unwrap();
    assert_eq!(
        chunking::chunk_file(&daily, 1200)
            .unwrap()
            .last()
            .unwrap()
            .doc_date
            .as_deref(),
        Some("2026-12-01")
    );
    let topic = dir.join("topic.md");
    fs::write(
        &topic,
        "---\ndate: 2026-10-01\n---\n# No Date Heading\nPlain body without dates.\n",
    )
    .unwrap();
    assert_eq!(
        chunking::chunk_file(&topic, 1200)
            .unwrap()
            .last()
            .unwrap()
            .doc_date
            .as_deref(),
        Some("2026-10-01")
    );
}

#[test]
fn long_line_splitting_and_embed_meta_cap() {
    let (_t, dir) = tmp();
    let note = dir.join("long.md");
    let long_line = "これはオーロラノートの長い合成テスト文章です。".repeat(20);
    fs::write(&note, format!("# 見出し\n{long_line}\n")).unwrap();
    let chunks = chunking::chunk_file(&note, 120).unwrap();
    assert!(chunks.len() >= 3);
    assert!(chunks.iter().all(|c| c.text.chars().count() <= 120));

    let en_line = "Aurora Notes runs offline! Does CI verify multilingual search? Yes; diacritics, Go, and CJK all work! ".repeat(4);
    let pieces = chunking::split_long_line(en_line.trim(), 110);
    assert!(pieces.len() >= 4);
    assert!(pieces.iter().all(|p| p.chars().count() <= 110));
    assert!(
        pieces[..pieces.len() - 1]
            .iter()
            .any(|p| p.ends_with(['!', '?', ';', ',']))
    );

    let long_meta = chunking::format_chunk_meta(
        "memory/very/long/path/2026-11-25.md",
        &format!("H1 > {}", "長い見出し".repeat(40)),
        Some("2026-11-25"),
        None,
    );
    let indexed = chunking::format_indexed_text_with(&long_meta, "本文", 100);
    let (header, body) = indexed.split_once('\n').unwrap();
    assert!(header.chars().count() <= 100);
    assert!(header.starts_with('[') && header.ends_with("2026-11-25]"));
    assert_eq!(body, "本文");
    assert_eq!(chunking::format_indexed_text("", "x"), "x");
}

#[test]
fn rel_display_fallbacks_and_disabled_memory_file() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let outside = base.join("external/note.md");
    fs::create_dir_all(outside.parent().unwrap()).unwrap();
    fs::write(&outside, "# External\n").unwrap();
    assert_eq!(
        chunking::rel_display(&outside, Some(&root)),
        outside.to_string_lossy()
    );
    assert_eq!(
        chunking::rel_display(&outside, None),
        outside.to_string_lossy()
    );

    fs::create_dir_all(root.join("memory")).unwrap();
    fs::write(root.join("MEMORY.md"), "# Excluded Overview\n").unwrap();
    fs::write(root.join("memory/2026-11-29.md"), "# Daily\n").unwrap();
    let cfg = load(&root, &base, None, Some(""));
    assert!(cfg.memory_file.is_none());
    assert_eq!(rels(&cfg), ["memory/2026-11-29.md"]);
}

#[test]
fn tier_classification_citations_frontmatter_separation_and_end_lines() {
    assert_eq!(
        chunking::classify_tier("MEMORY.md", None, None),
        "evergreen"
    );
    assert_eq!(
        chunking::classify_tier("SUMMARY.md", Some("SUMMARY.md"), None),
        "evergreen"
    );
    assert_eq!(
        chunking::classify_tier("memory/bank/world.md", None, None),
        "bank"
    );
    assert_eq!(
        chunking::classify_tier("bank/opinions.md", None, None),
        "bank"
    );
    assert_eq!(
        chunking::classify_tier("memory/people/alex-rivera.md", None, None),
        "entity"
    );
    assert_eq!(
        chunking::classify_tier("memory/groups/core.md", None, None),
        "entity"
    );
    assert_eq!(
        chunking::classify_tier("memory/2026-12-01.md", None, None),
        "daily"
    );
    assert_eq!(
        chunking::classify_tier("memory/notes/misc.md", None, None),
        "other"
    );
    assert_eq!(
        chunking::classify_tier("./memory/projects/x.md", None, Some("")),
        "other"
    );
    assert_eq!(
        chunking::format_citation("MEMORY.md", 3, Some(3)),
        "MEMORY.md#L3"
    );
    assert_eq!(
        chunking::format_citation("MEMORY.md", 3, Some(8)),
        "MEMORY.md#L3-L8"
    );

    let (_t, dir) = tmp();
    let person = dir.join("alex.md");
    fs::write(
        &person,
        "---\nsummary: Staff technical writer\naliases: [Alex, アレックス]\ntags: [docs, release]\nrole: Lead Writer\n---\n# Alex Rivera\nLine one.\nLine two.\n",
    )
    .unwrap();
    let chs = chunking::chunk_file(&person, 1200).unwrap();
    assert_eq!(chs.len(), 1);
    assert!(!chs[0].text.contains("---"));
    assert_eq!((chs[0].start_line, chs[0].end_line), (7, 9));
    assert_eq!(chs[0].fm_meta.aliases, ["Alex", "アレックス"]);
    let meta_s = chunking::format_chunk_meta(
        "memory/people/alex.md",
        &chs[0].heading_path,
        Some("2026-11-28"),
        Some(&chs[0].fm_meta),
    );
    assert!(
        meta_s.contains("aliases: Alex, アレックス")
            && meta_s.contains("summary: Staff technical writer")
            && meta_s.ends_with("2026-11-28]")
    );

    let stub = dir.join("stub.md");
    fs::write(
        &stub,
        "---\ntitle: Stub Person\naliases: [スタブ]\nsummary: Contact stub\n---\n",
    )
    .unwrap();
    let st = chunking::chunk_file(&stub, 1200).unwrap();
    assert_eq!(st.len(), 1);
    assert_eq!((st[0].start_line, st[0].end_line), (1, 5));
    assert!(st[0].text.contains("Stub Person") && st[0].text.contains("スタブ"));
    let to = dir.join("title_only.md");
    fs::write(&to, "---\ntitle: Solo Title\n---\n").unwrap();
    let to_chs = chunking::chunk_file(&to, 1200).unwrap();
    assert!(to_chs.len() == 1 && to_chs[0].text.contains("Solo Title"));

    // External symlinks in memory/ and default MEMORY.md cannot escape corpus discovery
    let vault = dir.join("confined");
    fs::create_dir_all(vault.join("memory")).unwrap();
    let outside = dir.join("outside_secret.md");
    fs::write(&outside, "# Secret\nDo not index\n").unwrap();
    std::os::unix::fs::symlink(&outside, vault.join("MEMORY.md")).unwrap();
    std::os::unix::fs::symlink(&outside, vault.join("memory/escape.md")).unwrap();
    fs::write(vault.join("memory/ok.md"), "# OK\nInside vault\n").unwrap();
    assert_eq!(rels(&load(&vault, &dir, None, None)), ["memory/ok.md"]);

    // Custom memory_dir normalizes tiers relative to the configured directory
    let cv = dir.join("custom_memdir");
    fs::create_dir_all(cv.join("notes/bank")).unwrap();
    fs::create_dir_all(cv.join("notes/people")).unwrap();
    let cfg_m = load(&cv, &dir, Some(&cv.join("notes")), None);
    let md_rel = chunking::memory_dir_rel(&cfg_m, None);
    assert_eq!(md_rel.as_deref(), Some("notes"));
    assert_eq!(
        chunking::classify_tier("notes/bank/world.md", None, md_rel.as_deref()),
        "bank"
    );
    assert_eq!(
        chunking::classify_tier("notes/people/alex.md", None, md_rel.as_deref()),
        "entity"
    );
    assert_eq!(
        chunking::classify_tier("notes/2026-12-01.md", None, md_rel.as_deref()),
        "daily"
    );

    let fm_lines = s(&[
        "---",
        "date: 2026-01-01",
        "updated: 2026-12-16",
        "---",
        "# Note",
    ]);
    assert_eq!(
        chunking::extract_frontmatter_date(&fm_lines, false).as_deref(),
        Some("2026-01-01")
    );
    assert_eq!(
        chunking::extract_frontmatter_date(&fm_lines, true).as_deref(),
        Some("2026-12-16")
    );
}

#[test]
fn read_note_lines_follows_python_splitlines() {
    let (_t, dir) = tmp();
    let p = dir.join("n.md");
    fs::write(&p, b"\xef\xbb\xbfa\r\nb\rc\x0cd\xe2\x80\xa8e\n\nf\xff\n").unwrap();
    assert_eq!(
        chunking::read_note_lines(&p).unwrap(),
        ["a", "b", "c", "d", "e", "", "f\u{fffd}"]
    );
    fs::write(&p, "").unwrap();
    assert!(chunking::read_note_lines(&p).unwrap().is_empty());
}

// ------------------------------------------------------------------------------------------------------------
// Golden output of Python v0.3.0 on examples/corpus

fn corpus_json(root: &Path, max_chunk_chars: usize) -> Value {
    let cfg = load(root, root, None, None);
    let md_rel = chunking::memory_dir_rel(&cfg, None);
    let mf_rel = cfg
        .memory_file
        .as_ref()
        .map(|m| chunking::rel_display(m, Some(&cfg.root)));
    let files: Vec<Value> = chunking::target_files(&cfg)
        .iter()
        .map(|p| {
            let rel = chunking::rel_display(p, Some(&cfg.root));
            let chunks: Vec<Value> = chunking::chunk_file(p, max_chunk_chars).unwrap().iter().map(chunk_json).collect();
            json!({"path": rel, "tier": chunking::classify_tier(&rel, mf_rel.as_deref(), md_rel.as_deref()), "chunks": chunks})
        })
        .collect();
    Value::Array(files)
}

fn chunk_json(c: &Chunk) -> Value {
    json!({"heading": c.heading, "heading_path": c.heading_path, "start_line": c.start_line, "end_line": c.end_line,
           "doc_date": c.doc_date, "text": c.text, "fm": chunking::format_frontmatter_summary(&c.fm_meta)})
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for e in fs::read_dir(src).unwrap().flatten() {
        let to = dst.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to)
        } else {
            fs::copy(e.path(), &to).map(|_| ()).unwrap()
        }
    }
}

const GOLDEN_CORPUS: &str = include_str!("chunking_test.rs");

fn golden_from_source() -> Value {
    // The golden JSON lives at the end of this file between the markers below (keeps the fixture in one owned file).
    let start = GOLDEN_CORPUS.rfind("/* GOLDEN-BEGIN").unwrap();
    let body = &GOLDEN_CORPUS[start..];
    let body = &body[body.find('\n').unwrap() + 1..body.rfind("GOLDEN-END */").unwrap()];
    serde_json::from_str(body.trim()).unwrap()
}

#[test]
fn golden_examples_corpus_matches_python() {
    let (_t, dir) = tmp();
    let corpus = dir.join("corpus");
    copy_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/corpus"),
        &corpus,
    );
    assert_eq!(corpus_json(&corpus, 1200), golden_from_source());
}

// ------------------------------------------------------------------------------------------------------------
// Live differential check against the Python implementation on tricky synthetic notes.
// Run with: cargo test --test chunking_test -- --ignored   (needs the repo .venv; set MBOOST_PY to override)

const PY_DUMP: &str = r#"
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[3])
from mboost import chunking, config
root = Path(sys.argv[1]).resolve(); mcc = int(sys.argv[2])
cfg = config.load_config(root=root, cwd=root)
md_rel = chunking.memory_dir_rel(cfg)
mf_rel = chunking.rel_display(cfg.memory_file, root=cfg.root) if cfg.memory_file else None
out = []
for p in chunking.target_files(cfg):
    rel = chunking.rel_display(p, root=cfg.root)
    out.append({"path": rel, "tier": chunking.classify_tier(rel, memory_file_rel=mf_rel, memory_dir_rel=md_rel),
        "chunks": [{k: c[k] for k in ("heading", "heading_path", "start_line", "end_line", "doc_date", "text")}
                   | {"fm": chunking.format_frontmatter_summary(c["fm_meta"])} for c in chunking.chunk_file(p, mcc)]})
print(json.dumps(out, ensure_ascii=False))
"#;

const EDGE_NOTES: &[(&str, &str)] = &[
    (
        "MEMORY.md",
        "\u{feff}# Overview\r\nLine A\r\n\r\n## ⏳ OPEN\r\n\r\n## [x] Done heading ✅\r\n\r\n## ✅ DONE —\r\n\r\n## **⏳ OPEN** ship it\r\n",
    ),
    (
        "memory/2026-13-01.md",
        "# Bad daily name\nbody 2026-04-05 and v2026-01-01-x\n",
    ),
    (
        "memory/2026-02-03.md",
        "plain without heading\n\n# H > with > arrows 2026-01-09\ntext\n",
    ),
    (
        "memory/topic-2025-07-08-2025-07-09.md",
        "---\ndate: 2026-02-30\n---\n# After bad frontmatter\nx\n",
    ),
    (
        "memory/fm-scalar.md",
        "---\ntitle: \"Quoted\n  - [ ] continued\"\nnote: >-\n  ⏳ OPEN inside folded\nupdated: 2026-05-06T10:00:00Z\naliases: x, y\n---\n## Body\nok\n",
    ),
    (
        "memory/fm-md.md",
        "---\n[x] checkbox line\n---\nBody only\n",
    ),
    (
        "memory/fm-yaml11.md",
        "---\ntitle: on\nsummary: 2026-01-01\nrole: 0x1F\ntags: [a, 3, 1.5]\n---\n# T\nbody\n",
    ),
    ("memory/fm-only.md", "---\ntags: lonely\n---\n"),
    ("memory/long.md", "# Long\n"),
    (
        "memory/people/p.md",
        "# Person\n\u{2028}split\u{0085}more\x0bvt\n",
    ),
    (
        "memory/bank/b.md",
        "~~~~\n# fenced\n~~~\n~~~~~\n# real\n```\nnever closed\n# still fence\n",
    ),
    (
        "memory/ja.md",
        "# 日本語 ２０２６年１月２日\n本文です。2026年13月1日 は無効、2026年2月3日 は有効。\n",
    ),
    (
        "memory/nested/deep/n.MD",
        "### Deep\n#### Deeper\ncontent\n## Up\nmore\n",
    ),
];

fn edge_long_note() -> String {
    let mut s = String::from("# Long\n");
    s += &"An English sentence about Aurora release checklists; it goes on, and on. ".repeat(6);
    s += "\n";
    s += &format!(
        "{} 2026-03-03\n",
        "日本語の長い文章、句読点あり。".repeat(12)
    );
    s += &"word ".repeat(40);
    s += "\nshort para line one\nshort para line two\n\n";
    s += &"x".repeat(300);
    s += "\n";
    s
}

#[test]
#[ignore]
fn differential_edge_corpus_matches_live_python() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let py = std::env::var("MBOOST_PY")
        .unwrap_or_else(|_| "/Users/nemutai/projects/muse-memory/.venv/bin/python".into());
    let (_t, dir) = tmp();
    let root = dir.join("edge");
    for (rel, body) in EDGE_NOTES {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        let body = if *rel == "memory/long.md" {
            edge_long_note()
        } else {
            body.to_string()
        };
        fs::write(&p, body).unwrap();
    }
    std::os::unix::fs::symlink(root.join("memory/ja.md"), root.join("memory/alias-ja.md")).unwrap();
    for (corpus, mcc) in [
        (root.clone(), 120usize),
        (root.clone(), 1200),
        (repo.join("examples/corpus"), 200),
    ] {
        let tmp_corpus = dir.join(format!("c{mcc}"));
        copy_dir_keep_links(&corpus, &tmp_corpus);
        let out = std::process::Command::new(&py)
            .args([
                "-c",
                PY_DUMP,
                &tmp_corpus.to_string_lossy(),
                &mcc.to_string(),
                &repo.to_string_lossy(),
            ])
            .output()
            .expect("python");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let expected: Value = serde_json::from_slice(&out.stdout).unwrap();
        let got = corpus_json(&tmp_corpus, mcc);
        if let (Value::Array(e), Value::Array(g)) = (&expected, &got) {
            for (a, b) in e.iter().zip(g) {
                assert_eq!(b, a, "mismatch for {} (max_chunk_chars={mcc})", a["path"]);
            }
        }
        assert_eq!(got, expected);
    }
}

fn copy_dir_keep_links(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for e in fs::read_dir(src).unwrap().flatten() {
        let to = dst.join(e.file_name());
        let ft = e.file_type().unwrap();
        if ft.is_symlink() {
            let target = fs::read_link(e.path()).unwrap();
            let target = target
                .strip_prefix(src)
                .map(|r| dst.join(r))
                .unwrap_or(target);
            std::os::unix::fs::symlink(target, &to).unwrap();
        } else if ft.is_dir() {
            copy_dir_keep_links(&e.path(), &to);
        } else {
            fs::copy(e.path(), &to).unwrap();
        }
    }
}

/* GOLDEN-BEGIN (python mboost v0.3.0 chunking on examples/corpus, max_chunk_chars=1200)
[{"path":"MEMORY.md","tier":"evergreen","chunks":[{"heading":"Memory Overview","heading_path":"Memory Overview","start_line":1,"end_line":3,"doc_date":null,"text":"# Memory Overview\nEvergreen notes and active commitments for the Aurora Notes workspace.","fm":""},{"heading":"Active Projects","heading_path":"Memory Overview > Active Projects","start_line":5,"end_line":11,"doc_date":"2026-12-18","text":"## Active Projects\n- **Aurora Notes** — Local-first Markdown knowledge base and CLI toolkit.\n- **Project Beacon** — Quarterly documentation refresh (completed 2026-11-28, archived).\n- ⏳ OPEN (due: 2026-12-18) Publish release notes and verify CLI examples.\n- ⏳ OPEN (due: TBD) Review long-term archive retention policy for Aurora Notes.\n- ✅ DONE (2026-11-28) Complete Project Beacon documentation sign-off.","fm":""},{"heading":"Preferences","heading_path":"Memory Overview > Preferences","start_line":13,"end_line":17,"doc_date":null,"text":"## Preferences\n- Keep Markdown source files strictly read-only; store SQLite indexes and caches inside `.mboost/`.\n- Run local ONNX embeddings offline without API keys or background daemons.\n- Use `⏳ OPEN (due: YYYY-MM-DD)` for tracked obligations and `✅ DONE` once resolved.","fm":""}]},{"path":"memory/2026-10-20.md","tier":"daily","chunks":[{"heading":"Northwind Cloud Account","heading_path":"2026-10-20 > Northwind Cloud Account","start_line":3,"end_line":7,"doc_date":"2026-10-20","text":"## Northwind Cloud Account\n- Still unconfirmed whether the sandbox billing alert threshold is enabled.\n- まだ未確認: 北風クラウドのテスト環境バックアップ保持期間が 14 日になっているか確認が必要。北風クラウドの通知先も要確認。\n- Old deployment script migration completed and archived.","fm":""},{"heading":"Project Beacon Kickoff","heading_path":"2026-10-20 > Project Beacon Kickoff","start_line":9,"end_line":11,"doc_date":"2026-10-20","text":"## Project Beacon Kickoff\n- 2026-10-20: Drafted initial outline for Project Beacon with Alex Rivera; feedback pending.","fm":""}]},{"path":"memory/2026-11-25.md","tier":"daily","chunks":[{"heading":"Aurora Notes Release Checklist","heading_path":"2026-11-25 > Aurora Notes Release Checklist","start_line":3,"end_line":8,"doc_date":"2026-11-25","text":"## Aurora Notes Release Checklist\n- ⏳ OPEN (due: 2026-11-30) Submit quarterly tax estimate receipt to accounting portal.\n- 2026-11-24: Waiting on Harbor Logistics shipment tracking number for demo hardware.\n- 税務メモ: 確定申告と住民税の支払い予定を 12 月初旬に再確認する（未確認）。\n- 北風クラウド 構成: 監視アラートとバックアップ構成の最終確認を完了した。","fm":""},{"heading":"Search Pipeline Architecture","heading_path":"2026-11-25 > Long Design Notes > Search Pipeline Architecture","start_line":12,"end_line":19,"doc_date":"2026-11-25","text":"### Search Pipeline Architecture\n- Section note 01: Evaluated pure lexical trigram matching against long bilingual documents and confirmed that pairing FTS5 trigram with always-on 1-2 character corpus IDF keeps short CJK and ASCII terms findable even in mixed-length queries.\n- Section note 02: Measured Reciprocal Rank Fusion scores with fixed 2:1 weighting and k=60 over a 50-item candidate pool, observing that the 50th FTS hit can mathematically outscore the #1 semantic vector match.\n- Section note 03: Implemented confidence-gated RRF so high BM25 density preserves exact keyword ranking while weak generic trigram matches yield to vector similarity.\n- Section note 04: Verified that external-content SQLite FTS5 tables require `integrity-check` with `rank=1` to catch missing entries relative to the base `chunks` table.\n- Section note 05: Confirmed that chunking on line boundaries avoids mid-URL splits and keeps `start_line` accurate for editor jump links.\n- Section note 06: Added structured metadata headers `[path | heading hierarchy | date]` to both embedded text and FTS5 indexing so later chunks remain findable by file name and parent heading.","fm":""},{"heading":"Search Pipeline Architecture","heading_path":"2026-11-25 > Long Design Notes > Search Pipeline Architecture","start_line":20,"end_line":23,"doc_date":"2026-11-25","text":"- Section note 07: Kept `chunks.text` raw and unmodified so CLI snippets stay clean for human readers and coding agents.\n- Section note 08: Stored normalized float32 vectors in `chunks.embedding` BLOBs and applied `--since` and `--path` pre-filtering before both FTS5 queries and in-memory NumPy dot-product scoring so narrow slices never come back empty due to post-filter truncation.\n- Section note 09: Added tool-side `lint-ack.json` snoozing so known historical noise can be silenced without ever editing read-only Markdown notes.\n- Section note 10: Final verification milestone — canary token `AURORA-LATER-CHUNK-OK` lives strictly in the final chunk of this section.","fm":""}]},{"path":"memory/2026-11-29.md","tier":"daily","chunks":[{"heading":"Weekly Wrap-Up","heading_path":"2026-11-29 > Weekly Wrap-Up","start_line":3,"end_line":8,"doc_date":"2026-11-29","text":"## Weekly Wrap-Up\n- Project Beacon review finished with Alex Rivera; all documentation pages merged and closed.\n- Harbor Logistics tracking number arrived and demo hardware was delivered (completed).\n- ⏳ OPEN (due: 2026-12-20) Prepare Q1 roadmap slides with Kenji Sato.\n- ✅ DONE (2026-11-29) Rotate staging API keys for Northwind Cloud.","fm":""},{"heading":"⏳ OPEN — Draft onboarding checklist for new contributors","heading_path":"2026-11-29 > ⏳ OPEN — Draft onboarding checklist for new contributors","start_line":10,"end_line":10,"doc_date":"2026-11-29","text":"## ⏳ OPEN — Draft onboarding checklist for new contributors","fm":""}]},{"path":"memory/2026-12-02.md","tier":"daily","chunks":[{"heading":"Go CLI & CI Pipeline Notes","heading_path":"2026-12-02 > Go CLI & CI Pipeline Notes","start_line":3,"end_line":6,"doc_date":"2026-12-02","text":"## Go CLI & CI Pipeline Notes\n- Migrated the Aurora Notes export utility to Go 1.23 and wired automated CI checks on every pull request.\n- Confirmed that offline unit tests in CI complete in under three seconds without network model downloads.","fm":""},{"heading":"München Workshop & Café Meetup","heading_path":"2026-12-02 > München Workshop & Café Meetup","start_line":8,"end_line":11,"doc_date":"2026-12-02","text":"## München Workshop & Café Meetup\n- Met the European documentation volunteers at a neighborhood café in München to review multilingual onboarding guides and résumé templates.\n- Agreed to standardize all release notes on ISO `YYYY-MM-DD` dates with explicit timezone notes.","fm":""},{"heading":"AI회의 요약 (Seoul Sync)","heading_path":"2026-12-02 > AI회의 요약 (Seoul Sync)","start_line":13,"end_line":15,"doc_date":"2026-12-02","text":"## AI회의 요약 (Seoul Sync)\n- AI회의에서 다국어 하이브리드 검색(FTS5 + ONNX)과 한국어 혼합 토큰 처리 기준을 정리했다.","fm":""}]},{"path":"memory/bank/world.md","tier":"bank","chunks":[{"heading":"Infrastructure","heading_path":"World Facts > Infrastructure","start_line":8,"end_line":11,"doc_date":null,"text":"## Infrastructure\n- Production observability for Northwind Cloud uses 14-day rolling backups and UTC ISO timestamps.\n- Aurora Notes stores all generated indexes strictly under `.mboost/` while keeping source Markdown read-only.","fm":"tags: infrastructure, cloud, conventions | summary: Curated durable world facts for Aurora Notes and Northwind Cloud"}]},{"path":"memory/people/alex-rivera.md","tier":"entity","chunks":[{"heading":"Collaboration Notes","heading_path":"Alex Rivera > Collaboration Notes","start_line":9,"end_line":13,"doc_date":"2026-11-28","text":"## Collaboration Notes\n- Role: Technical documentation lead for Project Beacon.\n- 2026-11-28: Project Beacon documentation review officially closed and signed off.\n- Prefers concise Markdown checklists and asynchronous review comments.","fm":"aliases: Alex, アレックス | tags: docs, beacon | summary: Staff technical writer collaborating on Project Beacon and release docs"}]},{"path":"memory/people/kenji-sato.md","tier":"entity","chunks":[{"heading":"Notes / メモ","heading_path":"Kenji Sato > Notes / メモ","start_line":7,"end_line":11,"doc_date":"2026-12-20","text":"## Notes / メモ\n- Focus: SQLite FTS5 trigram indexing and lightweight local ONNX embedding benchmarks.\n- 2026-11-26: 日本語と英語が混在するノートのチャンク分割ルールを確認済み。\n- Next sync: Q1 roadmap planning before 2026-12-20.","fm":"summary: Backend engineer partnering on bilingual search benchmarks"}]}]
GOLDEN-END */
