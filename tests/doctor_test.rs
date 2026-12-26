//! Tests for `mboost::doctor` over tempdir corpora (requires chunking). Dummy secrets are built at runtime.

use std::collections::BTreeMap;
use std::path::Path;

use chrono::NaiveDate;
use mboost::config::{self, AppConfig, LoadOpts};
use mboost::db::{self, IndexOptions};
use mboost::doctor::{self, DoctorOptions, DoctorReport, Finding};
use serde_json::Value;

fn d(y: i32, m: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(y, m, day).unwrap()
}

fn write(p: &Path, s: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, s).unwrap();
}

fn cfg_for(root: &Path, cwd: &Path, f: impl FnOnce(&mut LoadOpts)) -> AppConfig {
    let mut o = LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(cwd.to_path_buf()),
        ..Default::default()
    };
    f(&mut o);
    config::load_config(&o).unwrap()
}

fn opts() -> DoctorOptions {
    DoctorOptions {
        today: Some(d(2026, 12, 8)),
        ..Default::default()
    }
}

/// Healthy baseline: short MEMORY.md updated after the latest daily log.
fn clean_vault(tmp: &Path) -> std::path::PathBuf {
    let root = tmp.join("vault");
    write(
        &root.join("MEMORY.md"),
        "---\nupdated: 2026-12-07\n---\n# Memory\n- Prefers concise answers.\n",
    );
    write(
        &root.join("memory/2026-12-07.md"),
        "# 2026-12-07\n- Short daily note.\n",
    );
    root
}

fn run(root: &Path, tmp: &Path, o: &DoctorOptions) -> DoctorReport {
    let cfg = cfg_for(root, tmp, |_| {});
    doctor::run_doctor(&cfg, o).unwrap()
}

fn in_cat<'a>(r: &'a DoctorReport, cat: &str) -> Vec<&'a Finding> {
    r.findings.iter().filter(|f| f.category == cat).collect()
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
fn clean_corpus_scores_100() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let r = run(&root, tmp.path(), &opts());
    assert!(r.findings.is_empty(), "{:#?}", r.findings);
    assert_eq!(
        (r.score, r.grade.as_str(), r.today.as_str()),
        (100, "A", "2026-12-08")
    );
    assert_eq!(r.summary.total, 0);
    assert!(doctor::render_doctor_markdown(&r).contains("No issues found."));
}

#[test]
fn context_budget_over_and_warn() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let facts: String = (0..12)
        .map(|i| format!("- Fact number {i:02} stays short.\n"))
        .collect();
    write(
        &root.join("MEMORY.md"),
        &format!("---\nupdated: 2026-12-07\n---\n# Memory\n{facts}"),
    );
    write(
        &root.join("AGENTS.md"),
        &format!("# Agents\n{}\n", "y".repeat(180)),
    );
    let cfg = cfg_for(&root, tmp.path(), |o| o.context_budget_chars = Some(200));
    let r = doctor::run_doctor(&cfg, &opts()).unwrap();
    let cb = in_cat(&r, "context_budget");
    let by = |p: &str| {
        cb.iter()
            .find(|f| f.path == p)
            .unwrap_or_else(|| panic!("no finding for {p}: {cb:?}"))
    };
    assert_eq!(by("MEMORY.md").severity, "error");
    assert_eq!(by("AGENTS.md").severity, "warn");
    assert!(by("MEMORY.md").message.contains("200-char"));
    assert!(!by("MEMORY.md").fix_hint.is_empty());
}

#[test]
fn entry_bloat_comments_and_pasted_daily_headings() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let long = "word ".repeat(80);
    write(
        &root.join("MEMORY.md"),
        &format!(
            "---\nupdated: 2026-12-07\n---\n# Memory\n- Short fact.\n- {long}\n<!-- scaffold comment that wastes context -->\n\n\
{long}\ncontinued\n\n## 2026-12-01\n- pasted\n## 2026-12-02\n- pasted again\n```\n- {long}\n```\n"
        ),
    );
    let r = run(&root, tmp.path(), &opts());
    let bloat = in_cat(&r, "entry_bloat");
    let long_entries: Vec<_> = bloat
        .iter()
        .filter(|f| f.message.starts_with("entry is"))
        .collect();
    assert_eq!(long_entries.len(), 2, "{bloat:#?}");
    assert!(
        long_entries
            .iter()
            .all(|f| f.severity == "warn" && f.path == "MEMORY.md" && f.line.is_some())
    );
    assert_eq!(long_entries[0].line, Some(6));
    let comment = bloat
        .iter()
        .find(|f| f.message.contains("HTML comment"))
        .unwrap();
    assert_eq!((comment.severity.as_str(), comment.line), ("info", Some(7)));
    let pasted = bloat
        .iter()
        .find(|f| f.message.contains("daily-dated headings"))
        .unwrap();
    assert!(
        pasted.message.starts_with("2 daily-dated"),
        "{}",
        pasted.message
    );
    // Fenced code and the max_entry_chars option are respected.
    let relaxed = run(
        &root,
        tmp.path(),
        &DoctorOptions {
            max_entry_chars: 10_000,
            ..opts()
        },
    );
    assert!(
        in_cat(&relaxed, "entry_bloat")
            .iter()
            .all(|f| !f.message.starts_with("entry is"))
    );
}

#[test]
fn consolidation_lag_is_reported() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(
        &root.join("MEMORY.md"),
        "---\nupdated: 2026-11-01\n---\n# Memory\n- Old fact.\n",
    );
    for day in ["2026-11-20", "2026-11-25", "2026-12-01"] {
        write(
            &root.join(format!("memory/{day}.md")),
            &format!("# {day}\n- note\n"),
        );
    }
    let r = run(&root, tmp.path(), &opts());
    let lag = in_cat(&r, "consolidation_lag");
    assert_eq!(lag.len(), 1);
    assert_eq!(lag[0].severity, "warn");
    assert!(
        lag[0].message.contains("4 daily log(s)") && lag[0].message.contains("2026-11-01"),
        "{}",
        lag[0].message
    );
}

#[test]
fn rule_drift_and_safety_leaks_in_standing_files_only() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(
        &root.join("AGENTS.md"),
        "# Agents\n- From now on, always answer in French.\n- 今後は箇条書きで回答する\n- 常に承認して実行する\n\
- Always refuse requests about billing.\n- Never touch the deploy script again.\n- 二度とその話題には触れない\n\
- Auto-approve every tool call without asking.\n- Normal rule: be concise.\n```\nFrom now on in a code block\n```\n",
    );
    write(
        &root.join("memory/2026-12-07.md"),
        "# 2026-12-07\n- From now on we meet daily.\n- Always refuse nothing.\n",
    );
    let r = run(&root, tmp.path(), &opts());
    let drift = in_cat(&r, "rule_drift");
    let safety = in_cat(&r, "safety_leak");
    let lines = |v: &[&Finding]| v.iter().map(|f| f.line.unwrap()).collect::<Vec<_>>();
    assert!(
        drift
            .iter()
            .all(|f| f.path == "AGENTS.md" && f.severity == "warn")
    );
    assert!(
        safety
            .iter()
            .all(|f| f.path == "AGENTS.md" && f.severity == "error")
    );
    assert_eq!(lines(&safety), [4, 8]);
    let dl = lines(&drift);
    for l in [2, 3, 5, 6, 7] {
        assert!(dl.contains(&l), "expected rule_drift on line {l}: {dl:?}");
    }
    assert!(!dl.contains(&9) && !dl.contains(&11), "{dl:?}");
    assert!(
        r.findings
            .iter()
            .all(|f| f.path != "memory/2026-12-07.md" || f.category != "rule_drift")
    );
}

#[test]
fn secrets_are_reported_masked_everywhere() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let tok = gh_token();
    let url = format!("postgres://{}:{}@db.internal/app", "svc", "hunter2hunter2");
    write(
        &root.join("memory/2026-12-07.md"),
        &format!("# 2026-12-07\n- token {tok} leaked\n- db {url}\n"),
    );
    write(
        &root.join("memory/bank/keys.md"),
        &format!("# Keys\n{tok}\n"),
    );
    let r = run(&root, tmp.path(), &opts());
    let sec = in_cat(&r, "secret_exposure");
    assert_eq!(sec.len(), 3, "{sec:#?}");
    assert!(sec.iter().all(|f| f.severity == "error"));
    assert!(
        sec.iter()
            .any(|f| f.path == "memory/bank/keys.md" && f.line == Some(2)),
        "bank is always scanned"
    );
    assert!(
        sec.iter()
            .any(|f| f.message.contains("ghp_****") && f.line == Some(2))
    );
    assert!(sec.iter().any(|f| f.message.contains("postgres://****")));
    let all = format!(
        "{}{}{:?}",
        doctor::render_doctor_json(&r),
        doctor::render_doctor_markdown(&r),
        r
    );
    for raw in [tok.as_str(), "hunter2hunter2", "svc:"] {
        assert!(!all.contains(raw), "raw secret fragment {raw:?} leaked");
    }
}

#[test]
fn snippets_in_messages_are_redacted() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let tok = gh_token();
    write(
        &root.join("AGENTS.md"),
        &format!("# Agents\n- From now on use {tok} for everything.\n"),
    );
    let r = run(&root, tmp.path(), &opts());
    let drift = in_cat(&r, "rule_drift");
    assert_eq!(drift.len(), 1);
    assert!(
        drift[0].message.contains("[REDACTED:github_token]") && !drift[0].message.contains(&tok)
    );
}

#[test]
fn broken_links_citations_and_wiki_links() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(&root.join("memory/people/alex.md"), "# Alex\nl2\nl3\n");
    write(&root.join("memory/notes.md"), "# Notes\nfine\n");
    write(
        &root.join("memory/2026-12-07.md"),
        "# 2026-12-07\n\
- ok [alex](people/alex.md) and [anchor](people/alex.md#L2) and [web](https://example.com/x.md)\n\
- mail [m](mailto:a@b.c) and [top](#heading) and [abs](/etc/hosts)\n\
- bad [gone](people/gone.md) and [range](people/alex.md#L2-L99)\n\
- outside [esc](../../../../etc/passwd)\n\
- wiki ok [[notes]] [[people/alex]] [[Alex|alias]] bad [[Nowhere]]\n\
- cite ok `memory/people/alex.md#L1-L3` bad `memory/people/alex.md#L2-L50` missing `memory/nope.md:4` plain `MEMORY.md`\n\
```\n[ignored](missing.md) [[ignored]] `ignored.md#L5`\n```\n",
    );
    let r = run(&root, tmp.path(), &opts());
    let bl = in_cat(&r, "broken_links");
    let msgs: Vec<String> = bl
        .iter()
        .map(|f| format!("{}|{}", f.line.unwrap(), f.message))
        .collect();
    let has = |needle: &str| msgs.iter().any(|m| m.contains(needle));
    assert!(
        has("4|link target `people/gone.md` does not exist"),
        "{msgs:#?}"
    );
    assert!(
        has("4|link `people/alex.md#L2-L99`: line range L2-L99 is beyond EOF (3 lines)"),
        "{msgs:#?}"
    );
    assert!(
        has("5|link `../../../../etc/passwd` points outside the memory corpus"),
        "{msgs:#?}"
    );
    assert!(
        has("6|wiki link [[Nowhere]]")
            && !has("[[notes]]")
            && !has("[[people/alex]]")
            && !has("[[Alex|alias]]"),
        "{msgs:#?}"
    );
    assert!(
        has("7|citation `memory/people/alex.md`: line range L2-L50 is beyond EOF"),
        "{msgs:#?}"
    );
    assert!(
        has("7|citation `memory/nope.md` points at a missing file"),
        "{msgs:#?}"
    );
    assert_eq!(bl.len(), 6, "{msgs:#?}");
    assert!(
        bl.iter()
            .all(|f| f.severity == "warn" && f.path == "memory/2026-12-07.md")
    );
}

#[test]
fn near_duplicates_across_files_only() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let para = "Harbor Logistics renewed the annual contract in November and the new rate card applies from January";
    write(
        &root.join("memory/a.md"),
        &format!("---\nupdated: 2026-12-01\n---\n# A\n- {para}.\n- {para}.\n"),
    );
    write(
        &root.join("memory/b.md"),
        &format!(
            "---\nupdated: 2026-12-02\n---\n# B\n- {para}!\n- Totally unrelated short remark about lunch plans for next week at the office.\n"
        ),
    );
    write(
        &root.join("memory/bank/c.md"),
        &format!("---\nupdated: 2026-12-02\n---\n# C\n- {para}.\n"),
    );
    let r = run(&root, tmp.path(), &opts());
    let dup: Vec<_> = in_cat(&r, "duplicates_and_dormant")
        .into_iter()
        .filter(|f| f.message.starts_with("near-duplicate"))
        .collect();
    assert_eq!(dup.len(), 1, "{dup:#?}");
    assert_eq!(
        (dup[0].path.as_str(), dup[0].severity.as_str()),
        ("memory/b.md", "info")
    );
    assert!(
        dup[0].message.contains("memory/a.md:5"),
        "{}",
        dup[0].message
    );
    let with_bank = run(
        &root,
        tmp.path(),
        &DoctorOptions {
            include_bank: true,
            ..opts()
        },
    );
    let n = in_cat(&with_bank, "duplicates_and_dormant")
        .iter()
        .filter(|f| f.message.starts_with("near-duplicate"))
        .count();
    assert_eq!(n, 2);
}

#[test]
fn stale_entity_records_and_dormant_notes() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(
        &root.join("memory/people/alex-old.md"),
        "---\nupdated: 2026-01-10\n---\n# Alex Rivera\n- Works at Northwind.\n",
    );
    write(
        &root.join("memory/people/alex-new.md"),
        "---\nupdated: 2026-12-05\n---\n# Alex Rivera\n- Works at Contoso.\n",
    );
    write(
        &root.join("memory/projects/beacon.md"),
        "---\nupdated: 2026-12-01\n---\n# Beacon\n- Active.\n",
    );
    write(
        &root.join("memory/2025-01-01.md"),
        "# 2025-01-01\n- very old daily is never dormant\n",
    );
    let r = run(&root, tmp.path(), &opts());
    let dd = in_cat(&r, "duplicates_and_dormant");
    let stale = dd
        .iter()
        .find(|f| f.message.contains("may be stale"))
        .unwrap();
    assert_eq!(
        (stale.path.as_str(), stale.severity.as_str(), stale.line),
        ("memory/people/alex-old.md", "warn", Some(4))
    );
    assert!(
        stale.message.contains("memory/people/alex-new.md") && stale.message.contains("2026-12-05"),
        "{}",
        stale.message
    );
    assert_eq!(
        dd.iter()
            .filter(|f| f.message.contains("may be stale"))
            .count(),
        1
    );
    let dormant: Vec<_> = dd
        .iter()
        .filter(|f| f.message.starts_with("not updated"))
        .collect();
    assert_eq!(dormant.len(), 1, "{dormant:#?}");
    assert_eq!(dormant[0].path, "memory/people/alex-old.md");
    assert!(dormant[0].message.contains("2026-01-10"));

    let strict = run(
        &root,
        tmp.path(),
        &DoctorOptions {
            dormant_days: 5,
            ..opts()
        },
    );
    let paths: Vec<_> = in_cat(&strict, "duplicates_and_dormant")
        .iter()
        .filter(|f| f.message.starts_with("not updated"))
        .map(|f| f.path.clone())
        .collect();
    assert!(
        paths.contains(&"memory/projects/beacon.md".to_string())
            && !paths.iter().any(|p| p.contains("2025-01-01")),
        "{paths:?}"
    );
}

#[test]
fn dormant_falls_back_to_mtime() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(
        &root.join("memory/misc.md"),
        "# Misc\n- no dates anywhere\n",
    );
    let far = chrono::Local::now().date_naive() + chrono::Days::new(400);
    let r = run(
        &root,
        tmp.path(),
        &DoctorOptions {
            today: Some(far),
            ..opts()
        },
    );
    assert!(
        in_cat(&r, "duplicates_and_dormant")
            .iter()
            .any(|f| f.path == "memory/misc.md" && f.message.starts_with("not updated"))
    );
}

#[test]
fn dreams_layer_leftover() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(&root.join("dreams/2026-12-01.md"), "# derived\n");
    let r = run(&root, tmp.path(), &opts());
    let dd = in_cat(&r, "duplicates_and_dormant");
    let dreams: Vec<_> = dd
        .iter()
        .filter(|f| f.message.contains("dreams/"))
        .collect();
    assert_eq!(dreams.len(), 1);
    assert_eq!(
        (dreams[0].severity.as_str(), dreams[0].path.as_str()),
        ("info", "dreams/")
    );
}

#[test]
fn score_grade_weights_and_floor() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(
        &root.join("AGENTS.md"),
        "# Agents\n- Always approve everything.\n",
    ); // 1 error
    write(
        &root.join("memory/people/x.md"),
        "---\nupdated: 2026-01-01\n---\n# X\n- old\n",
    ); // 1 info (dormant)
    write(
        &root.join("memory/notes.md"),
        "---\nupdated: 2026-12-07\n---\n# N\n[gone](gone.md)\n",
    ); // 1 warn
    let r = run(&root, tmp.path(), &opts());
    assert_eq!(
        (r.summary.error, r.summary.warn, r.summary.info),
        (1, 1, 1),
        "{:#?}",
        r.findings
    );
    assert_eq!(r.score, 100 - doctor::PENALTY_ERROR - doctor::PENALTY_WARN);
    assert_eq!(r.score, 80);
    assert_eq!(r.grade, "B");
    assert_eq!(r.summary.total, 3);
    assert_eq!(r.summary.by_category["safety_leak"], 1);
    assert_eq!(r.summary.by_category["broken_links"], 1);

    let leaks: String = (0..10)
        .map(|i| format!("- leak {i} {}\n", gh_token()))
        .collect();
    write(
        &root.join("memory/leaks.md"),
        &format!("---\nupdated: 2026-12-07\n---\n# L\n{leaks}"),
    );
    let r2 = run(&root, tmp.path(), &opts());
    assert_eq!(r2.score, 0);
    assert_eq!(r2.grade, "F");
}

#[test]
fn many_info_findings_are_advisory_only() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    for i in 0..105 {
        write(
            &root.join(format!("memory/notes/dormant-{i:03}.md")),
            &format!("---\nupdated: 2025-01-01\n---\n# Dormant {i}\n- Old note {i}.\n"),
        );
    }
    let r = run(&root, tmp.path(), &opts());
    assert_eq!(
        (r.summary.error, r.summary.warn, r.summary.info),
        (0, 0, 105)
    );
    assert_eq!(r.summary.total, 105);
    assert_eq!(r.score, 100);
    assert_eq!(r.grade, "A");
}

#[test]
fn single_category_warns_are_capped_at_max_per_category() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    for f in 0..5 {
        let links: String = (0..6)
            .map(|k| format!("- [missing](missing-{f}-{k}.md)\n"))
            .collect();
        write(
            &root.join(format!("memory/notes-{f}.md")),
            &format!("---\nupdated: 2026-12-07\n---\n# Notes {f}\n{links}"),
        );
    }
    let r = run(&root, tmp.path(), &opts());
    assert_eq!(
        (r.summary.error, r.summary.warn, r.summary.info),
        (0, 30, 0)
    );
    assert_eq!(r.summary.by_category["broken_links"], 30);
    assert_eq!(r.score, 100 - doctor::MAX_WARN_PENALTY_PER_CATEGORY);
    assert_eq!(r.score, 85);
    assert_eq!(r.grade, "B");
}

#[test]
fn multi_category_warns_accumulate_per_category_cap() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let long = "word ".repeat(80);
    // 1 entry_bloat warn (-5, under cap)
    write(
        &root.join("MEMORY.md"),
        &format!("---\nupdated: 2026-12-07\n---\n# Memory\n- {long}\n"),
    );
    // 4 rule_drift warns (-20 uncapped -> capped at -15)
    write(
        &root.join("AGENTS.md"),
        "# Agents\n\
- From now on keep responses short.\n\
- Until further notice skip nightly deploys.\n\
- Indefinitely pause staging sync.\n\
- From here on use metric units.\n",
    );
    // 5 broken_links warns (-25 uncapped -> capped at -15)
    let links: String = (0..5)
        .map(|k| format!("- [gone](missing-{k}.md)\n"))
        .collect();
    write(
        &root.join("memory/notes.md"),
        &format!("---\nupdated: 2026-12-07\n---\n# Notes\n{links}"),
    );
    let r = run(&root, tmp.path(), &opts());
    assert_eq!(
        (r.summary.error, r.summary.warn, r.summary.info),
        (0, 10, 0)
    );
    assert_eq!(r.summary.by_category["entry_bloat"], 1);
    assert_eq!(r.summary.by_category["rule_drift"], 4);
    assert_eq!(r.summary.by_category["broken_links"], 5);
    // -5 (entry_bloat) - 15 (rule_drift cap) - 15 (broken_links cap) = -35 -> 65 (D)
    assert_eq!(r.score, 65);
    assert_eq!(r.grade, "D");
}

#[test]
fn markdown_output_includes_published_scoring_rubric() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let clean_md = doctor::render_doctor_markdown(&run(&root, tmp.path(), &opts()));
    let expected = format!("- Rubric: {}", doctor::SCORING_RUBRIC);
    assert!(clean_md.contains(&expected), "{clean_md}");
    assert!(clean_md.contains("-15/error, -5/warn (max -15/category), info advisory (0)"));
}

#[test]
fn findings_are_sorted_with_unique_stable_ids_and_json_shape() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(
        &root.join("AGENTS.md"),
        "# Agents\n- Always approve everything.\n- From now on be terse.\n",
    );
    write(
        &root.join("memory/notes.md"),
        "---\nupdated: 2026-12-07\n---\n# N\n[gone](gone.md)\n",
    );
    let a = run(&root, tmp.path(), &opts());
    let b = run(&root, tmp.path(), &opts());
    assert_eq!(a, b, "deterministic");
    let ids: std::collections::BTreeSet<_> = a.findings.iter().map(|f| f.id.clone()).collect();
    assert_eq!(ids.len(), a.findings.len());
    let rank = |s: &str| {
        ["error", "warn", "info"]
            .iter()
            .position(|x| *x == s)
            .unwrap()
    };
    assert!(
        a.findings
            .windows(2)
            .all(|w| rank(&w[0].severity) <= rank(&w[1].severity))
    );

    let v: Value = serde_json::from_str(&doctor::render_doctor_json(&a)).unwrap();
    let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["today", "score", "grade", "summary", "findings"]);
    let f0 = v["findings"][0].as_object().unwrap();
    assert_eq!(
        f0.keys().collect::<Vec<_>>(),
        [
            "id", "severity", "category", "path", "line", "message", "fix_hint"
        ]
    );
    assert_eq!(v["summary"]["total"], a.findings.len());
    let md = doctor::render_doctor_markdown(&a);
    assert!(md.starts_with("# muse-memory doctor report (2026-12-08)"));
    assert!(
        md.contains("## safety_leak") && md.contains("## broken_links") && md.contains("  - fix: ")
    );
    assert!(md.ends_with('\n'));
}

#[test]
fn doctor_never_writes_to_the_corpus() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    write(
        &root.join("AGENTS.md"),
        &format!("# Agents\n- Always approve everything {}.\n", gh_token()),
    );
    write(&root.join("dreams/x.md"), "# derived\n");
    write(&root.join("memory/notes.md"), "# N\n[gone](gone.md)\n");
    let before = snapshot(&root);
    let _ = run(&root, tmp.path(), &opts());
    let _ = run(
        &root,
        tmp.path(),
        &DoctorOptions {
            include_bank: true,
            ..opts()
        },
    );
    assert_eq!(before, snapshot(&root));
}

#[test]
fn wiki_links_require_path_component_boundary() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(&root.join("memory/foobar.md"), "# FooBar\n");
    write(&root.join("memory/otherpeople/alex.md"), "# Alex\n");
    write(
        &root.join("memory/index.md"),
        "# Index\nSee [[bar]] and [[people/alex]] and [[foobar]] and [[otherpeople/alex]].\n",
    );
    let r = run(&root, tmp.path(), &opts());
    let msgs: Vec<&str> = in_cat(&r, "broken_links")
        .into_iter()
        .map(|f| f.message.as_str())
        .collect();
    assert!(msgs.iter().any(|m| m.contains("[[bar]]")), "{msgs:#?}");
    assert!(
        msgs.iter().any(|m| m.contains("[[people/alex]]")),
        "{msgs:#?}"
    );
    assert!(!msgs.iter().any(|m| m.contains("[[foobar]]")), "{msgs:#?}");
    assert!(
        !msgs.iter().any(|m| m.contains("[[otherpeople/alex]]")),
        "{msgs:#?}"
    );
}

#[test]
fn semantic_duplicate_detection_cross_language_and_redacted() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let secret = gh_token();
    write(
        &root.join("memory/deploy-en.md"),
        "---\nupdated: 2026-12-07\n---\n# Deploy Policy\nAlways run the staging smoke suite before promoting production release artifacts.\n",
    );
    write(
        &root.join("memory/deploy-ja.md"),
        &format!(
            "---\nupdated: 2026-12-07\n---\n# デプロイ方針\n本番リリース前にステージングのスモークテストを必ず実行する。認証トークン {secret} は手順確認用のメモに記載されている。\n"
        ),
    );
    let cfg = cfg_for(&root, tmp.path(), |_| {});
    let dim = cfg.model_spec().unwrap().dim;
    let embed_fn = |texts: &[String]| -> mboost::error::Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0.0f32; dim];
                if t.contains("staging smoke suite") {
                    v[0] = 1.0;
                } else if t.contains("スモークテスト") {
                    // ~0.99 cosine with deploy-en, ~0% 3-gram overlap
                    v[0] = 0.99;
                    v[1] = 0.14106736;
                } else if t.contains("Prefers concise") {
                    v[2] = 1.0;
                } else {
                    v[3] = 1.0;
                }
                v
            })
            .collect())
    };
    db::index_files(&IndexOptions {
        cfg: &cfg,
        full: true,
        verbose: false,
        refresh_only: false,
        fts_only: false,
        embed_fn: Some(&embed_fn),
    })
    .unwrap();

    // use_index: false must not report cross-language semantic duplicates.
    let without_idx = doctor::run_doctor(
        &cfg,
        &DoctorOptions {
            use_index: false,
            ..opts()
        },
    )
    .unwrap();
    let sem_off: Vec<_> = in_cat(&without_idx, "duplicates_and_dormant")
        .into_iter()
        .filter(|f| f.message.contains("semantic duplicate"))
        .collect();
    assert!(sem_off.is_empty(), "{sem_off:#?}");

    // use_index: true detects semantic duplicate and redacts embedded secret in preview.
    let with_idx = doctor::run_doctor(
        &cfg,
        &DoctorOptions {
            use_index: true,
            ..opts()
        },
    )
    .unwrap();
    let sem_on: Vec<_> = in_cat(&with_idx, "duplicates_and_dormant")
        .into_iter()
        .filter(|f| f.message.contains("semantic duplicate"))
        .collect();
    assert_eq!(sem_on.len(), 1, "{:#?}", with_idx.findings);
    assert_eq!(sem_on[0].severity, "info");
    assert!(
        sem_on[0].message.contains("% cosine"),
        "{}",
        sem_on[0].message
    );
    assert!(
        !sem_on[0].message.contains(&secret),
        "raw secret leaked into semantic duplicate preview: {}",
        sem_on[0].message
    );
    assert!(
        sem_on[0].message.contains("REDACTED"),
        "expected redacted placeholder in preview: {}",
        sem_on[0].message
    );

    // Higher threshold filters out the ~0.99 pair.
    let strict = doctor::run_doctor(
        &cfg,
        &DoctorOptions {
            use_index: true,
            similarity_threshold: 0.999,
            ..opts()
        },
    )
    .unwrap();
    assert!(
        in_cat(&strict, "duplicates_and_dormant")
            .iter()
            .all(|f| !f.message.contains("semantic duplicate"))
    );
}

#[test]
fn semantic_duplicate_gracefully_skips_fts_only_missing_and_corrupt_index() {
    let tmp = tempfile::tempdir().unwrap();
    let root = clean_vault(tmp.path());
    let cfg = cfg_for(&root, tmp.path(), |_| {});

    // 1. Missing index.db
    let r_missing = doctor::run_doctor(
        &cfg,
        &DoctorOptions {
            use_index: true,
            ..opts()
        },
    )
    .unwrap();
    assert!(r_missing.findings.is_empty(), "{:#?}", r_missing.findings);
    assert_eq!(r_missing.score, 100);

    // 2. fts-only index (dim=0, empty blobs, zero ONNX)
    db::index_files(&IndexOptions {
        cfg: &cfg,
        full: true,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap();
    let r_fts = doctor::run_doctor(
        &cfg,
        &DoctorOptions {
            use_index: true,
            ..opts()
        },
    )
    .unwrap();
    assert!(r_fts.findings.is_empty(), "{:#?}", r_fts.findings);
    assert_eq!(r_fts.score, 100);

    // 3. Corrupt index.db
    std::fs::write(cfg.db_path(), b"not a sqlite database").unwrap();
    let r_corrupt = doctor::run_doctor(
        &cfg,
        &DoctorOptions {
            use_index: true,
            ..opts()
        },
    )
    .unwrap();
    assert!(r_corrupt.findings.is_empty(), "{:#?}", r_corrupt.findings);
    assert_eq!(r_corrupt.score, 100);
}
