//! Port of Python `tests/test_lint_and_ack.py` (requires chunking: uses real corpus parsing).

use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use mboost::ack::{self, AddAckOpts};
use mboost::config::{self, AppConfig, LoadOpts};
use mboost::error::Error;
use mboost::lint::{self, LintData, LintOptions};
use serde_json::Value;
use sha2::{Digest, Sha256};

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

fn lint_files<'a>(
    files: &'a [PathBuf],
    root: &'a Path,
    today: NaiveDate,
    f: impl FnOnce(&mut LintOptions<'a>),
) -> LintData {
    let mut o = LintOptions {
        files: Some(files),
        root: Some(root),
        today: Some(today),
        ..Default::default()
    };
    f(&mut o);
    lint::collect_lint(&o).unwrap()
}

fn kinds(data: &LintData) -> Vec<&str> {
    data.candidates.iter().map(|c| c.kind.as_str()).collect()
}

fn count_kind(data: &LintData, k: &str) -> usize {
    data.candidates.iter().filter(|c| c.kind == k).count()
}

#[test]
fn conventions_default_three_categories_and_no_dropped_open() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let f = root.join("memory/2026-12-06.md");
    write(
        &f,
        "# Aurora Daily Log\n\
- ⏳ OPEN (due: 2026-12-05) Overdue quarterly report\n\
- ⏳ OPEN (期限: 2026-12-08) 本日期限の資料提出\n\
- ⏳ OPEN（期限：2026-12-11 13:00）時刻併記の未到来タスク\n\
- ⏳ OPEN（期限：2026年12月15日）和暦表記の未到来タスク\n\
- ⏳ OPEN（期限：未定）2026-12-02 の会議で起票した無期限タスク\n\
- ⏳ OPEN (due: TBD) Logged on 2026-12-06 without a fixed due date\n\
## ⏳ OPEN — Standalone milestone heading without date\n\
- ✅ DONE (2026-12-05) Completed Project Beacon milestone\n\
- 2026-11-20: Waiting on Harbor Logistics quote (no marker)\n\
- Currently unconfirmed sandbox alert setting (2026-10-01)\n",
    );
    let data = lint_files(&[f], &root, d(2026, 12, 8), |_| {});
    assert_eq!(data.mode, "conventions");
    assert!(data.stale.is_empty());
    let overdue: Vec<_> = data
        .candidates
        .iter()
        .filter(|c| c.kind == "open_overdue")
        .collect();
    assert_eq!(overdue.len(), 1);
    assert_eq!(overdue[0].priority, Some(0));
    assert_eq!(count_kind(&data, "open_today"), 1);
    let nodl: Vec<_> = data
        .candidates
        .iter()
        .filter(|c| c.kind == "open_no_deadline")
        .collect();
    assert_eq!(nodl.len(), 3);
    assert!(
        nodl.iter()
            .all(|c| c.priority == Some(1) && c.date.is_none())
    );
    assert_eq!(data.upcoming_open.len(), 2);
    assert!(!kinds(&data).iter().any(|k| k.starts_with("heuristic_")));

    let full: Value =
        serde_json::from_str(&lint::render_lint_json(&data, false, false).unwrap()).unwrap();
    assert_eq!(full["mode"], "conventions");
    assert_eq!(full["summary"]["open_overdue_or_today"], 2);
    assert_eq!(full["summary"]["open_no_deadline"], 3);
    assert_eq!(full["summary"]["upcoming_open_count"], 2);
    assert_eq!(full["items"].as_array().unwrap().len(), 5);
    for it in full["items"].as_array().unwrap() {
        for k in [
            "ack_id", "path", "line", "date", "doc_date", "kind", "priority", "heading", "why",
            "text",
        ] {
            assert!(it.get(k).is_some(), "missing {k}");
        }
    }
    let keys: Vec<&String> = full.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        [
            "today",
            "mode",
            "only_action",
            "only_open",
            "summary",
            "items",
            "upcoming_open",
            "stale"
        ]
    );

    let act: Value =
        serde_json::from_str(&lint::render_lint_json(&data, true, false).unwrap()).unwrap();
    assert_eq!(act["items"].as_array().unwrap().len(), 2);
    assert!(act.get("upcoming_open").is_none() && act.get("stale").is_none());
}

#[test]
fn bilingual_heuristics_opt_in_negated_completion_and_only_open() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let f = root.join("memory/2026-10-01.md");
    write(
        &f,
        "# Archive Log\n\
- ⏳ OPEN (due: 2026-12-01) Convention task\n\
- 2026-10-10 までに提出予定（未完了）\n\
- 2026-10-10 の件は送信済みで完了しました。\n\
- 2026-10-10 の件はまだ送信していないので未確認\n\
- 2026-10-12: Northwind audit report is not yet completed (pending review)\n\
- 2026-10-12: Harbor invoice was submitted and closed.\n\
- 2026-10-13: Beacon checklist NOT DONE yet (waiting on Alex Rivera)\n\
- 現在まだ確認待ちのまま\n\
- Still unconfirmed whether backup retention is 14 days.\n",
    );
    let today = d(2026, 12, 8);
    let h = lint_files(std::slice::from_ref(&f), &root, today, |o| {
        o.heuristics = true
    });
    assert_eq!(h.mode, "heuristics");
    let texts: Vec<&str> = h.candidates.iter().map(|c| c.text.as_str()).collect();
    let ks = kinds(&h);
    assert!(
        ks.contains(&"open_overdue")
            && ks.contains(&"heuristic_deadline")
            && ks.contains(&"heuristic_pending")
    );
    assert!(texts.iter().any(|t| t.contains("送信していない")));
    assert!(texts.iter().any(|t| t.contains("not yet completed")));
    assert!(texts.iter().any(|t| t.contains("NOT DONE")));
    assert!(!texts.iter().any(|t| t.contains("完了しました")));
    assert!(!texts.iter().any(|t| t.contains("submitted and closed")));
    assert_eq!(h.stale.len(), 2);

    let oo = lint_files(&[f], &root, today, |o| {
        o.heuristics = true;
        o.only_open = true;
    });
    assert_eq!(oo.mode, "conventions");
    assert_eq!(kinds(&oo), ["open_overdue"]);
    assert!(oo.stale.is_empty());
}

#[test]
fn markdown_variants_and_english_report_rendering() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let f = root.join("memory/2026-12-08.md");
    write(
        &f,
        "# Real Heading\n```md\n# Fake Fence Heading\n```\n\
- [ ] **⏳ OPEN** (deadline: 2026-12-01) Bold checkbox task\n\
1. ⏳ OPEN (due: 2026-12-08) Numbered due-today task\n\
- ✔ DONE Checked off item\n\
- Beacon release DONE\n",
    );
    let data = lint_files(&[f], &root, d(2026, 12, 8), |_| {});
    assert_eq!(data.candidates.len(), 2);
    assert!(
        data.candidates
            .iter()
            .all(|c| c.heading_path == "Real Heading")
    );
    let md = lint::render_lint_report(&data, false, false);
    assert!(md.contains("# muse-memory lint report (2026-12-08 / mode=conventions)"));
    assert!(md.contains("## 1. ⏳ OPEN — Overdue / Due Today"));
    assert!(md.contains("Bold checkbox task"));
    assert!(md.ends_with('\n') && !md.ends_with("\n\n"));
    assert!(!lint::render_lint_report(&data, true, false).contains("## 2. ⏳ OPEN — No Deadline"));
}

#[test]
fn ack_v2_key_compatibility_empty_until_duplicates_and_expiry() {
    let payload = "v2\0memory/2026-12-08.md\0H1 > H2\x002\0- ⏳ OPEN task";
    let digest = Sha256::digest(payload.as_bytes());
    let expected: String = digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()[..16]
        .to_string();
    assert_eq!(
        ack::ack_key(
            "memory/./2026-12-08.md",
            "  - ⏳ OPEN task  ",
            Some("H1 > H2"),
            2
        )
        .unwrap(),
        expected
    );
    assert!(matches!(
        ack::ack_key("a", "b", None, 0),
        Err(Error::Invalid(_))
    ));

    for bad in ["", "   "] {
        assert!(
            ack::parse_until_date(Some(bad))
                .unwrap_err()
                .to_string()
                .contains("cannot be empty")
        );
    }
    assert_eq!(ack::parse_until_date(None).unwrap(), None);
    assert_eq!(
        ack::parse_until_date(Some("2026-12-31"))
            .unwrap()
            .as_deref(),
        Some("2026-12-31")
    );
    assert!(ack::parse_until_date(Some("12/31/2026")).is_err());

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let f = root.join("memory/2026-12-08.md");
    write(
        &f,
        "---\ndate: 2026-12-08\n---\n# Sprint\n\
- ⏳ OPEN (due: 2026-12-01) Duplicate review item\n\
- ⏳ OPEN (due: 2026-12-01) Duplicate review item\n\
- ⏳ OPEN (due: 2026-12-20) Upcoming roadmap item\n",
    );
    let ack_file = tmp.path().join("lint-ack.json");
    let today = d(2026, 12, 8);

    let e = ack::resolve_line_ack(&root, "memory/2026-12-08.md", 2).unwrap_err();
    assert!(e.to_string().contains("frontmatter"), "{e}");
    let dup = "- ⏳ OPEN (due: 2026-12-01) Duplicate review item";
    let e =
        ack::resolve_text_ack(&root, "memory/2026-12-08.md", dup, None, None, true).unwrap_err();
    assert!(e.to_string().contains("Multiple lines match"), "{e}");
    let r2 =
        ack::resolve_text_ack(&root, "memory/2026-12-08.md", dup, None, Some(2), true).unwrap();
    assert_eq!(
        (r2.occurrence, r2.heading_path.as_deref()),
        (2, Some("Sprint"))
    );

    ack::add_ack(
        &ack_file,
        &r2.id,
        &AddAckOpts {
            reason: "Deferred",
            until: Some("2026-12-08"),
            path: &r2.path,
            text: &r2.text,
            heading_path: r2.heading_path.as_deref().unwrap(),
            occurrence: Some(r2.occurrence),
            today: Some(today),
        },
    )
    .unwrap();
    let fut = ack::resolve_line_ack(&root, "memory/2026-12-08.md", 7).unwrap();
    ack::add_ack(
        &ack_file,
        &fut.id,
        &AddAckOpts {
            reason: "Expired snooze",
            until: Some("2026-12-07"),
            path: &r2.path,
            text: "future",
            today: Some(today),
            ..Default::default()
        },
    )
    .unwrap();

    let data = lint_files(&[f], &root, today, |o| o.ack_file = Some(&ack_file));
    assert_eq!(data.acked_count, 1);
    assert_eq!(data.candidates.len(), 1);
    assert_eq!(data.upcoming_open.len(), 1);
    assert_eq!(data.acked_candidates.len(), 1);
    assert_eq!(
        data.acked_candidates[0].ack.as_ref().unwrap().reason,
        "Deferred"
    );

    assert_eq!(ack::prune_expired_acks(&ack_file, Some(today)).unwrap(), 1);
    assert!(ack::remove_ack(&ack_file, &r2.id).unwrap().is_some());
    assert!(ack::remove_ack(&ack_file, "nope").unwrap().is_none());

    let sym = tmp.path().join("sym-ack.json");
    std::os::unix::fs::symlink(tmp.path().join("target.json"), &sym).unwrap();
    let e = ack::add_ack(
        &sym,
        "deadbeef",
        &AddAckOpts {
            reason: "x",
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(e, Error::AckLoad(_)) && e.to_string().contains("Symlinks"),
        "{e}"
    );
}

#[test]
fn ack_store_format_and_entry_fields() {
    let tmp = tempfile::tempdir().unwrap();
    let ack_file = tmp.path().join("sub/lint-ack.json");
    ack::add_ack(
        &ack_file,
        "b-id",
        &AddAckOpts {
            reason: " r ",
            path: "memory/./x.md",
            text: " t ",
            heading_path: "H",
            occurrence: Some(3),
            until: Some("2026-12-31"),
            today: Some(d(2026, 1, 2)),
        },
    )
    .unwrap();
    ack::add_ack(
        &ack_file,
        "a-id",
        &AddAckOpts {
            reason: "plain",
            occurrence: Some(1),
            today: Some(d(2026, 1, 2)),
            ..Default::default()
        },
    )
    .unwrap();
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(&ack_file).unwrap()).unwrap();
    assert_eq!(raw["version"], 1);
    let keys: Vec<&String> = raw["entries"].as_object().unwrap().keys().collect();
    assert_eq!(keys, ["a-id", "b-id"]);
    let a = raw["entries"]["a-id"].as_object().unwrap();
    assert_eq!(
        a.keys().collect::<Vec<_>>(),
        ["id", "path", "text", "reason", "until", "created_at"]
    );
    assert!(a["until"].is_null());
    let b = &raw["entries"]["b-id"];
    assert_eq!(b["path"], "memory/x.md");
    assert_eq!(b["text"], "t");
    assert_eq!(b["reason"], "r");
    assert_eq!(b["heading_path"], "H");
    assert_eq!(b["occurrence"], 3);
    assert_eq!(b["created_at"], "2026-01-02");
    assert!(std::fs::read_to_string(&ack_file).unwrap().ends_with("}\n"));

    assert!(
        ack::add_ack(
            &ack_file,
            " ",
            &AddAckOpts {
                reason: "x",
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(
        ack::add_ack(
            &ack_file,
            "id",
            &AddAckOpts {
                reason: " ",
                ..Default::default()
            }
        )
        .is_err()
    );

    // is_ack_active: until is inclusive, invalid date inactive, empty/None active
    let load = ack::load_acks(&ack_file, true).unwrap();
    let e = &load["b-id"];
    assert!(ack::is_ack_active(e, d(2026, 12, 31)) && !ack::is_ack_active(e, d(2027, 1, 1)));
    let mut bad = e.clone();
    bad.until = Some("not-a-date".into());
    assert!(!ack::is_ack_active(&bad, d(2020, 1, 1)));
    bad.until = Some(String::new());
    assert!(ack::is_ack_active(&bad, d(2099, 1, 1)));
}

#[test]
fn ack_corrupt_json_leaf_heading_and_concurrency() {
    let tmp = tempfile::tempdir().unwrap();
    let bad = tmp.path().join("bad-ack.json");
    std::fs::write(&bad, "{not valid json").unwrap();
    assert!(ack::load_acks(&bad, false).unwrap().is_empty());
    assert!(matches!(ack::load_acks(&bad, true), Err(Error::AckLoad(_))));
    std::fs::write(&bad, "[1,2]").unwrap();
    assert!(matches!(ack::load_acks(&bad, true), Err(Error::AckLoad(_))));
    std::fs::write(&bad, r#"{"entries":{"x":5}}"#).unwrap();
    assert!(ack::load_acks(&bad, false).unwrap().is_empty());
    assert!(matches!(ack::load_acks(&bad, true), Err(Error::AckLoad(_))));
    // Legacy flat layout (no "entries" wrapper) is accepted.
    std::fs::write(&bad, r#"{"abc":{"reason":"r","until":null}}"#).unwrap();
    assert_eq!(ack::load_acks(&bad, true).unwrap()["abc"].id, "abc");

    let root = tmp.path().join("vault");
    write(
        &root.join("memory/2026-12-08.md"),
        "# Parent\n## ChildA\n- item\n## ChildB\n- item\n",
    );
    let r = ack::resolve_text_ack(
        &root,
        "memory/2026-12-08.md",
        "- item",
        Some("ChildB"),
        None,
        true,
    )
    .unwrap();
    assert_eq!(
        (r.heading_path.as_deref(), r.occurrence, r.id.len()),
        (Some("Parent > ChildB"), 1, 16)
    );

    let gone =
        ack::resolve_text_ack(&root, "memory/deleted.md", "- old", None, None, false).unwrap();
    assert_eq!(gone.id.len(), 16);
    assert!(matches!(
        ack::resolve_text_ack(&root, "memory/deleted.md", "- old", None, None, true),
        Err(Error::NotFound(_))
    ));
    assert!(ack::resolve_line_ack(&root, "memory/2026-12-08.md", 999).is_err());
    assert!(ack::resolve_line_ack(&root, "memory/2026-12-08.md", 0).is_err());

    let ack_file = tmp.path().join("concurrent-ack.json");
    let handles: Vec<_> = (0..12)
        .map(|i| {
            let f = ack_file.clone();
            std::thread::spawn(move || {
                ack::add_ack(
                    &f,
                    &format!("id{i:04}"),
                    &AddAckOpts {
                        reason: "r",
                        ..Default::default()
                    },
                )
                .unwrap();
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(ack::load_acks(&ack_file, true).unwrap().len(), 12);
}

#[test]
fn lint_with_app_config_acks_and_heuristics_only_action_report() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(
        &root.join("memory/2026-10-01.md"),
        "# Sprint\n\
- ⏳ OPEN (due: 2026-11-01) Overdue item\n\
- ⏳ OPEN (due: 2026-12-20) Upcoming item\n\
- 2026-10-05: Waiting on Harbor Logistics confirmation\n\
- Still unconfirmed backup schedule.\n",
    );
    let cfg = cfg_for(&root, tmp.path(), |_| {});
    let today = d(2026, 12, 8);
    let r = ack::resolve_line_ack(&cfg.root, "memory/2026-10-01.md", 2).unwrap();
    ack::add_ack(
        &cfg.lint_ack_file(),
        &r.id,
        &AddAckOpts {
            reason: "Reviewed",
            path: &r.path,
            text: &r.text,
            heading_path: r.heading_path.as_deref().unwrap(),
            occurrence: Some(r.occurrence),
            today: Some(today),
            until: None,
        },
    )
    .unwrap();

    let acked = lint::collect_lint(&LintOptions {
        cfg: Some(&cfg),
        today: Some(today),
        heuristics: true,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(acked.acked_count, 1);
    let md = lint::render_lint_report(&acked, true, false);
    assert!(md.contains("## 2. Heuristic Candidates"));
    assert!(!md.contains("## 3. ⏳ OPEN — Upcoming"));
    assert!(!md.contains("## 5. Stale Candidates"));
    assert!(
        md.contains("- Suppressed by lint-ack: 1")
            || lint::render_lint_report(&acked, false, false)
                .contains("- Suppressed by lint-ack: 1")
    );

    let no_ack = lint::collect_lint(&LintOptions {
        cfg: Some(&cfg),
        today: Some(today),
        no_ack: true,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(no_ack.acked_count, 0);
    assert_eq!(no_ack.candidates.len(), 1);
}

#[test]
fn today_date_min_and_30d_stale_boundary() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let f = root.join("memory/0001-01-01.md");
    write(
        &f,
        "# Early\n- ⏳ OPEN (due: 0001-01-05) Early milestone\n- Still unconfirmed earliest status.\n",
    );
    let files = [f];
    let conv = lint_files(&files, &root, d(1, 1, 1), |_| {});
    assert_eq!(conv.upcoming_open.len(), 1);
    assert!(conv.stale.is_empty());
    assert!(
        lint_files(&files, &root, d(1, 1, 1), |o| o.heuristics = true)
            .stale
            .is_empty()
    );
    assert!(
        lint_files(&files, &root, d(1, 1, 30), |o| o.heuristics = true)
            .stale
            .is_empty()
    );
    assert_eq!(
        lint_files(&files, &root, d(1, 1, 31), |o| o.heuristics = true)
            .stale
            .len(),
        1
    );
}

#[test]
fn bank_exclusion_and_muse_health_diagnostics() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    write(
        &root.join("MEMORY.md"),
        &format!(
            "# Memory\n- Updated 2026-11-01\n- ⏳ OPEN (due: 2026-12-01) Root task\n{}\n",
            "x".repeat(6200)
        ),
    );
    write(
        &root.join("AGENTS.md"),
        &format!("# Agents\n{}\n", "y".repeat(5200)),
    );
    write(
        &root.join("memory/bank/world.md"),
        "# World\n- ⏳ OPEN (due: 2026-11-10) Duplicate bank open item\n",
    );
    for day in ["2026-11-20", "2026-11-25", "2026-12-01"] {
        write(
            &root.join(format!("memory/{day}.md")),
            &format!("# {day}\n- Daily note.\n"),
        );
    }
    let cfg = cfg_for(&root, tmp.path(), |_| {});
    let today = d(2026, 12, 8);

    let def = lint::collect_lint(&LintOptions {
        cfg: Some(&cfg),
        today: Some(today),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(def.candidates.len(), 1);
    assert_eq!(def.candidates[0].path, "MEMORY.md");

    write(
        &root.join("memory/archive/old.md"),
        "# Old\n- ⏳ OPEN (due: 2026-11-01) Archived item\n",
    );
    let cfg_excl = cfg_for(&root, tmp.path(), |o| {
        o.lint_excluded_dirs = Some(vec!["bank".into(), "archive".into()])
    });
    let paths = |data: &LintData| -> std::collections::BTreeSet<String> {
        data.candidates.iter().map(|c| c.path.clone()).collect()
    };
    let excl_def = lint::collect_lint(&LintOptions {
        cfg: Some(&cfg_excl),
        today: Some(today),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(paths(&excl_def), ["MEMORY.md".to_string()].into());
    let inc = lint::collect_lint(&LintOptions {
        cfg: Some(&cfg_excl),
        today: Some(today),
        include_bank: true,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        paths(&inc),
        ["MEMORY.md".to_string(), "memory/bank/world.md".to_string()].into()
    );

    let health = def.health.as_ref().unwrap();
    let by_path = |p: &str| health.context_files.iter().find(|r| r.path == p).unwrap();
    assert_eq!(by_path("MEMORY.md").status, "over_budget");
    assert_eq!(by_path("AGENTS.md").status, "warn");
    assert_eq!(health.consolidation.status, "lagging");
    assert!(health.consolidation.lagging);
    assert_eq!(health.consolidation.daily_since_curated, 3);
    assert_eq!(health.consolidation.lag_days, 37);
    assert!(
        health
            .warnings
            .iter()
            .any(|w| w.contains("context-budget: MEMORY.md"))
    );
    assert!(
        health
            .warnings
            .iter()
            .any(|w| w.contains("consolidation-lag:"))
    );

    assert!(lint::render_lint_report(&def, false, false).contains("## Health Warnings"));
    let full: Value =
        serde_json::from_str(&lint::render_lint_json(&def, false, false).unwrap()).unwrap();
    assert!(full.get("health").is_some());
    assert_eq!(full["health"]["consolidation"]["lag_days"], 37);
    assert!(full["health"]["context_files"][0]["ratio"].is_f64());
    let act: Value =
        serde_json::from_str(&lint::render_lint_json(&def, true, false).unwrap()).unwrap();
    assert!(act.get("health").is_none());

    // Exact integer 85% threshold and a missing curated baseline.
    let root2 = tmp.path().join("vault_no_base");
    write(&root2.join("AGENTS.md"), "12345");
    for day in ["2026-12-01", "2026-12-02", "2026-12-03"] {
        write(
            &root2.join(format!("memory/{day}.md")),
            &format!("# {day}\n- note\n"),
        );
    }
    let cfg2 = cfg_for(&root2, tmp.path(), |o| o.context_budget_chars = Some(6));
    let h2 = lint::collect_health(&cfg2, Some(d(2026, 12, 10)), None).unwrap();
    assert_eq!(h2.context_files[0].status, "ok");
    assert_eq!(h2.consolidation.status, "no_curated_baseline");
    assert!(
        h2.warnings
            .iter()
            .any(|w| w.contains("no MEMORY.md/bank baseline"))
    );

    // Frontmatter `updated` beats older `date`; a custom memory_dir bank counts as curated.
    let root3 = tmp.path().join("vault_updated");
    write(
        &root3.join("MEMORY.md"),
        "---\ndate: 2026-01-01\nupdated: 2026-12-16\n---\n# Long-Term\nConsolidated.\n",
    );
    write(
        &root3.join("notes/bank/world.md"),
        "# World\nStable fact.\n",
    );
    for day in ["2026-12-10", "2026-12-12", "2026-12-15"] {
        write(
            &root3.join(format!("notes/{day}.md")),
            &format!("# {day}\n- Log\n"),
        );
    }
    let cfg3 = cfg_for(&root3, tmp.path(), |o| {
        o.memory_dir = Some(root3.join("notes").to_string_lossy().into_owned())
    });
    let h3 = lint::collect_health(&cfg3, Some(d(2026, 12, 16)), None).unwrap();
    assert_eq!(h3.consolidation.curated_files, 2);
    assert_eq!(
        h3.consolidation.latest_curated_date.as_deref(),
        Some("2026-12-16")
    );
    assert_eq!(h3.consolidation.status, "ok");
    assert!(!h3.consolidation.lagging);
}

#[test]
fn collect_lint_requires_cfg_or_files() {
    assert!(matches!(
        lint::collect_lint(&LintOptions::default()),
        Err(Error::Invalid(_))
    ));
}
