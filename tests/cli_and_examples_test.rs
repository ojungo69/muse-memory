//! End-to-end offline tests for the compiled `mboost` and `muse-memory` binaries,
//! `examples/corpus`, `--out` read-only corpus guard (standard + flat layouts),
//! `doctor`, `init`, `connect`, `bench`, default-on redaction, and error exit codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use mboost::cli::safe_write_output;
use mboost::config::{self, AppConfig, LoadOpts};
use mboost::db::{self, IndexOptions};
use mboost::embeddings;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let ty = entry.file_type().unwrap();
        let target = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &target);
        } else if ty.is_file() {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn fake_embed_384(texts: &[String]) -> mboost::error::Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(texts.len());
    for t in texts {
        let digest = Sha256::digest(t.as_bytes());
        let mut v = vec![0.0f32; 384];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = (digest[i % digest.len()] as f32 - 128.0) / 128.0;
        }
        out.push(embeddings::normalize_vector(&v));
    }
    Ok(out)
}

fn plant_model_cache_stub(cfg: &AppConfig) {
    let spec = cfg.model_spec().unwrap();
    let (mdir, onnx_p, tok_p) = embeddings::model_cache_paths(&spec, cfg);
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::write(&onnx_p, b"onnx-stub").unwrap();
    std::fs::write(&tok_p, "{}").unwrap();
}

fn run_mboost(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mboost"))
        .args(args)
        .env_remove("MBOOST_ROOT")
        .env_remove("MBOOST_MODEL")
        .env_remove("MBOOST_CONFIG")
        .env_remove("MBOOST_DATA_DIR")
        .env_remove("MBOOST_MEMORY_DIR")
        .env_remove("MBOOST_MEMORY_FILE")
        .output()
        .unwrap()
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8(out.stderr.clone()).unwrap()
}

fn runtime_dummy_github_token() -> String {
    format!("{}_{}", "ghp", "z9Y8x7W6v5U4t3S2r1Q0p9O8n7M6l5K4j3I2")
}

#[test]
fn out_guard_standard_and_flat_layouts() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("std");
    let mem_dir = root.join("memory");
    std::fs::create_dir_all(&mem_dir).unwrap();
    let mem_file = root.join("MEMORY.md");
    std::fs::write(&mem_file, "ORIGINAL MEMORY").unwrap();
    let existing_note = mem_dir.join("2026-11-25.md");
    std::fs::write(&existing_note, "ORIGINAL NOTE").unwrap();
    let cfg_std = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();

    // 1) Direct MEMORY.md and standing context files rejected
    let err = safe_write_output(&mem_file, "CLOBBER", &cfg_std)
        .unwrap_err()
        .to_string();
    assert!(err.contains("read-only memory file"), "got: {err}");
    assert_eq!(
        std::fs::read_to_string(&mem_file).unwrap(),
        "ORIGINAL MEMORY"
    );
    for ctx_name in ["AGENTS.md", "USER.md", "SOUL.md"] {
        let e = safe_write_output(&root.join(ctx_name), "CLOBBER", &cfg_std)
            .unwrap_err()
            .to_string();
        assert!(e.contains("read-only context file"), "got: {e}");
    }

    // 2) Existing note inside memory/ rejected
    let err = safe_write_output(&existing_note, "CLOBBER", &cfg_std)
        .unwrap_err()
        .to_string();
    assert!(err.contains("read-only memory directory"), "got: {err}");
    assert_eq!(
        std::fs::read_to_string(&existing_note).unwrap(),
        "ORIGINAL NOTE"
    );

    // 3) New nested file inside memory/ rejected without creating parent dir
    let nested = mem_dir.join("sub/report.md");
    let err = safe_write_output(&nested, "CLOBBER", &cfg_std)
        .unwrap_err()
        .to_string();
    assert!(err.contains("read-only memory directory"));
    assert!(!nested.parent().unwrap().exists());

    // 4-6) Symlinks rejected
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym_file = tmp.path().join("link-to-mem.md");
        symlink(&mem_file, &sym_file).unwrap();
        assert!(
            safe_write_output(&sym_file, "CLOBBER", &cfg_std)
                .unwrap_err()
                .to_string()
                .contains("symlink")
        );
        assert_eq!(
            std::fs::read_to_string(&mem_file).unwrap(),
            "ORIGINAL MEMORY"
        );

        let sym_dir = tmp.path().join("alias-mem");
        symlink(&mem_dir, &sym_dir).unwrap();
        assert!(
            safe_write_output(&sym_dir.join("sneaky.md"), "CLOBBER", &cfg_std)
                .unwrap_err()
                .to_string()
                .contains("read-only memory directory")
        );
        assert!(!mem_dir.join("sneaky.md").exists());

        let safe_sym = tmp.path().join("safe-link.md");
        symlink(tmp.path().join("safe.md"), &safe_sym).unwrap();
        assert!(
            safe_write_output(&safe_sym, "DATA", &cfg_std)
                .unwrap_err()
                .to_string()
                .contains("symlink")
        );
    }

    // 7) Directory target rejected
    let out_dir = tmp.path().join("existing-dir");
    std::fs::create_dir_all(&out_dir).unwrap();
    assert!(
        safe_write_output(&out_dir, "DATA", &cfg_std)
            .unwrap_err()
            .to_string()
            .contains("directory")
    );

    // 8) Normal path outside corpus succeeds atomically
    let out_ok = tmp.path().join("reports/lint.md");
    safe_write_output(&out_ok, "OK REPORT", &cfg_std).unwrap();
    assert_eq!(std::fs::read_to_string(&out_ok).unwrap(), "OK REPORT");

    // --- Flat layout: memory_dir == root ---
    let flat = tmp.path().join("flat");
    std::fs::create_dir_all(&flat).unwrap();
    std::fs::write(flat.join("MEMORY.md"), "FLAT MEMORY").unwrap();
    std::fs::write(flat.join("notes.md"), "# Notes\n").unwrap();
    let cfg_flat = config::load_config(&LoadOpts {
        root: Some(flat.to_string_lossy().into_owned()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(cfg_flat.memory_dir, flat);

    assert!(
        safe_write_output(&flat.join("report.md"), "NOPE", &cfg_flat)
            .unwrap_err()
            .to_string()
            .contains("read-only memory directory")
    );
    assert!(
        safe_write_output(&flat.join("sub/report.md"), "NOPE", &cfg_flat)
            .unwrap_err()
            .to_string()
            .contains("read-only memory directory")
    );

    let flat_ok = flat.join(".mboost/lint-report.md");
    safe_write_output(&flat_ok, "FLAT REPORT", &cfg_flat).unwrap();
    assert_eq!(std::fs::read_to_string(&flat_ok).unwrap(), "FLAT REPORT");

    let cfg_unexcl = config::load_config(&LoadOpts {
        root: Some(flat.to_string_lossy().into_owned()),
        data_dir: Some(flat.join("custom_data").to_string_lossy().into_owned()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    assert!(
        safe_write_output(&flat.join("custom_data/lint.md"), "NOPE", &cfg_unexcl)
            .unwrap_err()
            .to_string()
            .contains("read-only memory directory")
    );

    let cfg_excl = config::load_config(&LoadOpts {
        root: Some(flat.to_string_lossy().into_owned()),
        data_dir: Some(flat.join("custom_data").to_string_lossy().into_owned()),
        excluded_dirs: Some(vec!["custom_data".into()]),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    safe_write_output(&flat.join("custom_data/lint.md"), "ALLOWED", &cfg_excl).unwrap();
    assert_eq!(
        std::fs::read_to_string(flat.join("custom_data/lint.md")).unwrap(),
        "ALLOWED"
    );
}

#[test]
fn examples_corpus_cli_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let corpus = tmp.path().join("corpus");
    copy_dir_recursive(&repo_root().join("examples/corpus"), &corpus);
    let root_s = corpus.to_str().unwrap();

    // Build offline index via library API (same schema & tables the binary opens)
    let cfg = config::load_config(&LoadOpts {
        root: Some(root_s.into()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    plant_model_cache_stub(&cfg);
    let summary = db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: false,
        embed_fn: Some(&fake_embed_384),
    })
    .unwrap();
    assert_eq!(summary.files_indexed, 8);

    // 1. --version & models
    let ver = run_mboost(&["--version"]);
    assert!(ver.status.success());
    assert!(stdout_str(&ver).contains(mboost::VERSION));

    let mods_j = run_mboost(&["models", "--root", root_s, "--json"]);
    assert!(mods_j.status.success(), "stderr: {}", stderr_str(&mods_j));
    let mod_val: Value = serde_json::from_str(&stdout_str(&mods_j)).unwrap();
    assert_eq!(mod_val["default_model"], "multilingual-e5-small");
    assert_eq!(mod_val["active_model"], "multilingual-e5-small");
    let keys: Vec<&str> = mod_val["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["key"].as_str().unwrap())
        .collect();
    assert_eq!(
        keys,
        vec![
            "multilingual-e5-small",
            "static-multilingual",
            "static-embedding-japanese",
            "static-embedding-japanese-1024",
            "ruri-v3-30m",
            "embeddinggemma-300m"
        ]
    );
    assert_eq!(mod_val["models"][0]["cached"], true);

    let mods_t = run_mboost(&["models", "--root", root_s]);
    assert!(mods_t.status.success());
    let mod_txt = stdout_str(&mods_t);
    assert!(mod_txt.contains("# muse-memory models"));
    assert!(mod_txt.contains("multilingual-e5-small [default, active]"));
    assert!(mod_txt.contains("cached ("));
    assert!(mod_txt.contains("not downloaded"));

    // 2. Multilingual --fts-only search queries
    let cases: [(&[&str], &str); 6] = [
        (
            &[
                "search",
                "AURORA-LATER-CHUNK-OK 2026-11-25",
                "--fts-only",
                "--root",
                root_s,
                "--json",
            ],
            "memory/2026-11-25.md",
        ),
        (
            &[
                "search",
                "北風クラウド 構成",
                "--fts-only",
                "--root",
                root_s,
                "--json",
            ],
            "memory/2026-11-25.md",
        ),
        (
            &["search", "Go CI", "--fts-only", "--root", root_s, "--json"],
            "memory/2026-12-02.md",
        ),
        (
            &[
                "search",
                "cafe munchen",
                "--fts-only",
                "--root",
                root_s,
                "--json",
            ],
            "memory/2026-12-02.md",
        ),
        (
            &["search", "AI회의", "--fts-only", "--root", root_s, "--json"],
            "memory/2026-12-02.md",
        ),
        (
            &[
                "search",
                "14-day rolling backups",
                "--tier",
                "bank",
                "--fts-only",
                "--root",
                root_s,
                "--json",
            ],
            "memory/bank/world.md",
        ),
    ];
    for (args, expected_path) in cases {
        let out = run_mboost(args);
        assert!(
            out.status.success(),
            "args={args:?} stderr={}",
            stderr_str(&out)
        );
        let hits: Vec<Value> = serde_json::from_str(&stdout_str(&out)).unwrap();
        assert!(!hits.is_empty(), "empty hits for {args:?}");
        assert_eq!(hits[0]["path"], expected_path, "args={args:?}");
    }

    // 1-char CJK with --explain (text & JSON)
    let tax_txt = run_mboost(&["search", "税", "--fts-only", "--explain", "--root", root_s]);
    assert!(tax_txt.status.success());
    assert!(stdout_str(&tax_txt).contains("bm25=0.00, idf="));

    let tax_json = run_mboost(&[
        "search",
        "税",
        "--fts-only",
        "--explain",
        "--root",
        root_s,
        "--json",
    ]);
    let tax_hits: Vec<Value> = serde_json::from_str(&stdout_str(&tax_json)).unwrap();
    assert_eq!(tax_hits[0]["path"], "memory/2026-11-25.md");
    assert_eq!(tax_hits[0]["explain"]["fts_bm25"], 0.0);
    assert!(tax_hits[0]["explain"]["fts_short_idf"].as_f64().unwrap() > 0.0);

    // --since + --path + --tier + alias search + `mboost get`
    let filt = run_mboost(&[
        "search",
        "Project Beacon",
        "--fts-only",
        "--since",
        "2026-11-20",
        "--path",
        "people/",
        "--root",
        root_s,
        "--json",
    ]);
    assert!(filt.status.success());
    let filt_hits: Vec<Value> = serde_json::from_str(&stdout_str(&filt)).unwrap();
    assert!(!filt_hits.is_empty());
    assert!(
        filt_hits
            .iter()
            .all(|h| h["path"].as_str().unwrap().starts_with("memory/people/"))
    );

    let alias = run_mboost(&[
        "search",
        "アレックス",
        "--tier",
        "entity",
        "--fts-only",
        "--root",
        root_s,
        "--json",
    ]);
    let alias_hits: Vec<Value> = serde_json::from_str(&stdout_str(&alias)).unwrap();
    assert_eq!(alias_hits[0]["path"], "memory/people/alex-rivera.md");
    assert_eq!(alias_hits[0]["tier"], "entity");
    let cite = alias_hits[0]["citation"].as_str().unwrap();
    assert!(cite.contains("#L"));

    let got = run_mboost(&["get", cite, "--section", "--json", "--root", root_s]);
    assert!(got.status.success(), "stderr: {}", stderr_str(&got));
    let got_val: Value = serde_json::from_str(&stdout_str(&got)).unwrap();
    assert_eq!(got_val["path"], "memory/people/alex-rivera.md");
    assert!(got_val["text"].as_str().unwrap().contains("Project Beacon"));

    // 3. lint --out guard rejections (MEMORY.md, AGENTS.md, memory/, symlink)
    let bad_mem = run_mboost(&[
        "lint",
        "--root",
        root_s,
        "--out",
        corpus.join("MEMORY.md").to_str().unwrap(),
    ]);
    assert_eq!(bad_mem.status.code(), Some(2));
    assert!(stderr_str(&bad_mem).contains("read-only memory file"));

    let bad_agents = run_mboost(&[
        "lint",
        "--root",
        root_s,
        "--out",
        corpus.join("AGENTS.md").to_str().unwrap(),
    ]);
    assert_eq!(bad_agents.status.code(), Some(2));
    assert!(stderr_str(&bad_agents).contains("read-only context file"));

    let bad_dir = run_mboost(&[
        "lint",
        "--root",
        root_s,
        "--out",
        corpus.join("memory/out.md").to_str().unwrap(),
    ]);
    assert_eq!(bad_dir.status.code(), Some(2));
    assert!(stderr_str(&bad_dir).contains("read-only memory directory"));

    #[cfg(unix)]
    {
        let sym = tmp.path().join("lint-sym.md");
        std::os::unix::fs::symlink(corpus.join("MEMORY.md"), &sym).unwrap();
        let bad_sym = run_mboost(&["lint", "--root", root_s, "--out", sym.to_str().unwrap()]);
        assert_eq!(bad_sym.status.code(), Some(2));
        assert!(stderr_str(&bad_sym).contains("symlink"));
    }

    let safe_out = corpus.join(".mboost/lint.json");
    let lint_ok = run_mboost(&[
        "lint",
        "--today",
        "2026-12-09",
        "--json",
        "--out",
        safe_out.to_str().unwrap(),
        "--root",
        root_s,
    ]);
    assert!(lint_ok.status.success(), "stderr: {}", stderr_str(&lint_ok));
    let lint_data: Value =
        serde_json::from_str(&std::fs::read_to_string(&safe_out).unwrap()).unwrap();
    assert_eq!(lint_data["mode"], "conventions");
    assert!(
        lint_data["summary"]["open_overdue_or_today"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(lint_data["summary"]["open_no_deadline"].as_u64().unwrap() >= 2);
    assert!(
        lint_data["summary"]["upcoming_open_count"]
            .as_u64()
            .unwrap()
            >= 2
    );

    let heur = run_mboost(&[
        "lint",
        "--today",
        "2026-12-09",
        "--heuristics",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(heur.status.success());
    let heur_data: Value = serde_json::from_str(&stdout_str(&heur)).unwrap();
    assert_eq!(heur_data["mode"], "heuristics");
    assert!(heur_data["summary"]["stale_count"].as_u64().unwrap() >= 2);

    // 4. lint-ack lifecycle
    let bad_until = run_mboost(&[
        "lint-ack",
        "add",
        "memory/2026-11-25.md:5",
        "-r",
        "test",
        "--until",
        "",
        "--root",
        root_s,
    ]);
    assert_eq!(bad_until.status.code(), Some(2));

    let ack_add = run_mboost(&[
        "lint-ack",
        "add",
        "memory/2026-11-25.md:5",
        "-r",
        "Handled offline",
        "--root",
        root_s,
    ]);
    assert!(ack_add.status.success(), "stderr: {}", stderr_str(&ack_add));

    let lint_acked = run_mboost(&["lint", "--today", "2026-12-09", "--json", "--root", root_s]);
    let lint_acked_val: Value = serde_json::from_str(&stdout_str(&lint_acked)).unwrap();
    assert_eq!(lint_acked_val["summary"]["acked_count"], 1);

    let ack_list = run_mboost(&["lint-ack", "list", "--json", "--root", root_s]);
    let listed: Vec<Value> = serde_json::from_str(&stdout_str(&ack_list)).unwrap();
    assert_eq!(listed.len(), 1);
    let ack_id = listed[0]["id"].as_str().unwrap();

    let ack_rm = run_mboost(&["lint-ack", "rm", ack_id, "--root", root_s]);
    assert!(ack_rm.status.success());
    let ack_rm_missing = run_mboost(&["lint-ack", "rm", "nonexistent-id", "--root", root_s]);
    assert_eq!(ack_rm_missing.status.code(), Some(1));
    let ack_prune = run_mboost(&["lint-ack", "remove", "--expired", "--root", root_s]);
    assert!(ack_prune.status.success());
    assert!(stdout_str(&ack_prune).contains("pruned 0"));

    // 5. status --check-fts --json
    let st = run_mboost(&["status", "--check-fts", "--json", "--root", root_s]);
    assert!(st.status.success(), "stderr: {}", stderr_str(&st));
    let st_val: Value = serde_json::from_str(&stdout_str(&st)).unwrap();
    assert_eq!(st_val["corpus"]["files"], 8);
    assert_eq!(st_val["index"]["fts_ok"], true);
    assert_eq!(st_val["model_cache"]["ok"], true);
    assert_eq!(st_val["lint_ack"]["active"], 0);
    assert_eq!(st_val["health"]["consolidation"]["lagging"], false);
    assert_eq!(st_val["warnings"].as_array().unwrap().len(), 0);

    // 6. doctor (JSON, Markdown, --out guard + safe write)
    let doc_j = run_mboost(&[
        "doctor",
        "--today",
        "2026-12-09",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(doc_j.status.success(), "stderr: {}", stderr_str(&doc_j));
    let doc_val: Value = serde_json::from_str(&stdout_str(&doc_j)).unwrap();
    assert!(doc_val["score"].as_u64().unwrap() <= 100);
    assert!(doc_val["grade"].is_string());

    let doc_bad = run_mboost(&[
        "doctor",
        "--root",
        root_s,
        "--out",
        corpus.join("MEMORY.md").to_str().unwrap(),
    ]);
    assert_eq!(doc_bad.status.code(), Some(2));
    assert!(stderr_str(&doc_bad).contains("read-only memory file"));

    let doc_out = corpus.join(".mboost/doctor.md");
    let doc_md = run_mboost(&[
        "doctor",
        "--today",
        "2026-12-09",
        "--out",
        doc_out.to_str().unwrap(),
        "--root",
        root_s,
    ]);
    assert!(doc_md.status.success());
    assert!(
        std::fs::read_to_string(&doc_out)
            .unwrap()
            .contains("# muse-memory doctor report")
    );

    // 7. bench (JSON & table)
    let bench_j = run_mboost(&["bench", "--iterations", "2", "--json", "--root", root_s]);
    assert!(bench_j.status.success(), "stderr: {}", stderr_str(&bench_j));
    let bench_val: Value = serde_json::from_str(&stdout_str(&bench_j)).unwrap();
    let bench_cases = bench_val["cases"].as_array().unwrap();
    assert_eq!(bench_cases.len(), 5);
    assert!(
        bench_cases
            .iter()
            .all(|c| c["skipped"] == false && c["p50_ms"].is_f64())
    );

    let bench_t = run_mboost(&["bench", "--iterations", "2", "--root", root_s]);
    assert!(bench_t.status.success());
    assert!(stdout_str(&bench_t).contains("search_fts_only"));
}

#[test]
fn cli_init_connect_redact_global_flags_and_alias_binary() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("vault");
    std::fs::create_dir_all(root.join("memory")).unwrap();
    std::fs::write(root.join("MEMORY.md"), "# Memory\n- Baseline note.\n").unwrap();
    std::fs::write(
        root.join("AGENTS.md"),
        "# Agents\n- Existing instructions.\n",
    )
    .unwrap();
    let dummy_tok = runtime_dummy_github_token();
    std::fs::write(
        root.join("memory/2026-12-05.md"),
        format!("# Daily\n- Secret canary line: {dummy_tok}\n"),
    )
    .unwrap();
    let root_s = root.to_str().unwrap();

    // 1. init --fts-only (offline dual-FTS5 index, zero model download)
    let init_j = run_mboost(&[
        "--root",
        root_s,
        "init",
        "--fts-only",
        "--today",
        "2026-12-08",
        "--json",
    ]);
    assert!(init_j.status.success(), "stderr: {}", stderr_str(&init_j));
    let init_val: Value = serde_json::from_str(&stdout_str(&init_j)).unwrap();
    assert_eq!(init_val["corpus_files"], 2);
    assert_eq!(init_val["fts_only"], true);
    assert_eq!(init_val["index"]["model_key"], "fts-only");
    assert_eq!(init_val["index"]["dim"], 0);
    assert!(
        init_val["index_note"]
            .as_str()
            .unwrap()
            .contains("FTS5-only")
    );
    assert!(
        init_val["next_step"]
            .as_str()
            .unwrap()
            .contains("mboost connect --target muse")
    );

    let init_t = run_mboost(&["init", "--fts-only", "--root", root_s]);
    assert!(init_t.status.success());
    assert!(stdout_str(&init_t).contains("fts-only; zero model download"));
    assert!(stdout_str(&init_t).contains("mboost connect --target muse"));

    // index --fts-only refreshes cleanly offline
    let idx_fts = run_mboost(&["index", "--fts-only", "--root", root_s]);
    assert!(idx_fts.status.success(), "stderr: {}", stderr_str(&idx_fts));

    // 2. connect dry-run writes nothing
    let conn_dry = run_mboost(&["connect", "--target", "all", "--json", "--root", root_s]);
    assert!(
        conn_dry.status.success(),
        "stderr: {}",
        stderr_str(&conn_dry)
    );
    let conn_val: Value = serde_json::from_str(&stdout_str(&conn_dry)).unwrap();
    assert_eq!(conn_val["apply"], false);
    assert!(conn_val["mcp_config"]["mcpServers"]["muse-memory"]["command"].is_string());
    assert!(
        conn_val["muse_prompt"]
            .as_str()
            .unwrap()
            .contains("mboost init")
    );
    assert!(!root.join(".mcp.json").exists());
    assert!(!root.join(".mboost/integrations/muse/SKILL.md").exists());

    // Pre-populate .mcp.json and .cursor/mcp.json to verify safe merge preserves existing keys
    std::fs::write(
        root.join(".mcp.json"),
        r#"{"mcpServers":{"other":{"command":"echo"}},"keep":42}"#,
    )
    .unwrap();
    std::fs::create_dir_all(root.join(".cursor")).unwrap();
    std::fs::write(
        root.join(".cursor/mcp.json"),
        r#"{"mcpServers":{"existing":{"command":"true"}}}"#,
    )
    .unwrap();

    let conn_apply = run_mboost(&["connect", "--target", "all", "--apply", "--root", root_s]);
    assert!(
        conn_apply.status.success(),
        "stderr: {}",
        stderr_str(&conn_apply)
    );
    assert!(root.join(".mboost/integrations/muse/SKILL.md").is_file());
    assert!(
        root.join(".mboost/integrations/muse/AGENTS.snippet.md")
            .is_file()
    );
    assert!(
        root.join(".mboost/integrations/muse/mcp-config.json")
            .is_file()
    );
    assert!(
        root.join(".mboost/integrations/codex/config.toml")
            .is_file()
    );

    let claude_mcp: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(".mcp.json")).unwrap()).unwrap();
    assert_eq!(claude_mcp["keep"], 42);
    assert_eq!(claude_mcp["mcpServers"]["other"]["command"], "echo");
    assert!(claude_mcp["mcpServers"]["muse-memory"]["command"].is_string());

    let cursor_mcp: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(".cursor/mcp.json")).unwrap())
            .unwrap();
    assert_eq!(cursor_mcp["mcpServers"]["existing"]["command"], "true");
    assert!(cursor_mcp["mcpServers"]["muse-memory"]["command"].is_string());

    // Standing files untouched
    assert_eq!(
        std::fs::read_to_string(root.join("MEMORY.md")).unwrap(),
        "# Memory\n- Baseline note.\n"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("AGENTS.md")).unwrap(),
        "# Agents\n- Existing instructions.\n"
    );

    // 3. Default-on secret redaction in `search` and `get`, plus `--no-redact` opt-out
    let cfg = config::load_config(&LoadOpts {
        root: Some(root_s.into()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    plant_model_cache_stub(&cfg);
    db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: false,
        embed_fn: Some(&fake_embed_384),
    })
    .unwrap();

    let s_red = run_mboost(&[
        "search",
        "Secret canary",
        "--fts-only",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(s_red.status.success());
    let s_red_out = stdout_str(&s_red);
    assert!(!s_red_out.contains(&dummy_tok));
    assert!(s_red_out.contains("[REDACTED:github_token]"));

    let s_raw = run_mboost(&[
        "search",
        "Secret canary",
        "--fts-only",
        "--no-redact",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(stdout_str(&s_raw).contains(&dummy_tok));

    let g_red = run_mboost(&["get", "memory/2026-12-05.md", "--json", "--root", root_s]);
    let g_red_val: Value = serde_json::from_str(&stdout_str(&g_red)).unwrap();
    assert!(!g_red_val["text"].as_str().unwrap().contains(&dummy_tok));
    assert_eq!(g_red_val["redacted_count"], 1);

    let g_raw = run_mboost(&[
        "get",
        "memory/2026-12-05.md",
        "--no-redact",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(stdout_str(&g_raw).contains(&dummy_tok));

    // 4. Error exit codes (2 for invalid args/config, 1 for missing index)
    for bad in [
        vec!["search", "q", "--limit", "0", "--root", root_s],
        vec!["search", "q", "--since", "not-a-date", "--root", root_s],
        vec!["lint", "--today", " 2026-12-09 ", "--root", root_s],
        vec![
            "status",
            "--config",
            tmp.path().join("missing.toml").to_str().unwrap(),
        ],
        vec!["status", "--root", root_s, "--model", "nonexistent-model"],
        vec!["bench", "--iterations", "0", "--root", root_s],
    ] {
        let out = run_mboost(&bad);
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {bad:?}, stderr={}",
            stderr_str(&out)
        );
    }

    // Search before index on empty vault -> exit 1
    let empty_vault = tmp.path().join("empty");
    std::fs::create_dir_all(empty_vault.join("memory")).unwrap();
    let no_idx = run_mboost(&[
        "search",
        "anything",
        "--root",
        empty_vault.to_str().unwrap(),
    ]);
    assert_eq!(no_idx.status.code(), Some(1));

    // Stale notice goes to stderr in --json mode and stdout in text mode
    std::fs::write(
        root.join("memory/2026-12-05.md"),
        "# Daily\n- Secret canary line.\n- Extra stale line.\n",
    )
    .unwrap();
    let stale_j = run_mboost(&[
        "search",
        "Secret canary",
        "--fts-only",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(stale_j.status.success());
    assert!(stderr_str(&stale_j).contains("behind the corpus"));
    assert!(
        serde_json::from_str::<Value>(&stdout_str(&stale_j))
            .unwrap()
            .is_array()
    );

    let stale_t = run_mboost(&["search", "Secret canary", "--fts-only", "--root", root_s]);
    assert!(stale_t.status.success());
    assert!(stdout_str(&stale_t).contains("behind the corpus"));

    // 5. Common flag placement before & after subcommand + `muse-memory` alias binary
    let before = run_mboost(&[
        "--model",
        "ruri-v3-30m",
        "--root",
        root_s,
        "models",
        "--json",
    ]);
    assert!(before.status.success());
    let before_val: Value = serde_json::from_str(&stdout_str(&before)).unwrap();
    assert_eq!(before_val["active_model"], "ruri-v3-30m");

    let alias_ver = Command::new(env!("CARGO_BIN_EXE_muse-memory"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(alias_ver.status.success());
    assert!(stdout_str(&alias_ver).contains(mboost::VERSION));

    let alias_st = Command::new(env!("CARGO_BIN_EXE_muse-memory"))
        .args(["status", "--json", "--root", root_s])
        .output()
        .unwrap();
    assert!(
        alias_st.status.success(),
        "stderr: {}",
        stderr_str(&alias_st)
    );
    let alias_val: Value = serde_json::from_str(&stdout_str(&alias_st)).unwrap();
    assert_eq!(alias_val["corpus"]["files"], 2);
}

#[test]
fn cli_broken_pipe_exits_zero_and_blank_query_checks_schema() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("vault");
    std::fs::create_dir_all(root.join("memory")).unwrap();
    std::fs::create_dir_all(root.join(".mboost")).unwrap();
    std::fs::write(root.join("memory/2026-12-09.md"), "# Note\nHello.\n").unwrap();

    // Legacy/invalid DB must fail schema validation even for blank query on --no-stale-check fast path
    let db_path = root.join(".mboost/index.db");
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    conn.execute("CREATE TABLE legacy(x TEXT)", []).unwrap();
    drop(conn);

    for extra in [
        &["--no-stale-check", "--fts-only"][..],
        &["--no-stale-check"][..],
    ] {
        let mut args = vec!["search", " "];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["--root", root.to_str().unwrap()]);
        let out = run_mboost(&args);
        assert_eq!(out.status.code(), Some(1));
        assert!(stdout_str(&out).is_empty());
        assert!(stderr_str(&out).to_lowercase().contains("schema"));
    }

    // Broken pipe on stdout exits 0 without panicking
    #[cfg(unix)]
    {
        use std::process::Stdio;
        let mut child = Command::new(env!("CARGO_BIN_EXE_mboost"))
            .args(["models", "--root", root.to_str().unwrap(), "--json"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // Close read end immediately to trigger EPIPE on the child's stdout write
        drop(child.stdout.take());
        let out = child.wait_with_output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!String::from_utf8_lossy(&out.stderr).contains("panicked"));
    }
}

#[test]
fn cli_offline_fts_only_init_search_and_graph_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("corpus");
    copy_dir_recursive(&repo_root().join("examples/corpus"), &root);
    let root_s = root.to_str().unwrap();

    let init_out = run_mboost(&["init", "--fts-only", "--root", root_s]);
    assert!(
        init_out.status.success(),
        "stderr: {}",
        stderr_str(&init_out)
    );
    assert!(stdout_str(&init_out).contains("zero model download"));

    let search_out = run_mboost(&[
        "search",
        "アレックス",
        "--fts-only",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(
        search_out.status.success(),
        "stderr: {}",
        stderr_str(&search_out)
    );
    let sv: Value = serde_json::from_str(&stdout_str(&search_out)).unwrap();
    assert!(!sv.as_array().unwrap().is_empty());
    assert_eq!(sv[0]["path"], "memory/people/alex-rivera.md");

    let graph_j = run_mboost(&["graph", "--note", "アレックス", "--json", "--root", root_s]);
    assert!(graph_j.status.success(), "stderr: {}", stderr_str(&graph_j));
    let gv: Value = serde_json::from_str(&stdout_str(&graph_j)).unwrap();
    assert_eq!(gv["focus"], "memory/people/alex-rivera.md");

    let graph_m = run_mboost(&[
        "graph",
        "--note",
        "アレックス",
        "--mermaid",
        "--root",
        root_s,
    ]);
    assert!(graph_m.status.success(), "stderr: {}", stderr_str(&graph_m));
    assert!(stdout_str(&graph_m).starts_with("flowchart LR\n"));
}

#[test]
fn cli_status_displays_model_and_index_refuses_silent_model_switch() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("vault");
    std::fs::create_dir_all(root.join("memory")).unwrap();
    let f1 = root.join("memory/2026-12-01.md");
    std::fs::write(&f1, "# Note\nModel guard CLI verification.\n").unwrap();
    let root_s = root.to_str().unwrap();

    // 1. status text & JSON display default model preset prominently after corpus:
    let st_txt = run_mboost(&["status", "--root", root_s]);
    assert!(st_txt.status.success(), "stderr: {}", stderr_str(&st_txt));
    let txt = stdout_str(&st_txt);
    let lines: Vec<&str> = txt.lines().collect();
    let corpus_pos = lines
        .iter()
        .position(|l| l.starts_with("corpus: "))
        .expect("corpus line");
    assert_eq!(
        lines.get(corpus_pos + 1).copied(),
        Some(
            "model: multilingual-e5-small (intfloat/multilingual-e5-small, 384d, pooling=mean) [default]"
        ),
        "unexpected status output:\n{txt}"
    );

    let st_json = run_mboost(&["status", "--json", "--root", root_s]);
    assert!(st_json.status.success(), "stderr: {}", stderr_str(&st_json));
    let jv: Value = serde_json::from_str(&stdout_str(&st_json)).unwrap();
    assert_eq!(jv["model"]["key"], "multilingual-e5-small");
    assert_eq!(jv["model"]["name"], "intfloat/multilingual-e5-small");
    assert_eq!(jv["model"]["dim"], 384);
    assert_eq!(jv["model"]["pooling"], "mean");
    assert_eq!(jv["model"]["is_default"], true);

    // 2. status with non-default --model omits [default]
    let st_gemma_txt = run_mboost(&["status", "--model", "embeddinggemma-300m", "--root", root_s]);
    assert!(
        st_gemma_txt.status.success(),
        "stderr: {}",
        stderr_str(&st_gemma_txt)
    );
    let gtxt = stdout_str(&st_gemma_txt);
    assert!(
        gtxt.contains(
            "model: embeddinggemma-300m (google/embeddinggemma-300m, 768d, pooling=sentence)\n"
        ),
        "unexpected status output:\n{gtxt}"
    );
    assert!(!gtxt.contains("[default]"), "unexpected [default]:\n{gtxt}");

    let st_gemma_json = run_mboost(&[
        "status",
        "--model",
        "embeddinggemma-300m",
        "--json",
        "--root",
        root_s,
    ]);
    assert!(st_gemma_json.status.success());
    let gjv: Value = serde_json::from_str(&stdout_str(&st_gemma_json)).unwrap();
    assert_eq!(gjv["model"]["key"], "embeddinggemma-300m");
    assert_eq!(gjv["model"]["dim"], 768);
    assert_eq!(gjv["model"]["pooling"], "sentence");
    assert_eq!(gjv["model"]["is_default"], false);

    // 3. Seed an existing v5 embeddinggemma-300m hybrid index and verify `mboost index` refuses silent switch
    let cfg_gemma = config::load_config(&LoadOpts {
        root: Some(root_s.to_string()),
        model: Some("embeddinggemma-300m".into()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    let fake_768 = |texts: &[String]| -> mboost::error::Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|_| vec![1.0f32; 768]).collect())
    };
    db::index_files(&IndexOptions {
        cfg: &cfg_gemma,
        full: true,
        verbose: false,
        refresh_only: false,
        fts_only: false,
        embed_fn: Some(&fake_768),
    })
    .unwrap();

    let idx_out = run_mboost(&["index", "--root", root_s]);
    assert_eq!(
        idx_out.status.code(),
        Some(1),
        "expected refusal exit 1, stdout={}, stderr={}",
        stdout_str(&idx_out),
        stderr_str(&idx_out)
    );
    let idx_err = stderr_str(&idx_out);
    for needle in [
        "model/dim/pooling",
        "--model embeddinggemma-300m",
        "mboost.toml",
        "mboost index --full",
    ] {
        assert!(idx_err.contains(needle), "missing {needle:?} in: {idx_err}");
    }

    // Existing embeddinggemma-300m index must remain untouched
    let conn = db::open_db(&cfg_gemma.db_path(), false).unwrap();
    let spec_gemma = cfg_gemma.model_spec().unwrap();
    let meta = db::require_current_schema(&conn, Some(&spec_gemma), true, false).unwrap();
    assert_eq!(
        meta.get("model_name").map(String::as_str),
        Some("google/embeddinggemma-300m")
    );
    drop(conn);

    // 4. Verbose `mboost index --fts-only` prints resolved model info on build and up-to-date runs
    let fts_root = tmp.path().join("fts_vault");
    std::fs::create_dir_all(fts_root.join("memory")).unwrap();
    std::fs::write(fts_root.join("memory/2026-12-01.md"), "# FTS\nLexical.\n").unwrap();
    let fts_root_s = fts_root.to_str().unwrap();
    let fts_build = run_mboost(&["index", "--fts-only", "--root", fts_root_s]);
    assert!(
        fts_build.status.success(),
        "stderr: {}",
        stderr_str(&fts_build)
    );
    assert!(
        stdout_str(&fts_build).contains("model=fts-only"),
        "stdout: {}",
        stdout_str(&fts_build)
    );
    let fts_noop = run_mboost(&["index", "--fts-only", "--root", fts_root_s]);
    assert!(
        fts_noop.status.success(),
        "stderr: {}",
        stderr_str(&fts_noop)
    );
    assert!(
        stdout_str(&fts_noop).contains("model=fts-only"),
        "stdout: {}",
        stdout_str(&fts_noop)
    );
}
