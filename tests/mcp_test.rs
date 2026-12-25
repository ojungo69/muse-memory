//! Offline integration tests for `mboost::mcp` (stdio JSON-RPC 2.0, all 5 tools, strict validation,
//! default-on secret redaction, auto-refresh, error isolation, and CLI `mboost mcp` subprocess smoke).

use std::io::{BufReader, Cursor, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use mboost::config::{self, AppConfig, LoadOpts};
use mboost::db::{self, IndexOptions};
use mboost::embeddings;
use mboost::error::Error;
use mboost::mcp::{LATEST_PROTOCOL_VERSION, McpServer};

fn fake_embed_384(texts: &[String]) -> mboost::error::Result<Vec<Vec<f32>>> {
    let mut out = Vec::with_capacity(texts.len());
    for t in texts {
        let digest = Sha256::digest(t.as_bytes());
        let mut v = vec![0.0f32; 384];
        for (i, slot) in v.iter_mut().enumerate() {
            let b = digest[i % digest.len()];
            *slot = (b as f32 - 128.0) / 128.0;
        }
        out.push(embeddings::normalize_vector(&v));
    }
    Ok(out)
}

fn plant_model_cache_stub(cfg: &AppConfig) {
    let spec = cfg.model_spec().expect("default spec");
    let (mdir, onnx_p, tok_p) = embeddings::model_cache_paths(&spec, cfg);
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::write(&onnx_p, b"onnx-stub").unwrap();
    std::fs::write(&tok_p, "{}").unwrap();
}

fn setup_corpus(tmp: &Path) -> AppConfig {
    let root = tmp.join("vault");
    std::fs::create_dir_all(root.join("memory/bank")).unwrap();
    std::fs::create_dir_all(root.join("memory/people")).unwrap();
    std::fs::write(
        root.join("MEMORY.md"),
        "# Memory\n- ⏳ OPEN (due: 2026-12-01) Ship release notes\n- Updated 2026-12-05\n",
    )
    .unwrap();
    std::fs::write(
        root.join("memory/bank/world.md"),
        "# World\n- Northwind uses 14-day backups.\n- ⏳ OPEN (due: 2026-11-01) Bank copy of task\n",
    )
    .unwrap();
    std::fs::write(
        root.join("memory/people/alex.md"),
        "---\nsummary: Technical writer\naliases: [アレックス]\n---\n# Alex\n## Notes\n- Prefers concise reviews.\n",
    )
    .unwrap();
    std::fs::write(
        root.join("memory/2026-12-05.md"),
        "# 2026-12-05\n- Discussed backup alerting with Alex.\n",
    )
    .unwrap();

    let cfg = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(tmp.to_path_buf()),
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
    cfg
}

fn roundtrip(server: &McpServer<'_>, lines: &[String]) -> Vec<Value> {
    let input = format!("{}\n", lines.join("\n"));
    let mut output: Vec<u8> = Vec::new();
    server
        .serve_io(BufReader::new(Cursor::new(input.into_bytes())), &mut output)
        .unwrap();
    let text = String::from_utf8(output).unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn runtime_dummy_github_token() -> String {
    format!("{}_{}", "ghp", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8")
}

#[test]
fn mcp_lifecycle_tools_and_all_five_handlers() {
    let tmp = TempDir::new().unwrap();
    let cfg = setup_corpus(tmp.path());
    let server = McpServer::new(&cfg).with_embed_fn(&fake_embed_384);

    let msgs = vec![
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}).to_string(),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        json!({"jsonrpc": "2.0", "method": "notifications/cancelled"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "アレックス", "explain": true}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "memory_get", "arguments": {"target": "memory/people/alex.md#L6", "section": true}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "memory_lint", "arguments": {"today": "2026-12-08"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "memory_status", "arguments": {"check_fts": true}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "memory_doctor", "arguments": {"today": "2026-12-08"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": "neg-old", "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}).to_string(),
        json!({"jsonrpc": "2.0", "id": "neg-unknown", "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}).to_string(),
    ];

    let responses = roundtrip(&server, &msgs);
    let ids: Vec<&Value> = responses.iter().map(|r| &r["id"]).collect();
    assert_eq!(
        ids,
        vec![
            &json!(1),
            &json!(2),
            &json!(3),
            &json!(4),
            &json!(5),
            &json!(6),
            &json!(7),
            &json!(8),
            &json!("neg-old"),
            &json!("neg-unknown"),
        ]
    );

    // 1. initialize
    assert_eq!(responses[0]["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(responses[0]["result"]["serverInfo"]["name"], "muse-memory");
    assert_eq!(
        responses[0]["result"]["serverInfo"]["version"],
        mboost::VERSION
    );
    assert_eq!(responses[8]["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(
        responses[9]["result"]["protocolVersion"],
        LATEST_PROTOCOL_VERSION
    );

    // 2. ping
    assert_eq!(responses[1]["result"], json!({}));

    // 3. tools/list: all 6 read-only tools
    let tools = responses[2]["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        vec![
            "memory_search",
            "memory_get",
            "memory_lint",
            "memory_status",
            "memory_doctor",
            "memory_graph"
        ]
    );
    for t in tools {
        assert_eq!(t["annotations"]["readOnlyHint"], true);
        assert_eq!(t["annotations"]["destructiveHint"], false);
        assert_eq!(t["annotations"]["idempotentHint"], true);
        assert_eq!(t["annotations"]["openWorldHint"], false);
    }

    // 4. memory_search
    let s_res = &responses[3]["result"];
    assert_eq!(s_res["isError"], false);
    let s_data = &s_res["structuredContent"];
    assert!(s_data["count"].as_u64().unwrap() >= 1);
    assert_eq!(s_data["results"][0]["path"], "memory/people/alex.md");
    assert_eq!(s_data["results"][0]["tier"], "entity");
    assert!(
        s_data["results"][0]["citation"]
            .as_str()
            .unwrap()
            .starts_with("memory/people/alex.md#L")
    );
    assert!(s_data["results"][0]["explain"].get("tier_boost").is_some());

    // 5. memory_get
    let g_data = &responses[4]["result"]["structuredContent"];
    assert_eq!(g_data["heading"], "Notes");
    assert!(
        g_data["text"]
            .as_str()
            .unwrap()
            .contains("Prefers concise reviews.")
    );

    // 6. memory_lint excludes bank/ by default and includes health
    let l_data = &responses[5]["result"]["structuredContent"];
    assert_eq!(l_data["summary"]["open_overdue_or_today"], 1);
    for item in l_data["items"].as_array().unwrap() {
        assert!(!item["path"].as_str().unwrap().contains("bank/"));
    }
    assert!(l_data.get("health").is_some());

    // 7. memory_status
    let st_data = &responses[6]["result"]["structuredContent"];
    assert_eq!(st_data["index"]["fts_ok"], true);
    assert_eq!(st_data["health"]["consolidation"]["daily_files"], 1);

    // 8. memory_doctor
    let doc_res = &responses[7]["result"];
    assert_eq!(doc_res["isError"], false);
    let doc_data = &doc_res["structuredContent"];
    assert_eq!(doc_data["today"], "2026-12-08");
    assert!(doc_data["score"].as_u64().unwrap() <= 100);
    assert!(doc_data["grade"].is_string());
    assert!(doc_data["summary"]["total"].is_u64());
    assert!(doc_data["findings"].is_array());
}

#[test]
fn mcp_error_isolation_and_auto_refresh() {
    let tmp = TempDir::new().unwrap();
    let cfg = setup_corpus(tmp.path());
    std::fs::write(
        cfg.root.join("memory/2026-12-06.md"),
        "# 2026-12-06\n- Fresh canary token MCP-REFRESH-OK.\n",
    )
    .unwrap();

    let server = McpServer::new(&cfg).with_embed_fn(&fake_embed_384);
    let msgs = vec![
        "{not valid json".to_string(),
        json!({"jsonrpc": "2.0", "id": 1, "method": "unknown/method"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_get", "arguments": {"target": "../escape.md"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "MCP-REFRESH-OK", "tier": "daily"}}}).to_string(),
    ];
    let responses = roundtrip(&server, &msgs);
    assert_eq!(responses[0]["error"]["code"], -32700);
    assert_eq!(responses[1]["error"]["code"], -32601);
    assert_eq!(responses[2]["error"]["code"], -32602);
    assert_eq!(responses[3]["result"]["isError"], true);
    assert!(
        responses[3]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("outside configured memory corpus")
    );
    assert_eq!(responses[4]["result"]["isError"], false);
    assert_eq!(
        responses[4]["result"]["structuredContent"]["refreshed"],
        true
    );
    assert_eq!(
        responses[4]["result"]["structuredContent"]["results"][0]["path"],
        "memory/2026-12-06.md"
    );
}

#[test]
fn mcp_strict_jsonrpc_and_malformed_args_keep_server_alive() {
    let tmp = TempDir::new().unwrap();
    let cfg = setup_corpus(tmp.path());
    let server = McpServer::new(&cfg).with_embed_fn(&fake_embed_384);

    let msgs = vec![
        r#"{"jsonrpc":"2.0","id":NaN,"method":"ping"}"#.to_string(),
        r#"{"jsonrpc":"2.0","id":Infinity,"method":"ping"}"#.to_string(),
        json!({"jsonrpc": "2.0", "id": {"bad": 1}, "method": "ping"}).to_string(),
        json!({"jsonrpc": "2.0", "id": true, "method": "ping"}).to_string(),
        json!({"jsonrpc": "2.0", "id": 1.5, "method": "ping"}).to_string(),
        json!({"jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "Alex", "path": ["people/"]}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "Alex", "bogus_flag": true}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "memory_doctor", "arguments": {"today": "2026-99-99"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 13, "method": "ping"}).to_string(),
    ];

    let responses = roundtrip(&server, &msgs);
    // Notification `initialize` produces no response -> 9 responses total.
    assert_eq!(responses.len(), 9);
    assert_eq!(responses[0]["error"]["code"], -32700);
    assert_eq!(responses[1]["error"]["code"], -32700);
    assert_eq!(responses[2]["error"]["code"], -32600);
    assert!(responses[2]["id"].is_null());
    assert_eq!(responses[3]["error"]["code"], -32600);
    assert!(responses[3]["id"].is_null());
    assert_eq!(responses[4]["error"]["code"], -32600);
    assert!(responses[4]["id"].is_null());
    assert_eq!(responses[5]["id"], 10);
    assert_eq!(responses[5]["result"]["isError"], true);
    assert_eq!(responses[6]["id"], 11);
    assert_eq!(responses[6]["result"]["isError"], true);
    assert_eq!(responses[7]["id"], 12);
    assert_eq!(responses[7]["result"]["isError"], true);
    assert_eq!(
        responses[8],
        json!({"jsonrpc": "2.0", "id": 13, "result": {}})
    );
}

#[test]
fn mcp_default_on_secret_redaction_and_doctor_masking() {
    let tmp = TempDir::new().unwrap();
    let cfg = setup_corpus(tmp.path());
    let dummy_token = runtime_dummy_github_token();
    std::fs::write(
        cfg.root.join("memory/2026-12-07.md"),
        format!("# Deploy\n- Canary token for audit: {dummy_token}\n"),
    )
    .unwrap();
    db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: false,
        embed_fn: Some(&fake_embed_384),
    })
    .unwrap();

    let server = McpServer::new(&cfg).with_embed_fn(&fake_embed_384);
    let msgs = vec![
        json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "Canary token for audit", "fts_only": true}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "Canary token for audit", "fts_only": true, "redact": false}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_get", "arguments": {"target": "memory/2026-12-07.md"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_get", "arguments": {"target": "memory/2026-12-07.md", "redact": false}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "memory_doctor", "arguments": {"today": "2026-12-08"}}}).to_string(),
    ];
    let responses = roundtrip(&server, &msgs);

    // 1. memory_search redacts by default
    let s_red = &responses[0]["result"]["structuredContent"];
    let s_red_txt = s_red["results"][0]["text"].as_str().unwrap();
    assert!(!s_red_txt.contains(&dummy_token));
    assert!(s_red_txt.contains("[REDACTED:github_token]"));
    assert_eq!(s_red["redacted_count"], 1);

    // 2. memory_search opt-out with redact: false
    let s_raw = &responses[1]["result"]["structuredContent"];
    assert!(
        s_raw["results"][0]["text"]
            .as_str()
            .unwrap()
            .contains(&dummy_token)
    );
    assert!(s_raw.get("redacted_count").is_none());

    // 3. memory_get redacts by default
    let g_red = &responses[2]["result"]["structuredContent"];
    let g_red_txt = g_red["text"].as_str().unwrap();
    assert!(!g_red_txt.contains(&dummy_token));
    assert!(g_red_txt.contains("[REDACTED:github_token]"));
    assert_eq!(g_red["redacted_count"], 1);

    // 4. memory_get opt-out with redact: false
    let g_raw = &responses[3]["result"]["structuredContent"];
    assert!(g_raw["text"].as_str().unwrap().contains(&dummy_token));
    assert!(g_raw.get("redacted_count").is_none());

    // 5. memory_doctor reports secret_exposure without leaking the raw token
    let doc_json = responses[4]["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(!doc_json.contains(&dummy_token));
    let findings = responses[4]["result"]["structuredContent"]["findings"]
        .as_array()
        .unwrap();
    assert!(findings.iter().any(|f| f["category"] == "secret_exposure"));
}

#[test]
fn mcp_isolates_runtime_error_from_embeddings() {
    let tmp = TempDir::new().unwrap();
    let cfg = setup_corpus(tmp.path());
    let failing_embed = |_texts: &[String]| -> mboost::error::Result<Vec<Vec<f32>>> {
        Err(Error::other("downloaded model file is empty"))
    };
    let server = McpServer::new(&cfg).with_embed_fn(&failing_embed);

    let msgs = vec![
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "memory_search", "arguments": {"query": "Alex"}}}).to_string(),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_get", "arguments": {"target": "MEMORY.md"}}}).to_string(),
    ];
    let responses = roundtrip(&server, &msgs);
    assert_eq!(responses.len(), 3);
    assert_eq!(responses[1]["id"], 2);
    assert_eq!(responses[1]["result"]["isError"], true);
    assert!(
        responses[1]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("downloaded model file is empty")
    );
    assert_eq!(responses[2]["id"], 3);
    assert_eq!(responses[2]["result"]["isError"], false);
    assert!(
        responses[2]["result"]["structuredContent"]["text"]
            .as_str()
            .unwrap()
            .contains("Ship release notes")
    );
}

#[test]
fn mcp_cli_subprocess_smoke() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("vault");
    std::fs::create_dir_all(root.join("memory")).unwrap();
    std::fs::write(root.join("MEMORY.md"), "# Smoke\nHello Muse.\n").unwrap();

    let payload = format!(
        "{}\n{}\n{}\n",
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "memory_get", "arguments": {"target": "MEMORY.md"}}}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_doctor", "arguments": {"today": "2026-12-08"}}}),
    );

    let mut child = Command::new(env!("CARGO_BIN_EXE_mboost"))
        .args(["mcp", "--root", root.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "muse-memory");
    assert!(
        lines[1]["result"]["structuredContent"]["text"]
            .as_str()
            .unwrap()
            .contains("Hello Muse.")
    );
    assert!(lines[2]["result"]["structuredContent"]["score"].is_u64());
}

#[test]
fn memory_get_and_search_redact_metadata_and_frontmatter() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    std::fs::create_dir_all(root.join("memory")).unwrap();
    let tok = format!("{}{}", "ghp_", "C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0");
    std::fs::write(
        root.join("memory/note.md"),
        format!(
            "---\ntitle: \"Secret {tok}\"\nsummary: \"Leak {tok}\"\naliases: [\"{tok}\"]\n---\n\n# Heading {tok}\n\nclean body line\n"
        ),
    )
    .unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(root.clone()),
        ..Default::default()
    })
    .unwrap();
    let srv = McpServer::new(&cfg);
    let resp = srv
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_get",
                "arguments": {"target": "memory/note.md#L9", "redact": true}
            }
        }))
        .unwrap();
    let raw = serde_json::to_string(&resp).unwrap();
    assert!(!raw.contains(&tok), "metadata leaked: {raw}");
    assert!(
        resp["result"]["structuredContent"]["redacted_count"]
            .as_u64()
            .unwrap()
            >= 5
    );
}

#[test]
fn connect_preserves_custom_storage_and_corpus_overrides() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("vault");
    let data = tmp.path().join("custom-data");
    let mdir = tmp.path().join("custom-mem");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&mdir).unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        data_dir: Some(data.to_string_lossy().into_owned()),
        memory_dir: Some(mdir.to_string_lossy().into_owned()),
        memory_file: Some(String::new()),
        excluded_dirs: Some(vec!["private_notes".into()]),
        cwd: Some(root.clone()),
        ..Default::default()
    })
    .unwrap();
    let rep = mboost::connect::run_connect(&mboost::connect::ConnectOptions {
        cfg: &cfg,
        target: mboost::connect::Target::Codex,
        apply: false,
        json: false,
    })
    .unwrap();
    let args = rep.mcp_config["mcpServers"]["muse-memory"]["args"]
        .as_array()
        .unwrap();
    let joined: Vec<&str> = args.iter().filter_map(|v| v.as_str()).collect();
    assert!(joined.contains(&"--data-dir"), "{joined:?}");
    assert!(joined.contains(&"--memory-dir"), "{joined:?}");
    assert!(joined.contains(&"--memory-file"), "{joined:?}");
    assert!(joined.contains(&"--exclude"), "{joined:?}");
    assert!(joined.contains(&"private_notes"), "{joined:?}");
    assert!(rep.codex_toml.contains("--data-dir"));
    assert!(rep.codex_toml.contains("private_notes"));
}

#[test]
fn memory_search_auto_initializes_missing_index_only_when_allowed() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("fresh-vault");
    std::fs::create_dir_all(root.join("memory")).unwrap();
    std::fs::write(
        root.join("MEMORY.md"),
        "# Memory\n- Fresh workspace anchor alpha-token.\n",
    )
    .unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    plant_model_cache_stub(&cfg);
    let server = McpServer::new(&cfg).with_embed_fn(&fake_embed_384);

    // 1. refresh: false must fail without creating .mboost/
    let resp_no_refresh = server
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "alpha-token", "refresh": false}}
        }))
        .unwrap();
    assert_eq!(resp_no_refresh["result"]["isError"], true);
    assert!(!cfg.db_path().exists());

    // 2. fts_only: true with refresh: true builds offline fts-only index and returns hits
    let resp_fts_only = server
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "alpha-token", "fts_only": true}}
        }))
        .unwrap();
    assert_ne!(resp_fts_only["result"]["isError"], true, "{resp_fts_only}");
    assert!(cfg.db_path().exists());
    let sc_fts = &resp_fts_only["result"]["structuredContent"];
    assert_eq!(sc_fts["refreshed"], true);
    assert!(sc_fts["count"].as_u64().unwrap() >= 1);
    let st = server
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {"name": "memory_status", "arguments": {}}
        }))
        .unwrap();
    assert_eq!(
        st["result"]["structuredContent"]["index"]["model_name"],
        "fts-only"
    );

    // 3. Default (refresh: true, fts_only: false) on a fresh vault creates hybrid index and returns hits
    let h_root = tmp.path().join("fresh-hybrid");
    std::fs::create_dir_all(h_root.join("memory")).unwrap();
    std::fs::write(
        h_root.join("MEMORY.md"),
        "# Memory\n- Fresh hybrid workspace anchor beta-token.\n",
    )
    .unwrap();
    let h_cfg = config::load_config(&LoadOpts {
        root: Some(h_root.to_string_lossy().into_owned()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    plant_model_cache_stub(&h_cfg);
    let h_server = McpServer::new(&h_cfg).with_embed_fn(&fake_embed_384);
    let resp_ok = h_server
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "beta-token"}}
        }))
        .unwrap();
    assert_ne!(resp_ok["result"]["isError"], true, "{resp_ok}");
    assert!(h_cfg.db_path().exists());
    let sc = &resp_ok["result"]["structuredContent"];
    assert_eq!(sc["refreshed"], true);
    assert!(sc["count"].as_u64().unwrap() >= 1);

    // 4. Nonexistent corpus root must fail without creating .mboost/
    let missing = tmp.path().join("does-not-exist");
    let missing_cfg = config::load_config(&LoadOpts {
        root: Some(missing.to_string_lossy().into_owned()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    let missing_server = McpServer::new(&missing_cfg).with_embed_fn(&fake_embed_384);
    let resp_missing = missing_server
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "memory_search", "arguments": {"query": "alpha-token"}}
        }))
        .unwrap();
    assert_eq!(resp_missing["result"]["isError"], true);
    assert!(!missing_cfg.data_dir.exists());
}

#[test]
fn mcp_memory_graph_resolves_alias_mermaid_and_redacts_secrets() {
    let tmp = TempDir::new().unwrap();
    let cfg = setup_corpus(tmp.path());
    let tok = runtime_dummy_github_token();
    std::fs::write(
        cfg.root.join("memory/2026-12-06.md"),
        format!("# Daily\n- Met アレックス with token {tok}\n"),
    )
    .unwrap();
    let server = McpServer::new(&cfg);

    let resp = server
        .handle_message(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "memory_graph", "arguments": {"note": "アレックス", "mermaid": true}}
        }))
        .unwrap();
    assert_eq!(resp["result"]["isError"], false, "{resp}");
    let sc = &resp["result"]["structuredContent"];
    assert_eq!(sc["focus"], "memory/people/alex.md");
    assert!(
        sc["mermaid"]
            .as_str()
            .unwrap()
            .starts_with("flowchart LR\n")
    );
    let raw = serde_json::to_string(&resp).unwrap();
    assert!(!raw.contains(&tok), "graph leaked secret: {raw}");
    assert!(raw.contains("[REDACTED:github_token]"));
}
