//! Port of tests/test_db_and_index.py (SQLite BLOB schema v5, staged rebuild, incremental reuse,
//! embed_cache migration/isolation, WAL/DELETE concurrency, backup deadline, corrupt-DB quarantine, locks).
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use mboost::config::{self, AppConfig, LoadOpts, ModelSpec};
use mboost::db::{self, FTS_ONLY_MODEL_NAME, IndexOptions, IndexOverrides};
use mboost::error::Error;
use mboost::lint;
use mboost::search::{self, SearchOptions};
use rusqlite::{Connection, OpenFlags, params};
use sha2::{Digest, Sha256};

fn dummy_spec(dim: usize, key: &str, name: &str, pooling: &str) -> ModelSpec {
    let mut s = config::active_model_spec(Some("multilingual-e5-small")).unwrap();
    s.key = key.into();
    s.name = name.into();
    s.repo_id = name.into();
    s.onnx_file = "m.onnx".into();
    s.tokenizer_file = "tok.json".into();
    s.dim = dim;
    s.batch_size = 8;
    s.pooling = pooling.into();
    s.cache_dir_name.clear();
    s
}

fn sha256_vec(text: &str, dim: usize) -> Vec<f32> {
    let h = Sha256::digest(text.as_bytes());
    (0..dim)
        .map(|i| (h[i % h.len()] as f32 - 128.0) / 128.0)
        .collect()
}

type CallLog = Arc<Mutex<Vec<Vec<String>>>>;
type DummyEmbedFn = Box<dyn Fn(&[String]) -> mboost::error::Result<Vec<Vec<f32>>>>;

fn dummy_embed(dim: usize) -> (CallLog, DummyEmbedFn) {
    let calls: CallLog = Arc::new(Mutex::new(Vec::new()));
    let c2 = calls.clone();
    let f = Box::new(move |texts: &[String]| {
        c2.lock().unwrap().push(texts.to_vec());
        Ok(texts.iter().map(|t| sha256_vec(t, dim)).collect())
    });
    (calls, f)
}

fn cfg_for(
    root: &Path,
    cwd: &Path,
    mem_file: Option<&Path>,
    max_chunk: Option<usize>,
) -> AppConfig {
    config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        memory_file: mem_file.map(|p| p.to_string_lossy().into_owned()),
        max_chunk_chars: max_chunk,
        cwd: Some(cwd.to_path_buf()),
        ..Default::default()
    })
    .unwrap()
}

fn tmp() -> (tempfile::TempDir, PathBuf) {
    let t = tempfile::tempdir().unwrap();
    let p = fs::canonicalize(t.path()).unwrap();
    (t, p)
}

fn bump_mtime(path: &Path, secs: i64) {
    use std::os::unix::fs::MetadataExt;
    let m = fs::metadata(path).unwrap();
    let new_sec = (m.mtime() + secs).max(0) as u64;
    let t = std::time::UNIX_EPOCH + Duration::new(new_sec, m.mtime_nsec() as u32);
    let f = fs::OpenOptions::new().write(true).open(path).unwrap();
    f.set_modified(t).unwrap();
}

fn close_f32(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
}

#[test]
fn full_staged_rebuild_incremental_reuse_and_delete() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let f1 = mem.join("2026-11-25.md");
    let f2 = mem.join("2026-11-26.md");
    fs::write(
        &f1,
        "# 記録1\n北風クラウドの設定手順書を作成した。\n\n## セクション2\n変更されない段落。\n",
    )
    .unwrap();
    fs::write(&f2, "# 記録2\n港湾物流のデモ機発送予定。\n").unwrap();

    let cfg = cfg_for(&root, &base, None, None);
    let db_path = base.join("index.db");
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let (calls, embed_fn) = dummy_embed(8);
    let files = [f1.clone(), f2.clone()];

    let res1 = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res1.total_chunks, 3);
    assert_eq!(res1.new_chunks, 3);
    assert_eq!(calls.lock().unwrap().len(), 1);
    assert!(
        fs::read_dir(&base)
            .unwrap()
            .flatten()
            .all(|e| !e.file_name().to_string_lossy().contains(".rebuild-"))
    );

    // No-op when files are unchanged
    let res_noop = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res_noop.files_indexed, 0);
    assert_eq!(calls.lock().unwrap().len(), 1);

    // Edit f1 (1 chunk unchanged, 1 chunk modified) -> reuses unchanged embedding
    fs::write(
        &f1,
        "# 記録1\n北風クラウドの設定手順書を更新した。\n\n## セクション2\n変更されない段落。\n",
    )
    .unwrap();
    bump_mtime(&f1, 2);
    let res_inc = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res_inc.files_indexed, 1);
    assert_eq!(res_inc.new_chunks, 1);
    assert_eq!(res_inc.reused_chunks, 1);
    assert_eq!(calls.lock().unwrap().len(), 2);
    assert_eq!(calls.lock().unwrap().last().unwrap().len(), 1);

    // Delete f2 with no modified files
    fs::remove_file(&f2).unwrap();
    let files_after = [f1.clone()];
    let res_del = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files_after),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res_del.files_deleted, 1);
    assert_eq!(res_del.total_chunks, 2);

    let st = db::inspect_index_status_with_spec(
        &cfg,
        &db_path,
        &files_after,
        &spec,
        true,
        config::MAX_RECOMMENDED_CHUNKS,
    )
    .unwrap();
    assert_eq!(st["fts_ok"], true);
    assert_eq!(st["stale_files"], serde_json::json!([]));
    assert_eq!(st["deleted_files"], serde_json::json!([]));
    let conn = db::open_db(&db_path, false).unwrap();
    let staleness = db::inspect_staleness_for(&conn, &cfg, &files_after).unwrap();
    assert_eq!(db::format_staleness_notice(&db_path, &staleness), None);
}

#[test]
fn schema_and_model_mismatch_auto_rebuild() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    fs::create_dir_all(root.join("memory")).unwrap();
    let f1 = root.join("memory/2026-11-28.md");
    fs::write(&f1, "# Aurora\nProject Beacon note.\n").unwrap();
    let cfg = cfg_for(&root, &base, None, None);
    let db_path = base.join("index.db");
    let files = [f1];

    let spec_a = dummy_spec(8, "model-a", "example/model-a", "mean");
    let (_, embed_a) = dummy_embed(8);
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_a),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec_a),
            ..Default::default()
        },
    )
    .unwrap();

    let spec_b = dummy_spec(16, "model-b", "example/model-b", "mean");
    let conn = db::open_db(&db_path, false).unwrap();
    let err = db::require_current_schema(&conn, Some(&spec_b), true, false).unwrap_err();
    assert!(
        matches!(err, Error::Schema(ref m) if m.contains("model/dim")),
        "{err}"
    );
    let meta = db::require_current_schema(&conn, Some(&spec_b), false, false).unwrap();
    assert_eq!(
        meta.get("model_name").map(String::as_str),
        Some("example/model-a")
    );
    drop(conn);

    // Incremental index with model B refuses silent hybrid-to-hybrid switch and preserves model A
    let (_, embed_b) = dummy_embed(16);
    let err = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_b),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec_b),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::Schema(ref m) if m.contains("model/dim/pooling")),
        "{err}"
    );
    let conn = db::open_db(&db_path, false).unwrap();
    db::require_current_schema(&conn, Some(&spec_a), true, false).unwrap();
    drop(conn);

    // Explicit --full rebuild with model B succeeds
    let res_b = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_b),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec_b),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!((res_b.dim, res_b.total_chunks), (16, 1));
    let conn = db::open_db(&db_path, false).unwrap();
    db::require_current_schema(&conn, Some(&spec_b), true, false).unwrap();
    drop(conn);

    // Legacy DB raises Error::Schema
    let legacy = base.join("legacy.db");
    let c = Connection::open(&legacy).unwrap();
    c.execute(
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, text TEXT)",
        [],
    )
    .unwrap();
    let err = db::require_current_schema(&c, Some(&spec_a), true, false).unwrap_err();
    assert!(
        matches!(err, Error::Schema(ref m) if m.contains("legacy")),
        "{err}"
    );
}

#[test]
fn embed_cache_hit_preservation_corrupt_blob_and_readonly() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    fs::create_dir_all(root.join("memory")).unwrap();
    let f1 = root.join("memory/2026-11-28.md");
    fs::write(&f1, "# タイトル\nキャッシュ試験ノート。\n").unwrap();
    let cfg = cfg_for(&root, &base, None, None);
    let db_path = base.join("index.db");
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let (calls, embed_fn) = dummy_embed(8);
    let files = [f1];

    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    let conn = db::open_db(&db_path, false).unwrap();
    let (v1, hit1) = db::get_cached_query_embedding_with_spec(
        &conn,
        "キャッシュ試験",
        &spec,
        None,
        Some(&embed_fn),
        true,
    )
    .unwrap();
    assert!(!hit1);
    let (v2, hit2) = db::get_cached_query_embedding_with_spec(
        &conn,
        "キャッシュ試験",
        &spec,
        None,
        Some(&embed_fn),
        true,
    )
    .unwrap();
    assert!(hit2 && close_f32(&v1, &v2));
    assert_eq!(calls.lock().unwrap().len(), 2);
    drop(conn);

    // Full staged rebuild preserves matching embed_cache
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    let st = db::inspect_index_status_with_spec(
        &cfg,
        &db_path,
        &files,
        &spec,
        true,
        config::MAX_RECOMMENDED_CHUNKS,
    )
    .unwrap();
    assert_eq!(st["embed_cache"], 1);
    assert_eq!(st["fts_ok"], true);

    // Corrupt short blob -> treated as miss and overwritten
    let conn = db::open_db(&db_path, true).unwrap();
    let mkey = db::cache_model_key(&spec);
    let qhash = db::sha256_hex("壊れキャッシュ");
    conn.execute(
        "INSERT INTO embed_cache VALUES (?,?,?,?)",
        params![mkey, qhash, b"short".as_slice(), "2026-11-28"],
    )
    .unwrap();
    let (vec, hit) = db::get_cached_query_embedding_with_spec(
        &conn,
        "壊れキャッシュ",
        &spec,
        None,
        Some(&embed_fn),
        true,
    )
    .unwrap();
    assert!(!hit && vec.len() == 8);
    drop(conn);

    // Read-only DB degrades gracefully on cache miss
    let ro = Connection::open_with_flags(&db_path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let (vec2, hit2) = db::get_cached_query_embedding_with_spec(
        &ro,
        "未キャッシュ",
        &spec,
        None,
        Some(&embed_fn),
        true,
    )
    .unwrap();
    assert!(!hit2 && vec2.len() == 8);
}

#[test]
fn status_detects_staleness_corrupted_fts_and_chunk_limit() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    fs::create_dir_all(root.join("memory")).unwrap();
    let f1 = root.join("memory/2026-11-28.md");
    fs::write(
        &f1,
        format!("# 見出し\n{}\n", "長い合成文章のテストです。".repeat(25)),
    )
    .unwrap();
    let cfg = cfg_for(&root, &base, None, Some(100));
    let db_path = base.join("index.db");
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let (_, embed_fn) = dummy_embed(8);
    let files = [f1.clone()];

    assert_eq!(
        db::inspect_index_status_with_spec(&cfg, &db_path, &files, &spec, false, 2).unwrap()["exists"],
        false
    );

    let res = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res.total_chunks >= 3);

    let over = db::inspect_index_status_with_spec(&cfg, &db_path, &files, &spec, true, 2).unwrap();
    assert_eq!(over["over_chunk_limit"], true);
    assert_eq!(over["fts_ok"], true);

    fs::write(&f1, "# 見出し\n更新後の内容です。\n").unwrap();
    let st = db::inspect_index_status_with_spec(
        &cfg,
        &db_path,
        &files,
        &spec,
        true,
        config::MAX_RECOMMENDED_CHUNKS,
    )
    .unwrap();
    assert_eq!(
        st["stale_files"],
        serde_json::json!(["memory/2026-11-28.md"])
    );
    let conn = db::open_db(&db_path, false).unwrap();
    let sn = db::inspect_staleness_for(&conn, &cfg, &files).unwrap();
    assert!(
        db::format_staleness_notice(&db_path, &sn)
            .unwrap()
            .contains("1 modified")
    );
    drop(conn);

    // Corrupt FTS by editing chunks.text directly without updating chunks_fts
    let conn = db::open_db(&db_path, true).unwrap();
    conn.execute("UPDATE chunks SET text = 'corrupted consistency'", [])
        .unwrap();
    drop(conn);
    let st_bad = db::inspect_index_status_with_spec(
        &cfg,
        &db_path,
        &files,
        &spec,
        true,
        config::MAX_RECOMMENDED_CHUNKS,
    )
    .unwrap();
    assert_eq!(st_bad["fts_ok"], false);
}

#[test]
fn embed_fn_dim_mismatch_and_concurrent_file_lock() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    fs::create_dir_all(root.join("memory")).unwrap();
    let f1 = root.join("memory/2026-11-28.md");
    fs::write(&f1, "# H\nBody\n").unwrap();
    let cfg = cfg_for(&root, &base, None, None);
    let db_path = base.join("index.db");
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let files = [f1];
    let bad_embed = |xs: &[String]| Ok(vec![vec![1.0f32; 4]; xs.len()]);
    let err = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&bad_embed),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("dimension mismatch"), "{err}");
    assert!(!db_path.exists());

    // Concurrent file_lock serializes shared counter updates
    let counter = Arc::new(AtomicUsize::new(0));
    let target = Arc::new(base.join("shared.dat"));
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let ctr = counter.clone();
            let tgt = target.clone();
            std::thread::spawn(move || {
                for _ in 0..15 {
                    config::with_file_lock(&tgt, true, |_| {
                        let v = ctr.load(Ordering::Relaxed);
                        std::thread::yield_now();
                        ctr.store(v + 1, Ordering::Relaxed);
                        Ok(())
                    })
                    .unwrap();
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::SeqCst), 60);
}

#[test]
fn dual_fts_sync_and_v2_v3_v4_upgrades_with_cache_migration() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    fs::create_dir_all(root.join("memory/bank")).unwrap();
    let f1 = root.join("memory/2026-12-01.md");
    fs::write(&f1, "# OldTopic\nCafé München AＩ original note.\n").unwrap();
    let cfg = cfg_for(&root, &base, None, None);
    let db_path = base.join("index.db");
    let spec = dummy_spec(4, "dummy", "example/dummy", "mean");
    let (_, embed_fn) = dummy_embed(4);
    let files = [f1.clone()];

    // Incremental update removes old tokens from both FTS5 tables and chunks_nfkc
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    fs::write(&f1, "# NewTopic\nGo CI updated note.\n").unwrap();
    bump_mtime(&f1, 2);
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_path),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    let conn = db::open_db(&db_path, false).unwrap();
    let cnt = |q: &str| conn.query_row(q, [], |r| r.get::<_, i64>(0)).unwrap();
    assert_eq!(
        cnt("SELECT COUNT(*) FROM chunks_fts_words WHERE chunks_fts_words MATCH '\"munchen\"'"),
        0
    );
    assert_eq!(
        cnt("SELECT COUNT(*) FROM chunks_fts WHERE chunks_fts MATCH '\"OldTopic\"'"),
        0
    );
    assert_eq!(cnt("SELECT COUNT(*) FROM chunks_nfkc"), 0);
    assert_eq!(
        cnt("SELECT COUNT(*) FROM chunks_fts_words WHERE chunks_fts_words MATCH '\"Go\"'"),
        1
    );
    drop(conn);

    // Corrupt ONLY chunks_fts_words -> integrity check catches it
    let conn = db::open_db(&db_path, true).unwrap();
    let (cid, m, tx): (i64, String, String) = conn
        .query_row("SELECT id, meta, text FROM chunks LIMIT 1", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();
    conn.execute("INSERT INTO chunks_fts_words(chunks_fts_words, rowid, meta, text) VALUES('delete', ?, ?, ?)", params![cid, m, tx]).unwrap();
    drop(conn);
    assert_eq!(
        db::inspect_index_status_with_spec(&cfg, &db_path, &files, &spec, true, 50_000).unwrap()["fts_ok"],
        false
    );

    // v2 -> v5 migrates legacy cache for mean, NOT for cls
    let spec_mean = dummy_spec(4, "same", "example/same", "mean");
    let spec_cls = dummy_spec(4, "same", "example/same", "cls");
    let ef_mean = |xs: &[String]| Ok(vec![vec![1.0, 0.0, 0.0, 0.0]; xs.len()]);
    let ef_cls = |xs: &[String]| Ok(vec![vec![0.0, 1.0, 0.0, 0.0]; xs.len()]);
    let make_v2 = |p: &Path| {
        let c = Connection::open(p).unwrap();
        c.execute_batch(
            "CREATE TABLE index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);\
             CREATE TABLE files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);\
             CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,\
              heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,\
              meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);\
             CREATE VIRTUAL TABLE chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');\
             CREATE TABLE embed_cache(model TEXT NOT NULL, text_hash TEXT NOT NULL, embedding BLOB NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (model, text_hash));\
             INSERT INTO index_meta VALUES ('schema_version', '2'), ('model_name', 'example/same'), ('dim', '4');",
        )
        .unwrap();
        let qh = db::sha256_hex("v2 cached");
        c.execute(
            "INSERT INTO embed_cache VALUES (?,?,?,?)",
            params![
                "example/same|4d|query: ",
                qh,
                db::vec_to_blob(&[1.0, 0.0, 0.0, 0.0]),
                "2026-12-01"
            ],
        )
        .unwrap();
    };
    let v2m = base.join("v2_mean.db");
    make_v2(&v2m);
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&ef_mean),
        },
        &IndexOverrides {
            db_path: Some(&v2m),
            files: Some(&files),
            spec: Some(&spec_mean),
            ..Default::default()
        },
    )
    .unwrap();
    let cm = db::open_db(&v2m, false).unwrap();
    let (vm, hit_vm) = db::get_cached_query_embedding_with_spec(
        &cm,
        "v2 cached",
        &spec_mean,
        None,
        Some(&ef_cls),
        true,
    )
    .unwrap();
    assert!(hit_vm && close_f32(&vm, &[1.0, 0.0, 0.0, 0.0]));
    assert!(
        matches!(db::require_current_schema(&cm, Some(&spec_cls), true, false), Err(Error::Schema(m)) if m.contains("pooling"))
    );
    drop(cm);

    let v2c = base.join("v2_cls.db");
    make_v2(&v2c);
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&ef_cls),
        },
        &IndexOverrides {
            db_path: Some(&v2c),
            files: Some(&files),
            spec: Some(&spec_cls),
            ..Default::default()
        },
    )
    .unwrap();
    let cc = db::open_db(&v2c, false).unwrap();
    let (vc, hit_vc) = db::get_cached_query_embedding_with_spec(
        &cc,
        "v2 cached",
        &spec_cls,
        None,
        Some(&ef_cls),
        true,
    )
    .unwrap();
    assert!(!hit_vc && close_f32(&vc, &[0.0, 1.0, 0.0, 0.0]));
    drop(cc);

    // Unmarked v3 cache (no pooling key) MUST NOT migrate even for mean
    let v3_unmarked = base.join("v3_unmarked.db");
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&ef_cls),
        },
        &IndexOverrides {
            db_path: Some(&v3_unmarked),
            files: Some(&files),
            spec: Some(&spec_cls),
            ..Default::default()
        },
    )
    .unwrap();
    {
        let c = Connection::open(&v3_unmarked).unwrap();
        c.execute(
            "UPDATE index_meta SET value='3' WHERE key='schema_version'",
            [],
        )
        .unwrap();
        c.execute("DELETE FROM index_meta WHERE key='pooling'", [])
            .unwrap();
        c.execute(
            "INSERT INTO embed_cache VALUES (?,?,?,?)",
            params![
                "example/same|4d|query: ",
                db::sha256_hex("ambig"),
                db::vec_to_blob(&[0.0, 1.0, 0.0, 0.0]),
                "2026-12-09"
            ],
        )
        .unwrap();
    }
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&ef_mean),
        },
        &IndexOverrides {
            db_path: Some(&v3_unmarked),
            files: Some(&files),
            spec: Some(&spec_mean),
            ..Default::default()
        },
    )
    .unwrap();
    let c3 = db::open_db(&v3_unmarked, false).unwrap();
    assert_eq!(
        c3.query_row("SELECT COUNT(*) FROM embed_cache", [], |r| r
            .get::<_, i64>(0))
            .unwrap(),
        0
    );
    drop(c3);

    // v4 -> v5 preserves marked embed_cache and populates tier & end_line
    let f_bank = root.join("memory/bank/world.md");
    fs::write(&f_bank, "# World\nLine 1\nLine 2\n").unwrap();
    let v4 = base.join("v4.db");
    {
        let c = Connection::open(&v4).unwrap();
        c.execute_batch(
            "CREATE TABLE index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);\
             CREATE TABLE files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);\
             CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,\
              heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,\
              meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);\
             CREATE VIRTUAL TABLE chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');\
             CREATE VIRTUAL TABLE chunks_fts_words USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');\
             CREATE TABLE chunks_nfkc(chunk_id INTEGER PRIMARY KEY, meta_fold TEXT NOT NULL, text_fold TEXT NOT NULL);\
             CREATE TABLE embed_cache(model TEXT NOT NULL, text_hash TEXT NOT NULL, embedding BLOB NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (model, text_hash));\
             INSERT INTO index_meta VALUES ('schema_version', '4'), ('model_name', 'example/same'), ('dim', '4'), ('pooling', 'mean');",
        )
        .unwrap();
        c.execute(
            "INSERT INTO embed_cache VALUES (?,?,?,?)",
            params![
                db::cache_model_key(&spec_mean),
                db::sha256_hex("v4 q"),
                db::vec_to_blob(&[1.0, 0.0, 0.0, 0.0]),
                "2026-12-11"
            ],
        )
        .unwrap();
    }
    let bank_files = [f_bank];
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&ef_mean),
        },
        &IndexOverrides {
            db_path: Some(&v4),
            files: Some(&bank_files),
            spec: Some(&spec_mean),
            ..Default::default()
        },
    )
    .unwrap();
    let c4 = db::open_db(&v4, false).unwrap();
    let row: (i64, i64, String) = c4
        .query_row("SELECT start_line, end_line, tier FROM chunks", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .unwrap();
    assert_eq!(row, (1, 3, "bank".to_string()));
    let (v4q, hit) = db::get_cached_query_embedding_with_spec(
        &c4,
        "v4 q",
        &spec_mean,
        None,
        Some(&ef_cls),
        true,
    )
    .unwrap();
    assert!(hit && close_f32(&v4q, &[1.0, 0.0, 0.0, 0.0]));
}

#[test]
fn full_rebuild_recovers_corrupt_notadb_and_quarantine_helper() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    fs::create_dir_all(root.join("memory")).unwrap();
    let f1 = root.join("memory/2026-12-09.md");
    fs::write(&f1, "# Recovery\nClean rebuilt note.\n").unwrap();
    let cfg = cfg_for(&root, &base, None, None);
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let (_, embed_fn) = dummy_embed(8);
    let files = [f1];

    // 1. SQLITE_NOTADB + stale WAL/SHM sidecars
    let db_bad = base.join("notadb.db");
    fs::write(&db_bad, b"not a valid sqlite database file at all").unwrap();
    fs::write(base.join("notadb.db-wal"), b"stale wal").unwrap();
    fs::write(base.join("notadb.db-shm"), b"stale shm").unwrap();
    let res = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_bad),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res.total_chunks, 1);
    assert!(!base.join("notadb.db-wal").exists() && !base.join("notadb.db-shm").exists());
    assert!(fs::read_dir(&base).unwrap().flatten().all(|e| {
        !e.file_name()
            .to_string_lossy()
            .starts_with(".notadb.db.corrupt-")
    }));
    assert_eq!(
        db::inspect_index_status_with_spec(&cfg, &db_bad, &files, &spec, true, 50_000).unwrap()["fts_ok"],
        true
    );

    // 2. Truncated DB file
    let db_trunc = base.join("trunc.db");
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_trunc),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    let raw = fs::read(&db_trunc).unwrap();
    fs::write(&db_trunc, &raw[..200]).unwrap();
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_trunc),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        db::inspect_index_status_with_spec(&cfg, &db_trunc, &files, &spec, true, 50_000).unwrap()["fts_ok"],
        true
    );

    // 3. Quarantine helper: moves all sidecars, refuses directories, retains quarantine on double-failure
    let target = base.join("idx.db");
    let stage = base.join("idx.db.stage");
    fs::write(&target, b"BAD_MAIN").unwrap();
    for sfx in ["-wal", "-shm", "-journal"] {
        fs::write(base.join(format!("idx.db{sfx}")), format!("BAD{sfx}")).unwrap();
    }
    fs::write(&stage, b"GOOD_STAGE").unwrap();
    db::quarantine_and_replace(&stage, &target).unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"GOOD_STAGE");
    assert!(
        ["-wal", "-shm", "-journal"]
            .iter()
            .all(|s| !base.join(format!("idx.db{s}")).exists())
    );

    let dir_target = base.join("dir_guard.db");
    let dir_stage = base.join("dir_guard.stage");
    fs::write(&dir_target, b"ORIG_DB").unwrap();
    fs::write(&dir_stage, b"NEW_DB").unwrap();
    let shm_dir = base.join("dir_guard.db-shm");
    fs::create_dir(&shm_dir).unwrap();
    fs::write(shm_dir.join("precious.txt"), "keep-me").unwrap();
    assert!(db::quarantine_and_replace(&dir_stage, &dir_target).is_err());
    assert_eq!(
        fs::read_to_string(shm_dir.join("precious.txt")).unwrap(),
        "keep-me"
    );
    assert_eq!(fs::read(&dir_target).unwrap(), b"ORIG_DB");

    let ft = base.join("double_fail.db");
    let fw = base.join("double_fail.db-wal");
    let fs_stage = base.join("double_fail.stage");
    fs::write(&ft, b"RECOVERABLE_MAIN").unwrap();
    fs::write(&fw, b"RECOVERABLE_WAL").unwrap();
    fs::write(&fs_stage, b"UNPUBLISHED_STAGE").unwrap();
    let err = db::quarantine_and_replace_with(&fs_stage, &ft, |src, dst| {
        if src == fs_stage && dst == ft {
            return Err(std::io::Error::other("injected publish failure"));
        }
        if dst == ft
            && src
                .parent()
                .and_then(|p| p.file_name())
                .is_some_and(|n| n.to_string_lossy().starts_with(".double_fail.db.corrupt-"))
        {
            return Err(std::io::Error::other("injected restore failure"));
        }
        fs::rename(src, dst)
    })
    .unwrap_err();
    assert!(
        err.to_string().contains("quarantined copies retained at"),
        "{err}"
    );
    assert_eq!(fs::read(&fw).unwrap(), b"RECOVERABLE_WAL");
}

#[test]
fn backup_wal_8k_reader_deadline_and_delete_mode_portability() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    fs::create_dir_all(root.join("memory")).unwrap();
    let f1 = root.join("memory/2026-12-09.md");
    fs::write(&f1, "# Portable\nSingle read-only file test.\n").unwrap();
    let cfg = cfg_for(&root, &base, None, None);
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let (_, embed_fn) = dummy_embed(8);
    let files = [f1.clone()];

    // 1. Freshly staged index is DELETE mode (header bytes 18..20 == [1, 1]) and readable in read-only dir
    let ro_dir = base.join("ro_dist");
    fs::create_dir(&ro_dir).unwrap();
    let ro_db = ro_dir.join("index.db");
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&ro_db),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(&fs::read(&ro_db).unwrap()[18..20], &[1, 1]);
    fs::create_dir(ro_dir.join("index.db-shm")).unwrap();
    fs::set_permissions(&ro_db, fs::Permissions::from_mode(0o444)).unwrap();
    fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o555)).unwrap();
    let ro_conn = db::open_db(&ro_db, false).unwrap();
    let jm: String = ro_conn
        .query_row("PRAGMA journal_mode", [], |r| r.get(0))
        .unwrap();
    assert_eq!(jm.to_lowercase(), "delete");
    assert_eq!(
        ro_conn
            .query_row("SELECT heading FROM chunks", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "Portable"
    );
    drop(ro_conn);
    fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(&ro_db, fs::Permissions::from_mode(0o644)).unwrap();

    // 2. 8 KiB WAL destination with open WAL reader keeps page_size=8192 and WAL mode
    let db_8k = base.join("wal8k.db");
    {
        let c = Connection::open(&db_8k).unwrap();
        c.execute_batch("PRAGMA page_size=8192; PRAGMA journal_mode=WAL; CREATE TABLE legacy(v TEXT); INSERT INTO legacy VALUES ('old8k');").unwrap();
    }
    let wal_reader = Connection::open(&db_8k).unwrap();
    wal_reader.execute_batch("BEGIN;").unwrap();
    assert_eq!(
        wal_reader
            .query_row("SELECT v FROM legacy", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "old8k"
    );
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_8k),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    let c8 = Connection::open(&db_8k).unwrap();
    assert_eq!(
        c8.query_row("PRAGMA page_size", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        8192
    );
    assert_eq!(
        c8.query_row("PRAGMA journal_mode", [], |r| r.get::<_, String>(0))
            .unwrap()
            .to_lowercase(),
        "wal"
    );
    assert_eq!(
        c8.query_row("SELECT heading FROM chunks", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "Portable"
    );
    assert_eq!(
        wal_reader
            .query_row("SELECT v FROM legacy", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "old8k"
    );
    drop(wal_reader);

    // 3. Monotonic deadline on writer contention
    let db_lock = base.join("locked.db");
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_lock),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    drop(db::open_db(&db_lock, true).unwrap());
    let b_locked = Arc::new(Barrier::new(2));
    let b_release = Arc::new(Barrier::new(2));
    let bl = b_locked.clone();
    let br = b_release.clone();
    let db_lock2 = db_lock.clone();
    let th = std::thread::spawn(move || {
        let w = Connection::open(&db_lock2).unwrap();
        w.execute_batch("BEGIN IMMEDIATE;").unwrap();
        bl.wait();
        br.wait();
        let _ = w.execute_batch("ROLLBACK;");
    });
    b_locked.wait();
    let t0 = Instant::now();
    let err = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_lock),
            files: Some(&files),
            spec: Some(&spec),
            busy_timeout_ms: Some(40),
        },
    )
    .unwrap_err();
    let elapsed = t0.elapsed();
    b_release.wait();
    th.join().unwrap();
    assert!(
        matches!(err, Error::Sqlite(ref e) if db::is_write_contention(e)),
        "{err}"
    );
    assert!(elapsed < Duration::from_millis(500), "took {elapsed:?}");

    // 4. Incremental update preserves DELETE mode and waits for an active reader
    let db_del = base.join("fresh_del.db");
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_del),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    fs::write(&f1, "# V2\nUpdated note.\n").unwrap();
    bump_mtime(&f1, 2);
    let b_rd = Arc::new(Barrier::new(2));
    let b_rd2 = b_rd.clone();
    let db_del2 = db_del.clone();
    let th2 = std::thread::spawn(move || {
        let r = db::open_db(&db_del2, false).unwrap();
        db::read_snapshot(&r, || {
            assert_eq!(
                r.query_row("SELECT heading FROM chunks", [], |r| r.get::<_, String>(0))
                    .unwrap(),
                "Portable"
            );
            b_rd2.wait();
            std::thread::sleep(Duration::from_millis(80));
            assert_eq!(
                r.query_row("SELECT heading FROM chunks", [], |r| r.get::<_, String>(0))
                    .unwrap(),
                "Portable"
            );
            Ok(())
        })
        .unwrap();
    });
    b_rd.wait();
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            db_path: Some(&db_del),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    th2.join().unwrap();
    let c_after = Connection::open(&db_del).unwrap();
    assert_eq!(
        c_after
            .query_row("PRAGMA journal_mode", [], |r| r.get::<_, String>(0))
            .unwrap()
            .to_lowercase(),
        "delete"
    );
    assert_eq!(
        c_after
            .query_row("SELECT heading FROM chunks", [], |r| r.get::<_, String>(0))
            .unwrap(),
        "V2"
    );
}

#[test]
fn tier_drift_path_alias_dedup_and_refresh_only_mismatch() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let fa = mem.join("summary_a.md");
    let fb = mem.join("summary_b.md");
    fs::write(&fa, "# A\nSummary A body.\n").unwrap();
    fs::write(&fb, "# B\nSummary B body.\n").unwrap();

    let spec_a = dummy_spec(4, "dummy-a", "example/a", "mean");
    let spec_b = dummy_spec(4, "dummy-b", "example/b", "mean");
    let (calls, embed_fn) = dummy_embed(4);
    let cfg_a = cfg_for(&root, &base, Some(&fa), None);
    let db_path = cfg_a.db_path();
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg_a,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            spec: Some(&spec_a),
            ..Default::default()
        },
    )
    .unwrap();
    let calls_first = calls.lock().unwrap().len();

    // Switching memory_file detects tier drift without re-embedding
    let cfg_b = cfg_for(&root, &base, Some(&fb), None);
    let conn = db::open_db(&db_path, false).unwrap();
    let st = db::inspect_staleness(&conn, &cfg_b).unwrap();
    let mut stale = st.stale_files;
    stale.sort();
    assert_eq!(stale, ["memory/summary_a.md", "memory/summary_b.md"]);
    drop(conn);

    let res = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg_b,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            spec: Some(&spec_a),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res.new_chunks, 0);
    assert_eq!(calls.lock().unwrap().len(), calls_first);
    let conn = db::open_db(&db_path, false).unwrap();
    let mut stmt = conn
        .prepare("SELECT path, tier FROM chunks ORDER BY path")
        .unwrap();
    let tiers: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(
        tiers,
        vec![
            ("memory/summary_a.md".into(), "other".into()),
            ("memory/summary_b.md".into(), "evergreen".into())
        ]
    );
    drop(stmt);
    drop(conn);

    // Path alias deduplication
    fs::write(&fa, "# A\nSecond version with more text.\n").unwrap();
    bump_mtime(&fa, 2);
    let alias = mem.join("..").join("memory").join("summary_a.md");
    let alias_files = [fa.clone(), alias];
    let res_alias = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg_b,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            files: Some(&alias_files),
            spec: Some(&spec_a),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(res_alias.files_indexed, 1);

    // refresh_only NEVER turns model mismatch into a rebuild
    fs::write(&fa, "# A\nEdited again.\n").unwrap();
    bump_mtime(&fa, 4);
    let err = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg_b,
            full: false,
            verbose: false,
            refresh_only: true,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            spec: Some(&spec_b),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::Schema(_)), "{err}");
    let conn = db::open_db(&db_path, false).unwrap();
    db::require_current_schema(&conn, Some(&spec_a), true, false).unwrap();
}

#[test]
fn opens_python_created_index_without_false_staleness() {
    let py_root = Path::new("/tmp/mboost-bench-py");
    let py_db = py_root.join(".mboost/index.db");
    if !py_db.is_file() {
        return;
    }
    let (_t, base) = tmp();
    let db_copy = base.join("index.db");
    fs::copy(&py_db, &db_copy).unwrap();
    let cfg = cfg_for(py_root, py_root, None, None);
    let conn = db::open_db(&db_copy, false).unwrap();
    let spec = cfg.model_spec().unwrap();
    let meta = db::require_current_schema(&conn, Some(&spec), true, false).unwrap();
    assert_eq!(meta.get("schema_version").map(String::as_str), Some("5"));
    assert_eq!(
        meta.get("model_name").map(String::as_str),
        Some("intfloat/multilingual-e5-small")
    );
    let st = db::inspect_staleness(&conn, &cfg).unwrap();
    assert!(
        !st.is_stale(),
        "unexpected staleness on Python index: {st:?}"
    );
}

#[test]
fn fts_only_index_works_offline_and_supports_dual_fts5_search() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let empty_cache = base.join("empty-model-cache");
    fs::create_dir_all(&empty_cache).unwrap();

    let f1 = mem.join("2026-12-01.md");
    fs::write(
        &f1,
        "---\naliases:\n  - kitakaze-ops\n---\n# 運用手順\n北風クラウドの設定手順書を作成した。\n",
    )
    .unwrap();
    let f2 = mem.join("2026-12-02.md");
    fs::write(&f2, "# Harbour\nPort logistics dispatch checklist.\n").unwrap();

    let cfg = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        model_cache: Some(empty_cache.to_string_lossy().into_owned()),
        cwd: Some(base.clone()),
        ..Default::default()
    })
    .unwrap();

    let summary = db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap();
    assert_eq!(summary.model, FTS_ONLY_MODEL_NAME);
    assert_eq!(summary.model_key, FTS_ONLY_MODEL_NAME);
    assert_eq!(summary.dim, 0);
    assert_eq!(summary.files_indexed, 2);
    assert!(summary.total_chunks >= 2);

    let conn = db::open_db(&cfg.db_path(), false).unwrap();
    let meta = db::require_current_schema(&conn, None, false, false).unwrap();
    assert_eq!(meta.get("schema_version").map(String::as_str), Some("5"));
    assert_eq!(
        meta.get("model_name").map(String::as_str),
        Some(FTS_ONLY_MODEL_NAME)
    );
    assert_eq!(meta.get("dim").map(String::as_str), Some("0"));
    assert_eq!(meta.get("pooling").map(String::as_str), Some("none"));

    let max_blob: i64 = conn
        .query_row("SELECT MAX(length(embedding)) FROM chunks", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(max_blob, 0, "fts-only chunks must store empty blobs");

    let fts_opts = SearchOptions {
        fts_only: true,
        ..Default::default()
    };
    let cjk_hits = search::hybrid_search(&conn, "北風クラウド", &fts_opts, &cfg, None).unwrap();
    assert_eq!(cjk_hits.len(), 1);
    assert_eq!(cjk_hits[0]["path"], "memory/2026-12-01.md");

    let alias_hits = search::hybrid_search(&conn, "kitakaze-ops", &fts_opts, &cfg, None).unwrap();
    assert_eq!(alias_hits.len(), 1);
    assert_eq!(alias_hits[0]["path"], "memory/2026-12-01.md");
}

#[test]
fn fts_only_incremental_refresh_handles_edit_and_delete() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let f1 = mem.join("2026-12-01.md");
    let f2 = mem.join("2026-12-02.md");
    fs::write(
        &f1,
        "# Alpha\nUnchanged paragraph alpha.\n\n## Beta\nInitial beta text.\n",
    )
    .unwrap();
    fs::write(&f2, "# Gamma\nTemporary gamma note to delete.\n").unwrap();

    let cfg = cfg_for(&root, &base, None, None);
    let r1 = db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap();
    assert_eq!(r1.files_indexed, 2);

    fs::write(
        &f1,
        "# Alpha\nUnchanged paragraph alpha.\n\n## Beta\nUpdated beta with obsidian-signal.\n",
    )
    .unwrap();
    bump_mtime(&f1, 2);
    fs::remove_file(&f2).unwrap();

    let r2 = db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap();
    assert_eq!(r2.model, FTS_ONLY_MODEL_NAME);
    assert_eq!(r2.dim, 0);
    assert_eq!(r2.files_indexed, 1);
    assert_eq!(r2.files_deleted, 1);
    assert_eq!(r2.reused_chunks, 1);
    assert_eq!(r2.new_chunks, 1);

    let conn = db::open_db(&cfg.db_path(), false).unwrap();
    let fts_opts = SearchOptions {
        fts_only: true,
        ..Default::default()
    };
    let hit = search::hybrid_search(&conn, "obsidian-signal", &fts_opts, &cfg, None).unwrap();
    assert_eq!(hit.len(), 1);
    assert_eq!(hit[0]["path"], "memory/2026-12-01.md");
    let gone = search::hybrid_search(&conn, "Temporary gamma", &fts_opts, &cfg, None).unwrap();
    assert!(gone.is_empty());
}

#[test]
fn fts_only_refuses_accidental_hybrid_downgrade_and_allows_full_rebuild() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let f1 = mem.join("2026-12-01.md");
    fs::write(&f1, "# Hybrid\nVector indexed note.\n").unwrap();

    let cfg = cfg_for(&root, &base, None, None);
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let (_, embed_fn) = dummy_embed(8);

    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();

    // Incremental fts_only on hybrid DB must fail without wiping hybrid vectors.
    let err = db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap_err();
    match &err {
        Error::Schema(msg) => {
            assert!(
                msg.contains("example/dummy") && msg.contains("--full"),
                "unexpected schema message: {msg}"
            );
        }
        other => panic!("expected Error::Schema, got {other:?}"),
    }
    let conn = db::open_db(&cfg.db_path(), false).unwrap();
    db::require_current_schema(&conn, Some(&spec), true, false).unwrap();
    let blob_len: i64 = conn
        .query_row("SELECT length(embedding) FROM chunks LIMIT 1", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(blob_len, 32);
    drop(conn);

    // Explicit --full rebuild to fts-only succeeds offline.
    let rebuilt = db::index_files(&IndexOptions {
        cfg: &cfg,
        full: true,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap();
    assert_eq!(rebuilt.model, FTS_ONLY_MODEL_NAME);
    assert_eq!(rebuilt.dim, 0);
    let conn = db::open_db(&cfg.db_path(), false).unwrap();
    let meta = db::require_current_schema(&conn, None, false, false).unwrap();
    assert_eq!(
        meta.get("model_name").map(String::as_str),
        Some(FTS_ONLY_MODEL_NAME)
    );
    let blob_len: i64 = conn
        .query_row("SELECT length(embedding) FROM chunks LIMIT 1", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(blob_len, 0);
}

#[test]
fn fts_only_upgrades_seamlessly_to_hybrid_and_blocks_refresh_only() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let f1 = mem.join("2026-12-01.md");
    fs::write(&f1, "# Upgrade\nUpgrade from fts-only to hybrid.\n").unwrap();

    let cfg = cfg_for(&root, &base, None, None);
    let spec = dummy_spec(8, "dummy", "example/dummy", "mean");
    let (_, embed_fn) = dummy_embed(8);

    db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap();

    // refresh_only: true refuses implicit upgrade and preserves fts-only DB.
    let err = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: true,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::Schema(_)), "{err:?}");

    // Regular hybrid index_files upgrades via staged full rebuild.
    let upgraded = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_fn),
        },
        &IndexOverrides {
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(upgraded.model, "example/dummy");
    assert_eq!(upgraded.dim, 8);
    let conn = db::open_db(&cfg.db_path(), false).unwrap();
    db::require_current_schema(&conn, Some(&spec), true, false).unwrap();
    let blob_len: i64 = conn
        .query_row("SELECT length(embedding) FROM chunks LIMIT 1", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(blob_len, 32);
}

#[test]
fn fts_only_status_reports_zero_dim_without_model_cache_missing_warning() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let empty_cache = base.join("empty-cache");
    fs::create_dir_all(&empty_cache).unwrap();
    let f1 = mem.join("2026-12-01.md");
    fs::write(&f1, "# Status\nOffline fts-only status note.\n").unwrap();

    let cfg = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        model_cache: Some(empty_cache.to_string_lossy().into_owned()),
        cwd: Some(base.clone()),
        ..Default::default()
    })
    .unwrap();

    db::index_files(&IndexOptions {
        cfg: &cfg,
        full: false,
        verbose: false,
        refresh_only: false,
        fts_only: true,
        embed_fn: None,
    })
    .unwrap();

    let idx = db::inspect_index_status(&cfg, std::slice::from_ref(&f1), true).unwrap();
    assert_eq!(idx["model_name"], FTS_ONLY_MODEL_NAME);
    assert_eq!(idx["dim"], 0);
    assert_eq!(idx["pooling"], "none");
    assert_eq!(idx["fts_ok"], true);

    let st = lint::collect_status(&cfg, true, None).unwrap();
    assert_eq!(st["index"]["model_name"], FTS_ONLY_MODEL_NAME);
    assert_eq!(st["index"]["dim"], 0);
    assert!(
        !st["model_cache"]["missing"].as_array().unwrap().is_empty(),
        "model_cache object should remain intact"
    );
    let warnings: Vec<&str> = st["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(
        !warnings.iter().any(|w| w.contains("model-cache missing")),
        "unexpected model-cache missing warning for fts-only index: {warnings:?}"
    );
}

#[test]
fn preset_model_mismatch_diagnostics_and_silent_switch_guard() {
    let (_t, base) = tmp();
    let root = base.join("vault");
    let mem = root.join("memory");
    fs::create_dir_all(&mem).unwrap();
    let f1 = mem.join("2026-12-01.md");
    fs::write(&f1, "# Gemma\nLegacy v0.3.1 embeddinggemma-300m note.\n").unwrap();

    let cfg_default = cfg_for(&root, &base, None, None);
    let cfg_gemma = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        model: Some("embeddinggemma-300m".into()),
        cwd: Some(base.clone()),
        ..Default::default()
    })
    .unwrap();
    let spec_gemma = cfg_gemma.model_spec().unwrap();
    let spec_default = cfg_default.model_spec().unwrap();
    let (_, embed_768) = dummy_embed(768);
    let (_, embed_384) = dummy_embed(384);
    let files = [f1];

    // Build an existing v5 hybrid index with embeddinggemma-300m (768d, sentence)
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg_gemma,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_768),
        },
        &IndexOverrides {
            files: Some(&files),
            spec: Some(&spec_gemma),
            ..Default::default()
        },
    )
    .unwrap();

    // Schema check under default (multilingual-e5-small) gives preset-aware actionable guidance
    let conn = db::open_db(&cfg_default.db_path(), false).unwrap();
    let err = db::require_current_schema(&conn, Some(&spec_default), true, false).unwrap_err();
    let msg = match err {
        Error::Schema(m) => m,
        other => panic!("expected Error::Schema, got {other:?}"),
    };
    for needle in [
        "model/dim/pooling",
        "embeddinggemma-300m",
        "google/embeddinggemma-300m",
        "multilingual-e5-small",
        "(default)",
        "--model embeddinggemma-300m",
        "mboost.toml",
        "mboost index --full --model multilingual-e5-small",
    ] {
        assert!(msg.contains(needle), "missing {needle:?} in: {msg}");
    }
    // Non-default target model (e.g. ruri-v3-30m) must also include --model in the rebuild hint
    let spec_ruri = config::active_model_spec(Some("ruri-v3-30m")).unwrap();
    let ruri_err = db::require_current_schema(&conn, Some(&spec_ruri), true, false)
        .unwrap_err()
        .to_string();
    assert!(
        ruri_err.contains("mboost index --full --model ruri-v3-30m"),
        "rebuild hint dropped non-default model flag: {ruri_err}"
    );
    drop(conn);

    // Incremental index without --full refuses silent switch and preserves embeddinggemma-300m DB
    let err = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg_default,
            full: false,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_384),
        },
        &IndexOverrides {
            files: Some(&files),
            spec: Some(&spec_default),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::Schema(ref m) if m.contains("--model embeddinggemma-300m") && m.contains("mboost.toml")),
        "{err}"
    );
    let conn = db::open_db(&cfg_default.db_path(), false).unwrap();
    let meta = db::require_current_schema(&conn, Some(&spec_gemma), true, false).unwrap();
    assert_eq!(
        meta.get("model_name").map(String::as_str),
        Some("google/embeddinggemma-300m")
    );
    assert_eq!(meta.get("dim").map(String::as_str), Some("768"));
    drop(conn);

    // collect_status reports active model preset (default vs non-default)
    let st_default = lint::collect_status(&cfg_default, false, None).unwrap();
    assert_eq!(st_default["model"]["key"], config::DEFAULT_MODEL);
    assert_eq!(st_default["model"]["dim"], 384);
    assert_eq!(st_default["model"]["pooling"], "mean");
    assert_eq!(st_default["model"]["is_default"], true);

    let st_gemma = lint::collect_status(&cfg_gemma, false, None).unwrap();
    assert_eq!(st_gemma["model"]["key"], "embeddinggemma-300m");
    assert_eq!(st_gemma["model"]["dim"], 768);
    assert_eq!(st_gemma["model"]["pooling"], "sentence");
    assert_eq!(st_gemma["model"]["is_default"], false);

    // Explicit full: true rebuilds cleanly to the default model
    let rebuilt = db::index_files_ext(
        &IndexOptions {
            cfg: &cfg_default,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&embed_384),
        },
        &IndexOverrides {
            files: Some(&files),
            spec: Some(&spec_default),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rebuilt.model_key, config::DEFAULT_MODEL);
    assert_eq!(rebuilt.dim, 384);
}
