//! Port of tests/test_embeddings.py (offline) plus one #[ignore]d real-model parity check.
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, Mutex};

use mboost::config::{self, LoadOpts, ModelSpec};
use mboost::embeddings::{self, Role};

fn spec(key: &str, onnx: &str, tok: &str, dim: usize, pooling: &str) -> ModelSpec {
    let mut s = config::active_model_spec(Some("multilingual-e5-small")).unwrap();
    s.key = key.into();
    s.name = format!("example/{key}");
    s.repo_id = format!("example/{key}");
    s.onnx_file = onnx.into();
    s.tokenizer_file = tok.into();
    s.dim = dim;
    s.pooling = pooling.into();
    s.cache_dir_name = String::new();
    s
}

const MIN_TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
"model":{"type":"WordLevel","vocab":{"[UNK]":0,"aurora":1},"unk_token":"[UNK]"}}"#;

/// Tiny HTTP/1.1 server answering `GET /<path>` from `files` (404 otherwise); counts requests.
fn serve(files: HashMap<String, Vec<u8>>) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen2 = seen.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                    break;
                }
            }
            seen2.lock().unwrap().push(path.clone());
            let mut s = stream;
            match files.get(&path) {
                Some(body) => {
                    write!(
                        s,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    s.write_all(body).unwrap();
                }
                None => write!(
                    s,
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .unwrap(),
            }
        }
    });
    (addr, seen)
}

#[test]
fn normalize_vector_edge_cases() {
    let v = embeddings::normalize_vector(&[3.0, 4.0]);
    assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    assert!(
        embeddings::normalize_vector(&[0.0; 4])
            .iter()
            .all(|x| *x == 0.0)
    );
    assert_eq!(
        embeddings::normalize_vector(&[1.0, f32::NAN, 2.0]),
        vec![0.0; 3]
    );
    assert_eq!(
        embeddings::normalize_vector(&[f32::INFINITY, 1.0]),
        vec![0.0; 2]
    );
    assert!(embeddings::normalize_vector(&[]).is_empty());
}

#[test]
fn inspect_model_cache_health() {
    let tmp = tempfile::tempdir().unwrap();
    let sp = config::active_model_spec(Some("static-embedding-japanese")).unwrap();
    let st = embeddings::inspect_model_cache_in(&sp, tmp.path());
    assert_eq!(st["ok"], false);
    assert_eq!(st["missing"].as_array().unwrap().len(), 2);

    let (mdir, onnx_p, tok_p) = embeddings::model_cache_paths_in(&sp, tmp.path());
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::write(&onnx_p, b"onnx-payload").unwrap();
    std::fs::write(&tok_p, "{}").unwrap();
    let st = embeddings::inspect_model_cache_in(&sp, tmp.path());
    assert_eq!(st["ok"], true);
    assert_eq!(st["missing"], serde_json::json!([]));
    assert_eq!(st["residue"], serde_json::json!([]));
    assert!(st["size_bytes"].as_u64().unwrap() > 0);
    assert_eq!(
        st["onnx_file"],
        onnx_p.file_name().unwrap().to_string_lossy().as_ref()
    );

    std::fs::write(mdir.join("partial.onnx.incomplete"), b"partial").unwrap();
    std::fs::create_dir(tmp.path().join(".dl-orphan")).unwrap();
    let st = embeddings::inspect_model_cache_in(&sp, tmp.path());
    assert_eq!(st["ok"], false);
    let res: Vec<String> = st["residue"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect();
    assert!(res.iter().any(|r| r.contains("incomplete")));
    assert!(res.iter().any(|r| r.contains(".dl-orphan")));
}

#[test]
fn shared_cache_dir_and_app_config_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(tmp.path().to_string_lossy().into_owned()),
        model: Some("static-embedding-japanese-1024".into()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    let sp = cfg.model_spec().unwrap();
    let (mdir, onnx, tok) = embeddings::model_cache_paths(&sp, &cfg);
    assert_eq!(mdir, cfg.model_cache.join("static-embedding-japanese"));
    assert_eq!(tok.file_name().unwrap(), "tokenizer.json");
    assert!(onnx.parent() == Some(mdir.as_path()));
    let st = embeddings::inspect_model_cache(&cfg).unwrap();
    assert_eq!(st["cache_dir"], cfg.model_cache.to_string_lossy().as_ref());
    assert_eq!(st["ok"], false);
    assert_eq!(
        embeddings::role_prefix(
            &config::active_model_spec(Some("ruri-v3-30m")).unwrap(),
            Role::Query
        ),
        "検索クエリ: "
    );
    assert!(
        embeddings::embed_texts(&[], Role::Query, &cfg)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn ensure_model_files_download_validate_and_cleanup() {
    let mut files = HashMap::new();
    files.insert(
        "/example/aurora-demo/resolve/main/onnx/model.onnx".to_string(),
        b"model-bytes".to_vec(),
    );
    files.insert(
        "/example/aurora-demo/resolve/main/tokenizer.json".to_string(),
        MIN_TOKENIZER.as_bytes().to_vec(),
    );
    files.insert(
        "/example/gemma-sidecar-demo/resolve/deadbeef1234567890/onnx/model_quantized.onnx"
            .to_string(),
        b"gemma-graph".to_vec(),
    );
    files.insert(
        "/example/gemma-sidecar-demo/resolve/deadbeef1234567890/onnx/model_quantized.onnx_data"
            .to_string(),
        b"sidecar-weights".to_vec(),
    );
    files.insert(
        "/example/gemma-sidecar-demo/resolve/deadbeef1234567890/tokenizer.json".to_string(),
        MIN_TOKENIZER.as_bytes().to_vec(),
    );
    files.insert(
        "/example/aurora-bad/resolve/main/onnx/m.onnx".to_string(),
        Vec::new(),
    );
    files.insert(
        "/example/aurora-badtok/resolve/main/onnx/m.onnx".to_string(),
        b"x".to_vec(),
    );
    files.insert(
        "/example/aurora-badtok/resolve/main/tokenizer.json".to_string(),
        b"not-valid-tokenizer-json".to_vec(),
    );
    let (endpoint, seen) = serve(files);
    // SAFETY: only this test reads HF_ENDPOINT; no other test touches the network.
    unsafe { std::env::set_var("HF_ENDPOINT", &endpoint) };
    let tmp = tempfile::tempdir().unwrap();

    let sp = spec(
        "aurora-demo",
        "onnx/model.onnx",
        "tokenizer.json",
        4,
        "mean",
    );
    let (onnx, tok) = embeddings::ensure_model_files_in(&sp, tmp.path()).unwrap();
    assert!(onnx.is_file() && tok.is_file());
    assert_eq!(std::fs::read(&onnx).unwrap(), b"model-bytes");
    assert_eq!(seen.lock().unwrap().len(), 2);
    assert_eq!(
        embeddings::inspect_model_cache_in(&sp, tmp.path())["residue"],
        serde_json::json!([])
    );
    // Second call uses cached files without any request
    embeddings::ensure_model_files_in(&sp, tmp.path()).unwrap();
    assert_eq!(seen.lock().unwrap().len(), 2);

    // 2. Test external-weights sidecar (.onnx_data) + pinned revision download URL
    let rev = "deadbeef1234567890";
    let mut gemma = spec(
        "gemma-sidecar-demo",
        "onnx/model_quantized.onnx",
        "tokenizer.json",
        768,
        "sentence",
    );
    gemma.onnx_data_file = "onnx/model_quantized.onnx_data".into();
    gemma.revision = rev.into();
    let seen_before = seen.lock().unwrap().len();
    let (go, gt) = embeddings::ensure_model_files_in(&gemma, tmp.path()).unwrap();
    let gd = embeddings::onnx_data_path(&gemma, &go).unwrap();
    assert!(go.is_file() && gt.is_file() && gd.is_file());
    assert_eq!(std::fs::read(&gd).unwrap(), b"sidecar-weights");
    let reqs: Vec<String> = seen.lock().unwrap()[seen_before..].to_vec();
    assert_eq!(reqs.len(), 3);
    assert!(reqs.iter().all(|r| r.contains(&format!("/resolve/{rev}/"))));
    assert_eq!(
        embeddings::inspect_model_cache_in(&gemma, tmp.path())["ok"],
        true
    );
    std::fs::remove_file(&gd).unwrap();
    let st_miss = embeddings::inspect_model_cache_in(&gemma, tmp.path());
    assert_eq!(st_miss["ok"], false);
    assert_eq!(
        st_miss["missing"],
        serde_json::json!(["model_quantized.onnx_data"])
    );

    let bad = spec("aurora-bad", "onnx/m.onnx", "tokenizer.json", 4, "mean");
    let err = embeddings::ensure_model_files_in(&bad, tmp.path())
        .unwrap_err()
        .to_string();
    assert!(err.contains("empty"), "{err}");
    assert_eq!(
        embeddings::inspect_model_cache_in(&bad, tmp.path())["residue"],
        serde_json::json!([])
    );

    let badtok = spec("aurora-badtok", "onnx/m.onnx", "tokenizer.json", 4, "mean");
    let err = embeddings::ensure_model_files_in(&badtok, tmp.path())
        .unwrap_err()
        .to_string();
    assert!(err.contains("tokenizer"), "{err}");
    let (_, _, tok_p) = embeddings::model_cache_paths_in(&badtok, tmp.path());
    assert!(!tok_p.exists());
    assert_eq!(
        embeddings::inspect_model_cache_in(&badtok, tmp.path())["residue"],
        serde_json::json!([])
    );

    let missing = spec("aurora-404", "onnx/m.onnx", "tokenizer.json", 4, "mean");
    assert!(embeddings::ensure_model_files_in(&missing, tmp.path()).is_err());
    assert_eq!(
        embeddings::inspect_model_cache_in(&missing, tmp.path())["residue"],
        serde_json::json!([])
    );
    unsafe { std::env::remove_var("HF_ENDPOINT") };
}

#[test]
fn batching_restores_order_with_length_sorted_batches() {
    let texts: Vec<String> = ["long aurora design note", "a", "medium"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut batches: Vec<Vec<String>> = Vec::new();
    let out = embeddings::encode_batched(&texts, 2, |b| {
        batches.push(b.to_vec());
        Ok(b.iter().map(|t| vec![t.chars().count() as f32]).collect())
    })
    .unwrap();
    assert_eq!(
        batches,
        vec![
            vec!["a".to_string(), "medium".to_string()],
            vec!["long aurora design note".to_string()]
        ]
    );
    assert_eq!(out, vec![vec![23.0], vec![1.0], vec![6.0]]);
    // ties keep input order (stable sort)
    let ties: Vec<String> = ["bb", "aa", "c"].iter().map(|s| s.to_string()).collect();
    let mut first = Vec::new();
    embeddings::encode_batched(&ties, 8, |b| {
        first = b.to_vec();
        Ok(vec![vec![0.0]; b.len()])
    })
    .unwrap();
    assert_eq!(first, ["c", "bb", "aa"]);
}

#[test]
fn pooling_matryoshka_mean_cls_and_validation() {
    // 2-D output: already pooled, truncated to dim and normalised
    let data2 = [3.0, 4.0, 0.0, 0.0, 999.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let v = embeddings::pool_output(&[2, 6], &data2, &[], "mean", 4).unwrap();
    assert_eq!(v[0], vec![0.6, 0.8, 0.0, 0.0]);
    assert_eq!(v[1], vec![0.0; 4]);

    // 3-D: masked token (attention_mask == 0) excluded from mean pooling
    let mut data3 = vec![1.0f32; 3 * 4];
    data3[8..12].copy_from_slice(&[100.0; 4]);
    let v = embeddings::pool_output(&[1, 3, 4], &data3, &[1, 1, 0], "mean", 4).unwrap();
    assert!(v[0].iter().all(|x| (x - 0.5).abs() < 1e-6));

    // CLS takes token 0 directly
    let mut cls = vec![0.0f32; 12];
    cls[0..4].copy_from_slice(&[3.0, 4.0, 0.0, 0.0]);
    cls[4..8].copy_from_slice(&[0.0, 0.0, 10.0, 0.0]);
    cls[8..12].copy_from_slice(&[0.0, 0.0, 0.0, 99.0]);
    assert_eq!(
        embeddings::pool_output(&[1, 3, 4], &cls, &[1, 1, 0], "cls", 4).unwrap()[0],
        vec![0.6, 0.8, 0.0, 0.0]
    );
    assert!(embeddings::pool_output(&[1, 3, 4], &cls, &[1, 1, 0], "mean", 4).unwrap()[0][2] > 0.5);

    let err = embeddings::check_pooling(&spec("m3d-bad", "m.onnx", "tok.json", 4, "max"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("Unsupported pooling mode"));
    assert!(
        embeddings::check_pooling(&spec("sent-ok", "m.onnx", "tok.json", 4, "sentence")).is_ok()
    );
    assert!(embeddings::pool_output(&[1, 3, 4], &data3, &[1, 1, 0], "sentence", 4).is_err());
    let sent2 = embeddings::pool_output(&[2, 6], &data2, &[], "sentence", 4).unwrap();
    assert_eq!(sent2[0], vec![0.6, 0.8, 0.0, 0.0]);
    assert!(embeddings::pool_output(&[4], &[0.0; 4], &[], "mean", 4).is_err());
}

#[test]
fn embeddinggemma_preset_and_sidecar_paths() {
    let sp = config::active_model_spec(Some("embeddinggemma-300m")).unwrap();
    assert_eq!(sp.name, "google/embeddinggemma-300m");
    assert_eq!(sp.dim, 768);
    assert_eq!(sp.pooling, "sentence");
    assert_eq!(sp.onnx_data_file, "onnx/model_quantized.onnx_data");
    assert_eq!(sp.revision, "5090578d9565bb06545b4552f76e6bc2c93e4a66");
    assert_eq!(sp.query_prefix, "task: search result | query: ");
    assert_eq!(sp.passage_prefix, "title: none | text: ");

    let tmp = tempfile::tempdir().unwrap();
    let (mdir, onnx_p, tok_p) = embeddings::model_cache_paths_in(&sp, tmp.path());
    let data_p = embeddings::onnx_data_path(&sp, &onnx_p).unwrap();
    assert_eq!(data_p, mdir.join("model_quantized.onnx_data"));
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::write(&onnx_p, b"g").unwrap();
    std::fs::write(&tok_p, "{}").unwrap();
    let st = embeddings::inspect_model_cache_in(&sp, tmp.path());
    assert_eq!(st["ok"], false);
    assert_eq!(
        st["missing"],
        serde_json::json!(["model_quantized.onnx_data"])
    );
    std::fs::write(&data_p, b"w").unwrap();
    assert_eq!(
        embeddings::inspect_model_cache_in(&sp, tmp.path())["ok"],
        true
    );
}

/// Real model parity with the Python embedder (same batch of 2). Run: `cargo test --test embeddings_test -- --ignored`
#[test]
#[ignore]
fn real_e5_small_matches_python_reference() {
    let cache = std::env::var("MBOOST_MODEL_CACHE")
        .unwrap_or_else(|_| "/tmp/mboost-shared-model-cache".into());
    assert!(
        Path::new(&cache)
            .join("multilingual-e5-small/tokenizer.json")
            .is_file(),
        "warm model cache missing at {cache}"
    );
    let tmp = tempfile::tempdir().unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(tmp.path().to_string_lossy().into_owned()),
        model_cache: Some(cache),
        model: Some("multilingual-e5-small".into()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    let texts = vec![
        "query: Aurora release checklist".to_string(),
        "passage: 北風クラウドの構成".to_string(),
    ];
    let expected0 = [
        0.03019415f32,
        -0.03813266,
        -0.05204084,
        -0.06968307,
        0.04989811,
    ];
    let expected1 = [
        0.05871765f32,
        -0.00575408,
        -0.00861641,
        -0.05375855,
        0.06432796,
    ];
    let close = |a: &[f32], b: &[f32], tol: f32| a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol);
    // Exact reference batch: run the two already-prefixed texts together through the raw encoder.
    let raw = embeddings::embed_prefixed(&texts, &cfg).unwrap();
    assert_eq!(raw.len(), 2);
    assert_eq!(raw[0].len(), 384);
    assert_eq!(raw[1].len(), 384);
    assert!(
        close(&raw[0][..5], &expected0, 1e-6),
        "got {:?} vs {:?}",
        &raw[0][..5],
        expected0
    );
    assert!(
        close(&raw[1][..5], &expected1, 1e-6),
        "got {:?} vs {:?}",
        &raw[1][..5],
        expected1
    );
    // Also verify role-prefixed single calls return unit-norm 384-d vectors closely aligned with the batch outputs
    // (int8 dynamic quantization shifts activations slightly between batch=1 and batch=2: Python dot is ~0.996).
    let q = embeddings::embed_texts(&["Aurora release checklist".to_string()], Role::Query, &cfg)
        .unwrap();
    let p =
        embeddings::embed_texts(&["北風クラウドの構成".to_string()], Role::Passage, &cfg).unwrap();
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    assert_eq!(q[0].len(), 384);
    assert_eq!(p[0].len(), 384);
    assert!((norm(&q[0]) - 1.0).abs() < 1e-5);
    assert!((norm(&p[0]) - 1.0).abs() < 1e-5);
    assert!(dot(&q[0], &raw[0]) > 0.99, "dot={}", dot(&q[0], &raw[0]));
    assert!(dot(&p[0], &raw[1]) > 0.99, "dot={}", dot(&p[0], &raw[1]));
}
