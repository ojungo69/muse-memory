//! Port of tests/test_search.py (dual FTS5, CJK/English/Korean/Thai/diacritic/punctuation/NFKC query parsing,
//! confidence-gated RRF, explain fields, tier boosts, daily recency decay, filters, max_per_file pool widening,
//! snapshot isolation, and compatibility with Python-created index.db).
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::NaiveDate;
use mboost::config::{self, AppConfig, LoadOpts, ModelSpec};
use mboost::db::{self, IndexOptions, IndexOverrides};
use mboost::error::Error;
use mboost::search::{self, SearchOptions};
use rusqlite::params;
use serde_json::Value;

fn dummy_spec(dim: usize) -> ModelSpec {
    let mut s = config::active_model_spec(Some("multilingual-e5-small")).unwrap();
    s.key = "dummy".into();
    s.name = "example/dummy".into();
    s.repo_id = "example/dummy".into();
    s.onnx_file = "m.onnx".into();
    s.tokenizer_file = "tok.json".into();
    s.dim = dim;
    s.batch_size = 8;
    s.pooling = "mean".into();
    s.cache_dir_name.clear();
    s
}

fn tmp() -> (tempfile::TempDir, PathBuf) {
    let t = tempfile::tempdir().unwrap();
    let p = fs::canonicalize(t.path()).unwrap();
    (t, p)
}

fn setup_corpus(
    base: &Path,
    docs: &[(&str, &str)],
    vec_map: &[(&str, [f32; 4])],
) -> (PathBuf, AppConfig, ModelSpec) {
    let root = base.join("vault");
    let mut files = Vec::new();
    for (rel, content) in docs {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, content).unwrap();
        files.push(p);
    }
    let db_path = base.join("index.db");
    let spec = dummy_spec(4);
    let cfg = config::load_config(&LoadOpts {
        root: Some(root.to_string_lossy().into_owned()),
        cwd: Some(base.to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    let vm: Vec<(String, [f32; 4])> = vec_map
        .iter()
        .map(|(k, v)| ((*k).to_string(), *v))
        .collect();
    let embed_fn = move |texts: &[String]| {
        Ok(texts
            .iter()
            .map(|t| {
                for (k, v) in &vm {
                    if t.contains(k.as_str()) {
                        return v.to_vec();
                    }
                }
                vec![0.1, 0.1, 0.1, 0.1]
            })
            .collect())
    };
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
    (db_path, cfg, spec)
}

fn fts_opts() -> SearchOptions {
    SearchOptions {
        fts_only: true,
        ..Default::default()
    }
}

fn paths_of(hits: &[Value]) -> Vec<&str> {
    hits.iter().map(|h| h["path"].as_str().unwrap()).collect()
}

fn path_set(hits: &[Value]) -> HashSet<&str> {
    hits.iter().map(|h| h["path"].as_str().unwrap()).collect()
}

#[test]
fn always_on_cjk_short_and_mixed_queries() {
    let (_t, base) = tmp();
    let docs = [
        (
            "memory/2026-11-08.md",
            "# Northwind 登録\nNorthwind アカウントを新規作成した。Northwind 設定をメモ。Northwind 確認。\n",
        ),
        (
            "memory/2026-11-30.md",
            "# Northwind 修正\nNorthwind の権限設定修正を完了した。\n",
        ),
        (
            "memory/2026-11-28.md",
            "# 青葉電機 会議\n青葉電機との定例会議日程の案内が届いた。\n",
        ),
        (
            "memory/2026-11-25.md",
            "# 青葉電機 仕様\n青葉電機の仕様書を調査。青葉電機の納品条件確認。\n",
        ),
        (
            "memory/2026-12-01.md",
            "# 税務メモ\n確定申告と税の基本方針。AI会議の議事録テンプレート。\n",
        ),
    ];
    let (db_path, cfg, spec) = setup_corpus(&base, &docs, &[]);
    let conn = db::open_db(&db_path, false).unwrap();

    let r_nw = search::hybrid_search_with_spec(
        &conn,
        "Northwind 修正",
        &fts_opts(),
        Some(&cfg),
        &spec,
        None,
        None,
    )
    .unwrap();
    assert_eq!(r_nw[0]["path"], "memory/2026-11-30.md");

    let r_aoba = search::hybrid_search_with_spec(
        &conn,
        "青葉電機 会議",
        &fts_opts(),
        Some(&cfg),
        &spec,
        None,
        None,
    )
    .unwrap();
    assert_eq!(r_aoba[0]["path"], "memory/2026-11-28.md");

    let r_tax =
        search::hybrid_search_with_spec(&conn, "税", &fts_opts(), Some(&cfg), &spec, None, None)
            .unwrap();
    assert_eq!(r_tax[0]["path"], "memory/2026-12-01.md");

    let pq = search::parse_query("AI会議");
    assert!(pq.short_terms.contains(&"ai".to_string()));
    assert!(pq.short_terms.contains(&"会議".to_string()));
    assert!(pq.trigram_phrases.contains(&"AI会議".to_string()));

    let pq_jp = search::parse_query("青葉電機の会議日程");
    assert!(pq_jp.short_terms.is_empty());
}

#[test]
fn unicode_nfkc_casefold_and_dakuten_preservation() {
    let (_t, base) = tmp();
    let docs = [
        (
            "memory/2026-12-01.md",
            "# ドイツ語と全角文字\nÖL と Straße と ＡＩ のテスト。\n",
        ),
        ("memory/2026-12-02.md", "# 濁点\nかぎとぱんの記録。\n"),
        ("memory/2026-12-03.md", "# 清音\nかきとはんの記録。\n"),
    ];
    let (db_path, cfg, spec) = setup_corpus(&base, &docs, &[]);
    let conn = db::open_db(&db_path, false).unwrap();
    for q in ["öl", "STRASSE", "AI"] {
        let hits =
            search::hybrid_search_with_spec(&conn, q, &fts_opts(), Some(&cfg), &spec, None, None)
                .unwrap();
        assert_eq!(paths_of(&hits), ["memory/2026-12-01.md"], "query={q}");
    }
    // Kana dakuten (U+3099/U+309A) preserved in fold_literal, Latin accents (U+0300..U+036F) stripped
    assert_eq!(search::fold_literal("café-München"), "cafe-munchen");
    assert_eq!(search::fold_literal("かぎ-ぱん"), "かぎ-ぱん");
    assert_ne!(search::fold_literal("かぎ"), search::fold_literal("かき"));
    assert_ne!(search::fold_literal("ぱん"), search::fold_literal("はん"));
}

#[test]
fn confidence_gated_rrf_lifts_paraphrase_and_uses_embed_cache() {
    let (_t, base) = tmp();
    let docs = [
        (
            "memory/2026-12-01.md",
            "# 配送メモ\n港湾物流のデモ用センサー端末が発送された。\n",
        ),
        (
            "memory/2026-12-02.md",
            "# 雑記\nスケジュール確認中の一般的な話題。\n",
        ),
    ];
    let vec_map = [
        ("デモ用センサー端末", [1.0, 0.0, 0.0, 0.0]),
        ("雑記", [0.0, 1.0, 0.0, 0.0]),
    ];
    let (db_path, cfg, spec) = setup_corpus(&base, &docs, &vec_map);
    let calls: Arc<Mutex<Vec<Vec<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let c2 = calls.clone();
    let q_embed = move |texts: &[String]| {
        c2.lock().unwrap().push(texts.to_vec());
        Ok(vec![vec![1.0, 0.0, 0.0, 0.0]; texts.len()])
    };
    let conn = db::open_db(&db_path, false).unwrap();

    let opts = SearchOptions::default();
    let r1 = search::hybrid_search_with_spec(
        &conn,
        "計測機器の到着予定",
        &opts,
        Some(&cfg),
        &spec,
        None,
        Some(&q_embed),
    )
    .unwrap();
    assert_eq!(r1[0]["path"], "memory/2026-12-01.md");
    assert_eq!(calls.lock().unwrap().len(), 1);

    // Cache hit avoids re-embedding
    let r2 = search::hybrid_search_with_spec(
        &conn,
        "計測機器の到着予定",
        &opts,
        Some(&cfg),
        &spec,
        None,
        Some(&q_embed),
    )
    .unwrap();
    assert_eq!(r2[0]["path"], "memory/2026-12-01.md");
    assert_eq!(calls.lock().unwrap().len(), 1);

    // fts_only never invokes embed_fn
    let r_fts = search::hybrid_search_with_spec(
        &conn,
        "デモ用センサー端末",
        &fts_opts(),
        Some(&cfg),
        &spec,
        None,
        Some(&q_embed),
    )
    .unwrap();
    assert_eq!(r_fts[0]["path"], "memory/2026-12-01.md");
    assert_eq!(calls.lock().unwrap().len(), 1);
}

#[test]
fn since_path_prefilters_idf_meta_boost_zero_vec_and_model_mismatch() {
    let (_t, base) = tmp();
    let docs = [
        (
            "memory/2026-11-01.md",
            "# 古い記録\n四半期レポートの確認記録。\n",
        ),
        (
            "memory/2026-12-05.md",
            "# 新しい記録\n四半期レポートの確認記録。\n",
        ),
        (
            "memory/people/kenji-sato.md",
            "---\ndate: 2026-12-06\n---\n# Kenji Sato\n四半期レポートの確認記録。\n",
        ),
    ];
    let (db_path, cfg, spec) = setup_corpus(&base, &docs, &[]);
    let conn = db::open_db(&db_path, false).unwrap();
    let embed_fn = |xs: &[String]| Ok(vec![vec![0.1, 0.1, 0.1, 0.1]; xs.len()]);

    let o_since = SearchOptions {
        since: Some("2026-12-01".into()),
        ..Default::default()
    };
    let r_since = search::hybrid_search_with_spec(
        &conn,
        "四半期レポート",
        &o_since,
        Some(&cfg),
        &spec,
        None,
        Some(&embed_fn),
    )
    .unwrap();
    assert!(
        r_since
            .iter()
            .all(|r| r["doc_date"].as_str().unwrap() >= "2026-12-01")
    );
    assert!(!path_set(&r_since).contains("memory/2026-11-01.md"));

    let o_path = SearchOptions {
        path_filter: Some("PEOPLE/".into()),
        ..Default::default()
    };
    let r_path = search::hybrid_search_with_spec(
        &conn,
        "四半期レポート",
        &o_path,
        Some(&cfg),
        &spec,
        None,
        Some(&embed_fn),
    )
    .unwrap();
    assert_eq!(paths_of(&r_path), ["memory/people/kenji-sato.md"]);
    assert_eq!(r_path[0]["heading"], "Kenji Sato");

    // Empty filtered slice short-circuits before embed_fn
    let boom =
        |_: &[String]| -> mboost::error::Result<Vec<Vec<f32>>> { panic!("should not embed") };
    let o_none = SearchOptions {
        path_filter: Some("nonexistent/".into()),
        ..Default::default()
    };
    assert!(
        search::hybrid_search_with_spec(
            &conn,
            "四半期レポート",
            &o_none,
            Some(&cfg),
            &spec,
            None,
            Some(&boom)
        )
        .unwrap()
        .is_empty()
    );

    // Invalid date raises Error::Invalid
    let o_bad = SearchOptions {
        since: Some("not-a-date".into()),
        ..Default::default()
    };
    assert!(matches!(
        search::hybrid_search_with_spec(
            &conn,
            "四半期レポート",
            &o_bad,
            Some(&cfg),
            &spec,
            None,
            Some(&boom)
        ),
        Err(Error::Invalid(_))
    ));
    assert_eq!(search::norm_date("").unwrap(), None);
    assert_eq!(
        search::norm_date("2026-12-01").unwrap().as_deref(),
        Some("2026-12-01")
    );

    // IDF rarity, 1.5x meta boost, zero-norm query_emb, and model mismatch
    let (_t2, base2) = tmp();
    let docs2 = [
        ("memory/2026-12-01.md", "# 一般\n共通の話題。共通メモ。\n"),
        ("memory/2026-12-02.md", "# 一般2\n共通の話題。\n"),
        ("memory/2026-12-03.md", "# 一般3\n共通と稀少が両方ある。\n"),
        ("memory/2026-12-04.md", "# 稀少\n別件メモ。\n"),
    ];
    let (db2, cfg2, spec2) = setup_corpus(&base2, &docs2, &[]);
    let c2 = db::open_db(&db2, false).unwrap();
    let res_meta =
        search::hybrid_search_with_spec(&c2, "稀少", &fts_opts(), Some(&cfg2), &spec2, None, None)
            .unwrap();
    assert_eq!(res_meta[0]["path"], "memory/2026-12-04.md");

    let res = search::hybrid_search_with_spec(
        &c2,
        "共通 稀少",
        &fts_opts(),
        Some(&cfg2),
        &spec2,
        None,
        None,
    )
    .unwrap();
    let ps = paths_of(&res);
    assert!(
        ps.iter()
            .position(|&p| p == "memory/2026-12-03.md")
            .unwrap()
            < ps.iter()
                .position(|&p| p == "memory/2026-12-01.md")
                .unwrap()
    );

    assert!(
        search::hybrid_search_with_spec(&c2, "   ", &fts_opts(), Some(&cfg2), &spec2, None, None)
            .unwrap()
            .is_empty()
    );
    let o_zero_lim = SearchOptions {
        limit: 0,
        fts_only: true,
        ..Default::default()
    };
    assert!(
        search::hybrid_search_with_spec(&c2, "稀少", &o_zero_lim, Some(&cfg2), &spec2, None, None)
            .unwrap()
            .is_empty()
    );

    let r_zero = search::hybrid_search_with_spec(
        &c2,
        "稀少",
        &SearchOptions::default(),
        Some(&cfg2),
        &spec2,
        Some(&[0.0; 4]),
        None,
    )
    .unwrap();
    assert!(r_zero[0]["score"].as_f64().unwrap() > 0.0);

    let mut other = dummy_spec(8);
    other.name = "example/other".into();
    assert!(matches!(
        search::hybrid_search_with_spec(
            &c2,
            "稀少",
            &SearchOptions::default(),
            Some(&cfg2),
            &other,
            None,
            None
        ),
        Err(Error::Schema(_))
    ));
    assert!(
        !search::hybrid_search_with_spec(&c2, "稀少", &fts_opts(), Some(&cfg2), &other, None, None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn english_short_terms_word_boundaries_latin_diacritics_hangul_and_punctuation() {
    let (_t, base) = tmp();
    let docs = [
        (
            "memory/2026-12-01.md",
            "# Decoy\nWaiting in a main daily email inside a container; going through a decision in a specific project prefix.\n",
        ),
        (
            "memory/2026-12-02.md",
            "# Stopword Heavy\nWritten in a note in a log of a sprint on a Tuesday in a folder.\n",
        ),
        (
            "memory/2026-12-03.md",
            "# Go Service\nMigrated the Aurora CLI utility to Go 1.23 in a local repo.\n",
        ),
        (
            "memory/2026-12-04.md",
            "# CI Pipeline\nAutomated CI checks run offline in a local pull request pipeline.\n",
        ),
        (
            "memory/2026-12-05.md",
            "# AI Assistant\nBuilt an offline AI assistant in a local Markdown vault.\n",
        ),
        (
            "memory/2026-12-06.md",
            "# Finance\nQuarterly budget review summary.\n",
        ),
        (
            "memory/2026-12-07.md",
            "# Ops\nUS operations status update.\n",
        ),
    ];
    let (db_path, cfg, spec) = setup_corpus(&base, &docs, &[]);
    let conn = db::open_db(&db_path, false).unwrap();

    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &conn,
                "AI",
                &fts_opts(),
                Some(&cfg),
                &spec,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-05.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &conn,
                "Go",
                &fts_opts(),
                Some(&cfg),
                &spec,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-03.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &conn,
                "CI",
                &fts_opts(),
                Some(&cfg),
                &spec,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-04.md"]
    );
    assert_eq!(
        search::hybrid_search_with_spec(
            &conn,
            "Go in a CLI",
            &fts_opts(),
            Some(&cfg),
            &spec,
            None,
            None
        )
        .unwrap()[0]["path"],
        "memory/2026-12-03.md"
    );
    let r_us = search::hybrid_search_with_spec(
        &conn,
        "US budget",
        &fts_opts(),
        Some(&cfg),
        &spec,
        None,
        None,
    )
    .unwrap();
    assert!(
        path_set(&r_us).contains("memory/2026-12-06.md")
            && path_set(&r_us).contains("memory/2026-12-07.md")
    );
    assert_eq!(search::parse_query("in会議").short_terms, ["会議"]);
    assert!(
        path_set(
            &search::hybrid_search_with_spec(
                &conn,
                "in",
                &fts_opts(),
                Some(&cfg),
                &spec,
                None,
                None
            )
            .unwrap()
        )
        .contains("memory/2026-12-02.md")
    );

    // Latin non-shattering, identifier substrings, diacritics, Hangul, punctuation
    let (_t2, base2) = tmp();
    let long_doc = format!(
        "# Docs\n{}Covers oauth_token rotation and utf-8 v2.0 c++ build.\n",
        "Project documentation for toolchain migration and release engineering notes. ".repeat(3)
    );
    let docs2 = [
        ("memory/2026-12-01.md", long_doc.as_str()),
        (
            "memory/2026-12-02.md",
            "# Config\nServer configuration checklist for Aurora API and Go runtime.\n",
        ),
        (
            "memory/2026-12-03.md",
            "# Berlin Only\nVisited Berlin office for quarterly planning.\n",
        ),
        (
            "memory/2026-12-04.md",
            "# Berlin Café\nReviewed multilingual résumé templates at a Berlin café near München.\n",
        ),
        (
            "memory/2026-12-05.md",
            "# Seoul Notes\nAI회의록 정리 및 검색 품질 검토.\n",
        ),
        (
            "memory/2026-12-06.md",
            "# Decoy\nWaiting on main daily email details.\n",
        ),
        ("memory/2026-12-07.md", "# C\nC note.\n"),
        ("memory/2026-12-08.md", "# CSharp\nC# guide.\n"),
    ];
    let (db2, cfg2, spec2) = setup_corpus(&base2, &docs2, &[]);
    let c2 = db::open_db(&db2, false).unwrap();

    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "configuration",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-02.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "auth",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-01.md"]
    );
    assert_eq!(
        search::hybrid_search_with_spec(
            &c2,
            "Berlin cafe",
            &fts_opts(),
            Some(&cfg2),
            &spec2,
            None,
            None
        )
        .unwrap()[0]["path"],
        "memory/2026-12-04.md"
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "munchen resume",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-04.md"]
    );
    let pq_ko = search::parse_query("AI회의");
    assert!(
        pq_ko.short_terms.contains(&"ai".to_string())
            && pq_ko.short_terms.contains(&"회의".to_string())
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "AI회의",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-05.md"]
    );

    for q in ["API?", "API，", "API？", "Go,", "（Go）"] {
        assert_eq!(
            search::hybrid_search_with_spec(&c2, q, &fts_opts(), Some(&cfg2), &spec2, None, None)
                .unwrap()[0]["path"],
            "memory/2026-12-02.md",
            "q={q}"
        );
    }
    for q in ["v2.0", "utf-8", "oauth_token", "C++"] {
        assert_eq!(
            paths_of(
                &search::hybrid_search_with_spec(
                    &c2,
                    q,
                    &fts_opts(),
                    Some(&cfg2),
                    &spec2,
                    None,
                    None
                )
                .unwrap()
            ),
            ["memory/2026-12-01.md"],
            "q={q}"
        );
    }
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "C#",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-08.md"]
    );
}

#[test]
fn rrf_paraphrase_resilience_explain_and_vec_search_corrupt_blobs() {
    let (_t, base) = tmp();
    let mut owned_docs: Vec<(String, String)> = vec![
        (
            "memory/2026-12-01.md".into(),
            "# Paraphrase Target\nQuarterly billing reconciliation finished with finance.\n".into(),
        ),
        (
            "memory/2026-12-02.md".into(),
            "# Weak Lexical Noise\nGeneral weekly checklist notes with unrelated details.\n".into(),
        ),
    ];
    let mut owned_vecs: Vec<(String, [f32; 4])> = vec![
        ("Quarterly billing".into(), [1.0, 0.0, 0.0, 0.0]),
        ("Weak Lexical Noise".into(), [0.15, 0.98, 0.0, 0.0]),
    ];
    for i in 3..15 {
        let key = format!("Neighbor {i:02}");
        owned_docs.push((
            format!("memory/2026-12-{i:02}.md"),
            format!("# {key}\nGeneral sprint summary {i}.\n"),
        ));
        let c = 0.65 - (i - 3) as f32 * 0.03;
        owned_vecs.push((key, [c, (1.0 - c * c).sqrt(), 0.0, 0.0]));
    }
    for i in 15..23 {
        let key = format!("Archive {i:02}");
        owned_docs.push((
            format!("memory/2026-12-{i:02}.md"),
            format!("# {key}\nRoutine checklist log {i}.\n"),
        ));
        owned_vecs.push((key, [0.05, 0.99, 0.0, 0.0]));
    }
    let doc_refs: Vec<(&str, &str)> = owned_docs
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let vec_refs: Vec<(&str, [f32; 4])> =
        owned_vecs.iter().map(|(a, b)| (a.as_str(), *b)).collect();
    let (db_path, cfg, spec) = setup_corpus(&base, &doc_refs, &vec_refs);
    let conn = db::open_db(&db_path, false).unwrap();

    let q_emb = [1.0f32, 0.0, 0.0, 0.0];
    let opts = SearchOptions {
        limit: 10,
        explain: true,
        ..Default::default()
    };
    let res = search::hybrid_search_with_spec(
        &conn,
        "invoice settlement approval status checklist",
        &opts,
        Some(&cfg),
        &spec,
        Some(&q_emb),
        None,
    )
    .unwrap();
    assert_eq!(res[0]["path"], "memory/2026-12-01.md");
    let ex = &res[0]["explain"];
    assert_eq!(ex["fts"], 0.0);
    assert!(ex["fts_rank"].is_null());
    assert_eq!(ex["vec_rank"], 1);
    assert!(ex["vec_sim"].as_f64().unwrap() >= 0.99);
    assert!(ex["fts_weight"].as_f64().unwrap() < 1.0);
    assert!(
        (ex["rrf"].as_f64().unwrap() - (ex["fts"].as_f64().unwrap() + ex["vec"].as_f64().unwrap()))
            .abs()
            < 2e-6
    );

    let weak = res
        .iter()
        .find(|r| r["path"] == "memory/2026-12-02.md")
        .unwrap();
    let wex = &weak["explain"];
    assert!(
        wex["fts"].as_f64().unwrap() > 0.0
            && wex["fts_bm25"].as_f64().unwrap() > 0.0
            && wex["fts_short_idf"] == 0.0
    );
    let wrank = wex["vec_rank"].as_u64().unwrap() as f64;
    let unweighted = search::HYBRID_VEC_WEIGHT / (search::HYBRID_RRF_K as f64 + wrank - 1.0);
    let expected_rel = (1.0 - search::HYBRID_REL_VEC_MIX)
        + search::HYBRID_REL_VEC_MIX
            * (wex["vec_sim"].as_f64().unwrap() / ex["vec_sim"].as_f64().unwrap());
    let expected_vec =
        (search::HYBRID_VEC_WEIGHT * expected_rel) / (search::HYBRID_RRF_K as f64 + wrank - 1.0);
    assert!(wex["vec"].as_f64().unwrap() < unweighted * 0.85);
    assert!((wex["vec"].as_f64().unwrap() - expected_vec).abs() < 5e-5);
    assert!(res[0]["score"].as_f64().unwrap() > weak["score"].as_f64().unwrap());

    let plain = search::hybrid_search_with_spec(
        &conn,
        "invoice settlement approval status checklist",
        &SearchOptions::default(),
        Some(&cfg),
        &spec,
        Some(&q_emb),
        None,
    )
    .unwrap();
    assert!(plain[0].get("explain").is_none());

    // Corrupt blob skipped by vec_search
    let (_t2, base2) = tmp();
    let (db2, _, _) = setup_corpus(
        &base2,
        &[
            ("memory/2026-12-01.md", "# A\nAlpha note.\n"),
            ("memory/2026-12-02.md", "# B\nBeta note.\n"),
        ],
        &[
            ("Alpha", [1.0, 0.0, 0.0, 0.0]),
            ("Beta", [0.0, 1.0, 0.0, 0.0]),
        ],
    );
    let c2 = db::open_db(&db2, true).unwrap();
    c2.execute(
        "INSERT INTO chunks(path, heading, heading_path, doc_date, start_line, meta, text, embedding) \
         VALUES ('memory/2026-12-03.md', 'Bad', 'Bad', '2026-12-03', 1, '[bad]', 'Bad blob', ?)",
        params![b"tiny".as_slice()],
    )
    .unwrap();
    let vhits = search::vec_search(&c2, &[1.0, 0.0, 0.0, 0.0], 5, None, None).unwrap();
    assert_eq!(vhits.len(), 2);
    assert!(vhits[0].1 > vhits[1].1);
}

#[test]
fn mixed_script_boundaries_sea_korean_nfkc_and_literal_punctuation() {
    // Thai unspaced script, Korean compounds, punct-only query
    let pq_th = search::parse_query("ประเทศไทย");
    assert!(
        pq_th.trigram_phrases.contains(&"ประเทศไทย".to_string()) && pq_th.trigram_phrases.len() > 1
    );
    assert!(pq_th.word_terms.is_empty() && pq_th.short_terms.is_empty());

    // Accented mixed-script token must not shatter into ASCII fragments
    let pq_fr = search::parse_query("élève会議");
    assert!(pq_fr.word_terms.contains(&"élève".to_string()));
    assert_eq!(pq_fr.short_terms, ["会議"]);
    assert_eq!(pq_fr.trigram_phrases, ["élève会議"]);

    // Mixed-width / superscript / CJK-adjacent NFKC + decoys
    let (_t, base) = tmp();
    let (db1, cfg1, spec1) = setup_corpus(
        &base,
        &[
            (
                "memory/2026-12-01.md",
                "# MixedWidth\nAＩ notes and x² formula and Ｃ＃ guide.\n",
            ),
            (
                "memory/2026-12-02.md",
                "# CjkAdjacent\n（AＩ）とx²。そしてＣ＃、のメモ。\n",
            ),
            (
                "memory/2026-12-03.md",
                "# Decoys\nwAＩting ax² x²0 abc＃ c＃2.\n",
            ),
        ],
        &[],
    );
    let c1 = db::open_db(&db1, false).unwrap();
    for q in ["AI", "x2", "C#"] {
        let hits =
            search::hybrid_search_with_spec(&c1, q, &fts_opts(), Some(&cfg1), &spec1, None, None)
                .unwrap();
        assert_eq!(
            path_set(&hits),
            HashSet::from(["memory/2026-12-01.md", "memory/2026-12-02.md"]),
            "q={q}"
        );
    }

    // Script boundary separators & compound Hangul & outer identifier punctuation
    let (_t2, base2) = tmp();
    let (db2, cfg2, spec2) = setup_corpus(
        &base2,
        &[
            (
                "memory/2026-12-01.md",
                "# Compound\n서울-부산 KTX 노선 안내.\n",
            ),
            (
                "memory/2026-12-02.md",
                "# SeoulOnly\n서울 본사 주간 보고.\n",
            ),
            (
                "memory/2026-12-03.md",
                "# BusanOnly\n부산 지사 출장 일정.\n",
            ),
            (
                "memory/2026-12-04.md",
                "# French\nUn élève étudie le soir.\n",
            ),
            (
                "memory/2026-12-05.md",
                "# Elevator\nElevator maintenance log.\n",
            ),
            (
                "memory/2026-12-06.md",
                "# CPP\nC++ compiler migration note.\n",
            ),
            ("memory/2026-12-07.md", "# CSharp\nC# service guide.\n"),
            (
                "memory/2026-12-08.md",
                "# Flags\nUse --help option, _id column, and foo_ helper.\n",
            ),
            (
                "memory/2026-12-09.md",
                "# PlusCompound\n서울+부산 통합 노선 안내.\n",
            ),
            (
                "memory/2026-12-10.md",
                "# Plain\nNeed help with id lookup and foo notes.\n",
            ),
            ("memory/2026-12-11.md", "# Bird\nUn goéland vole.\n"),
        ],
        &[],
    );
    let c2 = db::open_db(&db2, false).unwrap();
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "서울-부산",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-01.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "서울+부산",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-09.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "eleve-会議",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-04.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "C++-会議",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-06.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c2,
                "C#-会議",
                &fts_opts(),
                Some(&cfg2),
                &spec2,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-07.md"]
    );
    assert!(
        search::hybrid_search_with_spec(&c2, "Go", &fts_opts(), Some(&cfg2), &spec2, None, None)
            .unwrap()
            .is_empty()
    );
    assert!(
        search::hybrid_search_with_spec(
            &c2,
            "??? ... !!!",
            &fts_opts(),
            Some(&cfg2),
            &spec2,
            None,
            None
        )
        .unwrap()
        .is_empty()
    );
    for q in ["--help会議", "--help-会議", "_id会議", "会議foo_"] {
        assert_eq!(
            paths_of(
                &search::hybrid_search_with_spec(
                    &c2,
                    q,
                    &fts_opts(),
                    Some(&cfg2),
                    &spec2,
                    None,
                    None
                )
                .unwrap()
            ),
            ["memory/2026-12-08.md"],
            "q={q}"
        );
    }

    // Diacritics & compatibility literal punctuation without space-separated decoys
    let (_t3, base3) = tmp();
    let (db3, cfg3, spec3) = setup_corpus(
        &base3,
        &[
            (
                "memory/2026-12-01.md",
                "# CafeHyphen\nVisited café-bar downtown.\n",
            ),
            ("memory/2026-12-02.md", "# CafeDecoy\ncafe bar menu.\n"),
            ("memory/2026-12-03.md", "# API\nAPI design notes.\n"),
            (
                "memory/2026-12-04.md",
                "# OAuthFW\nHandles oauth＿token rotation.\n",
            ),
            ("memory/2026-12-05.md", "# OAuthDecoy\noauth token note.\n"),
            (
                "memory/2026-12-06.md",
                "# V2FW\nMigrated to ｖ２．０ runtime.\n",
            ),
            ("memory/2026-12-07.md", "# V2Decoy\nv2 0 release.\n"),
            (
                "memory/2026-12-08.md",
                "# CSharpFW\nＣ＃ service handbook.\n",
            ),
            ("memory/2026-12-09.md", "# CDecoy\nC note.\n"),
            (
                "memory/2026-12-10.md",
                "# AsciiHyphen\nChecked resume-kit notes.\n",
            ),
        ],
        &[],
    );
    let c3 = db::open_db(&db3, false).unwrap();
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c3,
                "cafe-bar",
                &fts_opts(),
                Some(&cfg3),
                &spec3,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-01.md"]
    );
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &c3,
                "résumé-kit",
                &fts_opts(),
                Some(&cfg3),
                &spec3,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/2026-12-10.md"]
    );

    let r_oauth = search::hybrid_search_with_spec(
        &c3,
        "API oauth_token",
        &fts_opts(),
        Some(&cfg3),
        &spec3,
        None,
        None,
    )
    .unwrap();
    assert!(
        path_set(&r_oauth).contains("memory/2026-12-03.md")
            && path_set(&r_oauth).contains("memory/2026-12-04.md")
            && !path_set(&r_oauth).contains("memory/2026-12-05.md")
    );

    let r_v2 = search::hybrid_search_with_spec(
        &c3,
        "API v2.0",
        &fts_opts(),
        Some(&cfg3),
        &spec3,
        None,
        None,
    )
    .unwrap();
    assert!(
        path_set(&r_v2).contains("memory/2026-12-03.md")
            && path_set(&r_v2).contains("memory/2026-12-06.md")
            && !path_set(&r_v2).contains("memory/2026-12-07.md")
    );

    let r_cs = search::hybrid_search_with_spec(
        &c3,
        "API C#",
        &fts_opts(),
        Some(&cfg3),
        &spec3,
        None,
        None,
    )
    .unwrap();
    assert!(
        path_set(&r_cs).contains("memory/2026-12-03.md")
            && path_set(&r_cs).contains("memory/2026-12-08.md")
            && !path_set(&r_cs).contains("memory/2026-12-09.md")
    );
}

#[test]
fn explain_separates_bm25_and_short_idf_and_standalone_strasse_boundary() {
    let (_t, base) = tmp();
    let (db_path, cfg, spec) = setup_corpus(
        &base,
        &[
            ("memory/2026-12-01.md", "# 税務\n納税書を確認した。\n"),
            (
                "memory/2026-12-02.md",
                "# AI会議\nAI会議の議事録フォーマット。\n",
            ),
            (
                "memory/2026-12-03.md",
                "# Aurora\nAurora release checklist.\n",
            ),
            ("memory/2026-12-04.md", "# Compound\nHauptstraße note.\n"),
            (
                "memory/2026-12-05.md",
                "# Standalone\nDie Straße ist frei.\n",
            ),
        ],
        &[],
    );
    let conn = db::open_db(&db_path, false).unwrap();
    let ex_opts = SearchOptions {
        fts_only: true,
        explain: true,
        ..Default::default()
    };

    let r_tax =
        search::hybrid_search_with_spec(&conn, "税", &ex_opts, Some(&cfg), &spec, None, None)
            .unwrap();
    assert_eq!(r_tax[0]["explain"]["fts_bm25"], 0.0);
    assert!(r_tax[0]["explain"]["fts_short_idf"].as_f64().unwrap() > 0.0);
    assert!(r_tax[0]["explain"]["fts_weight"].as_f64().unwrap() > search::HYBRID_FTS_BASE);

    let r_mix =
        search::hybrid_search_with_spec(&conn, "AI会議", &ex_opts, Some(&cfg), &spec, None, None)
            .unwrap();
    assert!(
        r_mix[0]["explain"]["fts_bm25"].as_f64().unwrap() > 0.0
            && r_mix[0]["explain"]["fts_short_idf"].as_f64().unwrap() > 0.0
    );

    let r_word =
        search::hybrid_search_with_spec(&conn, "Aurora", &ex_opts, Some(&cfg), &spec, None, None)
            .unwrap();
    assert!(
        r_word[0]["explain"]["fts_bm25"].as_f64().unwrap() > 0.0
            && r_word[0]["explain"]["fts_short_idf"] == 0.0
    );

    let r_str =
        search::hybrid_search_with_spec(&conn, "STRASSE", &ex_opts, Some(&cfg), &spec, None, None)
            .unwrap();
    assert_eq!(paths_of(&r_str), ["memory/2026-12-05.md"]);
    assert_eq!(r_str[0]["explain"]["fts_bm25"], 0.0);
    let idf = r_str[0]["explain"]["fts_short_idf"].as_f64().unwrap();
    assert!(idf > 0.0 && idf < 2.5, "idf={idf}");
}

#[test]
fn tier_boost_daily_recency_filters_aliases_and_max_per_file_widening() {
    let (_t, base) = tmp();
    let docs = [
        ("MEMORY.md", "# Evergreen\nAurora deployment policy.\n"),
        (
            "memory/bank/world.md",
            "# Bank\nAurora deployment policy.\n",
        ),
        (
            "memory/people/alex.md",
            "---\nsummary: Technical writer\naliases: [アレックス]\ntags: [docs]\n---\n# Alex\n## Notes\n- Reviews Aurora release checklists.\n",
        ),
        (
            "memory/2025-01-01.md",
            "# Old Daily\nAurora deployment policy.\n",
        ),
        (
            "memory/2026-12-08.md",
            "# Recent Daily\nAurora deployment policy.\n",
        ),
        (
            "memory/2026-12-20.md",
            "# Future Daily\nAurora deployment policy.\n",
        ),
        (
            "memory/2026-12-05.md",
            "# Multi\n## S1\nAurora deployment policy.\n## S2\nAurora deployment policy.\n",
        ),
    ];
    let (db_path, cfg, spec) = setup_corpus(&base, &docs, &[]);
    let ref_today = NaiveDate::from_ymd_opt(2026, 12, 9).unwrap();
    let conn = db::open_db(&db_path, false).unwrap();

    let opts = SearchOptions {
        limit: 10,
        fts_only: true,
        recency_today: Some(ref_today),
        explain: true,
        ..Default::default()
    };
    let hits = search::hybrid_search_with_spec(
        &conn,
        "Aurora deployment policy",
        &opts,
        Some(&cfg),
        &spec,
        None,
        None,
    )
    .unwrap();
    let by_path: BTreeMap<&str, &Value> = hits
        .iter()
        .map(|h| (h["path"].as_str().unwrap(), h))
        .collect();
    assert_eq!(by_path["MEMORY.md"]["tier"], "evergreen");
    assert!(
        by_path["MEMORY.md"]["explain"]["tier_boost"]
            .as_f64()
            .unwrap()
            > 1.0
    );
    assert_eq!(by_path["MEMORY.md"]["explain"]["recency_boost"], 1.0);
    assert_eq!(by_path["memory/bank/world.md"]["tier"], "bank");
    assert!(
        by_path["MEMORY.md"]["score"].as_f64().unwrap()
            > by_path["memory/2026-12-08.md"]["score"].as_f64().unwrap()
    );
    assert!(
        by_path["memory/bank/world.md"]["score"].as_f64().unwrap()
            > by_path["memory/2026-12-08.md"]["score"].as_f64().unwrap()
    );
    assert!(
        by_path["memory/2026-12-08.md"]["score"].as_f64().unwrap()
            > by_path["memory/2025-01-01.md"]["score"].as_f64().unwrap()
    );
    assert!(
        by_path["memory/2025-01-01.md"]["explain"]["recency_boost"]
            .as_f64()
            .unwrap()
            < by_path["memory/2026-12-08.md"]["explain"]["recency_boost"]
                .as_f64()
                .unwrap()
    );
    assert_eq!(
        by_path["memory/2026-12-20.md"]["explain"]["recency_boost"],
        1.0
    );

    // recency=false disables decay
    let no_rec = SearchOptions {
        recency: false,
        ..opts.clone()
    };
    let hits_nr = search::hybrid_search_with_spec(
        &conn,
        "Aurora deployment policy",
        &no_rec,
        Some(&cfg),
        &spec,
        None,
        None,
    )
    .unwrap();
    assert!(hits_nr.iter().all(|h| h["explain"]["recency_boost"] == 1.0));

    // since + until window & inverted window
    let win = SearchOptions {
        since: Some("2026-12-01".into()),
        until: Some("2026-12-10".into()),
        ..opts.clone()
    };
    let r_win = search::hybrid_search_with_spec(
        &conn,
        "Aurora deployment policy",
        &win,
        Some(&cfg),
        &spec,
        None,
        None,
    )
    .unwrap();
    assert!(!r_win.is_empty());
    assert!(r_win.iter().all(|h| {
        let d = h["doc_date"].as_str().unwrap_or("");
        ("2026-12-01"..="2026-12-10").contains(&d)
    }));
    let inv = SearchOptions {
        since: Some("2026-12-10".into()),
        until: Some("2026-12-01".into()),
        ..opts.clone()
    };
    assert!(
        search::hybrid_search_with_spec(&conn, "Aurora", &inv, Some(&cfg), &spec, None, None)
            .unwrap()
            .is_empty()
    );

    // tier filter & invalid tier
    let bank_o = SearchOptions {
        tiers: vec!["bank".into()],
        ..fts_opts()
    };
    assert_eq!(
        paths_of(
            &search::hybrid_search_with_spec(
                &conn,
                "Aurora deployment policy",
                &bank_o,
                Some(&cfg),
                &spec,
                None,
                None
            )
            .unwrap()
        ),
        ["memory/bank/world.md"]
    );
    let bad_t = SearchOptions {
        tiers: vec!["bogus".into()],
        ..fts_opts()
    };
    assert!(matches!(
        search::hybrid_search_with_spec(&conn, "Aurora", &bad_t, Some(&cfg), &spec, None, None),
        Err(Error::Invalid(_))
    ));

    // max_per_file cap & validation
    let cap_o = SearchOptions {
        limit: 10,
        fts_only: true,
        path_filter: Some("2026-12-05".into()),
        max_per_file: Some(1),
        ..Default::default()
    };
    assert_eq!(
        search::hybrid_search_with_spec(
            &conn,
            "Aurora deployment policy",
            &cap_o,
            Some(&cfg),
            &spec,
            None,
            None
        )
        .unwrap()
        .len(),
        1
    );
    let zero_cap = SearchOptions {
        max_per_file: Some(0),
        ..fts_opts()
    };
    assert!(matches!(
        search::hybrid_search_with_spec(&conn, "Aurora", &zero_cap, Some(&cfg), &spec, None, None),
        Err(Error::Invalid(_))
    ));

    // Frontmatter alias search
    let alias =
        search::hybrid_search_with_spec(&conn, "アレックス", &opts, Some(&cfg), &spec, None, None)
            .unwrap();
    assert_eq!(alias[0]["path"], "memory/people/alex.md");
    assert_eq!(alias[0]["tier"], "entity");
    assert!(
        alias[0]["citation"]
            .as_str()
            .unwrap()
            .starts_with("memory/people/alex.md#L")
    );
    assert!(alias[0]["end_line"].as_u64().unwrap() >= alias[0]["start_line"].as_u64().unwrap());
    assert!(
        alias[0]["explain"].get("raw_rrf").is_some() && alias[0]["explain"].get("score").is_some()
    );

    // Pool widening when one file saturates initial pool (70 chunks in one file)
    let (_t2, base2) = tmp();
    let big = format!(
        "# Big File\n{}",
        (0..70)
            .map(|i| format!(
                "## Section {i:03}\nAurora deployment policy detail {i} Aurora deployment policy.\n"
            ))
            .collect::<String>()
    );
    let (db2, cfg2, spec2) = setup_corpus(
        &base2,
        &[
            ("memory/2026-12-08.md", &big),
            (
                "memory/2026-12-01.md",
                "# Small File\nAurora deployment policy brief note.\n",
            ),
        ],
        &[],
    );
    let c2 = db::open_db(&db2, false).unwrap();
    let wide_o = SearchOptions {
        limit: 2,
        fts_only: true,
        max_per_file: Some(1),
        ..Default::default()
    };
    let wide = search::hybrid_search_with_spec(
        &c2,
        "Aurora deployment policy",
        &wide_o,
        Some(&cfg2),
        &spec2,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        path_set(&wide),
        HashSet::from(["memory/2026-12-08.md", "memory/2026-12-01.md"])
    );
}

#[test]
fn searches_python_created_index_in_fts_only_mode() {
    let py_root = Path::new("/tmp/mboost-bench-py");
    let py_db = py_root.join(".mboost/index.db");
    if !py_db.is_file() {
        return;
    }
    let (_t, base) = tmp();
    let db_copy = base.join("index.db");
    fs::copy(&py_db, &db_copy).unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(py_root.to_string_lossy().into_owned()),
        cwd: Some(py_root.to_path_buf()),
        ..Default::default()
    })
    .unwrap();
    let conn = db::open_db(&db_copy, false).unwrap();
    let ref_today = NaiveDate::from_ymd_opt(2026, 12, 25).unwrap();
    let opts = SearchOptions {
        limit: 5,
        fts_only: true,
        recency_today: Some(ref_today),
        explain: true,
        ..Default::default()
    };

    for (q, expected_top, expected_score, expected_bm25, expected_idf) in [
        (
            "AURORA-LATER-CHUNK-OK",
            "memory/2026-11-25.md",
            0.055594,
            1.682,
            0.0,
        ),
        (
            "アレックス",
            "memory/people/alex-rivera.md",
            0.075782,
            8.9367,
            0.0,
        ),
        ("munchen cafe", "memory/2026-12-02.md", 0.08685, 7.4896, 0.0),
        ("AI회의", "memory/2026-12-02.md", 0.08685, 4.2335, 25.778),
        ("Go 1.23", "memory/2026-12-02.md", 0.060235, 3.7175, 0.0),
        (
            "北風クラウド 構成",
            "memory/2026-11-25.md",
            0.086046,
            9.0474,
            9.4144,
        ),
        ("税", "memory/2026-11-25.md", 0.086046, 0.0, 9.4144),
    ] {
        let hits = search::hybrid_search(&conn, q, &opts, &cfg, None).unwrap();
        assert!(!hits.is_empty(), "empty results for {q}");
        assert_eq!(hits[0]["path"], expected_top, "query={q}, hits={hits:?}");
        assert!(
            hits[0]["citation"]
                .as_str()
                .unwrap()
                .starts_with(expected_top)
        );
        let sc = hits[0]["explain"]["score"].as_f64().unwrap();
        let bm = hits[0]["explain"]["fts_bm25"].as_f64().unwrap();
        let idf = hits[0]["explain"]["fts_short_idf"].as_f64().unwrap();
        assert!(
            (sc - expected_score).abs() < 1e-5,
            "q={q} score got {sc} expected {expected_score}"
        );
        assert!(
            (bm - expected_bm25).abs() < 1e-3,
            "q={q} bm25 got {bm} expected {expected_bm25}"
        );
        assert!(
            (idf - expected_idf).abs() < 1e-3,
            "q={q} idf got {idf} expected {expected_idf}"
        );
    }
}

#[test]
fn literal_identifiers_beat_word_decoys_empty_index_and_snapshot_autocommit() {
    let (_t, base) = tmp();
    let long_spec = format!(
        "# LongSpec\n{}Covers v2.0, utf-8, and oauth_token handling.\n",
        "Extended engineering migration log with detailed release verification steps. ".repeat(6)
    );
    let (db_path, cfg, spec) = setup_corpus(
        &base,
        &[
            ("memory/2026-12-01.md", &long_spec),
            ("memory/2026-12-02.md", "# ShortV2\nv2 0 release.\n"),
            ("memory/2026-12-03.md", "# ShortUTF\nutf 8 note.\n"),
            ("memory/2026-12-04.md", "# ShortOAuth\noauth token.\n"),
        ],
        &[],
    );
    let conn = db::open_db(&db_path, false).unwrap();
    for q in ["v2.0", "utf-8", "oauth_token"] {
        let hits =
            search::hybrid_search_with_spec(&conn, q, &fts_opts(), Some(&cfg), &spec, None, None)
                .unwrap();
        assert_eq!(paths_of(&hits), ["memory/2026-12-01.md"], "q={q}");
    }
    drop(conn);

    // Empty initialized DB short-circuits before embed_fn
    let empty_db = base.join("empty.db");
    let ec = db::open_db(&empty_db, true).unwrap();
    db::init_db(&ec, &spec, true, false).unwrap();
    let boom = |_: &[String]| -> mboost::error::Result<Vec<Vec<f32>>> {
        panic!("should not embed on empty DB")
    };
    assert!(
        search::hybrid_search_with_spec(
            &ec,
            "Aurora",
            &SearchOptions::default(),
            Some(&cfg),
            &spec,
            None,
            Some(&boom)
        )
        .unwrap()
        .is_empty()
    );
    drop(ec);

    // Search closes snapshot cleanly (stays in autocommit), persists query cache, and sees subsequent rebuild
    let (_t2, base2) = tmp();
    let root2 = base2.join("vault");
    fs::create_dir_all(root2.join("memory")).unwrap();
    let f1 = root2.join("memory/2026-12-09.md");
    fs::write(&f1, "# Zebra\nZebra stripes field note.\n").unwrap();
    let db2 = base2.join("live.db");
    let cfg2 = config::load_config(&LoadOpts {
        root: Some(root2.to_string_lossy().into_owned()),
        cwd: Some(base2.clone()),
        ..Default::default()
    })
    .unwrap();
    let files = [f1.clone()];
    let ef = |xs: &[String]| Ok(vec![vec![1.0, 0.0, 0.0, 0.0]; xs.len()]);
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg2,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&ef),
        },
        &IndexOverrides {
            db_path: Some(&db2),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    drop(db::open_db(&db2, true).unwrap());
    let conn2 = db::open_db(&db2, false).unwrap();
    let h1 = search::hybrid_search_with_spec(
        &conn2,
        "zebra",
        &SearchOptions::default(),
        Some(&cfg2),
        &spec,
        None,
        Some(&ef),
    )
    .unwrap();
    assert_eq!(h1[0]["heading"], "Zebra");
    assert!(conn2.is_autocommit());
    let (_, hit) =
        db::get_cached_query_embedding_with_spec(&conn2, "zebra", &spec, None, Some(&boom), false)
            .unwrap();
    assert!(hit && conn2.is_autocommit());

    fs::write(&f1, "# Rhinoceros\nRhinoceros horn field note.\n").unwrap();
    db::index_files_ext(
        &IndexOptions {
            cfg: &cfg2,
            full: true,
            verbose: false,
            refresh_only: false,
            fts_only: false,
            embed_fn: Some(&ef),
        },
        &IndexOverrides {
            db_path: Some(&db2),
            files: Some(&files),
            spec: Some(&spec),
            ..Default::default()
        },
    )
    .unwrap();
    let h2 = search::hybrid_search_with_spec(
        &conn2,
        "rhinoceros",
        &fts_opts(),
        Some(&cfg2),
        &spec,
        None,
        None,
    )
    .unwrap();
    assert_eq!(h2[0]["heading"], "Rhinoceros");
    assert!(conn2.is_autocommit());
}
