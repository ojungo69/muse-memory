"""Offline tests for mboost.search (FTS5 trigram + 1-2 char IDF, RRF, filters, --fts-only)."""
from __future__ import annotations

import datetime
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from mboost import config, db, search


def _spec(dim: int = 4) -> config.ModelSpec:
    return config.ModelSpec("dummy", "example/dummy", "example/dummy", "m.onnx", "tok.json", dim=dim)


def _setup_corpus(tmp_path, docs: dict[str, str], vec_map: dict[str, list[float]] | None = None):
    root = tmp_path / "vault"
    files = []
    for rel, content in docs.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        files.append(p)
    db_path = tmp_path / "index.db"
    spec = _spec(4)

    def embed_fn(texts):
        out = []
        for t in texts:
            vec = [0.1, 0.1, 0.1, 0.1]
            if vec_map:
                for key, v in vec_map.items():
                    if key in t:
                        vec = v
                        break
            out.append(np.array(vec, dtype=np.float32))
        return out

    db.index_files(full=True, db_path=db_path, files=files, root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    return db_path, spec, embed_fn


def test_always_on_cjk_short_and_mixed_queries(tmp_path):
    docs = {
        "memory/2026-11-08.md": "# Northwind 登録\nNorthwind アカウントを新規作成した。Northwind 設定をメモ。Northwind 確認。\n",
        "memory/2026-11-30.md": "# Northwind 修正\nNorthwind の権限設定修正を完了した。\n",
        "memory/2026-11-28.md": "# 青葉電機 会議\n青葉電機との定例会議日程の案内が届いた。\n",
        "memory/2026-11-25.md": "# 青葉電機 仕様\n青葉電機の仕様書を調査。青葉電機の納品条件確認。\n",
        "memory/2026-12-01.md": "# 税務メモ\n確定申告と税の基本方針。AI会議の議事録テンプレート。\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        # Mixed 3+2 query: 2-char "修正" lifts 2026-11-30 above 2026-11-08 (which repeats Northwind 3x)
        r_nw = search.hybrid_search(conn, "Northwind 修正", fts_only=True, spec=spec)
        assert r_nw and r_nw[0]["path"] == "memory/2026-11-30.md"

        # Mixed 4+2 query: "青葉電機 会議" puts the meeting chunk at #1
        r_aoba = search.hybrid_search(conn, "青葉電機 会議", fts_only=True, spec=spec)
        assert r_aoba and r_aoba[0]["path"] == "memory/2026-11-28.md"

        # 1-char CJK query: "税"
        r_tax = search.hybrid_search(conn, "税", fts_only=True, spec=spec)
        assert r_tax and r_tax[0]["path"] == "memory/2026-12-01.md"

        # Mixed-script boundary rescue: "AI会議" extracts ["ai", "会議"] as short_terms
        phrases, _, shorts, _ = search._parse_query("AI会議")
        assert "ai" in shorts and "会議" in shorts and "AI会議" in phrases

        # Pure Japanese phrase must NOT be mechanically segmented
        _, _, shorts_jp, _ = search._parse_query("青葉電機の会議日程")
        assert shorts_jp == []
    finally:
        conn.close()


def test_unicode_nfkc_and_casefold_fallback(tmp_path):
    docs = {"memory/2026-12-01.md": "# ドイツ語と全角文字\nÖL と Straße と ＡＩ のテスト。\n"}
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        assert search.hybrid_search(conn, "öl", fts_only=True, spec=spec)
        assert search.hybrid_search(conn, "STRASSE", fts_only=True, spec=spec)
        assert search.hybrid_search(conn, "AI", fts_only=True, spec=spec)
    finally:
        conn.close()


def test_confidence_gated_rrf_lifts_paraphrase_and_uses_embed_cache(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# 配送メモ\n港湾物流のデモ用センサー端末が発送された。\n",
        "memory/2026-12-02.md": "# 雑記\nスケジュール確認中の一般的な話題。\n",
    }
    vec_map = {
        "デモ用センサー端末": [1.0, 0.0, 0.0, 0.0],
        "雑記": [0.0, 1.0, 0.0, 0.0],
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs, vec_map=vec_map)
    calls = []

    def q_embed(texts):
        calls.append(list(texts))
        return [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)]

    conn = db.open_db(db_path)
    try:
        # Paraphrase with zero exact keyword overlap -> semantic vector hit wins
        r1 = search.hybrid_search(conn, "計測機器の到着予定", spec=spec, embed_fn=q_embed)
        assert r1 and r1[0]["path"] == "memory/2026-12-01.md"
        assert len(calls) == 1

        # Identical query hits embed_cache -> embed_fn is NOT invoked again
        r2 = search.hybrid_search(conn, "計測機器の到着予定", spec=spec, embed_fn=q_embed)
        assert r2 and r2[0]["path"] == "memory/2026-12-01.md"
        assert len(calls) == 1

        # --fts-only never invokes embed_fn
        r_fts = search.hybrid_search(conn, "デモ用センサー端末", fts_only=True, spec=spec, embed_fn=q_embed)
        assert r_fts and r_fts[0]["path"] == "memory/2026-12-01.md"
        assert len(calls) == 1
    finally:
        conn.close()


def test_since_and_path_prefilters(tmp_path):
    docs = {
        "memory/2026-11-01.md": "# 古い記録\n四半期レポートの確認記録。\n",
        "memory/2026-12-05.md": "# 新しい記録\n四半期レポートの確認記録。\n",
        "memory/people/kenji-sato.md": "---\ndate: 2026-12-06\n---\n# Kenji Sato\n四半期レポートの確認記録。\n",
    }
    db_path, spec, embed_fn = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        r_since = search.hybrid_search(conn, "四半期レポート", since="2026-12-01", spec=spec, embed_fn=embed_fn)
        assert all(r["doc_date"] >= "2026-12-01" for r in r_since)
        assert "memory/2026-11-01.md" not in {r["path"] for r in r_since}

        r_path = search.hybrid_search(conn, "四半期レポート", path_filter="PEOPLE/", spec=spec, embed_fn=embed_fn)
        assert r_path and all(r["path"] == "memory/people/kenji-sato.md" for r in r_path)
        assert r_path[0]["heading"] == "Kenji Sato"

        # Empty filtered slice short-circuits before embedding
        called = False

        def boom(_):
            nonlocal called
            called = True
            raise AssertionError("should not embed when filtered slice is empty")

        assert search.hybrid_search(conn, "四半期レポート", path_filter="nonexistent/", spec=spec, embed_fn=boom) == []
        assert not called
    finally:
        conn.close()


def test_idf_rarity_meta_boost_zero_vec_and_model_mismatch(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# 一般\n共通の話題。共通メモ。\n",
        "memory/2026-12-02.md": "# 一般2\n共通の話題。\n",
        "memory/2026-12-03.md": "# 一般3\n共通と稀少が両方ある。\n",
        "memory/2026-12-04.md": "# 稀少\n別件メモ。\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        # Heading metadata receives 1.5x TF weight -> "# 稀少" outranks body-only match
        res_meta = search.hybrid_search(conn, "稀少", fts_only=True, spec=spec)
        assert res_meta[0]["path"] == "memory/2026-12-04.md"

        # Rare 2-char term outweighs repeated common 2-char term
        res = search.hybrid_search(conn, "共通 稀少", fts_only=True, spec=spec)
        paths = [r["path"] for r in res]
        assert paths.index("memory/2026-12-03.md") < paths.index("memory/2026-12-01.md")

        # Empty query or non-positive limit returns []
        assert search.hybrid_search(conn, "   ", fts_only=True, spec=spec) == []
        assert search.hybrid_search(conn, "稀少", limit=0, fts_only=True, spec=spec) == []

        # Zero-norm query_emb degrades safely to lexical results without NaN
        r_zero = search.hybrid_search(conn, "稀少", spec=spec, query_emb=np.zeros(4, dtype=np.float32))
        assert r_zero and r_zero[0]["score"] > 0.0

        # Model mismatch fails hybrid search but succeeds with --fts-only
        other_spec = config.ModelSpec("other", "example/other", "example/other", "m.onnx", "tok.json", dim=8)
        with pytest.raises(db.IndexSchemaError):
            search.hybrid_search(conn, "稀少", spec=other_spec)
        assert search.hybrid_search(conn, "稀少", fts_only=True, spec=other_spec)
    finally:
        conn.close()


def test_fts_only_does_not_import_onnxruntime_or_numpy(tmp_path):
    db_path, _, _ = _setup_corpus(tmp_path, {"memory/2026-12-08.md": "# Aurora\n高速検索の確認ノート。\n"})
    code = (
        "import sys; from pathlib import Path; from mboost import db, search; "
        f"c = db.open_db(Path({str(db_path)!r})); "
        "r = search.hybrid_search(c, '高速', fts_only=True); "
        "assert r; assert 'onnxruntime' not in sys.modules; assert 'numpy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_empty_index_short_circuits_and_invalid_since_raises(tmp_path):
    db_path = tmp_path / "empty.db"
    spec = _spec(4)
    conn = db.open_db(db_path, write=True)
    db.init_db(conn, spec, full=True)
    try:
        def boom(_):
            raise AssertionError("embed_fn should not be called on empty index")

        assert search.hybrid_search(conn, "Aurora", spec=spec, embed_fn=boom) == []
        with pytest.raises(ValueError):
            search.hybrid_search(conn, "Aurora", since="not-a-date", spec=spec, embed_fn=boom)
    finally:
        conn.close()


def test_english_short_terms_word_boundaries_and_stopwords(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# Decoy\nWaiting in a main daily email inside a container; going through a decision in a specific project prefix.\n",
        "memory/2026-12-02.md": "# Stopword Heavy\nWritten in a note in a log of a sprint on a Tuesday in a folder.\n",
        "memory/2026-12-03.md": "# Go Service\nMigrated the Aurora CLI utility to Go 1.23 in a local repo.\n",
        "memory/2026-12-04.md": "# CI Pipeline\nAutomated CI checks run offline in a local pull request pipeline.\n",
        "memory/2026-12-05.md": "# AI Assistant\nBuilt an offline AI assistant in a local Markdown vault.\n",
        "memory/2026-12-06.md": "# Finance\nQuarterly budget review summary.\n",
        "memory/2026-12-07.md": "# Ops\nUS operations status update.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        # Short English terms match exact word boundaries and never substring decoys
        r_ai = search.hybrid_search(conn, "AI", fts_only=True, spec=spec)
        assert [r["path"] for r in r_ai] == ["memory/2026-12-05.md"]

        r_go = search.hybrid_search(conn, "Go", fts_only=True, spec=spec)
        assert [r["path"] for r in r_go] == ["memory/2026-12-03.md"]

        r_ci = search.hybrid_search(conn, "CI", fts_only=True, spec=spec)
        assert [r["path"] for r in r_ci] == ["memory/2026-12-04.md"]

        # Mixed query with common English stopwords relies on BM25 IDF and puts Go/CLI doc at #1
        r_mix = search.hybrid_search(conn, "Go in a CLI", fts_only=True, spec=spec)
        assert r_mix and r_mix[0]["path"] == "memory/2026-12-03.md"

        # Standalone abbreviations like "US" are kept in word FTS (not dropped as stopwords)
        r_us = search.hybrid_search(conn, "US budget", fts_only=True, spec=spec)
        assert {"memory/2026-12-06.md", "memory/2026-12-07.md"} <= {r["path"] for r in r_us}

        # Hard stopword filtering applies only to mixed-script ASCII IDF segments
        _, _, shorts_stop, _ = search._parse_query("in会議")
        assert shorts_stop == ["会議"]

        # Stopword-only query still succeeds cleanly via chunks_fts_words
        r_stop = search.hybrid_search(conn, "in", fts_only=True, spec=spec)
        assert any(r["path"] == "memory/2026-12-02.md" for r in r_stop)
    finally:
        conn.close()


def test_latin_non_shattering_identifier_diacritics_hangul_and_punctuation(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# Docs\n" + ("Project documentation for toolchain migration and release engineering notes. " * 3) + "Covers oauth_token rotation and utf-8 v2.0 c++ build.\n",
        "memory/2026-12-02.md": "# Config\nServer configuration checklist for Aurora API and Go runtime.\n",
        "memory/2026-12-03.md": "# Berlin Only\nVisited Berlin office for quarterly planning.\n",
        "memory/2026-12-04.md": "# Berlin Café\nReviewed multilingual résumé templates at a Berlin café near München.\n",
        "memory/2026-12-05.md": "# Seoul Notes\nAI회의록 정리 및 검색 품질 검토.\n",
        "memory/2026-12-06.md": "# Decoy\nWaiting on main daily email details.\n",
        "memory/2026-12-07.md": "# C\nC note.\n",
        "memory/2026-12-08.md": "# CSharp\nC# guide.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        # Latin token is NOT shattered into 3-char fragments ("configuration" must not match "documentation")
        r_cfg = search.hybrid_search(conn, "configuration", fts_only=True, spec=spec)
        assert [r["path"] for r in r_cfg] == ["memory/2026-12-02.md"]

        # Whole-token Latin trigram still finds identifier substrings ("auth" -> "oauth_token")
        r_auth = search.hybrid_search(conn, "auth", fts_only=True, spec=spec)
        assert [r["path"] for r in r_auth] == ["memory/2026-12-01.md"]

        # Multi-word diacritic query ranks "Berlin café" above "Berlin" alone
        r_cafe = search.hybrid_search(conn, "Berlin cafe", fts_only=True, spec=spec)
        assert r_cafe and r_cafe[0]["path"] == "memory/2026-12-04.md"

        r_mun = search.hybrid_search(conn, "munchen resume", fts_only=True, spec=spec)
        assert [r["path"] for r in r_mun] == ["memory/2026-12-04.md"]

        # Hangul mixed-script splits "AI회의" -> ["ai", "회의"] without false "waiting" match
        _, _, shorts_ko, _ = search._parse_query("AI회의")
        assert "ai" in shorts_ko and "회의" in shorts_ko
        r_ko = search.hybrid_search(conn, "AI회의", fts_only=True, spec=spec)
        assert [r["path"] for r in r_ko] == ["memory/2026-12-05.md"]

        # Surrounding ASCII & fullwidth punctuation trimmed while inner/trailing identifier punctuation preserved
        assert search.hybrid_search(conn, "API?", fts_only=True, spec=spec)[0]["path"] == "memory/2026-12-02.md"
        assert search.hybrid_search(conn, "API，", fts_only=True, spec=spec)[0]["path"] == "memory/2026-12-02.md"
        assert search.hybrid_search(conn, "API？", fts_only=True, spec=spec)[0]["path"] == "memory/2026-12-02.md"
        assert search.hybrid_search(conn, "Go,", fts_only=True, spec=spec)[0]["path"] == "memory/2026-12-02.md"
        assert search.hybrid_search(conn, "（Go）", fts_only=True, spec=spec)[0]["path"] == "memory/2026-12-02.md"
        assert [r["path"] for r in search.hybrid_search(conn, "v2.0", fts_only=True, spec=spec)] == ["memory/2026-12-01.md"]
        assert [r["path"] for r in search.hybrid_search(conn, "utf-8", fts_only=True, spec=spec)] == ["memory/2026-12-01.md"]
        assert [r["path"] for r in search.hybrid_search(conn, "oauth_token", fts_only=True, spec=spec)] == ["memory/2026-12-01.md"]
        r_cpp = search.hybrid_search(conn, "C++", fts_only=True, spec=spec)
        assert [r["path"] for r in r_cpp] == ["memory/2026-12-01.md"]
        r_cs = search.hybrid_search(conn, "C#", fts_only=True, spec=spec)
        assert [r["path"] for r in r_cs] == ["memory/2026-12-08.md"]
    finally:
        conn.close()


def test_nfkc_fallback_guard_avoids_full_scan_on_ascii_and_accented_corpora(tmp_path, monkeypatch):
    docs = {
        **{f"memory/2026-11-{i:02d}.md": f"# ASCII {i}\nPure ASCII technical log entry number {i}.\n" for i in range(1, 15)},
        **{f"memory/2026-12-{i:02d}.md": f"# Café {i}\nMet at the café in München number {i}.\n" for i in range(1, 24)},
        "memory/2026-12-24.md": "# Café CJK\nMet at the café in München and visited 京都.\n",
        "memory/2026-12-28.md": "# Special\nStraße und ＡＩ note.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        real_fold = search._fold
        folded_inputs: list[str | None] = []

        def spy_fold(text):
            folded_inputs.append(text)
            return real_fold(text)

        monkeypatch.setattr(search, "_fold", spy_fold)

        # Pure-ASCII miss folds zero ASCII or accented café chunk bodies
        assert search.hybrid_search(conn, "appendix", fts_only=True, spec=spec) == []
        assert not any(t and ("technical log entry" in t or "Met at the café" in t) for t in folded_inputs)

        # Word-index hit + absent CJK short term skips second-pass fallback SQL completely
        folded_inputs.clear()
        traced_sql: list[str] = []
        conn.set_trace_callback(traced_sql.append)
        try:
            hits_cafe = search.hybrid_search(conn, "café 会議", fts_only=True, spec=spec)
        finally:
            conn.set_trace_callback(None)
        assert hits_cafe
        assert not any(t and "Met at the café" in t for t in folded_inputs)
        assert not any("FROM chunks_nfkc" in sql or "GLOB" in sql for sql in traced_sql)

        # Indexed normalized candidate lookup finds Straße/ＡＩ without folding any café decoy bodies
        folded_inputs.clear()
        hits_ss = search.hybrid_search(conn, "STRASSE", fts_only=True, spec=spec)
        assert [h["path"] for h in hits_ss] == ["memory/2026-12-28.md"]
        assert not any(t and "Met at the café" in t for t in folded_inputs)

        folded_inputs.clear()
        hits_fw = search.hybrid_search(conn, "AI", fts_only=True, spec=spec)
        assert [h["path"] for h in hits_fw] == ["memory/2026-12-28.md"]
        assert not any(t and "Met at the café" in t for t in folded_inputs)
    finally:
        conn.close()


def test_rrf_paraphrase_resilience_and_explain_breakdown(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# Paraphrase Target\nQuarterly billing reconciliation finished with finance.\n",
        "memory/2026-12-02.md": "# Weak Lexical Noise\nGeneral weekly checklist notes with unrelated details.\n",
    }
    vec_map = {
        "Quarterly billing": [1.0, 0.0, 0.0, 0.0],  # Vec #1, cosine ~1.0
        "Weak Lexical Noise": [0.15, 0.98, 0.0, 0.0],  # Low cosine (~0.15), Vec rank #14
    }
    # 12 closer semantic neighbors without the noisy lexical token
    for i in range(3, 15):
        key = f"Neighbor {i:02d}"
        docs[f"memory/2026-12-{i:02d}.md"] = f"# {key}\nGeneral sprint summary {i}.\n"
        c = 0.65 - (i - 3) * 0.03
        vec_map[key] = [c, (1.0 - c * c) ** 0.5, 0.0, 0.0]
    # 8 additional low-cosine docs containing "checklist" so its BM25 IDF stays low
    for i in range(15, 23):
        key = f"Archive {i:02d}"
        docs[f"memory/2026-12-{i:02d}.md"] = f"# {key}\nRoutine checklist log {i}.\n"
        vec_map[key] = [0.05, 0.99, 0.0, 0.0]

    db_path, spec, _ = _setup_corpus(tmp_path, docs, vec_map=vec_map)
    conn = db.open_db(db_path)
    try:
        q_emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # Weak Lexical Noise is FTS #1 (low-IDF "checklist" among 5 query terms) with low cosine (0.15, Vec #14),
        # while Paraphrase Target has 0 lexical overlap and cosine 1.0 (Vec #1).
        # With P4 RRF tuning (HYBRID_FTS_BASE=0.35, HYBRID_REL_VEC_MIX=0.25), Paraphrase Target wins #1.
        res = search.hybrid_search(
            conn,
            "invoice settlement approval status checklist",
            limit=10,
            spec=spec,
            query_emb=q_emb,
            explain=True,
        )
        assert res and res[0]["path"] == "memory/2026-12-01.md"
        ex = res[0]["explain"]
        assert {"fts", "vec", "rrf", "fts_weight", "fts_bm25", "fts_short_idf", "fts_rank", "vec_sim", "vec_rank"} <= set(ex)
        assert ex["fts"] == 0.0 and ex["fts_rank"] is None
        assert ex["vec_rank"] == 1 and ex["vec_sim"] >= 0.99
        assert ex["fts_weight"] < 1.0
        assert abs(ex["rrf"] - round(ex["fts"] + ex["vec"], 6)) < 1e-6

        weak_hit = next((r for r in res if r["path"] == "memory/2026-12-02.md"), None)
        assert weak_hit is not None
        weak_ex = weak_hit["explain"]
        assert weak_ex["fts"] > 0.0 and weak_ex["fts_bm25"] > 0.0 and weak_ex["fts_short_idf"] == 0.0
        # Verify cosine-margin weighting strictly lowers the vector contribution of a low-cosine result
        unweighted_vec = search.HYBRID_VEC_WEIGHT / (search.HYBRID_RRF_K + weak_ex["vec_rank"] - 1)
        expected_rel_vec = (1.0 - search.HYBRID_REL_VEC_MIX) + search.HYBRID_REL_VEC_MIX * (weak_ex["vec_sim"] / ex["vec_sim"])
        expected_weak_vec = (search.HYBRID_VEC_WEIGHT * expected_rel_vec) / (search.HYBRID_RRF_K + weak_ex["vec_rank"] - 1)
        assert weak_ex["vec"] < unweighted_vec * 0.85
        assert abs(weak_ex["vec"] - expected_weak_vec) < 5e-5
        assert res[0]["score"] > weak_hit["score"]

        # explain=False omits the explain key
        res_plain = search.hybrid_search(conn, "invoice settlement approval status checklist", spec=spec, query_emb=q_emb)
        assert "explain" not in res_plain[0]
    finally:
        conn.close()


def test_mixed_script_word_boundary_no_substring_leak(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# Decoy\nWaiting on main daily email detail container.\n",
        "memory/2026-12-02.md": "# AI Notes\nAI agent architecture review.\n",
        "memory/2026-12-03.md": "# AI会議\nAI会議の議事録フォーマット。\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        hits = search.hybrid_search(conn, "AI会議", fts_only=True, spec=spec)
        paths = [h["path"] for h in hits]
        assert paths[0] == "memory/2026-12-03.md"
        assert "memory/2026-12-02.md" in paths
        assert "memory/2026-12-01.md" not in paths
    finally:
        conn.close()


def test_unspaced_sea_script_korean_compound_and_punct_only(tmp_path):
    tri, words, shorts, _ = search._parse_query("ประเทศไทย")
    assert "ประเทศไทย" in tri and len(tri) > 1 and words == [] and shorts == []

    docs = {
        "memory/2026-12-01.md": "# 정기 회의\n매주 정기 회의 안건 정리.\n",
        "memory/2026-12-02.md": "# 복합어\nAI회의록 검토 완료.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        r_ko = search.hybrid_search(conn, "회의", fts_only=True, spec=spec)
        assert {r["path"] for r in r_ko} == {"memory/2026-12-01.md", "memory/2026-12-02.md"}
        assert search.hybrid_search(conn, "??? ... !!!", fts_only=True, spec=spec) == []
    finally:
        conn.close()


def test_vec_search_preallocated_skips_corrupt_blobs_and_filters(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# A\nAlpha note.\n",
        "memory/2026-12-02.md": "# B\nBeta note.\n",
    }
    vec_map = {"Alpha": [1.0, 0.0, 0.0, 0.0], "Beta": [0.0, 1.0, 0.0, 0.0]}
    db_path, spec, _ = _setup_corpus(tmp_path, docs, vec_map=vec_map)
    conn = db.open_db(db_path, write=True)
    try:
        # Insert a corrupt short embedding blob directly to verify _vec_search skips it cleanly
        conn.execute(
            "INSERT INTO chunks(path, heading, heading_path, doc_date, start_line, meta, text, embedding) "
            "VALUES ('memory/2026-12-03.md', 'Bad', 'Bad', '2026-12-03', 1, '[bad]', 'Bad blob', ?)",
            (b"tiny",),
        )
        conn.commit()
        hits = search._vec_search(conn, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), pool=5, since_str=None, allowed_ids=None)
        assert len(hits) == 2
        assert hits[0][1] > hits[1][1]
    finally:
        conn.close()


def test_standalone_short_word_no_diacritic_boundary_false_positive(tmp_path):
    db_path, spec, _ = _setup_corpus(tmp_path, {"memory/2026-12-01.md": "# Bird\nUn goéland vole.\n"})
    conn = db.open_db(db_path)
    try:
        assert search.hybrid_search(conn, "Go", fts_only=True, spec=spec) == []
    finally:
        conn.close()

    # Standalone NFKC fallback enforces Unicode word boundaries and does not apply SHORT_TERM_WEIGHT
    db_path2, spec2, _ = _setup_corpus(
        tmp_path / "sub",
        {
            "memory/2026-12-01.md": "# Compound\nHauptstraße note.\n",
            "memory/2026-12-02.md": "# Standalone\nDie Straße ist frei.\n",
        },
    )
    conn2 = db.open_db(db_path2)
    try:
        hits = search.hybrid_search(conn2, "STRASSE", fts_only=True, spec=spec2, explain=True)
        assert [h["path"] for h in hits] == ["memory/2026-12-02.md"]
        assert hits[0]["explain"]["fts_bm25"] == 0.0
        assert 0.0 < hits[0]["explain"]["fts_short_idf"] < 2.0
    finally:
        conn2.close()


def test_mixed_script_latin_segment_uses_word_fts_and_no_latin_shattering(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# French\nUn élève étudie.\n",
        "memory/2026-12-02.md": "# Building\nElevator maintenance.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        res = search.hybrid_search(conn, "eleve会議", fts_only=True, spec=spec)
        assert [r["path"] for r in res] == ["memory/2026-12-01.md"]

        # Accented mixed-script token must not shatter into ASCII short fragments
        tri, words, shorts, _ = search._parse_query("élève会議")
        assert "élève" in words and shorts == ["会議"] and tri == ["élève会議"]
    finally:
        conn.close()


def test_explain_separates_fts_bm25_and_short_term_idf(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# 税務\n納税書を確認した。\n",
        "memory/2026-12-02.md": "# AI会議\nAI会議の議事録フォーマット。\n",
        "memory/2026-12-03.md": "# Aurora\nAurora release checklist.\n",
        "memory/2026-12-04.md": "# Filler1\nAlpha beta gamma.\n",
        "memory/2026-12-05.md": "# Filler2\nDelta epsilon zeta.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        # 1-char CJK matches via short-term IDF only -> fts_bm25 must be 0.0 and fts_weight uses combined lex score
        r_tax = search.hybrid_search(conn, "税", fts_only=True, spec=spec, explain=True)
        assert r_tax and r_tax[0]["path"] == "memory/2026-12-01.md"
        assert r_tax[0]["explain"]["fts_bm25"] == 0.0
        assert r_tax[0]["explain"]["fts_short_idf"] > 0.0
        assert r_tax[0]["explain"]["fts_weight"] > search.HYBRID_FTS_BASE

        # Mixed-script matches both FTS5 BM25 and short-term IDF
        r_mix = search.hybrid_search(conn, "AI会議", fts_only=True, spec=spec, explain=True)
        assert r_mix and r_mix[0]["path"] == "memory/2026-12-02.md"
        assert r_mix[0]["explain"]["fts_bm25"] > 0.0
        assert r_mix[0]["explain"]["fts_short_idf"] > 0.0

        # Standard word query matches FTS5 BM25 only -> fts_short_idf must be 0.0
        r_word = search.hybrid_search(conn, "Aurora", fts_only=True, spec=spec, explain=True)
        assert r_word and r_word[0]["path"] == "memory/2026-12-03.md"
        assert r_word[0]["explain"]["fts_bm25"] > 0.0
        assert r_word[0]["explain"]["fts_short_idf"] == 0.0
    finally:
        conn.close()


def test_inflight_search_snapshot_isolation_and_post_snapshot_cache_persist(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Zebra\nZebra stripes field note.\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _spec(4)
    embed_calls: list[list[str]] = []

    def embed_fn(texts):
        embed_calls.append(list(texts))
        return [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in texts]

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    # Put DB into WAL mode so concurrent backup publishes a new generation while reader holds snapshot
    cw = db.open_db(db_path, write=True)
    cw.close()

    conn = db.open_db(db_path)
    real_lex = search._lexical_search
    published = False

    def interleaved_lex(*args, **kwargs):
        nonlocal published
        res = real_lex(*args, **kwargs)
        if not published:
            published = True
            f1.write_text("# Rhinoceros\nRhinoceros horn field note.\n", encoding="utf-8")
            db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
        return res

    monkeypatch.setattr(search, "_lexical_search", interleaved_lex)
    try:
        calls_before = len(embed_calls)
        hits = search.hybrid_search(conn, "zebra", spec=spec, embed_fn=embed_fn)
        assert published
        assert hits and hits[0]["heading"] == "Zebra"
        assert not conn.in_transaction
        assert len(embed_calls) == calls_before + 2  # 1 query miss + 1 rebuild chunk

        # Query embedding miss was persisted AFTER snapshot ended -> repeated query hits cache
        calls_after = len(embed_calls)
        v_cached, is_hit = db.get_cached_query_embedding(conn, "zebra", spec=spec, embed_fn=embed_fn)
        assert is_hit and v_cached.shape == (4,) and len(embed_calls) == calls_after

        # Subsequent search sees the newly published Rhinoceros generation
        hits2 = search.hybrid_search(conn, "rhinoceros", fts_only=True, spec=spec)
        assert hits2 and hits2[0]["heading"] == "Rhinoceros"
    finally:
        conn.close()


def test_nfkc_indexed_fallback_mixed_width_superscript_and_short_punctuated(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# MixedWidth\nAＩ notes and x² formula and Ｃ＃ guide.\n",
        "memory/2026-12-02.md": "# CjkAdjacent\n（AＩ）とx²。そしてＣ＃、のメモ。\n",
        "memory/2026-12-03.md": "# Decoys\nwAＩting ax² x²0 abc＃ c＃2.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        for q in ("AI", "x2", "C#"):
            hits = search.hybrid_search(conn, q, fts_only=True, spec=spec)
            assert {h["path"] for h in hits} == {"memory/2026-12-01.md", "memory/2026-12-02.md"}, (q, hits)
    finally:
        conn.close()


def test_script_boundary_punctuation_compound_and_mixed_segments(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# Compound\n서울-부산 KTX 노선 안내.\n",
        "memory/2026-12-02.md": "# SeoulOnly\n서울 본사 주간 보고.\n",
        "memory/2026-12-03.md": "# BusanOnly\n부산 지사 출장 일정.\n",
        "memory/2026-12-04.md": "# French\nUn élève étudie le soir.\n",
        "memory/2026-12-05.md": "# Elevator\nElevator maintenance log.\n",
        "memory/2026-12-06.md": "# CPP\nC++ compiler migration note.\n",
        "memory/2026-12-07.md": "# CSharp\nC# service guide.\n",
        "memory/2026-12-08.md": "# PlainC\nC note.\n",
        "memory/2026-12-09.md": "# PlusCompound\n서울+부산 통합 노선 안내.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        # Hyphen and plus between Hangul runs stay compound queries (no separate Seoul/Busan hits)
        r_ko = search.hybrid_search(conn, "서울-부산", fts_only=True, spec=spec)
        assert [r["path"] for r in r_ko] == ["memory/2026-12-01.md"]
        r_ko_plus = search.hybrid_search(conn, "서울+부산", fts_only=True, spec=spec)
        assert [r["path"] for r in r_ko_plus] == ["memory/2026-12-09.md"]

        # Script-boundary separator trimmed from Latin word segment while rejecting substring decoy
        r_fr = search.hybrid_search(conn, "eleve-会議", fts_only=True, spec=spec)
        assert [r["path"] for r in r_fr] == ["memory/2026-12-04.md"]

        # Identifier punctuation preserved when script-boundary separator is trimmed
        r_cpp = search.hybrid_search(conn, "C++-会議", fts_only=True, spec=spec)
        assert [r["path"] for r in r_cpp] == ["memory/2026-12-06.md"]

        r_cs = search.hybrid_search(conn, "C#-会議", fts_only=True, spec=spec)
        assert [r["path"] for r in r_cs] == ["memory/2026-12-07.md"]
    finally:
        conn.close()


def test_literal_punctuation_identifiers_beat_word_only_decoys(tmp_path):
    docs = {
        "memory/2026-12-01.md": (
            "# LongSpec\n"
            + ("Extended engineering migration log with detailed release verification steps. " * 6)
            + "Covers v2.0, utf-8, and oauth_token handling.\n"
        ),
        "memory/2026-12-02.md": "# ShortV2\nv2 0 release.\n",
        "memory/2026-12-03.md": "# ShortUTF\nutf 8 note.\n",
        "memory/2026-12-04.md": "# ShortOAuth\noauth token.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        for q in ("v2.0", "utf-8", "oauth_token"):
            hits = search.hybrid_search(conn, q, fts_only=True, spec=spec)
            assert [h["path"] for h in hits] == ["memory/2026-12-01.md"], (q, hits)
    finally:
        conn.close()


def test_read_snapshot_and_search_close_transaction_under_autocommit(tmp_path):
    if not hasattr(sqlite3, "LEGACY_TRANSACTION_CONTROL"):
        pytest.skip("sqlite3 autocommit=True requires Python 3.12+")
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Zebra\nZebra stripes field note.\n", encoding="utf-8")
    db_path = tmp_path / "autocommit.db"
    spec = _spec(4)
    embed_fn = lambda xs: [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in xs]

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    cw = db.open_db(db_path, write=True)
    cw.close()

    conn = sqlite3.connect(db_path, autocommit=True)
    try:
        hits1 = search.hybrid_search(conn, "zebra", spec=spec, embed_fn=embed_fn)
        assert hits1 and hits1[0]["heading"] == "Zebra"
        assert not conn.in_transaction
        _, hit_cached = db.get_cached_query_embedding(
            conn, "zebra", spec=spec, embed_fn=lambda xs: [np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)]
        )
        assert hit_cached and not conn.in_transaction

        f1.write_text("# Rhinoceros\nRhinoceros horn field note.\n", encoding="utf-8")
        db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)

        # Same autocommit connection must see the newly published generation, not the old snapshot
        hits2 = search.hybrid_search(conn, "rhinoceros", fts_only=True, spec=spec)
        assert hits2 and hits2[0]["heading"] == "Rhinoceros"
        assert not conn.in_transaction
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()


def test_script_boundary_trimming_preserves_outer_identifier_punctuation(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# Flags\nUse --help option, _id column, and foo_ helper.\n",
        "memory/2026-12-02.md": "# Plain\nNeed help with id lookup and foo notes.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        _, words_help, _, _ = search._parse_query("--help会議")
        _, words_id, _, _ = search._parse_query("_id会議")
        assert "help" not in words_help
        assert "id" not in words_id

        for q in ("--help会議", "--help-会議", "_id会議", "会議foo_"):
            hits = search.hybrid_search(conn, q, fts_only=True, spec=spec)
            assert [h["path"] for h in hits] == ["memory/2026-12-01.md"], (q, hits)
    finally:
        conn.close()


def test_literal_punctuation_matches_diacritics_and_compatibility_without_decoys(tmp_path):
    docs = {
        "memory/2026-12-01.md": "# CafeHyphen\nVisited café-bar downtown.\n",
        "memory/2026-12-02.md": "# CafeDecoy\ncafe bar menu.\n",
        "memory/2026-12-03.md": "# API\nAPI design notes.\n",
        "memory/2026-12-04.md": "# OAuthFW\nHandles oauth＿token rotation.\n",
        "memory/2026-12-05.md": "# OAuthDecoy\noauth token note.\n",
        "memory/2026-12-06.md": "# V2FW\nMigrated to ｖ２．０ runtime.\n",
        "memory/2026-12-07.md": "# V2Decoy\nv2 0 release.\n",
        "memory/2026-12-08.md": "# CSharpFW\nＣ＃ service handbook.\n",
        "memory/2026-12-09.md": "# CDecoy\nC note.\n",
        "memory/2026-12-10.md": "# AsciiHyphen\nChecked resume-kit notes.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        # Diacritic literal match without space-separated decoy
        r_cafe = search.hybrid_search(conn, "cafe-bar", fts_only=True, spec=spec)
        assert [h["path"] for h in r_cafe] == ["memory/2026-12-01.md"]

        # Reverse diacritic (accented query -> ASCII hyphenated doc)
        r_rev = search.hybrid_search(conn, "résumé-kit", fts_only=True, spec=spec)
        assert [h["path"] for h in r_rev] == ["memory/2026-12-10.md"]

        # Compatibility literal match survives even when another term ("API") hits FTS
        r_oauth = search.hybrid_search(conn, "API oauth_token", fts_only=True, spec=spec)
        oauth_paths = {h["path"] for h in r_oauth}
        assert {"memory/2026-12-03.md", "memory/2026-12-04.md"} <= oauth_paths
        assert "memory/2026-12-05.md" not in oauth_paths

        r_v2 = search.hybrid_search(conn, "API v2.0", fts_only=True, spec=spec)
        v2_paths = {h["path"] for h in r_v2}
        assert {"memory/2026-12-03.md", "memory/2026-12-06.md"} <= v2_paths
        assert "memory/2026-12-07.md" not in v2_paths

        r_cs = search.hybrid_search(conn, "API C#", fts_only=True, spec=spec)
        cs_paths = {h["path"] for h in r_cs}
        assert {"memory/2026-12-03.md", "memory/2026-12-08.md"} <= cs_paths
        assert "memory/2026-12-09.md" not in cs_paths
    finally:
        conn.close()


def test_tier_boost_daily_recency_decay_filters_and_frontmatter_aliases(tmp_path):
    docs = {
        "MEMORY.md": "# Evergreen\nAurora deployment policy.\n",
        "memory/bank/world.md": "# Bank\nAurora deployment policy.\n",
        "memory/people/alex.md": (
            "---\nsummary: Technical writer\naliases: [アレックス]\ntags: [docs]\n---\n"
            "# Alex\n## Notes\n- Reviews Aurora release checklists.\n"
        ),
        "memory/2025-01-01.md": "# Old Daily\nAurora deployment policy.\n",
        "memory/2026-12-08.md": "# Recent Daily\nAurora deployment policy.\n",
        "memory/2026-12-20.md": "# Future Daily\nAurora deployment policy.\n",
        "memory/2026-12-05.md": "# Multi\n## S1\nAurora deployment policy.\n## S2\nAurora deployment policy.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    ref_today = datetime.date(2026, 12, 9)
    conn = db.open_db(db_path)
    try:
        # 1. Tier boost elevates evergreen & bank above daily; evergreen never decays
        hits = search.hybrid_search(
            conn, "Aurora deployment policy", limit=10, fts_only=True, spec=spec, recency_today=ref_today, explain=True
        )
        by_path = {h["path"]: h for h in hits}
        assert by_path["MEMORY.md"]["tier"] == "evergreen"
        assert by_path["MEMORY.md"]["explain"]["tier_boost"] > 1.0
        assert by_path["MEMORY.md"]["explain"]["recency_boost"] == 1.0
        assert by_path["memory/bank/world.md"]["tier"] == "bank"
        assert by_path["MEMORY.md"]["score"] > by_path["memory/2026-12-08.md"]["score"]
        assert by_path["memory/bank/world.md"]["score"] > by_path["memory/2026-12-08.md"]["score"]

        # 2. Daily-only soft recency decay favors recent daily over old daily; future date does not decay
        assert by_path["memory/2026-12-08.md"]["score"] > by_path["memory/2025-01-01.md"]["score"]
        assert by_path["memory/2025-01-01.md"]["explain"]["recency_boost"] < by_path["memory/2026-12-08.md"]["explain"]["recency_boost"]
        assert by_path["memory/2026-12-20.md"]["explain"]["recency_boost"] == 1.0

        # 3. recency=False disables decay
        no_rec = search.hybrid_search(
            conn, "Aurora deployment policy", limit=10, fts_only=True, spec=spec, recency=False, recency_today=ref_today, explain=True
        )
        assert all(h["explain"]["recency_boost"] == 1.0 for h in no_rec)

        # 4. --until and --since date window + inverted window returns empty
        window = search.hybrid_search(
            conn, "Aurora deployment policy", limit=10, fts_only=True, spec=spec, since="2026-12-01", until="2026-12-10"
        )
        assert window and all("2026-12-01" <= (h["doc_date"] or "") <= "2026-12-10" for h in window)
        assert search.hybrid_search(conn, "Aurora", fts_only=True, spec=spec, since="2026-12-10", until="2026-12-01") == []

        # 5. --tier filter & invalid tier error
        bank_only = search.hybrid_search(conn, "Aurora deployment policy", fts_only=True, spec=spec, tiers=["bank"])
        assert [h["path"] for h in bank_only] == ["memory/bank/world.md"]
        with pytest.raises(ValueError, match="Unsupported memory tier"):
            search.hybrid_search(conn, "Aurora", fts_only=True, spec=spec, tiers=["bogus"])

        # 6. --max-per-file caps hits from multi-chunk files
        capped = search.hybrid_search(
            conn, "Aurora deployment policy", limit=10, fts_only=True, spec=spec, path_filter="2026-12-05", max_per_file=1
        )
        assert len(capped) == 1
        with pytest.raises(ValueError, match="max_per_file"):
            search.hybrid_search(conn, "Aurora", fts_only=True, spec=spec, max_per_file=0)

        # 7. Frontmatter alias search matches entity sub-section and emits #L citation
        alias_hits = search.hybrid_search(conn, "アレックス", fts_only=True, spec=spec, explain=True)
        assert alias_hits and alias_hits[0]["path"] == "memory/people/alex.md"
        assert alias_hits[0]["tier"] == "entity"
        assert alias_hits[0]["citation"].startswith("memory/people/alex.md#L")
        assert alias_hits[0]["end_line"] >= alias_hits[0]["start_line"]
        assert "raw_rrf" in alias_hits[0]["explain"] and "score" in alias_hits[0]["explain"]
    finally:
        conn.close()


def test_max_per_file_widens_pool_when_one_file_saturates_initial_pool(tmp_path):
    big_sections = "\n".join(
        f"## Section {i:03d}\nAurora deployment policy detail {i} Aurora deployment policy.\n" for i in range(70)
    )
    docs = {
        "memory/2026-12-08.md": f"# Big File\n{big_sections}",
        "memory/2026-12-01.md": "# Small File\nAurora deployment policy brief note.\n",
    }
    db_path, spec, _ = _setup_corpus(tmp_path, docs)
    conn = db.open_db(db_path)
    try:
        hits = search.hybrid_search(conn, "Aurora deployment policy", limit=2, fts_only=True, spec=spec, max_per_file=1)
        assert {h["path"] for h in hits} == {"memory/2026-12-08.md", "memory/2026-12-01.md"}
    finally:
        conn.close()

