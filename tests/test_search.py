"""Offline tests for mboost.search (FTS5 trigram + 1-2 char IDF, RRF, filters, --fts-only)."""
from __future__ import annotations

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
        phrases, shorts, _ = search._parse_query("AI会議")
        assert "ai" in shorts and "会議" in shorts and "AI会議" in phrases

        # Pure Japanese phrase must NOT be mechanically segmented
        _, shorts_jp, _ = search._parse_query("青葉電機の会議日程")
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

