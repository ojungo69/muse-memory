"""Offline tests for mboost.db (SQLite BLOB schema, staged rebuild, incremental reuse, embed_cache, locks)."""
from __future__ import annotations

import hashlib
import os
import sqlite3
import threading

import numpy as np
import pytest

from mboost import config, db


def _dummy_spec(dim: int = 8, key: str = "dummy", name: str = "example/dummy") -> config.ModelSpec:
    return config.ModelSpec(key, name, name, "m.onnx", "tok.json", dim=dim, batch_size=8)


def _dummy_embed(dim: int = 8):
    calls: list[list[str]] = []

    def fn(texts):
        calls.append(list(texts))
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            vec = np.array([(b - 128) / 128.0 for b in h[:dim]], dtype=np.float32)
            out.append(vec)
        return out

    return fn, calls


def test_full_staged_rebuild_incremental_reuse_and_delete(tmp_path):
    root = tmp_path / "vault"
    mem_dir = root / "memory"
    mem_dir.mkdir(parents=True)
    f1 = mem_dir / "2026-11-25.md"
    f2 = mem_dir / "2026-11-26.md"
    f1.write_text("# 記録1\n北風クラウドの設定手順書を作成した。\n\n## セクション2\n変更されない段落。\n", encoding="utf-8")
    f2.write_text("# 記録2\n港湾物流のデモ機発送予定。\n", encoding="utf-8")

    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, calls = _dummy_embed(8)

    res1 = db.index_files(full=True, db_path=db_path, files=[f1, f2], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res1["total_chunks"] == 3
    assert res1["new_chunks"] == 3
    assert len(calls) == 1
    assert not list(tmp_path.glob("*.rebuild-*.tmp"))

    # No-op when files are unchanged
    res_noop = db.index_files(full=False, db_path=db_path, files=[f1, f2], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res_noop["files_indexed"] == 0
    assert len(calls) == 1

    # Edit f1 (1 chunk unchanged, 1 chunk modified) -> reuses unchanged embedding
    f1.write_text("# 記録1\n北風クラウドの設定手順書を更新した。\n\n## セクション2\n変更されない段落。\n", encoding="utf-8")
    st = f1.stat()
    os.utime(f1, (st.st_atime, st.st_mtime + 2))
    res_inc = db.index_files(full=False, db_path=db_path, files=[f1, f2], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res_inc["files_indexed"] == 1
    assert res_inc["new_chunks"] == 1
    assert res_inc["reused_chunks"] == 1
    assert len(calls) == 2 and len(calls[-1]) == 1

    # Delete f2 with no modified files -> commits deletion cleanly
    f2.unlink()
    res_del = db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res_del["files_deleted"] == 1
    assert res_del["total_chunks"] == 2

    status = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert status["fts_ok"] is True
    assert status["stale_files"] == [] and status["deleted_files"] == []
    assert db.format_staleness_notice(status) is None


def test_schema_and_model_mismatch_auto_rebuild(tmp_path):
    root = tmp_path / "vault"
    (root / "memory").mkdir(parents=True)
    f1 = root / "memory" / "2026-11-28.md"
    f1.write_text("# Aurora\nProject Beacon note.\n", encoding="utf-8")
    db_path = tmp_path / "index.db"

    spec_a = _dummy_spec(8, "model-a", "example/model-a")
    embed_a, _ = _dummy_embed(8)
    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec_a, embed_fn=embed_a, verbose=False)

    # Probe with model B (dim=16) raises IndexSchemaError
    spec_b = _dummy_spec(16, "model-b", "example/model-b")
    conn = db.open_db(db_path)
    try:
        with pytest.raises(db.IndexSchemaError, match="model/dim"):
            db.require_current_schema(conn, spec=spec_b, check_model=True)
        # fts-only check (check_model=False) still passes schema v2 check
        meta = db.require_current_schema(conn, spec=spec_b, check_model=False)
        assert meta["model_name"] == "example/model-a"
    finally:
        conn.close()

    # Incremental index_files with model B auto-switches to staged full rebuild
    embed_b, _ = _dummy_embed(16)
    res_b = db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec_b, embed_fn=embed_b, verbose=False)
    assert res_b["dim"] == 16 and res_b["total_chunks"] == 1

    # Legacy DB without embedding BLOB / index_meta raises IndexSchemaError
    legacy_db = tmp_path / "legacy.db"
    c = sqlite3.connect(legacy_db)
    c.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, text TEXT)")
    c.commit()
    with pytest.raises(db.IndexSchemaError, match="legacy"):
        db.require_current_schema(c, spec=spec_a)
    c.close()


def test_embed_cache_hit_preservation_corrupt_blob_and_readonly(tmp_path):
    root = tmp_path / "vault"
    (root / "memory").mkdir(parents=True)
    f1 = root / "memory" / "2026-11-28.md"
    f1.write_text("# タイトル\nキャッシュ試験ノート。\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, calls = _dummy_embed(8)

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    conn = db.open_db(db_path)
    try:
        v1, hit1 = db.get_cached_query_embedding(conn, "キャッシュ試験", spec=spec, embed_fn=embed_fn)
        assert not hit1
        v2, hit2 = db.get_cached_query_embedding(conn, "キャッシュ試験", spec=spec, embed_fn=embed_fn)
        assert hit2 and np.allclose(v1, v2)
        assert len(calls) == 2
    finally:
        conn.close()

    # Full staged rebuild preserves matching embed_cache
    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    st = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["embed_cache"] == 1 and st["fts_ok"] is True

    # Corrupt short blob -> treated as miss and overwritten
    conn = db.open_db(db_path, write=True)
    mkey = f"{spec.name}|{spec.dim}d|{spec.query_prefix}"
    qhash = hashlib.sha256("壊れキャッシュ".encode("utf-8")).hexdigest()
    conn.execute("INSERT INTO embed_cache VALUES (?,?,?,?)", (mkey, qhash, b"short", "2026-11-28"))
    conn.commit()
    vec, hit = db.get_cached_query_embedding(conn, "壊れキャッシュ", spec=spec, embed_fn=embed_fn)
    assert not hit and vec.shape == (8,)
    conn.close()

    # Read-only DB connection degrades gracefully on cache miss
    ro = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        vec2, hit2 = db.get_cached_query_embedding(ro, "未キャッシュ", spec=spec, embed_fn=embed_fn)
        assert not hit2 and vec2.shape == (8,)
    finally:
        ro.close()


def test_status_detects_staleness_and_corrupted_fts(tmp_path):
    root = tmp_path / "vault"
    (root / "memory").mkdir(parents=True)
    f1 = root / "memory" / "2026-11-28.md"
    f1.write_text("# 見出し\n初期内容。\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    f1.write_text("# 見出し\n更新後の内容です。\n", encoding="utf-8")
    st = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["stale_files"] == ["memory/2026-11-28.md"]
    assert "1 modified" in (db.format_staleness_notice(st) or "")

    # Corrupt FTS by editing chunks.text directly without updating chunks_fts
    conn = db.open_db(db_path, write=True)
    conn.execute("UPDATE chunks SET text = 'corrupted consistency'")
    conn.commit()
    conn.close()
    st_bad = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st_bad["fts_ok"] is False


def test_embed_fn_dim_mismatch_and_concurrent_file_lock(tmp_path):
    root = tmp_path / "vault"
    (root / "memory").mkdir(parents=True)
    f1 = root / "memory" / "2026-11-28.md"
    f1.write_text("# H\nBody\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)

    with pytest.raises(ValueError, match="dimension mismatch"):
        db.index_files(
            full=True,
            db_path=db_path,
            files=[f1],
            root=root,
            spec=spec,
            embed_fn=lambda xs: [np.ones(4, dtype=np.float32) for _ in xs],
            verbose=False,
        )
    assert not db_path.exists()

    # Concurrent file_lock serializes shared counter updates
    counter = [0]
    target = tmp_path / "shared.dat"

    def worker():
        for _ in range(15):
            with config.file_lock(target):
                v = counter[0]
                counter[0] = v + 1

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert counter[0] == 60


def test_index_respects_config_max_chunk_chars_and_status_limits(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    (root / "memory").mkdir(parents=True)
    note = root / "memory" / "2026-11-28.md"
    note.write_text("# Aurora\n" + ("長い合成文章のテストです。" * 25) + "\n", encoding="utf-8")

    cfg = config.load_config(root=root, max_chunk_chars=100, cwd=tmp_path)
    missing_st = db.inspect_index_status(cfg=cfg)
    assert missing_st["exists"] is False
    assert db.format_staleness_notice(missing_st) is None

    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)
    res = db.index_files(cfg=cfg, full=True, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res["total_chunks"] >= 3

    monkeypatch.setattr(config, "MAX_RECOMMENDED_CHUNKS", 2)
    over_st = db.inspect_index_status(cfg=cfg, spec=spec, check_fts=True)
    assert over_st["over_chunk_limit"] is True
    assert over_st["fts_ok"] is True


def test_schema_v2_to_v3_auto_rebuild_and_dual_fts_integrity(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-02.md"
    f1.write_text("# Go CI\nCafé in München and AI회의 notes.\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    # Create a schema v2 database (chunks + chunks_fts only, no chunks_fts_words)
    c = sqlite3.connect(db_path)
    c.executescript(
        "CREATE TABLE index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);"
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,"
        " heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,"
        " meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);"
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');"
        "INSERT INTO index_meta VALUES ('schema_version', '2'), ('model_name', 'example/dummy'), ('dim', '8');"
    )
    c.commit()
    with pytest.raises(db.IndexSchemaError, match="schema version mismatch"):
        db.require_current_schema(c, spec=spec, check_model=True)
    c.close()

    # Incremental index_files detects v2 mismatch and auto-rebuilds to v3 with dual FTS5
    res = db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res["total_chunks"] == 1
    st = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["schema_version"] == 3
    assert st["fts_ok"] is True

    # Corrupt ONLY chunks_fts_words by dropping a row from it while leaving chunks_fts intact
    conn = db.open_db(db_path, write=True)
    cid, meta_s, text_s = conn.execute("SELECT id, meta, text FROM chunks LIMIT 1").fetchone()
    conn.execute("INSERT INTO chunks_fts_words(chunks_fts_words, rowid, meta, text) VALUES('delete', ?, ?, ?)", (cid, meta_s, text_s))
    conn.commit()
    conn.close()
    st_bad = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st_bad["fts_ok"] is False


def test_inspect_staleness_lightweight(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-01.md"
    f2 = mem / "2026-12-02.md"
    f1.write_text("# Note 1\nBody 1\n", encoding="utf-8")
    f2.write_text("# Note 2\nBody 2\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)
    db.index_files(full=True, db_path=db_path, files=[f1, f2], root=root, spec=spec, embed_fn=embed_fn, verbose=False)

    conn = db.open_db(db_path)
    try:
        st_fresh = db.inspect_staleness(conn, db_path=db_path, files=[f1, f2], root=root)
        assert st_fresh["stale_files"] == [] and st_fresh["deleted_files"] == []
        assert db.format_staleness_notice(st_fresh) is None

        f1.write_text("# Note 1\nUpdated body\n", encoding="utf-8")
        st_mod = db.inspect_staleness(conn, db_path=db_path, files=[f1], root=root)
        assert st_mod["stale_files"] == ["memory/2026-12-01.md"]
        assert st_mod["deleted_files"] == ["memory/2026-12-02.md"]
        assert "1 modified / 1 deleted" in (db.format_staleness_notice(st_mod) or "")
    finally:
        conn.close()


def test_dual_fts_incremental_update_and_delete_stay_in_sync(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-01.md"
    f1.write_text("# OldTopic\nCafé München original note.\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    f1.write_text("# NewTopic\nGo CI updated note.\n", encoding="utf-8")
    st_f = f1.stat()
    os.utime(f1, (st_f.st_atime, st_f.st_mtime + 2))
    db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)

    conn = db.open_db(db_path)
    try:
        # Old tokens removed from both FTS5 tables; new tokens present
        assert conn.execute("SELECT rowid FROM chunks_fts_words WHERE chunks_fts_words MATCH '\"munchen\"'").fetchall() == []
        assert conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH '\"OldTopic\"'").fetchall() == []
        assert len(conn.execute("SELECT rowid FROM chunks_fts_words WHERE chunks_fts_words MATCH '\"Go\"'").fetchall()) == 1
    finally:
        conn.close()
    assert db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)["fts_ok"] is True

