"""Offline tests for mboost.db (SQLite BLOB schema, staged rebuild, incremental reuse, embed_cache, locks)."""
from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from mboost import config, db, search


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
    mkey = db._cache_model_key(spec)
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

    # Incremental index_files detects v2 mismatch and auto-rebuilds to v5 with dual FTS5
    res = db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res["total_chunks"] == 1
    st = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["schema_version"] == 5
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
    f1.write_text("# OldTopic\nCafé München AＩ original note.\n", encoding="utf-8")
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
        # Old tokens removed from both FTS5 tables and chunks_nfkc; new tokens present
        assert conn.execute("SELECT rowid FROM chunks_fts_words WHERE chunks_fts_words MATCH '\"munchen\"'").fetchall() == []
        assert conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH '\"OldTopic\"'").fetchall() == []
        assert conn.execute("SELECT COUNT(*) FROM chunks_nfkc").fetchone()[0] == 0
        assert len(conn.execute("SELECT rowid FROM chunks_fts_words WHERE chunks_fts_words MATCH '\"Go\"'").fetchall()) == 1
    finally:
        conn.close()
    assert db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)["fts_ok"] is True


def test_v2_to_v3_upgrade_with_open_wal_reader_and_pending_wal(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Upgraded\nClean v3 note after concurrent WAL upgrade.\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    # Populate a v2 WAL database with uncheckpointed WAL frames
    c = sqlite3.connect(db_path)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA wal_autocheckpoint=0")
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
    c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    blob = np.ones(8, dtype=np.float32).tobytes()
    for i in range(1, 26):
        txt = f"Legacy v2 body entry {i} " * 15
        c.execute(
            "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?)",
            (i, "memory/2026-12-01.md", f"H{i}", f"H{i}", "2026-12-01", i, f"[m{i}]", txt, blob),
        )
        c.execute("INSERT INTO chunks_fts(rowid, meta, text) VALUES (?,?,?)", (i, f"[m{i}]", txt))
    c.commit()

    # Hold a v2 read snapshot open on the pending WAL
    v2_reader = sqlite3.connect(db_path)
    v2_reader.execute("BEGIN")
    assert v2_reader.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 25
    c.close()
    wal_path = tmp_path / "index.db-wal"
    assert wal_path.exists() and wal_path.stat().st_size > 0

    # Deterministically catch any regression back to os.replace() while an old WAL exists
    real_replace = os.replace
    interleaved_conns: list[sqlite3.Connection] = []

    def guarded_replace(src, dst):
        real_replace(src, dst)
        if os.path.abspath(str(dst)) == str(db_path.resolve()):
            inter = db.open_db(db_path, write=True)
            interleaved_conns.append(inter)
            inter.execute("SELECT COUNT(*) FROM chunks").fetchone()

    monkeypatch.setattr(os, "replace", guarded_replace)

    # Concurrent reader polling during upgrade must never hit corruption
    stop_evt = threading.Event()
    reader_errors: list[Exception] = []

    def poll_reader():
        while not stop_evt.is_set():
            r = db.open_db(db_path)
            try:
                with db.read_snapshot(r):
                    sv = r.execute("SELECT value FROM index_meta WHERE key='schema_version'").fetchone()[0]
                    cnt = r.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
                assert (sv, cnt) in {("2", 25), ("5", 1)}
            except Exception as exc:
                reader_errors.append(exc)
                return
            finally:
                r.close()

    poller = threading.Thread(target=poll_reader)
    poller.start()
    try:
        res = db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
        assert res["total_chunks"] == 1
        # Open a second connection while the v2 reader is still open
        live = db.open_db(db_path)
        try:
            assert live.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            meta = db.require_current_schema(live, spec=spec, check_model=True)
            assert meta["schema_version"] == "5"
            assert live.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1
        finally:
            live.close()
        # Original v2 reader still sees its consistent snapshot
        assert v2_reader.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 25
    finally:
        stop_evt.set()
        poller.join(timeout=5.0)
        assert not poller.is_alive()
        for ic in interleaved_conns:
            ic.close()
        v2_reader.close()

    assert reader_errors == []
    assert not list(tmp_path.glob("*.rebuild-*.tmp"))
    st = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["schema_version"] == 5 and st["chunks"] == 1 and st["fts_ok"] is True


def test_pooling_change_identity_cache_isolation_and_v2_cache_migration(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Pooling\nVector pooling identity check.\n", encoding="utf-8")

    spec_mean = config.ModelSpec("same", "example/same", "example/same", "m.onnx", "tok.json", dim=4, query_prefix="query: ", pooling="mean")
    spec_cls = config.ModelSpec("same", "example/same", "example/same", "m.onnx", "tok.json", dim=4, query_prefix="query: ", pooling="cls")
    ef_mean = lambda xs: [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in xs]
    ef_cls = lambda xs: [np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) for _ in xs]

    db_path = tmp_path / "index.db"
    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec_mean, embed_fn=ef_mean, verbose=False)

    conn = db.open_db(db_path)
    try:
        # Schema check rejects mean -> cls change
        with pytest.raises(db.IndexSchemaError, match="pooling"):
            db.require_current_schema(conn, spec=spec_cls, check_model=True)

        # Query cache isolates mean vs cls vectors
        v_m1, hit_m1 = db.get_cached_query_embedding(conn, "pooling query", spec=spec_mean, embed_fn=ef_mean)
        assert not hit_m1
        v_m2, hit_m2 = db.get_cached_query_embedding(conn, "pooling query", spec=spec_mean, embed_fn=ef_mean)
        assert hit_m2 and np.allclose(v_m1, v_m2)

        v_c1, hit_c1 = db.get_cached_query_embedding(conn, "pooling query", spec=spec_cls, embed_fn=ef_cls)
        assert not hit_c1 and not np.allclose(v_c1, v_m1)
    finally:
        conn.close()

    # Incremental rebuild on pooling change rebuilds index and drops old mean cache (keeps only matching cls cache)
    db_path2 = tmp_path / "index2.db"
    db.index_files(full=True, db_path=db_path2, files=[f1], root=root, spec=spec_mean, embed_fn=ef_mean, verbose=False)
    conn2 = db.open_db(db_path2)
    db.get_cached_query_embedding(conn2, "q1", spec=spec_mean, embed_fn=ef_mean)
    conn2.close()

    db.index_files(full=False, db_path=db_path2, files=[f1], root=root, spec=spec_cls, embed_fn=ef_cls, verbose=False)
    st_cls = db.inspect_index_status(db_path=db_path2, files=[f1], root=root, spec=spec_cls, check_fts=True)
    assert st_cls["pooling"] == "cls" and st_cls["embed_cache"] == 0 and st_cls["fts_ok"] is True

    # Reverse switch (cls -> mean) also fails schema check
    conn2 = db.open_db(db_path2)
    try:
        with pytest.raises(db.IndexSchemaError, match="pooling"):
            db.require_current_schema(conn2, spec=spec_mean, check_model=True)
        v_cls_after, hit_cls_after = db.get_cached_query_embedding(conn2, "q1", spec=spec_cls, embed_fn=ef_cls)
        assert not hit_cls_after and np.allclose(v_cls_after, [0.0, 1.0, 0.0, 0.0])
    finally:
        conn2.close()

    # Legacy v2 cache entries are treated as mean-pooled: copied for mean, NOT copied for cls
    def _make_v2_with_cache(path):
        c = sqlite3.connect(path)
        c.executescript(
            "CREATE TABLE index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
            "CREATE TABLE files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);"
            "CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,"
            " heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,"
            " meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);"
            "CREATE VIRTUAL TABLE chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');"
            "CREATE TABLE embed_cache(model TEXT NOT NULL, text_hash TEXT NOT NULL, embedding BLOB NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (model, text_hash));"
            "INSERT INTO index_meta VALUES ('schema_version', '2'), ('model_name', 'example/same'), ('dim', '4');"
        )
        # Seed the historical v2 key format as a literal (with nonempty query_prefix)
        legacy_key = "example/same|4d|query: "
        qh = hashlib.sha256("v2 cached".encode("utf-8")).hexdigest()
        c.execute("INSERT INTO embed_cache VALUES (?,?,?,?)", (legacy_key, qh, np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tobytes(), "2026-12-01"))
        c.commit()
        c.close()

    v2_mean_db = tmp_path / "v2_mean.db"
    _make_v2_with_cache(v2_mean_db)
    db.index_files(full=False, db_path=v2_mean_db, files=[f1], root=root, spec=spec_mean, embed_fn=ef_mean, verbose=False)
    cm = db.open_db(v2_mean_db)
    try:
        vm, hit_vm = db.get_cached_query_embedding(cm, "v2 cached", spec=spec_mean, embed_fn=ef_cls)
        assert hit_vm and np.allclose(vm, [1.0, 0.0, 0.0, 0.0])
    finally:
        cm.close()

    v2_cls_db = tmp_path / "v2_cls.db"
    _make_v2_with_cache(v2_cls_db)
    db.index_files(full=False, db_path=v2_cls_db, files=[f1], root=root, spec=spec_cls, embed_fn=ef_cls, verbose=False)
    cc = db.open_db(v2_cls_db)
    try:
        vc, hit_vc = db.get_cached_query_embedding(cc, "v2 cached", spec=spec_cls, embed_fn=ef_cls)
        assert not hit_vc and np.allclose(vc, [0.0, 1.0, 0.0, 0.0])
    finally:
        cc.close()


def test_full_rebuild_recovers_corrupt_and_notadb_indexes(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Recovery\nClean rebuilt note.\n", encoding="utf-8")
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    # 1. SQLITE_NOTADB (garbage main file + stale WAL/SHM sidecars)
    db_bad = tmp_path / "notadb.db"
    db_bad.write_bytes(b"not a valid sqlite database file at all")
    Path(f"{db_bad}-wal").write_bytes(b"stale wal")
    Path(f"{db_bad}-shm").write_bytes(b"stale shm")

    res = db.index_files(full=True, db_path=db_bad, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res["total_chunks"] == 1
    assert not Path(f"{db_bad}-wal").exists() and not Path(f"{db_bad}-shm").exists()
    assert not list(tmp_path.glob(".notadb.db.corrupt-*"))
    st = db.inspect_index_status(db_path=db_bad, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["chunks"] == 1 and st["fts_ok"] is True

    # 2. Truncated DB file
    db_trunc = tmp_path / "trunc.db"
    db.index_files(full=True, db_path=db_trunc, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    db_trunc.write_bytes(db_trunc.read_bytes()[:200])
    db.index_files(full=True, db_path=db_trunc, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    st_t = db.inspect_index_status(db_path=db_trunc, files=[f1], root=root, spec=spec, check_fts=True)
    assert st_t["chunks"] == 1 and st_t["fts_ok"] is True

    # 3. Simulated SQLITE_CORRUPT during backup triggers quarantine-and-replace recovery
    db_corrupt = tmp_path / "corrupt.db"
    db.index_files(full=True, db_path=db_corrupt, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    c_wal = db.open_db(db_corrupt, write=True)
    c_wal.execute("PRAGMA wal_autocheckpoint=0")
    c_wal.execute("UPDATE index_meta SET value='5' WHERE key='schema_version'")
    c_wal.commit()
    c_wal.close()

    def raise_corrupt(_src, _dst):
        raise sqlite3.DatabaseError("database disk image is malformed")

    monkeypatch.setattr(db, "_backup_with_deadline", raise_corrupt)
    db.index_files(full=True, db_path=db_corrupt, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert not Path(f"{db_corrupt}-wal").exists() and not Path(f"{db_corrupt}-shm").exists()
    st_c = db.inspect_index_status(db_path=db_corrupt, files=[f1], root=root, spec=spec, check_fts=True)
    assert st_c["chunks"] == 1 and st_c["fts_ok"] is True


def test_backup_handles_delete_mode_reader_and_8k_wal_page_size(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# OldNote\nInitial content.\n", encoding="utf-8")
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    # 1. DELETE-mode destination with active reader held until backup enters publication
    db_del = tmp_path / "delete_mode.db"
    db.index_files(full=True, db_path=db_del, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    rd_started = threading.Event()
    backup_entered = threading.Event()
    rd_errors: list[BaseException] = []

    real_backup = db._backup_with_deadline

    def handshake_backup(src, dst):
        backup_entered.set()
        return real_backup(src, dst)

    def short_reader():
        r = None
        try:
            r = db.open_db(db_del)
            with db.read_snapshot(r):
                assert r.execute("SELECT heading FROM chunks").fetchall() == [("OldNote",)]
                rd_started.set()
                assert backup_entered.wait(timeout=5.0), "backup did not reach publication"
                time.sleep(0.05)
                assert r.execute("SELECT heading FROM chunks").fetchall() == [("OldNote",)]
        except BaseException as exc:
            rd_errors.append(exc)
        finally:
            rd_started.set()
            if r is not None:
                r.close()

    monkeypatch.setattr(db, "_backup_with_deadline", handshake_backup)
    th = threading.Thread(target=short_reader)
    th.start()
    try:
        assert rd_started.wait(timeout=5.0), "DELETE reader failed to start"
        assert rd_errors == []
        f1.write_text("# NewNote\nUpdated content.\n", encoding="utf-8")
        db.index_files(full=True, db_path=db_del, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    finally:
        backup_entered.set()
        th.join(timeout=5.0)
    assert not th.is_alive()
    assert rd_errors == []
    c_chk = sqlite3.connect(db_del)
    try:
        assert c_chk.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert c_chk.execute("SELECT heading FROM chunks").fetchall() == [("NewNote",)]
    finally:
        c_chk.close()
    monkeypatch.setattr(db, "_backup_with_deadline", real_backup)

    # 2. 8 KiB WAL destination with open WAL reader
    db_8k = tmp_path / "wal8k.db"
    c8 = sqlite3.connect(db_8k)
    c8.execute("PRAGMA page_size=8192")
    c8.execute("PRAGMA journal_mode=WAL")
    c8.execute("CREATE TABLE legacy(v TEXT)")
    c8.execute("INSERT INTO legacy VALUES ('old8k')")
    c8.commit()
    wal_reader = sqlite3.connect(db_8k)
    wal_reader.execute("BEGIN")
    assert wal_reader.execute("SELECT v FROM legacy").fetchone() == ("old8k",)
    c8.close()
    try:
        db.index_files(full=True, db_path=db_8k, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
        c8_after = sqlite3.connect(db_8k)
        try:
            assert c8_after.execute("PRAGMA page_size").fetchone()[0] == 8192
            assert c8_after.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
            assert c8_after.execute("SELECT heading FROM chunks").fetchall() == [("NewNote",)]
        finally:
            c8_after.close()
        assert wal_reader.execute("SELECT v FROM legacy").fetchone() == ("old8k",)
    finally:
        wal_reader.close()


def test_backup_respects_monotonic_deadline_on_writer_contention(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Locked\nContention test.\n", encoding="utf-8")
    db_path = tmp_path / "locked.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    cw = db.open_db(db_path, write=True)
    cw.close()

    locked_evt = threading.Event()
    release_evt = threading.Event()
    wr_errors: list[BaseException] = []

    def hold_writer():
        w = None
        try:
            w = sqlite3.connect(db_path)
            w.execute("BEGIN IMMEDIATE")
            locked_evt.set()
            release_evt.wait(timeout=5.0)
        except BaseException as exc:
            wr_errors.append(exc)
        finally:
            locked_evt.set()
            if w is not None:
                try:
                    if w.in_transaction:
                        w.execute("ROLLBACK")
                finally:
                    w.close()

    th = threading.Thread(target=hold_writer)
    th.start()
    try:
        assert locked_evt.wait(timeout=5.0), "writer failed to start"
        assert wr_errors == []
        monkeypatch.setattr(db, "BUSY_TIMEOUT_MS", 30)
        t0 = time.monotonic()
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
        elapsed = time.monotonic() - t0
        assert db._is_write_contention(exc_info.value)
        assert elapsed < 0.5
    finally:
        release_evt.set()
        th.join(timeout=5.0)
    assert not th.is_alive()
    assert wr_errors == []

    assert not list(tmp_path.glob("*.rebuild-*.tmp"))
    st = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["chunks"] == 1 and st["fts_ok"] is True


def test_freshly_staged_index_is_delete_mode_single_readonly_file(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Portable\nSingle read-only file test.\n", encoding="utf-8")
    ro_dir = tmp_path / "ro_dist"
    ro_dir.mkdir()
    db_path = ro_dir / "index.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    # SQLite header bytes 18-19 are (1, 1) for rollback journal (DELETE), not (2, 2) for WAL
    assert db_path.read_bytes()[18:20] == b"\x01\x01"
    assert not Path(f"{db_path}-wal").exists() and not Path(f"{db_path}-shm").exists()

    # Block any -shm creation (even under root) and also set read-only permissions (enforced on non-root)
    shm_blocker = ro_dir / "index.db-shm"
    shm_blocker.mkdir()
    os.chmod(db_path, 0o444)
    os.chmod(ro_dir, 0o555)
    try:
        ro = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            hits = search.hybrid_search(ro, "Portable", fts_only=True, spec=spec)
            assert hits and hits[0]["heading"] == "Portable"
        finally:
            ro.close()
        conn = db.open_db(db_path)
        try:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
            hits2 = search.hybrid_search(conn, "Portable", fts_only=True, spec=spec)
            assert hits2 and hits2[0]["heading"] == "Portable"
        finally:
            conn.close()
    finally:
        os.chmod(ro_dir, 0o755)
        os.chmod(db_path, 0o644)


def test_unmarked_v3_cls_requires_rebuild_and_invalidates_builtin_identity_cache(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# LegacyV3\nPooling migration check.\n", encoding="utf-8")

    # 1. Pre-fix unmarked v3 index containing legacy CLS chunk vectors must NOT pass as mean
    spec_mean = config.ModelSpec("custom", "example/custom", "example/custom", "m.onnx", "tok.json", dim=4, query_prefix="query: ", pooling="mean")
    spec_cls = config.ModelSpec("custom", "example/custom", "example/custom", "m.onnx", "tok.json", dim=4, query_prefix="query: ", pooling="cls")
    ef_mean = lambda xs: [np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for _ in xs]
    ef_cls = lambda xs: [np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32) for _ in xs]

    cls_db = tmp_path / "unmarked_cls_v3.db"
    db.index_files(full=True, db_path=cls_db, files=[f1], root=root, spec=spec_cls, embed_fn=ef_cls, verbose=False)
    c = sqlite3.connect(cls_db)
    c.execute("DELETE FROM index_meta WHERE key='pooling'")
    qh = hashlib.sha256("ambiguous query".encode("utf-8")).hexdigest()
    c.execute(
        "INSERT INTO embed_cache VALUES (?,?,?,?)",
        ("example/custom|4d|query: ", qh, np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32).tobytes(), "2026-12-09"),
    )
    c.commit()
    with pytest.raises(db.IndexSchemaError, match="pooling"):
        db.require_current_schema(c, spec=spec_mean, check_model=True)
    c.close()

    # Incremental index auto-rebuilds chunks to mean vectors and invalidates ambiguous custom legacy cache
    db.index_files(full=False, db_path=cls_db, files=[f1], root=root, spec=spec_mean, embed_fn=ef_mean, verbose=False)
    cm = db.open_db(cls_db)
    try:
        chunk_vec = np.frombuffer(cm.execute("SELECT embedding FROM chunks LIMIT 1").fetchone()[0], dtype=np.float32)
        assert np.allclose(chunk_vec, [1.0, 0.0, 0.0, 0.0])
        assert cm.execute("SELECT COUNT(*) FROM embed_cache").fetchone()[0] == 0
    finally:
        cm.close()

    # 2. Unmarked v3 index whose legacy cache shares the built-in E5 identity (name/dim/prefix)
    #    but was built with custom CLS pooling must NOT migrate that CLS vector on mean rebuild.
    e5_mean = config.get_model_specs()["multilingual-e5-small"]
    e5_cls = config.ModelSpec(
        "custom-e5-cls",
        e5_mean.name,
        e5_mean.repo_id,
        e5_mean.onnx_file,
        e5_mean.tokenizer_file,
        dim=e5_mean.dim,
        query_prefix=e5_mean.query_prefix,
        passage_prefix=e5_mean.passage_prefix,
        pooling="cls",
    )
    vec_cls = np.zeros(e5_mean.dim, dtype=np.float32)
    vec_cls[0] = 1.0
    vec_mean = np.zeros(e5_mean.dim, dtype=np.float32)
    vec_mean[1] = 1.0
    ef_e5_cls = lambda xs: [vec_cls.copy() for _ in xs]
    ef_e5_mean = lambda xs: [vec_mean.copy() for _ in xs]

    v3_cls_e5_db = tmp_path / "unmarked_v3_builtin_identity_cls.db"
    db.index_files(full=True, db_path=v3_cls_e5_db, files=[f1], root=root, spec=e5_cls, embed_fn=ef_e5_cls, verbose=False)
    cr = sqlite3.connect(v3_cls_e5_db)
    cr.execute("UPDATE index_meta SET value='3' WHERE key='schema_version'")
    cr.execute("DELETE FROM index_meta WHERE key='pooling'")
    cr.execute("DELETE FROM embed_cache")
    qh_rel = hashlib.sha256("shared identity cls query".encode("utf-8")).hexdigest()
    cr.execute(
        "INSERT INTO embed_cache VALUES (?,?,?,?)",
        ("intfloat/multilingual-e5-small|384d|query: ", qh_rel, vec_cls.tobytes(), "2026-12-09"),
    )
    cr.commit()
    with pytest.raises(db.IndexSchemaError):
        db.require_current_schema(cr, spec=e5_mean, check_model=True)
    cr.close()

    db.index_files(full=True, db_path=v3_cls_e5_db, files=[f1], root=root, spec=e5_mean, embed_fn=ef_e5_mean, verbose=False)
    cr2 = db.open_db(v3_cls_e5_db)
    try:
        assert cr2.execute("SELECT COUNT(*) FROM embed_cache").fetchone()[0] == 0
        got_v, got_hit = db.get_cached_query_embedding(cr2, "shared identity cls query", spec=e5_mean, embed_fn=ef_e5_mean)
        assert not got_hit and np.allclose(got_v, vec_mean)
    finally:
        cr2.close()
    st_rel = db.inspect_index_status(db_path=v3_cls_e5_db, files=[f1], root=root, spec=e5_mean, check_fts=True)
    assert st_rel["schema_version"] == 5 and st_rel["pooling"] == "mean" and st_rel["embed_cache"] == 1 and st_rel["fts_ok"] is True


def test_incremental_update_preserves_delete_mode_and_waits_for_active_reader(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# V1\nInitial note.\n", encoding="utf-8")
    db_path = tmp_path / "fresh_del.db"
    spec = _dummy_spec(8)
    base_embed, _ = _dummy_embed(8)

    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=base_embed, verbose=False)
    c0 = sqlite3.connect(db_path)
    try:
        assert c0.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
    finally:
        c0.close()

    # 1. No-op incremental run under a held DELETE-mode read snapshot succeeds without locking or switching to WAL
    r_hold = db.open_db(db_path)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(db, "BUSY_TIMEOUT_MS", 150)
            with db.read_snapshot(r_hold):
                assert r_hold.execute("SELECT heading FROM chunks").fetchall() == [("V1",)]
                res_noop = db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=base_embed, verbose=False)
                assert res_noop["files_indexed"] == 0 and res_noop["total_chunks"] == 1
    finally:
        r_hold.close()

    # 2. Modifying a file while a DELETE reader is open: incremental reads & embeds concurrently,
    #    waits for the reader at commit via busy_timeout, and preserves DELETE mode.
    f1.write_text("# V2\nUpdated note with more text.\n", encoding="utf-8")
    rd_ready = threading.Event()
    embed_started = threading.Event()
    rd_errors: list[BaseException] = []

    def reader_worker():
        r = None
        try:
            r = db.open_db(db_path)
            with db.read_snapshot(r):
                assert r.execute("SELECT heading FROM chunks").fetchall() == [("V1",)]
                rd_ready.set()
                assert embed_started.wait(timeout=5.0), "incremental index blocked before embedding"
                time.sleep(0.08)
                assert r.execute("SELECT heading FROM chunks").fetchall() == [("V1",)]
        except BaseException as exc:
            rd_errors.append(exc)
        finally:
            rd_ready.set()
            if r is not None:
                r.close()

    def tracked_embed(texts):
        embed_started.set()
        return base_embed(texts)

    th = threading.Thread(target=reader_worker)
    th.start()
    try:
        assert rd_ready.wait(timeout=5.0), "reader failed to start"
        assert rd_errors == []
        res_inc = db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=tracked_embed, verbose=False)
        assert res_inc["files_indexed"] == 1 and res_inc["total_chunks"] == 1
    finally:
        embed_started.set()
        th.join(timeout=5.0)
    assert not th.is_alive()
    assert rd_errors == []

    c1 = sqlite3.connect(db_path)
    try:
        assert c1.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert c1.execute("SELECT heading FROM chunks").fetchall() == [("V2",)]
    finally:
        c1.close()

    # 3. Existing WAL database stays WAL across incremental updates
    cw = db.open_db(db_path, write=True)
    cw.close()
    f1.write_text("# V3\nThird revision in WAL mode.\n", encoding="utf-8")
    db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=base_embed, verbose=False)
    c2 = sqlite3.connect(db_path)
    try:
        assert c2.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert c2.execute("SELECT heading FROM chunks").fetchall() == [("V3",)]
    finally:
        c2.close()


def test_quarantine_helper_moves_sidecars_rejects_dirs_and_retains_on_restore_failure(tmp_path, monkeypatch):
    # 1. Direct recovery-helper fixture verifies main DB + -wal, -shm, -journal are all quarantined
    target = tmp_path / "idx.db"
    stage = tmp_path / "idx.db.stage"
    target.write_bytes(b"BAD_MAIN")
    for sfx in ("-wal", "-shm", "-journal"):
        Path(f"{target}{sfx}").write_bytes(f"BAD{sfx}".encode("ascii"))
    stage.write_bytes(b"GOOD_STAGE")

    moved_names: list[str] = []
    real_replace = os.replace

    def spy_replace(src, dst):
        if Path(dst).parent.name.startswith(f".{target.name}.corrupt-"):
            moved_names.append(Path(src).name)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    db._quarantine_and_replace(stage, target)
    monkeypatch.setattr(os, "replace", real_replace)

    assert set(moved_names) == {"idx.db", "idx.db-wal", "idx.db-shm", "idx.db-journal"}
    assert target.read_bytes() == b"GOOD_STAGE"
    assert not any(Path(f"{target}{sfx}").exists() for sfx in ("-wal", "-shm", "-journal"))
    assert not list(tmp_path.glob(f".{target.name}.corrupt-*"))

    # 2. Nonempty directory at -shm path is rejected without moving or deleting its contents
    dir_target = tmp_path / "dir_guard.db"
    dir_stage = tmp_path / "dir_guard.stage"
    dir_target.write_bytes(b"ORIG_DB")
    dir_stage.write_bytes(b"NEW_DB")
    shm_dir = Path(f"{dir_target}-shm")
    shm_dir.mkdir()
    precious = shm_dir / "precious.txt"
    precious.write_text("keep-me", encoding="utf-8")

    with pytest.raises(IsADirectoryError):
        db._quarantine_and_replace(dir_stage, dir_target)
    assert precious.read_text(encoding="utf-8") == "keep-me"
    assert dir_target.read_bytes() == b"ORIG_DB"
    assert dir_stage.read_bytes() == b"NEW_DB"
    assert not list(tmp_path.glob(f".{dir_target.name}.corrupt-*"))

    # 3. Publish failure + restore failure retains quarantine directory and reports its location
    fail_target = tmp_path / "double_fail.db"
    fail_wal = Path(f"{fail_target}-wal")
    fail_stage = tmp_path / "double_fail.stage"
    fail_target.write_bytes(b"RECOVERABLE_MAIN")
    fail_wal.write_bytes(b"RECOVERABLE_WAL")
    fail_stage.write_bytes(b"UNPUBLISHED_STAGE")

    def fail_publish_and_restore(src, dst):
        s_p, d_p = Path(src), Path(dst)
        if s_p == fail_stage and d_p == fail_target:
            raise OSError("injected publish failure")
        if d_p == fail_target and s_p.parent.name.startswith(f".{fail_target.name}.corrupt-"):
            raise OSError("injected restore failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_publish_and_restore)
    with pytest.raises(OSError, match="quarantined copies retained at") as exc_info:
        db._quarantine_and_replace(fail_stage, fail_target)
    monkeypatch.setattr(os, "replace", real_replace)

    qdirs = list(tmp_path.glob(f".{fail_target.name}.corrupt-*"))
    assert len(qdirs) == 1
    assert str(qdirs[0]) in str(exc_info.value)
    assert (qdirs[0] / fail_target.name).read_bytes() == b"RECOVERABLE_MAIN"
    # Sidecar that could be restored was restored; un-restored main file survived in quarantine
    assert fail_wal.read_bytes() == b"RECOVERABLE_WAL"


def test_schema_v3_to_v4_upgrade_preserves_marked_cache_and_blocks_v3_writer_handoff(tmp_path, monkeypatch):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f1 = mem / "2026-12-09.md"
    f1.write_text("# Upgrade\nAＩ notes for v4 migration.\n", encoding="utf-8")
    db_path = tmp_path / "v3_marked.db"
    spec = _dummy_spec(4)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    embed_fn = lambda xs: [vec.copy() for _ in xs]

    # Seed a schema v3 (6a870dd) database: marked pooling='mean', dual FTS5, NO chunks_nfkc
    c = sqlite3.connect(db_path)
    c.executescript(
        "CREATE TABLE index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);"
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,"
        " heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,"
        " meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);"
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');"
        "CREATE VIRTUAL TABLE chunks_fts_words USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');"
        "CREATE TABLE embed_cache(model TEXT NOT NULL, text_hash TEXT NOT NULL, embedding BLOB NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (model, text_hash));"
        "INSERT INTO index_meta VALUES ('schema_version', '3'), ('model_name', 'example/dummy'), ('dim', '4'), ('pooling', 'mean');"
    )
    qh = hashlib.sha256(b"marked v3 query").hexdigest()
    c.execute("INSERT INTO embed_cache VALUES (?,?,?,?)", (db._cache_model_key(spec), qh, vec.tobytes(), "2026-12-09"))
    c.commit()
    with pytest.raises(db.IndexSchemaError, match="schema version mismatch"):
        db.require_current_schema(c, spec=spec, check_model=True)
    c.close()

    # Incremental index upgrades v3 -> v5, populates chunks_nfkc/end_line/tier, and preserves marked embed_cache
    db.index_files(full=False, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    st = db.inspect_index_status(db_path=db_path, files=[f1], root=root, spec=spec, check_fts=True)
    assert st["schema_version"] == 5 and st["chunks"] == 1 and st["embed_cache"] == 1 and st["fts_ok"] is True

    c5 = db.open_db(db_path)
    try:
        # Older v3/v4 indexers reject this v5 DB cleanly
        meta = dict(c5.execute("SELECT key, value FROM index_meta").fetchall())
        assert meta["schema_version"] == "5"
        with monkeypatch.context() as mp:
            mp.setattr(config, "SCHEMA_VERSION", 4)
            with pytest.raises(db.IndexSchemaError, match="schema version mismatch"):
                db.require_current_schema(c5, spec=spec, check_model=True)
        hits = search.hybrid_search(c5, "AI", fts_only=True, spec=spec)
        assert hits and hits[0]["heading"] == "Upgrade"
        assert hits[0]["tier"] == "daily" and hits[0]["end_line"] >= hits[0]["start_line"]
        got_v, hit = db.get_cached_query_embedding(c5, "marked v3 query", spec=spec, embed_fn=lambda xs: [np.array([0, 1, 0, 0], dtype=np.float32)])
        assert hit and np.allclose(got_v, vec)
    finally:
        c5.close()


def test_schema_v4_to_v5_upgrade_migrates_embed_cache_and_populates_tier_and_end_line(tmp_path):
    root = tmp_path / "vault"
    (root / "memory" / "bank").mkdir(parents=True)
    f_bank = root / "memory" / "bank" / "world.md"
    f_bank.write_text("# World\nLine 1\nLine 2\n", encoding="utf-8")
    db_path = tmp_path / "v4.db"
    spec = _dummy_spec(4)
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    embed_fn = lambda xs: [vec.copy() for _ in xs]

    c = sqlite3.connect(db_path)
    c.executescript(
        "CREATE TABLE index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);"
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,"
        " heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,"
        " meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);"
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');"
        "CREATE VIRTUAL TABLE chunks_fts_words USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');"
        "CREATE TABLE chunks_nfkc(chunk_id INTEGER PRIMARY KEY, meta_fold TEXT NOT NULL, text_fold TEXT NOT NULL);"
        "CREATE TABLE embed_cache(model TEXT NOT NULL, text_hash TEXT NOT NULL, embedding BLOB NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (model, text_hash));"
        "INSERT INTO index_meta VALUES ('schema_version', '4'), ('model_name', 'example/dummy'), ('dim', '4'), ('pooling', 'mean');"
    )
    qh = hashlib.sha256(b"v4 cached query").hexdigest()
    c.execute("INSERT INTO embed_cache VALUES (?,?,?,?)", (db._cache_model_key(spec), qh, vec.tobytes(), "2026-12-11"))
    c.commit()
    with pytest.raises(db.IndexSchemaError, match="schema version mismatch"):
        db.require_current_schema(c, spec=spec, check_model=True)
    c.close()

    db.index_files(full=False, db_path=db_path, files=[f_bank], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    conn = db.open_db(db_path)
    try:
        row = conn.execute("SELECT start_line, end_line, tier FROM chunks").fetchone()
        assert row == (1, 3, "bank")
        got_v, hit = db.get_cached_query_embedding(conn, "v4 cached query", spec=spec, embed_fn=lambda xs: [np.array([0, 1, 0, 0], dtype=np.float32)])
        assert hit and np.allclose(got_v, vec)
    finally:
        conn.close()


def test_switching_memory_file_detects_tier_drift_without_reembedding(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f_a = mem / "summary_a.md"
    f_b = mem / "summary_b.md"
    f_a.write_text("# A\nSummary A body.\n", encoding="utf-8")
    f_b.write_text("# B\nSummary B body.\n", encoding="utf-8")

    spec = _dummy_spec(4)
    embed_fn, calls = _dummy_embed(4)
    cfg_a = config.load_config(root=root, memory_file=f_a, cwd=tmp_path)
    db.index_files(cfg=cfg_a, full=True, spec=spec, embed_fn=embed_fn, verbose=False)
    calls_after_first = len(calls)

    # Switch evergreen memory_file to already-indexed f_b without touching mtime/size
    cfg_b = config.load_config(root=root, memory_file=f_b, cwd=tmp_path)
    conn = db.open_db(cfg_b.db_path)
    try:
        st = db.inspect_staleness(conn, cfg=cfg_b)
        assert set(st["stale_files"]) == {"memory/summary_a.md", "memory/summary_b.md"}
    finally:
        conn.close()

    res = db.index_files(cfg=cfg_b, full=False, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res["new_chunks"] == 0 and len(calls) == calls_after_first
    conn2 = db.open_db(cfg_b.db_path)
    try:
        tiers = dict(conn2.execute("SELECT path, tier FROM chunks").fetchall())
        assert tiers == {"memory/summary_a.md": "other", "memory/summary_b.md": "evergreen"}
    finally:
        conn2.close()



def test_index_files_dedupes_path_aliases(tmp_path):
    root = tmp_path / "vault"
    mem_dir = root / "memory"
    mem_dir.mkdir(parents=True)
    f1 = mem_dir / "2026-11-25.md"
    f1.write_text("# Note\nfirst version\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec = _dummy_spec(8)
    embed_fn, _ = _dummy_embed(8)
    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec, embed_fn=embed_fn, verbose=False)

    f1.write_text("# Note\nsecond version with more text\n", encoding="utf-8")
    alias = mem_dir / ".." / "memory" / "2026-11-25.md"
    res = db.index_files(db_path=db_path, files=[f1, alias], root=root, spec=spec, embed_fn=embed_fn, verbose=False)
    assert res["files_indexed"] == 1
    conn = db.open_db(db_path)
    try:
        rows = conn.execute("SELECT text FROM chunks").fetchall()
        assert len(rows) == 1 and "second version" in rows[0][0]
        assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 1
    finally:
        conn.close()


def test_refresh_only_model_mismatch_raises_instead_of_rebuilding(tmp_path):
    root = tmp_path / "vault"
    mem_dir = root / "memory"
    mem_dir.mkdir(parents=True)
    f1 = mem_dir / "2026-11-25.md"
    f1.write_text("# Note\nfirst version\n", encoding="utf-8")
    db_path = tmp_path / "index.db"
    spec_a = _dummy_spec(8, key="dummy-a", name="example/a")
    spec_b = _dummy_spec(8, key="dummy-b", name="example/b")
    embed_fn, _ = _dummy_embed(8)
    db.index_files(full=True, db_path=db_path, files=[f1], root=root, spec=spec_a, embed_fn=embed_fn, verbose=False)

    f1.write_text("# Note\nedited version\n", encoding="utf-8")
    with pytest.raises(db.IndexSchemaError):
        db.index_files(db_path=db_path, files=[f1], root=root, spec=spec_b, embed_fn=embed_fn, verbose=False, refresh_only=True)
    # The index still belongs to model A (no silent rebuild).
    conn = db.open_db(db_path)
    try:
        db.require_current_schema(conn, spec=spec_a, check_model=True)
    finally:
        conn.close()
