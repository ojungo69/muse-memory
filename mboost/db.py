"""Single-file SQLite storage (chunks.embedding BLOB + dual FTS5 + embed_cache)."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import os
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from . import chunking, config

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np


class IndexSchemaError(ValueError):
    """Raised when an index DB has an unsupported schema or model/dim mismatch."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_model_key(spec: config.ModelSpec) -> str:
    return f"{spec.name}|{spec.dim}d|{spec.pooling}|{spec.query_prefix}"


def _legacy_cache_model_key(spec: config.ModelSpec) -> str:
    return f"{spec.name}|{spec.dim}d|{spec.query_prefix}"


def _is_fs_db(db_path: Path | str) -> bool:
    raw = str(db_path)
    return bool(raw) and raw != ":memory:" and not raw.startswith("file:")


def _is_write_contention(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int) and (code & 0xFF) in (
        getattr(sqlite3, "SQLITE_BUSY", 5),
        getattr(sqlite3, "SQLITE_LOCKED", 6),
        getattr(sqlite3, "SQLITE_READONLY", 8),
    ):
        return True
    return any(w in str(exc).lower() for w in ("locked", "busy", "readonly"))


def open_db(db_path: Path | str, *, write: bool = False) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA busy_timeout=10000")
    if write:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def require_current_schema(
    conn: sqlite3.Connection,
    *,
    spec: config.ModelSpec | None = None,
    check_model: bool = True,
    allow_empty: bool = False,
) -> dict[str, str]:
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not tables:
        if allow_empty:
            return {}
        raise IndexSchemaError("Index DB is empty. Run `mboost index --full`.")
    ccols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")} if "chunks" in tables else set()
    req = {"id", "path", "heading", "heading_path", "doc_date", "start_line", "meta", "text", "embedding"}
    if not req.issubset(ccols) or "index_meta" not in tables:
        raise IndexSchemaError("Unsupported or legacy index schema detected. Run `mboost index --full` to rebuild.")
    meta = {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM index_meta")}
    if meta.get("schema_version") != str(config.SCHEMA_VERSION):
        raise IndexSchemaError(
            f"Index schema version mismatch ({meta.get('schema_version')!r}). Run `mboost index --full` to rebuild."
        )
    fcols = {r[1] for r in conn.execute("PRAGMA table_info(chunks_fts)")} if "chunks_fts" in tables else set()
    wcols = {r[1] for r in conn.execute("PRAGMA table_info(chunks_fts_words)")} if "chunks_fts_words" in tables else set()
    if not {"meta", "text"}.issubset(fcols) or not {"meta", "text"}.issubset(wcols):
        raise IndexSchemaError("Unsupported or legacy index schema detected. Run `mboost index --full` to rebuild.")
    if check_model:
        sp = config.active_model_spec() if spec is None else spec
        stored_pooling = meta.get("pooling", "mean")
        if meta.get("model_name") != sp.name or meta.get("dim") != str(sp.dim) or stored_pooling != sp.pooling:
            raise IndexSchemaError(
                f"Index model/dim/pooling ({meta.get('model_name', '?')}, {meta.get('dim', '?')}d, {stored_pooling}) does not match "
                f"current config ({sp.name}, {sp.dim}d, {sp.pooling}). Run `mboost index --full` to rebuild."
            )
    return meta


def init_db(conn: sqlite3.Connection, spec: config.ModelSpec, *, full: bool = False) -> None:
    if not conn.in_transaction:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    if full:
        conn.executescript(
            "DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS chunks_fts; "
            "DROP TABLE IF EXISTS chunks_fts_words; DROP TABLE IF EXISTS files; DROP TABLE IF EXISTS index_meta;"
        )
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);"
        "CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,"
        " heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,"
        " meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);"
        "CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);"
        "CREATE INDEX IF NOT EXISTS idx_chunks_doc_date ON chunks(doc_date);"
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');"
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_words USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');"
        "CREATE TABLE IF NOT EXISTS embed_cache(model TEXT NOT NULL, text_hash TEXT NOT NULL, embedding BLOB NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (model, text_hash));"
    )
    conn.executemany(
        "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?,?)",
        [
            ("schema_version", str(config.SCHEMA_VERSION)),
            ("model_name", spec.name),
            ("dim", str(spec.dim)),
            ("pooling", spec.pooling),
        ],
    )
    conn.commit()


def get_cached_query_embedding(
    conn: sqlite3.Connection,
    query: str,
    *,
    spec: config.ModelSpec | None = None,
    cfg: config.AppConfig | None = None,
    cache_dir: Path | None = None,
    embed_fn: Callable[[Sequence[str]], list["np.ndarray"]] | None = None,
) -> tuple["np.ndarray", bool]:
    import numpy as np
    from . import embeddings

    sp = spec if spec is not None else (cfg.model_spec if cfg is not None else config.active_model_spec())
    mkey, qhash, exp = _cache_model_key(sp), _sha256(query), sp.dim * 4
    has_cache = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='embed_cache'").fetchone())
    if has_cache:
        row = conn.execute("SELECT embedding FROM embed_cache WHERE model=? AND text_hash=?", (mkey, qhash)).fetchone()
        if row and isinstance(row[0], (bytes, bytearray, memoryview)) and len(row[0]) == exp:
            arr = np.frombuffer(row[0], dtype=np.float32).copy()
            if arr.ndim == 1 and arr.shape[0] == sp.dim and bool(np.isfinite(arr).all()) and float(np.linalg.norm(arr)) > 0.0:
                return arr, True

    vecs = (
        embed_fn([query])
        if embed_fn is not None
        else embeddings.embed_texts([query], role="query", spec=sp, cache_dir=cache_dir, cfg=cfg)
    )
    if len(vecs) != 1:
        raise ValueError(f"embed_fn returned {len(vecs)} vectors for 1 query")
    normed = embeddings.normalize_vector(vecs[0])
    valid = normed.ndim == 1 and normed.shape[0] == sp.dim and bool(np.isfinite(normed).all()) and float(np.linalg.norm(normed)) > 0.0
    if has_cache and valid and not conn.in_transaction:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                "INSERT OR REPLACE INTO embed_cache(model, text_hash, embedding, updated_at) VALUES (?,?,?,?)",
                (mkey, qhash, bytes(normed.astype(np.float32).tobytes()), datetime.date.today().isoformat()),
            )
            conn.commit()
        except sqlite3.OperationalError as exc:
            if not _is_write_contention(exc):
                raise
            with contextlib.suppress(sqlite3.Error):
                if conn.in_transaction:
                    conn.rollback()
    return normed, False


def _unlink_sqlite(base: Path, *, include_main: bool) -> None:
    for p in ([base] if include_main else []) + [Path(f"{base}{s}") for s in ("-wal", "-shm", "-journal")]:
        with contextlib.suppress(OSError):
            p.unlink()


def index_files(
    *,
    cfg: config.AppConfig | None = None,
    full: bool = False,
    db_path: Path | None = None,
    files: Sequence[Path] | None = None,
    root: Path | None = None,
    spec: config.ModelSpec | None = None,
    max_chunk_chars: int | None = None,
    embed_fn: Callable[[Sequence[str]], list["np.ndarray"]] | None = None,
    verbose: bool = True,
) -> dict:
    need_cfg = cfg is None and (db_path is None or files is None or root is None or spec is None)
    app_cfg = config.load_config() if need_cfg else cfg
    sp = spec if spec is not None else (app_cfg.model_spec if app_cfg is not None else config.active_model_spec())
    target_db = db_path if db_path is not None else app_cfg.db_path  # type: ignore[union-attr]
    display_root = root if root is not None else app_cfg.root  # type: ignore[union-attr]
    chunk_limit = max_chunk_chars if max_chunk_chars is not None else (app_cfg.max_chunk_chars if app_cfg is not None else config.DEFAULT_MAX_CHUNK_CHARS)
    lock_cm = config.file_lock(Path(target_db)) if _is_fs_db(target_db) else contextlib.nullcontext(True)

    with lock_cm:
        file_list = list(chunking.target_files(app_cfg) if files is None else files)
        if not full and _is_fs_db(target_db) and Path(target_db).exists():
            probe = open_db(target_db)
            try:
                require_current_schema(probe, spec=sp, check_model=True, allow_empty=True)
            except IndexSchemaError as exc:
                if verbose:
                    print(f"index: {exc} -> switching to staged full rebuild", flush=True)
                full = True
            finally:
                probe.close()

        stage_path = target_path = None
        stage_moved, conn = False, None
        if full and _is_fs_db(target_db):
            target_path = Path(target_db).resolve()
            target_path.parent.mkdir(parents=True, exist_ok=True)
            fd, sname = tempfile.mkstemp(dir=str(target_path.parent), prefix=f".{target_path.name}.rebuild-", suffix=".tmp")
            os.close(fd)
            stage_path = Path(sname)

        n_new = n_reused = total = 0
        gone_paths, todo, current_paths = [], [], set()
        try:
            conn = open_db(stage_path if stage_path is not None else target_db, write=True)
            if not full:
                require_current_schema(conn, spec=sp, check_model=True, allow_empty=True)
            init_db(conn, sp, full=full)

            known = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT path, mtime, size FROM files")}
            for p in file_list:
                rp = chunking.rel_display(p, root=display_root)
                try:
                    st = p.stat()
                except FileNotFoundError:
                    continue
                current_paths.add(rp)
                if full or known.get(rp) != (st.st_mtime, st.st_size):
                    todo.append((p, rp, st))

            for gone in sorted(set(known) - current_paths):
                gp = Path(gone) if Path(gone).is_absolute() else (display_root / gone)
                try:
                    gp.stat()
                except (FileNotFoundError, NotADirectoryError):
                    gone_paths.append(gone)
                except OSError as exc:
                    print(f"index: warning: keeping unverifiable path ({gone}): {exc}", file=sys.stderr)
                else:
                    gone_paths.append(gone)

            prepared, miss_texts = [], {}
            for p, rp, st in todo:
                chs = []
                for c in chunking.chunk_file(p, max_chunk_chars=chunk_limit):
                    meta = chunking.format_chunk_meta(rp, c.get("heading_path", ""), c.get("doc_date"))
                    idx_txt = chunking.format_indexed_text(meta, c["text"])
                    chs.append({
                        **c,
                        "heading_path": c.get("heading_path", ""),
                        "doc_date": c.get("doc_date") or "",
                        "meta": meta,
                        "indexed_text": idx_txt,
                        "digest": _sha256(idx_txt),
                    })
                old_vecs = (
                    {}
                    if full
                    else {_sha256(chunking.format_indexed_text(m or "", t)): bytes(e) for m, t, e in conn.execute("SELECT meta, text, embedding FROM chunks WHERE path=?", (rp,))}
                )
                for c in chs:
                    if c["digest"] not in old_vecs:
                        miss_texts.setdefault(c["digest"], c["indexed_text"])
                prepared.append((rp, st, chs, old_vecs))

            new_blobs: dict[str, bytes] = {}
            if miss_texts:
                import numpy as np
                from . import embeddings

                keys = list(miss_texts)
                vecs = (
                    embed_fn([miss_texts[k] for k in keys])
                    if embed_fn is not None
                    else embeddings.embed_texts([miss_texts[k] for k in keys], role="passage", spec=sp, cfg=app_cfg)
                )
                if len(vecs) != len(keys):
                    raise ValueError(f"embed_fn returned {len(vecs)} vectors for {len(keys)} chunks")
                for k, v in zip(keys, vecs):
                    normed = embeddings.normalize_vector(v)
                    if normed.shape != (sp.dim,):
                        raise ValueError(f"Embedding dimension mismatch: expected {sp.dim}, got {normed.shape}")
                    new_blobs[k] = bytes(normed.astype(np.float32).tobytes())

            def _del_path(rp_del: str) -> None:
                for cid, m, tx in conn.execute("SELECT id, meta, text FROM chunks WHERE path=?", (rp_del,)).fetchall():
                    conn.execute("INSERT INTO chunks_fts(chunks_fts, rowid, meta, text) VALUES('delete', ?, ?, ?)", (cid, m or "", tx))
                    conn.execute("INSERT INTO chunks_fts_words(chunks_fts_words, rowid, meta, text) VALUES('delete', ?, ?, ?)", (cid, m or "", tx))
                conn.execute("DELETE FROM chunks WHERE path=?", (rp_del,))

            if gone_paths or prepared:
                with conn:
                    for gone in gone_paths:
                        _del_path(gone)
                        conn.execute("DELETE FROM files WHERE path=?", (gone,))
                    for rp, st, chs, old_vecs in prepared:
                        if not full:
                            _del_path(rp)
                        f_new = 0
                        for c in chs:
                            blob = old_vecs.get(c["digest"]) or new_blobs[c["digest"]]
                            f_new += int(c["digest"] not in old_vecs)
                            cur = conn.execute(
                                "INSERT INTO chunks(path, heading, heading_path, doc_date, start_line, meta, text, embedding) VALUES (?,?,?,?,?,?,?,?)",
                                (rp, c["heading"], c["heading_path"], c["doc_date"], c["start_line"], c["meta"], c["text"], blob),
                            )
                            conn.execute("INSERT INTO chunks_fts(rowid, meta, text) VALUES (?,?,?)", (cur.lastrowid, c["meta"], c["text"]))
                            conn.execute("INSERT INTO chunks_fts_words(rowid, meta, text) VALUES (?,?,?)", (cur.lastrowid, c["meta"], c["text"]))
                        conn.execute("INSERT OR REPLACE INTO files(path, mtime, size) VALUES (?,?,?)", (rp, st.st_mtime, st.st_size))
                        n_new += f_new
                        n_reused += len(chs) - f_new
                        if verbose and not full:
                            print(f"  indexed: {rp} ({f_new} new / {len(chs) - f_new} reused chunks)", flush=True)
                if verbose and not full:
                    for gone in gone_paths:
                        print(f"  deleted: {gone}", flush=True)

            total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if stage_path is not None and target_path is not None:
                target_exists = target_path.exists()
                if target_exists:
                    mkey, legacy_mkey, exp = _cache_model_key(sp), _legacy_cache_model_key(sp), sp.dim * 4
                    with contextlib.suppress(sqlite3.Error):
                        old = open_db(target_path)
                        try:
                            old_tables = {r[0] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                            old_schema = None
                            if "index_meta" in old_tables:
                                old_meta = {str(k): str(v) for k, v in old.execute("SELECT key, value FROM index_meta")}
                                old_schema = old_meta.get("schema_version")
                            if "embed_cache" in old_tables:
                                rows = [
                                    (mkey, r[1], r[2], r[3])
                                    for r in old.execute("SELECT model, text_hash, embedding, updated_at FROM embed_cache WHERE model=?", (mkey,))
                                    if isinstance(r[2], (bytes, bytearray, memoryview)) and len(r[2]) == exp
                                ]
                                if sp.pooling == "mean" and old_schema == "2":
                                    rows.extend(
                                        (mkey, r[1], r[2], r[3])
                                        for r in old.execute("SELECT model, text_hash, embedding, updated_at FROM embed_cache WHERE model=?", (legacy_mkey,))
                                        if isinstance(r[2], (bytes, bytearray, memoryview)) and len(r[2]) == exp
                                    )
                                if rows:
                                    conn.executemany(
                                        "INSERT OR IGNORE INTO embed_cache(model, text_hash, embedding, updated_at) VALUES (?,?,?,?)", rows
                                    )
                        finally:
                            old.close()
                conn.commit()
                if target_exists:
                    dst = open_db(target_path, write=True)
                    try:
                        conn.backup(dst)
                        dst.commit()
                    finally:
                        dst.close()
                    conn.close()
                    conn = None
                else:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    conn.close()
                    conn = None
                    config.align_permissions(stage_path, target_path)
                    os.replace(stage_path, target_path)
                    stage_moved = True
            else:
                conn.close()
                conn = None
        finally:
            if conn is not None:
                conn.close()
            if stage_path is not None:
                _unlink_sqlite(stage_path, include_main=not stage_moved)

    if verbose:
        if not todo and not gone_paths:
            print(f"index: up to date ({len(current_paths)} files)")
        elif not todo:
            print(f"index: deleted {len(gone_paths)} file(s) (no modified files). {total} chunks total")
        else:
            dn = f", deleted {len(gone_paths)} file(s)" if gone_paths else ""
            print(f"index: indexed {len(todo)} file(s){dn}, {n_new} new / {n_reused} reused chunks. {total} chunks total")
    return {
        "model": sp.name,
        "model_key": sp.key,
        "dim": sp.dim,
        "files_total": len(current_paths),
        "files_indexed": len(todo),
        "files_deleted": len(gone_paths),
        "new_chunks": n_new,
        "reused_chunks": n_reused,
        "total_chunks": total,
    }


def inspect_staleness(
    conn: sqlite3.Connection,
    *,
    cfg: config.AppConfig | None = None,
    db_path: Path | None = None,
    files: Sequence[Path] | None = None,
    root: Path | None = None,
) -> dict:
    need_cfg = cfg is None and (files is None or root is None or db_path is None)
    app_cfg = config.load_config() if need_cfg else cfg
    target_db = db_path if db_path is not None else (app_cfg.db_path if app_cfg is not None else Path("index.db"))
    display_root = root if root is not None else (app_cfg.root if app_cfg is not None else None)
    file_list = list(chunking.target_files(app_cfg) if files is None else files)
    known = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT path, mtime, size FROM files")}
    cur_paths, stale = set(), []
    for p in file_list:
        rp = chunking.rel_display(p, root=display_root)
        try:
            st = p.stat()
        except FileNotFoundError:
            continue
        cur_paths.add(rp)
        if known.get(rp) != (st.st_mtime, st.st_size):
            stale.append(rp)
    return {
        "exists": True,
        "path": str(target_db),
        "indexed_files": len(known),
        "stale_files": stale,
        "deleted_files": sorted(set(known) - cur_paths),
    }


def inspect_index_status(
    *,
    cfg: config.AppConfig | None = None,
    db_path: Path | None = None,
    files: Sequence[Path] | None = None,
    root: Path | None = None,
    spec: config.ModelSpec | None = None,
    check_fts: bool = False,
) -> dict:
    need_cfg = cfg is None and (db_path is None or files is None or root is None or spec is None)
    app_cfg = config.load_config() if need_cfg else cfg
    sp = spec if spec is not None else (app_cfg.model_spec if app_cfg is not None else config.active_model_spec())
    target_db = db_path if db_path is not None else app_cfg.db_path  # type: ignore[union-attr]
    display_root = root if root is not None else app_cfg.root  # type: ignore[union-attr]
    file_list = list(chunking.target_files(app_cfg) if files is None else files)
    if not target_db.exists():
        return {"exists": False, "path": str(target_db)}

    conn = open_db(target_db)
    try:
        meta = require_current_schema(conn, spec=sp, check_model=True)
        staleness = inspect_staleness(conn, db_path=target_db, files=file_list, root=display_root)
        n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_cache = (
            conn.execute("SELECT COUNT(*) FROM embed_cache").fetchone()[0]
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='embed_cache'").fetchone()
            else 0
        )
        fts_ok, fts_skip = None, None
        if check_fts:
            try:
                conn.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES('integrity-check', 1)")
                conn.execute("INSERT INTO chunks_fts_words(chunks_fts_words, rank) VALUES('integrity-check', 1)")
                fts_ok = True
            except sqlite3.OperationalError as exc:
                if _is_write_contention(exc):
                    code = getattr(exc, "sqlite_errorcode", None)
                    is_ro = (isinstance(code, int) and (code & 0xFF) == getattr(sqlite3, "SQLITE_READONLY", 8)) or "readonly" in str(exc).lower()
                    fts_skip = "readonly" if is_ro else "locked"
                else:
                    fts_ok = False
            except sqlite3.DatabaseError:
                fts_ok = False
    finally:
        conn.close()

    return {
        "exists": True,
        "path": str(target_db),
        "size_bytes": target_db.stat().st_size,
        "schema_version": int(meta.get("schema_version", "0")),
        "model_name": meta.get("model_name", ""),
        "dim": int(meta.get("dim", "0")),
        "pooling": meta.get("pooling", "mean"),
        "indexed_files": staleness["indexed_files"],
        "chunks": n_chunks,
        "embed_cache": n_cache,
        "stale_files": staleness["stale_files"],
        "deleted_files": staleness["deleted_files"],
        "fts_ok": fts_ok,
        "fts_skip_reason": fts_skip,
        "over_chunk_limit": n_chunks > config.MAX_RECOMMENDED_CHUNKS,
    }


def format_staleness_notice(status: dict) -> str | None:
    if not status.get("exists"):
        return None
    ns, nd = len(status.get("stale_files", [])), len(status.get("deleted_files", []))
    if ns == 0 and nd == 0:
        return None
    return f"Note: index ({Path(status['path']).name}) is behind the corpus ({ns} modified / {nd} deleted). Run `mboost index` to update."
