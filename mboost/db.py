"""Single-file SQLite storage (chunks.embedding BLOB + dual FTS5 + embed_cache)."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import os
import sqlite3
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator, Sequence

from . import chunking, config

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np


BUSY_TIMEOUT_MS = 10000
_ASCII_LOWER_TRANS = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


class IndexSchemaError(ValueError):
    """Raised when an index DB has an unsupported schema or model/dim mismatch."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def nfkc_diff_text(text: str | None) -> str:
    """Return space-joined NFKC+casefolded tokens that differ from ASCII-lowercased raw text."""
    if not text or text.isascii():
        return ""
    folded = unicodedata.normalize("NFKC", text).casefold()
    if folded == text.translate(_ASCII_LOWER_TRANS):
        return ""
    parts: list[str] = []
    for tok in text.split():
        if tok.isascii():
            continue
        ft = unicodedata.normalize("NFKC", tok).casefold()
        if ft != tok.translate(_ASCII_LOWER_TRANS):
            parts.append(ft)
    return " ".join(parts)


def _cache_model_key(spec: config.ModelSpec) -> str:
    return f"{spec.name}|{spec.dim}d|{spec.pooling}|{spec.query_prefix}"


def _legacy_cache_model_key(spec: config.ModelSpec) -> str:
    return f"{spec.name}|{spec.dim}d|{spec.query_prefix}"


def _can_migrate_legacy_cache(old_schema: str | None, sp: config.ModelSpec) -> bool:
    # Only schema v2 predates CLS pooling; unmarked v3 caches have unprovable pooling and are invalidated.
    return old_schema == "2" and sp.pooling == "mean"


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


def _is_corrupt_db_error(exc: sqlite3.Error) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int) and (code & 0xFF) in (
        getattr(sqlite3, "SQLITE_CORRUPT", 11),
        getattr(sqlite3, "SQLITE_NOTADB", 26),
    ):
        return True
    msg = str(exc).lower()
    return "not a database" in msg or "malformed" in msg or "corrupt" in msg


def open_db(db_path: Path | str, *, write: bool = False) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    if write:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    return conn


# Interactive connections (search and its auto-refresh) leave WAL checkpointing to the background/explicit
# `index` run instead of paying ~2-3 fsyncs plus the page copy on every close. The WAL stays bounded: any commit
# that finds it above this many pages (16 MiB at 4 KiB pages) checkpoints inline as usual.
WAL_DEFER_PAGES = 4000


def defer_checkpoints(conn: sqlite3.Connection) -> None:
    conn.execute(f"PRAGMA wal_autocheckpoint={WAL_DEFER_PAGES}")
    with contextlib.suppress(AttributeError, sqlite3.Error):  # Connection.setconfig needs Python >= 3.12
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)


def checkpoint_wal(conn: sqlite3.Connection) -> None:
    """Fold the WAL back into the main file (explicit/background `index`); PASSIVE never blocks on a
    live reader, so a checkpoint cannot stall a concurrent refresh behind the writer lock."""
    with contextlib.suppress(sqlite3.Error):
        conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()


@contextlib.contextmanager
def read_snapshot(conn: sqlite3.Connection) -> Iterator[bool]:
    """Pin one SQLite read transaction unless the caller already holds a transaction."""
    if conn.in_transaction:
        yield False
        return
    conn.execute("BEGIN DEFERRED")
    try:
        yield True
    finally:
        if conn.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")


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
    if "index_meta" not in tables or "chunks" not in tables:
        raise IndexSchemaError("Unsupported or legacy index schema detected. Run `mboost index --full` to rebuild.")
    meta = {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM index_meta")}
    if meta.get("schema_version") != str(config.SCHEMA_VERSION):
        raise IndexSchemaError(
            f"Index schema version mismatch ({meta.get('schema_version')!r}). Run `mboost index --full` to rebuild."
        )
    ccols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
    req = {"id", "path", "heading", "heading_path", "doc_date", "start_line", "end_line", "tier", "meta", "text", "embedding"}
    if not req.issubset(ccols):
        raise IndexSchemaError("Unsupported or legacy index schema detected. Run `mboost index --full` to rebuild.")
    fcols = {r[1] for r in conn.execute("PRAGMA table_info(chunks_fts)")} if "chunks_fts" in tables else set()
    wcols = {r[1] for r in conn.execute("PRAGMA table_info(chunks_fts_words)")} if "chunks_fts_words" in tables else set()
    ncols = {r[1] for r in conn.execute("PRAGMA table_info(chunks_nfkc)")} if "chunks_nfkc" in tables else set()
    if (
        not {"meta", "text"}.issubset(fcols)
        or not {"meta", "text"}.issubset(wcols)
        or not {"chunk_id", "meta_fold", "text_fold"}.issubset(ncols)
    ):
        raise IndexSchemaError("Unsupported or legacy index schema detected. Run `mboost index --full` to rebuild.")
    if check_model:
        sp = config.active_model_spec() if spec is None else spec
        stored_pooling = meta.get("pooling")
        if meta.get("model_name") != sp.name or meta.get("dim") != str(sp.dim) or stored_pooling != sp.pooling:
            raise IndexSchemaError(
                f"Index model/dim/pooling ({meta.get('model_name', '?')}, {meta.get('dim', '?')}d, {stored_pooling or 'missing'}) does not match "
                f"current config ({sp.name}, {sp.dim}d, {sp.pooling}). Run `mboost index --full` to rebuild."
            )
    return meta


def init_db(
    conn: sqlite3.Connection,
    spec: config.ModelSpec,
    *,
    full: bool = False,
    preserve_journal_mode: bool = False,
) -> None:
    if not conn.in_transaction and not preserve_journal_mode:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    if full:
        conn.executescript(
            "DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS chunks_fts; "
            "DROP TABLE IF EXISTS chunks_fts_words; DROP TABLE IF EXISTS chunks_nfkc; "
            "DROP TABLE IF EXISTS files; DROP TABLE IF EXISTS index_meta;"
        )
    conn.executescript(
        "CREATE TABLE IF NOT EXISTS index_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER);"
        "CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL,"
        " heading_path TEXT NOT NULL DEFAULT '', doc_date TEXT NOT NULL DEFAULT '', start_line INTEGER NOT NULL,"
        " end_line INTEGER NOT NULL DEFAULT 0, tier TEXT NOT NULL DEFAULT 'other',"
        " meta TEXT NOT NULL DEFAULT '', text TEXT NOT NULL, embedding BLOB NOT NULL);"
        "CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);"
        "CREATE INDEX IF NOT EXISTS idx_chunks_doc_date ON chunks(doc_date);"
        "CREATE INDEX IF NOT EXISTS idx_chunks_tier ON chunks(tier);"
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='trigram');"
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_words USING fts5(meta, text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');"
        "CREATE TABLE IF NOT EXISTS chunks_nfkc(chunk_id INTEGER PRIMARY KEY, meta_fold TEXT NOT NULL, text_fold TEXT NOT NULL);"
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


def store_cached_query_embedding(
    conn: sqlite3.Connection,
    query: str,
    normed: "np.ndarray",
    *,
    spec: config.ModelSpec | None = None,
    cfg: config.AppConfig | None = None,
) -> bool:
    import numpy as np

    if conn.in_transaction:
        return False
    sp = spec if spec is not None else (cfg.model_spec if cfg is not None else config.active_model_spec())
    valid = normed.ndim == 1 and normed.shape[0] == sp.dim and bool(np.isfinite(normed).all()) and float(np.linalg.norm(normed)) > 0.0
    if not valid:
        return False
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='embed_cache'").fetchone():
            return False
        mkey, qhash = _cache_model_key(sp), _sha256(query)
        conn.execute(
            "INSERT OR REPLACE INTO embed_cache(model, text_hash, embedding, updated_at) VALUES (?,?,?,?)",
            (mkey, qhash, bytes(normed.astype(np.float32).tobytes()), datetime.date.today().isoformat()),
        )
        conn.commit()
        return True
    except sqlite3.OperationalError as exc:
        if not _is_write_contention(exc):
            raise
        with contextlib.suppress(sqlite3.Error):
            if conn.in_transaction:
                conn.rollback()
        return False


def get_cached_query_embedding(
    conn: sqlite3.Connection,
    query: str,
    *,
    spec: config.ModelSpec | None = None,
    cfg: config.AppConfig | None = None,
    cache_dir: Path | None = None,
    embed_fn: Callable[[Sequence[str]], list["np.ndarray"]] | None = None,
    persist: bool = True,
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
    if persist and has_cache and not conn.in_transaction:
        store_cached_query_embedding(conn, query, normed, spec=sp)
    return normed, False


def _unlink_sqlite(base: Path, *, include_main: bool) -> None:
    for p in ([base] if include_main else []) + [Path(f"{base}{s}") for s in ("-wal", "-shm", "-journal")]:
        with contextlib.suppress(OSError):
            p.unlink()


def _backup_with_deadline(src: sqlite3.Connection, dst: sqlite3.Connection) -> None:
    timeout_ms = int(dst.execute("PRAGMA busy_timeout").fetchone()[0])
    deadline = time.monotonic() + max(timeout_ms, 0) / 1000.0
    step_ms = min(timeout_ms, 50) if timeout_ms > 0 else 0
    sleep_s = min(0.025, max(timeout_ms / 4000.0, 0.005)) if timeout_ms > 0 else 0.0
    busy_codes = (getattr(sqlite3, "SQLITE_BUSY", 5), getattr(sqlite3, "SQLITE_LOCKED", 6))

    def _progress(status: int, _remaining: int, _total: int) -> None:
        if status in busy_codes and time.monotonic() >= deadline:
            raise sqlite3.OperationalError("database is locked (backup deadline exceeded)")

    dst.execute(f"PRAGMA busy_timeout={step_ms}")
    try:
        src.backup(dst, pages=-1, progress=_progress, sleep=sleep_s)
    finally:
        with contextlib.suppress(sqlite3.Error):
            dst.execute(f"PRAGMA busy_timeout={timeout_ms}")


def _quarantine_and_replace(stage_path: Path, target_path: Path) -> None:
    targets = [target_path] + [Path(f"{target_path}{s}") for s in ("-wal", "-shm", "-journal")]
    for src in targets:
        if not src.is_symlink() and src.is_dir():
            raise IsADirectoryError(f"Refusing to quarantine directory at SQLite path: {src}")
    config.align_permissions(stage_path, target_path)
    qdir = Path(tempfile.mkdtemp(dir=str(target_path.parent), prefix=f".{target_path.name}.corrupt-"))
    moved: list[tuple[Path, Path]] = []
    try:
        for src in targets:
            if src.exists() or src.is_symlink():
                dst = qdir / src.name
                os.replace(src, dst)
                moved.append((src, dst))
        os.replace(stage_path, target_path)
    except BaseException as exc:
        restore_failed: list[str] = []
        for src, dst in reversed(moved):
            try:
                os.replace(dst, src)
            except OSError as rest_exc:
                restore_failed.append(f"{src.name}: {rest_exc}")
        if restore_failed:
            msg = (
                f"Failed to replace {target_path} and failed to restore quarantined files "
                f"({'; '.join(restore_failed)}); quarantined copies retained at {qdir}"
            )
            if isinstance(exc, Exception):
                raise OSError(msg) from exc
            print(f"index: {msg}", file=sys.stderr)
            raise
        with contextlib.suppress(OSError):
            qdir.rmdir()
        raise
    for _, dst in moved:
        with contextlib.suppress(OSError):
            dst.unlink()
    with contextlib.suppress(OSError):
        qdir.rmdir()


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
    refresh_only: bool = False,
) -> dict:
    need_cfg = cfg is None and (db_path is None or files is None or root is None or spec is None)
    app_cfg = config.load_config() if need_cfg else cfg
    sp = spec if spec is not None else (app_cfg.model_spec if app_cfg is not None else config.active_model_spec())
    target_db = db_path if db_path is not None else app_cfg.db_path  # type: ignore[union-attr]
    display_root = root if root is not None else app_cfg.root  # type: ignore[union-attr]
    chunk_limit = max_chunk_chars if max_chunk_chars is not None else (app_cfg.max_chunk_chars if app_cfg is not None else config.DEFAULT_MAX_CHUNK_CHARS)
    lock_cm = config.file_lock(Path(target_db)) if _is_fs_db(target_db) else contextlib.nullcontext(True)

    with lock_cm:
        # The same file passed twice (including via an alias: relative/absolute, symlinked, or
        # dot-segment variants) would plan duplicate FTS deletes / duplicate chunks; dedupe by the
        # resolved path.
        seen_resolved: set[str] = set()
        file_list = []
        for p in chunking.target_files(app_cfg) if files is None else files:
            try:
                key = str(Path(p).resolve())
            except OSError:
                key = str(p)
            if key not in seen_resolved:
                seen_resolved.add(key)
                file_list.append(p)
        if refresh_only and display_root is not None and not Path(display_root).is_dir() and _is_fs_db(target_db) and Path(target_db).exists():
            # A missing corpus root (unmounted drive, moved folder) must not look like "everything deleted".
            raise IndexSchemaError(f"corpus directory not found: {display_root} (refusing to refresh)")
        if not full and _is_fs_db(target_db) and Path(target_db).exists():
            probe = open_db(target_db)
            try:
                require_current_schema(probe, spec=sp, check_model=True, allow_empty=True)
            except IndexSchemaError as exc:
                if refresh_only:
                    # A refresh must never become a rebuild: that would undo a concurrent model switch
                    # and drop the previous model's query cache. The caller reports the mismatch instead.
                    raise
                if verbose:
                    print(f"index: {exc} -> switching to staged full rebuild", flush=True)
                full = True
            finally:
                probe.close()

        stage_path = target_path = None
        target_page_size: int | None = None
        stage_moved, conn = False, None
        if full and _is_fs_db(target_db):
            target_path = Path(target_db).resolve()
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if target_path.exists():
                with contextlib.suppress(sqlite3.Error):
                    pconn = open_db(target_path)
                    try:
                        ps = int(pconn.execute("PRAGMA page_size").fetchone()[0])
                        if ps > 0:
                            target_page_size = ps
                    finally:
                        pconn.close()
            fd, sname = tempfile.mkstemp(dir=str(target_path.parent), prefix=f".{target_path.name}.rebuild-", suffix=".tmp")
            os.close(fd)
            stage_path = Path(sname)

        existing_fs_db = _is_fs_db(target_db) and Path(target_db).exists()
        n_new = n_reused = total = 0
        gone_paths, todo, current_paths = [], [], set()
        try:
            if stage_path is not None:
                conn = open_db(stage_path, write=False)
                if target_page_size:
                    conn.execute(f"PRAGMA page_size={target_page_size}")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            elif existing_fs_db:
                conn = open_db(target_db, write=False)
                if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal":
                    # Index writes defer checkpointing (see defer_checkpoints), so pay the fsync at commit
                    # time instead: a crash must not roll back an update that already reported success.
                    conn.execute("PRAGMA synchronous=FULL")
            else:
                conn = open_db(target_db, write=True)
            need_init = full
            if not full:
                meta = require_current_schema(conn, spec=sp, check_model=True, allow_empty=True)
                if not meta:
                    need_init = True
                else:
                    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if not {"files", "embed_cache"}.issubset(tables):
                        need_init = True
            if need_init:
                init_db(conn, sp, full=full, preserve_journal_mode=existing_fs_db and stage_path is None)

            memory_file_rel = (
                chunking.rel_display(app_cfg.memory_file, root=display_root)
                if (app_cfg is not None and app_cfg.memory_file is not None)
                else None
            )
            mem_dir_rel = chunking.memory_dir_rel(app_cfg, root=display_root)
            known = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT path, mtime, size FROM files")}
            known_tiers: dict[str, set[str]] = {}
            if not full:
                for p_row, t_row in conn.execute("SELECT DISTINCT path, tier FROM chunks"):
                    known_tiers.setdefault(str(p_row), set()).add(str(t_row))
            for p in file_list:
                rp = chunking.rel_display(p, root=display_root)
                try:
                    st = p.stat()
                except FileNotFoundError:
                    continue
                current_paths.add(rp)
                exp_tier = chunking.classify_tier(rp, memory_file_rel=memory_file_rel, memory_dir_rel=mem_dir_rel)
                tier_drifted = (rp in known_tiers) and (known_tiers[rp] != {exp_tier})
                if full or known.get(rp) != (st.st_mtime, st.st_size) or tier_drifted:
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
                tier = chunking.classify_tier(rp, memory_file_rel=memory_file_rel, memory_dir_rel=mem_dir_rel)
                chs = []
                for c in chunking.chunk_file(p, max_chunk_chars=chunk_limit):
                    meta = chunking.format_chunk_meta(
                        rp, c.get("heading_path", ""), c.get("doc_date"), fm_meta=c.get("fm_meta")
                    )
                    idx_txt = chunking.format_indexed_text(meta, c["text"])
                    chs.append({
                        **c,
                        "heading_path": c.get("heading_path", ""),
                        "doc_date": c.get("doc_date") or "",
                        "end_line": int(c.get("end_line") or c["start_line"]),
                        "tier": tier,
                        "meta": meta,
                        "indexed_text": idx_txt,
                        "digest": _sha256(idx_txt),
                    })
                old_rows = (
                    []
                    if full
                    else conn.execute(
                        "SELECT id, heading, heading_path, doc_date, start_line, end_line, tier, meta, text, embedding FROM chunks WHERE path=?", (rp,)
                    ).fetchall()
                )
                old_vecs = {_sha256(chunking.format_indexed_text(r[7] or "", r[8])): bytes(r[9]) for r in old_rows}
                for c in chs:
                    if c["digest"] not in old_vecs:
                        miss_texts.setdefault(c["digest"], c["indexed_text"])
                prepared.append((rp, st, chs, old_vecs, old_rows))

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

            if gone_paths or prepared:
                if refresh_only:
                    defer_checkpoints(conn)
                # Plan: chunks whose (meta, text) is unchanged stay in place (FTS rows untouched; only
                # position columns are updated); everything else is deleted / inserted.
                fts_del: list[tuple[int, str, str]] = []
                del_ids: list[int] = []
                updates: list[tuple] = []
                inserts: list[tuple[str, dict, dict[str, bytes]]] = []
                file_rows: list[tuple[str, float, int]] = []
                per_file: list[tuple[str, int, int]] = []
                for gone in gone_paths:
                    rows = conn.execute("SELECT id, meta, text FROM chunks WHERE path=?", (gone,)).fetchall()
                    fts_del.extend((int(cid), m or "", tx) for cid, m, tx in rows)
                    del_ids.extend(int(cid) for cid, _m, _tx in rows)
                for rp, st, chs, old_vecs, old_rows in prepared:
                    keep: dict[tuple[str, str], list[tuple]] = {}
                    for r in old_rows:
                        keep.setdefault((r[7] or "", r[8]), []).append(r)
                    for c in chs:
                        if same := keep.get((c["meta"], c["text"])):
                            r = same.pop(0)
                            if (r[1], r[2], r[3], r[4], r[5], r[6]) != (
                                c["heading"], c["heading_path"], c["doc_date"], c["start_line"], c["end_line"], c["tier"]
                            ):
                                updates.append((
                                    c["heading"], c["heading_path"], c["doc_date"], c["start_line"], c["end_line"], c["tier"], r[0]
                                ))
                        else:
                            inserts.append((rp, c, old_vecs))
                    for rows in keep.values():
                        for r in rows:
                            fts_del.append((int(r[0]), r[7] or "", r[8]))
                            del_ids.append(int(r[0]))
                    file_rows.append((rp, st.st_mtime, st.st_size))
                    f_new = sum(1 for c in chs if c["digest"] not in old_vecs)
                    per_file.append((rp, f_new, len(chs) - f_new))
                # FTS5 keeps pending changes in memory only while rowids ascend; ordering all deletes
                # (ascending) before all inserts (new, larger rowids) avoids a segment flush per file.
                fts_del.sort()
                with conn:
                    for cid, m, tx in fts_del:
                        conn.execute("INSERT INTO chunks_fts(chunks_fts, rowid, meta, text) VALUES('delete', ?, ?, ?)", (cid, m, tx))
                        conn.execute("INSERT INTO chunks_fts_words(chunks_fts_words, rowid, meta, text) VALUES('delete', ?, ?, ?)", (cid, m, tx))
                        conn.execute("DELETE FROM chunks_nfkc WHERE chunk_id=?", (cid,))
                    for cid in del_ids:
                        conn.execute("DELETE FROM chunks WHERE id=?", (cid,))
                    for gone in gone_paths:
                        conn.execute("DELETE FROM files WHERE path=?", (gone,))
                    for heading, heading_path, doc_date, start_line, end_line, tier, cid in updates:
                        conn.execute(
                            "UPDATE chunks SET heading=?, heading_path=?, doc_date=?, start_line=?, end_line=?, tier=? WHERE id=?",
                            (heading, heading_path, doc_date, start_line, end_line, tier, cid),
                        )
                    for rp, c, old_vecs in inserts:
                        blob = old_vecs.get(c["digest"]) or new_blobs[c["digest"]]
                        cur = conn.execute(
                            "INSERT INTO chunks(path, heading, heading_path, doc_date, start_line, end_line, tier, meta, text, embedding) VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (rp, c["heading"], c["heading_path"], c["doc_date"], c["start_line"], c["end_line"], c["tier"], c["meta"], c["text"], blob),
                        )
                        conn.execute("INSERT INTO chunks_fts(rowid, meta, text) VALUES (?,?,?)", (cur.lastrowid, c["meta"], c["text"]))
                        conn.execute("INSERT INTO chunks_fts_words(rowid, meta, text) VALUES (?,?,?)", (cur.lastrowid, c["meta"], c["text"]))
                        mf, tf = nfkc_diff_text(c["meta"]), nfkc_diff_text(c["text"])
                        if mf or tf:
                            conn.execute(
                                "INSERT INTO chunks_nfkc(chunk_id, meta_fold, text_fold) VALUES (?,?,?)",
                                (cur.lastrowid, mf, tf),
                            )
                    for rp, mtime, size in file_rows:
                        conn.execute("INSERT OR REPLACE INTO files(path, mtime, size) VALUES (?,?,?)", (rp, mtime, size))
                    for rp, f_new, f_reused in per_file:
                        n_new += f_new
                        n_reused += f_reused
                        if verbose and not full:
                            print(f"  indexed: {rp} ({f_new} new / {f_reused} reused chunks)", flush=True)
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
                            old_meta: dict[str, str] = {}
                            if "index_meta" in old_tables:
                                old_meta = {str(k): str(v) for k, v in old.execute("SELECT key, value FROM index_meta")}
                            old_schema = old_meta.get("schema_version")
                            if "embed_cache" in old_tables:
                                rows = [
                                    (mkey, r[1], r[2], r[3])
                                    for r in old.execute("SELECT model, text_hash, embedding, updated_at FROM embed_cache WHERE model=?", (mkey,))
                                    if isinstance(r[2], (bytes, bytearray, memoryview)) and len(r[2]) == exp
                                ]
                                if _can_migrate_legacy_cache(old_schema, sp):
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
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.execute("PRAGMA journal_mode=DELETE")
                if target_exists:
                    recovered = False
                    dst = None
                    try:
                        try:
                            dst = open_db(target_path, write=False)
                            _backup_with_deadline(conn, dst)
                            dst.commit()
                        except sqlite3.DatabaseError as exc:
                            if not _is_corrupt_db_error(exc):
                                raise
                            if dst is not None:
                                dst.close()
                                dst = None
                            conn.close()
                            conn = None
                            _quarantine_and_replace(stage_path, target_path)
                            stage_moved = True
                            recovered = True
                    finally:
                        if dst is not None:
                            dst.close()
                    if not recovered:
                        conn.close()
                        conn = None
                else:
                    conn.close()
                    conn = None
                    config.align_permissions(stage_path, target_path)
                    os.replace(stage_path, target_path)
                    stage_moved = True
            else:
                if not refresh_only:
                    checkpoint_wal(conn)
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
    memory_file_rel = (
        chunking.rel_display(app_cfg.memory_file, root=display_root)
        if (app_cfg is not None and app_cfg.memory_file is not None)
        else None
    )
    mem_dir_rel = chunking.memory_dir_rel(app_cfg, root=display_root)
    known = {r[0]: (r[1], r[2]) for r in conn.execute("SELECT path, mtime, size FROM files")}
    known_tiers: dict[str, set[str]] = {}
    for p_row, t_row in conn.execute("SELECT DISTINCT path, tier FROM chunks"):
        known_tiers.setdefault(str(p_row), set()).add(str(t_row))
    cur_paths, stale = set(), []
    for p in file_list:
        rp = chunking.rel_display(p, root=display_root)
        try:
            st = p.stat()
        except FileNotFoundError:
            continue
        cur_paths.add(rp)
        exp_tier = chunking.classify_tier(rp, memory_file_rel=memory_file_rel, memory_dir_rel=mem_dir_rel)
        tier_drifted = (rp in known_tiers) and (known_tiers[rp] != {exp_tier})
        if known.get(rp) != (st.st_mtime, st.st_size) or tier_drifted:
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
        with read_snapshot(conn):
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
