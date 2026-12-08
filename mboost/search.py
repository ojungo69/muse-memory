"""Hybrid search: FTS5 trigram + always-on 1-2 char corpus IDF + numpy dot product."""
from __future__ import annotations

import datetime
import math
import re
import sqlite3
import unicodedata
from typing import TYPE_CHECKING, Callable, Sequence

from . import config, db

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

HYBRID_FTS_BASE, HYBRID_FTS_SPAN, HYBRID_BM25_TAU = 0.6, 1.2, 3.0
HYBRID_REL_BM25_MIX, HYBRID_VEC_WEIGHT, HYBRID_RRF_K = 0.30, 1.0, 20
SHORT_TERM_WEIGHT = 2.5

_ASCII_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_SEG_RE = re.compile(r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def _fold(text: str | None) -> str:
    return unicodedata.normalize("NFKC", text).casefold() if text else ""


def _norm_since(since: str | datetime.date | None) -> str | None:
    if since is None:
        return None
    if isinstance(since, (datetime.datetime, datetime.date)):
        return (since.date() if isinstance(since, datetime.datetime) else since).isoformat()
    return datetime.date.fromisoformat(raw).isoformat() if (raw := str(since).strip()) else None


def _parse_query(query: str) -> tuple[list[str], list[str], list[str]]:
    phrases, short_terms, folded = [], [], []
    seen_p, seen_s = set(), set()
    for t in (tok for tok in re.split(r"\s+", query.strip()) if tok):
        if ft := _fold(t):
            folded.append(ft)
        if len(t) >= 3:
            for item in (t, *(t[i : i + 3] for i in range(len(t) - 2))):
                if item not in seen_p:
                    seen_p.add(item)
                    phrases.append(item)
        if 1 <= len(ft) <= 2 and ft not in seen_s:
            seen_s.add(ft)
            short_terms.append(ft)
        elif _ASCII_RE.search(ft) and _CJK_RE.search(ft):
            for seg in _SEG_RE.findall(ft):
                if 1 <= len(seg) <= 2 and seg not in seen_s:
                    seen_s.add(seg)
                    short_terms.append(seg)
    return phrases, short_terms, folded


def _score_terms_idf(
    conn: sqlite3.Connection, terms: Sequence[str], *, since_str: str | None, allowed_ids: set[int] | None
) -> dict[int, float]:
    n_docs = len(allowed_ids) if allowed_ids is not None else conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if n_docs <= 0:
        return {}
    like_or = " OR ".join("(text LIKE ? ESCAPE '\\' OR meta LIKE ? ESCAPE '\\')" for _ in terms)
    params: list = []
    for t in terms:
        pat = "%" + t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        params.extend((pat, pat))
    where = f"({like_or})" + (" AND doc_date != '' AND doc_date >= ?" if since_str else "")
    if since_str:
        params.append(since_str)

    cands = [
        (int(c), _fold(m), _fold(tx))
        for c, m, tx in conn.execute(f"SELECT id, meta, text FROM chunks WHERE {where}", params)
        if allowed_ids is None or int(c) in allowed_ids
    ]
    if not cands:
        sql = "SELECT id, meta, text FROM chunks" + (" WHERE doc_date != '' AND doc_date >= ?" if since_str else "")
        cands = [
            (int(c), _fold(m), _fold(tx))
            for c, m, tx in conn.execute(sql, [since_str] if since_str else [])
            if allowed_ids is None or int(c) in allowed_ids
        ]
    df = {t: sum(1 for _, ml, tl in cands if t in tl or t in ml) for t in terms}
    idfs = {t: math.log((n_docs + 1.0) / (cnt + 0.5)) + 1.0 for t, cnt in df.items() if cnt > 0}
    out: dict[int, float] = {}
    for cid, ml, tl in cands:
        if sc := sum(idf * math.log1p(tl.count(t) + 1.5 * ml.count(t)) for t, idf in idfs.items() if t in tl or t in ml):
            out[cid] = SHORT_TERM_WEIGHT * sc
    return out


def _lexical_search(
    conn: sqlite3.Connection, query: str, pool: int, *, since_str: str | None, allowed_ids: set[int] | None
) -> tuple[list[tuple[int, float]], int]:
    phrases, short_terms, folded = _parse_query(query)
    fts_pos: dict[int, float] = {}
    if phrases:
        fq = " OR ".join('"' + p.replace('"', '""') + '"' for p in phrases)
        lim = max(pool * 4, 240) if short_terms else pool
        try:
            rows = (
                conn.execute("SELECT rowid, rank FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?", (fq, lim)).fetchall()
                if allowed_ids is None
                else [(c, r) for c, r in conn.execute("SELECT rowid, rank FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank", (fq,)) if c in allowed_ids][:lim]
            )
        except sqlite3.OperationalError:
            rows = []
        fts_pos = {int(c): max(0.0, -float(r)) for c, r in rows}

    scan_terms = short_terms or ([] if fts_pos else list(dict.fromkeys(folded))[:5])
    short_pos = _score_terms_idf(conn, scan_terms, since_str=since_str, allowed_ids=allowed_ids) if scan_terms else {}
    combined = dict(fts_pos)
    for cid, sc in short_pos.items():
        combined[cid] = combined.get(cid, 0.0) + sc
    ranked = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))[:pool]
    n_units = max(1, len(scan_terms) if (not short_terms and scan_terms) else (len(phrases) + len(short_terms)))
    return [(cid, -sc) for cid, sc in ranked], n_units


def _vec_search(
    conn: sqlite3.Connection, qemb: "np.ndarray", pool: int, *, since_str: str | None, allowed_ids: set[int] | None
) -> list[tuple[int, float]]:
    import numpy as np

    if pool <= 0 or float(np.linalg.norm(qemb)) <= 0.0:
        return []
    dim, exp = int(qemb.shape[0]), int(qemb.shape[0]) * 4
    sql = "SELECT id, embedding FROM chunks" + (" WHERE doc_date != '' AND doc_date >= ?" if since_str else "")
    ids, blobs = [], []
    for cid, blob in conn.execute(sql, [since_str] if since_str else []):
        cid_i = int(cid)
        if (allowed_ids is None or cid_i in allowed_ids) and isinstance(blob, (bytes, bytearray, memoryview)) and len(blob) == exp:
            ids.append(cid_i)
            blobs.append(bytes(blob))
    if not ids:
        return []
    sims = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(ids), dim) @ qemb.astype(np.float32, copy=False)
    k = min(pool, len(ids))
    top_idx = np.argpartition(-sims, k - 1)[:k] if k < len(ids) else np.arange(len(ids))
    return [(ids[i], float(sims[i])) for i in sorted(top_idx.tolist(), key=lambda i: (-float(sims[i]), ids[i]))]


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = 5,
    fts_only: bool = False,
    since: str | datetime.date | None = None,
    path_filter: str | None = None,
    cfg: config.AppConfig | None = None,
    spec: config.ModelSpec | None = None,
    query_emb: "np.ndarray | None" = None,
    embed_fn: Callable[[Sequence[str]], list["np.ndarray"]] | None = None,
) -> list[dict]:
    if not query or not query.strip() or limit <= 0:
        return []
    since_str = _norm_since(since)
    path_sub = _fold(path_filter.strip()) if (path_filter and path_filter.strip()) else None
    sp = spec if spec is not None else (cfg.model_spec if cfg is not None else config.active_model_spec())
    db.require_current_schema(conn, spec=sp, check_model=not fts_only)

    allowed_ids = None
    if since_str or path_sub:
        sql = "SELECT id, path FROM chunks" + (" WHERE doc_date != '' AND doc_date >= ?" if since_str else "")
        allowed_ids = {int(c) for c, p in conn.execute(sql, [since_str] if since_str else []) if (not path_sub or path_sub in _fold(p))}
    if (allowed_ids is not None and not allowed_ids) or (allowed_ids is None and conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None):
        return []

    qemb = None
    if not fts_only:
        if query_emb is not None:
            from . import embeddings

            qemb = embeddings.normalize_vector(query_emb)
        else:
            qemb, _ = db.get_cached_query_embedding(conn, query, spec=sp, cfg=cfg, embed_fn=embed_fn)

    pool = max(limit * 10, 60)
    fts_rows, n_units = _lexical_search(conn, query, pool, since_str=since_str, allowed_ids=allowed_ids)
    vec_rows = [] if (fts_only or qemb is None) else _vec_search(conn, qemb, pool, since_str=since_str, allowed_ids=allowed_ids)

    scores: dict[int, float] = {}
    if fts_rows:
        bms = [max(0.0, -float(bm)) for _, bm in fts_rows]
        max_bm = max(bms) or 1.0
        fts_w = HYBRID_FTS_BASE + HYBRID_FTS_SPAN * min(1.0, (max_bm / n_units) / HYBRID_BM25_TAU)
        for rank, ((cid, _), bm_pos) in enumerate(zip(fts_rows, bms)):
            scores[cid] = scores.get(cid, 0.0) + (fts_w * ((1.0 - HYBRID_REL_BM25_MIX) + HYBRID_REL_BM25_MIX * (bm_pos / max_bm))) / (HYBRID_RRF_K + rank)
    for rank, (cid, _) in enumerate(vec_rows):
        scores[cid] = scores.get(cid, 0.0) + HYBRID_VEC_WEIGHT / (HYBRID_RRF_K + rank)
    if not scores:
        return []

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    ids = [cid for cid, _ in ranked]
    by_id = {
        int(c): (p, h, hp or h, dd or None, int(sl), tx)
        for c, p, h, hp, dd, sl, tx in conn.execute(
            f"SELECT id, path, heading, heading_path, doc_date, start_line, text FROM chunks WHERE id IN ({','.join('?' for _ in ids)})", ids
        )
    }
    return [
        {"path": r[0], "heading": r[1], "heading_path": r[2], "doc_date": r[3], "start_line": r[4], "text": r[5], "score": sc}
        for cid, sc in ranked
        if (r := by_id.get(cid)) is not None
    ]
