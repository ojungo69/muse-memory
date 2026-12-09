"""Hybrid search: dual FTS5 (unicode61 + trigram) + script-aware short-term IDF + numpy dot product."""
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

HYBRID_FTS_BASE, HYBRID_FTS_SPAN, HYBRID_BM25_TAU = 0.35, 1.45, 3.0
HYBRID_REL_BM25_MIX, HYBRID_REL_VEC_MIX, HYBRID_VEC_WEIGHT, HYBRID_RRF_K = 0.30, 0.25, 1.0, 20
SHORT_TERM_WEIGHT = 2.5

_UNSPACED_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1000-\u109f\u1780-\u17ff]+"
)
_MIXED_SCRIPT_CLASS = (
    r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1000-\u109f\u1780-\u17ff"
    r"\uac00-\ud7af\u1100-\u11ff\u3130-\u318f"
)
_MIXED_SCRIPT_RE = re.compile(f"[{_MIXED_SCRIPT_CLASS}]+")
_UNICODE_WORD_RUN_RE = re.compile(r"[^\W_]+")
_NON_MIXED_WORD_CHAR = rf"[^\W_{_MIXED_SCRIPT_CLASS}]"
_EN_SHORT_STOPWORDS = frozenset({
    "a", "an", "as", "at", "be", "by", "do", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
})
_TRIM_PUNCT = ".,!?;:()[]{}\"'<>、。！？「」『』（）【】《》“”‘’"
_WORD_CHAR_RE = re.compile(r"\w")
_NON_ASCII_GLOB = "*[^\x01-\x7f]*"
_MIXED_COMPAT_GLOB = "*[\u0e00-\U0010ffff]*"
_ASCII_LIGATURES: tuple[tuple[str, str], ...] = (
    ("ffi", "\ufb03"),
    ("ffl", "\ufb04"),
    ("ff", "\ufb00"),
    ("fi", "\ufb01"),
    ("fl", "\ufb02"),
    ("st", "\ufb06"),
    ("st", "\ufb05"),
)


def _is_punct_or_sym(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("P", "S")


def _is_punct_sensitive(token: str) -> bool:
    if not token:
        return False
    if _is_punct_or_sym(token[0]) or _is_punct_or_sym(token[-1]):
        return True
    return any(_is_punct_or_sym(ch) and ch not in "-'’._" for ch in token)


def _ascii_nfkc_variants(term: str) -> list[str]:
    variants: list[str] = []
    seen: set[str] = {term}

    def _add(v: str) -> None:
        if v and v not in seen:
            seen.add(v)
            variants.append(v)

    fw = "".join(chr(ord(c) + 0xFEE0) if 0x21 <= ord(c) <= 0x7E else c for c in term)
    _add(fw)
    if "ss" in term:
        _add(term.replace("ss", "\u00df"))
        idx = term.find("ss")
        while idx != -1 and len(variants) < 8:
            _add(term[:idx] + "\u00df" + term[idx + 2 :])
            idx = term.find("ss", idx + 2)
    for src, dst in _ASCII_LIGATURES:
        if src in term:
            _add(term.replace(src, dst))
    return variants


def _fold(text: str | None) -> str:
    return unicodedata.normalize("NFKC", text).casefold() if text else ""


def _norm_since(since: str | datetime.date | None) -> str | None:
    if since is None:
        return None
    if isinstance(since, (datetime.datetime, datetime.date)):
        return (since.date() if isinstance(since, datetime.datetime) else since).isoformat()
    return datetime.date.fromisoformat(raw).isoformat() if (raw := str(since).strip()) else None


def _parse_query(query: str) -> tuple[list[str], list[str], list[str], list[str]]:
    trigram_phrases: list[str] = []
    word_terms: list[str] = []
    short_terms: list[str] = []
    folded: list[str] = []
    seen_p: set[str] = set()
    seen_w: set[str] = set()
    seen_s: set[str] = set()

    def _add_tri(item: str) -> None:
        if len(item) >= 3 and item not in seen_p:
            seen_p.add(item)
            trigram_phrases.append(item)

    def _add_word(tok: str) -> None:
        if not tok or not _WORD_CHAR_RE.search(tok) or _is_punct_sensitive(tok):
            return
        ftok = tok.casefold()
        for w in ((tok,) if ftok == tok.lower() else (tok, ftok)):
            if w not in seen_w:
                seen_w.add(w)
                word_terms.append(w)

    def _add_short(term: str) -> None:
        if term and term not in seen_s:
            seen_s.add(term)
            short_terms.append(term)

    for raw_tok in re.split(r"\s+", query.strip()):
        t = raw_tok.strip(_TRIM_PUNCT)
        if not t:
            continue
        nt = unicodedata.normalize("NFKC", t)
        ft = nt.casefold()
        if not ft:
            continue
        folded.append(ft)
        has_unspaced = bool(_UNSPACED_RE.search(nt))
        has_mixed_script = bool(_MIXED_SCRIPT_RE.search(nt))

        if not has_mixed_script:
            if _is_punct_sensitive(nt):
                if len(t) >= 3:
                    _add_tri(t)
                elif 1 <= len(ft) <= 2 and _WORD_CHAR_RE.search(nt):
                    _add_short(ft)
            else:
                _add_word(nt)
                if len(t) >= 3:
                    _add_tri(t)
            continue

        non_mixed_parts = [p for raw in _MIXED_SCRIPT_RE.split(nt) if (p := raw.strip(_TRIM_PUNCT))]
        mixed_runs = _MIXED_SCRIPT_RE.findall(nt)

        if not non_mixed_parts:
            if not has_unspaced:
                _add_word(nt)
            if len(t) >= 3:
                _add_tri(t)
                if has_unspaced:
                    for run in _UNSPACED_RE.findall(t):
                        if len(run) >= 3:
                            for i in range(len(run) - 2):
                                _add_tri(run[i : i + 3])
            if 1 <= len(ft) <= 2:
                _add_short(ft)
            continue

        # Mixed-script token (e.g., "eleve会議", "AI会議", "AI회의", "C++会議")
        for part in non_mixed_parts:
            if _is_punct_sensitive(part):
                if len(part) >= 3:
                    _add_tri(part)
                elif 1 <= len(part) <= 2 and _WORD_CHAR_RE.search(part):
                    _add_short(part.casefold())
            else:
                _add_word(part)
        if not has_unspaced:
            for run in mixed_runs:
                _add_word(run)

        if len(t) >= 3:
            _add_tri(t)
            if has_unspaced:
                for run in _UNSPACED_RE.findall(t):
                    if len(run) >= 3:
                        _add_tri(run)
                        for i in range(len(run) - 2):
                            _add_tri(run[i : i + 3])

        if any(_WORD_CHAR_RE.search(p) for p in non_mixed_parts):
            for run in mixed_runs:
                fr = run.casefold()
                if 1 <= len(fr) <= 2:
                    _add_short(fr)
            for part in non_mixed_parts:
                if _is_punct_sensitive(part):
                    continue
                for seg in _UNICODE_WORD_RUN_RE.findall(part.casefold()):
                    if seg.isascii() and 1 <= len(seg) <= 2 and seg not in _EN_SHORT_STOPWORDS:
                        _add_short(seg)

    return trigram_phrases, word_terms, short_terms, folded


def _fts_candidate_ids(
    conn: sqlite3.Connection, table: str, terms: Sequence[str], allowed_ids: set[int] | None
) -> set[int]:
    if not terms:
        return set()
    fq = " OR ".join('"' + p.replace('"', '""') + '"' for p in terms)
    try:
        rows = conn.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (fq,)).fetchall()
    except sqlite3.OperationalError:
        return set()
    return {int(r[0]) for r in rows if allowed_ids is None or int(r[0]) in allowed_ids}


def _build_term_matcher(term: str, *, mixed_script_mode: bool) -> re.Pattern[str] | None:
    if _MIXED_SCRIPT_RE.search(term):
        return None
    if mixed_script_mode and term.isascii() and len(term) <= 2 and not _is_punct_sensitive(term):
        return re.compile(rf"(?<!{_NON_MIXED_WORD_CHAR}){re.escape(term)}(?!{_NON_MIXED_WORD_CHAR})")
    return re.compile(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])")


def _score_terms_idf(
    conn: sqlite3.Connection,
    terms: Sequence[str],
    *,
    since_str: str | None,
    allowed_ids: set[int] | None,
    allow_nfkc_fallback: bool = False,
    mixed_script_mode: bool = True,
    weight: float = SHORT_TERM_WEIGHT,
) -> dict[int, float]:
    n_docs = len(allowed_ids) if allowed_ids is not None else conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if n_docs <= 0 or not terms:
        return {}
    like_or = " OR ".join("(text LIKE ? ESCAPE '\\' OR meta LIKE ? ESCAPE '\\')" for _ in terms)
    params: list = []
    for t in terms:
        pat = "%" + t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        params.extend((pat, pat))
    where = f"({like_or})" + (" AND doc_date != '' AND doc_date >= ?" if since_str else "")
    if since_str:
        params.append(since_str)

    matchers = {t: _build_term_matcher(t, mixed_script_mode=mixed_script_mode) for t in terms}

    def _count(t: str, s: str) -> int:
        rx = matchers[t]
        return len(rx.findall(s)) if rx is not None else s.count(t)

    def _has(t: str, s: str) -> bool:
        rx = matchers[t]
        return bool(rx.search(s)) if rx is not None else (t in s)

    cands = [
        (int(c), _fold(m), _fold(tx))
        for c, m, tx in conn.execute(f"SELECT id, meta, text FROM chunks WHERE {where}", params)
        if allowed_ids is None or int(c) in allowed_ids
    ]
    df = {t: sum(1 for _, ml, tl in cands if _has(t, tl) or _has(t, ml)) for t in terms}

    if not any(df.values()) and allow_nfkc_fallback:
        if all(t.isascii() for t in terms):
            word_vars: list[str] = []
            tri_vars: list[str] = []
            for t in terms:
                for v in _ascii_nfkc_variants(t):
                    if _is_punct_sensitive(v):
                        if len(v) >= 3:
                            tri_vars.append(v)
                    else:
                        word_vars.append(v)
            cand_ids = _fts_candidate_ids(conn, "chunks_fts_words", word_vars, allowed_ids) | _fts_candidate_ids(
                conn, "chunks_fts", tri_vars, allowed_ids
            )
            cands = []
            id_list = sorted(cand_ids)
            for i in range(0, len(id_list), 900):
                batch = id_list[i : i + 900]
                sql = f"SELECT id, meta, text FROM chunks WHERE id IN ({','.join('?' for _ in batch)})" + (
                    " AND doc_date != '' AND doc_date >= ?" if since_str else ""
                )
                qparams: list = list(batch) + ([since_str] if since_str else [])
                cands.extend((int(c), _fold(m), _fold(tx)) for c, m, tx in conn.execute(sql, qparams))
        else:
            glob_pat = _MIXED_COMPAT_GLOB if all(_MIXED_SCRIPT_RE.fullmatch(t) for t in terms) else _NON_ASCII_GLOB
            fb_where = "(text GLOB ? OR meta GLOB ?)" + (" AND doc_date != '' AND doc_date >= ?" if since_str else "")
            fb_params: list = [glob_pat, glob_pat] + ([since_str] if since_str else [])
            cands = [
                (int(c), _fold(m), _fold(tx))
                for c, m, tx in conn.execute(f"SELECT id, meta, text FROM chunks WHERE {fb_where}", fb_params)
                if allowed_ids is None or int(c) in allowed_ids
            ]
        df = {t: sum(1 for _, ml, tl in cands if _has(t, tl) or _has(t, ml)) for t in terms}

    idfs = {t: math.log((n_docs + 1.0) / (cnt + 0.5)) + 1.0 for t, cnt in df.items() if cnt > 0}
    if not idfs:
        return {}
    out: dict[int, float] = {}
    for cid, ml, tl in cands:
        if sc := sum(
            idf * math.log1p(_count(t, tl) + 1.5 * _count(t, ml))
            for t, idf in idfs.items()
            if _has(t, tl) or _has(t, ml)
        ):
            out[cid] = weight * sc
    return out


def _query_fts(
    conn: sqlite3.Connection,
    table: str,
    terms: Sequence[str],
    lim: int,
    allowed_ids: set[int] | None,
) -> dict[int, float]:
    if not terms:
        return {}
    fq = " OR ".join('"' + p.replace('"', '""') + '"' for p in terms)
    try:
        rows = (
            conn.execute(f"SELECT rowid, rank FROM {table} WHERE {table} MATCH ? ORDER BY rank LIMIT ?", (fq, lim)).fetchall()
            if allowed_ids is None
            else [
                (c, r)
                for c, r in conn.execute(f"SELECT rowid, rank FROM {table} WHERE {table} MATCH ? ORDER BY rank", (fq,))
                if c in allowed_ids
            ][:lim]
        )
    except sqlite3.OperationalError:
        rows = []
    return {int(c): max(0.0, -float(r)) for c, r in rows}


def _lexical_search(
    conn: sqlite3.Connection, query: str, pool: int, *, since_str: str | None, allowed_ids: set[int] | None
) -> tuple[list[tuple[int, float, float, float]], int]:
    trigram_phrases, word_terms, short_terms, folded = _parse_query(query)
    lim = max(pool * 4, 240) if short_terms else pool
    word_pos = _query_fts(conn, "chunks_fts_words", word_terms, lim, allowed_ids)
    tri_pos = _query_fts(conn, "chunks_fts", trigram_phrases, lim, allowed_ids)

    fts_pos: dict[int, float] = dict(word_pos)
    for cid, sc in tri_pos.items():
        if sc > fts_pos.get(cid, 0.0):
            fts_pos[cid] = sc

    is_fallback = not short_terms and not fts_pos
    scan_terms = short_terms or (list(dict.fromkeys(folded))[:5] if is_fallback else [])
    short_pos = (
        _score_terms_idf(
            conn,
            scan_terms,
            since_str=since_str,
            allowed_ids=allowed_ids,
            allow_nfkc_fallback=not fts_pos,
            mixed_script_mode=not is_fallback,
            weight=1.0 if is_fallback else SHORT_TERM_WEIGHT,
        )
        if scan_terms
        else {}
    )
    combined = dict(fts_pos)
    for cid, sc in short_pos.items():
        combined[cid] = combined.get(cid, 0.0) + sc
    ranked = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))[:pool]
    if is_fallback and scan_terms:
        n_units = max(1, len(scan_terms))
    else:
        n_units = max(1, len({_fold(x) for x in trigram_phrases} | {_fold(x) for x in word_terms} | set(short_terms)))
    return [(cid, sc, fts_pos.get(cid, 0.0), short_pos.get(cid, 0.0)) for cid, sc in ranked], n_units


def _vec_search(
    conn: sqlite3.Connection, qemb: "np.ndarray", pool: int, *, since_str: str | None, allowed_ids: set[int] | None
) -> list[tuple[int, float]]:
    import numpy as np

    if pool <= 0 or float(np.linalg.norm(qemb)) <= 0.0:
        return []
    dim, exp = int(qemb.shape[0]), int(qemb.shape[0]) * 4
    where = " WHERE doc_date != '' AND doc_date >= ?" if since_str else ""
    params = [since_str] if since_str else []
    cap = (
        len(allowed_ids)
        if allowed_ids is not None
        else int(conn.execute(f"SELECT COUNT(*) FROM chunks{where}", params).fetchone()[0])
    )
    if cap <= 0:
        return []
    mat = np.empty((cap, dim), dtype=np.float32)
    ids: list[int] = []
    n = 0
    for cid, blob in conn.execute(f"SELECT id, embedding FROM chunks{where}", params):
        cid_i = int(cid)
        if (allowed_ids is None or cid_i in allowed_ids) and isinstance(blob, (bytes, bytearray, memoryview)) and len(blob) == exp:
            if n == mat.shape[0]:
                grown = np.empty((max(n * 2, n + 1), dim), dtype=np.float32)
                grown[:n] = mat
                mat = grown
            mat[n] = np.frombuffer(blob, dtype=np.float32)
            ids.append(cid_i)
            n += 1
    if n == 0:
        return []
    sims = mat[:n] @ qemb.astype(np.float32, copy=False)
    k = min(pool, n)
    top_idx = np.argpartition(-sims, k - 1)[:k] if k < n else np.arange(n)
    return [(ids[i], float(sims[i])) for i in sorted(top_idx.tolist(), key=lambda i: (-float(sims[i]), ids[i]))]


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = 5,
    fts_only: bool = False,
    since: str | datetime.date | None = None,
    path_filter: str | None = None,
    explain: bool = False,
    cfg: config.AppConfig | None = None,
    spec: config.ModelSpec | None = None,
    query_emb: "np.ndarray | None" = None,
    embed_fn: Callable[[Sequence[str]], list["np.ndarray"]] | None = None,
    _schema_checked: bool = False,
) -> list[dict]:
    if not query or not query.strip() or limit <= 0:
        return []
    since_str = _norm_since(since)
    path_sub = _fold(path_filter.strip()) if (path_filter and path_filter.strip()) else None
    sp = spec if spec is not None else (cfg.model_spec if cfg is not None else config.active_model_spec())
    if not _schema_checked:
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
    fts_w = 0.0
    fts_rrf_map: dict[int, float] = {}
    fts_bm_map: dict[int, float] = {}
    fts_idf_map: dict[int, float] = {}
    fts_rank_map: dict[int, int] = {}
    vec_rrf_map: dict[int, float] = {}
    vec_sim_map: dict[int, float] = {}
    vec_rank_map: dict[int, int] = {}

    if fts_rows:
        bms = [max(0.0, float(lex_sc)) for _, lex_sc, _, _ in fts_rows]
        max_bm = max(bms) or 1.0
        fts_w = HYBRID_FTS_BASE + HYBRID_FTS_SPAN * min(1.0, (max_bm / n_units) / HYBRID_BM25_TAU)
        for rank, ((cid, _, bm_only, short_idf), bm_pos) in enumerate(zip(fts_rows, bms)):
            contrib = (fts_w * ((1.0 - HYBRID_REL_BM25_MIX) + HYBRID_REL_BM25_MIX * (bm_pos / max_bm))) / (HYBRID_RRF_K + rank)
            scores[cid] = scores.get(cid, 0.0) + contrib
            if explain:
                fts_rrf_map[cid] = contrib
                fts_bm_map[cid] = max(0.0, float(bm_only))
                fts_idf_map[cid] = max(0.0, float(short_idf))
                fts_rank_map[cid] = rank + 1

    if vec_rows:
        sims = [max(0.0, float(sim)) for _, sim in vec_rows]
        max_sim = max(sims) or 1.0
        for rank, ((cid, raw_sim), sim_pos) in enumerate(zip(vec_rows, sims)):
            rel_vec = (1.0 - HYBRID_REL_VEC_MIX) + HYBRID_REL_VEC_MIX * (sim_pos / max_sim)
            contrib = (HYBRID_VEC_WEIGHT * rel_vec) / (HYBRID_RRF_K + rank)
            scores[cid] = scores.get(cid, 0.0) + contrib
            if explain:
                vec_rrf_map[cid] = contrib
                vec_sim_map[cid] = float(raw_sim)
                vec_rank_map[cid] = rank + 1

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
    out: list[dict] = []
    for cid, sc in ranked:
        if (r := by_id.get(cid)) is None:
            continue
        row: dict = {
            "path": r[0],
            "heading": r[1],
            "heading_path": r[2],
            "doc_date": r[3],
            "start_line": r[4],
            "text": r[5],
            "score": sc,
        }
        if explain:
            row["explain"] = {
                "fts": round(fts_rrf_map.get(cid, 0.0), 6),
                "vec": round(vec_rrf_map.get(cid, 0.0), 6),
                "rrf": round(sc, 6),
                "fts_weight": round(fts_w, 4),
                "fts_bm25": round(fts_bm_map.get(cid, 0.0), 4),
                "fts_short_idf": round(fts_idf_map.get(cid, 0.0), 4),
                "fts_rank": fts_rank_map.get(cid),
                "vec_sim": round(vec_sim_map[cid], 4) if cid in vec_sim_map else None,
                "vec_rank": vec_rank_map.get(cid),
            }
        out.append(row)
    return out
