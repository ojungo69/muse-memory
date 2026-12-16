"""Hybrid search: dual FTS5 (unicode61 + trigram) + script-aware short-term IDF + numpy dot product."""
from __future__ import annotations

import datetime
import math
import re
import sqlite3
import unicodedata
from typing import TYPE_CHECKING, Callable, Sequence

from . import chunking, config, db

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

HYBRID_FTS_BASE, HYBRID_FTS_SPAN, HYBRID_BM25_TAU = 0.35, 1.45, 3.0
HYBRID_REL_BM25_MIX, HYBRID_REL_VEC_MIX, HYBRID_VEC_WEIGHT, HYBRID_RRF_K = 0.30, 0.25, 1.0, 20
SHORT_TERM_WEIGHT = 2.5
TIER_BOOSTS: dict[str, float] = {
    "evergreen": 1.12,
    "bank": 1.10,
    "entity": 1.06,
    "daily": 1.0,
    "other": 1.0,
}
RECENCY_FLOOR, RECENCY_SPAN = 0.85, 0.15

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
_BOUNDARY_SEPS = _TRIM_PUNCT + "-_/\\・·—–~"
_WORD_CHAR_RE = re.compile(r"\w")
_NON_ASCII_GLOB = "*[^\x01-\x7f]*"


def _is_punct_or_sym(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("P", "S")


def _is_punct_sensitive(token: str) -> bool:
    if not token:
        return False
    if _is_punct_or_sym(token[0]) or _is_punct_or_sym(token[-1]):
        return True
    return any(_is_punct_or_sym(ch) and ch not in "'’" for ch in token)


def _is_trim_char(ch: str, chars: str) -> bool:
    if ch in chars:
        return True
    nch = unicodedata.normalize("NFKC", ch)
    return bool(nch) and all(c in chars for c in nch)


def _strip_chars_nfkc(s: str, chars: str, *, left: bool = True, right: bool = True) -> str:
    start, end = 0, len(s)
    if left:
        while start < end and _is_trim_char(s[start], chars):
            start += 1
    if right:
        while end > start and _is_trim_char(s[end - 1], chars):
            end -= 1
    return s[start:end]


def _fold(text: str | None) -> str:
    return unicodedata.normalize("NFKC", text).casefold() if text else ""


def _fold_literal(text: str | None) -> str:
    """NFKC + casefold + strip combining diacritical marks (U+0300..U+036F), preserving kana dakuten."""
    if not text:
        return ""
    folded = _fold(text)
    if folded.isascii():
        return folded
    decomp = unicodedata.normalize("NFD", folded)
    stripped = "".join(ch for ch in decomp if not (0x0300 <= ord(ch) <= 0x036F))
    return unicodedata.normalize("NFC", stripped)


def _norm_date(val: str | datetime.date | None) -> str | None:
    if val is None:
        return None
    if isinstance(val, (datetime.datetime, datetime.date)):
        return (val.date() if isinstance(val, datetime.datetime) else val).isoformat()
    return datetime.date.fromisoformat(raw).isoformat() if (raw := str(val).strip()) else None


def _norm_tiers(tiers: Sequence[str] | None) -> frozenset[str] | None:
    if not tiers:
        return None
    out: set[str] = set()
    valid = set(config.VALID_TIERS)
    for raw in tiers:
        for part in str(raw).split(","):
            t = part.strip().lower()
            if not t:
                continue
            if t not in valid:
                raise ValueError(f"Unsupported memory tier: {t!r} (available: {', '.join(config.VALID_TIERS)})")
            out.add(t)
    return frozenset(out) if out else None


def _recency_multiplier(
    tier: str, doc_date: str | None, *, ref_today: datetime.date, half_life_days: float
) -> float:
    if tier != "daily" or not doc_date or half_life_days <= 0.0:
        return 1.0
    try:
        d = datetime.date.fromisoformat(doc_date)
    except ValueError:
        return 1.0
    age_days = (ref_today - d).days
    if age_days <= 0:
        return 1.0
    return RECENCY_FLOOR + RECENCY_SPAN * (0.5 ** (age_days / half_life_days))


def _parse_query_full(query: str) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    trigram_phrases: list[str] = []
    word_terms: list[str] = []
    short_terms: list[str] = []
    folded: list[str] = []
    literal_terms: list[str] = []
    seen_p: set[str] = set()
    seen_w: set[str] = set()
    seen_s: set[str] = set()
    seen_l: set[str] = set()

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

    def _add_literal(term: str) -> None:
        if term and term not in seen_l:
            seen_l.add(term)
            literal_terms.append(term)

    for raw_tok in re.split(r"\s+", query.strip()):
        t = _strip_chars_nfkc(raw_tok, _TRIM_PUNCT)
        if not t:
            continue
        nt = unicodedata.normalize("NFKC", t).strip(_TRIM_PUNCT)
        if not nt:
            continue
        ft = nt.casefold()
        if not ft:
            continue
        folded.append(ft)
        has_unspaced = bool(_UNSPACED_RE.search(nt))
        has_mixed_script = bool(_MIXED_SCRIPT_RE.search(nt))

        if not has_mixed_script:
            if _is_punct_sensitive(nt):
                if len(nt) >= 3:
                    _add_literal(nt)
                    _add_tri(nt)
                    if t != nt and len(t) >= 3:
                        _add_tri(t)
                elif len(t) >= 3:
                    _add_literal(nt)
                    _add_tri(t)
                elif 1 <= len(ft) <= 2 and _WORD_CHAR_RE.search(nt):
                    _add_literal(nt)
                    _add_short(ft)
            else:
                _add_word(nt)
                if len(nt) >= 3:
                    _add_tri(nt)
                    if t != nt and len(t) >= 3:
                        _add_tri(t)
                elif len(t) >= 3:
                    _add_tri(t)
            continue

        raw_parts = _MIXED_SCRIPT_RE.split(nt)
        last_part = len(raw_parts) - 1
        non_mixed_parts = [
            p
            for i, raw in enumerate(raw_parts)
            if (p := _strip_chars_nfkc(raw, _BOUNDARY_SEPS, left=i > 0, right=i < last_part))
        ]
        mixed_runs = _MIXED_SCRIPT_RE.findall(nt)

        if not any(_WORD_CHAR_RE.search(p) for p in non_mixed_parts):
            if _is_punct_sensitive(nt):
                _add_literal(nt)
            if not has_unspaced:
                _add_word(nt)
            if len(nt) >= 3:
                _add_tri(nt)
                if t != nt and len(t) >= 3:
                    _add_tri(t)
                if has_unspaced:
                    for run in _UNSPACED_RE.findall(nt):
                        if len(run) >= 3:
                            for i in range(len(run) - 2):
                                _add_tri(run[i : i + 3])
            elif len(t) >= 3:
                _add_tri(t)
            if 1 <= len(ft) <= 2:
                _add_short(ft)
            continue

        # Mixed-script token (e.g., "eleve会議", "eleve-会議", "AI会議", "AI회의", "C++会議", "--help会議")
        for part in non_mixed_parts:
            if not _WORD_CHAR_RE.search(part):
                continue
            if _is_punct_sensitive(part):
                _add_literal(part)
                if len(part) >= 3:
                    _add_tri(part)
                elif 1 <= len(part) <= 2:
                    _add_short(part.casefold())
            else:
                _add_word(part)
        if not has_unspaced:
            for run in mixed_runs:
                _add_word(run)

        if len(nt) >= 3:
            _add_tri(nt)
            if t != nt and len(t) >= 3:
                _add_tri(t)
            if has_unspaced:
                for run in _UNSPACED_RE.findall(nt):
                    if len(run) >= 3:
                        _add_tri(run)
                        for i in range(len(run) - 2):
                            _add_tri(run[i : i + 3])
        elif len(t) >= 3:
            _add_tri(t)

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

    return trigram_phrases, word_terms, short_terms, folded, literal_terms


def _parse_query(query: str) -> tuple[list[str], list[str], list[str], list[str]]:
    tri, words, shorts, folded, _ = _parse_query_full(query)
    return tri, words, shorts, folded


def _build_term_matcher(term: str) -> re.Pattern[str] | None:
    if _MIXED_SCRIPT_RE.search(term):
        return None
    return re.compile(rf"(?<!{_NON_MIXED_WORD_CHAR}){re.escape(term)}(?!{_NON_MIXED_WORD_CHAR})")


def _score_terms_idf(
    conn: sqlite3.Connection,
    terms: Sequence[str],
    *,
    since_str: str | None,
    allowed_ids: set[int] | None,
    allow_nfkc_fallback: bool = False,
    weight: float = SHORT_TERM_WEIGHT,
    matched_by_term: dict[str, set[int]] | None = None,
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

    matchers = {t: _build_term_matcher(t) for t in terms}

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
        has_nfkc = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_nfkc'").fetchone())
        if has_nfkc:
            n_like = " OR ".join("(n.text_fold LIKE ? ESCAPE '\\' OR n.meta_fold LIKE ? ESCAPE '\\')" for _ in terms)
            n_params: list = []
            for t in terms:
                pat = "%" + t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
                n_params.extend((pat, pat))
            n_where = f"({n_like})" + (" AND c.doc_date != '' AND c.doc_date >= ?" if since_str else "")
            if since_str:
                n_params.append(since_str)
            cands = [
                (int(c), _fold(m), _fold(tx))
                for c, m, tx in conn.execute(
                    f"SELECT c.id, c.meta, c.text FROM chunks_nfkc n JOIN chunks c ON c.id = n.chunk_id WHERE {n_where}",
                    n_params,
                )
                if allowed_ids is None or int(c) in allowed_ids
            ]
        else:
            fb_where = "(text GLOB ? OR meta GLOB ?)" + (" AND doc_date != '' AND doc_date >= ?" if since_str else "")
            fb_params: list = [_NON_ASCII_GLOB, _NON_ASCII_GLOB] + ([since_str] if since_str else [])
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
        sc = 0.0
        for t, idf in idfs.items():
            if _has(t, tl) or _has(t, ml):
                if matched_by_term is not None:
                    matched_by_term.setdefault(t, set()).add(cid)
                sc += idf * math.log1p(_count(t, tl) + 1.5 * _count(t, ml))
        if sc:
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


def _score_literal_terms_normalized(
    conn: sqlite3.Connection,
    literal_terms: Sequence[str],
    *,
    lim: int,
    since_str: str | None,
    allowed_ids: set[int] | None,
    short_matched: dict[str, set[int]] | None = None,
) -> dict[int, float]:
    """Generate diacritic- and NFKC-folded candidates for literal punctuation terms and verify punctuation."""
    if not literal_terms:
        return {}
    n_docs = len(allowed_ids) if allowed_ids is not None else conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if n_docs <= 0:
        return {}

    term_entries: list[tuple[str, str, str, re.Pattern[str] | None]] = []
    seen_flit: set[str] = set()
    for lit in literal_terms:
        flit = _fold_literal(lit)
        if not flit or flit in seen_flit:
            continue
        seen_flit.add(flit)
        term_entries.append((lit, _fold(lit), flit, _build_term_matcher(flit)))
    if not term_entries:
        return {}

    has_nfkc = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_nfkc'").fetchone())
    cand_ids: set[int] = set()

    # 1. Diacritic-folding phrase candidates from chunks_fts_words (per literal term to avoid decoy starvation)
    for lit, _, flit, _ in term_entries:
        phrases: list[str] = []
        for form in (lit, flit):
            runs = _UNICODE_WORD_RUN_RE.findall(form)
            if runs and (p := " ".join(runs)) not in phrases:
                phrases.append(p)
        if phrases:
            cand_ids.update(_query_fts(conn, "chunks_fts_words", phrases, lim, allowed_ids))

    # 2. Compatibility-folded candidates from sparse chunks_nfkc
    if has_nfkc:
        like_terms: list[str] = []
        seen_lt: set[str] = set()
        for _, nlit, flit, _ in term_entries:
            for form in (nlit, flit):
                if form and form not in seen_lt:
                    seen_lt.add(form)
                    like_terms.append(form)
        if like_terms:
            n_like = " OR ".join("(n.text_fold LIKE ? ESCAPE '\\' OR n.meta_fold LIKE ? ESCAPE '\\')" for _ in like_terms)
            n_params: list = []
            for t in like_terms:
                pat = "%" + t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
                n_params.extend((pat, pat))
            n_where = f"({n_like})" + (" AND c.doc_date != '' AND c.doc_date >= ?" if since_str else "")
            if since_str:
                n_params.append(since_str)
            for (cid,) in conn.execute(
                f"SELECT c.id FROM chunks_nfkc n JOIN chunks c ON c.id = n.chunk_id WHERE {n_where}",
                n_params,
            ):
                cid_i = int(cid)
                if allowed_ids is None or cid_i in allowed_ids:
                    cand_ids.add(cid_i)

    if not cand_ids:
        return {}

    id_list = sorted(cand_ids)
    rows: list[tuple[int, str, str, str, str]] = []
    for i in range(0, len(id_list), 500):
        batch = id_list[i : i + 500]
        ph = ",".join("?" for _ in batch)
        sql = f"SELECT id, meta, text FROM chunks WHERE id IN ({ph})"
        params: list = list(batch)
        if since_str:
            sql += " AND doc_date != '' AND doc_date >= ?"
            params.append(since_str)
        for cid, m, tx in conn.execute(sql, params):
            m_s, tx_s = m or "", tx or ""
            rows.append((int(cid), m_s, tx_s, _fold_literal(m_s), _fold_literal(tx_s)))
    if not rows:
        return {}

    out: dict[int, float] = {}
    for lit, _, flit, rx in term_entries:
        def _count(s: str) -> int:
            return len(rx.findall(s)) if rx is not None else s.count(flit)

        def _has(s: str) -> bool:
            return bool(rx.search(s)) if rx is not None else (flit in s)

        raw_ascii_lit = lit.translate(db._ASCII_LOWER_TRANS)
        short_hits = short_matched.get(lit.casefold(), set()) if (len(lit) < 3 and short_matched) else set()
        matched_rows: list[tuple[int, str, str, str, str]] = []
        has_norm_only = False
        for row in rows:
            cid, m_s, tx_s, ml, tl = row
            if _has(tl) or _has(ml):
                matched_rows.append(row)
                if not has_norm_only:
                    if len(lit) >= 3:
                        raw_hit = (
                            raw_ascii_lit in tx_s.translate(db._ASCII_LOWER_TRANS)
                            or raw_ascii_lit in m_s.translate(db._ASCII_LOWER_TRANS)
                        )
                    else:
                        raw_hit = cid in short_hits
                    if not raw_hit:
                        has_norm_only = True

        if not matched_rows or not has_norm_only:
            continue

        idf = math.log((n_docs + 1.0) / (len(matched_rows) + 0.5)) + 1.0
        for cid, _, _, ml, tl in matched_rows:
            if len(lit) < 3 and cid in short_hits:
                continue
            sc = idf * math.log1p(_count(tl) + 1.5 * _count(ml))
            if sc > 0.0:
                out[cid] = out.get(cid, 0.0) + sc
    return out


def _lexical_search(
    conn: sqlite3.Connection, query: str, pool: int, *, since_str: str | None, allowed_ids: set[int] | None
) -> tuple[list[tuple[int, float, float, float]], int]:
    trigram_phrases, word_terms, short_terms, folded, literal_terms = _parse_query_full(query)
    lim = max(pool * 4, 240) if (short_terms or literal_terms) else pool
    word_pos = _query_fts(conn, "chunks_fts_words", word_terms, lim, allowed_ids)
    tri_pos = _query_fts(conn, "chunks_fts", trigram_phrases, lim, allowed_ids)

    fts_pos: dict[int, float] = dict(word_pos)
    for cid, sc in tri_pos.items():
        if sc > fts_pos.get(cid, 0.0):
            fts_pos[cid] = sc

    short_matched: dict[str, set[int]] = {}
    short_only_pos = (
        _score_terms_idf(
            conn,
            short_terms,
            since_str=since_str,
            allowed_ids=allowed_ids,
            allow_nfkc_fallback=not fts_pos,
            weight=SHORT_TERM_WEIGHT,
            matched_by_term=short_matched,
        )
        if short_terms
        else {}
    )
    lit_pos = (
        _score_literal_terms_normalized(
            conn,
            literal_terms,
            lim=lim,
            since_str=since_str,
            allowed_ids=allowed_ids,
            short_matched=short_matched,
        )
        if literal_terms
        else {}
    )
    is_fallback = not short_terms and not fts_pos and not lit_pos
    fallback_terms = list(dict.fromkeys(folded))[:5] if is_fallback else []
    fallback_pos = (
        _score_terms_idf(
            conn,
            fallback_terms,
            since_str=since_str,
            allowed_ids=allowed_ids,
            allow_nfkc_fallback=True,
            weight=1.0,
        )
        if fallback_terms
        else {}
    )
    short_pos: dict[int, float] = dict(short_only_pos)
    for extra in (lit_pos, fallback_pos):
        for cid, sc in extra.items():
            short_pos[cid] = short_pos.get(cid, 0.0) + sc

    combined = dict(fts_pos)
    for cid, sc in short_pos.items():
        combined[cid] = combined.get(cid, 0.0) + sc
    ranked = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))[:pool]
    if is_fallback and fallback_terms:
        n_units = max(1, len(fallback_terms))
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
    until: str | datetime.date | None = None,
    path_filter: str | None = None,
    tiers: Sequence[str] | None = None,
    max_per_file: int | None = None,
    recency: bool = True,
    recency_today: datetime.date | None = None,
    recency_half_life_days: float | None = None,
    tier_boost: bool = True,
    explain: bool = False,
    cfg: config.AppConfig | None = None,
    spec: config.ModelSpec | None = None,
    query_emb: "np.ndarray | None" = None,
    embed_fn: Callable[[Sequence[str]], list["np.ndarray"]] | None = None,
    _schema_checked: bool = False,
) -> list[dict]:
    if max_per_file is not None and max_per_file <= 0:
        raise ValueError(f"max_per_file must be >= 1, got {max_per_file}")
    if path_filter is not None and not isinstance(path_filter, str):
        raise ValueError("path_filter must be a string")
    since_str = _norm_date(since)
    until_str = _norm_date(until)
    tier_set = _norm_tiers(tiers)
    if not query or not query.strip() or limit <= 0:
        return []
    path_sub = _fold(path_filter.strip()) if (path_filter and path_filter.strip()) else None
    sp = spec if spec is not None else (cfg.model_spec if cfg is not None else config.active_model_spec())
    ref_today = datetime.date.today() if recency_today is None else recency_today
    hl_days = (
        float(recency_half_life_days)
        if recency_half_life_days is not None
        else (cfg.recency_half_life_days if cfg is not None else config.DEFAULT_RECENCY_HALF_LIFE_DAYS)
    )

    pending_cache: tuple[str, "np.ndarray"] | None = None
    out: list[dict] = []
    with db.read_snapshot(conn):
        if not _schema_checked:
            db.require_current_schema(conn, spec=sp, check_model=not fts_only)

        if since_str and until_str and since_str > until_str:
            return []

        allowed_ids = None
        if since_str or until_str or path_sub or tier_set:
            clauses: list[str] = []
            params: list = []
            if since_str:
                clauses.append("doc_date != '' AND doc_date >= ?")
                params.append(since_str)
            if until_str:
                clauses.append("doc_date != '' AND doc_date <= ?")
                params.append(until_str)
            if tier_set:
                ph = ",".join("?" for _ in tier_set)
                clauses.append(f"tier IN ({ph})")
                params.extend(sorted(tier_set))
            sql = "SELECT id, path FROM chunks" + (f" WHERE {' AND '.join(clauses)}" if clauses else "")
            allowed_ids = {
                int(c) for c, p in conn.execute(sql, params) if (not path_sub or path_sub in _fold(p))
            }
        if (allowed_ids is not None and not allowed_ids) or (allowed_ids is None and conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is None):
            return []

        qemb = None
        if not fts_only:
            if query_emb is not None:
                from . import embeddings

                qemb = embeddings.normalize_vector(query_emb)
            else:
                qemb, hit = db.get_cached_query_embedding(conn, query, spec=sp, cfg=cfg, embed_fn=embed_fn, persist=False)
                if not hit:
                    pending_cache = (query, qemb)

        def _rank_with_pool(cur_pool: int) -> tuple[list[dict], bool]:
            fts_rows, n_units = _lexical_search(conn, query, cur_pool, since_str=since_str, allowed_ids=allowed_ids)
            vec_rows = [] if (fts_only or qemb is None) else _vec_search(conn, qemb, cur_pool, since_str=since_str, allowed_ids=allowed_ids)
            saturated = len(fts_rows) >= cur_pool or len(vec_rows) >= cur_pool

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

            ranked_out: list[dict] = []
            if scores:
                cand_ids = list(scores.keys())
                by_id: dict[int, tuple[str, str, str, str | None, int, int, str, str]] = {}
                for i in range(0, len(cand_ids), 500):
                    batch = cand_ids[i : i + 500]
                    for c, p, h, hp, dd, sl, el, tr, tx in conn.execute(
                        f"SELECT id, path, heading, heading_path, doc_date, start_line, end_line, tier, text "
                        f"FROM chunks WHERE id IN ({','.join('?' for _ in batch)})",
                        batch,
                    ):
                        sl_i = int(sl)
                        el_i = int(el) if el and int(el) >= sl_i else sl_i
                        by_id[int(c)] = (p, h, hp or h, dd or None, sl_i, el_i, tr or "other", tx)

                boosted: list[tuple[int, float, float, float, float]] = []
                for cid, raw_rrf in scores.items():
                    if (r := by_id.get(cid)) is None:
                        continue
                    t_b = TIER_BOOSTS.get(r[6], 1.0) if tier_boost else 1.0
                    r_b = _recency_multiplier(r[6], r[3], ref_today=ref_today, half_life_days=hl_days) if recency else 1.0
                    boosted.append((cid, raw_rrf * t_b * r_b, raw_rrf, t_b, r_b))

                boosted.sort(key=lambda it: (-it[1], it[0]))
                per_file_counts: dict[str, int] = {}
                for cid, final_sc, raw_rrf, t_b, r_b in boosted:
                    r = by_id[cid]
                    if max_per_file is not None:
                        cnt = per_file_counts.get(r[0], 0)
                        if cnt >= max_per_file:
                            continue
                        per_file_counts[r[0]] = cnt + 1
                    row: dict = {
                        "path": r[0],
                        "heading": r[1],
                        "heading_path": r[2],
                        "doc_date": r[3],
                        "start_line": r[4],
                        "end_line": r[5],
                        "tier": r[6],
                        "citation": chunking.format_citation(r[0], r[4], r[5]),
                        "text": r[7],
                        "score": final_sc,
                    }
                    if explain:
                        row["explain"] = {
                            "fts": round(fts_rrf_map.get(cid, 0.0), 6),
                            "vec": round(vec_rrf_map.get(cid, 0.0), 6),
                            "raw_rrf": round(raw_rrf, 6),
                            "rrf": round(raw_rrf, 6),
                            "score": round(final_sc, 6),
                            "tier": r[6],
                            "tier_boost": round(t_b, 4),
                            "recency_boost": round(r_b, 4),
                            "fts_weight": round(fts_w, 4),
                            "fts_bm25": round(fts_bm_map.get(cid, 0.0), 4),
                            "fts_short_idf": round(fts_idf_map.get(cid, 0.0), 4),
                            "fts_rank": fts_rank_map.get(cid),
                            "vec_sim": round(vec_sim_map[cid], 4) if cid in vec_sim_map else None,
                            "vec_rank": vec_rank_map.get(cid),
                        }
                    ranked_out.append(row)
                    if len(ranked_out) >= limit:
                        break
            return ranked_out, saturated

        pool = max(limit * 10, 60)
        out, saturated = _rank_with_pool(pool)
        if max_per_file is not None and len(out) < limit and saturated:
            total_cands = (
                len(allowed_ids)
                if allowed_ids is not None
                else int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            )
            if total_cands > pool:
                out, _ = _rank_with_pool(total_cands)

    if pending_cache is not None and not conn.in_transaction:
        db.store_cached_query_embedding(conn, pending_cache[0], pending_cache[1], spec=sp)
    return out
