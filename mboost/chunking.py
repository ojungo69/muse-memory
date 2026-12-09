"""Read-only memory file discovery, date extraction, and Markdown chunking."""
from __future__ import annotations

import datetime
import os
import re
from pathlib import Path
from typing import Sequence

from . import config

HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*)$")
FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
DATE_ISO_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
DATE_JA_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
DAILY_FILE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})\.md$")
_SLUG_BEFORE_RE, _SLUG_AFTER_RE = re.compile(r"[A-Za-z0-9_/-]"), re.compile(r"\.[A-Za-z]|[-_][A-Za-z0-9]")

OPEN_MARKER_RE = re.compile(
    r"^\s*(?:(?:[-*+]|\d+[.)]|#+)\s+)?(?:\[\s*\]\s+)?(?:\*{1,3}|_{1,3})?⏳\s*OPEN(?:\b|_{1,3}(?![A-Za-z0-9_]))"
)
DONE_MARKER_RE = re.compile(r"✅|✔\s*DONE|\bDONE\b")
_FM_KV_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*)\s*:\s*(.*)$")
_FM_MD_RE = re.compile(
    r"^\s*(?:(?:[-*+]|\d+[.)])\s+(?:\[(?:\s*|[xX])\]\s+|(?:\*{1,3}|_{1,3})?⏳\s*OPEN(?:\b|_{1,3}(?![A-Za-z0-9_])))"
    r"|(?:#+\s+)?(?:\[(?:\s*|[xX])\]\s+)?(?:\*{1,3}|_{1,3})?⏳\s*OPEN(?:\b|_{1,3}(?![A-Za-z0-9_]))|\[[ xX]\]\s+)"
)
_FM_TIERS = (
    ("date",),
    ("updated", "updated_at", "last_updated", "lastmod", "modified", "modified_at"),
    ("created", "created_at"),
)
_FM_KEYS = frozenset(k for tier in _FM_TIERS for k in tier)
_TASK_HEADING_RES = (
    re.compile(r"^\[(?:\s*|[xX])\]\s+"),
    re.compile(r"(?<![A-Za-z0-9_])(?:\*{1,3}|_{1,3})?⏳\s*OPEN(?:\*{1,3}|_{1,3})?(?![A-Za-z0-9_])"),
    re.compile(r"✅|☑\ufe0f?|✔\s*DONE|(?<![A-Za-z0-9_])(?:(?:\*{1,3})DONE(?:\*{1,3})|(?:_{1,3})DONE(?:_{1,3})|DONE)(?![A-Za-z0-9_])"),
)


def _safe_date(y: str, m: str, d: str) -> datetime.date | None:
    try:
        return datetime.date(int(y), int(m), int(d))
    except ValueError:
        return None


def parse_dates(text: str, *, exclude_slugs: bool = False) -> list[tuple[datetime.date, int]]:
    iso = [(d, m.start(), m.end()) for m in DATE_ISO_RE.finditer(text) if (d := _safe_date(m.group(1), m.group(2), m.group(3)))]
    out: list[tuple[datetime.date, int]] = []
    if exclude_slugs:
        groups: list[list[tuple[datetime.date, int, int]]] = []
        for it in iso:
            (groups[-1].append(it) if (groups and groups[-1][-1][2] + 1 == it[1] and text[it[1] - 1] == "-") else groups.append([it]))
        for g in groups:
            bef = text[g[0][1] - 1] if g[0][1] > 0 else " "
            aft = text[g[-1][2] : g[-1][2] + 3] if g[-1][2] < len(text) else ""
            if not (_SLUG_BEFORE_RE.match(bef) or _SLUG_AFTER_RE.match(aft)):
                out.extend((d, s) for d, s, _ in g)
    else:
        out.extend((d, s) for d, s, _ in iso)
    out.extend((d, m.start()) for m in DATE_JA_RE.finditer(text) if (d := _safe_date(m.group(1), m.group(2), m.group(3))))
    return out


def extract_path_date(path: Path | str) -> str | None:
    name = Path(path).name
    if m := DAILY_FILE_RE.match(name):
        return d.isoformat() if (d := _safe_date(m.group(1), m.group(2), m.group(3))) else None
    dates = [d for d, _ in parse_dates(Path(name).stem)]
    return max(dates).isoformat() if dates else None


def extract_heading_date(heading_path: str | Sequence[str]) -> str | None:
    if not heading_path or heading_path == "(no heading)":
        return None
    for seg in reversed(heading_path.split(" > ") if isinstance(heading_path, str) else heading_path):
        if seg and seg != "(no heading)" and (dates := [d for d, _ in parse_dates(seg, exclude_slugs=True)]):
            return max(dates).isoformat()
    return None


def extract_chunk_date(
    path: Path | str,
    heading_path: str,
    text: str,
    *,
    doc_date_fallback: str | None = None,
    heading_titles: Sequence[str] | None = None,
) -> str | None:
    return (
        extract_path_date(path)
        or extract_heading_date(heading_titles if heading_titles is not None else heading_path)
        or (max(d for d, _ in b).isoformat() if (b := parse_dates(text, exclude_slugs=True)) else None)
        or doc_date_fallback
        or None
    )


def format_chunk_meta(rel_path: str, heading_path: str = "", doc_date: str | None = None) -> str:
    parts = [p for p in ((rel_path or "").strip(),) if p]
    if (hp := (heading_path or "").strip()) and hp != "(no heading)":
        parts.append(hp)
    if dd := (doc_date or "").strip():
        parts.append(dd)
    return "[" + " | ".join(parts) + "]" if parts else ""


def _cap_mid(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    if n <= 5:
        return s[:n] if n <= 1 else s[: n - 1] + "…"
    h = (n - 3) // 2
    return f"{s[:h].rstrip()} … {s[-(n - 3 - h):].lstrip()}"


def format_indexed_text(meta: str, text: str, *, max_meta_chars: int = config.MAX_EMBED_META_CHARS) -> str:
    if not meta:
        return text
    if max_meta_chars > 0 and len(meta) > max_meta_chars:
        if meta.startswith("[") and meta.endswith("]") and max_meta_chars >= 4:
            parts = meta[1:-1].split(" | ")
            if len(parts) >= 2:
                has_d = len(parts) >= 3 and bool(DATE_ISO_RE.fullmatch(parts[-1]))
                dp, hp = (parts[-1], " | ".join(parts[1:-1])) if has_d else ("", " | ".join(parts[1:]))
                pp = _cap_mid(parts[0], max(16, (max_meta_chars - 2 - (3 if hp else 0) - (3 + len(dp) if dp else 0)) // 3))
                rem = max_meta_chars - 2 - len(pp) - (3 + len(dp) if dp else 0)
                cand = "[" + " | ".join([pp] + ([_cap_mid(hp, rem - 3)] if hp and rem > 6 else []) + ([dp] if dp else [])) + "]"
                meta = cand if len(cand) <= max_meta_chars else ("[" + _cap_mid(meta[1:-1], max_meta_chars - 2) + "]")
            else:
                meta = "[" + _cap_mid(meta[1:-1], max_meta_chars - 2) + "]"
        else:
            meta = _cap_mid(meta, max_meta_chars)
    return f"{meta}\n{text}"


def match_fence_opener(line: str) -> tuple[str, int] | None:
    m = FENCE_RE.match(line)
    return None if (not m or (m.group(2)[0] == "`" and "`" in m.group(3))) else (m.group(2)[0], len(m.group(2)))


def is_fence_closer(line: str, fence_char: str, fence_len: int) -> bool:
    m = FENCE_RE.match(line)
    return bool(m and m.group(2)[0] == fence_char and len(m.group(2)) >= fence_len and not m.group(3).strip())


def _parse_yaml_frontmatter(block: Sequence[str]) -> dict[str, object] | None:
    if not block:
        return None
    norm = [r.rstrip("\r\n") for r in block]
    try:
        import yaml
    except ImportError:  # pragma: no cover
        yaml = None
    if yaml is not None:
        loader = yaml.SafeLoader("\n".join(norm))
        try:
            node = loader.get_single_node()
            if not isinstance(node, yaml.MappingNode):
                return None
            exempt, seen, stack = set(), set(), [node]
            while stack:
                n = stack.pop()
                if id(n) in seen:
                    continue
                seen.add(id(n))
                if isinstance(n, yaml.ScalarNode) and n.style in ("|", ">", '"', "'"):
                    exempt.update(range(n.start_mark.line + 1, n.end_mark.line + (0 if n.end_mark.column == 0 else 1)))
                elif isinstance(n, yaml.MappingNode):
                    stack.extend(v for _, v in n.value)
                elif isinstance(n, yaml.SequenceNode):
                    stack.extend(n.value)
            if any(i not in exempt and _FM_MD_RE.match(r) for i, r in enumerate(norm)):
                return None
            data = loader.construct_document(node)
        except (yaml.YAMLError, ValueError, OverflowError):
            return None
        finally:
            loader.dispose()
        return data if (isinstance(data, dict) and data and all(isinstance(k, str) and k.strip() for k in data)) else None
    if any(_FM_MD_RE.match(r) for r in norm):
        return None
    parsed = {m.group(1): re.split(r"(?:^|\s)#", m.group(2), maxsplit=1)[0].strip() for r in norm if (m := _FM_KV_RE.match(r))}
    return parsed if parsed and all((not r.strip() or r.strip().startswith("#") or r[0] in " \t-" or _FM_KV_RE.match(r)) for r in norm) else None


def _find_frontmatter(lines: Sequence[str]) -> tuple[int, dict[str, object] | None]:
    if not lines or lines[0].rstrip() != "---":
        return 0, None
    for idx in range(1, len(lines)):
        if lines[idx].rstrip() == "---":
            parsed = _parse_yaml_frontmatter(lines[1:idx])
            return (idx + 1, parsed) if parsed is not None else (0, None)
    return 0, None


def frontmatter_end_line(lines: Sequence[str]) -> int:
    return _find_frontmatter(lines)[0]


def extract_frontmatter_date(lines: Sequence[str]) -> str | None:
    fm_end, data = _find_frontmatter(lines)
    if fm_end <= 2 or not data:
        return None
    found: dict[str, list[datetime.date]] = {}
    for rk, val in data.items():
        if (key := rk.strip().lower()) not in _FM_KEYS:
            continue
        if isinstance(val, (datetime.datetime, datetime.date)):
            found.setdefault(key, []).append(val.date() if isinstance(val, datetime.datetime) else val)
        elif isinstance(val, str):
            found.setdefault(key, []).extend(d for d, _ in parse_dates(val, exclude_slugs=True))
    return next((max(ds).isoformat() for tier in _FM_TIERS if (ds := [d for k in tier for d in found.get(k, ())])), None)


def target_files(
    cfg: config.AppConfig | None = None,
    *,
    memory_file: Path | None = None,
    memory_dir: Path | None = None,
    excluded_dirs: set[str] | frozenset[str] | None = None,
) -> list[Path]:
    """Return sorted Markdown files in the configured corpus (strictly read-only)."""
    if cfg is None and memory_file is None and memory_dir is None:
        cfg = config.load_config()
    mfile = memory_file if memory_file is not None else (cfg.memory_file if cfg is not None else None)
    mdir = memory_dir if memory_dir is not None else (cfg.memory_dir if cfg is not None else None)
    excl = excluded_dirs if excluded_dirs is not None else (cfg.excluded_dirs if cfg is not None else config.DEFAULT_EXCLUDED_DIRS)

    files: list[Path] = []
    seen: set[Path] = set()
    if mfile is not None and mfile.is_file():
        files.append(mfile)
        seen.add(mfile.resolve())
    if mdir is None or not mdir.is_dir():
        return files

    found, stack = [], [(mdir, True)]
    while stack:
        cur, is_root = stack.pop()
        try:
            it = os.scandir(cur)
        except (FileNotFoundError, NotADirectoryError):
            continue
        with it:
            for e in it:
                if is_root and e.name in excl:
                    continue
                try:
                    sub = e.is_dir(follow_symlinks=False)
                except (FileNotFoundError, NotADirectoryError):
                    continue
                if sub:
                    stack.append((Path(e.path), False))
                elif e.name.lower().endswith(".md"):
                    fp = Path(e.path)
                    if fp.is_file():
                        res = fp.resolve()
                        if res not in seen:
                            seen.add(res)
                            found.append(fp)
    return files + sorted(found)


def rel_display(p: Path, root: Path | None = None) -> str:
    """Format a file path relative to the corpus root using POSIX slashes."""
    if root is None:
        return p.as_posix()
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        try:
            return p.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return p.as_posix()


def read_note_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return (text[1:] if text.startswith("\ufeff") else text).splitlines()


def _is_task_heading(line: str) -> bool:
    if not (m := HEADING_RE.match(line)) or not (rem := m.group(2).strip()):
        return False
    marked = False
    for rx in _TASK_HEADING_RES:
        if rx.search(rem):
            marked, rem = True, rx.sub(" ", rem)
    return marked and bool(re.sub(r"[\W_]+", "", rem))


_LINE_SPLIT_TIERS = (
    ("。", ". ", "! ", "? ", "！", "？"),
    ("; ", "、", ", "),
    (" ",),
)


def _split_long_line(line: str, max_chars: int) -> list[str]:
    pieces, pos, n, min_cut = [], 0, len(line), int(max_chars * 0.75)
    while pos < n:
        end = min(n, pos + max_chars)
        if end < n:
            window = line[pos + min_cut : end]
            for seps in _LINE_SPLIT_TIERS:
                if (cut := max(window.rfind(s) for s in seps)) != -1:
                    end = pos + min_cut + cut + 1
                    break
        if piece := line[pos:end].strip():
            pieces.append(piece)
        pos = end
    return pieces


def chunk_file(path: Path, max_chunk_chars: int = config.DEFAULT_MAX_CHUNK_CHARS) -> list[dict]:
    lines = read_note_lines(path)
    fm_end = frontmatter_end_line(lines)
    fm_date = extract_frontmatter_date(lines[:fm_end]) if fm_end else None

    sections: list[tuple[str, str, tuple[str, ...], int, list[str], bool]] = []
    h, hp, h_titles, stack, start, buf, has_h, in_f, fc, fl = "(no heading)", "", (), [], 1, [], False, False, "", 0
    for i, line in enumerate(lines, start=1):
        if i > fm_end and not in_f and (opened := match_fence_opener(line)):
            in_f, (fc, fl) = True, opened
            buf.append(line)
        elif i > fm_end and in_f:
            if is_fence_closer(line, fc, fl):
                in_f = False
            buf.append(line)
        elif i > fm_end and (m := HEADING_RE.match(line)):
            if buf:
                sections.append((h, hp, h_titles, start, buf, has_h))
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            h, h_titles, start, buf, has_h = title, tuple(t for _, t in stack), i, [line], True
            hp = " > ".join(h_titles)
        else:
            buf.append(line)
    if buf:
        sections.append((h, hp, h_titles, start, buf, has_h))

    chunks: list[dict] = []
    for sh, shp, stitles, sstart, slines, shas in sections:
        nb = [ln for ln in slines if ln.strip()]
        keep_h = shas and _is_task_heading(slines[0])
        if not nb or (shas and len(nb) == 1 and not keep_h):
            continue
        in_fm = fm_end > 0 and sstart <= fm_end

        def _emit(lno: int | None, txt: str, dtxt: str, fb: str | None) -> None:
            if not txt.strip():
                return
            if not keep_h and shas and lno == sstart and len(non_b := [ln for ln in txt.splitlines() if ln.strip()]) == 1 and HEADING_RE.match(non_b[0]):
                return
            chunks.append({
                "heading": sh,
                "heading_path": shp,
                "start_line": lno,
                "text": txt,
                "doc_date": extract_chunk_date(path, shp, dtxt, doc_date_fallback=fb, heading_titles=stitles),
            })

        units: list[tuple[int, str, str, str | None, bool]] = []
        p_lines, p_start = [], None
        for off, ln in enumerate(slines + [""]):
            if ln.strip():
                p_start = sstart + off if p_start is None else p_start
                p_lines.append(ln)
            elif p_lines and p_start is not None:
                pt = "\n".join(p_lines)
                if len(pt) <= max_chunk_chars:
                    units.append((p_start, pt, "\n".join(x for o, x in enumerate(p_lines) if p_start + o > fm_end) if in_fm else pt, fm_date, False))
                else:
                    for o, x in enumerate(p_lines):
                        lno, ld = p_start + o, ("" if (in_fm and p_start + o <= fm_end) else x)
                        if len(x) <= max_chunk_chars:
                            units.append((lno, x, ld, fm_date, False))
                        else:
                            lfb = max((d for d, _ in parse_dates(ld, exclude_slugs=True)), default=None)
                            lfb_s = lfb.isoformat() if lfb else fm_date
                            units.extend((lno, pc, "" if (in_fm and lno <= fm_end) else pc, lfb_s, True) for pc in _split_long_line(x, max_chunk_chars))
                p_lines, p_start = [], None

        ct, cd, cl, cfb = "", "", None, fm_date
        for lno, txt, dtxt, fb, solo in units:
            if solo or (ct and len(ct) + len(txt) + 1 > max_chunk_chars):
                _emit(cl, ct, cd, cfb)
                ct, cd, cl, cfb = "", "", None, fm_date
            if solo:
                _emit(lno, txt, dtxt, fb)
            else:
                cl, ct, cfb = (lno if cl is None else cl), (f"{ct}\n{txt}" if ct else txt), fb
                if dtxt:
                    cd = f"{cd}\n{dtxt}" if cd else dtxt
        _emit(cl, ct, cd, cfb)
    return chunks
