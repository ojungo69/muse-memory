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
_FM_FRESHNESS_TIERS = (
    ("updated", "updated_at", "last_updated", "lastmod", "modified", "modified_at"),
    ("date",),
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


def memory_dir_rel(cfg: config.AppConfig | None, *, root: Path | None = None) -> str | None:
    """Return the configured memory_dir path normalized relative to corpus root ('' when equal to root)."""
    if cfg is None or cfg.memory_dir is None:
        return None
    base = root if root is not None else cfg.root
    md_real = Path(os.path.realpath(cfg.memory_dir))
    base_real = Path(os.path.realpath(base))
    if md_real.is_relative_to(base_real):
        rel = md_real.relative_to(base_real).as_posix()
        return "" if rel == "." else rel
    return rel_display(cfg.memory_dir, root=base)


def classify_tier(
    rel_path: str,
    *,
    memory_file_rel: str | None = None,
    memory_dir_rel: str | None = None,
) -> str:
    """Classify a corpus-relative POSIX path into a Muse memory tier."""
    norm = rel_path.replace("\\", "/").strip()
    while norm.startswith("./"):
        norm = norm[2:]
    if memory_file_rel:
        mf = memory_file_rel.replace("\\", "/").strip()
        while mf.startswith("./"):
            mf = mf[2:]
        if norm == mf:
            return "evergreen"
    if norm == "MEMORY.md":
        return "evergreen"
    parts = [p for p in norm.split("/") if p]
    if memory_dir_rel is None:
        dir_parts = ["memory"]
    else:
        md = memory_dir_rel.replace("\\", "/").strip().strip("/")
        dir_parts = [p for p in md.split("/") if p and p != "."]
    if dir_parts and len(parts) > len(dir_parts) and parts[: len(dir_parts)] == dir_parts:
        sub = parts[len(dir_parts) :]
    else:
        sub = parts
    if len(sub) >= 2 and sub[0] == "bank":
        return "bank"
    if len(sub) >= 2 and sub[0] in ("people", "groups", "projects"):
        return "entity"
    if parts and DAILY_FILE_RE.match(parts[-1]):
        return "daily"
    return "other"


def format_citation(path: str, start_line: int, end_line: int | None = None) -> str:
    """Format a Muse-compatible line citation (`path#Lstart` or `path#Lstart-Lend`)."""
    if end_line is None or end_line <= start_line:
        return f"{path}#L{start_line}"
    return f"{path}#L{start_line}-L{end_line}"


def _norm_str_list(val: object) -> list[str]:
    items: list[str] = []
    if isinstance(val, str):
        raw_items = [x.strip() for x in val.split(",")] if "," in val else [val.strip()]
    elif isinstance(val, (list, tuple)):
        raw_items = [str(x).strip() for x in val if isinstance(x, (str, int, float)) and not isinstance(x, bool)]
    else:
        raw_items = []
    seen: set[str] = set()
    for it in raw_items:
        if it and it not in seen:
            seen.add(it)
            items.append(it)
    return items


def format_frontmatter_summary(fm_meta: dict[str, object] | None) -> str:
    if not fm_meta:
        return ""
    parts: list[str] = []
    if title := fm_meta.get("title"):
        parts.append(f"title: {title}")
    if aliases := fm_meta.get("aliases"):
        if isinstance(aliases, list) and aliases:
            parts.append("aliases: " + ", ".join(str(a) for a in aliases))
    if role := fm_meta.get("role"):
        parts.append(f"role: {role}")
    if tags := fm_meta.get("tags"):
        if isinstance(tags, list) and tags:
            parts.append("tags: " + ", ".join(str(t) for t in tags))
    if summary := fm_meta.get("summary"):
        parts.append(f"summary: {summary}")
    return " | ".join(parts)


def format_chunk_meta(
    rel_path: str,
    heading_path: str = "",
    doc_date: str | None = None,
    *,
    fm_meta: dict[str, object] | None = None,
) -> str:
    parts = [p for p in ((rel_path or "").strip(),) if p]
    if (hp := (heading_path or "").strip()) and hp != "(no heading)":
        parts.append(hp)
    if fm_s := format_frontmatter_summary(fm_meta):
        parts.append(fm_s)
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


def extract_frontmatter_date(lines: Sequence[str], *, prefer_updated: bool = False) -> str | None:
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
    tiers = _FM_FRESHNESS_TIERS if prefer_updated else _FM_TIERS
    return next((max(ds).isoformat() for tier in tiers if (ds := [d for k in tier for d in found.get(k, ())])), None)


def extract_frontmatter_meta(lines: Sequence[str]) -> dict[str, object]:
    """Extract structured searchable metadata (title, summary, role, aliases, tags) from YAML frontmatter."""
    fm_end, data = _find_frontmatter(lines)
    if fm_end <= 2 or not data:
        return {}
    lowered = {str(k).strip().lower(): v for k, v in data.items() if isinstance(k, str)}
    out: dict[str, object] = {}
    if isinstance(title_v := lowered.get("title"), str) and (ts := " ".join(title_v.split())):
        out["title"] = ts
    for key in ("summary", "description"):
        val = lowered.get(key)
        if isinstance(val, str) and (s := " ".join(val.split())):
            out["summary"] = s
            break
    if isinstance(role_v := lowered.get("role"), str) and (rs := " ".join(role_v.split())):
        out["role"] = rs
    aliases: list[str] = []
    for key in ("aliases", "alias", "aka"):
        for a in _norm_str_list(lowered.get(key)):
            if a not in aliases:
                aliases.append(a)
    if aliases:
        out["aliases"] = aliases
    tags: list[str] = []
    for key in ("tags", "tag"):
        for t in _norm_str_list(lowered.get(key)):
            if t not in tags:
                tags.append(t)
    if tags:
        out["tags"] = tags
    return out


def _is_escaping_default_anchor(anchor: Path, root: Path | None) -> bool:
    """Return True if a symlink inside `root` points outside `root`'s real path."""
    if root is None or not anchor.is_symlink():
        return False
    root_real = Path(os.path.realpath(root))
    parent_real = Path(os.path.realpath(anchor.parent))
    if not (parent_real == root_real or parent_real.is_relative_to(root_real)):
        return False
    target_real = Path(os.path.realpath(anchor))
    return not (target_real == root_real or target_real.is_relative_to(root_real))


def target_files(
    cfg: config.AppConfig | None = None,
    *,
    memory_file: Path | None = None,
    memory_dir: Path | None = None,
    excluded_dirs: set[str] | frozenset[str] | None = None,
) -> list[Path]:
    """Return sorted Markdown files in the configured corpus (strictly read-only, no symlink escape)."""
    if cfg is None and memory_file is None and memory_dir is None:
        cfg = config.load_config()
    mfile = memory_file if memory_file is not None else (cfg.memory_file if cfg is not None else None)
    mdir = memory_dir if memory_dir is not None else (cfg.memory_dir if cfg is not None else None)
    excl = excluded_dirs if excluded_dirs is not None else (cfg.excluded_dirs if cfg is not None else config.DEFAULT_EXCLUDED_DIRS)
    root = cfg.root if cfg is not None else None

    files: list[Path] = []
    seen: set[Path] = set()
    if mfile is not None and not _is_escaping_default_anchor(mfile, root) and mfile.is_file():
        files.append(mfile)
        seen.add(mfile.resolve())
    if mdir is None or _is_escaping_default_anchor(mdir, root) or not mdir.is_dir():
        return files

    mdir_real = Path(os.path.realpath(mdir))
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
                    try:
                        is_link = e.is_symlink()
                    except OSError:
                        continue
                    if is_link:
                        target_real = Path(os.path.realpath(fp))
                        if not target_real.is_relative_to(mdir_real):
                            continue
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
    fm_meta = extract_frontmatter_meta(lines[:fm_end]) if fm_end else {}

    sections: list[tuple[str, str, tuple[str, ...], int, list[str], bool]] = []
    h, hp, h_titles, stack, start, buf, has_h, in_f, fc, fl = (
        "(no heading)", "", (), [], fm_end + 1, [], False, False, "", 0
    )
    for i, line in enumerate(lines, start=1):
        if i <= fm_end:
            continue
        if not in_f and (opened := match_fence_opener(line)):
            in_f, (fc, fl) = True, opened
            buf.append(line)
        elif in_f:
            if is_fence_closer(line, fc, fl):
                in_f = False
            buf.append(line)
        elif m := HEADING_RE.match(line):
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

        def _emit(lno: int | None, end_lno: int | None, txt: str, dtxt: str, fb: str | None) -> None:
            if not txt.strip():
                return
            if not keep_h and shas and lno == sstart and len(non_b := [ln for ln in txt.splitlines() if ln.strip()]) == 1 and HEADING_RE.match(non_b[0]):
                return
            chunks.append({
                "heading": sh,
                "heading_path": shp,
                "start_line": lno,
                "end_line": end_lno if end_lno is not None else lno,
                "text": txt,
                "doc_date": extract_chunk_date(path, shp, dtxt, doc_date_fallback=fb, heading_titles=stitles),
                "fm_meta": fm_meta,
            })

        units: list[tuple[int, int, str, str, str | None, bool]] = []
        p_lines, p_start = [], None
        for off, ln in enumerate(slines + [""]):
            if ln.strip():
                p_start = sstart + off if p_start is None else p_start
                p_lines.append(ln)
            elif p_lines and p_start is not None:
                p_end = p_start + len(p_lines) - 1
                pt = "\n".join(p_lines)
                if len(pt) <= max_chunk_chars:
                    units.append((p_start, p_end, pt, pt, fm_date, False))
                else:
                    for o, x in enumerate(p_lines):
                        lno, ld = p_start + o, x
                        if len(x) <= max_chunk_chars:
                            units.append((lno, lno, x, ld, fm_date, False))
                        else:
                            lfb = max((d for d, _ in parse_dates(ld, exclude_slugs=True)), default=None)
                            lfb_s = lfb.isoformat() if lfb else fm_date
                            units.extend((lno, lno, pc, pc, lfb_s, True) for pc in _split_long_line(x, max_chunk_chars))
                p_lines, p_start = [], None

        ct, cd, cl, ce, cfb = "", "", None, None, fm_date
        for lno, end_lno, txt, dtxt, fb, solo in units:
            if solo or (ct and len(ct) + len(txt) + 1 > max_chunk_chars):
                _emit(cl, ce, ct, cd, cfb)
                ct, cd, cl, ce, cfb = "", "", None, None, fm_date
            if solo:
                _emit(lno, end_lno, txt, dtxt, fb)
            else:
                cl = lno if cl is None else cl
                ce = end_lno
                ct, cfb = (f"{ct}\n{txt}" if ct else txt), fb
                if dtxt:
                    cd = f"{cd}\n{dtxt}" if cd else dtxt
        _emit(cl, ce, ct, cd, cfb)

    if not chunks and fm_end > 0 and (fm_s := format_frontmatter_summary(fm_meta)):
        title = str(fm_meta.get("title") or "(frontmatter)")
        chunks.append({
            "heading": title,
            "heading_path": title if title != "(frontmatter)" else "",
            "start_line": 1,
            "end_line": fm_end,
            "text": fm_s,
            "doc_date": extract_path_date(path) or fm_date,
            "fm_meta": fm_meta,
        })
    return chunks
