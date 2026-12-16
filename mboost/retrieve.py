"""Safe, strictly read-only citation and section retrieval (`mboost get`)."""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

from . import chunking, config

_HASH_LINE_RE = re.compile(r"^L(\d+)(?:-L?(\d+))?$", re.IGNORECASE)
_COLON_LINE_RE = re.compile(r":(\d+)(?:-(\d+))?$")


def parse_target(target: str) -> tuple[str, int | None, int | None]:
    """Parse `path`, `path#L10`, `path#L10-L25`, `path:10`, or `path:10-25`."""
    raw = (target or "").strip()
    if not raw:
        raise ValueError("Target path cannot be empty")

    if "#" in raw:
        path_part, frag = raw.rsplit("#", 1)
        m = _HASH_LINE_RE.match(frag.strip())
        if not m:
            raise ValueError(f"Invalid line anchor in target: {raw!r} (expected #L<n> or #L<start>-L<end>)")
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) is not None else start
        if start < 1 or end < start:
            raise ValueError(f"Invalid line range in target: {raw!r}")
        if not path_part.strip():
            raise ValueError(f"Missing file path in target: {raw!r}")
        return path_part.strip(), start, end

    if m := _COLON_LINE_RE.search(raw):
        path_part = raw[: m.start()]
        # Avoid confusing a single-letter Windows drive prefix (e.g. C:10) with a path.
        if path_part and not (len(path_part) == 1 and path_part.isalpha()):
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) is not None else start
            if start < 1 or end < start:
                raise ValueError(f"Invalid line range in target: {raw!r}")
            return path_part.strip(), start, end

    return raw, None, None


def _read_lines_nofollow(path: Path) -> list[str]:
    """Open a regular file without following a replaced final symlink component."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if getattr(exc, "errno", None) in (getattr(os, "ELOOP", -1),):
            raise ValueError(f"Refusing to follow symlink while reading: {path.name}") from exc
        raise
    with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    return (text[1:] if text.startswith("\ufeff") else text).splitlines()


def resolve_corpus_file(path_str: str, cfg: config.AppConfig) -> tuple[Path, str]:
    """Resolve a target path strictly inside the configured read-only Markdown corpus."""
    cleaned = (path_str or "").strip()
    if not cleaned:
        raise ValueError("Target path cannot be empty")
    raw_p = Path(cleaned).expanduser()
    cand = raw_p if raw_p.is_absolute() else (cfg.root / raw_p)
    real = Path(os.path.realpath(cand))
    root_real = Path(os.path.realpath(cfg.root))
    allowed = False
    if (
        cfg.memory_file is not None
        and not chunking._is_escaping_default_anchor(cfg.memory_file, cfg.root)
        and real == Path(os.path.realpath(cfg.memory_file))
    ):
        allowed = True
    elif cfg.memory_dir is not None and not chunking._is_escaping_default_anchor(cfg.memory_dir, cfg.root):
        md_real = Path(os.path.realpath(cfg.memory_dir))
        if real.is_relative_to(md_real):
            rel_in_md = real.relative_to(md_real)
            in_excluded = len(rel_in_md.parts) >= 2 and rel_in_md.parts[0] in cfg.excluded_dirs
            if not in_excluded:
                for ex_name in cfg.excluded_dirs:
                    ex_dir = cfg.memory_dir / ex_name
                    if ex_dir.exists() and real.is_relative_to(Path(os.path.realpath(ex_dir))):
                        in_excluded = True
                        break
            if not in_excluded:
                allowed = True

    if not allowed:
        raise ValueError(f"Refusing to read path outside configured memory corpus: {cleaned}")
    if real.suffix.lower() != ".md":
        raise ValueError(f"Only Markdown (.md) corpus files can be read: {cleaned}")
    if not real.exists():
        raise FileNotFoundError(f"Memory file not found: {cleaned}")
    if not real.is_file():
        raise ValueError(f"Target path is not a regular file: {cleaned}")

    rel = chunking.rel_display(real, root=root_real)
    return real, rel


def _scan_headings(lines: Sequence[str], fm_end: int) -> list[tuple[int, int, str, str]]:
    """Return `(line_no_1based, level, title, heading_path)` for all ATX headings outside fences."""
    out: list[tuple[int, int, str, str]] = []
    stack: list[tuple[int, str]] = []
    in_f, fc, fl = False, "", 0
    for i, line in enumerate(lines, start=1):
        if i <= fm_end:
            continue
        if not in_f and (opened := chunking.match_fence_opener(line)):
            in_f, (fc, fl) = True, opened
            continue
        if in_f:
            if chunking.is_fence_closer(line, fc, fl):
                in_f = False
            continue
        if m := chunking.HEADING_RE.match(line):
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            out.append((i, level, title, " > ".join(t for _, t in stack)))
    return out


def _heading_at_line(headings: Sequence[tuple[int, int, str, str]], line_no: int) -> tuple[str, str]:
    best = ("(no heading)", "")
    for lno, _lvl, title, hp in headings:
        if lno <= line_no:
            best = (title, hp)
        else:
            break
    return best


def _section_bounds(
    headings: Sequence[tuple[int, int, str, str]],
    total_lines: int,
    fm_end: int,
    *,
    line_no: int | None = None,
    heading_query: str | None = None,
) -> tuple[int, int, str, str]:
    if heading_query is not None:
        q = heading_query.strip().casefold()
        if not q:
            raise ValueError("--heading cannot be empty")
        idx = None
        for i, (_lno, _lvl, title, hp) in enumerate(headings):
            if hp.casefold() == q or title.casefold() == q:
                idx = i
                break
        if idx is None:
            for i, (_lno, _lvl, title, hp) in enumerate(headings):
                if q in hp.casefold() or q in title.casefold():
                    idx = i
                    break
        if idx is None:
            raise ValueError(f"Heading not found: {heading_query!r}")
        start, lvl, title, hp = headings[idx]
        end = total_lines
        for nlno, nlvl, _, _ in headings[idx + 1 :]:
            if nlvl <= lvl:
                end = nlno - 1
                break
        return start, max(start, end), title, hp

    anchor = 1 if line_no is None else line_no
    idx = None
    for i, (lno, _lvl, _title, _hp) in enumerate(headings):
        if lno <= anchor:
            idx = i
        else:
            break
    if idx is None:
        if fm_end > 0 and (fm_end >= total_lines or anchor <= fm_end):
            return 1, fm_end, "(frontmatter)", ""
        start = min(total_lines, fm_end + 1) if total_lines else 1
        end = headings[0][0] - 1 if headings else total_lines
        return start, max(start, end), "(no heading)", ""
    start, lvl, title, hp = headings[idx]
    end = total_lines
    for nlno, nlvl, _, _ in headings[idx + 1 :]:
        if nlvl <= lvl:
            end = nlno - 1
            break
    return start, max(start, end), title, hp


def get_memory(
    target: str,
    *,
    cfg: config.AppConfig | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
    context: int = 0,
    section: bool = False,
    heading: str | None = None,
    max_chars: int = 24_000,
) -> dict:
    """Read a citation, line range, context window, or Markdown section from the corpus."""
    app_cfg = config.load_config() if cfg is None else cfg
    if context < 0:
        raise ValueError(f"context must be >= 0, got {context}")
    if max_chars <= 0:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")

    path_part, parsed_start, parsed_end = parse_target(target)
    eff_start = start_line if start_line is not None else parsed_start
    eff_end = end_line if end_line is not None else (parsed_end if start_line is None else start_line)
    if eff_start is None and eff_end is not None:
        eff_start = 1
    if eff_start is not None and eff_start < 1:
        raise ValueError(f"start_line must be >= 1, got {eff_start}")
    if eff_end is not None and eff_end < 1:
        raise ValueError(f"end_line must be >= 1, got {eff_end}")
    if eff_end is not None and eff_start is not None and eff_end < eff_start:
        raise ValueError(f"end_line ({eff_end}) cannot be less than start_line ({eff_start})")

    real, rel = resolve_corpus_file(path_part, app_cfg)
    lines = _read_lines_nofollow(real)
    total_lines = len(lines)
    fm_end = chunking.frontmatter_end_line(lines)
    fm_meta = chunking.extract_frontmatter_meta(lines[:fm_end]) if fm_end else {}
    headings = _scan_headings(lines, fm_end)

    real_root = Path(os.path.realpath(app_cfg.root))
    memory_file_rel = (
        chunking.rel_display(Path(os.path.realpath(app_cfg.memory_file)), root=real_root)
        if app_cfg.memory_file is not None and app_cfg.memory_file.exists()
        else None
    )
    mem_dir_rel = chunking.memory_dir_rel(app_cfg, root=real_root)
    tier = chunking.classify_tier(rel, memory_file_rel=memory_file_rel, memory_dir_rel=mem_dir_rel)

    if total_lines == 0:
        if eff_start is not None:
            raise IndexError(f"{rel} is empty (requested line {eff_start})")
        return {
            "path": rel,
            "citation": rel,
            "tier": tier,
            "heading": "(no heading)",
            "heading_path": "",
            "start_line": 0,
            "end_line": 0,
            "total_lines": 0,
            "truncated": False,
            "frontmatter": fm_meta,
            "text": "",
        }

    if heading is not None:
        s_line, e_line, h_title, h_path = _section_bounds(headings, total_lines, fm_end, heading_query=heading)
    elif section:
        anchor = eff_start if eff_start is not None else (min(total_lines, fm_end + 1) if fm_end < total_lines else 1)
        if anchor > total_lines:
            raise IndexError(f"{rel} has only {total_lines} lines (requested: {anchor})")
        s_line, e_line, h_title, h_path = _section_bounds(headings, total_lines, fm_end, line_no=anchor)
    elif eff_start is not None:
        if eff_start > total_lines:
            raise IndexError(f"{rel} has only {total_lines} lines (requested: {eff_start})")
        raw_end = eff_end if eff_end is not None else eff_start
        s_line = max(1, eff_start - context)
        e_line = min(total_lines, raw_end + context)
        h_title, h_path = _heading_at_line(headings, eff_start)
    else:
        s_line, e_line = 1, total_lines
        h_title, h_path = _heading_at_line(headings, min(total_lines, fm_end + 1))

    selected = lines[s_line - 1 : e_line]
    # Trim trailing blank lines for section reads without collapsing explicit line ranges
    if section or heading is not None:
        while len(selected) > 1 and not selected[-1].strip():
            selected.pop()
            e_line -= 1

    truncated = False
    kept: list[str] = []
    acc = 0
    for idx, ln in enumerate(selected):
        add_len = len(ln) + (1 if idx > 0 else 0)
        if kept and acc + add_len > max_chars:
            truncated = True
            break
        if not kept and len(ln) > max_chars:
            kept.append(ln[:max_chars])
            truncated = True
            break
        kept.append(ln)
        acc += add_len

    actual_end = s_line + len(kept) - 1 if kept else s_line
    text = "\n".join(kept)
    return {
        "path": rel,
        "citation": chunking.format_citation(rel, s_line, actual_end),
        "tier": tier,
        "heading": h_title,
        "heading_path": h_path,
        "start_line": s_line,
        "end_line": actual_end,
        "total_lines": total_lines,
        "truncated": truncated,
        "frontmatter": fm_meta,
        "text": text,
    }
