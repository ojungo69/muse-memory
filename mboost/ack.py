"""Tool-side lint acknowledgement / snooze store (v2 key compatible, read-only on corpus)."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Callable, Iterator, Sequence, TextIO

from . import chunking, config


class AckLoadError(RuntimeError):
    """Raised when an existing lint-ack store cannot be read or parsed."""


def _resolve_ack_file(ack_file: Path | None, cfg: config.AppConfig | None) -> Path:
    if ack_file is not None:
        return ack_file
    if cfg is not None:
        return cfg.lint_ack_file
    return config.load_config().lint_ack_file


def _resolve_root(root: Path | None, cfg: config.AppConfig | None) -> Path:
    if root is not None:
        return root
    if cfg is not None:
        return cfg.root
    return config.load_config().root


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise AckLoadError(f"Symlinks are not allowed for lint-ack file: {path}")


def _norm_rel(path: str) -> str:
    return os.path.normpath(raw).replace("\\", "/") if (raw := path.strip()) else ""


def ack_key(path: str, text: str, *, heading_path: str | None = None, occurrence: int = 1) -> str:
    if occurrence < 1:
        raise ValueError(f"occurrence must be >= 1, got {occurrence}")
    hp = "" if heading_path is None else heading_path.strip()
    return hashlib.sha256(f"v2\x00{_norm_rel(path)}\x00{hp}\x00{occurrence}\x00{text.strip()}".encode("utf-8")).hexdigest()[:16]


def iter_line_ack_contexts(lines: Sequence[str]) -> Iterator[tuple[int, str, str, str, int, tuple[str, ...]]]:
    fm_end = chunking.frontmatter_end_line(lines)
    h, hp, h_levels, stack, in_f, fc, fl, seen = "", "", (), [], False, "", 0, {}
    for i, line in enumerate(lines, start=1):
        if i <= fm_end or not (stripped := line.strip()):
            continue
        is_f = False
        if not in_f and (opened := chunking.match_fence_opener(line)):
            in_f, (fc, fl), is_f = True, opened, True
        elif in_f and chunking.is_fence_closer(line, fc, fl):
            in_f, is_f = False, True
        if not in_f and not is_f and (hm := chunking.HEADING_RE.match(line)):
            level, title = len(hm.group(1)), hm.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            h, h_levels = title, tuple(t for _, t in stack)
            hp = " > ".join(h_levels)
        occ = seen.get((hp, stripped), 0) + 1
        seen[(hp, stripped)] = occ
        yield i, line, h, hp, occ, h_levels


def parse_until_date(until: str | datetime.date | None) -> str | None:
    if until is None:
        return None
    if isinstance(until, (datetime.datetime, datetime.date)):
        return (until.date() if isinstance(until, datetime.datetime) else until).isoformat()
    if not (raw := str(until).strip()):
        raise ValueError("--until cannot be empty (specify YYYY-MM-DD)")
    return datetime.date.fromisoformat(raw).isoformat()


def is_ack_active(entry: dict, today: datetime.date | None = None) -> bool:
    if not (until := entry.get("until")):
        return True
    try:
        return datetime.date.fromisoformat(str(until)) >= (datetime.date.today() if today is None else today)
    except ValueError:
        return False


def load_acks(
    ack_file: Path | None = None,
    *,
    cfg: config.AppConfig | None = None,
    strict: bool = False,
    warn_stream: TextIO | None = None,
) -> dict[str, dict]:
    path = _resolve_ack_file(ack_file, cfg)
    stream = sys.stderr if warn_stream is None else warn_stream

    def _fail(msg: str, exc: BaseException | None = None) -> dict[str, dict]:
        if strict:
            raise AckLoadError(msg) from exc
        print(f"Warning: {msg}", file=stream)
        return {}

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _fail(f"Failed to read lint-ack ({path}): {exc}", exc)
    entries = raw.get("entries", raw) if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return _fail(f"Invalid lint-ack format ({path}): entries is not an object")
    out: dict[str, dict] = {}
    for k, v in entries.items():
        if isinstance(v, dict):
            out[str(k)] = {"id": str(k), **v}
        else:
            _fail(f"Invalid lint-ack format ({path}): entry {k!r} is not an object")
    return out


def save_acks(entries: dict[str, dict], ack_file: Path | None = None, *, cfg: config.AppConfig | None = None) -> None:
    path = _resolve_ack_file(ack_file, cfg)
    _reject_symlink(path)
    config.atomic_write_text(
        path, json.dumps({"version": 1, "entries": dict(sorted(entries.items()))}, ensure_ascii=False, indent=2) + "\n"
    )


def _mutate_acks(
    ack_file: Path | None,
    cfg: config.AppConfig | None,
    fn: Callable[[dict[str, dict]], tuple[bool, object]],
    *,
    create_parent: bool,
) -> object:
    target = _resolve_ack_file(ack_file, cfg)
    _reject_symlink(target)
    with config.file_lock(target, create_parent=create_parent) as locked:
        if not locked:
            return None
        entries = load_acks(ack_file=target, strict=True)
        changed, result = fn(entries)
        if changed:
            save_acks(entries, ack_file=target)
        return result


def add_ack(
    ack_id: str,
    *,
    reason: str,
    until: str | datetime.date | None = None,
    path: str = "",
    text: str = "",
    heading_path: str = "",
    occurrence: int | None = None,
    today: datetime.date | None = None,
    ack_file: Path | None = None,
    cfg: config.AppConfig | None = None,
) -> dict:
    aid, r_clean = ack_id.strip(), reason.strip()
    if not aid or not r_clean:
        raise ValueError("ack_id and reason cannot be empty")
    entry: dict = {
        "id": aid,
        "path": _norm_rel(path),
        "text": text.strip(),
        "reason": r_clean,
        "until": parse_until_date(until),
        "created_at": (datetime.date.today() if today is None else today).isoformat(),
    }
    if hp := heading_path.strip():
        entry["heading_path"] = hp
    if occurrence is not None and occurrence > 1:
        entry["occurrence"] = occurrence

    def _put(entries: dict[str, dict]) -> tuple[bool, dict]:
        entries[aid] = entry
        return True, entry

    return _mutate_acks(ack_file, cfg, _put, create_parent=True)  # type: ignore[return-value]


def remove_ack(ack_id: str, *, ack_file: Path | None = None, cfg: config.AppConfig | None = None) -> dict | None:
    aid = ack_id.strip()

    def _pop(entries: dict[str, dict]) -> tuple[bool, dict | None]:
        removed = entries.pop(aid, None)
        return removed is not None, removed

    return _mutate_acks(ack_file, cfg, _pop, create_parent=False)  # type: ignore[return-value]


def prune_expired_acks(
    *, today: datetime.date | None = None, ack_file: Path | None = None, cfg: config.AppConfig | None = None
) -> int:
    ref = datetime.date.today() if today is None else today

    def _prune(entries: dict[str, dict]) -> tuple[bool, int]:
        expired = [k for k, v in entries.items() if not is_ack_active(v, today=ref)]
        for k in expired:
            entries.pop(k, None)
        return bool(expired), len(expired)

    return int(_mutate_acks(ack_file, cfg, _prune, create_parent=False) or 0)


def _canon_rel(p: Path, root: Path) -> str:
    nr, np_ = Path(os.path.normpath(str(root))), Path(os.path.normpath(str(p)))
    if p.exists():
        with contextlib.suppress(OSError):
            if np_.exists() and os.path.samefile(p, np_) and np_.is_absolute() == nr.is_absolute():
                return chunking.rel_display(np_, root=nr)
        return chunking.rel_display(p.resolve(), root=root.resolve())
    return chunking.rel_display(np_, root=nr)


def resolve_line_ack(
    target_path: str, line_no: int, *, root: Path | None = None, cfg: config.AppConfig | None = None
) -> tuple[str, str, str, str, int]:
    if line_no <= 0:
        raise ValueError(f"line number must be >= 1, got {line_no}")
    base = _resolve_root(root, cfg)
    raw_p = Path(target_path.strip())
    p = raw_p if raw_p.is_absolute() else (base / raw_p)
    if not p.is_file():
        raise FileNotFoundError(f"Target file not found: {p}")
    lines = chunking.read_note_lines(p)
    if line_no > len(lines):
        raise IndexError(f"{target_path} has only {len(lines)} lines (requested: {line_no})")
    rp = _canon_rel(p, base)
    for i, line, _h, hp, occ, _ in iter_line_ack_contexts(lines):
        if i == line_no:
            return ack_key(rp, line, heading_path=hp, occurrence=occ), rp, line, hp, occ
    raise ValueError(f"{rp}:{line_no} is blank or inside YAML frontmatter and cannot be acknowledged")


def resolve_text_ack(
    target_path: str,
    text: str,
    *,
    heading_path: str | None = None,
    occurrence: int | None = None,
    root: Path | None = None,
    cfg: config.AppConfig | None = None,
    require_match: bool = True,
) -> tuple[str, str, str, str | None, int]:
    t_text, r_path = text.strip(), target_path.strip()
    if not t_text or not r_path:
        raise ValueError("path and text cannot be empty")
    if occurrence is not None and occurrence < 1:
        raise ValueError(f"occurrence must be >= 1, got {occurrence}")
    base = _resolve_root(root, cfg)
    p = Path(r_path) if Path(r_path).is_absolute() else (base / r_path)
    rp = _canon_rel(p, base)
    if not p.is_file():
        if require_match:
            raise FileNotFoundError(f"Target file not found: {p}")
        hp, occ = (heading_path.strip() if heading_path is not None else None), (1 if occurrence is None else occurrence)
        return ack_key(rp, t_text, heading_path=hp, occurrence=occ), rp, t_text, hp, occ

    matches = [(i, ln, h, hp, occ) for i, ln, h, hp, occ, _ in iter_line_ack_contexts(chunking.read_note_lines(p)) if ln.strip() == t_text]
    want_h = heading_path.strip() if heading_path is not None else None
    filt = matches if want_h is None else ([m for m in matches if m[3] == want_h] or ([m for m in matches if m[2] == want_h] if want_h else []))
    if occurrence is not None:
        filt = [m for m in filt if m[4] == occurrence]
    if len(filt) == 1:
        _i, ln, _h, hp, occ = filt[0]
        return ack_key(rp, ln, heading_path=hp, occurrence=occ), rp, ln, hp, occ
    if len(filt) > 1:
        locs = ", ".join(f"{rp}:{i} [{hp or '(no heading)'} #{occ}]" for i, _, _, hp, occ in filt)
        raise ValueError(f"Multiple lines match ({locs}). Specify `path:line`, `--heading`, `--occurrence`, or `--id`.")
    if require_match:
        raise ValueError(f"No matching line found in {rp}. Check `path:line` or use `--id` from lint output.")
    occ = 1 if occurrence is None else occurrence
    return ack_key(rp, t_text, heading_path=want_h, occurrence=occ), rp, t_text, want_h, occ


def apply_acks(data: dict, entries: dict[str, dict], *, today: datetime.date | None = None) -> dict:
    ref = today if today is not None else (data.get("today") or datetime.date.today())
    active = {k: v for k, v in entries.items() if is_ack_active(v, today=ref)}

    def _split(records: Sequence[dict]) -> tuple[list[dict], list[dict]]:
        kept, acked = [], []
        for rec in records:
            aid = rec.get("ack_id") or ack_key(
                rec["path"], rec["text"], heading_path=rec.get("heading_path"), occurrence=rec.get("occurrence", 1)
            )
            (acked.append({**rec, "ack": m}) if (m := active.get(aid)) is not None else kept.append(rec))
        return kept, acked

    kc, ac = _split(data.get("candidates", []))
    ku, au = _split(data.get("upcoming_open", []))
    ks, as_ = _split(data.get("stale", []))
    return {
        **data,
        "candidates": kc,
        "upcoming_open": ku,
        "stale": ks,
        "acked_candidates": ac,
        "acked_upcoming_open": au,
        "acked_stale": as_,
        "acked_count": len(ac) + len(au) + len(as_),
    }
