"""Convention-first freshness lint (`⏳ OPEN` / `✅ DONE`) with opt-in bilingual `--heuristics`."""
from __future__ import annotations

import datetime
import json
import os
import re
from pathlib import Path
from typing import Sequence

from . import ack, chunking, config
from .chunking import DAILY_FILE_RE, DONE_MARKER_RE, OPEN_MARKER_RE, parse_dates

CONTEXT_FILES = config.STANDING_CONTEXT_FILES
CONTEXT_WARN_PCT = 85

OPEN_DEADLINE_RE = re.compile(
    r"(?:due|deadline|期限|締切|締め切り)\s*[:：]\s*(\d{4}-\d{2}-\d{2}|\d{4}年\d{1,2}月\d{1,2}日)",
    re.IGNORECASE,
)
DEADLINE_WORDS = ("due", "deadline", "by ", "期限", "まで", "締切", "締め切り", "納期", "必着", "〆")
PENDING_RE = re.compile(
    r"(?:待ち|予定|未確認|未完了|未提出|未回答|未返信|未定|まだ|要確認|必要|期限|"
    r"\b(?:pending|waiting|todo|tbd|unconfirmed|not\s+yet|due|deadline|overdue|follow(?:-|\s+)?up|needs\s+review)\b)",
    re.IGNORECASE,
)
STALE_RE = re.compile(r"(?:現在|まだ|未確認|未定|現状|\b(?:still|currently|unconfirmed|not\s+yet)\b)", re.IGNORECASE)
COMPLETION_MARKERS = (
    "完了", "済み", "終了", "辞退", "却下", "クローズ", "送信済み", "提出済み", "公開済み",
    "解決", "対応済み", "削除済み", "中止", "キャンセル", "不採用", "見送り", "取り下げ", "✅", "DONE",
)
EN_COMPLETION_RE = re.compile(
    r"\b(?:done|completed|resolved|closed|submitted|sent|published|cancell?ed|declined|archived)\b",
    re.IGNORECASE,
)
PAST_TENSE_RE = re.compile(r"(しました|した)(。|）|\)|、|$)")
_CHECK_DONE_RE = re.compile(r"✔\s*DONE")
_JP_STEMS = "|".join(re.escape(w) for w in sorted((w for w in COMPLETION_MARKERS if w not in ("✅", "DONE")), key=len, reverse=True))
NEGATED_COMPLETION_RE = re.compile(
    rf"未(?:{_JP_STEMS})(?:済み)?|(?:{_JP_STEMS})(?:済み)?(?:"
    rf"[はも]?(?:まだ)?(?:して|されて|できて|には?なって|には?至って)[はも]?(?:い?(?:ない|ません(?:でした)?|なかった)|おらず)"
    rf"|[はも]?(?:まだ)?(?:し|され|でき)(?:ない|ません(?:でした)?|なかった)|[はも]?(?:まだ)?(?:され|でき|せ)ず"
    rf"|[はも]?(?:まだ)?(?:には?な|には?至)(?:らない|りません(?:でした)?|らなかった|らず)"
    rf"|(?:では|で|じゃ)(?:なく|ない|ありません(?:でした)?|なかった)|[はも]まだ"
    rf"|(?:確認|連絡|報告|通知|承認|返信|回答)?待ち|を待(?:つ|って|ち)|(?:する|の)?(?:予定|見込み|前|まで)|に向け(?:て)?|未定|次第|なし|無し)"
)
EN_NEGATED_COMPLETION_RE = re.compile(
    r"\b(?:not\s+(?:yet\s+)?(?:done|completed|resolved|closed|submitted|sent|published)|"
    r"un(?:resolved|completed|submitted|sent|closed)|incomplete|"
    r"(?:waiting|pending)\s+(?:for\s+)?(?:completion|resolution|confirmation))\b",
    re.IGNORECASE,
)


def is_completed_line(line: str, *, after_pos: int = 0) -> bool:
    scrubbed = NEGATED_COMPLETION_RE.sub(lambda m: " " * len(m.group(0)), line)
    scrubbed = EN_NEGATED_COMPLETION_RE.sub(lambda m: " " * len(m.group(0)), scrubbed)[after_pos:]
    return (
        any(w in scrubbed for w in COMPLETION_MARKERS)
        or bool(EN_COMPLETION_RE.search(scrubbed))
        or bool(PAST_TENSE_RE.search(scrubbed))
    )


def _is_lint_excluded(path: Path, cfg: config.AppConfig, *, include_bank: bool = False) -> bool:
    excluded = cfg.lint_excluded_dirs - {"bank"} if include_bank else cfg.lint_excluded_dirs
    if not excluded or cfg.memory_dir is None:
        return False
    md_real = Path(os.path.realpath(cfg.memory_dir))
    p_real = Path(os.path.realpath(path))
    if not p_real.is_relative_to(md_real):
        return False
    rel_parts = p_real.relative_to(md_real).parts
    return len(rel_parts) >= 2 and rel_parts[0] in excluded


def _latest_curated_date(path: Path, *, ref_today: datetime.date) -> datetime.date | None:
    lines = chunking.read_note_lines(path)
    fm_end = chunking.frontmatter_end_line(lines)
    candidates: list[datetime.date] = []
    if p_date := chunking.extract_path_date(path):
        try:
            d = datetime.date.fromisoformat(p_date)
            if d <= ref_today:
                candidates.append(d)
        except ValueError:
            pass
    if fm_end and (fm_date := chunking.extract_frontmatter_date(lines[:fm_end], prefer_updated=True)):
        try:
            d = datetime.date.fromisoformat(fm_date)
            if d <= ref_today:
                candidates.append(d)
        except ValueError:
            pass
    body_lines = [ln for ln in lines[fm_end:] if not OPEN_MARKER_RE.match(ln)]
    for d, _ in parse_dates("\n".join(body_lines), exclude_slugs=True):
        if d <= ref_today:
            candidates.append(d)
    if candidates:
        return max(candidates)
    try:
        mtime_date = datetime.date.fromtimestamp(path.stat().st_mtime)
        return mtime_date if mtime_date <= ref_today else None
    except OSError:
        return None


def collect_health(
    cfg: config.AppConfig,
    *,
    today: datetime.date | None = None,
    files: Sequence[Path] | None = None,
) -> dict:
    """Collect read-only Muse memory health metrics (context budget + consolidation lag)."""
    ref_today = datetime.date.today() if today is None else today
    budget = cfg.context_budget_chars
    warnings: list[str] = []

    ctx_paths: list[Path] = []
    seen_real: set[Path] = set()
    candidates_ctx: list[Path] = []
    if cfg.memory_file is not None:
        candidates_ctx.append(cfg.memory_file)
    for name in CONTEXT_FILES:
        candidates_ctx.append(cfg.root / name)
    for cp in candidates_ctx:
        if not cp.is_file():
            continue
        rp = Path(os.path.realpath(cp))
        if rp not in seen_real:
            seen_real.add(rp)
            ctx_paths.append(cp)

    context_rows: list[dict] = []
    for cp in ctx_paths:
        text = cp.read_text(encoding="utf-8", errors="replace")
        n_chars = len(text)
        n_bytes = cp.stat().st_size
        ratio = round(n_chars / budget, 3) if budget > 0 else 0.0
        if n_chars > budget:
            status = "over_budget"
            warnings.append(
                f"context-budget: {chunking.rel_display(cp, root=cfg.root)} is {n_chars} chars "
                f"(exceeds {budget}-char budget; Muse may truncate the middle)"
            )
        elif budget > 0 and n_chars * 100 >= budget * CONTEXT_WARN_PCT:
            status = "warn"
            warnings.append(
                f"context-budget: {chunking.rel_display(cp, root=cfg.root)} is {n_chars} chars "
                f"({round(ratio * 100)}% of {budget}-char budget)"
            )
        else:
            status = "ok"
        context_rows.append({
            "path": chunking.rel_display(cp, root=cfg.root),
            "chars": n_chars,
            "bytes": n_bytes,
            "budget_chars": budget,
            "ratio": ratio,
            "status": status,
        })

    all_files = list(chunking.target_files(cfg) if files is None else files)
    mem_file_rel = (
        chunking.rel_display(cfg.memory_file, root=cfg.root)
        if cfg.memory_file is not None and cfg.memory_file.exists()
        else None
    )
    mem_dir_rel = chunking.memory_dir_rel(cfg)
    daily_dates: list[datetime.date] = []
    curated_dates: list[datetime.date] = []
    curated_count = 0
    for p in all_files:
        rel = chunking.rel_display(p, root=cfg.root)
        tier = chunking.classify_tier(rel, memory_file_rel=mem_file_rel, memory_dir_rel=mem_dir_rel)
        if tier == "daily":
            if pd := chunking.extract_path_date(p):
                try:
                    d = datetime.date.fromisoformat(pd)
                    if d <= ref_today:
                        daily_dates.append(d)
                except ValueError:
                    pass
        elif tier in ("evergreen", "bank"):
            curated_count += 1
            if cd := _latest_curated_date(p, ref_today=ref_today):
                curated_dates.append(cd)

    latest_daily = max(daily_dates) if daily_dates else None
    latest_curated = max(curated_dates) if curated_dates else None
    daily_since = (
        sum(1 for d in daily_dates if d > latest_curated) if latest_curated is not None else len(daily_dates)
    )
    lag_days = (
        max(0, (ref_today - latest_curated).days)
        if (latest_curated is not None and daily_since > 0)
        else 0
    )
    lagging = bool(
        latest_curated is not None
        and lag_days >= cfg.consolidation_lag_days
        and daily_since >= cfg.consolidation_min_daily
    )
    no_baseline = latest_curated is None and len(daily_dates) >= cfg.consolidation_min_daily
    if lagging and latest_curated is not None:
        cons_status = "lagging"
        warnings.append(
            f"consolidation-lag: {daily_since} daily log(s) across {lag_days}d since last MEMORY.md/bank update ({latest_curated.isoformat()})"
        )
    elif no_baseline:
        cons_status = "no_curated_baseline"
        warnings.append(
            f"consolidation-lag: {len(daily_dates)} daily log(s) with no MEMORY.md/bank baseline date"
        )
    else:
        cons_status = "ok"

    return {
        "context_budget_chars": budget,
        "context_files": context_rows,
        "consolidation": {
            "status": cons_status,
            "daily_files": len(daily_dates),
            "curated_files": curated_count,
            "latest_daily_date": latest_daily.isoformat() if latest_daily else None,
            "latest_curated_date": latest_curated.isoformat() if latest_curated else None,
            "daily_since_curated": daily_since,
            "lag_days": lag_days,
            "lag_threshold_days": cfg.consolidation_lag_days,
            "min_daily_threshold": cfg.consolidation_min_daily,
            "lagging": lagging,
        },
        "warnings": warnings,
    }


def collect_status(
    cfg: config.AppConfig,
    *,
    check_fts: bool = False,
    today: datetime.date | None = None,
) -> dict:
    """Collect unified status payload shared by CLI `status` and MCP `memory_status`."""
    import sqlite3

    from . import db, embeddings

    files = chunking.target_files(cfg)
    total_bytes = sum(p.stat().st_size for p in files if p.exists())
    ref_today = datetime.date.today() if today is None else today
    warnings: list[str] = []
    idx_err, idx_st = None, None
    try:
        idx_st = db.inspect_index_status(cfg=cfg, files=files, check_fts=check_fts)
    except (sqlite3.OperationalError, ValueError) as exc:
        idx_err = str(exc)
        warnings.append(f"index: {exc}")
    if idx_st and idx_st.get("fts_ok") is False:
        warnings.append("index: FTS5 integrity-check failed; run `mboost index --full`")
    cache_st = embeddings.inspect_model_cache(cfg=cfg)
    if cache_st["missing"]:
        warnings.append(f"model-cache missing: {', '.join(cache_st['missing'])}")
    if cache_st["residue"]:
        warnings.append(f"model-cache residue detected: {', '.join(cache_st['residue'])}")
    ack_info: dict = {"ok": True, "active": 0, "expired": 0}
    try:
        acks = ack.load_acks(cfg=cfg, strict=True)
        act = sum(1 for e in acks.values() if ack.is_ack_active(e, today=ref_today))
        ack_info.update({"active": act, "expired": len(acks) - act})
    except (ack.AckLoadError, OSError) as exc:
        ack_info = {"ok": False, "error": str(exc)}
        warnings.append(f"lint-ack: {exc}")
    if idx_st and idx_st.get("over_chunk_limit"):
        warnings.append(f"chunk count ({idx_st['chunks']}) exceeds recommended limit ({config.MAX_RECOMMENDED_CHUNKS})")
    health = collect_health(cfg, today=ref_today, files=files)
    warnings.extend(health["warnings"])
    return {
        "today": ref_today.isoformat(),
        "corpus": {"root": str(cfg.root), "files": len(files), "bytes": total_bytes},
        "index": idx_st if idx_st is not None else {"error": idx_err},
        "model_cache": cache_st,
        "lint_ack": ack_info,
        "health": health,
        "warnings": warnings,
    }


def collect_lint(
    *,
    cfg: config.AppConfig | None = None,
    today: datetime.date | None = None,
    files: Sequence[Path] | None = None,
    root: Path | None = None,
    ack_file: Path | None = None,
    no_ack: bool = False,
    heuristics: bool = False,
    only_open: bool = False,
    include_bank: bool = False,
) -> dict:
    app_cfg = config.load_config() if (cfg is None and files is None) else cfg
    display_root = root if root is not None else (app_cfg.root if app_cfg is not None else None)
    all_files = list(chunking.target_files(app_cfg) if files is None else files)
    if files is None and app_cfg is not None:
        file_list = [p for p in all_files if not _is_lint_excluded(p, app_cfg, include_bank=include_bank)]
    else:
        file_list = all_files
    today = datetime.date.today() if today is None else today
    run_heur = bool(heuristics) and not bool(only_open)
    excluded_done, candidates, upcoming_open, stale = 0, [], [], []

    for p in file_list:
        rp, lines = chunking.rel_display(p, root=display_root), chunking.read_note_lines(p)
        ctx_date = None
        if m := DAILY_FILE_RE.match(p.name):
            try:
                ctx_date = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                pass
        path_date = ctx_date.isoformat() if ctx_date else chunking.extract_path_date(p)
        fm_end = chunking.frontmatter_end_line(lines)
        fm_date = chunking.extract_frontmatter_date(lines[:fm_end]) if fm_end else None

        for i, line, heading, hp, occ, h_levels in ack.iter_line_ack_contexts(lines):
            if "✅" in line or _CHECK_DONE_RE.search(line) or (DONE_MARKER_RE.search(line) and not EN_NEGATED_COMPLETION_RE.search(line)):
                excluded_done += 1
                continue
            doc_date = path_date or chunking.extract_heading_date(h_levels) or fm_date
            base = {
                "ack_id": ack.ack_key(rp, line, heading_path=hp, occurrence=occ),
                "path": rp,
                "line": i,
                "doc_date": doc_date,
                "heading": heading,
                "heading_path": hp,
                "occurrence": occ,
                "text": line,
            }
            if OPEN_MARKER_RE.match(line):
                dl = parsed[0][0] if ((dm := OPEN_DEADLINE_RE.search(line)) and (parsed := parse_dates(dm.group(1)))) else None
                if dl is not None:
                    if dl <= today:
                        is_today = dl == today
                        candidates.append({
                            **base,
                            "kind": "open_today" if is_today else "open_overdue",
                            "priority": 0,
                            "date": dl,
                            "why": f"⏳ OPEN {'due today' if is_today else 'overdue'} ({dl.isoformat()})",
                        })
                    else:
                        upcoming_open.append({
                            **base,
                            "kind": "upcoming_open",
                            "date": dl,
                            "why": f"⏳ OPEN (due {dl.isoformat()}, {(dl - today).days}d left)",
                        })
                else:
                    age_note = ""
                    if doc_date:
                        try:
                            age_note = f", logged {doc_date} / {(today - datetime.date.fromisoformat(doc_date)).days}d ago"
                        except ValueError:
                            age_note = f", logged {doc_date}"
                    candidates.append({
                        **base,
                        "kind": "open_no_deadline",
                        "priority": 1,
                        "date": None,
                        "why": f"⏳ OPEN (no deadline{age_note})",
                    })
                continue

            if not run_heur:
                continue
            clean_dated = parse_dates(line, exclude_slugs=True)
            clean_past = [(d, pos) for d, pos in clean_dated if d < today]
            if clean_past and PENDING_RE.search(line):
                if is_completed_line(line):
                    excluded_done += 1
                    continue
                near = any(any(w in line[max(0, pos - 40) : pos + 40].lower() for w in DEADLINE_WORDS) for _, pos in clean_past)
                d_min = min(d for d, _ in clean_past)
                candidates.append({
                    **base,
                    "kind": "heuristic_deadline" if near else "heuristic_pending",
                    "priority": 2 if near else 3,
                    "date": d_min,
                    "why": f"Past date {d_min.isoformat()} + pending wording" + (" (deadline nearby)" if near else ""),
                })
                continue
            obs = max((d for d, _ in clean_dated if d <= today), default=None)
            ref = max(ctx_date, obs) if (ctx_date and obs) else (ctx_date or obs)
            if ref is not None and (today - ref).days >= 30:
                if (sm := list(STALE_RE.finditer(line))) and not is_completed_line(line, after_pos=sm[-1].start()):
                    stale.append({
                        **base,
                        "kind": "stale",
                        "doc_date": ref.isoformat(),
                        "why": f"Context date {ref.isoformat()} (>=30d old) + ongoing wording",
                    })

    candidates.sort(key=lambda c: (c["priority"], c["date"] or datetime.date.max, c["doc_date"] or "", c["path"], c["line"]))
    upcoming_open.sort(key=lambda c: (c["date"], c["path"], c["line"]))
    data = {
        "today": today,
        "mode": "heuristics" if run_heur else "conventions",
        "only_open": bool(only_open),
        "excluded_done": excluded_done,
        "acked_count": 0,
        "acked_candidates": [],
        "acked_upcoming_open": [],
        "acked_stale": [],
        "candidates": candidates,
        "upcoming_open": upcoming_open,
        "stale": stale,
        "health": collect_health(app_cfg, today=today, files=all_files) if app_cfg is not None else None,
    }
    resolved_ack = None if no_ack else (ack_file if ack_file is not None else (app_cfg.lint_ack_file if app_cfg is not None else None))
    return ack.apply_acks(data, ack.load_acks(ack_file=resolved_ack), today=today) if resolved_ack is not None else data


def _select_items(data: dict, *, only_action: bool, only_open: bool) -> list[dict]:
    items = [c for c in data.get("candidates", []) if not only_open or str(c.get("kind", "")).startswith("open_")]
    return [c for c in items if c.get("priority", 99) == 0] if (only_action and (data.get("mode") == "conventions" or only_open)) else items


def _ser(c: dict, *, with_prio: bool = True) -> dict:
    d = c.get("date")
    row = {
        "ack_id": c["ack_id"],
        "path": c["path"],
        "line": c["line"],
        "date": d.isoformat() if isinstance(d, datetime.date) else d,
        "doc_date": c.get("doc_date"),
        "kind": c.get("kind", ""),
        "heading": c.get("heading", ""),
        "why": c["why"],
        "text": c["text"].strip(),
    }
    if with_prio:
        row["priority"] = c.get("priority")
    return row


def render_lint_json(data: dict, *, only_action: bool = False, only_open: bool = False) -> str:
    today, cands, upcoming = data["today"], data.get("candidates", []), data.get("upcoming_open", [])
    stale = [] if only_open else data.get("stale", [])
    selected = _select_items(data, only_action=only_action, only_open=only_open)
    payload: dict = {
        "today": today.isoformat() if isinstance(today, datetime.date) else str(today),
        "mode": data.get("mode", "conventions"),
        "only_action": bool(only_action),
        "only_open": bool(only_open or data.get("only_open")),
        "summary": {
            "mode": data.get("mode", "conventions"),
            "excluded_done": data.get("excluded_done", 0),
            "acked_count": data.get("acked_count", 0),
            "candidates_total": len(cands),
            "returned_items": len(selected),
            "open_overdue_or_today": sum(1 for c in cands if c.get("kind") in ("open_overdue", "open_today")),
            "open_no_deadline": sum(1 for c in cands if c.get("kind") == "open_no_deadline"),
            "upcoming_open_count": len(upcoming),
            "stale_count": len(stale),
        },
        "items": [_ser(c) for c in selected],
    }
    if not only_action:
        payload["upcoming_open"] = [_ser(u, with_prio=False) for u in upcoming]
        payload["stale"] = [
            {
                "ack_id": s["ack_id"],
                "path": s["path"],
                "line": s["line"],
                "doc_date": s.get("doc_date"),
                "kind": s.get("kind", "stale"),
                "why": s["why"],
                "text": s["text"].strip(),
            }
            for s in stale
        ]
        if data.get("health") is not None:
            payload["health"] = data["health"]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def render_lint_report(data: dict, *, only_action: bool = False, only_open: bool = False) -> str:
    today, mode = data["today"], data.get("mode", "conventions")
    cands, upcoming = data.get("candidates", []), data.get("upcoming_open", [])
    stale = [] if only_open else data.get("stale", [])
    selected = _select_items(data, only_action=only_action, only_open=only_open)
    out = [
        f"# muse-memory lint report ({today.isoformat()} / mode={mode})",
        "",
        f"- ⏳ OPEN overdue / due today: {sum(1 for c in cands if c.get('kind') in ('open_overdue', 'open_today'))}",
        f"- ⏳ OPEN no deadline: {sum(1 for c in cands if c.get('kind') == 'open_no_deadline')}",
        f"- ⏳ OPEN upcoming: {len(upcoming)}",
    ]
    if mode == "heuristics" and not only_open:
        n_heur = sum(1 for c in cands if str(c.get("kind", "")).startswith("heuristic_"))
        out.append(f"- Heuristic candidates: {n_heur} / Stale candidates: {len(stale)}")
    if data.get("acked_count"):
        out.append(f"- Suppressed by lint-ack: {data['acked_count']}")
    out.append("")

    def _sec(title: str, rows: Sequence[dict]) -> None:
        out.extend([
            title,
            "",
            *([f"- `{r['path']}:{r['line']}` [{r['ack_id']}] — {r['why']}\n  > {r['text'].strip()[:200]}" for r in rows] or ["(none)"]),
            "",
        ])

    _sec("## 1. ⏳ OPEN — Overdue / Due Today", [c for c in selected if c.get("kind") in ("open_overdue", "open_today")])
    heur = [c for c in selected if str(c.get("kind", "")).startswith("heuristic_")]
    if not only_action:
        _sec("## 2. ⏳ OPEN — No Deadline", [c for c in selected if c.get("kind") == "open_no_deadline"])
        if upcoming:
            _sec("## 3. ⏳ OPEN — Upcoming (Reference)", upcoming)
        if heur:
            _sec("## 4. Heuristic Candidates (Historical Review)", heur)
        if stale:
            _sec("## 5. Stale Candidates (Context >=30d Old + Ongoing Wording)", stale)
    elif heur:
        _sec("## 2. Heuristic Candidates", heur)
    if not only_action and (health := data.get("health")) and health.get("warnings"):
        out.extend(["## Health Warnings", ""])
        out.extend(f"- {w}" for w in health["warnings"])
        out.append("")
    return "\n".join(out).rstrip() + "\n"
