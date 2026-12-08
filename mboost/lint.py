"""Convention-first freshness lint (`⏳ OPEN` / `✅ DONE`) with opt-in bilingual `--heuristics`."""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Sequence

from . import ack, chunking, config
from .chunking import DAILY_FILE_RE, DONE_MARKER_RE, OPEN_MARKER_RE, parse_dates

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
) -> dict:
    app_cfg = config.load_config() if (cfg is None and files is None) else cfg
    display_root = root if root is not None else (app_cfg.root if app_cfg is not None else None)
    file_list = list(chunking.target_files(app_cfg) if files is None else files)
    today = datetime.date.today() if today is None else today
    stale_cutoff = today - datetime.timedelta(days=30)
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
            if ref is not None and ref <= stale_cutoff:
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
    return json.dumps(payload, ensure_ascii=False, indent=2)


def render_lint_report(data: dict, *, only_action: bool = False, only_open: bool = False) -> str:
    today, mode = data["today"], data.get("mode", "conventions")
    cands, upcoming = data.get("candidates", []), data.get("upcoming_open", [])
    stale = [] if only_open else data.get("stale", [])
    selected = _select_items(data, only_action=only_action, only_open=only_open)
    out = [
        f"# memory-boost lint report ({today.isoformat()} / mode={mode})",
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
    return "\n".join(out).rstrip() + "\n"
