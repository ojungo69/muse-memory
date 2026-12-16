"""Offline tests for mboost.lint (conventions default, bilingual --heuristics, --only-open) and mboost.ack."""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import threading

import pytest

from mboost import ack, lint


def test_conventions_default_three_categories_and_no_dropped_open(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f = mem / "2026-12-06.md"
    f.write_text(
        "# Aurora Daily Log\n"
        "- ⏳ OPEN (due: 2026-12-05) Overdue quarterly report\n"
        "- ⏳ OPEN (期限: 2026-12-08) 本日期限の資料提出\n"
        "- ⏳ OPEN（期限：2026-12-11 13:00）時刻併記の未到来タスク\n"
        "- ⏳ OPEN（期限：2026年12月15日）和暦表記の未到来タスク\n"
        "- ⏳ OPEN（期限：未定）2026-12-02 の会議で起票した無期限タスク\n"
        "- ⏳ OPEN (due: TBD) Logged on 2026-12-06 without a fixed due date\n"
        "## ⏳ OPEN — Standalone milestone heading without date\n"
        "- ✅ DONE (2026-12-05) Completed Project Beacon milestone\n"
        "- 2026-11-20: Waiting on Harbor Logistics quote (no marker)\n"
        "- Currently unconfirmed sandbox alert setting (2026-10-01)\n",
        encoding="utf-8",
    )
    today = datetime.date(2026, 12, 8)
    data = lint.collect_lint(today=today, files=[f], root=root)
    assert data["mode"] == "conventions"
    assert data["stale"] == []

    by_kind: dict[str, list[dict]] = {}
    for c in data["candidates"]:
        by_kind.setdefault(c["kind"], []).append(c)
    assert len(by_kind["open_overdue"]) == 1 and by_kind["open_overdue"][0]["priority"] == 0
    assert len(by_kind["open_today"]) == 1 and by_kind["open_today"][0]["priority"] == 0
    # All 3 no-deadline OPEN lines preserved without dropping or false overdue classification
    assert len(by_kind["open_no_deadline"]) == 3
    assert all(c["priority"] == 1 and c["date"] is None for c in by_kind["open_no_deadline"])
    assert len(data["upcoming_open"]) == 2
    assert "heuristic_deadline" not in by_kind and "heuristic_pending" not in by_kind

    # JSON output & --only-action filtering
    j_full = json.loads(lint.render_lint_json(data))
    assert j_full["mode"] == "conventions"
    assert j_full["summary"]["open_overdue_or_today"] == 2
    assert j_full["summary"]["open_no_deadline"] == 3
    assert j_full["summary"]["upcoming_open_count"] == 2
    assert len(j_full["items"]) == 5
    required_keys = {"ack_id", "path", "line", "date", "doc_date", "kind", "priority", "heading", "why", "text"}
    assert all(required_keys <= set(it) for it in j_full["items"])

    j_act = json.loads(lint.render_lint_json(data, only_action=True))
    assert len(j_act["items"]) == 2
    assert "upcoming_open" not in j_act and "stale" not in j_act


def test_bilingual_heuristics_opt_in_negated_completion_and_only_open(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f = mem / "2026-10-01.md"
    f.write_text(
        "# Archive Log\n"
        "- ⏳ OPEN (due: 2026-12-01) Convention task\n"
        "- 2026-10-10 までに提出予定（未完了）\n"
        "- 2026-10-10 の件は送信済みで完了しました。\n"
        "- 2026-10-10 の件はまだ送信していないので未確認\n"
        "- 2026-10-12: Northwind audit report is not yet completed (pending review)\n"
        "- 2026-10-12: Harbor invoice was submitted and closed.\n"
        "- 2026-10-13: Beacon checklist NOT DONE yet (waiting on Alex Rivera)\n"
        "- 現在まだ確認待ちのまま\n"
        "- Still unconfirmed whether backup retention is 14 days.\n",
        encoding="utf-8",
    )
    today = datetime.date(2026, 12, 8)
    data_h = lint.collect_lint(today=today, files=[f], root=root, heuristics=True)
    assert data_h["mode"] == "heuristics"
    texts = [c["text"] for c in data_h["candidates"]]
    kinds = [c["kind"] for c in data_h["candidates"]]
    assert "open_overdue" in kinds
    assert "heuristic_deadline" in kinds
    assert "heuristic_pending" in kinds
    # Japanese and English negated completions are preserved (not falsely excluded)
    assert any("送信していない" in t for t in texts)
    assert any("not yet completed" in t for t in texts)
    assert any("NOT DONE" in t for t in texts)
    # Completed lines in both Japanese and English are excluded
    assert not any("完了しました" in t for t in texts)
    assert not any("submitted and closed" in t for t in texts)
    # Both Japanese and English stale lines captured
    assert len(data_h["stale"]) == 2

    # --only-open overrides --heuristics and strips stale items
    data_oo = lint.collect_lint(today=today, files=[f], root=root, heuristics=True, only_open=True)
    assert data_oo["mode"] == "conventions"
    assert [c["kind"] for c in data_oo["candidates"]] == ["open_overdue"]
    assert data_oo["stale"] == []


def test_lint_markdown_variants_and_english_report_rendering(tmp_path):
    root = tmp_path / "vault"
    f = root / "memory" / "2026-12-08.md"
    f.parent.mkdir(parents=True)
    f.write_text(
        "# Real Heading\n"
        "```md\n"
        "# Fake Fence Heading\n"
        "```\n"
        "- [ ] **⏳ OPEN** (deadline: 2026-12-01) Bold checkbox task\n"
        "1. ⏳ OPEN (due: 2026-12-08) Numbered due-today task\n"
        "- ✔ DONE Checked off item\n"
        "- Beacon release DONE\n",
        encoding="utf-8",
    )
    data = lint.collect_lint(today=datetime.date(2026, 12, 8), files=[f], root=root)
    assert len(data["candidates"]) == 2
    assert all(c["heading_path"] == "Real Heading" for c in data["candidates"])
    md = lint.render_lint_report(data)
    assert "# muse-memory lint report (2026-12-08 / mode=conventions)" in md
    assert "## 1. ⏳ OPEN — Overdue / Due Today" in md
    assert "Bold checkbox task" in md
    md_act = lint.render_lint_report(data, only_action=True)
    assert "## 2. ⏳ OPEN — No Deadline" not in md_act


def test_ack_v2_key_compatibility_empty_until_duplicates_and_expiry(tmp_path):
    expected = hashlib.sha256("v2\x00memory/2026-12-08.md\x00H1 > H2\x002\x00- ⏳ OPEN task".encode("utf-8")).hexdigest()[:16]
    assert ack.ack_key("memory/./2026-12-08.md", "  - ⏳ OPEN task  ", heading_path="H1 > H2", occurrence=2) == expected

    with pytest.raises(ValueError, match="cannot be empty"):
        ack.parse_until_date("")
    with pytest.raises(ValueError, match="cannot be empty"):
        ack.parse_until_date("   ")
    assert ack.parse_until_date(None) is None
    assert ack.parse_until_date("2026-12-31") == "2026-12-31"

    root = tmp_path / "vault"
    f = root / "memory" / "2026-12-08.md"
    f.parent.mkdir(parents=True)
    f.write_text(
        "---\ndate: 2026-12-08\n---\n"
        "# Sprint\n"
        "- ⏳ OPEN (due: 2026-12-01) Duplicate review item\n"
        "- ⏳ OPEN (due: 2026-12-01) Duplicate review item\n"
        "- ⏳ OPEN (due: 2026-12-20) Upcoming roadmap item\n",
        encoding="utf-8",
    )
    ack_file = tmp_path / "lint-ack.json"
    today = datetime.date(2026, 12, 8)

    # Frontmatter line rejected
    with pytest.raises(ValueError, match="frontmatter"):
        ack.resolve_line_ack("memory/2026-12-08.md", 2, root=root)

    # Duplicate line requires disambiguation
    with pytest.raises(ValueError, match="Multiple lines match"):
        ack.resolve_text_ack("memory/2026-12-08.md", "- ⏳ OPEN (due: 2026-12-01) Duplicate review item", root=root)
    aid2, rp, txt, hp, occ = ack.resolve_text_ack(
        "memory/2026-12-08.md", "- ⏳ OPEN (due: 2026-12-01) Duplicate review item", occurrence=2, root=root
    )
    assert occ == 2 and hp == "Sprint"

    # Active ack suppresses occurrence 2; expired ack lets upcoming resurface
    ack.add_ack(aid2, reason="Deferred", until="2026-12-08", path=rp, text=txt, heading_path=hp, occurrence=occ, today=today, ack_file=ack_file)
    aid_fut = ack.resolve_line_ack("memory/2026-12-08.md", 7, root=root)[0]
    ack.add_ack(aid_fut, reason="Expired snooze", until="2026-12-07", path=rp, text="future", today=today, ack_file=ack_file)

    data = lint.collect_lint(today=today, files=[f], root=root, ack_file=ack_file)
    assert data["acked_count"] == 1
    assert len(data["candidates"]) == 1
    assert len(data["upcoming_open"]) == 1

    assert ack.prune_expired_acks(today=today, ack_file=ack_file) == 1
    assert ack.remove_ack(aid2, ack_file=ack_file) is not None

    # Symlink ack file rejected
    sym = tmp_path / "sym-ack.json"
    sym.symlink_to(tmp_path / "target.json")
    with pytest.raises(ack.AckLoadError, match="Symlinks"):
        ack.add_ack("deadbeef", reason="x", ack_file=sym)


def test_ack_corrupt_json_leaf_heading_and_thread_safety(tmp_path):
    bad = tmp_path / "bad-ack.json"
    bad.write_text("{not valid json", encoding="utf-8")
    warn_buf = io.StringIO()
    assert ack.load_acks(bad, strict=False, warn_stream=warn_buf) == {}
    assert "Warning:" in warn_buf.getvalue()
    with pytest.raises(ack.AckLoadError):
        ack.load_acks(bad, strict=True)

    root = tmp_path / "vault"
    f = root / "memory" / "2026-12-08.md"
    f.parent.mkdir(parents=True)
    f.write_text("# Parent\n## ChildA\n- item\n## ChildB\n- item\n", encoding="utf-8")
    aid, _, _, hp, occ = ack.resolve_text_ack("memory/2026-12-08.md", "- item", heading_path="ChildB", root=root)
    assert hp == "Parent > ChildB" and occ == 1 and len(aid) == 16

    # Non-existent file with require_match=False allows cleaning stale acks
    aid_rm, _, _, _, _ = ack.resolve_text_ack("memory/deleted.md", "- old", require_match=False, root=root)
    assert len(aid_rm) == 16
    with pytest.raises(IndexError):
        ack.resolve_line_ack("memory/2026-12-08.md", 999, root=root)

    # Concurrent add_ack preserves all entries under flock
    ack_file = tmp_path / "concurrent-ack.json"

    def add_one(idx: int):
        ack.add_ack(f"id{idx:04d}", reason=f"reason-{idx}", ack_file=ack_file)

    threads = [threading.Thread(target=add_one, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ack.load_acks(ack_file, strict=True)) == 12


def test_lint_with_app_config_acks_and_heuristics_only_action_report(tmp_path):
    from mboost import config

    root = tmp_path / "vault"
    (root / "memory").mkdir(parents=True)
    f = root / "memory" / "2026-10-01.md"
    f.write_text(
        "# Sprint\n"
        "- ⏳ OPEN (due: 2026-11-01) Overdue item\n"
        "- ⏳ OPEN (due: 2026-12-20) Upcoming item\n"
        "- 2026-10-05: Waiting on Harbor Logistics confirmation\n"
        "- Still unconfirmed backup schedule.\n",
        encoding="utf-8",
    )
    cfg = config.load_config(root=root, cwd=tmp_path)
    today = datetime.date(2026, 12, 8)

    aid, rp, txt, hp, occ = ack.resolve_line_ack("memory/2026-10-01.md", 2, cfg=cfg)
    ack.add_ack(aid, reason="Reviewed", path=rp, text=txt, heading_path=hp, occurrence=occ, today=today, cfg=cfg)

    data_acked = lint.collect_lint(cfg=cfg, today=today, heuristics=True)
    assert data_acked["acked_count"] == 1
    md_only_action = lint.render_lint_report(data_acked, only_action=True)
    assert "## 2. Heuristic Candidates" in md_only_action
    assert "## 3. ⏳ OPEN — Upcoming" not in md_only_action
    assert "## 5. Stale Candidates" not in md_only_action

    data_no_ack = lint.collect_lint(cfg=cfg, today=today, no_ack=True)
    assert data_no_ack["acked_count"] == 0
    assert len(data_no_ack["candidates"]) == 1


def test_lint_today_date_min_and_30d_stale_boundary(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    f = mem / "0001-01-01.md"
    f.write_text(
        "# Early\n"
        "- ⏳ OPEN (due: 0001-01-05) Early milestone\n"
        "- Still unconfirmed earliest status.\n",
        encoding="utf-8",
    )

    # 0001-01-01 must not raise OverflowError in conventions or heuristics mode
    d_conv = lint.collect_lint(today=datetime.date(1, 1, 1), files=[f], root=root)
    assert len(d_conv["upcoming_open"]) == 1 and d_conv["stale"] == []

    d_heur = lint.collect_lint(today=datetime.date(1, 1, 1), files=[f], root=root, heuristics=True)
    assert d_heur["stale"] == []

    # 29 days later -> not stale; 30 days later -> stale
    assert lint.collect_lint(today=datetime.date(1, 1, 30), files=[f], root=root, heuristics=True)["stale"] == []
    d_30 = lint.collect_lint(today=datetime.date(1, 1, 31), files=[f], root=root, heuristics=True)
    assert len(d_30["stale"]) == 1


def test_lint_bank_exclusion_and_muse_health_diagnostics(tmp_path):
    from mboost import config

    root = tmp_path / "vault"
    (root / "memory" / "bank").mkdir(parents=True)
    (root / "MEMORY.md").write_text(
        "# Memory\n"
        "- Updated 2026-11-01\n"
        "- ⏳ OPEN (due: 2026-12-01) Root task\n"
        + ("x" * 6200)
        + "\n",
        encoding="utf-8",
    )
    (root / "AGENTS.md").write_text("# Agents\n" + ("y" * 5200) + "\n", encoding="utf-8")
    (root / "memory" / "bank" / "world.md").write_text(
        "# World\n- ⏳ OPEN (due: 2026-11-10) Duplicate bank open item\n",
        encoding="utf-8",
    )
    for d in ("2026-11-20", "2026-11-25", "2026-12-01"):
        (root / "memory" / f"{d}.md").write_text(f"# {d}\n- Daily note.\n", encoding="utf-8")

    cfg = config.load_config(root=root, cwd=tmp_path)
    today = datetime.date(2026, 12, 8)

    # Default lint excludes memory/bank/ to avoid duplicate alerts
    d_def = lint.collect_lint(cfg=cfg, today=today)
    assert len(d_def["candidates"]) == 1
    assert d_def["candidates"][0]["path"] == "MEMORY.md"

    # include_bank=True includes memory/bank/ while preserving other lint_excluded_dirs
    (root / "memory" / "archive").mkdir(parents=True, exist_ok=True)
    (root / "memory" / "archive" / "old.md").write_text(
        "# Old\n- ⏳ OPEN (due: 2026-11-01) Archived item\n",
        encoding="utf-8",
    )
    cfg_excl = config.load_config(root=root, lint_excluded_dirs=["bank", "archive"], cwd=tmp_path)
    d_excl_def = lint.collect_lint(cfg=cfg_excl, today=today)
    assert {c["path"] for c in d_excl_def["candidates"]} == {"MEMORY.md"}
    d_inc = lint.collect_lint(cfg=cfg_excl, today=today, include_bank=True)
    assert {c["path"] for c in d_inc["candidates"]} == {"MEMORY.md", "memory/bank/world.md"}

    # Health diagnostics catch over_budget MEMORY.md, warn AGENTS.md, and consolidation lag
    health = d_def["health"]
    by_path = {row["path"]: row for row in health["context_files"]}
    assert by_path["MEMORY.md"]["status"] == "over_budget"
    assert by_path["AGENTS.md"]["status"] == "warn"
    assert health["consolidation"]["status"] == "lagging"
    assert health["consolidation"]["lagging"] is True
    assert health["consolidation"]["daily_since_curated"] == 3
    assert health["consolidation"]["lag_days"] == 37
    assert any("context-budget: MEMORY.md" in w for w in health["warnings"])
    assert any("consolidation-lag:" in w for w in health["warnings"])

    md = lint.render_lint_report(d_def)
    assert "## Health Warnings" in md
    j_full = json.loads(lint.render_lint_json(d_def))
    assert "health" in j_full
    j_act = json.loads(lint.render_lint_json(d_def, only_action=True))
    assert "health" not in j_act

    # Exact integer 85% threshold (5 of 6 chars = 83.3% must be ok) and missing curated baseline reported
    root2 = tmp_path / "vault_no_base"
    (root2 / "memory").mkdir(parents=True)
    (root2 / "AGENTS.md").write_text("12345", encoding="utf-8")
    for d in ("2026-12-01", "2026-12-02", "2026-12-03"):
        (root2 / "memory" / f"{d}.md").write_text(f"# {d}\n- note\n", encoding="utf-8")
    cfg2 = config.load_config(root=root2, context_budget_chars=6, cwd=tmp_path)
    h2 = lint.collect_health(cfg2, today=datetime.date(2026, 12, 10))
    assert h2["context_files"][0]["status"] == "ok"
    assert h2["consolidation"]["status"] == "no_curated_baseline"
    assert any("no MEMORY.md/bank baseline" in w for w in h2["warnings"])

    # Frontmatter `updated` overrides older `date` for curated freshness; custom memory_dir bank counts as curated
    root3 = tmp_path / "vault_updated"
    (root3 / "notes" / "bank").mkdir(parents=True)
    (root3 / "MEMORY.md").write_text(
        "---\ndate: 2026-01-01\nupdated: 2026-12-16\n---\n# Long-Term\nConsolidated.\n",
        encoding="utf-8",
    )
    (root3 / "notes" / "bank" / "world.md").write_text("# World\nStable fact.\n", encoding="utf-8")
    for d in ("2026-12-10", "2026-12-12", "2026-12-15"):
        (root3 / "notes" / f"{d}.md").write_text(f"# {d}\n- Log\n", encoding="utf-8")
    cfg3 = config.load_config(root=root3, memory_dir=root3 / "notes", cwd=tmp_path)
    h3 = lint.collect_health(cfg3, today=datetime.date(2026, 12, 16))
    assert h3["consolidation"]["curated_files"] == 2
    assert h3["consolidation"]["latest_curated_date"] == "2026-12-16"
    assert h3["consolidation"]["status"] == "ok"
    assert h3["consolidation"]["lagging"] is False

