"""Offline tests for mboost.chunking (file discovery, fences, frontmatter, dates, splitting)."""
from __future__ import annotations

import datetime
import os
import sys
from pathlib import Path

import pytest

from mboost import chunking, config


def test_target_files_exclusions_broken_symlinks_and_flat_dedup(tmp_path):
    root = tmp_path.resolve()
    mem_file = root / "MEMORY.md"
    mem_dir = root / "memory"
    mem_file.write_text("# Memory\nOverview\n", encoding="utf-8")
    (mem_dir / "bank").mkdir(parents=True)
    (mem_dir / "index").mkdir(parents=True)
    (mem_dir / ".mboost").mkdir(parents=True)
    (mem_dir / "notes" / "bank").mkdir(parents=True)
    (mem_dir / "2026-11-25.md").write_text("# Log\nentry\n", encoding="utf-8")
    (mem_dir / "bank" / "skip.md").write_text("skip", encoding="utf-8")
    (mem_dir / "index" / "skip.md").write_text("skip", encoding="utf-8")
    (mem_dir / ".mboost" / "skip.md").write_text("skip", encoding="utf-8")
    (mem_dir / "notes" / "bank" / "keep.md").write_text("nested bank kept", encoding="utf-8")
    (mem_dir / "broken.md").symlink_to(root / "does-not-exist.md")

    found = chunking.target_files(memory_file=mem_file, memory_dir=mem_dir)
    rels = [chunking.rel_display(p, root=root) for p in found]
    assert rels == ["MEMORY.md", "memory/2026-11-25.md", "memory/bank/skip.md", "memory/notes/bank/keep.md"]

    # Flat layout: memory_dir == root must not duplicate MEMORY.md
    flat = root / "flat-vault"
    flat.mkdir()
    (flat / "MEMORY.md").write_text("# Summary\n", encoding="utf-8")
    (flat / "project-beacon.md").write_text("# Beacon\n", encoding="utf-8")
    cfg_flat = config.load_config(root=flat, cwd=root)
    assert [chunking.rel_display(p, root=cfg_flat.root) for p in chunking.target_files(cfg_flat)] == [
        "MEMORY.md",
        "project-beacon.md",
    ]


def test_target_files_raises_on_unreadable_dir(tmp_path, monkeypatch):
    mem_dir = tmp_path / "memory"
    (mem_dir / "locked").mkdir(parents=True)
    real_scandir = os.scandir

    def fake_scandir(p):
        if Path(p).name == "locked":
            raise PermissionError("denied")
        return real_scandir(p)

    monkeypatch.setattr(os, "scandir", fake_scandir)
    with pytest.raises(PermissionError):
        chunking.target_files(memory_file=tmp_path / "MEMORY.md", memory_dir=mem_dir)


def test_parse_dates_slug_exclusion_and_ranges():
    text = (
        "2026-11-01-2026-11-05 の期間、release-check-2026-10-03、"
        "memory/2026-11-02.md、2026-11-16T08:34:19Z、2026年12月5日"
    )
    dates = [d for d, _ in chunking.parse_dates(text, exclude_slugs=True)]
    assert dates == [
        datetime.date(2026, 11, 1),
        datetime.date(2026, 11, 5),
        datetime.date(2026, 11, 16),
        datetime.date(2026, 12, 5),
    ]
    assert chunking.parse_dates("2026-02-30 and 2026年2月31日") == []


def test_frontmatter_date_tiers_and_markdown_rejection():
    lines = ["---", "created: 2026-10-01", "updated: 2026-11-10", "title: Aurora", "---", "# H1", "Body"]
    assert chunking.frontmatter_end_line(lines) == 5
    assert chunking.extract_frontmatter_date(lines) == "2026-11-10"

    lines_date = ["---", "date: 2026-12-01", "updated: 2026-12-05", "---", "Body"]
    assert chunking.extract_frontmatter_date(lines_date) == "2026-12-01"

    # Markdown checklist between horizontal rules is NOT YAML frontmatter
    not_fm = ["---", "- [ ] ⏳ OPEN (due: 2026-12-01) task", "---", "Body"]
    assert chunking.frontmatter_end_line(not_fm) == 0

    # Explicit YAML block scalar containing markdown-looking line IS valid frontmatter
    scalar_fm = ["---", "date: 2026-12-02", "note: |", "  - [ ] inside scalar", "---", "Body"]
    assert chunking.frontmatter_end_line(scalar_fm) == 5
    assert chunking.extract_frontmatter_date(scalar_fm) == "2026-12-02"


def test_frontmatter_fallback_without_pyyaml(monkeypatch):
    monkeypatch.setitem(sys.modules, "yaml", None)
    lines = ["---", "title: Beacon", "updated: 2026-11-15 # comment", "---", "Body"]
    assert chunking.frontmatter_end_line(lines) == 4
    assert chunking.extract_frontmatter_date(lines) == "2026-11-15"
    assert chunking.frontmatter_end_line(["---", "- [ ] not yaml", "---"]) == 0


def test_commonmark_fences_headings_and_date_priority(tmp_path):
    assert chunking.match_fence_opener("    ```python") is None
    assert chunking.match_fence_opener("```code``` inline") is None
    assert chunking.match_fence_opener("````md") == ("`", 4)
    assert not chunking.is_fence_closer("```", "`", 4)
    assert chunking.is_fence_closer("````  ", "`", 4)
    assert not chunking.is_fence_closer("~~~", "`", 3)

    note = tmp_path / "note.md"
    note.write_text(
        "\ufeff# Aurora (2026-12-01)\n"
        "Intro paragraph.\n\n"
        "## Empty Heading\n\n"
        "## ⏳ OPEN — Standalone Task Heading\n\n"
        "## Code Section\n"
        "```python\n"
        "# Not a heading inside fence\n"
        "x = 1\n"
        "```\n"
        "~~~bash\n"
        "## Also not a heading\n"
        "~~~\n"
        "```inline``` text with backtick in info string\n"
        "### Real Subheading\n"
        "Sub content.\n",
        encoding="utf-8",
    )
    chunks = chunking.chunk_file(note)
    headings = [c["heading_path"] for c in chunks]
    assert "Aurora (2026-12-01) > Empty Heading" not in headings
    assert "Aurora (2026-12-01) > ⏳ OPEN — Standalone Task Heading" in headings
    assert "Aurora (2026-12-01) > Code Section" in headings
    assert "Aurora (2026-12-01) > Code Section > Real Subheading" in headings
    code_chunk = next(c for c in chunks if c["heading"] == "Code Section")
    assert "# Not a heading inside fence" in code_chunk["text"]
    assert code_chunk["doc_date"] == "2026-12-01"

    # Priority: filename > heading > body > frontmatter
    f_daily = tmp_path / "2026-12-01.md"
    f_daily.write_text("---\ndate: 2026-10-01\n---\n# H (2026-11-01)\n2026-11-20 body\n", encoding="utf-8")
    assert chunking.chunk_file(f_daily)[-1]["doc_date"] == "2026-12-01"

    f_topic = tmp_path / "topic.md"
    f_topic.write_text("---\ndate: 2026-10-01\n---\n# No Date Heading\nPlain body without dates.\n", encoding="utf-8")
    assert chunking.chunk_file(f_topic)[-1]["doc_date"] == "2026-10-01"


def test_long_line_splitting_and_embed_meta_cap(tmp_path):
    note = tmp_path / "long.md"
    long_line = "これはオーロラノートの長い合成テスト文章です。" * 20
    note.write_text(f"# 見出し\n{long_line}\n", encoding="utf-8")
    chunks = chunking.chunk_file(note, max_chunk_chars=120)
    assert len(chunks) >= 3
    assert all(len(c["text"]) <= 120 for c in chunks)

    # English/European sentence punctuation (! ? ; ,) breaks cleanly at boundaries
    en_line = "Aurora Notes runs offline! Does CI verify multilingual search? Yes; diacritics, Go, and CJK all work! " * 4
    en_pieces = chunking._split_long_line(en_line.strip(), 110)
    assert len(en_pieces) >= 4
    assert all(len(p) <= 110 for p in en_pieces)
    assert any(p.endswith(("!", "?", ";", ",")) for p in en_pieces[:-1])

    long_meta = chunking.format_chunk_meta(
        "memory/very/long/path/2026-11-25.md",
        "H1 > " + "長い見出し" * 40,
        "2026-11-25",
    )
    indexed = chunking.format_indexed_text(long_meta, "本文", max_meta_chars=100)
    header, body = indexed.split("\n", 1)
    assert len(header) <= 100
    assert header.startswith("[") and header.endswith("2026-11-25]")
    assert body == "本文"


def test_rel_display_fallbacks_and_disabled_memory_file(tmp_path):
    root = tmp_path / "vault"
    outside = tmp_path / "external" / "note.md"
    outside.parent.mkdir(parents=True)
    outside.write_text("# External\n", encoding="utf-8")

    assert chunking.rel_display(outside, root=root) == outside.as_posix()
    assert chunking.rel_display(outside, root=None) == outside.as_posix()

    (root / "memory").mkdir(parents=True)
    (root / "MEMORY.md").write_text("# Excluded Overview\n", encoding="utf-8")
    (root / "memory" / "2026-11-29.md").write_text("# Daily\n", encoding="utf-8")
    cfg = config.load_config(root=root, memory_file="", cwd=tmp_path)
    assert cfg.memory_file is None
    assert [chunking.rel_display(p, root=cfg.root) for p in chunking.target_files(cfg)] == [
        "memory/2026-11-29.md"
    ]


def test_tier_classification_citations_frontmatter_separation_and_end_lines(tmp_path):
    assert chunking.classify_tier("MEMORY.md") == "evergreen"
    assert chunking.classify_tier("SUMMARY.md", memory_file_rel="SUMMARY.md") == "evergreen"
    assert chunking.classify_tier("memory/bank/world.md") == "bank"
    assert chunking.classify_tier("bank/opinions.md") == "bank"
    assert chunking.classify_tier("memory/people/alex-rivera.md") == "entity"
    assert chunking.classify_tier("memory/groups/core.md") == "entity"
    assert chunking.classify_tier("memory/2026-12-01.md") == "daily"
    assert chunking.classify_tier("memory/notes/misc.md") == "other"

    assert chunking.format_citation("MEMORY.md", 3, 3) == "MEMORY.md#L3"
    assert chunking.format_citation("MEMORY.md", 3, 8) == "MEMORY.md#L3-L8"

    person = tmp_path / "alex.md"
    person.write_text(
        "---\n"
        "summary: Staff technical writer\n"
        "aliases: [Alex, アレックス]\n"
        "tags: [docs, release]\n"
        "role: Lead Writer\n"
        "---\n"
        "# Alex Rivera\n"
        "Line one.\n"
        "Line two.\n",
        encoding="utf-8",
    )
    chs = chunking.chunk_file(person)
    assert len(chs) == 1
    assert "---" not in chs[0]["text"]
    assert chs[0]["start_line"] == 7 and chs[0]["end_line"] == 9
    assert chs[0]["fm_meta"]["aliases"] == ["Alex", "アレックス"]
    meta_s = chunking.format_chunk_meta("memory/people/alex.md", chs[0]["heading_path"], "2026-11-28", fm_meta=chs[0]["fm_meta"])
    assert "aliases: Alex, アレックス" in meta_s and "summary: Staff technical writer" in meta_s and meta_s.endswith("2026-11-28]")

    # Frontmatter-only stub file remains searchable via synthesized summary chunk
    stub = tmp_path / "stub.md"
    stub.write_text("---\ntitle: Stub Person\naliases: [スタブ]\nsummary: Contact stub\n---\n", encoding="utf-8")
    stub_chs = chunking.chunk_file(stub)
    assert len(stub_chs) == 1
    assert stub_chs[0]["start_line"] == 1 and stub_chs[0]["end_line"] == 5
    assert "Stub Person" in stub_chs[0]["text"] and "スタブ" in stub_chs[0]["text"]

    # Title-only frontmatter note is also searchable
    title_only = tmp_path / "title_only.md"
    title_only.write_text("---\ntitle: Solo Title\n---\n", encoding="utf-8")
    to_chs = chunking.chunk_file(title_only)
    assert len(to_chs) == 1 and "Solo Title" in to_chs[0]["text"]

    # External symlinks in memory/ and default MEMORY.md cannot escape corpus discovery
    vault = tmp_path / "confined"
    (vault / "memory").mkdir(parents=True)
    outside = tmp_path / "outside_secret.md"
    outside.write_text("# Secret\nDo not index\n", encoding="utf-8")
    (vault / "MEMORY.md").symlink_to(outside)
    (vault / "memory" / "escape.md").symlink_to(outside)
    (vault / "memory" / "ok.md").write_text("# OK\nInside vault\n", encoding="utf-8")
    cfg_c = config.load_config(root=vault, cwd=tmp_path)
    rels_c = [chunking.rel_display(p, root=cfg_c.root) for p in chunking.target_files(cfg_c)]
    assert rels_c == ["memory/ok.md"]

    # Custom memory_dir normalizes bank/entity/daily tiers relative to configured directory
    custom_vault = tmp_path / "custom_memdir"
    (custom_vault / "notes" / "bank").mkdir(parents=True)
    (custom_vault / "notes" / "people").mkdir(parents=True)
    cfg_m = config.load_config(root=custom_vault, memory_dir=custom_vault / "notes", cwd=tmp_path)
    md_rel = chunking.memory_dir_rel(cfg_m)
    assert md_rel == "notes"
    assert chunking.classify_tier("notes/bank/world.md", memory_dir_rel=md_rel) == "bank"
    assert chunking.classify_tier("notes/people/alex.md", memory_dir_rel=md_rel) == "entity"
    assert chunking.classify_tier("notes/2026-12-01.md", memory_dir_rel=md_rel) == "daily"

    # Frontmatter date precedence: search prefers `date`, freshness prefers `updated`
    fm_lines = ["---", "date: 2026-01-01", "updated: 2026-12-16", "---", "# Note"]
    assert chunking.extract_frontmatter_date(fm_lines) == "2026-01-01"
    assert chunking.extract_frontmatter_date(fm_lines, prefer_updated=True) == "2026-12-16"

