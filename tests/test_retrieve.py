"""Offline tests for mboost.retrieve (`mboost get`: citations, sections, context, and corpus boundary security)."""
from __future__ import annotations

import pytest

from mboost import config, retrieve


def test_parse_target_variants_and_errors():
    assert retrieve.parse_target("MEMORY.md") == ("MEMORY.md", None, None)
    assert retrieve.parse_target("memory/2026-11-25.md#L10") == ("memory/2026-11-25.md", 10, 10)
    assert retrieve.parse_target("memory/2026-11-25.md#L10-L25") == ("memory/2026-11-25.md", 10, 25)
    assert retrieve.parse_target("memory/2026-11-25.md#l4-8") == ("memory/2026-11-25.md", 4, 8)
    assert retrieve.parse_target("memory/2026-11-25.md:5") == ("memory/2026-11-25.md", 5, 5)
    assert retrieve.parse_target("memory/2026-11-25.md:5-12") == ("memory/2026-11-25.md", 5, 12)

    for bad in ("", "   ", "memory/a.md#bad", "memory/a.md#L0", "memory/a.md#L10-L5", "memory/a.md:10-5", "#L1"):
        with pytest.raises(ValueError):
            retrieve.parse_target(bad)


def test_get_memory_ranges_context_sections_and_truncation(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    (mem / "people").mkdir(parents=True)
    (mem / "bank").mkdir(parents=True)
    (root / "MEMORY.md").write_text("# Overview\nEvergreen line.\n", encoding="utf-8")
    (mem / "bank" / "world.md").write_text("# World\n- Fact A\n", encoding="utf-8")

    note = mem / "people" / "alex.md"
    note.write_text(
        "---\n"
        "summary: Staff technical writer\n"
        "aliases: [Alex, アレックス]\n"
        "---\n"
        "# Alex Rivera\n"
        "Intro note.\n"
        "\n"
        "## Collaboration Notes\n"
        "- Line A\n"
        "```markdown\n"
        "## Fake heading inside fence\n"
        "```\n"
        "- Line B\n"
        "### Subsection\n"
        "- Sub detail\n"
        "\n"
        "## Preferences\n"
        "- Prefers short diffs\n",
        encoding="utf-8",
    )
    cfg = config.load_config(root=root, cwd=tmp_path)

    # 1. Exact citation + context expansion
    r_ctx = retrieve.get_memory("memory/people/alex.md#L9", cfg=cfg, context=1)
    assert r_ctx["path"] == "memory/people/alex.md"
    assert r_ctx["tier"] == "entity"
    assert r_ctx["start_line"] == 8 and r_ctx["end_line"] == 10
    assert r_ctx["citation"] == "memory/people/alex.md#L8-L10"
    assert r_ctx["frontmatter"]["aliases"] == ["Alex", "アレックス"]
    assert "## Collaboration Notes" in r_ctx["text"] and "- Line A" in r_ctx["text"]

    # 2. Enclosing section ignores fenced `## Fake heading` and includes nested `### Subsection`
    r_sec = retrieve.get_memory("memory/people/alex.md:9", cfg=cfg, section=True)
    assert r_sec["heading"] == "Collaboration Notes"
    assert r_sec["heading_path"] == "Alex Rivera > Collaboration Notes"
    assert r_sec["start_line"] == 8 and r_sec["end_line"] == 15
    assert "## Fake heading inside fence" in r_sec["text"]
    assert "### Subsection" in r_sec["text"]
    assert "## Preferences" not in r_sec["text"]

    # 3. Heading query by title or heading_path
    r_hd = retrieve.get_memory("memory/people/alex.md", cfg=cfg, heading="Preferences")
    assert r_hd["start_line"] == 17 and r_hd["end_line"] == 18
    assert "- Prefers short diffs" in r_hd["text"]

    # 4. Bank tier & MEMORY.md evergreen tier
    assert retrieve.get_memory("MEMORY.md", cfg=cfg)["tier"] == "evergreen"
    assert retrieve.get_memory("memory/bank/world.md", cfg=cfg)["tier"] == "bank"

    # 5. Character cap truncates cleanly on line boundary
    r_trunc = retrieve.get_memory("memory/people/alex.md", cfg=cfg, max_chars=40)
    assert r_trunc["truncated"] is True
    assert len(r_trunc["text"]) <= 40
    assert r_trunc["end_line"] < r_trunc["total_lines"]

    # 6. Out-of-range line and unknown heading errors
    with pytest.raises(IndexError):
        retrieve.get_memory("memory/people/alex.md:999", cfg=cfg)
    with pytest.raises(ValueError, match="Heading not found"):
        retrieve.get_memory("memory/people/alex.md", cfg=cfg, heading="Does Not Exist")


def test_get_memory_rejects_traversal_symlinks_excluded_dirs_and_non_md(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    (mem / "index").mkdir(parents=True)
    (root / ".mboost").mkdir(parents=True)
    (root / "MEMORY.md").write_text("# Root\n", encoding="utf-8")
    (mem / "2026-12-01.md").write_text("# Daily\nhello\n", encoding="utf-8")
    (mem / "secret.txt").write_text("not markdown\n", encoding="utf-8")
    (mem / "index" / "internal.md").write_text("excluded\n", encoding="utf-8")
    (root / ".mboost" / "report.md").write_text("tool state\n", encoding="utf-8")

    outside = tmp_path / "outside.md"
    outside.write_text("# Outside Secret\n", encoding="utf-8")
    (mem / "escape.md").symlink_to(outside)

    cfg = config.load_config(root=root, cwd=tmp_path)

    for bad in (
        "../outside.md",
        str(outside),
        "memory/escape.md",
        "memory/secret.txt",
        "memory/index/internal.md",
        ".mboost/report.md",
    ):
        with pytest.raises(ValueError):
            retrieve.get_memory(bad, cfg=cfg)

    with pytest.raises(FileNotFoundError):
        retrieve.get_memory("memory/missing.md", cfg=cfg)

    # Escaping default MEMORY.md symlink is rejected by retrieve as well
    vault2 = tmp_path / "vault2"
    (vault2 / "memory").mkdir(parents=True)
    (vault2 / "MEMORY.md").symlink_to(outside)
    cfg2 = config.load_config(root=vault2, cwd=tmp_path)
    with pytest.raises(ValueError, match="outside configured memory corpus"):
        retrieve.get_memory("MEMORY.md", cfg=cfg2)


def test_get_memory_end_line_only_empty_file_and_frontmatter_only_section(tmp_path):
    root = tmp_path / "vault"
    mem = root / "memory"
    mem.mkdir(parents=True)
    note = mem / "lines.md"
    note.write_text("L1\nL2\nL3\nL4\nL5\n", encoding="utf-8")
    empty = mem / "empty.md"
    empty.write_text("", encoding="utf-8")
    fm_only = mem / "fm.md"
    fm_only.write_text("---\ntitle: Only FM\nsummary: Just metadata\n---\n", encoding="utf-8")
    cfg = config.load_config(root=root, cwd=tmp_path)

    # end_line alone defaults start_line to 1
    r_end = retrieve.get_memory("memory/lines.md", cfg=cfg, end_line=3)
    assert r_end["start_line"] == 1 and r_end["end_line"] == 3 and r_end["text"] == "L1\nL2\nL3"

    # Empty file validates explicit line arguments before returning
    assert retrieve.get_memory("memory/empty.md", cfg=cfg)["text"] == ""
    with pytest.raises(ValueError):
        retrieve.get_memory("memory/empty.md", cfg=cfg, start_line=0)
    with pytest.raises(IndexError):
        retrieve.get_memory("memory/empty.md", cfg=cfg, start_line=1)

    # Frontmatter-only note expands section cleanly to 1..fm_end
    r_fm = retrieve.get_memory("memory/fm.md#L1-L4", cfg=cfg, section=True)
    assert r_fm["start_line"] == 1 and r_fm["end_line"] == 4 and "Only FM" in r_fm["text"]
