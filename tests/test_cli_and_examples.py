"""End-to-end offline tests for mboost.cli, examples/corpus, --out guard (standard + flat), and wrapper."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mboost import cli, config, embeddings

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CORPUS = REPO_ROOT / "examples" / "corpus"


def _patch_offline_embeddings(monkeypatch, cache_dir: Path) -> config.ModelSpec:
    spec = config.ModelSpec("dummy", "example/dummy", "example/dummy", "onnx/m.onnx", "tokenizer.json", dim=4)
    mdir, onnx_p, tok_p = embeddings.model_cache_paths(spec, cache_dir=cache_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    onnx_p.write_bytes(b"onnx-stub")
    tok_p.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(config, "active_model_spec", lambda key=None: spec)

    def fake_embed(texts, *, role="passage", spec=None, cache_dir=None, threads=None, cfg=None):
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            out.append(embeddings.normalize_vector(np.array([(b - 128) / 128.0 for b in h[:4]], dtype=np.float32)))
        return out

    monkeypatch.setattr(embeddings, "embed_texts", fake_embed)
    return spec


def test_out_guard_standard_and_flat_layouts(tmp_path):
    # --- Standard layout: root/MEMORY.md + root/memory/ + root/.mboost/ ---
    root = tmp_path / "std"
    mem_dir = root / "memory"
    mem_dir.mkdir(parents=True)
    mem_file = root / "MEMORY.md"
    mem_file.write_text("ORIGINAL MEMORY", encoding="utf-8")
    existing_note = mem_dir / "2026-11-25.md"
    existing_note.write_text("ORIGINAL NOTE", encoding="utf-8")
    cfg_std = config.load_config(root=root, cwd=tmp_path)

    # 1) Direct MEMORY.md and standing context files (AGENTS.md/USER.md/SOUL.md) overwrite rejected
    with pytest.raises(ValueError, match="read-only memory file"):
        cli.safe_write_output(mem_file, "CLOBBER", cfg=cfg_std)
    assert mem_file.read_text(encoding="utf-8") == "ORIGINAL MEMORY"
    for ctx_name in ("AGENTS.md", "USER.md", "SOUL.md"):
        with pytest.raises(ValueError, match="read-only context file"):
            cli.safe_write_output(root / ctx_name, "CLOBBER", cfg=cfg_std)

    # 2) Existing note inside memory/ rejected
    with pytest.raises(ValueError, match="read-only memory directory"):
        cli.safe_write_output(existing_note, "CLOBBER", cfg=cfg_std)
    assert existing_note.read_text(encoding="utf-8") == "ORIGINAL NOTE"

    # 3) New nested file inside memory/ rejected without creating parent dir
    nested = mem_dir / "sub" / "report.md"
    with pytest.raises(ValueError, match="read-only memory directory"):
        cli.safe_write_output(nested, "CLOBBER", cfg=cfg_std)
    assert not nested.parent.exists()

    # 4) Symlink to MEMORY.md rejected
    sym_file = tmp_path / "link-to-mem.md"
    sym_file.symlink_to(mem_file)
    with pytest.raises(ValueError, match="symlink"):
        cli.safe_write_output(sym_file, "CLOBBER", cfg=cfg_std)
    assert mem_file.read_text(encoding="utf-8") == "ORIGINAL MEMORY"

    # 5) Directory symlink into memory/ rejected via realpath
    sym_dir = tmp_path / "alias-mem"
    sym_dir.symlink_to(mem_dir)
    with pytest.raises(ValueError, match="read-only memory directory"):
        cli.safe_write_output(sym_dir / "sneaky.md", "CLOBBER", cfg=cfg_std)
    assert not (mem_dir / "sneaky.md").exists()

    # 6) Any symlink target rejected even if pointing outside corpus
    safe_sym = tmp_path / "safe-link.md"
    safe_sym.symlink_to(tmp_path / "safe.md")
    with pytest.raises(ValueError, match="symlink"):
        cli.safe_write_output(safe_sym, "DATA", cfg=cfg_std)

    # 7) Directory target rejected
    out_dir = tmp_path / "existing-dir"
    out_dir.mkdir()
    with pytest.raises(ValueError, match="directory"):
        cli.safe_write_output(out_dir, "DATA", cfg=cfg_std)

    # 8) Normal path outside corpus succeeds atomically
    out_ok = tmp_path / "reports" / "lint.md"
    cli.safe_write_output(out_ok, "OK REPORT", cfg=cfg_std)
    assert out_ok.read_text(encoding="utf-8") == "OK REPORT"

    # --- Flat layout: memory_dir == root, data_dir == root/.mboost ---
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "MEMORY.md").write_text("FLAT MEMORY", encoding="utf-8")
    (flat / "notes.md").write_text("# Notes\n", encoding="utf-8")
    cfg_flat = config.load_config(root=flat, cwd=tmp_path)
    assert cfg_flat.memory_dir == flat

    # Writing directly inside flat root or unexcluded subdir is rejected
    with pytest.raises(ValueError, match="read-only memory directory"):
        cli.safe_write_output(flat / "report.md", "NOPE", cfg=cfg_flat)
    with pytest.raises(ValueError, match="read-only memory directory"):
        cli.safe_write_output(flat / "sub" / "report.md", "NOPE", cfg=cfg_flat)

    # Writing inside excluded tool-owned .mboost/ IS allowed in flat layout
    flat_ok = flat / ".mboost" / "lint-report.md"
    cli.safe_write_output(flat_ok, "FLAT REPORT", cfg=cfg_flat)
    assert flat_ok.read_text(encoding="utf-8") == "FLAT REPORT"

    # Custom data_dir inside flat root that is NOT excluded is still rejected
    cfg_unexcl = config.load_config(root=flat, data_dir=flat / "custom_data", cwd=tmp_path)
    with pytest.raises(ValueError, match="read-only memory directory"):
        cli.safe_write_output(flat / "custom_data" / "lint.md", "NOPE", cfg=cfg_unexcl)

    # Once excluded, writing into custom_data is allowed
    cfg_excl = config.load_config(root=flat, data_dir=flat / "custom_data", excluded_dirs=["custom_data"], cwd=tmp_path)
    cli.safe_write_output(flat / "custom_data" / "lint.md", "ALLOWED", cfg=cfg_excl)
    assert (flat / "custom_data" / "lint.md").read_text(encoding="utf-8") == "ALLOWED"


def test_examples_corpus_cli_end_to_end(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus"
    shutil.copytree(EXAMPLE_CORPUS, corpus)
    _patch_offline_embeddings(monkeypatch, corpus / ".mboost" / "model-cache")

    # 1. index (includes memory/bank/world.md)
    cli.main(["index", "--root", str(corpus)])
    out_idx = capsys.readouterr().out
    assert "indexed 8 file(s)" in out_idx

    # 2. hybrid search + canary token in later chunk
    cli.main(["search", "AURORA-LATER-CHUNK-OK 2026-11-25", "--root", str(corpus), "--json"])
    hits = json.loads(capsys.readouterr().out)
    assert hits and hits[0]["path"] == "memory/2026-11-25.md"

    # 3. --fts-only multilingual queries (JA 3+2, 1-char CJK, short EN, diacritics, Hangul)
    cli.main(["search", "北風クラウド 構成", "--fts-only", "--root", str(corpus), "--json"])
    mixed_hits = json.loads(capsys.readouterr().out)
    assert mixed_hits and mixed_hits[0]["path"] == "memory/2026-11-25.md"

    cli.main(["search", "税", "--fts-only", "--explain", "--root", str(corpus)])
    tax_txt = capsys.readouterr().out
    assert "bm25=0.00, idf=" in tax_txt

    cli.main(["search", "税", "--fts-only", "--explain", "--root", str(corpus), "--json"])
    tax_hits = json.loads(capsys.readouterr().out)
    assert tax_hits and tax_hits[0]["path"] == "memory/2026-11-25.md"
    assert tax_hits[0]["explain"]["fts_bm25"] == 0.0 and tax_hits[0]["explain"]["fts_short_idf"] > 0.0

    cli.main(["search", "Go CI", "--fts-only", "--root", str(corpus), "--json"])
    en_hits = json.loads(capsys.readouterr().out)
    assert en_hits and en_hits[0]["path"] == "memory/2026-12-02.md"

    cli.main(["search", "cafe munchen", "--fts-only", "--root", str(corpus), "--json"])
    eu_hits = json.loads(capsys.readouterr().out)
    assert eu_hits and eu_hits[0]["path"] == "memory/2026-12-02.md"

    cli.main(["search", "AI회의", "--fts-only", "--root", str(corpus), "--json"])
    ko_hits = json.loads(capsys.readouterr().out)
    assert ko_hits and ko_hits[0]["path"] == "memory/2026-12-02.md"

    # 4. --since + --until + --path + --tier + alias search + `mboost get`
    cli.main(["search", "Project Beacon", "--since", "2026-11-20", "--path", "people/", "--root", str(corpus), "--json"])
    filt_hits = json.loads(capsys.readouterr().out)
    assert filt_hits and all(h["path"].startswith("memory/people/") for h in filt_hits)

    cli.main(["search", "アレックス", "--tier", "entity", "--fts-only", "--root", str(corpus), "--json"])
    alias_hits = json.loads(capsys.readouterr().out)
    assert alias_hits and alias_hits[0]["path"] == "memory/people/alex-rivera.md"
    assert alias_hits[0]["tier"] == "entity" and "#L" in alias_hits[0]["citation"]

    cli.main(["search", "14-day rolling backups", "--tier", "bank", "--fts-only", "--root", str(corpus), "--json"])
    bank_hits = json.loads(capsys.readouterr().out)
    assert bank_hits and bank_hits[0]["path"] == "memory/bank/world.md" and bank_hits[0]["tier"] == "bank"

    cli.main(["get", alias_hits[0]["citation"], "--section", "--json", "--root", str(corpus)])
    got = json.loads(capsys.readouterr().out)
    assert got["path"] == "memory/people/alex-rivera.md" and "Project Beacon" in got["text"]

    # 5. lint (conventions default) & --out rejection on corpus file
    with pytest.raises(SystemExit) as exc:
        cli.main(["lint", "--root", str(corpus), "--out", str(corpus / "MEMORY.md")])
    assert exc.value.code == 2
    assert "read-only memory file" in capsys.readouterr().err

    safe_out = corpus / ".mboost" / "lint.json"
    cli.main(["lint", "--today", "2026-12-09", "--json", "--out", str(safe_out), "--root", str(corpus)])
    capsys.readouterr()
    lint_data = json.loads(safe_out.read_text(encoding="utf-8"))
    assert lint_data["mode"] == "conventions"
    assert lint_data["summary"]["open_overdue_or_today"] >= 1
    assert lint_data["summary"]["open_no_deadline"] >= 2
    assert lint_data["summary"]["upcoming_open_count"] >= 2

    # --heuristics picks up historical pending & stale lines
    cli.main(["lint", "--today", "2026-12-09", "--heuristics", "--json", "--root", str(corpus)])
    heur_data = json.loads(capsys.readouterr().out)
    assert heur_data["mode"] == "heuristics"
    assert heur_data["summary"]["stale_count"] >= 2

    # 6. lint-ack add -> list -> lint suppresses -> rm
    with pytest.raises(SystemExit) as exc:
        cli.main(["lint-ack", "add", "memory/2026-11-25.md:5", "-r", "test", "--until", "", "--root", str(corpus)])
    assert exc.value.code == 2
    capsys.readouterr()

    cli.main(["lint-ack", "add", "memory/2026-11-25.md:5", "-r", "Handled offline", "--root", str(corpus)])
    capsys.readouterr()
    cli.main(["lint", "--today", "2026-12-09", "--json", "--root", str(corpus)])
    assert json.loads(capsys.readouterr().out)["summary"]["acked_count"] == 1

    cli.main(["lint-ack", "list", "--json", "--root", str(corpus)])
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1

    cli.main(["lint-ack", "rm", listed[0]["id"], "--root", str(corpus)])
    capsys.readouterr()

    # 7. status --check-fts --json (includes Muse health diagnostics, no timer field)
    cli.main(["status", "--check-fts", "--json", "--root", str(corpus)])
    st = json.loads(capsys.readouterr().out)
    assert set(st.keys()) == {"today", "corpus", "index", "model_cache", "lint_ack", "health", "warnings"}
    assert st["corpus"]["files"] == 8
    assert st["index"]["fts_ok"] is True
    assert st["model_cache"]["ok"] is True
    assert st["lint_ack"] == {"ok": True, "active": 0, "expired": 0}
    assert st["health"]["consolidation"]["lagging"] is False
    assert st["warnings"] == []


def test_cli_error_paths_status_text_and_broken_pipe(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "vault"
    (corpus / "memory").mkdir(parents=True)
    (corpus / "MEMORY.md").write_text("# Root\n- ⏳ OPEN (due: 2026-11-01) Task\n", encoding="utf-8")
    (corpus / "memory" / "2026-11-25.md").write_text("# Log\nAurora note.\n", encoding="utf-8")
    _patch_offline_embeddings(monkeypatch, corpus / ".mboost" / "model-cache")

    # Search before index -> exit 1
    with pytest.raises(SystemExit) as exc:
        cli.main(["search", "Aurora", "--root", str(corpus)])
    assert exc.value.code == 1
    capsys.readouterr()

    # Build index with common flag placed BEFORE subcommand
    cli.main(["--root", str(corpus), "index", "--full"])
    capsys.readouterr()

    # Invalid search & config flags -> exit 2
    for bad_args in (
        ["search", "q", "--limit", "0", "--root", str(corpus)],
        ["search", "q", "--since", "not-a-date", "--root", str(corpus)],
        ["status", "--config", str(tmp_path / "missing.toml")],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(bad_args)
        assert exc.value.code == 2
        capsys.readouterr()

    # Plant .incomplete residue in model-cache and inspect text status output
    (corpus / ".mboost" / "model-cache" / "broken.incomplete").write_bytes(b"123")
    cli.main(["status", "--check-fts", "--root", str(corpus)])
    captured = capsys.readouterr()
    assert "FTS=OK" in captured.out
    assert "model-cache: WARN" in captured.out
    assert "residue" in captured.err

    # lint-ack rm nonexistent ID -> exit 1; remove --expired -> exit 0
    with pytest.raises(SystemExit) as exc:
        cli.main(["lint-ack", "rm", "nonexistent-id", "--root", str(corpus)])
    assert exc.value.code == 1
    capsys.readouterr()
    cli.main(["lint-ack", "remove", "--expired", "--root", str(corpus)])
    assert "pruned 0" in capsys.readouterr().out

    # BrokenPipeError in main exits cleanly with code 0
    monkeypatch.setattr(cli, "cmd_status", lambda a, c: (_ for _ in ()).throw(BrokenPipeError()))
    with pytest.raises(SystemExit) as exc:
        cli.main(["status", "--root", str(corpus)])
    assert exc.value.code == 0


def test_thin_wrapper_memory_boost_py_cli_help():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "memory_boost.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for cmd in ("index", "search", "models", "lint", "lint-ack", "status"):
        assert cmd in proc.stdout
    assert "multilingual-e5-small" in proc.stdout
    # Deprecated compatibility options are not exposed in the clean OSS CLI
    assert "--backend" not in proc.stdout
    assert "--ai" not in proc.stdout


def test_cli_staleness_notice_channels_invalid_toml_and_ack_variants(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "vault"
    (corpus / "memory").mkdir(parents=True)
    note = corpus / "memory" / "2026-11-25.md"
    note.write_text(
        "# Release\n"
        "- ⏳ OPEN (due: 2026-11-20) Verify checksum\n"
        "- ⏳ OPEN (due: 2026-11-21) Expired snooze demo\n",
        encoding="utf-8",
    )
    _patch_offline_embeddings(monkeypatch, corpus / ".mboost" / "model-cache")

    cli.main(["index", "--root", str(corpus)])
    capsys.readouterr()

    # Modify note so index becomes stale
    note.write_text(
        "# Release\n"
        "- ⏳ OPEN (due: 2026-11-20) Verify checksum\n"
        "- ⏳ OPEN (due: 2026-11-21) Expired snooze demo\n"
        "- Added line after indexing.\n",
        encoding="utf-8",
    )
    # Default search auto-refreshes the stale index: no notice, and the new line is searchable
    cli.main(["search", "Added line after indexing", "--json", "--root", str(corpus)])
    cap_auto = capsys.readouterr()
    assert "behind the corpus" not in cap_auto.err
    assert any("Added line after indexing" in r["text"] for r in json.loads(cap_auto.out))

    # Make it stale again for the --no-refresh notice checks
    note.write_text(
        "# Release\n"
        "- ⏳ OPEN (due: 2026-11-20) Verify checksum\n"
        "- ⏳ OPEN (due: 2026-11-21) Expired snooze demo\n"
        "- Added line after indexing.\n"
        "- Second added line.\n",
        encoding="utf-8",
    )
    # With --no-refresh, in --json mode the staleness notice goes to stderr and stdout remains pure JSON
    cli.main(["search", "Verify checksum", "--json", "--no-refresh", "--root", str(corpus)])
    cap_json = capsys.readouterr()
    assert "behind the corpus" in cap_json.err
    assert isinstance(json.loads(cap_json.out), list)

    # With --no-refresh, in text mode the staleness notice appears on stdout
    cli.main(["search", "Verify checksum", "--no-refresh", "--root", str(corpus)])
    cap_txt = capsys.readouterr()
    assert "behind the corpus" in cap_txt.out

    # lint-ack add via --path + --text + --heading + expired --until, then list --all --json
    cli.main([
        "lint-ack", "add",
        "--path", "memory/2026-11-25.md",
        "--text", "- ⏳ OPEN (due: 2026-11-21) Expired snooze demo",
        "--heading", "Release",
        "-r", "Old snooze",
        "--until", "2020-01-01",
        "--root", str(corpus),
    ])
    capsys.readouterr()
    cli.main(["lint-ack", "list", "--json", "--root", str(corpus)])
    assert json.loads(capsys.readouterr().out) == []
    cli.main(["lint-ack", "list", "--all", "--json", "--root", str(corpus)])
    all_acks = json.loads(capsys.readouterr().out)
    assert len(all_acks) == 1 and all_acks[0]["active"] is False

    # Invalid TOML exits with code 2
    bad_toml = tmp_path / "broken.toml"
    bad_toml.write_text("[corpus\nnot valid toml", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["status", "--config", str(bad_toml)])
    assert exc.value.code == 2
    assert "config error" in capsys.readouterr().err


def test_cli_unknown_model_and_console_script_alias(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["status", "--root", str(tmp_path), "--model", "nonexistent-model"])
    assert exc.value.code == 2
    assert "Unsupported embedding model" in capsys.readouterr().err

    # Verify installed console scripts work when invoked from the active environment
    bin_dir = Path(sys.executable).parent
    for exe_name in ("mboost", "muse-memory", "memory-boost"):
        exe = bin_dir / exe_name
        if exe.is_file():
            proc = subprocess.run([str(exe), "--help"], capture_output=True, text=True, check=False)
            assert proc.returncode == 0
            assert "index" in proc.stdout and "models" in proc.stdout and "status" in proc.stdout


def test_cli_models_explain_no_stale_check_and_lint_today(tmp_path, monkeypatch, capsys):
    from mboost import db

    corpus = tmp_path / "vault"
    (corpus / "memory").mkdir(parents=True)
    note = corpus / "memory" / "2026-12-01.md"
    note.write_text(
        "# Release\n"
        "- ⏳ OPEN (due: 2026-12-10) Publish v0.2.0 notes\n"
        "- Aurora checklist verification for Go CI.\n",
        encoding="utf-8",
    )

    # 1. mboost models --json and text output
    cli.main(["models", "--root", str(corpus), "--json"])
    mod_json = json.loads(capsys.readouterr().out)
    assert mod_json["default_model"] == "multilingual-e5-small"
    assert mod_json["active_model"] == "multilingual-e5-small"
    keys = [m["key"] for m in mod_json["models"]]
    assert keys == ["multilingual-e5-small", "static-multilingual", "static-embedding-japanese", "static-embedding-japanese-1024", "ruri-v3-30m", "embeddinggemma-300m"]
    assert all(m["cached"] is False for m in mod_json["models"])

    # Plant cached files for default model and verify text output reflects cached status
    spec_def = config.active_model_spec("multilingual-e5-small")
    mdir, onnx_p, tok_p = embeddings.model_cache_paths(spec_def, cache_dir=corpus / ".mboost" / "model-cache")
    mdir.mkdir(parents=True, exist_ok=True)
    onnx_p.write_bytes(b"onnx-stub")
    tok_p.write_text("{}", encoding="utf-8")

    cli.main(["models", "--root", str(corpus)])
    mod_txt = capsys.readouterr().out
    assert "# muse-memory models" in mod_txt
    assert "multilingual-e5-small [default, active]" in mod_txt
    assert "cached (" in mod_txt and "not downloaded" in mod_txt

    # 2. lint --today YYYY-MM-DD deterministic override + invalid date -> exit 2
    cli.main(["lint", "--today", "2026-12-09", "--json", "--root", str(corpus)])
    l_before = json.loads(capsys.readouterr().out)
    assert l_before["today"] == "2026-12-09"
    assert l_before["summary"]["open_overdue_or_today"] == 0
    assert l_before["summary"]["upcoming_open_count"] == 1

    cli.main(["lint", "--today", "2026-12-10", "--json", "--root", str(corpus)])
    l_due = json.loads(capsys.readouterr().out)
    assert l_due["today"] == "2026-12-10"
    assert l_due["summary"]["open_overdue_or_today"] == 1
    assert l_due["items"][0]["kind"] == "open_today"

    cli.main(["lint", "--today", "2026-12-11", "--json", "--root", str(corpus)])
    l_over = json.loads(capsys.readouterr().out)
    assert l_over["items"][0]["kind"] == "open_overdue"

    cli.main(["lint", "--today", "0001-01-01", "--json", "--root", str(corpus)])
    l_min = json.loads(capsys.readouterr().out)
    assert l_min["today"] == "0001-01-01"
    assert l_min["summary"]["upcoming_open_count"] == 1

    for bad_today in ("not-a-date", "2026-02-30", "", "20261209", "2026-W50-3", " 2026-12-09 ", " 2026-12-09", "2026-12-09 "):
        with pytest.raises(SystemExit) as exc:
            cli.main(["lint", "--today", bad_today, "--root", str(corpus)])
        assert exc.value.code == 2
        assert "Invalid --today" in capsys.readouterr().err

    # 3. search --explain (JSON & text) + --no-stale-check + single DB open
    _patch_offline_embeddings(monkeypatch, corpus / ".mboost" / "model-cache")
    cli.main(["index", "--root", str(corpus)])
    capsys.readouterr()

    # Modify file to trigger staleness
    note.write_text(
        "# Release\n"
        "- ⏳ OPEN (due: 2026-12-10) Publish v0.2.0 notes\n"
        "- Aurora checklist verification for Go CI.\n"
        "- Extra line.\n",
        encoding="utf-8",
    )

    open_count = 0
    real_open_db = db.open_db

    def counting_open_db(*a, **kw):
        nonlocal open_count
        open_count += 1
        return real_open_db(*a, **kw)

    monkeypatch.setattr(db, "open_db", counting_open_db)

    # Normal search auto-refreshes a stale index (extra DB opens), shows no notice,
    # and finds the refreshed content + explain breakdown
    cli.main(["search", "Aurora checklist", "--explain", "--root", str(corpus)])
    cap_exp = capsys.readouterr()
    assert open_count > 1
    assert "behind the corpus" not in cap_exp.out
    assert "explain: rrf=" in cap_exp.out

    # --no-refresh keeps the old behavior: single DB open + staleness notice
    note.write_text(
        "# Release\n"
        "- ⏳ OPEN (due: 2026-12-10) Publish v0.2.0 notes\n"
        "- Aurora checklist verification for Go CI.\n"
        "- Extra line.\n"
        "- Yet another line.\n",
        encoding="utf-8",
    )
    open_count = 0
    cli.main(["search", "Aurora checklist", "--explain", "--no-refresh", "--root", str(corpus)])
    cap_nr = capsys.readouterr()
    assert open_count == 1
    assert "behind the corpus" in cap_nr.out
    assert "explain: rrf=" in cap_nr.out

    # --no-stale-check skips staleness notice and still opens DB once
    open_count = 0
    cli.main(["search", "Aurora checklist", "--explain", "--no-stale-check", "--json", "--root", str(corpus)])
    cap_ns = capsys.readouterr()
    assert open_count == 1
    assert cap_ns.err == ""
    hits_exp = json.loads(cap_ns.out)
    assert hits_exp and "explain" in hits_exp[0]
    assert {"fts", "vec", "rrf", "fts_weight", "fts_bm25", "fts_short_idf"} <= set(hits_exp[0]["explain"])


def test_cli_models_active_flag_and_fts_only_model_mismatch(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "vault"
    (corpus / "memory").mkdir(parents=True)
    (corpus / "memory" / "2026-12-02.md").write_text("# Go Notes\nGo CI setup in München.\n", encoding="utf-8")

    # --model flag updates active marker in `mboost models --json`
    cli.main(["models", "--model", "ruri-v3-30m", "--root", str(corpus), "--json"])
    mod = json.loads(capsys.readouterr().out)
    assert mod["default_model"] == "multilingual-e5-small"
    assert mod["active_model"] == "ruri-v3-30m"
    by_key = {m["key"]: m for m in mod["models"]}
    assert by_key["ruri-v3-30m"]["active"] is True and by_key["ruri-v3-30m"]["default"] is False
    assert by_key["multilingual-e5-small"]["default"] is True and by_key["multilingual-e5-small"]["active"] is False

    # Build index with dummy 4d spec, then verify --fts-only succeeds even when active model differs
    _patch_offline_embeddings(monkeypatch, corpus / ".mboost" / "model-cache")
    cli.main(["index", "--root", str(corpus)])
    capsys.readouterr()

    monkeypatch.setattr(config, "active_model_spec", lambda key=None: config.get_model_specs()["ruri-v3-30m"])
    cli.main(["search", "Go", "--fts-only", "--json", "--root", str(corpus)])
    hits = json.loads(capsys.readouterr().out)
    assert hits and hits[0]["path"] == "memory/2026-12-02.md"

    with pytest.raises(SystemExit) as exc:
        cli.main(["search", "Go", "--root", str(corpus)])
    assert exc.value.code == 1
    assert "model/dim" in capsys.readouterr().err


def test_cli_blank_query_fast_path_validates_schema(tmp_path, monkeypatch, capsys):
    import sqlite3

    corpus = tmp_path / "vault"
    (corpus / "memory").mkdir(parents=True)
    (corpus / ".mboost").mkdir(parents=True)
    (corpus / "memory" / "2026-12-09.md").write_text("# Note\nHello.\n", encoding="utf-8")
    db_path = corpus / ".mboost" / "index.db"

    # Legacy/invalid DB must fail schema validation even for blank queries on --no-stale-check fast path
    c = sqlite3.connect(db_path)
    c.execute("CREATE TABLE legacy(x TEXT)")
    c.commit()
    c.close()

    for extra in (["--no-stale-check", "--fts-only"], ["--no-stale-check"]):
        with pytest.raises(SystemExit) as exc:
            cli.main(["search", " ", *extra, "--root", str(corpus)])
        assert exc.value.code == 1
        cap = capsys.readouterr()
        assert cap.out == ""
        assert "schema" in cap.err.lower()

    # Valid v4 index returns "No matches." cleanly for blank query on fast path
    _patch_offline_embeddings(monkeypatch, corpus / ".mboost" / "model-cache")
    cli.main(["index", "--full", "--root", str(corpus)])
    capsys.readouterr()
    cli.main(["search", " ", "--no-stale-check", "--fts-only", "--root", str(corpus)])
    assert capsys.readouterr().out.strip() == "No matches."



def test_cli_fts_only_stale_search_stays_warn_only(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "vault"
    (corpus / "memory").mkdir(parents=True)
    note = corpus / "memory" / "2026-11-25.md"
    note.write_text("# Release\n- Aurora checklist baseline.\n", encoding="utf-8")
    _patch_offline_embeddings(monkeypatch, corpus / ".mboost" / "model-cache")

    cli.main(["index", "--root", str(corpus)])
    capsys.readouterr()

    note.write_text("# Release\n- Aurora checklist baseline.\n- Zebra marker line.\n", encoding="utf-8")
    # --fts-only keeps the zero-download contract: it warns instead of refreshing,
    # so the new line is not yet searchable.
    cli.main(["search", "Zebra marker", "--fts-only", "--json", "--root", str(corpus)])
    cap = capsys.readouterr()
    assert "behind the corpus" in cap.err
    assert json.loads(cap.out) == []

    # A hybrid search auto-refreshes and finds it.
    cli.main(["search", "Zebra marker", "--json", "--root", str(corpus)])
    cap2 = capsys.readouterr()
    assert any("Zebra marker" in r["text"] for r in json.loads(cap2.out))
