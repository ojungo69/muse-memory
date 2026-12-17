"""Offline tests for mboost.config (3-layer precedence, flat layout, ModelSpec, CPU variant, threads)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from mboost import chunking, config


def test_default_layout_and_zero_env_mutation(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost,[::1]")
    root = tmp_path.resolve()
    (root / "memory").mkdir()
    (root / "MEMORY.md").write_text("# Overview\n", encoding="utf-8")
    (root / "memory" / "2026-11-25.md").write_text("# Daily\n", encoding="utf-8")

    # Importing/calling config never rewrites caller environment variables
    assert os.environ["NO_PROXY"] == "localhost,[::1]"

    for key in list(os.environ):
        if key.startswith("MBOOST_"):
            monkeypatch.delenv(key, raising=False)

    cfg = config.load_config(cwd=root)
    assert cfg.root == root
    assert cfg.memory_dir == root / "memory"
    assert cfg.memory_file == root / "MEMORY.md"
    assert cfg.data_dir == root / ".mboost"
    assert cfg.model_cache == root / ".mboost" / "model-cache"
    assert cfg.db_path == root / ".mboost" / "index.db"
    assert cfg.lint_ack_file == root / ".mboost" / "lint-ack.json"
    assert cfg.model_key == "multilingual-e5-small"
    assert cfg.model_spec.dim == 384
    assert config.SCHEMA_VERSION == 5
    assert {"index", ".mboost", ".git"} <= cfg.excluded_dirs
    assert "bank" not in cfg.excluded_dirs
    assert "bank" in cfg.lint_excluded_dirs
    assert cfg.context_budget_chars == config.DEFAULT_CONTEXT_BUDGET_CHARS
    assert cfg.consolidation_lag_days == config.DEFAULT_CONSOLIDATION_LAG_DAYS
    assert cfg.recency_half_life_days == config.DEFAULT_RECENCY_HALF_LIFE_DAYS
    assert [chunking.rel_display(p, root=cfg.root) for p in chunking.target_files(cfg)] == [
        "MEMORY.md",
        "memory/2026-11-25.md",
    ]


def test_precedence_cli_over_env_over_toml_over_defaults(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("MBOOST_"):
            monkeypatch.delenv(key, raising=False)

    root = tmp_path.resolve()
    for name in ("notes_toml", "notes_env", "notes_cli"):
        (root / name).mkdir()
    (root / "mboost.toml").write_text(
        '[corpus]\n'
        'memory_dir = "./notes_toml"\n'
        'memory_file = ""\n'
        'exclude_dirs = ["archive"]\n'
        'max_chunk_chars = 900\n'
        '[storage]\n'
        'data_dir = "./toml_data"\n'
        'model_cache = "./toml_cache"\n'
        '[search]\n'
        'model = "ruri-v3-30m"\n'
        'local_threads = 3\n',
        encoding="utf-8",
    )

    # 1. TOML overrides defaults
    cfg_toml = config.load_config(cwd=root)
    assert cfg_toml.memory_dir == root / "notes_toml"
    assert cfg_toml.memory_file is None
    assert cfg_toml.data_dir == root / "toml_data"
    assert cfg_toml.model_cache == root / "toml_cache"
    assert cfg_toml.max_chunk_chars == 900
    assert cfg_toml.model_key == "ruri-v3-30m"
    assert cfg_toml.local_threads == 3
    assert {"index", ".mboost", ".git", "archive"} <= cfg_toml.excluded_dirs

    # 2. MBOOST_* env vars override TOML
    monkeypatch.setenv("MBOOST_MEMORY_DIR", str(root / "notes_env"))
    monkeypatch.setenv("MBOOST_MEMORY_FILE", str(root / "SUMMARY.md"))
    monkeypatch.setenv("MBOOST_DATA_DIR", str(root / "env_data"))
    monkeypatch.setenv("MBOOST_MODEL_CACHE", str(root / "env_cache"))
    monkeypatch.setenv("MBOOST_EXCLUDE_DIRS", "drafts,scratch")
    monkeypatch.setenv("MBOOST_MAX_CHUNK_CHARS", "750")
    monkeypatch.setenv("MBOOST_MODEL", "static-embedding-japanese")
    monkeypatch.setenv("MBOOST_LOCAL_THREADS", "4")

    cfg_env = config.load_config(cwd=root)
    assert cfg_env.memory_dir == root / "notes_env"
    assert cfg_env.memory_file == root / "SUMMARY.md"
    assert cfg_env.data_dir == root / "env_data"
    assert cfg_env.model_cache == root / "env_cache"
    assert cfg_env.max_chunk_chars == 750
    assert cfg_env.model_key == "static-embedding-japanese"
    assert cfg_env.local_threads == 4
    assert {"archive", "drafts", "scratch"} <= cfg_env.excluded_dirs

    # 3. Explicit CLI args override env and TOML
    cfg_cli = config.load_config(
        cwd=root,
        memory_dir=root / "notes_cli",
        memory_file="",
        data_dir=root / "cli_data",
        excluded_dirs=["private"],
        model="ruri-v3-30m",
        threads=2,
    )
    assert cfg_cli.memory_dir == root / "notes_cli"
    assert cfg_cli.memory_file is None
    assert cfg_cli.data_dir == root / "cli_data"
    assert cfg_cli.model_key == "ruri-v3-30m"
    assert cfg_cli.local_threads == 2
    assert "private" in cfg_cli.excluded_dirs


def test_explicit_config_missing_and_auto_discovery_order(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("MBOOST_"):
            monkeypatch.delenv(key, raising=False)

    work = tmp_path / "work"
    sub = work / "corpus_a"
    sub.mkdir(parents=True)
    (work / "mboost.toml").write_text('[search]\nmodel = "ruri-v3-30m"\n', encoding="utf-8")
    (sub / "mboost.toml").write_text('[search]\nmodel = "static-embedding-japanese"\n', encoding="utf-8")

    # <root>/mboost.toml takes precedence over ./mboost.toml
    cfg = config.load_config(root=sub, cwd=work)
    assert cfg.model_key == "static-embedding-japanese"

    with pytest.raises(FileNotFoundError, match="Config file not found"):
        config.load_config(config_file=work / "does-not-exist.toml", cwd=work)


def test_flat_root_layout_and_zero_config_non_flat(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("MBOOST_"):
            monkeypatch.delenv(key, raising=False)

    work = tmp_path.resolve()
    # Zero-config cwd without memory/ stays <cwd>/memory even if README.md exists
    (work / "README.md").write_text("# Repo\n", encoding="utf-8")
    cfg_zero = config.load_config(cwd=work)
    assert cfg_zero.memory_dir == work / "memory"

    # Explicit --root pointing to a flat directory of *.md files switches to flat layout
    flat = work / "aurora-notes"
    flat.mkdir()
    (flat / "MEMORY.md").write_text("# Summary\n", encoding="utf-8")
    (flat / "roadmap.md").write_text("# Roadmap\n", encoding="utf-8")
    (flat / "index").mkdir()
    (flat / "index" / "skip.md").write_text("ignored", encoding="utf-8")
    (flat / "bank").mkdir()
    (flat / "bank" / "world.md").write_text("# World\nsearchable bank\n", encoding="utf-8")
    (flat / ".mboost").mkdir()
    (flat / ".mboost" / "lint-report.md").write_text("ignored", encoding="utf-8")

    cfg_flat = config.load_config(root=flat, cwd=work)
    assert cfg_flat.memory_dir == flat
    rels = [chunking.rel_display(p, root=cfg_flat.root) for p in chunking.target_files(cfg_flat)]
    # MEMORY.md is NOT duplicated, .mboost/ + index/ are skipped, and bank/ IS indexed by default
    assert rels == ["MEMORY.md", "bank/world.md", "roadmap.md"]


def test_static_japanese_1024_shares_cache_dir(tmp_path):
    from mboost import embeddings

    specs = config.get_model_specs()
    s512 = specs["static-embedding-japanese"]
    s1024 = specs["static-embedding-japanese-1024"]
    assert s1024.dim == 1024 and s1024.repo_id == s512.repo_id and s1024.onnx_file == s512.onnx_file
    d512, _, _ = embeddings.model_cache_paths(s512, tmp_path)
    d1024, _, _ = embeddings.model_cache_paths(s1024, tmp_path)
    assert d512 == d1024


def test_model_specs_switching_and_validation(monkeypatch):
    monkeypatch.delenv("MBOOST_MODEL", raising=False)
    specs = config.get_model_specs()
    assert list(specs.keys()) == [
        "multilingual-e5-small",
        "static-multilingual",
        "static-embedding-japanese",
        "static-embedding-japanese-1024",
        "ruri-v3-30m",
        "embeddinggemma-300m",
    ]

    default_spec = config.active_model_spec()
    assert default_spec.key == "multilingual-e5-small"
    assert default_spec.name == "intfloat/multilingual-e5-small"
    assert default_spec.repo_id == "intfloat/multilingual-e5-small"
    assert default_spec.onnx_file == "onnx/model_qint8_avx512_vnni.onnx"
    assert default_spec.tokenizer_file == "tokenizer.json"
    assert default_spec.dim == 384
    assert default_spec.max_length == 512
    assert default_spec.query_prefix == "query: "
    assert default_spec.passage_prefix == "passage: "
    assert default_spec.pooling == "mean"
    assert default_spec.batch_size == 16
    assert default_spec.license == "MIT"
    assert default_spec.approx_size_mb == 129
    assert default_spec.languages

    sm = specs["static-multilingual"]
    assert sm.name == "sentence-transformers/static-similarity-mrl-multilingual-v1"
    assert sm.onnx_file == "onnx/model_int8.onnx"
    assert sm.tokenizer_file == "0_StaticEmbedding/tokenizer.json"
    assert sm.dim == 512
    assert sm.license == "Apache-2.0"
    assert sm.approx_size_mb == 106

    sj = specs["static-embedding-japanese"]
    assert sj.name == "hotchpotch/static-embedding-japanese"
    assert sj.dim == 512 and sj.license == "MIT"

    monkeypatch.setenv("MBOOST_MODEL", "ruri-v3-30m")
    ruri = config.active_model_spec()
    assert ruri.key == "ruri-v3-30m"
    assert ruri.dim == 256
    assert ruri.query_prefix == "検索クエリ: "
    assert ruri.passage_prefix == "検索文書: "
    assert ruri.license == "Apache-2.0"

    assert config.active_model_spec("cl-nagoya/ruri-v3-30m").key == "ruri-v3-30m"
    assert config.active_model_spec("intfloat/multilingual-e5-small").key == "multilingual-e5-small"
    with pytest.raises(ValueError, match="Unsupported embedding model"):
        config.active_model_spec("unknown-model")


@pytest.mark.parametrize(
    "machine,cpuinfo,has_cpuinfo,expected",
    [
        ("aarch64", "", False, "onnx/model_quantized_arm64.onnx"),
        ("arm64", "", False, "onnx/model_quantized_arm64.onnx"),
        ("x86_64", "flags : avx2 avx512f avx512_vnni", True, "onnx/model_quantized_avx512_vnni.onnx"),
        ("x86_64", "flags : avx2 avx512f", True, "onnx/model_quantized_avx512.onnx"),
        ("x86_64", "flags : sse4_2 avx2", True, "onnx/model_quantized_avx2.onnx"),
        ("x86_64", "flags : sse2", True, "onnx/model.onnx"),
        ("x86_64", "", False, "onnx/model.onnx"),
    ],
)
def test_select_static_onnx_variant(monkeypatch, machine, cpuinfo, has_cpuinfo, expected):
    monkeypatch.setattr(config.platform, "machine", lambda: machine)
    monkeypatch.setattr(Path, "is_file", lambda self: has_cpuinfo and str(self) == "/proc/cpuinfo")
    monkeypatch.setattr(Path, "read_text", lambda self, **kw: cpuinfo)
    assert config.select_static_onnx_variant() == expected


def test_local_threads_env_and_invalid_fallback(monkeypatch):
    monkeypatch.setenv("MBOOST_LOCAL_THREADS", "3")
    assert config.local_threads() == 3
    monkeypatch.setenv("MBOOST_LOCAL_THREADS", "not-a-number")
    assert 1 <= config.local_threads() <= 2
    assert config.local_threads(5) == 5
    # Booleans are not accepted as thread counts
    assert 1 <= config.local_threads(True) <= 2  # type: ignore[arg-type]


def test_mboost_config_env_var_and_toml_corpus_root(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("MBOOST_"):
            monkeypatch.delenv(key, raising=False)

    cfg_dir = tmp_path / "conf"
    vault = cfg_dir / "aurora-vault"
    (vault / "memory").mkdir(parents=True)
    toml_file = cfg_dir / "custom.toml"
    toml_file.write_text('[corpus]\nroot = "./aurora-vault"\n', encoding="utf-8")

    monkeypatch.setenv("MBOOST_CONFIG", str(toml_file))
    cfg = config.load_config(cwd=tmp_path)
    assert cfg.root == vault.resolve()
    assert cfg.memory_dir == (vault / "memory").resolve()


def test_toml_bool_values_ignored_and_excludes_merged(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("MBOOST_"):
            monkeypatch.delenv(key, raising=False)

    root = tmp_path.resolve()
    (root / "mboost.toml").write_text(
        '[corpus]\nmax_chunk_chars = true\nexclude_dirs = ["old"]\n'
        '[search]\nlocal_threads = false\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("MBOOST_EXCLUDE_DIRS", "temp")
    cfg = config.load_config(cwd=root, excluded_dirs=["scratch"])
    assert cfg.max_chunk_chars == config.DEFAULT_MAX_CHUNK_CHARS
    assert 1 <= cfg.local_threads <= 2
    assert {"index", ".mboost", ".git", "old", "temp", "scratch"} <= cfg.excluded_dirs


def test_lint_and_recency_config_precedence(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("MBOOST_"):
            monkeypatch.delenv(key, raising=False)
    root = tmp_path.resolve()
    (root / "mboost.toml").write_text(
        "[search]\nrecency_half_life_days = 90\n"
        "[lint]\nexclude_dirs = [\"bank\", \"archive\"]\ncontext_budget_chars = 8000\nconsolidation_lag_days = 10\n",
        encoding="utf-8",
    )
    c_toml = config.load_config(cwd=root)
    assert c_toml.recency_half_life_days == 90.0
    assert c_toml.lint_excluded_dirs == frozenset({"bank", "archive"})
    assert c_toml.context_budget_chars == 8000
    assert c_toml.consolidation_lag_days == 10

    monkeypatch.setenv("MBOOST_RECENCY_HALF_LIFE_DAYS", "30")
    monkeypatch.setenv("MBOOST_LINT_EXCLUDE_DIRS", "drafts")
    monkeypatch.setenv("MBOOST_CONTEXT_BUDGET_CHARS", "5000")
    monkeypatch.setenv("MBOOST_CONSOLIDATION_LAG_DAYS", "5")
    c_env = config.load_config(cwd=root)
    assert c_env.recency_half_life_days == 30.0
    assert c_env.lint_excluded_dirs == frozenset({"drafts"})
    assert c_env.context_budget_chars == 5000
    assert c_env.consolidation_lag_days == 5

