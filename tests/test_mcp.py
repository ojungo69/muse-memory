"""Offline tests for mboost.mcp_server (stdio JSON-RPC 2.0, tools, stdout purity, error isolation)."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from mboost import config, db, embeddings, mcp_server

REPO_ROOT = Path(__file__).resolve().parent.parent


def _setup_corpus(tmp_path: Path, monkeypatch) -> config.AppConfig:
    root = tmp_path / "vault"
    (root / "memory" / "bank").mkdir(parents=True)
    (root / "memory" / "people").mkdir(parents=True)
    (root / "MEMORY.md").write_text(
        "# Memory\n"
        "- ⏳ OPEN (due: 2026-12-01) Ship release notes\n"
        "- Updated 2026-12-05\n",
        encoding="utf-8",
    )
    (root / "memory" / "bank" / "world.md").write_text(
        "# World\n- Northwind uses 14-day backups.\n- ⏳ OPEN (due: 2026-11-01) Bank copy of task\n",
        encoding="utf-8",
    )
    (root / "memory" / "people" / "alex.md").write_text(
        "---\nsummary: Technical writer\naliases: [アレックス]\n---\n# Alex\n## Notes\n- Prefers concise reviews.\n",
        encoding="utf-8",
    )
    (root / "memory" / "2026-12-05.md").write_text(
        "# 2026-12-05\n- Discussed backup alerting with Alex.\n",
        encoding="utf-8",
    )

    spec = config.ModelSpec("dummy", "example/dummy", "example/dummy", "onnx/m.onnx", "tokenizer.json", dim=4)
    cfg = config.load_config(root=root, cwd=tmp_path)
    mdir, onnx_p, tok_p = embeddings.model_cache_paths(spec, cache_dir=cfg.model_cache)
    mdir.mkdir(parents=True, exist_ok=True)
    onnx_p.write_bytes(b"onnx")
    tok_p.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(config, "active_model_spec", lambda key=None: spec)

    def fake_embed(texts, *, role="passage", spec=None, cache_dir=None, threads=None, cfg=None):
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            out.append(embeddings.normalize_vector(np.array([(b - 128) / 128.0 for b in h[:4]], dtype=np.float32)))
        return out

    monkeypatch.setattr(embeddings, "embed_texts", fake_embed)
    db.index_files(cfg=cfg, verbose=False)
    return cfg


def _roundtrip(cfg: config.AppConfig, messages: list[str | dict]) -> tuple[list[dict], str]:
    raw_in = "\n".join(m if isinstance(m, str) else json.dumps(m) for m in messages) + "\n"
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    mcp_server.serve_stdio(cfg, stdin=io.StringIO(raw_in), stdout=out_buf, stderr=err_buf)
    lines = [ln for ln in out_buf.getvalue().splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines], err_buf.getvalue()


def test_mcp_lifecycle_tools_and_all_four_handlers(tmp_path, monkeypatch):
    cfg = _setup_corpus(tmp_path, monkeypatch)

    responses, _ = _roundtrip(
        cfg,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "memory_search", "arguments": {"query": "アレックス", "explain": True}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "memory_get", "arguments": {"target": "memory/people/alex.md#L6", "section": True}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "memory_lint", "arguments": {"today": "2026-12-08"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "memory_status", "arguments": {"check_fts": True}},
            },
        ],
    )
    # Notification emits no response -> 7 responses total
    assert [r["id"] for r in responses] == [1, 2, 3, 4, 5, 6, 7]

    # 1. initialize
    assert responses[0]["result"]["protocolVersion"] == "2025-11-25"
    assert responses[0]["result"]["serverInfo"]["name"] == "muse-memory"

    # 2. ping
    assert responses[1]["result"] == {}

    # 3. tools/list: all 4 read-only tools
    tools = responses[2]["result"]["tools"]
    assert [t["name"] for t in tools] == ["memory_search", "memory_get", "memory_lint", "memory_status"]
    assert all(t["annotations"]["readOnlyHint"] is True and t["annotations"]["destructiveHint"] is False for t in tools)

    # 4. memory_search finds entity by Japanese frontmatter alias + includes citation & explain
    s_res = responses[3]["result"]
    assert s_res["isError"] is False
    s_data = s_res["structuredContent"]
    assert s_data["count"] >= 1
    assert s_data["results"][0]["path"] == "memory/people/alex.md"
    assert s_data["results"][0]["tier"] == "entity"
    assert s_data["results"][0]["citation"].startswith("memory/people/alex.md#L")
    assert "tier_boost" in s_data["results"][0]["explain"]

    # 5. memory_get expands section cleanly
    g_data = responses[4]["result"]["structuredContent"]
    assert g_data["heading"] == "Notes"
    assert "Prefers concise reviews." in g_data["text"]

    # 6. memory_lint excludes bank/ by default and includes health
    l_data = responses[5]["result"]["structuredContent"]
    assert l_data["summary"]["open_overdue_or_today"] == 1
    assert all("bank/" not in it["path"] for it in l_data["items"])
    assert "health" in l_data

    # 7. memory_status reports FTS OK and health
    st_data = responses[6]["result"]["structuredContent"]
    assert st_data["index"]["fts_ok"] is True
    assert st_data["health"]["consolidation"]["daily_files"] == 1


def test_mcp_error_isolation_auto_refresh_and_stdout_purity(tmp_path, monkeypatch):
    cfg = _setup_corpus(tmp_path, monkeypatch)
    # Modify a file so memory_search triggers incremental auto-refresh
    new_daily = cfg.root / "memory" / "2026-12-06.md"
    new_daily.write_text("# 2026-12-06\n- Fresh canary token MCP-REFRESH-OK.\n", encoding="utf-8")

    # Inject a stray stdout print inside hybrid_search to confirm MCP stdout stream stays pure JSON-RPC
    orig_search = mcp_server.search.hybrid_search

    def noisy_search(*args, **kwargs):
        print("stray debug line")
        return orig_search(*args, **kwargs)

    monkeypatch.setattr(mcp_server.search, "hybrid_search", noisy_search)

    responses, err_text = _roundtrip(
        cfg,
        [
            "{not valid json",
            {"jsonrpc": "2.0", "id": 1, "method": "unknown/method"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "memory_get", "arguments": {"target": "../escape.md"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "memory_search", "arguments": {"query": "MCP-REFRESH-OK", "tier": "daily"}},
            },
        ],
    )
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["error"]["code"] == -32601
    assert responses[2]["error"]["code"] == -32602
    assert responses[3]["result"]["isError"] is True
    assert "outside configured memory corpus" in responses[3]["result"]["content"][0]["text"]
    assert responses[4]["result"]["isError"] is False
    assert responses[4]["result"]["structuredContent"]["refreshed"] is True
    assert responses[4]["result"]["structuredContent"]["results"][0]["path"] == "memory/2026-12-06.md"
    assert "stray debug line" in err_text


def test_mcp_strict_jsonrpc_and_malformed_search_args_keep_server_alive(tmp_path, monkeypatch):
    cfg = _setup_corpus(tmp_path, monkeypatch)
    responses, _ = _roundtrip(
        cfg,
        [
            '{"jsonrpc":"2.0","id":NaN,"method":"ping"}',
            {"jsonrpc": "2.0", "id": {"bad": 1}, "method": "ping"},
            {"jsonrpc": "2.0", "id": True, "method": "ping"},
            {"jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "memory_search", "arguments": {"query": "Alex", "path": ["people/"]}},
            },
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "memory_search", "arguments": {"query": "Alex", "bogus_flag": True}},
            },
            {"jsonrpc": "2.0", "id": 12, "method": "ping"},
        ],
    )
    # Notification `initialize` produces no response -> 6 responses total
    assert len(responses) == 6
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["error"]["code"] == -32600 and responses[1]["id"] is None
    assert responses[2]["error"]["code"] == -32600 and responses[2]["id"] is None
    assert responses[3]["id"] == 10 and responses[3]["result"]["isError"] is True
    assert responses[4]["id"] == 11 and responses[4]["result"]["isError"] is True
    assert responses[5] == {"jsonrpc": "2.0", "id": 12, "result": {}}


def test_mcp_cli_subprocess_smoke(tmp_path):
    root = tmp_path / "vault"
    (root / "memory").mkdir(parents=True)
    (root / "MEMORY.md").write_text("# Smoke\nHello Muse.\n", encoding="utf-8")

    req = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "memory_get", "arguments": {"target": "MEMORY.md"}}})
        + "\n"
    )
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "memory_boost.py"), "mcp", "--root", str(root)],
        input=req,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0]["result"]["serverInfo"]["name"] == "muse-memory"
    assert "Hello Muse." in lines[1]["result"]["structuredContent"]["text"]


def test_mcp_isolates_runtime_error_from_embeddings(tmp_path, monkeypatch):
    cfg = _setup_corpus(tmp_path, monkeypatch)

    def _boom(*args, **kwargs):
        raise RuntimeError("downloaded model file is empty")

    monkeypatch.setattr(mcp_server.search, "hybrid_search", _boom)
    responses, _ = _roundtrip(
        cfg,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_search", "arguments": {"query": "Alex"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "memory_get", "arguments": {"target": "MEMORY.md"}},
            },
        ],
    )
    assert len(responses) == 3
    assert responses[1]["id"] == 2
    assert responses[1]["result"]["isError"] is True
    assert "downloaded model file is empty" in responses[1]["result"]["content"][0]["text"]
    assert responses[2]["id"] == 3
    assert responses[2]["result"]["isError"] is False
    assert "Ship release notes" in responses[2]["result"]["structuredContent"]["text"]
