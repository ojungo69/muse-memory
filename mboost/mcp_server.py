"""Zero-dependency stdio MCP (Model Context Protocol) JSON-RPC 2.0 server for muse-memory."""
from __future__ import annotations

import contextlib
import datetime
import json
import sqlite3
import sys
from typing import Any, TextIO

from . import __version__, config, db, lint, retrieve, search

SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

_READ_ONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "memory_search",
        "title": "Search Muse Memory",
        "description": (
            "Read-only offline multilingual hybrid search (dual FTS5 + local ONNX embeddings) "
            "over Muse Markdown memories (MEMORY.md, memory/bank/, memory/people/, daily logs). "
            "Returns ranked chunks with citations (`path#Lstart-Lend`) for follow-up via `memory_get`."
        ),
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query in any language (Japanese, English, etc.)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                "fts_only": {"type": "boolean", "default": False, "description": "Lexical-only search without loading ONNX."},
                "since": {"type": "string", "description": "Lower bound date filter (YYYY-MM-DD)."},
                "until": {"type": "string", "description": "Upper bound date filter (YYYY-MM-DD)."},
                "path": {"type": "string", "description": "Case-insensitive relative path substring filter (e.g. 'people/')."},
                "tier": {
                    "oneOf": [
                        {"type": "string", "enum": list(config.VALID_TIERS)},
                        {"type": "array", "items": {"type": "string", "enum": list(config.VALID_TIERS)}},
                    ],
                    "description": "Filter by memory tier: evergreen, bank, entity, daily, other.",
                },
                "max_per_file": {"type": "integer", "minimum": 1, "description": "Cap results returned per file."},
                "recency": {"type": "boolean", "default": True, "description": "Apply gentle recency decay to daily logs."},
                "tier_boost": {"type": "boolean", "default": True, "description": "Apply gentle priority boost to curated tiers."},
                "explain": {"type": "boolean", "default": False, "description": "Include per-result score breakdown."},
                "refresh": {"type": "boolean", "default": True, "description": "Auto-refresh stale files incrementally before searching."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_get",
        "title": "Read Muse Memory Section",
        "description": (
            "Strictly read-only retrieval of an exact citation (`path#Lstart-Lend` or `path:line`), "
            "line range, surrounding context window, or full Markdown heading section from the memory corpus."
        ),
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Corpus-relative path or citation (e.g. 'memory/2026-11-25.md#L10-L25')."},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
                "context": {"type": "integer", "minimum": 0, "default": 0, "description": "Extra lines before and after range."},
                "section": {"type": "boolean", "default": False, "description": "Return the enclosing Markdown heading section."},
                "heading": {"type": "string", "description": "Extract a specific Markdown heading section by title or heading path."},
                "max_chars": {"type": "integer", "minimum": 100, "default": 24000},
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_lint",
        "title": "Audit Memory Freshness & Health",
        "description": (
            "Read-only freshness lint (`⏳ OPEN` / `✅ DONE`, optional bilingual heuristics) "
            "and Muse memory health diagnostics (MEMORY.md context budget and consolidation lag)."
        ),
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "today": {"type": "string", "description": "Override calendar date (YYYY-MM-DD)."},
                "only_action": {"type": "boolean", "default": False},
                "only_open": {"type": "boolean", "default": False},
                "heuristics": {"type": "boolean", "default": False},
                "no_ack": {"type": "boolean", "default": False},
                "include_bank": {"type": "boolean", "default": False, "description": "Include memory/bank/ in lint scan."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_status",
        "title": "Inspect Memory Index & Health Status",
        "description": (
            "Inspect corpus file counts, SQLite index freshness, optional FTS5 integrity, "
            "ONNX model cache status, lint-ack counts, and Muse context-budget / consolidation health."
        ),
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
        "inputSchema": {
            "type": "object",
            "properties": {
                "check_fts": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {token}")


def _is_valid_jsonrpc_id(val: Any) -> bool:
    return val is None or (isinstance(val, (str, int)) and not isinstance(val, bool))


def _tool_ok(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)}],
        "structuredContent": payload,
        "isError": False,
    }


def _tool_error(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def _validate_keys(args: dict[str, Any], allowed: set[str]) -> None:
    if extra := sorted(set(args) - allowed):
        raise ValueError(f"Unexpected parameter(s): {', '.join(extra)}")


def _as_opt_str(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    raise ValueError(f"Parameter '{name}' must be a string")


def _as_bool(val: Any, default: bool, name: str) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean")


def _as_int(val: Any, default: int | None, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int | None:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer")
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}")
    return val


class MCPServer:
    """Stateless-corpus, warm-embedder stdio MCP server."""

    def __init__(
        self,
        cfg: config.AppConfig,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
    ) -> None:
        self.cfg = cfg
        self._in = sys.stdin if stdin is None else stdin
        self._out = sys.stdout if stdout is None else stdout
        self._err = sys.stderr if stderr is None else stderr

    def _call_memory_search(self, args: dict[str, Any]) -> dict[str, Any]:
        _validate_keys(
            args,
            {"query", "limit", "fts_only", "since", "until", "path", "tier", "max_per_file", "recency", "tier_boost", "explain", "refresh"},
        )
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Parameter 'query' must be a non-empty string")
        limit = _as_int(args.get("limit"), 5, "limit", min_val=1, max_val=50)
        fts_only = _as_bool(args.get("fts_only"), False, "fts_only")
        since = _as_opt_str(args.get("since"), "since")
        until = _as_opt_str(args.get("until"), "until")
        path_filter = _as_opt_str(args.get("path"), "path")
        raw_tier = args.get("tier")
        tiers: list[str] | None = None
        if raw_tier is not None:
            if isinstance(raw_tier, str):
                tiers = [t.strip() for t in raw_tier.split(",") if t.strip()]
            elif isinstance(raw_tier, list) and all(isinstance(t, str) for t in raw_tier):
                tiers = [t.strip() for t in raw_tier if t.strip()]
            else:
                raise ValueError("Parameter 'tier' must be a string or list of strings")
        max_per_file = _as_int(args.get("max_per_file"), None, "max_per_file", min_val=1)
        recency = _as_bool(args.get("recency"), True, "recency")
        tier_boost = _as_bool(args.get("tier_boost"), True, "tier_boost")
        explain = _as_bool(args.get("explain"), False, "explain")
        refresh = _as_bool(args.get("refresh"), True, "refresh")

        # Validate dates and tiers up front before touching the DB or refreshing.
        search._norm_date(since)
        search._norm_date(until)
        search._norm_tiers(tiers)

        db_path = self.cfg.db_path
        if not db_path.exists():
            raise FileNotFoundError(f"Index not found ({db_path}). Run `mboost index` first.")

        conn = db.open_db(db_path)
        db.defer_checkpoints(conn)
        refreshed = False
        stale_notice: str | None = None
        try:
            with db.read_snapshot(conn):
                db.require_current_schema(conn, spec=self.cfg.model_spec, check_model=not fts_only)
                st = db.inspect_staleness(conn, cfg=self.cfg, db_path=db_path)
                is_stale = bool(st["stale_files"] or st["deleted_files"])
                stale_notice = db.format_staleness_notice(st)
            if is_stale and refresh and not fts_only:
                conn.close()
                db.index_files(cfg=self.cfg, verbose=False, refresh_only=True)
                refreshed = True
                stale_notice = None
                conn = db.open_db(db_path)
                db.defer_checkpoints(conn)
            results = search.hybrid_search(
                conn,
                query,
                limit=limit or 5,
                fts_only=fts_only,
                since=since,
                until=until,
                path_filter=path_filter,
                tiers=tiers,
                max_per_file=max_per_file,
                recency=recency,
                tier_boost=tier_boost,
                explain=explain,
                cfg=self.cfg,
            )
        finally:
            conn.close()

        payload: dict[str, Any] = {
            "query": query,
            "count": len(results),
            "refreshed": refreshed,
            "results": results,
        }
        if stale_notice:
            payload["stale_notice"] = stale_notice
        return payload

    def _call_memory_get(self, args: dict[str, Any]) -> dict[str, Any]:
        _validate_keys(args, {"target", "start_line", "end_line", "context", "section", "heading", "max_chars"})
        target = args.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("Parameter 'target' must be a non-empty string")
        start_line = _as_int(args.get("start_line"), None, "start_line", min_val=1)
        end_line = _as_int(args.get("end_line"), None, "end_line", min_val=1)
        context = _as_int(args.get("context"), 0, "context", min_val=0) or 0
        section = _as_bool(args.get("section"), False, "section")
        heading = _as_opt_str(args.get("heading"), "heading")
        max_chars = _as_int(args.get("max_chars"), 24_000, "max_chars", min_val=100) or 24_000
        return retrieve.get_memory(
            target,
            cfg=self.cfg,
            start_line=start_line,
            end_line=end_line,
            context=context,
            section=section,
            heading=heading,
            max_chars=max_chars,
        )

    def _call_memory_lint(self, args: dict[str, Any]) -> dict[str, Any]:
        _validate_keys(args, {"today", "only_action", "only_open", "heuristics", "no_ack", "include_bank"})
        today_val: datetime.date | None = None
        raw_today = args.get("today")
        if raw_today is not None:
            if not isinstance(raw_today, str):
                raise ValueError("Parameter 'today' must be a YYYY-MM-DD string")
            today_val = datetime.date.fromisoformat(raw_today)
            if today_val.isoformat() != raw_today:
                raise ValueError(f"Invalid 'today' date (expected YYYY-MM-DD): {raw_today}")
        only_action = _as_bool(args.get("only_action"), False, "only_action")
        only_open = _as_bool(args.get("only_open"), False, "only_open")
        heuristics = _as_bool(args.get("heuristics"), False, "heuristics")
        no_ack = _as_bool(args.get("no_ack"), False, "no_ack")
        include_bank = _as_bool(args.get("include_bank"), False, "include_bank")
        data = lint.collect_lint(
            cfg=self.cfg,
            today=today_val,
            ack_file=None if no_ack else self.cfg.lint_ack_file,
            no_ack=no_ack,
            heuristics=heuristics,
            only_open=only_open,
            include_bank=include_bank,
        )
        return json.loads(lint.render_lint_json(data, only_action=only_action, only_open=only_open))

    def _call_memory_status(self, args: dict[str, Any]) -> dict[str, Any]:
        _validate_keys(args, {"check_fts"})
        check_fts = _as_bool(args.get("check_fts"), False, "check_fts")
        return lint.collect_status(self.cfg, check_fts=check_fts)

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request")
        is_notification = "id" not in msg
        req_id = msg.get("id")
        if not is_notification and not _is_valid_jsonrpc_id(req_id):
            return _jsonrpc_error(None, -32600, "Invalid Request: invalid id")
        if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return None if is_notification else _jsonrpc_error(req_id, -32600, "Invalid Request")

        method = msg["method"]
        params = msg.get("params")
        if params is not None and not isinstance(params, dict):
            return None if is_notification else _jsonrpc_error(req_id, -32602, "Invalid params: expected object")
        params = params or {}

        if method in ("notifications/initialized", "notifications/cancelled"):
            return None
        if method == "initialize":
            if is_notification:
                return None
            req_ver = params.get("protocolVersion")
            chosen = req_ver if (isinstance(req_ver, str) and req_ver in SUPPORTED_PROTOCOL_VERSIONS) else LATEST_PROTOCOL_VERSION
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": chosen,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "muse-memory", "version": __version__},
                },
            )
        if method == "ping":
            return None if is_notification else _jsonrpc_result(req_id, {})
        if method == "tools/list":
            return None if is_notification else _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})
        if method == "tools/call":
            if is_notification:
                return None
            name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(name, str):
                return _jsonrpc_error(req_id, -32602, "Invalid params: missing tool name")
            if arguments is None:
                arguments = {}
            elif not isinstance(arguments, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params: tool arguments must be an object")

            handlers = {
                "memory_search": self._call_memory_search,
                "memory_get": self._call_memory_get,
                "memory_lint": self._call_memory_lint,
                "memory_status": self._call_memory_status,
            }
            handler = handlers.get(name)
            if handler is None:
                return _jsonrpc_error(req_id, -32602, f"Unknown tool: {name}")

            # Protect stdio JSON-RPC stream: redirect any stray stdout writes to stderr during tool execution.
            with contextlib.redirect_stdout(self._err):
                try:
                    payload = handler(arguments)
                except (ValueError, FileNotFoundError, IndexError, sqlite3.Error, OSError) as exc:
                    return _jsonrpc_result(req_id, _tool_error(f"{name} error: {exc}"))
            return _jsonrpc_result(req_id, _tool_ok(payload))

        if is_notification:
            return None
        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def serve(self) -> None:
        for raw_line in self._in:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line, parse_constant=_reject_json_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                resp = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
            else:
                resp = self.handle_message(msg)
            if resp is not None:
                self._out.write(json.dumps(resp, ensure_ascii=False, allow_nan=False) + "\n")
                self._out.flush()


def serve_stdio(
    cfg: config.AppConfig,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    MCPServer(cfg, stdin=stdin, stdout=stdout, stderr=stderr).serve()
