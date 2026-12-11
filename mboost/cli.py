"""CLI entry point: index / search / models / lint / lint-ack / status + `--out` read-only corpus guard."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import re
import sqlite3
import sys
import tomllib
from pathlib import Path
from typing import AbstractSet

from . import config


def _die(msg: str, code: int = 1) -> None:
    print(msg, file=sys.stderr)
    sys.exit(code)


def _config_from_args(args) -> config.AppConfig:
    excl = getattr(args, "exclude", None)
    return config.load_config(
        config_file=getattr(args, "config", None),
        root=getattr(args, "root", None),
        memory_dir=getattr(args, "memory_dir", None),
        memory_file=getattr(args, "memory_file", None),
        data_dir=getattr(args, "data_dir", None),
        excluded_dirs=excl if excl else None,
        model=getattr(args, "model", None),
    )


def safe_write_output(
    out_path: Path | str,
    content: str,
    *,
    cfg: config.AppConfig | None = None,
    memory_file: Path | None = None,
    memory_dir: Path | None = None,
    data_dir: Path | None = None,
    excluded_dirs: AbstractSet[str] | None = None,
) -> Path:
    target = Path(out_path).expanduser()
    if target.is_symlink():
        raise ValueError(f"--out cannot target a symlink: {target}")
    app_cfg = config.load_config() if (cfg is None and memory_file is None and memory_dir is None) else cfg
    mf = memory_file if memory_file is not None else (app_cfg.memory_file if app_cfg is not None else None)
    md = memory_dir if memory_dir is not None else (app_cfg.memory_dir if app_cfg is not None else None)
    dd = data_dir if data_dir is not None else (app_cfg.data_dir if app_cfg is not None else None)
    excl = excluded_dirs if excluded_dirs is not None else (app_cfg.excluded_dirs if app_cfg is not None else config.DEFAULT_EXCLUDED_DIRS)

    real = Path(os.path.realpath(target))
    if (target.exists() and target.is_dir()) or real.is_dir():
        raise ValueError(f"--out path is a directory, not a file: {target}")
    if mf is not None and real == Path(os.path.realpath(mf)):
        raise ValueError(f"--out cannot overwrite read-only memory file: {target} (-> {real})")
    if md is not None:
        md_real = Path(os.path.realpath(md))
        if real == md_real or real.is_relative_to(md_real):
            in_excluded_data_dir = False
            if dd is not None:
                dd_real = Path(os.path.realpath(dd))
                if dd_real != md_real and dd_real.is_relative_to(md_real) and real != dd_real and real.is_relative_to(dd_real):
                    in_excluded_data_dir = dd_real.relative_to(md_real).parts[0] in excl
            if not in_excluded_data_dir:
                raise ValueError(f"--out cannot write inside read-only memory directory: {target} (-> {real})")
    config.atomic_write_text(target, content)
    return target


def _fmt_ack_loc(e: dict) -> str:
    return (
        e.get("path", "")
        + (f" [{e['heading_path']}]" if e.get("heading_path") else "")
        + (f" (#{e['occurrence']})" if (e.get("occurrence") or 0) > 1 else "")
    ).strip()


def cmd_index(args, cfg: config.AppConfig) -> None:
    from . import db

    try:
        db.index_files(cfg=cfg, full=args.full)
    except (OSError, ValueError, sqlite3.Error) as exc:
        _die(f"index error: {exc}", 1)


def cmd_search(args, cfg: config.AppConfig) -> None:
    from . import db, search

    db_path = cfg.db_path
    if not db_path.exists():
        _die(f"Index not found ({db_path}). Run `mboost index` first.", 1)
    if args.limit <= 0:
        _die("--limit must be >= 1.", 2)
    since_val = args.since
    if since_val:
        try:
            since_val = datetime.date.fromisoformat(since_val.strip()).isoformat()
        except ValueError:
            _die(f"Invalid --since date (expected YYYY-MM-DD): {since_val}", 2)
    try:
        conn = db.open_db(db_path)
        db.defer_checkpoints(conn)
        try:
            if not args.no_stale_check:
                stale, notice = False, None
                with db.read_snapshot(conn):
                    db.require_current_schema(conn, spec=cfg.model_spec, check_model=not args.fts_only)
                    try:
                        st = db.inspect_staleness(conn, cfg=cfg, db_path=db_path)
                        stale = bool(st["stale_files"] or st["deleted_files"])
                        notice = db.format_staleness_notice(st)
                    except OSError as exc:
                        print(f"warning: could not check index staleness: {exc}", file=sys.stderr)
                if stale:
                    if args.no_refresh or args.fts_only:
                        if notice:
                            print(notice + ("" if args.json else "\n"), file=sys.stderr if args.json else sys.stdout)
                    else:
                        # Refresh incrementally under the index lock. Close this connection first and
                        # reopen after: if a concurrent `index --full` publishes a replacement database
                        # while this process waits for the lock, a kept-open handle would keep querying
                        # the old (unlinked) database and miss the fresh rows.
                        conn.close()
                        try:
                            db.index_files(cfg=cfg, verbose=False, refresh_only=True)
                        except Exception as exc:  # noqa: BLE001 - any refresh failure gets the same actionable diagnostic
                            _die(f"search auto-refresh error: {exc} (use --no-refresh to search the existing index)", 1)
                        conn = db.open_db(db_path)
                        db.defer_checkpoints(conn)
            elif not args.query or not args.query.strip():
                with db.read_snapshot(conn):
                    db.require_current_schema(conn, spec=cfg.model_spec, check_model=not args.fts_only)
            results = search.hybrid_search(
                conn,
                args.query,
                limit=args.limit,
                fts_only=args.fts_only,
                since=since_val,
                path_filter=args.path,
                explain=args.explain,
                cfg=cfg,
            )
        finally:
            conn.close()
    except (sqlite3.Error, ValueError) as exc:
        _die(f"search error: {exc}", 1)

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif not results:
        print("No matches.")
    else:
        for i, r in enumerate(results, start=1):
            snip = re.sub(r"\s+", " ", r["text"]).strip()
            exp_line = ""
            if args.explain and (ex := r.get("explain")):
                fr = f"#{ex['fts_rank']}" if ex["fts_rank"] is not None else "-"
                vr = f"#{ex['vec_rank']}" if ex["vec_rank"] is not None else "-"
                vs = f"{ex['vec_sim']:.4f}" if ex["vec_sim"] is not None else "-"
                idf_part = f", idf={ex['fts_short_idf']:.2f}" if ex.get("fts_short_idf") else ""
                exp_line = (
                    f"   explain: rrf={ex['rrf']:.4f} "
                    f"(fts={ex['fts']:.4f} [{fr}, bm25={ex['fts_bm25']:.2f}{idf_part}, w={ex['fts_weight']:.2f}]"
                    f" + vec={ex['vec']:.4f} [{vr}, cos={vs}])\n"
                )
            print(
                f"## {i}. {r['path']}:{r['start_line']}  [{r['heading']}]  (score {r['score']:.4f})\n"
                f"{exp_line}"
                f"{snip[:220] + '…' if len(snip) > 220 else snip}\n"
            )


def cmd_models(args, cfg: config.AppConfig) -> None:
    from . import embeddings

    specs = config.get_model_specs()
    items = []
    for key, sp in specs.items():
        _mdir, onnx_p, tok_p = embeddings.model_cache_paths(sp, cfg=cfg)
        missing = [p.name for p in (onnx_p, tok_p) if not (p.is_file() and p.stat().st_size > 0)]
        size_bytes = 0
        for p in (onnx_p, tok_p):
            with contextlib.suppress(OSError):
                if p.is_file():
                    size_bytes += p.stat().st_size
        items.append({
            "key": sp.key,
            "name": sp.name,
            "repo_id": sp.repo_id,
            "onnx_file": sp.onnx_file,
            "tokenizer_file": sp.tokenizer_file,
            "dim": sp.dim,
            "max_length": sp.max_length,
            "pooling": sp.pooling,
            "query_prefix": sp.query_prefix,
            "passage_prefix": sp.passage_prefix,
            "languages": sp.languages,
            "approx_size_mb": sp.approx_size_mb,
            "license": sp.license,
            "default": key == config.DEFAULT_MODEL,
            "active": key == cfg.model_key,
            "cached": not missing,
            "cache_size_bytes": size_bytes,
            "missing": missing,
        })

    if args.json:
        print(
            json.dumps(
                {
                    "default_model": config.DEFAULT_MODEL,
                    "active_model": cfg.model_key,
                    "cache_dir": str(cfg.model_cache),
                    "models": items,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    print(f"# muse-memory models (active: {cfg.model_key}, cache: {cfg.model_cache})")
    for it in items:
        tags = (["default"] if it["default"] else []) + (["active"] if it["active"] else [])
        tag_s = f" [{', '.join(tags)}]" if tags else ""
        cache_s = (
            f"cached ({it['cache_size_bytes'] / (1024 * 1024):.1f} MiB)"
            if it["cached"]
            else "not downloaded"
        )
        size_s = f"~{it['approx_size_mb']} MiB" if it["approx_size_mb"] else "n/a"
        print(f"- {it['key']}{tag_s} — {it['name']}")
        print(
            f"  {it['dim']}d | max_len={it['max_length']} | pool={it['pooling']} | "
            f"{size_s} | {it['license'] or 'n/a'} | {it['languages'] or 'n/a'} | {cache_s}"
        )


def cmd_lint(args, cfg: config.AppConfig) -> None:
    from . import lint

    today_val = None
    if args.today is not None:
        try:
            today_val = datetime.date.fromisoformat(args.today)
        except ValueError:
            today_val = None
        if today_val is None or today_val.isoformat() != args.today:
            _die(f"Invalid --today date (expected YYYY-MM-DD): {args.today}", 2)
    try:
        data = lint.collect_lint(
            cfg=cfg,
            today=today_val,
            ack_file=None if args.no_ack else cfg.lint_ack_file,
            no_ack=args.no_ack,
            heuristics=args.heuristics,
            only_open=args.only_open,
        )
    except OSError as exc:
        _die(f"lint error: {exc}", 1)
    rendered = (lint.render_lint_json if args.json else lint.render_lint_report)(
        data, only_action=args.only_action, only_open=args.only_open
    )
    if args.out:
        try:
            written = safe_write_output(args.out, rendered, cfg=cfg)
        except ValueError as exc:
            _die(f"lint error: {exc}", 2)
        except OSError as exc:
            _die(f"lint write error: {exc}", 1)
        print(
            f"lint: saved report to {written} "
            f"(mode={data['mode']}, candidates={len(data['candidates'])}, upcoming={len(data['upcoming_open'])})",
            file=sys.stderr if args.json else sys.stdout,
        )
    else:
        print(rendered, end="" if rendered.endswith("\n") else "\n")


def _resolve_ack_target(args, cfg: config.AppConfig, *, require_match: bool = True) -> tuple[str, str, str, str, int | None]:
    from . import ack

    t, aid, ap, al, at, ah, ao = args.target, args.id, args.path, args.line, args.text, args.heading, args.occurrence
    if t and not aid and not ap:
        if ":" in t and t.rsplit(":", 1)[1].isdecimal():
            ap, al = t.rsplit(":", 1)[0], int(t.rsplit(":", 1)[1])
        else:
            aid = t
    if ap and al is not None:
        k, rp, txt, hp, occ = ack.resolve_line_ack(ap, al, cfg=cfg)
        return k, rp, txt.strip(), hp, occ
    if ap and at is not None:
        k, rp, txt, hp, occ = ack.resolve_text_ack(ap, at, heading_path=ah, occurrence=ao, cfg=cfg, require_match=require_match)
        return k, rp, txt.strip(), hp or "", occ
    if aid:
        return aid.strip(), (ap or "").strip(), (at or "").strip(), (ah or "").strip(), ao
    raise ValueError("Specify a target (e.g. `path:line`, `--path` + `--line`, `--path` + `--text`, or `--id`).")


def cmd_lint_ack(args, cfg: config.AppConfig) -> None:
    from . import ack

    action, today = args.ack_cmd, datetime.date.today()
    if action == "list":
        try:
            entries = ack.load_acks(cfg=cfg, strict=True)
        except (ack.AckLoadError, OSError) as exc:
            _die(f"lint-ack list error: {exc}", 2)
        items = [
            {**e, "id": k, "active": ack.is_ack_active(e, today=today)}
            for k, e in sorted(entries.items())
            if args.all or ack.is_ack_active(e, today=today)
        ]
        if args.json:
            print(json.dumps(items, ensure_ascii=False, indent=2))
        elif not items:
            print("lint-ack: no entries")
        else:
            for it in items:
                loc = f" {_fmt_ack_loc(it)}" if _fmt_ack_loc(it) else ""
                print(f"- [{it['id']}] ({'active' if it['active'] else 'expired'}, until={it.get('until') or 'indefinite'}){loc} — {it.get('reason', '')}")
                if it.get("text"):
                    print(f"  > {it['text'][:160]}")
        return
    if action == "add":
        try:
            aid, rp, txt, hp, occ = _resolve_ack_target(args, cfg, require_match=True)
            e = ack.add_ack(
                aid,
                reason=args.reason,
                until=args.until,
                path=rp,
                text=txt,
                heading_path=hp,
                occurrence=occ,
                today=today,
                cfg=cfg,
            )
        except (ValueError, FileNotFoundError, IndexError, ack.AckLoadError, OSError) as exc:
            _die(f"lint-ack add error: {exc}", 2)
        print(f"lint-ack: added [{e['id']}] (until={e['until'] or 'indefinite'}) {_fmt_ack_loc(e)} — {e['reason']}")
        return
    if args.expired:
        try:
            pruned = ack.prune_expired_acks(today=today, cfg=cfg)
            print(f"lint-ack: pruned {pruned} expired entry(s)")
        except (ack.AckLoadError, OSError) as exc:
            _die(f"lint-ack remove error: {exc}", 2)
        return
    try:
        aid = _resolve_ack_target(args, cfg, require_match=False)[0]
        removed = ack.remove_ack(aid, cfg=cfg)
    except (ValueError, FileNotFoundError, IndexError, ack.AckLoadError, OSError) as exc:
        _die(f"lint-ack remove error: {exc}", 2)
    if removed is None:
        _die(f"lint-ack: entry not found: {aid}", 1)
    print(f"lint-ack: removed [{aid}] {removed.get('path', '')}")


def cmd_status(args, cfg: config.AppConfig) -> None:
    from . import ack, chunking, db, embeddings

    try:
        files = chunking.target_files(cfg)
    except OSError as exc:
        _die(f"status error: {exc}", 1)
    total_bytes, today, warnings = sum(p.stat().st_size for p in files if p.exists()), datetime.date.today(), []
    idx_err, idx_st = None, None
    try:
        idx_st = db.inspect_index_status(cfg=cfg, files=files, check_fts=args.check_fts)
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
        act = sum(1 for e in acks.values() if ack.is_ack_active(e, today=today))
        ack_info.update({"active": act, "expired": len(acks) - act})
    except (ack.AckLoadError, OSError) as exc:
        ack_info = {"ok": False, "error": str(exc)}
        warnings.append(f"lint-ack: {exc}")
    if idx_st and idx_st.get("over_chunk_limit"):
        warnings.append(f"chunk count ({idx_st['chunks']}) exceeds recommended limit ({config.MAX_RECOMMENDED_CHUNKS})")

    if args.json:
        print(
            json.dumps(
                {
                    "today": today.isoformat(),
                    "corpus": {"root": str(cfg.root), "files": len(files), "bytes": total_bytes},
                    "index": idx_st if idx_st is not None else {"error": idx_err},
                    "model_cache": cache_st,
                    "lint_ack": ack_info,
                    "warnings": warnings,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    print(f"# muse-memory status ({today.isoformat()})")
    print(f"corpus: {len(files)} files ({total_bytes / 1024:.1f} KiB, read-only, root={cfg.root})")
    if idx_err:
        print(f"index: ERROR ({idx_err})")
    elif not idx_st or not idx_st["exists"]:
        print(f"index: not built ({(idx_st or {}).get('path', '')})")
    else:
        ns, nd = len(idx_st["stale_files"]), len(idx_st["deleted_files"])
        fresh = "up to date" if (ns == 0 and nd == 0) else f"stale={ns}, deleted={nd}"
        fts_p = (
            ""
            if not args.check_fts
            else (
                ", FTS=OK"
                if idx_st["fts_ok"] is True
                else (", FTS=NG" if idx_st["fts_ok"] is False else f", FTS=SKIP({idx_st.get('fts_skip_reason') or 'locked'})")
            )
        )
        print(
            f"index: {idx_st['chunks']} chunks ({idx_st['model_name']} {idx_st['dim']}d, "
            f"{idx_st['size_bytes'] / (1024 * 1024):.1f} MiB, query-cache={idx_st['embed_cache']}{fts_p}) — {fresh}"
        )
    cn = ([f"missing={','.join(cache_st['missing'])}"] if cache_st["missing"] else []) + (
        [f"residue={len(cache_st['residue'])}"] if cache_st["residue"] else []
    )
    print(
        f"model-cache: {'OK' if cache_st['ok'] else 'WARN'} ({cache_st['model_key']}, "
        f"{cache_st['size_bytes'] / (1024 * 1024):.1f} MiB)" + (f" ({'; '.join(cn)})" if cn else "")
    )
    print(
        f"lint-ack: {ack_info['active']} active ({ack_info['expired']} expired)"
        if ack_info["ok"]
        else f"lint-ack: ERROR ({ack_info['error']})"
    )
    for w in warnings:
        print(f"Warning: {w}", file=sys.stderr)


def _add_common_config_args(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    d = argparse.SUPPRESS if suppress_defaults else None
    parser.add_argument("--config", default=d, metavar="PATH", help="Path to mboost.toml config file")
    parser.add_argument("--root", default=d, metavar="DIR", help="Corpus root directory (default: cwd)")
    parser.add_argument("--memory-dir", default=d, metavar="DIR", help="Markdown memory directory (default: <root>/memory)")
    parser.add_argument("--memory-file", default=d, metavar="FILE", help="Optional top-level summary file (default: <root>/MEMORY.md)")
    parser.add_argument("--data-dir", default=d, metavar="DIR", help="Tool storage directory (default: <root>/.mboost)")
    parser.add_argument("--exclude", action="append", default=d, metavar="DIR", help="Top-level directory name to exclude (repeatable)")
    model_keys = ", ".join(config.get_model_specs())
    parser.add_argument(
        "--model",
        default=d,
        metavar="KEY",
        help=f"Embedding model key (default: {config.DEFAULT_MODEL}; available: {model_keys})",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="mboost",
        description="muse-memory: Read-only offline multilingual SQLite hybrid search (dual FTS5 + local ONNX) and freshness lint for Markdown memories.",
    )
    _add_common_config_args(ap, suppress_defaults=False)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build or differentially update the local search index")
    _add_common_config_args(p_idx, suppress_defaults=True)
    p_idx.add_argument("--full", action="store_true", help="Rebuild the index from scratch via atomic staging")
    p_idx.set_defaults(func=cmd_index)

    p_srch = sub.add_parser("search", help="Hybrid search (dual FTS5 + script-aware IDF + numpy embeddings)")
    _add_common_config_args(p_srch, suppress_defaults=True)
    p_srch.add_argument("query")
    p_srch.add_argument("--limit", type=int, default=5, help="Max results to return (default: 5)")
    p_srch.add_argument("--fts-only", action="store_true", help="Lexical-only search without loading ONNX/numpy")
    p_srch.add_argument("--since", default=None, metavar="YYYY-MM-DD", help="Only return chunks dated on or after YYYY-MM-DD")
    p_srch.add_argument("--path", default=None, metavar="SUBSTR", help="Only return chunks whose relative path contains SUBSTR")
    p_srch.add_argument("--explain", action="store_true", help="Include per-result lexical/vector/RRF score breakdown")
    p_srch.add_argument("--no-stale-check", action="store_true", help="Skip corpus file stat() staleness check before searching")
    p_srch.add_argument("--no-refresh", action="store_true", help="Warn about a stale index instead of refreshing it before searching")
    p_srch.add_argument("--json", action="store_true", help="Output search results as JSON")
    p_srch.set_defaults(func=cmd_search)

    p_mod = sub.add_parser("models", help="List built-in embedding model presets and local cache status")
    _add_common_config_args(p_mod, suppress_defaults=True)
    p_mod.add_argument("--json", action="store_true", help="Output model presets as JSON")
    p_mod.set_defaults(func=cmd_models)

    p_lint = sub.add_parser("lint", help="Freshness lint (default: ⏳ OPEN / ✅ DONE conventions)")
    _add_common_config_args(p_lint, suppress_defaults=True)
    p_lint.add_argument("--out", default=None, help="Write report atomically to a file outside the read-only corpus")
    p_lint.add_argument("--today", default=None, metavar="YYYY-MM-DD", help="Override local calendar date (YYYY-MM-DD) for deterministic checks")
    p_lint.add_argument("--only-action", action="store_true", help="Return only actionable items")
    p_lint.add_argument("--only-open", action="store_true", help="Return only explicit ⏳ OPEN items")
    p_lint.add_argument("--heuristics", action="store_true", help="Include legacy date+pending heuristics and 30d stale scan")
    p_lint.add_argument("--no-ack", action="store_true", help="Ignore lint-ack.json suppressions")
    p_lint.add_argument("--json", action="store_true", help="Output lint results as JSON")
    p_lint.set_defaults(func=cmd_lint)

    p_ack = sub.add_parser("lint-ack", help="Manage tool-side ignore/snooze entries (lint-ack.json)")
    _add_common_config_args(p_ack, suppress_defaults=True)
    ack_sub = p_ack.add_subparsers(dest="ack_cmd", required=True)

    p_al = ack_sub.add_parser("list", help="List registered acknowledgements")
    _add_common_config_args(p_al, suppress_defaults=True)
    p_al.add_argument("--all", action="store_true", help="Include expired acknowledgements")
    p_al.add_argument("--json", action="store_true", help="Output as JSON")
    p_al.set_defaults(func=cmd_lint_ack)

    for name, aliases, help_txt in (("add", [], "Acknowledge or snooze a candidate"), ("remove", ["rm"], "Remove an acknowledgement")):
        pa = ack_sub.add_parser(name, aliases=aliases, help=help_txt)
        _add_common_config_args(pa, suppress_defaults=True)
        pa.add_argument("target", nargs="?", default=None, help="path:line or ack_id")
        for flag in ("--path", "--text", "--heading", "--id"):
            pa.add_argument(flag, default=None)
        for flag in ("--line", "--occurrence"):
            pa.add_argument(flag, type=int, default=None)
        if name == "add":
            pa.add_argument("-r", "--reason", required=True, help="Reason for acknowledging/snoozing")
            pa.add_argument("--until", default=None, metavar="YYYY-MM-DD", help="Optional inclusive expiry date")
        else:
            pa.add_argument("--expired", action="store_true", help="Prune all expired acknowledgements")
        pa.set_defaults(func=cmd_lint_ack)

    p_st = sub.add_parser("status", help="Inspect corpus, index, model-cache, and lint-ack health")
    _add_common_config_args(p_st, suppress_defaults=True)
    p_st.add_argument("--check-fts", action="store_true", help="Run SQLite FTS5 external-content integrity-check")
    p_st.add_argument("--json", action="store_true", help="Output status as JSON")
    p_st.set_defaults(func=cmd_status)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        cfg = _config_from_args(args)
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError, OSError) as exc:
        _die(f"config error: {exc}", 2)
    try:
        args.func(args, cfg)
    except BrokenPipeError:
        with contextlib.suppress(OSError):
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        sys.exit(0)
