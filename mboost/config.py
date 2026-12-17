"""Configuration loading (CLI > MBOOST_* > mboost.toml > defaults), ModelSpec, atomic I/O, and file locks."""
from __future__ import annotations

import contextlib
import os
import platform
import stat
import tempfile
import threading
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

SCHEMA_VERSION = 5
DEFAULT_MODEL = "multilingual-e5-small"
DEFAULT_MAX_CHUNK_CHARS = 1200
MAX_CHUNK_CHARS = DEFAULT_MAX_CHUNK_CHARS
MAX_EMBED_META_CHARS = 320
MAX_RECOMMENDED_CHUNKS = 50_000
DEFAULT_EXCLUDED_DIRS = frozenset({"index", ".mboost", ".git"})
DEFAULT_LINT_EXCLUDED_DIRS = frozenset({"bank"})
DEFAULT_CONTEXT_BUDGET_CHARS = 6000
DEFAULT_CONSOLIDATION_LAG_DAYS = 7
DEFAULT_CONSOLIDATION_MIN_DAILY = 3
DEFAULT_RECENCY_HALF_LIFE_DAYS = 60.0
VALID_TIERS = ("evergreen", "bank", "entity", "daily", "other")
STANDING_CONTEXT_FILES = ("MEMORY.md", "AGENTS.md", "USER.md", "SOUL.md")

_LOCK_GUARD, _THREAD_LOCKS = threading.Lock(), {}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    repo_id: str
    onnx_file: str
    tokenizer_file: str
    dim: int
    max_length: int | None = 512
    query_prefix: str = ""
    passage_prefix: str = ""
    batch_size: int = 32
    pooling: str = "mean"
    languages: str = ""
    approx_size_mb: int = 0
    license: str = ""
    # Specs that share one downloaded model (e.g. the same ONNX truncated to a
    # different dim) point cache_dir_name at the sibling spec's key.
    cache_dir_name: str = ""
    # External-weights sidecar (e.g. "onnx/model_quantized.onnx_data") when the
    # ONNX graph stores its weights in a separate file; downloaded alongside.
    onnx_data_file: str = ""
    # Pinned HF revision so multi-file downloads cannot mix revisions; "" = repo default branch.
    revision: str = ""


def select_static_onnx_variant() -> str:
    arch = platform.machine().lower()
    if arch in ("arm64", "aarch64"):
        return "onnx/model_quantized_arm64.onnx"
    if arch in ("x86_64", "amd64") and Path("/proc/cpuinfo").is_file():
        cpu = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        for flag, fn in (("avx512_vnni", "avx512_vnni"), ("avx512f", "avx512"), ("avx2", "avx2")):
            if flag in cpu:
                return f"onnx/model_quantized_{fn}.onnx"
    return "onnx/model.onnx"


def get_model_specs() -> dict[str, ModelSpec]:
    return {
        "multilingual-e5-small": ModelSpec(
            "multilingual-e5-small",
            "intfloat/multilingual-e5-small",
            "intfloat/multilingual-e5-small",
            "onnx/model_qint8_avx512_vnni.onnx",
            "tokenizer.json",
            dim=384,
            max_length=512,
            query_prefix="query: ",
            passage_prefix="passage: ",
            batch_size=16,
            pooling="mean",
            languages="100 languages",
            approx_size_mb=129,
            license="MIT",
        ),
        "static-multilingual": ModelSpec(
            "static-multilingual",
            "sentence-transformers/static-similarity-mrl-multilingual-v1",
            "sentence-transformers/static-similarity-mrl-multilingual-v1",
            "onnx/model_int8.onnx",
            "0_StaticEmbedding/tokenizer.json",
            dim=512,
            max_length=512,
            batch_size=64,
            pooling="mean",
            languages="50+ languages (fast CPU)",
            approx_size_mb=106,
            license="Apache-2.0",
        ),
        "static-embedding-japanese": ModelSpec(
            "static-embedding-japanese",
            "hotchpotch/static-embedding-japanese",
            "hotchpotch/static-embedding-japanese",
            select_static_onnx_variant(),
            "0_StaticEmbedding/tokenizer.json",
            dim=512,
            max_length=512,
            batch_size=64,
            pooling="mean",
            languages="JA, EN (ultra-fast CPU)",
            approx_size_mb=34,
            license="MIT",
        ),
        "static-embedding-japanese-1024": ModelSpec(
            "static-embedding-japanese-1024",
            "hotchpotch/static-embedding-japanese@1024d",
            "hotchpotch/static-embedding-japanese",
            select_static_onnx_variant(),
            "0_StaticEmbedding/tokenizer.json",
            dim=1024,
            max_length=512,
            batch_size=64,
            pooling="mean",
            languages="JA, EN (ultra-fast CPU, full 1024d)",
            approx_size_mb=34,
            license="MIT",
            cache_dir_name="static-embedding-japanese",
        ),
        "ruri-v3-30m": ModelSpec(
            "ruri-v3-30m",
            "cl-nagoya/ruri-v3-30m",
            "sirasagi62/ruri-v3-30m-ONNX",
            "onnx/model_int8.onnx",
            "tokenizer.json",
            dim=256,
            max_length=512,
            query_prefix="検索クエリ: ",
            passage_prefix="検索文書: ",
            batch_size=8,
            pooling="mean",
            languages="JA (deep paraphrase)",
            approx_size_mb=42,
            license="Apache-2.0",
        ),
        "embeddinggemma-300m": ModelSpec(
            "embeddinggemma-300m",
            "google/embeddinggemma-300m",
            "onnx-community/embeddinggemma-300m-ONNX",
            "onnx/model_quantized.onnx",
            "tokenizer.json",
            dim=768,
            max_length=512,
            query_prefix="task: search result | query: ",
            passage_prefix="title: none | text: ",
            batch_size=32,
            pooling="sentence",
            languages="100+ languages (retrieval-tuned)",
            approx_size_mb=330,
            license="Gemma",
            onnx_data_file="onnx/model_quantized.onnx_data",
            revision="5090578d9565bb06545b4552f76e6bc2c93e4a66",
        ),
    }


def active_model_spec(model_key: str | None = None) -> ModelSpec:
    specs = get_model_specs()
    key = (model_key if model_key is not None else os.environ.get("MBOOST_MODEL", DEFAULT_MODEL)).strip()
    if not key:
        key = DEFAULT_MODEL
    if key in specs:
        return specs[key]
    for sp in specs.values():
        if sp.name == key:
            return sp
    raise ValueError(f"Unsupported embedding model: {key!r} (available: {', '.join(specs)})")


def _default_threads() -> int:
    return min(2, os.cpu_count() or 1)


def local_threads(configured: int | None = None) -> int:
    if isinstance(configured, int) and not isinstance(configured, bool) and configured >= 1:
        return configured
    raw = (os.environ.get("MBOOST_LOCAL_THREADS") or "").strip()
    return int(raw) if raw.isdigit() and int(raw) >= 1 else _default_threads()


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration. Corpus paths are strictly read-only."""

    root: Path
    memory_dir: Path
    memory_file: Path | None
    data_dir: Path
    model_cache: Path
    excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS
    lint_excluded_dirs: frozenset[str] = DEFAULT_LINT_EXCLUDED_DIRS
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS
    model_key: str = DEFAULT_MODEL
    local_threads: int = field(default_factory=_default_threads)
    context_budget_chars: int = DEFAULT_CONTEXT_BUDGET_CHARS
    consolidation_lag_days: int = DEFAULT_CONSOLIDATION_LAG_DAYS
    consolidation_min_daily: int = DEFAULT_CONSOLIDATION_MIN_DAILY
    recency_half_life_days: float = DEFAULT_RECENCY_HALF_LIFE_DAYS

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.db"

    @property
    def lint_ack_file(self) -> Path:
        return self.data_dir / "lint-ack.json"

    @property
    def model_spec(self) -> ModelSpec:
        return active_model_spec(self.model_key)


def _resolve_path(raw: str | Path, base: Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _load_toml(path: Path) -> dict:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return data if isinstance(data, dict) else {}


def _is_pos_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _is_pos_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0.0


def load_config(
    *,
    config_file: str | Path | None = None,
    root: str | Path | None = None,
    memory_dir: str | Path | None = None,
    memory_file: str | Path | None = None,
    data_dir: str | Path | None = None,
    model_cache: str | Path | None = None,
    excluded_dirs: Sequence[str] | set[str] | frozenset[str] | None = None,
    lint_excluded_dirs: Sequence[str] | set[str] | frozenset[str] | None = None,
    max_chunk_chars: int | None = None,
    model: str | None = None,
    threads: int | None = None,
    context_budget_chars: int | None = None,
    consolidation_lag_days: int | None = None,
    recency_half_life_days: float | None = None,
    cwd: Path | None = None,
) -> AppConfig:
    """Resolve configuration with precedence: CLI args > MBOOST_* env vars > mboost.toml > defaults."""
    work_dir = (Path.cwd() if cwd is None else Path(cwd)).resolve()

    # 1. Locate optional TOML config file
    cfg_raw = config_file if config_file is not None else os.environ.get("MBOOST_CONFIG")
    cfg_path: Path | None = None
    toml_data: dict = {}
    if cfg_raw:
        cfg_path = _resolve_path(cfg_raw, work_dir)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        toml_data = _load_toml(cfg_path)
    else:
        probe_root = _resolve_path(root or os.environ.get("MBOOST_ROOT") or work_dir, work_dir)
        for candidate in (probe_root / "mboost.toml", work_dir / "mboost.toml"):
            if candidate.is_file():
                cfg_path = candidate
                toml_data = _load_toml(candidate)
                break

    toml_base = cfg_path.parent if cfg_path is not None else work_dir
    corpus_cfg = toml_data.get("corpus") if isinstance(toml_data.get("corpus"), dict) else {}
    storage_cfg = toml_data.get("storage") if isinstance(toml_data.get("storage"), dict) else {}
    search_cfg = toml_data.get("search") if isinstance(toml_data.get("search"), dict) else {}
    lint_cfg = toml_data.get("lint") if isinstance(toml_data.get("lint"), dict) else {}

    # 2. Resolve corpus root
    explicit_root = False
    if root is not None:
        resolved_root, explicit_root = _resolve_path(root, work_dir), True
    elif os.environ.get("MBOOST_ROOT"):
        resolved_root, explicit_root = _resolve_path(os.environ["MBOOST_ROOT"], work_dir), True
    elif corpus_cfg.get("root"):
        resolved_root, explicit_root = _resolve_path(str(corpus_cfg["root"]), toml_base), True
    else:
        resolved_root = work_dir

    # 3. Resolve memory_dir and optional memory_file
    if memory_dir is not None:
        resolved_mem_dir = _resolve_path(memory_dir, work_dir)
    elif os.environ.get("MBOOST_MEMORY_DIR"):
        resolved_mem_dir = _resolve_path(os.environ["MBOOST_MEMORY_DIR"], work_dir)
    elif corpus_cfg.get("memory_dir"):
        resolved_mem_dir = _resolve_path(str(corpus_cfg["memory_dir"]), toml_base)
    else:
        default_sub = resolved_root / "memory"
        if default_sub.is_dir():
            resolved_mem_dir = default_sub
        elif explicit_root and any(resolved_root.glob("*.md")):
            resolved_mem_dir = resolved_root
        else:
            resolved_mem_dir = default_sub

    if memory_file is not None:
        raw_mf = str(memory_file).strip()
        resolved_mem_file = _resolve_path(raw_mf, work_dir) if raw_mf else None
    elif "MBOOST_MEMORY_FILE" in os.environ:
        raw_mf = os.environ["MBOOST_MEMORY_FILE"].strip()
        resolved_mem_file = _resolve_path(raw_mf, work_dir) if raw_mf else None
    elif "memory_file" in corpus_cfg:
        raw_mf = str(corpus_cfg["memory_file"] or "").strip()
        resolved_mem_file = _resolve_path(raw_mf, toml_base) if raw_mf else None
    else:
        resolved_mem_file = resolved_root / "MEMORY.md"

    # 4. Resolve tool storage paths
    if data_dir is not None:
        resolved_data_dir = _resolve_path(data_dir, work_dir)
    elif os.environ.get("MBOOST_DATA_DIR"):
        resolved_data_dir = _resolve_path(os.environ["MBOOST_DATA_DIR"], work_dir)
    elif storage_cfg.get("data_dir"):
        resolved_data_dir = _resolve_path(str(storage_cfg["data_dir"]), toml_base)
    else:
        resolved_data_dir = resolved_root / ".mboost"

    if model_cache is not None:
        resolved_cache = _resolve_path(model_cache, work_dir)
    elif os.environ.get("MBOOST_MODEL_CACHE"):
        resolved_cache = _resolve_path(os.environ["MBOOST_MODEL_CACHE"], work_dir)
    elif storage_cfg.get("model_cache"):
        resolved_cache = _resolve_path(str(storage_cfg["model_cache"]), toml_base)
    else:
        resolved_cache = resolved_data_dir / "model-cache"

    # 5. Excluded directories (merged with defaults)
    excl: set[str] = set(DEFAULT_EXCLUDED_DIRS)
    if isinstance(corpus_cfg.get("exclude_dirs"), list):
        excl.update(str(x).strip() for x in corpus_cfg["exclude_dirs"] if str(x).strip())
    if os.environ.get("MBOOST_EXCLUDE_DIRS"):
        excl.update(x.strip() for x in os.environ["MBOOST_EXCLUDE_DIRS"].split(",") if x.strip())
    if excluded_dirs:
        excl.update(str(x).strip() for x in excluded_dirs if str(x).strip())

    lint_excl: set[str] = set(DEFAULT_LINT_EXCLUDED_DIRS)
    if isinstance(lint_cfg.get("exclude_dirs"), list):
        lint_excl = {str(x).strip() for x in lint_cfg["exclude_dirs"] if str(x).strip()}
    if "MBOOST_LINT_EXCLUDE_DIRS" in os.environ:
        raw_le = os.environ["MBOOST_LINT_EXCLUDE_DIRS"]
        lint_excl = {x.strip() for x in raw_le.split(",") if x.strip()}
    if lint_excluded_dirs is not None:
        lint_excl = {str(x).strip() for x in lint_excluded_dirs if str(x).strip()}

    # 6. Chunking & search settings
    resolved_max_chars = DEFAULT_MAX_CHUNK_CHARS
    if _is_pos_int(corpus_cfg.get("max_chunk_chars")):
        resolved_max_chars = int(corpus_cfg["max_chunk_chars"])
    if raw_mc := (os.environ.get("MBOOST_MAX_CHUNK_CHARS") or "").strip():
        if raw_mc.isdigit() and int(raw_mc) >= 1:
            resolved_max_chars = int(raw_mc)
    if _is_pos_int(max_chunk_chars):
        resolved_max_chars = int(max_chunk_chars)  # type: ignore[arg-type]

    chosen_model = (
        model
        if model is not None
        else (os.environ.get("MBOOST_MODEL") or str(search_cfg.get("model") or DEFAULT_MODEL))
    )
    resolved_spec = active_model_spec(chosen_model)

    resolved_threads = _default_threads()
    if _is_pos_int(search_cfg.get("local_threads")):
        resolved_threads = int(search_cfg["local_threads"])
    if raw_th := (os.environ.get("MBOOST_LOCAL_THREADS") or "").strip():
        if raw_th.isdigit() and int(raw_th) >= 1:
            resolved_threads = int(raw_th)
    if _is_pos_int(threads):
        resolved_threads = int(threads)  # type: ignore[arg-type]

    resolved_budget = DEFAULT_CONTEXT_BUDGET_CHARS
    if _is_pos_int(lint_cfg.get("context_budget_chars")):
        resolved_budget = int(lint_cfg["context_budget_chars"])
    if raw_cb := (os.environ.get("MBOOST_CONTEXT_BUDGET_CHARS") or "").strip():
        if raw_cb.isdigit() and int(raw_cb) >= 1:
            resolved_budget = int(raw_cb)
    if _is_pos_int(context_budget_chars):
        resolved_budget = int(context_budget_chars)  # type: ignore[arg-type]

    resolved_lag = DEFAULT_CONSOLIDATION_LAG_DAYS
    if _is_pos_int(lint_cfg.get("consolidation_lag_days")):
        resolved_lag = int(lint_cfg["consolidation_lag_days"])
    if raw_lag := (os.environ.get("MBOOST_CONSOLIDATION_LAG_DAYS") or "").strip():
        if raw_lag.isdigit() and int(raw_lag) >= 1:
            resolved_lag = int(raw_lag)
    if _is_pos_int(consolidation_lag_days):
        resolved_lag = int(consolidation_lag_days)  # type: ignore[arg-type]

    resolved_hl = DEFAULT_RECENCY_HALF_LIFE_DAYS
    if _is_pos_num(search_cfg.get("recency_half_life_days")):
        resolved_hl = float(search_cfg["recency_half_life_days"])
    if raw_hl := (os.environ.get("MBOOST_RECENCY_HALF_LIFE_DAYS") or "").strip():
        try:
            if float(raw_hl) > 0.0:
                resolved_hl = float(raw_hl)
        except ValueError:
            pass
    if _is_pos_num(recency_half_life_days):
        resolved_hl = float(recency_half_life_days)  # type: ignore[arg-type]

    return AppConfig(
        root=resolved_root,
        memory_dir=resolved_mem_dir,
        memory_file=resolved_mem_file,
        data_dir=resolved_data_dir,
        model_cache=resolved_cache,
        excluded_dirs=frozenset(excl),
        lint_excluded_dirs=frozenset(lint_excl),
        max_chunk_chars=resolved_max_chars,
        model_key=resolved_spec.key,
        local_threads=resolved_threads,
        context_budget_chars=resolved_budget,
        consolidation_lag_days=resolved_lag,
        recency_half_life_days=resolved_hl,
    )


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as f:
            tmp = f.name
            f.write(content)
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp)


def align_permissions(target: Path | int, ref: Path) -> None:
    with contextlib.suppress(OSError):
        st = ref.stat() if ref.exists() else ref.parent.stat()
        mode = (stat.S_IMODE(st.st_mode) & 0o666) | 0o600
        (os.fchmod if isinstance(target, int) else os.chmod)(target, mode)
        if hasattr(os, "geteuid") and os.geteuid() == 0 and (st.st_uid != 0 or st.st_gid != os.getegid()):
            (os.fchown if isinstance(target, int) else os.chown)(target, st.st_uid, st.st_gid)


@contextlib.contextmanager
def file_lock(target: Path, *, create_parent: bool = True) -> Iterator[bool]:
    if not create_parent and not target.parent.exists():
        yield False
        return
    if create_parent:
        target.parent.mkdir(parents=True, exist_ok=True)
    resolved = target.resolve()
    lock_path = resolved.with_name(f".{resolved.name}.lock")
    with _LOCK_GUARD:
        entry = _THREAD_LOCKS.setdefault(lock_path, [threading.Lock(), 0])
        entry[1] += 1
    flags, nofollow = getattr(os, "O_CLOEXEC", 0), getattr(os, "O_NOFOLLOW", 0)
    try:
        with entry[0]:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | flags, 0o666)
                align_permissions(fd, resolved)
            except (FileExistsError, PermissionError):
                try:
                    fd = os.open(lock_path, os.O_RDWR | flags | nofollow)
                except PermissionError:
                    fd = os.open(lock_path, os.O_RDONLY | flags | nofollow)
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                yield True
            finally:
                if fcntl is not None:
                    with contextlib.suppress(OSError):
                        fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
    finally:
        with _LOCK_GUARD:
            entry[1] -= 1
            if entry[1] == 0:
                _THREAD_LOCKS.pop(lock_path, None)
