"""Direct ONNX Runtime + tokenizers local embeddings with atomic model caching."""
from __future__ import annotations

import contextlib
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import config

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np

_EMBEDDER_CACHE: dict[tuple[str, str, str, int, str, int], _LocalEmbedder] = {}


def _resolve_cache_dir(cache_dir: Path | None, cfg: config.AppConfig | None) -> Path:
    if cache_dir is not None:
        return cache_dir
    if cfg is not None:
        return cfg.model_cache
    return config.load_config().model_cache


def _resolve_spec(spec: config.ModelSpec | None, cfg: config.AppConfig | None) -> config.ModelSpec:
    if spec is not None:
        return spec
    if cfg is not None:
        return cfg.model_spec
    return config.active_model_spec()


def normalize_vector(vec) -> "np.ndarray":
    import numpy as np

    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr)) if arr.size and bool(np.isfinite(arr).all()) else 0.0
    return (arr / norm).astype(np.float32) if (norm > 0.0 and np.isfinite(norm)) else np.zeros_like(arr, dtype=np.float32)


def model_cache_paths(
    spec: config.ModelSpec, cache_dir: Path | None = None, *, cfg: config.AppConfig | None = None
) -> tuple[Path, Path, Path]:
    mdir = _resolve_cache_dir(cache_dir, cfg) / (spec.cache_dir_name or spec.key)
    return mdir, mdir / Path(spec.onnx_file).name, mdir / Path(spec.tokenizer_file).name


def ensure_model_files(
    spec: config.ModelSpec, cache_dir: Path | None = None, *, cfg: config.AppConfig | None = None
) -> tuple[Path, Path]:
    mdir, onnx_path, tok_path = model_cache_paths(spec, cache_dir, cfg=cfg)
    data_path = onnx_path.with_name(onnx_path.name + "_data") if spec.onnx_data_file else None
    required = [p for p in (onnx_path, tok_path, data_path) if p is not None]
    if all(p.is_file() and p.stat().st_size > 0 for p in required):
        return onnx_path, tok_path
    from huggingface_hub import hf_hub_download

    size_hint = f" (~{spec.approx_size_mb} MiB)" if spec.approx_size_mb > 0 else ""
    print(
        f"Downloading ONNX model {spec.key} ({spec.repo_id}){size_hint} to {mdir} ...",
        file=sys.stderr,
        flush=True,
    )
    mdir.mkdir(parents=True, exist_ok=True)
    downloads = [(spec.onnx_file, onnx_path), (spec.tokenizer_file, tok_path)]
    if data_path is not None:
        downloads.append((spec.onnx_data_file, data_path))
    # Only pass revision when the spec pins one, so unpinned downloads keep the
    # plain call shape (and its long-standing behavior).
    rev_kwargs = {"revision": spec.revision} if spec.revision else {}
    for remote, dst in downloads:
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        tmp_dir = Path(tempfile.mkdtemp(dir=str(mdir), prefix=".dl-"))
        try:
            dl = Path(hf_hub_download(repo_id=spec.repo_id, filename=remote, local_dir=str(tmp_dir), **rev_kwargs))
            if not dl.is_file() or dl.stat().st_size <= 0:
                raise RuntimeError(f"Downloaded model file is empty: {remote}")
            if dst.name == "tokenizer.json":
                from tokenizers import Tokenizer

                Tokenizer.from_file(str(dl))
            os.replace(dl, dst)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return onnx_path, tok_path


def inspect_model_cache(
    spec: config.ModelSpec | None = None, cache_dir: Path | None = None, *, cfg: config.AppConfig | None = None
) -> dict:
    sp = _resolve_spec(spec, cfg)
    root = _resolve_cache_dir(cache_dir, cfg)
    mdir, onnx_path, tok_path = model_cache_paths(sp, root)
    watched = [onnx_path, tok_path]
    if sp.onnx_data_file:
        watched.append(onnx_path.with_name(onnx_path.name + "_data"))
    missing = [p.name for p in watched if not (p.is_file() and p.stat().st_size > 0)]
    residue, total_bytes = [], 0
    if root.is_dir():
        for dp_s, dnames, fnames in os.walk(root):
            dp = Path(dp_s)
            for dn in list(dnames):
                if dn.startswith(".dl-") or dn.endswith((".incomplete", ".tmp")):
                    residue.append((dp / dn).relative_to(root).as_posix())
                    dnames.remove(dn)
            for fn in fnames:
                fp = dp / fn
                if fn.startswith(".dl-") or fn.endswith((".incomplete", ".tmp")):
                    residue.append(fp.relative_to(root).as_posix())
                with contextlib.suppress(OSError):
                    total_bytes += fp.stat().st_size
    return {
        "ok": not missing and not residue,
        "model_key": sp.key,
        "model_name": sp.name,
        "onnx_file": onnx_path.name,
        "cache_dir": str(root),
        "model_dir": str(mdir),
        "missing": missing,
        "residue": sorted(residue),
        "size_bytes": total_bytes,
    }


class _LocalEmbedder:
    def __init__(self, spec: config.ModelSpec, onnx_path: Path, tok_path: Path, threads: int) -> None:
        if spec.pooling not in ("mean", "cls", "sentence"):
            raise ValueError(f"Unsupported pooling mode: {spec.pooling!r} (expected 'mean', 'cls' or 'sentence')")
        import onnxruntime as ort
        import tokenizers

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self.spec = spec
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        # Sentence-transformers exports (e.g. EmbeddingGemma) carry a ready-made
        # `sentence_embedding` output (pooling + dense projections). pooling="sentence"
        # selects that output instead of pooling `last_hidden_state`, which would skip
        # the projections. Fail loudly when the graph does not expose it: silently
        # falling back to mean pooling would quietly wreck retrieval quality.
        self._sentence_output: str | None = None
        if spec.pooling == "sentence":
            get_outputs = getattr(self.session, "get_outputs", None)
            output_names = {o.name for o in get_outputs()} if get_outputs is not None else set()
            if "sentence_embedding" not in output_names:
                raise ValueError(
                    f"Model {spec.key!r} sets pooling='sentence' but the ONNX graph has no "
                    f"'sentence_embedding' output (exposes: {sorted(output_names) or 'unknown'})"
                )
            self._sentence_output = "sentence_embedding"
        raw_tok: Any = tokenizers.Tokenizer.from_file(str(tok_path))
        if hasattr(raw_tok, "enable_padding"):
            # tokenizers < 1.0 (0.20-0.22): encode_batch_fast skips offset tracking (~2.5x faster).
            self.tokenizer = raw_tok
            self._encode_batch = getattr(self.tokenizer, "encode_batch_fast", self.tokenizer.encode_batch)
            pad = self.tokenizer.token_to_id("<pad>")
            pad = self.tokenizer.token_to_id("[PAD]") if pad is None else pad
            self.tokenizer.enable_padding(pad_id=0 if pad is None else pad)
            if spec.max_length and spec.max_length > 0:
                self.tokenizer.enable_truncation(max_length=spec.max_length)
        else:
            # tokenizers >= 1.0: Tokenizer is a builder; compile() yields CompiledTokenizer.
            compiled = raw_tok.compile()
            self.tokenizer = compiled
            pad = compiled.token_to_id("<pad>")
            pad_tok = "<pad>"
            if pad is None:
                pad = compiled.token_to_id("[PAD]")
                pad_tok = "[PAD]"
            pad_opt = tokenizers.Padding(pad_id=0 if pad is None else pad, pad_token=pad_tok)
            if spec.max_length and spec.max_length > 0:
                trunc_opt = tokenizers.Truncation(max_length=spec.max_length)
                self._encode_batch = lambda batch, _c=compiled, _p=pad_opt, _t=trunc_opt: _c.encode_batch(
                    batch, padding=_p, truncation=_t
                )
            else:
                self._encode_batch = lambda batch, _c=compiled, _p=pad_opt: _c.encode_batch(batch, padding=_p)

    def encode(self, texts: Sequence[str], prefix: str = "") -> list["np.ndarray"]:
        import numpy as np

        if not texts:
            return []
        prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
        n = len(prefixed)
        order = sorted(range(n), key=lambda i: len(prefixed[i])) if n > 1 else [0]
        results: list[np.ndarray | None] = [None] * n
        bs = max(1, self.spec.batch_size)
        for s in range(0, n, bs):
            idxs = order[s : s + bs]
            encs = self._encode_batch([prefixed[i] for i in idxs])
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feed: dict[str, np.ndarray] = {"input_ids": ids}
            if "attention_mask" in self.input_names:
                feed["attention_mask"] = mask
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
            if self._sentence_output:
                raw = np.asarray(self.session.run([self._sentence_output], feed)[0], dtype=np.float32)
            else:
                raw = np.asarray(self.session.run(None, feed)[0], dtype=np.float32)
            if raw.ndim == 3:
                if self.spec.pooling == "cls":
                    raw = raw[:, 0, :]
                else:
                    w = mask.astype(np.float32)[..., None]
                    raw = (raw * w).sum(axis=1) / np.clip(w.sum(axis=1), 1e-9, None)
            if raw.shape[1] > self.spec.dim:
                raw = raw[:, : self.spec.dim]
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            valid = (norms > 0.0) & np.isfinite(norms)
            for pos, vec in zip(idxs, np.where(valid, raw / np.where(valid, norms, 1.0), 0.0).astype(np.float32)):
                results[pos] = vec
        return [v for v in results if v is not None]


def get_embedder(
    spec: config.ModelSpec | None = None,
    cache_dir: Path | None = None,
    threads: int | None = None,
    *,
    cfg: config.AppConfig | None = None,
) -> _LocalEmbedder:
    sp = _resolve_spec(spec, cfg)
    root = _resolve_cache_dir(cache_dir, cfg)
    nt = threads if threads is not None else (cfg.local_threads if cfg is not None else config.local_threads())
    model_dir, _, _ = model_cache_paths(sp, root)
    # Key on the resolved model directory (honors cache_dir_name), not just the cache root.
    key = (sp.key, sp.onnx_file, sp.pooling, sp.dim, sp.onnx_data_file, str(model_dir), nt)
    if (emb := _EMBEDDER_CACHE.get(key)) is None:
        emb = _LocalEmbedder(sp, *ensure_model_files(sp, cache_dir=root), nt)
        _EMBEDDER_CACHE[key] = emb
    return emb


def embed_texts(
    texts: Sequence[str],
    *,
    role: str = "passage",
    spec: config.ModelSpec | None = None,
    cache_dir: Path | None = None,
    threads: int | None = None,
    cfg: config.AppConfig | None = None,
) -> list["np.ndarray"]:
    if not texts:
        return []
    sp = _resolve_spec(spec, cfg)
    return get_embedder(sp, cache_dir=cache_dir, threads=threads, cfg=cfg).encode(
        texts, prefix=sp.query_prefix if role == "query" else sp.passage_prefix
    )
