"""Offline tests for mboost.embeddings (normalization, atomic model cache, ONNX batching)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mboost import config, embeddings


def test_normalize_vector_edge_cases():
    v = embeddings.normalize_vector(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(v, [0.6, 0.8], atol=1e-6)
    z = embeddings.normalize_vector(np.zeros(4, dtype=np.float32))
    assert np.all(z == 0.0)
    nan_v = embeddings.normalize_vector(np.array([1.0, np.nan, 2.0], dtype=np.float32))
    assert np.all(nan_v == 0.0) and bool(np.isfinite(nan_v).all())
    inf_v = embeddings.normalize_vector(np.array([np.inf, 1.0], dtype=np.float32))
    assert np.all(inf_v == 0.0)


def test_inspect_model_cache_health(tmp_path):
    spec = config.active_model_spec("static-embedding-japanese")
    st_missing = embeddings.inspect_model_cache(spec, cache_dir=tmp_path)
    assert not st_missing["ok"]
    assert len(st_missing["missing"]) == 2

    mdir, onnx_p, tok_p = embeddings.model_cache_paths(spec, cache_dir=tmp_path)
    mdir.mkdir(parents=True)
    onnx_p.write_bytes(b"onnx-payload")
    tok_p.write_text("{}", encoding="utf-8")
    st_ok = embeddings.inspect_model_cache(spec, cache_dir=tmp_path)
    assert st_ok["ok"] and st_ok["missing"] == [] and st_ok["residue"] == []
    assert st_ok["size_bytes"] > 0

    (mdir / "partial.onnx.incomplete").write_bytes(b"partial")
    (tmp_path / ".dl-orphan").mkdir()
    st_res = embeddings.inspect_model_cache(spec, cache_dir=tmp_path)
    assert not st_res["ok"]
    assert any("incomplete" in r for r in st_res["residue"])
    assert any(".dl-orphan" in r for r in st_res["residue"])


def test_ensure_model_files_atomic_and_cached(tmp_path, monkeypatch, capsys):
    spec = config.ModelSpec(
        "aurora-demo",
        "example/aurora-demo",
        "example/aurora-demo",
        "onnx/model.onnx",
        "tokenizer.json",
        dim=4,
        approx_size_mb=129,
    )
    calls: list[str] = []

    def fake_dl(repo_id, filename, local_dir):
        calls.append(filename)
        dst = Path(local_dir) / Path(filename).name
        dst.write_bytes(b"model-bytes" if filename.endswith(".onnx") else b'{"ok":true}')
        return str(dst)

    import huggingface_hub
    import tokenizers

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl)
    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda p: object()))

    onnx_p, tok_p = embeddings.ensure_model_files(spec, cache_dir=tmp_path)
    cap1 = capsys.readouterr()
    assert cap1.out == ""
    assert "Downloading ONNX model aurora-demo" in cap1.err and "~129 MiB" in cap1.err
    assert onnx_p.is_file() and tok_p.is_file()
    assert len(calls) == 2
    assert embeddings.inspect_model_cache(spec, cache_dir=tmp_path)["residue"] == []

    # Second call uses cached files without touching Hugging Face Hub or printing notice
    embeddings.ensure_model_files(spec, cache_dir=tmp_path)
    cap2 = capsys.readouterr()
    assert cap2.err == ""
    assert len(calls) == 2


def test_ensure_model_files_cleans_up_on_corrupt_download(tmp_path, monkeypatch):
    spec = config.ModelSpec("aurora-bad", "example/bad", "example/bad", "onnx/m.onnx", "tokenizer.json", dim=4)
    import huggingface_hub
    import tokenizers

    def fake_dl_empty(repo_id, filename, local_dir):
        dst = Path(local_dir) / Path(filename).name
        dst.write_bytes(b"")
        return str(dst)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl_empty)
    with pytest.raises(RuntimeError, match="empty"):
        embeddings.ensure_model_files(spec, cache_dir=tmp_path)
    assert embeddings.inspect_model_cache(spec, cache_dir=tmp_path)["residue"] == []

    def fake_dl_bad_tok(repo_id, filename, local_dir):
        dst = Path(local_dir) / Path(filename).name
        dst.write_bytes(b"not-valid-tokenizer-json")
        return str(dst)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl_bad_tok)
    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda p: (_ for _ in ()).throw(ValueError("bad tok"))))
    with pytest.raises(ValueError, match="bad tok"):
        embeddings.ensure_model_files(spec, cache_dir=tmp_path)
    assert embeddings.inspect_model_cache(spec, cache_dir=tmp_path)["residue"] == []


def test_embed_texts_applies_role_prefixes_and_cfg(tmp_path, monkeypatch):
    seen: list[tuple[list[str], str, Path | None, int | None]] = []

    class FakeEmb:
        def __init__(self, cache_dir, threads):
            self.cache_dir = cache_dir
            self.threads = threads

        def encode(self, texts, prefix=""):
            seen.append((list(texts), prefix, self.cache_dir, self.threads))
            return [np.ones(4, dtype=np.float32) for _ in texts]

    cfg = config.load_config(root=tmp_path, model="ruri-v3-30m", threads=3, cwd=tmp_path)
    monkeypatch.setattr(
        embeddings,
        "get_embedder",
        lambda spec=None, cache_dir=None, threads=None, cfg=None: FakeEmb(
            cache_dir or (cfg.model_cache if cfg else None),
            threads or (cfg.local_threads if cfg else None),
        ),
    )
    embeddings.embed_texts(["q1"], role="query", cfg=cfg)
    embeddings.embed_texts(["d1"], role="passage", cfg=cfg)
    assert seen == [
        (["q1"], "検索クエリ: ", cfg.model_cache, 3),
        (["d1"], "検索文書: ", cfg.model_cache, 3),
    ]
    assert embeddings.embed_texts([], role="query", cfg=cfg) == []


def test_local_embedder_matryoshka_mean_pooling_and_order_restore(tmp_path, monkeypatch):
    import onnxruntime as ort
    import tokenizers

    class FakeTokenizer:
        def token_to_id(self, tok):
            return 1 if tok == "<pad>" else None

        def enable_padding(self, pad_id=0):
            self.pad_id = pad_id

        def enable_truncation(self, max_length=512):
            self.max_length = max_length

        def encode_batch(self, batch):
            return [SimpleNamespace(ids=[1, len(t), 2], attention_mask=[1, 1, 0]) for t in batch]

    class FakeSession2D:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, _out, feed):
            n = feed["input_ids"].shape[0]
            arr = np.zeros((n, 8), dtype=np.float32)
            for i in range(n):
                arr[i, 0] = float(feed["input_ids"][i, 1])
                arr[i, 1] = 1.0
                arr[i, 7] = 999.0  # truncated by Matryoshka dim=4
            return [arr]

    class FakeSession3D(FakeSession2D):
        def get_inputs(self):
            return [
                SimpleNamespace(name="input_ids"),
                SimpleNamespace(name="attention_mask"),
                SimpleNamespace(name="token_type_ids"),
            ]

        def run(self, _out, feed):
            assert "token_type_ids" in feed
            n, seq = feed["input_ids"].shape
            arr = np.ones((n, seq, 4), dtype=np.float32)
            arr[:, 2, :] = 100.0  # masked out where attention_mask == 0
            return [arr]

    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda p: FakeTokenizer()))
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: FakeSession2D())

    spec2d = config.ModelSpec("m2d", "example/m2d", "example/m2d", "m.onnx", "tok.json", dim=4, batch_size=2)
    emb2d = embeddings._LocalEmbedder(spec2d, tmp_path / "m.onnx", tmp_path / "tok.json", threads=2)
    vecs = emb2d.encode(["long aurora design note", "a", "medium"])
    assert len(vecs) == 3
    assert all(v.shape == (4,) for v in vecs)
    assert all(np.isclose(np.linalg.norm(v), 1.0, atol=1e-5) for v in vecs)
    # Original input order restored despite length-sorted batching
    assert vecs[0][0] > vecs[2][0] > vecs[1][0]

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: FakeSession3D())
    spec3d = config.ModelSpec("m3d", "example/m3d", "example/m3d", "m.onnx", "tok.json", dim=4, batch_size=2, pooling="mean")
    emb3d = embeddings._LocalEmbedder(spec3d, tmp_path / "m.onnx", tmp_path / "tok.json", threads=2)
    v3 = emb3d.encode(["hello"])[0]
    assert np.allclose(v3, [0.5, 0.5, 0.5, 0.5], atol=1e-5)

    # CLS pooling takes token 0 directly instead of averaging over sequence tokens
    class FakeSession3DCls(FakeSession3D):
        def run(self, _out, feed):
            n, seq = feed["input_ids"].shape
            arr = np.zeros((n, seq, 4), dtype=np.float32)
            arr[:, 0, :] = [3.0, 4.0, 0.0, 0.0]  # CLS token
            arr[:, 1, :] = [0.0, 0.0, 10.0, 0.0]  # non-CLS unmasked token
            arr[:, 2, :] = [0.0, 0.0, 0.0, 99.0]  # masked token
            return [arr]

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: FakeSession3DCls())
    spec_cls = config.ModelSpec("m3d-cls", "example/cls", "example/cls", "m.onnx", "tok.json", dim=4, batch_size=2, pooling="cls")
    emb_cls = embeddings._LocalEmbedder(spec_cls, tmp_path / "m.onnx", tmp_path / "tok.json", threads=2)
    v_cls = emb_cls.encode(["hello"])[0]
    assert np.allclose(v_cls, [0.6, 0.8, 0.0, 0.0], atol=1e-5)

    spec_mean = config.ModelSpec("m3d-mean", "example/mean", "example/mean", "m.onnx", "tok.json", dim=4, batch_size=2, pooling="mean")
    emb_mean = embeddings._LocalEmbedder(spec_mean, tmp_path / "m.onnx", tmp_path / "tok.json", threads=2)
    v_mean = emb_mean.encode(["hello"])[0]
    assert v_mean[2] > 0.5  # includes token 1 in mean pooling

    spec_bad = config.ModelSpec("m3d-bad", "example/bad", "example/bad", "m.onnx", "tok.json", dim=4, pooling="max")
    with pytest.raises(ValueError, match="Unsupported pooling mode"):
        embeddings._LocalEmbedder(spec_bad, tmp_path / "m.onnx", tmp_path / "tok.json", threads=2)


def test_embeddinggemma_spec_matches_production_definition():
    spec = config.active_model_spec("embeddinggemma-300m")
    assert spec.name == "google/embeddinggemma-300m"
    assert spec.repo_id == "onnx-community/embeddinggemma-300m-ONNX"
    assert spec.onnx_file == "onnx/model_quantized.onnx"
    assert spec.tokenizer_file == "tokenizer.json"
    assert spec.dim == 768
    assert spec.query_prefix == "task: search result | query: "
    assert spec.passage_prefix == "title: none | text: "
    assert spec.pooling == "sentence"
    assert spec.onnx_data_file == "onnx/model_quantized.onnx_data"
    assert spec.revision == "5090578d9565bb06545b4552f76e6bc2c93e4a66"
    assert config.active_model_spec("google/embeddinggemma-300m").key == "embeddinggemma-300m"


def test_ensure_model_files_downloads_sidecar_with_pinned_revision(tmp_path, monkeypatch):
    spec = config.active_model_spec("embeddinggemma-300m")
    calls: list[tuple[str, str, dict]] = []

    def fake_dl(repo_id, filename, local_dir, **kwargs):
        calls.append((repo_id, filename, kwargs))
        dst = Path(local_dir) / Path(filename).name
        dst.write_bytes(b'{"ok":true}' if filename.endswith(".json") else b"model-bytes")
        return str(dst)

    import huggingface_hub
    import tokenizers

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_dl)
    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda p: object()))

    # Cache health counts the sidecar as a required third file.
    st_missing = embeddings.inspect_model_cache(spec, cache_dir=tmp_path)
    assert len(st_missing["missing"]) == 3

    onnx_p, tok_p = embeddings.ensure_model_files(spec, cache_dir=tmp_path)
    assert [c[1] for c in calls] == [spec.onnx_file, spec.tokenizer_file, spec.onnx_data_file]
    assert all(c[2] == {"revision": spec.revision} for c in calls)
    sidecar = onnx_p.with_name(onnx_p.name + "_data")
    assert sidecar.is_file() and tok_p.is_file()
    assert embeddings.inspect_model_cache(spec, cache_dir=tmp_path)["ok"]

    # Second call is fully cached: no further downloads.
    embeddings.ensure_model_files(spec, cache_dir=tmp_path)
    assert len(calls) == 3


def test_local_embedder_sentence_pooling_uses_named_output(tmp_path, monkeypatch):
    import onnxruntime as ort
    import tokenizers

    class FakeTokenizer:
        def token_to_id(self, tok):
            return 1 if tok == "<pad>" else None

        def enable_padding(self, pad_id=0):
            self.pad_id = pad_id

        def enable_truncation(self, max_length=512):
            self.max_length = max_length

        def encode_batch(self, batch):
            return [SimpleNamespace(ids=[1, len(t), 2], attention_mask=[1, 1, 0]) for t in batch]

    class FakeSessionSentence:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def get_outputs(self):
            return [SimpleNamespace(name="last_hidden_state"), SimpleNamespace(name="sentence_embedding")]

        def run(self, out, feed):
            n = feed["input_ids"].shape[0]
            if out == ["sentence_embedding"]:
                arr = np.zeros((n, 4), dtype=np.float32)
                arr[:, 0], arr[:, 1] = 3.0, 4.0  # normalizes to [0.6, 0.8, 0, 0]
                return [arr]
            # Mean-pooling last_hidden_state would give a different vector.
            return [np.ones((n, 3, 4), dtype=np.float32)]

    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda p: FakeTokenizer()))
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: FakeSessionSentence())

    spec = config.ModelSpec(
        "sent-demo", "example/sent", "example/sent", "m.onnx", "tok.json", dim=4, pooling="sentence"
    )
    emb = embeddings._LocalEmbedder(spec, tmp_path / "m.onnx", tmp_path / "tok.json", threads=1)
    v = emb.encode(["hello"])[0]
    assert np.allclose(v, [0.6, 0.8, 0.0, 0.0], atol=1e-5)

    class FakeSessionNoSentence(FakeSessionSentence):
        def get_outputs(self):
            return [SimpleNamespace(name="last_hidden_state")]

    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: FakeSessionNoSentence())
    with pytest.raises(ValueError, match="sentence_embedding"):
        embeddings._LocalEmbedder(spec, tmp_path / "m.onnx", tmp_path / "tok.json", threads=1)


def test_get_embedder_caches_and_uses_app_config(tmp_path, monkeypatch):
    created: list[tuple[str, str, int]] = []

    class StubEmbedder:
        def __init__(self, spec, onnx_p, tok_p, threads):
            created.append((spec.key, str(onnx_p), threads))

    monkeypatch.setattr(embeddings, "_EMBEDDER_CACHE", {})
    monkeypatch.setattr(embeddings, "_LocalEmbedder", StubEmbedder)
    monkeypatch.setattr(
        embeddings,
        "ensure_model_files",
        lambda spec, cache_dir=None, cfg=None: (Path(cache_dir) / "m.onnx", Path(cache_dir) / "tok.json"),
    )

    cfg = config.load_config(root=tmp_path, threads=2, cwd=tmp_path)
    e1 = embeddings.get_embedder(cfg=cfg)
    e2 = embeddings.get_embedder(cfg=cfg)
    assert e1 is e2
    assert len(created) == 1

    e3 = embeddings.get_embedder(cfg=cfg, threads=4)
    assert e3 is not e1
    assert len(created) == 2

    st = embeddings.inspect_model_cache(cfg=cfg)
    assert st["cache_dir"] == str(cfg.model_cache)
    assert not st["ok"]


def test_local_embedder_supports_tokenizers_v1_compiled_api(tmp_path, monkeypatch):
    import onnxruntime as ort
    import tokenizers

    seen_opts: list[tuple[object, object]] = []

    class FakeCompiled:
        def token_to_id(self, tok):
            return 2 if tok == "[PAD]" else None

        def encode_batch(self, batch, *, padding=None, truncation=None):
            seen_opts.append((padding, truncation))
            return [SimpleNamespace(ids=[1, len(t), 2], attention_mask=[1, 1, 0]) for t in batch]

    class FakeBuilder:
        def compile(self):
            return FakeCompiled()

    class FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def run(self, _out, feed):
            n = feed["input_ids"].shape[0]
            arr = np.ones((n, 4), dtype=np.float32)
            return [arr]

    monkeypatch.setattr(tokenizers.Tokenizer, "from_file", staticmethod(lambda p: FakeBuilder()))
    monkeypatch.setattr(tokenizers, "Padding", lambda **kw: ("PAD", kw), raising=False)
    monkeypatch.setattr(tokenizers, "Truncation", lambda **kw: ("TRUNC", kw), raising=False)
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: FakeSession())

    spec = config.ModelSpec("mv1", "example/mv1", "example/mv1", "m.onnx", "tok.json", dim=4, max_length=128)
    emb = embeddings._LocalEmbedder(spec, tmp_path / "m.onnx", tmp_path / "tok.json", threads=1)
    vecs = emb.encode(["hello", "world"])
    assert len(vecs) == 2
    assert seen_opts == [(("PAD", {"pad_id": 2, "pad_token": "[PAD]"}), ("TRUNC", {"max_length": 128}))]

