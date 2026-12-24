//! Contract stub (implemented by `core-search`). Local ONNX embeddings with atomic model caching.
//! Verified reference for the ort/tokenizers API shapes: see `scratch/embedder_spike_verified.rs`
//! (its output matched the Python embedder to 7 digits for the same batch; dynamic-int8 models are batch-composition
//! sensitive, so keep Python's length-sorted batching with `spec.batch_size`).
use std::path::PathBuf;

use serde_json::Value;

use crate::config::{AppConfig, ModelSpec};
use crate::error::Result;

/// Injection point for offline tests: maps already-prefixed texts to *unnormalized or normalized* vectors.
pub type EmbedFn<'a> = &'a dyn Fn(&[String]) -> Result<Vec<Vec<f32>>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Query,
    Passage,
}

/// L2-normalise; non-finite or zero vectors become all zeros.
pub fn normalize_vector(v: &[f32]) -> Vec<f32> {
    todo!()
}
/// `(model_dir, onnx_path, tokenizer_path)` under `cfg.model_cache/<spec.cache_dir()>`.
pub fn model_cache_paths(spec: &ModelSpec, cfg: &AppConfig) -> (PathBuf, PathBuf, PathBuf) {
    todo!()
}
/// Download missing files from Hugging Face (`resolve/main`) via a staging dir, validate tokenizer, atomic move.
/// Prints one stderr notice line before downloading.
pub fn ensure_model_files(spec: &ModelSpec, cfg: &AppConfig) -> Result<(PathBuf, PathBuf)> {
    todo!()
}
/// JSON keys: `ok, model_key, model_name, onnx_file, cache_dir, model_dir, missing, residue, size_bytes`.
pub fn inspect_model_cache(cfg: &AppConfig) -> Result<Value> {
    todo!()
}
/// Prefix by role, encode, pool, truncate to `spec.dim`, L2-normalise. Reuses a process-wide warm session.
pub fn embed_texts(texts: &[String], role: Role, cfg: &AppConfig) -> Result<Vec<Vec<f32>>> {
    todo!()
}
