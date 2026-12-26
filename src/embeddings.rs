//! Local ONNX embeddings (ort + tokenizers) with atomic model caching.
//! Mirrors Python `mboost/embeddings.py` v0.3.0. Dynamic-int8 models are batch-composition sensitive, so the
//! length-sorted batching with `spec.batch_size` is replicated exactly.
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde_json::{Value, json};
use tokenizers::{EncodeOptions, Override, PaddingParams, TruncationParams};

use crate::config::{AppConfig, ModelSpec};
use crate::error::{Error, Result};

/// Injection point for offline tests: maps already-prefixed texts to *unnormalized or normalized* vectors.
pub type EmbedFn<'a> = &'a dyn Fn(&[String]) -> Result<Vec<Vec<f32>>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Query,
    Passage,
}

/// L2-normalise; non-finite or zero vectors become all zeros.
pub fn normalize_vector(v: &[f32]) -> Vec<f32> {
    if v.is_empty() || !v.iter().all(|x| x.is_finite()) {
        return vec![0.0; v.len()];
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        v.iter().map(|x| x / norm).collect()
    } else {
        vec![0.0; v.len()]
    }
}

/// `(model_dir, onnx_path, tokenizer_path)` under `cfg.model_cache/<spec.cache_dir()>`.
pub fn model_cache_paths(spec: &ModelSpec, cfg: &AppConfig) -> (PathBuf, PathBuf, PathBuf) {
    model_cache_paths_in(spec, &cfg.model_cache)
}

/// `model_cache_paths` for an explicit cache root.
pub fn model_cache_paths_in(spec: &ModelSpec, cache_root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let mdir = cache_root.join(spec.cache_dir());
    let base = |f: &str| {
        Path::new(f)
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_default()
    };
    let onnx = mdir.join(base(&spec.onnx_file));
    let tok = mdir.join(base(&spec.tokenizer_file));
    (mdir, onnx, tok)
}

fn nonempty_file(p: &Path) -> bool {
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
}

#[cfg(all(unix, not(target_vendor = "apple")))]
fn parse_pem_certs_lenient(pem: &[u8], out: &mut Vec<ureq::tls::Certificate<'static>>) {
    for item in ureq::tls::parse_pem(pem).flatten() {
        if let ureq::tls::PemItem::Certificate(cert) = item {
            out.push(cert);
        }
    }
}

/// On non-Apple Unix, `rustls-native-certs` treats an empty `SSL_CERT_FILE=""` as an explicit file
/// path and skips the OS root store. When `SSL_CERT_FILE` is set but blank, load `SSL_CERT_DIR` or
/// standard system CA bundles directly so empty env vars behave like unset.
#[cfg(all(unix, not(target_vendor = "apple")))]
fn unix_fallback_root_certs() -> Option<ureq::tls::RootCerts> {
    let mut certs = Vec::new();
    if let Some(raw_dirs) = std::env::var_os("SSL_CERT_DIR") {
        let dirs: Vec<PathBuf> = std::env::split_paths(&raw_dirs)
            .filter(|p| !p.as_os_str().is_empty())
            .collect();
        if !dirs.is_empty() {
            for dir in dirs {
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    continue;
                };
                for entry in rd.flatten() {
                    if let Ok(meta) = std::fs::metadata(entry.path())
                        && meta.is_file()
                        && let Ok(pem) = std::fs::read(entry.path())
                    {
                        parse_pem_certs_lenient(&pem, &mut certs);
                    }
                }
            }
            return (!certs.is_empty()).then(|| ureq::tls::RootCerts::new_with_certs(&certs));
        }
    }
    const SYSTEM_CA_BUNDLES: &[&str] = &[
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/pki/tls/certs/ca-bundle.crt",
        "/etc/ssl/ca-bundle.pem",
        "/etc/pki/tls/cacert.pem",
        "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        "/etc/ssl/cert.pem",
    ];
    for bundle in SYSTEM_CA_BUNDLES {
        if let Ok(pem) = std::fs::read(bundle) {
            parse_pem_certs_lenient(&pem, &mut certs);
            if !certs.is_empty() {
                return Some(ureq::tls::RootCerts::new_with_certs(&certs));
            }
        }
    }
    None
}

fn download_agent() -> Result<ureq::Agent> {
    let root_certs = match std::env::var("SSL_CERT_FILE") {
        Ok(raw) if !raw.trim().is_empty() => {
            let path = raw.trim();
            let pem = std::fs::read(path)
                .map_err(|e| Error::other(format!("Failed to read SSL_CERT_FILE ({path}): {e}")))?;
            let mut certs = Vec::new();
            for item in ureq::tls::parse_pem(&pem) {
                let item = item.map_err(|e| {
                    Error::other(format!("Failed to parse SSL_CERT_FILE ({path}): {e}"))
                })?;
                if let ureq::tls::PemItem::Certificate(cert) = item {
                    certs.push(cert);
                }
            }
            if certs.is_empty() {
                return Err(Error::other(format!(
                    "No PEM certificates found in SSL_CERT_FILE ({path})"
                )));
            }
            ureq::tls::RootCerts::new_with_certs(&certs)
        }
        Ok(_) => {
            #[cfg(all(unix, not(target_vendor = "apple")))]
            {
                unix_fallback_root_certs().unwrap_or(ureq::tls::RootCerts::PlatformVerifier)
            }
            #[cfg(not(all(unix, not(target_vendor = "apple"))))]
            {
                ureq::tls::RootCerts::PlatformVerifier
            }
        }
        Err(_) => ureq::tls::RootCerts::PlatformVerifier,
    };
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(root_certs)
        .build();
    let config = ureq::Agent::config_builder().tls_config(tls).build();
    Ok(config.into())
}

fn download_to(agent: &ureq::Agent, url: &str, dst: &Path) -> Result<()> {
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| Error::other(format!("Download failed: {url}: {e}")))?;
    let mut reader = resp.into_body().into_reader();
    let mut f = std::fs::File::create(dst)?;
    std::io::copy(&mut reader, &mut f)?;
    f.flush()?;
    f.sync_all()?;
    Ok(())
}

/// External-weights sidecar path next to `onnx_path` when `spec.onnx_data_file` is non-empty.
pub fn onnx_data_path(spec: &ModelSpec, onnx_path: &Path) -> Option<PathBuf> {
    if spec.onnx_data_file.is_empty() {
        return None;
    }
    let name = onnx_path.file_name()?.to_string_lossy();
    Some(onnx_path.with_file_name(format!("{name}_data")))
}

/// Download missing files from Hugging Face (`resolve/<revision|main>`) via a staging dir, validate tokenizer,
/// and atomically move into place. Prints one stderr notice line before downloading.
pub fn ensure_model_files(spec: &ModelSpec, cfg: &AppConfig) -> Result<(PathBuf, PathBuf)> {
    ensure_model_files_in(spec, &cfg.model_cache)
}

/// `ensure_model_files` for an explicit cache root (honours the `HF_ENDPOINT` env var).
pub fn ensure_model_files_in(spec: &ModelSpec, cache_root: &Path) -> Result<(PathBuf, PathBuf)> {
    let (mdir, onnx_path, tok_path) = model_cache_paths_in(spec, cache_root);
    let data_path = onnx_data_path(spec, &onnx_path);
    let all_present = nonempty_file(&onnx_path)
        && nonempty_file(&tok_path)
        && data_path.as_ref().is_none_or(|p| nonempty_file(p));
    if all_present {
        return Ok((onnx_path, tok_path));
    }
    let size_hint = if spec.approx_size_mb > 0 {
        format!(" (~{} MiB)", spec.approx_size_mb)
    } else {
        String::new()
    };
    eprintln!(
        "Downloading ONNX model {} ({}){size_hint} to {} ...",
        spec.key,
        spec.repo_id,
        mdir.display()
    );
    std::fs::create_dir_all(&mdir)?;
    let endpoint = hf_endpoint();
    let rev = if spec.revision.is_empty() {
        "main"
    } else {
        spec.revision.as_str()
    };
    let mut downloads: Vec<(&str, &Path)> = vec![
        (&spec.onnx_file, &onnx_path),
        (&spec.tokenizer_file, &tok_path),
    ];
    if let Some(dp) = data_path.as_deref() {
        downloads.push((&spec.onnx_data_file, dp));
    }
    let agent = download_agent()?;
    for (remote, dst) in downloads {
        if nonempty_file(dst) {
            continue;
        }
        // TempDir removes the staging directory on every exit path.
        let staging = tempfile::Builder::new().prefix(".dl-").tempdir_in(&mdir)?;
        let dl = staging.path().join(dst.file_name().unwrap_or_default());
        let url = format!(
            "{}/{}/resolve/{rev}/{remote}",
            endpoint.trim_end_matches('/'),
            spec.repo_id,
        );
        download_to(&agent, &url, &dl)?;
        if !nonempty_file(&dl) {
            return Err(Error::other(format!(
                "Downloaded model file is empty: {remote}"
            )));
        }
        if dst.file_name().is_some_and(|n| n == "tokenizer.json") {
            tokenizers::from_file(&dl)
                .map_err(|e| Error::other(format!("Invalid tokenizer file {remote}: {e}")))?;
        }
        std::fs::rename(&dl, dst)?;
    }
    Ok((onnx_path, tok_path))
}

fn walk_cache(root: &Path, dir: &Path, residue: &mut Vec<String>, total: &mut u64) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let is_residue =
        |n: &str| n.starts_with(".dl-") || n.ends_with(".incomplete") || n.ends_with(".tmp");
    let rel = |p: &Path| {
        p.strip_prefix(root)
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default()
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let p = e.path();
        let Ok(ft) = e.file_type() else { continue };
        // os.walk: symlinks to directories are listed as directories but not descended.
        let is_dir = ft.is_dir() || (ft.is_symlink() && p.is_dir());
        if is_dir {
            if is_residue(&name) {
                residue.push(rel(&p));
            } else if ft.is_dir() {
                walk_cache(root, &p, residue, total);
            }
        } else {
            if is_residue(&name) {
                residue.push(rel(&p));
            }
            if let Ok(m) = std::fs::metadata(&p) {
                *total += m.len();
            }
        }
    }
}

/// JSON keys: `ok, model_key, model_name, onnx_file, cache_dir, model_dir, missing, residue, size_bytes`.
pub fn inspect_model_cache(cfg: &AppConfig) -> Result<Value> {
    Ok(inspect_model_cache_in(&cfg.model_spec()?, &cfg.model_cache))
}

/// `inspect_model_cache` for an explicit spec and cache root.
pub fn inspect_model_cache_in(spec: &ModelSpec, root: &Path) -> Value {
    let (mdir, onnx_path, tok_path) = model_cache_paths_in(spec, root);
    let data_path = onnx_data_path(spec, &onnx_path);
    let mut watched: Vec<&Path> = vec![&onnx_path, &tok_path];
    if let Some(dp) = data_path.as_deref() {
        watched.push(dp);
    }
    let missing: Vec<String> = watched
        .into_iter()
        .filter(|p| !nonempty_file(p))
        .map(|p| {
            p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let (mut residue, mut total) = (Vec::new(), 0u64);
    if root.is_dir() {
        walk_cache(root, root, &mut residue, &mut total);
    }
    residue.sort();
    json!({
        "ok": missing.is_empty() && residue.is_empty(),
        "model_key": spec.key,
        "model_name": spec.name,
        "onnx_file": onnx_path.file_name().unwrap_or_default().to_string_lossy(),
        "cache_dir": root.to_string_lossy(),
        "model_dir": mdir.to_string_lossy(),
        "missing": missing,
        "residue": residue,
        "size_bytes": total,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// encoder

/// Python batching: stable sort by text length (chars), `batch_size` at a time, results restored to input order.
pub fn encode_batched(
    texts: &[String],
    batch_size: usize,
    mut run: impl FnMut(&[String]) -> Result<Vec<Vec<f32>>>,
) -> Result<Vec<Vec<f32>>> {
    let n = texts.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| texts[i].chars().count());
    let mut results: Vec<Option<Vec<f32>>> = vec![None; n];
    for idxs in order.chunks(batch_size.max(1)) {
        let batch: Vec<String> = idxs.iter().map(|&i| texts[i].clone()).collect();
        let vecs = run(&batch)?;
        if vecs.len() != idxs.len() {
            return Err(Error::other(format!(
                "Embedder returned {} vectors for {} texts",
                vecs.len(),
                idxs.len()
            )));
        }
        for (&pos, v) in idxs.iter().zip(vecs) {
            results[pos] = Some(v);
        }
    }
    Ok(results.into_iter().flatten().collect())
}

/// Pool a model output (`[b, n, d]` token states or `[b, d]` sentence vectors), truncate to `dim`, L2-normalise rows.
/// `mask` is the `[b, n]` attention mask used for mean pooling.
pub fn pool_output(
    shape: &[i64],
    data: &[f32],
    mask: &[i64],
    pooling: &str,
    dim: usize,
) -> Result<Vec<Vec<f32>>> {
    let rows: Vec<Vec<f32>> = match shape {
        [b, n, d] => {
            if pooling == "sentence" {
                return Err(Error::other(format!(
                    "pooling='sentence' expects a 2-D [batch, dim] output, got {shape:?}"
                )));
            }
            let (b, n, d) = (*b as usize, *n as usize, *d as usize);
            (0..b)
                .map(|i| {
                    if pooling == "cls" {
                        return data[i * n * d..i * n * d + d].to_vec();
                    }
                    let mut v = vec![0f32; d];
                    let mut wsum = 0f32;
                    for t in 0..n {
                        let w = mask.get(i * n + t).copied().unwrap_or(1) as f32;
                        wsum += w;
                        let row = &data[(i * n + t) * d..(i * n + t + 1) * d];
                        for (acc, x) in v.iter_mut().zip(row) {
                            *acc += x * w;
                        }
                    }
                    let denom = wsum.max(1e-9);
                    v.iter().map(|x| x / denom).collect()
                })
                .collect()
        }
        [b, d] => {
            let (b, d) = (*b as usize, *d as usize);
            (0..b).map(|i| data[i * d..(i + 1) * d].to_vec()).collect()
        }
        _ => {
            return Err(Error::other(format!(
                "Unexpected ONNX output shape: {shape:?}"
            )));
        }
    };
    Ok(rows
        .into_iter()
        .map(|mut r| {
            r.truncate(dim);
            let norm = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 && norm.is_finite() {
                r.iter().map(|x| x / norm).collect()
            } else {
                vec![0.0; r.len()]
            }
        })
        .collect())
}

struct Inner {
    session: Session,
    tokenizer: tokenizers::Tokenizer,
    opts: EncodeOptions,
}

struct LocalEmbedder {
    spec: ModelSpec,
    input_names: Vec<String>,
    sentence_output: Option<&'static str>,
    inner: Mutex<Inner>,
}

fn ort_env() -> Result<&'static ort::environment::Environment> {
    static ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> =
        OnceLock::new();
    ENV.get_or_init(|| {
        let env = ort::init()
            .with_name("mboost")
            .build()
            .map_err(|e| e.to_string())?;
        env.set_log_level(ort::logging::LogLevel::Error);
        Ok(env)
    })
    .as_ref()
    .map_err(|e| Error::other(format!("ONNX Runtime init failed: {e}")))
}

impl LocalEmbedder {
    fn new(spec: &ModelSpec, onnx: &Path, tok: &Path, threads: usize) -> Result<Self> {
        check_pooling(spec)?;
        let session = Session::builder(ort_env()?)
            .map_err(Error::other)?
            .with_optimization_level(GraphOptimizationLevel::Level1)
            .map_err(Error::other)?
            .with_intra_threads(threads.max(1))
            .map_err(Error::other)?
            .with_inter_threads(1)
            .map_err(Error::other)?
            .commit_from_file(onnx)
            .map_err(Error::other)?;
        let input_names = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        // Sentence-transformers exports (e.g. EmbeddingGemma) carry a ready-made
        // `sentence_embedding` output (pooling + dense projections). Fail loudly when
        // missing instead of silently falling back to mean pooling.
        let sentence_output = if spec.pooling == "sentence" {
            let output_names: Vec<String> = session
                .outputs()
                .iter()
                .map(|o| o.name().to_string())
                .collect();
            if !output_names.iter().any(|n| n == "sentence_embedding") {
                return Err(Error::invalid(format!(
                    "Model '{}' sets pooling='sentence' but the ONNX graph has no 'sentence_embedding' output (exposes: {:?})",
                    spec.key, output_names
                )));
            }
            Some("sentence_embedding")
        } else {
            None
        };
        let tokenizer = tokenizers::from_file(tok).map_err(|e| {
            Error::other(format!("Failed to load tokenizer {}: {e}", tok.display()))
        })?;
        let (pad_id, pad_token) = match tokenizer.token_to_id("<pad>") {
            Some(id) => (id, "<pad>"),
            None => (tokenizer.token_to_id("[PAD]").unwrap_or(0), "[PAD]"),
        };
        let mut pad = PaddingParams::default();
        pad.pad_id = pad_id;
        pad.pad_token = pad_token.to_string();
        let mut opts = EncodeOptions::default();
        opts.padding = Override::With(pad);
        if let Some(ml) = spec.max_length.filter(|m| *m > 0) {
            let mut trunc = TruncationParams::default();
            trunc.max_length = ml;
            opts.truncation = Override::With(trunc);
        }
        Ok(LocalEmbedder {
            spec: spec.clone(),
            input_names,
            sentence_output,
            inner: Mutex::new(Inner {
                session,
                tokenizer,
                opts,
            }),
        })
    }

    fn run_batch(&self, batch: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Inner {
            session,
            tokenizer,
            opts,
        } = &mut *inner;
        let encs = tokenizer
            .encode(batch.to_vec(), opts)
            .wait()
            .map_err(Error::other)?;
        let b = encs.len();
        let n = encs.first().map(|e| e.ids().len()).unwrap_or(0);
        if encs.iter().any(|e| e.ids().len() != n) {
            return Err(Error::other(
                "Tokenizer returned ragged batch (padding not applied)",
            ));
        }
        let ids: Vec<i64> = encs
            .iter()
            .flat_map(|e| e.ids().iter().map(|&x| x as i64))
            .collect();
        let mask: Vec<i64> = encs
            .iter()
            .flat_map(|e| match e.attention_mask() {
                Some(m) => m.iter().map(|&x| x as i64).collect::<Vec<_>>(),
                None => vec![1i64; e.ids().len()],
            })
            .collect();
        let shape = [b as i64, n as i64];
        let mut inputs: Vec<(
            std::borrow::Cow<'_, str>,
            ort::session::SessionInputValue<'_>,
        )> = vec![(
            "input_ids".into(),
            Tensor::from_array((shape, ids))
                .map_err(Error::other)?
                .into(),
        )];
        if self.input_names.iter().any(|x| x == "attention_mask") {
            inputs.push((
                "attention_mask".into(),
                Tensor::from_array((shape, mask.clone()))
                    .map_err(Error::other)?
                    .into(),
            ));
        }
        if self.input_names.iter().any(|x| x == "token_type_ids") {
            inputs.push((
                "token_type_ids".into(),
                Tensor::from_array((shape, vec![0i64; b * n]))
                    .map_err(Error::other)?
                    .into(),
            ));
        }
        let outputs = session.run(inputs).map_err(Error::other)?;
        let out_val = match self.sentence_output {
            Some(name) => outputs.get(name).ok_or_else(|| {
                Error::other(format!(
                    "Model '{}' did not produce expected output '{name}'",
                    self.spec.key
                ))
            })?,
            None => &outputs[0],
        };
        let (oshape, data) = out_val.try_extract_tensor::<f32>().map_err(Error::other)?;
        let dims: Vec<i64> = oshape.iter().copied().collect();
        pool_output(&dims, data, &mask, &self.spec.pooling, self.spec.dim)
    }

    fn encode(&self, texts: &[String], prefix: &str) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let prefixed: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
        encode_batched(&prefixed, self.spec.batch_size, |b| self.run_batch(b))
    }
}

/// Err(`Error::Invalid`) unless `spec.pooling` is `mean`, `cls`, or `sentence`.
pub fn check_pooling(spec: &ModelSpec) -> Result<()> {
    if matches!(spec.pooling.as_str(), "mean" | "cls" | "sentence") {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "Unsupported pooling mode: '{}' (expected 'mean', 'cls', or 'sentence')",
            spec.pooling
        )))
    }
}

type CacheKey = (String, String, String, usize, String, PathBuf, usize);

fn get_embedder(spec: &ModelSpec, cache_root: &Path, threads: usize) -> Result<Arc<LocalEmbedder>> {
    static CACHE: OnceLock<Mutex<HashMap<CacheKey, Arc<LocalEmbedder>>>> = OnceLock::new();
    let (model_dir, _, _) = model_cache_paths_in(spec, cache_root);
    let key = (
        spec.key.clone(),
        spec.onnx_file.clone(),
        spec.pooling.clone(),
        spec.dim,
        spec.onnx_data_file.clone(),
        model_dir,
        threads,
    );
    let cache = CACHE.get_or_init(Default::default);
    let mut map = cache.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(e) = map.get(&key) {
        return Ok(e.clone());
    }
    check_pooling(spec)?;
    let (onnx, tok) = ensure_model_files_in(spec, cache_root)?;
    let emb = Arc::new(LocalEmbedder::new(spec, &onnx, &tok, threads)?);
    map.insert(key, emb.clone());
    Ok(emb)
}

/// The role prefix of `spec` (`query_prefix` / `passage_prefix`).
pub fn role_prefix(spec: &ModelSpec, role: Role) -> &str {
    match role {
        Role::Query => &spec.query_prefix,
        Role::Passage => &spec.passage_prefix,
    }
}

/// Prefix by role, encode, pool, truncate to `spec.dim`, L2-normalise. Reuses a process-wide warm session.
pub fn embed_texts(texts: &[String], role: Role, cfg: &AppConfig) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(vec![]);
    }
    let spec = cfg.model_spec()?;
    get_embedder(&spec, &cfg.model_cache, cfg.local_threads)?
        .encode(texts, role_prefix(&spec, role))
}

/// Encode already-prefixed texts without adding a role prefix (useful when batching mixed roles or parity testing).
pub fn embed_prefixed(texts: &[String], cfg: &AppConfig) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(vec![]);
    }
    let spec = cfg.model_spec()?;
    get_embedder(&spec, &cfg.model_cache, cfg.local_threads)?.encode(texts, "")
}
