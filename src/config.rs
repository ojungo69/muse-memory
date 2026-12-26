//! Configuration loading (CLI > MBOOST_* env > mboost.toml > defaults), model presets, atomic I/O, file locks.
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use crate::error::{Error, Result};

pub const SCHEMA_VERSION: i64 = 5;
pub const DEFAULT_MODEL: &str = "multilingual-e5-small";
pub const DEFAULT_MAX_CHUNK_CHARS: usize = 1200;
pub const MAX_EMBED_META_CHARS: usize = 320;
pub const MAX_RECOMMENDED_CHUNKS: i64 = 50_000;
pub const DEFAULT_EXCLUDED_DIRS: [&str; 3] = ["index", ".mboost", ".git"];
pub const DEFAULT_LINT_EXCLUDED_DIRS: [&str; 1] = ["bank"];
pub const DEFAULT_CONTEXT_BUDGET_CHARS: usize = 6000;
pub const DEFAULT_CONSOLIDATION_LAG_DAYS: i64 = 7;
pub const DEFAULT_CONSOLIDATION_MIN_DAILY: i64 = 3;
pub const DEFAULT_RECENCY_HALF_LIFE_DAYS: f64 = 60.0;
pub const VALID_TIERS: [&str; 5] = ["evergreen", "bank", "entity", "daily", "other"];
pub const STANDING_CONTEXT_FILES: [&str; 4] = ["MEMORY.md", "AGENTS.md", "USER.md", "SOUL.md"];

#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub key: String,
    pub name: String,
    pub repo_id: String,
    pub onnx_file: String,
    pub tokenizer_file: String,
    pub dim: usize,
    pub max_length: Option<usize>,
    pub query_prefix: String,
    pub passage_prefix: String,
    pub batch_size: usize,
    /// "mean", "cls", or "sentence"
    pub pooling: String,
    pub languages: String,
    pub approx_size_mb: u64,
    pub license: String,
    /// Specs sharing one downloaded model point this at the sibling spec's key.
    pub cache_dir_name: String,
    /// External-weights sidecar (e.g. `onnx/model_quantized.onnx_data`) when the graph stores weights separately.
    pub onnx_data_file: String,
    /// Pinned Hugging Face revision so multi-file downloads cannot mix revisions; empty = default branch (`main`).
    pub revision: String,
}

impl ModelSpec {
    #[allow(clippy::too_many_arguments)]
    fn new(
        key: &str,
        name: &str,
        repo_id: &str,
        onnx_file: &str,
        tokenizer_file: &str,
        dim: usize,
        query_prefix: &str,
        passage_prefix: &str,
        batch_size: usize,
        languages: &str,
        approx_size_mb: u64,
        license: &str,
        cache_dir_name: &str,
    ) -> Self {
        ModelSpec {
            key: key.into(),
            name: name.into(),
            repo_id: repo_id.into(),
            onnx_file: onnx_file.into(),
            tokenizer_file: tokenizer_file.into(),
            dim,
            max_length: Some(512),
            query_prefix: query_prefix.into(),
            passage_prefix: passage_prefix.into(),
            batch_size,
            pooling: "mean".into(),
            languages: languages.into(),
            approx_size_mb,
            license: license.into(),
            cache_dir_name: cache_dir_name.into(),
            onnx_data_file: String::new(),
            revision: String::new(),
        }
    }

    /// Directory name inside the model cache (honours `cache_dir_name`).
    pub fn cache_dir(&self) -> &str {
        if self.cache_dir_name.is_empty() {
            &self.key
        } else {
            &self.cache_dir_name
        }
    }
}

pub fn select_static_onnx_variant() -> String {
    match std::env::consts::ARCH {
        "aarch64" | "arm64" => "onnx/model_quantized_arm64.onnx".into(),
        "x86_64" | "amd64" => {
            if let Ok(cpu) = std::fs::read_to_string("/proc/cpuinfo") {
                let cpu = cpu.to_lowercase();
                for (flag, fname) in [
                    ("avx512_vnni", "avx512_vnni"),
                    ("avx512f", "avx512"),
                    ("avx2", "avx2"),
                ] {
                    if cpu.contains(flag) {
                        return format!("onnx/model_quantized_{fname}.onnx");
                    }
                }
            }
            "onnx/model.onnx".into()
        }
        _ => "onnx/model.onnx".into(),
    }
}

/// Built-in presets in stable display order.
pub fn get_model_specs() -> Vec<ModelSpec> {
    let sj = select_static_onnx_variant();
    vec![
        ModelSpec::new(
            "multilingual-e5-small",
            "intfloat/multilingual-e5-small",
            "intfloat/multilingual-e5-small",
            "onnx/model_qint8_avx512_vnni.onnx",
            "tokenizer.json",
            384,
            "query: ",
            "passage: ",
            16,
            "100 languages",
            129,
            "MIT",
            "",
        ),
        ModelSpec::new(
            "static-multilingual",
            "sentence-transformers/static-similarity-mrl-multilingual-v1",
            "sentence-transformers/static-similarity-mrl-multilingual-v1",
            "onnx/model_int8.onnx",
            "0_StaticEmbedding/tokenizer.json",
            512,
            "",
            "",
            64,
            "50+ languages (fast CPU)",
            106,
            "Apache-2.0",
            "",
        ),
        ModelSpec::new(
            "static-embedding-japanese",
            "hotchpotch/static-embedding-japanese",
            "hotchpotch/static-embedding-japanese",
            &sj,
            "0_StaticEmbedding/tokenizer.json",
            512,
            "",
            "",
            64,
            "JA, EN (ultra-fast CPU)",
            34,
            "MIT",
            "",
        ),
        ModelSpec::new(
            "static-embedding-japanese-1024",
            "hotchpotch/static-embedding-japanese@1024d",
            "hotchpotch/static-embedding-japanese",
            &sj,
            "0_StaticEmbedding/tokenizer.json",
            1024,
            "",
            "",
            64,
            "JA, EN (ultra-fast CPU, full 1024d)",
            34,
            "MIT",
            "static-embedding-japanese",
        ),
        ModelSpec::new(
            "ruri-v3-30m",
            "cl-nagoya/ruri-v3-30m",
            "sirasagi62/ruri-v3-30m-ONNX",
            "onnx/model_int8.onnx",
            "tokenizer.json",
            256,
            "検索クエリ: ",
            "検索文書: ",
            8,
            "JA (deep paraphrase)",
            42,
            "Apache-2.0",
            "",
        ),
        ModelSpec {
            pooling: "sentence".into(),
            onnx_data_file: "onnx/model_quantized.onnx_data".into(),
            revision: "5090578d9565bb06545b4552f76e6bc2c93e4a66".into(),
            ..ModelSpec::new(
                "embeddinggemma-300m",
                "google/embeddinggemma-300m",
                "onnx-community/embeddinggemma-300m-ONNX",
                "onnx/model_quantized.onnx",
                "tokenizer.json",
                768,
                "task: search result | query: ",
                "title: none | text: ",
                32,
                "100+ languages (retrieval-tuned)",
                330,
                "Gemma",
                "",
            )
        },
    ]
}

pub fn active_model_spec(model_key: Option<&str>) -> Result<ModelSpec> {
    let specs = get_model_specs();
    let env_key = std::env::var("MBOOST_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());
    let mut key = model_key.unwrap_or(&env_key).trim().to_string();
    if key.is_empty() {
        key = DEFAULT_MODEL.to_string();
    }
    if let Some(sp) = specs.iter().find(|s| s.key == key) {
        return Ok(sp.clone());
    }
    if let Some(sp) = specs.iter().find(|s| s.name == key) {
        return Ok(sp.clone());
    }
    let avail: Vec<&str> = specs.iter().map(|s| s.key.as_str()).collect();
    Err(Error::invalid(format!(
        "Unsupported embedding model: {key:?} (available: {})",
        avail.join(", ")
    )))
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(2)
}

pub fn local_threads(configured: Option<usize>) -> usize {
    if let Some(n) = configured.filter(|n| *n >= 1) {
        return n;
    }
    match std::env::var("MBOOST_LOCAL_THREADS")
        .ok()
        .map(|s| s.trim().to_string())
    {
        Some(raw)
            if raw.chars().all(|c| c.is_ascii_digit())
                && !raw.is_empty()
                && raw.parse::<usize>().unwrap_or(0) >= 1 =>
        {
            raw.parse().unwrap()
        }
        _ => default_threads(),
    }
}

/// Resolved runtime configuration. Corpus paths are strictly read-only.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub root: PathBuf,
    pub memory_dir: PathBuf,
    pub memory_file: Option<PathBuf>,
    pub data_dir: PathBuf,
    pub model_cache: PathBuf,
    pub excluded_dirs: BTreeSet<String>,
    pub lint_excluded_dirs: BTreeSet<String>,
    pub max_chunk_chars: usize,
    pub model_key: String,
    pub local_threads: usize,
    pub context_budget_chars: usize,
    pub consolidation_lag_days: i64,
    pub consolidation_min_daily: i64,
    pub recency_half_life_days: f64,
}

impl AppConfig {
    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("index.db")
    }
    pub fn lint_ack_file(&self) -> PathBuf {
        self.data_dir.join("lint-ack.json")
    }
    pub fn model_spec(&self) -> Result<ModelSpec> {
        active_model_spec(Some(&self.model_key))
    }
}

/// CLI-level overrides (highest precedence). `None` = not given.
#[derive(Debug, Clone, Default)]
pub struct LoadOpts {
    pub config_file: Option<String>,
    pub root: Option<String>,
    pub memory_dir: Option<String>,
    /// `Some("")` disables the root summary file.
    pub memory_file: Option<String>,
    pub data_dir: Option<String>,
    pub model_cache: Option<String>,
    pub excluded_dirs: Option<Vec<String>>,
    pub lint_excluded_dirs: Option<Vec<String>>,
    pub max_chunk_chars: Option<usize>,
    pub model: Option<String>,
    pub threads: Option<usize>,
    pub context_budget_chars: Option<usize>,
    pub consolidation_lag_days: Option<i64>,
    pub recency_half_life_days: Option<f64>,
    pub cwd: Option<PathBuf>,
}

fn expanduser(raw: &str) -> PathBuf {
    if (raw == "~" || raw.starts_with("~/"))
        && let Some(home) = std::env::var_os("HOME")
    {
        let mut p = PathBuf::from(home);
        if let Some(rest) = raw.strip_prefix("~/") {
            p.push(rest);
        }
        return p;
    }
    PathBuf::from(raw)
}

fn lexical_normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Like Python `Path.resolve()` (non-strict): canonicalise the longest existing prefix.
pub fn resolve_lenient(p: &Path) -> PathBuf {
    let norm = lexical_normalize(p);
    let mut existing = norm.clone();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(c) = existing.canonicalize() {
            let mut out = c;
            for t in tail.iter().rev() {
                out.push(t);
            }
            return out;
        }
        match (
            existing.file_name().map(|s| s.to_os_string()),
            existing.parent().map(|p| p.to_path_buf()),
        ) {
            (Some(name), Some(parent)) => {
                tail.push(name);
                existing = parent;
            }
            _ => return norm,
        }
    }
}

/// Absolute paths pass through unchanged; relative ones are joined to `base` and resolved.
pub fn resolve_path(raw: &str, base: &Path) -> PathBuf {
    let p = expanduser(raw);
    if p.is_absolute() {
        p
    } else {
        resolve_lenient(&base.join(p))
    }
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.is_empty())
}

fn toml_table<'a>(root: &'a toml::Value, key: &str) -> Option<&'a toml::value::Table> {
    root.get(key).and_then(|v| v.as_table())
}

fn toml_pos_int(t: Option<&toml::value::Table>, key: &str) -> Option<i64> {
    t.and_then(|t| t.get(key))
        .and_then(|v| v.as_integer())
        .filter(|n| *n >= 1)
}

fn toml_pos_num(t: Option<&toml::value::Table>, key: &str) -> Option<f64> {
    t.and_then(|t| t.get(key))
        .and_then(|v| match v {
            toml::Value::Integer(i) => Some(*i as f64),
            toml::Value::Float(f) => Some(*f),
            _ => None,
        })
        .filter(|f| *f > 0.0)
}

fn toml_str_list(t: Option<&toml::value::Table>, key: &str) -> Option<Vec<String>> {
    t.and_then(|t| t.get(key))
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .map(|x| {
                    x.as_str()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| x.to_string())
                })
                .collect()
        })
}

fn env_pos_int(name: &str) -> Option<i64> {
    let raw = std::env::var(name).ok()?;
    let raw = raw.trim();
    if !raw.is_empty() && raw.chars().all(|c| c.is_ascii_digit()) {
        raw.parse::<i64>().ok().filter(|n| *n >= 1)
    } else {
        None
    }
}

/// Resolve configuration with precedence: CLI args > MBOOST_* env vars > mboost.toml > defaults.
pub fn load_config(o: &LoadOpts) -> Result<AppConfig> {
    let work_dir = resolve_lenient(
        &o.cwd
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))),
    );

    // 1. optional TOML config
    let cfg_raw = o
        .config_file
        .clone()
        .or_else(|| env_nonempty("MBOOST_CONFIG"));
    let mut cfg_path: Option<PathBuf> = None;
    let mut toml_data = toml::Value::Table(Default::default());
    let load_toml = |p: &Path| -> Result<toml::Value> {
        let text = std::fs::read_to_string(p)?;
        toml::from_str::<toml::Table>(&text)
            .map(toml::Value::Table)
            .map_err(|e| Error::invalid(format!("Invalid TOML in {}: {e}", p.display())))
    };
    if let Some(raw) = cfg_raw {
        let p = resolve_path(&raw, &work_dir);
        if !p.is_file() {
            return Err(Error::NotFound(format!(
                "Config file not found: {}",
                p.display()
            )));
        }
        toml_data = load_toml(&p)?;
        cfg_path = Some(p);
    } else {
        let probe = resolve_path(
            &o.root
                .clone()
                .or_else(|| env_nonempty("MBOOST_ROOT"))
                .unwrap_or_else(|| work_dir.to_string_lossy().into_owned()),
            &work_dir,
        );
        for cand in [probe.join("mboost.toml"), work_dir.join("mboost.toml")] {
            if cand.is_file() {
                toml_data = load_toml(&cand)?;
                cfg_path = Some(cand);
                break;
            }
        }
    }
    let toml_base = cfg_path
        .as_ref()
        .and_then(|p| p.parent().map(|x| x.to_path_buf()))
        .unwrap_or_else(|| work_dir.clone());
    let corpus_cfg = toml_table(&toml_data, "corpus");
    let storage_cfg = toml_table(&toml_data, "storage");
    let search_cfg = toml_table(&toml_data, "search");
    let lint_cfg = toml_table(&toml_data, "lint");
    let tstr = |t: Option<&toml::value::Table>, k: &str| -> Option<String> {
        t.and_then(|t| t.get(k))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
    };

    // 2. corpus root
    let (root, explicit_root) = if let Some(r) = &o.root {
        (resolve_path(r, &work_dir), true)
    } else if let Some(r) = env_nonempty("MBOOST_ROOT") {
        (resolve_path(&r, &work_dir), true)
    } else if let Some(r) = tstr(corpus_cfg, "root") {
        (resolve_path(&r, &toml_base), true)
    } else {
        (work_dir.clone(), false)
    };

    // 3. memory_dir / memory_file
    let memory_dir = if let Some(d) = &o.memory_dir {
        resolve_path(d, &work_dir)
    } else if let Some(d) = env_nonempty("MBOOST_MEMORY_DIR") {
        resolve_path(&d, &work_dir)
    } else if let Some(d) = tstr(corpus_cfg, "memory_dir") {
        resolve_path(&d, &toml_base)
    } else {
        let default_sub = root.join("memory");
        if default_sub.is_dir() {
            default_sub
        } else if explicit_root && has_top_level_md(&root) {
            root.clone()
        } else {
            default_sub
        }
    };
    let memory_file = if let Some(f) = &o.memory_file {
        let f = f.trim();
        if f.is_empty() {
            None
        } else {
            Some(resolve_path(f, &work_dir))
        }
    } else if let Ok(f) = std::env::var("MBOOST_MEMORY_FILE") {
        let f = f.trim();
        if f.is_empty() {
            None
        } else {
            Some(resolve_path(f, &work_dir))
        }
    } else if let Some(v) = corpus_cfg.and_then(|t| t.get("memory_file")) {
        let f = v.as_str().unwrap_or("").trim().to_string();
        if f.is_empty() {
            None
        } else {
            Some(resolve_path(&f, &toml_base))
        }
    } else {
        Some(root.join("MEMORY.md"))
    };

    // 4. storage
    let data_dir = if let Some(d) = &o.data_dir {
        resolve_path(d, &work_dir)
    } else if let Some(d) = env_nonempty("MBOOST_DATA_DIR") {
        resolve_path(&d, &work_dir)
    } else if let Some(d) = tstr(storage_cfg, "data_dir") {
        resolve_path(&d, &toml_base)
    } else {
        root.join(".mboost")
    };
    let model_cache = if let Some(d) = &o.model_cache {
        resolve_path(d, &work_dir)
    } else if let Some(d) = env_nonempty("MBOOST_MODEL_CACHE") {
        resolve_path(&d, &work_dir)
    } else if let Some(d) = tstr(storage_cfg, "model_cache") {
        resolve_path(&d, &toml_base)
    } else {
        data_dir.join("model-cache")
    };

    // 5. exclusions (search side merged with defaults)
    let mut excluded: BTreeSet<String> = DEFAULT_EXCLUDED_DIRS
        .iter()
        .map(|s| s.to_string())
        .collect();
    let clean = |it: Vec<String>| {
        it.into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };
    if let Some(l) = toml_str_list(corpus_cfg, "exclude_dirs") {
        excluded.extend(clean(l));
    }
    if let Some(e) = env_nonempty("MBOOST_EXCLUDE_DIRS") {
        excluded.extend(clean(e.split(',').map(|s| s.to_string()).collect()));
    }
    if let Some(l) = &o.excluded_dirs {
        excluded.extend(clean(l.clone()));
    }
    let mut lint_excl: BTreeSet<String> = DEFAULT_LINT_EXCLUDED_DIRS
        .iter()
        .map(|s| s.to_string())
        .collect();
    if let Some(l) = toml_str_list(lint_cfg, "exclude_dirs") {
        lint_excl = clean(l).collect();
    }
    if let Ok(raw) = std::env::var("MBOOST_LINT_EXCLUDE_DIRS") {
        lint_excl = clean(raw.split(',').map(|s| s.to_string()).collect()).collect();
    }
    if let Some(l) = &o.lint_excluded_dirs {
        lint_excl = clean(l.clone()).collect();
    }

    // 6. numeric settings
    let mut max_chunk_chars = DEFAULT_MAX_CHUNK_CHARS;
    if let Some(n) = toml_pos_int(corpus_cfg, "max_chunk_chars") {
        max_chunk_chars = n as usize;
    }
    if let Some(n) = env_pos_int("MBOOST_MAX_CHUNK_CHARS") {
        max_chunk_chars = n as usize;
    }
    if let Some(n) = o.max_chunk_chars.filter(|n| *n >= 1) {
        max_chunk_chars = n;
    }

    let chosen_model = o
        .model
        .clone()
        .or_else(|| env_nonempty("MBOOST_MODEL"))
        .or_else(|| tstr(search_cfg, "model"))
        .unwrap_or_else(|| DEFAULT_MODEL.to_string());
    let spec = active_model_spec(Some(&chosen_model))?;

    let mut threads = default_threads();
    if let Some(n) = toml_pos_int(search_cfg, "local_threads") {
        threads = n as usize;
    }
    if let Some(n) = env_pos_int("MBOOST_LOCAL_THREADS") {
        threads = n as usize;
    }
    if let Some(n) = o.threads.filter(|n| *n >= 1) {
        threads = n;
    }

    let mut budget = DEFAULT_CONTEXT_BUDGET_CHARS;
    if let Some(n) = toml_pos_int(lint_cfg, "context_budget_chars") {
        budget = n as usize;
    }
    if let Some(n) = env_pos_int("MBOOST_CONTEXT_BUDGET_CHARS") {
        budget = n as usize;
    }
    if let Some(n) = o.context_budget_chars.filter(|n| *n >= 1) {
        budget = n;
    }

    let mut lag = DEFAULT_CONSOLIDATION_LAG_DAYS;
    if let Some(n) = toml_pos_int(lint_cfg, "consolidation_lag_days") {
        lag = n;
    }
    if let Some(n) = env_pos_int("MBOOST_CONSOLIDATION_LAG_DAYS") {
        lag = n;
    }
    if let Some(n) = o.consolidation_lag_days.filter(|n| *n >= 1) {
        lag = n;
    }

    let mut hl = DEFAULT_RECENCY_HALF_LIFE_DAYS;
    if let Some(f) = toml_pos_num(search_cfg, "recency_half_life_days") {
        hl = f;
    }
    if let Some(f) = std::env::var("MBOOST_RECENCY_HALF_LIFE_DAYS")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|f| *f > 0.0)
    {
        hl = f;
    }
    if let Some(f) = o.recency_half_life_days.filter(|f| *f > 0.0) {
        hl = f;
    }

    Ok(AppConfig {
        root,
        memory_dir,
        memory_file,
        data_dir,
        model_cache,
        excluded_dirs: excluded,
        lint_excluded_dirs: lint_excl,
        max_chunk_chars,
        model_key: spec.key,
        local_threads: threads,
        context_budget_chars: budget,
        consolidation_lag_days: lag,
        consolidation_min_daily: DEFAULT_CONSOLIDATION_MIN_DAILY,
        recency_half_life_days: hl,
    })
}

fn has_top_level_md(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .any(|e| e.path().extension().is_some_and(|x| x == "md") && e.path().is_file())
        })
        .unwrap_or(false)
}

/// Write `content` atomically (same-directory temp file + rename).
pub fn atomic_write_text(path: &Path, content: &str) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut tmp = tempfile::Builder::new()
        .prefix(&format!(".{name}."))
        .suffix(".tmp")
        .tempfile_in(parent)?;
    tmp.write_all(content.as_bytes())?;
    tmp.flush()?;
    tmp.persist(path).map_err(|e| Error::Io(e.error))?;
    Ok(())
}

/// Copy permission bits from `ref_path` (or its parent) onto `target` (best effort).
pub fn align_permissions(target: &Path, ref_path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = if ref_path.exists() {
            std::fs::metadata(ref_path)
        } else {
            ref_path
                .parent()
                .map(std::fs::metadata)
                .unwrap_or_else(|| Err(std::io::ErrorKind::NotFound.into()))
        };
        if let Ok(m) = meta {
            let mode = (m.permissions().mode() & 0o666) | 0o600;
            let _ = std::fs::set_permissions(target, std::fs::Permissions::from_mode(mode));
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (target, ref_path);
    }
}

/// Run `f` while holding an exclusive advisory lock on `.{name}.lock` next to `target`.
/// `f` receives `true` when the lock was taken; with `create_parent == false` and a missing parent it is
/// called with `false` and no lock is held.
pub fn with_file_lock<T>(
    target: &Path,
    create_parent: bool,
    f: impl FnOnce(bool) -> Result<T>,
) -> Result<T> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    if !create_parent && !parent.exists() {
        return f(false);
    }
    if create_parent {
        std::fs::create_dir_all(&parent)?;
    }
    let resolved = resolve_lenient(target);
    let name = resolved
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let lock_path = resolved.with_file_name(format!(".{name}.lock"));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .or_else(|_| std::fs::OpenOptions::new().read(true).open(&lock_path))?;
    file.lock()?;
    let res = f(true);
    let _ = file.unlock();
    res
}
