//! Integration tests for TOML config parsing, discovery, path resolution, and precedence.
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Mutex, MutexGuard};

use mboost::config::{self, LoadOpts, resolve_lenient};
use mboost::error::Error;

static ENV_LOCK: Mutex<()> = Mutex::new(());

const MBOOST_ENV_VARS: &[&str] = &[
    "MBOOST_CONFIG",
    "MBOOST_ROOT",
    "MBOOST_MEMORY_DIR",
    "MBOOST_MEMORY_FILE",
    "MBOOST_DATA_DIR",
    "MBOOST_MODEL_CACHE",
    "MBOOST_EXCLUDE_DIRS",
    "MBOOST_LINT_EXCLUDE_DIRS",
    "MBOOST_MAX_CHUNK_CHARS",
    "MBOOST_MODEL",
    "MBOOST_LOCAL_THREADS",
    "MBOOST_CONTEXT_BUDGET_CHARS",
    "MBOOST_CONSOLIDATION_LAG_DAYS",
    "MBOOST_RECENCY_HALF_LIFE_DAYS",
];

struct EnvGuard {
    _lock: MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn clean() -> Self {
        let lock = ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut saved = Vec::with_capacity(MBOOST_ENV_VARS.len());
        for &k in MBOOST_ENV_VARS {
            saved.push((k, std::env::var(k).ok()));
            // SAFETY: serialized by ENV_LOCK across all tests in this binary.
            unsafe { std::env::remove_var(k) };
        }
        Self { _lock: lock, saved }
    }

    fn set(&self, k: &str, v: &str) {
        // SAFETY: serialized by ENV_LOCK across all tests in this binary.
        unsafe { std::env::set_var(k, v) };
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in &self.saved {
            // SAFETY: serialized by ENV_LOCK across all tests in this binary.
            unsafe {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn str_set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn bundled_example_toml_loads_via_api_and_cli() {
    let _env = EnvGuard::clean();
    let root = repo_root();
    let example = root.join("mboost.toml.example");

    let cfg = config::load_config(&LoadOpts {
        config_file: Some(example.to_string_lossy().into_owned()),
        cwd: Some(root.clone()),
        ..Default::default()
    })
    .unwrap();

    assert_eq!(cfg.model_key, "multilingual-e5-small");
    assert_eq!(cfg.max_chunk_chars, 1200);
    assert_eq!(cfg.context_budget_chars, 6000);
    assert_eq!(cfg.consolidation_lag_days, 7);
    assert_eq!(cfg.memory_dir, resolve_lenient(&root.join("memory")));
    assert_eq!(
        cfg.memory_file,
        Some(resolve_lenient(&root.join("MEMORY.md")))
    );
    assert_eq!(cfg.data_dir, resolve_lenient(&root.join(".mboost")));
    assert_eq!(cfg.excluded_dirs, str_set(&["index", ".mboost", ".git"]));
    assert_eq!(cfg.lint_excluded_dirs, str_set(&["bank"]));

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mboost"));
    cmd.current_dir(&root)
        .args(["--config", "mboost.toml.example", "status"]);
    for &k in MBOOST_ENV_VARS {
        cmd.env_remove(k);
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "status failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("# muse-memory status"), "stdout={stdout}");
}

#[test]
fn auto_discovers_mboost_toml_in_root_and_cwd() {
    let _env = EnvGuard::clean();
    let tmp = tempfile::tempdir().unwrap();
    let root_dir = tmp.path().join("corpus");
    let cwd_dir = tmp.path().join("work");
    std::fs::create_dir_all(&root_dir).unwrap();
    std::fs::create_dir_all(&cwd_dir).unwrap();

    // 1. mboost.toml in root
    std::fs::write(
        root_dir.join("mboost.toml"),
        "[search]\nmodel = \"ruri-v3-30m\"\n",
    )
    .unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(root_dir.to_string_lossy().into_owned()),
        cwd: Some(cwd_dir.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(cfg.model_key, "ruri-v3-30m");

    // 2. When both root and cwd have mboost.toml, root wins
    std::fs::write(
        cwd_dir.join("mboost.toml"),
        "[search]\nmodel = \"static-multilingual\"\n",
    )
    .unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(root_dir.to_string_lossy().into_owned()),
        cwd: Some(cwd_dir.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(cfg.model_key, "ruri-v3-30m");

    // 3. When only cwd has mboost.toml, cwd is discovered
    std::fs::remove_file(root_dir.join("mboost.toml")).unwrap();
    let cfg = config::load_config(&LoadOpts {
        root: Some(root_dir.to_string_lossy().into_owned()),
        cwd: Some(cwd_dir.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(cfg.model_key, "static-multilingual");
}

#[test]
fn precedence_cli_over_env_over_toml_over_defaults() {
    let env = EnvGuard::clean();
    let tmp = tempfile::tempdir().unwrap();
    let base = resolve_lenient(tmp.path());
    let toml_path = base.join("mboost.toml");
    std::fs::write(
        &toml_path,
        r#"
[corpus]
memory_dir = "./toml-mem"
memory_file = ""
exclude_dirs = ["drafts"]
max_chunk_chars = 900

[storage]
data_dir = "./toml-data"

[search]
model = "embeddinggemma-300m"
local_threads = 3
recency_half_life_days = 45.5

[lint]
exclude_dirs = ["archive", "bank"]
context_budget_chars = 8000
consolidation_lag_days = 14
"#,
    )
    .unwrap();

    // 1. TOML overrides defaults
    let cfg = config::load_config(&LoadOpts {
        config_file: Some(toml_path.to_string_lossy().into_owned()),
        cwd: Some(base.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(cfg.model_key, "embeddinggemma-300m");
    assert_eq!(cfg.data_dir, base.join("toml-data"));
    assert_eq!(cfg.memory_dir, base.join("toml-mem"));
    assert_eq!(cfg.memory_file, None);
    assert_eq!(
        cfg.excluded_dirs,
        str_set(&["index", ".mboost", ".git", "drafts"])
    );
    assert_eq!(cfg.lint_excluded_dirs, str_set(&["archive", "bank"]));
    assert_eq!(cfg.max_chunk_chars, 900);
    assert_eq!(cfg.local_threads, 3);
    assert_eq!(cfg.context_budget_chars, 8000);
    assert_eq!(cfg.consolidation_lag_days, 14);
    assert!((cfg.recency_half_life_days - 45.5).abs() < 1e-9);

    // 2. MBOOST_* env overrides TOML
    env.set("MBOOST_MODEL", "ruri-v3-30m");
    env.set("MBOOST_DATA_DIR", "./env-data");
    env.set("MBOOST_MEMORY_DIR", "./env-mem");
    env.set("MBOOST_MEMORY_FILE", "./ENV_MEMORY.md");
    env.set("MBOOST_EXCLUDE_DIRS", "scratch, tmp-notes");
    env.set("MBOOST_LINT_EXCLUDE_DIRS", "private");
    env.set("MBOOST_MAX_CHUNK_CHARS", "1500");
    env.set("MBOOST_LOCAL_THREADS", "5");
    env.set("MBOOST_CONTEXT_BUDGET_CHARS", "9500");
    env.set("MBOOST_CONSOLIDATION_LAG_DAYS", "21");
    env.set("MBOOST_RECENCY_HALF_LIFE_DAYS", "30.25");

    let cfg = config::load_config(&LoadOpts {
        config_file: Some(toml_path.to_string_lossy().into_owned()),
        cwd: Some(base.clone()),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(cfg.model_key, "ruri-v3-30m");
    assert_eq!(cfg.data_dir, base.join("env-data"));
    assert_eq!(cfg.memory_dir, base.join("env-mem"));
    assert_eq!(cfg.memory_file, Some(base.join("ENV_MEMORY.md")));
    assert_eq!(
        cfg.excluded_dirs,
        str_set(&["index", ".mboost", ".git", "drafts", "scratch", "tmp-notes"])
    );
    assert_eq!(cfg.lint_excluded_dirs, str_set(&["private"]));
    assert_eq!(cfg.max_chunk_chars, 1500);
    assert_eq!(cfg.local_threads, 5);
    assert_eq!(cfg.context_budget_chars, 9500);
    assert_eq!(cfg.consolidation_lag_days, 21);
    assert!((cfg.recency_half_life_days - 30.25).abs() < 1e-9);

    // 3. CLI flags override env and TOML
    let cfg = config::load_config(&LoadOpts {
        config_file: Some(toml_path.to_string_lossy().into_owned()),
        cwd: Some(base.clone()),
        model: Some("static-embedding-japanese".into()),
        data_dir: Some("./cli-data".into()),
        memory_dir: Some("./cli-mem".into()),
        memory_file: Some(String::new()),
        excluded_dirs: Some(vec!["vendor".into()]),
        lint_excluded_dirs: Some(vec!["generated".into()]),
        max_chunk_chars: Some(700),
        threads: Some(4),
        context_budget_chars: Some(4000),
        consolidation_lag_days: Some(3),
        recency_half_life_days: Some(15.0),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(cfg.model_key, "static-embedding-japanese");
    assert_eq!(cfg.data_dir, base.join("cli-data"));
    assert_eq!(cfg.memory_dir, base.join("cli-mem"));
    assert_eq!(cfg.memory_file, None);
    assert_eq!(
        cfg.excluded_dirs,
        str_set(&[
            "index",
            ".mboost",
            ".git",
            "drafts",
            "scratch",
            "tmp-notes",
            "vendor",
        ])
    );
    assert_eq!(cfg.lint_excluded_dirs, str_set(&["generated"]));
    assert_eq!(cfg.max_chunk_chars, 700);
    assert_eq!(cfg.local_threads, 4);
    assert_eq!(cfg.context_budget_chars, 4000);
    assert_eq!(cfg.consolidation_lag_days, 3);
    assert!((cfg.recency_half_life_days - 15.0).abs() < 1e-9);
}

#[test]
fn relative_paths_in_toml_resolve_against_toml_parent_dir() {
    let _env = EnvGuard::clean();
    let tmp = tempfile::tempdir().unwrap();
    let root = resolve_lenient(tmp.path());
    let cfg_dir = root.join("configs");
    let other_cwd = root.join("elsewhere");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::create_dir_all(&other_cwd).unwrap();

    let toml_path = cfg_dir.join("mboost.toml");
    std::fs::write(
        &toml_path,
        r#"
[corpus]
root = "../workspace"
memory_dir = "../workspace/notes"
memory_file = "../workspace/TOP.md"

[storage]
data_dir = "../state/data"
model_cache = "../state/models"
"#,
    )
    .unwrap();

    let cfg = config::load_config(&LoadOpts {
        config_file: Some(toml_path.to_string_lossy().into_owned()),
        cwd: Some(other_cwd),
        ..Default::default()
    })
    .unwrap();

    assert_eq!(cfg.root, root.join("workspace"));
    assert_eq!(cfg.memory_dir, root.join("workspace/notes"));
    assert_eq!(cfg.memory_file, Some(root.join("workspace/TOP.md")));
    assert_eq!(cfg.data_dir, root.join("state/data"));
    assert_eq!(cfg.model_cache, root.join("state/models"));
}

#[test]
fn invalid_toml_returns_invalid_error() {
    let _env = EnvGuard::clean();
    let tmp = tempfile::tempdir().unwrap();
    let bad = tmp.path().join("broken.toml");
    std::fs::write(&bad, "[corpus\nmemory_dir =\n").unwrap();

    let err = config::load_config(&LoadOpts {
        config_file: Some(bad.to_string_lossy().into_owned()),
        cwd: Some(tmp.path().to_path_buf()),
        ..Default::default()
    })
    .unwrap_err();

    match err {
        Error::Invalid(msg) => assert!(msg.contains("Invalid TOML"), "msg={msg}"),
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}
