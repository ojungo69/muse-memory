//! Workspace-local integration generator for Meta Muse, Claude Code, Cursor, and Codex (`mboost connect`).
//!
//! Dry-run by default (`--apply` opts in to writing). Never touches `MEMORY.md`, `memory/`,
//! `AGENTS.md`, `USER.md`, `SOUL.md`, or `$HOME` global config files.

use std::path::{Path, PathBuf};

use clap::ValueEnum;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::config::{self, AppConfig};
use crate::error::{Error, Result};

pub const SKILL_MD: &str = include_str!("../integrations/muse/SKILL.md");
pub const AGENTS_SNIPPET_MD: &str = include_str!("../integrations/muse/AGENTS.snippet.md");
pub const MCP_CONFIG_EXAMPLE_JSON: &str =
    include_str!("../integrations/muse/mcp-config.example.json");

pub const MUSE_ONE_PROMPT: &str = "Set up `muse-memory` for this workspace: run `mboost init` and `mboost connect --target muse`, then run `mboost doctor --json` and summarize any high-priority findings without modifying my `MEMORY.md` or `memory/` files unless I approve.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Target {
    Muse,
    Claude,
    Cursor,
    Codex,
    All,
}

impl Target {
    pub fn as_str(self) -> &'static str {
        match self {
            Target::Muse => "muse",
            Target::Claude => "claude",
            Target::Cursor => "cursor",
            Target::Codex => "codex",
            Target::All => "all",
        }
    }
}

pub struct ConnectOptions<'a> {
    pub cfg: &'a AppConfig,
    pub target: Target,
    pub apply: bool,
    pub json: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConnectAction {
    pub target: String,
    pub path: String,
    /// `"write"` | `"merge_json"`.
    pub kind: String,
    pub applied: bool,
    pub description: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConnectReport {
    pub target: String,
    pub apply: bool,
    pub root: String,
    pub command: String,
    pub mcp_config: Value,
    pub codex_toml: String,
    pub muse_prompt: String,
    pub actions: Vec<ConnectAction>,
    pub next_steps: Vec<String>,
}

/// Resolve the `mboost` binary path (`current_exe`, falling back to `"mboost"`).
pub fn resolve_mboost_command() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.to_str().map(String::from))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "mboost".into())
}

fn mcp_args(cfg: &AppConfig) -> Vec<String> {
    let mut args = vec![
        "mcp".to_string(),
        "--root".to_string(),
        cfg.root.to_string_lossy().into_owned(),
    ];
    let default_md = config::resolve_lenient(&cfg.root.join("memory"));
    let cur_md = config::resolve_lenient(&cfg.memory_dir);
    if cur_md != default_md {
        args.push("--memory-dir".into());
        args.push(cfg.memory_dir.to_string_lossy().into_owned());
    }
    match &cfg.memory_file {
        None => {
            args.push("--memory-file".into());
            args.push(String::new());
        }
        Some(mf) => {
            if config::resolve_lenient(mf) != config::resolve_lenient(&cfg.root.join("MEMORY.md")) {
                args.push("--memory-file".into());
                args.push(mf.to_string_lossy().into_owned());
            }
        }
    }
    let default_dd = config::resolve_lenient(&cfg.root.join(".mboost"));
    if config::resolve_lenient(&cfg.data_dir) != default_dd {
        args.push("--data-dir".into());
        args.push(cfg.data_dir.to_string_lossy().into_owned());
    }
    for dir in &cfg.excluded_dirs {
        if !config::DEFAULT_EXCLUDED_DIRS.contains(&dir.as_str()) {
            args.push("--exclude".into());
            args.push(dir.clone());
        }
    }
    args
}

fn mcp_env(cfg: &AppConfig) -> Vec<(String, String)> {
    let mut env = vec![("MBOOST_MODEL".to_string(), cfg.model_key.clone())];
    let default_cache = config::resolve_lenient(&cfg.data_dir.join("model-cache"));
    if config::resolve_lenient(&cfg.model_cache) != default_cache {
        env.push((
            "MBOOST_MODEL_CACHE".to_string(),
            cfg.model_cache.to_string_lossy().into_owned(),
        ));
    }
    env
}

fn server_entry(command: &str, cfg: &AppConfig) -> Value {
    let args = mcp_args(cfg);
    let mut env_obj = serde_json::Map::new();
    for (k, v) in mcp_env(cfg) {
        env_obj.insert(k, Value::String(v));
    }
    json!({
        "command": command,
        "args": args,
        "env": Value::Object(env_obj),
    })
}

fn render_mcp_config(command: &str, cfg: &AppConfig) -> Value {
    json!({
        "mcpServers": {
            "muse-memory": server_entry(command, cfg),
        },
    })
}

fn render_codex_toml(command: &str, cfg: &AppConfig) -> String {
    let cmd = toml::Value::String(command.to_string());
    let args: Vec<String> = mcp_args(cfg)
        .into_iter()
        .map(|a| toml::Value::String(a).to_string())
        .collect();
    let env_lines: Vec<String> = mcp_env(cfg)
        .into_iter()
        .map(|(k, v)| format!("{k} = {}", toml::Value::String(v)))
        .collect();
    format!(
        "[mcp_servers.muse-memory]\ncommand = {cmd}\nargs = [{}]\n\n[mcp_servers.muse-memory.env]\n{}\n",
        args.join(", "),
        env_lines.join("\n")
    )
}

/// Refuse symlinks and any read-only corpus file before writing a connect artifact.
fn ensure_safe_connect_target(path: &Path, cfg: &AppConfig) -> Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(Error::invalid(format!(
            "connect refuses to overwrite symlink: {}",
            path.display()
        )));
    }
    let real = config::resolve_lenient(path);
    if path.is_dir() || real.is_dir() {
        return Err(Error::invalid(format!(
            "connect target is a directory: {}",
            path.display()
        )));
    }
    if let Some(mf) = &cfg.memory_file
        && real == config::resolve_lenient(mf)
    {
        return Err(Error::invalid(format!(
            "connect refuses to overwrite memory file: {}",
            path.display()
        )));
    }
    for ctx_name in config::STANDING_CONTEXT_FILES {
        if real == config::resolve_lenient(&cfg.root.join(ctx_name)) {
            return Err(Error::invalid(format!(
                "connect refuses to overwrite context file: {}",
                path.display()
            )));
        }
    }
    let root_real = config::resolve_lenient(&cfg.root);
    let md_real = config::resolve_lenient(&cfg.memory_dir);
    let dd_real = config::resolve_lenient(&cfg.data_dir);
    let in_data_dir = real != dd_real && real.starts_with(&dd_real);
    let in_root = real.starts_with(&root_real);
    if !in_root && !in_data_dir {
        return Err(Error::invalid(format!(
            "connect refuses to write outside workspace root (check parent symlinks): {}",
            path.display()
        )));
    }
    let is_dot_mcp = path
        .file_name()
        .is_some_and(|n| n == ".mcp.json" || n == "mcp.json");
    if (real == md_real || real.starts_with(&md_real)) && !in_data_dir && !is_dot_mcp {
        return Err(Error::invalid(format!(
            "connect refuses to write inside read-only memory directory: {}",
            path.display()
        )));
    }
    Ok(())
}

fn write_checked(path: &Path, content: &str, cfg: &AppConfig) -> Result<()> {
    ensure_safe_connect_target(path, cfg)?;
    config::atomic_write_text(path, content)
}

fn merge_mcp_json(path: &Path, entry: &Value, cfg: &AppConfig) -> Result<()> {
    ensure_safe_connect_target(path, cfg)?;
    let mut root_obj: Map<String, Value> = if path.exists() {
        let raw = std::fs::read_to_string(path)?;
        if raw.trim().is_empty() {
            Map::new()
        } else {
            let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
                Error::invalid(format!(
                    "Existing JSON file {} is invalid: {e}",
                    path.display()
                ))
            })?;
            parsed.as_object().cloned().ok_or_else(|| {
                Error::invalid(format!(
                    "Existing JSON file {} must contain a top-level object",
                    path.display()
                ))
            })?
        }
    } else {
        Map::new()
    };

    let servers = match root_obj.entry("mcpServers".to_string()) {
        serde_json::map::Entry::Vacant(v) => v.insert(Value::Object(Map::new())),
        serde_json::map::Entry::Occupied(o) => o.into_mut(),
    };
    let servers_map = servers.as_object_mut().ok_or_else(|| {
        Error::invalid(format!(
            "Existing file {} has non-object `mcpServers` field",
            path.display()
        ))
    })?;
    servers_map.insert("muse-memory".into(), entry.clone());

    let encoded = format!(
        "{}\n",
        serde_json::to_string_pretty(&Value::Object(root_obj))?
    );
    config::atomic_write_text(path, &encoded)
}

/// Plan (dry-run) or apply workspace-local integration files for the chosen target(s).
pub fn run_connect(opts: &ConnectOptions) -> Result<ConnectReport> {
    let command = resolve_mboost_command();
    let mcp_config = render_mcp_config(&command, opts.cfg);
    let mcp_config_str = format!("{}\n", serde_json::to_string_pretty(&mcp_config)?);
    let entry = server_entry(&command, opts.cfg);
    let codex_toml = render_codex_toml(&command, opts.cfg);

    let targets: &[Target] = match opts.target {
        Target::All => &[Target::Muse, Target::Claude, Target::Cursor, Target::Codex],
        single => match single {
            Target::Muse => &[Target::Muse],
            Target::Claude => &[Target::Claude],
            Target::Cursor => &[Target::Cursor],
            Target::Codex => &[Target::Codex],
            Target::All => unreachable!(),
        },
    };

    let mut actions: Vec<ConnectAction> = Vec::new();
    let mut next_steps: Vec<String> = Vec::new();
    let integ_dir = opts.cfg.data_dir.join("integrations");

    for &t in targets {
        match t {
            Target::Muse => {
                let muse_dir = integ_dir.join("muse");
                let files: [(PathBuf, &str, &str); 3] = [
                    (
                        muse_dir.join("SKILL.md"),
                        SKILL_MD,
                        "Muse skill instructions (read-only companion)",
                    ),
                    (
                        muse_dir.join("AGENTS.snippet.md"),
                        AGENTS_SNIPPET_MD,
                        "Optional AGENTS.md snippet (never auto-merged)",
                    ),
                    (
                        muse_dir.join("mcp-config.json"),
                        &mcp_config_str,
                        "Resolved MCP server JSON for Meta Muse",
                    ),
                ];
                for (path, content, desc) in files {
                    if opts.apply {
                        write_checked(&path, content, opts.cfg)?;
                    }
                    actions.push(ConnectAction {
                        target: "muse".into(),
                        path: path.to_string_lossy().into_owned(),
                        kind: "write".into(),
                        applied: opts.apply,
                        description: desc.into(),
                    });
                }
                next_steps.push(format!(
                    "Meta Muse: paste the 1-prompt snippet in Muse chat, or copy {} into your Muse skills directory.",
                    muse_dir.join("SKILL.md").display()
                ));
            }
            Target::Claude => {
                let path = opts.cfg.root.join(".mcp.json");
                if opts.apply {
                    merge_mcp_json(&path, &entry, opts.cfg)?;
                }
                actions.push(ConnectAction {
                    target: "claude".into(),
                    path: path.to_string_lossy().into_owned(),
                    kind: "merge_json".into(),
                    applied: opts.apply,
                    description: "Merge `mcpServers.muse-memory` into workspace `.mcp.json` (preserves existing keys)".into(),
                });
                next_steps.push(format!(
                    "Claude Code (global optional): `claude mcp add muse-memory -- {} mcp --root {}`",
                    command,
                    opts.cfg.root.display()
                ));
            }
            Target::Cursor => {
                let path = opts.cfg.root.join(".cursor").join("mcp.json");
                if opts.apply {
                    merge_mcp_json(&path, &entry, opts.cfg)?;
                }
                actions.push(ConnectAction {
                    target: "cursor".into(),
                    path: path.to_string_lossy().into_owned(),
                    kind: "merge_json".into(),
                    applied: opts.apply,
                    description: "Merge `mcpServers.muse-memory` into workspace `.cursor/mcp.json` (preserves existing keys)".into(),
                });
                next_steps.push(format!(
                    "Cursor (global optional): merge {} into `~/.cursor/mcp.json`.",
                    path.display()
                ));
            }
            Target::Codex => {
                let path = integ_dir.join("codex").join("config.toml");
                if opts.apply {
                    write_checked(&path, &codex_toml, opts.cfg)?;
                }
                actions.push(ConnectAction {
                    target: "codex".into(),
                    path: path.to_string_lossy().into_owned(),
                    kind: "write".into(),
                    applied: opts.apply,
                    description:
                        "Write workspace-local Codex `[mcp_servers.muse-memory]` TOML snippet"
                            .into(),
                });
                next_steps.push(format!(
                    "Codex (global): append {} to `~/.codex/config.toml`.",
                    path.display()
                ));
            }
            Target::All => {}
        }
    }

    Ok(ConnectReport {
        target: opts.target.as_str().into(),
        apply: opts.apply,
        root: opts.cfg.root.to_string_lossy().into_owned(),
        command,
        mcp_config,
        codex_toml,
        muse_prompt: MUSE_ONE_PROMPT.into(),
        actions,
        next_steps,
    })
}

pub fn render_connect_json(report: &ConnectReport) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
}

pub fn render_connect_text(report: &ConnectReport) -> String {
    let mode = if report.apply {
        "applied"
    } else {
        "dry-run (re-run with --apply to write)"
    };
    let mut out = vec![
        format!("# muse-memory connect (target={}, {mode})", report.target),
        format!("root: {}", report.root),
        format!("command: {}", report.command),
        String::new(),
        "## Planned / written files (corpus & $HOME untouched)".into(),
    ];
    for a in &report.actions {
        let tag = if a.applied { "WROTE" } else { "WOULD" };
        out.push(format!(
            "- [{tag}] ({}/{}) {} — {}",
            a.target, a.kind, a.path, a.description
        ));
    }
    out.push(String::new());
    out.push("## MCP JSON config".into());
    out.push(serde_json::to_string_pretty(&report.mcp_config).unwrap_or_else(|_| "{}".into()));

    if report.target == "codex" || report.target == "all" {
        out.push(String::new());
        out.push("## Codex TOML snippet".into());
        out.push(report.codex_toml.trim_end().into());
    }
    if report.target == "muse" || report.target == "all" {
        out.push(String::new());
        out.push("## 1-Prompt Meta Muse Chat Paste Snippet".into());
        out.push(format!("> {}", report.muse_prompt));
    }
    if !report.next_steps.is_empty() {
        out.push(String::new());
        out.push("## Next steps".into());
        for s in &report.next_steps {
            out.push(format!("- {s}"));
        }
    }
    format!("{}\n", out.join("\n"))
}
