# Contributing to muse-memory

Thanks for helping improve `muse-memory` (`mboost`). This repository is a single-binary Rust workspace (edition 2024, MSRV 1.92).

## Prerequisites

- Rust stable toolchain (`>= 1.92`) with `rustfmt` and `clippy`:
  ```bash
  rustup component add rustfmt clippy
  ```
- macOS builds link `clang_rt.osx` automatically via `build.rs` for static ONNX Runtime.
- Linux builds require a standard C/C++ toolchain (`cc` / `libstdc++`).

## Required Local Checks

Run all three checks before opening a pull request (CI enforces the exact same commands on Linux and macOS):

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Format code automatically with `cargo fmt --all`.

## Core Invariants

Every change must preserve these guarantees:

1. **Strictly read-only on user Markdown corpora**:
   - Never modify, create, or delete files inside `memory_dir` or `memory_file` (`MEMORY.md`).
   - All generated state (`index.db`, `lint-ack.json`, `model-cache/`, reports) stays inside `data_dir` (`.mboost/` by default) or writes to `stdout`.
   - Preserve `--out` path guards (reject symlinks and writes inside the corpus) and `get` traversal/symlink protections.
2. **Default-on secret redaction**:
   - Search, retrieval, and MCP tool outputs redact detected secrets by default (`redact: true`), with explicit opt-out (`--no-redact` / `redact: false`).
3. **Offline-first tests**:
   - Default `cargo test` must run cleanly without network access or downloading ONNX models.

## Secret-Free Test Rule

Never write realistic secret or credential literals (API keys, cloud/GitHub/AI provider tokens, private key headers, bearer tokens) in tests, fixtures, or documentation.

- Always construct dummy test tokens dynamically at runtime in tests (for example, `["sk-", "test", ...].concat()` or joining fragments at runtime).
- This prevents false positives in secret scanners and ensures no real-looking credentials ever enter git history.

## Pull Requests

- Keep pull requests focused on a single concern and add or update tests for new behavior or bug fixes.
- Preserve existing `--json` and MCP JSON-RPC field names unless a breaking change is explicitly intended and documented.
- Update `integrations/muse/` or docs when adding or changing CLI flags or MCP tools.
