# Multi-stage Linux (linux/amd64) image for Glama / MCP Inspector introspection
# and containerized stdio usage. Pre-bakes examples/corpus with an offline FTS5
# index so `initialize`, `tools/list`, and tool calls work immediately without
# network downloads.
#
# Mount a real workspace at runtime:
#   docker run --rm -i -v "$PWD":/workspace <image>
# For read-only workspace mounts, pass `-e MBOOST_DATA_DIR=/tmp/.mboost`.

FROM rust:1-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
COPY integrations ./integrations

RUN cargo build --release --locked --bin mboost --bin muse-memory

FROM debian:bookworm-slim

LABEL io.modelcontextprotocol.server.name="io.github.ojungo69/muse-memory" \
      org.opencontainers.image.source="https://github.com/ojungo69/muse-memory" \
      org.opencontainers.image.description="Read-only Rust MCP server for Meta Muse & Markdown: offline FTS5/ONNX search, graph & doctor." \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system mboost \
 && useradd --system --gid mboost --create-home mboost

COPY --from=builder /src/target/release/mboost /usr/local/bin/mboost
COPY --from=builder /src/target/release/muse-memory /usr/local/bin/muse-memory

COPY --chown=mboost:mboost examples/corpus /workspace

USER mboost
WORKDIR /workspace
RUN mboost index --fts-only --root /workspace >/dev/null

ENTRYPOINT ["mboost"]
CMD ["mcp", "--root", "/workspace"]
