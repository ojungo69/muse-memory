#!/bin/sh
# Install prebuilt muse-memory (`mboost` + `muse-memory`) binaries without sudo.
# Environment variables:
#   MBOOST_VERSION      Release tag to install (default: latest, e.g. v1.0.0)
#   MBOOST_INSTALL_DIR  Target directory (default: $HOME/.local/bin)
set -eu

REPO="ojungo69/muse-memory"
GITHUB_BASE="https://github.com/${REPO}"
API_LATEST="https://api.github.com/repos/${REPO}/releases/latest"

log() {
    printf '%s\n' "$*"
}

warn() {
    printf 'warning: %s\n' "$*" >&2
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

have() {
    cmd="$1"
    command -v "$cmd" >/dev/null 2>&1
}

fetch_text() {
    url="$1"
    if have curl; then
        curl --proto '=https' --tlsv1.2 -fsSL -H "User-Agent: muse-memory-installer" "$url"
    elif have wget; then
        wget --https-only -qO- --header="User-Agent: muse-memory-installer" "$url"
    else
        die "curl or wget is required to download muse-memory"
    fi
}

download_file() {
    url="$1"
    dest="$2"
    if have curl; then
        curl --proto '=https' --tlsv1.2 -fsSL -H "User-Agent: muse-memory-installer" -o "$dest" "$url"
    elif have wget; then
        wget --https-only -qO "$dest" --header="User-Agent: muse-memory-installer" "$url"
    else
        die "curl or wget is required to download muse-memory"
    fi
}

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$arch" in
        arm64|aarch64) norm_arch="aarch64" ;;
        x86_64|amd64)  norm_arch="x86_64" ;;
        *) die "unsupported CPU architecture: ${arch} (build from source with: cargo install --git ${GITHUB_BASE})" ;;
    esac

    case "${os}:${norm_arch}" in
        Darwin:aarch64) printf '%s\n' "aarch64-apple-darwin" ;;
        Darwin:x86_64)
            die "prebuilt binaries for Intel macOS (x86_64-apple-darwin) are not published (ort 2.0 does not ship prebuilt static archives for Intel macOS); see ${GITHUB_BASE}#limitations"
            ;;
        Linux:x86_64)   printf '%s\n' "x86_64-unknown-linux-gnu" ;;
        Linux:aarch64)
            die "prebuilt binaries for Linux aarch64 are not published yet; build from source with: cargo install --git ${GITHUB_BASE}"
            ;;
        *)
            die "unsupported OS/arch combination: ${os}/${arch} (supported: macOS arm64, Linux x86_64)"
            ;;
    esac
}

resolve_version() {
    requested="${MBOOST_VERSION:-latest}"
    if [ -z "$requested" ] || [ "$requested" = "latest" ]; then
        tag=""
        if api_json="$(fetch_text "$API_LATEST" 2>/dev/null)"; then
            tag="$(printf '%s\n' "$api_json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
        fi
        # Fallback to HTML redirect if GitHub API is rate-limited.
        if [ -z "$tag" ] && have curl; then
            effective_url="$(curl --proto '=https' --tlsv1.2 -fsSL -o /dev/null -w '%{url_effective}' "${GITHUB_BASE}/releases/latest" 2>/dev/null || true)"
            case "$effective_url" in
                */releases/tag/*) tag="${effective_url##*/releases/tag/}" ;;
                *) : ;;
            esac
        fi
        [ -n "$tag" ] || die "failed to determine latest release tag from GitHub (set MBOOST_VERSION=v1.0.0 to install a specific version)"
    else
        case "$requested" in
            v*) tag="$requested" ;;
            *)  tag="v${requested}" ;;
        esac
    fi

    case "$tag" in
        *[!A-Za-z0-9._-]*) die "invalid version tag: ${tag}" ;;
        *) : ;;
    esac
    printf '%s\n' "$tag"
}

compute_sha256() {
    file="$1"
    if have sha256sum; then
        sha256sum "$file" | awk '{print tolower($1)}'
    elif have shasum; then
        shasum -a 256 "$file" | awk '{print tolower($1)}'
    else
        die "neither sha256sum nor shasum is installed; cannot verify download integrity"
    fi
}

verify_checksum() {
    archive_path="$1"
    archive_name="$2"
    sums_path="$3"

    expected="$(awk -v name="$archive_name" '
        $2 == name || $2 == ("*" name) { print tolower($1); exit }
    ' "$sums_path")"

    [ -n "$expected" ] || die "checksum entry for ${archive_name} not found in SHA256SUMS.txt"

    actual="$(compute_sha256 "$archive_path")"
    if [ "$expected" != "$actual" ]; then
        die "SHA-256 mismatch for ${archive_name}: expected ${expected}, got ${actual}"
    fi
}

install_binary() {
    src="$1"
    dest_dir="$2"
    bin_name="$3"
    tmp_dest="${dest_dir}/.${bin_name}.tmp.$$"

    cp "$src" "$tmp_dest"
    chmod 755 "$tmp_dest"
    mv -f "$tmp_dest" "${dest_dir}/${bin_name}"
}

main() {
    have tar || die "tar is required to extract muse-memory"

    target="$(detect_target)"
    tag="$(resolve_version)"

    if [ -n "${MBOOST_INSTALL_DIR:-}" ]; then
        install_dir="$MBOOST_INSTALL_DIR"
    else
        [ -n "${HOME:-}" ] || die "HOME is not set; specify MBOOST_INSTALL_DIR"
        install_dir="${HOME}/.local/bin"
    fi
    # Strip trailing slash unless install_dir is root.
    if [ "$install_dir" != "/" ]; then
        install_dir="${install_dir%/}"
    fi

    pkg="muse-memory-${tag}-${target}"
    archive="${pkg}.tar.gz"
    release_url="${GITHUB_BASE}/releases/download/${tag}"

    tmpdir="$(mktemp -d 2>/dev/null || mktemp -d -t muse-memory-install)"
    trap 'rm -rf "$tmpdir"' EXIT INT TERM

    log "Installing muse-memory ${tag} (${target})..."
    download_file "${release_url}/${archive}" "${tmpdir}/${archive}"
    download_file "${release_url}/SHA256SUMS.txt" "${tmpdir}/SHA256SUMS.txt"

    verify_checksum "${tmpdir}/${archive}" "$archive" "${tmpdir}/SHA256SUMS.txt"
    log "Verified SHA-256 checksum."

    tar -xzf "${tmpdir}/${archive}" -C "$tmpdir"

    if [ -f "${tmpdir}/${pkg}/mboost" ] && [ -f "${tmpdir}/${pkg}/muse-memory" ]; then
        bin_src_dir="${tmpdir}/${pkg}"
    elif [ -f "${tmpdir}/mboost" ] && [ -f "${tmpdir}/muse-memory" ]; then
        bin_src_dir="$tmpdir"
    else
        die "archive ${archive} did not contain expected mboost and muse-memory binaries"
    fi

    mkdir -p "$install_dir"
    install_binary "${bin_src_dir}/mboost" "$install_dir" "mboost"
    install_binary "${bin_src_dir}/muse-memory" "$install_dir" "muse-memory"

    log "Installed:"
    log "  ${install_dir}/mboost"
    log "  ${install_dir}/muse-memory"

    case ":${PATH:-}:" in
        *":${install_dir}:"*) ;;
        *)
            log ""
            warn "${install_dir} is not in your PATH."
            log "Add it to your shell profile (~/.zshrc or ~/.bashrc):"
            log "  export PATH=\"${install_dir}:\$PATH\""
            ;;
    esac

    log ""
    log "Next step:"
    log "  mboost init"
}

main "$@"
