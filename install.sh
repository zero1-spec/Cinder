#!/usr/bin/env bash
set -euo pipefail

REPO="zero1-spec/Cinder"
INSTALL_DIR="${CINDER_INSTALL_DIR:-$HOME/.local/bin}"
TAG="${1:-}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Error: abhi sirf Linux builds available hain." >&2
  exit 1
fi

ARCH="$(uname -m)"
if [[ "$ARCH" != "x86_64" ]]; then
  echo "Error: abhi sirf x86_64 prebuilt binary available hai (detected: $ARCH)." >&2
  exit 1
fi

for cmd in curl tar sha256sum install mktemp; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: required tool missing: $cmd" >&2
    exit 1
  fi
done

if [[ -z "$TAG" ]]; then
  TAG="$(curl --proto '=https' --tlsv1.2 -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
fi

if [[ -z "$TAG" || ! "$TAG" =~ ^v[0-9] ]]; then
  echo "Error: valid release tag nahi mila (check GitHub Releases tab)." >&2
  exit 1
fi

PKG="cinder-${TAG}-x86_64-unknown-linux-gnu"
ARCHIVE="${PKG}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT INT TERM

echo "Downloading cinder ${TAG} ..."
curl --proto '=https' --tlsv1.2 -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMPDIR}/${ARCHIVE}"
curl --proto '=https' --tlsv1.2 -fsSL "${BASE_URL}/${ARCHIVE}.sha256" -o "${TMPDIR}/${ARCHIVE}.sha256"

echo "Verifying SHA-256 checksum ..."
(cd "$TMPDIR" && sha256sum -c "${ARCHIVE}.sha256")

tar -xzf "${TMPDIR}/${ARCHIVE}" -C "$TMPDIR"
mkdir -p "$INSTALL_DIR"
install -m 755 "${TMPDIR}/${PKG}/cinder" "${INSTALL_DIR}/cinder"

echo "Installed: ${INSTALL_DIR}/cinder (${TAG})"

case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "Note: ${INSTALL_DIR} abhi PATH mein nahi hai."
    echo "  fish: fish_add_path ${INSTALL_DIR}"
    echo "  bash: export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
