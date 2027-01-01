# Maintainer: local user <local@localhost>
pkgname=cinder
pkgver=1.1.0
pkgrel=1
pkgdesc='Ultra-fast local-only terminal AI cockpit (Ollama & native llama.cpp, zero OpenAI)'
arch=('x86_64' 'aarch64')
license=('MIT')
depends=('gcc-libs')
# Arch base-devel provides the C compiler/linker toolchain required to build bundled rusqlite (sqlite3).
makedepends=('cargo' 'git')
optdepends=(
  'ollama: native local Ollama model runner'
  'llama.cpp: native local llama-server runner'
  'wl-clipboard: Wayland clipboard support for code block copying (wl-copy)'
)
source=()
sha256sums=()

# Build directly from the generated local project folder:
#   makepkg -si
prepare() {
  export RUSTUP_TOOLCHAIN=stable
  if [[ -f "${startdir}/Cargo.toml" ]]; then
    ln -sfn "${startdir}" "${srcdir}/${pkgname}"
  fi
}

build() {
  cd "${srcdir}/${pkgname}"
  export RUSTUP_TOOLCHAIN=stable
  export CARGO_TARGET_DIR=target
  if [[ -f Cargo.lock ]]; then
    cargo build --release --locked
  else
    cargo build --release
  fi
}

check() {
  cd "${srcdir}/${pkgname}"
  export RUSTUP_TOOLCHAIN=stable
  if [[ -f Cargo.lock ]]; then
    cargo test --release --locked
  else
    cargo test --release
  fi
}

package() {
  cd "${srcdir}/${pkgname}"
  install -Dm755 "target/release/cinder" "${pkgdir}/usr/bin/cinder"
  install -Dm644 "config.toml" "${pkgdir}/usr/share/doc/${pkgname}/config.toml.example"
  install -Dm644 "README.md" "${pkgdir}/usr/share/doc/${pkgname}/README.md"
}
