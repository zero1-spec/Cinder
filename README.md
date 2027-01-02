# cinder v1.1.0

Ultra-fast, local-only terminal AI cockpit built in Rust with `ratatui`, `crossterm`, `tokio`, bundled SQLite (`rusqlite`), `ignore`, and `similar`.
Designed for Linux (CachyOS / Hyprland / Kitty, Fedora, Debian/Ubuntu, and Nix) — tuned for low-VRAM GPUs.

- Zero OpenAI APIs, SDKs, or `/v1/chat/completions` endpoints.
- Zero cloud calls, API keys, or telemetry.
- `strict_localhost = true` by default (refuses non-loopback hosts unless explicitly disabled).
- Zero automatic shell execution and zero silent file overwrites (hash-verified `MODIFY`, `create_new(true)` `CREATE`/`export`/code saves, secret guard on `/add`, `@file`, and `@diff`).
- Strict workspace jail: canonicalizes paths and blocks `..` traversal and symlink escapes outside launch CWD.
- Append-only local edit audit log at `~/.local/share/cinder/edits.log` (logs timestamp, action, workspace, and relative path — never secrets or file contents).

## Install Build Dependencies (pick your distro)

Only `git` and a Rust toolchain (`rustup`/`cargo`) are needed to compile. `wl-clipboard`, `ollama`, and `llama-server` are optional.

### CachyOS / Arch Linux

```bash
sudo pacman -S --needed base-devel git rustup
rustup show active-toolchain >/dev/null 2>&1 || rustup default stable
# Optional: sudo pacman -S --needed wl-clipboard ollama
```

### Fedora

```bash
sudo dnf install gcc gcc-c++ make git rustup
rustup show active-toolchain >/dev/null 2>&1 || rustup default stable
# Optional: sudo dnf install wl-clipboard
```

### Debian / Ubuntu

```bash
sudo apt install build-essential git curl pkg-config
command -v rustup >/dev/null || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
# Optional: sudo apt install wl-clipboard
```

### Nix (dev shell)

```bash
nix-shell -p rustc cargo gcc git pkg-config
# Optional: wl-clipboard
```

## Local Runner Backends (optional — pick one or both)

- **Native Ollama** (default `http://127.0.0.1:11434`): enable/start `ollama serve` and pull a model (e.g. `ollama pull qwen3:8b`).
- **Native `llama.cpp`** (default `http://127.0.0.1:8080`, zero `/v1` routes — uses `/health`, `/props`, `/tokenize`, `/apply-template`, `/completion`):

```bash
llama-server -m ~/models/qwen3-8b-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 8192
```

## Test, Build & Install Globally

### Option A — `cargo install --path .` (all distros)

```bash
cargo test
cargo build --release
cargo install --path .
mkdir -p ~/.config/cinder
cp -n config.toml ~/.config/cinder/config.toml
```

Ensure `~/.cargo/bin` is in your `PATH`, then run `cinder` from **any** project directory:

```bash
cd ~/my-project && cinder
```

### Option B — Arch / CachyOS `PKGBUILD`

```bash
makepkg -si
```

This runs `cargo test --release`, installs `/usr/bin/cinder`, and places the example config at `/usr/share/doc/cinder/config.toml.example`.

Local data paths:
- Config, model profiles, keybindings, theme overrides & presets: `~/.config/cinder/config.toml`
- SQLite chat history: `~/.local/share/cinder/history.db`
- Append-only edit audit log: `~/.local/share/cinder/edits.log`
- Persistent edit checkpoints (per workspace hash, mode 0600): `~/.local/share/cinder/checkpoints/<hash>/`
- Optional workspace project memory (secret-guarded, capped at `memory_max_bytes`): `.cinder/memory.md`

## Keybindings (defaults — customizable in `[keybindings]`)

| Key | Action |
| --- | --- |
| `Ctrl+K` | Open fuzzy Command Palette (actions, commands, profiles, themes, presets, files) |
| `Ctrl+R` | Open Runner Switcher (Ollama / `llama.cpp`) |
| `Ctrl+M` / `F2` | Open fuzzy model picker (`F2` for terminals that send `Ctrl+M` as `Enter`) |
| `Ctrl+H` | Open SQLite thread history (search, pin `Ctrl+P`, tag `Ctrl+L`, fork `Ctrl+F`, filter `Ctrl+X`, bulk clean `Ctrl+B`, rename `Ctrl+R`, delete `Ctrl+D`, regen `Ctrl+G`) |
| `Ctrl+Y` / `Alt+Y` | Code block picker (`wl-copy` or save without overwrite) / quick-copy latest |
| `Ctrl+B` | Toggle collapsible workspace file tree sidebar (click files to attach/drop) |
| `Ctrl+D` | Open colored unified Diff Preview Modal (`y`/`n`/`a`/`Esc`, shows queue progress) |
| `Ctrl+J` | Toggle focus between Composer and Chat pane |
| `j` / `k` / `gg` / `G` | Vim scroll navigation when Chat pane is focused (`d`/`u` half-page, `t` drawer, `i` composer) |
| `Tab` | Accept `@file` / `@diff` fuzzy autocomplete in composer (or toggle focus if empty) |
| `Ctrl+T` / `Ctrl+Shift+T` | Expand/collapse thinking drawer / toggle `think` flag |
| `Enter` / `Alt+Enter` | Send message or run slash command / insert newline |
| Arrows / `Home` / `End` | Move the cursor in the prompt (`Ctrl`+`←`/`→` by word, `Ctrl+A`/`Ctrl+E` line start/end) |
| `Ctrl+W` / `Ctrl+U` | Delete the previous word / to the start of the line |
| `PgUp` / `PgDn` / `Ctrl+End` / Wheel | Scroll chat history / jump to bottom and resume auto-follow (`End` also works while the prompt is empty) |
| `Esc` | Stop active stream/pull cleanly, close modal, or return focus |
| `?` | Toggle Help overlay (when composer is empty) |
| `Ctrl+C` / `Ctrl+Q` | Quit |

## Slash Commands

- **Config, Runners & Diagnostics**: `/reload` · `/runner ollama|llamacpp` · `/profile [name]` · `/budget` · `/compact [keep]` · `/doctor` · `/bench [models...]`
- **Workspace, Memory & Safe Edits**: `/mode chat|read|edit` · `/edit` · `/tree [depth]` · `/add <path>` · `/add-diff` · `/suggest-files <query>` (`@auto`) · `/memory [reload|init]` · `/drop [path]` · `/files` · `/refresh` · `/grep <pattern>` · `/git` · `/diff` · `/undo` · `/checkpoints` · `/rollback [id]`
- **Privacy & Threads**: `/incognito` · `/new` · `/fork` · `/retry [model]` · `/rename <title>` · `/system <text|clear>` · `/preset <name>` · `/export md|json [file]` · `/clear`
- **Native Ollama & Tuning**: `/model [name]` · `/think on|off` · `/ctx <num>` · `/temp <num>` · `/ps` · `/unload` · `/pull <model>` · `/rm <model>` · `/show [model]` · `/theme <name>` · `/help`

## Kitty Glass Blur (Hyprland)

```conf
# ~/.config/kitty/kitty.conf (space-separated, no '=')
background_opacity 0.82
background_blur 24
```

Then switch to `/theme transparent` (or via `Ctrl+K`), customize colors under `[theme_overrides]` in `~/.config/cinder/config.toml`, and run `/reload`.
