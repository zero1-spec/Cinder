use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{anyhow, Context, Result};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::widgets::BorderType;
use serde::{Deserialize, Serialize};
use url::Url;

static CONFIG_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum RunnerKind {
    #[default]
    Ollama,
    #[serde(alias = "llama.cpp", alias = "llama-cpp")]
    LlamaCpp,
}

impl RunnerKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            RunnerKind::Ollama => "ollama",
            RunnerKind::LlamaCpp => "llamacpp",
        }
    }

    pub fn from_name(input: &str) -> Option<Self> {
        match input.trim().to_ascii_lowercase().as_str() {
            "ollama" => Some(RunnerKind::Ollama),
            "llamacpp" | "llama.cpp" | "llama-cpp" | "llama" => Some(RunnerKind::LlamaCpp),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ThemeOverrides {
    pub bg: Option<String>,
    pub fg: Option<String>,
    pub muted: Option<String>,
    pub border: Option<String>,
    pub border_active: Option<String>,
    pub accent: Option<String>,
    pub accent_alt: Option<String>,
    pub success: Option<String>,
    pub warn: Option<String>,
    pub error: Option<String>,
    pub code_bg: Option<String>,
    pub thinking_bg: Option<String>,
    pub thinking_fg: Option<String>,
    pub user_fg: Option<String>,
    pub selection_bg: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KeybindingsConfig {
    pub palette: String,
    pub runner_switcher: String,
    pub model_picker: String,
    pub history: String,
    pub code_picker: String,
    pub sidebar: String,
    pub diff_preview: String,
    pub toggle_drawer: String,
    pub focus_chat: String,
    pub help: String,
}

impl Default for KeybindingsConfig {
    fn default() -> Self {
        Self {
            palette: "ctrl+k".to_string(),
            runner_switcher: "ctrl+r".to_string(),
            model_picker: "ctrl+m".to_string(),
            history: "ctrl+h".to_string(),
            code_picker: "ctrl+y".to_string(),
            sidebar: "ctrl+b".to_string(),
            diff_preview: "ctrl+d".to_string(),
            toggle_drawer: "ctrl+t".to_string(),
            focus_chat: "ctrl+j".to_string(),
            help: "?".to_string(),
        }
    }
}

pub fn matches_binding(spec: &str, key: &KeyEvent) -> bool {
    let raw = spec.trim().to_ascii_lowercase();
    if raw.is_empty() {
        return false;
    }

    let mut need_ctrl = false;
    let mut need_alt = false;
    let mut need_shift = false;
    let mut main_part: Option<&str> = None;

    for part in raw.split('+').map(|p| p.trim()) {
        if part.is_empty() {
            return false;
        }
        match part {
            "ctrl" | "control" => {
                if main_part.is_some() {
                    return false;
                }
                need_ctrl = true;
            }
            "alt" | "meta" => {
                if main_part.is_some() {
                    return false;
                }
                need_alt = true;
            }
            "shift" => {
                if main_part.is_some() {
                    return false;
                }
                need_shift = true;
            }
            other => {
                if main_part.is_some() {
                    return false;
                }
                main_part = Some(other);
            }
        }
    }

    let Some(main_part) = main_part else {
        return false;
    };

    let has_ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let has_alt = key.modifiers.contains(KeyModifiers::ALT);
    let has_shift = key.modifiers.contains(KeyModifiers::SHIFT);

    if has_ctrl != need_ctrl || has_alt != need_alt {
        return false;
    }
    if need_shift && !has_shift {
        return false;
    }

    match (main_part, key.code) {
        (s, KeyCode::Char(c)) if s.chars().count() == 1 => {
            let target = s.chars().next().unwrap_or(' ');
            let c_lower: String = c.to_lowercase().collect();
            let t_lower: String = target.to_lowercase().collect();
            if need_shift {
                c_lower == t_lower
            } else {
                c_lower == t_lower && (!has_shift || !c.is_ascii_alphabetic())
            }
        }
        ("tab", KeyCode::Tab) => true,
        ("enter", KeyCode::Enter) => true,
        ("esc" | "escape", KeyCode::Esc) => true,
        ("space", KeyCode::Char(' ')) => true,
        ("pgup" | "pageup", KeyCode::PageUp) => true,
        ("pgdn" | "pagedown", KeyCode::PageDown) => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ModelProfile {
    #[serde(rename = "match")]
    pub match_pattern: Option<String>,
    pub num_ctx: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub think: Option<bool>,
    pub keep_alive: Option<String>,
    pub system_preset: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub runner: RunnerKind,
    pub ollama_url: String,
    pub llamacpp_url: String,
    pub strict_localhost: bool,
    pub default_model: String,
    pub theme: String,
    pub border_style: String,
    pub mouse_enabled: bool,
    pub think_enabled: bool,
    pub num_ctx: u32,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub llamacpp_n_predict: i32,
    pub keep_alive: String,
    pub ps_poll_secs: u64,
    pub compact_keep_recent: usize,
    pub default_mode: String,
    pub max_file_kb: u64,
    pub memory_max_bytes: usize,
    pub checkpoint_max_count: usize,
    pub system_prompt: Option<String>,
    pub system_presets: BTreeMap<String, String>,
    pub profiles: BTreeMap<String, ModelProfile>,
    pub keybindings: KeybindingsConfig,
    pub theme_overrides: ThemeOverrides,
}

fn default_system_presets() -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert(
        "concise".to_string(),
        "Be direct, concise, and technically precise. Skip filler.".to_string(),
    );
    map.insert(
        "coder".to_string(),
        "You are a senior Rust and Linux systems engineer. Prefer minimal, idiomatic, compiling code.".to_string(),
    );
    map.insert(
        "debugger".to_string(),
        "Diagnose root causes systematically. Quote exact lines and provide minimal verified fixes.".to_string(),
    );
    map.insert(
        "architect".to_string(),
        "Think through trade-offs, memory footprint, and clean module boundaries before proposing code.".to_string(),
    );
    map
}

impl Default for Config {
    fn default() -> Self {
        Self {
            runner: RunnerKind::Ollama,
            ollama_url: "http://127.0.0.1:11434".to_string(),
            llamacpp_url: "http://127.0.0.1:8080".to_string(),
            strict_localhost: true,
            default_model: String::new(),
            theme: "catppuccin-mocha".to_string(),
            border_style: "rounded".to_string(),
            mouse_enabled: true,
            think_enabled: true,
            num_ctx: 8192,
            temperature: 0.7,
            top_p: None,
            llamacpp_n_predict: 2048,
            keep_alive: "5m".to_string(),
            ps_poll_secs: 5,
            compact_keep_recent: 4,
            default_mode: "chat".to_string(),
            max_file_kb: 256,
            memory_max_bytes: 8192,
            checkpoint_max_count: 30,
            system_prompt: None,
            system_presets: default_system_presets(),
            profiles: BTreeMap::new(),
            keybindings: KeybindingsConfig::default(),
            theme_overrides: ThemeOverrides::default(),
        }
    }
}

impl Config {
    pub fn config_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("cinder")
            .join("config.toml")
    }

    pub fn load_or_create() -> Result<(Self, Option<String>)> {
        let path = Self::config_path();
        if path.exists() {
            let raw = fs::read_to_string(&path)
                .with_context(|| format!("failed to read config at {}", path.display()))?;
            match toml::from_str::<Config>(&raw) {
                Ok(mut cfg) => {
                    cfg.normalize();
                    Ok((cfg, None))
                }
                Err(err) => Ok((
                    Config::default(),
                    Some(format!(
                        "Config parse error ({}) — using defaults: {}",
                        path.display(),
                        err
                    )),
                )),
            }
        } else {
            let cfg = Config::default();
            let _ = cfg.save();
            Ok((cfg, None))
        }
    }

    pub fn reload() -> Result<Self> {
        let path = Self::config_path();
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read config at {}", path.display()))?;
        let mut cfg: Config = toml::from_str(&raw)
            .with_context(|| format!("invalid TOML in {}", path.display()))?;
        cfg.normalize();
        Ok(cfg)
    }

    pub fn normalize(&mut self) {
        self.ollama_url = self.ollama_url.trim_end_matches('/').to_string();
        self.llamacpp_url = self.llamacpp_url.trim_end_matches('/').to_string();
        self.border_style = self.border_style.trim().to_ascii_lowercase();
        if !matches!(self.border_style.as_str(), "rounded" | "plain" | "double" | "thick") {
            self.border_style = "rounded".to_string();
        }
        if self.num_ctx < 512 {
            self.num_ctx = 512;
        }
        if self.ps_poll_secs == 0 {
            self.ps_poll_secs = 5;
        }
        if self.max_file_kb == 0 {
            self.max_file_kb = 256;
        }
        self.memory_max_bytes = self.memory_max_bytes.clamp(256, 65_536);
        self.checkpoint_max_count = self.checkpoint_max_count.clamp(1, 200);
        if self.llamacpp_n_predict == 0 {
            self.llamacpp_n_predict = 2048;
        }
        if !matches!(self.default_mode.as_str(), "chat" | "read" | "edit") {
            self.default_mode = "chat".to_string();
        }
        if self.keep_alive.trim().is_empty() {
            self.keep_alive = "5m".to_string();
        } else {
            self.keep_alive = self.keep_alive.trim().to_string();
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            self.temperature = 0.0;
        } else if self.temperature > 2.0 {
            self.temperature = 2.0;
        }
        if self.compact_keep_recent < 2 {
            self.compact_keep_recent = 2;
        }
        if let Some(tp) = self.top_p {
            if !tp.is_finite() || tp <= 0.0 || tp > 1.0 {
                self.top_p = None;
            }
        }
        if self.system_presets.is_empty() {
            self.system_presets = default_system_presets();
        }
    }

    pub fn match_profile_for_model(&self, model: &str) -> Option<(String, ModelProfile)> {
        let m = model.trim().to_ascii_lowercase();
        if m.is_empty() || self.profiles.is_empty() {
            return None;
        }
        let mut best: Option<(i32, String, ModelProfile)> = None;
        for (name, profile) in &self.profiles {
            let pattern = profile
                .match_pattern
                .as_deref()
                .unwrap_or(name.as_str())
                .trim()
                .to_ascii_lowercase();
            if pattern.is_empty() {
                continue;
            }
            let score = if pattern == m {
                300 + pattern.len() as i32
            } else if pattern.contains('*') && wildcard_match(&pattern, &m) {
                200 + pattern.chars().filter(|c| *c != '*').count() as i32
            } else if m.contains(&pattern) {
                100 + pattern.len() as i32
            } else {
                0
            };
            if score > 0 && best.as_ref().is_none_or(|(bs, _, _)| score > *bs) {
                best = Some((score, name.clone(), profile.clone()));
            }
        }
        best.map(|(_, name, profile)| (name, profile))
    }

    pub fn apply_profile(&mut self, profile: &ModelProfile) {
        if let Some(ctx) = profile.num_ctx {
            self.num_ctx = ctx.max(512);
        }
        if let Some(temp) = profile.temperature {
            if temp.is_finite() {
                self.temperature = temp.clamp(0.0, 2.0);
            }
        }
        if profile.top_p.is_some() {
            self.top_p = profile.top_p.filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0);
        }
        if let Some(think) = profile.think {
            self.think_enabled = think;
        }
        if let Some(ka) = &profile.keep_alive {
            if !ka.trim().is_empty() {
                self.keep_alive = ka.trim().to_string();
            }
        }
        if let Some(preset_name) = &profile.system_preset {
            if let Some(prompt) = self.system_presets.get(preset_name).cloned() {
                self.system_prompt = Some(prompt);
            }
        }
    }

    pub fn border_type(&self) -> BorderType {
        match self.border_style.as_str() {
            "plain" => BorderType::Plain,
            "double" => BorderType::Double,
            "thick" => BorderType::Thick,
            _ => BorderType::Rounded,
        }
    }

    pub fn save(&self) -> Result<()> {
        let path = Self::config_path();
        self.save_to(&path)
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                return Err(anyhow!(
                    "Refusing to overwrite symlink config target: {}",
                    path.display()
                ));
            }
        }

        let body = toml::to_string_pretty(self)?;
        let pid = std::process::id();
        let mut tmp_pair: Option<(fs::File, PathBuf)> = None;
        for _ in 0..16 {
            let seq = CONFIG_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = parent.join(format!(".config.toml.tmp.{pid}.{seq}"));
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
                opts.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
            }
            match opts.open(&tmp_path) {
                Ok(f) => {
                    tmp_pair = Some((f, tmp_path));
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| {
                        format!("failed to create temp config at {}", tmp_path.display())
                    });
                }
            }
        }
        let (mut tmp_file, tmp_path) = tmp_pair
            .ok_or_else(|| anyhow!("failed to allocate unique temp config file for {}", path.display()))?;

        if let Err(err) = tmp_file
            .write_all(body.as_bytes())
            .and_then(|()| tmp_file.sync_all())
        {
            let _ = fs::remove_file(&tmp_path);
            return Err(err).with_context(|| format!("failed to write temp config {}", tmp_path.display()));
        }
        drop(tmp_file);

        if let Ok(meta) = fs::symlink_metadata(path) {
            if meta.file_type().is_symlink() {
                let _ = fs::remove_file(&tmp_path);
                return Err(anyhow!(
                    "Refusing to overwrite symlink config target: {}",
                    path.display()
                ));
            }
        }
        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err).with_context(|| format!("failed to save config to {}", path.display()));
        }
        Ok(())
    }

    pub fn active_url(&self) -> &str {
        match self.runner {
            RunnerKind::Ollama => &self.ollama_url,
            RunnerKind::LlamaCpp => &self.llamacpp_url,
        }
    }

    pub fn is_active_host_local(&self) -> bool {
        is_localhost_url(self.active_url())
    }
}

/// Strictly verify that the configured runner URL uses HTTP/HTTPS and resolves to a loopback host.
pub fn is_localhost_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    let Ok(parsed) = Url::parse(trimmed) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let clean = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.');
    if clean.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match clean.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_idx = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_idx = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_idx += 1;
            ti = match_idx;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keybinding_matcher_handles_ctrl_symbols_and_rejects_malformed() {
        let ctrl_k = KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL);
        assert!(matches_binding("ctrl+k", &ctrl_k));
        assert!(!matches_binding("ctrl+r", &ctrl_k));
        assert!(!matches_binding("foo+k", &ctrl_k));
        assert!(!matches_binding("k+ctrl", &ctrl_k));
        assert!(!matches_binding("ctrl+", &ctrl_k));

        let k_plain = KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE);
        assert!(!matches_binding("foo+k", &k_plain));

        let umlaut = KeyEvent::new(KeyCode::Char('ä'), KeyModifiers::NONE);
        assert!(matches_binding("ä", &umlaut));

        let qmark = KeyEvent::new(KeyCode::Char('?'), KeyModifiers::SHIFT);
        assert!(matches_binding("?", &qmark));
    }

    #[test]
    fn localhost_validator_enforces_scheme_fqdn_and_loopback() {
        assert!(is_localhost_url("http://127.0.0.1:11434"));
        assert!(is_localhost_url("http://localhost:8080"));
        assert!(is_localhost_url("  https://localhost.:8080  "));
        assert!(is_localhost_url("http://[::1]:8080"));
        assert!(!is_localhost_url("ftp://localhost:21"));
        assert!(!is_localhost_url("file:///localhost"));
        assert!(!is_localhost_url("http://192.168.1.50:11434"));
    }

    #[test]
    fn config_save_to_writes_atomically_and_refuses_symlinks() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("cinder_cfg_test_{stamp}"));
        fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.toml");

        let cfg = Config::default();
        cfg.save_to(&cfg_path).unwrap();
        assert!(cfg_path.exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::{symlink, PermissionsExt};
            let mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);

            let outside = dir.join("outside.txt");
            fs::write(&outside, "keep-me").unwrap();
            let link_cfg = dir.join("link_config.toml");
            symlink(&outside, &link_cfg).unwrap();
            assert!(cfg.save_to(&link_cfg).is_err());
            assert_eq!(fs::read_to_string(&outside).unwrap(), "keep-me");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn border_style_normalizes_safely() {
        let mut cfg = Config {
            border_style: "invalid".to_string(),
            ..Config::default()
        };
        cfg.normalize();
        assert_eq!(cfg.border_style, "rounded");
        assert_eq!(cfg.border_type(), BorderType::Rounded);
        cfg.border_style = "double".to_string();
        assert_eq!(cfg.border_type(), BorderType::Double);
    }

    #[test]
    fn matches_model_profiles_with_wildcards_and_priority() {
        let mut cfg = Config::default();
        cfg.profiles.insert(
            "coder".to_string(),
            ModelProfile {
                match_pattern: Some("*coder*".to_string()),
                num_ctx: Some(16384),
                temperature: Some(0.2),
                top_p: Some(0.9),
                think: Some(false),
                keep_alive: Some("10m".to_string()),
                system_preset: Some("coder".to_string()),
            },
        );
        cfg.profiles.insert(
            "exact".to_string(),
            ModelProfile {
                match_pattern: Some("qwen2.5-coder:7b".to_string()),
                num_ctx: Some(12288),
                ..ModelProfile::default()
            },
        );
        let (name, prof) = cfg
            .match_profile_for_model("qwen2.5-coder:7b")
            .expect("profile should match");
        assert_eq!(name, "exact");
        assert_eq!(prof.num_ctx, Some(12288));

        let (name2, prof2) = cfg
            .match_profile_for_model("deepseek-coder:6.7b")
            .expect("wildcard profile should match");
        assert_eq!(name2, "coder");
        cfg.apply_profile(&prof2);
        assert_eq!(cfg.num_ctx, 16384);
        assert_eq!(cfg.top_p, Some(0.9));
        assert!(!cfg.think_enabled);
        assert_eq!(cfg.keep_alive, "10m");
    }

    #[test]
    fn parses_profiles_and_strict_localhost_from_toml() {
        let raw = r#"
strict_localhost = true
top_p = 0.85
compact_keep_recent = 6
memory_max_bytes = 4096
checkpoint_max_count = 15

[profiles.fast]
match = "gemma3:*"
temperature = 0.4
think = false
"#;
        let mut cfg: Config = toml::from_str(raw).expect("valid v1.1.0 toml");
        cfg.normalize();
        assert!(cfg.strict_localhost);
        assert_eq!(cfg.top_p, Some(0.85));
        assert_eq!(cfg.compact_keep_recent, 6);
        assert_eq!(cfg.memory_max_bytes, 4096);
        assert_eq!(cfg.checkpoint_max_count, 15);
        assert!(cfg.match_profile_for_model("gemma3:4b").is_some());
    }
}
