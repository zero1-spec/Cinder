use ratatui::style::Color;

use crate::config::ThemeOverrides;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemePreset {
    CatppuccinMocha,
    TokyoNight,
    Gruvbox,
    Kanagawa,
    Transparent,
}

#[derive(Debug, Clone)]
pub struct Theme {
    #[allow(dead_code)]
    pub preset: ThemePreset,
    pub name: &'static str,
    pub bg: Color,
    pub fg: Color,
    pub muted: Color,
    pub border: Color,
    pub border_active: Color,
    pub accent: Color,
    pub accent_alt: Color,
    pub success: Color,
    pub warn: Color,
    pub error: Color,
    pub code_bg: Color,
    pub thinking_bg: Color,
    pub thinking_fg: Color,
    pub user_fg: Color,
    pub selection_bg: Color,
    pub syntect_theme: &'static str,
    pub transparent: bool,
}

pub fn parse_hex_color(raw: &str) -> Option<Color> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("reset") || trimmed.eq_ignore_ascii_case("transparent") {
        return Some(Color::Reset);
    }
    let hex = trimmed.strip_prefix('#').unwrap_or(trimmed);
    if hex.len() != 6 || !hex.is_ascii() {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some(Color::Rgb(r, g, b))
}

impl Theme {
    pub fn preset_names() -> &'static [&'static str] {
        &[
            "catppuccin-mocha",
            "tokyo-night",
            "gruvbox",
            "kanagawa",
            "transparent",
        ]
    }

    pub fn from_name(input: &str) -> Option<Self> {
        let key = input.trim().to_ascii_lowercase().replace(['_', ' '], "-");
        match key.as_str() {
            "catppuccin" | "catppuccin-mocha" | "mocha" => Some(Self::catppuccin_mocha()),
            "tokyo" | "tokyo-night" | "tokyonight" => Some(Self::tokyo_night()),
            "gruvbox" | "gruvbox-dark" => Some(Self::gruvbox()),
            "kanagawa" | "kanagawa-wave" => Some(Self::kanagawa()),
            "transparent" | "kitty" | "glass" => Some(Self::transparent()),
            _ => None,
        }
    }

    pub fn resolve_with_overrides(input: &str, overrides: &ThemeOverrides) -> Self {
        let mut theme = Self::from_name(input).unwrap_or_else(Self::catppuccin_mocha);
        theme.apply_overrides(overrides);
        theme
    }

    pub fn apply_overrides(&mut self, ov: &ThemeOverrides) {
        if let Some(c) = ov.bg.as_deref().and_then(parse_hex_color) {
            self.bg = c;
            self.transparent = matches!(c, Color::Reset);
        }
        if let Some(c) = ov.fg.as_deref().and_then(parse_hex_color) {
            self.fg = c;
        }
        if let Some(c) = ov.muted.as_deref().and_then(parse_hex_color) {
            self.muted = c;
        }
        if let Some(c) = ov.border.as_deref().and_then(parse_hex_color) {
            self.border = c;
        }
        if let Some(c) = ov.border_active.as_deref().and_then(parse_hex_color) {
            self.border_active = c;
        }
        if let Some(c) = ov.accent.as_deref().and_then(parse_hex_color) {
            self.accent = c;
        }
        if let Some(c) = ov.accent_alt.as_deref().and_then(parse_hex_color) {
            self.accent_alt = c;
        }
        if let Some(c) = ov.success.as_deref().and_then(parse_hex_color) {
            self.success = c;
        }
        if let Some(c) = ov.warn.as_deref().and_then(parse_hex_color) {
            self.warn = c;
        }
        if let Some(c) = ov.error.as_deref().and_then(parse_hex_color) {
            self.error = c;
        }
        if let Some(c) = ov.code_bg.as_deref().and_then(parse_hex_color) {
            self.code_bg = c;
        }
        if let Some(c) = ov.thinking_bg.as_deref().and_then(parse_hex_color) {
            self.thinking_bg = c;
        }
        if let Some(c) = ov.thinking_fg.as_deref().and_then(parse_hex_color) {
            self.thinking_fg = c;
        }
        if let Some(c) = ov.user_fg.as_deref().and_then(parse_hex_color) {
            self.user_fg = c;
        }
        if let Some(c) = ov.selection_bg.as_deref().and_then(parse_hex_color) {
            self.selection_bg = c;
        }
    }

    pub fn catppuccin_mocha() -> Self {
        Self {
            preset: ThemePreset::CatppuccinMocha,
            name: "catppuccin-mocha",
            bg: Color::Rgb(30, 30, 46),
            fg: Color::Rgb(205, 214, 244),
            muted: Color::Rgb(127, 132, 156),
            border: Color::Rgb(69, 71, 90),
            border_active: Color::Rgb(137, 180, 250),
            accent: Color::Rgb(137, 180, 250),
            accent_alt: Color::Rgb(203, 166, 247),
            success: Color::Rgb(166, 227, 161),
            warn: Color::Rgb(249, 226, 175),
            error: Color::Rgb(243, 139, 168),
            code_bg: Color::Rgb(24, 24, 37),
            thinking_bg: Color::Rgb(36, 39, 58),
            thinking_fg: Color::Rgb(166, 173, 200),
            user_fg: Color::Rgb(148, 226, 213),
            selection_bg: Color::Rgb(49, 50, 68),
            syntect_theme: "base16-ocean.dark",
            transparent: false,
        }
    }

    pub fn tokyo_night() -> Self {
        Self {
            preset: ThemePreset::TokyoNight,
            name: "tokyo-night",
            bg: Color::Rgb(26, 27, 38),
            fg: Color::Rgb(192, 202, 245),
            muted: Color::Rgb(86, 95, 137),
            border: Color::Rgb(59, 66, 97),
            border_active: Color::Rgb(122, 162, 247),
            accent: Color::Rgb(122, 162, 247),
            accent_alt: Color::Rgb(187, 154, 247),
            success: Color::Rgb(158, 206, 106),
            warn: Color::Rgb(224, 175, 104),
            error: Color::Rgb(247, 118, 142),
            code_bg: Color::Rgb(22, 22, 30),
            thinking_bg: Color::Rgb(31, 35, 53),
            thinking_fg: Color::Rgb(169, 177, 214),
            user_fg: Color::Rgb(125, 207, 255),
            selection_bg: Color::Rgb(41, 46, 66),
            syntect_theme: "base16-ocean.dark",
            transparent: false,
        }
    }

    pub fn gruvbox() -> Self {
        Self {
            preset: ThemePreset::Gruvbox,
            name: "gruvbox",
            bg: Color::Rgb(40, 40, 40),
            fg: Color::Rgb(235, 219, 178),
            muted: Color::Rgb(146, 131, 116),
            border: Color::Rgb(80, 73, 69),
            border_active: Color::Rgb(250, 189, 47),
            accent: Color::Rgb(250, 189, 47),
            accent_alt: Color::Rgb(254, 128, 25),
            success: Color::Rgb(184, 187, 38),
            warn: Color::Rgb(250, 189, 47),
            error: Color::Rgb(251, 73, 52),
            code_bg: Color::Rgb(29, 32, 33),
            thinking_bg: Color::Rgb(50, 48, 47),
            thinking_fg: Color::Rgb(189, 174, 147),
            user_fg: Color::Rgb(131, 165, 152),
            selection_bg: Color::Rgb(60, 56, 54),
            syntect_theme: "base16-eighties.dark",
            transparent: false,
        }
    }

    pub fn kanagawa() -> Self {
        Self {
            preset: ThemePreset::Kanagawa,
            name: "kanagawa",
            bg: Color::Rgb(31, 31, 40),
            fg: Color::Rgb(220, 215, 186),
            muted: Color::Rgb(114, 113, 105),
            border: Color::Rgb(54, 54, 70),
            border_active: Color::Rgb(126, 156, 216),
            accent: Color::Rgb(126, 156, 216),
            accent_alt: Color::Rgb(149, 127, 184),
            success: Color::Rgb(152, 187, 108),
            warn: Color::Rgb(230, 195, 132),
            error: Color::Rgb(195, 64, 67),
            code_bg: Color::Rgb(22, 22, 29),
            thinking_bg: Color::Rgb(42, 42, 55),
            thinking_fg: Color::Rgb(166, 166, 156),
            user_fg: Color::Rgb(122, 168, 159),
            selection_bg: Color::Rgb(45, 79, 103),
            syntect_theme: "base16-ocean.dark",
            transparent: false,
        }
    }

    pub fn transparent() -> Self {
        Self {
            preset: ThemePreset::Transparent,
            name: "transparent",
            bg: Color::Reset,
            fg: Color::Rgb(236, 242, 250),
            muted: Color::Rgb(148, 160, 180),
            border: Color::Rgb(92, 104, 126),
            border_active: Color::Rgb(137, 180, 250),
            accent: Color::Rgb(137, 180, 250),
            accent_alt: Color::Rgb(203, 166, 247),
            success: Color::Rgb(142, 240, 180),
            warn: Color::Rgb(253, 224, 96),
            error: Color::Rgb(252, 165, 165),
            code_bg: Color::Reset,
            thinking_bg: Color::Reset,
            thinking_fg: Color::Rgb(176, 186, 206),
            user_fg: Color::Rgb(125, 211, 252),
            selection_bg: Color::Rgb(44, 56, 76),
            syntect_theme: "base16-ocean.dark",
            transparent: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_parser_and_overrides_work() {
        assert_eq!(parse_hex_color("#ff8800"), Some(Color::Rgb(255, 136, 0)));
        assert_eq!(parse_hex_color("reset"), Some(Color::Reset));
        assert_eq!(parse_hex_color("#xyz"), None);
        assert_eq!(parse_hex_color("🔥ab"), None);

        let ov = ThemeOverrides {
            accent: Some("#112233".to_string()),
            bg: Some("reset".to_string()),
            ..ThemeOverrides::default()
        };
        let t = Theme::resolve_with_overrides("catppuccin-mocha", &ov);
        assert_eq!(t.accent, Color::Rgb(17, 34, 51));
        assert_eq!(t.bg, Color::Reset);
        assert!(t.transparent);
    }
}
