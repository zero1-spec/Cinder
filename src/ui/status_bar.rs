use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use crate::edits::WorkMode;
use crate::runner::{format_bytes, RunningModel};
use crate::theme::Theme;

pub struct StatusBarData<'a> {
    pub runner_name: &'a str,
    pub runner_online: bool,
    pub focus_chat: bool,
    pub model: &'a str,
    pub active_profile: Option<&'a str>,
    pub mode: WorkMode,
    pub attached_count: usize,
    pub attached_tokens: usize,
    pub stale_count: usize,
    pub exact_tokens: bool,
    pub incognito: bool,
    pub host_is_local: bool,
    pub tok_per_sec: f64,
    pub prompt_tokens: u64,
    pub num_ctx: u32,
    pub think_enabled: bool,
    pub running: Option<&'a RunningModel>,
    pub streaming: bool,
    pub memory_active: bool,
    pub memory_redacted: bool,
}

pub fn render_status_bar(frame: &mut Frame, area: Rect, data: StatusBarData<'_>, theme: &Theme) {
    let sep = Span::styled(" │ ", Style::default().fg(theme.border));

    let model_label = if data.model.is_empty() {
        "no model".to_string()
    } else {
        data.model.to_string()
    };

    let host_tag = if !data.runner_online {
        Span::styled(
            "offline",
            Style::default()
                .fg(theme.error)
                .add_modifier(Modifier::BOLD),
        )
    } else if data.host_is_local {
        Span::styled("local", Style::default().fg(theme.success))
    } else {
        Span::styled(
            "REMOTE",
            Style::default()
                .fg(theme.warn)
                .add_modifier(Modifier::BOLD),
        )
    };

    let mode_color = match data.mode {
        WorkMode::Chat => theme.muted,
        WorkMode::Read => theme.accent,
        WorkMode::Edit => theme.warn,
    };
    let mode_span = Span::styled(
        format!("mode:{}", data.mode.as_str()),
        Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
    );

    let speed_span = if data.tok_per_sec > 0.05 {
        Span::styled(
            format!("{:.1} tok/s", data.tok_per_sec),
            Style::default().fg(if data.streaming {
                theme.accent
            } else {
                theme.fg
            }),
        )
    } else {
        Span::styled("— tok/s", Style::default().fg(theme.muted))
    };

    let total_ctx_est = data.prompt_tokens + data.attached_tokens as u64;
    let ctx_cap = data.num_ctx.max(1) as f64;
    let ratio = (total_ctx_est as f64 / ctx_cap).clamp(0.0, 1.0);
    let slots = 8usize;
    let filled = (ratio * slots as f64).round() as usize;
    let bar = format!(
        "{}{}",
        "▓".repeat(filled),
        "░".repeat(slots.saturating_sub(filled))
    );
    let ctx_color = if ratio >= 0.90 {
        theme.error
    } else if ratio >= 0.75 {
        theme.warn
    } else {
        theme.accent
    };
    let ctx_span = Span::styled(
        format!(
            "ctx {bar} {}/{}",
            short_tokens(total_ctx_est),
            short_tokens(data.num_ctx as u64)
        ),
        Style::default().fg(ctx_color),
    );

    let mem_span = match data.running {
        Some(ps) if ps.is_split() => {
            let gpu_pct = ps.gpu_percent();
            let fg = if gpu_pct < 50 { theme.error } else { theme.warn };
            Span::styled(
                format!(
                    " VRAM/RAM split: {}/{} ({gpu_pct}% GPU) ",
                    format_bytes(ps.size_vram),
                    format_bytes(ps.size)
                ),
                Style::default()
                    .fg(fg)
                    .bg(theme.selection_bg)
                    .add_modifier(Modifier::BOLD),
            )
        }
        Some(ps) if ps.size > 0 => Span::styled(
            format!("VRAM {} (100% GPU)", format_bytes(ps.size_vram)),
            Style::default().fg(theme.success),
        ),
        Some(_) => Span::styled("loaded", Style::default().fg(theme.success)),
        None => Span::styled("unloaded", Style::default().fg(theme.muted)),
    };

    let think_span = if data.think_enabled {
        Span::styled("think:on", Style::default().fg(theme.accent_alt))
    } else {
        Span::styled("think:off", Style::default().fg(theme.muted))
    };

    let mut spans = vec![
        Span::styled(" ", Style::default()),
        Span::styled(
            data.runner_name.to_string(),
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" (", Style::default().fg(theme.muted)),
        host_tag,
        Span::styled(")", Style::default().fg(theme.muted)),
        sep.clone(),
        mode_span,
    ];

    if data.incognito {
        spans.push(sep.clone());
        spans.push(Span::styled(
            "INCOGNITO",
            Style::default()
                .fg(theme.warn)
                .add_modifier(Modifier::BOLD),
        ));
    }

    if data.focus_chat {
        spans.push(sep.clone());
        spans.push(Span::styled(
            "VIM:CHAT",
            Style::default()
                .fg(theme.success)
                .add_modifier(Modifier::BOLD),
        ));
    }

    spans.push(sep.clone());
    spans.push(Span::styled(
        model_label,
        Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
    ));

    if let Some(prof) = data.active_profile {
        spans.push(Span::styled(
            format!(" [{prof}]"),
            Style::default().fg(theme.accent_alt),
        ));
    }

    if data.memory_active {
        spans.push(sep.clone());
        let (label, fg) = if data.memory_redacted {
            ("mem!", theme.warn)
        } else {
            ("mem", theme.success)
        };
        spans.push(Span::styled(
            label,
            Style::default().fg(fg).add_modifier(Modifier::BOLD),
        ));
    }

    if data.attached_count > 0 {
        let prefix = if data.exact_tokens { "" } else { "~" };
        spans.push(sep.clone());
        spans.push(Span::styled(
            format!(
                "+{} file{} ({prefix}{} tok)",
                data.attached_count,
                if data.attached_count == 1 { "" } else { "s" },
                short_tokens(data.attached_tokens as u64)
            ),
            Style::default().fg(theme.accent_alt),
        ));
        if data.stale_count > 0 {
            spans.push(Span::styled(
                format!(" [stale:{}]", data.stale_count),
                Style::default()
                    .fg(theme.warn)
                    .add_modifier(Modifier::BOLD),
            ));
        }
    }

    spans.extend(vec![
        sep.clone(),
        speed_span,
        sep.clone(),
        ctx_span,
        sep.clone(),
        mem_span,
        sep,
        think_span,
    ]);

    let paragraph = Paragraph::new(Line::from(spans)).style(Style::default().bg(theme.code_bg));
    frame.render_widget(paragraph, area);
}

fn short_tokens(n: u64) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}
