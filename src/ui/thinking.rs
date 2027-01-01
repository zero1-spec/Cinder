use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthStr;

use crate::theme::Theme;
use crate::ui::markdown::wrap_plain_text;

const OPEN_TAG: &str = "<think>";
const CLOSE_TAG: &str = "</think>";

/// Incrementally separates inline <think>...</think> blocks from visible content
/// without leaking partial tag prefixes across streaming chunk boundaries.
#[derive(Default)]
pub struct ThinkTagSplitter {
    buffer: String,
    in_think: bool,
}

impl ThinkTagSplitter {
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.in_think = false;
    }

    pub fn push(&mut self, chunk: &str) -> (String, String) {
        self.buffer.push_str(chunk);
        let mut thinking_out = String::new();
        let mut content_out = String::new();

        loop {
            if self.in_think {
                if let Some(idx) = self.buffer.find(CLOSE_TAG) {
                    thinking_out.push_str(&self.buffer[..idx]);
                    self.buffer.drain(..idx + CLOSE_TAG.len());
                    self.in_think = false;
                } else {
                    let keep = partial_suffix_len(&self.buffer, CLOSE_TAG);
                    let emit = self.buffer.len() - keep;
                    if emit > 0 {
                        thinking_out.push_str(&self.buffer[..emit]);
                        self.buffer.drain(..emit);
                    }
                    break;
                }
            } else if let Some(idx) = self.buffer.find(OPEN_TAG) {
                content_out.push_str(&self.buffer[..idx]);
                self.buffer.drain(..idx + OPEN_TAG.len());
                self.in_think = true;
            } else {
                let keep = partial_suffix_len(&self.buffer, OPEN_TAG);
                let emit = self.buffer.len() - keep;
                if emit > 0 {
                    content_out.push_str(&self.buffer[..emit]);
                    self.buffer.drain(..emit);
                }
                break;
            }
        }

        (thinking_out, content_out)
    }

    pub fn flush(&mut self) -> (String, String) {
        if self.buffer.is_empty() {
            return (String::new(), String::new());
        }
        let rem = std::mem::take(&mut self.buffer);
        if self.in_think {
            (rem, String::new())
        } else {
            (String::new(), rem)
        }
    }
}

fn partial_suffix_len(haystack: &str, needle: &str) -> usize {
    let max_check = needle.len().saturating_sub(1).min(haystack.len());
    for len in (1..=max_check).rev() {
        if haystack.is_char_boundary(haystack.len() - len)
            && needle.starts_with(&haystack[haystack.len() - len..])
        {
            return len;
        }
    }
    0
}

pub fn render_thinking_block(
    thinking: &str,
    expanded: bool,
    is_streaming: bool,
    elapsed_ms: u64,
    max_width: usize,
    theme: &Theme,
) -> Vec<Line<'static>> {
    let trimmed = thinking.trim();
    if trimmed.is_empty() && !is_streaming {
        return Vec::new();
    }

    let approx_tokens = (trimmed.chars().count() as f32 / 4.0).ceil() as usize;
    let char_count = trimmed.chars().count();
    let elapsed_secs = elapsed_ms as f64 / 1000.0;
    let arrow = if expanded { "▾" } else { "▸" };
    let state = if is_streaming { "Thinking" } else { "Thought" };

    let header_text = format!(
        " {arrow} {state} · ~{approx_tokens} tok ({char_count} ch) · {elapsed_secs:.1}s · Ctrl+T {} ",
        if expanded { "collapse" } else { "expand" }
    );

    let box_width = max_width.saturating_sub(2).max(24);
    let inner_width = box_width.saturating_sub(4).max(16);

    let pill_style = Style::default()
        .fg(theme.thinking_fg)
        .bg(theme.thinking_bg)
        .add_modifier(Modifier::ITALIC);
    let border_style = Style::default().fg(theme.border);

    let mut lines = Vec::new();

    if !expanded {
        let clipped = clip_width(&header_text, box_width.saturating_sub(2));
        lines.push(Line::from(vec![
            Span::styled("╭", border_style),
            Span::styled(clipped, pill_style),
            Span::styled("╮", border_style),
        ]));
        return lines;
    }

    let label_width = header_text.width();
    let fill = box_width.saturating_sub(label_width + 2);
    lines.push(Line::from(vec![
        Span::styled("╭─", border_style),
        Span::styled(
            header_text,
            Style::default()
                .fg(theme.accent_alt)
                .bg(theme.thinking_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("─".repeat(fill), border_style),
        Span::styled("╮", border_style),
    ]));

    let wrapped = wrap_plain_text(trimmed, inner_width);
    for row in wrapped {
        let pad = inner_width.saturating_sub(row.width());
        lines.push(Line::from(vec![
            Span::styled("│ ", border_style),
            Span::styled(
                row,
                Style::default()
                    .fg(theme.thinking_fg)
                    .bg(theme.thinking_bg)
                    .add_modifier(Modifier::ITALIC),
            ),
            Span::styled(" ".repeat(pad), Style::default().bg(theme.thinking_bg)),
            Span::styled(" │", border_style),
        ]));
    }

    lines.push(Line::from(vec![
        Span::styled("╰", border_style),
        Span::styled("─".repeat(box_width.saturating_sub(2)), border_style),
        Span::styled("╯", border_style),
    ]));

    lines
}

fn clip_width(s: &str, max_w: usize) -> String {
    let mut out = String::new();
    let mut w = 0;
    for ch in s.chars() {
        let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if w + cw > max_w {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out
}
