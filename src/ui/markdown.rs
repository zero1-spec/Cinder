use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use syntect::easy::HighlightLines;
use syntect::highlighting::{Style as SynStyle, ThemeSet};
use syntect::parsing::SyntaxSet;
use syntect::util::LinesWithEndings;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::theme::Theme;

#[derive(Debug, Clone)]
pub struct CodeBlockEntry {
    pub language: String,
    pub code: String,
    pub line_count: usize,
    pub preview: String,
}

pub struct MarkdownRenderer {
    syntax_set: SyntaxSet,
    theme_set: ThemeSet,
}

impl Default for MarkdownRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkdownRenderer {
    pub fn new() -> Self {
        Self {
            syntax_set: SyntaxSet::load_defaults_newlines(),
            theme_set: ThemeSet::load_defaults(),
        }
    }

    pub fn render(&self, input: &str, width: usize, theme: &Theme) -> Vec<Line<'static>> {
        let max_w = width.max(20);
        // Model output is untrusted: strip terminal control sequences before
        // it reaches ratatui Span/Line rendering (covers code fences too).
        let sanitized = strip_terminal_controls(input);
        let normalized = ensure_balanced_fences(&sanitized);

        let mut opts = Options::empty();
        opts.insert(Options::ENABLE_TABLES);
        opts.insert(Options::ENABLE_STRIKETHROUGH);
        opts.insert(Options::ENABLE_TASKLISTS);

        let parser = Parser::new_ext(&normalized, opts);

        let mut lines: Vec<Line<'static>> = Vec::new();
        let mut current_spans: Vec<StyledChunk> = Vec::new();
        let mut style_stack: Vec<Style> = vec![Style::default().fg(theme.fg)];
        let mut list_stack: Vec<Option<u64>> = Vec::new();
        let mut blockquote_depth: usize = 0;
        let mut in_heading: Option<HeadingLevel> = None;

        let mut in_code_block = false;
        let mut code_lang = String::new();
        let mut code_buf = String::new();

        let mut in_table = false;
        let mut in_table_head = false;
        let mut table_rows: Vec<(bool, Vec<String>)> = Vec::new();
        let mut current_row: Vec<String> = Vec::new();
        let mut current_cell = String::new();

        let mut active_link_url: Option<String> = None;

        let flush_paragraph =
            |chunks: &mut Vec<StyledChunk>, out: &mut Vec<Line<'static>>, prefix: String, prefix_style: Style| {
                if chunks.is_empty() {
                    return;
                }
                let taken = std::mem::take(chunks);
                let wrapped = wrap_styled_chunks(&taken, max_w, &prefix, prefix_style);
                out.extend(wrapped);
            };

        for event in parser {
            if in_code_block {
                match event {
                    Event::End(TagEnd::CodeBlock) => {
                        let block_lines =
                            self.render_code_block(&code_buf, &code_lang, max_w, theme);
                        lines.extend(block_lines);
                        lines.push(Line::default());
                        in_code_block = false;
                        code_lang.clear();
                        code_buf.clear();
                    }
                    Event::Text(t) => code_buf.push_str(&t),
                    _ => {}
                }
                continue;
            }

            if in_table {
                match event {
                    Event::Start(Tag::TableHead) => {
                        in_table_head = true;
                        current_row.clear();
                    }
                    Event::End(TagEnd::TableHead) => {
                        if !current_row.is_empty() {
                            table_rows.push((true, std::mem::take(&mut current_row)));
                        }
                        in_table_head = false;
                    }
                    Event::Start(Tag::TableRow) => {
                        current_row.clear();
                    }
                    Event::End(TagEnd::TableRow) => {
                        if !current_row.is_empty() {
                            table_rows.push((in_table_head, std::mem::take(&mut current_row)));
                        }
                    }
                    Event::Start(Tag::TableCell) => {
                        current_cell.clear();
                    }
                    Event::End(TagEnd::TableCell) => {
                        current_row.push(std::mem::take(&mut current_cell));
                    }
                    Event::Text(t) | Event::Code(t) => {
                        current_cell.push_str(&t);
                    }
                    Event::End(TagEnd::Table) => {
                        let table_lines = render_table(&table_rows, max_w, theme);
                        lines.extend(table_lines);
                        lines.push(Line::default());
                        table_rows.clear();
                        in_table = false;
                    }
                    _ => {}
                }
                continue;
            }

            match event {
                Event::Start(Tag::Heading { level, .. }) => {
                    in_heading = Some(level);
                    let h_color = match level {
                        HeadingLevel::H1 => theme.accent,
                        HeadingLevel::H2 => theme.accent_alt,
                        _ => theme.fg,
                    };
                    style_stack.push(
                        Style::default()
                            .fg(h_color)
                            .add_modifier(Modifier::BOLD),
                    );
                }
                Event::End(TagEnd::Heading(_)) => {
                    let level = in_heading.take().unwrap_or(HeadingLevel::H3);
                    let marker = match level {
                        HeadingLevel::H1 => "▌ ",
                        HeadingLevel::H2 => "## ",
                        _ => "### ",
                    };
                    let marker_style = Style::default()
                        .fg(theme.accent)
                        .add_modifier(Modifier::BOLD);
                    flush_paragraph(&mut current_spans, &mut lines, marker.to_string(), marker_style);
                    style_stack.pop();
                    lines.push(Line::default());
                }
                Event::Start(Tag::Paragraph) => {}
                Event::End(TagEnd::Paragraph) => {
                    let prefix = if blockquote_depth > 0 {
                        "│ ".repeat(blockquote_depth)
                    } else {
                        String::new()
                    };
                    flush_paragraph(
                        &mut current_spans,
                        &mut lines,
                        prefix,
                        Style::default().fg(theme.border_active),
                    );
                    if list_stack.is_empty() {
                        lines.push(Line::default());
                    }
                }
                Event::Start(Tag::BlockQuote(_)) => {
                    blockquote_depth += 1;
                    style_stack.push(
                        Style::default()
                            .fg(theme.muted)
                            .add_modifier(Modifier::ITALIC),
                    );
                }
                Event::End(TagEnd::BlockQuote(_)) => {
                    blockquote_depth = blockquote_depth.saturating_sub(1);
                    style_stack.pop();
                }
                Event::Start(Tag::List(start_idx)) => {
                    list_stack.push(start_idx);
                }
                Event::End(TagEnd::List(_)) => {
                    list_stack.pop();
                    if list_stack.is_empty() {
                        lines.push(Line::default());
                    }
                }
                Event::Start(Tag::Item) => {
                    let indent = "  ".repeat(list_stack.len().saturating_sub(1));
                    let bullet = match list_stack.last_mut() {
                        Some(Some(num)) => {
                            let label = format!("{indent}{num}. ");
                            *num += 1;
                            label
                        }
                        _ => format!("{indent}• "),
                    };
                    current_spans.push(StyledChunk {
                        text: bullet,
                        style: Style::default()
                            .fg(theme.accent)
                            .add_modifier(Modifier::BOLD),
                    });
                }
                Event::End(TagEnd::Item) => {
                    flush_paragraph(
                        &mut current_spans,
                        &mut lines,
                        String::new(),
                        Style::default().fg(theme.fg),
                    );
                }
                Event::TaskListMarker(checked) => {
                    current_spans.push(StyledChunk {
                        text: if checked { "[x] " } else { "[ ] " }.to_string(),
                        style: Style::default().fg(if checked {
                            theme.success
                        } else {
                            theme.muted
                        }),
                    });
                }
                Event::Start(Tag::Strong) => {
                    let cur = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(cur.add_modifier(Modifier::BOLD));
                }
                Event::End(TagEnd::Strong) => {
                    style_stack.pop();
                }
                Event::Start(Tag::Emphasis) => {
                    let cur = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(cur.add_modifier(Modifier::ITALIC));
                }
                Event::End(TagEnd::Emphasis) => {
                    style_stack.pop();
                }
                Event::Start(Tag::Strikethrough) => {
                    let cur = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(cur.add_modifier(Modifier::CROSSED_OUT));
                }
                Event::End(TagEnd::Strikethrough) => {
                    style_stack.pop();
                }
                Event::Start(Tag::Link { dest_url, .. }) => {
                    active_link_url = Some(dest_url.to_string());
                    let cur = *style_stack.last().unwrap_or(&Style::default());
                    style_stack.push(
                        cur.fg(theme.accent)
                            .add_modifier(Modifier::UNDERLINED),
                    );
                }
                Event::End(TagEnd::Link) => {
                    style_stack.pop();
                    if let Some(url) = active_link_url.take() {
                        if !url.is_empty() {
                            current_spans.push(StyledChunk {
                                text: format!(" ({url})"),
                                style: Style::default().fg(theme.muted),
                            });
                        }
                    }
                }
                Event::Start(Tag::CodeBlock(kind)) => {
                    flush_paragraph(
                        &mut current_spans,
                        &mut lines,
                        String::new(),
                        Style::default(),
                    );
                    in_code_block = true;
                    code_buf.clear();
                    code_lang = match kind {
                        CodeBlockKind::Fenced(lang) => lang
                            .split_whitespace()
                            .next()
                            .unwrap_or("")
                            .to_string(),
                        CodeBlockKind::Indented => String::new(),
                    };
                }
                Event::Start(Tag::Table(_)) => {
                    flush_paragraph(
                        &mut current_spans,
                        &mut lines,
                        String::new(),
                        Style::default(),
                    );
                    in_table = true;
                    table_rows.clear();
                }
                Event::Text(text) => {
                    let cur = *style_stack.last().unwrap_or(&Style::default().fg(theme.fg));
                    current_spans.push(StyledChunk {
                        text: text.to_string(),
                        style: cur,
                    });
                }
                Event::Code(code) => {
                    current_spans.push(StyledChunk {
                        text: format!(" {code} "),
                        style: Style::default()
                            .fg(theme.accent_alt)
                            .bg(theme.code_bg),
                    });
                }
                Event::SoftBreak => {
                    current_spans.push(StyledChunk {
                        text: " ".to_string(),
                        style: *style_stack.last().unwrap_or(&Style::default()),
                    });
                }
                Event::HardBreak => {
                    flush_paragraph(
                        &mut current_spans,
                        &mut lines,
                        String::new(),
                        Style::default(),
                    );
                }
                Event::Rule => {
                    flush_paragraph(
                        &mut current_spans,
                        &mut lines,
                        String::new(),
                        Style::default(),
                    );
                    lines.push(Line::from(Span::styled(
                        "─".repeat(max_w.saturating_sub(2)),
                        Style::default().fg(theme.border),
                    )));
                    lines.push(Line::default());
                }
                _ => {}
            }
        }

        if !current_spans.is_empty() {
            flush_paragraph(
                &mut current_spans,
                &mut lines,
                String::new(),
                Style::default(),
            );
        }

        while lines.last().is_some_and(|l| l.spans.is_empty()) {
            lines.pop();
        }
        lines
    }

    fn render_code_block(
        &self,
        code: &str,
        lang: &str,
        max_w: usize,
        theme: &Theme,
    ) -> Vec<Line<'static>> {
        let box_w = max_w.saturating_sub(2).max(24);
        let inner_w = box_w.saturating_sub(4).max(16);
        let border_style = Style::default().fg(theme.border);
        let bg = theme.code_bg;

        let badge = if lang.trim().is_empty() {
            " code ".to_string()
        } else {
            format!(" {} ", lang.trim())
        };
        let badge_w = badge.width();
        let top_fill = box_w.saturating_sub(badge_w + 3);

        let mut out = Vec::new();
        out.push(Line::from(vec![
            Span::styled("╭─", border_style),
            Span::styled(
                badge,
                Style::default()
                    .fg(theme.accent)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("─".repeat(top_fill), border_style),
            Span::styled("╮", border_style),
        ]));

        let syntax = if lang.is_empty() {
            self.syntax_set.find_syntax_plain_text()
        } else {
            self.syntax_set
                .find_syntax_by_token(lang)
                .unwrap_or_else(|| self.syntax_set.find_syntax_plain_text())
        };
        let syn_theme = self
            .theme_set
            .themes
            .get(theme.syntect_theme)
            .or_else(|| self.theme_set.themes.values().next())
            .expect("syntect includes default themes");

        let mut highlighter = HighlightLines::new(syntax, syn_theme);
        let content = if code.is_empty() { "\n" } else { code };

        for raw_line in LinesWithEndings::from(content) {
            let line_no_nl = raw_line.trim_end_matches(['\r', '\n']);
            let highlighted: Vec<(SynStyle, &str)> = highlighter
                .highlight_line(line_no_nl, &self.syntax_set)
                .unwrap_or_else(|_| vec![(SynStyle::default(), line_no_nl)]);

            let wrapped_rows = wrap_highlighted_spans(&highlighted, inner_w, bg);
            for (spans, used_w) in wrapped_rows {
                let pad = inner_w.saturating_sub(used_w);
                let mut row = Vec::with_capacity(spans.len() + 3);
                row.push(Span::styled("│ ", border_style));
                row.extend(spans);
                if pad > 0 {
                    row.push(Span::styled(" ".repeat(pad), Style::default().bg(bg)));
                }
                row.push(Span::styled(" │", border_style));
                out.push(Line::from(row));
            }
        }

        out.push(Line::from(vec![
            Span::styled("╰", border_style),
            Span::styled("─".repeat(box_w.saturating_sub(2)), border_style),
            Span::styled("╯", border_style),
        ]));

        out
    }
}

fn ensure_balanced_fences(input: &str) -> String {
    let mut fence_count = 0usize;
    for line in input.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fence_count += 1;
        }
    }
    if fence_count % 2 == 1 {
        let mut s = input.to_string();
        if !s.ends_with('\n') {
            s.push('\n');
        }
        s.push_str("```");
        s
    } else {
        input.to_string()
    }
}

fn wrap_highlighted_spans(
    parts: &[(SynStyle, &str)],
    max_w: usize,
    bg: Color,
) -> Vec<(Vec<Span<'static>>, usize)> {
    let mut rows: Vec<(Vec<Span<'static>>, usize)> = Vec::new();
    let mut current: Vec<Span<'static>> = Vec::new();
    let mut used = 0usize;

    for (syn, text) in parts {
        let fg = Color::Rgb(syn.foreground.r, syn.foreground.g, syn.foreground.b);
        let style = Style::default().fg(fg).bg(bg);
        let mut seg = String::new();

        for ch in text.chars() {
            if ch == '\t' {
                for sp in "    ".chars() {
                    if used + 1 > max_w {
                        if !seg.is_empty() {
                            current.push(Span::styled(std::mem::take(&mut seg), style));
                        }
                        rows.push((std::mem::take(&mut current), used));
                        used = 0;
                    }
                    seg.push(sp);
                    used += 1;
                }
                continue;
            }
            let cw = ch.width().unwrap_or(0);
            if used + cw > max_w && used > 0 {
                if !seg.is_empty() {
                    current.push(Span::styled(std::mem::take(&mut seg), style));
                }
                rows.push((std::mem::take(&mut current), used));
                used = 0;
            }
            seg.push(ch);
            used += cw;
        }
        if !seg.is_empty() {
            current.push(Span::styled(seg, style));
        }
    }

    if !current.is_empty() || rows.is_empty() {
        rows.push((current, used));
    }
    rows
}

#[derive(Clone)]
struct StyledChunk {
    text: String,
    style: Style,
}

fn wrap_styled_chunks(
    chunks: &[StyledChunk],
    max_w: usize,
    prefix: &str,
    prefix_style: Style,
) -> Vec<Line<'static>> {
    let prefix_w = prefix.width();
    let content_max = max_w.saturating_sub(prefix_w).max(12);

    let mut tokens: Vec<(String, Style, bool)> = Vec::new();
    for chunk in chunks {
        let mut buf = String::new();
        let mut is_ws: Option<bool> = None;
        for ch in chunk.text.chars() {
            let ws = ch.is_whitespace();
            if is_ws == Some(ws) {
                buf.push(ch);
            } else {
                if !buf.is_empty() {
                    tokens.push((std::mem::take(&mut buf), chunk.style, is_ws.unwrap_or(false)));
                }
                buf.push(ch);
                is_ws = Some(ws);
            }
        }
        if !buf.is_empty() {
            tokens.push((buf, chunk.style, is_ws.unwrap_or(false)));
        }
    }

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut row_spans: Vec<Span<'static>> = Vec::new();
    let mut row_w = 0usize;

    let start_row = |spans: &mut Vec<Span<'static>>| {
        if !prefix.is_empty() {
            spans.push(Span::styled(prefix.to_string(), prefix_style));
        }
    };
    start_row(&mut row_spans);

    for (tok, style, ws) in tokens {
        let tok_w = tok.width();
        if ws && row_w == 0 {
            continue;
        }
        if row_w + tok_w <= content_max {
            row_spans.push(Span::styled(tok, style));
            row_w += tok_w;
        } else if ws {
            lines.push(Line::from(std::mem::take(&mut row_spans)));
            row_w = 0;
            start_row(&mut row_spans);
        } else if tok_w <= content_max {
            lines.push(Line::from(std::mem::take(&mut row_spans)));
            start_row(&mut row_spans);
            row_spans.push(Span::styled(tok, style));
            row_w = tok_w;
        } else {
            let mut piece = String::new();
            for ch in tok.chars() {
                let cw = ch.width().unwrap_or(0);
                if row_w + cw > content_max && row_w > 0 {
                    if !piece.is_empty() {
                        row_spans.push(Span::styled(std::mem::take(&mut piece), style));
                    }
                    lines.push(Line::from(std::mem::take(&mut row_spans)));
                    row_w = 0;
                    start_row(&mut row_spans);
                }
                piece.push(ch);
                row_w += cw;
            }
            if !piece.is_empty() {
                row_spans.push(Span::styled(piece, style));
            }
        }
    }

    if !row_spans.is_empty() {
        lines.push(Line::from(row_spans));
    }
    lines
}

/// Strips unsafe terminal control sequences from untrusted text.
///
/// Removes ANSI escape sequences (7-bit CSI/OSC/DCS and the common two-byte
/// ESC forms, plus 8-bit C1 introducers) and C0/C1 control characters while
/// preserving ordinary printable Unicode text, `\n`, and `\t`. This stops
/// model output, thinking blocks, or echoed file contents from moving the
/// cursor, changing colors, or overwriting the TUI through raw escape bytes.
pub fn strip_terminal_controls(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < n {
        let c = chars[i];

        if c == '\u{1b}' {
            let introducer = chars.get(i + 1).copied();
            match introducer {
                Some('[') => {
                    // CSI: ESC [ then parameter/intermediate bytes, final 0x40..=0x7E.
                    i += 2;
                    while i < n {
                        let code = chars[i] as u32;
                        i += 1;
                        if (0x40..=0x7E).contains(&code) {
                            break;
                        }
                    }
                    continue;
                }
                Some(']') => {
                    // OSC: terminated by BEL or ST (ESC \).
                    i += 2;
                    while i < n {
                        let d = chars[i];
                        if d == '\u{7}' {
                            i += 1;
                            break;
                        }
                        if d == '\u{1b}' && chars.get(i + 1) == Some(&'\\') {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                Some('P') | Some('X') | Some('^') | Some('_') => {
                    // DCS/SOS/PM/APC string sequence terminated by ST.
                    i += 2;
                    while i < n {
                        let d = chars[i];
                        if d == '\u{1b}' && chars.get(i + 1) == Some(&'\\') {
                            i += 2;
                            break;
                        }
                        if d == '\u{9c}' {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    continue;
                }
                _ => {
                    // Generic ESC sequence: ESC, optional intermediates
                    // (0x20..=0x2F), then a final byte (0x30..=0x7E).
                    i += 1; // consume ESC
                    while i < n && (0x20..=0x2F).contains(&(chars[i] as u32)) {
                        i += 1;
                    }
                    if i < n && (0x30..=0x7E).contains(&(chars[i] as u32)) {
                        i += 1;
                    }
                    continue;
                }
            }
        }

        // 8-bit C1 CSI (U+009B): parameters/intermediates then a final byte.
        if c == '\u{9b}' {
            i += 1;
            while i < n {
                let code = chars[i] as u32;
                i += 1;
                if (0x40..=0x7E).contains(&code) {
                    break;
                }
            }
            continue;
        }

        // 8-bit C1 OSC (U+009D), terminated by ST (U+009C) or BEL.
        if c == '\u{9d}' {
            i += 1;
            while i < n {
                let d = chars[i];
                i += 1;
                if d == '\u{9c}' || d == '\u{7}' {
                    break;
                }
            }
            continue;
        }

        if c == '\n' || c == '\t' {
            out.push(c);
        } else if c.is_control() {
            // Drop remaining C0 (e.g. \r, NUL, BEL) and C1 control chars.
        } else {
            out.push(c);
        }
        i += 1;
    }

    out
}

pub fn wrap_plain_text(text: &str, max_w: usize) -> Vec<String> {
    // Thinking blocks and plain user/system lines share this wrapper, so
    // sanitize here as well; stripping is idempotent for already-clean text.
    let text = strip_terminal_controls(text);
    let limit = max_w.max(8);
    let mut out = Vec::new();
    for raw_line in text.lines() {
        if raw_line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut cur_w = 0usize;
        for word in raw_line.split_whitespace() {
            let ww = word.width();
            if cur_w == 0 {
                if ww <= limit {
                    cur.push_str(word);
                    cur_w = ww;
                } else {
                    for ch in word.chars() {
                        let cw = ch.width().unwrap_or(0);
                        if cur_w + cw > limit && cur_w > 0 {
                            out.push(std::mem::take(&mut cur));
                            cur_w = 0;
                        }
                        cur.push(ch);
                        cur_w += cw;
                    }
                }
            } else if cur_w + 1 + ww <= limit {
                cur.push(' ');
                cur.push_str(word);
                cur_w += 1 + ww;
            } else {
                out.push(std::mem::take(&mut cur));
                if ww <= limit {
                    cur.push_str(word);
                    cur_w = ww;
                } else {
                    cur_w = 0;
                    for ch in word.chars() {
                        let cw = ch.width().unwrap_or(0);
                        if cur_w + cw > limit && cur_w > 0 {
                            out.push(std::mem::take(&mut cur));
                            cur_w = 0;
                        }
                        cur.push(ch);
                        cur_w += cw;
                    }
                }
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

fn render_table(rows: &[(bool, Vec<String>)], max_w: usize, theme: &Theme) -> Vec<Line<'static>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let cols = rows.iter().map(|(_, r)| r.len()).max().unwrap_or(0);
    if cols == 0 {
        return Vec::new();
    }

    let mut widths = vec![3usize; cols];
    for (_, r) in rows {
        for (i, cell) in r.iter().enumerate() {
            widths[i] = widths[i].max(cell.width());
        }
    }

    let border_overhead = cols * 3 + 1;
    let avail = max_w.saturating_sub(border_overhead + 1).max(cols * 3);
    let total: usize = widths.iter().sum();
    if total > avail {
        let scale = avail as f64 / total as f64;
        for w in &mut widths {
            *w = ((*w as f64 * scale).floor() as usize).max(3);
        }
    }

    let border_style = Style::default().fg(theme.border);
    let make_rule = |left: &str, mid: &str, right: &str| {
        let mut s = String::from(left);
        for (i, w) in widths.iter().enumerate() {
            s.push_str(&"─".repeat(*w + 2));
            if i + 1 < widths.len() {
                s.push_str(mid);
            }
        }
        s.push_str(right);
        Line::from(Span::styled(s, border_style))
    };

    let mut out = Vec::new();
    out.push(make_rule("┌", "┬", "┐"));

    for (idx, (is_head, r)) in rows.iter().enumerate() {
        let mut spans = Vec::new();
        spans.push(Span::styled("│", border_style));
        for (ci, w) in widths.iter().enumerate() {
            let text = r.get(ci).map(|s| s.as_str()).unwrap_or("");
            let clipped = truncate_width(text, *w);
            let pad = w.saturating_sub(clipped.width());
            let style = if *is_head {
                Style::default()
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(theme.fg)
            };
            spans.push(Span::styled(format!(" {clipped}{} ", " ".repeat(pad)), style));
            spans.push(Span::styled("│", border_style));
        }
        out.push(Line::from(spans));
        if *is_head && idx + 1 < rows.len() {
            out.push(make_rule("├", "┼", "┤"));
        }
    }

    out.push(make_rule("└", "┴", "┘"));
    out
}

fn truncate_width(s: &str, max_w: usize) -> String {
    if s.width() <= max_w {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0usize;
    let limit = max_w.saturating_sub(1);
    for ch in s.chars() {
        let cw = ch.width().unwrap_or(0);
        if used + cw > limit {
            break;
        }
        out.push(ch);
        used += cw;
    }
    out.push('…');
    out
}

pub fn extract_all_code_blocks(markdown: &str) -> Vec<CodeBlockEntry> {
    let mut blocks = Vec::new();
    let mut in_fence = false;
    let mut lang = String::new();
    let mut current = String::new();

    for line in markdown.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if in_fence {
                let code = current.trim_end().to_string();
                let line_count = code.lines().count().max(1);
                let preview = code
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("")
                    .trim()
                    .chars()
                    .take(44)
                    .collect();
                blocks.push(CodeBlockEntry {
                    language: if lang.is_empty() {
                        "text".to_string()
                    } else {
                        lang.clone()
                    },
                    code,
                    line_count,
                    preview,
                });
                current.clear();
                lang.clear();
                in_fence = false;
            } else {
                lang = rest.split_whitespace().next().unwrap_or("").to_string();
                current.clear();
                in_fence = true;
            }
            continue;
        }
        if in_fence {
            current.push_str(line);
            current.push('\n');
        }
    }

    if in_fence && !current.trim().is_empty() {
        let code = current.trim_end().to_string();
        let line_count = code.lines().count().max(1);
        let preview = code
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim()
            .chars()
            .take(44)
            .collect();
        blocks.push(CodeBlockEntry {
            language: if lang.is_empty() {
                "text".to_string()
            } else {
                lang
            },
            code,
            line_count,
            preview,
        });
    }

    blocks
}

pub fn extract_latest_code_block(markdown: &str) -> Option<String> {
    extract_all_code_blocks(markdown)
        .into_iter()
        .last()
        .map(|b| b.code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_plain_text_respects_width_and_preserves_newlines() {
        let input = "alpha beta gamma delta epsilon\nsecond line here";
        let wrapped = wrap_plain_text(input, 12);
        assert!(wrapped.len() >= 4);
        for line in &wrapped {
            assert!(line.width() <= 12, "line exceeded width: {line:?}");
        }
        assert!(wrapped.iter().any(|l| l == "second line"));
    }

    #[test]
    fn wrap_plain_text_breaks_overlong_word() {
        let wrapped = wrap_plain_text("supercalifragilisticexpialidocious", 10);
        assert!(wrapped.len() >= 3);
        for line in &wrapped {
            assert!(line.width() <= 10);
        }
        assert_eq!(wrapped.concat(), "supercalifragilisticexpialidocious");
    }

    #[test]
    fn wrap_styled_chunks_keeps_prefix_and_bounds() {
        let chunks = vec![
            StyledChunk {
                text: "Hello ".to_string(),
                style: Style::default().add_modifier(Modifier::BOLD),
            },
            StyledChunk {
                text: "world from cinder tui renderer".to_string(),
                style: Style::default(),
            },
        ];
        let lines = wrap_styled_chunks(&chunks, 18, "│ ", Style::default());
        assert!(lines.len() >= 2);
        for line in &lines {
            let total_w: usize = line.spans.iter().map(|s| s.content.width()).sum();
            assert!(total_w <= 18, "styled line too wide: {total_w}");
            assert_eq!(line.spans.first().map(|s| s.content.as_ref()), Some("│ "));
        }
    }

    #[test]
    fn balances_unclosed_fence_and_extracts_blocks() {
        let partial = "Intro\n```rust\nfn main() {}";
        let balanced = ensure_balanced_fences(partial);
        assert!(balanced.ends_with("\n```"));

        let blocks = extract_all_code_blocks(partial);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].language, "rust");
        assert!(blocks[0].code.contains("fn main()"));
    }

    #[test]
    fn strips_ansi_and_control_sequences_but_keeps_text_and_unicode() {
        let raw = "hello \u{1b}[31mred\u{1b}[0m world\u{7}!\n\tline\u{1b}]0;title\u{7}ok 你好 🚀";
        let clean = strip_terminal_controls(raw);
        assert_eq!(clean, "hello red world!\n\tlineok 你好 🚀");
        assert!(!clean.contains('\u{1b}'));
        assert!(!clean.contains('\u{7}'));
        assert!(!clean.contains("[31m"));

        // Cursor movement, erase and private-mode CSI sequences vanish whole.
        let moved = "a\u{1b}[2Jb\u{1b}[Hc\u{1b}[?25l";
        assert_eq!(strip_terminal_controls(moved), "abc");

        // OSC terminated by ST (ESC \\) and generic two-byte ESC sequences.
        let osc_st = "\u{1b}]52;c;AAAA\u{1b}\\after";
        assert_eq!(strip_terminal_controls(osc_st), "after");
        assert_eq!(strip_terminal_controls("x\u{1b}(By"), "xy");

        // CR is an unsafe C0 byte and is removed; LF/TAB are preserved.
        assert_eq!(strip_terminal_controls("a\r\nb\tc"), "a\nb\tc");

        // Plain printable text, including Unicode and emoji, is unchanged.
        let plain = "normal → arrows, émojis 🎉, and 中文";
        assert_eq!(strip_terminal_controls(plain), plain);

        // The markdown renderer never emits raw ESC bytes into its lines.
        let rendered = MarkdownRenderer::new().render(
            "```rust\nlet x = 1;\u{1b}[31m\n```",
            40,
            &crate::theme::Theme::catppuccin_mocha(),
        );
        for line in &rendered {
            for span in &line.spans {
                assert!(!span.content.contains('\u{1b}'));
            }
        }
    }
}
