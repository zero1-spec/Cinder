use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap,
};
use ratatui::Frame;

use crate::app::{BenchState, ContextBudget, DoctorReport, PendingCompact, PendingSecretAttach};
use crate::edits::{
    format_timestamp_utc, CheckpointSummary, DiffLineKind, DiffProposal, RollbackProposal,
};
use crate::history::{format_relative_time, ThreadSummary};
use crate::runner::{format_bytes, ModelDetails, ModelInfo};
use crate::theme::Theme;
use crate::ui::markdown::CodeBlockEntry;
use crate::workspace::{GitSummary, GrepHit, SuggestedFile, PROJECT_MEMORY_REL_PATH};

pub fn fuzzy_match(query: &str, candidate: &str) -> Option<i32> {
    if query.trim().is_empty() {
        return Some(0);
    }
    let q = query.trim().to_ascii_lowercase();
    let c = candidate.to_ascii_lowercase();

    if let Some(pos) = c.find(&q) {
        return Some(100 - pos as i32);
    }

    let mut qi = q.chars().peekable();
    let mut score = 0i32;
    let mut streak = 0i32;

    for ch in c.chars() {
        if let Some(&target) = qi.peek() {
            if ch == target {
                qi.next();
                streak += 1;
                score += 5 + streak * 2;
            } else {
                streak = 0;
                score -= 1;
            }
        }
    }

    if qi.peek().is_none() {
        Some(score)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
pub struct PaletteItem {
    pub category: String,
    pub label: String,
    pub hint: String,
    pub action: String,
}

pub fn render_command_palette_modal(
    frame: &mut Frame,
    area: Rect,
    query: &str,
    items: &[&PaletteItem],
    selected_idx: usize,
    border_type: BorderType,
    theme: &Theme,
) {
    let popup = centered_rect(76, 72, area);
    frame.render_widget(Clear, popup);

    let outer = Block::default()
        .title(Span::styled(
            " Command Palette (Ctrl+K) · Enter execute · Esc close ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(border_type)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(4)])
        .split(inner);

    let search = Paragraph::new(Line::from(vec![
        Span::styled(" > ", Style::default().fg(theme.accent)),
        Span::styled(query.to_string(), Style::default().fg(theme.fg)),
        Span::styled("▏", Style::default().fg(theme.accent)),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(border_type)
            .border_style(Style::default().fg(theme.border))
            .title(" Fuzzy search commands, themes, presets, modes, files "),
    );
    frame.render_widget(search, chunks[0]);

    let rows: Vec<ListItem> = if items.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "  No matching commands.",
            Style::default().fg(theme.muted),
        )))]
    } else {
        items
            .iter()
            .map(|it| {
                let cat = format!("{:<9}", it.category);
                ListItem::new(Line::from(vec![
                    Span::styled(cat, Style::default().fg(theme.accent_alt)),
                    Span::styled(
                        it.label.clone(),
                        Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!("  {}", it.hint), Style::default().fg(theme.muted)),
                ]))
            })
            .collect()
    };

    let mut state = ListState::default();
    if !items.is_empty() {
        state.select(Some(selected_idx.min(items.len() - 1)));
    }

    let list = List::new(rows)
        .highlight_style(
            Style::default()
                .bg(theme.selection_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");
    frame.render_stateful_widget(list, chunks[1], &mut state);
}

#[allow(clippy::too_many_arguments)]
pub fn render_runner_switcher_modal(
    frame: &mut Frame,
    area: Rect,
    active_runner: &str,
    ollama_url: &str,
    llamacpp_url: &str,
    selected_idx: usize,
    border_type: BorderType,
    theme: &Theme,
) {
    let popup = centered_rect(68, 42, area);
    frame.render_widget(Clear, popup);

    let outer = Block::default()
        .title(Span::styled(
            " Runner Switcher (Ctrl+R) · Enter switch · Esc close ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(border_type)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let entries = [
        (
            "ollama",
            ollama_url,
            "Native /api/chat, /api/tags, /api/ps, /api/pull, /api/delete, /api/show",
        ),
        (
            "llamacpp",
            llamacpp_url,
            "Native /health, /props, /tokenize, streaming /completion (zero /v1)",
        ),
    ];

    let rows: Vec<ListItem> = entries
        .iter()
        .map(|(name, url, desc)| {
            let mark = if *name == active_runner { "★ " } else { "  " };
            ListItem::new(vec![
                Line::from(vec![
                    Span::styled(mark, Style::default().fg(theme.warn)),
                    Span::styled(
                        format!("{name:<10}"),
                        Style::default()
                            .fg(theme.accent)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled((*url).to_string(), Style::default().fg(theme.fg)),
                ]),
                Line::from(Span::styled(
                    format!("            {desc}"),
                    Style::default().fg(theme.muted),
                )),
            ])
        })
        .collect();

    let mut state = ListState::default();
    state.select(Some(selected_idx.min(entries.len() - 1)));

    let list = List::new(rows)
        .highlight_style(
            Style::default()
                .bg(theme.selection_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");
    frame.render_stateful_widget(list, inner, &mut state);
}

pub fn render_diff_preview_modal(
    frame: &mut Frame,
    area: Rect,
    proposals: &[DiffProposal],
    current_idx: usize,
    scroll: usize,
    theme: &Theme,
) {
    let popup = centered_rect(88, 84, area);
    frame.render_widget(Clear, popup);

    let total = proposals.len();
    let idx = current_idx.min(total.saturating_sub(1));
    let Some(prop) = proposals.get(idx) else {
        return;
    };

    let action_color = match prop.action.as_str() {
        "MODIFY" | "MODIFY (WS-NORM)" => theme.warn,
        "CREATE" => theme.success,
        _ => theme.error,
    };

    let outer = Block::default()
        .title(Span::styled(
            format!(
                " Diff Preview {}/{} files · {} · {} ",
                idx + 1,
                total,
                prop.action,
                prop.rel_path
            ),
            Style::default()
                .fg(action_color)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(action_color))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(5), Constraint::Length(1)])
        .split(inner);

    let lines: Vec<Line<'static>> = if let Some(err) = &prop.error {
        vec![
            Line::default(),
            Line::from(Span::styled(
                format!("  Blocked / Invalid edit: {err}"),
                Style::default()
                    .fg(theme.error)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::default(),
            Line::from(Span::styled(
                "  Disk was NOT modified. Press n to skip or Esc to close.",
                Style::default().fg(theme.muted),
            )),
        ]
    } else {
        let mut out = Vec::new();
        if let Some(note) = &prop.note {
            out.push(Line::from(Span::styled(
                format!("  ⚠ {note}"),
                Style::default()
                    .fg(theme.warn)
                    .add_modifier(Modifier::BOLD),
            )));
            out.push(Line::default());
        }
        out.extend(prop.diff_lines.iter().map(|dl| {
            let style = match dl.kind {
                DiffLineKind::Header => Style::default()
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD),
                DiffLineKind::Add => Style::default().fg(theme.success).bg(theme.code_bg),
                DiffLineKind::Remove => Style::default().fg(theme.error).bg(theme.code_bg),
                DiffLineKind::Context => Style::default().fg(theme.muted),
            };
            Line::from(Span::styled(dl.text.clone(), style))
        }));
        out
    };

    let diff_para = Paragraph::new(lines)
        .scroll((scroll.min(u16::MAX as usize) as u16, 0))
        .wrap(Wrap { trim: false });
    frame.render_widget(diff_para, chunks[0]);

    let hint = Paragraph::new(Line::from(vec![
        Span::styled(" y", Style::default().fg(theme.success).add_modifier(Modifier::BOLD)),
        Span::styled(" apply  ", Style::default().fg(theme.muted)),
        Span::styled("n", Style::default().fg(theme.warn).add_modifier(Modifier::BOLD)),
        Span::styled(" skip  ", Style::default().fg(theme.muted)),
        Span::styled("a", Style::default().fg(theme.accent).add_modifier(Modifier::BOLD)),
        Span::styled(" apply all valid  ", Style::default().fg(theme.muted)),
        Span::styled("↑/↓", Style::default().fg(theme.accent)),
        Span::styled(" scroll  ", Style::default().fg(theme.muted)),
        Span::styled("Esc", Style::default().fg(theme.error)),
        Span::styled(" cancel remaining", Style::default().fg(theme.muted)),
    ]));
    frame.render_widget(hint, chunks[1]);
}

pub fn render_grep_modal(
    frame: &mut Frame,
    area: Rect,
    pattern: &str,
    hits: &[GrepHit],
    selected_idx: usize,
    theme: &Theme,
) {
    let popup = centered_rect(82, 70, area);
    frame.render_widget(Clear, popup);

    let outer = Block::default()
        .title(Span::styled(
            format!(" Grep \"{pattern}\" ({} matches) · Enter attach file · Esc close ", hits.len()),
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let items: Vec<ListItem> = if hits.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "  No matches found in workspace.",
            Style::default().fg(theme.muted),
        )))]
    } else {
        hits.iter()
            .map(|h| {
                ListItem::new(Line::from(vec![
                    Span::styled(
                        format!("{}:{}  ", h.rel_path, h.line_number),
                        Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(h.snippet.clone(), Style::default().fg(theme.fg)),
                ]))
            })
            .collect()
    };

    let mut state = ListState::default();
    if !hits.is_empty() {
        state.select(Some(selected_idx.min(hits.len() - 1)));
    }
    let list = List::new(items)
        .highlight_style(
            Style::default()
                .bg(theme.selection_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");
    frame.render_stateful_widget(list, inner, &mut state);
}

pub fn render_model_picker(
    frame: &mut Frame,
    area: Rect,
    query: &str,
    models: &[&ModelInfo],
    active_model: &str,
    selected_idx: usize,
    theme: &Theme,
) {
    let popup = centered_rect(74, 64, area);
    frame.render_widget(Clear, popup);

    let outer = Block::default()
        .title(Span::styled(
            " Models (Ctrl+M / F2) · Enter select · Esc close ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(4)])
        .split(inner);

    let search = Paragraph::new(Line::from(vec![
        Span::styled(" / ", Style::default().fg(theme.accent)),
        Span::styled(query.to_string(), Style::default().fg(theme.fg)),
        Span::styled("▏", Style::default().fg(theme.accent)),
    ]))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(theme.border))
            .title(" Filter "),
    );
    frame.render_widget(search, chunks[0]);

    let items: Vec<ListItem> = if models.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "  No matching models. Use /pull <model> or check Ollama.",
            Style::default().fg(theme.muted),
        )))]
    } else {
        models
            .iter()
            .map(|m| {
                let active_mark = if m.name == active_model { "★ " } else { "  " };
                let loaded_span = if m.loaded {
                    let is_split = m.size_total > 0 && m.size_vram < m.size_total;
                    let vram_note = if m.size_total > 0 {
                        format!(
                            "loaded {}/{}",
                            format_bytes(m.size_vram),
                            format_bytes(m.size_total)
                        )
                    } else {
                        "loaded".to_string()
                    };
                    Span::styled(
                        format!("  [{vram_note}]"),
                        Style::default().fg(if is_split { theme.warn } else { theme.success }),
                    )
                } else {
                    Span::raw("")
                };
                let meta = format!(
                    "  {}  {}  {}",
                    if m.parameter_size.is_empty() { "—" } else { &m.parameter_size },
                    m.quantization,
                    if m.disk_size > 0 { format_bytes(m.disk_size) } else { String::new() }
                );
                ListItem::new(Line::from(vec![
                    Span::styled(active_mark, Style::default().fg(theme.warn)),
                    Span::styled(
                        m.name.clone(),
                        Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(meta, Style::default().fg(theme.muted)),
                    loaded_span,
                ]))
            })
            .collect()
    };

    let mut state = ListState::default();
    if !models.is_empty() {
        state.select(Some(selected_idx.min(models.len() - 1)));
    }

    let list = List::new(items)
        .highlight_style(
            Style::default()
                .bg(theme.selection_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");

    frame.render_stateful_widget(list, chunks[1], &mut state);
}

pub enum HistoryModalMode<'a> {
    Browse,
    Rename(&'a str),
    EditTags(&'a str),
    ConfirmDelete(&'a str),
    ConfirmBulkDelete(usize),
}

#[allow(clippy::too_many_arguments)]
pub fn render_history_modal(
    frame: &mut Frame,
    area: Rect,
    query: &str,
    threads: &[&ThreadSummary],
    active_thread_id: Option<i64>,
    selected_idx: usize,
    filter_pinned: bool,
    mode: HistoryModalMode<'_>,
    theme: &Theme,
) {
    let popup = centered_rect(84, 74, area);
    frame.render_widget(Clear, popup);

    let title_suffix = if filter_pinned { " [PINNED ONLY]" } else { "" };
    let outer = Block::default()
        .title(Span::styled(
            format!(" Thread History (Ctrl+H){title_suffix} · ~/.local/share/cinder/history.db "),
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(4),
            Constraint::Length(2),
        ])
        .split(inner);

    let top_widget = match mode {
        HistoryModalMode::Rename(buf) => Paragraph::new(Line::from(vec![
            Span::styled(" rename: ", Style::default().fg(theme.warn)),
            Span::styled(buf.to_string(), Style::default().fg(theme.fg)),
            Span::styled("▏", Style::default().fg(theme.warn)),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(theme.warn))
                .title(" Enter save · Esc cancel "),
        ),
        HistoryModalMode::EditTags(buf) => Paragraph::new(Line::from(vec![
            Span::styled(" tags (comma-sep): ", Style::default().fg(theme.accent_alt)),
            Span::styled(buf.to_string(), Style::default().fg(theme.fg)),
            Span::styled("▏", Style::default().fg(theme.accent_alt)),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(theme.accent_alt))
                .title(" Enter save tags · Esc cancel "),
        ),
        HistoryModalMode::ConfirmDelete(title) => Paragraph::new(Line::from(vec![
            Span::styled(
                format!(" Delete thread \"{title}\"? Press y to confirm, n/Esc to cancel. "),
                Style::default()
                    .fg(theme.error)
                    .add_modifier(Modifier::BOLD),
            ),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(theme.error))
                .title(" Confirm delete "),
        ),
        HistoryModalMode::ConfirmBulkDelete(count) => Paragraph::new(Line::from(vec![
            Span::styled(
                format!(" Delete {count} unpinned thread(s) older than 30 days? [y] delete / [n] cancel "),
                Style::default()
                    .fg(theme.error)
                    .add_modifier(Modifier::BOLD),
            ),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(theme.error))
                .title(" Confirm bulk cleanup "),
        ),
        HistoryModalMode::Browse => Paragraph::new(Line::from(vec![
            Span::styled(" / ", Style::default().fg(theme.accent)),
            Span::styled(query.to_string(), Style::default().fg(theme.fg)),
            Span::styled("▏", Style::default().fg(theme.accent)),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(theme.border))
                .title(" Search title, model, #tag, or pinned: "),
        ),
    };
    frame.render_widget(top_widget, chunks[0]);

    let items: Vec<ListItem> = if threads.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "  No matching threads.",
            Style::default().fg(theme.muted),
        )))]
    } else {
        threads
            .iter()
            .map(|t| {
                let pin = if t.pinned { "📌 " } else { "   " };
                let active = if Some(t.id) == active_thread_id { "★ " } else { "  " };
                let tag_str = if t.tags.trim().is_empty() {
                    String::new()
                } else {
                    format!("  [{}]", t.tags)
                };
                let meta = format!(
                    "  {} · {} msg · {}",
                    t.model,
                    t.message_count,
                    format_relative_time(t.updated_at)
                );
                ListItem::new(Line::from(vec![
                    Span::styled(pin, Style::default().fg(theme.warn)),
                    Span::styled(active, Style::default().fg(theme.accent)),
                    Span::styled(
                        t.title.clone(),
                        Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(tag_str, Style::default().fg(theme.accent_alt)),
                    Span::styled(meta, Style::default().fg(theme.muted)),
                ]))
            })
            .collect()
    };

    let mut state = ListState::default();
    if !threads.is_empty() {
        state.select(Some(selected_idx.min(threads.len() - 1)));
    }

    let list = List::new(items)
        .highlight_style(
            Style::default()
                .bg(theme.selection_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");
    frame.render_stateful_widget(list, chunks[1], &mut state);

    let footer = Paragraph::new(Line::from(Span::styled(
        " Enter load · Ctrl+P pin · Ctrl+L tags · Ctrl+F fork · Ctrl+X pinned filter · Ctrl+R rename · Ctrl+D del · Ctrl+B clean 30d · Ctrl+G regen",
        Style::default().fg(theme.muted),
    )));
    frame.render_widget(footer, chunks[2]);
}

pub fn render_code_picker_modal(
    frame: &mut Frame,
    area: Rect,
    blocks: &[CodeBlockEntry],
    selected_idx: usize,
    save_path_input: Option<&str>,
    theme: &Theme,
) {
    let popup = centered_rect(76, 66, area);
    frame.render_widget(Clear, popup);

    let outer = Block::default()
        .title(Span::styled(
            " Code Block Picker (Ctrl+Y) · newest first ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = outer.inner(popup);
    frame.render_widget(outer, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(5),
            Constraint::Length(if save_path_input.is_some() { 3 } else { 1 }),
        ])
        .split(inner);

    let items: Vec<ListItem> = if blocks.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "  No fenced code blocks in current chat yet.",
            Style::default().fg(theme.muted),
        )))]
    } else {
        blocks
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let num = format!("#{} ", i + 1);
                let meta = format!("  {} · {} lines  ", b.language, b.line_count);
                ListItem::new(Line::from(vec![
                    Span::styled(num, Style::default().fg(theme.accent_alt)),
                    Span::styled(
                        meta,
                        Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(b.preview.clone(), Style::default().fg(theme.muted)),
                ]))
            })
            .collect()
    };

    let mut state = ListState::default();
    if !blocks.is_empty() {
        state.select(Some(selected_idx.min(blocks.len() - 1)));
    }
    let list = List::new(items)
        .highlight_style(
            Style::default()
                .bg(theme.selection_bg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");
    frame.render_stateful_widget(list, chunks[0], &mut state);

    if let Some(path_buf) = save_path_input {
        let input = Paragraph::new(Line::from(vec![
            Span::styled(" save path (jailed to CWD): ", Style::default().fg(theme.accent)),
            Span::styled(path_buf.to_string(), Style::default().fg(theme.fg)),
            Span::styled("▏", Style::default().fg(theme.accent)),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .border_style(Style::default().fg(theme.accent))
                .title(" Enter save · Esc cancel "),
        );
        frame.render_widget(input, chunks[1]);
    } else {
        let hint = Paragraph::new(Line::from(Span::styled(
            " Enter/c copy via wl-copy · s save to workspace file · Esc close",
            Style::default().fg(theme.muted),
        )));
        frame.render_widget(hint, chunks[1]);
    }
}

pub fn render_delete_model_confirm(
    frame: &mut Frame,
    area: Rect,
    model_name: &str,
    theme: &Theme,
) {
    let popup = centered_rect(58, 28, area);
    frame.render_widget(Clear, popup);

    let block = Block::default()
        .title(Span::styled(
            " Confirm Delete Model (DELETE /api/delete) ",
            Style::default()
                .fg(theme.error)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.error))
        .style(Style::default().bg(theme.bg).fg(theme.fg));

    let text = vec![
        Line::default(),
        Line::from(vec![
            Span::styled("  Permanently delete local model ", Style::default().fg(theme.fg)),
            Span::styled(
                model_name.to_string(),
                Style::default()
                    .fg(theme.warn)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("?", Style::default().fg(theme.fg)),
        ]),
        Line::default(),
        Line::from(Span::styled(
            "  Press [y] to delete or [n] / Esc to cancel.",
            Style::default().fg(theme.muted),
        )),
    ];

    let para = Paragraph::new(text).block(block).wrap(Wrap { trim: false });
    frame.render_widget(para, popup);
}

pub fn render_model_show_modal(
    frame: &mut Frame,
    area: Rect,
    details: &ModelDetails,
    theme: &Theme,
) {
    let popup = centered_rect(76, 74, area);
    frame.render_widget(Clear, popup);

    let label = |k: &str| {
        Span::styled(
            format!("{k:<16}"),
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        )
    };
    let val = |v: String| Span::styled(v, Style::default().fg(theme.fg));

    let mut lines = vec![
        Line::from(vec![label("Model"), val(details.name.clone())]),
        Line::from(vec![
            label("Family"),
            val(if details.family.is_empty() { "—".to_string() } else { details.family.clone() }),
        ]),
        Line::from(vec![
            label("Format"),
            val(if details.format.is_empty() { "—".to_string() } else { details.format.clone() }),
        ]),
        Line::from(vec![
            label("Parameters"),
            val(if details.parameter_size.is_empty() { "—".to_string() } else { details.parameter_size.clone() }),
        ]),
        Line::from(vec![
            label("Quantization"),
            val(if details.quantization.is_empty() { "—".to_string() } else { details.quantization.clone() }),
        ]),
        Line::from(vec![
            label("Context length"),
            val(details
                .context_length
                .map(|c| c.to_string())
                .unwrap_or_else(|| "—".to_string())),
        ]),
        Line::from(vec![
            label("Capabilities"),
            val(if details.capabilities.is_empty() {
                "—".to_string()
            } else {
                details.capabilities.join(", ")
            }),
        ]),
        Line::default(),
    ];

    if !details.parameters.trim().is_empty() {
        lines.push(Line::from(Span::styled(
            "Runtime Parameters",
            Style::default()
                .fg(theme.accent_alt)
                .add_modifier(Modifier::BOLD),
        )));
        for l in details.parameters.lines().take(8) {
            lines.push(Line::from(Span::styled(
                format!("  {l}"),
                Style::default().fg(theme.muted),
            )));
        }
        lines.push(Line::default());
    }

    if !details.template.trim().is_empty() {
        lines.push(Line::from(Span::styled(
            "Template (preview)",
            Style::default()
                .fg(theme.accent_alt)
                .add_modifier(Modifier::BOLD),
        )));
        for l in details.template.lines().take(8) {
            lines.push(Line::from(Span::styled(
                format!("  {l}"),
                Style::default().fg(theme.muted),
            )));
        }
        lines.push(Line::default());
    }

    if !details.system.trim().is_empty() {
        lines.push(Line::from(Span::styled(
            "System Prompt (preview)",
            Style::default()
                .fg(theme.accent_alt)
                .add_modifier(Modifier::BOLD),
        )));
        for l in details.system.lines().take(6) {
            lines.push(Line::from(Span::styled(
                format!("  {l}"),
                Style::default().fg(theme.muted),
            )));
        }
    }

    let block = Block::default()
        .title(Span::styled(
            " Model Details (/api/show) · Esc close ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));

    let para = Paragraph::new(lines).block(block).wrap(Wrap { trim: false });
    frame.render_widget(para, popup);
}

pub fn render_help_modal(frame: &mut Frame, area: Rect, theme: &Theme) {
    let popup = centered_rect(82, 86, area);
    frame.render_widget(Clear, popup);

    let key = |k: &str| {
        Span::styled(
            format!("{k:<22}"),
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        )
    };
    let desc = |d: &str| Span::styled(d.to_string(), Style::default().fg(theme.fg));

    let text = vec![
        Line::from(Span::styled(
            "Keyboard Shortcuts",
            Style::default()
                .fg(theme.accent_alt)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![key("Ctrl+K"), desc("Fuzzy Command Palette (all actions, themes, presets, files)")]),
        Line::from(vec![key("Ctrl+R"), desc("Switch native runner (Ollama / llama.cpp)")]),
        Line::from(vec![key("Ctrl+J / Tab(empty)"), desc("Toggle focus between Composer and Chat pane")]),
        Line::from(vec![key("j/k · gg/G · d/u"), desc("Vim scroll when Chat pane is focused (i returns to composer)")]),
        Line::from(vec![key("Enter / Alt+Enter"), desc("Send prompt / insert newline")]),
        Line::from(vec![key("Arrows · Home/End"), desc("Move in prompt (Ctrl+←/→ by word)")]),
        Line::from(vec![key("Ctrl+W / Ctrl+U"), desc("Delete previous word / to start of line")]),
        Line::from(vec![key("Tab (@file)"), desc("Accept @file fuzzy autocomplete in composer")]),
        Line::from(vec![key("Ctrl+B"), desc("Toggle workspace sidebar (click row to attach/drop)")]),
        Line::from(vec![key("Ctrl+D"), desc("Open colored unified Diff Preview Modal (y/n/a/Esc)")]),
        Line::from(vec![key("Ctrl+M / F2"), desc("Open fuzzy model picker")]),
        Line::from(vec![key("Ctrl+H"), desc("Thread history (search, load, rename, delete, regen)")]),
        Line::from(vec![key("Ctrl+Y / Alt+Y"), desc("Code block picker / quick-copy latest")]),
        Line::from(vec![key("Ctrl+T / Shift+T"), desc("Collapse drawer / toggle think flag")]),
        Line::from(vec![key("PgUp/PgDn/Ctrl+End"), desc("Scroll history / resume auto-follow")]),
        Line::from(vec![key("Esc"), desc("Stop stream/pull cleanly or close modal")]),
        Line::default(),
        Line::from(Span::styled(
            "Workspace, Runners & Config Commands",
            Style::default()
                .fg(theme.accent_alt)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![key("/reload"), desc("Reload config.toml (borders, keybindings, theme overrides)")]),
        Line::from(vec![key("/runner ollama|llamacpp"), desc("Switch native local backend immediately")]),
        Line::from(vec![key("/mode chat|read|edit"), desc("Switch mode (edit enables SEARCH/REPLACE prompt)")]),
        Line::from(vec![key("/tree · /grep · /files"), desc("Browse, search, list attached files")]),
        Line::from(vec![key("/add · /drop · /refresh"), desc("Attach, detach, or reload stale disk files")]),
        Line::from(vec![key("/git · /add-diff (@diff)"), desc("Read-only git status/stats or attach unstaged diff")]),
        Line::from(vec![key("/diff · /undo"), desc("Review pending diffs or restore last edit")]),
        Line::from(vec![key("/checkpoints · /rollback"), desc("List edit snapshots and rollback with diff + y/n")]),
        Line::from(vec![key("/memory [reload|init]"), desc("View/reload .cinder/memory.md or init template (y/n)")]),
        Line::from(vec![key("/suggest-files · @auto"), desc("Pure local keyword context picker with token budget")]),
        Line::from(vec![key("/doctor · /bench [m...]"), desc("Read-only diagnostics and local Ollama benchmark table")]),
        Line::default(),
        Line::from(Span::styled(
            "Session, Context & Privacy Commands",
            Style::default()
                .fg(theme.accent_alt)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![key("/budget · /compact [n]"), desc("Context breakdown or summarize older turns locally")]),
        Line::from(vec![key("/profile [name]"), desc("List or apply [profiles.<name>] tuning preset")]),
        Line::from(vec![key("/incognito"), desc("Toggle ephemeral mode (zero SQLite writes)")]),
        Line::from(vec![key("/new · /rename · /fork"), desc("Fresh thread, rename, or branch in SQLite")]),
        Line::from(vec![key("/retry [model]"), desc("Re-run last prompt while keeping original reply")]),
        Line::from(vec![key("/system · /preset"), desc("Set system prompt or config.toml preset")]),
        Line::from(vec![key("/pull · /rm · /show"), desc("Native Ollama pull progress, delete (y/n), show")]),
        Line::from(vec![key("/ps · /unload"), desc("Inspect VRAM/RAM split or unload (keep_alive: 0)")]),
        Line::from(vec![key("/ctx · /temp · /think"), desc("Adjust num_ctx, temperature, think flag")]),
        Line::from(vec![key("/export md|json [file]"), desc("Export chat (overwrite-protected)")]),
        Line::from(vec![key("/theme <name>"), desc("catppuccin-mocha · tokyo-night · gruvbox · kanagawa · transparent")]),
    ];

    let block = Block::default()
        .title(Span::styled(
            " cinder v1.1.0 help · Esc or ? to close ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .title_alignment(Alignment::Left)
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));

    let para = Paragraph::new(text).block(block).wrap(Wrap { trim: false });
    frame.render_widget(para, popup);
}

pub fn render_context_budget_modal(
    frame: &mut Frame,
    area: Rect,
    budget: &ContextBudget,
    active_profile: Option<&str>,
    theme: &Theme,
) {
    let popup = centered_rect(64, 48, area);
    frame.render_widget(Clear, popup);

    let bar_w = 24usize;
    let ratio = (budget.total_tokens as f64 / budget.num_ctx.max(1) as f64).clamp(0.0, 1.0);
    let filled = (ratio * bar_w as f64).round() as usize;
    let bar = format!("{}{}", "▓".repeat(filled), "░".repeat(bar_w.saturating_sub(filled)));
    let bar_color = if budget.usage_pct >= 90 {
        theme.error
    } else if budget.usage_pct >= 75 {
        theme.warn
    } else {
        theme.success
    };

    let mut lines = vec![
        Line::default(),
        Line::from(vec![
            Span::styled("  Usage   ", Style::default().fg(theme.accent).add_modifier(Modifier::BOLD)),
            Span::styled(bar, Style::default().fg(bar_color)),
            Span::styled(
                format!("  {} / {} tok ({}%)", budget.total_tokens, budget.num_ctx, budget.usage_pct),
                Style::default().fg(bar_color).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::default(),
        Line::from(vec![
            Span::styled("  System + Edit prompt : ", Style::default().fg(theme.muted)),
            Span::styled(format!("~{} tok", budget.system_tokens), Style::default().fg(theme.fg)),
        ]),
        Line::from(vec![
            Span::styled("  Attached files       : ", Style::default().fg(theme.muted)),
            Span::styled(format!("~{} tok", budget.attached_tokens), Style::default().fg(theme.fg)),
        ]),
        Line::from(vec![
            Span::styled("  Conversation history : ", Style::default().fg(theme.muted)),
            Span::styled(format!("~{} tok", budget.history_tokens), Style::default().fg(theme.fg)),
        ]),
        Line::from(vec![
            Span::styled("  Active profile       : ", Style::default().fg(theme.muted)),
            Span::styled(active_profile.unwrap_or("(default)"), Style::default().fg(theme.accent_alt)),
        ]),
        Line::default(),
    ];
    if let Some(warn) = budget.warning {
        lines.push(Line::from(Span::styled(
            format!("  ⚠ {warn}"),
            Style::default().fg(bar_color).add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::default());
    }
    lines.push(Line::from(Span::styled(
        "  Tip: /compact [keep_recent] summarizes older turns locally. Esc close.",
        Style::default().fg(theme.muted),
    )));

    let block = Block::default()
        .title(Span::styled(
            " Context Budget (/budget) · Esc close ",
            Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
}

pub fn render_git_status_modal(
    frame: &mut Frame,
    area: Rect,
    summary: &GitSummary,
    theme: &Theme,
) {
    let popup = centered_rect(76, 68, area);
    frame.render_widget(Clear, popup);

    let mut lines = Vec::new();
    if !summary.is_repo {
        lines.push(Line::default());
        let msg = summary
            .error
            .as_deref()
            .unwrap_or("Current workspace is not a Git repository.");
        lines.push(Line::from(Span::styled(
            format!("  {msg}"),
            Style::default().fg(theme.warn),
        )));
    } else if let Some(err) = &summary.error {
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            format!("  {err}"),
            Style::default().fg(theme.warn),
        )));
    } else {
        lines.push(Line::from(vec![
            Span::styled("  Branch: ", Style::default().fg(theme.accent).add_modifier(Modifier::BOLD)),
            Span::styled(summary.branch.clone(), Style::default().fg(theme.fg)),
        ]));
        lines.push(Line::default());
        lines.push(Line::from(Span::styled(
            format!("  Status ({} entries)", summary.status_lines.len()),
            Style::default().fg(theme.accent_alt).add_modifier(Modifier::BOLD),
        )));
        if summary.status_lines.is_empty() {
            lines.push(Line::from(Span::styled("    working tree clean", Style::default().fg(theme.success))));
        } else {
            for s in summary.status_lines.iter().take(18) {
                lines.push(Line::from(Span::styled(format!("    {s}"), Style::default().fg(theme.fg))));
            }
        }
        if !summary.staged_stat.is_empty() {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                "  Staged Diff Stat",
                Style::default().fg(theme.success).add_modifier(Modifier::BOLD),
            )));
            for l in summary.staged_stat.lines().take(8) {
                lines.push(Line::from(Span::styled(format!("    {l}"), Style::default().fg(theme.muted))));
            }
        }
        if !summary.unstaged_stat.is_empty() {
            lines.push(Line::default());
            lines.push(Line::from(Span::styled(
                "  Unstaged Diff Stat",
                Style::default().fg(theme.warn).add_modifier(Modifier::BOLD),
            )));
            for l in summary.unstaged_stat.lines().take(8) {
                lines.push(Line::from(Span::styled(format!("    {l}"), Style::default().fg(theme.muted))));
            }
        }
    }
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(
        "  Read-only git view · [d] attach unstaged @diff · Esc close",
        Style::default().fg(theme.muted),
    )));

    let block = Block::default()
        .title(Span::styled(
            " Git Status (/git) ",
            Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
}

pub fn render_secret_confirm_modal(
    frame: &mut Frame,
    area: Rect,
    pending: &PendingSecretAttach,
    theme: &Theme,
) {
    let popup = centered_rect(72, 56, area);
    frame.render_widget(Clear, popup);

    let mut lines = vec![
        Line::default(),
        Line::from(vec![
            Span::styled("  Sensitive content detected in ", Style::default().fg(theme.fg)),
            Span::styled(
                pending.rel_path.clone(),
                Style::default().fg(theme.warn).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::default(),
    ];
    for f in pending.findings.iter().take(8) {
        let loc = if f.line_number > 0 {
            format!("line {}: ", f.line_number)
        } else {
            String::new()
        };
        lines.push(Line::from(Span::styled(
            format!("  • {loc}{} — {}", f.kind, f.preview),
            Style::default().fg(theme.error),
        )));
    }
    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled("  [r] ", Style::default().fg(theme.success).add_modifier(Modifier::BOLD)),
        Span::styled("Attach REDACTED ([REDACTED_BY_CINDER])   ", Style::default().fg(theme.fg)),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  [y] ", Style::default().fg(theme.warn).add_modifier(Modifier::BOLD)),
        Span::styled("Attach RAW as-is   ", Style::default().fg(theme.fg)),
        Span::styled("[n]/Esc ", Style::default().fg(theme.error).add_modifier(Modifier::BOLD)),
        Span::styled("Cancel", Style::default().fg(theme.fg)),
    ]));

    let block = Block::default()
        .title(Span::styled(
            " Secret Guard Warning ",
            Style::default().fg(theme.error).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.error))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
}

pub fn render_compact_confirm_modal(
    frame: &mut Frame,
    area: Rect,
    pending: &PendingCompact,
    theme: &Theme,
) {
    let popup = centered_rect(76, 64, area);
    frame.render_widget(Clear, popup);

    let mut lines = vec![
        Line::from(Span::styled(
            format!(
                "  Replace {} older message(s) with this local summary (keeping last {} verbatim):",
                pending.older_count, pending.keep_recent
            ),
            Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
        )),
        Line::default(),
    ];
    for l in pending.summary.lines().take(18) {
        lines.push(Line::from(Span::styled(
            format!("  {l}"),
            Style::default().fg(theme.fg),
        )));
    }
    lines.push(Line::default());
    lines.push(Line::from(vec![
        Span::styled("  [y] ", Style::default().fg(theme.success).add_modifier(Modifier::BOLD)),
        Span::styled("Apply compaction   ", Style::default().fg(theme.fg)),
        Span::styled("[n]/Esc ", Style::default().fg(theme.error).add_modifier(Modifier::BOLD)),
        Span::styled("Cancel (keep full history)", Style::default().fg(theme.fg)),
    ]));

    let block = Block::default()
        .title(Span::styled(
            " Confirm Local Compaction (/compact) ",
            Style::default().fg(theme.warn).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.warn))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);

    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vertical[1])[1]
}

pub fn render_checkpoints_modal(
    frame: &mut Frame,
    area: Rect,
    checkpoints: &[CheckpointSummary],
    selected: usize,
    btype: BorderType,
    theme: &Theme,
) {
    let popup = centered_rect(78, 66, area);
    frame.render_widget(Clear, popup);

    let block = Block::default()
        .title(Span::styled(
            format!(" Edit Checkpoints ({}) · Enter preview rollback · Esc close ", checkpoints.len()),
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));

    if checkpoints.is_empty() {
        let empty = Paragraph::new(vec![
            Line::default(),
            Line::from(Span::styled(
                "  No edit checkpoints saved yet for this workspace.",
                Style::default().fg(theme.muted),
            )),
            Line::from(Span::styled(
                "  Checkpoints are written before every approved MODIFY/CREATE in ~/.local/share/cinder/checkpoints/.",
                Style::default().fg(theme.muted),
            )),
        ])
        .block(block)
        .wrap(Wrap { trim: false });
        frame.render_widget(empty, popup);
        return;
    }

    let items: Vec<ListItem<'static>> = checkpoints
        .iter()
        .map(|cp| {
            let ts = format_timestamp_utc(cp.timestamp);
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!(" {ts} "),
                    Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{} file{} ", cp.file_count, if cp.file_count == 1 { "" } else { "s" }),
                    Style::default().fg(theme.accent_alt),
                ),
                Span::styled(
                    format!("{} ", cp.label),
                    Style::default().fg(theme.fg),
                ),
                Span::styled(
                    format!("[{}]", cp.id),
                    Style::default().fg(theme.muted),
                ),
            ]))
        })
        .collect();

    let mut state = ListState::default();
    state.select(Some(selected.min(checkpoints.len().saturating_sub(1))));
    let list = List::new(items)
        .block(block)
        .highlight_style(
            Style::default()
                .bg(theme.selection_bg)
                .fg(theme.fg)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");
    frame.render_stateful_widget(list, popup, &mut state);
}

#[allow(clippy::too_many_arguments)]
pub fn render_rollback_modal(
    frame: &mut Frame,
    area: Rect,
    checkpoint_id: &str,
    proposals: &[RollbackProposal],
    selected: usize,
    scroll: usize,
    btype: BorderType,
    theme: &Theme,
) {
    let popup = centered_rect(90, 86, area);
    frame.render_widget(Clear, popup);

    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(5), Constraint::Length(3)])
        .split(popup);

    let idx = selected.min(proposals.len().saturating_sub(1));
    let header_block = Block::default()
        .title(Span::styled(
            format!(" Rollback Preview · checkpoint {checkpoint_id} "),
            Style::default().fg(theme.warn).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.warn))
        .style(Style::default().bg(theme.bg));

    let cur = proposals.get(idx);
    let hdr_spans = if let Some(p) = cur {
        let act_col = if p.original_bytes.is_none() { theme.error } else { theme.success };
        let mut s = vec![
            Span::styled(
                format!(" [{}/{}] ", idx + 1, proposals.len()),
                Style::default().fg(theme.muted),
            ),
            Span::styled(
                format!("{} ", p.action),
                Style::default().fg(act_col).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                p.rel_path.clone(),
                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
            ),
        ];
        if p.drifted {
            s.push(Span::styled(
                "  [DRIFTED]",
                Style::default().fg(theme.warn).add_modifier(Modifier::BOLD),
            ));
        }
        if let Some(err) = &p.error {
            s.push(Span::styled(
                format!("  BLOCKED: {err}"),
                Style::default().fg(theme.error).add_modifier(Modifier::BOLD),
            ));
        }
        s
    } else {
        vec![Span::styled(" No rollback entries.", Style::default().fg(theme.muted))]
    };
    frame.render_widget(Paragraph::new(Line::from(hdr_spans)).block(header_block), outer[0]);

    let diff_block = Block::default()
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.code_bg));

    let mut diff_lines: Vec<Line<'static>> = Vec::new();
    if let Some(p) = cur {
        if let Some(note) = &p.note {
            diff_lines.push(Line::from(Span::styled(
                format!("  {note}"),
                Style::default().fg(theme.muted),
            )));
        }
        if let Some(err) = &p.error {
            diff_lines.push(Line::from(Span::styled(
                format!("! {err}"),
                Style::default().fg(theme.error).add_modifier(Modifier::BOLD),
            )));
            diff_lines.push(Line::default());
        }
        for dl in &p.diff_lines {
            let style = match dl.kind {
                DiffLineKind::Header => Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
                DiffLineKind::Add => Style::default().fg(theme.success),
                DiffLineKind::Remove => Style::default().fg(theme.error),
                DiffLineKind::Context => Style::default().fg(theme.fg),
            };
            diff_lines.push(Line::from(Span::styled(dl.text.clone(), style)));
        }
    }
    frame.render_widget(
        Paragraph::new(diff_lines)
            .block(diff_block)
            .scroll((scroll.min(u16::MAX as usize) as u16, 0))
            .wrap(Wrap { trim: false }),
        outer[1],
    );

    let footer_block = Block::default()
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.bg));
    let footer = Line::from(vec![
        Span::styled(" y", Style::default().fg(theme.success).add_modifier(Modifier::BOLD)),
        Span::styled(" apply file  ", Style::default().fg(theme.fg)),
        Span::styled("a", Style::default().fg(theme.accent_alt).add_modifier(Modifier::BOLD)),
        Span::styled(" apply all valid  ", Style::default().fg(theme.fg)),
        Span::styled("n", Style::default().fg(theme.error).add_modifier(Modifier::BOLD)),
        Span::styled(" skip  ", Style::default().fg(theme.fg)),
        Span::styled("←/→", Style::default().fg(theme.accent).add_modifier(Modifier::BOLD)),
        Span::styled(" switch  ", Style::default().fg(theme.fg)),
        Span::styled("↑/↓", Style::default().fg(theme.accent).add_modifier(Modifier::BOLD)),
        Span::styled(" scroll  ", Style::default().fg(theme.fg)),
        Span::styled("Esc", Style::default().fg(theme.muted).add_modifier(Modifier::BOLD)),
        Span::styled(" cancel", Style::default().fg(theme.muted)),
    ]);
    frame.render_widget(Paragraph::new(footer).block(footer_block), outer[2]);
}

pub fn render_confirm_memory_init_modal(frame: &mut Frame, area: Rect, btype: BorderType, theme: &Theme) {
    let popup = centered_rect(66, 32, area);
    frame.render_widget(Clear, popup);

    let lines = vec![
        Line::default(),
        Line::from(Span::styled(
            format!("  Create {PROJECT_MEMORY_REL_PATH} inside the jailed workspace?"),
            Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
        )),
        Line::default(),
        Line::from(Span::styled(
            "  Uses exclusive create_new(true) / O_CREAT|O_EXCL|O_NOFOLLOW.",
            Style::default().fg(theme.muted),
        )),
        Line::from(Span::styled(
            "  Existing files are never overwritten. Loaded via secret guard + byte cap.",
            Style::default().fg(theme.muted),
        )),
        Line::default(),
        Line::from(vec![
            Span::styled("  y", Style::default().fg(theme.success).add_modifier(Modifier::BOLD)),
            Span::styled(" create template    ", Style::default().fg(theme.fg)),
            Span::styled("n / Esc", Style::default().fg(theme.error).add_modifier(Modifier::BOLD)),
            Span::styled(" cancel", Style::default().fg(theme.fg)),
        ]),
    ];

    let block = Block::default()
        .title(Span::styled(
            " Confirm /memory init ",
            Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg));

    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
}

#[allow(clippy::too_many_arguments)]
pub fn render_suggest_files_modal(
    frame: &mut Frame,
    area: Rect,
    query: &str,
    items: &[SuggestedFile],
    selected_flags: &[bool],
    cursor: usize,
    remaining_ctx_tokens: usize,
    btype: BorderType,
    theme: &Theme,
) {
    let popup = centered_rect(86, 72, area);
    frame.render_widget(Clear, popup);

    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(5), Constraint::Length(3)])
        .split(popup);

    let selected_tokens: usize = items
        .iter()
        .zip(selected_flags.iter())
        .filter(|(_, flag)| **flag)
        .map(|(it, _)| it.approx_tokens)
        .sum();
    let after_budget = remaining_ctx_tokens.saturating_sub(selected_tokens);
    let over_budget = selected_tokens > remaining_ctx_tokens;

    let hdr = Block::default()
        .title(Span::styled(
            format!(" Smart Context Suggestions (@auto) · {} match{} ", items.len(), if items.len() == 1 { "" } else { "es" }),
            Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg));

    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" Query: ", Style::default().fg(theme.muted)),
            Span::styled(query.to_string(), Style::default().fg(theme.fg).add_modifier(Modifier::BOLD)),
            Span::styled("  │  Selected: ", Style::default().fg(theme.muted)),
            Span::styled(
                format!("~{selected_tokens} tok"),
                Style::default()
                    .fg(if over_budget { theme.error } else { theme.accent_alt })
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("  │  Remaining ctx: ", Style::default().fg(theme.muted)),
            Span::styled(
                if over_budget {
                    format!("OVER by {} tok", selected_tokens - remaining_ctx_tokens)
                } else {
                    format!("~{after_budget} tok left")
                },
                Style::default().fg(if over_budget { theme.error } else { theme.success }),
            ),
        ]))
        .block(hdr),
        outer[0],
    );

    let list_block = Block::default()
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.bg));

    if items.is_empty() {
        frame.render_widget(
            Paragraph::new("  No matching readable non-secret workspace files found.")
                .style(Style::default().fg(theme.muted))
                .block(list_block),
            outer[1],
        );
    } else {
        let rows: Vec<ListItem<'static>> = items
            .iter()
            .enumerate()
            .map(|(i, it)| {
                let checked = selected_flags.get(i).copied().unwrap_or(false);
                let mark = if checked { "[x]" } else { "[ ]" };
                let mut spans = vec![
                    Span::styled(
                        format!(" {mark} "),
                        Style::default()
                            .fg(if checked { theme.success } else { theme.muted })
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{:<38} ", it.rel_path),
                        Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("score:{:<3} ", it.score),
                        Style::default().fg(theme.accent),
                    ),
                    Span::styled(
                        format!("~{} tok ", it.approx_tokens),
                        Style::default().fg(theme.accent_alt),
                    ),
                    Span::styled(
                        format!(
                            "{} ",
                            if it.size_bytes >= 1024 {
                                format!("{:.1}K", it.size_bytes as f64 / 1024.0)
                            } else {
                                format!("{}B", it.size_bytes)
                            }
                        ),
                        Style::default().fg(theme.muted),
                    ),
                    Span::styled(
                        format!("({})", it.reason),
                        Style::default().fg(theme.muted),
                    ),
                ];
                if it.has_secrets {
                    spans.push(Span::styled(
                        " [secret!]",
                        Style::default().fg(theme.warn).add_modifier(Modifier::BOLD),
                    ));
                }
                ListItem::new(Line::from(spans))
            })
            .collect();
        let mut state = ListState::default();
        state.select(Some(cursor.min(items.len().saturating_sub(1))));
        let list = List::new(rows)
            .block(list_block)
            .highlight_style(Style::default().bg(theme.selection_bg).fg(theme.fg))
            .highlight_symbol("▸ ");
        frame.render_stateful_widget(list, outer[1], &mut state);
    }

    let foot = Block::default()
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border))
        .style(Style::default().bg(theme.bg));
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" Space", Style::default().fg(theme.accent).add_modifier(Modifier::BOLD)),
            Span::styled(" toggle  ", Style::default().fg(theme.fg)),
            Span::styled("a", Style::default().fg(theme.accent_alt).add_modifier(Modifier::BOLD)),
            Span::styled(" toggle all fitting  ", Style::default().fg(theme.fg)),
            Span::styled("Enter", Style::default().fg(theme.success).add_modifier(Modifier::BOLD)),
            Span::styled(" attach selected  ", Style::default().fg(theme.fg)),
            Span::styled("Esc", Style::default().fg(theme.muted).add_modifier(Modifier::BOLD)),
            Span::styled(" cancel", Style::default().fg(theme.muted)),
        ]))
        .block(foot),
        outer[2],
    );
}

pub fn render_doctor_modal(
    frame: &mut Frame,
    area: Rect,
    report: &DoctorReport,
    btype: BorderType,
    theme: &Theme,
) {
    let popup = centered_rect(84, 74, area);
    frame.render_widget(Clear, popup);

    let mut lines: Vec<Line<'static>> = vec![
        Line::from(Span::styled(
            format!("  Read-only diagnostics generated at {}", report.timestamp),
            Style::default().fg(theme.muted),
        )),
        Line::default(),
    ];

    for check in &report.checks {
        let (badge, color) = match check.status.as_str() {
            "OK" => ("OK  ", theme.success),
            "WARN" => ("WARN", theme.warn),
            "FAIL" => ("FAIL", theme.error),
            _ => ("INFO", theme.accent),
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!("  [{badge}] "),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{:<24} ", check.label),
                Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
            ),
            Span::styled(check.detail.clone(), Style::default().fg(theme.fg)),
        ]));
    }

    lines.push(Line::default());
    lines.push(Line::from(Span::styled(
        "  r re-run diagnostics · Esc close",
        Style::default().fg(theme.muted),
    )));

    let block = Block::default()
        .title(Span::styled(
            " /doctor — Local Diagnostics ",
            Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg));

    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
}

pub fn render_bench_modal(
    frame: &mut Frame,
    area: Rect,
    state: &BenchState,
    btype: BorderType,
    theme: &Theme,
) {
    let popup = centered_rect(92, 68, area);
    frame.render_widget(Clear, popup);

    let mut lines: Vec<Line<'static>> = Vec::new();
    let status_text = if state.running {
        format!(
            "  Running [{}/{}]: {} (Esc cancels)",
            state.current_index + 1,
            state.models.len(),
            state.current_model
        )
    } else if state.cancelled {
        "  Benchmark cancelled by user. Partial results preserved below. (Esc closes)".to_string()
    } else {
        "  Benchmark complete via native Ollama POST /api/generate. (Esc closes)".to_string()
    };
    lines.push(Line::from(Span::styled(
        status_text,
        Style::default()
            .fg(if state.running {
                theme.accent
            } else if state.cancelled {
                theme.warn
            } else {
                theme.success
            })
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::default());
    lines.push(Line::from(Span::styled(
        format!(
            "  {:<26} {:>9} {:>9} {:>11} {:>11} {:<20}",
            "Model", "Load ms", "TTFT ms", "Prompt t/s", "Gen t/s", "VRAM/RAM"
        ),
        Style::default().fg(theme.accent_alt).add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        "  ─────────────────────────────────────────────────────────────────────────────────────────",
        Style::default().fg(theme.border),
    )));

    for r in &state.results {
        if let Some(err) = &r.error {
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  {:<26} ", r.model.chars().take(26).collect::<String>()),
                    Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("ERR: {err}"), Style::default().fg(theme.error)),
            ]));
        } else {
            let mem = if r.total_bytes > 0 {
                let tag = if r.is_split { "split" } else { "GPU" };
                format!(
                    "{}/{} {}% {tag}",
                    format_bytes(r.vram_bytes),
                    format_bytes(r.total_bytes),
                    r.gpu_pct
                )
            } else {
                "—".to_string()
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("  {:<26} ", r.model.chars().take(26).collect::<String>()),
                    Style::default().fg(theme.fg).add_modifier(Modifier::BOLD),
                ),
                Span::styled(format!("{:>9.0} ", r.load_ms), Style::default().fg(theme.fg)),
                Span::styled(format!("{:>9.0} ", r.ttft_ms), Style::default().fg(theme.accent)),
                Span::styled(format!("{:>11.1} ", r.prompt_tps), Style::default().fg(theme.fg)),
                Span::styled(
                    format!("{:>11.1} ", r.gen_tps),
                    Style::default().fg(theme.success).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    mem,
                    Style::default().fg(if r.is_split { theme.warn } else { theme.success }),
                ),
            ]));
        }
    }

    if state.results.is_empty() && state.running {
        lines.push(Line::from(Span::styled(
            "  Waiting for first model response...",
            Style::default().fg(theme.muted),
        )));
    }

    let block = Block::default()
        .title(Span::styled(
            " /bench — Local Ollama Speed & VRAM Comparison ",
            Style::default().fg(theme.accent).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(btype)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg));

    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), popup);
}
