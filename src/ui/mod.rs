pub mod markdown;
pub mod modals;
pub mod status_bar;
pub mod thinking;

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::app::{ActiveModal, App, ChatEntry, EntryRole, FocusPane, HistorySubMode};
use crate::edits::WorkMode;
use crate::runner::{format_bytes, PullProgress};
use crate::ui::markdown::wrap_plain_text;
use crate::ui::modals::{
    render_bench_modal, render_checkpoints_modal, render_code_picker_modal,
    render_command_palette_modal, render_compact_confirm_modal, render_confirm_memory_init_modal,
    render_context_budget_modal, render_delete_model_confirm, render_diff_preview_modal,
    render_doctor_modal, render_git_status_modal, render_grep_modal, render_help_modal,
    render_history_modal, render_model_picker, render_model_show_modal, render_rollback_modal,
    render_runner_switcher_modal, render_secret_confirm_modal, render_suggest_files_modal,
    HistoryModalMode,
};
use crate::ui::status_bar::{render_status_bar, StatusBarData};
use crate::ui::thinking::render_thinking_block;
use crate::workspace::GitStatus;

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Minimum composer box height including its top/bottom borders.
const COMPOSER_MIN_HEIGHT: u16 = 3;
/// Maximum composer box height including borders (leaves 6 text rows).
const COMPOSER_MAX_HEIGHT: u16 = 8;

pub fn render(frame: &mut Frame, app: &mut App) {
    let area = frame.area();
    let theme = app.theme.clone();

    if !theme.transparent {
        let bg = Block::default().style(Style::default().bg(theme.bg));
        frame.render_widget(bg, area);
    }

    let show_remote_warn = !app.config.is_active_host_local();
    let show_banner = app.banner.is_some();
    let show_pull = app.pull_state.is_some();
    let show_ctx_strip = !app.attached_files.is_empty()
        || !app.pending_proposals.is_empty()
        || !app.undo_stack.is_empty()
        || matches!(app.mode, WorkMode::Edit);

    // Height must account for soft-wrapped visual rows, not just explicit '\n'.
    let composer_h = composer_desired_height(&app.input, app.input.cursor(), area.width);

    let mut constraints = vec![Constraint::Length(1)];
    if show_remote_warn {
        constraints.push(Constraint::Length(1));
    }
    if show_banner {
        constraints.push(Constraint::Length(1));
    }
    if show_pull {
        constraints.push(Constraint::Length(1));
    }
    constraints.push(Constraint::Min(5));
    if show_ctx_strip {
        constraints.push(Constraint::Length(1));
    }
    constraints.push(Constraint::Length(composer_h));
    constraints.push(Constraint::Length(1));

    let layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);

    let mut idx = 0usize;
    render_header(frame, layout[idx], app);
    idx += 1;

    if show_remote_warn {
        let warn = Paragraph::new(Line::from(vec![
            Span::styled(
                " ⚠ NON-LOCAL HOST: ",
                Style::default()
                    .fg(theme.bg)
                    .bg(theme.warn)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    " {} — Cinder defaults to 127.0.0.1 for local-only privacy.",
                    app.config.active_url()
                ),
                Style::default().fg(theme.warn).bg(theme.bg),
            ),
        ]));
        frame.render_widget(warn, layout[idx]);
        idx += 1;
    }

    if let Some((is_err, text)) = &app.banner {
        let fg = if *is_err { theme.error } else { theme.success };
        let banner = Paragraph::new(Line::from(vec![
            Span::styled(
                if *is_err { " ! " } else { " ✓ " },
                Style::default().fg(fg).add_modifier(Modifier::BOLD),
            ),
            Span::styled(text.clone(), Style::default().fg(fg)),
        ]))
        .style(Style::default().bg(theme.selection_bg));
        frame.render_widget(banner, layout[idx]);
        idx += 1;
    }

    if let Some(pull) = &app.pull_state {
        render_pull_bar(frame, layout[idx], pull, app.tick, &theme);
        idx += 1;
    }

    let body_area = layout[idx];
    idx += 1;

    // Collapsible workspace sidebar (Ctrl+B)
    if app.show_sidebar && body_area.width >= 54 {
        let side_w = (body_area.width / 4).clamp(24, 34);
        let split = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(side_w), Constraint::Min(28)])
            .split(body_area);
        app.sidebar_rect = Some(split[0]);
        app.chat_rect = Some(split[1]);
        render_workspace_sidebar(frame, split[0], app);
        render_chat_viewport(frame, split[1], app);
    } else {
        app.sidebar_rect = None;
        app.chat_rect = Some(body_area);
        render_chat_viewport(frame, body_area, app);
    }

    if show_ctx_strip {
        render_context_strip(frame, layout[idx], app);
        idx += 1;
    }

    let composer_area = layout[idx];
    app.composer_rect = Some(composer_area);
    idx += 1;
    let status_area = layout[idx];

    render_composer(frame, composer_area, app);

    // Floating @file fuzzy autocomplete directly above composer
    if !app.at_matches.is_empty() && matches!(app.modal, ActiveModal::None) {
        render_at_autocomplete(frame, composer_area, app);
    }

    let active_ps = app.running_models.iter().find(|r| r.name == app.active_model);
    let tok_s = if app.is_generating {
        app.live_tok_per_sec()
    } else {
        app.last_stats
            .as_ref()
            .map(|s| s.eval_tok_per_sec())
            .unwrap_or(0.0)
    };
    let prompt_tokens = app
        .last_stats
        .as_ref()
        .map(|s| s.prompt_eval_count + s.eval_count)
        .unwrap_or(0);

    render_status_bar(
        frame,
        status_area,
        StatusBarData {
            runner_name: app.runner.name(),
            runner_online: app.runner_online,
            focus_chat: matches!(app.focus, FocusPane::Chat),
            model: &app.active_model,
            active_profile: app.active_profile_name.as_deref(),
            mode: app.mode,
            attached_count: app.attached_files.len(),
            attached_tokens: app.attached_tokens(),
            stale_count: app.stale_files.len(),
            exact_tokens: app.exact_tokens_active,
            incognito: app.incognito,
            host_is_local: app.config.is_active_host_local(),
            tok_per_sec: tok_s,
            prompt_tokens,
            num_ctx: app.config.num_ctx,
            think_enabled: app.config.think_enabled,
            running: active_ps,
            streaming: app.is_generating,
            memory_active: app.project_memory.loaded,
            memory_redacted: app.project_memory.redacted_count > 0,
        },
        &theme,
    );

    let btype = app.config.border_type();
    match &app.modal {
        ActiveModal::None => {}
        ActiveModal::Help => render_help_modal(frame, area, &theme),
        ActiveModal::CommandPalette => {
            let items = app.filtered_palette_items();
            render_command_palette_modal(
                frame,
                area,
                &app.palette_query,
                &items,
                app.palette_index,
                btype,
                &theme,
            );
        }
        ActiveModal::RunnerSwitcher => {
            render_runner_switcher_modal(
                frame,
                area,
                app.runner.name(),
                &app.config.ollama_url,
                &app.config.llamacpp_url,
                app.runner_switch_index,
                btype,
                &theme,
            );
        }
        ActiveModal::ModelPicker => {
            let filtered = app.filtered_models();
            render_model_picker(
                frame,
                area,
                &app.picker_query,
                &filtered,
                &app.active_model,
                app.picker_index,
                &theme,
            );
        }
        ActiveModal::History => {
            let filtered = app.filtered_threads();
            let mode = match &app.history_submode {
                HistorySubMode::Browse => HistoryModalMode::Browse,
                HistorySubMode::Rename(buf) => HistoryModalMode::Rename(buf.as_str()),
                HistorySubMode::EditTags(buf) => HistoryModalMode::EditTags(buf.as_str()),
                HistorySubMode::ConfirmDelete(title) => HistoryModalMode::ConfirmDelete(title.as_str()),
                HistorySubMode::ConfirmBulkDelete(n) => HistoryModalMode::ConfirmBulkDelete(*n),
            };
            render_history_modal(
                frame,
                area,
                &app.history_query,
                &filtered,
                app.active_thread_id,
                app.history_index,
                app.history_filter_pinned,
                mode,
                &theme,
            );
        }
        ActiveModal::CodePicker => {
            render_code_picker_modal(
                frame,
                area,
                &app.code_blocks,
                app.code_picker_index,
                app.code_save_input.as_deref(),
                &theme,
            );
        }
        ActiveModal::DiffPreview => {
            render_diff_preview_modal(
                frame,
                area,
                &app.pending_proposals,
                app.diff_index,
                app.diff_scroll,
                &theme,
            );
        }
        ActiveModal::GrepResults => {
            render_grep_modal(
                frame,
                area,
                &app.grep_query,
                &app.grep_hits,
                app.grep_index,
                &theme,
            );
        }
        ActiveModal::ContextBudget => {
            let budget = app.context_budget();
            render_context_budget_modal(
                frame,
                area,
                &budget,
                app.active_profile_name.as_deref(),
                &theme,
            );
        }
        ActiveModal::GitStatus(summary) => {
            render_git_status_modal(frame, area, summary, &theme);
        }
        ActiveModal::ConfirmSecretAttach => {
            if let Some(pending) = &app.pending_secret_attach {
                render_secret_confirm_modal(frame, area, pending, &theme);
            }
        }
        ActiveModal::ConfirmCompact => {
            if let Some(pending) = &app.pending_compact {
                render_compact_confirm_modal(frame, area, pending, &theme);
            }
        }
        ActiveModal::ConfirmDeleteModel(name) => {
            render_delete_model_confirm(frame, area, name, &theme);
        }
        ActiveModal::ModelDetails(details) => {
            render_model_show_modal(frame, area, details, &theme);
        }
        ActiveModal::Checkpoints => {
            render_checkpoints_modal(
                frame,
                area,
                &app.checkpoints,
                app.checkpoints_index,
                btype,
                &theme,
            );
        }
        ActiveModal::RollbackPreview => {
            let cp_id = app.active_rollback_cp_id.as_deref().unwrap_or("");
            render_rollback_modal(
                frame,
                area,
                cp_id,
                &app.rollback_proposals,
                app.rollback_index,
                app.rollback_scroll,
                btype,
                &theme,
            );
        }
        ActiveModal::ConfirmMemoryInit => {
            render_confirm_memory_init_modal(frame, area, btype, &theme);
        }
        ActiveModal::SuggestFiles => {
            let budget = app.context_budget();
            let used = budget.total_tokens;
            let remaining = (budget.num_ctx as usize).saturating_sub(used);
            render_suggest_files_modal(
                frame,
                area,
                &app.suggest_query,
                &app.suggest_items,
                &app.suggest_selected,
                app.suggest_index,
                remaining,
                btype,
                &theme,
            );
        }
        ActiveModal::Doctor(report) => {
            render_doctor_modal(frame, area, report, btype, &theme);
        }
        ActiveModal::Bench => {
            if let Some(state) = &app.bench_state {
                render_bench_modal(frame, area, state, btype, &theme);
            }
        }
    }
}

fn render_workspace_sidebar(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let title = format!(" {} (Ctrl+B) ", app.workspace.root_name());
    let block = Block::default()
        .title(Span::styled(
            title,
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_type(app.config.border_type())
        .border_style(Style::default().fg(theme.border))
        .style(if theme.transparent {
            Style::default()
        } else {
            Style::default().bg(theme.code_bg)
        });
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let max_rows = inner.height as usize;
    let lines: Vec<Line<'static>> = app
        .sidebar_tree
        .iter()
        .take(max_rows)
        .map(|entry| {
            let indent = " ".repeat(entry.depth.min(6) * 2);
            let is_attached = app
                .attached_files
                .iter()
                .any(|f| f.rel_path == entry.rel_path);
            let mark = if is_attached {
                Span::styled("● ", Style::default().fg(theme.accent_alt))
            } else if entry.is_dir {
                Span::styled("▸ ", Style::default().fg(theme.accent))
            } else {
                Span::styled("  ", Style::default())
            };
            let name = if entry.is_dir {
                format!("{}/", entry.display_name)
            } else {
                entry.display_name.clone()
            };
            let style = if is_attached {
                Style::default()
                    .fg(theme.accent_alt)
                    .add_modifier(Modifier::BOLD)
            } else if entry.is_dir {
                Style::default().fg(theme.fg)
            } else {
                Style::default().fg(theme.muted)
            };
            Line::from(vec![Span::raw(indent), mark, Span::styled(name, style)])
        })
        .collect();

    frame.render_widget(Paragraph::new(lines), inner);
}

fn render_context_strip(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let mut spans = vec![Span::styled(" ", Style::default())];

    if matches!(app.mode, WorkMode::Edit) {
        let git_badge = match app.git_status {
            GitStatus::Clean => Span::styled(
                "git:clean",
                Style::default().fg(theme.success),
            ),
            GitStatus::Dirty(n) => Span::styled(
                format!("git:{n} uncommitted"),
                Style::default()
                    .fg(theme.warn)
                    .add_modifier(Modifier::BOLD),
            ),
            GitStatus::NotARepo => Span::styled(
                "no git repo (undo in-memory)",
                Style::default().fg(theme.warn),
            ),
        };
        spans.push(Span::styled(
            "EDIT ",
            Style::default()
                .fg(theme.bg)
                .bg(theme.warn)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
        spans.push(git_badge);
        spans.push(Span::styled(" · ", Style::default().fg(theme.border)));
    }

    if !app.attached_files.is_empty() {
        let names: Vec<String> = app
            .attached_files
            .iter()
            .take(3)
            .map(|f| f.rel_path.clone())
            .collect();
        let extra = if app.attached_files.len() > 3 {
            format!(" +{}", app.attached_files.len() - 3)
        } else {
            String::new()
        };
        spans.push(Span::styled(
            format!(
                "ctx: {}{} (~{} tok) · ",
                names.join(", "),
                extra,
                app.attached_tokens()
            ),
            Style::default().fg(theme.accent_alt),
        ));
        if !app.stale_files.is_empty() {
            spans.push(Span::styled(
                format!("stale:{} (/refresh) · ", app.stale_files.len()),
                Style::default()
                    .fg(theme.warn)
                    .add_modifier(Modifier::BOLD),
            ));
        }
    }

    if !app.pending_proposals.is_empty() {
        spans.push(Span::styled(
            format!(
                " {} pending edit(s) — Ctrl+D review ",
                app.pending_proposals.len()
            ),
            Style::default()
                .fg(theme.bg)
                .bg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }

    if !app.undo_stack.is_empty() {
        spans.push(Span::styled(
            format!("undo:{} (/undo)", app.undo_stack.len()),
            Style::default().fg(theme.muted),
        ));
    }

    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(theme.selection_bg)),
        area,
    );
}

fn render_at_autocomplete(frame: &mut Frame, composer_area: Rect, app: &App) {
    let theme = &app.theme;
    let count = app.at_matches.len().min(6) as u16;
    if count == 0 || composer_area.y < count + 2 {
        return;
    }
    let h = count + 2;
    let popup = Rect {
        x: composer_area.x + 1,
        y: composer_area.y - h,
        width: composer_area.width.saturating_sub(2).min(64),
        height: h,
    };
    frame.render_widget(Clear, popup);

    let block = Block::default()
        .title(Span::styled(
            " @file autocomplete · Tab insert ",
            Style::default().fg(theme.accent),
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme.border_active))
        .style(Style::default().bg(theme.bg).fg(theme.fg));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let lines: Vec<Line<'static>> = app
        .at_matches
        .iter()
        .take(6)
        .enumerate()
        .map(|(i, path)| {
            let active = i == app.at_index;
            Line::from(Span::styled(
                format!(" {} {path}", if active { "▸" } else { " " }),
                if active {
                    Style::default()
                        .fg(theme.accent)
                        .bg(theme.selection_bg)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(theme.fg)
                },
            ))
        })
        .collect();
    frame.render_widget(Paragraph::new(lines), inner);
}

fn render_pull_bar(
    frame: &mut Frame,
    area: Rect,
    pull: &PullProgress,
    tick: usize,
    theme: &crate::theme::Theme,
) {
    let pct = if pull.total > 0 {
        ((pull.completed as f64 / pull.total as f64) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let bar_w = 18usize;
    let filled = ((pct / 100.0) * bar_w as f64).round() as usize;
    let bar = format!(
        "{}{}",
        "█".repeat(filled),
        "░".repeat(bar_w.saturating_sub(filled))
    );
    let size_text = if pull.total > 0 {
        format!(
            " {}/{} ({:.0}%)",
            format_bytes(pull.completed),
            format_bytes(pull.total),
            pct
        )
    } else {
        String::new()
    };

    let line = Line::from(vec![
        Span::styled(
            format!(" {} pulling {} ", SPINNER[tick % SPINNER.len()], pull.model),
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(bar, Style::default().fg(theme.accent_alt)),
        Span::styled(size_text, Style::default().fg(theme.fg)),
        Span::styled(
            format!(" · {} · Esc cancel", pull.status),
            Style::default().fg(theme.muted),
        ),
    ]);
    frame.render_widget(
        Paragraph::new(line).style(Style::default().bg(theme.code_bg)),
        area,
    );
}

fn render_header(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let spin = if app.waiting_first_token {
        format!("{} waiting ", SPINNER[app.tick % SPINNER.len()])
    } else if app.is_generating {
        format!("{} streaming ", SPINNER[app.tick % SPINNER.len()])
    } else {
        String::new()
    };

    let follow_hint = if !app.auto_follow {
        " · ↓ paused (End)"
    } else {
        ""
    };

    let title_part = if app.thread_title.is_empty() {
        let root = app.workspace.root_name();
        if root.eq_ignore_ascii_case("cinder") {
            String::new()
        } else {
            root
        }
    } else {
        app.thread_title.chars().take(26).collect()
    };

    let meta = if title_part.is_empty() {
        format!("· {} · {}", app.config.active_url(), theme.name)
    } else {
        format!("· {title_part} · {} · {}", app.config.active_url(), theme.name)
    };

    let incog_badge = if app.incognito { " [INCOGNITO]" } else { "" };
    let left = Line::from(vec![
        Span::styled(
            " cinder v1.1.0 ",
            Style::default()
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(meta, Style::default().fg(theme.muted)),
        Span::styled(
            incog_badge,
            Style::default()
                .fg(theme.warn)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            follow_hint,
            Style::default()
                .fg(theme.warn)
                .add_modifier(Modifier::BOLD),
        ),
    ]);

    let right_text = format!("{spin}Ctrl+K palette · Ctrl+R runner · ? help ");
    let right_w = right_text.width() as u16;

    let parts = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(10), Constraint::Length(right_w.min(area.width))])
        .split(area);

    frame.render_widget(Paragraph::new(left), parts[0]);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            right_text,
            Style::default().fg(if app.is_generating {
                theme.accent
            } else {
                theme.muted
            }),
        ))),
        parts[1],
    );
}

fn render_chat_viewport(frame: &mut Frame, area: Rect, app: &mut App) {
    let theme = &app.theme;
    let chat_focused = matches!(app.focus, FocusPane::Chat) && matches!(app.modal, ActiveModal::None);
    let block = Block::default()
        .title(if chat_focused {
            Span::styled(
                " Chat (vim: j/k gg/G d/u t i) ",
                Style::default()
                    .fg(theme.success)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::raw("")
        })
        .borders(Borders::ALL)
        .border_type(app.config.border_type())
        .border_style(Style::default().fg(if chat_focused {
            theme.border_active
        } else {
            theme.border
        }))
        .style(if theme.transparent {
            Style::default()
        } else {
            Style::default().bg(theme.bg)
        });
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let width = inner.width as usize;
    let height = inner.height as usize;

    let lines = build_chat_lines(app, width);
    let total_lines = lines.len();
    let max_scroll = total_lines.saturating_sub(height);
    app.last_max_scroll = max_scroll;
    app.last_viewport_height = height;

    if app.auto_follow || app.scroll_offset > max_scroll {
        app.scroll_offset = max_scroll;
    }

    let para = Paragraph::new(lines)
        .scroll((app.scroll_offset.min(u16::MAX as usize) as u16, 0))
        .wrap(Wrap { trim: false });
    frame.render_widget(para, inner);
}

fn build_chat_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let theme = &app.theme;
    if app.messages.is_empty() {
        return vec![
            Line::default(),
            Line::from(Span::styled(
                "  Welcome to cinder v1.1.0 — local-only terminal AI cockpit",
                Style::default()
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::default(),
            Line::from(Span::styled(
                format!(
                    "  Workspace jailed to: {}",
                    app.workspace.root().display()
                ),
                Style::default().fg(theme.muted),
            )),
            Line::from(Span::styled(
                "  /mode edit · /checkpoints · /memory · /suggest-files (@auto) · /doctor · /bench",
                Style::default().fg(theme.muted),
            )),
            Line::from(Span::styled(
                "  Zero OpenAI · Zero cloud · Zero silent writes (every edit requires y/n).",
                Style::default().fg(theme.muted),
            )),
        ];
    }

    let mut out = Vec::new();
    let last_idx = app.messages.len().saturating_sub(1);

    for (idx, msg) in app.messages.iter().enumerate() {
        render_entry(
            msg,
            idx == last_idx && app.is_generating,
            app.waiting_first_token && idx == last_idx,
            app.tick,
            width,
            app,
            &mut out,
        );
        out.push(Line::default());
    }

    out
}

fn render_entry(
    entry: &ChatEntry,
    is_streaming_last: bool,
    waiting_first: bool,
    tick: usize,
    width: usize,
    app: &App,
    out: &mut Vec<Line<'static>>,
) {
    let theme = &app.theme;
    let content_w = width.saturating_sub(2).max(16);

    match entry.role {
        EntryRole::User => {
            out.push(Line::from(Span::styled(
                "you",
                Style::default()
                    .fg(theme.user_fg)
                    .add_modifier(Modifier::BOLD),
            )));
            for wrapped in wrap_plain_text(&entry.content, content_w) {
                out.push(Line::from(vec![
                    Span::styled("  ", Style::default()),
                    Span::styled(wrapped, Style::default().fg(theme.fg)),
                ]));
            }
        }
        EntryRole::Assistant => {
            let model_tag = entry.model.as_deref().unwrap_or("assistant");
            let mut head = vec![Span::styled(
                model_tag.to_string(),
                Style::default()
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD),
            )];
            if let Some(stats) = &entry.stats {
                if stats.eval_count > 0 {
                    head.push(Span::styled(
                        format!(
                            " · {} tok · {:.1} tok/s",
                            stats.eval_count,
                            stats.eval_tok_per_sec()
                        ),
                        Style::default().fg(theme.muted),
                    ));
                }
            }
            out.push(Line::from(head));

            if !entry.thinking.is_empty()
                || (is_streaming_last && waiting_first && app.config.think_enabled)
            {
                let drawer = render_thinking_block(
                    &entry.thinking,
                    entry.thinking_expanded,
                    is_streaming_last && entry.content.is_empty(),
                    entry.thinking_elapsed_ms,
                    content_w,
                    theme,
                );
                out.extend(drawer);
            }

            if waiting_first && entry.content.is_empty() && entry.thinking.is_empty() {
                out.push(Line::from(Span::styled(
                    format!("  {} waiting for first token…", SPINNER[tick % SPINNER.len()]),
                    Style::default()
                        .fg(theme.muted)
                        .add_modifier(Modifier::ITALIC),
                )));
            } else if !entry.content.is_empty() {
                let rendered = app.markdown.render(&entry.content, content_w, theme);
                out.extend(rendered);
            }
        }
        EntryRole::System => {
            for wrapped in wrap_plain_text(&entry.content, content_w) {
                out.push(Line::from(Span::styled(
                    format!("· {wrapped}"),
                    Style::default()
                        .fg(theme.muted)
                        .add_modifier(Modifier::ITALIC),
                )));
            }
        }
    }
}

/// Soft-wrapped composer rows plus the exact caret position in visual cells.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ComposerLayout {
    /// Visual rows after wrapping. Explicit `\n` characters start a new row.
    rows: Vec<String>,
    /// Byte range of the input shown on each row, excluding any `\n`.
    spans: Vec<(usize, usize)>,
    /// Absolute row (0-based, across all wrapped rows) holding the caret.
    caret_row: usize,
    /// Display column (0-based) of the caret within [`Self::caret_row`].
    caret_col: usize,
}

/// Tabs are drawn as spaces because terminals give them no fixed width.
const COMPOSER_TAB: &str = "    ";

fn composer_char_width(ch: char) -> usize {
    if ch == '\t' {
        COMPOSER_TAB.len()
    } else {
        ch.width().unwrap_or(0)
    }
}

impl ComposerLayout {
    /// Wraps `input` so every returned row fits within `width` terminal cells.
    ///
    /// Wrapping is character based, which keeps the mapping between the input
    /// string and visual cells exact for multi-line text, wide CJK glyphs and
    /// zero-width combining marks. `cursor` is a byte offset into `input`. At the
    /// end of the input the caret needs its own cell; when the last text row is
    /// already full it is placed on its own row instead of overflowing the box.
    fn new(input: &str, cursor: usize, width: usize) -> Self {
        let width = width.max(1);
        let mut rows: Vec<String> = Vec::new();
        let mut spans: Vec<(usize, usize)> = Vec::new();

        let mut start = 0usize;
        for explicit_line in input.split('\n') {
            let line_start = start;
            let mut row = String::new();
            let mut row_width = 0usize;
            for (idx, ch) in explicit_line.char_indices() {
                let ch_width = composer_char_width(ch);
                if row_width > 0 && row_width.saturating_add(ch_width) > width {
                    rows.push(std::mem::take(&mut row));
                    spans.push((start, line_start + idx));
                    start = line_start + idx;
                    row_width = 0;
                }
                if ch == '\t' {
                    row.push_str(COMPOSER_TAB);
                } else {
                    row.push(ch);
                }
                row_width = row_width.saturating_add(ch_width);
            }
            // Pushing unconditionally preserves blank lines and a trailing
            // empty line produced by a final '\n'.
            let line_end = line_start + explicit_line.len();
            rows.push(row);
            spans.push((start, line_end));
            start = line_end + 1;
        }

        // At a soft wrap the caret belongs to the start of the following row.
        let mut caret_row = spans.partition_point(|(s, _)| *s <= cursor).saturating_sub(1);
        let mut caret_col: usize = input[spans[caret_row].0..cursor]
            .chars()
            .map(composer_char_width)
            .sum();
        if caret_col >= width {
            if cursor == input.len() {
                rows.push(String::new());
                spans.push((cursor, cursor));
                caret_row += 1;
                caret_col = 0;
            } else {
                caret_col = width - 1;
            }
        }

        Self {
            rows,
            spans,
            caret_row,
            caret_col,
        }
    }

    /// Byte offset of the character nearest to `col` on `row`.
    fn offset_at(&self, input: &str, row: usize, col: usize) -> usize {
        let (start, end) = self.spans[row];
        let soft_wrapped = self.spans.get(row + 1).is_some_and(|next| next.0 == end);
        let mut offset = start;
        let mut used = 0usize;
        for ch in input[start..end].chars() {
            let next = offset + ch.len_utf8();
            used += composer_char_width(ch);
            // The end of a soft-wrapped row is shown on the next row, so stop before it.
            if used > col || (soft_wrapped && next == end) {
                break;
            }
            offset = next;
        }
        offset
    }

    /// Outer box height (including both borders) needed for every row.
    fn desired_height(&self) -> u16 {
        (self.rows.len().min(COMPOSER_MAX_HEIGHT as usize) as u16 + 2)
            .clamp(COMPOSER_MIN_HEIGHT, COMPOSER_MAX_HEIGHT)
    }

    /// First absolute row shown in a viewport of `inner_height` text rows.
    ///
    /// Shows the bottom of the text unless the caret is further up.
    fn scroll_top(&self, inner_height: usize) -> usize {
        self.rows.len().saturating_sub(inner_height.max(1)).min(self.caret_row)
    }
}

/// Height of the composer box for the current input and full frame width.
fn composer_desired_height(input: &str, cursor: usize, area_width: u16) -> u16 {
    let inner_width = area_width.saturating_sub(2).max(1) as usize;
    ComposerLayout::new(input, cursor, inner_width).desired_height()
}

/// Cursor offset one visual row up or down, or the start/end of the text when
/// there is no such row. `area_width` includes the composer's borders.
pub fn composer_row_target(input: &str, cursor: usize, area_width: u16, up: bool) -> usize {
    let layout = ComposerLayout::new(input, cursor, area_width.saturating_sub(2).max(1) as usize);
    let (row, col) = (layout.caret_row, layout.caret_col);
    if up {
        row.checked_sub(1).map_or(0, |r| layout.offset_at(input, r, col))
    } else if row + 1 < layout.rows.len() {
        layout.offset_at(input, row + 1, col)
    } else {
        input.len()
    }
}

fn render_composer(frame: &mut Frame, area: Rect, app: &App) {
    let theme = &app.theme;
    let border_color = if app.is_generating {
        theme.accent_alt
    } else if matches!(app.mode, WorkMode::Edit) {
        theme.warn
    } else if matches!(app.focus, FocusPane::Composer) && matches!(app.modal, ActiveModal::None) {
        theme.border_active
    } else {
        theme.border
    };

    let title = if app.is_generating {
        " Prompt (Esc to stop cleanly) "
    } else {
        " Prompt · @file · Ctrl+J vim chat "
    };

    let block = Block::default()
        .title(Span::styled(title, Style::default().fg(theme.muted)))
        .borders(Borders::ALL)
        .border_type(app.config.border_type())
        .border_style(Style::default().fg(border_color))
        .style(if theme.transparent {
            Style::default()
        } else {
            Style::default().bg(theme.bg)
        });

    let inner = block.inner(area);
    frame.render_widget(block, area);

    let cursor_active = matches!(app.focus, FocusPane::Composer)
        && matches!(app.modal, ActiveModal::None);
    render_composer_body(frame, inner, &app.input, app.input.cursor(), theme, cursor_active);
}

/// Renders the composer text inside the block's inner rect and syncs the
/// terminal cursor to the wrapped caret cell when `cursor_active` is set.
fn render_composer_body(
    frame: &mut Frame,
    inner: Rect,
    input: &str,
    cursor: usize,
    theme: &crate::theme::Theme,
    cursor_active: bool,
) {
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    if input.is_empty() {
        let placeholder = Paragraph::new(Line::from(Span::styled(
            "Ask your local model… reference @file or run /help",
            Style::default().fg(theme.muted),
        )))
        .wrap(Wrap { trim: false });
        frame.render_widget(placeholder, inner);
        if cursor_active {
            frame.set_cursor_position((inner.x, inner.y));
        }
        return;
    }

    let layout = ComposerLayout::new(input, cursor, inner.width as usize);
    let visible_rows = inner.height as usize;
    let scroll_top = layout.scroll_top(visible_rows);
    let window_end = (scroll_top + visible_rows).min(layout.rows.len());

    let mut lines: Vec<Line> = Vec::with_capacity(window_end - scroll_top);
    for abs_row in scroll_top..window_end {
        let mut spans = vec![Span::styled(
            layout.rows[abs_row].clone(),
            Style::default().fg(theme.fg),
        )];
        // Mid-row the terminal cursor marks the spot; a marker would shift the text.
        if abs_row == layout.caret_row && cursor == layout.spans[abs_row].1
            && layout.rows[abs_row].width() < inner.width as usize
        {
            spans.push(Span::styled("▏", Style::default().fg(theme.accent)));
        }
        lines.push(Line::from(spans));
    }

    // Rows are pre-wrapped to fit `inner.width`; Wrap stays enabled as a safety
    // net and to preserve the soft-wrap contract.
    let paragraph = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(paragraph, inner);

    if cursor_active {
        let caret_screen_row = layout.caret_row.saturating_sub(scroll_top);
        if caret_screen_row < visible_rows {
            let cursor_x = inner.x.saturating_add(layout.caret_col as u16);
            let cursor_y = inner.y.saturating_add(caret_screen_row as u16);
            let max_x = inner.x.saturating_add(inner.width);
            let max_y = inner.y.saturating_add(inner.height);
            if cursor_x < max_x && cursor_y < max_y {
                frame.set_cursor_position((cursor_x, cursor_y));
            }
        }
    }
}

#[cfg(test)]
mod composer_tests {
    use super::*;
    use ratatui::backend::{Backend, TestBackend};
    use ratatui::Terminal;

    fn end_layout(input: &str, width: usize) -> ComposerLayout {
        ComposerLayout::new(input, input.len(), width)
    }

    #[test]
    fn long_single_line_wraps_and_box_height_grows() {
        let layout = end_layout(&"a".repeat(50), 20);
        assert_eq!(layout.rows.len(), 3);
        assert!(layout.rows.iter().all(|row| row.width() <= 20));
        assert_eq!(layout.rows, vec!["a".repeat(20), "a".repeat(20), "a".repeat(10)]);
        assert_eq!(layout.caret_row, 2);
        assert_eq!(layout.caret_col, 10);
        assert_eq!(layout.desired_height(), 5);

        // Height is capped at 8 rows including borders.
        let huge = end_layout(&"x".repeat(500), 20);
        assert_eq!(huge.desired_height(), COMPOSER_MAX_HEIGHT);

        // Empty input is a single row and keeps the minimum 3-line box.
        let empty = end_layout("", 20);
        assert_eq!(empty.rows, vec![String::new()]);
        assert_eq!((empty.caret_row, empty.caret_col), (0, 0));
        assert_eq!(empty.desired_height(), COMPOSER_MIN_HEIGHT);
    }

    #[test]
    fn caret_can_sit_anywhere_in_wrapped_text() {
        let caret = |input: &str, cursor: usize, width: usize| {
            let l = ComposerLayout::new(input, cursor, width);
            (l.caret_row, l.caret_col)
        };
        // "abcd" | "ef" | "你好" at width 4
        let text = "abcdef\n你好";
        assert_eq!(caret(text, 0, 4), (0, 0));
        assert_eq!(caret(text, 4, 4), (1, 0));
        assert_eq!(caret(text, 6, 4), (1, 2));
        assert_eq!(caret(text, 10, 4), (2, 2));
        assert_eq!(caret("\tx", 1, 10), (0, 4));

        // Vertical moves keep the column and never skip or repeat a row.
        let up = |cursor| composer_row_target(text, cursor, 6, true);
        let down = |cursor| composer_row_target(text, cursor, 6, false);
        assert_eq!((up(10), up(6), up(2)), (6, 2, 0));
        assert_eq!((down(3), down(6), down(10)), (6, 10, text.len()));
        assert_eq!(composer_row_target("abcdef", 6, 5, true), 3);

        // Scrolls up to reveal a caret above the visible rows.
        let tall = ComposerLayout::new(&"a\n".repeat(20), 4, 10);
        assert_eq!(tall.scroll_top(6), 2);
        // Very long pastes must not overflow the height calculation.
        assert_eq!(composer_desired_height(&"\n".repeat(70_000), 0, 80), COMPOSER_MAX_HEIGHT);
    }

    #[test]
    fn explicit_newlines_and_trailing_blank_line_are_preserved() {
        let layout = end_layout("ab\ncd\n", 10);
        assert_eq!(layout.rows, vec!["ab", "cd", ""]);
        assert_eq!((layout.caret_row, layout.caret_col), (2, 0));

        let multiline = end_layout("one\ntwo", 10);
        assert_eq!(multiline.rows, vec!["one", "two"]);
        assert_eq!((multiline.caret_row, multiline.caret_col), (1, 3));
    }

    #[test]
    fn unicode_wide_glyphs_wrap_by_display_width() {
        // Each CJK glyph occupies 2 cells; width 5 fits two per row.
        let layout = end_layout("你好世界", 5);
        assert_eq!(layout.rows, vec!["你好", "世界"]);
        assert_eq!((layout.caret_row, layout.caret_col), (1, 4));

        // A completely full final row leaves no cell for the 1-cell caret,
        // so the caret moves onto its own row.
        let full = end_layout("你好", 4);
        assert_eq!(full.rows, vec!["你好", ""]);
        assert_eq!((full.caret_row, full.caret_col), (1, 0));
    }

    #[test]
    fn vertical_scroll_keeps_caret_visible_when_content_exceeds_box() {
        // 95 chars at width 10 -> 10 rows (9 full + 5), caret on last row.
        let layout = end_layout(&"a".repeat(95), 10);
        assert_eq!(layout.rows.len(), 10);
        let scroll_top = layout.scroll_top(3);
        assert_eq!(scroll_top, 7);
        assert_eq!(layout.caret_row - scroll_top, 2);

        // A full last row adds a caret-only row; scrolling still reveals it.
        let full = end_layout(&"a".repeat(100), 10);
        assert_eq!(full.rows.len(), 11);
        let top = full.scroll_top(3);
        assert_eq!(top, 8);
        assert_eq!(full.caret_row - top, 2);
    }

    #[test]
    fn composer_body_wraps_text_and_syncs_terminal_cursor() {
        let backend = TestBackend::new(24, 6);
        let mut terminal = Terminal::new(backend).unwrap();
        let theme = crate::theme::Theme::catppuccin_mocha();

        terminal
            .draw(|frame| {
                let inner = Rect::new(1, 1, 22, 4);
                render_composer_body(
                    frame,
                    inner,
                    "abcdefghijklmnopqrstuvwxyz",
                    26,
                    &theme,
                    true,
                );
            })
            .unwrap();

        // 22 cells fit "abcdefghijklmnopqrstuv", leaving "wxyz" + caret on row 2.
        let cursor = terminal.backend_mut().get_cursor_position().unwrap();
        assert_eq!((cursor.x, cursor.y), (5, 2));

        let buffer = terminal.backend().buffer();
        let first_row: String = (1..23).map(|x| buffer[(x, 1)].symbol().to_string()).collect();
        assert_eq!(first_row, "abcdefghijklmnopqrstuv");
        let second_row: String = (1..6).map(|x| buffer[(x, 2)].symbol().to_string()).collect();
        assert_eq!(second_row, "wxyz▏");
    }

    #[test]
    fn composer_body_cursor_tracks_multiline_input() {
        let backend = TestBackend::new(20, 5);
        let mut terminal = Terminal::new(backend).unwrap();
        let theme = crate::theme::Theme::catppuccin_mocha();

        terminal
            .draw(|frame| {
                let inner = Rect::new(1, 1, 10, 3);
                render_composer_body(frame, inner, "ab\ncd", 5, &theme, true);
            })
            .unwrap();

        // Caret sits after "cd" on the second inner row: x = 1 + 2, y = 1 + 1.
        let cursor = terminal.backend_mut().get_cursor_position().unwrap();
        assert_eq!((cursor.x, cursor.y), (3, 2));
    }
}
