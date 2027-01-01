pub mod markdown;
pub mod modals;
pub mod status_bar;
pub mod thinking;

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;
use unicode_width::UnicodeWidthStr;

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

    let composer_lines = app.input.lines().count().max(1);
    let composer_h = (composer_lines as u16 + 2).clamp(3, 8);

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

    if app.auto_follow {
        app.scroll_offset = max_scroll;
    } else if app.scroll_offset > max_scroll {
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

    let para = if app.input.is_empty() {
        Paragraph::new(Line::from(Span::styled(
            "Ask your local model… reference @file or run /help",
            Style::default().fg(theme.muted),
        )))
        .block(block)
    } else {
        let mut lines: Vec<Line> = app
            .input
            .split('\n')
            .map(|l| Line::from(Span::styled(l.to_string(), Style::default().fg(theme.fg))))
            .collect();
        if let Some(last) = lines.last_mut() {
            last.spans.push(Span::styled("▏", Style::default().fg(theme.accent)));
        }
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false })
    };

    frame.render_widget(para, area);
}
