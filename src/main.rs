mod app;
mod config;
mod edits;
mod history;
mod input;
mod runner;
mod theme;
mod ui;
mod workspace;

use std::io::{self, Stdout};
use std::panic;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use crossterm::cursor::Show;
use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    KeyboardEnhancementFlags,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

use crate::app::App;
use crate::config::Config;

/// crossterm never reports paste events on Windows consoles, so leave it off there.
const BRACKETED_PASTE: bool = cfg!(not(windows));

static KITTY_ENHANCED: AtomicBool = AtomicBool::new(false);

fn restore_stdout(enhanced: bool) {
    let _ = disable_raw_mode();
    if enhanced {
        let _ = execute!(io::stdout(), PopKeyboardEnhancementFlags);
    }
    if BRACKETED_PASTE {
        let _ = execute!(io::stdout(), DisableBracketedPaste);
    }
    let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture, Show);
}

struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
    enhanced: bool,
    restored: bool,
}

impl TerminalGuard {
    fn setup(mouse_enabled: bool) -> Result<Self> {
        enable_raw_mode()?;
        let mut enhanced = false;
        let result: Result<Terminal<CrosstermBackend<Stdout>>> = (|| {
            let mut stdout = io::stdout();
            execute!(stdout, EnterAlternateScreen)?;
            if mouse_enabled {
                execute!(stdout, EnableMouseCapture)?;
            }
            if BRACKETED_PASTE {
                execute!(stdout, EnableBracketedPaste)?;
            }
            enhanced = execute!(
                stdout,
                PushKeyboardEnhancementFlags(
                    KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
                        | KeyboardEnhancementFlags::REPORT_EVENT_TYPES
                )
            )
            .is_ok();
            KITTY_ENHANCED.store(enhanced, Ordering::Release);
            let backend = CrosstermBackend::new(stdout);
            let mut terminal = Terminal::new(backend)?;
            terminal.clear()?;
            Ok(terminal)
        })();

        match result {
            Ok(terminal) => Ok(Self {
                terminal,
                enhanced,
                restored: false,
            }),
            Err(err) => {
                let was_enhanced = KITTY_ENHANCED.swap(false, Ordering::AcqRel);
                restore_stdout(was_enhanced);
                Err(err)
            }
        }
    }

    fn restore(&mut self) {
        if self.restored {
            return;
        }
        self.restored = true;
        if self.enhanced {
            KITTY_ENHANCED.store(false, Ordering::Release);
            let _ = execute!(self.terminal.backend_mut(), PopKeyboardEnhancementFlags);
        }
        let _ = disable_raw_mode();
        if BRACKETED_PASTE {
            let _ = execute!(self.terminal.backend_mut(), DisableBracketedPaste);
        }
        let _ = execute!(
            self.terminal.backend_mut(),
            LeaveAlternateScreen,
            DisableMouseCapture,
            Show
        );
        let _ = self.terminal.show_cursor();
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let original_hook = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        restore_stdout(KITTY_ENHANCED.swap(false, Ordering::AcqRel));
        original_hook(info);
    }));

    let (config, config_notice) = Config::load_or_create()?;
    let mouse_enabled = config.mouse_enabled;
    let mut guard = TerminalGuard::setup(mouse_enabled)?;

    let mut app = App::new(config, config_notice)?;
    let run_result = app.run(&mut guard.terminal).await;

    guard.restore();
    run_result
}
