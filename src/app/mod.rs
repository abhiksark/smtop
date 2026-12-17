// src/app/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Interactive terminal application loop, background sampler, and input controller.

pub mod clock;
pub mod controller;
pub mod sampler;
pub mod terminal;

use std::io::{self, IsTerminal};
use std::time::Duration;

use crate::cli::Cli;
use crate::source::demo::{DemoConfig, DemoSource};
use crate::source::{LiveSource, Source, SourceError};
use crate::ui::ColorDepth;

pub use self::controller::{App, AppAction};
pub use self::sampler::{Sampler, SamplerCmd, SamplerEvent};
pub use self::terminal::{EventSource, IntoIoError, POLL_TIMEOUT, run_event_loop};

/// Number of 1 Hz ticks pre-warmed into [`Model`](crate::model::Model) on `--demo` startup.
pub const DEMO_WARMUP_TICKS: usize = 320;

/// Default number of simulated GPUs when `--demo` is passed without `--gpus`.
pub const DEFAULT_DEMO_GPUS: u8 = 8;

/// Failure starting or driving an interactive `smtop` session.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    /// Data source failed to initialize before entering the `TUI`.
    #[error(transparent)]
    Source(#[from] SourceError),
    /// Terminal `I/O` failure while entering, rendering, or polling the `TUI`.
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Initializes [`App`] and its [`Source`] from `cli` before entering raw terminal mode.
///
/// # Errors
///
/// Returns [`SourceError`] if live `DCGM` cannot be loaded or reached at startup.
pub fn prepare_session(cli: &Cli) -> Result<(App, Box<dyn Source>), SourceError> {
    prepare_session_with(cli, ColorDepth::detect(), |interval| {
        LiveSource::new(interval).map(|s| Box::new(s) as Box<dyn Source>)
    })
}

pub(crate) fn prepare_session_with<F>(
    cli: &Cli,
    depth: ColorDepth,
    make_live: F,
) -> Result<(App, Box<dyn Source>), SourceError>
where
    F: FnOnce(Duration) -> Result<Box<dyn Source>, SourceError>,
{
    let mut app = App::new(cli.colors, depth);
    app.state_mut().show_media = cli.media;
    if let Some(scenario) = cli.demo {
        let gpus = cli.gpus.unwrap_or(DEFAULT_DEMO_GPUS);
        let mut demo = DemoSource::new(DemoConfig {
            scenario,
            gpus,
            mig: cli.mig,
        });
        for _ in 0..DEMO_WARMUP_TICKS {
            app.ingest(demo.sample()?);
        }
        Ok((app, Box::new(demo)))
    } else {
        let source = make_live(Duration::from_secs_f64(cli.interval))?;
        Ok((app, source))
    }
}

/// Verifies that both `stdin` and `stdout` are attached to an interactive terminal before
/// initializing `DCGM` watches or entering raw mode.
fn ensure_interactive_terminal(stdin_is_tty: bool, stdout_is_tty: bool) -> io::Result<()> {
    if stdin_is_tty && stdout_is_tty {
        Ok(())
    } else {
        Err(io::Error::other(
            "interactive terminal required (for example: ssh -t <node> smtop or srun --pty smtop)",
        ))
    }
}

/// Runs the interactive `crossterm` + `ratatui` monitor for `cli`.
///
/// # Errors
///
/// Returns [`AppError::Source`] on startup `DCGM` failure (before entering raw mode),
/// or [`AppError::Io`] when invoked without an interactive terminal or on terminal `I/O` errors.
#[cfg_attr(coverage_nightly, coverage(off))]
pub fn run_tui(cli: &Cli) -> Result<(), AppError> {
    ensure_interactive_terminal(io::stdin().is_terminal(), io::stdout().is_terminal())?;
    let (app, source) = prepare_session(cli)?;
    terminal::run_crossterm_session(app, source, Duration::from_secs_f64(cli.interval))?;
    Ok(())
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::model::PatternKind;
    use crate::source::demo::{DemoConfig, DemoSource};
    use crate::ui::ColorScheme;

    #[test]
    fn prepare_session_prewarms_demo_train_and_infer_with_320_ticks() {
        let train_cli = Cli::try_parse_from(["smtop", "--demo"]).unwrap();
        let (train_app, mut train_src) =
            prepare_session_with(&train_cli, ColorDepth::TrueColor, |_| {
                panic!("live factory must not run in --demo")
            })
            .expect("demo train should initialize");
        assert_eq!(train_app.live_model().tick_count(), DEMO_WARMUP_TICKS);
        assert_eq!(train_app.live_model().gpus().len(), 8);
        assert_eq!(train_app.state().selected_gpu, 0);
        assert!(!train_app.state().show_media);
        assert!(!train_app.live_model().alerts().is_empty());
        let tl_train = train_app.live_model().timeline(0, 120);
        assert!(matches!(
            tl_train.note.as_ref().map(|n| &n.kind),
            Some(PatternKind::Checkpointing { .. })
        ));
        let last = train_app.live_model().latest_snapshot().unwrap().taken_at;
        let next = train_src.sample().unwrap();
        assert_eq!(next.gpus.len(), 8);
        assert_eq!(next.taken_at, last + Duration::from_secs(1));

        let infer_cli = Cli::try_parse_from([
            "smtop", "--demo", "infer", "--gpus", "8", "--mig", "--colors", "state", "--media",
        ])
        .unwrap();
        let (infer_app, _) = prepare_session(&infer_cli).expect("demo infer should initialize");
        assert_eq!(infer_app.live_model().tick_count(), DEMO_WARMUP_TICKS);
        assert_eq!(infer_app.live_model().gpus().len(), 8);
        assert_eq!(infer_app.state().scheme, ColorScheme::State);
        assert!(infer_app.state().show_media);
        // After 320 ticks (>= 300s), idle replica alert is active on frame 1.
        assert!(
            infer_app
                .live_model()
                .alerts()
                .iter()
                .any(|a| a.text.contains("idle 5 min"))
        );
    }

    #[test]
    fn prepare_session_propagates_live_startup_errors_before_tty() {
        let live_cli = Cli::try_parse_from(["smtop", "--interval", "0.5"]).unwrap();
        let missing = prepare_session_with(&live_cli, ColorDepth::Ansi256, |interval| {
            assert_eq!(interval, Duration::from_millis(500));
            Err(SourceError::DcgmMissing)
        });
        assert!(matches!(missing, Err(SourceError::DcgmMissing)));

        let unreachable = prepare_session_with(&live_cli, ColorDepth::Ansi256, |_| {
            Err(SourceError::HostEngineUnreachable)
        });
        assert!(matches!(
            unreachable,
            Err(SourceError::HostEngineUnreachable)
        ));

        let ok_live = prepare_session_with(&live_cli, ColorDepth::TrueColor, |_| {
            Ok(Box::new(DemoSource::new(DemoConfig {
                scenario: crate::cli::Scenario::Train,
                gpus: 2,
                mig: false,
            })))
        });
        let (live_app, _) = ok_live.expect("injected live source succeeds");
        assert_eq!(live_app.live_model().tick_count(), 0);
    }

    #[test]
    fn ensure_interactive_terminal_rejects_non_tty_stdin_or_stdout() {
        assert!(ensure_interactive_terminal(true, true).is_ok());
        for (stdin_tty, stdout_tty) in [(false, true), (true, false), (false, false)] {
            let err = ensure_interactive_terminal(stdin_tty, stdout_tty)
                .expect_err("non-TTY stream must fail before DCGM startup");
            assert!(
                err.to_string().contains("interactive terminal required"),
                "{err}"
            );
            assert!(err.to_string().contains("ssh -t"), "{err}");
        }
    }

    #[test]
    #[ignore = "needs a DCGM host engine"]
    fn live_session_renders_toggles_profiling_and_cleans_up_dcgm_groups() {
        use std::collections::VecDeque;
        use std::process::Command;
        use std::sync::atomic::AtomicBool;

        use crossterm::event::{
            Event, KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers,
        };
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;

        use crate::snapshot::DcgmStatus;

        struct LiveScript(VecDeque<Option<char>>);

        impl EventSource for LiveScript {
            fn poll(&mut self, timeout: Duration) -> io::Result<bool> {
                if matches!(self.0.front(), Some(Some(_))) {
                    return Ok(true);
                }
                if timeout.is_zero() {
                    return Ok(false);
                }
                let _ = self.0.pop_front();
                std::thread::sleep(timeout);
                Ok(false)
            }
            fn read(&mut self) -> io::Result<Event> {
                let ch = self.0.pop_front().flatten().unwrap_or('q');
                Ok(Event::Key(KeyEvent {
                    code: KeyCode::Char(ch),
                    modifiers: KeyModifiers::NONE,
                    kind: KeyEventKind::Press,
                    state: KeyEventState::NONE,
                }))
            }
        }

        let _serial = crate::source::dcgm::test_support::LIVE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cli = Cli::try_parse_from(["smtop", "--interval", "0.2"]).unwrap();
        let (mut app, source) = prepare_session(&cli).expect("live prepare_session should connect");
        let mut terminal = Terminal::new(TestBackend::new(120, 36)).unwrap();
        let mut sampler = Sampler::spawn(source, Duration::from_millis(200));
        let shutdown = AtomicBool::new(false);
        let mut script = LiveScript(VecDeque::from([
            None,
            None,
            Some('p'),
            None,
            None,
            Some('q'),
        ]));
        let mut clock_fn = clock::format_now;

        run_event_loop(
            &mut terminal,
            &mut app,
            &mut sampler,
            &mut script,
            &shutdown,
            &mut clock_fn,
            Duration::from_millis(250),
        )
        .expect("live event loop should finish cleanly");

        assert!(app.live_model().tick_count() >= 2);
        assert!(!app.live_model().gpus().is_empty());
        assert_eq!(
            app.live_model().latest_snapshot().map(|s| s.dcgm),
            Some(DcgmStatus::ProfilingReleased)
        );
        assert_eq!(app.last_frame().lines.len(), 36);

        drop(sampler);
        let out = Command::new("dcgmi")
            .args(["group", "-l"])
            .output()
            .expect("dcgmi group -l should run");
        assert!(out.status.success(), "{out:?}");
        let listing = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("smtop-{}", std::process::id());
        assert!(!listing.contains(&prefix), "{listing}");
    }
}
