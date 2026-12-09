// src/lib.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! smtop: a terminal monitor for NVIDIA datacenter GPUs.

// Lets test modules and the FFI bindings/call layer opt out of coverage (see CONTRIBUTING.md).
#![cfg_attr(coverage_nightly, feature(coverage_attribute))]

use std::ffi::OsString;
use std::io::{self, Write};

use clap::Parser;

use crate::cli::{Cli, Command};

pub mod app;
pub mod cli;
pub mod doctor;
pub mod layout;
pub mod model;
pub mod snapshot;
pub mod source;
pub mod ui;
pub mod views;

/// Runs smtop with `args` against this node and returns the exit code.
pub fn run<I, T>(args: I) -> u8
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    run_with(args, &doctor::System, &mut io::stdout(), &mut io::stderr())
}

/// Runs smtop with `args`, reading the node through `probe`, writing results
/// to `out` and errors to `err`.
///
/// Returns 0 on success, 1 on runtime `I/O` failure, and 2 on a usage or
/// startup `DCGM` error.
pub fn run_with<I, T>(
    args: I,
    probe: &dyn doctor::Probe,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    run_with_tui(args, probe, out, err, app::run_tui)
}

/// Runs smtop with `args` using an injected `tui` runner so tests can exercise
/// interactive startup and runtime failures without a controlling `TTY`.
pub fn run_with_tui<I, T, F>(
    args: I,
    probe: &dyn doctor::Probe,
    out: &mut dyn Write,
    err: &mut dyn Write,
    tui: F,
) -> u8
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
    F: FnOnce(&Cli) -> Result<(), app::AppError>,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(e) => {
            let code = u8::try_from(e.exit_code()).unwrap_or(2);
            if code == 0 {
                // Help and version are results, not errors.
                return write_out(out, err, &e.render().to_string());
            }
            // Nowhere left to report a failed write to stderr.
            let _ = write!(err, "{}", e.render());
            return code;
        }
    };
    match cli.command {
        Some(Command::Doctor) => match doctor::write_report(probe, out) {
            Ok(()) => 0,
            Err(e) => write_failed(&e, err),
        },
        None => match tui(&cli) {
            Ok(()) => 0,
            Err(app::AppError::Source(e)) => {
                // Nowhere left to report a failed write to stderr.
                let _ = writeln!(err, "{e}");
                2
            }
            Err(app::AppError::Io(e)) => write_failed(&e, err),
        },
    }
}

/// Writes `text` to `out`; returns 0, or [`write_failed`] if the write fails.
fn write_out(out: &mut dyn Write, err: &mut dyn Write, text: &str) -> u8 {
    match out.write_all(text.as_bytes()) {
        Ok(()) => 0,
        Err(e) => write_failed(&e, err),
    }
}

/// Reports a failed write to `out` on `err` and returns 1. A closed pipe
/// (`smtop doctor | head`) is not reported: the reader left on purpose.
fn write_failed(e: &io::Error, err: &mut dyn Write) -> u8 {
    if e.kind() != io::ErrorKind::BrokenPipe {
        // Nowhere left to report a failed write to stderr.
        let _ = writeln!(err, "smtop: {e}");
    }
    1
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use super::*;

    struct NullProbe;

    impl doctor::Probe for NullProbe {
        fn run(&self, _: &str, _: &[&str], _: Duration) -> Result<String, String> {
            Err("not found".into())
        }
        fn read(&self, _: &Path) -> io::Result<String> {
            Err(io::ErrorKind::NotFound.into())
        }
        fn list(&self, _: &Path) -> io::Result<Vec<String>> {
            Err(io::ErrorKind::NotFound.into())
        }
        fn http_get(&self, _: &str, _: &str, _: Duration) -> Result<String, String> {
            Err("not reachable".into())
        }
    }

    #[test]
    fn bad_flag_exits_2() {
        assert_eq!(
            run_with(
                ["smtop", "--bogus"],
                &NullProbe,
                &mut Vec::new(),
                &mut Vec::new()
            ),
            2
        );
    }
    #[test]
    fn help_exits_0() {
        assert_eq!(
            run_with(
                ["smtop", "--help"],
                &NullProbe,
                &mut Vec::new(),
                &mut Vec::new()
            ),
            0
        );
    }
    /// A writer whose every write fails with its error kind.
    struct Failing(io::ErrorKind);

    impl Write for Failing {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(self.0.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn broken_pipe_exits_1_quietly() {
        for args in [&["smtop", "--help"][..], &["smtop", "doctor"]] {
            let mut err = Vec::new();
            assert_eq!(
                run_with(
                    args,
                    &NullProbe,
                    &mut Failing(io::ErrorKind::BrokenPipe),
                    &mut err
                ),
                1
            );
            assert!(err.is_empty(), "{args:?}");
        }
        let mut tui_err = Vec::new();
        assert_eq!(
            run_with_tui(["smtop"], &NullProbe, &mut Vec::new(), &mut tui_err, |_| {
                Err(app::AppError::Io(io::ErrorKind::BrokenPipe.into()))
            }),
            1
        );
        assert!(tui_err.is_empty());
    }
    #[test]
    fn write_failure_exits_1_with_the_reason() {
        let kind = io::ErrorKind::StorageFull;
        for args in [&["smtop", "--help"][..], &["smtop", "doctor"]] {
            let mut err = Vec::new();
            assert_eq!(run_with(args, &NullProbe, &mut Failing(kind), &mut err), 1);
            assert_eq!(
                String::from_utf8(err).unwrap(),
                format!("smtop: {}\n", io::Error::from(kind))
            );
        }
    }
    #[test]
    fn usage_error_survives_a_failed_stderr() {
        assert_eq!(
            run_with(
                ["smtop", "--bogus"],
                &NullProbe,
                &mut Vec::new(),
                &mut Failing(io::ErrorKind::BrokenPipe)
            ),
            2
        );
    }
    #[test]
    fn usage_error_goes_to_stderr() {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        assert_eq!(
            run_with(["smtop", "--bogus"], &NullProbe, &mut out, &mut err),
            2
        );
        assert!(out.is_empty());
        assert!(String::from_utf8(err).unwrap().contains("--bogus"));
    }
    #[test]
    fn run_reports_usage_errors() {
        assert_eq!(run(["smtop", "--bogus"]), 2);
    }
    #[test]
    fn version_exits_0() {
        assert_eq!(
            run_with(
                ["smtop", "--version"],
                &NullProbe,
                &mut Vec::new(),
                &mut Vec::new()
            ),
            0
        );
    }
    #[test]
    fn doctor_writes_to_out() {
        let mut out = Vec::new();
        assert_eq!(
            run_with(["smtop", "doctor"], &NullProbe, &mut out, &mut Vec::new()),
            0
        );
        assert!(String::from_utf8(out).unwrap().starts_with("smtop doctor"));
    }
    #[test]
    fn startup_dcgm_errors_write_actionable_messages_and_exit_2() {
        let mut err_missing = Vec::new();
        assert_eq!(
            run_with_tui(
                ["smtop"],
                &NullProbe,
                &mut Vec::new(),
                &mut err_missing,
                |_| Err(app::AppError::Source(source::SourceError::DcgmMissing))
            ),
            2
        );
        assert_eq!(
            String::from_utf8(err_missing).unwrap(),
            format!("{}\n", source::SourceError::DcgmMissing)
        );

        let mut err_unreachable = Vec::new();
        assert_eq!(
            run_with_tui(
                ["smtop"],
                &NullProbe,
                &mut Vec::new(),
                &mut err_unreachable,
                |_| {
                    Err(app::AppError::Source(
                        source::SourceError::HostEngineUnreachable,
                    ))
                }
            ),
            2
        );
        assert_eq!(
            String::from_utf8(err_unreachable).unwrap(),
            format!("{}\n", source::SourceError::HostEngineUnreachable)
        );
    }
    #[test]
    fn runtime_tui_io_error_writes_reason_and_exits_1() {
        let mut err = Vec::new();
        let kind = io::ErrorKind::StorageFull;
        assert_eq!(
            run_with_tui(["smtop"], &NullProbe, &mut Vec::new(), &mut err, |_| {
                Err(app::AppError::Io(kind.into()))
            }),
            1
        );
        assert_eq!(
            String::from_utf8(err).unwrap(),
            format!("smtop: {}\n", io::Error::from(kind))
        );
    }
    #[test]
    fn demo_headless_one_frame_smoke_exits_0() {
        use crossterm::event::{
            Event, KeyCode, KeyEvent, KeyEventKind, KeyEventState, KeyModifiers,
        };
        use ratatui::Terminal;
        use ratatui::backend::TestBackend;
        use std::sync::atomic::AtomicBool;

        struct QuitImmediately;
        impl app::EventSource for QuitImmediately {
            fn poll(&mut self, _: Duration) -> io::Result<bool> {
                Ok(true)
            }
            fn read(&mut self) -> io::Result<Event> {
                Ok(Event::Key(KeyEvent {
                    code: KeyCode::Char('q'),
                    modifiers: KeyModifiers::NONE,
                    kind: KeyEventKind::Press,
                    state: KeyEventState::NONE,
                }))
            }
        }

        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = run_with_tui(
            ["smtop", "--demo", "train", "--gpus", "4"],
            &NullProbe,
            &mut out,
            &mut err,
            |cli| {
                let (mut app_state, src) = app::prepare_session(cli)?;
                let mut terminal = Terminal::new(TestBackend::new(120, 36))
                    .map_err(|e| io::Error::other(e.to_string()))?;
                let mut sampler = app::Sampler::spawn(src, Duration::from_secs_f64(cli.interval));
                let shutdown = AtomicBool::new(false);
                let mut events = QuitImmediately;
                let mut clock = || "12:00:00".to_owned();
                app::run_event_loop(
                    &mut terminal,
                    &mut app_state,
                    &mut sampler,
                    &mut events,
                    &shutdown,
                    &mut clock,
                    Duration::from_millis(5),
                )?;
                assert_eq!(app_state.last_frame().lines.len(), 36);
                Ok(())
            },
        );
        assert_eq!(code, 0);
        assert!(out.is_empty());
        assert!(err.is_empty());
    }
}
