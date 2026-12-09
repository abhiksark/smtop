// src/lib.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! smtop: a terminal monitor for NVIDIA datacenter GPUs.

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
/// Returns 0 on success, 1 when writing to `out` fails and 2 on a usage error.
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
        None => write_out(
            out,
            err,
            &format!(
                "smtop {}: the live view is not built yet. Run \"smtop doctor\" for a node report.\n",
                env!("CARGO_PKG_VERSION")
            ),
        ),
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
        for args in [&["smtop"][..], &["smtop", "doctor"]] {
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
    }
    #[test]
    fn write_failure_exits_1_with_the_reason() {
        let kind = io::ErrorKind::StorageFull;
        for args in [&["smtop"][..], &["smtop", "doctor"]] {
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
    fn test_fakes_answer_errors() {
        let (p, d) = (NullProbe, Duration::from_secs(1));
        assert!(doctor::Probe::run(&p, "x", &[], d).is_err());
        assert!(doctor::Probe::read(&p, Path::new("/")).is_err());
        assert!(doctor::Probe::list(&p, Path::new("/")).is_err());
        assert!(doctor::Probe::http_get(&p, "a", "/", d).is_err());
        assert!(Failing(io::ErrorKind::BrokenPipe).flush().is_ok());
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
    fn no_args_prints_not_built_yet() {
        let mut out = Vec::new();
        assert_eq!(
            run_with(["smtop"], &NullProbe, &mut out, &mut Vec::new()),
            0
        );
        assert!(String::from_utf8(out).unwrap().contains("smtop doctor"));
    }
}
