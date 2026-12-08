// src/lib.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! smtop: a terminal monitor for NVIDIA datacenter GPUs.

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::Path;
use std::time::Duration;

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

/// Stand-in for the real probe, which arrives with the doctor report.
struct PendingProbe;

impl doctor::Probe for PendingProbe {
    fn run(&self, _: &str, _: &[&str], _: Duration) -> Result<String, String> {
        Err("not built yet".into())
    }
    fn read(&self, _: &Path) -> io::Result<String> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn list(&self, _: &Path) -> io::Result<Vec<String>> {
        Err(io::ErrorKind::Unsupported.into())
    }
    fn http_get(&self, _: &str, _: &str, _: Duration) -> Result<String, String> {
        Err("not built yet".into())
    }
}

/// Runs smtop with `args` against this node and returns the exit code.
pub fn run<I, T>(args: I) -> u8
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    run_with(args, &PendingProbe, &mut std::io::stdout())
}

/// Runs smtop with `args`, reading the node through `probe` and writing to `out`.
///
/// Returns 0 on success and 2 on a usage error.
pub fn run_with<I, T>(args: I, _probe: &dyn doctor::Probe, out: &mut dyn Write) -> u8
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
                return write_out(out, &e.render().to_string());
            }
            eprint!("{}", e.render());
            return code;
        }
    };
    let text = match cli.command {
        Some(Command::Doctor) => "smtop doctor: not built yet\n".to_owned(),
        None => format!(
            "smtop {}: the live view is not built yet. Run \"smtop doctor\" for a node report.\n",
            env!("CARGO_PKG_VERSION")
        ),
    };
    write_out(out, &text)
}

/// Writes `text` to `out`; returns 0, or 1 if the write fails.
fn write_out(out: &mut dyn Write, text: &str) -> u8 {
    match out.write_all(text.as_bytes()) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

#[cfg(test)]
mod tests {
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
            run_with(["smtop", "--bogus"], &NullProbe, &mut Vec::new()),
            2
        );
    }
    #[test]
    fn help_exits_0() {
        assert_eq!(
            run_with(["smtop", "--help"], &NullProbe, &mut Vec::new()),
            0
        );
    }
    struct BrokenPipe;

    impl Write for BrokenPipe {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn write_failure_exits_1() {
        assert_eq!(run_with(["smtop"], &NullProbe, &mut BrokenPipe), 1);
    }
    #[test]
    fn pending_probe_answers_errors() {
        let p = PendingProbe;
        let d = Duration::from_secs(1);
        assert!(doctor::Probe::run(&p, "x", &[], d).is_err());
        assert!(doctor::Probe::read(&p, Path::new("/")).is_err());
        assert!(doctor::Probe::list(&p, Path::new("/")).is_err());
        assert!(doctor::Probe::http_get(&p, "a", "/", d).is_err());
    }
    #[test]
    fn test_fakes_answer_errors() {
        let (p, d) = (NullProbe, Duration::from_secs(1));
        assert!(doctor::Probe::run(&p, "x", &[], d).is_err());
        assert!(doctor::Probe::read(&p, Path::new("/")).is_err());
        assert!(doctor::Probe::list(&p, Path::new("/")).is_err());
        assert!(doctor::Probe::http_get(&p, "a", "/", d).is_err());
        assert!(BrokenPipe.flush().is_ok());
    }
    #[test]
    fn run_reports_usage_errors() {
        assert_eq!(run(["smtop", "--bogus"]), 2);
    }
    #[test]
    fn version_exits_0() {
        assert_eq!(
            run_with(["smtop", "--version"], &NullProbe, &mut Vec::new()),
            0
        );
    }
    #[test]
    fn doctor_writes_to_out() {
        let mut out = Vec::new();
        assert_eq!(run_with(["smtop", "doctor"], &NullProbe, &mut out), 0);
        assert!(String::from_utf8(out).unwrap().starts_with("smtop doctor"));
    }
    #[test]
    fn no_args_prints_not_built_yet() {
        let mut out = Vec::new();
        assert_eq!(run_with(["smtop"], &NullProbe, &mut out), 0);
        assert!(String::from_utf8(out).unwrap().contains("smtop doctor"));
    }
}
