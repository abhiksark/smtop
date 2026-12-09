// xtask/src/main.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Repository tasks, run as `cargo xtask <command>`.

#[cfg(feature = "bindgen")]
mod bindgen;
mod coverage;
mod glibc;
mod headers;
mod package;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const MIN_LINES: f64 = 90.0;
const MIN_BRANCHES: f64 = 80.0;
const SUMMARY: &str = "target/llvm-cov/summary.json";
/// The dated nightly that measures branch coverage, pinned so the gate does not drift.
const NIGHTLY: &str = "nightly-2026-12-08";

/// The checks `ci` runs, in order.
const CI: [&str; 7] = [
    "fmt", "clippy", "test", "doc", "deny", "headers", "coverage",
];

const USAGE: &str = "usage: cargo xtask <fmt|clippy|test|doc|deny|headers|coverage|ci|\
bindgen|glibc-check <binary>|package <binary> <tag> <out-dir>>";

/// A cargo invocation: arguments plus extra environment.
struct Cargo {
    args: &'static [&'static str],
    env: &'static [(&'static str, &'static str)],
}

/// Returns the cargo command behind a simple check, if `name` is one.
fn cargo_step(name: &str) -> Option<Cargo> {
    let (args, env): (&'static [&'static str], &'static [(&str, &str)]) = match name {
        "fmt" => (&["fmt", "--all", "--check"], &[]),
        "clippy" => (
            &[
                "clippy",
                "--workspace",
                "--all-targets",
                "--",
                "-D",
                "warnings",
            ],
            &[],
        ),
        "test" => (&["test", "--workspace", "--locked"], &[]),
        "doc" => (
            &["doc", "--workspace", "--no-deps"],
            &[("RUSTDOCFLAGS", "-D warnings")],
        ),
        "deny" => (&["deny", "check"], &[]),
        _ => return None,
    };
    Some(Cargo { args, env })
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn exec(mut cmd: Command) -> Result<(), String> {
    let status = cmd
        .current_dir(root())
        .status()
        .map_err(|e| format!("cannot start {}: {e}", cmd.get_program().display()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "{} failed with {status}",
            cmd.get_program().display()
        ))
    }
}

/// The two `rustup` calls behind `coverage`: install the pinned nightly (quick
/// when it is already there), then measure with it.
fn coverage_steps() -> [Vec<&'static str>; 2] {
    [
        vec![
            "toolchain",
            "install",
            NIGHTLY,
            "--profile",
            "minimal",
            "--component",
            "llvm-tools-preview",
            "--no-self-update",
        ],
        vec![
            "run",
            NIGHTLY,
            "cargo",
            "llvm-cov",
            "--workspace",
            "--exclude",
            "xtask",
            "--branch",
            "--json",
            "--summary-only",
            "--output-path",
            SUMMARY,
        ],
    ]
}

fn coverage() -> Result<(), String> {
    let path = root().join(SUMMARY);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    for args in coverage_steps() {
        let mut cmd = Command::new("rustup");
        cmd.args(args);
        exec(cmd)?;
    }
    let json = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    coverage::check(&json, MIN_LINES, MIN_BRANCHES)
}

/// The `cargo` arguments that rerun `xtask bindgen` with the `bindgen` feature on.
#[cfg_attr(
    all(feature = "bindgen", not(test)),
    expect(dead_code, reason = "only called when the bindgen feature is off")
)]
const fn bindgen_rerun_args() -> [&'static str; 9] {
    [
        "run",
        "--quiet",
        "--locked",
        "--package",
        "xtask",
        "--features",
        "bindgen",
        "--",
        "bindgen",
    ]
}

fn run_one(name: &str, rest: &[String]) -> Result<(), String> {
    if rest.is_empty()
        && let Some(step) = cargo_step(name)
    {
        let mut cmd = Command::new("cargo");
        cmd.args(step.args).envs(step.env.iter().copied());
        return exec(cmd);
    }
    match (name, rest) {
        ("headers", []) => headers::run(&root()),
        ("coverage", []) => coverage(),
        ("bindgen", []) => {
            #[cfg(feature = "bindgen")]
            {
                bindgen::run(&root())
            }
            #[cfg(not(feature = "bindgen"))]
            {
                let mut cmd = Command::new("cargo");
                cmd.args(bindgen_rerun_args());
                exec(cmd)
            }
        }
        ("ci", []) => {
            for step in CI {
                eprintln!("xtask ci: {step}");
                run_one(step, &[]).map_err(|e| format!("{step}: {e}"))?;
            }
            Ok(())
        }
        ("glibc-check", [binary]) => glibc::run(Path::new(binary)),
        ("package", [binary, tag, out_dir]) => {
            let epoch = std::env::var("SOURCE_DATE_EPOCH").ok();
            package::run(
                Path::new(binary),
                tag,
                Path::new(out_dir),
                epoch.as_deref(),
                &root(),
            )
            .map(|_| ())
        }
        _ => Err(format!("unknown command or arguments: {name}\n{USAGE}")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((name, rest)) = args.split_first() else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };
    match run_one(name, rest) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xtask: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_ci_step_is_known() {
        for step in CI {
            assert!(
                cargo_step(step).is_some() || ["headers", "coverage"].contains(&step),
                "{step}"
            );
        }
    }

    #[test]
    fn doc_denies_warnings() {
        assert_eq!(
            cargo_step("doc").unwrap().env,
            [("RUSTDOCFLAGS", "-D warnings")]
        );
    }

    #[test]
    fn coverage_installs_then_uses_the_pinned_nightly() {
        let (date, rest) = NIGHTLY.split_at(8);
        assert_eq!(date, "nightly-");
        assert!(rest.len() == 10 && rest.chars().all(|c| c.is_ascii_digit() || c == '-'));
        let [install, measure] = coverage_steps();
        assert_eq!(
            install,
            [
                "toolchain",
                "install",
                NIGHTLY,
                "--profile",
                "minimal",
                "--component",
                "llvm-tools-preview",
                "--no-self-update",
            ]
        );
        assert_eq!(measure[..4], ["run", NIGHTLY, "cargo", "llvm-cov"]);
        assert!(measure.contains(&"--branch"));
    }

    #[test]
    fn cargo_steps_reject_extra_arguments() {
        assert!(run_one("fmt", &["src".to_owned()]).is_err());
    }

    #[test]
    fn bindgen_without_the_feature_reruns_cargo_with_it() {
        assert_eq!(
            bindgen_rerun_args(),
            [
                "run",
                "--quiet",
                "--locked",
                "--package",
                "xtask",
                "--features",
                "bindgen",
                "--",
                "bindgen",
            ]
        );
    }

    #[test]
    fn bindgen_rejects_extra_arguments() {
        assert!(run_one("bindgen", &["x".to_owned()]).is_err());
    }

    #[test]
    fn unknown_command_is_an_error() {
        assert!(run_one("bogus", &[]).is_err());
        assert!(run_one("package", &[]).is_err());
    }
}
