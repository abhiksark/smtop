// xtask/src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Repository tasks, run as `cargo xtask <command>`.

use std::process::ExitCode;

fn main() -> ExitCode {
    let name = std::env::args().nth(1).unwrap_or_default();
    eprintln!("xtask: unknown command {name}");
    ExitCode::FAILURE
}
