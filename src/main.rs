// src/main.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(smtop::run(std::env::args_os()))
}
