// src/main.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! The `smtop` command; everything else lives in the library.

fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(smtop::run(std::env::args_os()))
}
