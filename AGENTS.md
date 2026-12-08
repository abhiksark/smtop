<!-- AGENTS.md -->
<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# Agent guide

Rules for automated agents working in this repository. They match [CONTRIBUTING.md](CONTRIBUTING.md).

## Build and test

- `cargo xtask ci` runs fmt, clippy, test, doc, deny, headers and coverage.
- `cargo xtask headers` checks the file headers.
- `cargo xtask coverage` checks the coverage floors (needs nightly with `llvm-tools-preview`, `cargo-llvm-cov` and `cargo-deny`).
- Run `cargo xtask ci` before reporting a task done.

## Code rules

- Start every Rust, TOML, Markdown and YAML file, and `.gitignore`, with the three-line header: the repository-relative path, `SPDX-License-Identifier: MIT OR Apache-2.0`, and `SPDX-FileCopyrightText: 2026 The smtop authors`, in the file's comment syntax.
- Satisfy clippy `pedantic` with `-D warnings`.
- Do not write `unsafe` code outside the DCGM binding module, and give every `unsafe` block a `// SAFETY:` comment.
- Do not call `unwrap()` or `expect()` in library code.
- Write the failing test first.
- Hold the coverage floors: 90% of lines and 80% of branches in the `smtop` crate.
- Add no shell scripts. Automation is a `cargo xtask` subcommand.

## Commits

Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`), one logical change per commit.

## Scope

- Edit only the files your task names.
- Ask for changes to shared files (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/source/mod.rs`, `src/snapshot.rs`).
