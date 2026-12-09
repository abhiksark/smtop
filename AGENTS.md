<!-- AGENTS.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# Agent guide

Rules for automated agents working in this repository. They match [CONTRIBUTING.md](CONTRIBUTING.md).

## Build and test

- `cargo xtask ci` runs fmt, clippy, test, doc, deny, headers and coverage. It needs:
  - `cargo-llvm-cov` 0.9.4 and `cargo-deny`: install them with `cargo install --locked cargo-llvm-cov@0.9.4 cargo-deny`.
  - A pinned nightly toolchain with `llvm-tools-preview`: `cargo xtask coverage` installs it with `rustup`.
- `cargo xtask headers` checks the file headers.
- `cargo xtask coverage` checks the coverage floors.
- Run `cargo xtask ci` before reporting a task done.

## Code rules

- Start every Rust, TOML, Markdown and YAML file, and `.gitignore`, with the three-line header: the repository-relative path, `SPDX-License-Identifier: Apache-2.0`, and `SPDX-FileCopyrightText: 2026 The smtop authors`, in the file's comment syntax.
- Satisfy clippy `pedantic` with `-D warnings`.
- `unsafe` code is allowed only in `src/source/dcgm/` and, if needed, in `src/source/nvml/`. Every `unsafe` block carries a `// SAFETY:` comment. Everywhere else `unsafe` code is denied.
- Do not call `unwrap()` or `expect()` in library code.
- Write the failing test first.
- Hold the coverage floors: 90% of lines and 80% of branches in the `smtop` crate.
- Mark every test module `#[cfg_attr(coverage_nightly, coverage(off))]`, under `#[cfg(test)]`, so the floors measure library code and not tests.
- The generated DCGM bindings (`src/source/dcgm/sys.rs`) and the call layer (`src/source/dcgm/api.rs`) are left out of coverage. Keep logic that can be tested without a GPU out of them.
- Regenerate the bindings with `cargo xtask bindgen`, which needs libclang. Never edit `sys.rs` by hand.
- Add no shell scripts. Automation is a `cargo xtask` subcommand.
- A new dependency needs a reason in its pull request and must pass `cargo deny`. Prefer the standard library and crates already in the dependency tree.

## Commits

Use Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`), one logical change per commit.

## Scope

- Edit only the files your task names.
- Ask for changes to shared files (`Cargo.toml`, `Cargo.lock`, `src/lib.rs`, `src/source/mod.rs`, `src/snapshot.rs`).
