<!-- CONTRIBUTING.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# Contributing to smtop

Thank you for your interest in smtop. This guide covers how to build the project, the rules the code follows, and what a change needs before it is merged. Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Build and test

The repository pins its toolchain in `rust-toolchain.toml` (Rust 1.95.0). The minimum supported Rust version is 1.88.

Run every check with one command:

```
cargo xtask ci
```

It runs formatting, clippy, tests, documentation, `cargo deny`, the file header check and coverage. Individual checks are also available:

- `cargo xtask headers` checks the file headers.
- `cargo xtask coverage` checks the coverage floors.
- `cargo xtask glibc-check <binary>` checks that a binary needs glibc 2.28 or older.
- `cargo xtask package <binary> <tag> <out-dir>` builds a release archive and its checksum.

`cargo xtask ci` needs:

- `cargo-llvm-cov` 0.9.4 and `cargo-deny`: install them with `cargo install --locked cargo-llvm-cov@0.9.4 cargo-deny`.
- A pinned nightly toolchain with `llvm-tools-preview`: `cargo xtask coverage` installs it with `rustup`.

## Code rules

- Every Rust, TOML, Markdown and YAML file, and `.gitignore`, starts with a three-line header: the repository-relative path, `SPDX-License-Identifier: Apache-2.0`, and `SPDX-FileCopyrightText: 2026 The smtop authors`, in the file's own comment syntax. `cargo xtask headers` enforces it.
- Lints are set workspace-wide. Clippy `pedantic` is on, and CI runs clippy with `-D warnings`.
- `unsafe` code is allowed only in `src/source/dcgm/` and, if needed, in `src/source/nvml/`. Every `unsafe` block carries a `// SAFETY:` comment. Everywhere else `unsafe` code is denied.
- Library code does not call `unwrap()` or `expect()`. Tests may.
- Tests come first: write the failing test, then the code that passes it.
- Coverage floors for the `smtop` crate are 90% of lines and 80% of branches. Keep `main.rs` to one line and put system access behind traits that tests can fake.
- The floors measure library code, not tests. Mark every test module `#[cfg_attr(coverage_nightly, coverage(off))]`, under `#[cfg(test)]`.
- The generated DCGM bindings (`src/source/dcgm/sys.rs`) and the call layer (`src/source/dcgm/api.rs`) are left out of coverage. Keep logic that can be tested without a GPU out of them.
- Regenerate the bindings with `cargo xtask bindgen`, which needs libclang. Never edit `sys.rs` by hand.
- The repository contains no shell scripts. Automation is a `cargo xtask` subcommand.
- A new dependency needs a reason in its pull request and must pass `cargo deny`. Prefer the standard library and crates already in the dependency tree.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `test:`, `chore:` or `ci:`. Make one logical change per commit.

## Review and acceptance

A pull request is merged when all of the following hold:

- CI is green.
- Every behavior change has tests.
- The coverage floors are held.
- One maintainer has approved it.

## Testing on a GPU node

If you have access to a node with NVIDIA datacenter GPUs, run `smtop doctor` and attach its report to the issue you are working on. Check the report first: it lists the command lines of GPU processes.

## Good first issues

Issues suitable for a first contribution are labelled `good first issue`.
