<!-- CHANGELOG.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `smtop doctor` checks that smtop's own DCGM calls work against the host engine.

### Changed

- smtop is now licensed under Apache-2.0 only. Releases up to 0.1.0-alpha.1 remain available under MIT OR Apache-2.0.

### Fixed

- smtop no longer panics when it cannot write to standard error, and a failed write to standard output now prints the reason.
- `smtop doctor` no longer spends two more minutes sampling field groups when the DCGM host engine does not answer.

## [0.1.0-alpha.1] - 2026-12-09

### Added

- The repository foundation: build tooling, continuous integration, license, contribution and security documents.
- `smtop doctor`, which prints a node report to attach to bug reports.

[Unreleased]: https://github.com/abhiksark/smtop/compare/v0.1.0-alpha.1...HEAD
[0.1.0-alpha.1]: https://github.com/abhiksark/smtop/releases/tag/v0.1.0-alpha.1
