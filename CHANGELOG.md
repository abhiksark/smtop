<!-- CHANGELOG.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-alpha.2] - 2026-12-10

### Added

- Interactive terminal monitor combining DCGM 4 profiling and device watches, NVML process and capacity enrichment, and Linux `/proc` and `/sys` host and PCIe/NUMA topology readers, with automatic DCGM host-engine reconnection and responsive layouts down to `40 × 10` cells.
- Seven keyboard- and mouse-driven views: `Overview` (`1`), `Timeline` (`2`), `Links` (`3`), `Processes` (`4`), per-GPU `Detail` (`Enter`), `Why` hint explanation (`?`), and `Alerts` (`a`).
- Per-GPU bottleneck hints from 10-second counter medians, multi-rank job grouping (`torchrun`, `vLLM`, dataloader workers), within-job straggler markers, synchronized-idle and checkpointing timeline notes, and rolling alerts with 60-second hold.
- Live profiling counter release and retake (`p`) so Nsight tools can run alongside smtop, display pause (`Space`) with uninterrupted background sampling, and three color schemes (`--colors metric|heat|state`, cycled with `c`, defaulting to `metric`).
- Built-in `--demo [train|infer]` synthetic simulator with `--gpus <1..8>` and `--mig` options for running smtop without NVIDIA hardware or DCGM.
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

[Unreleased]: https://github.com/abhiksark/smtop/compare/v0.1.0-alpha.2...HEAD
[0.1.0-alpha.2]: https://github.com/abhiksark/smtop/compare/v0.1.0-alpha.1...v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/abhiksark/smtop/releases/tag/v0.1.0-alpha.1
