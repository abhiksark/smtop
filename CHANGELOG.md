<!-- CHANGELOG.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-16

### Changed

- Promote `0.2.0-rc.1` to the stable `0.2.0` release on GitHub Releases and crates.io, with the three yanked `serde` `1.0.229` lockfile pins updated to `1.0.230`.

## [0.2.0-rc.1] - 2026-12-12

### Added

- Overview, Detail and Why now identify ranks that lag behind their peers and explain likely causes, including throttling, link errors and load imbalance.
- Alerts now report sustained rank stalls and collective spin-waits. Ranks on separate MIG slices of the same GPU can raise independent alerts.

### Fixed

- History, idle warnings, stall detection and counter rates use elapsed time across polling intervals. A new job no longer inherits the previous job's history or idle time.
- Commands sharing a Slurm parent keep separate, stable identities. Unmapped processes stay separate, and jobs sharing a GPU no longer each receive its full memory total.
- DCGM discovers new MIG slices and retries failed watches. A valid slice reading counts even when the parent GPU has no profiling data.
- Incomplete NVML queries preserve known processes and flag missing data. Aggregate NVLink readings remain visible without estimated per-link values.
- Wrapped alerts keep the selection visible. Cleared alerts are labeled during retention, and failed profiling toggles preserve the last confirmed state.
- Inactive InfiniBand ports no longer hide active Ethernet interfaces.

### Rust API changes

- Update exhaustive matches on `AlertKey` for `JobStraggler`, `JobSpinWait` and `GpuSpinWait`, and on `HintKind` for `ThermalSlowdown` and `SpinWait`.
- When constructing a `Job`, initialize `stragglers` and `spin_wait_gpus` with empty vectors. `GpuHistory`, `HintMedians` and `WhyReport` also have new fields.
- `HISTORY_LEN` is now 6,000, the maximum number of observations in ten minutes at 100 ms intervals. Use `Model::timestamps()` to determine the actual time span.

## [0.1.0] - 2026-12-11

### Changed

- First non-prerelease `0.1.0` release on GitHub Releases and crates.io (`cargo install --locked smtop` and `cargo binstall smtop`), following multi-node DCGM 4, NVML, PCIe/NVLink, Slurm/container job-grouping, and OpenSSF Scorecard hardening across `0.1.0-alpha.1` through `0.1.0-alpha.4`.

## [0.1.0-alpha.4] - 2026-12-11

### Added

- Automated publishing to crates.io, `cargo-binstall` binary installation metadata, and Sigstore build-provenance attestation bundles on GitHub Release archives.

### Fixed

- Completed uncorrectable HBM row remaps (`retired_pages_pending == false`) now report `GPU{i} 1 row remapped` / `GPU{i} {n} rows remapped` instead of `GPU{i} row remap pending`.
- Non-interactive invocations (such as `ssh <node> smtop` without `-t`) now fail immediately before DCGM initialization with actionable terminal guidance (`ssh -t <node> smtop` or `srun --pty smtop`) instead of a raw `os error 6`.
- `Processes` right-preserves trailing ` (rank N)` badges when ellipsizing long multi-rank command lines.
- GPU-less hosts with `libdcgm.so.4` installed (such as cluster login or head nodes) now report `No NVIDIA driver or GPUs found on this host. Run smtop on a GPU node, or pass --demo.` instead of suggesting `sudo systemctl start nvidia-dcgm`.
- Medium-width terminal headers retain `counters released` and `profiling paused` instead of collapsing to `DCGM ✓`.
- The minimum-size prompt steps down to `minimum size` / `min size` below 20 columns instead of mid-phrase clipping `smtop needs at…`.

## [0.1.0-alpha.3] - 2026-12-11

### Fixed

- NVLink per-link speed falls back to `NVML_FI_DEV_NVLINK_GET_SPEED` when `NVML_FI_DEV_NVLINK_SPEED_MBPS_COMMON` returns `NotSupported` (such as on H100 with driver 580+), restoring NVLink utilization percentages and peak bandwidth headings across `Overview`, `Links`, `Detail`, and `Why`.
- PCIe switch grouping keys on the top-level upstream bridge below the CPU root port (`bdfs[1]`), keeping GPUs and InfiniBand HCAs under multi-tier switches (such as Broadcom `PEX890xx` on HGX H100) in one `PXB` switch group, omitting trailing dashes when a switch has no NICs, and falling back to compact `→` notation before truncating long NIC names.
- Job grouping stops its ancestor walk at Slurm and container supervisors (`slurmstepd`, `srun`, `enroot`, `apptainer`, `singularity`), preserves known ML launcher parents (`vllm`, `sglang`, `torchrun`, `deepspeed`, `accelerate`) on single-GPU jobs, shortens `sglang` (`--model-path`), `llama-server` (`-m`), and `accelerate launch` command lines accurately across boolean flags, and shows the worker title or rank on `Detail`'s `on this gpu` line.
- `Processes` always keeps a one-cell gap after `PID` and adds wider column steps for 7-digit Linux PIDs and longer user names.
- `Overview`'s host panel groups mixed NIC link speeds (for example `8×400G + 1×200G`) instead of multiplying the interface count by the first NIC's rate.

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

[Unreleased]: https://github.com/abhiksark/smtop/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/abhiksark/smtop/compare/v0.2.0-rc.1...v0.2.0
[0.2.0-rc.1]: https://github.com/abhiksark/smtop/compare/v0.1.0...v0.2.0-rc.1
[0.1.0]: https://github.com/abhiksark/smtop/compare/v0.1.0-alpha.4...v0.1.0
[0.1.0-alpha.4]: https://github.com/abhiksark/smtop/compare/v0.1.0-alpha.3...v0.1.0-alpha.4
[0.1.0-alpha.3]: https://github.com/abhiksark/smtop/compare/v0.1.0-alpha.2...v0.1.0-alpha.3
[0.1.0-alpha.2]: https://github.com/abhiksark/smtop/compare/v0.1.0-alpha.1...v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/abhiksark/smtop/releases/tag/v0.1.0-alpha.1
