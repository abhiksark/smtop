<!-- README.md -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# smtop

[![CI](https://img.shields.io/github/actions/workflow/status/abhiksark/smtop/ci.yml?branch=main&label=CI)](https://github.com/abhiksark/smtop/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/smtop)](https://crates.io/crates/smtop)
[![Release](https://img.shields.io/github/v/release/abhiksark/smtop?label=release)](https://github.com/abhiksark/smtop/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![MSRV: 1.88+](https://img.shields.io/badge/MSRV-1.88%2B-orange)](https://www.rust-lang.org)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/abhiksark/smtop/badge)](https://scorecard.dev/viewer/?uri=github.com/abhiksark/smtop)

A terminal monitor for NVIDIA datacenter GPUs (A100, H100, B200) that shows how much of each chip is doing work, not only whether it is busy.

![smtop Overview showing activity, bandwidth, and memory across eight simulated H100 GPUs, with alerts and history for a training job](docs/screenshots/overview.png)

*Overview from the built-in training demo.* [See the other views](#screenshots).

## Why smtop

The "GPU utilization" figure reported by `nvidia-smi` and `nvtop` says only that at least one kernel ran during the sample period. It does not say how much of the GPU did useful work, so a node can report 100% utilization while most of its streaming multiprocessors or tensor cores sit idle.

smtop reads the profiling counters exposed by NVIDIA DCGM 4 together with NVML and Linux `/proc` and `/sys`:

- SM active and SM occupancy
- tensor-core activity (aggregate and per-pipe HMMA, IMMA, DFMA, FP8+)
- HBM (DRAM) bandwidth utilization
- PCIe, NVLink (aggregate and per-link throughput and error rates), and host InfiniBand/Ethernet NIC traffic
- clocks, throttle reasons, power, temperatures, ECC, row remaps, and XID events

It presents 10 minutes of rolling history per GPU, per MIG slice, and per grouped multi-rank job (such as `torchrun` or `vLLM`), alongside plain-language bottleneck hints backed by 10-second medians and rolling alerts.

For multi-rank workloads, smtop also flags stragglers and collective barrier stalls:

- within-job straggler attribution (`◆`) compares ranks across multi-GPU and multi-slice MIG jobs against their peers, flagging diverging or periodically stalling GPUs and reporting the likely cause (power-cap or thermal clock throttling with GPU vs. peer MHz, clock deficit, rising NVLink errors, PCIe link degradation, host/CPU rank stall, a rank staying busy while peers wait, or load skew) in **Overview**, **Why** (`?`), and sustained alerts
- collective barrier `spin-wait` detection catches GPUs where SMs spin in barrier polling (from 1-block `100%`-utilization polls up to multi-channel NCCL waits) while tensor, FP/INT compute pipes, HBM, NVLink, and PCIe traffic stay near zero

## Usage

Monitor the local GPU node (1-second default interval):

```sh
smtop
smtop --interval 0.5 --colors metric
```

Try the interface without NVIDIA hardware or DCGM using synthetic workloads:

```sh
smtop --demo
smtop --demo infer --gpus 8 --mig
```

Print a diagnostic node report for bug reports:

```sh
smtop doctor
```

If you run `smtop doctor` to report a problem, check the output before sharing it: the report lists the command lines of GPU processes.

### Flags

| Flag | Description |
|---|---|
| `--interval <SECONDS>` | Seconds between samples, from `0.1` to `60` (default `1.0`). |
| `--colors <SCHEME>` | Value-to-color mapping: `metric` (default, one hue per subsystem), `heat` (cool-to-hot load gradient), or `state` (neutral bars with warnings and errors highlighted). |
| `--demo [train\|infer]` | Run on deterministic synthetic data (`train` default, or `infer`). |
| `--gpus <1..8>` | Number of simulated GPUs in `--demo` mode (default `8`). |
| `--mig` | Simulate MIG slices on GPUs 0 and 1 in `--demo` mode. |
| `--media` | Show optional video encoder/decoder (`NVENC`/`NVDEC`) utilization columns and pipes (also toggleable at runtime with `e`). |

### Views and keys

| Key / Mouse | Action |
|---|---|
| `1` – `4` (or click tab) | Switch to **Overview**, **Timeline**, **Links**, or **Processes**. |
| `↑` `↓` or `k` `j` (or scroll) | Select a GPU (job-level graphs and notes follow the selected GPU's job). |
| `Enter` (or double-click row) | Open **GPU detail** (braille history graphs, clocks and throttle reasons, compute pipes, health). |
| `Esc` | Go back in the view stack. |
| `?` | Toggle **Why**, showing the matched rule, 10-second median numbers, and within-job peer comparison behind the selected GPU's hint. |
| `a` (or click `+N more`) | Toggle **Alerts**, listing active and 60-second retained alerts in full sentences. |
| `m` (or click Timeline metric) | Cycle the **Timeline** heat-strip metric (`SM active`, `Tensor`, `HBM bw`, `NVLink`, `Power`). |
| `e` | Toggle optional video encoder/decoder (`NVENC`/`NVDEC`) utilization in Overview, GPU detail, and Processes. |
| `Space` | Pause the display while background sampling continues; unpausing jumps to the latest sample. |
| `c` | Cycle the color scheme (`metric` → `heat` → `state`). |
| `p` | Release or retake DCGM GPU profiling counters so Nsight Compute or Nsight Systems can profile without closing smtop. |
| `q` or `Ctrl-C` | Quit and clean up DCGM watches and groups. |

## Requirements

- Linux on x86_64 with glibc 2.28 or newer
- For live monitoring: an NVIDIA driver and DCGM 4 (`libdcgm.so.4`), with its host engine running (`sudo systemctl start nvidia-dcgm`)
- `--demo` runs anywhere on Linux without an NVIDIA driver or DCGM

## Install

### Crates.io

Install globally with Cargo (or download the prebuilt release binary with [`cargo-binstall`](https://github.com/cargo-bins/cargo-binstall)):

```sh
cargo install --locked smtop
# Or without compiling from source:
cargo binstall smtop
```

### From Git

Build and install the latest `main` (or a release tag) directly from GitHub:

```sh
cargo install --locked --git https://github.com/abhiksark/smtop
```

### Prebuilt binary (GitHub Releases)

Each release on [GitHub Releases](https://github.com/abhiksark/smtop/releases) provides an archive named `smtop-<tag>-x86_64-unknown-linux-gnu.tar.gz`, where `<tag>` is the release tag, for example `v0.2.0`.

1. Download the archive and its `.sha256` file from the latest release.
2. Verify the archive: `sha256sum -c smtop-<tag>-x86_64-unknown-linux-gnu.tar.gz.sha256`
3. Unpack it: `tar xzf smtop-<tag>-x86_64-unknown-linux-gnu.tar.gz`
4. Install it on your `PATH` (for example `install -Dm755 smtop-<tag>-x86_64-unknown-linux-gnu/smtop ~/.local/bin/smtop`), or run `./smtop-<tag>-x86_64-unknown-linux-gnu/smtop` directly.

## Screenshots

These captures use synthetic metrics from the built-in `train` and `infer` demos.

### Timeline

Compare SM activity across GPUs and correlate drops with host activity.

![smtop Timeline showing synchronized drops in SM activity across eight GPUs alongside CPU, disk, and network history](docs/screenshots/timeline.png)

### Links

Inspect NVLink throughput, per-link utilization, PCIe and NIC traffic, and host topology.

![smtop Links showing GPU transmit and receive rates, a per-link NVLink chart, and NUMA topology](docs/screenshots/links.png)

### Processes

See which inference jobs and worker processes are using each GPU.

![smtop Processes showing grouped inference replicas and the GPU memory used by their workers](docs/screenshots/processes.png)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports go through the process in [SECURITY.md](SECURITY.md).

## License

smtop is licensed under the [Apache License, Version 2.0](LICENSE). Unless you state otherwise, any contribution you submit for inclusion in smtop is licensed under the same terms, without additional terms or conditions.
