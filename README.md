<!-- README.md -->
<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->

# smtop

A terminal monitor for NVIDIA datacenter GPUs (A100, H100, B200) that will show how much of each chip is doing work, not only whether it is busy.

## Why smtop

The "GPU utilization" figure reported by `nvidia-smi` and `nvtop` says only that a kernel was running during the sample period. It does not say how much of the GPU did useful work, so a node can report 100% utilization while most of its streaming multiprocessors sit idle.

smtop is built to read the profiling counters exposed by NVIDIA DCGM, together with NVML:

- SM active and SM occupancy
- tensor-core activity
- DRAM bandwidth
- PCIe and NVLink traffic

It will show them per GPU, per MIG slice and per process in a btop-style terminal interface, so an engineer on a training or inference node can see at a glance whether the GPUs are doing real work. A planned `--demo` mode will run the interface without a GPU.

## Status

smtop is pre-alpha. Only `smtop doctor` works today: it prints a report about the node (GPUs, driver, DCGM, exporters) for the developers. The monitoring interface is not released yet.

## Requirements

- Linux on x86_64 with glibc 2.28 or newer
- An NVIDIA driver
- DCGM 4, with its host engine running

## Install

Each release on [GitHub Releases](https://github.com/abhiksark/smtop/releases) has an archive named `smtop-<tag>-x86_64-unknown-linux-gnu.tar.gz`, where `<tag>` is the release tag, for example `v0.1.0-alpha.1`.

1. Download the archive and its `.sha256` file from the latest release.
2. Verify the archive: `sha256sum -c smtop-<tag>-x86_64-unknown-linux-gnu.tar.gz.sha256`
3. Unpack it: `tar xzf smtop-<tag>-x86_64-unknown-linux-gnu.tar.gz`
4. Enter its directory: `cd smtop-<tag>-x86_64-unknown-linux-gnu`
5. Run the node report: `./smtop doctor`

If you run `smtop doctor` to report a problem, check the output before sharing it. The report lists the command lines of GPU processes.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports go through the process in [SECURITY.md](SECURITY.md).

## License

smtop is dual-licensed under either of

- [MIT license](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option. Unless you state otherwise, any contribution you submit for inclusion in smtop is licensed as above, without additional terms or conditions.
