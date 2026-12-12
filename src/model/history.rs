// src/model/history.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Per-`GPU`, per-`MIG`-slice, per-link, and host metric history rings.

use crate::model::capacity::DerivedCapacity;
use crate::model::ring::Ring;
use crate::snapshot::{GpuSample, HostSample, LinkSample, MigSample};

/// Selectable `GPU` metric for `Timeline` heat strips and job-average graphs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TimelineMetric {
    /// `SM` active fraction.
    #[default]
    SmActive,
    /// Tensor pipe active fraction.
    Tensor,
    /// `HBM` (`DRAM`) interface active fraction.
    Hbm,
    /// `NVLink` utilization fraction (`max(tx, rx) / capacity`).
    Nvlink,
    /// Power utilization fraction (`power_w / power_limit_w`).
    Power,
}

impl TimelineMetric {
    /// All five timeline metrics in display order.
    pub const ALL: [Self; 5] = [
        Self::SmActive,
        Self::Tensor,
        Self::Hbm,
        Self::Nvlink,
        Self::Power,
    ];

    /// Full display label (for example `"SM active"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SmActive => "SM active",
            Self::Tensor => "Tensor",
            Self::Hbm => "HBM bw",
            Self::Nvlink => "NVLink",
            Self::Power => "Power",
        }
    }

    /// Compact label for narrow columns (for example `"SM"`).
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::SmActive => "SM",
            Self::Tensor => "TC",
            Self::Hbm => "HBM",
            Self::Nvlink => "NVL",
            Self::Power => "Pwr",
        }
    }

    /// Advances to the next metric (`m` key), skipping `Nvlink` when `!has_nvlink`.
    #[must_use]
    pub const fn next(self, has_nvlink: bool) -> Self {
        match self {
            Self::SmActive => Self::Tensor,
            Self::Tensor => Self::Hbm,
            Self::Hbm => {
                if has_nvlink {
                    Self::Nvlink
                } else {
                    Self::Power
                }
            }
            Self::Nvlink => Self::Power,
            Self::Power => Self::SmActive,
        }
    }
}

/// 10-minute history rings for one `GPU`, preserving `None` gaps for `Blank` or `Reconnecting` ticks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuHistory {
    /// `SM` active ratio (`0.0..=1.0`).
    pub sm_active: Ring<Option<f32>>,
    /// `SM` warp occupancy ratio (`0.0..=1.0`).
    pub sm_occupancy: Ring<Option<f32>>,
    /// Tensor pipe active ratio (`0.0..=1.0`).
    pub tensor_active: Ring<Option<f32>>,
    /// `DRAM` (`HBM`) active ratio (`0.0..=1.0`).
    pub dram_active: Ring<Option<f32>>,
    /// `NVLink` utilization (`max(tx, rx) / nvlink_capacity`).
    pub nvlink_util: Ring<Option<f32>>,
    /// `NVLink` transmit utilization (`tx / nvlink_capacity`).
    pub nvlink_tx_util: Ring<Option<f32>>,
    /// `NVLink` receive utilization (`rx / nvlink_capacity`).
    pub nvlink_rx_util: Ring<Option<f32>>,
    /// `PCIe` transmit utilization (`pcie_tx / pcie_capacity`).
    pub pcie_tx_util: Ring<Option<f32>>,
    /// `PCIe` receive utilization (`pcie_rx / pcie_capacity`).
    pub pcie_rx_util: Ring<Option<f32>>,
    /// `PCIe` bidirectional max utilization (`max(pcie_tx, pcie_rx) / pcie_capacity`).
    pub pcie_util: Ring<Option<f32>>,
    /// Maximum non-tensor floating-point pipe active ratio (`max(fp16, fp32, fp64)`).
    pub fp_pipe_active: Ring<Option<f32>>,
    /// Integer pipe active ratio (`0.0..=1.0`).
    pub int_pipe_active: Ring<Option<f32>>,
    /// Power fraction (`power_w / power_limit_w`).
    pub power_util: Ring<Option<f32>>,
    /// Coarse `GPU` utilization (`DCGM` field 203).
    pub gpu_util: Ring<Option<f32>>,
    /// `SM` clock frequency in megahertz.
    pub sm_clock_mhz: Ring<Option<u32>>,
    /// Raw `NVLink` transmit throughput in bytes per second.
    pub nvlink_tx_bytes_per_s: Ring<Option<f64>>,
    /// Raw `NVLink` receive throughput in bytes per second.
    pub nvlink_rx_bytes_per_s: Ring<Option<f64>>,
    /// Raw `PCIe` transmit throughput in bytes per second.
    pub pcie_tx_bytes_per_s: Ring<Option<f64>>,
    /// Raw `PCIe` receive throughput in bytes per second.
    pub pcie_rx_bytes_per_s: Ring<Option<f64>>,
    /// Raw power draw in watts.
    pub power_w: Ring<Option<f32>>,
    /// `GPU` temperature in degrees Celsius.
    pub gpu_temp_c: Ring<Option<f32>>,
    /// Used framebuffer memory in bytes.
    pub fb_used_bytes: Ring<Option<u64>>,
    /// Clock throttle event reason bitmask.
    pub event_reasons: Ring<Option<u64>>,
    /// Cumulative `PCIe` replay counter.
    pub pcie_replays: Ring<Option<u64>>,
}

impl GpuHistory {
    pub(super) fn keep_last(&mut self, len: usize) {
        self.sm_active.keep_last(len);
        self.sm_occupancy.keep_last(len);
        self.tensor_active.keep_last(len);
        self.dram_active.keep_last(len);
        self.nvlink_util.keep_last(len);
        self.nvlink_tx_util.keep_last(len);
        self.nvlink_rx_util.keep_last(len);
        self.pcie_tx_util.keep_last(len);
        self.pcie_rx_util.keep_last(len);
        self.pcie_util.keep_last(len);
        self.fp_pipe_active.keep_last(len);
        self.int_pipe_active.keep_last(len);
        self.power_util.keep_last(len);
        self.gpu_util.keep_last(len);
        self.sm_clock_mhz.keep_last(len);
        self.nvlink_tx_bytes_per_s.keep_last(len);
        self.nvlink_rx_bytes_per_s.keep_last(len);
        self.pcie_tx_bytes_per_s.keep_last(len);
        self.pcie_rx_bytes_per_s.keep_last(len);
        self.power_w.keep_last(len);
        self.gpu_temp_c.keep_last(len);
        self.fb_used_bytes.keep_last(len);
        self.event_reasons.keep_last(len);
        self.pcie_replays.keep_last(len);
    }

    /// Returns the normalized `[0.0, 1.0]` ring corresponding to `metric`.
    #[must_use]
    pub const fn metric(&self, metric: TimelineMetric) -> &Ring<Option<f32>> {
        match metric {
            TimelineMetric::SmActive => &self.sm_active,
            TimelineMetric::Tensor => &self.tensor_active,
            TimelineMetric::Hbm => &self.dram_active,
            TimelineMetric::Nvlink => &self.nvlink_util,
            TimelineMetric::Power => &self.power_util,
        }
    }

    /// Appends one `None` gap across all rings (used while `DCGM` is reconnecting).
    pub fn push_gap(&mut self) {
        self.sm_active.push(None);
        self.sm_occupancy.push(None);
        self.tensor_active.push(None);
        self.dram_active.push(None);
        self.nvlink_util.push(None);
        self.nvlink_tx_util.push(None);
        self.nvlink_rx_util.push(None);
        self.pcie_tx_util.push(None);
        self.pcie_rx_util.push(None);
        self.pcie_util.push(None);
        self.fp_pipe_active.push(None);
        self.int_pipe_active.push(None);
        self.power_util.push(None);
        self.gpu_util.push(None);
        self.sm_clock_mhz.push(None);
        self.nvlink_tx_bytes_per_s.push(None);
        self.nvlink_rx_bytes_per_s.push(None);
        self.pcie_tx_bytes_per_s.push(None);
        self.pcie_rx_bytes_per_s.push(None);
        self.power_w.push(None);
        self.gpu_temp_c.push(None);
        self.fb_used_bytes.push(None);
        self.event_reasons.push(None);
        self.pcie_replays.push(None);
    }

    /// Appends a live `GpuSample` using `caps` to compute normalized bandwidth ratios.
    #[allow(clippy::cast_possible_truncation)]
    pub fn push_sample(&mut self, gpu: &GpuSample, caps: &DerivedCapacity) {
        self.sm_active.push(gpu.prof.sm_active.value());
        self.sm_occupancy.push(gpu.prof.sm_occupancy.value());
        self.tensor_active.push(gpu.prof.tensor.value());
        self.dram_active.push(gpu.prof.dram.value());
        self.gpu_util.push(gpu.gpu_util.value());
        self.sm_clock_mhz.push(gpu.clocks.sm_mhz.value());
        let fp_max = [
            gpu.prof.fp16.value(),
            gpu.prof.fp32.value(),
            gpu.prof.fp64.value(),
        ]
        .into_iter()
        .flatten()
        .reduce(f32::max);
        self.fp_pipe_active.push(fp_max);
        self.int_pipe_active.push(gpu.prof.int.value());

        let nv_tx = gpu.nvlink_tx_bytes_per_s.value();
        let nv_rx = gpu.nvlink_rx_bytes_per_s.value();
        self.nvlink_tx_bytes_per_s.push(nv_tx);
        self.nvlink_rx_bytes_per_s.push(nv_rx);

        let nv_cap = caps.nvlink_capacity_bytes_per_s.filter(|&c| c > 0.0);
        self.nvlink_tx_util.push(ratio_f64_to_f32(nv_tx, nv_cap));
        self.nvlink_rx_util.push(ratio_f64_to_f32(nv_rx, nv_cap));
        let nv_max = match (nv_tx, nv_rx) {
            (Some(t), Some(r)) => Some(t.max(r)),
            (Some(t), None) => Some(t),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        };
        self.nvlink_util.push(ratio_f64_to_f32(nv_max, nv_cap));

        let pcie_tx = gpu.pcie_tx_bytes_per_s.value();
        let pcie_rx = gpu.pcie_rx_bytes_per_s.value();
        self.pcie_tx_bytes_per_s.push(pcie_tx);
        self.pcie_rx_bytes_per_s.push(pcie_rx);
        let pcie_cap = caps.pcie_capacity_bytes_per_s.filter(|&c| c > 0.0);
        self.pcie_tx_util.push(ratio_f64_to_f32(pcie_tx, pcie_cap));
        self.pcie_rx_util.push(ratio_f64_to_f32(pcie_rx, pcie_cap));
        let pcie_max = match (pcie_tx, pcie_rx) {
            (Some(t), Some(r)) => Some(t.max(r)),
            (Some(t), None) => Some(t),
            (None, Some(r)) => Some(r),
            (None, None) => None,
        };
        self.pcie_util.push(ratio_f64_to_f32(pcie_max, pcie_cap));

        let pwr = gpu.power_w.value();
        let lim = gpu.power_limit_w.value().filter(|&l| l > 0.0);
        self.power_w.push(pwr);
        self.power_util
            .push(pwr.zip(lim).map(|(p, l)| (p / l).max(0.0)));

        self.gpu_temp_c.push(gpu.gpu_temp_c.value());
        self.fb_used_bytes.push(gpu.fb_used_bytes.value());
        self.event_reasons.push(gpu.clocks.event_reasons.value());
        self.pcie_replays.push(gpu.health.pcie_replays.value());
    }
}

#[allow(clippy::cast_possible_truncation)]
fn ratio_f64_to_f32(numer: Option<f64>, denom: Option<f64>) -> Option<f32> {
    match (numer, denom) {
        (Some(n), Some(d)) if d > 0.0 => Some(((n / d) as f32).max(0.0)),
        _ => None,
    }
}

/// 10-minute history rings for one `MIG` slice.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MigHistory {
    /// Slice `SM` active ratio.
    pub sm_active: Ring<Option<f32>>,
    /// Slice `SM` occupancy ratio.
    pub sm_occupancy: Ring<Option<f32>>,
    /// Slice tensor pipe active ratio.
    pub tensor_active: Ring<Option<f32>>,
    /// Slice `DRAM` (`HBM`) active ratio.
    pub dram_active: Ring<Option<f32>>,
    /// Slice used framebuffer memory in bytes.
    pub fb_used_bytes: Ring<Option<u64>>,
    /// Slice total framebuffer memory in bytes.
    pub fb_total_bytes: Ring<Option<u64>>,
}

impl MigHistory {
    pub(super) fn keep_last(&mut self, len: usize) {
        self.sm_active.keep_last(len);
        self.sm_occupancy.keep_last(len);
        self.tensor_active.keep_last(len);
        self.dram_active.keep_last(len);
        self.fb_used_bytes.keep_last(len);
        self.fb_total_bytes.keep_last(len);
    }

    /// Appends one `None` gap across all slice rings.
    pub fn push_gap(&mut self) {
        self.sm_active.push(None);
        self.sm_occupancy.push(None);
        self.tensor_active.push(None);
        self.dram_active.push(None);
        self.fb_used_bytes.push(None);
        self.fb_total_bytes.push(None);
    }

    /// Appends a live `MigSample`.
    pub fn push_sample(&mut self, mig: &MigSample) {
        self.sm_active.push(mig.prof.sm_active.value());
        self.sm_occupancy.push(mig.prof.sm_occupancy.value());
        self.tensor_active.push(mig.prof.tensor.value());
        self.dram_active.push(mig.prof.dram.value());
        self.fb_used_bytes.push(mig.fb_used_bytes.value());
        self.fb_total_bytes.push(mig.fb_total_bytes.value());
    }
}

/// Cumulative `NVLink` error counter history for one link on one `GPU`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LinkCounterHistory {
    /// Cumulative flit `CRC` errors.
    pub flit_crc_errors: Ring<Option<u64>>,
    /// Cumulative data `CRC` errors.
    pub data_crc_errors: Ring<Option<u64>>,
    /// Cumulative replay errors.
    pub replay_errors: Ring<Option<u64>>,
    /// Cumulative recovery errors.
    pub recovery_errors: Ring<Option<u64>>,
}

impl LinkCounterHistory {
    pub(super) fn keep_last(&mut self, len: usize) {
        self.flit_crc_errors.keep_last(len);
        self.data_crc_errors.keep_last(len);
        self.replay_errors.keep_last(len);
        self.recovery_errors.keep_last(len);
    }

    /// Appends `None` gaps across all four cumulative error counter rings.
    pub fn push_gap(&mut self) {
        self.flit_crc_errors.push(None);
        self.data_crc_errors.push(None);
        self.replay_errors.push(None);
        self.recovery_errors.push(None);
    }

    /// Appends one `LinkSample`'s error counters.
    pub fn push_sample(&mut self, sample: &LinkSample) {
        self.flit_crc_errors.push(sample.flit_crc_errors.value());
        self.data_crc_errors.push(sample.data_crc_errors.value());
        self.replay_errors.push(sample.replay_errors.value());
        self.recovery_errors.push(sample.recovery_errors.value());
    }
}

/// 10-minute history rings for host `CPU`, `RAM`, disk, and aggregate `NIC` throughput.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostHistory {
    /// Host `CPU` busy fraction (`0.0..=1.0`).
    pub cpu_busy: Ring<f32>,
    /// Host `RAM` in use in bytes.
    pub ram_used_bytes: Ring<u64>,
    /// Total host `RAM` in bytes.
    pub ram_total_bytes: Ring<u64>,
    /// Host `RAM` utilization fraction (`0.0..=1.0`).
    pub ram_util: Ring<f32>,
    /// Whole-disk read throughput in bytes per second.
    pub disk_read_bytes_per_s: Ring<f64>,
    /// Whole-disk write throughput in bytes per second.
    pub disk_write_bytes_per_s: Ring<f64>,
    /// Summed `NIC` transmit throughput in bytes per second.
    pub nic_tx_bytes_per_s: Ring<f64>,
    /// Summed `NIC` receive throughput in bytes per second.
    pub nic_rx_bytes_per_s: Ring<f64>,
    /// Summed bidirectional `NIC` throughput (`tx + rx`) in bytes per second.
    pub nic_total_bytes_per_s: Ring<f64>,
}

impl HostHistory {
    pub(super) fn keep_last(&mut self, len: usize) {
        self.cpu_busy.keep_last(len);
        self.ram_used_bytes.keep_last(len);
        self.ram_total_bytes.keep_last(len);
        self.ram_util.keep_last(len);
        self.disk_read_bytes_per_s.keep_last(len);
        self.disk_write_bytes_per_s.keep_last(len);
        self.nic_tx_bytes_per_s.keep_last(len);
        self.nic_rx_bytes_per_s.keep_last(len);
        self.nic_total_bytes_per_s.keep_last(len);
    }

    /// Appends one `HostSample` to all host rings.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn push_sample(&mut self, host: &HostSample) {
        self.cpu_busy.push(host.cpu_busy);
        self.ram_used_bytes.push(host.ram_used_bytes);
        self.ram_total_bytes.push(host.ram_total_bytes);
        let ram_frac = if host.ram_total_bytes > 0 {
            ((host.ram_used_bytes as f64) / (host.ram_total_bytes as f64)) as f32
        } else {
            0.0
        };
        self.ram_util.push(ram_frac);
        self.disk_read_bytes_per_s.push(host.disk_read_bytes_per_s);
        self.disk_write_bytes_per_s
            .push(host.disk_write_bytes_per_s);

        let nic_tx: f64 = host.nics.iter().map(|n| n.tx_bytes_per_s).sum();
        let nic_rx: f64 = host.nics.iter().map(|n| n.rx_bytes_per_s).sum();
        self.nic_tx_bytes_per_s.push(nic_tx);
        self.nic_rx_bytes_per_s.push(nic_rx);
        self.nic_total_bytes_per_s.push(nic_tx + nic_rx);
    }
}
