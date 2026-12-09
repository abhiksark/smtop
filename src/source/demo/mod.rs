// src/source/demo/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Synthetic demo scenarios.

use std::time::SystemTime;

use crate::cli::Scenario;
use crate::snapshot::{
    Capacity, Clocks, DcgmStatus, GpuSample, Health, LinkSample, MigSample, Profiling, Reading,
    Snapshot,
};
use crate::source::{Source, SourceError};

const GIB: u64 = 1 << 30;
const NVLINK_LINKS: u8 = 18;
const NVLINK_MBPS: u32 = 25_000;
const MIG_SLICES: u32 = 7;
const MIG_GPUS: u32 = 2;

/// What the demo source simulates.
#[derive(Clone, Copy, Debug)]
pub struct DemoConfig {
    /// Workload to simulate; both scenarios return the same stub data for now.
    pub scenario: Scenario,
    /// Number of simulated GPUs.
    pub gpus: u8,
    /// Whether GPUs 0 and 1 are split into MIG slices.
    pub mig: bool,
}

/// A source that returns constant H100 values instead of reading a node.
#[derive(Debug)]
pub struct DemoSource {
    config: DemoConfig,
    profiling: bool,
}

impl DemoSource {
    /// Creates a demo source with profiling on.
    #[must_use]
    pub fn new(config: DemoConfig) -> Self {
        Self {
            config,
            profiling: true,
        }
    }

    fn gpu(&self, slot: u8) -> GpuSample {
        let index = u32::from(slot);
        let mig = self.config.mig && index < MIG_GPUS;
        let active = (0.55 + 0.05 * f32::from(slot)).min(0.95);
        let prof = if self.profiling {
            profiling(active)
        } else {
            Profiling::default()
        };
        let multi = self.config.gpus > 1;
        let nvlink = if multi {
            Reading::Value(1.0e9)
        } else {
            Reading::Unsupported
        };
        GpuSample {
            index,
            uuid: format!("GPU-0000{index:04x}-demo"),
            name: "NVIDIA H100 80GB HBM3".to_owned(),
            pci_bus_id: format!("00000000:{:02X}:00.0", 0x18 + index),
            nvml_visible: true,
            mig_enabled: mig,
            migs: if mig {
                (0..MIG_SLICES).map(|i| self.mig_slice(i, active)).collect()
            } else {
                Vec::new()
            },
            prof,
            pcie_tx_bytes_per_s: Reading::Value(2.0e9),
            pcie_rx_bytes_per_s: Reading::Value(1.5e9),
            nvlink_tx_bytes_per_s: nvlink,
            nvlink_rx_bytes_per_s: nvlink,
            links: if multi {
                (0..NVLINK_LINKS).map(link).collect()
            } else {
                Vec::new()
            },
            clocks: Clocks {
                sm_mhz: Reading::Value(1755),
                sm_max_mhz: Reading::Value(1980),
                mem_max_mhz: Reading::Value(2619),
                event_reasons: Reading::Value(0),
            },
            gpu_temp_c: Reading::Value(55.0),
            mem_temp_c: Reading::Value(60.0),
            power_w: Reading::Value(450.0),
            power_limit_w: Reading::Value(700.0),
            gpu_util: Reading::Value(active),
            fb_total_bytes: Reading::Value(80 * GIB),
            fb_used_bytes: Reading::Value(40 * GIB),
            health: Health::default(),
            caps: Capacity {
                nvlink_active_links: multi.then_some(u32::from(NVLINK_LINKS)),
                nvlink_link_speed_mbps: multi.then_some(NVLINK_MBPS),
                mem_bus_width_bits: Some(5120),
            },
        }
    }

    fn mig_slice(&self, gpu_instance: u32, active: f32) -> MigSample {
        MigSample {
            gpu_instance,
            profile: "1g.10gb".to_owned(),
            fb_total_bytes: Reading::Value(10 * GIB),
            fb_used_bytes: Reading::Value(5 * GIB),
            prof: if self.profiling {
                profiling(active)
            } else {
                Profiling::default()
            },
        }
    }
}

/// Profiling ratios with `sm_active` set to `active` and the rest derived from it.
fn profiling(active: f32) -> Profiling {
    Profiling {
        gr_engine: Reading::Value(active),
        sm_active: Reading::Value(active),
        sm_occupancy: Reading::Value(active * 0.5),
        tensor: Reading::Value(active * 0.6),
        dram: Reading::Value(active * 0.4),
        fp64: Reading::Value(0.0),
        fp32: Reading::Value(active * 0.1),
        fp16: Reading::Value(active * 0.5),
        int: Reading::Value(active * 0.05),
        tensor_imma: Reading::Value(0.0),
        tensor_hmma: Reading::Value(active * 0.6),
        tensor_dfma: Reading::Value(0.0),
    }
}

fn link(link: u8) -> LinkSample {
    LinkSample {
        link,
        tx_bytes_per_s: Reading::Value(5.0e7),
        rx_bytes_per_s: Reading::Value(5.0e7),
        flit_crc_errors: Reading::Value(0),
        data_crc_errors: Reading::Value(0),
        replay_errors: Reading::Value(0),
        recovery_errors: Reading::Value(0),
    }
}

impl Source for DemoSource {
    fn sample(&mut self) -> Result<Snapshot, SourceError> {
        Ok(Snapshot {
            taken_at: SystemTime::now(),
            dcgm: if self.profiling {
                DcgmStatus::Demo
            } else {
                DcgmStatus::ProfilingReleased
            },
            hostname: "demo-node".to_owned(),
            gpus: (0..self.config.gpus).map(|i| self.gpu(i)).collect(),
            ..Snapshot::default()
        })
    }

    fn set_profiling(&mut self, on: bool) -> Result<(), SourceError> {
        self.profiling = on;
        Ok(())
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::snapshot::{DcgmStatus, Profiling, Reading};

    fn cfg(gpus: u8, mig: bool) -> DemoConfig {
        DemoConfig {
            scenario: Scenario::Train,
            gpus,
            mig,
        }
    }

    #[test]
    fn eight_gpus() {
        let s = DemoSource::new(cfg(8, false)).sample().unwrap();
        assert_eq!(s.gpus.len(), 8);
        assert_eq!(
            s.gpus.iter().map(|g| g.index).collect::<Vec<_>>(),
            (0..8).collect::<Vec<_>>()
        );
        assert_eq!(s.dcgm, DcgmStatus::Demo);
        assert_eq!(s.hostname, "demo-node");
        assert!(
            s.gpus
                .iter()
                .all(|g| matches!(g.prof.sm_active, Reading::Value(v) if (0.0..=1.0).contains(&v)))
        );
        assert!(
            s.gpus
                .iter()
                .all(|g| g.uuid.starts_with("GPU-") && g.nvml_visible)
        );
    }

    #[test]
    fn mig_slices_on_gpus_0_and_1() {
        let s = DemoSource::new(cfg(8, true)).sample().unwrap();
        assert_eq!(s.gpus[0].migs.len(), 7);
        assert_eq!(s.gpus[1].migs.len(), 7);
        assert!(
            s.gpus[2..]
                .iter()
                .all(|g| g.migs.is_empty() && !g.mig_enabled)
        );
    }

    #[test]
    fn releasing_profiling_blanks_counters() {
        let mut d = DemoSource::new(cfg(2, false));
        d.set_profiling(false).unwrap();
        let s = d.sample().unwrap();
        assert_eq!(s.dcgm, DcgmStatus::ProfilingReleased);
        assert!(s.gpus.iter().all(|g| g.prof == Profiling::default()));
        d.set_profiling(true).unwrap();
        assert_eq!(d.sample().unwrap().dcgm, DcgmStatus::Demo);
    }

    #[test]
    fn one_gpu_has_no_nvlink() {
        let s = DemoSource::new(cfg(1, false)).sample().unwrap();
        assert!(s.gpus[0].links.is_empty());
        assert_eq!(s.gpus[0].nvlink_tx_bytes_per_s, Reading::Unsupported);
    }

    #[test]
    fn scenario_is_stored_and_infer_samples() {
        let mut d = DemoSource::new(DemoConfig {
            scenario: Scenario::Infer,
            gpus: 2,
            mig: false,
        });
        assert_eq!(d.sample().unwrap().gpus[1].links.len(), 18);
    }

    #[test]
    fn sm_active_is_capped_and_distinct() {
        let s = DemoSource::new(cfg(8, false)).sample().unwrap();
        let a: Vec<f32> = s
            .gpus
            .iter()
            .filter_map(|g| g.prof.sm_active.value())
            .collect();
        assert!(a.windows(2).all(|w| w[0] < w[1]));
        assert!(a.iter().all(|v| *v <= 0.95));
    }

    #[test]
    fn mig_slices_follow_profiling() {
        let mut d = DemoSource::new(cfg(1, true));
        assert!(
            d.sample().unwrap().gpus[0]
                .migs
                .iter()
                .all(|m| m.prof != Profiling::default())
        );
        d.set_profiling(false).unwrap();
        assert!(
            d.sample().unwrap().gpus[0]
                .migs
                .iter()
                .all(|m| m.prof == Profiling::default())
        );
    }
}
