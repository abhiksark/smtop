// src/source/demo/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Deterministic synthetic demo scenarios for training, inference, and `MIG`.

mod gpu;
mod host;
mod rng;

use std::time::{Duration, SystemTime};

use crate::cli::Scenario;
use crate::snapshot::{DcgmStatus, Snapshot};
use crate::source::{Source, SourceError};

use self::rng::Rng;

/// Fixed base timestamp so simulated ticks advance deterministically at 1 Hz.
const BASE_EPOCH_SECS: u64 = 1_765_300_800;

/// Initial load levels for up to four inference replicas.
const INITIAL_REPLICA_LOADS: [f32; 4] = [0.60, 0.45, 0.75, 0.40];

/// Configuration for the synthetic [`DemoSource`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DemoConfig {
    /// Workload scenario to simulate.
    pub scenario: Scenario,
    /// Number of simulated GPUs (`1..=8`).
    pub gpus: u8,
    /// Whether GPUs 0 and 1 are split into `MIG` slices.
    pub mig: bool,
}

/// Deterministic synthetic node simulator for `--demo`.
#[derive(Debug)]
pub struct DemoSource {
    config: DemoConfig,
    profiling: bool,
    tick: u64,
    rng: Rng,
    replica_loads: [f32; 4],
}

impl DemoSource {
    /// Creates a deterministic demo source with profiling counters enabled.
    #[must_use]
    pub fn new(config: DemoConfig) -> Self {
        let mut replica_loads = INITIAL_REPLICA_LOADS;
        let rep_count = gpu::infer_replica_count(config);
        if rep_count >= 2 {
            replica_loads[usize::from(rep_count - 1) & 3] = 0.0;
        }
        Self {
            config,
            profiling: true,
            tick: 0,
            rng: Rng::from_config(config.scenario, config.gpus, config.mig),
            replica_loads,
        }
    }

    /// Returns the number of ticks sampled so far.
    #[must_use]
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Advances the simulator by `ticks` steps, matching `ticks` calls to
    /// [`Source::sample`].
    pub fn advance(&mut self, ticks: usize) {
        for _ in 0..ticks {
            let _ = self.next_snapshot();
        }
    }

    fn step_replica_loads(&mut self) {
        if self.config.scenario != Scenario::Infer {
            return;
        }
        let rep_count = gpu::infer_replica_count(self.config);
        for r in 0..rep_count {
            let idx = usize::from(r) & 3;
            let is_idle = rep_count >= 2 && r + 1 == rep_count;
            if is_idle {
                self.replica_loads[idx] = 0.0;
            } else {
                let burst_up = if self.rng.chance(0.06) { 0.50 } else { 0.0 };
                let burst_down = if self.rng.chance(0.06) { 0.40 } else { 0.0 };
                let delta = self.rng.signed_f32() * 0.30 + burst_up - burst_down;
                self.replica_loads[idx] = (self.replica_loads[idx] + delta).clamp(0.04, 1.0);
            }
        }
    }

    fn next_snapshot(&mut self) -> Snapshot {
        let current_tick = self.tick;
        self.step_replica_loads();

        let synthesized: Vec<gpu::SynthesizedGpu> = (0..self.config.gpus)
            .map(|slot| {
                gpu::sample_gpu(
                    self.config,
                    self.profiling,
                    current_tick,
                    slot,
                    &self.replica_loads,
                    &mut self.rng,
                )
            })
            .collect();

        let (host_sample, processes) = host::sample_host_and_processes(
            self.config,
            current_tick,
            &synthesized,
            &self.replica_loads,
            &mut self.rng,
        );
        let gpus = synthesized.into_iter().map(|g| g.sample).collect();

        self.tick = self.tick.saturating_add(1);

        Snapshot {
            taken_at: SystemTime::UNIX_EPOCH
                + Duration::from_secs(BASE_EPOCH_SECS.saturating_add(current_tick)),
            dcgm: if self.profiling {
                DcgmStatus::Demo
            } else {
                DcgmStatus::ProfilingReleased
            },
            hostname: "demo-node".to_owned(),
            gpus,
            processes,
            host: host_sample,
        }
    }
}

impl Source for DemoSource {
    fn sample(&mut self) -> Result<Snapshot, SourceError> {
        Ok(self.next_snapshot())
    }

    fn set_profiling(&mut self, on: bool) -> Result<(), SourceError> {
        self.profiling = on;
        Ok(())
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::gpu::GIB;
    use super::*;
    use crate::snapshot::{DcgmStatus, NicKind, ProcessList, Profiling, Reading, reasons};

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
    fn one_gpu_has_no_nvlink_and_zero_nic_traffic() {
        for scenario in [Scenario::Train, Scenario::Infer] {
            let s = DemoSource::new(DemoConfig {
                scenario,
                gpus: 1,
                mig: false,
            })
            .sample()
            .unwrap();
            let g0 = &s.gpus[0];
            assert!(g0.links.is_empty());
            assert_eq!(g0.nvlink_tx_bytes_per_s, Reading::Unsupported);
            assert_eq!(g0.nvlink_rx_bytes_per_s, Reading::Unsupported);
            assert_eq!(g0.caps.nvlink_active_links, None);
            assert_eq!(g0.caps.nvlink_link_speed_mbps, None);
            assert_eq!(g0.caps.mem_bus_width_bits, Some(5120));
            assert_eq!(s.host.nics.len(), 1);
            assert!(s.host.nics[0].tx_bytes_per_s.abs() < f64::EPSILON);
            assert!(s.host.nics[0].rx_bytes_per_s.abs() < f64::EPSILON);
        }
    }

    #[test]
    fn scenario_is_stored_and_infer_samples() {
        let mut d = DemoSource::new(DemoConfig {
            scenario: Scenario::Infer,
            gpus: 2,
            mig: false,
        });
        let s = d.sample().unwrap();
        assert_eq!(s.gpus[1].links.len(), 18);
        assert_eq!(s.gpus[1].caps.nvlink_active_links, Some(18));
        assert_eq!(s.gpus[1].caps.nvlink_link_speed_mbps, Some(25_000));
    }

    #[test]
    fn sm_active_is_capped_and_distinct() {
        let s = DemoSource::new(cfg(8, false)).sample().unwrap();
        let a: Vec<f32> = s
            .gpus
            .iter()
            .filter_map(|g| g.prof.sm_active.value())
            .collect();
        assert_eq!(a.len(), 8);
        assert!(a.iter().all(|v| (0.0..=0.95).contains(v)));
        assert!(a[5] + 0.15 < a[0], "expected GPU 5 straggler: {a:?}");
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

    #[test]
    fn deterministic_across_instances_and_advance() {
        let config = DemoConfig {
            scenario: Scenario::Train,
            gpus: 8,
            mig: true,
        };
        let mut a = DemoSource::new(config);
        let mut b = DemoSource::new(config);
        assert_eq!(a.tick(), 0);
        let first_alpha = a.sample().unwrap();
        let first_beta = b.sample().unwrap();
        assert_eq!(first_alpha, first_beta);
        assert_eq!(a.tick(), 1);

        let mut c = DemoSource::new(config);
        c.advance(50);
        assert_eq!(c.tick(), 50);
        for _ in 1..50 {
            let _ = a.sample().unwrap();
        }
        assert_eq!(a.tick(), 50);
        let stepped_alpha = a.sample().unwrap();
        let advanced_gamma = c.sample().unwrap();
        assert_eq!(stepped_alpha, advanced_gamma);
        assert_eq!(
            stepped_alpha
                .taken_at
                .duration_since(first_alpha.taken_at)
                .unwrap()
                .as_secs(),
            50
        );
    }

    #[test]
    fn train_active_and_periodic_checkpoint_stall() {
        for gpus in [1_u8, 2, 4, 8] {
            let mut d = DemoSource::new(cfg(gpus, false));
            let active = d.sample().unwrap();
            let g0 = &active.gpus[0];
            let sm = g0.prof.sm_active.value().unwrap();
            let ten = g0.prof.tensor.value().unwrap();
            let dram = g0.prof.dram.value().unwrap();
            assert!((0.83..=0.91).contains(&sm), "gpus={gpus} sm={sm}");
            assert!((0.67..=0.74).contains(&ten), "gpus={gpus} ten={ten}");
            assert_eq!(g0.prof.tensor_hmma.value(), Some(ten));
            assert!((0.45..=0.51).contains(&dram), "gpus={gpus} dram={dram}");
            assert!(active.host.disk_write_bytes_per_s < 0.3e9);
            if gpus > 1 {
                let nv_tx = g0.nvlink_tx_bytes_per_s.value().unwrap();
                assert!((130.0e9..=230.0e9).contains(&nv_tx), "nv_tx={nv_tx}");
                let link_sum: f64 = g0
                    .links
                    .iter()
                    .filter_map(|l| l.tx_bytes_per_s.value())
                    .sum();
                assert!((nv_tx - link_sum).abs() < 1.0);
            }

            d.advance(40);
            assert_eq!(d.tick(), 41);
            for stall_idx in 41..45 {
                let stalled = d.sample().unwrap();
                assert!(
                    stalled.host.disk_write_bytes_per_s > 8.5e9,
                    "tick {stall_idx} disk_w={}",
                    stalled.host.disk_write_bytes_per_s
                );
                for g in &stalled.gpus {
                    assert!(g.prof.sm_active.value().unwrap() < 0.04);
                    assert!(g.prof.tensor.value().unwrap().abs() < f32::EPSILON);
                    let d_val = g.prof.dram.value().unwrap();
                    assert!((0.01..=0.035).contains(&d_val));
                    let pwr = g.power_w.value().unwrap();
                    assert!((135.0..=165.0).contains(&pwr));
                    let pcie_tx = g.pcie_tx_bytes_per_s.value().unwrap();
                    assert!((15.0e9..=21.0e9).contains(&pcie_tx));
                    if gpus > 1 {
                        assert!(g.nvlink_tx_bytes_per_s.value().unwrap().abs() < 1.0);
                    }
                }
            }

            let resumed = d.sample().unwrap();
            assert!(resumed.gpus[0].prof.sm_active.value().unwrap() > 0.80);
            assert!(resumed.host.disk_write_bytes_per_s < 0.3e9);
        }
    }

    #[test]
    fn train_straggler_power_capped_gpu() {
        for (gpus, slow_slot) in [(4_u8, 2_usize), (8_u8, 5_usize)] {
            let s = DemoSource::new(cfg(gpus, false)).sample().unwrap();
            let slow = &s.gpus[slow_slot];
            assert_eq!(slow.clocks.sm_mhz, Reading::Value(1410));
            assert_eq!(slow.clocks.sm_max_mhz, Reading::Value(1980));
            assert_eq!(
                slow.clocks.event_reasons,
                Reading::Value(reasons::SW_POWER_CAP)
            );
            assert_eq!(slow.power_w, Reading::Value(700.0));
            let temp = slow.gpu_temp_c.value().unwrap();
            assert!((80.5..=83.5).contains(&temp), "temp={temp}");

            let mut sms: Vec<f32> = s
                .gpus
                .iter()
                .filter_map(|g| g.prof.sm_active.value())
                .collect();
            sms.sort_by(f32::total_cmp);
            let median = sms[sms.len() / 2];
            let slow_sm = slow.prof.sm_active.value().unwrap();
            assert!(
                median - slow_sm > 0.12,
                "gpus={gpus} median={median} slow_sm={slow_sm}"
            );
        }
    }

    #[test]
    fn train_memory_hog_and_link_11_replays() {
        for gpus in [2_u8, 4, 8] {
            let mut d = DemoSource::new(cfg(gpus, false));
            let initial_snap = d.sample().unwrap();
            let hog_idx = usize::from(gpus - 1);
            let initial_hog = &initial_snap.gpus[hog_idx];

            let used = initial_hog.fb_used_bytes.value().unwrap();
            let total = initial_hog.fb_total_bytes.value().unwrap();
            #[expect(clippy::cast_precision_loss)]
            let mem_frac = (used as f64) / (total as f64);
            assert!((0.97..=0.985).contains(&mem_frac), "mem_frac={mem_frac}");

            let dram = initial_hog.prof.dram.value().unwrap();
            let ten = initial_hog.prof.tensor.value().unwrap();
            assert!(dram > 0.58, "dram={dram}");
            assert!(ten < 0.58, "ten={ten}");

            let l11_tx = initial_hog.links[11].tx_bytes_per_s.value().unwrap();
            let other_avg: f64 = initial_hog
                .links
                .iter()
                .filter(|l| l.link != 11)
                .filter_map(|l| l.tx_bytes_per_s.value())
                .sum::<f64>()
                / 17.0;
            let ratio = l11_tx / other_avg;
            assert!((0.28..=0.42).contains(&ratio), "ratio={ratio}");

            let start_replays = initial_hog.links[11].replay_errors.value().unwrap();
            d.advance(59);
            let later_snap = d.sample().unwrap();
            let later_hog = &later_snap.gpus[hog_idx];
            let end_replays = later_hog.links[11].replay_errors.value().unwrap();
            assert_eq!(end_replays - start_replays, 12);
            assert!(
                later_hog
                    .links
                    .iter()
                    .filter(|l| l.link != 11)
                    .all(|l| l.replay_errors == Reading::Value(0))
            );
        }
    }

    #[test]
    fn infer_bursty_replicas_and_idle_replica_holding_memory() {
        for (gpus, mig, idle_slots) in [
            (1_u8, false, &[][..]),
            (2_u8, false, &[][..]),
            (4_u8, false, &[2_usize, 3][..]),
            (8_u8, false, &[6_usize, 7][..]),
            (8_u8, true, &[6_usize, 7][..]),
        ] {
            let mut d = DemoSource::new(DemoConfig {
                scenario: Scenario::Infer,
                gpus,
                mig,
            });
            let active_slot = if mig { 2_usize } else { 0_usize };
            let mut active_sms = Vec::new();
            for _ in 0..320 {
                let snap = d.sample().unwrap();
                assert_eq!(snap.host.ram_used_bytes, 96 * GIB);
                active_sms.push(snap.gpus[active_slot].prof.sm_active.value().unwrap());
                for &idle_slot in idle_slots {
                    let g = &snap.gpus[idle_slot];
                    assert!(g.prof.sm_active.value().unwrap() < 0.01);
                    assert!(g.prof.tensor.value().unwrap().abs() < f32::EPSILON);
                    let pwr = g.power_w.value().unwrap();
                    assert!((70.0..=74.0).contains(&pwr));
                    let temp = g.gpu_temp_c.value().unwrap();
                    assert!((32.0..=34.0).contains(&temp));
                    #[expect(clippy::cast_precision_loss)]
                    let mem_gib = (g.fb_used_bytes.value().unwrap() as f64) / (GIB as f64);
                    assert!((73.5..=74.3).contains(&mem_gib));
                }
            }
            let min_sm = active_sms.iter().copied().fold(f32::INFINITY, f32::min);
            let max_sm = active_sms.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                max_sm - min_sm > 0.15,
                "gpus={gpus} mig={mig} expected bursty load: {min_sm}..{max_sm}"
            );
        }
    }

    #[test]
    fn mig_slice_oom_and_remaining_job_gpus() {
        let s = DemoSource::new(cfg(8, true)).sample().unwrap();
        let slice2 = &s.gpus[0].migs[2];
        #[expect(clippy::cast_precision_loss)]
        let frac = (slice2.fb_used_bytes.value().unwrap() as f64)
            / (slice2.fb_total_bytes.value().unwrap() as f64);
        assert!((0.955..=0.965).contains(&frac), "slice2 frac={frac}");
        assert!(
            s.gpus[1]
                .migs
                .iter()
                .all(|m| m.fb_used_bytes.value().unwrap() < 9 * GIB)
        );
        assert!(s.gpus[2].prof.sm_active.value().unwrap() > 0.80);
        assert_eq!(s.gpus[5].clocks.sm_mhz, Reading::Value(1410));
        assert!(s.gpus[7].fb_used_bytes.value().unwrap() > 77 * GIB);

        // MIG-only edge case when all GPUs are MIG parents (gpus == 2, mig == true).
        let mig_only = DemoSource::new(DemoConfig {
            scenario: Scenario::Infer,
            gpus: 2,
            mig: true,
        })
        .sample()
        .unwrap();
        assert!(mig_only.gpus.iter().all(|g| g.mig_enabled));
        let ProcessList::Listed(mig_procs) = mig_only.processes else {
            panic!("expected listed processes");
        };
        assert_eq!(mig_procs.len(), 14);
    }

    #[test]
    fn host_processes_and_topology_are_populated() {
        let s = DemoSource::new(cfg(8, true)).sample().unwrap();
        assert_eq!(s.host.cores, 112);
        assert_eq!(s.host.ram_total_bytes, 2048 * GIB);
        assert_eq!(s.host.ram_used_bytes, 412 * GIB);
        assert!(s.host.cpu_busy > 0.05);
        assert_eq!(s.host.nics.len(), 8);
        assert!(s.host.nics.iter().all(|n| {
            n.name.starts_with("mlx5_")
                && n.kind == NicKind::Infiniband
                && n.rate_bytes_per_s == Some(50.0e9)
                && n.tx_bytes_per_s > 0.0
        }));

        assert_eq!(s.host.topology.gpus.len(), 8);
        assert_eq!(s.host.topology.nics.len(), 8);
        assert_eq!(s.host.topology.gpus[0].numa_node, Some(0));
        assert_eq!(s.host.topology.gpus[7].numa_node, Some(1));
        assert_eq!(
            s.host.topology.gpus[0].switch,
            s.host.topology.gpus[1].switch
        );
        assert_eq!(
            s.host.topology.gpus[0].switch,
            s.host.topology.nics[0].switch
        );
        assert_ne!(
            s.host.topology.gpus[0].switch,
            s.host.topology.gpus[2].switch
        );

        let ProcessList::Listed(gpu_procs) = &s.processes else {
            panic!("expected listed processes");
        };
        assert_eq!(gpu_procs.len(), 20);
        assert!(
            s.host
                .procs
                .iter()
                .any(|p| p.pid == 1 && p.comm == "systemd")
        );
        assert!(s.host.procs.iter().any(|p| p.comm == "torchrun"));
        assert!(
            s.host
                .procs
                .iter()
                .any(|p| p.comm == "tritonserver" && p.container.is_some())
        );
        assert!(s.host.procs.iter().any(|p| p.local_rank == Some(0)));
        assert!(
            gpu_procs
                .iter()
                .all(|gp| s.host.procs.iter().any(|hp| hp.pid == gp.pid))
        );
    }

    #[test]
    fn infer_profiling_release_and_zero_gpu_survival() {
        let mut infer = DemoSource::new(DemoConfig {
            scenario: Scenario::Infer,
            gpus: 4,
            mig: false,
        });
        infer.set_profiling(false).unwrap();
        let released = infer.sample().unwrap();
        assert_eq!(released.dcgm, DcgmStatus::ProfilingReleased);
        // Active replica (0) and idle replica (2) both blank profiling counters.
        assert_eq!(released.gpus[0].prof, Profiling::default());
        assert_eq!(released.gpus[2].prof, Profiling::default());

        // Zero-GPU edge config never panics.
        let mut zero = DemoSource::new(DemoConfig {
            scenario: Scenario::Train,
            gpus: 0,
            mig: true,
        });
        assert!(format!("{zero:?}").contains("DemoSource"));
        let empty = zero.sample().unwrap();
        assert!(empty.gpus.is_empty());
        assert_eq!(empty.processes, ProcessList::Listed(Vec::new()));
    }

    #[test]
    fn demo_gpus_report_h100_nvdec_and_unsupported_nvenc() {
        for scenario in [Scenario::Train, Scenario::Infer] {
            let s = DemoSource::new(DemoConfig {
                scenario,
                gpus: 4,
                mig: true,
            })
            .sample()
            .unwrap();
            assert!(s.gpus.iter().all(|g| g.enc_util == Reading::Unsupported));
            assert!(
                s.gpus
                    .iter()
                    .all(|g| matches!(g.dec_util, Reading::Value(v) if (0.0..=1.0).contains(&v)))
            );
            assert!(
                s.gpus
                    .iter()
                    .any(|g| matches!(g.dec_util, Reading::Value(v) if v > 0.0))
            );
            let ProcessList::Listed(procs) = &s.processes else {
                panic!("expected demo processes");
            };
            assert!(procs.iter().all(|p| p.enc_share.is_none()));
            assert!(procs.iter().any(|p| p.dec_share.is_some_and(|v| v > 0.0)));
        }
    }
}
