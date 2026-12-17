// src/source/demo/gpu.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Per-GPU and `MIG` slice synthesis for training and inference workloads.

use crate::cli::Scenario;
use crate::snapshot::{
    Capacity, Clocks, GpuSample, Health, LinkSample, MigSample, Profiling, Reading, reasons,
};

use super::DemoConfig;
use super::rng::Rng;

pub(super) const GIB: u64 = 1 << 30;
pub(super) const NVLINK_LINKS: u8 = 18;
pub(super) const NVLINK_MBPS: u32 = 25_000;
pub(super) const MIG_SLICES: u32 = 7;
pub(super) const MIG_GPUS: u8 = 2;

const NVLINK_PER_LINK_CAP_BYTES: f64 = 25.0e9;
const STALL_PERIOD: u64 = 45;
const STALL_START: u64 = 41;
const BAD_LINK: u8 = 11;
const REPLAY_PERIOD_TICKS: u64 = 5;

const PCI_BUS_HEX: [u8; 8] = [0x18, 0x2A, 0x3A, 0x5D, 0x9A, 0xAB, 0xBA, 0xDB];

/// Per-link relative throughput weights averaging 1.0 across non-degraded links.
const LINK_WEIGHTS: [f64; 18] = [
    0.97, 1.02, 0.99, 1.04, 0.96, 1.01, 1.03, 0.98, 1.00, 1.02, 0.97, 1.00, 1.03, 0.98, 1.01, 0.96,
    1.04, 0.99,
];

/// Smooth 12-step periodic modulation in `[-1.0, 1.0]`.
const CYCLE_12: [f64; 12] = [
    0.0, 0.5, 0.87, 1.0, 0.87, 0.5, 0.0, -0.5, -0.87, -1.0, -0.87, -0.5,
];

/// Relative utilization multipliers for the 7 `1g.10gb` `MIG` slices.
const MIG_ACTIVITY: [f32; 7] = [0.90, 0.70, 0.50, 0.95, 0.20, 0.60, 0.0];

/// `MIG` slice framebuffer memory usage in tenths of a `GiB` on GPU 0 (slice 2 is 9.6 `GiB`).
const MIG_MEM_TENTHS_GPU0: [u64; 7] = [81, 63, 96, 42, 20, 77, 4];

/// `MIG` slice framebuffer memory usage in tenths of a `GiB` on GPU 1.
const MIG_MEM_TENTHS_GPU1: [u64; 7] = [74, 63, 68, 42, 20, 77, 4];

/// Synthesized GPU sample together with per-slice process shares preserved when
/// `DCGM` profiling counters are released.
pub(super) struct SynthesizedGpu {
    pub(super) sample: GpuSample,
    pub(super) mig_shares: Vec<f32>,
}

/// Returns whether `slot` is partitioned into `MIG` slices.
pub(super) fn is_mig_slot(mig: bool, slot: u8) -> bool {
    mig && slot < MIG_GPUS
}

/// Returns the first non-`MIG` GPU slot (`0..=gpus`).
pub(super) fn job_start_slot(config: DemoConfig) -> u8 {
    if config.mig {
        MIG_GPUS.min(config.gpus)
    } else {
        0
    }
}

/// Returns whether `tick` falls inside the synchronized checkpoint stall window.
pub(super) fn is_train_stalled(tick: u64) -> bool {
    (tick % STALL_PERIOD) >= STALL_START
}

/// Power-capped straggler GPU slot for training (`5` on `>= 8` GPUs, `2` on `>= 4`).
pub(super) fn straggler_slot(gpus: u8) -> Option<u8> {
    if gpus >= 8 {
        Some(5)
    } else if gpus >= 4 {
        Some(2)
    } else {
        None
    }
}

/// Memory-hog and link-replay GPU slot for training (`gpus - 1` when `gpus >= 2` and non-`MIG`).
pub(super) fn memory_hog_slot(gpus: u8, mig: bool) -> Option<u8> {
    if gpus >= 2 {
        let last = gpus - 1;
        (!is_mig_slot(mig, last)).then_some(last)
    } else {
        None
    }
}

/// Number of inference replicas across non-`MIG` GPUs (2 GPUs per replica, 1 for odd remainder).
pub(super) fn infer_replica_count(config: DemoConfig) -> u8 {
    let start = job_start_slot(config);
    (config.gpus - start).div_ceil(2)
}

/// Returns `(replica_index, is_idle_replica)` for a non-`MIG` inference GPU `slot`.
pub(super) fn infer_replica_for_slot(config: DemoConfig, slot: u8) -> (u8, bool) {
    let start = job_start_slot(config);
    let count = infer_replica_count(config);
    let rep = (slot - start) / 2;
    let is_idle = count >= 2 && rep + 1 == count;
    (rep, is_idle)
}

/// Builds one `GpuSample` for `slot` at `tick`.
pub(super) fn sample_gpu(
    config: DemoConfig,
    profiling_on: bool,
    tick: u64,
    slot: u8,
    replica_loads: &[f32; 4],
    rng: &mut Rng,
) -> SynthesizedGpu {
    if is_mig_slot(config.mig, slot) {
        return sample_mig_parent(config, profiling_on, slot, rng);
    }
    let sample = match config.scenario {
        Scenario::Train => sample_train_gpu(config, profiling_on, tick, slot, rng),
        Scenario::Infer => sample_infer_gpu(config, profiling_on, tick, slot, replica_loads, rng),
    };
    SynthesizedGpu {
        sample,
        mig_shares: Vec::new(),
    }
}

fn sample_mig_parent(
    config: DemoConfig,
    profiling_on: bool,
    slot: u8,
    rng: &mut Rng,
) -> SynthesizedGpu {
    let parent_sm = (0.42 + rng.signed_f32() * 0.05).clamp(0.35, 0.50);
    let parent_ten = (0.18 + rng.signed_f32() * 0.04).clamp(0.12, 0.25);
    let parent_dram = (0.33 + rng.signed_f32() * 0.04).clamp(0.27, 0.40);
    let power_w = 300.0 + rng.signed_f32() * 20.0;
    let temp_c = 51.0 + f32::from(slot) + rng.signed_f32();
    let mem_table = if slot == 0 {
        &MIG_MEM_TENTHS_GPU0
    } else {
        &MIG_MEM_TENTHS_GPU1
    };

    let mut migs = Vec::with_capacity(MIG_SLICES as usize);
    let mut mig_shares = Vec::with_capacity(MIG_SLICES as usize);
    let mut used_sum_bytes: u64 = (76 * GIB) / 10;

    for (idx, (&act_scale, &mem_tenths)) in MIG_ACTIVITY.iter().zip(mem_table.iter()).enumerate() {
        let jitter = 1.0 + rng.signed_f32() * 0.08;
        let sm = (parent_sm * act_scale * 2.0 * jitter).clamp(0.0, 0.95);
        let ten = (parent_ten * act_scale * 2.0 * jitter).clamp(0.0, 0.85);
        let dram = (parent_dram * act_scale * 2.0 * jitter).clamp(0.0, 0.85);
        let used_bytes = (mem_tenths * GIB) / 10;
        used_sum_bytes += used_bytes;
        mig_shares.push(sm);

        let prof = if profiling_on {
            build_profiling(sm, sm * 0.36, ten, ten, 0.0, dram)
        } else {
            Profiling::default()
        };
        let gpu_instance = [0_u32, 1, 2, 3, 4, 5, 6][idx];
        migs.push(MigSample {
            gpu_instance,
            profile: "1g.10gb".to_owned(),
            fb_total_bytes: Reading::Value(10 * GIB),
            fb_used_bytes: Reading::Value(used_bytes),
            prof,
        });
    }

    let prof = if profiling_on {
        build_profiling(
            parent_sm,
            parent_sm * 0.38,
            parent_ten,
            parent_ten,
            0.0,
            parent_dram,
        )
    } else {
        Profiling::default()
    };

    let (nvlink_tx, nvlink_rx, links) = build_nvlink(config.gpus > 1, 0.0, 0.0, false, 0, rng);
    let sample = assemble_gpu_sample(GpuFields {
        slot,
        multi_gpu: config.gpus > 1,
        mig_enabled: true,
        migs,
        prof,
        pcie_tx: (0.18 + rng.signed_f64() * 0.04) * 1.0e9,
        pcie_rx: (0.15 + rng.signed_f64() * 0.04) * 1.0e9,
        nvlink_tx,
        nvlink_rx,
        links,
        sm_mhz: 1980,
        event_reasons: 0,
        temp_c,
        power_w,
        gpu_util: (0.88 + rng.signed_f32() * 0.04).clamp(0.80, 0.95),
        dec_util: (0.14 + f32::from(slot % 2) * 0.08 + parent_sm * 0.25).clamp(0.05, 0.45),
        fb_used_bytes: used_sum_bytes,
    });
    SynthesizedGpu { sample, mig_shares }
}

struct TrainMetrics {
    sm: f32,
    ten: f32,
    dram: f32,
    pcie_up: f64,
    pcie_down: f64,
    outbound_nv: f64,
    sm_mhz: u32,
    event_reasons: u64,
    temp_c: f32,
    power_w: f32,
    util: f32,
}

fn train_stalled_metrics(slot: u8, is_slow: bool, rng: &mut Rng) -> TrainMetrics {
    let sm = (0.022 + rng.signed_f32() * 0.012).clamp(0.010, 0.035);
    let dram = (0.020 + rng.signed_f32() * 0.006).clamp(0.012, 0.030);
    let temp_c = if is_slow {
        80.5 + rng.signed_f32()
    } else {
        58.0 + f32::from(slot % 3) + rng.signed_f32()
    };
    TrainMetrics {
        sm,
        ten: 0.0,
        dram,
        pcie_up: (18.0 + rng.signed_f64() * 3.0) * 1.0e9,
        pcie_down: (0.20 + rng.signed_f64() * 0.05) * 1.0e9,
        outbound_nv: 0.0,
        sm_mhz: 1980,
        event_reasons: 0,
        temp_c,
        power_w: 150.0 + rng.signed_f32() * 16.0,
        util: (0.02 + rng.signed_f32() * 0.01).clamp(0.01, 0.035),
    }
}

fn train_active_metrics(
    tick: u64,
    slot: u8,
    is_slow: bool,
    is_hog: bool,
    rng: &mut Rng,
) -> TrainMetrics {
    let slot_bias = (f32::from(slot % 4) - 1.5) * 0.006;
    let base_sm = (0.868 + slot_bias + rng.signed_f32() * 0.028).clamp(0.84, 0.90);
    let base_ten = (0.705 + slot_bias * 0.5 + rng.signed_f32() * 0.024).clamp(0.68, 0.73);
    let base_dram = (0.480 + slot_bias * 0.4 + rng.signed_f32() * 0.020).clamp(0.46, 0.50);

    let cyc_idx = usize::try_from(tick % 12).unwrap_or(0);
    let outbound_nv = (0.40 + 0.05 * CYCLE_12[cyc_idx] + rng.signed_f64() * 0.03).clamp(0.33, 0.47);
    let pcie_up = (1.9 + rng.signed_f64() * 0.3) * 1.0e9;
    let pcie_down = (0.45 + rng.signed_f64() * 0.1) * 1.0e9;
    let util = (0.97 + rng.signed_f32() * 0.03).clamp(0.95, 0.99);

    if is_slow {
        TrainMetrics {
            sm: (base_sm * 0.60).clamp(0.49, 0.55),
            ten: (base_ten * 0.58).clamp(0.38, 0.44),
            dram: (base_dram * 0.60).clamp(0.26, 0.32),
            pcie_up,
            pcie_down,
            outbound_nv,
            sm_mhz: 1410,
            event_reasons: reasons::SW_POWER_CAP,
            temp_c: 82.0 + rng.signed_f32() * 1.6,
            power_w: 700.0,
            util,
        }
    } else if is_hog {
        TrainMetrics {
            sm: (0.66 + rng.signed_f32() * 0.03).clamp(0.64, 0.68),
            ten: (0.53 + rng.signed_f32() * 0.03).clamp(0.51, 0.55),
            dram: (0.62 + rng.signed_f32() * 0.03).clamp(0.60, 0.64),
            pcie_up,
            pcie_down,
            outbound_nv,
            sm_mhz: 1980,
            event_reasons: 0,
            temp_c: 64.0 + rng.signed_f32() * 1.4,
            power_w: 612.0 + rng.signed_f32() * 16.0,
            util,
        }
    } else {
        TrainMetrics {
            sm: base_sm,
            ten: base_ten,
            dram: base_dram,
            pcie_up,
            pcie_down,
            outbound_nv,
            sm_mhz: 1980,
            event_reasons: 0,
            temp_c: 62.0 + f32::from(slot % 3) + rng.signed_f32() * 1.4,
            power_w: 688.0 + rng.signed_f32() * 14.0,
            util,
        }
    }
}

fn sample_train_gpu(
    config: DemoConfig,
    profiling_on: bool,
    tick: u64,
    slot: u8,
    rng: &mut Rng,
) -> GpuSample {
    let is_slow = straggler_slot(config.gpus) == Some(slot);
    let is_hog = memory_hog_slot(config.gpus, config.mig) == Some(slot);
    let multi = config.gpus > 1;
    let m = if is_train_stalled(tick) {
        train_stalled_metrics(slot, is_slow, rng)
    } else {
        train_active_metrics(tick, slot, is_slow, is_hog, rng)
    };

    let inbound_nv = if m.outbound_nv > 0.0 {
        (m.outbound_nv + rng.signed_f64() * 0.01).clamp(0.32, 0.48)
    } else {
        0.0
    };
    let (nvlink_tx, nvlink_rx, links) =
        build_nvlink(multi, m.outbound_nv, inbound_nv, is_hog, tick, rng);

    let prof = if profiling_on {
        build_profiling(m.sm, m.sm * 0.38, m.ten, m.ten, 0.0, m.dram)
    } else {
        Profiling::default()
    };
    let fb_used_bytes = if is_hog {
        (781 * GIB) / 10
    } else {
        (712 * GIB) / 10
    };

    assemble_gpu_sample(GpuFields {
        slot,
        multi_gpu: multi,
        mig_enabled: false,
        migs: Vec::new(),
        prof,
        pcie_tx: m.pcie_up,
        pcie_rx: m.pcie_down,
        nvlink_tx,
        nvlink_rx,
        links,
        sm_mhz: m.sm_mhz,
        event_reasons: m.event_reasons,
        temp_c: m.temp_c,
        power_w: m.power_w,
        gpu_util: m.util,
        dec_util: if is_train_stalled(tick) {
            0.0
        } else {
            (0.10 + f32::from(slot % 4) * 0.05 + m.sm * 0.12).clamp(0.02, 0.40)
        },
        fb_used_bytes,
    })
}

fn sample_infer_gpu(
    config: DemoConfig,
    profiling_on: bool,
    tick: u64,
    slot: u8,
    replica_loads: &[f32; 4],
    rng: &mut Rng,
) -> GpuSample {
    let multi = config.gpus > 1;
    let (rep_idx, is_idle) = infer_replica_for_slot(config, slot);
    let fb_used_bytes = (739 * GIB) / 10;

    if is_idle {
        let prof = if profiling_on {
            build_profiling(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else {
            Profiling::default()
        };
        let (nvlink_tx, nvlink_rx, links) = build_nvlink(multi, 0.0, 0.0, false, tick, rng);
        return assemble_gpu_sample(GpuFields {
            slot,
            multi_gpu: multi,
            mig_enabled: false,
            migs: Vec::new(),
            prof,
            pcie_tx: 0.01e9,
            pcie_rx: 0.01e9,
            nvlink_tx,
            nvlink_rx,
            links,
            sm_mhz: 1980,
            event_reasons: 0,
            temp_c: 33.0 + rng.signed_f32() * 0.8,
            power_w: 72.0 + rng.signed_f32() * 1.6,
            gpu_util: 0.0,
            dec_util: 0.0,
            fb_used_bytes,
        });
    }

    let base_load = replica_loads[usize::from(rep_idx) & 3];
    let load = (base_load + rng.signed_f32() * 0.04).clamp(0.04, 1.0);
    let prefill = rng.chance(0.20);
    let prefill_mult = if prefill { 2.4 } else { 1.0 };

    let sm = (0.12 + 0.75 * load + rng.signed_f32() * 0.04).clamp(0.06, 0.95);
    let ten = (0.05 + 0.30 * load * prefill_mult + rng.signed_f32() * 0.04).clamp(0.03, 0.92);
    let hmma = ten * 0.70;
    let imma = (ten - hmma).max(0.0);
    let dram = (0.15 + 0.62 * load + rng.signed_f32() * 0.04).clamp(0.08, 0.92);

    let outbound_nv = if multi {
        (0.04 + 0.22 * f64::from(load) + rng.signed_f64() * 0.02).clamp(0.02, 0.35)
    } else {
        0.0
    };
    let inbound_nv = if multi {
        (outbound_nv + rng.signed_f64() * 0.01).clamp(0.02, 0.35)
    } else {
        0.0
    };
    let (nvlink_tx, nvlink_rx, links) =
        build_nvlink(multi, outbound_nv, inbound_nv, false, tick, rng);

    let prof = if profiling_on {
        build_profiling(sm, sm * 0.30, ten, hmma, imma, dram)
    } else {
        Profiling::default()
    };

    assemble_gpu_sample(GpuFields {
        slot,
        multi_gpu: multi,
        mig_enabled: false,
        migs: Vec::new(),
        prof,
        pcie_tx: (0.05 + 0.10 * f64::from(load)) * 1.0e9,
        pcie_rx: (0.04 + 0.08 * f64::from(load)) * 1.0e9,
        nvlink_tx,
        nvlink_rx,
        links,
        sm_mhz: 1980,
        event_reasons: 0,
        temp_c: 44.0 + 30.0 * load + rng.signed_f32(),
        power_w: (130.0 + 520.0 * load + rng.signed_f32() * 8.0).clamp(120.0, 690.0),
        gpu_util: (0.30 + 0.70 * load).clamp(0.08, 0.99),
        dec_util: (0.06 + 0.36 * load).clamp(0.02, 0.65),
        fb_used_bytes,
    })
}

fn build_profiling(sm: f32, occ: f32, ten: f32, hmma: f32, imma: f32, dram: f32) -> Profiling {
    let sm = sm.clamp(0.0, 1.0);
    let occ = occ.clamp(0.0, 1.0);
    let ten = ten.clamp(0.0, 1.0);
    let hmma = hmma.clamp(0.0, ten);
    let imma = imma.clamp(0.0, (ten - hmma).max(0.0));
    let dram = dram.clamp(0.0, 1.0);
    Profiling {
        gr_engine: Reading::Value(sm),
        sm_active: Reading::Value(sm),
        sm_occupancy: Reading::Value(occ),
        tensor: Reading::Value(ten),
        dram: Reading::Value(dram),
        fp64: Reading::Value(0.0),
        fp32: Reading::Value((sm * 0.21).clamp(0.0, 1.0)),
        fp16: Reading::Value((sm * 0.14).clamp(0.0, 1.0)),
        int: Reading::Value((sm * 0.17).clamp(0.0, 1.0)),
        tensor_imma: Reading::Value(imma),
        tensor_hmma: Reading::Value(hmma),
        tensor_dfma: Reading::Value(0.0),
    }
}

fn build_nvlink(
    multi_gpu: bool,
    tx_frac: f64,
    rx_frac: f64,
    degrade_link_11: bool,
    tick: u64,
    rng: &mut Rng,
) -> (Reading<f64>, Reading<f64>, Vec<LinkSample>) {
    if !multi_gpu {
        return (Reading::Unsupported, Reading::Unsupported, Vec::new());
    }
    let mut links = Vec::with_capacity(usize::from(NVLINK_LINKS));
    let mut sum_tx = 0.0_f64;
    let mut sum_rx = 0.0_f64;

    for link_idx in 0..NVLINK_LINKS {
        let weight = LINK_WEIGHTS[usize::from(link_idx)];
        let bad_scale = if degrade_link_11 && link_idx == BAD_LINK {
            0.35
        } else {
            1.0
        };
        let tx = if tx_frac > 0.0 {
            let jitter = 1.0 + rng.signed_f64() * 0.03;
            (tx_frac * NVLINK_PER_LINK_CAP_BYTES * weight * jitter * bad_scale)
                .clamp(0.0, NVLINK_PER_LINK_CAP_BYTES)
        } else {
            0.0
        };
        let rx = if rx_frac > 0.0 {
            let jitter = 1.0 + rng.signed_f64() * 0.03;
            (rx_frac * NVLINK_PER_LINK_CAP_BYTES * weight * jitter * bad_scale)
                .clamp(0.0, NVLINK_PER_LINK_CAP_BYTES)
        } else {
            0.0
        };
        sum_tx += tx;
        sum_rx += rx;

        let replay_errors = if degrade_link_11 && link_idx == BAD_LINK {
            tick / REPLAY_PERIOD_TICKS
        } else {
            0
        };
        links.push(LinkSample {
            link: link_idx,
            tx_bytes_per_s: Reading::Value(tx),
            rx_bytes_per_s: Reading::Value(rx),
            flit_crc_errors: Reading::Value(0),
            data_crc_errors: Reading::Value(0),
            replay_errors: Reading::Value(replay_errors),
            recovery_errors: Reading::Value(0),
        });
    }

    (Reading::Value(sum_tx), Reading::Value(sum_rx), links)
}

struct GpuFields {
    slot: u8,
    multi_gpu: bool,
    mig_enabled: bool,
    migs: Vec<MigSample>,
    prof: Profiling,
    pcie_tx: f64,
    pcie_rx: f64,
    nvlink_tx: Reading<f64>,
    nvlink_rx: Reading<f64>,
    links: Vec<LinkSample>,
    sm_mhz: u32,
    event_reasons: u64,
    temp_c: f32,
    power_w: f32,
    gpu_util: f32,
    dec_util: f32,
    fb_used_bytes: u64,
}

fn assemble_gpu_sample(f: GpuFields) -> GpuSample {
    let index = u32::from(f.slot);
    let bus_hex = PCI_BUS_HEX[usize::from(f.slot) & 7];
    GpuSample {
        index,
        uuid: format!("GPU-0000{index:04x}-demo"),
        name: "NVIDIA H100 80GB HBM3".to_owned(),
        pci_bus_id: format!("00000000:{bus_hex:02X}:00.0"),
        nvml_visible: true,
        mig_enabled: f.mig_enabled,
        migs: f.migs,
        prof: f.prof,
        pcie_tx_bytes_per_s: Reading::Value(f.pcie_tx.max(0.0)),
        pcie_rx_bytes_per_s: Reading::Value(f.pcie_rx.max(0.0)),
        nvlink_tx_bytes_per_s: f.nvlink_tx,
        nvlink_rx_bytes_per_s: f.nvlink_rx,
        links: f.links,
        clocks: Clocks {
            sm_mhz: Reading::Value(f.sm_mhz),
            sm_max_mhz: Reading::Value(1980),
            mem_max_mhz: Reading::Value(2619),
            event_reasons: Reading::Value(f.event_reasons),
        },
        gpu_temp_c: Reading::Value(f.temp_c),
        mem_temp_c: Reading::Value((f.temp_c - 4.0).max(25.0)),
        power_w: Reading::Value(f.power_w),
        power_limit_w: Reading::Value(700.0),
        gpu_util: Reading::Value(f.gpu_util.clamp(0.0, 1.0)),
        enc_util: Reading::Unsupported,
        dec_util: Reading::Value(f.dec_util.clamp(0.0, 1.0)),
        fb_total_bytes: Reading::Value(80 * GIB),
        fb_used_bytes: Reading::Value(f.fb_used_bytes),
        health: Health {
            xid_last: Reading::Blank,
            ecc_dbe_total: Reading::Value(0),
            ecc_sbe_total: Reading::Value(0),
            retired_pages_pending: Reading::Value(false),
            remapped_rows_uncorrectable: Reading::Value(0),
            row_remap_failure: Reading::Value(false),
            pcie_gen: Reading::Value(5),
            pcie_width: Reading::Value(16),
            pcie_replays: Reading::Value(0),
        },
        caps: Capacity {
            nvlink_active_links: f.multi_gpu.then_some(u32::from(NVLINK_LINKS)),
            nvlink_link_speed_mbps: f.multi_gpu.then_some(NVLINK_MBPS),
            mem_bus_width_bits: Some(5120),
        },
    }
}
