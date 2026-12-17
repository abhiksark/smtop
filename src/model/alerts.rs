// src/model/alerts.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Alert evaluation across all 8 hardware/workload conditions with 60-second retention.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, SystemTime};

use crate::model::jobs::{Job, format_gpu_list};
use crate::model::ring::Ring;
use crate::snapshot::GpuSample;

/// Duration an alert stays visible after its triggering condition clears.
pub const ALERT_HOLD_DURATION: Duration = Duration::from_secs(60);

/// Sample count for 1-minute rolling checks (60 samples at 1 Hz).
pub const MINUTE_WINDOW: usize = 60;

/// Number of one-second intervals in the five-minute idle window.
pub const IDLE_HOLD_SAMPLES: usize = 300;

pub(super) const IDLE_DURATION: Duration = Duration::from_secs(IDLE_HOLD_SAMPLES as u64);

/// `SM` active upper bound (`2%`) considered idle for the 5-minute memory-hold alert.
pub const IDLE_SM_THRESHOLD: f32 = 0.02;

/// Framebuffer memory fraction (`95%`) above which an `OOM` risk alert fires.
pub const MEM_BAD_THRESHOLD: f64 = 0.95;

/// Fraction of samples (`20%`) over the last minute above which a power-cap warning fires.
pub const POWER_CAP_WARN_THRESHOLD: f32 = 0.20;

const GIB_F64: f64 = 1_073_741_824.0;

/// Severity level of an [`Alert`]; [`AlertLevel::Bad`] always sorts before [`AlertLevel::Warn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AlertLevel {
    /// Critical fault or imminent failure (`OOM` risk, new `XID`, uncorrectable `ECC`, remap failure).
    Bad,
    /// Degraded performance or pending maintenance (power cap, thermal, `NVLink` errors, idle hold).
    Warn,
}

/// Unique key identifying an alert condition across ticks for 60-second retention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AlertKey {
    /// Whole-`GPU` memory usage above 95%.
    GpuMemory {
        /// `DCGM` `GPU` index.
        gpu: u32,
    },
    /// `MIG` slice memory usage above 95%.
    MigMemory {
        /// `DCGM` `GPU` index.
        gpu: u32,
        /// `MIG` `GPU` instance id.
        slice: u32,
    },
    /// New `XID` code observed since `smtop` started.
    Xid {
        /// `DCGM` `GPU` index.
        gpu: u32,
        /// `XID` error code.
        code: u64,
    },
    /// Non-zero volatile double-bit `ECC` counter.
    EccDbe {
        /// `DCGM` `GPU` index.
        gpu: u32,
    },
    /// Hardware row remapping failure flag.
    RowRemapFailure {
        /// `DCGM` `GPU` index.
        gpu: u32,
    },
    /// Software power cap active in more than 20% of the last minute.
    PowerCap {
        /// `DCGM` `GPU` index.
        gpu: u32,
    },
    /// Software or hardware thermal slowdown active in the last minute.
    Thermal {
        /// `DCGM` `GPU` index.
        gpu: u32,
    },
    /// Rising `NVLink` error counter on one link over the last minute.
    NvlinkError {
        /// `DCGM` `GPU` index.
        gpu: u32,
        /// `NVLink` lane index.
        link: u8,
    },
    /// Retired pages awaiting reset or uncorrectable row remaps recorded.
    RowRemapPending {
        /// `DCGM` `GPU` index.
        gpu: u32,
    },
    /// Job holding memory while its `GPU`s stay under 2% `SM` active for 5 minutes.
    JobIdle {
        /// Job root process id.
        root_pid: u32,
    },
    /// Within-job straggler `GPU` persisting for 30 seconds.
    JobStraggler {
        /// Job root process id.
        root_pid: u32,
        /// Lagging `DCGM` `GPU` index.
        gpu: u32,
        /// Distinguishes lagging ranks on different slices of the same physical device.
        rank: Option<u32>,
    },
    /// Job `GPU`s stuck in collective `spin-wait` for 30 seconds.
    JobSpinWait {
        /// Job root process id.
        root_pid: u32,
    },
    /// Unattributed `GPU` stuck in `spin-wait` for 30 seconds (when processes are hidden).
    GpuSpinWait {
        /// `DCGM` `GPU` index.
        gpu: u32,
    },
}

/// One active or recently-cleared alert ready for display in the alert strip or `Alerts` view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alert {
    /// Stable identity key.
    pub key: AlertKey,
    /// Severity level (`Bad` before `Warn`).
    pub level: AlertLevel,
    /// Primary `GPU` index associated with this alert (opened on `Enter` or click).
    pub gpu_index: u32,
    /// Medium-width alert strip message (for example `"GPU7 mem 98% · OOM risk"`).
    pub text: String,
    /// Compact alert strip message (for example `"GPU7 mem 98%"`).
    pub short_text: String,
    /// Full-sentence explanation for the `a` (`Alerts`) view.
    pub long_text: String,
    /// True if the condition held on the latest tick; false during the 60-second hold window.
    pub active: bool,
    /// Timestamp of the most recent tick on which the condition held.
    pub last_active_at: SystemTime,
}

/// Per-link `NVLink` error deltas and per-minute rates over the last minute.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinkErrorRates {
    /// `NVLink` link number.
    pub link: u8,
    /// Replay error delta over the last minute.
    pub replay_delta: u64,
    /// Recovery error delta over the last minute.
    pub recovery_delta: u64,
    /// Data `CRC` error delta over the last minute.
    pub data_crc_delta: u64,
    /// Flit `CRC` error delta over the last minute.
    pub flit_crc_delta: u64,
    /// Replay errors per minute.
    pub replays_per_min: f64,
    /// Recovery errors per minute.
    pub recoveries_per_min: f64,
    /// Data `CRC` errors per minute.
    pub data_crc_per_min: f64,
    /// Flit `CRC` errors per minute.
    pub flit_crc_per_min: f64,
}

impl LinkErrorRates {
    /// Whether any error counter rose on this link over the last minute.
    #[must_use]
    pub const fn has_errors(&self) -> bool {
        self.replay_delta > 0
            || self.recovery_delta > 0
            || self.data_crc_delta > 0
            || self.flit_crc_delta > 0
    }

    /// Returns `(rounded_rate_per_min, unit_label)` for the dominant rising counter on this link.
    #[must_use]
    pub fn dominant_error(&self) -> Option<(u64, &'static str)> {
        let items = [
            (self.replay_delta, self.replays_per_min, "replays/min"),
            (
                self.recovery_delta,
                self.recoveries_per_min,
                "recoveries/min",
            ),
            (self.data_crc_delta, self.data_crc_per_min, "data CRC/min"),
            (self.flit_crc_delta, self.flit_crc_per_min, "flit CRC/min"),
        ];
        let max_delta = items.iter().map(|&(d, _, _)| d).max().unwrap_or(0);
        if max_delta == 0 {
            return None;
        }
        items
            .into_iter()
            .find(|&(d, _, _)| d == max_delta)
            .map(|(_, rate, unit)| (round_positive_rate(rate), unit))
    }
}

/// Summary of a job whose `GPU`s have been idle (`sm_active < 0.02`) for five minutes
/// while holding framebuffer memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdleJobHold {
    /// Root `PID` of the job.
    pub root_pid: u32,
    /// Shortened job name (without `" · N ranks"`).
    pub job_name: String,
    /// Sorted `GPU` indices in this job that have been idle for 5 minutes.
    pub idle_gpus: Vec<u32>,
    /// True when every `GPU` belonging to the job is in `idle_gpus`.
    pub all_job_gpus_idle: bool,
    /// Total `GPU` memory held on `idle_gpus` in bytes.
    pub held_bytes: u64,
}

/// Per-`GPU` inputs needed to evaluate current-tick alerts.
#[derive(Clone, Copy, Debug)]
pub struct GpuAlertInput<'a> {
    /// Latest `GPU` sample.
    pub sample: &'a GpuSample,
    /// Whether `DCGM` is currently reconnecting (suppresses stale live readings).
    pub reconnecting: bool,
    /// New `XID` code seen since startup on this tick, if any.
    pub new_xid: Option<u64>,
    /// Fraction (`0.0..=1.0`) of non-blank samples in the last minute with `SW_POWER_CAP`.
    pub power_cap_fraction_60s: f32,
    /// Whether `SW_THERMAL` or `HW_THERMAL` was active in the last minute.
    pub thermal_60s: bool,
    /// Whether `HW_SLOWDOWN` or `HW_POWER_BRAKE` was active in the last minute.
    pub hw_slowdown_60s: bool,
    /// Computed per-minute `NVLink` error rates per link.
    pub link_rates: &'a [LinkErrorRates],
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn round_pct(fraction: f64) -> u32 {
    (fraction.clamp(0.0, 10.0) * 100.0).round() as u32
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn round_positive_rate(rate: f64) -> u64 {
    if !rate.is_finite() || rate <= 1.0 {
        1
    } else {
        rate.round() as u64
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn format_held_gib(bytes: u64) -> String {
    let gib = (bytes as f64) / GIB_F64;
    let whole = gib.max(0.0).round() as u64;
    if whole >= 1 {
        format!("{whole} GB")
    } else {
        format!("{:.1} GB", gib.max(0.1))
    }
}

#[allow(clippy::cast_precision_loss)]
fn bytes_to_gib(bytes: u64) -> f64 {
    (bytes as f64) / GIB_F64
}

/// Counts how many trailing samples in `timestamps` lie within `max_age` of the latest timestamp
/// (including one boundary sample at or just past `max_age` when available).
#[must_use]
pub fn window_for_duration(
    timestamps: &Ring<SystemTime>,
    max_age: Duration,
    include_boundary: bool,
) -> usize {
    let Some(&newest) = timestamps.latest() else {
        return 0;
    };
    let len = timestamps.len();
    let mut count = 0usize;
    for offset in 0..len {
        let idx = len - 1 - offset;
        let Some(&ts) = timestamps.get(idx) else {
            break;
        };
        let age = newest.duration_since(ts).unwrap_or(Duration::ZERO);
        if age < max_age {
            count += 1;
        } else {
            if include_boundary && (age == max_age || count <= 1) {
                count += 1;
            }
            break;
        }
    }
    count.max(1)
}

/// Computes per-minute `NVLink` error rate and delta for one cumulative counter ring.
#[must_use]
pub fn counter_rate_per_min(
    counter_history: &Ring<Option<u64>>,
    timestamps: &Ring<SystemTime>,
) -> (u64, f64) {
    let window = window_for_duration(timestamps, Duration::from_secs(60), true);
    counter_rate_in_window(counter_history, timestamps, window)
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn counter_rate_in_window(
    counter_history: &Ring<Option<u64>>,
    timestamps: &Ring<SystemTime>,
    window: usize,
) -> (u64, f64) {
    let window = window.min(counter_history.len());
    let mut readings = counter_history
        .iter_last(window)
        .zip(timestamps.iter_last(window))
        .filter_map(|(&value, &ts)| value.map(|v| (v, ts)));
    let Some((mut base, mut start)) = readings.next() else {
        return (0, 0.0);
    };
    let (mut latest, mut end) = (base, start);
    for (value, ts) in readings {
        if value < latest || ts < end {
            // A reset starts a new counter interval.
            (base, start) = (value, ts);
        }
        (latest, end) = (value, ts);
    }
    let elapsed = end.duration_since(start).unwrap_or_default().as_secs_f64();
    if elapsed == 0.0 {
        return (0, 0.0);
    }
    let delta = latest - base;
    (delta, delta as f64 * 60.0 / elapsed)
}

/// Checks five minutes of `SM` activity sampled at exactly 1 Hz, including both endpoints.
#[must_use]
pub fn is_idle_for_five_minutes(sm_active: &Ring<Option<f32>>) -> bool {
    sm_active.len() > IDLE_HOLD_SAMPLES
        && sm_active
            .iter_last(IDLE_HOLD_SAMPLES + 1)
            .all(|sample| matches!(sample, Some(v) if *v < IDLE_SM_THRESHOLD))
}

/// Finds jobs holding `GPU` memory on `GPU`s that have been idle for 5 minutes.
#[must_use]
pub fn find_idle_memory_jobs<S1, S2>(
    jobs: &[Job],
    idle_5m_gpus: &HashSet<u32, S1>,
    gpu_fb_used: &HashMap<u32, u64, S2>,
) -> Vec<IdleJobHold>
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    idle_memory_jobs(jobs, gpu_fb_used, |_, gpu| idle_5m_gpus.contains(&gpu))
}

pub(super) fn idle_memory_jobs<S: std::hash::BuildHasher>(
    jobs: &[Job],
    gpu_fb_used: &HashMap<u32, u64, S>,
    is_idle: impl Fn(&Job, u32) -> bool,
) -> Vec<IdleJobHold> {
    let mut out = Vec::new();
    for job in jobs {
        let idle_gpus: Vec<u32> = job
            .gpus
            .iter()
            .copied()
            .filter(|&g| is_idle(job, g))
            .collect();
        if idle_gpus.is_empty() {
            continue;
        }
        let all_job_gpus_idle = idle_gpus.len() == job.gpus.len();
        let mut held_bytes = 0u64;
        for &gpu in &idle_gpus {
            let known = job
                .ranks
                .iter()
                .flat_map(|r| &r.usages)
                .filter(|u| u.gpu_index == gpu)
                .filter_map(|u| u.used_bytes)
                .reduce(u64::saturating_add);
            let bytes = known.or_else(|| {
                // Device memory cannot be apportioned across multiple jobs.
                if jobs
                    .iter()
                    .any(|j| j.root_pid != job.root_pid && j.gpus.contains(&gpu))
                {
                    return None;
                }
                gpu_fb_used.get(&gpu).copied()
            });
            held_bytes = held_bytes.saturating_add(bytes.unwrap_or(0));
        }
        if held_bytes > 0 {
            out.push(IdleJobHold {
                root_pid: job.root_pid,
                job_name: job.name.clone(),
                idle_gpus,
                all_job_gpus_idle,
                held_bytes,
            });
        }
    }
    out
}

/// Reference sample count at 1 Hz for the sustained straggler and spin-wait hit ratio.
pub const STRAGGLER_HOLD_SAMPLES: usize = 30;

/// Summary of a sustained within-job straggler ready to emit an [`Alert`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SustainedStraggler {
    /// Root `PID` of the job.
    pub root_pid: u32,
    /// Shortened job name.
    pub job_name: String,
    /// Attributed straggler record.
    pub straggler: crate::model::jobs::JobStraggler,
}

/// Summary of a sustained collective `spin-wait` ready to emit an [`Alert`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SustainedSpinWait {
    /// Optional root `PID` of the job (`None` when process visibility is unavailable).
    pub root_pid: Option<u32>,
    /// Optional shortened job name.
    pub job_name: Option<String>,
    /// Sorted `GPU` indices spinning in barrier wait for at least 30 seconds.
    pub gpus: Vec<u32>,
}

/// Appends sustained straggler and collective `spin-wait` alerts onto `out`.
pub fn append_workload_alerts(
    taken_at: SystemTime,
    stragglers: &[SustainedStraggler],
    spin_waits: &[SustainedSpinWait],
    out: &mut Vec<Alert>,
) {
    for item in stragglers {
        let gpu = item.straggler.gpu_index;
        let rank_tag = item
            .straggler
            .local_rank
            .map_or_else(String::new, |r| format!(" (rank {r})"));
        let clause = item.straggler.summary_clause();
        let verb = if item.straggler.gpu_sm_pct > item.straggler.peer_sm_pct {
            "pacing peers"
        } else {
            "lagging peers"
        };
        out.push(Alert {
            key: AlertKey::JobStraggler {
                root_pid: item.root_pid,
                gpu,
                rank: item.straggler.local_rank,
            },
            level: AlertLevel::Warn,
            gpu_index: gpu,
            text: format!(
                "GPU{gpu} straggler \u{b7} {} ({})",
                item.job_name,
                item.straggler.cause.short_label()
            ),
            short_text: format!("GPU{gpu} straggler"),
            long_text: format!(
                "GPU {gpu}{rank_tag}: {verb} in {} for 30+ seconds ({clause}).",
                item.job_name
            ),
            active: true,
            last_active_at: taken_at,
        });
    }

    for sw in spin_waits {
        let Some(&primary_gpu) = sw.gpus.first() else {
            continue;
        };
        let gpu_range = format_gpu_list(&sw.gpus);
        let (key, text, long_text) = if let (Some(root_pid), Some(job_name)) =
            (sw.root_pid, sw.job_name.as_deref())
        {
            (
                AlertKey::JobSpinWait { root_pid },
                format!("GPU{gpu_range} spin-wait \u{b7} {job_name} waiting on barrier"),
                format!(
                    "GPU {gpu_range}: {job_name} has spent 30+ seconds spinning on SMs with zero tensor, HBM, and link traffic (likely waiting on a stalled rank or remote node)."
                ),
            )
        } else {
            (
                AlertKey::GpuSpinWait { gpu: primary_gpu },
                format!("GPU{gpu_range} spin-wait \u{b7} barrier stall"),
                format!(
                    "GPU {gpu_range}: SMs have spun for 30+ seconds with zero tensor, HBM, and link traffic (likely waiting on a collective barrier)."
                ),
            )
        };
        out.push(Alert {
            key,
            level: AlertLevel::Warn,
            gpu_index: primary_gpu,
            text,
            short_text: format!("GPU{gpu_range} spin-wait"),
            long_text,
            active: true,
            last_active_at: taken_at,
        });
    }
}

/// Evaluates all currently active alerts on this tick (before 60-second retention merging).
#[must_use]
pub fn evaluate_tick_alerts(
    taken_at: SystemTime,
    gpus: &[GpuAlertInput<'_>],
    idle_holds: &[IdleJobHold],
) -> Vec<Alert> {
    let mut out = Vec::new();
    for input in gpus {
        evaluate_gpu_alerts(taken_at, input, &mut out);
    }
    for hold in idle_holds {
        let Some(&primary_gpu) = hold.idle_gpus.first() else {
            continue;
        };
        let gpu_range = format_gpu_list(&hold.idle_gpus);
        let mem_str = format_held_gib(hold.held_bytes);
        out.push(Alert {
            key: AlertKey::JobIdle {
                root_pid: hold.root_pid,
            },
            level: AlertLevel::Warn,
            gpu_index: primary_gpu,
            text: format!(
                "GPU{gpu_range} idle 5 min \u{b7} {} holds {mem_str}",
                hold.job_name
            ),
            short_text: format!("GPU{gpu_range} idle"),
            long_text: format!(
                "GPU {gpu_range}: {} holds {mem_str} of memory while SM active stayed below 2% for 5 minutes.",
                hold.job_name
            ),
            active: true,
            last_active_at: taken_at,
        });
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn evaluate_gpu_alerts(taken_at: SystemTime, input: &GpuAlertInput<'_>, out: &mut Vec<Alert>) {
    let gpu = input.sample;
    let idx = gpu.index;

    if !input.reconnecting {
        evaluate_memory_alerts(taken_at, gpu, out);
        evaluate_health_alerts(taken_at, gpu, out);
    }

    // Rule 2 (Bad): new XID seen since smtop started.
    if let Some(code) = input.new_xid {
        out.push(Alert {
            key: AlertKey::Xid { gpu: idx, code },
            level: AlertLevel::Bad,
            gpu_index: idx,
            text: format!("GPU{idx} XID {code}"),
            short_text: format!("GPU{idx} XID {code}"),
            long_text: format!("GPU {idx}: driver reported XID {code} during this session."),
            active: true,
            last_active_at: taken_at,
        });
    }

    // Rule 4 (Warn): SW_POWER_CAP active in > 20% of the last minute.
    if input.power_cap_fraction_60s > POWER_CAP_WARN_THRESHOLD {
        let pct = round_pct(f64::from(input.power_cap_fraction_60s));
        out.push(Alert {
            key: AlertKey::PowerCap { gpu: idx },
            level: AlertLevel::Warn,
            gpu_index: idx,
            text: format!("GPU{idx} power cap \u{b7} {pct}% of last min"),
            short_text: format!("GPU{idx} power cap"),
            long_text: format!(
                "GPU {idx}: the driver cut clocks to stay under the power limit for {pct}% of the last minute."
            ),
            active: true,
            last_active_at: taken_at,
        });
    }

    // Rule 5 (Warn): SW_THERMAL | HW_THERMAL | HW_SLOWDOWN | HW_POWER_BRAKE active in the last minute.
    if input.thermal_60s || input.hw_slowdown_60s {
        let (text, short_text, long_text) = if input.thermal_60s {
            (
                format!("GPU{idx} thermal slowdown"),
                format!("GPU{idx} thermal"),
                format!(
                    "GPU {idx}: clocks were throttled due to thermal slowdown in the last minute."
                ),
            )
        } else {
            (
                format!("GPU{idx} hardware slowdown"),
                format!("GPU{idx} HW slow"),
                format!(
                    "GPU {idx}: hardware slowdown or power brake throttled the GPU in the last minute."
                ),
            )
        };
        out.push(Alert {
            key: AlertKey::Thermal { gpu: idx },
            level: AlertLevel::Warn,
            gpu_index: idx,
            text,
            short_text,
            long_text,
            active: true,
            last_active_at: taken_at,
        });
    }

    // Rule 6 (Warn): NVLink replay, recovery, data CRC, or flit CRC rising over last minute.
    for link_rate in input.link_rates {
        if let Some((rate, unit)) = link_rate.dominant_error() {
            let link = link_rate.link;
            out.push(Alert {
                key: AlertKey::NvlinkError { gpu: idx, link },
                level: AlertLevel::Warn,
                gpu_index: idx,
                text: format!("GPU{idx} link {link} \u{b7} {rate} {unit}"),
                short_text: format!("GPU{idx} link {link}"),
                long_text: format!(
                    "GPU {idx}: NVLink link {link} recorded {rate} {unit} in the last minute."
                ),
                active: true,
                last_active_at: taken_at,
            });
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn evaluate_memory_alerts(taken_at: SystemTime, gpu: &GpuSample, out: &mut Vec<Alert>) {
    let idx = gpu.index;
    let has_slice_mem = !gpu.migs.is_empty()
        && gpu
            .migs
            .iter()
            .any(|m| m.fb_total_bytes.value().is_some_and(|t| t > 0));

    if has_slice_mem {
        for mig in &gpu.migs {
            if let (Some(used), Some(total)) =
                (mig.fb_used_bytes.value(), mig.fb_total_bytes.value())
                && total > 0
            {
                let frac = (used as f64) / (total as f64);
                if frac > MEM_BAD_THRESHOLD {
                    let pct = round_pct(frac);
                    let slice = mig.gpu_instance;
                    let profile_note = if mig.profile.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", mig.profile)
                    };
                    out.push(Alert {
                        key: AlertKey::MigMemory { gpu: idx, slice },
                        level: AlertLevel::Bad,
                        gpu_index: idx,
                        text: format!("GPU{idx} slice {slice} mem {pct}%"),
                        short_text: format!("GPU{idx}/{slice} mem {pct}%"),
                        long_text: format!(
                            "GPU {idx}, MIG slice {slice}{profile_note}: {:.1} of {:.1} GB used ({pct}%).",
                            bytes_to_gib(used),
                            bytes_to_gib(total),
                        ),
                        active: true,
                        last_active_at: taken_at,
                    });
                }
            }
        }
    } else if let (Some(used), Some(total)) =
        (gpu.fb_used_bytes.value(), gpu.fb_total_bytes.value())
        && total > 0
    {
        let frac = (used as f64) / (total as f64);
        if frac > MEM_BAD_THRESHOLD {
            let pct = round_pct(frac);
            out.push(Alert {
                key: AlertKey::GpuMemory { gpu: idx },
                level: AlertLevel::Bad,
                gpu_index: idx,
                text: format!("GPU{idx} mem {pct}% \u{b7} OOM risk"),
                short_text: format!("GPU{idx} mem {pct}%"),
                long_text: format!(
                    "GPU {idx}: {:.1} of {:.1} GB used ({pct}%). The next allocation spike may run out of memory.",
                    bytes_to_gib(used),
                    bytes_to_gib(total),
                ),
                active: true,
                last_active_at: taken_at,
            });
        }
    }
}

fn evaluate_health_alerts(taken_at: SystemTime, gpu: &GpuSample, out: &mut Vec<Alert>) {
    let idx = gpu.index;

    // Rule 3a (Bad): ecc_dbe_total > 0.
    if let Some(dbe) = gpu.health.ecc_dbe_total.value()
        && dbe > 0
    {
        out.push(Alert {
            key: AlertKey::EccDbe { gpu: idx },
            level: AlertLevel::Bad,
            gpu_index: idx,
            text: format!("GPU{idx} uncorrectable ECC"),
            short_text: format!("GPU{idx} ECC DBE"),
            long_text: format!("GPU {idx}: {dbe} uncorrectable double-bit ECC error(s) recorded."),
            active: true,
            last_active_at: taken_at,
        });
    }

    // Rule 3b (Bad): row_remap_failure == true.
    if gpu.health.row_remap_failure.value() == Some(true) {
        out.push(Alert {
            key: AlertKey::RowRemapFailure { gpu: idx },
            level: AlertLevel::Bad,
            gpu_index: idx,
            text: format!("GPU{idx} row remap failed"),
            short_text: format!("GPU{idx} remap fail"),
            long_text: format!("GPU {idx}: HBM row remapping failed; the device needs service."),
            active: true,
            last_active_at: taken_at,
        });
    }

    // Rule 7 (Warn): retired_pages_pending == true or remapped_rows_uncorrectable > 0.
    let retired = gpu.health.retired_pages_pending.value() == Some(true);
    let remapped = gpu.health.remapped_rows_uncorrectable.value().unwrap_or(0);
    if retired || remapped > 0 {
        let text = if retired {
            format!("GPU{idx} row remap pending")
        } else if remapped == 1 {
            format!("GPU{idx} 1 row remapped")
        } else {
            format!("GPU{idx} {remapped} rows remapped")
        };
        let long_text = match (retired, remapped > 0) {
            (true, true) => format!(
                "GPU {idx}: retired pages await reset and {remapped} uncorrectable row remap(s) occurred."
            ),
            (true, false) => format!("GPU {idx}: retired pages are awaiting a device reset."),
            (false, _) => {
                format!("GPU {idx}: {remapped} row(s) were remapped due to uncorrectable errors.")
            }
        };
        out.push(Alert {
            key: AlertKey::RowRemapPending { gpu: idx },
            level: AlertLevel::Warn,
            gpu_index: idx,
            text,
            short_text: format!("GPU{idx} remap"),
            long_text,
            active: true,
            last_active_at: taken_at,
        });
    }
}

/// Tracks active and recently cleared alerts across ticks to enforce the 60-second hold window.
#[derive(Clone, Debug, Default)]
pub struct AlertTracker {
    entries: HashMap<AlertKey, Alert>,
}

impl AlertTracker {
    /// Creates an empty alert tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Merges `current` active alerts at `taken_at`, retains cleared alerts for 60 seconds,
    /// and returns all alerts sorted with [`AlertLevel::Bad`] before [`AlertLevel::Warn`].
    pub fn update(&mut self, taken_at: SystemTime, current: Vec<Alert>) -> Vec<Alert> {
        let mut active_keys = HashSet::with_capacity(current.len());
        for mut alert in current {
            alert.active = true;
            alert.last_active_at = taken_at;
            active_keys.insert(alert.key);
            self.entries.insert(alert.key, alert);
        }

        let has_active_gpu_spin = active_keys
            .iter()
            .any(|k| matches!(k, AlertKey::GpuSpinWait { .. }));
        self.entries.retain(|key, entry| {
            if active_keys.contains(key) {
                return true;
            }
            if has_active_gpu_spin && matches!(key, AlertKey::GpuSpinWait { .. }) {
                return false;
            }
            entry.active = false;
            taken_at
                .duration_since(entry.last_active_at)
                .unwrap_or(Duration::ZERO)
                <= ALERT_HOLD_DURATION
        });

        let mut alerts: Vec<Alert> = self.entries.values().cloned().collect();
        alerts.sort_by_key(|a| (a.level, a.gpu_index, a.key));
        alerts
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::model::jobs::{JobRank, RankGpuUsage, WorkerSummary};
    use crate::snapshot::{Health, MigSample, Profiling, Reading};

    const GIB: u64 = 1 << 30;

    fn at_sec(sec: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(sec)
    }

    #[test]
    fn counter_rate_per_min_handles_deltas_resets_and_long_intervals() {
        let mut counts = Ring::with_capacity(70);
        let mut times = Ring::with_capacity(70);

        // Single sample -> 0 delta.
        counts.push(Some(100));
        times.push(at_sec(0));
        assert_eq!(counter_rate_per_min(&counts, &times), (0, 0.0));

        // Rising by 12 within 60s -> delta 12, 12.0/min.
        counts.push(None);
        times.push(at_sec(10));
        counts.push(Some(112));
        times.push(at_sec(60));
        let (delta, rate) = counter_rate_per_min(&counts, &times);
        assert_eq!(delta, 12);
        assert!((rate - 12.0).abs() < 1e-6);

        // Counter reset (newest < oldest) -> saturates to 0.
        let mut reset_counts = Ring::with_capacity(10);
        let mut reset_times = Ring::with_capacity(10);
        reset_counts.push(Some(50));
        reset_times.push(at_sec(0));
        reset_counts.push(Some(2));
        reset_times.push(at_sec(5));
        assert_eq!(counter_rate_per_min(&reset_counts, &reset_times), (0, 0.0));

        // With only two readings the best available interval is the full 120 seconds.
        let mut slow_counts = Ring::with_capacity(65);
        let mut slow_times = Ring::with_capacity(65);
        slow_counts.push(Some(0));
        slow_times.push(at_sec(0));
        slow_counts.push(Some(24));
        slow_times.push(at_sec(120));
        let (d2, r2) = counter_rate_per_min(&slow_counts, &slow_times);
        assert_eq!(d2, 24);
        assert!((r2 - 12.0).abs() < 1e-6);

        for (step, samples, expected_delta) in [(2, 60, 12), (25, 2, 10)] {
            counts.clear();
            times.clear();
            for i in 0..=samples {
                counts.push(Some(i * step / 5));
                times.push(at_sec(i * step));
            }
            assert_eq!(
                counter_rate_per_min(&counts, &times),
                (expected_delta, 12.0)
            );
        }
        times.clear();
        for _ in 0..3 {
            times.push(at_sec(5));
        }
        assert_eq!(counter_rate_per_min(&counts, &times), (0, 0.0));
    }

    fn sample_alert_gpus() -> (Vec<GpuSample>, [LinkErrorRates; 1]) {
        let gpu0 = GpuSample {
            index: 0,
            mig_enabled: true,
            migs: vec![MigSample {
                gpu_instance: 2,
                profile: "1g.10gb".to_owned(),
                fb_total_bytes: Reading::Value(1000),
                fb_used_bytes: Reading::Value(960),
                prof: Profiling::default(),
            }],
            ..GpuSample::default()
        };
        let gpu1 = GpuSample {
            index: 1,
            health: Health {
                retired_pages_pending: Reading::Value(true),
                remapped_rows_uncorrectable: Reading::Value(2),
                ..Health::default()
            },
            ..GpuSample::default()
        };
        let gpu2 = GpuSample {
            index: 2,
            health: Health {
                ecc_dbe_total: Reading::Value(3),
                row_remap_failure: Reading::Value(true),
                ..Health::default()
            },
            ..GpuSample::default()
        };
        let gpu3 = GpuSample {
            index: 3,
            ..GpuSample::default()
        };
        let gpu4 = GpuSample {
            index: 4,
            ..GpuSample::default()
        };
        let gpu5 = GpuSample {
            index: 5,
            ..GpuSample::default()
        };
        let gpu7 = GpuSample {
            index: 7,
            fb_total_bytes: Reading::Value(100 * GIB),
            fb_used_bytes: Reading::Value(98 * GIB),
            ..GpuSample::default()
        };
        let gpu7_links = [LinkErrorRates {
            link: 11,
            replay_delta: 12,
            replays_per_min: 12.0,
            ..LinkErrorRates::default()
        }];
        (vec![gpu0, gpu1, gpu2, gpu3, gpu4, gpu5, gpu7], gpu7_links)
    }

    fn plain_input(sample: &GpuSample) -> GpuAlertInput<'_> {
        GpuAlertInput {
            sample,
            reconnecting: false,
            new_xid: None,
            power_cap_fraction_60s: 0.0,
            thermal_60s: false,
            hw_slowdown_60s: false,
            link_rates: &[],
        }
    }

    #[test]
    fn all_eight_alert_conditions_fire_with_expected_texts_and_bad_before_warn() {
        let t = at_sec(300);
        let (g, gpu7_links) = sample_alert_gpus();
        let inputs = vec![
            plain_input(&g[0]),
            plain_input(&g[1]),
            plain_input(&g[2]),
            GpuAlertInput {
                new_xid: Some(79),
                ..plain_input(&g[3])
            },
            GpuAlertInput {
                thermal_60s: true,
                ..plain_input(&g[4])
            },
            GpuAlertInput {
                power_cap_fraction_60s: 0.87,
                ..plain_input(&g[5])
            },
            GpuAlertInput {
                power_cap_fraction_60s: 0.20,
                link_rates: &gpu7_links,
                ..plain_input(&g[6])
            },
        ];

        let idle_holds = vec![IdleJobHold {
            root_pid: 9004,
            job_name: "vllm serve".to_owned(),
            idle_gpus: vec![6, 7],
            all_job_gpus_idle: true,
            held_bytes: 74 * GIB,
        }];

        let mut tracker = AlertTracker::new();
        let alerts = tracker.update(t, evaluate_tick_alerts(t, &inputs, &idle_holds));

        let texts: Vec<&str> = alerts.iter().map(|a| a.text.as_str()).collect();
        assert!(texts.contains(&"GPU0 slice 2 mem 96%"), "{texts:?}");
        assert!(texts.contains(&"GPU7 mem 98% \u{b7} OOM risk"), "{texts:?}");
        assert!(texts.contains(&"GPU3 XID 79"), "{texts:?}");
        assert!(texts.contains(&"GPU2 uncorrectable ECC"), "{texts:?}");
        assert!(texts.contains(&"GPU2 row remap failed"), "{texts:?}");
        assert!(
            texts.contains(&"GPU5 power cap \u{b7} 87% of last min"),
            "{texts:?}"
        );
        assert!(texts.contains(&"GPU4 thermal slowdown"), "{texts:?}");
        assert!(
            texts.contains(&"GPU7 link 11 \u{b7} 12 replays/min"),
            "{texts:?}"
        );
        assert!(texts.contains(&"GPU1 row remap pending"), "{texts:?}");
        assert!(
            texts.contains(&"GPU6-7 idle 5 min \u{b7} vllm serve holds 74 GB"),
            "{texts:?}"
        );
        assert_eq!(alerts.len(), 10);

        let first_warn = alerts
            .iter()
            .position(|a| a.level == AlertLevel::Warn)
            .unwrap();
        assert!(
            alerts[..first_warn]
                .iter()
                .all(|a| a.level == AlertLevel::Bad)
        );
        assert!(
            alerts[first_warn..]
                .iter()
                .all(|a| a.level == AlertLevel::Warn)
        );
        assert!(
            alerts
                .iter()
                .all(|a| !a.short_text.is_empty() && !a.long_text.is_empty() && a.active)
        );
    }

    #[test]
    fn tracker_retains_cleared_alerts_for_sixty_seconds_then_drops_them() {
        let mut tracker = AlertTracker::new();
        let gpu7 = GpuSample {
            index: 7,
            fb_total_bytes: Reading::Value(100 * GIB),
            fb_used_bytes: Reading::Value(98 * GIB),
            ..GpuSample::default()
        };
        let input = [GpuAlertInput {
            sample: &gpu7,
            reconnecting: false,
            new_xid: None,
            power_cap_fraction_60s: 0.0,
            thermal_60s: false,
            hw_slowdown_60s: false,
            link_rates: &[],
        }];

        let a0 = tracker.update(at_sec(10), evaluate_tick_alerts(at_sec(10), &input, &[]));
        assert_eq!(a0.len(), 1);
        assert!(a0[0].active);

        let a1 = tracker.update(at_sec(11), Vec::new());
        assert_eq!(a1.len(), 1);
        assert!(!a1[0].active);

        let a60 = tracker.update(at_sec(70), Vec::new());
        assert_eq!(a60.len(), 1);
        assert!(!a60[0].active);

        let a61 = tracker.update(at_sec(71), Vec::new());
        assert!(a61.is_empty());
    }

    #[test]
    fn one_hz_idle_window_includes_both_endpoints() {
        let mut ring = Ring::with_capacity(310);
        for _ in 0..300 {
            ring.push(Some(0.01));
        }
        assert!(!is_idle_for_five_minutes(&ring));
        ring.push(Some(0.019));
        assert!(is_idle_for_five_minutes(&ring));

        let mut broken = ring.clone();
        broken.push(Some(0.05));
        assert!(!is_idle_for_five_minutes(&broken));
        let mut blanked = ring;
        blanked.push(None);
        assert!(!is_idle_for_five_minutes(&blanked));
    }

    #[test]
    fn sole_owner_can_use_device_totals_when_process_memory_is_unknown() {
        let job = Job {
            root_pid: 123,
            root_proc: None,
            root_holds_gpu: true,
            user: None,
            container: None,
            name: "vllm serve".to_owned(),
            label: "vllm serve".to_owned(),
            gpus: vec![6, 7],
            gpu_mem_bytes: 0,
            ranks: vec![JobRank {
                pid: 123,
                proc_info: None,
                local_rank: None,
                gpus: vec![6, 7],
                usages: vec![
                    RankGpuUsage {
                        gpu_index: 6,
                        gpu_instance: None,
                        used_bytes: None,
                        share: None,
                        enc_share: None,
                        dec_share: None,
                    },
                    RankGpuUsage {
                        gpu_index: 7,
                        gpu_instance: None,
                        used_bytes: None,
                        share: None,
                        enc_share: None,
                        dec_share: None,
                    },
                ],
                gpu_mem_bytes: 0,
                mean_share: None,
                mean_enc_share: None,
                mean_dec_share: None,
            }],
            workers: WorkerSummary::default(),
            outlier_gpus: Vec::new(),
            stragglers: Vec::new(),
            spin_wait_gpus: Vec::new(),
        };
        let holds = find_idle_memory_jobs(
            &[job],
            &HashSet::from([6, 7]),
            &HashMap::from([(6, 37 * GIB), (7, 37 * GIB)]),
        );
        assert_eq!(holds.len(), 1);
        assert_eq!(holds[0].held_bytes, 74 * GIB);
        assert!(holds[0].all_job_gpus_idle);
    }

    #[test]
    fn dominant_link_errors_respect_counter_kinds() {
        let clean = LinkErrorRates::default();
        assert!(!clean.has_errors());
        assert_eq!(clean.dominant_error(), None);

        let rec = LinkErrorRates {
            link: 1,
            recovery_delta: 3,
            recoveries_per_min: 3.0,
            ..LinkErrorRates::default()
        };
        assert!(rec.has_errors());
        assert_eq!(rec.dominant_error(), Some((3, "recoveries/min")));
        let dcrc = LinkErrorRates {
            link: 2,
            data_crc_delta: 4,
            data_crc_per_min: 4.0,
            ..LinkErrorRates::default()
        };
        assert_eq!(dcrc.dominant_error(), Some((4, "data CRC/min")));
        let fcrc = LinkErrorRates {
            link: 3,
            flit_crc_delta: 5,
            flit_crc_per_min: 5.0,
            ..LinkErrorRates::default()
        };
        assert_eq!(fcrc.dominant_error(), Some((5, "flit CRC/min")));
    }

    #[test]
    fn remap_pending_variants_and_sub_gib_memory_formatting() {
        let t = at_sec(50);
        let retired_only = GpuSample {
            index: 1,
            health: Health {
                retired_pages_pending: Reading::Value(true),
                ..Health::default()
            },
            ..GpuSample::default()
        };
        let remapped_single = GpuSample {
            index: 2,
            health: Health {
                remapped_rows_uncorrectable: Reading::Value(1),
                ..Health::default()
            },
            ..GpuSample::default()
        };
        let remapped_only = GpuSample {
            index: 4,
            health: Health {
                remapped_rows_uncorrectable: Reading::Value(4),
                ..Health::default()
            },
            ..GpuSample::default()
        };
        let reconnecting_bad = GpuSample {
            index: 3,
            fb_total_bytes: Reading::Value(100),
            fb_used_bytes: Reading::Value(99),
            ..GpuSample::default()
        };
        let inputs = [
            plain_input(&retired_only),
            plain_input(&remapped_single),
            plain_input(&remapped_only),
            GpuAlertInput {
                reconnecting: true,
                ..plain_input(&reconnecting_bad)
            },
        ];
        let small_hold = [IdleJobHold {
            root_pid: 55,
            job_name: "tiny".to_owned(),
            idle_gpus: vec![0],
            all_job_gpus_idle: true,
            held_bytes: 200 << 20, // 0.2 GiB
        }];
        let alerts = evaluate_tick_alerts(t, &inputs, &small_hold);
        assert_eq!(alerts.len(), 4);
        assert_eq!(alerts[0].text, "GPU1 row remap pending");
        assert!(alerts[0].long_text.contains("awaiting a device reset"));
        assert_eq!(alerts[1].text, "GPU2 1 row remapped");
        assert!(alerts[1].long_text.contains("1 row(s)"));
        assert_eq!(alerts[2].text, "GPU4 4 rows remapped");
        assert!(alerts[2].long_text.contains("4 row(s)"));
        assert!(alerts[3].text.contains("0.2 GB"));
    }

    #[test]
    fn sustained_straggler_and_spin_wait_alerts_format_actionable_texts() {
        use crate::model::jobs::{JobStraggler, StragglerCause};

        let t = at_sec(120);
        let stragglers = [SustainedStraggler {
            root_pid: 4000,
            job_name: "torchrun train.py".to_owned(),
            straggler: JobStraggler {
                gpu_index: 5,
                local_rank: Some(5),
                cause: StragglerCause::PowerCap,
                gpu_sm_pct: 52,
                peer_sm_pct: 87,
                clock_mhz: Some((1410, 1980)),
            },
        }];
        let spin_waits = [
            SustainedSpinWait {
                root_pid: Some(5000),
                job_name: Some("torchrun pretrain.py".to_owned()),
                gpus: vec![0, 1, 2, 3],
            },
            SustainedSpinWait {
                root_pid: None,
                job_name: None,
                gpus: vec![7],
            },
        ];

        let mut out = Vec::new();
        append_workload_alerts(t, &stragglers, &spin_waits, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].gpu_index, 5);
        assert!(out[0].text.contains("GPU5 straggler"), "{}", out[0].text);
        assert!(out[0].text.contains("power cap"), "{}", out[0].text);
        assert!(out[0].long_text.contains("rank 5"), "{}", out[0].long_text);
        assert!(out[1].text.contains("GPU0-3 spin-wait"), "{}", out[1].text);
        assert!(
            out[1].long_text.contains("torchrun pretrain.py"),
            "{}",
            out[1].long_text
        );
        assert!(out[2].text.contains("GPU7 spin-wait"), "{}", out[2].text);
    }

    #[test]
    fn sub_minute_rates_hw_slowdown_alerts_and_ungrouped_spin_supersession() {
        // 1. Sub-minute 200ms sampling scales counter_rate_per_min accurately (~60/min over 19.8s).
        let mut counts = Ring::with_capacity(120);
        let mut times = Ring::with_capacity(120);
        for t in 0..100_u64 {
            counts.push(Some(10 + t / 5));
            times.push(SystemTime::UNIX_EPOCH + Duration::from_millis(t * 200));
        }
        let (delta, rate) = counter_rate_per_min(&counts, &times);
        assert_eq!(delta, 19);
        assert!((rate - 57.57).abs() < 2.0, "rate={rate}");

        // 2. HW_SLOWDOWN | HW_POWER_BRAKE without SW/HW_THERMAL still emits hardware slowdown alert.
        let gpu1 = GpuSample {
            index: 1,
            ..GpuSample::default()
        };
        let mut inp = plain_input(&gpu1);
        inp.hw_slowdown_60s = true;
        let hw_alerts = evaluate_tick_alerts(at_sec(40), &[inp], &[]);
        assert_eq!(hw_alerts.len(), 1);
        assert_eq!(hw_alerts[0].key, AlertKey::Thermal { gpu: 1 });
        assert!(hw_alerts[0].text.contains("slowdown"));

        // 3. Ungrouped GpuSpinWait shifting primary_gpu from 0 to 1 supersedes stale GPU0 key.
        let mut tracker = AlertTracker::new();
        let mut t0 = Vec::new();
        append_workload_alerts(
            at_sec(35),
            &[],
            &[SustainedSpinWait {
                root_pid: None,
                job_name: None,
                gpus: vec![0, 1, 2, 3],
            }],
            &mut t0,
        );
        assert_eq!(tracker.update(at_sec(35), t0).len(), 1);

        let mut t1 = Vec::new();
        append_workload_alerts(
            at_sec(36),
            &[],
            &[SustainedSpinWait {
                root_pid: None,
                job_name: None,
                gpus: vec![1, 2, 3],
            }],
            &mut t1,
        );
        let merged = tracker.update(at_sec(36), t1);
        assert_eq!(merged.len(), 1, "merged={merged:?}");
        assert!(merged[0].active);
        assert!(merged[0].short_text.contains("GPU1-3"));
    }
}
