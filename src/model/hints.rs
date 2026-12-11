// src/model/hints.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! 10-sample medians, ordered hint rules, and `?` (`Why`) evidence reports.

use crate::model::history::GpuHistory;
use crate::model::ring::{Ring, median_f32, median_f64};
use crate::snapshot::{DcgmStatus, reasons};

/// Number of recent ticks used for hint medians and power-cap majority checks.
pub const MEDIAN_WINDOW: usize = 10;

/// Visual emphasis tone for a [`Hint`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HintTone {
    /// Healthy utilization (`compute ✓`).
    Ok,
    /// Potential bottleneck or attention state.
    Warn,
    /// Neutral or informational state.
    #[default]
    Dim,
}

/// Classification produced by the ordered hint engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HintKind {
    /// Clocks are throttled by the software power limit.
    PowerCap,
    /// Thermal or hardware slowdown (`SW_THERMAL`, `HW_THERMAL`, `HW_SLOWDOWN`, `HW_POWER_BRAKE`) is active.
    ThermalSlowdown,
    /// `GPU` is idle while holding a process (or processes are hidden).
    Idle,
    /// `GPU` is idle with no compute processes attached.
    Free,
    /// Tensor pipes are well utilized (`> 60%`).
    ComputeOk,
    /// `HBM` interface is busy (`> 55%`) without high tensor utilization.
    HbmBound,
    /// `NVLink` utilization is high (`> 60%`) while `SM` active is low (`< 50%`).
    CommBound,
    /// `SM` active is high (`> 50%`) while warp occupancy is low (`< 15%`).
    LowOccupancy,
    /// `SM`s are active (`>= 5%`) with near-zero tensor, `HBM`, `FP` pipe, and link traffic (`barrier` spin-wait).
    SpinWait,
    /// No single bottleneck dominates.
    #[default]
    Mixed,
    /// Profiling counters are paused, released, or unavailable.
    NoCounters,
}

impl HintKind {
    /// Short display text shown in the `Hint` column.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PowerCap => "power cap",
            Self::ThermalSlowdown => "thermal / HW",
            Self::Idle => "idle",
            Self::Free => "free",
            Self::ComputeOk => "compute \u{2713}",
            Self::HbmBound => "HBM-bound",
            Self::CommBound => "comm-bound",
            Self::LowOccupancy => "low occupancy",
            Self::SpinWait => "spin-wait",
            Self::Mixed => "mixed",
            Self::NoCounters => "no counters",
        }
    }

    /// Emphasis tone associated with this hint kind.
    #[must_use]
    pub const fn tone(self) -> HintTone {
        match self {
            Self::ComputeOk => HintTone::Ok,
            Self::PowerCap
            | Self::ThermalSlowdown
            | Self::Idle
            | Self::HbmBound
            | Self::CommBound
            | Self::LowOccupancy
            | Self::SpinWait => HintTone::Warn,
            Self::Free | Self::Mixed | Self::NoCounters => HintTone::Dim,
        }
    }
}

/// Matched hint for one `GPU`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hint {
    /// Hint classification.
    pub kind: HintKind,
    /// Short display string.
    pub label: &'static str,
    /// Display tone.
    pub tone: HintTone,
    /// Plain-language clause explaining the match (without `"Because "` prefix).
    pub reason: &'static str,
}

impl Default for Hint {
    fn default() -> Self {
        Self::new(HintKind::NoCounters, "profiling counters are unavailable")
    }
}

impl Hint {
    /// Constructs a [`Hint`] from a [`HintKind`] and plain-language reason clause.
    #[must_use]
    pub const fn new(kind: HintKind, reason: &'static str) -> Self {
        Self {
            kind,
            label: kind.label(),
            tone: kind.tone(),
            reason,
        }
    }
}

/// 10-sample medians and power-cap majority flag for one `GPU`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HintMedians {
    /// Median `SM` active ratio over available samples in the last 10 ticks.
    pub sm_active: Option<f32>,
    /// Median `SM` occupancy ratio over available samples in the last 10 ticks.
    pub sm_occupancy: Option<f32>,
    /// Median tensor pipe active ratio over available samples in the last 10 ticks.
    pub tensor_active: Option<f32>,
    /// Median `DRAM` (`HBM`) active ratio over available samples in the last 10 ticks.
    pub dram_active: Option<f32>,
    /// Median `NVLink` utilization (`max(tx, rx) / capacity`) in the last 10 ticks.
    pub nvlink_util: Option<f32>,
    /// Median `PCIe` utilization (`max(tx, rx) / capacity`) in the last 10 ticks.
    pub pcie_util: Option<f32>,
    /// Median raw `PCIe` directional throughput (`max(tx, rx)`) in bytes per second.
    pub pcie_bytes_per_s: Option<f64>,
    /// Median maximum non-tensor `FP` pipe active ratio (`max(fp16, fp32, fp64)`) in the last 10 ticks.
    pub fp_pipe_active: Option<f32>,
    /// Median integer pipe active ratio in the last 10 ticks.
    pub int_pipe_active: Option<f32>,
    /// Median coarse `GPU` utilization (`DCGM` field 203) in the last 10 ticks.
    pub gpu_util: Option<f32>,
    /// Median `SM` clock frequency in megahertz in the last 10 ticks.
    pub sm_clock_mhz: Option<u32>,
    /// Whether `SW_POWER_CAP` was set in strictly more than half of non-blank samples.
    pub power_cap_flag: bool,
    /// Whether thermal or hardware slowdown was set in strictly more than half of non-blank samples.
    pub thermal_hw_flag: bool,
    /// Count of non-blank samples with `SW_POWER_CAP` set in the last 10 ticks.
    pub power_cap_hits: usize,
    /// Count of non-blank `event_reasons` samples in the last 10 ticks.
    pub power_cap_samples: usize,
}

/// Numbers and process visibility backing a [`WhyReport`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HintEvidence {
    /// 10-sample medians and power-cap flag.
    pub medians: HintMedians,
    /// Current `SM` clock in MHz.
    pub sm_clock_mhz: Option<u32>,
    /// Maximum `SM` clock in MHz.
    pub sm_max_clock_mhz: Option<u32>,
    /// Current power draw in watts.
    pub power_w: Option<f32>,
    /// Enforced power limit in watts.
    pub power_limit_w: Option<f32>,
    /// Whether at least one compute process is listed on this `GPU`.
    pub has_compute_process: bool,
    /// Whether `NVML` process listing is visible for this `GPU`.
    pub processes_visible: bool,
}

/// One row in the ordered rule list displayed by the `?` (`Why`) view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HintRuleEntry {
    /// Rule hint kind.
    pub kind: HintKind,
    /// Short hint text.
    pub label: &'static str,
    /// Tone when matched.
    pub tone: HintTone,
    /// Plain-language condition description.
    pub description: &'static str,
    /// True for the single winning rule (first match wins).
    pub matched: bool,
}

/// Complete explanation for the `?` (`Why`) view on a selected `GPU`.
#[derive(Clone, Debug, PartialEq)]
pub struct WhyReport {
    /// `DCGM` `GPU` index.
    pub gpu_index: u32,
    /// Winning hint.
    pub hint: Hint,
    /// Full `"Because <reason>."` sentence.
    pub because: String,
    /// Whether `DCGM` profiling counters were used (`false` in fallback mode).
    pub profiling_available: bool,
    /// Underlying medians, clocks, power, and process visibility.
    pub evidence: HintEvidence,
    /// Ordered rule table evaluated top-to-bottom, with `matched` set on the winner.
    pub rules: Vec<HintRuleEntry>,
    /// Optional within-job straggler or barrier spin-wait comparison against peer `GPU`s.
    pub peer_note: Option<String>,
    /// Whether `peer_note` highlights an active warning on this `GPU` or job.
    pub peer_warn: bool,
}

/// Evaluates `SW_POWER_CAP` (`0x4`) strict-majority (`hits * 2 > total`) over non-blank samples.
#[must_use]
pub fn power_cap_majority<I>(event_reasons: I) -> (bool, usize, usize)
where
    I: IntoIterator<Item = u64>,
{
    let mut hits = 0usize;
    let mut total = 0usize;
    for mask in event_reasons {
        total += 1;
        if (mask & reasons::SW_POWER_CAP) != 0 {
            hits += 1;
        }
    }
    (hits * 2 > total, hits, total)
}

/// Evaluates thermal or hardware slowdown strict-majority (`hits * 2 > total`) over non-blank samples.
#[must_use]
pub fn thermal_hw_majority<I>(event_reasons: I) -> bool
where
    I: IntoIterator<Item = u64>,
{
    const MASK: u64 =
        reasons::SW_THERMAL | reasons::HW_THERMAL | reasons::HW_SLOWDOWN | reasons::HW_POWER_BRAKE;
    let mut hits = 0usize;
    let mut total = 0usize;
    for mask in event_reasons {
        total += 1;
        if (mask & MASK) != 0 {
            hits += 1;
        }
    }
    hits * 2 > total
}

/// Computes 10-sample medians from recent per-`GPU` history rings.
#[must_use]
pub fn compute_medians_from_history(history: &GpuHistory) -> HintMedians {
    compute_medians_from_history_window(history, MEDIAN_WINDOW)
}

/// Computes medians from up to `window` recent samples of per-`GPU` history rings.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn compute_medians_from_history_window(history: &GpuHistory, window: usize) -> HintMedians {
    let win = window.max(1);
    let mut m = compute_medians_window(
        &history.sm_active,
        &history.sm_occupancy,
        &history.tensor_active,
        &history.dram_active,
        &history.nvlink_util,
        &history.gpu_util,
        &history.event_reasons,
        win,
    );
    let med = |ring: &Ring<Option<f32>>| median_f32(ring.iter_last(win).flatten().copied());
    m.pcie_util = med(&history.pcie_util);
    m.pcie_bytes_per_s = median_f64(
        history
            .pcie_tx_bytes_per_s
            .iter_last(win)
            .zip(history.pcie_rx_bytes_per_s.iter_last(win))
            .filter_map(|(&tx, &rx)| match (tx, rx) {
                (Some(t), Some(r)) => Some(t.max(r)),
                (Some(t), None) => Some(t),
                (None, Some(r)) => Some(r),
                (None, None) => None,
            }),
    );
    m.fp_pipe_active = med(&history.fp_pipe_active);
    m.int_pipe_active = med(&history.int_pipe_active);
    m.sm_clock_mhz = median_f64(
        history
            .sm_clock_mhz
            .iter_last(win)
            .flatten()
            .map(|&mhz| f64::from(mhz)),
    )
    .map(|v| v.round() as u32);
    m
}

/// Computes 10-sample medians from core per-`GPU` history rings.
#[must_use]
pub fn compute_medians(
    sm_active: &Ring<Option<f32>>,
    sm_occupancy: &Ring<Option<f32>>,
    tensor_active: &Ring<Option<f32>>,
    dram_active: &Ring<Option<f32>>,
    nvlink_util: &Ring<Option<f32>>,
    gpu_util: &Ring<Option<f32>>,
    event_reasons: &Ring<Option<u64>>,
) -> HintMedians {
    compute_medians_window(
        sm_active,
        sm_occupancy,
        tensor_active,
        dram_active,
        nvlink_util,
        gpu_util,
        event_reasons,
        MEDIAN_WINDOW,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_medians_window(
    sm_active: &Ring<Option<f32>>,
    sm_occupancy: &Ring<Option<f32>>,
    tensor_active: &Ring<Option<f32>>,
    dram_active: &Ring<Option<f32>>,
    nvlink_util: &Ring<Option<f32>>,
    gpu_util: &Ring<Option<f32>>,
    event_reasons: &Ring<Option<u64>>,
    window: usize,
) -> HintMedians {
    let med = |ring: &Ring<Option<f32>>| median_f32(ring.iter_last(window).flatten().copied());
    let (power_cap_flag, power_cap_hits, power_cap_samples) =
        power_cap_majority(event_reasons.iter_last(window).flatten().copied());
    let thermal_hw_flag = thermal_hw_majority(event_reasons.iter_last(window).flatten().copied());

    HintMedians {
        sm_active: med(sm_active),
        sm_occupancy: med(sm_occupancy),
        tensor_active: med(tensor_active),
        dram_active: med(dram_active),
        nvlink_util: med(nvlink_util),
        pcie_util: None,
        pcie_bytes_per_s: None,
        fp_pipe_active: None,
        int_pipe_active: None,
        gpu_util: med(gpu_util),
        sm_clock_mhz: None,
        power_cap_flag,
        thermal_hw_flag,
        power_cap_hits,
        power_cap_samples,
    }
}

/// Checks whether a single instantaneous [`GpuSample`](crate::snapshot::GpuSample) matches the barrier `spin-wait` signature.
#[must_use]
pub fn is_sample_spin_wait(sample: &crate::snapshot::GpuSample, nvlink_cap: Option<f64>) -> bool {
    let Some(sm) = sample.prof.sm_active.value() else {
        return false;
    };
    let sm_spinning =
        sm >= 0.05 || (sm >= 0.003 && sample.gpu_util.value().is_some_and(|u| u >= 0.50));
    if !sm_spinning {
        return false;
    }
    let fp_max = [
        sample.prof.fp16.value(),
        sample.prof.fp32.value(),
        sample.prof.fp64.value(),
    ]
    .into_iter()
    .flatten()
    .reduce(f32::max);
    let nv_max = match (
        sample.nvlink_tx_bytes_per_s.value(),
        sample.nvlink_rx_bytes_per_s.value(),
    ) {
        (Some(t), Some(r)) => Some(t.max(r)),
        (Some(t), None) => Some(t),
        (None, Some(r)) => Some(r),
        (None, None) => None,
    };
    let nv_idle = match (nv_max, nvlink_cap.filter(|&c| c > 0.0)) {
        (Some(bytes), Some(cap)) => bytes / cap < 0.02,
        (Some(bytes), None) => bytes < 1.0e9,
        (None, _) => true,
    };
    let pcie_idle = sample
        .pcie_tx_bytes_per_s
        .value()
        .unwrap_or(0.0)
        .max(sample.pcie_rx_bytes_per_s.value().unwrap_or(0.0))
        < 1.0e9;

    sample.prof.tensor.value().is_some_and(|v| v < 0.01)
        && sample.prof.dram.value().is_some_and(|v| v < 0.02)
        && fp_max.is_none_or(|v| v < 0.01)
        && sample.prof.int.value().is_none_or(|v| v < 0.08)
        && sample.prof.sm_occupancy.value().is_none_or(|v| v < 0.10)
        && nv_idle
        && pcie_idle
}

/// Evaluates the ordered hint rules (or non-profiling fallback) and builds a [`WhyReport`].
#[must_use]
pub fn evaluate_hint(gpu_index: u32, dcgm: DcgmStatus, evidence: HintEvidence) -> WhyReport {
    let m = evidence.medians;
    let profiling_enabled = !matches!(
        dcgm,
        DcgmStatus::ProfilingPaused | DcgmStatus::ProfilingReleased
    );

    if profiling_enabled && let Some(sm) = m.sm_active {
        let idle_desc = if evidence.processes_visible {
            "SM active under 5% while a process holds the GPU"
        } else {
            "SM active under 5% (processes not visible from this session)"
        };
        let can_spin = sm >= 0.05 || evidence.has_compute_process || !evidence.processes_visible;
        let sm_spinning = sm >= 0.05 || (sm >= 0.003 && m.gpu_util.is_some_and(|u| u >= 0.50));
        let pcie_polling = match m.pcie_bytes_per_s {
            Some(bps) => bps < 1.0e9,
            None => m.pcie_util.is_none_or(|v| v < 0.025),
        };
        let is_spin_wait = can_spin
            && sm_spinning
            && m.tensor_active.is_some_and(|v| v < 0.01)
            && m.dram_active.is_some_and(|v| v < 0.02)
            && m.fp_pipe_active.is_none_or(|v| v < 0.01)
            && m.int_pipe_active.is_none_or(|v| v < 0.08)
            && m.sm_occupancy.is_none_or(|v| v < 0.10)
            && m.nvlink_util.is_none_or(|v| v < 0.02)
            && pcie_polling;
        let candidates: [(HintKind, &'static str, bool); 10] = [
            (
                HintKind::PowerCap,
                "the driver is cutting clocks to stay under the power limit",
                m.power_cap_flag && !is_spin_wait,
            ),
            (
                HintKind::ThermalSlowdown,
                "thermal or hardware slowdown is throttling the GPU",
                m.thermal_hw_flag && !is_spin_wait,
            ),
            (
                HintKind::Idle,
                idle_desc,
                sm < 0.05 && !is_spin_wait && can_spin,
            ),
            (
                HintKind::Free,
                "SM active under 5% and no compute process on the GPU",
                sm < 0.05 && evidence.processes_visible && !evidence.has_compute_process,
            ),
            (
                HintKind::ComputeOk,
                "tensor active over 60%",
                m.tensor_active.is_some_and(|v| v > 0.60),
            ),
            (
                HintKind::HbmBound,
                "HBM activity over 55% and tensor under 60%",
                m.dram_active.is_some_and(|v| v > 0.55),
            ),
            (
                HintKind::CommBound,
                "NVLink over 60% and SM active under 50%",
                m.nvlink_util.is_some_and(|v| v > 0.60) && sm < 0.50,
            ),
            (
                HintKind::SpinWait,
                "SMs active with zero tensor, HBM, and link traffic (barrier wait)",
                is_spin_wait,
            ),
            (
                HintKind::LowOccupancy,
                "SM active over 50% but occupancy under 15%",
                sm > 0.50 && m.sm_occupancy.is_some_and(|v| v < 0.15),
            ),
            (HintKind::Mixed, "no single limit stands out", true),
        ];
        return build_report(gpu_index, true, evidence, &candidates);
    }

    evaluate_fallback_hint(gpu_index, evidence)
}

fn evaluate_fallback_hint(gpu_index: u32, evidence: HintEvidence) -> WhyReport {
    let m = evidence.medians;
    let util_idle = m.gpu_util.is_some_and(|u| u < 0.05);
    let fallback_idle_desc = if evidence.processes_visible {
        "GPU utilization under 5% while a process holds the GPU"
    } else {
        "GPU utilization under 5% (processes not visible from this session)"
    };
    let fallback_candidates: [(HintKind, &'static str, bool); 5] = [
        (
            HintKind::PowerCap,
            "the driver is cutting clocks to stay under the power limit",
            m.power_cap_flag,
        ),
        (
            HintKind::ThermalSlowdown,
            "thermal or hardware slowdown is throttling the GPU",
            m.thermal_hw_flag,
        ),
        (
            HintKind::Idle,
            fallback_idle_desc,
            util_idle && (evidence.has_compute_process || !evidence.processes_visible),
        ),
        (
            HintKind::Free,
            "GPU utilization under 5% and no compute process on the GPU",
            util_idle && evidence.processes_visible && !evidence.has_compute_process,
        ),
        (
            HintKind::NoCounters,
            "profiling counters are unavailable",
            true,
        ),
    ];
    build_report(gpu_index, false, evidence, &fallback_candidates)
}

fn build_report(
    gpu_index: u32,
    profiling_available: bool,
    evidence: HintEvidence,
    candidates: &[(HintKind, &'static str, bool)],
) -> WhyReport {
    let mut winner = None;
    let mut rules = Vec::with_capacity(candidates.len());
    for &(kind, description, cond) in candidates {
        let matched = winner.is_none() && cond;
        if matched {
            winner = Some(Hint::new(kind, description));
        }
        rules.push(HintRuleEntry {
            kind,
            label: kind.label(),
            tone: kind.tone(),
            description,
            matched,
        });
    }
    let hint = winner.unwrap_or_default();
    let because = format!("Because {}.", hint.reason);
    WhyReport {
        gpu_index,
        hint,
        because,
        profiling_available,
        evidence,
        rules,
        peer_note: None,
        peer_warn: false,
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    fn active_evidence() -> HintEvidence {
        HintEvidence {
            medians: HintMedians {
                sm_active: Some(0.40),
                sm_occupancy: Some(0.30),
                tensor_active: Some(0.20),
                dram_active: Some(0.20),
                nvlink_util: Some(0.20),
                pcie_util: Some(0.05),
                pcie_bytes_per_s: None,
                fp_pipe_active: Some(0.05),
                int_pipe_active: Some(0.02),
                gpu_util: Some(0.50),
                sm_clock_mhz: Some(1980),
                power_cap_flag: false,
                thermal_hw_flag: false,
                power_cap_hits: 0,
                power_cap_samples: 10,
            },
            sm_clock_mhz: Some(1980),
            sm_max_clock_mhz: Some(1980),
            power_w: Some(500.0),
            power_limit_w: Some(700.0),
            has_compute_process: true,
            processes_visible: true,
        }
    }

    fn assert_why_invariants(report: &WhyReport, expected_kind: HintKind, expected_tone: HintTone) {
        assert_eq!(report.hint.kind, expected_kind);
        assert_eq!(report.hint.label, expected_kind.label());
        assert_eq!(report.hint.tone, expected_tone);
        assert!(report.because.starts_with("Because "));
        assert!(report.because.ends_with('.'));
        let matched: Vec<_> = report.rules.iter().filter(|r| r.matched).collect();
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].kind, expected_kind);
    }

    #[test]
    fn default_hint_is_no_counters() {
        let h = Hint::default();
        assert_eq!(h.kind, HintKind::NoCounters);
        assert_eq!(HintKind::default(), HintKind::Mixed);
        assert_eq!(HintTone::default(), HintTone::Dim);
    }

    #[test]
    fn power_cap_strict_majority_checks_half_boundary() {
        assert_eq!(power_cap_majority([]), (false, 0, 0));
        assert_eq!(
            power_cap_majority([reasons::SW_POWER_CAP, 0]),
            (false, 1, 2)
        );
        assert_eq!(
            power_cap_majority([reasons::SW_POWER_CAP, reasons::SW_POWER_CAP, 0]),
            (true, 2, 3)
        );
        let five_of_ten = [
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            0,
            0,
            0,
            0,
            0,
        ];
        assert_eq!(power_cap_majority(five_of_ten), (false, 5, 10));
        let six_of_ten = [
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP,
            reasons::SW_POWER_CAP | reasons::SW_THERMAL,
            0,
            0,
            0,
            0,
        ];
        assert_eq!(power_cap_majority(six_of_ten), (true, 6, 10));
    }

    #[test]
    fn all_eight_ordered_profiling_rules_and_precedence() {
        // 1. PowerCap wins even if tensor_active > 0.60 and sm_active < 0.05.
        let mut ev = active_evidence();
        ev.medians.power_cap_flag = true;
        ev.medians.sm_active = Some(0.01);
        ev.medians.tensor_active = Some(0.80);
        let r = evaluate_hint(0, DcgmStatus::Connected, ev);
        assert!(r.profiling_available);
        assert_why_invariants(&r, HintKind::PowerCap, HintTone::Warn);
        assert_eq!(r.hint.label, "power cap");

        // 2a. Idle when sm_active < 0.05 and process exists.
        let mut ev = active_evidence();
        ev.medians.sm_active = Some(0.04);
        ev.has_compute_process = true;
        ev.processes_visible = true;
        let r = evaluate_hint(1, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::Idle, HintTone::Warn);

        // 2b. Idle when sm_active < 0.05 and processes are NOT visible (merges Free into Idle).
        let mut ev = active_evidence();
        ev.medians.sm_active = Some(0.0);
        ev.has_compute_process = false;
        ev.processes_visible = false;
        let r = evaluate_hint(1, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::Idle, HintTone::Warn);

        // 3. Free when sm_active < 0.05, processes visible, and no compute process.
        let mut ev = active_evidence();
        ev.medians.sm_active = Some(0.02);
        ev.has_compute_process = false;
        ev.processes_visible = true;
        let r = evaluate_hint(2, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::Free, HintTone::Dim);
        assert_eq!(r.hint.label, "free");

        // 4. ComputeOk when tensor_active > 0.60 (beats HbmBound even if dram > 0.55).
        let mut ev = active_evidence();
        ev.medians.sm_active = Some(0.85);
        ev.medians.tensor_active = Some(0.65);
        ev.medians.dram_active = Some(0.75);
        let r = evaluate_hint(3, DcgmStatus::Demo, ev);
        assert_why_invariants(&r, HintKind::ComputeOk, HintTone::Ok);
        assert_eq!(r.hint.label, "compute \u{2713}");

        // 5. HbmBound when dram_active > 0.55 (and tensor <= 0.60).
        let mut ev = active_evidence();
        ev.medians.tensor_active = Some(0.60);
        ev.medians.dram_active = Some(0.56);
        ev.medians.nvlink_util = Some(0.80);
        let r = evaluate_hint(4, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::HbmBound, HintTone::Warn);
        assert_eq!(r.hint.label, "HBM-bound");

        // 6. CommBound when nvlink_util > 0.60 && sm_active < 0.50.
        let mut ev = active_evidence();
        ev.medians.sm_active = Some(0.45);
        ev.medians.nvlink_util = Some(0.61);
        let r = evaluate_hint(5, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::CommBound, HintTone::Warn);
        assert_eq!(r.hint.label, "comm-bound");

        // 6b. High nvlink_util does NOT trigger CommBound when sm_active >= 0.50.
        let mut ev = active_evidence();
        ev.medians.sm_active = Some(0.55);
        ev.medians.sm_occupancy = Some(0.30);
        ev.medians.nvlink_util = Some(0.80);
        let r = evaluate_hint(5, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::Mixed, HintTone::Dim);

        // 7. LowOccupancy when sm_active > 0.50 && sm_occupancy < 0.15.
        let mut ev = active_evidence();
        ev.medians.sm_active = Some(0.55);
        ev.medians.sm_occupancy = Some(0.12);
        let r = evaluate_hint(6, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::LowOccupancy, HintTone::Warn);
        assert_eq!(r.hint.label, "low occupancy");

        // 8. Mixed fallback when nothing else triggers.
        let ev = active_evidence();
        let r = evaluate_hint(7, DcgmStatus::Connected, ev);
        assert_why_invariants(&r, HintKind::Mixed, HintTone::Dim);
        assert_eq!(r.hint.label, "mixed");
    }

    #[test]
    fn non_profiling_fallback_handles_paused_released_and_missing_sm_active() {
        // PowerCap still wins when profiling is paused.
        let mut ev = active_evidence();
        ev.medians.power_cap_flag = true;
        let r = evaluate_hint(0, DcgmStatus::ProfilingPaused, ev);
        assert!(!r.profiling_available);
        assert_why_invariants(&r, HintKind::PowerCap, HintTone::Warn);

        // Idle via gpu_util < 0.05 with process.
        let mut ev = active_evidence();
        ev.medians.gpu_util = Some(0.03);
        ev.has_compute_process = true;
        ev.processes_visible = true;
        let r = evaluate_hint(1, DcgmStatus::ProfilingReleased, ev);
        assert!(!r.profiling_available);
        assert_why_invariants(&r, HintKind::Idle, HintTone::Warn);

        // Free merges into Idle via gpu_util < 0.05 when processes_visible == false.
        let mut ev = active_evidence();
        ev.medians.gpu_util = Some(0.01);
        ev.has_compute_process = false;
        ev.processes_visible = false;
        let r = evaluate_hint(1, DcgmStatus::ProfilingPaused, ev);
        assert_why_invariants(&r, HintKind::Idle, HintTone::Warn);

        // Free via gpu_util < 0.05 when processes_visible == true and no process.
        let mut ev = active_evidence();
        ev.medians.gpu_util = Some(0.02);
        ev.has_compute_process = false;
        ev.processes_visible = true;
        let r = evaluate_hint(2, DcgmStatus::ProfilingPaused, ev);
        assert_why_invariants(&r, HintKind::Free, HintTone::Dim);

        // NoCounters when gpu_util >= 0.05 (or missing) and no power cap, or Connected with sm_active == None.
        let mut ev = active_evidence();
        ev.medians.sm_active = None;
        ev.medians.gpu_util = Some(0.80);
        let r = evaluate_hint(3, DcgmStatus::Connected, ev);
        assert!(!r.profiling_available);
        assert_why_invariants(&r, HintKind::NoCounters, HintTone::Dim);
        assert_eq!(r.hint.label, "no counters");
    }

    #[test]
    fn compute_medians_uses_last_ten_ticks_ignoring_blanks() {
        let mut sm = Ring::with_capacity(20);
        let mut occ = Ring::with_capacity(20);
        let mut ten = Ring::with_capacity(20);
        let mut dram = Ring::with_capacity(20);
        let mut nv = Ring::with_capacity(20);
        let mut gu = Ring::with_capacity(20);
        let mut reasons_ring = Ring::with_capacity(20);

        // Old values outside the last-10 window.
        for _ in 0..5 {
            sm.push(Some(0.01));
            occ.push(Some(0.01));
            ten.push(Some(0.01));
            dram.push(Some(0.01));
            nv.push(Some(0.01));
            gu.push(Some(0.01));
            reasons_ring.push(Some(0));
        }
        // Last 10 ticks: 8 values and 2 Blank gaps; 5 of 8 have SW_POWER_CAP.
        for i in 0..10 {
            if i % 5 == 0 {
                sm.push(None);
                occ.push(None);
                ten.push(None);
                dram.push(None);
                nv.push(None);
                gu.push(None);
                reasons_ring.push(None);
            } else {
                sm.push(Some(0.80));
                occ.push(Some(0.35));
                ten.push(Some(0.70));
                dram.push(Some(0.45));
                nv.push(Some(0.25));
                gu.push(Some(0.95));
                reasons_ring.push(Some(if i <= 6 { reasons::SW_POWER_CAP } else { 0 }));
            }
        }

        let m = compute_medians(&sm, &occ, &ten, &dram, &nv, &gu, &reasons_ring);
        assert_eq!(m.sm_active, Some(0.80));
        assert_eq!(m.sm_occupancy, Some(0.35));
        assert_eq!(m.tensor_active, Some(0.70));
        assert_eq!(m.dram_active, Some(0.45));
        assert_eq!(m.nvlink_util, Some(0.25));
        assert_eq!(m.gpu_util, Some(0.95));
        assert!(m.power_cap_flag);
        assert_eq!(m.power_cap_hits, 5);
        assert_eq!(m.power_cap_samples, 8);
    }

    #[test]
    fn spin_wait_hint_detects_barrier_polling_without_false_positives_on_fp_or_links() {
        let mut spin = active_evidence();
        spin.medians.sm_active = Some(0.12);
        spin.medians.sm_occupancy = Some(0.03);
        spin.medians.tensor_active = Some(0.0);
        spin.medians.dram_active = Some(0.0);
        spin.medians.fp_pipe_active = Some(0.0);
        spin.medians.nvlink_util = Some(0.0);
        spin.medians.pcie_util = Some(0.0);
        let r_spin = evaluate_hint(0, DcgmStatus::Connected, spin);
        assert_why_invariants(&r_spin, HintKind::SpinWait, HintTone::Warn);
        assert_eq!(r_spin.hint.label, "spin-wait");

        // Active FP32 SIMT compute in cache is NOT a spin-wait.
        let mut fp_busy = spin;
        fp_busy.medians.fp_pipe_active = Some(0.15);
        let r_fp = evaluate_hint(0, DcgmStatus::Connected, fp_busy);
        assert_why_invariants(&r_fp, HintKind::Mixed, HintTone::Dim);

        // Active PCIe transfer (such as checkpoint offload) is NOT a spin-wait.
        let mut pcie_busy = spin;
        pcie_busy.medians.pcie_util = Some(0.25);
        let r_pcie = evaluate_hint(0, DcgmStatus::Connected, pcie_busy);
        assert_why_invariants(&r_pcie, HintKind::Mixed, HintTone::Dim);

        // Active NVLink traffic is NOT a spin-wait.
        let mut nv_busy = spin;
        nv_busy.medians.nvlink_util = Some(0.10);
        let r_nv = evaluate_hint(0, DcgmStatus::Connected, nv_busy);
        assert_why_invariants(&r_nv, HintKind::Mixed, HintTone::Dim);
    }

    #[test]
    fn spin_wait_handles_one_sm_barriers_high_channel_nccl_uncached_polls_and_int_kernels() {
        let mut base_spin = active_evidence();
        base_spin.medians.sm_active = Some(0.008); // 1/132 SMs on H100 (0.76%)
        base_spin.medians.sm_occupancy = Some(0.01);
        base_spin.medians.tensor_active = Some(0.0);
        base_spin.medians.dram_active = Some(0.0);
        base_spin.medians.fp_pipe_active = Some(0.0);
        base_spin.medians.int_pipe_active = Some(0.01);
        base_spin.medians.nvlink_util = Some(0.0);
        base_spin.medians.pcie_util = Some(0.0);
        base_spin.medians.gpu_util = Some(1.0);
        // 1-SM barrier poll with 100% gpu_util -> SpinWait (not Idle), unless GPU is Free.
        let r_1sm = evaluate_hint(0, DcgmStatus::Connected, base_spin);
        assert_why_invariants(&r_1sm, HintKind::SpinWait, HintTone::Warn);

        let mut free_gpu = base_spin;
        free_gpu.has_compute_process = false;
        free_gpu.processes_visible = true;
        let r_free = evaluate_hint(0, DcgmStatus::Connected, free_gpu);
        assert_why_invariants(&r_free, HintKind::Free, HintTone::Dim);

        // 32-channel NCCL deadlock (55% SM, 3% occupancy, zero pipes/links) -> SpinWait beats LowOccupancy.
        let mut high_ch = base_spin;
        high_ch.medians.sm_active = Some(0.55);
        high_ch.medians.sm_occupancy = Some(0.03);
        let r_32ch = evaluate_hint(0, DcgmStatus::Connected, high_ch);
        assert_why_invariants(&r_32ch, HintKind::SpinWait, HintTone::Warn);

        // 1.2% uncached HBM/NVLink/PCIe barrier-flag polling -> still SpinWait.
        let mut uncached = base_spin;
        uncached.medians.sm_active = Some(0.1136);
        uncached.medians.dram_active = Some(0.012);
        uncached.medians.nvlink_util = Some(0.012);
        uncached.medians.pcie_util = Some(0.012);
        let r_uncached = evaluate_hint(0, DcgmStatus::Connected, uncached);
        assert_why_invariants(&r_uncached, HintKind::SpinWait, HintTone::Warn);

        // L2-resident integer CUDA/Triton kernel (75% SM, 55% occ, 68% INT, 0.4% HBM) -> NOT SpinWait.
        let mut int_kernel = base_spin;
        int_kernel.medians.sm_active = Some(0.75);
        int_kernel.medians.sm_occupancy = Some(0.55);
        int_kernel.medians.int_pipe_active = Some(0.68);
        int_kernel.medians.dram_active = Some(0.004);
        let r_int = evaluate_hint(0, DcgmStatus::Connected, int_kernel);
        assert_why_invariants(&r_int, HintKind::Mixed, HintTone::Dim);

        // Thermal/hardware majority checks strict > 50% over non-blank samples.
        assert!(!thermal_hw_majority([reasons::SW_THERMAL, 0]));
        assert!(thermal_hw_majority([
            reasons::SW_THERMAL,
            reasons::HW_SLOWDOWN,
            0
        ]));
    }

    #[test]
    fn spin_wait_preempts_power_cap_handles_rdma_pcie_poll_and_thermal_hw_hint() {
        // 1. Deadlocked barrier SpinWait wins even when SW_POWER_CAP flag is active.
        let mut capped_spin = active_evidence();
        capped_spin.medians.sm_active = Some(0.35);
        capped_spin.medians.sm_occupancy = Some(0.03);
        capped_spin.medians.tensor_active = Some(0.0);
        capped_spin.medians.dram_active = Some(0.002);
        capped_spin.medians.fp_pipe_active = Some(0.0);
        capped_spin.medians.int_pipe_active = Some(0.02);
        capped_spin.medians.nvlink_util = Some(0.0);
        capped_spin.medians.pcie_util = Some(0.0);
        capped_spin.medians.power_cap_flag = true;
        let r_capped_spin = evaluate_hint(0, DcgmStatus::Connected, capped_spin);
        assert_why_invariants(&r_capped_spin, HintKind::SpinWait, HintTone::Warn);

        // 2. Thermal or hardware slowdown flag surfaces ThermalSlowdown hint (not Mixed).
        let mut hw_slow = active_evidence();
        hw_slow.medians.thermal_hw_flag = true;
        hw_slow.medians.sm_active = Some(0.44);
        hw_slow.medians.tensor_active = Some(0.36);
        let r_hw = evaluate_hint(1, DcgmStatus::Connected, hw_slow);
        assert_why_invariants(&r_hw, HintKind::ThermalSlowdown, HintTone::Warn);
        let r_hw_fb = evaluate_hint(1, DcgmStatus::ProfilingPaused, hw_slow);
        assert_why_invariants(&r_hw_fb, HintKind::ThermalSlowdown, HintTone::Warn);

        // 3. 360 MB/s PCIe RDMA barrier polling on Gen3 x16 (2.3% util) still classifies as SpinWait.
        let mut rdma_spin = capped_spin;
        rdma_spin.medians.power_cap_flag = false;
        rdma_spin.medians.pcie_util = Some(0.023);
        rdma_spin.medians.pcie_bytes_per_s = Some(360.0e6);
        let r_rdma = evaluate_hint(2, DcgmStatus::Connected, rdma_spin);
        assert_why_invariants(&r_rdma, HintKind::SpinWait, HintTone::Warn);

        // 4. Legitimate L2/shared-memory SFU + INT compute (11% INT, 12% occ) is Mixed, NOT SpinWait.
        let mut sfu_int = rdma_spin;
        sfu_int.medians.sm_active = Some(0.28);
        sfu_int.medians.sm_occupancy = Some(0.12);
        sfu_int.medians.int_pipe_active = Some(0.11);
        sfu_int.medians.fp_pipe_active = Some(0.006);
        sfu_int.medians.dram_active = Some(0.014);
        sfu_int.medians.pcie_bytes_per_s = Some(200.0e6);
        let r_sfu = evaluate_hint(3, DcgmStatus::Connected, sfu_int);
        assert_why_invariants(&r_sfu, HintKind::Mixed, HintTone::Dim);
    }
}
