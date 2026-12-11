// src/model/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Pure domain model: history rings, capacity math, medians, hints, jobs,
//! outliers, alerts, and timeline pattern notes.

pub mod alerts;
pub mod capacity;
pub mod hints;
pub mod history;
pub mod jobs;
pub mod patterns;
pub mod ring;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::SystemTime;

pub use crate::model::alerts::{Alert, AlertKey, AlertLevel, IdleJobHold, LinkErrorRates};
pub use crate::model::capacity::DerivedCapacity;
pub use crate::model::hints::{
    Hint, HintEvidence, HintKind, HintMedians, HintRuleEntry, HintTone, WhyReport,
};
pub use crate::model::history::{
    GpuHistory, HostHistory, LinkCounterHistory, MigHistory, TimelineMetric,
};
pub use crate::model::jobs::{
    GpuPeerSignal, Job, JobRank, JobStraggler, PeerThrottle, RankGpuUsage, StragglerCause,
    WorkerSummary,
};
pub use crate::model::patterns::{PatternKind, PatternNote, TimelineReport};
pub use crate::model::ring::{HISTORY_LEN, Ring};

use crate::model::alerts::{
    AlertTracker, GpuAlertInput, MINUTE_WINDOW, STRAGGLER_HOLD_SAMPLES, SustainedSpinWait,
    SustainedStraggler,
};
use crate::snapshot::{DcgmStatus, GpuSample, MigSample, ProcessList, Snapshot, reasons};

/// Derived state and history for one `MIG` slice on a `GPU`.
#[derive(Clone, Debug, PartialEq)]
pub struct MigState {
    /// `MIG` `GPU` instance identifier.
    pub gpu_instance: u32,
    /// Most recent sample for this slice.
    pub latest: MigSample,
    /// 10-minute history rings for this slice.
    pub history: MigHistory,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum XidBaseline {
    #[default]
    Pending,
    Locked(Option<u64>),
}

/// Rolling 1-minute (60-sample) clock throttle summary for the `Clocks & limits` panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThrottleWindow {
    /// Fraction (`0.0..=1.0`) of non-blank samples in the last 60 ticks with `SW_POWER_CAP`.
    pub power_cap_fraction: f32,
    /// Whether `SW_THERMAL` or `HW_THERMAL` was active in the last 60 ticks.
    pub thermal: bool,
    /// Whether `HW_SLOWDOWN` or `HW_POWER_BRAKE` was active in the last 60 ticks.
    pub hw_slowdown: bool,
}

/// Derived state, capacity math, medians, hint, link error rates, and history for one `GPU`.
#[derive(Clone, Debug)]
pub struct GpuState {
    /// `DCGM` `GPU` index.
    pub index: u32,
    /// Latest sample seen for this `GPU`.
    pub latest: GpuSample,
    /// Resolved static capacities and derived peak rates.
    pub capacity: DerivedCapacity,
    /// 10-sample medians and power-cap majority flag.
    pub medians: HintMedians,
    /// Current winning hint.
    pub hint: Hint,
    /// Full `?` (`Why`) report for this `GPU`.
    pub why: WhyReport,
    /// Whether this `GPU` is marked as a within-job `SM` active outlier (`◆`).
    pub is_outlier: bool,
    /// Whether `sm_active` stayed below `0.02` for 300 consecutive samples.
    pub idle_5m: bool,
    /// Baseline `XID` recorded on the first non-blank sample (`None` if none existed or not yet locked).
    pub baseline_xid: Option<u64>,
    /// Most recent new `XID` code observed during this `smtop` session, if any.
    pub session_xid: Option<u64>,
    /// Rolling 1-minute clock-throttle summary.
    pub throttle_last_min: ThrottleWindow,
    /// Per-link `NVLink` error deltas and per-minute rates over the last 60 samples.
    pub link_rates: Vec<LinkErrorRates>,
    /// 10-minute per-`GPU` metric history rings.
    pub history: GpuHistory,
    /// Tracked `MIG` slices on this `GPU`.
    pub migs: Vec<MigState>,
    xid_state: XidBaseline,
    link_counters: BTreeMap<u8, LinkCounterHistory>,
    workload_ticks: usize,
    straggler_window: u32,
    spin_wait_window: u32,
}

const WORKLOAD_WINDOW_MASK: u32 = (1_u32 << STRAGGLER_HOLD_SAMPLES) - 1;
const WORKLOAD_HOLD_MIN_HITS: u32 = 22;

impl GpuState {
    fn new(sample: GpuSample) -> Self {
        let index = sample.index;
        Self {
            index,
            latest: sample,
            capacity: DerivedCapacity::default(),
            medians: HintMedians::default(),
            hint: Hint::default(),
            why: hints::evaluate_hint(index, DcgmStatus::ProfilingPaused, HintEvidence::default()),
            is_outlier: false,
            idle_5m: false,
            baseline_xid: None,
            session_xid: None,
            throttle_last_min: ThrottleWindow::default(),
            link_rates: Vec::new(),
            history: GpuHistory::default(),
            migs: Vec::new(),
            xid_state: XidBaseline::Pending,
            link_counters: BTreeMap::new(),
            workload_ticks: 0,
            straggler_window: 0,
            spin_wait_window: 0,
        }
    }

    const fn is_sustained_straggler(&self) -> bool {
        self.workload_ticks >= STRAGGLER_HOLD_SAMPLES
            && self.straggler_window.count_ones() >= WORKLOAD_HOLD_MIN_HITS
            && (self.straggler_window & 0b111) != 0
    }

    const fn is_sustained_spin_wait(&self) -> bool {
        self.workload_ticks >= STRAGGLER_HOLD_SAMPLES
            && self.spin_wait_window.count_ones() >= WORKLOAD_HOLD_MIN_HITS
            && (self.spin_wait_window & 0b111) != 0
    }

    /// Returns the link with the largest rising error delta over the last 60 samples, if any.
    #[must_use]
    pub fn worst_link_error(&self) -> Option<&LinkErrorRates> {
        self.link_rates
            .iter()
            .filter(|r| r.has_errors())
            .max_by_key(|r| {
                r.replay_delta
                    .max(r.recovery_delta)
                    .max(r.data_crc_delta)
                    .max(r.flit_crc_delta)
            })
    }
}

/// Complete, pure, deterministic domain model fed by [`Snapshot`] ticks.
#[derive(Clone, Debug, Default)]
pub struct Model {
    tick_count: usize,
    timestamps: Ring<SystemTime>,
    latest_snapshot: Option<Snapshot>,
    gpus: Vec<GpuState>,
    host_history: HostHistory,
    jobs: Vec<Job>,
    idle_holds: Vec<IdleJobHold>,
    alerts: Vec<Alert>,
    alert_tracker: AlertTracker,
}

impl Model {
    /// Creates an empty [`Model`] with [`HISTORY_LEN`] (600-sample) history capacity.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ingests one [`Snapshot`] tick and updates all history rings, capacities, medians,
    /// hints, jobs, outliers, alerts, and timeline state.
    pub fn ingest(&mut self, snapshot: Snapshot) {
        self.tick_count += 1;
        let taken_at = snapshot.taken_at;
        self.timestamps.push(taken_at);
        self.host_history.push_sample(&snapshot.host);

        let reconnecting = snapshot.dcgm == DcgmStatus::Reconnecting;
        let new_xids = if reconnecting && snapshot.gpus.is_empty() {
            self.ingest_reconnect_gap();
            HashMap::new()
        } else {
            self.ingest_gpu_samples(&snapshot.gpus, reconnecting)
        };

        let cached_samples: Vec<GpuSample> = if reconnecting && snapshot.gpus.is_empty() {
            self.gpus.iter().map(|g| g.latest.clone()).collect()
        } else {
            Vec::new()
        };
        let effective_samples = if reconnecting && snapshot.gpus.is_empty() {
            cached_samples.as_slice()
        } else {
            snapshot.gpus.as_slice()
        };

        self.jobs = jobs::group_jobs(effective_samples, &snapshot.processes, &snapshot.host.procs);
        self.recompute_derived_gpu_state(snapshot.dcgm, &snapshot.processes, reconnecting);
        self.recompute_alerts(taken_at, reconnecting, &new_xids);
        self.latest_snapshot = Some(snapshot);
    }

    fn ingest_reconnect_gap(&mut self) {
        for state in &mut self.gpus {
            state.capacity =
                capacity::derive_gpu_capacity(&state.latest, state.capacity.resolved, true);
            state.history.push_gap();
            for mig in &mut state.migs {
                mig.history.push_gap();
            }
            for counter in state.link_counters.values_mut() {
                counter.push_gap();
            }
            state.link_rates = compute_link_rates(&state.link_counters, &self.timestamps);
        }
    }

    fn ingest_gpu_samples(
        &mut self,
        samples: &[GpuSample],
        reconnecting: bool,
    ) -> HashMap<u32, u64> {
        let resolved_caps = capacity::resolve_capacities(samples);
        let mut previous = std::mem::take(&mut self.gpus);
        let mut next_gpus = Vec::with_capacity(samples.len());
        let mut new_xids = HashMap::new();

        for (sample, resolved) in samples.iter().zip(resolved_caps) {
            let existing_pos = previous.iter().position(|old| {
                (!sample.uuid.is_empty() && old.latest.uuid == sample.uuid)
                    || (sample.uuid.is_empty() && old.index == sample.index)
            });
            let mut state = existing_pos.map_or_else(
                || GpuState::new(sample.clone()),
                |pos| previous.swap_remove(pos),
            );

            state.index = sample.index;
            state.latest = sample.clone();
            state.capacity = capacity::derive_gpu_capacity(sample, resolved, reconnecting);

            if reconnecting {
                state.history.push_gap();
            } else {
                state.history.push_sample(sample, &state.capacity);
            }

            update_mig_states(&mut state.migs, &sample.migs, reconnecting);
            update_link_histories(&mut state.link_counters, &sample.links, reconnecting);
            state.link_rates = compute_link_rates(&state.link_counters, &self.timestamps);

            if !reconnecting && let Some(code) = update_xid_state(&mut state, sample) {
                new_xids.insert(state.index, code);
            }

            next_gpus.push(state);
        }

        next_gpus.sort_by_key(|g| g.index);
        self.gpus = next_gpus;
        new_xids
    }

    fn recompute_derived_gpu_state(
        &mut self,
        dcgm: DcgmStatus,
        processes: &ProcessList,
        reconnecting: bool,
    ) {
        let listed_procs = match processes {
            ProcessList::Listed(list) => Some(list.as_slice()),
            ProcessList::Unavailable => None,
        };

        for state in &mut self.gpus {
            state.medians = hints::compute_medians_from_history(&state.history);

            state.throttle_last_min = summarize_minute_reasons(&state.history.event_reasons);
            state.idle_5m = alerts::is_idle_for_five_minutes(&state.history.sm_active);

            let processes_visible = state.latest.nvml_visible && listed_procs.is_some();
            let has_compute_process = listed_procs.is_some_and(|procs| {
                !state.latest.uuid.is_empty()
                    && procs.iter().any(|p| p.gpu_uuid == state.latest.uuid)
            });

            let evidence = HintEvidence {
                medians: state.medians,
                sm_clock_mhz: (!reconnecting)
                    .then(|| state.latest.clocks.sm_mhz.value())
                    .flatten(),
                sm_max_clock_mhz: state.latest.clocks.sm_max_mhz.value(),
                power_w: (!reconnecting)
                    .then(|| state.latest.power_w.value())
                    .flatten(),
                power_limit_w: state.latest.power_limit_w.value(),
                has_compute_process,
                processes_visible,
            };
            state.why = hints::evaluate_hint(state.index, dcgm, evidence);
            state.hint = state.why.hint;
        }

        let profiling_off = matches!(
            dcgm,
            DcgmStatus::ProfilingPaused | DcgmStatus::ProfilingReleased
        );
        let outlier_set = if profiling_off {
            jobs::analyze_job_stragglers(&mut self.jobs, &HashMap::new())
        } else {
            let signals: HashMap<u32, GpuPeerSignal> = self
                .gpus
                .iter()
                .map(|g| (g.index, build_peer_signal(g)))
                .collect();
            let mig_medians = collect_mig_sm_medians(&self.gpus);
            jobs::analyze_job_stragglers_with_mig(&mut self.jobs, &signals, &mig_medians)
        };

        let straggler_gpus: HashSet<u32> = self
            .jobs
            .iter()
            .flat_map(|j| j.stragglers.iter().map(|s| s.gpu_index))
            .collect();

        for state in &mut self.gpus {
            state.is_outlier = outlier_set.contains(&state.index);
            if profiling_off {
                state.workload_ticks = 0;
                state.straggler_window = 0;
                state.spin_wait_window = 0;
            } else if !reconnecting {
                state.workload_ticks = state.workload_ticks.saturating_add(1);
                let is_straggler = u32::from(straggler_gpus.contains(&state.index));
                let is_spin = u32::from(state.hint.kind == HintKind::SpinWait);
                state.straggler_window =
                    ((state.straggler_window << 1) | is_straggler) & WORKLOAD_WINDOW_MASK;
                state.spin_wait_window =
                    ((state.spin_wait_window << 1) | is_spin) & WORKLOAD_WINDOW_MASK;
            }
        }
        populate_peer_notes(&mut self.gpus, &self.jobs, profiling_off);
    }

    fn recompute_alerts(
        &mut self,
        taken_at: SystemTime,
        reconnecting: bool,
        new_xids: &HashMap<u32, u64>,
    ) {
        let idle_5m_gpus: HashSet<u32> = self
            .gpus
            .iter()
            .filter(|g| g.idle_5m)
            .map(|g| g.index)
            .collect();
        let gpu_fb_used: HashMap<u32, u64> = self
            .gpus
            .iter()
            .filter_map(|g| g.latest.fb_used_bytes.value().map(|b| (g.index, b)))
            .collect();
        self.idle_holds = alerts::find_idle_memory_jobs(&self.jobs, &idle_5m_gpus, &gpu_fb_used);

        let inputs: Vec<GpuAlertInput<'_>> = self
            .gpus
            .iter()
            .map(|g| GpuAlertInput {
                sample: &g.latest,
                reconnecting,
                new_xid: new_xids.get(&g.index).copied(),
                power_cap_fraction_60s: g.throttle_last_min.power_cap_fraction,
                thermal_60s: g.throttle_last_min.thermal,
                link_rates: &g.link_rates,
            })
            .collect();

        let mut tick_alerts = alerts::evaluate_tick_alerts(taken_at, &inputs, &self.idle_holds);
        if !reconnecting {
            let (stragglers, spin_waits) =
                collect_sustained_workload_alerts(&self.gpus, &self.jobs);
            alerts::append_workload_alerts(taken_at, &stragglers, &spin_waits, &mut tick_alerts);
        }
        self.alerts = self.alert_tracker.update(taken_at, tick_alerts);
    }

    /// Number of [`Snapshot`] ticks ingested so far.
    #[must_use]
    pub const fn tick_count(&self) -> usize {
        self.tick_count
    }

    /// Timestamp history ring (`Snapshot.taken_at` for up to the last 600 ticks).
    #[must_use]
    pub const fn timestamps(&self) -> &Ring<SystemTime> {
        &self.timestamps
    }

    /// Most recently ingested [`Snapshot`], if at least one tick has occurred.
    #[must_use]
    pub const fn latest_snapshot(&self) -> Option<&Snapshot> {
        self.latest_snapshot.as_ref()
    }

    /// Per-`GPU` state slice ordered by `GPU` index.
    #[must_use]
    pub fn gpus(&self) -> &[GpuState] {
        &self.gpus
    }

    /// Looks up derived state for `gpu_index`.
    #[must_use]
    pub fn gpu(&self, gpu_index: u32) -> Option<&GpuState> {
        self.gpus.iter().find(|g| g.index == gpu_index)
    }

    /// Host `CPU`, `RAM`, disk, and `NIC` history rings.
    #[must_use]
    pub const fn host_history(&self) -> &HostHistory {
        &self.host_history
    }

    /// Grouped `GPU` jobs from the latest tick.
    #[must_use]
    pub fn jobs(&self) -> &[Job] {
        &self.jobs
    }

    /// Primary job holding `selected_gpu`, if any.
    #[must_use]
    pub fn job_for_gpu(&self, selected_gpu: u32) -> Option<&Job> {
        jobs::job_for_gpu(&self.jobs, selected_gpu)
    }

    /// All jobs ordered with jobs on `selected_gpu` placed first.
    #[must_use]
    pub fn jobs_for_selection(&self, selected_gpu: u32) -> Vec<&Job> {
        jobs::jobs_for_selection(&self.jobs, selected_gpu)
    }

    /// `GPU` indices belonging to `selected_gpu`'s job, or all `GPU` indices when `selected_gpu` has no job.
    #[must_use]
    pub fn followed_gpus(&self, selected_gpu: u32) -> Vec<u32> {
        let all: Vec<u32> = self.gpus.iter().map(|g| g.index).collect();
        jobs::followed_gpus(&self.jobs, &all, selected_gpu)
    }

    /// Active and retained (60-second hold) alerts sorted with `Bad` before `Warn`.
    #[must_use]
    pub fn alerts(&self) -> &[Alert] {
        &self.alerts
    }

    /// `?` (`Why`) report for `gpu_index`, if that `GPU` exists.
    #[must_use]
    pub fn why(&self, gpu_index: u32) -> Option<&WhyReport> {
        self.gpu(gpu_index).map(|g| &g.why)
    }

    /// Whether the node has multi-`GPU` `NVLink` connectivity.
    #[must_use]
    pub fn has_nvlink(&self) -> bool {
        self.gpus.len() > 1
            && self.gpus.iter().any(|g| {
                g.capacity.nvlink_capacity_bytes_per_s.is_some() || !g.latest.links.is_empty()
            })
    }

    /// Builds synchronized-idle (`▲`) column markers and workload pattern notes for `selected_gpu`.
    #[must_use]
    pub fn timeline(&self, selected_gpu: u32, display_columns: usize) -> TimelineReport {
        let followed = self.followed_gpus(selected_gpu);
        let selected_root = self.job_for_gpu(selected_gpu).map(|j| j.root_pid);
        let rings: Vec<&Ring<Option<f32>>> = followed
            .iter()
            .filter_map(|&idx| self.gpu(idx).map(|g| &g.history.sm_active))
            .collect();
        patterns::analyze_timeline(
            selected_root,
            &followed,
            &rings,
            &self.host_history.disk_write_bytes_per_s,
            &self.idle_holds,
            display_columns,
        )
    }

    /// Computes per-tick mean of `metric` across `followed_gpus(selected_gpu)` for up to `max_samples` recent ticks,
    /// preserving `None` gaps when no followed `GPU` has a value on a tick.
    #[must_use]
    pub fn job_average_history(
        &self,
        selected_gpu: u32,
        metric: TimelineMetric,
        max_samples: usize,
    ) -> Vec<Option<f32>> {
        let followed = self.followed_gpus(selected_gpu);
        let rings: Vec<&Ring<Option<f32>>> = followed
            .iter()
            .filter_map(|&idx| self.gpu(idx).map(|g| g.history.metric(metric)))
            .collect();
        let max_len = rings.iter().map(|r| r.len()).max().unwrap_or(0);
        let take = max_samples.min(max_len);
        let mut out = Vec::with_capacity(take);

        for offset in 0..take {
            let from_newest = take - 1 - offset;
            let mut sum = 0.0_f32;
            let mut count = 0.0_f32;
            for ring in &rings {
                if let Some(idx) = ring.len().checked_sub(1 + from_newest)
                    && let Some(Some(val)) = ring.get(idx)
                {
                    sum += *val;
                    count += 1.0;
                }
            }
            out.push((count > 0.0).then(|| sum / count));
        }
        out
    }
}

fn update_mig_states(existing: &mut Vec<MigState>, samples: &[MigSample], reconnecting: bool) {
    if reconnecting && samples.is_empty() {
        for mig in existing {
            mig.history.push_gap();
        }
        return;
    }

    let mut previous = std::mem::take(existing);
    let mut next = Vec::with_capacity(samples.len());
    for sample in samples {
        let mut state = previous
            .iter()
            .position(|m| m.gpu_instance == sample.gpu_instance)
            .map_or_else(
                || MigState {
                    gpu_instance: sample.gpu_instance,
                    latest: sample.clone(),
                    history: MigHistory::default(),
                },
                |pos| previous.swap_remove(pos),
            );
        state.latest = sample.clone();
        if reconnecting {
            state.history.push_gap();
        } else {
            state.history.push_sample(sample);
        }
        next.push(state);
    }
    *existing = next;
}

fn update_link_histories(
    counters: &mut BTreeMap<u8, LinkCounterHistory>,
    links: &[crate::snapshot::LinkSample],
    reconnecting: bool,
) {
    for sample in links {
        counters.entry(sample.link).or_default();
    }
    for (&link_id, hist) in counters.iter_mut() {
        if reconnecting {
            hist.push_gap();
        } else if let Some(sample) = links.iter().find(|l| l.link == link_id) {
            hist.push_sample(sample);
        } else {
            hist.push_gap();
        }
    }
}

fn compute_link_rates(
    counters: &BTreeMap<u8, LinkCounterHistory>,
    timestamps: &Ring<SystemTime>,
) -> Vec<LinkErrorRates> {
    counters
        .iter()
        .map(|(&link, hist)| {
            let (replay_delta, replays_per_min) =
                alerts::counter_rate_per_min(&hist.replay_errors, timestamps);
            let (recovery_delta, recoveries_per_min) =
                alerts::counter_rate_per_min(&hist.recovery_errors, timestamps);
            let (data_crc_delta, data_crc_per_min) =
                alerts::counter_rate_per_min(&hist.data_crc_errors, timestamps);
            let (flit_crc_delta, flit_crc_per_min) =
                alerts::counter_rate_per_min(&hist.flit_crc_errors, timestamps);
            LinkErrorRates {
                link,
                replay_delta,
                recovery_delta,
                data_crc_delta,
                flit_crc_delta,
                replays_per_min,
                recoveries_per_min,
                data_crc_per_min,
                flit_crc_per_min,
            }
        })
        .collect()
}

fn gpu_sample_has_any_reading(gpu: &GpuSample) -> bool {
    [
        gpu.prof.sm_active.value().is_some(),
        gpu.gpu_util.value().is_some(),
        gpu.fb_total_bytes.value().is_some(),
        gpu.fb_used_bytes.value().is_some(),
        gpu.power_w.value().is_some(),
        gpu.gpu_temp_c.value().is_some(),
        gpu.clocks.sm_mhz.value().is_some(),
        gpu.health.xid_last.value().is_some(),
    ]
    .into_iter()
    .any(std::convert::identity)
}

fn update_xid_state(state: &mut GpuState, sample: &GpuSample) -> Option<u64> {
    let current = sample.health.xid_last.value().filter(|&code| code > 0);
    match state.xid_state {
        XidBaseline::Pending => {
            if gpu_sample_has_any_reading(sample) {
                state.xid_state = XidBaseline::Locked(current);
                state.baseline_xid = current;
            }
            None
        }
        XidBaseline::Locked(base) => {
            if let Some(code) = current
                && Some(code) != base
            {
                state.session_xid = Some(code);
                return Some(code);
            }
            None
        }
    }
}

fn summarize_minute_reasons(event_reasons: &Ring<Option<u64>>) -> ThrottleWindow {
    let mut pcap_hits = 0.0_f32;
    let mut total = 0.0_f32;
    let mut thermal = false;
    let mut hw_slowdown = false;

    for mask in event_reasons.iter_last(MINUTE_WINDOW).flatten().copied() {
        total += 1.0;
        if (mask & reasons::SW_POWER_CAP) != 0 {
            pcap_hits += 1.0;
        }
        if (mask & (reasons::SW_THERMAL | reasons::HW_THERMAL)) != 0 {
            thermal = true;
        }
        if (mask & (reasons::HW_SLOWDOWN | reasons::HW_POWER_BRAKE)) != 0 {
            hw_slowdown = true;
        }
    }

    let power_cap_fraction = if total > 0.0 { pcap_hits / total } else { 0.0 };
    ThrottleWindow {
        power_cap_fraction,
        thermal,
        hw_slowdown,
    }
}

fn build_peer_signal(g: &GpuState) -> GpuPeerSignal {
    let throttle = if g.medians.thermal_hw_flag {
        PeerThrottle::ThermalOrHw
    } else if g.medians.power_cap_flag {
        PeerThrottle::PowerCap
    } else {
        PeerThrottle::None
    };
    let pcie_link_score = g
        .latest
        .health
        .pcie_gen
        .value()
        .zip(g.latest.health.pcie_width.value())
        .map(|(gn, wd)| gn.saturating_mul(wd));
    let pcie_replay_delta = counter_window_delta(&g.history.pcie_replays, MINUTE_WINDOW);
    let (idle_fraction_30s, mean_sm_30s) = compute_30s_duty_cycle(&g.history);

    GpuPeerSignal {
        sm_active: g.medians.sm_active,
        sm_clock_mhz: g.medians.sm_clock_mhz,
        throttle,
        has_link_errors: g.worst_link_error().is_some(),
        spin_waiting: g.hint.kind == HintKind::SpinWait,
        pcie_link_score,
        pcie_replay_delta,
        idle_fraction_30s,
        mean_sm_30s,
    }
}

fn counter_window_delta(ring: &Ring<Option<u64>>, window: usize) -> u64 {
    let mut iter = ring.iter_last(window).flatten().copied();
    let Some(first) = iter.next() else {
        return 0;
    };
    let last = iter.last().unwrap_or(first);
    last.saturating_sub(first)
}

#[allow(clippy::cast_precision_loss)]
fn compute_30s_duty_cycle(history: &GpuHistory) -> (Option<f32>, Option<f32>) {
    let mut count = 0_usize;
    let mut stalled_idle = 0_usize;
    let mut stall_runs = 0_usize;
    let mut in_stall = false;
    let mut trailing_active = 0_usize;
    let mut sm_sum = 0.0_f32;

    let sm_it = history.sm_active.iter_last(STRAGGLER_HOLD_SAMPLES);
    let gu_it = history.gpu_util.iter_last(STRAGGLER_HOLD_SAMPLES);
    let ten_it = history.tensor_active.iter_last(STRAGGLER_HOLD_SAMPLES);

    for ((&sm_opt, &gu_opt), &ten_opt) in sm_it.zip(gu_it).zip(ten_it) {
        let Some(sm) = sm_opt else {
            continue;
        };
        count += 1;
        sm_sum += sm;
        let one_sm_spin =
            sm >= 0.003 && gu_opt.is_some_and(|u| u >= 0.50) && ten_opt.is_some_and(|t| t < 0.01);
        if sm < 0.05 && !one_sm_spin {
            stalled_idle += 1;
            if !in_stall {
                stall_runs += 1;
                in_stall = true;
            }
            trailing_active = 0;
        } else {
            in_stall = false;
            trailing_active += 1;
        }
    }
    if count < 12 {
        return (None, None);
    }
    let denom = count as f32;
    let idle_frac = if stall_runs >= 2 && trailing_active <= 9 {
        (stalled_idle as f32) / denom
    } else {
        0.0
    };
    (Some(idle_frac), Some(sm_sum / denom))
}

fn collect_mig_sm_medians(gpus: &[GpuState]) -> HashMap<(u32, u32), f32> {
    let mut out = HashMap::new();
    for g in gpus {
        for mig in &g.migs {
            if let Some(med) = ring::median_f32(
                mig.history
                    .sm_active
                    .iter_last(hints::MEDIAN_WINDOW)
                    .flatten()
                    .copied(),
            ) {
                out.insert((g.index, mig.gpu_instance), med);
            }
        }
    }
    out
}

fn populate_peer_notes(gpus: &mut [GpuState], jobs: &[Job], profiling_off: bool) {
    for state in gpus {
        state.why.peer_note = None;
        state.why.peer_warn = false;
        if profiling_off {
            continue;
        }
        let Some(job) = jobs::job_for_gpu(jobs, state.index) else {
            continue;
        };
        if let Some(own) = job.stragglers.iter().find(|s| s.gpu_index == state.index) {
            state.why.peer_warn = true;
            state.why.peer_note = Some(format!(
                "Peers: \u{25c6} Straggler in {} \u{2014} {}.",
                job.name,
                own.summary_clause()
            ));
        } else if !job.gpus.is_empty() && job.spin_wait_gpus.len() == job.gpus.len() {
            state.why.peer_warn = true;
            state.why.peer_note = Some(if job.gpus.len() == 1 {
                format!(
                    "Peers: GPU {} in {} is spin-waiting \u{2014} likely blocked on another rank or remote node.",
                    state.index, job.name
                )
            } else {
                format!(
                    "Peers: All {} local GPUs in {} are spin-waiting \u{2014} likely blocked on a remote node or stalled rank.",
                    job.gpus.len(),
                    job.name
                )
            });
        } else if let Some(first) = job.stragglers.first() {
            state.why.peer_warn = state.hint.kind == HintKind::SpinWait;
            state.why.peer_note = Some(format!(
                "Peers: Job {} has straggler GPU {} ({}).",
                job.name,
                first.gpu_index,
                first.summary_clause()
            ));
        } else if !job.spin_wait_gpus.is_empty() {
            let range = jobs::format_gpu_list(&job.spin_wait_gpus);
            let spinning_here = state.hint.kind == HintKind::SpinWait;
            state.why.peer_warn = spinning_here;
            state.why.peer_note = Some(if spinning_here {
                format!(
                    "Peers: GPU {range} in {} spin-waiting while peer GPUs remain active.",
                    job.name
                )
            } else {
                format!(
                    "Peers: Peer GPU {range} in {} waiting on barrier while this GPU runs.",
                    job.name
                )
            });
        } else if state.is_outlier {
            state.why.peer_note = Some(format!(
                "Peers: \u{25c6} SM active on GPU {} differs from {} peer median.",
                state.index, job.name
            ));
        }
    }
}

fn collect_sustained_workload_alerts(
    gpus: &[GpuState],
    jobs: &[Job],
) -> (Vec<SustainedStraggler>, Vec<SustainedSpinWait>) {
    let mut stragglers = Vec::new();
    let mut spin_waits = Vec::new();
    let mut job_gpus = HashSet::new();

    for job in jobs {
        for &g in &job.gpus {
            job_gpus.insert(g);
        }
        for s in &job.stragglers {
            let sustained = gpus
                .iter()
                .any(|g| g.index == s.gpu_index && g.is_sustained_straggler());
            if sustained {
                stragglers.push(SustainedStraggler {
                    root_pid: job.root_pid,
                    job_name: job.name.clone(),
                    straggler: s.clone(),
                });
            }
        }
        if job.stragglers.is_empty() {
            let spinning: Vec<u32> = job
                .gpus
                .iter()
                .copied()
                .filter(|&idx| {
                    gpus.iter().any(|g| {
                        g.index == idx
                            && g.hint.kind == HintKind::SpinWait
                            && g.is_sustained_spin_wait()
                    })
                })
                .collect();
            if !spinning.is_empty() {
                spin_waits.push(SustainedSpinWait {
                    root_pid: Some(job.root_pid),
                    job_name: Some(job.name.clone()),
                    gpus: spinning,
                });
            }
        }
    }

    let ungrouped_spin: Vec<u32> = gpus
        .iter()
        .filter(|g| {
            !job_gpus.contains(&g.index)
                && g.hint.kind == HintKind::SpinWait
                && g.is_sustained_spin_wait()
        })
        .map(|g| g.index)
        .collect();
    if !ungrouped_spin.is_empty() {
        spin_waits.push(SustainedSpinWait {
            root_pid: None,
            job_name: None,
            gpus: ungrouped_spin,
        });
    }

    (stragglers, spin_waits)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::snapshot::{
        Capacity, Clocks, DcgmStatus, GpuProcess, Health, HostSample, LinkSample, MigSample,
        NicKind, NicSample, ProcInfo, ProcessList, Profiling, Reading, Topology, reasons,
    };

    const GIB: u64 = 1 << 30;

    fn at_sec(sec: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(sec)
    }

    fn base_gpu(index: u32) -> GpuSample {
        GpuSample {
            index,
            uuid: format!("GPU-{index}"),
            name: "NVIDIA H100 80GB HBM3".to_owned(),
            pci_bus_id: format!("0000:{:02x}:00.0", 0x10 + index),
            nvml_visible: true,
            prof: Profiling {
                sm_active: Reading::Value(0.85),
                sm_occupancy: Reading::Value(0.40),
                tensor: Reading::Value(0.70),
                dram: Reading::Value(0.45),
                tensor_hmma: Reading::Value(0.20),
                ..Profiling::default()
            },
            pcie_tx_bytes_per_s: Reading::Value(2.0e9),
            pcie_rx_bytes_per_s: Reading::Value(1.0e9),
            nvlink_tx_bytes_per_s: Reading::Value(180.0e9),
            nvlink_rx_bytes_per_s: Reading::Value(180.0e9),
            links: vec![LinkSample {
                link: 11,
                tx_bytes_per_s: Reading::Value(10.0e9),
                rx_bytes_per_s: Reading::Value(10.0e9),
                flit_crc_errors: Reading::Value(0),
                data_crc_errors: Reading::Value(0),
                replay_errors: Reading::Value(100),
                recovery_errors: Reading::Value(0),
            }],
            clocks: Clocks {
                sm_mhz: Reading::Value(1980),
                sm_max_mhz: Reading::Value(1980),
                mem_max_mhz: Reading::Value(2619),
                event_reasons: Reading::Value(0),
            },
            gpu_temp_c: Reading::Value(62.0),
            mem_temp_c: Reading::Value(66.0),
            power_w: Reading::Value(650.0),
            power_limit_w: Reading::Value(700.0),
            gpu_util: Reading::Value(0.95),
            fb_total_bytes: Reading::Value(80 * GIB),
            fb_used_bytes: Reading::Value(70 * GIB),
            health: Health {
                pcie_gen: Reading::Value(5),
                pcie_width: Reading::Value(16),
                ..Health::default()
            },
            caps: Capacity {
                nvlink_active_links: Some(18),
                nvlink_link_speed_mbps: Some(25_000),
                mem_bus_width_bits: Some(5120),
            },
            ..GpuSample::default()
        }
    }

    #[test]
    fn model_ingests_capacities_host_nics_and_reconnecting_gaps() {
        let mut model = Model::new();
        assert_eq!(model.tick_count(), 0);
        assert!(model.latest_snapshot().is_none());
        assert!(!model.has_nvlink());

        let mut g0 = base_gpu(0);
        g0.mig_enabled = true;
        g0.migs = vec![MigSample {
            gpu_instance: 0,
            profile: "1g.10gb".to_owned(),
            fb_total_bytes: Reading::Value(10 * GIB),
            fb_used_bytes: Reading::Value(5 * GIB),
            prof: g0.prof,
        }];
        let mut g1 = base_gpu(1);
        g1.nvml_visible = false;
        g1.caps = Capacity::default();

        model.ingest(Snapshot {
            taken_at: at_sec(0),
            dcgm: DcgmStatus::Connected,
            hostname: "node-a".to_owned(),
            gpus: vec![g0.clone(), g1.clone()],
            processes: ProcessList::Listed(Vec::new()),
            host: HostSample {
                cores: 64,
                cpu_busy: 0.25,
                ram_used_bytes: 128 * GIB,
                ram_total_bytes: 512 * GIB,
                disk_read_bytes_per_s: 1.0e8,
                disk_write_bytes_per_s: 2.0e8,
                nics: vec![NicSample {
                    name: "mlx5_0".to_owned(),
                    kind: NicKind::Infiniband,
                    tx_bytes_per_s: 5.0e9,
                    rx_bytes_per_s: 4.0e9,
                    rate_bytes_per_s: Some(50.0e9),
                }],
                procs: Vec::new(),
                topology: Topology::default(),
            },
        });

        assert_eq!(model.tick_count(), 1);
        assert_eq!(model.timestamps().len(), 1);
        assert!(model.has_nvlink());
        assert_eq!(
            model.gpu(1).unwrap().capacity.nvlink_capacity_bytes_per_s,
            Some(450.0e9)
        );
        assert_eq!(
            model.host_history().nic_total_bytes_per_s.latest(),
            Some(&9.0e9)
        );

        // Reconnecting with empty gpus preserves GPU state and pushes None gaps.
        model.ingest(Snapshot {
            taken_at: at_sec(2),
            dcgm: DcgmStatus::Reconnecting,
            gpus: Vec::new(),
            ..Snapshot::default()
        });
        assert_eq!(model.gpus().len(), 2);
        assert_eq!(
            model.gpu(0).unwrap().history.sm_active.latest(),
            Some(&None)
        );
        assert_eq!(
            model.gpu(0).unwrap().migs[0].history.sm_active.latest(),
            Some(&None)
        );
        assert_eq!(
            model.job_average_history(0, TimelineMetric::SmActive, 2),
            vec![Some(0.85), None]
        );

        // Reconnecting with non-empty stale gpus also records None gaps.
        model.ingest(Snapshot {
            taken_at: at_sec(3),
            dcgm: DcgmStatus::Reconnecting,
            gpus: vec![g0, g1],
            ..Snapshot::default()
        });
        assert_eq!(model.gpu(0).unwrap().history.sm_active.len(), 3);
        assert_eq!(
            model.gpu(0).unwrap().history.sm_active.latest(),
            Some(&None)
        );
    }

    #[test]
    fn model_tracks_xid_baseline_link_replays_and_throttle_windows() {
        let mut model = Model::new();

        // Completely blank first sample keeps baseline pending until non-blank sample arrives.
        let blank_gpu = GpuSample {
            index: 0,
            uuid: "GPU-0".to_owned(),
            ..GpuSample::default()
        };
        model.ingest(Snapshot {
            taken_at: at_sec(0),
            dcgm: DcgmStatus::Connected,
            gpus: vec![blank_gpu],
            ..Snapshot::default()
        });
        assert_eq!(model.gpu(0).unwrap().baseline_xid, None);

        // First non-blank sample has pre-existing XID 43 -> locked as baseline, no alert.
        let mut g0 = base_gpu(0);
        g0.health.xid_last = Reading::Value(43);
        let mut g1 = base_gpu(1);
        model.ingest(Snapshot {
            taken_at: at_sec(1),
            dcgm: DcgmStatus::Connected,
            gpus: vec![g0.clone(), g1.clone()],
            processes: ProcessList::Listed(Vec::new()),
            ..Snapshot::default()
        });
        assert_eq!(model.gpu(0).unwrap().baseline_xid, Some(43));
        assert!(model.alerts().is_empty());

        // Next sample hits new XID 79, link 11 rises to 112 replays, and GPU 1 throttles.
        g0.health.xid_last = Reading::Value(79);
        g0.links[0].replay_errors = Reading::Value(112);
        g1.links.clear();
        g1.clocks.event_reasons =
            Reading::Value(reasons::SW_POWER_CAP | reasons::HW_THERMAL | reasons::HW_SLOWDOWN);
        model.ingest(Snapshot {
            taken_at: at_sec(2),
            dcgm: DcgmStatus::Connected,
            gpus: vec![g0, g1],
            processes: ProcessList::Listed(Vec::new()),
            ..Snapshot::default()
        });

        let s0 = model.gpu(0).unwrap();
        assert_eq!(s0.session_xid, Some(79));
        assert!(s0.worst_link_error().is_some());
        assert_eq!(s0.hint.kind, HintKind::ComputeOk);
        assert!(model.why(0).is_some());

        let s1 = model.gpu(1).unwrap();
        assert!(s1.throttle_last_min.thermal);
        assert!(s1.throttle_last_min.hw_slowdown);
        assert!(s1.throttle_last_min.power_cap_fraction > 0.49);

        let alert_texts: Vec<&str> = model.alerts().iter().map(|a| a.text.as_str()).collect();
        assert!(alert_texts.contains(&"GPU0 XID 79"), "{alert_texts:?}");
        assert!(
            alert_texts.contains(&"GPU0 link 11 \u{b7} 12 replays/min"),
            "{alert_texts:?}"
        );
    }

    fn three_rank_procs() -> (Vec<ProcInfo>, ProcessList) {
        let host_procs = vec![
            ProcInfo {
                pid: 4100,
                ppid: 1,
                comm: "torchrun".to_owned(),
                cmdline: Some("torchrun --nproc 3 train.py".to_owned()),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 4101,
                ppid: 4100,
                comm: "python".to_owned(),
                local_rank: Some(0),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 4102,
                ppid: 4100,
                comm: "python".to_owned(),
                local_rank: Some(1),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 4103,
                ppid: 4100,
                comm: "python".to_owned(),
                local_rank: Some(2),
                ..ProcInfo::default()
            },
        ];
        let gpu_procs = ProcessList::Listed(vec![
            GpuProcess {
                pid: 4101,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(60 * GIB),
                share: Some(0.9),
            },
            GpuProcess {
                pid: 4102,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: None,
                used_bytes: Some(60 * GIB),
                share: Some(0.9),
            },
            GpuProcess {
                pid: 4103,
                gpu_uuid: "GPU-2".to_owned(),
                gpu_instance: None,
                used_bytes: Some(60 * GIB),
                share: Some(0.6),
            },
        ]);
        (host_procs, gpu_procs)
    }

    #[test]
    fn model_integrates_jobs_outliers_checkpointing_and_timeline_metrics() {
        let mut model = Model::new();
        let (host_procs, gpu_procs) = three_rank_procs();

        for t in 0..60u64 {
            let stall = (10..14).contains(&t) || (40..44).contains(&t);
            let mut gpus = vec![base_gpu(0), base_gpu(1), base_gpu(2), base_gpu(3)];
            for g in &mut gpus[..3] {
                let sm = if stall {
                    0.03
                } else if g.index == 2 {
                    0.60
                } else {
                    0.88
                };
                g.prof.sm_active = Reading::Value(sm);
            }
            gpus[3].prof.sm_active = Reading::Value(0.0);

            model.ingest(Snapshot {
                taken_at: at_sec(t),
                dcgm: DcgmStatus::Connected,
                hostname: "hgx-01".to_owned(),
                gpus,
                processes: gpu_procs.clone(),
                host: HostSample {
                    disk_write_bytes_per_s: if stall { 8.0e9 } else { 50.0e6 },
                    procs: host_procs.clone(),
                    ..HostSample::default()
                },
            });
        }

        assert_eq!(model.jobs().len(), 1);
        assert_eq!(model.followed_gpus(0), vec![0, 1, 2]);
        assert_eq!(model.followed_gpus(3), vec![0, 1, 2, 3]);
        assert!(model.job_for_gpu(0).is_some());
        assert!(model.job_for_gpu(3).is_none());
        assert_eq!(model.jobs_for_selection(0).len(), 1);

        assert!(!model.gpu(0).unwrap().is_outlier);
        assert!(model.gpu(2).unwrap().is_outlier);
        assert_eq!(model.gpu(3).unwrap().hint.kind, HintKind::Free);

        let tl = model.timeline(0, 30);
        assert_eq!(tl.followed_gpus, vec![0, 1, 2]);
        assert_eq!(
            tl.note.unwrap().kind,
            PatternKind::Checkpointing {
                gpu_count: 3,
                period_secs: 30,
            }
        );

        for metric in TimelineMetric::ALL {
            let avg = model.job_average_history(0, metric, 5);
            assert_eq!(avg.len(), 5);
            assert!(avg.iter().all(Option::is_some));
        }

        let mut m = TimelineMetric::default();
        for expected in TimelineMetric::ALL {
            assert_eq!(m, expected);
            assert!(!m.label().is_empty());
            assert!(!m.short_label().is_empty());
            m = m.next(true);
        }
        assert_eq!(TimelineMetric::Hbm.next(false), TimelineMetric::Power);
    }

    #[test]
    fn model_end_to_end_five_minute_idle_job_emits_alert_and_pattern_note() {
        let mut model = Model::new();
        let procs = vec![ProcInfo {
            pid: 9004,
            ppid: 1,
            comm: "vllm".to_owned(),
            cmdline: Some("vllm serve".to_owned()),
            ..ProcInfo::default()
        }];
        let listed = ProcessList::Listed(vec![
            GpuProcess {
                pid: 9004,
                gpu_uuid: "GPU-6".to_owned(),
                gpu_instance: None,
                used_bytes: Some(37 * GIB),
                share: Some(0.0),
            },
            GpuProcess {
                pid: 9004,
                gpu_uuid: "GPU-7".to_owned(),
                gpu_instance: None,
                used_bytes: Some(37 * GIB),
                share: Some(0.0),
            },
        ]);

        let mut g6 = base_gpu(6);
        g6.prof.sm_active = Reading::Value(0.0);
        g6.prof.tensor = Reading::Value(0.0);
        let mut g7 = base_gpu(7);
        g7.prof.sm_active = Reading::Value(0.01);
        g7.prof.tensor = Reading::Value(0.0);

        for t in 0..300u64 {
            model.ingest(Snapshot {
                taken_at: at_sec(t),
                dcgm: DcgmStatus::Connected,
                hostname: "infer-01".to_owned(),
                gpus: vec![g6.clone(), g7.clone()],
                processes: listed.clone(),
                host: HostSample {
                    procs: procs.clone(),
                    ..HostSample::default()
                },
            });
        }

        assert!(model.gpu(6).unwrap().idle_5m);
        assert!(model.gpu(7).unwrap().idle_5m);
        assert!(
            model
                .alerts()
                .iter()
                .any(|a| a.text == "GPU6-7 idle 5 min \u{b7} vllm serve holds 74 GB")
        );
        let tl = model.timeline(6, 50);
        assert_eq!(
            tl.note.unwrap().text,
            "GPU 6-7 stay dark: vllm serve holds memory but its GPUs are idle."
        );
    }

    #[test]
    fn outliers_clear_immediately_when_profiling_is_released() {
        let mut model = Model::new();
        let procs = vec![
            ProcInfo {
                pid: 100,
                ppid: 1,
                comm: "torchrun".to_owned(),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 101,
                ppid: 100,
                comm: "python".to_owned(),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 102,
                ppid: 100,
                comm: "python".to_owned(),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 103,
                ppid: 100,
                comm: "python".to_owned(),
                ..ProcInfo::default()
            },
        ];
        let listed = ProcessList::Listed(vec![
            GpuProcess {
                pid: 101,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
            },
            GpuProcess {
                pid: 102,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
            },
            GpuProcess {
                pid: 103,
                gpu_uuid: "GPU-2".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
            },
        ]);
        let mut g0 = base_gpu(0);
        g0.prof.sm_active = Reading::Value(0.85);
        let mut g1 = base_gpu(1);
        g1.prof.sm_active = Reading::Value(0.86);
        let mut g2 = base_gpu(2);
        g2.prof.sm_active = Reading::Value(0.40);

        model.ingest(Snapshot {
            taken_at: at_sec(0),
            dcgm: DcgmStatus::Connected,
            hostname: "train-01".to_owned(),
            gpus: vec![g0.clone(), g1.clone(), g2.clone()],
            processes: listed.clone(),
            host: HostSample {
                procs: procs.clone(),
                ..HostSample::default()
            },
        });
        assert!(model.gpu(2).unwrap().is_outlier);

        g0.prof = Profiling::default();
        g1.prof = Profiling::default();
        g2.prof = Profiling::default();
        model.ingest(Snapshot {
            taken_at: at_sec(1),
            dcgm: DcgmStatus::ProfilingReleased,
            hostname: "train-01".to_owned(),
            gpus: vec![g0, g1, g2],
            processes: listed,
            host: HostSample {
                procs,
                ..HostSample::default()
            },
        });
        assert!(!model.gpu(2).unwrap().is_outlier);
    }

    #[test]
    fn straggler_pipeline_populates_peer_notes_and_sustained_alert() {
        let mut model = Model::new();
        let procs = vec![
            ProcInfo {
                pid: 100,
                ppid: 1,
                comm: "torchrun".to_owned(),
                cmdline: Some("torchrun train.py".to_owned()),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 101,
                ppid: 100,
                comm: "python".to_owned(),
                local_rank: Some(0),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 102,
                ppid: 100,
                comm: "python".to_owned(),
                local_rank: Some(1),
                ..ProcInfo::default()
            },
            ProcInfo {
                pid: 103,
                ppid: 100,
                comm: "python".to_owned(),
                local_rank: Some(2),
                ..ProcInfo::default()
            },
        ];
        let listed = ProcessList::Listed(vec![
            GpuProcess {
                pid: 101,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
            },
            GpuProcess {
                pid: 102,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
            },
            GpuProcess {
                pid: 103,
                gpu_uuid: "GPU-2".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
            },
        ]);

        let g0 = base_gpu(0);
        let g1 = base_gpu(1);
        let mut g2 = base_gpu(2);
        g2.prof.sm_active = Reading::Value(0.50);
        g2.clocks.sm_mhz = Reading::Value(1400);
        g2.clocks.event_reasons = Reading::Value(reasons::SW_POWER_CAP);

        for sec in 0..30_u64 {
            model.ingest(Snapshot {
                taken_at: at_sec(sec),
                dcgm: DcgmStatus::Connected,
                hostname: "node-01".to_owned(),
                gpus: vec![g0.clone(), g1.clone(), g2.clone()],
                processes: listed.clone(),
                host: HostSample {
                    procs: procs.clone(),
                    ..HostSample::default()
                },
            });
            if sec == 28 {
                assert!(
                    !model.alerts().iter().any(|a| a.text.contains("straggler")),
                    "must not fire straggler alert before 30 ticks"
                );
            }
        }

        assert!(
            model
                .alerts()
                .iter()
                .any(|a| a.text.contains("GPU2 straggler"))
        );
        let why2 = model.why(2).unwrap();
        assert!(why2.peer_warn);
        assert!(
            why2.peer_note
                .as_deref()
                .is_some_and(|n| n.contains("Straggler"))
        );
        let why0 = model.why(0).unwrap();
        assert!(
            why0.peer_note
                .as_deref()
                .is_some_and(|n| n.contains("GPU 2"))
        );
    }

    #[test]
    fn spin_wait_pipeline_fires_grouped_and_ungrouped_barrier_alerts() {
        // Sustained spin-wait on a 1-GPU job + an ungrouped GPU fires both spin-wait alert paths.
        let mut spin_model = Model::new();
        let spin_prof = Profiling {
            sm_active: Reading::Value(0.12),
            sm_occupancy: Reading::Value(0.03),
            tensor: Reading::Value(0.0),
            dram: Reading::Value(0.0),
            fp32: Reading::Value(0.0),
            ..Profiling::default()
        };
        let mut sg0 = base_gpu(0);
        sg0.prof = spin_prof;
        sg0.nvlink_tx_bytes_per_s = Reading::Value(0.0);
        sg0.nvlink_rx_bytes_per_s = Reading::Value(0.0);
        sg0.pcie_tx_bytes_per_s = Reading::Value(0.0);
        sg0.pcie_rx_bytes_per_s = Reading::Value(0.0);
        let mut sg1 = sg0.clone();
        sg1.index = 1;
        sg1.uuid = "GPU-1".to_owned();

        let one_job_procs = vec![ProcInfo {
            pid: 500,
            ppid: 1,
            comm: "python".to_owned(),
            cmdline: Some("python worker.py".to_owned()),
            ..ProcInfo::default()
        }];
        let one_job_listed = ProcessList::Listed(vec![GpuProcess {
            pid: 500,
            gpu_uuid: "GPU-0".to_owned(),
            gpu_instance: None,
            used_bytes: Some(10 * GIB),
            share: None,
        }]);
        for sec in 0..30_u64 {
            spin_model.ingest(Snapshot {
                taken_at: at_sec(sec),
                dcgm: DcgmStatus::Connected,
                hostname: "node-02".to_owned(),
                gpus: vec![sg0.clone(), sg1.clone()],
                processes: one_job_listed.clone(),
                host: HostSample {
                    procs: one_job_procs.clone(),
                    ..HostSample::default()
                },
            });
        }
        assert!(
            spin_model
                .why(0)
                .unwrap()
                .peer_note
                .as_deref()
                .is_some_and(|n| n.contains("GPU 0 in python worker.py is spin-waiting"))
        );
        assert!(
            spin_model
                .alerts()
                .iter()
                .any(|a| a.text.contains("GPU0 spin-wait") && a.text.contains("waiting on barrier"))
        );
        assert!(
            spin_model
                .alerts()
                .iter()
                .any(|a| a.text.contains("GPU1 spin-wait") && a.text.contains("barrier stall"))
        );
    }

    #[test]
    fn model_catches_periodic_stalls_and_one_tick_blips() {
        let mut procs = vec![ProcInfo {
            pid: 100,
            ppid: 1,
            comm: "torchrun".to_owned(),
            cmdline: Some("torchrun train.py".to_owned()),
            ..ProcInfo::default()
        }];
        for r in 0..3_u32 {
            procs.push(ProcInfo {
                pid: 101 + r,
                ppid: 100,
                comm: "python".to_owned(),
                local_rank: Some(r),
                ..ProcInfo::default()
            });
        }

        // Periodic 4s/12s single-rank stall + 1-tick blip tolerance in 30-tick alert window.
        let listed_3 = ProcessList::Listed(
            (0..3_u32)
                .map(|r| GpuProcess {
                    pid: 101 + r,
                    gpu_uuid: format!("GPU-{r}"),
                    gpu_instance: None,
                    used_bytes: Some(10 * GIB),
                    share: None,
                })
                .collect(),
        );
        let mut periodic_model = Model::new();
        for sec in 0..42_u64 {
            let mut g0 = base_gpu(0);
            let mut g1 = base_gpu(1);
            let mut g2 = base_gpu(2);
            if sec % 12 >= 8 {
                let spin = Profiling {
                    sm_active: Reading::Value(0.12),
                    sm_occupancy: Reading::Value(0.03),
                    tensor: Reading::Value(0.0),
                    dram: Reading::Value(0.0),
                    fp32: Reading::Value(0.0),
                    ..Profiling::default()
                };
                g0.prof = spin;
                g1.prof = spin;
                g2.prof.sm_active = Reading::Value(0.0);
                g2.prof.tensor = Reading::Value(0.0);
                g2.prof.dram = Reading::Value(0.0);
                g2.gpu_util = Reading::Value(0.0);
            }
            periodic_model.ingest(Snapshot {
                taken_at: at_sec(sec),
                dcgm: DcgmStatus::Connected,
                hostname: "node-p".to_owned(),
                gpus: vec![g0, g1, g2],
                processes: listed_3.clone(),
                host: HostSample {
                    procs: procs.clone(),
                    ..HostSample::default()
                },
            });
        }
        assert!(
            periodic_model
                .alerts()
                .iter()
                .any(|a| a.text.contains("GPU2 straggler")),
            "periodic 4s/12s stall must trigger GPU2 straggler alert"
        );
    }

    #[test]
    fn model_catches_multi_slice_mig_stragglers_across_two_physical_gpus() {
        let mut procs = vec![ProcInfo {
            pid: 100,
            ppid: 1,
            comm: "torchrun".to_owned(),
            cmdline: Some("torchrun train.py".to_owned()),
            ..ProcInfo::default()
        }];
        for r in 0..4_u32 {
            procs.push(ProcInfo {
                pid: 101 + r,
                ppid: 100,
                comm: "python".to_owned(),
                local_rank: Some(r),
                ..ProcInfo::default()
            });
        }
        let mig_listed = ProcessList::Listed(vec![
            GpuProcess {
                pid: 101,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: Some(1),
                used_bytes: Some(20 * GIB),
                share: None,
            },
            GpuProcess {
                pid: 102,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: Some(2),
                used_bytes: Some(20 * GIB),
                share: None,
            },
            GpuProcess {
                pid: 103,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: Some(1),
                used_bytes: Some(20 * GIB),
                share: None,
            },
            GpuProcess {
                pid: 104,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: Some(2),
                used_bytes: Some(20 * GIB),
                share: None,
            },
        ]);
        let mut mig_model = Model::new();
        let make_slice = |gi: u32, sm: f32| MigSample {
            gpu_instance: gi,
            profile: "3g.40gb".to_owned(),
            fb_total_bytes: Reading::Value(40 * GIB),
            fb_used_bytes: Reading::Value(20 * GIB),
            prof: Profiling {
                sm_active: Reading::Value(sm),
                ..Profiling::default()
            },
        };
        for sec in 0..30_u64 {
            let mut mg0 = base_gpu(0);
            mg0.mig_enabled = true;
            mg0.migs = vec![make_slice(1, 0.88), make_slice(2, 0.88)];
            let mut mg1 = base_gpu(1);
            mg1.mig_enabled = true;
            mg1.migs = vec![make_slice(1, 0.88), make_slice(2, 0.02)];
            mig_model.ingest(Snapshot {
                taken_at: at_sec(sec),
                dcgm: DcgmStatus::Connected,
                hostname: "node-mig".to_owned(),
                gpus: vec![mg0, mg1],
                processes: mig_listed.clone(),
                host: HostSample {
                    procs: procs.clone(),
                    ..HostSample::default()
                },
            });
        }
        assert!(mig_model.gpu(1).unwrap().is_outlier);
        assert!(
            mig_model
                .alerts()
                .iter()
                .any(|a| a.text.contains("GPU1 straggler"))
        );
    }
}
