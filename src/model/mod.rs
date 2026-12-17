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
use std::time::{Duration, SystemTime};

pub use crate::model::alerts::{Alert, AlertKey, AlertLevel, IdleJobHold, LinkErrorRates};
pub use crate::model::capacity::DerivedCapacity;
pub use crate::model::hints::{
    Hint, HintEvidence, HintKind, HintMedians, HintRuleEntry, HintTone, WhyReport,
};
pub use crate::model::history::{
    GpuHistory, HostHistory, LinkCounterHistory, MigHistory, TimelineMetric,
};
pub use crate::model::jobs::{
    BarrierRole, GpuPeerSignal, Job, JobRank, JobStraggler, PeerThrottle, RankGpuUsage,
    StragglerCause, WorkerSummary,
};
pub use crate::model::patterns::{PatternKind, PatternNote, TimelineReport};
pub use crate::model::ring::{HISTORY_LEN, Ring};

use crate::model::alerts::{
    AlertTracker, GpuAlertInput, STRAGGLER_HOLD_SAMPLES, SustainedSpinWait, SustainedStraggler,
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

/// Rolling 1-minute clock throttle summary for the `Clocks & limits` panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThrottleWindow {
    /// Fraction (`0.0..=1.0`) of non-blank samples in the last minute with `SW_POWER_CAP`.
    pub power_cap_fraction: f32,
    /// Whether `SW_THERMAL` or `HW_THERMAL` was active in the last minute.
    pub thermal: bool,
    /// Whether `HW_SLOWDOWN` or `HW_POWER_BRAKE` was active in the last minute.
    pub hw_slowdown: bool,
}

#[derive(Clone, Debug, Default)]
struct JobActivity {
    start_ticks: Option<u64>,
    samples: usize,
    stragglers: HashMap<Option<u32>, Ring<bool>>,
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
    /// 10-second medians and power-cap majority flag.
    pub medians: HintMedians,
    /// Current winning hint.
    pub hint: Hint,
    /// Full `?` (`Why`) report for this `GPU`.
    pub why: WhyReport,
    /// Whether this `GPU` is marked as a within-job `SM` active outlier (`◆`).
    pub is_outlier: bool,
    /// Whether `sm_active` stayed below `0.02` for five uninterrupted minutes.
    pub idle_5m: bool,
    /// Baseline `XID` recorded on the first non-blank sample (`None` if none existed or not yet locked).
    pub baseline_xid: Option<u64>,
    /// Most recent new `XID` code observed during this `smtop` session, if any.
    pub session_xid: Option<u64>,
    /// Rolling 1-minute clock-throttle summary.
    pub throttle_last_min: ThrottleWindow,
    /// Per-link `NVLink` error deltas and per-minute rates over the last minute.
    pub link_rates: Vec<LinkErrorRates>,
    /// 10-minute per-`GPU` metric history rings.
    pub history: GpuHistory,
    /// Tracked `MIG` slices on this `GPU`.
    pub migs: Vec<MigState>,
    last_xid: Option<u64>,
    link_counters: BTreeMap<u8, LinkCounterHistory>,
    idle_since: Option<SystemTime>,
    primary_job: Option<u32>,
    profile_ticks: usize,
    jobs: HashMap<u32, JobActivity>,
    spin_wait_history: Ring<bool>,
    barrier_stall_history: Ring<bool>,
    barrier_pace_history: Ring<bool>,
}

const WORKLOAD_HOLD_MIN_HITS: usize = 22;
const WORKLOAD_MAX_GAP: Duration =
    Duration::from_secs((STRAGGLER_HOLD_SAMPLES - WORKLOAD_HOLD_MIN_HITS) as u64);

fn spans(timestamps: &Ring<SystemTime>, samples: usize, duration: Duration) -> bool {
    let first = timestamps.get(timestamps.len().saturating_sub(samples));
    first
        .zip(timestamps.latest())
        .is_some_and(|(&a, &b)| b.duration_since(a).unwrap_or_default() >= duration)
}

fn record_workload_flag(flags: &mut Ring<bool>, hit: bool, recent: usize) {
    // Include the observation before the allowed gap so exactly eight seconds still count.
    if !flags.iter_last(recent).rev().any(|&flag| flag) {
        flags.clear();
    }
    if hit || !flags.is_empty() {
        flags.push(hit);
    }
}

fn is_sustained_flag(flags: &Ring<bool>, timestamps: &Ring<SystemTime>) -> bool {
    let duration = Duration::from_secs(30);
    if !spans(timestamps, flags.len(), duration) {
        return false;
    }
    let win = alerts::window_for_duration(timestamps, duration, true).min(flags.len());
    if win < 2 {
        return false;
    }
    let hits = flags.iter_last(win).filter(|&&b| b).count();
    hits * STRAGGLER_HOLD_SAMPLES >= win * WORKLOAD_HOLD_MIN_HITS
}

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
            last_xid: None,
            link_counters: BTreeMap::new(),
            idle_since: None,
            primary_job: None,
            profile_ticks: 0,
            jobs: HashMap::new(),
            spin_wait_history: Ring::new(),
            barrier_stall_history: Ring::new(),
            barrier_pace_history: Ring::new(),
        }
    }

    fn track_jobs(&mut self, jobs: &[Job], paused: bool) {
        self.jobs.retain(|&pid, activity| {
            jobs.iter().any(|job| {
                job.root_pid == pid
                    && job.gpus.contains(&self.index)
                    && job.root_proc.as_ref().map(|p| p.start_ticks) == activity.start_ticks
            })
        });
        let primary = jobs::job_for_gpu(jobs, self.index).map(|j| j.root_pid);
        if paused
            || self.primary_job != primary
            || primary.is_some_and(|pid| !self.jobs.contains_key(&pid))
        {
            self.profile_ticks = 0;
            self.spin_wait_history.clear();
            self.barrier_stall_history.clear();
            self.barrier_pace_history.clear();
        }
        self.primary_job = primary;
        if !paused {
            self.profile_ticks = self.profile_ticks.saturating_add(1);
        }
        for job in jobs.iter().filter(|j| j.gpus.contains(&self.index)) {
            let activity = self
                .jobs
                .entry(job.root_pid)
                .or_insert_with(|| JobActivity {
                    start_ticks: job.root_proc.as_ref().map(|p| p.start_ticks),
                    ..JobActivity::default()
                });
            activity.samples = activity.samples.saturating_add(1);
            if paused {
                activity.stragglers.clear();
            }
        }
    }

    fn profile_window(&self, limit: usize) -> usize {
        if self.profile_ticks == 0 {
            limit
        } else {
            limit.min(self.profile_ticks)
        }
    }

    fn update_idle(&mut self, now: SystemTime, paused: bool) {
        if paused
            || !self
                .latest
                .prof
                .sm_active
                .value()
                .is_some_and(|sm| sm < alerts::IDLE_SM_THRESHOLD)
        {
            self.idle_since = None;
        } else if self.idle_since.is_none_or(|start| start > now) {
            self.idle_since = Some(now);
        }
        self.idle_5m = self.idle_since.is_some_and(|start| {
            now.duration_since(start).unwrap_or_default() >= alerts::IDLE_DURATION
        });
    }

    fn track_stragglers(&mut self, job: &Job, recent: usize) {
        let Some(activity) = self.jobs.get_mut(&job.root_pid) else {
            return;
        };
        let hits = job.stragglers.iter().filter(|s| s.gpu_index == self.index);
        for s in hits.clone() {
            activity.stragglers.entry(s.local_rank).or_default();
        }
        activity.stragglers.retain(|&rank, flags| {
            record_workload_flag(flags, hits.clone().any(|s| s.local_rank == rank), recent);
            !flags.is_empty()
        });
    }

    fn is_sustained_straggler(
        &self,
        pid: u32,
        rank: Option<u32>,
        timestamps: &Ring<SystemTime>,
    ) -> bool {
        self.jobs
            .get(&pid)
            .and_then(|j| j.stragglers.get(&rank))
            .is_some_and(|flags| is_sustained_flag(flags, timestamps))
    }

    fn is_sustained_spin_wait(&self, timestamps: &Ring<SystemTime>) -> bool {
        is_sustained_flag(&self.spin_wait_history, timestamps)
    }

    /// Returns the link with the largest rising error delta over the last minute, if any.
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
    /// Creates an empty [`Model`] with [`HISTORY_LEN`] history capacity.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ingests one [`Snapshot`] tick and updates all history rings, capacities, medians,
    /// hints, jobs, outliers, alerts, and timeline state.
    pub fn ingest(&mut self, snapshot: Snapshot) {
        self.tick_count += 1;
        let taken_at = snapshot.taken_at;
        self.expire_history(taken_at);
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
        self.recompute_derived_gpu_state(snapshot.dcgm, &snapshot.processes, taken_at);
        self.recompute_alerts(taken_at, reconnecting, &new_xids);
        self.latest_snapshot = Some(snapshot);
    }

    fn expire_history(&mut self, now: SystemTime) {
        let expired = self
            .timestamps
            .iter()
            .take_while(|&&ts| {
                now.duration_since(ts).unwrap_or_default() >= Duration::from_secs(600)
            })
            .count();
        if expired == 0 {
            return;
        }
        // Devices can join late, so align their history tails with the retained timestamps.
        let keep = self.timestamps.len() - expired;
        self.timestamps.keep_last(keep);
        self.host_history.keep_last(keep);
        for gpu in &mut self.gpus {
            gpu.history.keep_last(keep);
            for mig in &mut gpu.migs {
                mig.history.keep_last(keep);
            }
        }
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
            state.link_rates = compute_link_rates(&mut state.link_counters, &self.timestamps);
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
            state.link_rates = compute_link_rates(&mut state.link_counters, &self.timestamps);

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
        taken_at: SystemTime,
    ) {
        let reconnecting = dcgm == DcgmStatus::Reconnecting;
        let listed_procs = match processes {
            ProcessList::Listed(list) => Some(list.as_slice()),
            ProcessList::Unavailable => None,
        };

        let profiling_off = matches!(
            dcgm,
            DcgmStatus::ProfilingPaused | DcgmStatus::ProfilingReleased
        );
        let base_med_win =
            alerts::window_for_duration(&self.timestamps, Duration::from_secs(10), false)
                .clamp(1, HISTORY_LEN);
        let min_win = alerts::window_for_duration(&self.timestamps, Duration::from_secs(60), false)
            .clamp(1, HISTORY_LEN);
        for state in &mut self.gpus {
            state.track_jobs(&self.jobs, profiling_off || reconnecting);
            state.update_idle(taken_at, profiling_off || reconnecting);
            let med_win = state.profile_window(base_med_win);
            state.medians = hints::compute_medians_from_history_window(&state.history, med_win);
            state.throttle_last_min =
                summarize_minute_reasons(&state.history.event_reasons, min_win);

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

        if !profiling_off && !reconnecting {
            record_instant_barrier_blame(&mut self.gpus, &self.jobs);
        }

        let outlier_set = if profiling_off || reconnecting {
            jobs::analyze_job_stragglers(&mut self.jobs, &HashMap::new())
        } else {
            let signals: HashMap<u32, GpuPeerSignal> = self
                .gpus
                .iter()
                .map(|g| (g.index, build_peer_signal(g, &self.timestamps, min_win)))
                .collect();
            let mig_slices = collect_mig_slice_signals(&self.gpus, base_med_win);
            jobs::analyze_job_stragglers_full(&mut self.jobs, &signals, &mig_slices)
        };

        let recent = self
            .timestamps
            .iter()
            .rev()
            .take_while(|&&ts| taken_at.duration_since(ts).unwrap_or_default() <= WORKLOAD_MAX_GAP)
            .count();
        for state in &mut self.gpus {
            state.is_outlier = outlier_set.contains(&state.index);
            if !profiling_off && !reconnecting {
                for job in &self.jobs {
                    state.track_stragglers(job, recent);
                }
                record_workload_flag(
                    &mut state.spin_wait_history,
                    state.hint.kind == HintKind::SpinWait,
                    recent,
                );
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
        let gpu_fb_used: HashMap<u32, u64> = self
            .gpus
            .iter()
            .filter(|g| g.latest.nvml_visible)
            .filter_map(|g| g.latest.fb_used_bytes.value().map(|b| (g.index, b)))
            .collect();
        self.idle_holds = alerts::idle_memory_jobs(&self.jobs, &gpu_fb_used, |job, gpu| {
            self.job_idle_on(job, gpu)
        });

        let inputs: Vec<GpuAlertInput<'_>> = self
            .gpus
            .iter()
            .map(|g| GpuAlertInput {
                sample: &g.latest,
                reconnecting,
                new_xid: new_xids.get(&g.index).copied(),
                power_cap_fraction_60s: g.throttle_last_min.power_cap_fraction,
                thermal_60s: g.throttle_last_min.thermal,
                hw_slowdown_60s: g.throttle_last_min.hw_slowdown,
                link_rates: &g.link_rates,
            })
            .collect();

        let mut tick_alerts = alerts::evaluate_tick_alerts(taken_at, &inputs, &self.idle_holds);
        if !reconnecting {
            let (stragglers, spin_waits) =
                collect_sustained_workload_alerts(&self.gpus, &self.jobs, &self.timestamps);
            alerts::append_workload_alerts(taken_at, &stragglers, &spin_waits, &mut tick_alerts);
        }
        self.alerts = self.alert_tracker.update(taken_at, tick_alerts);
    }

    /// Number of [`Snapshot`] ticks ingested so far.
    #[must_use]
    pub const fn tick_count(&self) -> usize {
        self.tick_count
    }

    /// Timestamp history ring (`Snapshot.taken_at` over the last ten minutes).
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

    pub(crate) fn job_idle_on(&self, job: &Job, gpu: u32) -> bool {
        self.gpu(gpu).is_some_and(|g| {
            g.idle_5m
                && g.jobs
                    .get(&job.root_pid)
                    .is_some_and(|j| spans(&self.timestamps, j.samples, alerts::IDLE_DURATION))
        })
    }

    fn job_window(&self, selected_gpu: u32) -> usize {
        let Some(job) = self.job_for_gpu(selected_gpu) else {
            return self.timestamps.len();
        };
        job.gpus
            .iter()
            .filter_map(|&g| self.gpu(g)?.jobs.get(&job.root_pid))
            .map(|j| j.samples)
            .min()
            .unwrap_or(0)
            .min(self.timestamps.len())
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
                g.capacity.nvlink_capacity_bytes_per_s.is_some()
                    || !g.latest.links.is_empty()
                    || g.latest.nvlink_tx_bytes_per_s.value().is_some()
                    || g.latest.nvlink_rx_bytes_per_s.value().is_some()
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
        patterns::analyze_window(
            patterns::TimeWindow::new(&self.timestamps, self.job_window(selected_gpu)),
            selected_root,
            &followed,
            &rings,
            &self.host_history.disk_write_bytes_per_s,
            &self.idle_holds,
            display_columns,
        )
    }

    pub(crate) fn time_window(&self) -> patterns::TimeWindow<'_> {
        patterns::TimeWindow::new(&self.timestamps, self.timestamps.len())
    }

    /// One second per braille dot, plus the latest unaveraged tick for the readout.
    pub(crate) fn job_average_graph(
        &self,
        selected_gpu: u32,
        metric: TimelineMetric,
        seconds: usize,
    ) -> (Vec<f32>, Option<f32>) {
        let samples = alerts::window_for_duration(
            &self.timestamps,
            Duration::from_secs(seconds as u64),
            false,
        );
        let raw = self.job_average_history(selected_gpu, metric, samples);
        let latest = raw.last().copied().flatten();
        let dots = self
            .time_window()
            .means(raw.into_iter(), seconds, 1)
            .into_iter()
            .map(|v| v.unwrap_or(0.0).clamp(0.0, 1.0))
            .collect();
        (dots, latest)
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
        let take = max_samples.min(max_len).min(self.job_window(selected_gpu));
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
    counters: &mut BTreeMap<u8, LinkCounterHistory>,
    timestamps: &Ring<SystemTime>,
) -> Vec<LinkErrorRates> {
    let window = alerts::window_for_duration(timestamps, Duration::from_secs(60), true);
    let rate = |ring: &Ring<Option<u64>>| alerts::counter_rate_in_window(ring, timestamps, window);
    counters
        .iter_mut()
        .map(|(&link, hist)| {
            hist.keep_last(window);
            let (replay_delta, replays_per_min) = rate(&hist.replay_errors);
            let (recovery_delta, recoveries_per_min) = rate(&hist.recovery_errors);
            let (data_crc_delta, data_crc_per_min) = rate(&hist.data_crc_errors);
            let (flit_crc_delta, flit_crc_per_min) = rate(&hist.flit_crc_errors);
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

fn update_xid_state(state: &mut GpuState, sample: &GpuSample) -> Option<u64> {
    let current = sample.health.xid_last.value()?;
    let Some(previous) = state.last_xid.replace(current) else {
        state.baseline_xid = (current != 0).then_some(current);
        return None;
    };
    if current == 0 || current == previous {
        return None;
    }
    state.session_xid = Some(current);
    Some(current)
}

fn summarize_minute_reasons(event_reasons: &Ring<Option<u64>>, window: usize) -> ThrottleWindow {
    let mut pcap_hits = 0.0_f32;
    let mut total = 0.0_f32;
    let mut thermal = false;
    let mut hw_slowdown = false;

    for mask in event_reasons.iter_last(window).flatten().copied() {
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

fn record_instant_barrier_blame(gpus: &mut [GpuState], jobs: &[Job]) {
    let mut stall_gpus = HashSet::new();
    let mut pace_gpus = HashSet::new();
    let spin_now: HashMap<u32, (bool, Option<f32>)> = gpus
        .iter()
        .map(|g| {
            let spinning =
                hints::is_sample_spin_wait(&g.latest, g.capacity.nvlink_capacity_bytes_per_s);
            (g.index, (spinning, g.latest.prof.sm_active.value()))
        })
        .collect();

    for job in jobs {
        if job.gpus.len() < 2 {
            continue;
        }
        let n = job.gpus.len();
        let job_spin = job
            .gpus
            .iter()
            .filter(|&&idx| spin_now.get(&idx).is_some_and(|&(s, _)| s))
            .count();
        let strict_majority = job_spin * 2 > n;
        let two_gpu_half = n == 2 && job_spin == 1;
        if !strict_majority && !two_gpu_half {
            continue;
        }
        for &idx in &job.gpus {
            let Some(&(is_spin, sm_opt)) = spin_now.get(&idx) else {
                continue;
            };
            if is_spin {
                continue;
            }
            if let Some(sm) = sm_opt {
                if sm < 0.10 {
                    stall_gpus.insert(idx);
                } else if strict_majority && sm >= 0.20 {
                    pace_gpus.insert(idx);
                }
            }
        }
    }

    for g in gpus {
        g.barrier_stall_history.push(stall_gpus.contains(&g.index));
        g.barrier_pace_history.push(pace_gpus.contains(&g.index));
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn build_peer_signal(
    g: &GpuState,
    timestamps: &Ring<SystemTime>,
    minute_win: usize,
) -> GpuPeerSignal {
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
        .and_then(|(gn, wd)| capacity::pcie_capacity_bytes_per_s(gn, wd))
        .map(|bps| (bps / 1.0e6).round() as u32);
    let (raw_pcie_delta, pcie_rate_per_min) =
        alerts::counter_rate_per_min(&g.history.pcie_replays, timestamps);
    let pcie_replay_delta = raw_pcie_delta.max(pcie_rate_per_min.round() as u64);

    let nvlink_error_score: u64 = g
        .link_rates
        .iter()
        .map(|r| {
            let weighted = r.replays_per_min
                + 4.0 * (r.recoveries_per_min + r.data_crc_per_min + r.flit_crc_per_min);
            if weighted.is_finite() && weighted > 0.0 {
                weighted.round().max(1.0) as u64
            } else {
                0
            }
        })
        .fold(0_u64, u64::saturating_add);

    let duty_win = g.profile_window(minute_win);
    let (idle_fraction_30s, mean_sm_30s) = compute_duty_cycle(&g.history, duty_win);
    let barrier_role = if has_repeated_barrier_episodes(&g.barrier_stall_history, duty_win) {
        BarrierRole::Staller
    } else if has_repeated_barrier_episodes(&g.barrier_pace_history, duty_win) {
        BarrierRole::Pacer
    } else {
        BarrierRole::None
    };

    GpuPeerSignal {
        sm_active: g.medians.sm_active,
        sm_clock_mhz: g.medians.sm_clock_mhz,
        throttle,
        has_link_errors: g.worst_link_error().is_some(),
        nvlink_error_score,
        spin_waiting: g.jobs.len() == 1 && g.hint.kind == HintKind::SpinWait,
        pcie_link_score,
        pcie_replay_delta,
        idle_fraction_30s,
        mean_sm_30s,
        barrier_role,
    }
}

fn has_repeated_barrier_episodes(flags: &Ring<bool>, window: usize) -> bool {
    let take = window.min(flags.len());
    if take < 12 {
        return false;
    }
    let mut hits = 0_usize;
    let mut episodes = 0_usize;
    let mut in_run = false;
    for &b in flags.iter_last(take) {
        if b {
            hits += 1;
            if !in_run {
                episodes += 1;
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }
    episodes >= 2 && hits * 100 >= take * 15
}

#[allow(clippy::cast_precision_loss)]
fn compute_duty_cycle(history: &GpuHistory, window: usize) -> (Option<f32>, Option<f32>) {
    let mut count = 0_usize;
    let mut stalled_idle = 0_usize;
    let mut stall_runs = 0_usize;
    let mut in_stall = false;
    let mut sm_sum = 0.0_f32;

    let sm_it = history.sm_active.iter_last(window);
    let gu_it = history.gpu_util.iter_last(window);
    let ten_it = history.tensor_active.iter_last(window);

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
        } else {
            in_stall = false;
        }
    }
    if count < 12 {
        return (None, None);
    }
    let denom = count as f32;
    let idle_frac = if stall_runs >= 2 || in_stall {
        (stalled_idle as f32) / denom
    } else {
        0.0
    };
    (Some(idle_frac), Some(sm_sum / denom))
}

fn parse_mig_compute_width(profile: &str) -> u32 {
    let profile = profile.trim().trim_start_matches("MIG ").trim();
    profile
        .split_once('g')
        .and_then(|(prefix, _)| prefix.rsplit('.').next()?.parse().ok())
        .unwrap_or(0)
}

fn collect_mig_slice_signals(gpus: &[GpuState], med_win: usize) -> HashMap<(u32, u32), (f32, u32)> {
    let mut out = HashMap::new();
    for g in gpus {
        let win = g.profile_window(med_win);
        for mig in &g.migs {
            if let Some(med) = ring::median_f32(
                mig.history
                    .sm_active
                    .iter_last(win.max(1))
                    .flatten()
                    .copied(),
            ) {
                let width = parse_mig_compute_width(&mig.latest.profile);
                out.insert((g.index, mig.gpu_instance), (med, width));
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
        } else if !job.stragglers.is_empty() {
            state.why.peer_warn = state.hint.kind == HintKind::SpinWait;
            let mut ordered: Vec<&JobStraggler> = job.stragglers.iter().collect();
            ordered.sort_by_key(|s| (s.cause.severity_rank(), s.gpu_index));
            if ordered.len() == 1 {
                let first = ordered[0];
                state.why.peer_note = Some(format!(
                    "Peers: Job {} has straggler GPU {} ({}).",
                    job.name,
                    first.gpu_index,
                    first.summary_clause()
                ));
            } else {
                let details: Vec<String> = ordered
                    .iter()
                    .take(3)
                    .map(|s| format!("GPU {} ({})", s.gpu_index, s.summary_clause()))
                    .collect();
                state.why.peer_note = Some(format!(
                    "Peers: Job {} has stragglers \u{2014} {}.",
                    job.name,
                    details.join("; ")
                ));
            }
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
    timestamps: &Ring<SystemTime>,
) -> (Vec<SustainedStraggler>, Vec<SustainedSpinWait>) {
    let mut stragglers = Vec::new();
    let mut spin_waits = Vec::new();

    for job in jobs {
        let mut job_has_sustained_straggler = false;
        for s in &job.stragglers {
            let sustained = gpus.iter().any(|g| {
                g.index == s.gpu_index
                    && g.is_sustained_straggler(job.root_pid, s.local_rank, timestamps)
            });
            if sustained {
                job_has_sustained_straggler = true;
                stragglers.push(SustainedStraggler {
                    root_pid: job.root_pid,
                    job_name: job.name.clone(),
                    straggler: s.clone(),
                });
            }
        }
        if !job_has_sustained_straggler {
            let spinning: Vec<u32> = job
                .spin_wait_gpus
                .iter()
                .copied()
                .filter(|&idx| {
                    gpus.iter()
                        .any(|g| g.index == idx && g.is_sustained_spin_wait(timestamps))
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
            g.jobs.len() != 1
                && g.hint.kind == HintKind::SpinWait
                && g.is_sustained_spin_wait(timestamps)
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
            alert_texts.contains(&"GPU0 link 11 \u{b7} 720 replays/min"),
            "{alert_texts:?}"
        );
    }

    #[test]
    fn xid_alerts_follow_changes_between_valid_readings() {
        let mut model = Model::new();
        let mut gpu = base_gpu(0);
        for (t, code) in [
            (0, None),
            (1, Some(31)),
            (2, Some(79)),
            (3, None),
            (4, Some(31)),
            (65, Some(31)),
        ] {
            gpu.health.xid_last = code.map_or(Reading::Blank, Reading::Value);
            model.ingest(Snapshot {
                taken_at: at_sec(t),
                gpus: vec![gpu.clone()],
                ..Snapshot::default()
            });
            if t == 1 {
                assert_eq!(model.gpu(0).unwrap().baseline_xid, Some(31));
                assert!(model.alerts().is_empty());
            }
            if t == 4 {
                assert!(
                    model
                        .alerts()
                        .iter()
                        .any(|a| a.active && a.key == AlertKey::Xid { gpu: 0, code: 31 })
                );
            }
        }
        assert_eq!(model.gpu(0).unwrap().session_xid, Some(31));
        assert!(model.alerts().is_empty());
    }

    #[test]
    fn throttle_summary_expires_at_one_minute_even_with_slow_polling() {
        let mut model = Model::new();
        let mut gpu = base_gpu(0);
        for t in [0, 30, 60] {
            gpu.clocks.event_reasons = Reading::Value(if t == 0 { reasons::HW_THERMAL } else { 0 });
            model.ingest(Snapshot {
                taken_at: at_sec(t),
                gpus: vec![gpu.clone()],
                ..Snapshot::default()
            });
            assert_eq!(model.gpu(0).unwrap().throttle_last_min.thermal, t < 60);
        }
    }

    fn three_rank_procs() -> (Vec<ProcInfo>, ProcessList) {
        let mut procs = vec![ProcInfo {
            pid: 4100,
            ppid: 1,
            comm: "torchrun".to_owned(),
            cmdline: Some("torchrun --nproc 3 train.py".to_owned()),
            ..ProcInfo::default()
        }];
        let mut processes = Vec::new();
        for rank in 0..3 {
            let pid = 4101 + rank;
            procs.push(ProcInfo {
                pid,
                ppid: 4100,
                comm: "python".to_owned(),
                local_rank: Some(rank),
                ..ProcInfo::default()
            });
            processes.push(GpuProcess {
                pid,
                gpu_uuid: format!("GPU-{rank}"),
                used_bytes: Some(60 * GIB),
                share: Some(if rank == 2 { 0.6 } else { 0.9 }),
                ..GpuProcess::default()
            });
        }
        (procs, ProcessList::Listed(processes))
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
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 9004,
                gpu_uuid: "GPU-7".to_owned(),
                gpu_instance: None,
                used_bytes: Some(37 * GIB),
                share: Some(0.0),
                ..GpuProcess::default()
            },
        ]);

        let mut g6 = base_gpu(6);
        g6.prof.sm_active = Reading::Value(0.0);
        g6.prof.tensor = Reading::Value(0.0);
        let mut g7 = base_gpu(7);
        g7.prof.sm_active = Reading::Value(0.01);
        g7.prof.tensor = Reading::Value(0.0);

        for t in 0..=300u64 {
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
            assert_eq!(model.gpu(6).unwrap().idle_5m, t == 300);
        }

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

    fn single_job_frame(ms: u64, start_ticks: u64, sm: Reading<f32>) -> Snapshot {
        let mut gpu = base_gpu(0);
        gpu.prof.sm_active = sm;
        Snapshot {
            taken_at: at_sec(0) + Duration::from_millis(ms),
            dcgm: DcgmStatus::Connected,
            processes: ProcessList::Listed(vec![GpuProcess {
                pid: 123,
                gpu_uuid: gpu.uuid.clone(),
                used_bytes: Some(GIB),
                ..GpuProcess::default()
            }]),
            gpus: vec![gpu],
            host: HostSample {
                procs: vec![ProcInfo {
                    pid: 123,
                    ppid: 1,
                    start_ticks,
                    ..ProcInfo::default()
                }],
                ..HostSample::default()
            },
            ..Snapshot::default()
        }
    }

    #[test]
    fn aggregate_nvlink_traffic_is_visible_without_lane_or_capacity_data() {
        let mut model = Model::new();
        let mut gpus = vec![base_gpu(0), base_gpu(1)];
        for gpu in &mut gpus {
            gpu.caps = Capacity::default();
            gpu.links.clear();
        }
        model.ingest(Snapshot {
            gpus,
            ..Snapshot::default()
        });
        assert!(model.has_nvlink());
    }

    #[test]
    fn histories_cover_ten_minutes_at_fast_and_slow_rates() {
        for step_ms in [100, 30_000] {
            let mut model = Model::new();
            let mut snapshot = single_job_frame(0, 1, Reading::Value(0.9));
            snapshot.gpus[0].migs.push(MigSample::default());
            let samples = 600_000 / step_ms;
            for t in 0..=samples + 2 {
                snapshot.taken_at = at_sec(0) + Duration::from_millis(t * step_ms);
                model.ingest(snapshot.clone());
            }
            let times = model.timestamps();
            let gpu = model.gpu(0).unwrap();
            assert_eq!(
                times.oldest(),
                Some(&(at_sec(0) + Duration::from_millis(3 * step_ms)))
            );
            assert_eq!(times.len(), gpu.history.sm_active.len());
            assert_eq!(times.len(), gpu.migs[0].history.sm_active.len());
            assert_eq!(times.len(), model.host_history().cpu_busy.len());
            let counter_count = u64::try_from(gpu.link_counters[&11].replay_errors.len()).unwrap();
            assert_eq!(counter_count, 60_000 / step_ms + 1);
        }
    }

    #[test]
    fn idle_time_requires_five_uninterrupted_minutes_for_each_owner() {
        for step_ms in [100, 30_000, 60_000] {
            let mut model = Model::new();
            for t in 0..=300_000 / step_ms {
                let ms = t * step_ms;
                model.ingest(single_job_frame(ms, 1, Reading::Value(0.01)));
                assert_eq!(model.gpu(0).unwrap().idle_5m, ms == 300_000);
                assert_eq!(!model.idle_holds.is_empty(), ms == 300_000);
            }
            model.ingest(single_job_frame(301_000, 2, Reading::Value(0.01)));
            assert!(model.gpu(0).unwrap().idle_5m);
            assert!(model.idle_holds.is_empty());
            for (ms, sm) in [
                (302_000, Reading::Blank),
                (600_000, Reading::Value(0.0)),
                (601_000, Reading::Value(0.02)),
                (602_000, Reading::Value(0.01)),
            ] {
                model.ingest(single_job_frame(ms, 2, sm));
                assert!(!model.gpu(0).unwrap().idle_5m);
            }
        }
    }

    #[test]
    fn shared_gpus_do_not_credit_unknown_or_zero_allocations_with_the_device_total() {
        for second_bytes in [None, Some(0), Some(2 * GIB)] {
            let mut model = Model::new();
            for t in 0..=300 {
                let mut snap = single_job_frame(t * 1_000, 1, Reading::Value(0.0));
                let ProcessList::Listed(procs) = &mut snap.processes else {
                    unreachable!()
                };
                procs[0].used_bytes = None;
                procs.push(GpuProcess {
                    pid: 456,
                    used_bytes: second_bytes,
                    ..procs[0].clone()
                });
                model.ingest(snap);
            }
            assert_eq!(
                model.idle_holds.iter().map(|h| h.held_bytes).sum::<u64>(),
                second_bytes.unwrap_or(0)
            );
        }
    }

    #[test]
    fn average_graph_keeps_one_second_per_dot_and_the_latest_readout() {
        let mut model = Model::new();
        for (ms, sm) in [(0, 1.0), (500, 0.5), (2_000, 0.0), (2_500, 0.5)] {
            model.ingest(single_job_frame(ms, 1, Reading::Value(sm)));
        }
        let (dots, latest) = model.job_average_graph(0, TimelineMetric::SmActive, 4);
        assert_eq!(dots, [0.0, 0.75, 0.0, 0.25]);
        assert_eq!(latest, Some(0.5));
    }

    #[test]
    fn timeline_uses_elapsed_time_for_stalls_and_leaves_unobserved_columns_empty() {
        let mut model = Model::new();
        for t in 0..80 {
            let sm = if t % 20 < 4 { 0.01 } else { 0.9 };
            model.ingest(single_job_frame(t * 500, 1, Reading::Value(sm)));
        }
        let report = model.timeline(0, 24);
        assert_eq!(
            report.note.unwrap().kind,
            PatternKind::PeriodicIdle {
                gpu_count: 1,
                period_secs: 10
            }
        );
        let marked: Vec<_> = report
            .sync_idle
            .iter()
            .enumerate()
            .filter_map(|(i, &idle)| idle.then_some(i))
            .collect();
        assert_eq!(marked, [4, 9, 14, 19]);

        let mut sparse = Model::new();
        for t in [0, 6_000, 12_000] {
            sparse.ingest(single_job_frame(t, 1, Reading::Value(0.0)));
        }
        let report = sparse.timeline(0, 7);
        assert!(report.note.is_none());
        assert_eq!(
            report.sync_idle,
            [true, false, false, true, false, false, true]
        );
    }

    #[test]
    fn reused_pid_does_not_inherit_a_job_average_or_stalls() {
        let mut model = Model::new();
        for t in 0..40 {
            let sm = if t % 10 < 4 { 0.01 } else { 0.90 };
            model.ingest(single_job_frame(t * 1_000, 1, Reading::Value(sm)));
        }
        assert!(model.timeline(0, 40).note.is_some());
        model.ingest(single_job_frame(40_000, 2, Reading::Value(0.20)));
        assert_eq!(model.gpu(0).unwrap().history.sm_active.len(), 41);
        assert_eq!(
            model.job_average_history(0, TimelineMetric::SmActive, 10),
            [Some(0.20)]
        );
        assert!(model.timeline(0, 40).note.is_none());
    }

    #[test]
    fn two_gpu_hardware_faults_drive_the_outlier_marker_and_clear_on_recovery() {
        let (procs, processes) = three_rank_procs();
        let mut model = Model::new();
        for (sec, clock, expected) in [(0, 1_980, false), (10, 1_400, true), (20, 1_980, false)] {
            let mut lagging = base_gpu(1);
            lagging.prof.sm_active = Reading::Value(0.50);
            lagging.clocks.sm_mhz = Reading::Value(clock);
            model.ingest(Snapshot {
                taken_at: at_sec(sec),
                gpus: vec![base_gpu(0), lagging],
                processes: processes.clone(),
                host: HostSample {
                    procs: procs.clone(),
                    ..HostSample::default()
                },
                ..Snapshot::default()
            });
            assert_eq!(model.gpu(1).unwrap().is_outlier, expected);
            assert_eq!(
                model.jobs()[0].stragglers.first().map(|s| s.cause),
                expected.then_some(StragglerCause::ClockDeficit)
            );
        }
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
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 102,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 103,
                gpu_uuid: "GPU-2".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
                ..GpuProcess::default()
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
        let mut resumed = model.latest_snapshot().unwrap().clone();
        resumed.dcgm = DcgmStatus::Connected;
        resumed.taken_at = at_sec(2);
        resumed.gpus = (0..3).map(base_gpu).collect();
        model.ingest(resumed);
        assert!(!model.gpu(2).unwrap().is_outlier);
        assert_eq!(model.gpu(2).unwrap().medians.sm_active, Some(0.85));
        assert_eq!(model.gpu(2).unwrap().history.sm_active.len(), 3);
    }

    #[test]
    fn straggler_pipeline_populates_peer_notes_and_sustained_alert() {
        let mut model = Model::new();
        let (procs, listed) = three_rank_procs();
        let g0 = base_gpu(0);
        let g1 = base_gpu(1);
        let mut g2 = base_gpu(2);
        g2.prof.sm_active = Reading::Value(0.50);
        g2.clocks.sm_mhz = Reading::Value(1400);
        g2.clocks.event_reasons = Reading::Value(reasons::SW_POWER_CAP);

        for sec in 0..=30_u64 {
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
            if sec == 29 {
                assert!(
                    !model.alerts().iter().any(|a| a.text.contains("straggler")),
                    "must not fire straggler alert before 30 seconds"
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

    fn spin_wait_frame(sec: u64) -> Snapshot {
        let mut gpus = vec![base_gpu(0), base_gpu(1)];
        for gpu in &mut gpus {
            gpu.prof = Profiling {
                sm_active: Reading::Value(0.12),
                sm_occupancy: Reading::Value(0.03),
                tensor: Reading::Value(0.0),
                dram: Reading::Value(0.0),
                fp32: Reading::Value(0.0),
                ..Profiling::default()
            };
            gpu.nvlink_tx_bytes_per_s = Reading::Value(0.0);
            gpu.nvlink_rx_bytes_per_s = Reading::Value(0.0);
            gpu.pcie_tx_bytes_per_s = Reading::Value(0.0);
            gpu.pcie_rx_bytes_per_s = Reading::Value(0.0);
        }
        Snapshot {
            taken_at: at_sec(sec),
            dcgm: DcgmStatus::Connected,
            gpus,
            processes: ProcessList::Listed(vec![GpuProcess {
                pid: 500,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 * GIB),
                share: None,
                ..GpuProcess::default()
            }]),
            host: HostSample {
                procs: vec![ProcInfo {
                    pid: 500,
                    ppid: 1,
                    comm: "python".to_owned(),
                    cmdline: Some("python worker.py".to_owned()),
                    ..ProcInfo::default()
                }],
                ..HostSample::default()
            },
            ..Snapshot::default()
        }
    }

    #[test]
    fn spin_wait_pipeline_fires_grouped_and_ungrouped_barrier_alerts() {
        let mut spin_model = Model::new();
        // Healthy time before the first spin and between episodes cannot count.
        for sec in [0, 30, 59, 60, 90, 120, 149, 150, 210] {
            let mut frame = spin_wait_frame(sec);
            if sec == 0 || sec == 90 {
                frame.gpus = vec![base_gpu(0), base_gpu(1)];
            }
            spin_model.ingest(frame);
            let active = spin_model
                .alerts()
                .iter()
                .filter(|a| {
                    a.active
                        && matches!(
                            a.key,
                            AlertKey::JobSpinWait { .. } | AlertKey::GpuSpinWait { .. }
                        )
                })
                .count();
            assert_eq!(
                active,
                if matches!(sec, 60 | 150 | 210) { 2 } else { 0 },
                "t={sec}"
            );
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
    fn shared_gpu_spin_wait_is_not_attributed_to_either_job() {
        let mut spin_model = Model::new();
        spin_model.ingest(spin_wait_frame(0));
        spin_model.ingest(spin_wait_frame(60));
        let mut shared = spin_wait_frame(61);
        let ProcessList::Listed(procs) = &mut shared.processes else {
            unreachable!()
        };
        procs.push(GpuProcess {
            pid: 600,
            ..procs[0].clone()
        });
        spin_model.ingest(shared);
        assert!(
            !spin_model
                .alerts()
                .iter()
                .any(|a| a.active && matches!(a.key, AlertKey::JobSpinWait { .. }))
        );
        assert!(
            spin_model
                .alerts()
                .iter()
                .any(|a| a.active && a.key == AlertKey::GpuSpinWait { gpu: 0 })
        );
        assert!(
            spin_model
                .jobs()
                .iter()
                .all(|job| job.spin_wait_gpus.is_empty())
        );
    }

    #[test]
    fn model_catches_periodic_stalls_and_one_tick_blips() {
        let (procs, listed_3) = three_rank_procs();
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
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 102,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: Some(2),
                used_bytes: Some(20 * GIB),
                share: None,
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 103,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: Some(1),
                used_bytes: Some(20 * GIB),
                share: None,
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 104,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: Some(2),
                used_bytes: Some(20 * GIB),
                share: None,
                ..GpuProcess::default()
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
        for sec in 0..=30_u64 {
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

    fn mig_frame(sec: u64, sm: [f32; 3], profiles: [&str; 3]) -> Snapshot {
        let (procs, mut processes) = three_rank_procs();
        let ProcessList::Listed(list) = &mut processes else {
            unreachable!()
        };
        let mut gpu = base_gpu(0);
        gpu.mig_enabled = true;
        for ((gi, proc), (profile, value)) in (0..).zip(list).zip(profiles.into_iter().zip(sm)) {
            proc.gpu_uuid.clone_from(&gpu.uuid);
            proc.gpu_instance = Some(gi);
            gpu.migs.push(MigSample {
                gpu_instance: gi,
                profile: profile.to_owned(),
                prof: Profiling {
                    sm_active: Reading::Value(value),
                    ..Profiling::default()
                },
                ..MigSample::default()
            });
        }
        Snapshot {
            taken_at: at_sec(sec),
            gpus: vec![gpu],
            processes,
            host: HostSample {
                procs,
                ..HostSample::default()
            },
            ..Snapshot::default()
        }
    }

    #[test]
    fn mig_stragglers_have_independent_timers_and_alerts_per_rank() {
        let profiles = ["1g.10gb", "2g.20gb", "3g.40gb"];
        let mut model = Model::new();
        for sec in 0..34 {
            let sm = if sec < 16 {
                [0.0, 0.9, 0.9]
            } else {
                [0.9, 0.0, 0.9]
            };
            model.ingest(mig_frame(sec, sm, profiles));
        }
        assert!(model.alerts().is_empty(), "{:?}", model.alerts());
        for sec in 34..74 {
            model.ingest(mig_frame(sec, [0.0, 0.0, 0.9], profiles));
        }
        for rank in [0, 1] {
            assert!(
                model
                    .alerts()
                    .iter()
                    .any(|a| a.active && a.long_text.contains(&format!("rank {rank}")))
            );
        }
    }

    #[test]
    fn mig_imbalance_requires_known_matching_profile_widths() {
        for (profiles, expected) in [
            (["1c.1g.10gb", "2c.2g.20gb", "3c.3g.40gb"], false),
            ([""; 3], false),
            (["1c.2g.20gb", "MIG 2g.20gb", "2g.20gb"], true),
        ] {
            let mut model = Model::new();
            model.ingest(mig_frame(0, [0.2, 0.9, 0.9], profiles));
            assert_eq!(model.gpu(0).unwrap().is_outlier, expected, "{profiles:?}");
        }
    }

    #[test]
    fn sustained_alerts_require_thirty_seconds_across_polling_intervals() {
        let (procs, listed) = three_rank_procs();
        let mut gpus: Vec<_> = (0..3).map(base_gpu).collect();
        gpus[2].prof.sm_active = Reading::Value(0.0);
        gpus[2].prof.tensor = Reading::Value(0.0);

        for step_ms in [500, 1_000, 2_000, 29_000, 30_000, 45_000, 60_000] {
            let mut model = Model::new();
            for i in 0..=30_000_u64.div_ceil(step_ms) + 1 {
                let ms = i * step_ms;
                model.ingest(Snapshot {
                    taken_at: at_sec(0) + Duration::from_millis(ms),
                    dcgm: DcgmStatus::Connected,
                    gpus: gpus.clone(),
                    processes: listed.clone(),
                    host: HostSample {
                        procs: procs.clone(),
                        ..HostSample::default()
                    },
                    ..Snapshot::default()
                });
                let active = model
                    .alerts()
                    .iter()
                    .any(|a| a.active && matches!(a.key, AlertKey::JobStraggler { gpu: 2, .. }));
                assert_eq!(
                    active,
                    ms >= 30_000,
                    "{ms} ms elapsed, {step_ms} ms interval"
                );
            }
        }
    }

    #[test]
    fn cross_job_reset_transient_spin_gate_and_idle_burst_avoid_false_alerts() {
        let mk_job = |root: u32| -> (Vec<ProcInfo>, ProcessList) {
            let mut hp = vec![ProcInfo {
                pid: root,
                ppid: 1,
                comm: "torchrun".to_owned(),
                cmdline: Some("torchrun job.py".to_owned()),
                ..ProcInfo::default()
            }];
            let mut gp = Vec::new();
            for r in 0..4_u32 {
                hp.push(ProcInfo {
                    pid: root + 1 + r,
                    ppid: root,
                    comm: "python".to_owned(),
                    local_rank: Some(r),
                    ..ProcInfo::default()
                });
                gp.push(GpuProcess {
                    pid: root + 1 + r,
                    gpu_uuid: format!("GPU-{r}"),
                    gpu_instance: None,
                    used_bytes: Some(20 * GIB),
                    share: None,
                    ..Default::default()
                });
            }
            (hp, ProcessList::Listed(gp))
        };

        // 1. Prior exited job's 26 straggler ticks must not fire on Tick 1 of a new job (S29).
        let mut bleed = Model::new();
        let (hp_a, gp_a) = mk_job(7000);
        for t in 0..29_u64 {
            let mut gpus: Vec<_> = (0..4).map(base_gpu).collect();
            if t >= 3 {
                gpus[2].prof.sm_active = Reading::Value(0.45);
            }
            bleed.ingest(Snapshot {
                taken_at: at_sec(t),
                dcgm: DcgmStatus::Connected,
                hostname: "n".to_owned(),
                gpus,
                processes: gp_a.clone(),
                host: HostSample {
                    procs: hp_a.clone(),
                    ..HostSample::default()
                },
            });
        }
        let (hp_b, gp_b) = mk_job(8000);
        let mut gpus_b: Vec<_> = (0..4).map(base_gpu).collect();
        gpus_b[2].prof.sm_active = Reading::Value(0.02);
        bleed.ingest(Snapshot {
            taken_at: at_sec(31),
            dcgm: DcgmStatus::Connected,
            hostname: "n".to_owned(),
            gpus: gpus_b,
            processes: gp_b,
            host: HostSample {
                procs: hp_b,
                ..HostSample::default()
            },
        });
        assert!(
            !bleed
                .alerts()
                .iter()
                .any(|a| matches!(a.key, AlertKey::JobStraggler { root_pid: 8000, .. }))
        );

        // 2. Mostly-idle 0%-SM job where 1 rank runs a brief 1-tick burst must not fire RankStalled (LIVE_D).
        let mut idle_burst = Model::new();
        let (hp_i, gp_i) = mk_job(9000);
        for t in 0..38_u64 {
            let mut gpus: Vec<_> = (0..4).map(base_gpu).collect();
            for (idx, g) in gpus.iter_mut().enumerate() {
                let sm = if idx == 2 && t == 15 { 0.42 } else { 0.0 };
                g.prof.sm_active = Reading::Value(sm);
                g.prof.tensor = Reading::Value(0.0);
                g.prof.dram = Reading::Value(0.0);
                g.gpu_util = Reading::Value(sm);
            }
            idle_burst.ingest(Snapshot {
                taken_at: at_sec(t),
                dcgm: DcgmStatus::Connected,
                hostname: "n".to_owned(),
                gpus,
                processes: gp_i.clone(),
                host: HostSample {
                    procs: hp_i.clone(),
                    ..HostSample::default()
                },
            });
        }
        assert!(idle_burst.jobs()[0].stragglers.is_empty());
    }

    #[test]
    fn repeated_barrier_episodes_mixed_mig_profiles_and_ring_nvlink_storms_are_covered() {
        let mut procs = vec![ProcInfo {
            pid: 300,
            ppid: 1,
            comm: "torchrun".into(),
            cmdline: Some("torchrun grpo.py".into()),
            ..ProcInfo::default()
        }];
        for r in 0..4_u32 {
            procs.push(ProcInfo {
                pid: 301 + r,
                ppid: 300,
                comm: "python".into(),
                local_rank: Some(r),
                ..ProcInfo::default()
            });
        }
        let listed = ProcessList::Listed(
            (0..4_u32)
                .map(|r| GpuProcess {
                    pid: 301 + r,
                    gpu_uuid: format!("GPU-{r}"),
                    gpu_instance: None,
                    used_bytes: Some(20 * GIB),
                    share: None,
                    ..Default::default()
                })
                .collect(),
        );
        // 1. Colocated phase-switch barrier pacer (2s spin-wait on peers 0..3 while GPU 3 paces at 35%).
        let mut pacer_m = Model::new();
        for t in 0..30_u64 {
            let mut gpus: Vec<_> = (0..4).map(base_gpu).collect();
            if (t % 8) < 2 {
                for g in gpus.iter_mut().take(3) {
                    g.prof = Profiling {
                        sm_active: Reading::Value(0.12),
                        sm_occupancy: Reading::Value(0.03),
                        tensor: Reading::Value(0.0),
                        dram: Reading::Value(0.0),
                        ..Profiling::default()
                    };
                    g.nvlink_tx_bytes_per_s = Reading::Value(0.0);
                    g.nvlink_rx_bytes_per_s = Reading::Value(0.0);
                    g.pcie_tx_bytes_per_s = Reading::Value(0.0);
                    g.pcie_rx_bytes_per_s = Reading::Value(0.0);
                }
                gpus[3].prof.sm_active = Reading::Value(0.35);
            }
            pacer_m.ingest(Snapshot {
                taken_at: at_sec(t),
                dcgm: DcgmStatus::Connected,
                hostname: "n".into(),
                gpus,
                processes: listed.clone(),
                host: HostSample {
                    procs: procs.clone(),
                    ..HostSample::default()
                },
            });
        }
        assert_eq!(
            pacer_m.jobs()[0].stragglers[0].cause,
            StragglerCause::BusyWhilePeersWait
        );

        // 2. Upstream NVLink CRC storm on GPU 1 upgrades starving peer GPU 2 to LinkDegraded.
        let mut ring_m = Model::new();
        for t in 0..15_u64 {
            let mut gpus: Vec<_> = (0..4).map(base_gpu).collect();
            gpus[1].links[0].flit_crc_errors = Reading::Value(t * 200);
            gpus[1].prof.sm_active = Reading::Value(0.83);
            gpus[2].prof.sm_active = Reading::Value(0.50);
            ring_m.ingest(Snapshot {
                taken_at: at_sec(t),
                dcgm: DcgmStatus::Connected,
                hostname: "n".into(),
                gpus,
                processes: listed.clone(),
                host: HostSample {
                    procs: procs.clone(),
                    ..HostSample::default()
                },
            });
        }
        assert_eq!(
            ring_m.jobs()[0].stragglers[0].cause,
            StragglerCause::LinkDegraded
        );
    }
}
