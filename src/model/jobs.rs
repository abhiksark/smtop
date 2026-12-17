// src/model/jobs.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Process-tree job grouping, selected-`GPU` following, and within-job outliers.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

use crate::model::ring::{median_f32, median_f64};
use crate::snapshot::{GpuSample, ProcInfo, ProcessList};

/// Minimum number of `GPU`s for the median-only outlier check.
pub const OUTLIER_MIN_GPUS: usize = 3;

/// `SM` active median deviation threshold (`12` percentage points) for marking an outlier (`◆`).
pub const OUTLIER_THRESHOLD: f32 = 0.12;

const STOP_NAMES: &[&str] = &[
    "init",
    "systemd",
    "sh",
    "bash",
    "zsh",
    "fish",
    "dash",
    "ksh",
    "csh",
    "tcsh",
    "sshd",
    "tmux",
    "tmux: server",
    "screen",
    "containerd-shim",
    "containerd-shim-runc-v2",
    "conmon",
    "dockerd",
    "slurmstepd",
    "srun",
    "enroot",
    "apptainer",
    "singularity",
];

const LAUNCHER_VALUE_FLAGS: &[&str] = &[
    "--nproc",
    "--nproc_per_node",
    "--nproc-per-node",
    "--nnodes",
    "--node_rank",
    "--node-rank",
    "--master_addr",
    "--master-addr",
    "--master_port",
    "--master-port",
    "--rdzv_id",
    "--rdzv-id",
    "--rdzv_backend",
    "--rdzv-backend",
    "--rdzv_endpoint",
    "--rdzv-endpoint",
    "--max_restarts",
    "--max-restarts",
    "--log_dir",
    "--log-dir",
    "--num_gpus",
    "--num_nodes",
    "--num_processes",
    "--num-processes",
    "--num_machines",
    "--num-machines",
    "--hostfile",
    "--config_file",
    "--config-file",
    "-p",
];

/// Aggregated non-`GPU` descendant processes (such as dataloader workers) under a job root.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorkerSummary {
    /// Number of non-`GPU` descendant processes.
    pub count: usize,
    /// Summed `CPU` usage in logical cores (`1.0` = one core busy).
    pub cpu_cores: f32,
    /// Summed resident memory (`RSS`) in bytes.
    pub rss_bytes: u64,
}

/// One `GPU` (or `MIG` slice) allocation held by a [`JobRank`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankGpuUsage {
    /// `DCGM` `GPU` index.
    pub gpu_index: u32,
    /// `MIG` instance id, when running on a slice.
    pub gpu_instance: Option<u32>,
    /// `GPU` framebuffer memory used in bytes, when reported by `NVML`.
    pub used_bytes: Option<u64>,
    /// Driver per-process `GPU` utilization share (`0.0..=1.0`), when reported.
    pub share: Option<f32>,
    /// Driver per-process `NVENC` utilization share (`0.0..=1.0`), when reported.
    pub enc_share: Option<f32>,
    /// Driver per-process `NVDEC` utilization share (`0.0..=1.0`), when reported.
    pub dec_share: Option<f32>,
}

/// One `GPU`-holding process belonging to a [`Job`].
#[derive(Clone, Debug, PartialEq)]
pub struct JobRank {
    /// Process identifier.
    pub pid: u32,
    /// Host `/proc` metadata, or `None` when unreadable or exited.
    pub proc_info: Option<ProcInfo>,
    /// `LOCAL_RANK` from the environment, when readable.
    pub local_rank: Option<u32>,
    /// Sorted unique `GPU` indices held by this process.
    pub gpus: Vec<u32>,
    /// Detailed per-`GPU` / per-slice memory and share entries.
    pub usages: Vec<RankGpuUsage>,
    /// Summed `GPU` memory used across `usages` in bytes.
    pub gpu_mem_bytes: u64,
    /// Mean driver `GPU` utilization share across `usages`, when available.
    pub mean_share: Option<f32>,
    /// Mean driver `NVENC` utilization share across `usages`, when available.
    pub mean_enc_share: Option<f32>,
    /// Mean driver `NVDEC` utilization share across `usages`, when available.
    pub mean_dec_share: Option<f32>,
}

/// A grouped workload consisting of a root process, its `GPU`-holding ranks, and worker summary.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    /// Process identifier of the job root.
    pub root_pid: u32,
    /// Host `/proc` metadata for the root process, when available.
    pub root_proc: Option<ProcInfo>,
    /// Whether `root_pid` itself holds a `GPU`.
    pub root_holds_gpu: bool,
    /// Owner user name (from root or first readable rank).
    pub user: Option<String>,
    /// Short container identifier (from root or first readable rank).
    pub container: Option<String>,
    /// Shortened command name without rank count (for example `"torchrun train.py"`).
    pub name: String,
    /// Display label including `" · N ranks"` when `ranks.len() > 1`.
    pub label: String,
    /// Sorted unique `GPU` indices used by any rank in this job.
    pub gpus: Vec<u32>,
    /// Total `GPU` memory held across all ranks in bytes.
    pub gpu_mem_bytes: u64,
    /// Ordered `GPU`-holding processes in this job.
    pub ranks: Vec<JobRank>,
    /// Non-`GPU` descendant worker summary.
    pub workers: WorkerSummary,
    /// Sorted `GPU` indices within this job marked as `SM` active outliers (`◆`).
    pub outlier_gpus: Vec<u32>,
    /// Attributed straggler `GPU`s within this job, ordered by `GPU` index.
    pub stragglers: Vec<JobStraggler>,
    /// Sorted `GPU` indices within this job currently in `spin-wait`.
    pub spin_wait_gpus: Vec<u32>,
}

/// Root cause attributed to a within-job straggler `GPU`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StragglerCause {
    /// Thermal or hardware slowdown is cutting `SM` clocks relative to job peers.
    ThermalThrottle,
    /// Software power limit is cutting `SM` clocks relative to job peers.
    PowerCap,
    /// `SM` clock is at least 15% below the job's peer median without a throttle flag.
    ClockDeficit,
    /// Rising `NVLink` errors on this `GPU` coincide with lagging throughput.
    LinkDegraded,
    /// `GPU` is nearly idle (`< 5%`) while its job peers are active or spin-waiting (`host/CPU` stall).
    RankStalled,
    /// `GPU` stays busy (`> median + 15%`) while a majority of its job peers wait.
    BusyWhilePeersWait,
    /// `SM` activity lags job peers by more than 12 percentage points without hardware throttling.
    LoadImbalance,
    /// `PCIe` link width/generation downgrade or rising replays coincide with lagging throughput.
    PcieDegraded,
}

impl StragglerCause {
    /// Short human-readable cause label for `Jobs` and `Alerts` summaries.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::ThermalThrottle => "thermal throttle",
            Self::PowerCap => "power cap",
            Self::ClockDeficit => "clock deficit",
            Self::LinkDegraded => "NVLink errors",
            Self::PcieDegraded => "PCIe degraded",
            Self::RankStalled => "rank stalled",
            Self::BusyWhilePeersWait => "busy while peers wait",
            Self::LoadImbalance => "load skew",
        }
    }

    /// Ordering key (`0` = most urgent) used when summarizing multi-straggler jobs.
    #[must_use]
    pub const fn severity_rank(self) -> u8 {
        match self {
            Self::RankStalled => 0,
            Self::LinkDegraded | Self::PcieDegraded => 1,
            Self::ThermalThrottle => 2,
            Self::PowerCap => 3,
            Self::ClockDeficit => 4,
            Self::BusyWhilePeersWait => 5,
            Self::LoadImbalance => 6,
        }
    }
}

/// Diagnostic record for one straggler `GPU` within a multi-`GPU` [`Job`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobStraggler {
    /// `DCGM` `GPU` index of the straggler.
    pub gpu_index: u32,
    /// Local rank index on this `GPU`, if uniquely mapped.
    pub local_rank: Option<u32>,
    /// Attributed primary cause.
    pub cause: StragglerCause,
    /// This `GPU`'s 10-second median `SM` active percentage (`0..=100`).
    pub gpu_sm_pct: u32,
    /// Job peer median `SM` active percentage (`0..=100`).
    pub peer_sm_pct: u32,
    /// Optional `(gpu_mhz, peer_mhz)` when clock deficit (`>= 10%`) contributes.
    pub clock_mhz: Option<(u32, u32)>,
}

impl JobStraggler {
    /// Formats a concise detail clause such as `"power cap 1410/1980 MHz, SM 52% vs 87%"`.
    #[must_use]
    pub fn summary_clause(&self) -> String {
        let cause = match (self.cause, self.clock_mhz) {
            (
                StragglerCause::ThermalThrottle
                | StragglerCause::PowerCap
                | StragglerCause::ClockDeficit,
                Some((g_mhz, p_mhz)),
            ) => format!("{} {g_mhz}/{p_mhz} MHz", self.cause.short_label()),
            _ => self.cause.short_label().to_owned(),
        };
        format!("{cause}, SM {}% vs {}%", self.gpu_sm_pct, self.peer_sm_pct)
    }
}

/// Active clock-throttle state on one `GPU` for within-job straggler attribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PeerThrottle {
    /// No active power-cap or thermal/hardware slowdown.
    #[default]
    None,
    /// Software power limit is cutting clocks.
    PowerCap,
    /// Thermal or hardware slowdown is cutting clocks.
    ThermalOrHw,
}

/// Role of a `GPU` during repeated collective barrier episodes over the last minute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BarrierRole {
    /// No repeated barrier stall or pacing divergence observed.
    #[default]
    None,
    /// `GPU` repeatedly stalled (`< 10%` `SM`) while peers spin-waited on `>= 15%` of ticks.
    Staller,
    /// `GPU` repeatedly stretched (`>= 20%` `SM`) while a majority of peers spin-waited on `>= 15%` of ticks.
    Pacer,
}

/// Per-`GPU` peer comparison inputs fed into [`analyze_job_stragglers`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuPeerSignal {
    /// 10-second median `SM` active ratio (`0.0..=1.0`).
    pub sm_active: Option<f32>,
    /// 10-second median `SM` clock in megahertz.
    pub sm_clock_mhz: Option<u32>,
    /// Active clock-throttle classification.
    pub throttle: PeerThrottle,
    /// Whether any `NVLink` lane has rising error counters over the last minute.
    pub has_link_errors: bool,
    /// Severity-weighted `NVLink` errors per minute (`replays + 4 * (recoveries + CRC)`).
    pub nvlink_error_score: u64,
    /// Whether this `GPU`'s current 10-second hint is [`SpinWait`](crate::model::HintKind::SpinWait).
    pub spin_waiting: bool,
    /// Negotiated `PCIe` unidirectional bandwidth score in `MB/s` (or relative link score).
    pub pcie_link_score: Option<u32>,
    /// Rising `PCIe` replay rate/delta observed over the last minute.
    pub pcie_replay_delta: u64,
    /// Fraction (`0.0..=1.0`) of recent samples spent non-spinning with `SM` active `< 5%`.
    pub idle_fraction_30s: Option<f32>,
    /// Mean `SM` active ratio (`0.0..=1.0`) over the duty-cycle window.
    pub mean_sm_30s: Option<f32>,
    /// Repeated collective barrier stall/pacing role over the duty-cycle window.
    pub barrier_role: BarrierRole,
}

const SHELL_NAMES: &[&str] = &["sh", "bash", "zsh", "fish", "dash", "ksh", "csh", "tcsh"];

const SPAWNER_NAMES: &[&str] = &[
    "slurmstepd",
    "srun",
    "enroot",
    "apptainer",
    "singularity",
    "containerd-shim",
    "containerd-shim-runc-v2",
    "conmon",
];

fn basename(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    trimmed.rsplit('/').next().unwrap_or(trimmed)
}

fn matches_stop_name(raw: &str) -> bool {
    let clean = raw.trim();
    if STOP_NAMES.contains(&clean) {
        return true;
    }
    let no_dash = clean.trim_start_matches('-');
    STOP_NAMES.contains(&no_dash)
}

/// Checks whether `proc_info` matches the ancestor-walk stop list (`init`, `systemd`,
/// shells, `sshd`, `tmux`, `screen`, or container shims).
#[must_use]
pub fn is_stop_process(proc_info: &ProcInfo) -> bool {
    if proc_info.pid <= 1 || matches_stop_name(&proc_info.comm) {
        return true;
    }
    if let Some(cmdline) = &proc_info.cmdline {
        let trimmed = cmdline.trim();
        if trimmed.starts_with("tmux: server") {
            return true;
        }
        if let Some(arg0) = trimmed.split([' ', '\t', '\0']).find(|tok| !tok.is_empty()) {
            let base = basename(arg0).trim_end_matches(':');
            if matches_stop_name(base) {
                return true;
            }
        }
    }
    false
}

fn proc_prog_name(proc_info: &ProcInfo) -> &str {
    if let Some(cmdline) = &proc_info.cmdline
        && let Some(arg0) = cmdline
            .trim()
            .split([' ', '\t', '\0'])
            .find(|tok| !tok.is_empty())
    {
        return basename(arg0).trim_end_matches(':').trim_start_matches('-');
    }
    proc_info.comm.trim().trim_start_matches('-')
}

fn is_shell_wrapper(proc_info: &ProcInfo) -> bool {
    let comm = proc_info.comm.trim().trim_start_matches('-');
    SHELL_NAMES.contains(&comm) || SHELL_NAMES.contains(&proc_prog_name(proc_info))
}

fn is_spawner_process(proc_info: &ProcInfo) -> bool {
    let comm = proc_info.comm.trim();
    SPAWNER_NAMES.contains(&comm) || SPAWNER_NAMES.contains(&proc_prog_name(proc_info))
}

fn has_launcher_ancestor(proc_info: &ProcInfo, proc_by_pid: &HashMap<u32, &ProcInfo>) -> bool {
    let mut cur = proc_info.ppid;
    for _ in 0..6 {
        if cur <= 1 {
            return false;
        }
        let Some(&anc) = proc_by_pid.get(&cur) else {
            return false;
        };
        if is_launcher_process(anc) {
            return true;
        }
        if is_stop_process(anc) && !is_shell_wrapper(anc) {
            return false;
        }
        cur = anc.ppid;
    }
    false
}

/// Groups `GPU`-holding processes into [`Job`]s using the `HostSample.procs` tree.
#[must_use]
pub fn group_jobs(
    gpus: &[GpuSample],
    processes: &ProcessList,
    host_procs: &[ProcInfo],
) -> Vec<Job> {
    let ProcessList::Listed(gpu_procs) = processes else {
        return Vec::new();
    };

    let mut usages_by_pid = collect_usages(gpus, gpu_procs);
    if usages_by_pid.is_empty() {
        return Vec::new();
    }

    let gpu_pids: HashSet<u32> = usages_by_pid.keys().copied().collect();
    let proc_by_pid: HashMap<u32, &ProcInfo> = host_procs.iter().map(|p| (p.pid, p)).collect();
    let mut children_by_ppid: HashMap<u32, Vec<u32>> = HashMap::new();
    for p in host_procs {
        children_by_ppid.entry(p.ppid).or_default().push(p.pid);
    }

    let members_by_root = partition_by_root(&gpu_pids, &proc_by_pid, &usages_by_pid);
    let all_roots: HashSet<u32> = members_by_root.keys().copied().collect();
    let mut jobs = Vec::with_capacity(members_by_root.len());

    for (root_pid, member_pids) in members_by_root {
        let workers = summarize_workers(
            root_pid,
            &member_pids,
            &children_by_ppid,
            &proc_by_pid,
            &gpu_pids,
            &all_roots,
        );
        jobs.push(build_job(
            root_pid,
            &member_pids,
            &mut usages_by_pid,
            &proc_by_pid,
            &gpu_pids,
            workers,
        ));
    }

    jobs.sort_by_key(|j| (j.gpus.first().copied().unwrap_or(u32::MAX), j.root_pid));
    jobs
}

fn collect_usages(
    gpus: &[GpuSample],
    gpu_procs: &[crate::snapshot::GpuProcess],
) -> HashMap<u32, Vec<RankGpuUsage>> {
    let uuid_to_index: HashMap<&str, u32> = gpus
        .iter()
        .filter(|g| !g.uuid.is_empty())
        .map(|g| (g.uuid.as_str(), g.index))
        .collect();

    let mut usages_by_pid: HashMap<u32, Vec<RankGpuUsage>> = HashMap::new();
    for gp in gpu_procs {
        if gp.gpu_uuid.is_empty() {
            continue;
        }
        let Some(&gpu_index) = uuid_to_index.get(gp.gpu_uuid.as_str()) else {
            continue;
        };
        usages_by_pid.entry(gp.pid).or_default().push(RankGpuUsage {
            gpu_index,
            gpu_instance: gp.gpu_instance,
            used_bytes: gp.used_bytes,
            share: gp.share,
            enc_share: gp.enc_share,
            dec_share: gp.dec_share,
        });
    }
    usages_by_pid
}

fn partition_by_root(
    gpu_pids: &HashSet<u32>,
    proc_by_pid: &HashMap<u32, &ProcInfo>,
    usages_by_pid: &HashMap<u32, Vec<RankGpuUsage>>,
) -> HashMap<u32, Vec<u32>> {
    let mut chains: HashMap<u32, Vec<u32>> = HashMap::with_capacity(gpu_pids.len());
    let mut descendant_counts: HashMap<u32, usize> = HashMap::new();
    let mut sorted_gpu_pids: Vec<u32> = gpu_pids.iter().copied().collect();
    sorted_gpu_pids.sort_unstable();

    for &gpid in &sorted_gpu_pids {
        let mut chain = vec![gpid];
        let mut visited = HashSet::from([gpid]);
        let mut cur_parent = proc_by_pid.get(&gpid).map_or(0, |p| p.ppid);
        while cur_parent > 1 {
            if !visited.insert(cur_parent) {
                break;
            }
            let Some(&parent) = proc_by_pid.get(&cur_parent) else {
                break;
            };
            if is_stop_process(parent)
                && !(is_shell_wrapper(parent) && has_launcher_ancestor(parent, proc_by_pid))
            {
                break;
            }
            chain.push(cur_parent);
            cur_parent = parent.ppid;
        }
        for &anc in &chain {
            *descendant_counts.entry(anc).or_insert(0) += 1;
        }
        chains.insert(gpid, chain);
    }

    let qualifies = |pid: u32| -> bool {
        gpu_pids.contains(&pid)
            || descendant_counts.get(&pid).copied().unwrap_or(0) >= 2
            || proc_by_pid
                .get(&pid)
                .copied()
                .is_some_and(is_launcher_process)
    };

    let mut members_by_root: HashMap<u32, Vec<u32>> = HashMap::new();
    for &gpid in &sorted_gpu_pids {
        let chain = &chains[&gpid];
        let mut chosen = chain
            .iter()
            .rev()
            .copied()
            .find(|&cand| qualifies(cand))
            .unwrap_or(gpid);

        if chosen != gpid
            && let Some(other_chain) = chains.get(&chosen)
            && other_chain.contains(&gpid)
        {
            chosen = chain
                .iter()
                .copied()
                .filter(|p| other_chain.contains(p) && qualifies(*p))
                .min()
                .unwrap_or(chosen);
        }

        members_by_root.entry(chosen).or_default().push(gpid);
    }
    merge_cohort_singletons(&mut members_by_root, &chains, usages_by_pid, proc_by_pid);
    members_by_root
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CohortKey {
    Spawner(u32, String),
    Container(String, Option<u32>, String),
}

fn find_spawner_ancestor(top_pid: u32, proc_by_pid: &HashMap<u32, &ProcInfo>) -> Option<u32> {
    let mut cur = proc_by_pid.get(&top_pid).map_or(0, |p| p.ppid);
    let mut found = None;
    for _ in 0..5 {
        if cur <= 1 {
            break;
        }
        let Some(&anc) = proc_by_pid.get(&cur) else {
            break;
        };
        if anc.comm.trim() == "slurmstepd" || proc_prog_name(anc) == "slurmstepd" {
            return Some(cur);
        }
        if is_spawner_process(anc) {
            found = Some(cur);
            cur = anc.ppid;
            continue;
        }
        if is_shell_wrapper(anc) || anc.comm.trim() == "slurm_script" {
            cur = anc.ppid;
            continue;
        }
        break;
    }
    found
}

fn has_distributed_rank_hint(pinfo: &ProcInfo) -> bool {
    if pinfo.local_rank.is_some() {
        return true;
    }
    let Some(cmd) = pinfo.cmdline.as_deref() else {
        return false;
    };
    [
        "--local-rank",
        "--local_rank",
        "--node-rank",
        "--node_rank",
        "--rank=",
        "--rank ",
        "--world-size",
        "--world_size",
    ]
    .iter()
    .any(|flag| cmd.contains(flag))
}

fn merge_cohort_singletons(
    members_by_root: &mut HashMap<u32, Vec<u32>>,
    chains: &HashMap<u32, Vec<u32>>,
    usages_by_pid: &HashMap<u32, Vec<RankGpuUsage>>,
    proc_by_pid: &HashMap<u32, &ProcInfo>,
) {
    let mut cohorts: HashMap<CohortKey, Vec<u32>> = HashMap::new();
    let mut singleton_roots: Vec<u32> = members_by_root
        .iter()
        .filter_map(|(&root, members)| (members.len() == 1 && members[0] == root).then_some(root))
        .collect();
    singleton_roots.sort_unstable();

    for pid in singleton_roots {
        if let Some(&pinfo) = proc_by_pid.get(&pid) {
            let cmd_sig = shorten_job_name(Some(pinfo), pid);
            let top = chains
                .get(&pid)
                .and_then(|c| c.last().copied())
                .unwrap_or(pid);
            let key = if let Some(spawner_pid) = find_spawner_ancestor(top, proc_by_pid) {
                if has_distributed_rank_hint(pinfo) {
                    Some(CohortKey::Spawner(spawner_pid, cmd_sig))
                } else if pinfo.ppid == spawner_pid {
                    let exact_cmd = pinfo
                        .cmdline
                        .as_deref()
                        .unwrap_or(&pinfo.comm)
                        .trim()
                        .to_owned();
                    Some(CohortKey::Spawner(spawner_pid, exact_cmd))
                } else {
                    None
                }
            } else if pinfo.local_rank.is_some() {
                pinfo
                    .container
                    .as_ref()
                    .filter(|c| !c.is_empty())
                    .map(|cid| CohortKey::Container(cid.clone(), pinfo.uid, cmd_sig))
            } else {
                None
            };
            if let Some(k) = key {
                cohorts.entry(k).or_default().push(pid);
            }
        }
    }

    // A scheduler can spawn several jobs. Each cohort owns its lowest member PID.
    for group in cohorts.into_values() {
        if group.len() < 2 || !occupies_disjoint_targets(&group, usages_by_pid) {
            continue;
        }
        for pid in &group[1..] {
            members_by_root.remove(pid);
        }
        members_by_root.insert(group[0], group);
    }
}

fn occupies_disjoint_targets(
    pids: &[u32],
    usages_by_pid: &HashMap<u32, Vec<RankGpuUsage>>,
) -> bool {
    let mut seen = HashSet::new();
    for &pid in pids {
        let Some(usages) = usages_by_pid.get(&pid) else {
            return false;
        };
        if usages.is_empty() {
            return false;
        }
        for u in usages {
            if !seen.insert((u.gpu_index, u.gpu_instance)) {
                return false;
            }
        }
    }
    true
}

fn mean_option_f32(values: impl Iterator<Item = Option<f32>>) -> Option<f32> {
    let mut sum = 0.0_f32;
    let mut count = 0.0_f32;
    for value in values.flatten() {
        sum += value;
        count += 1.0;
    }
    (count > 0.0).then(|| sum / count)
}

fn build_job(
    root_pid: u32,
    member_pids: &[u32],
    usages_by_pid: &mut HashMap<u32, Vec<RankGpuUsage>>,
    proc_by_pid: &HashMap<u32, &ProcInfo>,
    gpu_pids: &HashSet<u32>,
    workers: WorkerSummary,
) -> Job {
    let mut ranks = Vec::with_capacity(member_pids.len());
    let mut job_gpus = Vec::new();
    let mut job_mem: u64 = 0;

    for &pid in member_pids {
        let mut usages = usages_by_pid.remove(&pid).unwrap_or_default();
        usages.sort_by_key(|u| (u.gpu_index, u.gpu_instance));

        let mut rank_gpus: Vec<u32> = usages.iter().map(|u| u.gpu_index).collect();
        rank_gpus.dedup();
        job_gpus.extend(rank_gpus.iter().copied());

        let gpu_mem_bytes = usages
            .iter()
            .fold(0u64, |acc, u| acc.saturating_add(u.used_bytes.unwrap_or(0)));
        job_mem = job_mem.saturating_add(gpu_mem_bytes);

        let mean_share = mean_option_f32(usages.iter().map(|u| u.share));
        let mean_enc_share = mean_option_f32(usages.iter().map(|u| u.enc_share));
        let mean_dec_share = mean_option_f32(usages.iter().map(|u| u.dec_share));
        let proc_info = proc_by_pid.get(&pid).copied().cloned();
        let local_rank = proc_info.as_ref().and_then(|p| p.local_rank);

        ranks.push(JobRank {
            pid,
            proc_info,
            local_rank,
            gpus: rank_gpus,
            usages,
            gpu_mem_bytes,
            mean_share,
            mean_enc_share,
            mean_dec_share,
        });
    }

    ranks.sort_by_key(|r| {
        (
            r.local_rank.is_none(),
            r.local_rank,
            r.gpus.first().copied().unwrap_or(u32::MAX),
            r.pid,
        )
    });

    job_gpus.sort_unstable();
    job_gpus.dedup();

    let root_proc = proc_by_pid.get(&root_pid).copied().cloned();
    let root_holds_gpu = gpu_pids.contains(&root_pid);
    let user = root_proc.as_ref().and_then(|p| p.user.clone()).or_else(|| {
        ranks
            .iter()
            .find_map(|r| r.proc_info.as_ref().and_then(|p| p.user.clone()))
    });
    let container = root_proc
        .as_ref()
        .and_then(|p| p.container.clone())
        .or_else(|| {
            ranks
                .iter()
                .find_map(|r| r.proc_info.as_ref().and_then(|p| p.container.clone()))
        });

    let name = shorten_job_name(root_proc.as_ref(), root_pid);
    let label = if ranks.len() > 1 {
        format!("{name} \u{b7} {} ranks", ranks.len())
    } else {
        name.clone()
    };

    Job {
        root_pid,
        root_proc,
        root_holds_gpu,
        user,
        container,
        name,
        label,
        gpus: job_gpus,
        gpu_mem_bytes: job_mem,
        ranks,
        workers,
        outlier_gpus: Vec::new(),
        stragglers: Vec::new(),
        spin_wait_gpus: Vec::new(),
    }
}

fn summarize_workers(
    root_pid: u32,
    member_pids: &[u32],
    children_by_ppid: &HashMap<u32, Vec<u32>>,
    proc_by_pid: &HashMap<u32, &ProcInfo>,
    gpu_pids: &HashSet<u32>,
    all_roots: &HashSet<u32>,
) -> WorkerSummary {
    let mut summary = WorkerSummary::default();
    let mut visited = HashSet::from([root_pid]);
    let mut queue = VecDeque::from([root_pid]);
    for &mpid in member_pids {
        if visited.insert(mpid) {
            queue.push_back(mpid);
        }
    }

    while let Some(curr) = queue.pop_front() {
        let Some(children) = children_by_ppid.get(&curr) else {
            continue;
        };
        for &child in children {
            if !visited.insert(child) || all_roots.contains(&child) {
                continue;
            }
            let Some(&child_proc) = proc_by_pid.get(&child) else {
                continue;
            };
            if is_stop_process(child_proc) && !is_shell_wrapper(child_proc) {
                continue;
            }
            queue.push_back(child);
            if !gpu_pids.contains(&child) {
                summary.count += 1;
                summary.cpu_cores += child_proc.cpu_cores;
                summary.rss_bytes = summary
                    .rss_bytes
                    .saturating_add(child_proc.rss_bytes.unwrap_or(0));
            }
        }
    }

    summary
}

fn is_python_interpreter(prog: &str) -> bool {
    prog == "python" || prog == "python3" || prog.starts_with("python3.")
}

fn is_known_launcher(name: &str) -> bool {
    matches!(
        name,
        "torchrun"
            | "vllm"
            | "deepspeed"
            | "accelerate"
            | "tritonserver"
            | "sglang"
            | "pytest"
            | "mpirun"
            | "mpiexec"
            | "orterun"
    )
}

enum ParsedProg<'a> {
    Launcher(&'a str, &'a [&'a str]),
    PythonModule(&'a str, &'a str),
    Other(&'a str, &'a [&'a str]),
}

fn split_cmdline_tokens(cmdline: Option<&str>) -> Vec<&str> {
    cmdline
        .map(|s| {
            s.split([' ', '\t', '\0'])
                .filter(|tok| !tok.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

fn parse_prog<'a>(tokens: &'a [&'a str]) -> ParsedProg<'a> {
    let prog = basename(tokens[0]);
    if is_known_launcher(prog) {
        return ParsedProg::Launcher(prog, tokens.get(1..).unwrap_or(&[]));
    }

    let mut idx = 1usize;
    if is_python_interpreter(prog) {
        while idx < tokens.len() {
            let tok = tokens[idx];
            if tok == "-m" {
                if let Some(&module) = tokens.get(idx + 1) {
                    let rest = tokens.get(idx + 2..).unwrap_or(&[]);
                    if module == "torch.distributed.run" || module.ends_with(".torchrun") {
                        return ParsedProg::Launcher("torchrun", rest);
                    } else if module.starts_with("vllm") {
                        return ParsedProg::Launcher("vllm", rest);
                    } else if module.starts_with("sglang") {
                        return ParsedProg::Launcher("sglang", rest);
                    } else if module.starts_with("deepspeed") {
                        return ParsedProg::Launcher("deepspeed", rest);
                    } else if module.starts_with("accelerate") {
                        return ParsedProg::Launcher("accelerate", rest);
                    }
                    return ParsedProg::PythonModule(prog, module);
                }
                break;
            }
            if matches!(tok, "-W" | "-X") {
                idx += 2;
                continue;
            }
            if tok.starts_with('-') {
                idx += 1;
                continue;
            }
            let cand = basename(tok);
            if is_known_launcher(cand) {
                return ParsedProg::Launcher(cand, tokens.get(idx + 1..).unwrap_or(&[]));
            }
            break;
        }
    }

    ParsedProg::Other(prog, tokens.get(idx..).unwrap_or(&[]))
}

fn is_launcher_process(proc_info: &ProcInfo) -> bool {
    if is_known_launcher(proc_info.comm.trim()) {
        return true;
    }
    let tokens = split_cmdline_tokens(proc_info.cmdline.as_deref());
    !tokens.is_empty() && matches!(parse_prog(&tokens), ParsedProg::Launcher(..))
}

fn shorten_job_name(root_proc: Option<&ProcInfo>, root_pid: u32) -> String {
    let Some(proc_info) = root_proc else {
        return format!("pid {root_pid}");
    };

    let tokens = split_cmdline_tokens(proc_info.cmdline.as_deref());
    if tokens.is_empty() {
        let comm = proc_info.comm.trim();
        return if comm.is_empty() {
            format!("pid {root_pid}")
        } else {
            comm.to_owned()
        };
    }

    let (prog, rest) = match parse_prog(&tokens) {
        ParsedProg::Launcher(prog, rest) | ParsedProg::Other(prog, rest) => (prog, rest),
        ParsedProg::PythonModule(prog, module) => {
            let short_mod = module.rsplit('.').next().unwrap_or(module);
            return format!("{prog} -m {short_mod}");
        }
    };

    match prog {
        "torchrun" | "deepspeed" | "accelerate" => shorten_launcher(prog, rest),
        "vllm" | "sglang" | "llama-server" => shorten_model_server(prog, rest),
        p if is_python_interpreter(p) => {
            if let Some(&script) = rest.iter().find(|tok| !tok.starts_with('-')) {
                format!("{prog} {}", basename(script))
            } else {
                prog.to_owned()
            }
        }
        _ => {
            if let Some(&first) = rest.first()
                && !first.starts_with('-')
            {
                format!("{prog} {}", basename(first))
            } else {
                prog.to_owned()
            }
        }
    }
}

fn shorten_launcher(prog: &str, rest: &[&str]) -> String {
    let mut i = 0usize;
    while i < rest.len() {
        let tok = rest[i];
        if i == 0 && prog == "accelerate" && tok == "launch" {
            i += 1;
            continue;
        }
        if tok == "-m" {
            if let Some(&module) = rest.get(i + 1) {
                let short_mod = module.rsplit('.').next().unwrap_or(module);
                return format!("{prog} {short_mod}");
            }
            break;
        }
        if LAUNCHER_VALUE_FLAGS.contains(&tok) {
            i += 2;
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        return format!("{prog} {}", basename(tok));
    }
    prog.to_owned()
}

fn shorten_model_server(prog: &str, rest: &[&str]) -> String {
    let mut parts = Vec::with_capacity(2);
    let mut i = 0usize;
    while i < rest.len() && parts.len() < 2 {
        let tok = rest[i];
        if let Some(val) = tok
            .strip_prefix("--model=")
            .or_else(|| tok.strip_prefix("--model-path="))
        {
            parts.push(basename(val));
            break;
        }
        if tok == "--model" || tok == "--model-path" || (prog == "llama-server" && tok == "-m") {
            if let Some(&val) = rest.get(i + 1) {
                parts.push(basename(val));
            }
            break;
        }
        if tok.starts_with('-') {
            let next_is_flag = rest.get(i + 1).is_some_and(|next| next.starts_with('-'));
            i += if tok.contains('=') || next_is_flag {
                1
            } else {
                2
            };
            continue;
        }
        parts.push(basename(tok));
        i += 1;
    }
    if parts.is_empty() {
        prog.to_owned()
    } else {
        format!("{prog} {}", parts.join(" "))
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn pct_u32(fraction: f32) -> u32 {
    if !fraction.is_finite() {
        return 0;
    }
    (fraction.clamp(0.0, 1.0) * 100.0).round() as u32
}

fn rank_for_gpu(job: &Job, gpu_index: u32) -> Option<u32> {
    let mut matched = None;
    for (idx, rank) in job.ranks.iter().enumerate() {
        if rank.gpus.contains(&gpu_index) {
            if matched.is_some() {
                return None;
            }
            let rk = rank.local_rank.or_else(|| {
                (job.ranks.len() > 1)
                    .then(|| u32::try_from(idx).ok())
                    .flatten()
            });
            matched = Some(rk);
        }
    }
    matched.flatten()
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn median_u32(iter: impl Iterator<Item = u32>) -> Option<u32> {
    median_f64(iter.map(f64::from)).map(|v| v.round() as u32)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LinkFault {
    None,
    Nvlink,
    Pcie,
}

#[derive(Clone, Copy)]
struct PeerFaults {
    throttle: PeerThrottle,
    clock_mhz: Option<(u32, u32)>,
    clock_deficit_15: bool,
    link: LinkFault,
    periodic_stall: bool,
}

impl PeerFaults {
    const fn has_any(self) -> bool {
        !matches!(self.throttle, PeerThrottle::None)
            || self.clock_deficit_15
            || !matches!(self.link, LinkFault::None)
            || self.periodic_stall
    }
}

const fn eff_nvlink_score(sig: GpuPeerSignal) -> u64 {
    if sig.has_link_errors {
        if sig.nvlink_error_score > 0 {
            sig.nvlink_error_score
        } else {
            1
        }
    } else {
        0
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn median_u64(iter: impl Iterator<Item = u64>) -> u64 {
    median_f64(iter.map(|v| v as f64)).map_or(0, |v| v.round() as u64)
}

#[allow(clippy::too_many_arguments)]
fn derive_peer_faults(
    gpu_index: u32,
    sig: GpuPeerSignal,
    gpu_sm: f32,
    available: &[(u32, GpuPeerSignal, f32)],
    peer_sm: f32,
    peer_clk: Option<u32>,
    peer_pcie: Option<u32>,
    peer_idle_30s: Option<f32>,
    peer_mean_30s: Option<f32>,
) -> PeerFaults {
    let other_count = available.len().saturating_sub(1);
    let clock_mhz = (gpu_sm >= 0.10)
        .then(|| {
            sig.sm_clock_mhz
                .zip(peer_clk)
                .filter(|&(gc, pc)| pc > 0 && u64::from(gc) * 100 <= u64::from(pc) * 90)
        })
        .flatten();
    let clock_deficit_15 = gpu_sm >= 0.10
        && sig
            .sm_clock_mhz
            .zip(peer_clk)
            .is_some_and(|(gc, pc)| pc > 0 && u64::from(gc) * 100 <= u64::from(pc) * 85);

    let same_throttle_peers = available
        .iter()
        .filter(|&&(g, s, _)| g != gpu_index && s.throttle == sig.throttle)
        .count();
    let throttle = if matches!(sig.throttle, PeerThrottle::None)
        || (clock_mhz.is_none() && other_count > 0 && same_throttle_peers * 2 >= other_count)
    {
        PeerThrottle::None
    } else {
        sig.throttle
    };

    let my_nvl = eff_nvlink_score(sig);
    let sig_floor = if my_nvl >= 10 { 10 } else { 1 };
    let nvlink_peers = available
        .iter()
        .filter(|&&(g, s, _)| g != gpu_index && eff_nvlink_score(s) >= sig_floor)
        .count();
    let peer_med_nvl = median_u64(
        available
            .iter()
            .filter(|&&(g, _, _)| g != gpu_index)
            .map(|&(_, s, _)| eff_nvlink_score(s)),
    );
    let nvlink = my_nvl > 0
        && (other_count == 0
            || nvlink_peers * 2 < other_count
            || (other_count == 2 && nvlink_peers <= 1)
            || (my_nvl >= 30 && my_nvl >= peer_med_nvl.saturating_mul(5).max(30)));

    let pcie_replay_peers = available
        .iter()
        .filter(|&&(g, s, _)| g != gpu_index && s.pcie_replay_delta >= 10)
        .count();
    let pcie_replays =
        sig.pcie_replay_delta >= 10 && (other_count == 0 || pcie_replay_peers * 2 < other_count);
    let pcie_width_drop = sig
        .pcie_link_score
        .zip(peer_pcie)
        .is_some_and(|(gs, ps)| ps > 0 && u64::from(gs) * 2 <= u64::from(ps));
    let link = if nvlink {
        LinkFault::Nvlink
    } else if pcie_replays || pcie_width_drop {
        LinkFault::Pcie
    } else {
        LinkFault::None
    };

    let duty_stall = peer_sm >= 0.20
        && sig
            .idle_fraction_30s
            .zip(peer_idle_30s)
            .is_some_and(|(gi, pi)| gi >= pi + 0.20)
        && sig
            .mean_sm_30s
            .zip(peer_mean_30s)
            .is_none_or(|(gm, pm)| pm >= 0.20 && gm <= pm + 0.01);
    let periodic_stall =
        !sig.spin_waiting && (sig.barrier_role == BarrierRole::Staller || duty_stall);

    PeerFaults {
        throttle,
        clock_mhz,
        clock_deficit_15,
        link,
        periodic_stall,
    }
}

const fn classify_under_active_cause(
    faults: PeerFaults,
    gpu_sm: f32,
    peer_sm: f32,
    majority_peers_spin: bool,
) -> StragglerCause {
    if faults.clock_mhz.is_none() {
        match faults.link {
            LinkFault::Nvlink => return StragglerCause::LinkDegraded,
            LinkFault::Pcie => return StragglerCause::PcieDegraded,
            LinkFault::None => {}
        }
    }
    match faults.throttle {
        PeerThrottle::ThermalOrHw => StragglerCause::ThermalThrottle,
        PeerThrottle::PowerCap => StragglerCause::PowerCap,
        PeerThrottle::None => {
            if faults.clock_deficit_15 {
                StragglerCause::ClockDeficit
            } else {
                match faults.link {
                    LinkFault::Nvlink => StragglerCause::LinkDegraded,
                    LinkFault::Pcie => StragglerCause::PcieDegraded,
                    LinkFault::None => {
                        if gpu_sm < 0.05 && (peer_sm >= 0.05 || majority_peers_spin) {
                            StragglerCause::RankStalled
                        } else {
                            StragglerCause::LoadImbalance
                        }
                    }
                }
            }
        }
    }
}

const fn classify_stretched_cause(
    faults: PeerFaults,
    majority_peers_waiting: bool,
) -> Option<StragglerCause> {
    match faults.throttle {
        PeerThrottle::ThermalOrHw => Some(StragglerCause::ThermalThrottle),
        PeerThrottle::PowerCap => Some(StragglerCause::PowerCap),
        PeerThrottle::None => {
            if faults.clock_deficit_15 {
                Some(StragglerCause::ClockDeficit)
            } else {
                match faults.link {
                    LinkFault::Nvlink => Some(StragglerCause::LinkDegraded),
                    LinkFault::Pcie => Some(StragglerCause::PcieDegraded),
                    LinkFault::None if majority_peers_waiting => {
                        Some(StragglerCause::BusyWhilePeersWait)
                    }
                    LinkFault::None => None,
                }
            }
        }
    }
}

fn bimodal_split_index(sorted_sms: &[f32]) -> Option<usize> {
    let n = sorted_sms.len();
    if n < 4 {
        return None;
    }
    (2..=(n - 2)).find(|&k| {
        let gap = sorted_sms[k] - sorted_sms[k - 1];
        let lower_spread = sorted_sms[k - 1] - sorted_sms[0];
        let upper_spread = sorted_sms[n - 1] - sorted_sms[k];
        let max_spread = lower_spread.max(upper_spread);
        let minority_hot_moe = (n - k) < k && sorted_sms[0] >= 0.52;
        !minority_hot_moe
            && gap >= 0.25
            && lower_spread <= 0.20
            && upper_spread <= 0.20
            && gap >= 1.8 * max_spread
    })
}

fn is_smooth_pp_gradient(sorted_sms: &[f32]) -> bool {
    let n = sorted_sms.len();
    if n < 4 || sorted_sms[0] < 0.35 {
        return false;
    }
    let total_span = sorted_sms[n - 1] - sorted_sms[0];
    if total_span > 0.38 || !sorted_sms.windows(2).all(|w| w[1] - w[0] <= 0.14) {
        return false;
    }
    #[allow(clippy::cast_precision_loss)]
    let inner = (n - 2) as f32;
    let first_gap = sorted_sms[1] - sorted_sms[0];
    let rest_low_span = sorted_sms[n - 1] - sorted_sms[1];
    let last_gap = sorted_sms[n - 1] - sorted_sms[n - 2];
    let rest_high_span = sorted_sms[n - 2] - sorted_sms[0];
    let isolated_low = first_gap >= 0.08 && first_gap * inner > rest_low_span * 2.5;
    let isolated_high = last_gap >= 0.08 && last_gap * inner > rest_high_span * 2.5;
    !isolated_low && !isolated_high
}

fn evaluate_two_gpu_job(
    job: &mut Job,
    available: &[(u32, GpuPeerSignal, f32)],
    outliers: &mut HashSet<u32>,
) {
    for (idx, &(gpu_index, sig, gpu_sm)) in available.iter().enumerate() {
        let (_, peer_sig, peer_sm) = available[1 - idx];
        let clock_pair = sig.sm_clock_mhz.zip(peer_sig.sm_clock_mhz);
        let clock_def_15 =
            clock_pair.is_some_and(|(gc, pc)| pc > 0 && u64::from(gc) * 100 <= u64::from(pc) * 85);
        let throttled_lag = !matches!(sig.throttle, PeerThrottle::None)
            && peer_sig.throttle != sig.throttle
            && (gpu_sm + OUTLIER_THRESHOLD < peer_sm || peer_sig.spin_waiting);
        let pcie_drop = sig
            .pcie_link_score
            .zip(peer_sig.pcie_link_score)
            .is_some_and(|(gs, ps)| ps > 0 && u64::from(gs) * 2 <= u64::from(ps))
            || (sig.pcie_replay_delta >= 10 && peer_sig.pcie_replay_delta < 10);
        let duty_stall = peer_sm >= 0.20
            && sig
                .idle_fraction_30s
                .zip(peer_sig.idle_fraction_30s)
                .is_some_and(|(gi, pi)| gi >= pi + 0.20)
            && sig
                .mean_sm_30s
                .zip(peer_sig.mean_sm_30s)
                .is_none_or(|(gm, pm)| pm >= 0.20 && gm <= pm + 0.01);
        let periodic_stall =
            !sig.spin_waiting && (sig.barrier_role == BarrierRole::Staller || duty_stall);
        let sm_diverged_or_peer_waiting = (gpu_sm - peer_sm).abs() > 0.05 || peer_sig.spin_waiting;
        let nvl_fault = sig.has_link_errors
            && ((!peer_sig.has_link_errors && sm_diverged_or_peer_waiting)
                || (peer_sig.has_link_errors
                    && (gpu_sm + OUTLIER_THRESHOLD < peer_sm
                        || (!sig.spin_waiting && peer_sig.spin_waiting))));

        let found = if !sig.spin_waiting && gpu_sm < 0.05 && peer_sig.spin_waiting {
            Some((StragglerCause::RankStalled, None, gpu_sm, peer_sm))
        } else if periodic_stall {
            Some((
                StragglerCause::RankStalled,
                None,
                sig.mean_sm_30s.unwrap_or(gpu_sm),
                peer_sig.mean_sm_30s.unwrap_or(peer_sm),
            ))
        } else if gpu_sm >= 0.25 && (clock_def_15 || throttled_lag) {
            let cause = match sig.throttle {
                PeerThrottle::ThermalOrHw => StragglerCause::ThermalThrottle,
                PeerThrottle::PowerCap => StragglerCause::PowerCap,
                PeerThrottle::None => StragglerCause::ClockDeficit,
            };
            Some((
                cause,
                clock_pair.filter(|&(gc, pc)| gc < pc),
                gpu_sm,
                peer_sm,
            ))
        } else if nvl_fault {
            Some((StragglerCause::LinkDegraded, None, gpu_sm, peer_sm))
        } else if pcie_drop && sm_diverged_or_peer_waiting {
            Some((StragglerCause::PcieDegraded, None, gpu_sm, peer_sm))
        } else {
            None
        };

        if let Some((cause, clock_mhz, g_sm, p_sm)) = found {
            job.outlier_gpus.push(gpu_index);
            outliers.insert(gpu_index);
            job.stragglers.push(JobStraggler {
                gpu_index,
                local_rank: rank_for_gpu(job, gpu_index),
                cause,
                gpu_sm_pct: pct_u32(g_sm),
                peer_sm_pct: pct_u32(p_sm),
                clock_mhz,
            });
        }
    }
}

fn evaluate_mig_job_stragglers<S: std::hash::BuildHasher>(
    job: &mut Job,
    mig_slices: &HashMap<(u32, u32), (f32, u32), S>,
    outliers: &mut HashSet<u32>,
) -> bool {
    if mig_slices.is_empty() {
        return false;
    }
    let mut slices: Vec<(u32, u32, Option<u32>, f32, u32)> = Vec::new();
    let mut seen = HashSet::new();
    for (idx, rank) in job.ranks.iter().enumerate() {
        let rk = rank.local_rank.or_else(|| {
            (job.ranks.len() > 1)
                .then(|| u32::try_from(idx).ok())
                .flatten()
        });
        for u in &rank.usages {
            if let Some(gi) = u.gpu_instance
                && seen.insert((u.gpu_index, gi))
                && let Some(&(sm, width)) = mig_slices.get(&(u.gpu_index, gi))
            {
                slices.push((u.gpu_index, gi, rk, sm, width));
            }
        }
    }
    if slices.len() < OUTLIER_MIN_GPUS {
        return false;
    }
    let max_any_sm = slices.iter().map(|s| s.3).fold(0.0_f32, f32::max);
    for &(gpu_index, _, local_rank, slice_sm, width) in &slices {
        let same_width_sms: Vec<f32> = slices
            .iter()
            .filter(|s| s.4 == width)
            .map(|s| s.3)
            .collect();
        if width != 0 && same_width_sms.len() >= OUTLIER_MIN_GPUS {
            let mut sorted = same_width_sms;
            sorted.sort_by(f32::total_cmp);
            if bimodal_split_index(&sorted).is_some() {
                continue;
            }
            if let Some(peer_sm) = median_f32(sorted)
                && slice_sm + OUTLIER_THRESHOLD < peer_sm
            {
                if !job.outlier_gpus.contains(&gpu_index) {
                    job.outlier_gpus.push(gpu_index);
                }
                outliers.insert(gpu_index);
                let cause = if slice_sm < 0.05 && peer_sm >= 0.05 {
                    StragglerCause::RankStalled
                } else {
                    StragglerCause::LoadImbalance
                };
                job.stragglers.push(JobStraggler {
                    gpu_index,
                    local_rank,
                    cause,
                    gpu_sm_pct: pct_u32(slice_sm),
                    peer_sm_pct: pct_u32(peer_sm),
                    clock_mhz: None,
                });
            }
        } else if slice_sm < 0.05 && max_any_sm >= 0.25 {
            if !job.outlier_gpus.contains(&gpu_index) {
                job.outlier_gpus.push(gpu_index);
            }
            outliers.insert(gpu_index);
            job.stragglers.push(JobStraggler {
                gpu_index,
                local_rank,
                cause: StragglerCause::RankStalled,
                gpu_sm_pct: pct_u32(slice_sm),
                peer_sm_pct: pct_u32(max_any_sm),
                clock_mhz: None,
            });
        }
    }
    job.outlier_gpus.sort_unstable();
    job.stragglers.sort_by_key(|s| (s.gpu_index, s.local_rank));
    true
}

fn evaluate_bimodal_hw_faults(
    job: &mut Job,
    available: &[(u32, GpuPeerSignal, f32)],
    faults_by_gpu: &[PeerFaults],
    max_clk: Option<u32>,
    upper_peer_sm: f32,
    outliers: &mut HashSet<u32>,
) {
    let peer_sm_pct = pct_u32(upper_peer_sm);
    for (&(gpu_index, sig, gpu_sm), &faults) in available.iter().zip(faults_by_gpu) {
        let same_throttle = available
            .iter()
            .filter(|&&(_, s, _)| s.throttle == sig.throttle)
            .count();
        let cutoff_pct: u64 =
            if !matches!(sig.throttle, PeerThrottle::None) && same_throttle < available.len() {
                92
            } else {
                85
            };
        let clk_pair = (gpu_sm >= 0.10)
            .then(|| {
                sig.sm_clock_mhz
                    .zip(max_clk)
                    .filter(|&(gc, mc)| mc > 0 && u64::from(gc) * 100 <= u64::from(mc) * cutoff_pct)
            })
            .flatten();
        let cause = if let Some((gc, mc)) = clk_pair {
            let c = match sig.throttle {
                PeerThrottle::ThermalOrHw => StragglerCause::ThermalThrottle,
                PeerThrottle::PowerCap => StragglerCause::PowerCap,
                PeerThrottle::None => StragglerCause::ClockDeficit,
            };
            Some((c, Some((gc, mc)), pct_u32(gpu_sm)))
        } else if faults.periodic_stall {
            Some((
                StragglerCause::RankStalled,
                None,
                pct_u32(sig.mean_sm_30s.unwrap_or(gpu_sm)),
            ))
        } else {
            match faults.link {
                LinkFault::Nvlink => Some((StragglerCause::LinkDegraded, None, pct_u32(gpu_sm))),
                LinkFault::Pcie => Some((StragglerCause::PcieDegraded, None, pct_u32(gpu_sm))),
                LinkFault::None if !sig.spin_waiting && gpu_sm < 0.05 && upper_peer_sm >= 0.25 => {
                    Some((StragglerCause::RankStalled, None, pct_u32(gpu_sm)))
                }
                LinkFault::None => None,
            }
        };
        if let Some((cause, clock_mhz, g_pct)) = cause {
            job.outlier_gpus.push(gpu_index);
            outliers.insert(gpu_index);
            job.stragglers.push(JobStraggler {
                gpu_index,
                local_rank: rank_for_gpu(job, gpu_index),
                cause,
                gpu_sm_pct: g_pct,
                peer_sm_pct,
                clock_mhz,
            });
        }
    }
}

fn try_evaluate_moe_hot_skew(
    job: &mut Job,
    available: &[(u32, GpuPeerSignal, f32)],
    peer_sm: f32,
    any_fault: bool,
    shared_gpus: &HashSet<u32>,
    outliers: &mut HashSet<u32>,
) -> bool {
    if any_fault
        || available
            .iter()
            .any(|&(g, sig, sm)| sig.spin_waiting || sm < 0.25 || shared_gpus.contains(&g))
    {
        return false;
    }
    let min_hot_sm = if available.len() >= 6 { 0.80 } else { 0.90 };
    let is_hot = |sm: f32| {
        (sm >= min_hot_sm && sm >= peer_sm + 0.25)
            || (sm >= 0.85 && sm > peer_sm + OUTLIER_THRESHOLD && available.len() >= 6)
    };
    let hot_count = available.iter().filter(|&&(_, _, sm)| is_hot(sm)).count();
    let has_cold = available
        .iter()
        .any(|&(_, _, sm)| sm + OUTLIER_THRESHOLD < peer_sm);
    let has_saturated_pacer = available
        .iter()
        .any(|&(_, _, sm)| sm >= min_hot_sm && sm >= peer_sm + 0.25);
    if hot_count == 0
        || hot_count * 2 >= available.len()
        || !((hot_count > 0 && has_cold) || has_saturated_pacer)
    {
        return false;
    }
    let peer_sm_pct = pct_u32(peer_sm);
    for &(gpu_index, _, gpu_sm) in available {
        if (gpu_sm - peer_sm).abs() > OUTLIER_THRESHOLD {
            job.outlier_gpus.push(gpu_index);
            outliers.insert(gpu_index);
        }
        if is_hot(gpu_sm) {
            job.stragglers.push(JobStraggler {
                gpu_index,
                local_rank: rank_for_gpu(job, gpu_index),
                cause: StragglerCause::LoadImbalance,
                gpu_sm_pct: pct_u32(gpu_sm),
                peer_sm_pct,
                clock_mhz: None,
            });
        }
    }
    if job.outlier_gpus.len() * 2 > job.gpus.len() {
        for &g in &job.outlier_gpus {
            outliers.remove(&g);
        }
        job.outlier_gpus = job.stragglers.iter().map(|s| s.gpu_index).collect();
        for &g in &job.outlier_gpus {
            outliers.insert(g);
        }
    }
    true
}

fn evaluate_single_job_stragglers<S1, S2>(
    job: &mut Job,
    signals: &HashMap<u32, GpuPeerSignal, S1>,
    mig_slices: &HashMap<(u32, u32), (f32, u32), S2>,
    shared_gpus: &HashSet<u32>,
    outliers: &mut HashSet<u32>,
) where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    job.outlier_gpus.clear();
    job.stragglers.clear();
    job.spin_wait_gpus = job
        .gpus
        .iter()
        .copied()
        .filter(|g| signals.get(g).is_some_and(|s| s.spin_waiting))
        .collect();

    if evaluate_mig_job_stragglers(job, mig_slices, outliers) {
        return;
    }

    let available: Vec<(u32, GpuPeerSignal, f32)> = job
        .gpus
        .iter()
        .filter_map(|&g| {
            let sig = signals.get(&g).copied()?;
            sig.sm_active.map(|sm| (g, sig, sm))
        })
        .collect();
    if available.len() == 2 {
        evaluate_two_gpu_job(job, &available, outliers);
        return;
    }
    if available.len() < OUTLIER_MIN_GPUS {
        return;
    }

    let mut sorted_sms: Vec<f32> = available.iter().map(|a| a.2).collect();
    sorted_sms.sort_by(f32::total_cmp);
    let Some(peer_sm) = median_f32(sorted_sms.iter().copied()) else {
        return;
    };
    let peer_clk = median_u32(available.iter().filter_map(|a| a.1.sm_clock_mhz));
    let max_clk = available.iter().filter_map(|a| a.1.sm_clock_mhz).max();
    let peer_pcie = median_u32(available.iter().filter_map(|a| a.1.pcie_link_score));
    let peer_idle_30s = median_f32(available.iter().filter_map(|a| a.1.idle_fraction_30s));
    let peer_mean_30s = median_f32(available.iter().filter_map(|a| a.1.mean_sm_30s));

    let faults_by_gpu: Vec<PeerFaults> = available
        .iter()
        .map(|&(g, sig, sm)| {
            derive_peer_faults(
                g,
                sig,
                sm,
                &available,
                peer_sm,
                peer_clk,
                peer_pcie,
                peer_idle_30s,
                peer_mean_30s,
            )
        })
        .collect();
    let any_fault = faults_by_gpu.iter().any(|f| f.has_any())
        || available
            .iter()
            .any(|a| a.1.barrier_role == BarrierRole::Pacer);
    let majority_spin = available.iter().filter(|a| a.1.spin_waiting).count() * 2 > available.len();

    if !majority_spin && let Some(split_k) = bimodal_split_index(&sorted_sms) {
        let upper_peer_sm = median_f32(sorted_sms[split_k..].iter().copied()).unwrap_or(peer_sm);
        evaluate_bimodal_hw_faults(
            job,
            &available,
            &faults_by_gpu,
            max_clk,
            upper_peer_sm,
            outliers,
        );
        return;
    }
    if !any_fault
        && available.iter().all(|a| !a.1.spin_waiting)
        && is_smooth_pp_gradient(&sorted_sms)
    {
        return;
    }
    if try_evaluate_moe_hot_skew(job, &available, peer_sm, any_fault, shared_gpus, outliers) {
        return;
    }

    evaluate_standard_stragglers(
        job,
        &available,
        &faults_by_gpu,
        peer_sm,
        peer_mean_30s,
        shared_gpus,
        outliers,
    );
}

fn evaluate_standard_stragglers(
    job: &mut Job,
    available: &[(u32, GpuPeerSignal, f32)],
    faults_by_gpu: &[PeerFaults],
    peer_sm: f32,
    peer_mean_30s: Option<f32>,
    shared_gpus: &HashSet<u32>,
    outliers: &mut HashSet<u32>,
) {
    let peer_sm_pct = pct_u32(peer_sm);
    let other_count = available.len() - 1;

    for (&(gpu_index, sig, gpu_sm), &faults) in available.iter().zip(faults_by_gpu) {
        if shared_gpus.contains(&gpu_index) && !faults.has_any() && gpu_sm >= 0.05 {
            continue;
        }
        let other_spin = available
            .iter()
            .filter(|&&(g, s, _)| g != gpu_index && s.spin_waiting)
            .count();
        let other_waiting = available
            .iter()
            .filter(|&&(g, s, sm)| g != gpu_index && (s.spin_waiting || sm < 0.05))
            .count();
        let is_pacer = sig.barrier_role == BarrierRole::Pacer;
        let majority_peers_spin = other_count > 0 && other_spin * 2 > other_count;
        let majority_peers_waiting =
            (other_count > 0 && other_waiting * 2 > other_count) || is_pacer;

        let link_lag = !matches!(faults.link, LinkFault::None) && gpu_sm + 0.05 < peer_sm;
        let clock_straggler = faults.clock_deficit_15 && gpu_sm >= 0.35 && peer_sm >= 0.35;
        let under_active = gpu_sm + OUTLIER_THRESHOLD < peer_sm
            || (majority_peers_spin && !sig.spin_waiting && gpu_sm < 0.05);
        let over_active = gpu_sm > peer_sm + OUTLIER_THRESHOLD || is_pacer;

        if under_active || over_active || clock_straggler || link_lag || faults.periodic_stall {
            job.outlier_gpus.push(gpu_index);
            outliers.insert(gpu_index);
        }

        let (cause, sm_pair) = if faults.periodic_stall && !under_active {
            let g_pct = pct_u32(sig.mean_sm_30s.unwrap_or(gpu_sm));
            let p_pct = pct_u32(peer_mean_30s.unwrap_or(peer_sm));
            (Some(StragglerCause::RankStalled), (g_pct, p_pct))
        } else if under_active || link_lag {
            (
                Some(classify_under_active_cause(
                    faults,
                    gpu_sm,
                    peer_sm,
                    majority_peers_spin,
                )),
                (pct_u32(gpu_sm), peer_sm_pct),
            )
        } else if over_active || clock_straggler {
            (
                classify_stretched_cause(faults, majority_peers_waiting),
                (pct_u32(gpu_sm), peer_sm_pct),
            )
        } else {
            (None, (0, 0))
        };

        if let Some(cause) = cause {
            job.stragglers.push(JobStraggler {
                gpu_index,
                local_rank: rank_for_gpu(job, gpu_index),
                cause,
                gpu_sm_pct: sm_pair.0,
                peer_sm_pct: sm_pair.1,
                clock_mhz: faults.clock_mhz,
            });
        }
    }

    let job_has_severe_peer_nvl = available
        .iter()
        .zip(faults_by_gpu)
        .any(|(&(_, sig, _), f)| {
            matches!(f.link, LinkFault::Nvlink) && eff_nvlink_score(sig) >= 120
        });
    if job_has_severe_peer_nvl {
        for s in &mut job.stragglers {
            if s.cause == StragglerCause::LoadImbalance {
                s.cause = StragglerCause::LinkDegraded;
            }
        }
    }
}

fn find_shared_non_mig_gpus(jobs: &[Job]) -> HashSet<u32> {
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for job in jobs {
        let mut non_mig: Vec<u32> = job
            .ranks
            .iter()
            .flat_map(|r| &r.usages)
            .filter(|u| u.gpu_instance.is_none())
            .map(|u| u.gpu_index)
            .collect();
        non_mig.sort_unstable();
        non_mig.dedup();
        for g in non_mig {
            *counts.entry(g).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(g, c)| (c >= 2).then_some(g))
        .collect()
}

/// Analyzes within-job stragglers, root causes, and `spin-wait` `GPU`s, returning all outlier `GPU` indices.
pub fn analyze_job_stragglers<S: std::hash::BuildHasher>(
    jobs: &mut [Job],
    signals: &HashMap<u32, GpuPeerSignal, S>,
) -> HashSet<u32> {
    analyze_job_stragglers_full(jobs, signals, &HashMap::new())
}

/// Analyzes stragglers and `spin-wait` with unknown `MIG` widths, so only outright stalls
/// are attributed to individual slices.
pub fn analyze_job_stragglers_with_mig<S1, S2>(
    jobs: &mut [Job],
    signals: &HashMap<u32, GpuPeerSignal, S1>,
    mig_sm_medians: &HashMap<(u32, u32), f32, S2>,
) -> HashSet<u32>
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    let mig_slices: HashMap<(u32, u32), (f32, u32)> = mig_sm_medians
        .iter()
        .map(|(&k, &sm)| (k, (sm, 0)))
        .collect();
    analyze_job_stragglers_full(jobs, signals, &mig_slices)
}

pub(crate) fn analyze_job_stragglers_full<S1, S2>(
    jobs: &mut [Job],
    signals: &HashMap<u32, GpuPeerSignal, S1>,
    mig_slices: &HashMap<(u32, u32), (f32, u32), S2>,
) -> HashSet<u32>
where
    S1: std::hash::BuildHasher,
    S2: std::hash::BuildHasher,
{
    let shared_gpus = find_shared_non_mig_gpus(jobs);
    let mut outliers = HashSet::new();
    for job in jobs {
        evaluate_single_job_stragglers(job, signals, mig_slices, &shared_gpus, &mut outliers);
    }
    outliers
}

/// Computes median-only `SM` outliers for jobs spanning at least three `GPU`s.
/// The monitor also considers hardware and slice signals in [`super::Model::ingest`].
pub fn detect_outliers<S: std::hash::BuildHasher>(
    jobs: &mut [Job],
    sm_medians: &HashMap<u32, f32, S>,
) -> HashSet<u32> {
    let mut outliers = HashSet::new();
    for job in jobs {
        job.outlier_gpus.clear();
        if job.gpus.len() < OUTLIER_MIN_GPUS {
            continue;
        }
        let available: Vec<(u32, f32)> = job
            .gpus
            .iter()
            .filter_map(|&g| sm_medians.get(&g).copied().map(|v| (g, v)))
            .collect();
        if available.len() < OUTLIER_MIN_GPUS {
            continue;
        }
        let Some(job_median) = median_f32(available.iter().map(|&(_, v)| v)) else {
            continue;
        };
        for &(gpu_index, gpu_sm) in &available {
            if (gpu_sm - job_median).abs() > OUTLIER_THRESHOLD {
                job.outlier_gpus.push(gpu_index);
                outliers.insert(gpu_index);
            }
        }
    }
    outliers
}

/// Finds the primary [`Job`] holding `selected_gpu`, if any.
#[must_use]
pub fn job_for_gpu(jobs: &[Job], selected_gpu: u32) -> Option<&Job> {
    jobs.iter().find(|j| j.gpus.contains(&selected_gpu))
}

/// Returns the `GPU` indices of `selected_gpu`'s job, or `all_gpus` if `selected_gpu` has no job.
#[must_use]
pub fn followed_gpus(jobs: &[Job], all_gpus: &[u32], selected_gpu: u32) -> Vec<u32> {
    job_for_gpu(jobs, selected_gpu).map_or_else(|| all_gpus.to_vec(), |job| job.gpus.clone())
}

/// Returns all jobs ordered with jobs on `selected_gpu` first.
#[must_use]
pub fn jobs_for_selection(jobs: &[Job], selected_gpu: u32) -> Vec<&Job> {
    let mut selected = Vec::new();
    let mut others = Vec::new();
    for job in jobs {
        if job.gpus.contains(&selected_gpu) {
            selected.push(job);
        } else {
            others.push(job);
        }
    }
    selected.extend(others);
    selected
}

/// Formats sorted `GPU` indices compactly as contiguous ranges (for example `[6, 7]` -> `"6-7"`).
#[must_use]
pub fn format_gpu_list(gpus: &[u32]) -> String {
    let Some(&first) = gpus.first() else {
        return String::new();
    };
    let mut out = String::new();
    let mut start = first;
    let mut end = first;

    for &g in &gpus[1..] {
        if g == end || g == end.saturating_add(1) {
            end = g;
        } else {
            append_range(&mut out, start, end);
            start = g;
            end = g;
        }
    }
    append_range(&mut out, start, end);
    out
}

fn append_range(out: &mut String, start: u32, end: u32) {
    if !out.is_empty() {
        out.push(',');
    }
    if start == end {
        let _ = write!(out, "{start}");
    } else {
        let _ = write!(out, "{start}-{end}");
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::snapshot::GpuProcess;

    fn make_gpus(n: u32) -> Vec<GpuSample> {
        (0..n)
            .map(|i| GpuSample {
                index: i,
                uuid: format!("GPU-{i}"),
                ..GpuSample::default()
            })
            .collect()
    }

    fn proc_entry(
        pid: u32,
        parent_pid: u32,
        comm: &str,
        cmdline: Option<&str>,
        local_rank: Option<u32>,
        cpu_cores: f32,
        rss_bytes: Option<u64>,
    ) -> ProcInfo {
        ProcInfo {
            pid,
            ppid: parent_pid,
            uid: Some(1000),
            user: Some("alice".to_owned()),
            comm: comm.to_owned(),
            cmdline: cmdline.map(str::to_owned),
            start_ticks: 100,
            cpu_cores,
            rss_bytes,
            container: None,
            local_rank,
        }
    }

    #[test]
    fn stop_list_matches_comm_and_cmdline_basename_including_login_shells() {
        for name in [
            "init",
            "systemd",
            "sh",
            "bash",
            "zsh",
            "fish",
            "dash",
            "ksh",
            "csh",
            "tcsh",
            "sshd",
            "tmux",
            "tmux: server",
            "screen",
            "containerd-shim",
            "containerd-shim-runc-v2",
            "conmon",
            "dockerd",
            "slurmstepd",
            "srun",
            "enroot",
            "apptainer",
            "singularity",
        ] {
            let p = proc_entry(10, 1, name, None, None, 0.0, None);
            assert!(is_stop_process(&p), "comm {name} should stop walk");
        }

        // Shell script whose comm is script name, but cmdline[0] basename is bash.
        let script = proc_entry(
            11,
            1,
            "launch.sh",
            Some("/bin/bash ./launch.sh"),
            None,
            0.0,
            None,
        );
        assert!(is_stop_process(&script));

        // Login shell "-zsh" and tmux server cmdline.
        let login = proc_entry(12, 1, "custom", Some("-zsh"), None, 0.0, None);
        assert!(is_stop_process(&login));
        let tmux_cmd = proc_entry(14, 1, "custom", Some("tmux: server"), None, 0.0, None);
        assert!(is_stop_process(&tmux_cmd));
        let slurm_cmd = proc_entry(
            15,
            1,
            "slurmstepd",
            Some("slurmstepd: [1000.0]"),
            None,
            0.0,
            None,
        );
        assert!(is_stop_process(&slurm_cmd));

        // Ordinary ML launcher is NOT stopped.
        let torchrun = proc_entry(
            13,
            10,
            "torchrun",
            Some("/usr/bin/python3 /usr/bin/torchrun train.py"),
            None,
            0.1,
            None,
        );
        assert!(!is_stop_process(&torchrun));
    }

    #[test]
    fn torchrun_job_groups_eight_ranks_orders_by_local_rank_and_sums_workers() {
        let gpus = make_gpus(8);
        let mut host_procs = vec![
            proc_entry(1, 0, "systemd", Some("/sbin/init"), None, 0.0, None),
            proc_entry(100, 1, "sshd", Some("/usr/sbin/sshd"), None, 0.0, None),
            proc_entry(200, 100, "bash", Some("-bash"), None, 0.0, None),
            proc_entry(
                4100,
                200,
                "torchrun",
                Some(
                    "/opt/conda/bin/python3 /opt/conda/bin/torchrun --nproc_per_node=8 /workspace/train.py --bf16",
                ),
                None,
                0.2,
                Some(500 << 20),
            ),
        ];

        // Create ranks in reverse GPU order with explicit local_rank to verify local_rank sorting.
        let mut gpu_procs = Vec::new();
        for rank in 0..8u32 {
            let gpu_idx = 7 - rank;
            let pid = 4120 + rank;
            host_procs.push(proc_entry(
                pid,
                4100,
                "python3",
                Some("python3 /workspace/train.py --bf16"),
                Some(rank),
                1.0,
                Some(16 << 30),
            ));
            gpu_procs.push(GpuProcess {
                pid,
                gpu_uuid: format!("GPU-{gpu_idx}"),
                gpu_instance: None,
                used_bytes: Some(70 << 30),
                share: Some(0.95),
                ..Default::default()
            });
            // Two dataloader workers per rank (16 total).
            for w in 0..2u32 {
                host_procs.push(proc_entry(
                    5000 + rank * 10 + w,
                    pid,
                    "pt_data_worker",
                    Some("python3 /workspace/train.py"),
                    None,
                    1.5,
                    Some(1 << 30),
                ));
            }
        }

        let jobs = group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &host_procs);
        assert_eq!(jobs.len(), 1);
        let job = &jobs[0];
        assert_eq!(job.root_pid, 4100);
        assert!(!job.root_holds_gpu);
        assert_eq!(job.name, "torchrun train.py");
        assert_eq!(job.label, "torchrun train.py \u{b7} 8 ranks");
        assert_eq!(job.gpus, (0..8).collect::<Vec<_>>());
        assert_eq!(job.ranks.len(), 8);
        assert_eq!(
            job.ranks.iter().map(|r| r.local_rank).collect::<Vec<_>>(),
            (0..8).map(Some).collect::<Vec<_>>()
        );
        assert_eq!(job.workers.count, 16);
        assert!((job.workers.cpu_cores - 24.0).abs() < 1e-4);
        assert_eq!(job.workers.rss_bytes, 16 << 30);
    }

    #[test]
    fn shell_stop_list_keeps_sibling_jobs_separate_and_selection_follows_job() {
        let gpus = make_gpus(4);
        let host_procs = vec![
            proc_entry(50, 1, "tmux: server", Some("tmux"), None, 0.0, None),
            proc_entry(60, 50, "bash", Some("/bin/bash"), None, 0.0, None),
            // Job A: single-process vllm holding GPUs 0 and 1.
            proc_entry(
                9001,
                60,
                "vllm",
                Some("vllm serve meta-llama/llama-3.1-70b --tp 2"),
                None,
                2.0,
                Some(8 << 30),
            ),
            // Job B: main GPU-holding process 9002 on GPU 2 with child GPU-holding worker 9003 on GPU 3.
            proc_entry(
                9002,
                60,
                "python",
                Some("python -u serve.py"),
                None,
                1.0,
                Some(4 << 30),
            ),
            proc_entry(
                9003,
                9002,
                "python",
                Some("python worker.py"),
                None,
                1.0,
                Some(4 << 30),
            ),
        ];

        let gpu_procs = vec![
            GpuProcess {
                pid: 9001,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(37 << 30),
                share: Some(0.5),
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 9001,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: None,
                used_bytes: Some(37 << 30),
                share: Some(0.5),
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 9003,
                gpu_uuid: "GPU-3".to_owned(),
                gpu_instance: None,
                used_bytes: Some(20 << 30),
                share: Some(0.4),
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 9002,
                gpu_uuid: "GPU-2".to_owned(),
                gpu_instance: None,
                used_bytes: Some(20 << 30),
                share: Some(0.4),
                ..GpuProcess::default()
            },
        ];

        let jobs = group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &host_procs);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].root_pid, 9001);
        assert!(jobs[0].root_holds_gpu);
        assert_eq!(jobs[0].gpus, vec![0, 1]);
        assert_eq!(jobs[0].name, "vllm serve llama-3.1-70b");

        assert_eq!(jobs[1].root_pid, 9002);
        assert!(jobs[1].root_holds_gpu);
        assert_eq!(jobs[1].gpus, vec![2, 3]);
        assert_eq!(jobs[1].name, "python serve.py");
        assert_eq!(jobs[1].ranks[0].pid, 9002);
        assert_eq!(jobs[1].ranks[1].pid, 9003);

        let all = [0, 1, 2, 3];
        assert_eq!(followed_gpus(&jobs, &all, 0), vec![0, 1]);
        assert_eq!(followed_gpus(&jobs, &all, 3), vec![2, 3]);
        assert_eq!(
            followed_gpus(&jobs, &[0, 1, 2, 3, 4], 4),
            vec![0, 1, 2, 3, 4]
        );

        let ordered = jobs_for_selection(&jobs, 3);
        assert_eq!(ordered[0].root_pid, 9002);
        assert_eq!(ordered[1].root_pid, 9001);
    }

    #[test]
    fn handles_unavailable_empty_and_ppid_cycles() {
        let gpus = make_gpus(3);
        assert!(group_jobs(&gpus, &ProcessList::Unavailable, &[]).is_empty());
        assert!(group_jobs(&gpus, &ProcessList::Listed(Vec::new()), &[]).is_empty());

        let host_procs = vec![
            proc_entry(
                300,
                301,
                "python",
                Some("python -m pkg.mod"),
                None,
                1.0,
                None,
            ),
            proc_entry(301, 300, "python", None, None, 1.0, None),
        ];
        let gpu_procs = vec![
            GpuProcess {
                pid: 300,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 << 30),
                share: None,
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 301,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: None,
                used_bytes: Some(10 << 30),
                share: None,
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 400,
                gpu_uuid: "GPU-2".to_owned(),
                gpu_instance: None,
                used_bytes: Some(5 << 30),
                share: None,
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 999,
                gpu_uuid: "GPU-NONEXISTENT".to_owned(),
                gpu_instance: None,
                used_bytes: None,
                share: None,
                ..GpuProcess::default()
            },
        ];

        let jobs = group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &host_procs);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].root_pid, 300);
        assert_eq!(jobs[0].gpus, vec![0, 1]);
        assert_eq!(jobs[0].name, "python -m mod");
        assert_eq!(jobs[1].root_pid, 400);
        assert_eq!(jobs[1].name, "pid 400");
    }

    #[test]
    fn shortens_module_and_launcher_command_variants() {
        let gpus = make_gpus(5);
        let host_procs = vec![
            proc_entry(
                500,
                1,
                "python3",
                Some("python3 -W ignore -m torch.distributed.run --nproc 1 run.py"),
                None,
                1.0,
                None,
            ),
            proc_entry(
                600,
                1,
                "python3",
                Some("python3 -m vllm.entrypoints.api --tp=1 --model org/qwen3-32b"),
                None,
                1.0,
                None,
            ),
            proc_entry(
                700,
                1,
                "tritonserver",
                Some("/opt/tritonserver --port 8000"),
                None,
                1.0,
                None,
            ),
            proc_entry(
                800,
                1,
                "python",
                Some(
                    "python -m sglang.launch_server --trust-remote-code --model-path /models/deepseek-r1 --tp-size 8",
                ),
                None,
                1.0,
                None,
            ),
            proc_entry(
                900,
                1,
                "llama-server",
                Some(
                    "/opt/bin/llama-server -m /models/llama-3.1-8b-q8_0.gguf --alias chat --jinja -ngl 99 --port 8080",
                ),
                None,
                1.0,
                None,
            ),
        ];
        let gpu_procs: Vec<GpuProcess> = [(500, 0), (600, 1), (700, 2), (800, 3), (900, 4)]
            .into_iter()
            .map(|(pid, idx)| GpuProcess {
                pid,
                gpu_uuid: format!("GPU-{idx}"),
                ..GpuProcess::default()
            })
            .collect();
        let jobs = group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &host_procs);
        assert_eq!(jobs.len(), 5);
        assert_eq!(jobs[0].name, "torchrun run.py");
        assert_eq!(jobs[1].name, "vllm qwen3-32b");
        assert_eq!(jobs[2].name, "tritonserver");
        assert_eq!(jobs[3].name, "sglang deepseek-r1");
        assert_eq!(jobs[4].name, "llama-server llama-3.1-8b-q8_0.gguf");
    }

    #[test]
    fn median_only_outliers_require_three_gpus_and_twelve_point_gap() {
        let mut jobs = [make_n_rank_job(3), make_n_rank_job(2)];
        // GPU 0 is 13 points above the median. GPU 1 is exactly 12 points below.
        let medians = HashMap::from([(0, 0.25_f32), (1, 0.0), (2, 0.12)]);

        let outliers = detect_outliers(&mut jobs, &medians);
        assert_eq!(outliers, HashSet::from([0]));
        assert_eq!(jobs[0].outlier_gpus, vec![0]);
        assert!(jobs[1].outlier_gpus.is_empty());

        // When fewer than 3 GPUs have medians available, no outliers are marked.
        let sparse = HashMap::from([(0, 0.85_f32), (2, 0.10_f32)]);
        assert!(detect_outliers(&mut jobs, &sparse).is_empty());
        assert!(jobs[0].outlier_gpus.is_empty());
    }

    #[test]
    fn format_gpu_list_compacts_contiguous_runs() {
        assert_eq!(format_gpu_list(&[]), "");
        assert_eq!(format_gpu_list(&[5]), "5");
        assert_eq!(format_gpu_list(&[6, 7]), "6-7");
        assert_eq!(format_gpu_list(&[0, 1, 2, 3]), "0-3");
        assert_eq!(format_gpu_list(&[0, 1, 4, 6, 7, 8]), "0-1,4,6-8");
    }

    #[test]
    fn single_gpu_launcher_parent_qualifies_as_job_root() {
        let p =
            |pid, ppid, comm, cmd: Option<&str>| proc_entry(pid, ppid, comm, cmd, None, 0.5, None);
        let gpus = make_gpus(4);
        let host_procs = vec![
            p(10, 1, "slurmstepd", Some("slurmstepd: [1001.batch]")),
            p(
                500,
                10,
                "python",
                Some(
                    "/opt/venv/bin/python /opt/venv/bin/vllm serve /models/qwen3-8b --tp 1 --port 8001",
                ),
            ),
            p(501, 500, "VLLM::EngineCor", Some("VLLM::EngineCore")),
            p(20, 1, "slurmstepd", Some("slurmstepd: [1002.batch]")),
            p(
                600,
                20,
                "python",
                Some(
                    "python -m sglang.launch_server --model-path /models/llama-3.1-8b --tp-size 1 --port 8002",
                ),
            ),
            p(601, 600, "sglang::schedul", Some("sglang::scheduler")),
            p(700, 1, "vllm", None),
            p(701, 700, "VLLM::EngineCor", None),
            p(
                800,
                1,
                "python3",
                Some("python3 -m accelerate.commands.launch launch --num_processes 1 finetune.py"),
            ),
            p(
                801,
                800,
                "python3",
                Some("python3 -m deepspeed.launcher.runner --num_gpus 1 finetune.py"),
            ),
        ];
        let gpu_procs: Vec<GpuProcess> = [501_u32, 601, 701, 801]
            .into_iter()
            .enumerate()
            .map(|(i, pid)| GpuProcess {
                pid,
                gpu_uuid: format!("GPU-{i}"),
                gpu_instance: None,
                used_bytes: Some(40 << 30),
                share: Some(0.5),
                ..Default::default()
            })
            .collect();

        let jobs = group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &host_procs);
        assert_eq!(jobs.len(), 4);
        assert_eq!(jobs[0].root_pid, 500);
        assert!(!jobs[0].root_holds_gpu);
        assert_eq!(jobs[0].name, "vllm serve qwen3-8b");
        assert_eq!(jobs[0].ranks.len(), 1);
        assert_eq!(jobs[0].ranks[0].pid, 501);

        assert_eq!(jobs[1].root_pid, 600);
        assert!(!jobs[1].root_holds_gpu);
        assert_eq!(jobs[1].name, "sglang llama-3.1-8b");
        assert_eq!(jobs[1].ranks.len(), 1);
        assert_eq!(jobs[1].ranks[0].pid, 601);

        assert_eq!(jobs[2].root_pid, 700);
        assert_eq!(jobs[2].name, "vllm");

        assert_eq!(jobs[3].root_pid, 800);
        assert_eq!(jobs[3].name, "accelerate finetune.py");
    }

    fn make_four_rank_job() -> Job {
        let gpus = make_gpus(4);
        let mut host_procs = vec![proc_entry(
            1000,
            1,
            "torchrun",
            Some("torchrun train.py"),
            None,
            0.1,
            None,
        )];
        let mut gpu_procs = Vec::new();
        for g in 0..4_u32 {
            host_procs.push(proc_entry(
                1010 + g,
                1000,
                "python",
                None,
                Some(g),
                1.0,
                None,
            ));
            gpu_procs.push(GpuProcess {
                pid: 1010 + g,
                gpu_uuid: format!("GPU-{g}"),
                gpu_instance: None,
                used_bytes: Some(40 << 30),
                share: None,
                ..Default::default()
            });
        }
        group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &host_procs)
            .into_iter()
            .next()
            .unwrap()
    }

    #[test]
    fn analyze_job_stragglers_attributes_throttles_link_errors_and_stalls() {
        let peer = GpuPeerSignal {
            sm_active: Some(0.86),
            sm_clock_mhz: Some(1980),
            ..GpuPeerSignal::default()
        };

        // 1. Power-capped clock straggler.
        let mut jobs = vec![make_four_rank_job()];
        let mut sigs = HashMap::from([(0, peer), (1, peer), (2, peer), (3, peer)]);
        sigs.insert(
            2,
            GpuPeerSignal {
                sm_active: Some(0.52),
                sm_clock_mhz: Some(1410),
                throttle: PeerThrottle::PowerCap,
                ..peer
            },
        );
        let out = analyze_job_stragglers(&mut jobs, &sigs);
        assert!(out.contains(&2));
        assert_eq!(jobs[0].stragglers.len(), 1);
        assert_eq!(jobs[0].stragglers[0].gpu_index, 2);
        assert_eq!(jobs[0].stragglers[0].local_rank, Some(2));
        assert_eq!(jobs[0].stragglers[0].cause, StragglerCause::PowerCap);
        assert_eq!(jobs[0].stragglers[0].clock_mhz, Some((1410, 1980)));
        assert!(
            jobs[0].stragglers[0]
                .summary_clause()
                .contains("1410/1980 MHz")
        );

        // 2. Thermal throttle, clock deficit, NVLink errors, and load imbalance.
        for (sig, expected) in [
            (
                GpuPeerSignal {
                    sm_active: Some(0.50),
                    sm_clock_mhz: Some(1350),
                    throttle: PeerThrottle::ThermalOrHw,
                    ..peer
                },
                StragglerCause::ThermalThrottle,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.55),
                    sm_clock_mhz: Some(1500),
                    ..peer
                },
                StragglerCause::ClockDeficit,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.60),
                    has_link_errors: true,
                    ..peer
                },
                StragglerCause::LinkDegraded,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.65),
                    ..peer
                },
                StragglerCause::LoadImbalance,
            ),
        ] {
            sigs.insert(3, peer);
            sigs.insert(2, sig);
            analyze_job_stragglers(&mut jobs, &sigs);
            assert_eq!(jobs[0].stragglers[0].cause, expected);
        }
    }

    #[test]
    fn analyze_job_stragglers_detects_spin_wait_peers_and_stretched_compute() {
        let mut jobs = vec![make_four_rank_job()];
        let spin_peer = GpuPeerSignal {
            sm_active: Some(0.061),
            sm_clock_mhz: Some(1980),
            spin_waiting: true,
            ..GpuPeerSignal::default()
        };

        // 8-channel NCCL spin-wait (6.1% SM) on GPUs 0..3 while GPU 3 rank is stalled at 0%.
        let mut sigs = HashMap::from([
            (0, spin_peer),
            (1, spin_peer),
            (2, spin_peer),
            (
                3,
                GpuPeerSignal {
                    sm_active: Some(0.0),
                    sm_clock_mhz: Some(1980),
                    spin_waiting: false,
                    ..GpuPeerSignal::default()
                },
            ),
        ]);
        let out = analyze_job_stragglers(&mut jobs, &sigs);
        assert!(out.contains(&3));
        assert_eq!(jobs[0].spin_wait_gpus, vec![0, 1, 2]);
        assert_eq!(jobs[0].stragglers.len(), 1);
        assert_eq!(jobs[0].stragglers[0].gpu_index, 3);
        assert_eq!(jobs[0].stragglers[0].cause, StragglerCause::RankStalled);

        // Stretched compute: GPU 1 stays at 85% SM while GPUs 0, 2, 3 spin-wait at 12%.
        let spin12 = GpuPeerSignal {
            sm_active: Some(0.12),
            ..spin_peer
        };
        sigs = HashMap::from([
            (0, spin12),
            (
                1,
                GpuPeerSignal {
                    sm_active: Some(0.85),
                    sm_clock_mhz: Some(1980),
                    spin_waiting: false,
                    ..GpuPeerSignal::default()
                },
            ),
            (2, spin12),
            (3, spin12),
        ]);
        analyze_job_stragglers(&mut jobs, &sigs);
        assert_eq!(jobs[0].stragglers.len(), 1);
        assert_eq!(jobs[0].stragglers[0].gpu_index, 1);
        assert_eq!(
            jobs[0].stragglers[0].cause,
            StragglerCause::BusyWhilePeersWait
        );

        // Stretched compute due to thermal/power/clock throttle, and non-straggler high-SM boost.
        let active_peer = GpuPeerSignal {
            sm_active: Some(0.60),
            sm_clock_mhz: Some(1980),
            ..GpuPeerSignal::default()
        };
        for (sig, expected) in [
            (
                GpuPeerSignal {
                    sm_active: Some(0.85),
                    throttle: PeerThrottle::ThermalOrHw,
                    ..active_peer
                },
                Some(StragglerCause::ThermalThrottle),
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.85),
                    throttle: PeerThrottle::PowerCap,
                    ..active_peer
                },
                Some(StragglerCause::PowerCap),
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.85),
                    sm_clock_mhz: Some(1500),
                    ..active_peer
                },
                Some(StragglerCause::ClockDeficit),
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.85),
                    ..active_peer
                },
                None,
            ),
        ] {
            sigs = HashMap::from([
                (0, active_peer),
                (1, sig),
                (2, active_peer),
                (3, active_peer),
            ]);
            let outliers = analyze_job_stragglers(&mut jobs, &sigs);
            assert!(outliers.contains(&1));
            assert_eq!(jobs[0].stragglers.first().map(|s| s.cause), expected);
        }
    }

    #[test]
    fn group_jobs_merges_slurm_ranks_and_launcher_shell_wrappers() {
        let gpus = make_gpus(8);

        // 1. Direct Slurm srun/slurmstepd MPMD (8 python ranks directly under slurmstepd).
        let mut slurm_hosts = vec![proc_entry(
            100,
            1,
            "slurmstepd",
            Some("slurmstepd: [48291.0]"),
            None,
            0.0,
            None,
        )];
        let mut slurm_gpu_procs = Vec::new();
        for r in 0..8_u32 {
            let pid = 2100 + r;
            slurm_hosts.push(proc_entry(
                pid,
                100,
                "python3",
                Some("python3 megatron_pretrain.py --bf16"),
                Some(r),
                4.0,
                None,
            ));
            slurm_gpu_procs.push(GpuProcess {
                pid,
                gpu_uuid: format!("GPU-{r}"),
                gpu_instance: None,
                used_bytes: Some(60 << 30),
                share: None,
                ..Default::default()
            });
        }
        let slurm_jobs = group_jobs(&gpus, &ProcessList::Listed(slurm_gpu_procs), &slurm_hosts);
        assert_eq!(slurm_jobs.len(), 1);
        assert_eq!(slurm_jobs[0].gpus.len(), 8);
        assert_eq!(slurm_jobs[0].name, "python3 megatron_pretrain.py");

        // 2. Per-rank bash wrapper under torchrun (--no-python ./run_rank.sh).
        let mut wrap_hosts = vec![proc_entry(
            300,
            1,
            "torchrun",
            Some("torchrun --nproc_per_node=4 --no-python ./run_rank.sh"),
            None,
            0.1,
            None,
        )];
        let mut wrap_gpu_procs = Vec::new();
        for r in 0..4_u32 {
            let sh_pid = 310 + r;
            let py_pid = 320 + r;
            wrap_hosts.push(proc_entry(
                sh_pid,
                300,
                "bash",
                Some("/bin/bash ./run_rank.sh"),
                Some(r),
                0.0,
                None,
            ));
            wrap_hosts.push(proc_entry(
                py_pid,
                sh_pid,
                "python3",
                Some("python3 train.py"),
                Some(r),
                4.0,
                None,
            ));
            wrap_gpu_procs.push(GpuProcess {
                pid: py_pid,
                gpu_uuid: format!("GPU-{r}"),
                gpu_instance: None,
                used_bytes: Some(40 << 30),
                share: None,
                ..Default::default()
            });
        }
        let wrap_jobs = group_jobs(
            &gpus[..4],
            &ProcessList::Listed(wrap_gpu_procs),
            &wrap_hosts,
        );
        assert_eq!(wrap_jobs.len(), 1);
        assert_eq!(wrap_jobs[0].root_pid, 300);
        assert_eq!(wrap_jobs[0].gpus, vec![0, 1, 2, 3]);
    }

    #[test]
    fn nearby_unmapped_pids_do_not_establish_a_shared_job() {
        let gpus = make_gpus(4);
        for used_bytes in [None, Some(50 << 30)] {
            let processes = ProcessList::Listed(
                (0..4)
                    .map(|r| GpuProcess {
                        pid: 184_520 + r,
                        gpu_uuid: format!("GPU-{r}"),
                        used_bytes,
                        ..GpuProcess::default()
                    })
                    .collect(),
            );
            let jobs = group_jobs(&gpus, &processes, &[]);
            assert_eq!(jobs.len(), 4);
            assert!(jobs.iter().all(|job| job.ranks.len() == 1));
        }
    }

    #[test]
    fn commands_with_one_spawner_keep_their_own_roots() {
        use std::time::{Duration, SystemTime};

        use crate::model::{AlertKey, Model};
        use crate::snapshot::{HostSample, Reading, Snapshot};

        let mut gpus = make_gpus(6);
        for gpu in &mut gpus {
            gpu.prof.sm_active = Reading::Value(if gpu.index % 3 == 2 { 0.01 } else { 0.9 });
        }
        let mut host = vec![proc_entry(42, 1, "slurmstepd", None, None, 0.0, None)];
        let mut processes = Vec::new();
        for i in 0..6 {
            let cmd = if i < 3 {
                "python train.py"
            } else {
                "python serve.py"
            };
            host.push(proc_entry(
                101 + i,
                42,
                "python",
                Some(cmd),
                Some(i % 3),
                0.0,
                None,
            ));
            processes.push(GpuProcess {
                pid: 101 + i,
                gpu_uuid: format!("GPU-{i}"),
                ..GpuProcess::default()
            });
        }
        for group in processes.chunks(3) {
            let solo = group_jobs(&gpus, &ProcessList::Listed(group.to_vec()), &host);
            assert_eq!(solo.len(), 1);
            assert_eq!(solo[0].root_pid, group[0].pid);
        }
        let mut model = Model::new();
        for sec in 0..=45 {
            let with_sibling = (10..45).contains(&sec);
            let visible = if with_sibling {
                &processes[..]
            } else {
                &processes[..3]
            };
            model.ingest(Snapshot {
                taken_at: SystemTime::UNIX_EPOCH + Duration::from_secs(sec),
                gpus: gpus.clone(),
                processes: ProcessList::Listed(visible.iter().rev().cloned().collect()),
                host: HostSample {
                    procs: host.clone(),
                    ..HostSample::default()
                },
                ..Snapshot::default()
            });
            assert_eq!(model.job_for_gpu(0).unwrap().root_pid, 101);
            assert_eq!(
                model.job_for_gpu(3).map(|j| j.root_pid),
                with_sibling.then_some(104)
            );
            let stalled = |pid| {
                model.alerts().iter().any(|a| {
                a.active && matches!(a.key, AlertKey::JobStraggler { root_pid, .. } if root_pid == pid)
            })
            };
            assert_eq!(stalled(101), sec >= 30);
            assert_eq!(stalled(104), (40..45).contains(&sec));
        }
    }

    fn make_n_rank_job(n: u32) -> Job {
        let gpus = make_gpus(n);
        let mut host_procs = vec![proc_entry(
            1000,
            1,
            "torchrun",
            Some("torchrun train.py"),
            None,
            0.1,
            None,
        )];
        let mut gpu_procs = Vec::new();
        for g in 0..n {
            host_procs.push(proc_entry(
                1010 + g,
                1000,
                "python",
                None,
                Some(g),
                1.0,
                None,
            ));
            gpu_procs.push(GpuProcess {
                pid: 1010 + g,
                gpu_uuid: format!("GPU-{g}"),
                gpu_instance: None,
                used_bytes: Some(40 << 30),
                share: None,
                ..Default::default()
            });
        }
        group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &host_procs)
            .into_iter()
            .next()
            .unwrap()
    }

    #[test]
    fn stragglers_handle_clock_gate_uniform_power_cap_pcie_and_two_gpu_faults() {
        let peer = GpuPeerSignal {
            sm_active: Some(0.82),
            sm_clock_mhz: Some(1980),
            pcie_link_score: Some(80),
            ..GpuPeerSignal::default()
        };

        // 1. 32% clock-throttled rank caught even when overlapped NCCL keeps SM delta < 12% (+8%).
        let mut jobs = vec![make_n_rank_job(4)];
        let mut sigs = HashMap::from([(0, peer), (1, peer), (2, peer), (3, peer)]);
        sigs.insert(
            3,
            GpuPeerSignal {
                sm_active: Some(0.90),
                sm_clock_mhz: Some(1350),
                throttle: PeerThrottle::PowerCap,
                ..peer
            },
        );
        analyze_job_stragglers(&mut jobs, &sigs);
        assert_eq!(jobs[0].stragglers.len(), 1);
        assert_eq!(jobs[0].stragglers[0].gpu_index, 3);
        assert_eq!(jobs[0].stragglers[0].cause, StragglerCause::PowerCap);

        // 2. Node-wide uniform 550W power cap (all GPUs at 1785 MHz) does NOT mask NVLink errors.
        let capped_peer = GpuPeerSignal {
            sm_active: Some(0.85),
            sm_clock_mhz: Some(1785),
            throttle: PeerThrottle::PowerCap,
            ..peer
        };
        sigs = HashMap::from([
            (0, capped_peer),
            (1, capped_peer),
            (
                2,
                GpuPeerSignal {
                    sm_active: Some(0.55),
                    has_link_errors: true,
                    ..capped_peer
                },
            ),
            (3, capped_peer),
        ]);
        analyze_job_stragglers(&mut jobs, &sigs);
        assert_eq!(jobs[0].stragglers[0].cause, StragglerCause::LinkDegraded);

        // 3. PCIe downgrade (Gen3 x4 = 12 vs Gen5 x16 = 80) attributed to PcieDegraded.
        sigs = HashMap::from([
            (0, peer),
            (1, peer),
            (2, peer),
            (
                3,
                GpuPeerSignal {
                    sm_active: Some(0.52),
                    pcie_link_score: Some(12),
                    pcie_replay_delta: 40,
                    ..peer
                },
            ),
        ]);
        analyze_job_stragglers(&mut jobs, &sigs);
        assert_eq!(jobs[0].stragglers[0].cause, StragglerCause::PcieDegraded);

        // 4. 2-GPU deadlock & clock deficit catch culprit instead of blaming waiting victim.
        let mut two = vec![make_n_rank_job(2)];
        let two_sigs = HashMap::from([
            (
                0,
                GpuPeerSignal {
                    sm_active: Some(0.0),
                    sm_clock_mhz: Some(1980),
                    ..GpuPeerSignal::default()
                },
            ),
            (
                1,
                GpuPeerSignal {
                    sm_active: Some(0.12),
                    sm_clock_mhz: Some(1980),
                    spin_waiting: true,
                    ..GpuPeerSignal::default()
                },
            ),
        ]);
        analyze_job_stragglers(&mut two, &two_sigs);
        assert_eq!(two[0].stragglers.len(), 1);
        assert_eq!(two[0].stragglers[0].gpu_index, 0);
        assert_eq!(two[0].stragglers[0].cause, StragglerCause::RankStalled);
    }

    #[test]
    fn stragglers_guard_bimodal_splits_pp_gradients_moe_skew_and_periodic_stalls() {
        let peer = GpuPeerSignal {
            sm_active: Some(0.90),
            sm_clock_mhz: Some(1980),
            idle_fraction_30s: Some(0.0),
            mean_sm_30s: Some(0.90),
            ..GpuPeerSignal::default()
        };

        // 1. 4-vs-4 bimodal split (4 SpinWait @ 12%, 4 Compute @ 90%) does NOT mark 8/8 stragglers.
        let mut bimodal = vec![make_n_rank_job(8)];
        let mut b_sigs = HashMap::new();
        for g in 0..8_u32 {
            b_sigs.insert(
                g,
                if g < 4 {
                    GpuPeerSignal {
                        sm_active: Some(0.12),
                        spin_waiting: true,
                        ..peer
                    }
                } else {
                    peer
                },
            );
        }
        let b_out = analyze_job_stragglers(&mut bimodal, &b_sigs);
        assert!(b_out.is_empty());
        assert!(bimodal[0].stragglers.is_empty());
        assert_eq!(bimodal[0].spin_wait_gpus, vec![0, 1, 2, 3]);

        // 2. PP=8 smooth 1F1B gradient [55, 68, 80, 82, 82, 80, 68, 55] -> 0 false stragglers.
        let mut pp = vec![make_n_rank_job(8)];
        let pp_sms = [0.55, 0.68, 0.80, 0.82, 0.82, 0.80, 0.68, 0.55];
        let pp_sigs: HashMap<u32, GpuPeerSignal> = (0..8_u32)
            .map(|g| {
                (
                    g,
                    GpuPeerSignal {
                        sm_active: Some(pp_sms[g as usize]),
                        ..peer
                    },
                )
            })
            .collect();
        assert!(analyze_job_stragglers(&mut pp, &pp_sigs).is_empty());
        assert!(pp[0].stragglers.is_empty());

        // 3. MoE EP=8 token skew [72 x 6, 94 hot rank 6, 52 cold rank 7] blames overloaded rank 6.
        let mut moe = vec![make_n_rank_job(8)];
        let moe_sms = [0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.94, 0.52];
        let moe_sigs: HashMap<u32, GpuPeerSignal> = (0..8_u32)
            .map(|g| {
                (
                    g,
                    GpuPeerSignal {
                        sm_active: Some(moe_sms[g as usize]),
                        ..peer
                    },
                )
            })
            .collect();
        analyze_job_stragglers(&mut moe, &moe_sigs);
        assert_eq!(moe[0].stragglers.len(), 1);
        assert_eq!(moe[0].stragglers[0].gpu_index, 6);
        assert_eq!(moe[0].stragglers[0].cause, StragglerCause::LoadImbalance);

        // 4. Periodic 4s/12s stall (median 90% everywhere, but rank 3 idle_fraction_30s = 33.3%).
        let mut periodic = vec![make_n_rank_job(8)];
        let mut periodic_sigs: HashMap<u32, GpuPeerSignal> =
            (0..8_u32).map(|g| (g, peer)).collect();
        periodic_sigs.insert(
            3,
            GpuPeerSignal {
                idle_fraction_30s: Some(0.333),
                mean_sm_30s: Some(0.60),
                ..peer
            },
        );
        analyze_job_stragglers(&mut periodic, &periodic_sigs);
        assert_eq!(periodic[0].stragglers.len(), 1);
        assert_eq!(periodic[0].stragglers[0].gpu_index, 3);
        assert_eq!(periodic[0].stragglers[0].cause, StragglerCause::RankStalled);
    }

    #[test]
    fn round2_p8_idle_clocks_multitenant_isolation_and_bimodal_deadlocks() {
        let peer = GpuPeerSignal {
            sm_active: Some(0.88),
            sm_clock_mhz: Some(1980),
            ..GpuPeerSignal::default()
        };

        // 1. P8 idle downclock (0% SM @ 345 MHz) on 8-GPU hang -> RankStalled (NOT ClockDeficit),
        // and on 2-GPU single-rank eval (GPU 0 @ 85%, GPU 1 @ 0% / 345 MHz, no spin-wait) -> empty.
        let mut hang8 = vec![make_n_rank_job(8)];
        let mut h_sigs: HashMap<u32, GpuPeerSignal> = (0..8_u32).map(|g| (g, peer)).collect();
        h_sigs.insert(
            3,
            GpuPeerSignal {
                sm_active: Some(0.0),
                sm_clock_mhz: Some(345),
                ..GpuPeerSignal::default()
            },
        );
        analyze_job_stragglers(&mut hang8, &h_sigs);
        assert_eq!(hang8[0].stragglers[0].cause, StragglerCause::RankStalled);

        let mut eval2 = vec![make_n_rank_job(2)];
        let e2_sigs = HashMap::from([
            (0, peer),
            (
                1,
                GpuPeerSignal {
                    sm_active: Some(0.0),
                    sm_clock_mhz: Some(345),
                    ..GpuPeerSignal::default()
                },
            ),
        ]);
        analyze_job_stragglers(&mut eval2, &e2_sigs);
        assert!(eval2[0].stragglers.is_empty());

        // 2. 2-GPU stretched NVLink errors (GPU 0 @ 88% + link errors while GPU 1 spin-waits @ 12%).
        let mut tp2 = vec![make_n_rank_job(2)];
        let tp2_sigs = HashMap::from([
            (
                0,
                GpuPeerSignal {
                    has_link_errors: true,
                    ..peer
                },
            ),
            (
                1,
                GpuPeerSignal {
                    sm_active: Some(0.12),
                    sm_clock_mhz: Some(1980),
                    spin_waiting: true,
                    ..GpuPeerSignal::default()
                },
            ),
        ]);
        analyze_job_stragglers(&mut tp2, &tp2_sigs);
        assert_eq!(tp2[0].stragglers.len(), 1);
        assert_eq!(tp2[0].stragglers[0].gpu_index, 0);
        assert_eq!(tp2[0].stragglers[0].cause, StragglerCause::LinkDegraded);

        // 3. 4-vs-4 NUMA0 CPU deadlock (4 dead @ 0% SM, 4 active @ 90% SM) flags the 4 dead ranks.
        let mut numa = vec![make_n_rank_job(8)];
        let numa_sigs: HashMap<u32, GpuPeerSignal> = (0..8_u32)
            .map(|g| {
                (
                    g,
                    if g < 4 {
                        GpuPeerSignal {
                            sm_active: Some(0.0),
                            sm_clock_mhz: Some(345),
                            ..GpuPeerSignal::default()
                        }
                    } else {
                        peer
                    },
                )
            })
            .collect();
        analyze_job_stragglers(&mut numa, &numa_sigs);
        assert_eq!(numa[0].stragglers.len(), 4);
        assert!(
            numa[0]
                .stragglers
                .iter()
                .all(|s| s.cause == StragglerCause::RankStalled)
        );
    }

    #[test]
    fn round2_bimodal_hardware_fault_variants_attribute_each_cause() {
        let peer = GpuPeerSignal {
            sm_active: Some(0.88),
            sm_clock_mhz: Some(1980),
            ..GpuPeerSignal::default()
        };

        // Bimodal hardware faults (thermal, power, clock, NVLink, PCIe).
        for (low_sig, expected) in [
            (
                GpuPeerSignal {
                    sm_active: Some(0.35),
                    sm_clock_mhz: Some(1200),
                    throttle: PeerThrottle::ThermalOrHw,
                    ..GpuPeerSignal::default()
                },
                StragglerCause::ThermalThrottle,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.35),
                    sm_clock_mhz: Some(1200),
                    throttle: PeerThrottle::PowerCap,
                    ..GpuPeerSignal::default()
                },
                StragglerCause::PowerCap,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.35),
                    sm_clock_mhz: Some(1200),
                    ..GpuPeerSignal::default()
                },
                StragglerCause::ClockDeficit,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.35),
                    sm_clock_mhz: Some(1980),
                    has_link_errors: true,
                    ..GpuPeerSignal::default()
                },
                StragglerCause::LinkDegraded,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.35),
                    sm_clock_mhz: Some(1980),
                    pcie_replay_delta: 25,
                    ..GpuPeerSignal::default()
                },
                StragglerCause::PcieDegraded,
            ),
        ] {
            let mut bm = vec![make_n_rank_job(4)];
            let bm_sigs = HashMap::from([(0, low_sig), (1, low_sig), (2, peer), (3, peer)]);
            analyze_job_stragglers(&mut bm, &bm_sigs);
            assert_eq!(bm[0].stragglers.len(), 2);
            assert_eq!(bm[0].stragglers[0].cause, expected);
        }
    }

    #[test]
    fn round2_container_local_rank_cohorts_and_two_gpu_clock_pcie_branches() {
        let gpus = make_gpus(3);
        // Shared container: 2 ranks with LOCAL_RANK merge, while independent sweep (local_rank=None) stays separate.
        let mut c_hosts = Vec::new();
        let mut c_gprocs = Vec::new();
        for (i, lr) in [(0_u32, Some(0)), (1, Some(1)), (2, None)] {
            let mut p = proc_entry(
                900 + i,
                1,
                "python3",
                Some("python3 train.py"),
                lr,
                2.0,
                None,
            );
            p.container = Some("ctr-abc123".to_owned());
            c_hosts.push(p);
            c_gprocs.push(GpuProcess {
                pid: 900 + i,
                gpu_uuid: format!("GPU-{i}"),
                gpu_instance: None,
                used_bytes: Some(30 << 30),
                share: None,
                ..Default::default()
            });
        }
        let c_jobs = group_jobs(&gpus, &ProcessList::Listed(c_gprocs), &c_hosts);
        assert_eq!(c_jobs.len(), 2);
        assert_eq!(c_jobs[0].gpus, vec![0, 1]);
        assert_eq!(c_jobs[1].gpus, vec![2]);

        // 2-GPU thermal/power/clock and PCIe branches.
        let hi = GpuPeerSignal {
            sm_active: Some(0.88),
            sm_clock_mhz: Some(1980),
            pcie_link_score: Some(80),
            ..GpuPeerSignal::default()
        };
        for (s0, expected) in [
            (
                GpuPeerSignal {
                    sm_clock_mhz: Some(1200),
                    throttle: PeerThrottle::ThermalOrHw,
                    ..hi
                },
                StragglerCause::ThermalThrottle,
            ),
            (
                GpuPeerSignal {
                    sm_clock_mhz: Some(1200),
                    throttle: PeerThrottle::PowerCap,
                    ..hi
                },
                StragglerCause::PowerCap,
            ),
            (
                GpuPeerSignal {
                    sm_active: Some(0.50),
                    pcie_link_score: Some(12),
                    ..hi
                },
                StragglerCause::PcieDegraded,
            ),
        ] {
            let mut two = vec![make_n_rank_job(2)];
            analyze_job_stragglers(&mut two, &HashMap::from([(0, s0), (1, hi)]));
            assert_eq!(two[0].stragglers[0].cause, expected);
        }
    }

    #[test]
    fn bimodal_disaggregated_moe_multihot_and_pp_vs_fsdp_classification() {
        let sig_sm = |sm: f32| GpuPeerSignal {
            sm_active: Some(sm),
            sm_clock_mhz: Some(1980),
            idle_fraction_30s: Some(0.0),
            mean_sm_30s: Some(sm),
            ..GpuPeerSignal::default()
        };
        // S08 (2P+6D), S09 (6P+2D), S11 (4+4 with 17% spread), S18 (PP=4), S19 (PP=8) -> 0 stragglers.
        for sms in [
            &[0.90_f32, 0.90, 0.38, 0.38, 0.38, 0.38, 0.38, 0.38][..],
            &[0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.38, 0.38],
            &[0.85, 0.86, 0.87, 0.88, 0.34, 0.40, 0.46, 0.51],
            &[0.52, 0.62, 0.72, 0.82],
            &[0.48, 0.54, 0.59, 0.65, 0.70, 0.75, 0.80, 0.84],
        ] {
            let n = u32::try_from(sms.len()).unwrap();
            let mut jobs = vec![make_n_rank_job(n)];
            let sigs: HashMap<u32, GpuPeerSignal> = sms
                .iter()
                .enumerate()
                .map(|(i, &sm)| (u32::try_from(i).unwrap(), sig_sm(sm)))
                .collect();
            analyze_job_stragglers(&mut jobs, &sigs);
            assert!(
                jobs[0].stragglers.is_empty(),
                "sms={sms:?} -> {:?}",
                jobs[0].stragglers
            );
            assert!(jobs[0].outlier_gpus.len() <= sms.len() / 2);
        }

        // S16 (2-of-8 MoE @ 82%), S17 (3-of-8 MoE @ 92%), S20 (FSDP 63% vs 76..86%) -> caught!
        for (sms, expected_len) in [
            (
                &[0.55_f32, 0.55, 0.55, 0.55, 0.55, 0.55, 0.82, 0.82][..],
                2usize,
            ),
            (&[0.55, 0.55, 0.55, 0.55, 0.55, 0.92, 0.92, 0.92], 3),
            (&[0.76, 0.78, 0.80, 0.63, 0.82, 0.84, 0.85, 0.86], 1),
        ] {
            let mut jobs = vec![make_n_rank_job(8)];
            let sigs: HashMap<u32, GpuPeerSignal> = sms
                .iter()
                .enumerate()
                .map(|(i, &sm)| (u32::try_from(i).unwrap(), sig_sm(sm)))
                .collect();
            analyze_job_stragglers(&mut jobs, &sigs);
            assert_eq!(jobs[0].stragglers.len(), expected_len, "sms={sms:?}");
        }
    }

    #[test]
    fn bimodal_spin_exploit_three_gpu_thermal_and_bimodal_periodic_stall_caught() {
        let base = GpuPeerSignal {
            sm_active: Some(0.86),
            sm_clock_mhz: Some(1980),
            idle_fraction_30s: Some(0.0),
            mean_sm_30s: Some(0.86),
            ..GpuPeerSignal::default()
        };
        // S13: 5 SpinWait + 3 busy -> BusyWhilePeersWait on GPUs 5, 6, 7.
        let mut s13 = vec![make_n_rank_job(8)];
        let sigs13: HashMap<u32, GpuPeerSignal> = (0..8_u32)
            .map(|g| {
                if g < 5 {
                    (
                        g,
                        GpuPeerSignal {
                            sm_active: Some(0.12),
                            spin_waiting: true,
                            ..base
                        },
                    )
                } else {
                    (g, base)
                }
            })
            .collect();
        analyze_job_stragglers(&mut s13, &sigs13);
        assert_eq!(s13[0].stragglers.len(), 3);
        assert!(
            s13[0]
                .stragglers
                .iter()
                .all(|s| s.cause == StragglerCause::BusyWhilePeersWait)
        );

        // S14: 3 HW_THERMAL at 1720 MHz (-13.1%) & 45% SM -> 3 ThermalThrottle stragglers.
        let mut s14 = vec![make_n_rank_job(8)];
        let sigs14: HashMap<u32, GpuPeerSignal> = (0..8_u32)
            .map(|g| {
                if g >= 5 {
                    (
                        g,
                        GpuPeerSignal {
                            sm_active: Some(0.45),
                            sm_clock_mhz: Some(1720),
                            throttle: PeerThrottle::ThermalOrHw,
                            ..base
                        },
                    )
                } else {
                    (g, base)
                }
            })
            .collect();
        analyze_job_stragglers(&mut s14, &sigs14);
        assert_eq!(s14[0].stragglers.len(), 3);

        // S15: 4+4 bimodal + periodic stall on GPU 7 -> RankStalled.
        let mut s15 = vec![make_n_rank_job(8)];
        let sigs15: HashMap<u32, GpuPeerSignal> = (0..8_u32)
            .map(|g| {
                if g < 4 {
                    (
                        g,
                        GpuPeerSignal {
                            sm_active: Some(0.48),
                            ..base
                        },
                    )
                } else if g == 7 {
                    (
                        g,
                        GpuPeerSignal {
                            idle_fraction_30s: Some(0.40),
                            mean_sm_30s: Some(0.51),
                            ..base
                        },
                    )
                } else {
                    (g, base)
                }
            })
            .collect();
        analyze_job_stragglers(&mut s15, &sigs15);
        assert!(s15[0].stragglers.iter().any(|s| s.gpu_index == 7));
    }

    #[test]
    fn nvlink_bidirectional_magnitude_ring_slurm_sweep_and_mps_isolation() {
        let base = GpuPeerSignal {
            sm_active: Some(0.86),
            sm_clock_mhz: Some(1980),
            ..GpuPeerSignal::default()
        };
        // S22: 2-GPU bidirectional NVLink errors + S25: 2-GPU ThermalOrHw with -6% clock drop.
        let mut two_nvl = vec![make_n_rank_job(2)];
        analyze_job_stragglers(
            &mut two_nvl,
            &HashMap::from([
                (
                    0,
                    GpuPeerSignal {
                        has_link_errors: true,
                        nvlink_error_score: 1200,
                        ..base
                    },
                ),
                (
                    1,
                    GpuPeerSignal {
                        sm_active: Some(0.52),
                        has_link_errors: true,
                        nvlink_error_score: 2400,
                        ..base
                    },
                ),
            ]),
        );
        assert_eq!(two_nvl[0].stragglers[0].cause, StragglerCause::LinkDegraded);

        let mut two_hbm = vec![make_n_rank_job(2)];
        analyze_job_stragglers(
            &mut two_hbm,
            &HashMap::from([
                (0, base),
                (
                    1,
                    GpuPeerSignal {
                        sm_active: Some(0.44),
                        sm_clock_mhz: Some(1860),
                        throttle: PeerThrottle::ThermalOrHw,
                        ..base
                    },
                ),
            ]),
        );
        assert_eq!(
            two_hbm[0].stragglers[0].cause,
            StragglerCause::ThermalThrottle
        );

        // S23: 1-replay noise on 4 peers vs 60,000 CRC/min on GPU 2 -> LinkDegraded.
        let mut s23 = vec![make_n_rank_job(8)];
        let sigs23: HashMap<u32, GpuPeerSignal> = (0..8_u32)
            .map(|g| {
                if g == 2 {
                    (
                        g,
                        GpuPeerSignal {
                            sm_active: Some(0.52),
                            has_link_errors: true,
                            nvlink_error_score: 240_000,
                            ..base
                        },
                    )
                } else if g < 5 {
                    (
                        g,
                        GpuPeerSignal {
                            has_link_errors: true,
                            nvlink_error_score: 2,
                            ..base
                        },
                    )
                } else {
                    (g, base)
                }
            })
            .collect();
        analyze_job_stragglers(&mut s23, &sigs23);
        assert_eq!(s23[0].stragglers[0].cause, StragglerCause::LinkDegraded);
    }

    #[test]
    fn slurm_shell_sweeps_stay_isolated_from_distributed_cohorts() {
        let gpus = make_gpus(4);
        let mut sweep_hosts = vec![
            proc_entry(
                100,
                1,
                "slurmstepd",
                Some("slurmstepd: [90.0]"),
                None,
                0.0,
                None,
            ),
            proc_entry(
                110,
                100,
                "bash",
                Some("/bin/bash ./sweep.sh"),
                None,
                0.0,
                None,
            ),
        ];
        let mut sweep_gpu_procs = Vec::new();
        for i in 0..4_u32 {
            sweep_hosts.push(proc_entry(
                7300 + i,
                110,
                "python3",
                Some(&format!("python3 sweep.py --lr 1e-{i}")),
                None,
                1.0,
                None,
            ));
            sweep_gpu_procs.push(GpuProcess {
                pid: 7300 + i,
                gpu_uuid: format!("GPU-{i}"),
                gpu_instance: None,
                used_bytes: Some(20 << 30),
                share: None,
                ..Default::default()
            });
        }
        assert_eq!(
            group_jobs(&gpus, &ProcessList::Listed(sweep_gpu_procs), &sweep_hosts).len(),
            4
        );
    }

    #[test]
    fn aggregates_rank_mean_encoder_and_decoder_shares() {
        let gpus = make_gpus(2);
        let hosts = vec![
            proc_entry(1, 0, "systemd", Some("/sbin/init"), None, 0.0, None),
            proc_entry(500, 1, "ffmpeg", Some("ffmpeg -i in.mp4"), None, 1.5, None),
        ];
        let gpu_procs = vec![
            GpuProcess {
                pid: 500,
                gpu_uuid: "GPU-0".to_owned(),
                gpu_instance: None,
                used_bytes: Some(4 << 30),
                share: Some(0.20),
                enc_share: Some(0.40),
                dec_share: Some(0.80),
            },
            GpuProcess {
                pid: 500,
                gpu_uuid: "GPU-1".to_owned(),
                gpu_instance: None,
                used_bytes: Some(4 << 30),
                share: Some(0.60),
                enc_share: None,
                dec_share: Some(0.20),
            },
        ];
        let jobs = group_jobs(&gpus, &ProcessList::Listed(gpu_procs), &hosts);
        assert_eq!(jobs.len(), 1);
        let rank = &jobs[0].ranks[0];
        assert!((rank.mean_share.unwrap() - 0.40).abs() < 1e-6);
        assert!((rank.mean_enc_share.unwrap() - 0.40).abs() < 1e-6);
        assert!((rank.mean_dec_share.unwrap() - 0.50).abs() < 1e-6);
    }
}
