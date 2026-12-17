// src/source/demo/host.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Host metrics, `InfiniBand` `NIC`s, `NUMA`/`PCIe` topology, and process trees.

use crate::cli::Scenario;
use crate::snapshot::{
    GpuProcess, HostSample, NicKind, NicSample, ProcInfo, ProcessList, TopoEntry, Topology,
};

use super::DemoConfig;
use super::gpu::{
    GIB, SynthesizedGpu, infer_replica_count, infer_replica_for_slot, is_mig_slot,
    is_train_stalled, job_start_slot,
};
use super::rng::Rng;

const MIB: u64 = 1 << 20;
const HOST_CORES: u32 = 112;
const HOST_RAM_TOTAL_GIB: u64 = 2048;
const TRAIN_RAM_USED_GIB: u64 = 412;
const INFER_RAM_USED_GIB: u64 = 96;
const IB_RATE_BYTES_PER_S: f64 = 50.0e9;
const WORKERS_PER_RANK: u32 = 8;

const MIG_MODELS: [&str; 7] = ["bert", "resnet", "whisper", "clip", "yolo", "t5", "idle"];
const SWITCH_BDFS: [&str; 4] = [
    "0000:16:00.0",
    "0000:38:00.0",
    "0000:98:00.0",
    "0000:b8:00.0",
];

/// Builds [`HostSample`] and [`ProcessList`] matching the synthesized GPUs for `tick`.
pub(super) fn sample_host_and_processes(
    config: DemoConfig,
    tick: u64,
    gpus: &[SynthesizedGpu],
    replica_loads: &[f32; 4],
    rng: &mut Rng,
) -> (HostSample, ProcessList) {
    let stalled = is_train_stalled(tick);
    let job_start = job_start_slot(config);
    let has_job_gpus = config.gpus > job_start;
    let avg_load = average_active_load(config, replica_loads);

    let (cpu_busy, disk_read_bytes_per_s, disk_write_bytes_per_s) =
        match (config.scenario, has_job_gpus) {
            (Scenario::Train, true) => {
                if stalled {
                    (
                        (0.12 + rng.signed_f32() * 0.02).clamp(0.08, 0.16),
                        (0.10 + rng.signed_f64() * 0.03).max(0.02) * 1.0e9,
                        (9.6 + rng.signed_f64() * 0.8).max(8.6) * 1.0e9,
                    )
                } else {
                    (
                        (0.38 + rng.signed_f32() * 0.04).clamp(0.32, 0.44),
                        (1.2 + rng.signed_f64() * 0.2).max(0.8) * 1.0e9,
                        (0.10 + rng.signed_f64() * 0.03).max(0.04) * 1.0e9,
                    )
                }
            }
            (Scenario::Infer, true) | (_, false) => (
                (0.10 + 0.15 * avg_load + rng.signed_f32() * 0.02).clamp(0.06, 0.35),
                0.01e9,
                0.02e9,
            ),
        };

    let ram_used_bytes = match config.scenario {
        Scenario::Train => TRAIN_RAM_USED_GIB * GIB,
        Scenario::Infer => INFER_RAM_USED_GIB * GIB,
    };

    let (nics, topology) = build_nics_and_topology(config, stalled, gpus, replica_loads, rng);
    let (procs, gpu_procs) = build_processes(config, stalled, gpus, replica_loads, rng);

    let host = HostSample {
        cores: HOST_CORES,
        cpu_busy,
        ram_used_bytes,
        ram_total_bytes: HOST_RAM_TOTAL_GIB * GIB,
        disk_read_bytes_per_s,
        disk_write_bytes_per_s,
        nics,
        procs,
        topology,
    };
    (host, ProcessList::Listed(gpu_procs))
}

fn average_active_load(config: DemoConfig, replica_loads: &[f32; 4]) -> f32 {
    let rep_count = infer_replica_count(config);
    if rep_count == 0 {
        return 0.0;
    }
    let mut sum = 0.0_f32;
    for r in 0..rep_count {
        let is_idle = rep_count >= 2 && r + 1 == rep_count;
        if !is_idle {
            sum += replica_loads[usize::from(r) & 3];
        }
    }
    sum / f32::from(rep_count)
}

fn build_nics_and_topology(
    config: DemoConfig,
    stalled: bool,
    gpus: &[SynthesizedGpu],
    replica_loads: &[f32; 4],
    rng: &mut Rng,
) -> (Vec<NicSample>, Topology) {
    let count = gpus.len();
    let mut nics = Vec::with_capacity(count);
    let mut gpu_topo = Vec::with_capacity(count);
    let mut nic_topo = Vec::with_capacity(count);

    for (slot, synth) in (0_u8..).zip(gpus.iter()) {
        let nic_name = format!("mlx5_{slot}");
        let numa_node = Some(u32::from(slot >= 4));
        let switch = Some(SWITCH_BDFS[usize::from(slot / 2) & 3].to_owned());

        gpu_topo.push(TopoEntry {
            id: synth.sample.pci_bus_id.clone(),
            numa_node,
            switch: switch.clone(),
        });
        nic_topo.push(TopoEntry {
            id: nic_name.clone(),
            numa_node,
            switch,
        });

        let (tx, rx) = if config.gpus <= 1 {
            (0.0, 0.0)
        } else if is_mig_slot(config.mig, slot) {
            (
                (0.04 + rng.signed_f64() * 0.01).max(0.01) * 1.0e9,
                (0.04 + rng.signed_f64() * 0.01).max(0.01) * 1.0e9,
            )
        } else {
            match config.scenario {
                Scenario::Train => {
                    if stalled {
                        (
                            (0.05 + rng.signed_f64() * 0.01).max(0.01) * 1.0e9,
                            (0.05 + rng.signed_f64() * 0.01).max(0.01) * 1.0e9,
                        )
                    } else {
                        (
                            (2.6 + rng.signed_f64() * 0.4).max(1.8) * 1.0e9,
                            (2.8 + rng.signed_f64() * 0.4).max(2.0) * 1.0e9,
                        )
                    }
                }
                Scenario::Infer => {
                    let (rep, is_idle) = infer_replica_for_slot(config, slot);
                    if is_idle {
                        (0.0, 0.0)
                    } else {
                        let load = f64::from(replica_loads[usize::from(rep) & 3]);
                        (
                            (0.03 * load + 0.003) * 1.0e9,
                            (0.025 * load + 0.003) * 1.0e9,
                        )
                    }
                }
            }
        };

        nics.push(NicSample {
            name: nic_name,
            kind: NicKind::Infiniband,
            tx_bytes_per_s: tx,
            rx_bytes_per_s: rx,
            rate_bytes_per_s: Some(IB_RATE_BYTES_PER_S),
        });
    }

    (
        nics,
        Topology {
            gpus: gpu_topo,
            nics: nic_topo,
        },
    )
}

fn build_processes(
    config: DemoConfig,
    stalled: bool,
    gpus: &[SynthesizedGpu],
    replica_loads: &[f32; 4],
    rng: &mut Rng,
) -> (Vec<ProcInfo>, Vec<GpuProcess>) {
    let mut procs = Vec::new();
    let mut gpu_procs = Vec::new();

    // Base init and login daemon ancestors.
    procs.push(ProcInfo {
        pid: 1,
        ppid: 0,
        uid: Some(0),
        user: Some("root".to_owned()),
        comm: "systemd".to_owned(),
        cmdline: Some("/sbin/init".to_owned()),
        start_ticks: 100,
        cpu_cores: 0.02,
        rss_bytes: Some(16 * MIB),
        container: None,
        local_rank: None,
    });
    procs.push(ProcInfo {
        pid: 1200,
        ppid: 1,
        uid: Some(0),
        user: Some("root".to_owned()),
        comm: "sshd".to_owned(),
        cmdline: Some("sshd: /usr/sbin/sshd -D".to_owned()),
        start_ticks: 450,
        cpu_cores: 0.01,
        rss_bytes: Some(12 * MIB),
        container: None,
        local_rank: None,
    });

    append_mig_processes(config, gpus, &mut procs, &mut gpu_procs);

    let job_start = usize::from(job_start_slot(config));
    if job_start < gpus.len() {
        let job_slice = &gpus[job_start..];
        match config.scenario {
            Scenario::Train => {
                append_train_processes(stalled, job_slice, &mut procs, &mut gpu_procs, rng);
            }
            Scenario::Infer => {
                append_infer_processes(
                    config,
                    job_slice,
                    replica_loads,
                    &mut procs,
                    &mut gpu_procs,
                );
            }
        }
    }

    (procs, gpu_procs)
}

fn append_mig_processes(
    config: DemoConfig,
    gpus: &[SynthesizedGpu],
    procs: &mut Vec<ProcInfo>,
    gpu_procs: &mut Vec<GpuProcess>,
) {
    if !config.mig {
        return;
    }
    let mig_gpu_count = usize::from(job_start_slot(config)).min(gpus.len());
    for synth in &gpus[..mig_gpu_count] {
        let g_idx = synth.sample.index;
        for (slice_pos, (mig, &share)) in synth
            .sample
            .migs
            .iter()
            .zip(synth.mig_shares.iter())
            .enumerate()
        {
            let inst = mig.gpu_instance;
            let shim_pid = 6900 + g_idx * 10 + inst;
            let triton_pid = 7000 + g_idx * 10 + inst;
            let model_name = MIG_MODELS[slice_pos & 7];

            procs.push(ProcInfo {
                pid: shim_pid,
                ppid: 1,
                uid: Some(0),
                user: Some("root".to_owned()),
                comm: "containerd-shim".to_owned(),
                cmdline: Some("containerd-shim-runc-v2 -namespace k8s.io".to_owned()),
                start_ticks: 2_000 + u64::from(g_idx) * 20 + u64::from(inst),
                cpu_cores: 0.01,
                rss_bytes: Some(14 * MIB),
                container: None,
                local_rank: None,
            });
            procs.push(ProcInfo {
                pid: triton_pid,
                ppid: shim_pid,
                uid: Some(1003),
                user: Some("dave".to_owned()),
                comm: "tritonserver".to_owned(),
                cmdline: Some(format!("tritonserver --model {model_name}")),
                start_ticks: 2_010 + u64::from(g_idx) * 20 + u64::from(inst),
                cpu_cores: if inst == 6 { 0.02 } else { 0.12 },
                rss_bytes: Some((21 * GIB) / 10),
                container: Some(format!("triton-{g_idx}{inst}")),
                local_rank: None,
            });
            gpu_procs.push(GpuProcess {
                pid: triton_pid,
                gpu_uuid: synth.sample.uuid.clone(),
                gpu_instance: Some(inst),
                used_bytes: mig.fb_used_bytes.value(),
                share: Some(share),
                enc_share: None,
                dec_share: Some((share * 0.30).clamp(0.0, 0.45)),
            });
        }
    }
}

fn append_train_processes(
    stalled: bool,
    job_gpus: &[SynthesizedGpu],
    procs: &mut Vec<ProcInfo>,
    gpu_procs: &mut Vec<GpuProcess>,
    rng: &mut Rng,
) {
    let nproc = job_gpus.len();
    procs.push(ProcInfo {
        pid: 4000,
        ppid: 1200,
        uid: Some(1001),
        user: Some("alice".to_owned()),
        comm: "bash".to_owned(),
        cmdline: Some("-bash".to_owned()),
        start_ticks: 10_000,
        cpu_cores: 0.0,
        rss_bytes: Some(8 * MIB),
        container: None,
        local_rank: None,
    });
    procs.push(ProcInfo {
        pid: 4102,
        ppid: 4000,
        uid: Some(1001),
        user: Some("alice".to_owned()),
        comm: "torchrun".to_owned(),
        cmdline: Some(format!("torchrun --nproc_per_node={nproc} train.py")),
        start_ticks: 12_000,
        cpu_cores: 0.04,
        rss_bytes: Some((12 * GIB) / 10),
        container: None,
        local_rank: None,
    });

    for (local_rank, synth) in (0_u32..).zip(job_gpus.iter()) {
        let g_idx = synth.sample.index;
        let rank_pid = 4120 + g_idx;
        let rank_cpu = if stalled {
            0.35
        } else {
            (1.0 + rng.signed_f32() * 0.08).max(0.8)
        };

        procs.push(ProcInfo {
            pid: rank_pid,
            ppid: 4102,
            uid: Some(1001),
            user: Some("alice".to_owned()),
            comm: "python".to_owned(),
            cmdline: Some("python train.py --config llama3_70b.yaml".to_owned()),
            start_ticks: 12_050 + u64::from(local_rank),
            cpu_cores: rank_cpu,
            rss_bytes: Some((184 * GIB) / 10),
            container: None,
            local_rank: Some(local_rank),
        });
        gpu_procs.push(GpuProcess {
            pid: rank_pid,
            gpu_uuid: synth.sample.uuid.clone(),
            gpu_instance: None,
            used_bytes: synth.sample.fb_used_bytes.value(),
            share: synth.sample.gpu_util.value(),
            enc_share: None,
            dec_share: synth.sample.dec_util.value(),
        });

        let worker_cpu = if stalled { 0.05 } else { 0.34 };
        for w in 0..WORKERS_PER_RANK {
            let worker_pid = 4200 + g_idx * 10 + w;
            procs.push(ProcInfo {
                pid: worker_pid,
                ppid: rank_pid,
                uid: Some(1001),
                user: Some("alice".to_owned()),
                comm: "pt_data_worker".to_owned(),
                cmdline: Some("python train.py --dataloader-worker".to_owned()),
                start_ticks: 12_100 + u64::from(g_idx) * 10 + u64::from(w),
                cpu_cores: worker_cpu,
                rss_bytes: Some((15 * GIB) / 10),
                container: None,
                local_rank: None,
            });
        }
    }
}

fn append_infer_processes(
    config: DemoConfig,
    job_gpus: &[SynthesizedGpu],
    replica_loads: &[f32; 4],
    procs: &mut Vec<ProcInfo>,
    gpu_procs: &mut Vec<GpuProcess>,
) {
    let total_replicas = infer_replica_count(config);
    for (rep_idx, rep_slice) in (0_u8..).zip(job_gpus.chunks(2)) {
        let is_idle = total_replicas >= 2 && rep_idx + 1 == total_replicas;
        let load = if is_idle {
            0.0
        } else {
            replica_loads[usize::from(rep_idx) & 3]
        };
        let (uid, user, model) = if rep_idx < 2 {
            (1002_u32, "bob", "llama-3.1-70b")
        } else {
            (1004_u32, "carol", "qwen3-32b")
        };
        let rep_u32 = u32::from(rep_idx);
        let port = 8001 + rep_u32;
        let tp_size = rep_slice.len();
        let container_id = format!("vllm-{rep_idx:x}a4c8e1d");
        let shim_pid = 8900 + rep_u32 * 10;
        let main_pid = 9000 + rep_u32 * 10;

        procs.push(ProcInfo {
            pid: shim_pid,
            ppid: 1,
            uid: Some(0),
            user: Some("root".to_owned()),
            comm: "containerd-shim".to_owned(),
            cmdline: Some("containerd-shim-runc-v2 -namespace k8s.io".to_owned()),
            start_ticks: 5_000 + u64::from(rep_u32) * 30,
            cpu_cores: 0.01,
            rss_bytes: Some(14 * MIB),
            container: None,
            local_rank: None,
        });
        procs.push(ProcInfo {
            pid: main_pid,
            ppid: shim_pid,
            uid: Some(uid),
            user: Some(user.to_owned()),
            comm: "vllm".to_owned(),
            cmdline: Some(format!("vllm serve {model} --tp {tp_size} --port {port}")),
            start_ticks: 5_010 + u64::from(rep_u32) * 30,
            cpu_cores: if is_idle { 0.02 } else { 0.15 + 0.35 * load },
            rss_bytes: Some((31 * GIB) / 10),
            container: Some(container_id.clone()),
            local_rank: (tp_size == 1).then_some(0),
        });

        if let [single] = rep_slice {
            gpu_procs.push(GpuProcess {
                pid: main_pid,
                gpu_uuid: single.sample.uuid.clone(),
                gpu_instance: None,
                used_bytes: single.sample.fb_used_bytes.value(),
                share: single.sample.gpu_util.value(),
                enc_share: None,
                dec_share: single.sample.dec_util.value(),
            });
        } else {
            for (tp_rank, synth) in (0_u32..).zip(rep_slice.iter()) {
                let worker_pid = main_pid + 1 + tp_rank;
                procs.push(ProcInfo {
                    pid: worker_pid,
                    ppid: main_pid,
                    uid: Some(uid),
                    user: Some(user.to_owned()),
                    comm: "vllm_worker".to_owned(),
                    cmdline: Some(format!("vllm.worker --model {model} --tp-rank {tp_rank}")),
                    start_ticks: 5_015 + u64::from(rep_u32) * 30 + u64::from(tp_rank),
                    cpu_cores: if is_idle { 0.01 } else { 0.20 + 0.55 * load },
                    rss_bytes: Some((45 * GIB) / 10),
                    container: Some(container_id.clone()),
                    local_rank: Some(tp_rank),
                });
                gpu_procs.push(GpuProcess {
                    pid: worker_pid,
                    gpu_uuid: synth.sample.uuid.clone(),
                    gpu_instance: None,
                    used_bytes: synth.sample.fb_used_bytes.value(),
                    share: synth.sample.gpu_util.value(),
                    enc_share: None,
                    dec_share: synth.sample.dec_util.value(),
                });
            }
        }
    }
}
