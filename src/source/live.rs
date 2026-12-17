// src/source/live.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Combined live node [`Source`] composing [`DcgmReader`], [`NvmlReader`], and [`HostReader`].

use std::fmt;
use std::path::Path;
use std::time::{Duration, SystemTime};

use crate::snapshot::{ProcessList, Snapshot};
use crate::source::dcgm::DcgmReader;
use crate::source::host::HostReader;
use crate::source::nvml::NvmlReader;
use crate::source::{Source, SourceError};

/// Live node data source combining `DCGM` device/profiling watches, `NVML` capacity and process
/// enrichment, and Linux `/proc` + `/sys` host metrics.
pub struct LiveSource {
    dcgm: DcgmReader,
    nvml: NvmlReader,
    host: HostReader,
    hostname: String,
}

impl fmt::Debug for LiveSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveSource")
            .field("hostname", &self.hostname)
            .field("dcgm", &self.dcgm)
            .field("nvml", &self.nvml)
            .field("host", &self.host)
            .finish()
    }
}

impl LiveSource {
    /// Connects to the local `DCGM` host engine at `interval`, initializes `NVML` and host
    /// `/proc` + `/sys` readers, and reads the node hostname.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError::DcgmMissing`] if `libdcgm.so.4` cannot be loaded,
    /// [`SourceError::HostEngineUnreachable`] if the `DCGM` host engine does not respond,
    /// or [`SourceError::Other`] on any other startup `DCGM` failure.
    pub fn new(interval: Duration) -> Result<Self, SourceError> {
        let dcgm = DcgmReader::new(interval)?;
        let nvml = NvmlReader::init();
        let host = HostReader::new();
        let hostname = read_hostname_from(Path::new("/"));
        Ok(Self::from_parts(dcgm, nvml, host, hostname))
    }

    pub(crate) fn from_parts(
        dcgm: DcgmReader,
        nvml: NvmlReader,
        host: HostReader,
        hostname: String,
    ) -> Self {
        Self {
            dcgm,
            nvml,
            host,
            hostname,
        }
    }
}

impl Source for LiveSource {
    fn sample(&mut self) -> Result<Snapshot, SourceError> {
        let taken_at = SystemTime::now();
        let (dcgm, mut gpus) = self.dcgm.sample();
        let processes = self.nvml.enrich(&mut gpus);
        suppress_inactive_nvlink(&mut gpus);

        let pci_ids: Vec<&str> = gpus
            .iter()
            .map(|g| g.pci_bus_id.as_str())
            .filter(|s| !s.is_empty())
            .collect();
        let pids = extract_gpu_pids(&processes);
        let host = self.host.sample_now(&pci_ids, &pids);

        Ok(Snapshot {
            taken_at,
            dcgm,
            hostname: self.hostname.clone(),
            gpus,
            processes,
            host,
        })
    }

    fn set_profiling(&mut self, on: bool) -> Result<(), SourceError> {
        self.dcgm.set_profiling(on)
    }
}

pub(crate) fn read_hostname_from(root: &Path) -> String {
    for rel in ["proc/sys/kernel/hostname", "etc/hostname"] {
        if let Ok(raw) = std::fs::read_to_string(root.join(rel)) {
            let trimmed = raw.lines().next().unwrap_or("").trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    "localhost".to_owned()
}

pub(crate) fn suppress_inactive_nvlink(gpus: &mut [crate::snapshot::GpuSample]) {
    use crate::snapshot::Reading;

    for gpu in gpus {
        if gpu.nvml_visible && gpu.caps.nvlink_active_links.is_none() {
            let has_positive_nvlink = matches!(gpu.nvlink_tx_bytes_per_s, Reading::Value(v) if v > 0.0)
                || matches!(gpu.nvlink_rx_bytes_per_s, Reading::Value(v) if v > 0.0)
                || gpu.links.iter().any(|l| {
                    matches!(l.tx_bytes_per_s, Reading::Value(v) if v > 0.0)
                        || matches!(l.rx_bytes_per_s, Reading::Value(v) if v > 0.0)
                        || matches!(l.flit_crc_errors, Reading::Value(v) if v > 0)
                        || matches!(l.data_crc_errors, Reading::Value(v) if v > 0)
                        || matches!(l.replay_errors, Reading::Value(v) if v > 0)
                        || matches!(l.recovery_errors, Reading::Value(v) if v > 0)
                });
            if !has_positive_nvlink {
                gpu.links.clear();
                gpu.nvlink_tx_bytes_per_s = Reading::Unsupported;
                gpu.nvlink_rx_bytes_per_s = Reading::Unsupported;
            }
        }
    }
}

pub(crate) fn extract_gpu_pids(processes: &ProcessList) -> Vec<u32> {
    let ProcessList::Listed(list) = processes else {
        return Vec::new();
    };
    let mut pids = Vec::with_capacity(list.len());
    for proc_entry in list {
        if !pids.contains(&proc_entry.pid) {
            pids.push(proc_entry.pid);
        }
    }
    pids
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::collections::{HashSet, VecDeque};
    use std::process::Command;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::model::Model;
    use crate::snapshot::{DcgmStatus, GpuProcess, Profiling, Reading};
    use crate::source::dcgm::test_support::{
        FakeDcgmBackend, FakeSessionConfig, fe_gpu_float, fe_gpu_int, fe_gpu_str,
    };
    use crate::source::host::tests::TestRoot;

    #[test]
    fn hostname_resolution_prefers_proc_then_etc_then_localhost() {
        let dir = TestRoot::new("hostname");
        assert_eq!(read_hostname_from(dir.path()), "localhost");

        dir.write("etc/hostname", "  \n");
        assert_eq!(read_hostname_from(dir.path()), "localhost");

        dir.write("etc/hostname", "hgx-node-07.cluster\n");
        assert_eq!(read_hostname_from(dir.path()), "hgx-node-07.cluster");

        dir.write("proc/sys/kernel/hostname", "  \n");
        assert_eq!(read_hostname_from(dir.path()), "hgx-node-07.cluster");

        dir.write("proc/sys/kernel/hostname", "dgx-h100-01\n");
        assert_eq!(read_hostname_from(dir.path()), "dgx-h100-01");
    }

    #[test]
    fn extract_gpu_pids_handles_listed_and_unavailable_processes() {
        assert!(extract_gpu_pids(&ProcessList::Unavailable).is_empty());
        let listed = ProcessList::Listed(vec![
            GpuProcess {
                pid: 4100,
                gpu_uuid: "GPU-0".into(),
                gpu_instance: None,
                used_bytes: Some(1024),
                share: Some(0.5),
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 4101,
                gpu_uuid: "GPU-0".into(),
                gpu_instance: None,
                used_bytes: None,
                share: None,
                ..GpuProcess::default()
            },
            GpuProcess {
                pid: 4100,
                gpu_uuid: "GPU-1".into(),
                gpu_instance: None,
                used_bytes: Some(1024),
                share: None,
                ..GpuProcess::default()
            },
        ]);
        assert_eq!(extract_gpu_pids(&listed), vec![4100, 4101]);
    }

    #[test]
    fn suppress_inactive_nvlink_clears_zero_links_on_unbridged_pcie_cards() {
        use crate::snapshot::{GpuSample, LinkSample};

        let mut gpus = vec![
            GpuSample {
                index: 0,
                nvml_visible: true,
                nvlink_tx_bytes_per_s: Reading::Value(0.0),
                nvlink_rx_bytes_per_s: Reading::Value(0.0),
                links: vec![LinkSample {
                    link: 0,
                    tx_bytes_per_s: Reading::Value(0.0),
                    rx_bytes_per_s: Reading::Value(0.0),
                    flit_crc_errors: Reading::Value(0),
                    data_crc_errors: Reading::Value(0),
                    replay_errors: Reading::Value(0),
                    recovery_errors: Reading::Value(0),
                }],
                ..GpuSample::default()
            },
            GpuSample {
                index: 1,
                nvml_visible: true,
                nvlink_tx_bytes_per_s: Reading::Value(1000.0),
                nvlink_rx_bytes_per_s: Reading::Value(0.0),
                links: vec![LinkSample {
                    link: 0,
                    tx_bytes_per_s: Reading::Value(1000.0),
                    ..LinkSample::default()
                }],
                ..GpuSample::default()
            },
        ];
        suppress_inactive_nvlink(&mut gpus);
        assert!(gpus[0].links.is_empty());
        assert_eq!(gpus[0].nvlink_tx_bytes_per_s, Reading::Unsupported);
        assert_eq!(gpus[1].links.len(), 1);
    }

    #[test]
    fn live_source_composes_readers_and_keeps_host_updating_while_reconnecting() {
        fn assert_send<T: Source + Send>() {}
        assert_send::<LiveSource>();

        let dir = TestRoot::new("live-compose");
        dir.write(
            "proc/stat",
            "cpu  100 0 50 850 0 0 0 0 0 0\ncpu0 100 0 50 850 0 0 0 0 0 0\n",
        );
        dir.write(
            "proc/meminfo",
            "MemTotal:       65536 kB\nMemAvailable:   16384 kB\n",
        );
        dir.write(
            "sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/numa_node",
            "0\n",
        );
        dir.mkdir("sys/bus/pci/devices");
        dir.symlink(
            "../../../devices/pci0000:00/0000:00:01.0/0000:01:00.0",
            "sys/bus/pci/devices/0000:01:00.0",
        );

        let backend = FakeDcgmBackend::new(VecDeque::from([Ok(FakeSessionConfig {
            gpus: vec![0],
            supported_prof: HashSet::from([1002]),
            core_batches: VecDeque::from([
                Ok(vec![
                    fe_gpu_str(0, 50, "NVIDIA H100"),
                    fe_gpu_str(0, 54, "GPU-h100-0"),
                    fe_gpu_str(0, 57, "00000000:01:00.0"),
                    fe_gpu_int(0, 250, 81_920),
                ]),
                Ok(vec![
                    fe_gpu_str(0, 50, "NVIDIA H100"),
                    fe_gpu_str(0, 54, "GPU-h100-0"),
                    fe_gpu_str(0, 57, "00000000:01:00.0"),
                    fe_gpu_int(0, 250, 81_920),
                ]),
                Err("lost host engine".into()),
            ]),
            prof_batches: VecDeque::from([Ok(vec![fe_gpu_float(0, 1002, 0.72)])]),
        })]));

        let dcgm =
            DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), Instant::now())
                .unwrap();
        let nvml = NvmlReader::unavailable();
        let host = HostReader::with_root(dir.path());
        let mut source = LiveSource::from_parts(dcgm, nvml, host, "node-a".into());
        assert!(format!("{source:?}").contains("LiveSource"));

        // Tick 1: Connected.
        let s1 = source.sample().unwrap();
        assert_eq!(s1.dcgm, DcgmStatus::Connected);
        assert_eq!(s1.hostname, "node-a");
        assert_eq!(s1.gpus.len(), 1);
        assert_eq!(s1.gpus[0].prof.sm_active, Reading::Value(0.72));
        assert_eq!(s1.host.cores, 1);
        assert_eq!(s1.host.topology.gpus.len(), 1);
        assert_eq!(s1.host.topology.gpus[0].numa_node, Some(0));

        // Release profiling counters.
        source.set_profiling(false).unwrap();
        let s2 = source.sample().unwrap();
        assert_eq!(s2.dcgm, DcgmStatus::ProfilingReleased);
        assert_eq!(s2.gpus[0].prof, Profiling::default());

        // Tick 3: DCGM read fails -> Reconnecting, yet host RAM and topology still update!
        dir.write(
            "proc/meminfo",
            "MemTotal:       65536 kB\nMemAvailable:   32768 kB\n",
        );
        let s3 = source.sample().unwrap();
        assert_eq!(s3.dcgm, DcgmStatus::Reconnecting);
        assert_eq!(s3.gpus.len(), 1);
        assert_eq!(s3.gpus[0].uuid, "GPU-h100-0");
        assert_eq!(s3.host.ram_used_bytes, 32_768 * 1024);
        assert_eq!(s3.host.topology.gpus.len(), 1);
        assert_eq!(s3.host.topology.gpus[0].id, "00000000:01:00.0");

        assert!(matches!(
            source.set_profiling(true),
            Err(SourceError::HostEngineLost)
        ));
    }

    #[test]
    #[ignore = "needs a DCGM host engine"]
    fn live_source_samples_and_releases_profiling_cleanly() {
        let _serial = crate::source::dcgm::test_support::LIVE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut source =
            LiveSource::new(Duration::from_millis(500)).expect("LiveSource::new should connect");
        let mut model = Model::new();

        let deadline = Instant::now() + Duration::from_secs(6);
        let connected = loop {
            let snap = source.sample().expect("live sample should succeed");
            let is_ready = snap.dcgm == DcgmStatus::Connected;
            model.ingest(snap.clone());
            if is_ready || Instant::now() >= deadline {
                break snap;
            }
            thread::sleep(Duration::from_millis(250));
        };

        assert_eq!(connected.dcgm, DcgmStatus::Connected, "{connected:?}");
        assert!(!connected.hostname.is_empty());
        assert!(!connected.gpus.is_empty());
        let g0 = &connected.gpus[0];
        assert!(!g0.name.is_empty());
        assert!(g0.uuid.starts_with("GPU-"), "{}", g0.uuid);
        assert!(!g0.pci_bus_id.is_empty());
        assert!(
            g0.fb_total_bytes.value().unwrap_or(0) > 1_u64 << 30,
            "{:?}",
            g0.fb_total_bytes
        );
        if let Reading::Value(u) = g0.gpu_util {
            assert!((0.0..=1.0).contains(&u), "{u}");
        }
        assert!(
            matches!(g0.prof.sm_active, Reading::Value(v) if (0.0..=1.0).contains(&v)),
            "{:?}",
            g0.prof.sm_active
        );
        if connected.gpus.len() == 1 {
            assert!(g0.links.is_empty());
            assert_eq!(g0.nvlink_tx_bytes_per_s, Reading::Unsupported);
            assert_eq!(g0.nvlink_rx_bytes_per_s, Reading::Unsupported);
        }
        assert!(connected.host.cores >= 1);
        assert!(connected.host.ram_total_bytes > 0);

        source
            .set_profiling(false)
            .expect("releasing profiling watches should succeed");
        let released = source
            .sample()
            .expect("sample while released should succeed");
        assert_eq!(released.dcgm, DcgmStatus::ProfilingReleased);
        assert_eq!(released.gpus[0].prof, Profiling::default());
        assert!(released.gpus[0].fb_total_bytes.value().is_some());
        model.ingest(released);

        source
            .set_profiling(true)
            .expect("restarting profiling watches should succeed");
        let retake_deadline = Instant::now() + Duration::from_secs(6);
        let retaken = loop {
            let snap = source.sample().expect("sample after retake should succeed");
            if snap.dcgm == DcgmStatus::Connected || Instant::now() >= retake_deadline {
                break snap;
            }
            thread::sleep(Duration::from_millis(250));
        };
        assert_eq!(retaken.dcgm, DcgmStatus::Connected);

        drop(source);

        let out = Command::new("dcgmi")
            .args(["group", "-l"])
            .output()
            .expect("dcgmi group -l should run");
        assert!(out.status.success(), "{out:?}");
        let listing = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("smtop-{}", std::process::id());
        assert!(!listing.contains(&prefix), "{listing}");
    }
}
