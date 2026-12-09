// src/source/host/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Host source: procfs and sysfs readers for `CPU`, `RAM`, disk, network,
//! `PCIe`/`NUMA` topology, and the process tree.

mod net;
mod proc_tree;
mod stat;
mod topo;

use std::fmt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use nix::unistd::{SysconfVar, Uid, User, sysconf};

use crate::snapshot::HostSample;
use net::NicState;
use proc_tree::ProcState;
use stat::{StatState, read_meminfo};
use topo::resolve_topology;

const DEFAULT_CLK_TCK: u64 = 100;
const DEFAULT_PAGE_SIZE: u64 = 4096;

type UserResolver = Box<dyn Fn(u32) -> Option<String> + Send>;

/// Reads host metrics, network interfaces, device topology, and the process
/// tree from Linux `/proc` and `/sys`.
pub struct HostReader {
    root: PathBuf,
    clk_tck: u64,
    page_size: u64,
    user_resolver: UserResolver,
    last_sample_at: Option<Instant>,
    stat: StatState,
    nics: NicState,
    procs: ProcState,
}

impl fmt::Debug for HostReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostReader")
            .field("root", &self.root)
            .field("clk_tck", &self.clk_tck)
            .field("page_size", &self.page_size)
            .field("last_sample_at", &self.last_sample_at)
            .finish_non_exhaustive()
    }
}

impl Default for HostReader {
    fn default() -> Self {
        Self::new()
    }
}

impl HostReader {
    /// Creates a reader rooted at `"/"` using system `CLK_TCK`, page size, and
    /// user database lookups.
    #[must_use]
    pub fn new() -> Self {
        Self::with_root("/")
            .with_clk_tck(system_clk_tck())
            .with_page_size(system_page_size())
            .with_user_resolver(system_user_name)
    }

    /// Creates a reader rooted at `root` (for example a temporary directory in
    /// unit tests).
    #[must_use]
    pub fn with_root(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            clk_tck: DEFAULT_CLK_TCK,
            page_size: DEFAULT_PAGE_SIZE,
            user_resolver: Box::new(|_| None),
            last_sample_at: None,
            stat: StatState::default(),
            nics: NicState::default(),
            procs: ProcState::default(),
        }
    }

    /// Overrides the clock ticks per second (`CLK_TCK`) used for process `CPU`
    /// deltas. Zero is ignored in favor of `100`.
    #[must_use]
    pub fn with_clk_tck(mut self, clk_tck: u64) -> Self {
        self.clk_tck = if clk_tck == 0 {
            DEFAULT_CLK_TCK
        } else {
            clk_tck
        };
        self
    }

    /// Overrides the memory page size in bytes used for resident set size
    /// (`RSS`). Zero is ignored in favor of `4096`.
    #[must_use]
    pub fn with_page_size(mut self, page_size: u64) -> Self {
        self.page_size = if page_size == 0 {
            DEFAULT_PAGE_SIZE
        } else {
            page_size
        };
        self
    }

    /// Overrides the `UID`-to-username lookup function.
    #[must_use]
    pub fn with_user_resolver<F>(mut self, resolver: F) -> Self
    where
        F: Fn(u32) -> Option<String> + Send + 'static,
    {
        self.user_resolver = Box::new(resolver);
        self
    }

    /// Samples the host using the wall-clock duration elapsed since the
    /// previous [`sample_now`](Self::sample_now) call (`None` on the first
    /// call).
    pub fn sample_now(&mut self, gpu_pci_bus_ids: &[&str], gpu_pids: &[u32]) -> HostSample {
        let now = Instant::now();
        let elapsed = self
            .last_sample_at
            .and_then(|prev| now.checked_duration_since(prev));
        self.last_sample_at = Some(now);
        self.sample(elapsed, gpu_pci_bus_ids, gpu_pids)
    }

    /// Samples the host over an explicit `elapsed` interval (`None` on the
    /// first tick).
    pub fn sample(
        &mut self,
        elapsed: Option<Duration>,
        gpu_pci_bus_ids: &[&str],
        gpu_pids: &[u32],
    ) -> HostSample {
        let dt_secs = elapsed
            .map(|d| d.as_secs_f64())
            .filter(|&dt| dt > 0.0 && dt.is_finite());

        let (cores, cpu_busy) = self.stat.sample_cpu(&self.root);
        let (ram_used_bytes, ram_total_bytes) = read_meminfo(&self.root);
        let (disk_read_bytes_per_s, disk_write_bytes_per_s) =
            self.stat.sample_disks(&self.root, dt_secs);
        let discovered_nics = self.nics.sample(&self.root, dt_secs);
        let topology = resolve_topology(&self.root, gpu_pci_bus_ids, &discovered_nics);
        let nics = discovered_nics.into_iter().map(|n| n.sample).collect();
        let procs = self.procs.sample(
            &self.root,
            dt_secs,
            self.clk_tck,
            self.page_size,
            gpu_pids,
            &*self.user_resolver,
        );

        HostSample {
            cores,
            cpu_busy,
            ram_used_bytes,
            ram_total_bytes,
            disk_read_bytes_per_s,
            disk_write_bytes_per_s,
            nics,
            procs,
            topology,
        }
    }
}

fn system_clk_tck() -> u64 {
    sysconf(SysconfVar::CLK_TCK)
        .ok()
        .flatten()
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_CLK_TCK)
}

fn system_page_size() -> u64 {
    sysconf(SysconfVar::PAGE_SIZE)
        .ok()
        .flatten()
        .and_then(|v| u64::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_PAGE_SIZE)
}

fn system_user_name(uid: u32) -> Option<String> {
    User::from_uid(Uid::from_raw(uid))
        .ok()
        .flatten()
        .map(|u| u.name)
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn u64_to_f64(v: u64) -> f64 {
    v as f64
}

#[allow(clippy::cast_possible_truncation)]
pub(crate) fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
pub(crate) mod tests {
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    pub(crate) struct TestRoot(PathBuf);

    impl TestRoot {
        pub(crate) fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let dir = std::env::temp_dir().join(format!("smtop-host-test-{pid}-{tag}-{id}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        pub(crate) fn path(&self) -> &Path {
            &self.0
        }

        pub(crate) fn mkdir(&self, rel: &str) {
            std::fs::create_dir_all(self.0.join(rel)).unwrap();
        }

        pub(crate) fn write(&self, rel: &str, contents: &str) {
            self.write_bytes(rel, contents.as_bytes());
        }

        pub(crate) fn write_bytes(&self, rel: &str, contents: &[u8]) {
            let full = self.0.join(rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(full, contents).unwrap();
        }

        pub(crate) fn symlink(&self, target: &str, link_rel: &str) {
            let full = self.0.join(link_rel);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            symlink(target, full).unwrap();
        }

        pub(crate) fn chmod(&self, rel: &str, mode: u32) {
            let full = self.0.join(rel);
            std::fs::set_permissions(full, std::fs::Permissions::from_mode(mode)).unwrap();
        }
    }

    impl Drop for TestRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn empty_root_and_builder_guards_never_panic() {
        fn assert_send<T: Send>() {}
        assert_send::<HostReader>();

        let dir = TestRoot::new("empty");
        let mut reader = HostReader::with_root(dir.path())
            .with_clk_tck(0)
            .with_page_size(0);
        assert!(format!("{reader:?}").contains("HostReader"));
        let s = reader.sample_now(&[], &[]);
        assert_eq!(s.cores, 0);
        assert_eq!(s.ram_total_bytes, 0);
        assert!(s.nics.is_empty());
        assert!(s.procs.is_empty());
    }

    #[test]
    fn live_proc_and_sys_smoke_test() {
        let self_pid = std::process::id();
        let mut reader = HostReader::default();
        let first = reader.sample_now(&[], &[self_pid]);
        assert!(first.cores >= 1);
        assert!(first.ram_total_bytes > 0);
        let me = first.procs.iter().find(|p| p.pid == self_pid).unwrap();
        assert!(me.uid.is_some());
        assert!(me.user.is_some());
        assert!(me.cmdline.is_some());
        assert!(me.rss_bytes.unwrap_or(0) > 0);

        let second = reader.sample_now(&[], &[self_pid]);
        assert!((0.0..=1.0).contains(&second.cpu_busy));
    }
}
