// src/source/host/stat.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Host `CPU`, `RAM`, and whole-disk throughput readers (`/proc/stat`,
//! `/proc/meminfo`, `/proc/diskstats`).

use std::collections::HashMap;
use std::path::Path;

use crate::source::host::{f64_to_f32, u64_to_f64};

const SECTOR_BYTES: f64 = 512.0;
const KIB_BYTES: u64 = 1024;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CpuCounters {
    pub(crate) total: u64,
    pub(crate) idle_all: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DiskCounters {
    pub(crate) sectors_read: u64,
    pub(crate) sectors_written: u64,
}

#[derive(Debug, Default)]
pub(crate) struct StatState {
    prev_cpu: Option<CpuCounters>,
    prev_disks: HashMap<String, DiskCounters>,
}

impl StatState {
    pub(crate) fn sample_cpu(&mut self, root: &Path) -> (u32, f32) {
        let Ok(text) = std::fs::read_to_string(root.join("proc/stat")) else {
            return (0, 0.0);
        };

        let mut cores: u32 = 0;
        let mut aggregate: Option<CpuCounters> = None;

        for line in text.lines() {
            let mut tokens = line.split_whitespace();
            let Some(head) = tokens.next() else {
                continue;
            };
            if head == "cpu" {
                aggregate = parse_cpu_tokens(tokens);
            } else if let Some(rest) = head.strip_prefix("cpu")
                && !rest.is_empty()
                && rest.bytes().all(|b| b.is_ascii_digit())
            {
                cores = cores.saturating_add(1);
            }
        }

        let Some(cur) = aggregate else {
            return (cores, 0.0);
        };

        let Some(prev) = self.prev_cpu.replace(cur) else {
            return (cores, 0.0);
        };

        if cur.total <= prev.total || cur.idle_all < prev.idle_all {
            return (cores, 0.0);
        }

        let delta_total = cur.total - prev.total;
        let delta_idle = cur.idle_all - prev.idle_all;
        let busy_ticks = delta_total.saturating_sub(delta_idle);
        let ratio = (u64_to_f64(busy_ticks) / u64_to_f64(delta_total)).clamp(0.0, 1.0);
        (cores, f64_to_f32(ratio))
    }

    pub(crate) fn sample_disks(&mut self, root: &Path, dt_secs: Option<f64>) -> (f64, f64) {
        let Ok(text) = std::fs::read_to_string(root.join("proc/diskstats")) else {
            return (0.0, 0.0);
        };

        let mut current = HashMap::new();
        for line in text.lines() {
            if let Some((name, counters)) = parse_diskstats_line(line) {
                current.insert(name.to_owned(), counters);
            }
        }

        let mut delta_read: u64 = 0;
        let mut delta_write: u64 = 0;
        for (name, cur) in &current {
            if let Some(prev) = self.prev_disks.get(name) {
                if cur.sectors_read >= prev.sectors_read {
                    delta_read = delta_read.saturating_add(cur.sectors_read - prev.sectors_read);
                }
                if cur.sectors_written >= prev.sectors_written {
                    delta_write =
                        delta_write.saturating_add(cur.sectors_written - prev.sectors_written);
                }
            }
        }
        self.prev_disks = current;

        let Some(dt) = dt_secs else {
            return (0.0, 0.0);
        };
        (
            (u64_to_f64(delta_read) * SECTOR_BYTES) / dt,
            (u64_to_f64(delta_write) * SECTOR_BYTES) / dt,
        )
    }
}

/// Parses `user, nice, system, idle, iowait, irq, softirq, steal` (up to 8
/// tokens; `guest` and `guest_nice` are already accounted for inside `user`
/// and `nice` by the Linux kernel).
fn parse_cpu_tokens<'a>(tokens: impl Iterator<Item = &'a str>) -> Option<CpuCounters> {
    let mut fields = [0_u64; 8];
    let mut count = 0_usize;
    for (slot, tok) in fields.iter_mut().zip(tokens.take(8)) {
        *slot = tok.parse::<u64>().ok()?;
        count += 1;
    }
    if count < 4 {
        return None;
    }
    let total = fields.iter().copied().fold(0_u64, u64::saturating_add);
    let idle_all = fields[3].saturating_add(fields[4]);
    Some(CpuCounters { total, idle_all })
}

pub(crate) fn read_meminfo(root: &Path) -> (u64, u64) {
    let Ok(text) = std::fs::read_to_string(root.join("proc/meminfo")) else {
        return (0, 0);
    };

    let mut total: Option<u64> = None;
    let mut available: Option<u64> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total = parse_kib_bytes(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            available = parse_kib_bytes(rest);
        }
    }

    let total_bytes = total.unwrap_or(0);
    let used_bytes = available.map_or(0, |avail| total_bytes.saturating_sub(avail));
    (used_bytes, total_bytes)
}

fn parse_kib_bytes(rest: &str) -> Option<u64> {
    rest.split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()
        .map(|kib| kib.saturating_mul(KIB_BYTES))
}

fn parse_diskstats_line(line: &str) -> Option<(&str, DiskCounters)> {
    let mut parts = line.split_whitespace();
    let _major = parts.next()?;
    let _minor = parts.next()?;
    let name = parts.next()?;
    if !is_whole_disk(name) {
        return None;
    }
    let _reads_completed = parts.next()?;
    let _reads_merged = parts.next()?;
    let sectors_read = parts.next()?.parse::<u64>().ok()?;
    let _ms_reading = parts.next()?;
    let _writes_completed = parts.next()?;
    let _writes_merged = parts.next()?;
    let sectors_written = parts.next()?.parse::<u64>().ok()?;
    Some((
        name,
        DiskCounters {
            sectors_read,
            sectors_written,
        },
    ))
}

pub(crate) fn is_whole_disk(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix("nvme") {
        let Some((ctrl, ns)) = rest.split_once('n') else {
            return false;
        };
        return !ctrl.is_empty()
            && ctrl.bytes().all(|b| b.is_ascii_digit())
            && !ns.is_empty()
            && ns.bytes().all(|b| b.is_ascii_digit());
    }
    for prefix in ["xvd", "sd", "vd"] {
        if let Some(rest) = name.strip_prefix(prefix) {
            return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_lowercase());
        }
    }
    false
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::time::Duration;

    use super::is_whole_disk;
    use crate::source::host::HostReader;
    use crate::source::host::tests::TestRoot;

    #[test]
    fn whole_disk_name_classification() {
        assert!(is_whole_disk("nvme0n1"));
        assert!(is_whole_disk("nvme12n3"));
        assert!(!is_whole_disk("nvme0"));
        assert!(!is_whole_disk("nvme0n"));
        assert!(!is_whole_disk("nvmen1"));
        assert!(!is_whole_disk("nvme0n1p1"));
        assert!(!is_whole_disk("nvme0c0n1"));
        assert!(is_whole_disk("sda"));
        assert!(is_whole_disk("sdaa"));
        assert!(!is_whole_disk("sd"));
        assert!(!is_whole_disk("sda1"));
        assert!(is_whole_disk("vdb"));
        assert!(!is_whole_disk("vdb2"));
        assert!(is_whole_disk("xvdf"));
        assert!(!is_whole_disk("xvdf1"));
        for bad in ["loop0", "ram0", "dm-0", "md0", "zram0", "sr0"] {
            assert!(!is_whole_disk(bad), "{bad}");
        }
    }

    #[test]
    fn cpu_cores_and_busy_delta_ignore_guest_and_handle_reset() {
        let dir = TestRoot::new("cpu");
        dir.write(
            "proc/stat",
            "\n\
             cpu  100 20 30 800 50 0 0 0 999 999\n\
             cpu0 50 10 15 400 25 0 0 0 0 0\n\
             cpu1 50 10 15 400 25 0 0 0 0 0\n\
             cpufreq 1 2 3\n\
             intr 0\n",
        );

        let mut reader = HostReader::with_root(dir.path());
        let first = reader.sample(None, &[], &[]);
        assert_eq!(first.cores, 2);
        assert!((first.cpu_busy - 0.0).abs() < f32::EPSILON);

        let same = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert!((same.cpu_busy - 0.0).abs() < f32::EPSILON);

        dir.write(
            "proc/stat",
            "cpu  250 20 80 950 100 0 0 0 5000 5000\n\
             cpu0 125 10 40 475 50 0 0 0 0 0\n\
             cpu1 125 10 40 475 50 0 0 0 0 0\n",
        );
        let second = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert_eq!(second.cores, 2);
        assert!((second.cpu_busy - 0.5).abs() < 1e-5);

        // Total goes up while idle_all goes down -> counter inconsistency resets to 0.0.
        dir.write(
            "proc/stat",
            "cpu  2000 0 0 10 0 0 0 0\ncpu0 2000 0 0 10 0 0 0 0\n",
        );
        let idle_reset = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert!((idle_reset.cpu_busy - 0.0).abs() < f32::EPSILON);

        // Total goes down -> counter wraparound resets to 0.0.
        dir.write(
            "proc/stat",
            "cpu  10 0 0 30 0 0 0 0\ncpu0 10 0 0 30 0 0 0 0\n",
        );
        let reset = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert_eq!(reset.cores, 1);
        assert!((reset.cpu_busy - 0.0).abs() < f32::EPSILON);

        dir.write(
            "proc/stat",
            "cpu  40 0 0 40 0 0 0 0\ncpu0 40 0 0 40 0 0 0 0\n",
        );
        let recovered = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert!((recovered.cpu_busy - 0.75).abs() < 1e-5);
    }

    #[test]
    fn cpu_handles_short_and_malformed_lines() {
        let dir = TestRoot::new("cpu-bad");
        dir.write("proc/stat", "cpu  100 0 0 bad\ncpu0 1 2 3 4\n");
        let mut reader = HostReader::with_root(dir.path());
        let s = reader.sample(None, &[], &[]);
        assert_eq!(s.cores, 1);
        assert!((s.cpu_busy - 0.0).abs() < f32::EPSILON);

        // Fewer than 4 tokens after `cpu` is rejected.
        dir.write("proc/stat", "cpu 100 0 0\ncpu0 1 2 3 4\n");
        let s_short = reader.sample(None, &[], &[]);
        assert!((s_short.cpu_busy - 0.0).abs() < f32::EPSILON);

        // 4-field minimal kernel stat line works too.
        dir.write("proc/stat", "cpu 100 0 0 100\ncpu0 100 0 0 100\n");
        let _ = reader.sample(None, &[], &[]);
        dir.write("proc/stat", "cpu 200 0 0 100\ncpu0 200 0 0 100\n");
        let s2 = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert!((s2.cpu_busy - 1.0).abs() < 1e-5);
    }

    #[test]
    fn meminfo_parses_kib_and_saturates() {
        let dir = TestRoot::new("mem");
        dir.write(
            "proc/meminfo",
            "MemTotal:       1000 kB\n\
             MemFree:         100 kB\n\
             MemAvailable:    400 kB\n",
        );
        let mut reader = HostReader::with_root(dir.path());
        let s = reader.sample(None, &[], &[]);
        assert_eq!(s.ram_total_bytes, 1000 * 1024);
        assert_eq!(s.ram_used_bytes, 600 * 1024);

        dir.write("proc/meminfo", "MemTotal: 100 kB\nMemAvailable: 200 kB\n");
        let s2 = reader.sample(None, &[], &[]);
        assert_eq!(s2.ram_total_bytes, 100 * 1024);
        assert_eq!(s2.ram_used_bytes, 0);

        dir.write("proc/meminfo", "MemTotal:\nMemAvailable: ??? kB\n");
        let s3 = reader.sample(None, &[], &[]);
        assert_eq!(s3.ram_total_bytes, 0);
        assert_eq!(s3.ram_used_bytes, 0);
    }

    #[test]
    fn diskstats_filters_whole_disks_and_handles_wraparound() {
        let dir = TestRoot::new("disk");
        dir.write(
            "proc/diskstats",
            " 259 0 nvme0n1 1 0 100 0 1 0 200 0 0 0 0\n\
              259 1 nvme0n1p1 1 0 100 0 1 0 200 0 0 0 0\n\
              259 2 nvme0c0n1 1 0 500 0 1 0 500 0 0 0 0\n\
                8 0 sda 1 0 50 0 1 0 100 0 0 0 0\n\
                8 1 sda1 1 0 50 0 1 0 100 0 0 0 0\n\
              252 0 vda 1 0 10 0 1 0 20 0 0 0 0\n\
              252 1 vda1 1 0 10 0 1 0 20 0 0 0 0\n\
              202 0 xvda 1 0 5 0 1 0 15 0 0 0 0\n\
              202 1 xvda1 1 0 5 0 1 0 15 0 0 0 0\n\
                7 0 loop0 1 0 9999 0 1 0 9999 0 0 0 0\n\
                1 0 ram0 1 0 9999 0 1 0 9999 0 0 0 0\n\
              253 0 dm-0 1 0 9999 0 1 0 9999 0 0 0 0\n\
                9 0 md0 1 0 9999 0 1 0 9999 0 0 0 0\n\
              251 0 zram0 1 0 9999 0 1 0 9999 0 0 0 0\n\
               11 0 sr0 1 0 9999 0 1 0 9999 0 0 0 0\n\
              259 9 nvme9n1 1 0 bad 0 1 0 10\n\
              259 8 nvme8n1 1 0 10 0 1 0 bad\n\
              259 7 nvme7n1 1 0 10\n\
              short\n",
        );

        let mut reader = HostReader::with_root(dir.path());
        let first = reader.sample(None, &[], &[]);
        assert!((first.disk_read_bytes_per_s - 0.0).abs() < f64::EPSILON);
        assert!((first.disk_write_bytes_per_s - 0.0).abs() < f64::EPSILON);

        dir.write(
            "proc/diskstats",
            " 259 0 nvme0n1 2 0 200 0 2 0 400 0 0 0 0\n\
              259 1 nvme0n1p1 2 0 99999 0 2 0 99999 0 0 0 0\n\
                8 0 sda 2 0 100 0 2 0 200 0 0 0 0\n\
              252 0 vda 2 0 40 0 2 0 60 0 0 0 0\n\
              202 0 xvda 2 0 25 0 2 0 75 0 0 0 0\n\
                7 0 loop0 2 0 999999 0 2 0 999999 0 0 0 0\n",
        );
        let second = reader.sample(Some(Duration::from_secs(2)), &[], &[]);
        assert!((second.disk_read_bytes_per_s - (200.0 * 512.0 / 2.0)).abs() < 1e-6);
        assert!((second.disk_write_bytes_per_s - (400.0 * 512.0 / 2.0)).abs() < 1e-6);

        dir.write("proc/diskstats", " 259 0 nvme0n1 1 0 10 0 1 0 10 0 0 0 0\n");
        let wrapped = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert!((wrapped.disk_read_bytes_per_s - 0.0).abs() < f64::EPSILON);
        assert!((wrapped.disk_write_bytes_per_s - 0.0).abs() < f64::EPSILON);

        dir.write("proc/diskstats", " 259 0 nvme0n1 2 0 50 0 2 0 50 0 0 0 0\n");
        let zero_dt = reader.sample(Some(Duration::ZERO), &[], &[]);
        assert!((zero_dt.disk_read_bytes_per_s - 0.0).abs() < f64::EPSILON);
        assert!((zero_dt.disk_write_bytes_per_s - 0.0).abs() < f64::EPSILON);
    }
}
