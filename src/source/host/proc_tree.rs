// src/source/host/proc_tree.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Two-tier `/proc/<pid>` process tree scanner and metadata cache.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::snapshot::ProcInfo;
use crate::source::host::{f64_to_f32, u64_to_f64};

#[derive(Debug)]
pub(crate) struct ParsedStat {
    pub(crate) pid: u32,
    pub(crate) ppid: u32,
    pub(crate) comm: String,
    pub(crate) utime: u64,
    pub(crate) stime: u64,
    pub(crate) start_ticks: u64,
    pub(crate) rss_pages: u64,
}

#[derive(Clone, Debug, Default)]
struct CachedProcMeta {
    uid: Option<u32>,
    user: Option<String>,
    cmdline: Option<String>,
    container: Option<String>,
    local_rank: Option<u32>,
}

#[derive(Debug, Default)]
pub(crate) struct ProcState {
    prev_ticks: HashMap<(u32, u64), u64>,
    meta_cache: HashMap<(u32, u64), CachedProcMeta>,
    user_cache: HashMap<u32, Option<String>>,
}

impl ProcState {
    pub(crate) fn sample(
        &mut self,
        root: &Path,
        dt_secs: Option<f64>,
        clk_tck: u64,
        page_size: u64,
        gpu_pids: &[u32],
        resolver: &dyn Fn(u32) -> Option<String>,
    ) -> Vec<ProcInfo> {
        let proc_root = root.join("proc");
        let Ok(entries) = std::fs::read_dir(&proc_root) else {
            self.prev_ticks.clear();
            self.meta_cache.clear();
            return Vec::new();
        };

        let mut pass1 = Vec::new();
        for entry in entries.filter_map(Result::ok) {
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if name.parse::<u32>().is_err() {
                continue;
            }
            let stat_path = proc_root.join(&name).join("stat");
            let Ok(raw_bytes) = std::fs::read(stat_path) else {
                continue;
            };
            let text = String::from_utf8_lossy(&raw_bytes);
            if let Some(parsed) = parse_proc_stat(&text) {
                pass1.push(parsed);
            }
        }

        pass1.sort_by_key(|p| p.pid);

        let mut next_ticks = HashMap::with_capacity(pass1.len());
        let mut ppid_of = HashMap::with_capacity(pass1.len());
        let mut children: HashMap<u32, Vec<u32>> = HashMap::new();

        for p in &pass1 {
            ppid_of.insert(p.pid, p.ppid);
            children.entry(p.ppid).or_default().push(p.pid);
        }

        let enriched_pids = if gpu_pids.is_empty() {
            HashSet::new()
        } else {
            compute_enriched_pids(gpu_pids, &ppid_of, &children)
        };

        let mut out = Vec::with_capacity(pass1.len());
        for p in pass1 {
            let key = (p.pid, p.start_ticks);
            let total_ticks = p.utime.saturating_add(p.stime);
            let cpu_cores = match (self.prev_ticks.get(&key), dt_secs) {
                (Some(&prev), Some(dt)) if total_ticks >= prev => {
                    let delta = total_ticks - prev;
                    f64_to_f32(u64_to_f64(delta) / (u64_to_f64(clk_tck) * dt))
                }
                _ => 0.0,
            };
            next_ticks.insert(key, total_ticks);

            let meta = if enriched_pids.contains(&p.pid) {
                if let Some(cached) = self.meta_cache.get(&key) {
                    cached.clone()
                } else {
                    let loaded = read_proc_meta(
                        &proc_root.join(p.pid.to_string()),
                        &mut self.user_cache,
                        resolver,
                    );
                    self.meta_cache.insert(key, loaded.clone());
                    loaded
                }
            } else {
                CachedProcMeta::default()
            };

            out.push(ProcInfo {
                pid: p.pid,
                ppid: p.ppid,
                uid: meta.uid,
                user: meta.user,
                comm: p.comm,
                cmdline: meta.cmdline,
                start_ticks: p.start_ticks,
                cpu_cores,
                rss_bytes: Some(p.rss_pages.saturating_mul(page_size)),
                container: meta.container,
                local_rank: meta.local_rank,
            });
        }

        self.meta_cache.retain(|k, _| next_ticks.contains_key(k));
        self.prev_ticks = next_ticks;
        out
    }
}

/// Parses `/proc/<pid>/stat` by anchoring on the first `'('` and last `')'`.
pub(crate) fn parse_proc_stat(raw: &str) -> Option<ParsedStat> {
    let open = raw.find('(')?;
    let close = raw.rfind(')')?;
    if close <= open {
        return None;
    }
    let pid: u32 = raw.get(..open)?.trim().parse().ok()?;
    let comm = raw.get(open + 1..close)?.to_owned();
    let rest = raw.get(close + 1..)?;

    let mut it = rest.split_whitespace();
    let _state = it.next()?;
    let parent_pid: u32 = it.next()?.parse().ok()?;
    let utime: u64 = it.nth(9)?.parse().ok()?;
    let stime: u64 = it.next()?.parse().ok()?;
    let start_ticks: u64 = it.nth(6)?.parse().ok()?;
    let _vsize = it.next()?;
    let rss_raw: i64 = it.next()?.parse().ok()?;
    let rss_pages = u64::try_from(rss_raw).unwrap_or(0);

    Some(ParsedStat {
        pid,
        ppid: parent_pid,
        comm,
        utime,
        stime,
        start_ticks,
        rss_pages,
    })
}

fn compute_enriched_pids(
    gpu_pids: &[u32],
    ppid_of: &HashMap<u32, u32>,
    children: &HashMap<u32, Vec<u32>>,
) -> HashSet<u32> {
    let mut seeds = HashSet::new();
    let mut enriched = HashSet::new();

    for &gpu_pid in gpu_pids {
        if !ppid_of.contains_key(&gpu_pid) {
            continue;
        }
        if gpu_pid <= 2 {
            enriched.insert(gpu_pid);
            continue;
        }
        let mut cur = gpu_pid;
        let mut visited_up = HashSet::new();
        while cur > 2 && visited_up.insert(cur) {
            let Some(&parent) = ppid_of.get(&cur) else {
                break;
            };
            seeds.insert(cur);
            cur = parent;
        }
    }

    let mut stack: Vec<u32> = seeds.into_iter().collect();
    while let Some(pid) = stack.pop() {
        if !enriched.insert(pid) || pid <= 2 {
            continue;
        }
        if let Some(kids) = children.get(&pid) {
            for &kid in kids {
                if !enriched.contains(&kid) {
                    stack.push(kid);
                }
            }
        }
    }

    enriched
}

fn read_proc_meta(
    pid_dir: &Path,
    user_cache: &mut HashMap<u32, Option<String>>,
    resolver: &dyn Fn(u32) -> Option<String>,
) -> CachedProcMeta {
    let uid = std::fs::read_to_string(pid_dir.join("status"))
        .ok()
        .and_then(|s| parse_status_uid(&s));
    let user = uid.and_then(|u| user_cache.entry(u).or_insert_with(|| resolver(u)).clone());
    let cmdline = std::fs::read(pid_dir.join("cmdline"))
        .ok()
        .and_then(|b| parse_cmdline(&b));
    let container = std::fs::read_to_string(pid_dir.join("cgroup"))
        .ok()
        .and_then(|s| parse_container_id(&s));
    let local_rank = std::fs::read(pid_dir.join("environ"))
        .ok()
        .and_then(|b| parse_local_rank(&b));

    CachedProcMeta {
        uid,
        user,
        cmdline,
        container,
        local_rank,
    }
}

fn parse_status_uid(status: &str) -> Option<u32> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("Uid:"))?
        .split_whitespace()
        .next()?
        .parse::<u32>()
        .ok()
}

fn parse_cmdline(bytes: &[u8]) -> Option<String> {
    let joined = String::from_utf8_lossy(bytes)
        .trim_end_matches('\0')
        .replace('\0', " ");
    let trimmed = joined.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

pub(crate) fn parse_container_id(cgroup_text: &str) -> Option<String> {
    for line in cgroup_text.lines() {
        let Some(cgroup_path) = line.splitn(3, ':').nth(2) else {
            continue;
        };
        for seg in cgroup_path.rsplit('/') {
            if let Some(short) = extract_short_container_id(seg) {
                return Some(short);
            }
        }
    }
    None
}

fn extract_short_container_id(segment: &str) -> Option<String> {
    let trimmed = segment.trim();
    let base = trimmed
        .strip_suffix(".scope")
        .or_else(|| trimmed.strip_suffix(".slice"))
        .unwrap_or(trimmed);

    let candidate = if is_64_hex(base) {
        Some(base)
    } else if let Some((_, tail)) = base.rsplit_once('-')
        && is_64_hex(tail)
    {
        Some(tail)
    } else if let Some((_, tail)) = base.rsplit_once(':')
        && is_64_hex(tail)
    {
        Some(tail)
    } else {
        None
    };

    candidate
        .and_then(|hex| hex.get(..12))
        .map(str::to_ascii_lowercase)
}

fn is_64_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn parse_local_rank(environ: &[u8]) -> Option<u32> {
    environ.split(|&b| b == 0).find_map(|entry| {
        let val = entry.strip_prefix(b"LOCAL_RANK=")?;
        std::str::from_utf8(val).ok()?.trim().parse::<u32>().ok()
    })
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use super::{parse_container_id, parse_local_rank, parse_proc_stat};
    use crate::source::host::HostReader;
    use crate::source::host::tests::TestRoot;

    fn stat_line(
        pid: u32,
        comm: &str,
        parent_pid: u32,
        utime: u64,
        stime: u64,
        start_ticks: u64,
        rss_pages: i64,
    ) -> String {
        format!(
            "{pid} ({comm}) S {parent_pid} 1 1 0 -1 0 0 0 0 0 {utime} {stime} 0 0 20 0 1 0 {start_ticks} 100000 {rss_pages}\n"
        )
    }

    #[test]
    fn container_id_and_local_rank_edge_cases() {
        let hex64 = "a1b2c3d4e5f60123456789abcdef0123456789abcdef0123456789abcdef0123";
        assert_eq!(
            parse_container_id(&format!("0::/system.slice/docker-{hex64}.scope")),
            Some("a1b2c3d4e5f6".into())
        );
        assert_eq!(
            parse_container_id(&format!("0::/kubepods/pod1/cri-containerd:{hex64}")),
            Some("a1b2c3d4e5f6".into())
        );
        assert_eq!(
            parse_container_id(&format!("0::/user.slice/libpod-{hex64}.scope/container")),
            Some("a1b2c3d4e5f6".into())
        );
        // 65 hex chars must not match.
        assert_eq!(parse_container_id(&format!("0::/docker/{hex64}a")), None);
        assert_eq!(parse_container_id("malformed-no-colons"), None);

        assert_eq!(parse_local_rank(b"LOCAL_RANK=bad\0"), None);
        assert_eq!(parse_local_rank(b"LOCAL_RANK=-1\0"), None);
        assert_eq!(parse_local_rank(b"LOCAL_RANK=4\0"), Some(4));

        // Reversed parens and truncated stat lines return None cleanly.
        assert!(parse_proc_stat("12 )bad( S 1").is_none());
        assert!(parse_proc_stat("bad (x) S 1").is_none());
        assert!(parse_proc_stat("12 (x) S 1 1 1").is_none());
    }

    #[test]
    fn parses_tricky_comm_computes_cpu_and_rss_and_handles_pid_reuse() {
        let dir = TestRoot::new("proc-stat");
        dir.write(
            "proc/42/stat",
            &stat_line(42, "weird (name)\n ) x", 1, 100, 50, 5000, 256),
        );
        dir.write(
            "proc/43/stat",
            &stat_line(43, "neg_rss", 1, 10, 10, 5001, -5),
        );
        dir.write("proc/not_a_pid/stat", "bad");
        dir.write("proc/999999999999999/stat", "overflow u32 dir");
        dir.write("proc/99/stat", "malformed stat without parens");

        let mut reader = HostReader::with_root(dir.path())
            .with_clk_tck(100)
            .with_page_size(4096);

        let first = reader.sample(None, &[], &[]);
        assert_eq!(first.procs.len(), 2);
        assert_eq!(first.procs[0].pid, 42);
        assert_eq!(first.procs[0].ppid, 1);
        assert_eq!(first.procs[0].comm, "weird (name)\n ) x");
        assert_eq!(first.procs[0].start_ticks, 5000);
        assert_eq!(first.procs[0].rss_bytes, Some(256 * 4096));
        assert!((first.procs[0].cpu_cores - 0.0).abs() < f32::EPSILON);
        assert_eq!(first.procs[1].rss_bytes, Some(0));

        dir.write(
            "proc/42/stat",
            &stat_line(42, "weird (name)\n ) x", 1, 200, 100, 5000, 512),
        );
        let second = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert!((second.procs[0].cpu_cores - 1.5).abs() < 1e-5);
        assert_eq!(second.procs[0].rss_bytes, Some(512 * 4096));

        dir.write(
            "proc/42/stat",
            &stat_line(42, "reused", 1, 800, 100, 6000, 64),
        );
        let third = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert_eq!(third.procs[0].comm, "reused");
        assert_eq!(third.procs[0].start_ticks, 6000);
        assert!((third.procs[0].cpu_cores - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn two_tier_subtree_enrichment_and_caching() {
        let dir = TestRoot::new("proc-tree");

        for (pid, comm, parent_pid, start) in [
            (1, "systemd", 0, 10),
            (100, "cron", 1, 20),
            (500, "bash", 1, 30),
            (800, "torchrun", 500, 40),
            (801, "python", 800, 50),
            (802, "python", 800, 51),
            (811, "python", 801, 60),
            (900, "vllm", 1, 70),
            (901, "vllm-worker", 900, 71),
        ] {
            dir.write(
                &format!("proc/{pid}/stat"),
                &stat_line(pid, comm, parent_pid, 10, 5, start, 10),
            );
            dir.write(
                &format!("proc/{pid}/status"),
                "Name:\tx\nUid:\t1000\t1000\t1000\t1000\n",
            );
            dir.write(
                &format!("proc/{pid}/cmdline"),
                &format!("{comm}\0--pid={pid}\0"),
            );
        }

        dir.write(
            "proc/801/cgroup",
            "0::/kubepods.slice/kubepods-pod123.slice/cri-containerd-0123456789abcdef0123456789abcdef0123456789abcdef0123456789ABCDEF.scope\n",
        );
        dir.write_bytes(
            "proc/801/environ",
            b"PATH=/bin\0BIN=\xff\xfe\0FAKE_LOCAL_RANK=9\0LOCAL_RANK=0\0",
        );
        dir.write_bytes("proc/801/cmdline", b"python\0train.py\0\xffarg\0\0");

        dir.write(
            "proc/900/cgroup",
            "12:pids:/docker/fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210\n",
        );
        dir.write(
            "proc/800/cgroup",
            "0::/user.slice/user-1000.slice/session-2.scope\n",
        );

        let resolver_calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = Arc::clone(&resolver_calls);
        let mut reader = HostReader::with_root(dir.path()).with_user_resolver(move |uid| {
            calls_clone.fetch_add(1, Ordering::Relaxed);
            (uid == 1000).then(|| "alice".to_owned())
        });

        let s1 = reader.sample(None, &[], &[801, 900]);

        let p1 = s1.procs.iter().find(|p| p.pid == 1).unwrap();
        assert_eq!(p1.cmdline, None);
        assert_eq!(p1.uid, None);

        let p100 = s1.procs.iter().find(|p| p.pid == 100).unwrap();
        assert_eq!(p100.cmdline, None);
        assert_eq!(p100.uid, None);

        for pid in [500, 800, 801, 802, 811, 900, 901] {
            let p = s1.procs.iter().find(|p| p.pid == pid).unwrap();
            assert_eq!(p.uid, Some(1000), "pid {pid}");
            assert_eq!(p.user.as_deref(), Some("alice"), "pid {pid}");
            assert!(p.cmdline.is_some(), "pid {pid}");
        }

        assert_eq!(resolver_calls.load(Ordering::Relaxed), 1);

        let p800 = s1.procs.iter().find(|p| p.pid == 800).unwrap();
        assert_eq!(p800.container, None);

        let p801 = s1.procs.iter().find(|p| p.pid == 801).unwrap();
        assert_eq!(p801.container.as_deref(), Some("0123456789ab"));
        assert_eq!(p801.local_rank, Some(0));
        assert!(
            p801.cmdline
                .as_deref()
                .unwrap()
                .starts_with("python train.py ")
        );

        let p900 = s1.procs.iter().find(|p| p.pid == 900).unwrap();
        assert_eq!(p900.container.as_deref(), Some("fedcba987654"));

        dir.write("proc/801/cmdline", "overwritten\0");
        dir.write("proc/801/environ", "LOCAL_RANK=7\0");
        let s2 = reader.sample(Some(Duration::from_secs(1)), &[], &[801, 900]);
        let p801_cached = s2.procs.iter().find(|p| p.pid == 801).unwrap();
        assert_eq!(p801_cached.cmdline, p801.cmdline);
        assert_eq!(p801_cached.local_rank, Some(0));

        dir.write(
            "proc/801/stat",
            &stat_line(801, "python", 800, 20, 5, 99, 10),
        );
        let s3 = reader.sample(Some(Duration::from_secs(1)), &[], &[801]);
        let p801_new = s3.procs.iter().find(|p| p.pid == 801).unwrap();
        assert_eq!(p801_new.cmdline.as_deref(), Some("overwritten"));
        assert_eq!(p801_new.local_rank, Some(7));
    }

    #[test]
    fn handles_cycles_pid1_gpu_kernel_threads_and_unreadable_metadata() {
        let dir = TestRoot::new("proc-unreadable");
        dir.write("proc/1/stat", &stat_line(1, "systemd", 0, 1, 1, 10, 4));
        dir.write("proc/200/stat", &stat_line(200, "daemon", 1, 1, 1, 20, 4));
        dir.write("proc/200/cmdline", "should-not-be-read\0");
        dir.write("proc/300/stat", &stat_line(300, "a", 301, 1, 1, 100, 4));
        dir.write(
            "proc/301/stat",
            &stat_line(301, "kworker", 300, 1, 1, 101, 0),
        );
        dir.write("proc/301/cmdline", "");
        dir.write(
            "proc/302/stat",
            &stat_line(302, "orphan", 9999, 1, 1, 102, 4),
        );
        dir.mkdir("proc/300/environ");
        if !nix::unistd::Uid::effective().is_root() {
            dir.write("proc/300/status", "Uid:\t1000\t1000\t1000\t1000\n");
            dir.chmod("proc/300/status", 0o000);
        }

        let mut reader = HostReader::with_root(dir.path());
        // Even if PID 1 is passed in gpu_pids, children of PID 1 (like 200) are NOT expanded.
        let s = reader.sample(None, &[], &[1, 300, 302, 99999]);
        assert_eq!(s.procs.len(), 5);
        let p200 = s.procs.iter().find(|p| p.pid == 200).unwrap();
        assert_eq!(p200.cmdline, None);

        let p300 = s.procs.iter().find(|p| p.pid == 300).unwrap();
        assert_eq!(p300.uid, None);
        assert_eq!(p300.cmdline, None);
        assert_eq!(p300.local_rank, None);

        let p301 = s.procs.iter().find(|p| p.pid == 301).unwrap();
        assert_eq!(p301.cmdline, None);
    }
}
