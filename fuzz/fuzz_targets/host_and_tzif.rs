// fuzz/fuzz_targets/host_and_tzif.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

#![no_main]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

use libfuzzer_sys::fuzz_target;
use smtop::app::clock::resolve_timezone;
use smtop::source::host::HostReader;

fn scratch_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| {
        let base = std::env::temp_dir().join(format!("smtop-fuzz-{}", std::process::id()));
        let _ = fs::create_dir_all(base.join("etc"));
        let _ = fs::create_dir_all(base.join("proc/42"));
        let _ = fs::create_dir_all(base.join("sys/class/net/eth0"));
        base
    })
}

fuzz_target!(|data: &[u8]| {
    if data.len() > 16_384 {
        return;
    }
    let root = scratch_root();
    let ts_bytes: [u8; 8] = data
        .get(..8)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; 8]);
    let unix_secs = i64::from_le_bytes(ts_bytes);

    let _ = fs::write(root.join("etc/localtime"), data);
    let tz_from_file = resolve_timezone(None, root);
    let _ = tz_from_file.offset_at(unix_secs);
    let _ = tz_from_file.format_time(SystemTime::UNIX_EPOCH);

    if let Ok(tz_str) = std::str::from_utf8(data) {
        let tz_from_env = resolve_timezone(Some(tz_str), root);
        let _ = tz_from_env.offset_at(unix_secs);
    }

    let mut parts = data.split(|&b| b == 0);
    let _ = fs::write(root.join("proc/stat"), parts.next().unwrap_or(&[]));
    let _ = fs::write(root.join("proc/meminfo"), parts.next().unwrap_or(&[]));
    let _ = fs::write(root.join("proc/diskstats"), parts.next().unwrap_or(&[]));
    let _ = fs::write(root.join("proc/net/dev"), parts.next().unwrap_or(&[]));
    let _ = fs::write(root.join("proc/42/stat"), parts.next().unwrap_or(&[]));
    let _ = fs::write(root.join("proc/42/cmdline"), parts.next().unwrap_or(&[]));
    let _ = fs::write(
        root.join("sys/class/net/eth0/speed"),
        parts.next().unwrap_or(&[]),
    );

    let mut reader = HostReader::with_root(root)
        .with_clk_tck(100)
        .with_page_size(4096)
        .with_user_resolver(|uid| Some(format!("u{uid}")));
    let bus_ids = ["0000:10:00.0"];
    let pids = [42_u32];
    let _ = reader.sample(None, &bus_ids, &pids);
    let _ = reader.sample(Some(Duration::from_secs(1)), &bus_ids, &pids);
});
