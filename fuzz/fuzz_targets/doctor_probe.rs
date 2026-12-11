// fuzz/fuzz_targets/doctor_probe.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

#![no_main]

use std::io;
use std::path::Path;
use std::time::Duration;

use libfuzzer_sys::fuzz_target;
use smtop::doctor::{self, Probe};

struct FuzzProbe<'a> {
    slots: [&'a [u8]; 8],
    flags: u8,
}

impl<'a> FuzzProbe<'a> {
    fn from_bytes(data: &'a [u8]) -> Self {
        let flags = data.first().copied().unwrap_or(0);
        let body = data.get(1..).unwrap_or(&[]);
        let mut slots: [&'a [u8]; 8] = [&[]; 8];
        for (i, part) in body.split(|&b| b == 0).take(8).enumerate() {
            slots[i] = part;
        }
        Self { slots, flags }
    }

    fn text(&self, idx: usize) -> String {
        String::from_utf8_lossy(self.slots[idx & 7]).into_owned()
    }

    fn bit(&self, idx: u8) -> bool {
        (self.flags >> (idx & 7)) & 1 == 1
    }
}

impl Probe for FuzzProbe<'_> {
    fn run(&self, program: &str, args: &[&str], _: Duration) -> Result<String, String> {
        let slot = match (program, args.first().copied()) {
            (_, Some("-p")) => 0,
            ("nvidia-smi", Some("--query-compute-apps=pid,gpu_uuid,used_gpu_memory")) => 1,
            ("nvidia-smi", _) => 2,
            ("dcgmi", Some("discovery")) => 3,
            ("dcgmi", Some("profile")) => 4,
            ("dcgmi", Some("dmon")) => 5,
            ("dcgmi", Some("topo" | "nvlink")) => 6,
            _ => 7,
        };
        if self.bit(u8::try_from(slot).unwrap_or(0)) {
            Ok(self.text(slot))
        } else {
            Err(self.text(slot))
        }
    }

    fn read(&self, path: &Path) -> io::Result<String> {
        let s = path.to_string_lossy();
        let slot = if s.ends_with("/stat") {
            1
        } else if s.ends_with("/cmdline") {
            2
        } else {
            3
        };
        if self.bit(u8::try_from(slot + 3).unwrap_or(0)) {
            Ok(self.text(slot))
        } else {
            Err(io::ErrorKind::NotFound.into())
        }
    }

    fn list(&self, _: &Path) -> io::Result<Vec<String>> {
        if !self.bit(7) {
            return Err(io::ErrorKind::NotFound.into());
        }
        let entries: Vec<String> = self
            .text(6)
            .split_whitespace()
            .take(3)
            .filter(|name| !name.contains('/'))
            .map(str::to_owned)
            .collect();
        Ok(entries)
    }

    fn http_get(&self, _: &str, _: &str, _: Duration) -> Result<String, String> {
        if self.bit(6) {
            Ok(self.text(7))
        } else {
            Err(self.text(7))
        }
    }

    fn dcgm_bindings(&self) -> Result<String, String> {
        if self.bit(5) {
            Ok(self.text(4))
        } else {
            Err(self.text(4))
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > 8192 {
        return;
    }
    let probe = FuzzProbe::from_bytes(data);
    let mut out = Vec::new();
    let _ = doctor::write_report(&probe, &mut out);
});
