// src/source/host/net.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Host network interface readers (`InfiniBand` preferred, physical Ethernet fallback).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::snapshot::{NicKind, NicSample};
use crate::source::host::u64_to_f64;

const IB_WORD_BYTES: f64 = 4.0;
const ETH_UNIT_BYTES: f64 = 1.0;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct NicKey {
    is_ib: bool,
    name: String,
}

#[derive(Clone, Copy, Debug, Default)]
struct NicCounters {
    tx: Option<u64>,
    rx: Option<u64>,
}

#[derive(Debug)]
struct RawNic {
    name: String,
    kind: NicKind,
    tx: Option<u64>,
    rx: Option<u64>,
    bytes_per_unit: f64,
    rate_bytes_per_s: Option<f64>,
    device_path: PathBuf,
}

#[derive(Debug)]
pub(crate) struct DiscoveredNic {
    pub(crate) sample: NicSample,
    pub(crate) device_path: PathBuf,
}

#[derive(Debug, Default)]
pub(crate) struct NicState {
    prev: HashMap<NicKey, NicCounters>,
}

impl NicState {
    pub(crate) fn sample(&mut self, root: &Path, dt_secs: Option<f64>) -> Vec<DiscoveredNic> {
        let mut raw = scan_infiniband(root);
        if raw.is_empty() {
            raw = scan_ethernet(root);
        }
        raw.sort_by(|a, b| a.name.cmp(&b.name));

        let mut next_prev = HashMap::with_capacity(raw.len());
        let mut out = Vec::with_capacity(raw.len());

        for nic in raw {
            let key = NicKey {
                is_ib: nic.kind == NicKind::Infiniband,
                name: nic.name.clone(),
            };
            let prev = self.prev.get(&key).copied().unwrap_or_default();
            let tx_bytes_per_s = delta_rate(prev.tx, nic.tx, nic.bytes_per_unit, dt_secs);
            let rx_bytes_per_s = delta_rate(prev.rx, nic.rx, nic.bytes_per_unit, dt_secs);

            next_prev.insert(
                key,
                NicCounters {
                    tx: nic.tx,
                    rx: nic.rx,
                },
            );

            out.push(DiscoveredNic {
                sample: NicSample {
                    name: nic.name,
                    kind: nic.kind,
                    tx_bytes_per_s,
                    rx_bytes_per_s,
                    rate_bytes_per_s: nic.rate_bytes_per_s,
                },
                device_path: nic.device_path,
            });
        }

        self.prev = next_prev;
        out
    }
}

fn delta_rate(
    prev: Option<u64>,
    cur: Option<u64>,
    bytes_per_unit: f64,
    dt_secs: Option<f64>,
) -> f64 {
    let (Some(prev), Some(cur), Some(dt)) = (prev, cur, dt_secs) else {
        return 0.0;
    };
    if cur < prev {
        return 0.0;
    }
    (u64_to_f64(cur - prev) * bytes_per_unit) / dt
}

fn scan_infiniband(root: &Path) -> Vec<RawNic> {
    let ib_root = root.join("sys/class/infiniband");
    let mut out = Vec::new();

    for dev_name in list_dir_names(&ib_root) {
        let dev_dir = ib_root.join(&dev_name);
        let ports_root = dev_dir.join("ports");
        let mut active_ports = Vec::new();

        for port_name in list_dir_names(&ports_root) {
            let one_port = ports_root.join(&port_name);
            if !is_ib_port_active(&one_port) {
                continue;
            }
            let counters = one_port.join("counters");
            let tx = read_trimmed_u64(&counters.join("port_xmit_data"));
            let rx = read_trimmed_u64(&counters.join("port_rcv_data"));
            let rate_bytes_per_s = std::fs::read_to_string(one_port.join("rate"))
                .ok()
                .and_then(|s| parse_ib_rate(&s));
            active_ports.push((port_name, tx, rx, rate_bytes_per_s));
        }

        let multi = active_ports.len() > 1;
        let device_path = dev_dir.join("device");
        for (port_name, tx, rx, rate_bytes_per_s) in active_ports {
            let name = if multi {
                format!("{dev_name}/{port_name}")
            } else {
                dev_name.clone()
            };
            out.push(RawNic {
                name,
                kind: NicKind::Infiniband,
                tx,
                rx,
                bytes_per_unit: IB_WORD_BYTES,
                rate_bytes_per_s,
                device_path: device_path.clone(),
            });
        }
    }

    out
}

fn is_ib_port_active(port_dir: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(port_dir.join("state")) else {
        return true;
    };
    let state = raw.split_once(':').map_or(raw.as_str(), |(_, name)| name);
    state.trim().eq_ignore_ascii_case("ACTIVE")
}

pub(crate) fn parse_ib_rate(raw: &str) -> Option<f64> {
    let mut tokens = raw.split_whitespace();
    let value: f64 = tokens.next()?.parse().ok()?;
    if value <= 0.0 || !value.is_finite() {
        return None;
    }
    let unit = tokens.next()?.to_ascii_lowercase();
    let bits_per_unit = match unit.as_str() {
        "gb/sec" | "gb/s" | "gbps" => 1.0e9,
        "mb/sec" | "mb/s" | "mbps" => 1.0e6,
        "tb/sec" | "tb/s" | "tbps" => 1.0e12,
        _ => return None,
    };
    Some((value * bits_per_unit) / 8.0)
}

fn scan_ethernet(root: &Path) -> Vec<RawNic> {
    let net_root = root.join("sys/class/net");
    let mut out = Vec::new();

    for iface in list_dir_names(&net_root) {
        if !is_physical_eth_name(&iface) {
            continue;
        }
        let iface_dir = net_root.join(&iface);
        let device_path = iface_dir.join("device");
        if std::fs::symlink_metadata(&device_path).is_err() {
            continue;
        }
        let stats = iface_dir.join("statistics");
        let tx = read_trimmed_u64(&stats.join("tx_bytes"));
        let rx = read_trimmed_u64(&stats.join("rx_bytes"));
        let rate_bytes_per_s = read_eth_speed_bytes_per_s(&iface_dir.join("speed"));

        out.push(RawNic {
            name: iface,
            kind: NicKind::Ethernet,
            tx,
            rx,
            bytes_per_unit: ETH_UNIT_BYTES,
            rate_bytes_per_s,
            device_path,
        });
    }

    out
}

pub(crate) fn is_physical_eth_name(name: &str) -> bool {
    const EXCLUDED_PREFIXES: [&str; 10] = [
        "veth", "docker", "br-", "virbr", "cni", "flannel", "cali", "tun", "tap", "bond",
    ];
    if name == "lo" {
        return false;
    }
    !EXCLUDED_PREFIXES.iter().any(|p| name.starts_with(p))
}

fn read_eth_speed_bytes_per_s(path: &Path) -> Option<f64> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mbps: i64 = raw.trim().parse().ok()?;
    let mbps = u64::try_from(mbps).ok().filter(|&v| v > 0)?;
    Some((u64_to_f64(mbps) * 1_000_000.0) / 8.0)
}

fn read_trimmed_u64(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

fn list_dir_names(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::time::Duration;

    use super::parse_ib_rate;
    use crate::snapshot::NicKind;
    use crate::source::host::HostReader;
    use crate::source::host::tests::TestRoot;

    #[test]
    fn ib_rate_units_and_invalid_values() {
        assert_eq!(parse_ib_rate("400 Gb/sec (4X NDR)"), Some(50.0e9));
        assert_eq!(parse_ib_rate("100 Gb/sec"), Some(12.5e9));
        assert_eq!(parse_ib_rate("1000 Mb/sec"), Some(125.0e6));
        assert_eq!(parse_ib_rate("1.6 Tb/sec"), Some(200.0e9));
        assert_eq!(parse_ib_rate("0 Gb/sec"), None);
        assert_eq!(parse_ib_rate("-10 Gb/sec"), None);
        assert_eq!(parse_ib_rate("100"), None);
        assert_eq!(parse_ib_rate("100 fortnights"), None);
        assert_eq!(parse_ib_rate(""), None);
    }

    #[test]
    fn infiniband_word_counters_rates_and_multiport_naming() {
        let dir = TestRoot::new("ib");
        dir.write(
            "sys/class/infiniband/mlx5_1/ports/1/counters/port_xmit_data",
            "1000\n",
        );
        dir.write(
            "sys/class/infiniband/mlx5_1/ports/1/counters/port_rcv_data",
            "2000\n",
        );
        dir.write(
            "sys/class/infiniband/mlx5_1/ports/1/rate",
            "400 Gb/sec (4X NDR)\n",
        );
        dir.write("sys/class/infiniband/mlx5_1/ports/1/state", "4: ACTIVE\n");
        dir.write("sys/class/infiniband/mlx5_1/ports/2/state", "1: DOWN\n");
        dir.write("sys/class/infiniband/mlx5_1/ports/3/state", "0: NOP\n");

        dir.write(
            "sys/class/infiniband/mlx5_0/ports/1/counters/port_xmit_data",
            "500\n",
        );
        dir.write(
            "sys/class/infiniband/mlx5_0/ports/1/counters/port_rcv_data",
            "600\n",
        );
        dir.write("sys/class/infiniband/mlx5_0/ports/1/rate", "100 Gb/sec\n");

        dir.write(
            "sys/class/infiniband/mlx5_0/ports/2/counters/port_xmit_data",
            "700\n",
        );
        dir.write(
            "sys/class/infiniband/mlx5_0/ports/2/counters/port_rcv_data",
            "800\n",
        );
        dir.write("sys/class/infiniband/mlx5_0/ports/2/rate", "unknown\n");

        dir.mkdir("sys/class/net/eth0/device");
        dir.write("sys/class/net/eth0/statistics/tx_bytes", "99999\n");
        dir.write("sys/class/net/eth0/statistics/rx_bytes", "99999\n");

        let mut reader = HostReader::with_root(dir.path());
        let first = reader.sample(None, &[], &[]);
        let names: Vec<&str> = first.nics.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["mlx5_0/1", "mlx5_0/2", "mlx5_1"]);
        assert!(first.nics.iter().all(|n| n.kind == NicKind::Infiniband));
        assert_eq!(first.nics[0].rate_bytes_per_s, Some(100.0e9 / 8.0));
        assert_eq!(first.nics[1].rate_bytes_per_s, None);
        assert_eq!(first.nics[2].rate_bytes_per_s, Some(400.0e9 / 8.0));
        assert!((first.nics[2].tx_bytes_per_s - 0.0).abs() < f64::EPSILON);

        dir.write(
            "sys/class/infiniband/mlx5_1/ports/1/counters/port_xmit_data",
            "1250\n",
        );
        dir.write(
            "sys/class/infiniband/mlx5_1/ports/1/counters/port_rcv_data",
            "2500\n",
        );
        dir.write(
            "sys/class/infiniband/mlx5_0/ports/1/counters/port_xmit_data",
            "10\n",
        );

        let second = reader.sample(Some(Duration::from_millis(500)), &[], &[]);
        let mlx5_1 = second.nics.iter().find(|n| n.name == "mlx5_1").unwrap();
        assert!((mlx5_1.tx_bytes_per_s - 2000.0).abs() < 1e-6);
        assert!((mlx5_1.rx_bytes_per_s - 4000.0).abs() < 1e-6);

        let mlx5_0_1 = second.nics.iter().find(|n| n.name == "mlx5_0/1").unwrap();
        assert!((mlx5_0_1.tx_bytes_per_s - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn ethernet_fallback_filters_virtual_interfaces_and_sorts() {
        let dir = TestRoot::new("eth");
        for (iface, tx, rx, speed) in [
            ("eno2", "1000", "2000", "25000"),
            ("eth0", "500", "1500", "-1"),
            ("eth1", "bad", "0", "0"),
        ] {
            dir.mkdir(&format!("sys/class/net/{iface}/device"));
            dir.write(&format!("sys/class/net/{iface}/statistics/tx_bytes"), tx);
            dir.write(&format!("sys/class/net/{iface}/statistics/rx_bytes"), rx);
            dir.write(&format!("sys/class/net/{iface}/speed"), speed);
        }

        dir.write("sys/class/net/virtual0/statistics/tx_bytes", "100");
        for excluded in [
            "lo",
            "veth123",
            "docker0",
            "br-abcd",
            "virbr0",
            "cni0",
            "flannel.1",
            "cali123",
            "tun0",
            "tap0",
            "bond0",
        ] {
            dir.mkdir(&format!("sys/class/net/{excluded}/device"));
            dir.write(
                &format!("sys/class/net/{excluded}/statistics/tx_bytes"),
                "100",
            );
        }

        let mut reader = HostReader::with_root(dir.path());
        let first = reader.sample(None, &[], &[]);
        let names: Vec<&str> = first.nics.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["eno2", "eth0", "eth1"]);
        assert_eq!(first.nics[0].kind, NicKind::Ethernet);
        assert_eq!(
            first.nics[0].rate_bytes_per_s,
            Some(25_000.0 * 1_000_000.0 / 8.0)
        );
        assert_eq!(first.nics[1].rate_bytes_per_s, None);
        assert_eq!(first.nics[2].rate_bytes_per_s, None);

        dir.write("sys/class/net/eno2/statistics/tx_bytes", "5000");
        dir.write("sys/class/net/eno2/statistics/rx_bytes", "10000");
        let second = reader.sample(Some(Duration::from_secs(2)), &[], &[]);
        assert!((second.nics[0].tx_bytes_per_s - 2000.0).abs() < 1e-6);
        assert!((second.nics[0].rx_bytes_per_s - 4000.0).abs() < 1e-6);
    }

    #[test]
    fn ethernet_until_an_infiniband_port_becomes_active() {
        let dir = TestRoot::new("fallback");
        dir.mkdir("sys/class/net/eth0/device");
        dir.write("sys/class/net/eth0/statistics/tx_bytes", "100");
        dir.write("sys/class/net/eth0/statistics/rx_bytes", "200");
        let mut reader = HostReader::with_root(dir.path());
        assert_eq!(reader.sample(None, &[], &[]).nics[0].name, "eth0");
        dir.write("sys/class/infiniband/mlx5_1/ports/1/state", "2: INIT");
        dir.write("sys/class/infiniband/mlx5_1/ports/2/state", "3: ARMED");
        dir.write("sys/class/infiniband/mlx5_1/ports/3/state", "INACTIVE");
        dir.write("sys/class/net/eth0/statistics/tx_bytes", "150");
        let sample = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert_eq!(sample.nics[0].name, "eth0");
        assert!((sample.nics[0].tx_bytes_per_s - 50.0).abs() < f64::EPSILON);

        dir.write("sys/class/infiniband/mlx5_1/ports/2/state", "4: ACTIVE\n");
        let sample = reader.sample(Some(Duration::from_secs(1)), &[], &[]);
        assert_eq!(sample.nics.len(), 1);
        assert_eq!(sample.nics[0].name, "mlx5_1");
    }
}
