// src/source/host/topo.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! `PCIe` switch and `NUMA` placement discovery from sysfs.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

use crate::snapshot::{TopoEntry, Topology};
use crate::source::host::net::DiscoveredNic;

const MAX_SYMLINK_HOPS: usize = 40;

#[derive(Debug)]
enum Step {
    Parent,
    Normal(OsString),
}

pub(crate) fn resolve_topology(
    root: &Path,
    gpu_pci_bus_ids: &[&str],
    nics: &[DiscoveredNic],
) -> Topology {
    let pci_devices_dir = root.join("sys/bus/pci/devices");

    let gpus = gpu_pci_bus_ids
        .iter()
        .map(|&raw_id| {
            let Some(norm_bdf) = normalize_bdf(raw_id) else {
                return TopoEntry {
                    id: raw_id.to_owned(),
                    numa_node: None,
                    switch: None,
                };
            };
            let link_path = pci_devices_dir.join(norm_bdf);
            inspect_device(root, raw_id.to_owned(), &link_path)
        })
        .collect();

    let nic_entries = nics
        .iter()
        .map(|nic| inspect_device(root, nic.sample.name.clone(), &nic.device_path))
        .collect();

    Topology {
        gpus,
        nics: nic_entries,
    }
}

fn inspect_device(root: &Path, id: String, link_path: &Path) -> TopoEntry {
    let Some(resolved) = resolve_sysfs_path(root, link_path) else {
        return TopoEntry {
            id,
            numa_node: None,
            switch: None,
        };
    };
    let bdfs = extract_pci_bdfs(&resolved);
    let switch = pcie_switch_from_bdfs(&bdfs);
    let numa_node = read_numa_node(&resolved.join("numa_node"))
        .or_else(|| read_numa_node(&link_path.join("numa_node")));
    TopoEntry {
        id,
        numa_node,
        switch,
    }
}

/// Normalizes 8-digit (`00000000:0F:00.0`), 4-digit (`0000:0f:00.0`), or
/// domain-less (`0f:00.0`) `PCI` bus-device-function identifiers into Linux
/// sysfs form (`0000:0f:00.0`).
pub(crate) fn normalize_bdf(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('\0');
    let (left, func_str) = trimmed.rsplit_once('.')?;
    if func_str.len() != 1 {
        return None;
    }
    let func = u8::from_str_radix(func_str, 16).ok()?;
    if func > 7 {
        return None;
    }

    let mut parts = left.split(':');
    let first = parts.next()?;
    let second = parts.next()?;
    let (domain, bus_str, dev_str) = if let Some(third) = parts.next() {
        if parts.next().is_some() || first.is_empty() || first.len() > 8 {
            return None;
        }
        (u32::from_str_radix(first, 16).ok()?, second, third)
    } else {
        (0_u32, first, second)
    };

    if bus_str.is_empty() || bus_str.len() > 2 || dev_str.is_empty() || dev_str.len() > 2 {
        return None;
    }
    let bus = u8::from_str_radix(bus_str, 16).ok()?;
    let dev = u8::from_str_radix(dev_str, 16).ok()?;
    if dev > 0x1f {
        return None;
    }

    Some(format!("{domain:04x}:{bus:02x}:{dev:02x}.{func:x}"))
}

fn parse_full_bdf_segment(seg: &str) -> Option<String> {
    let (before_last_colon, _) = seg.rsplit_once(':')?;
    if !before_last_colon.contains(':') {
        return None;
    }
    normalize_bdf(seg)
}

fn is_pci_root_bus(seg: &str) -> bool {
    let Some(rest) = seg.strip_prefix("pci") else {
        return false;
    };
    let Some((domain, bus)) = rest.split_once(':') else {
        return false;
    };
    !domain.is_empty()
        && domain.len() <= 8
        && domain.bytes().all(|b| b.is_ascii_hexdigit())
        && !bus.is_empty()
        && bus.len() <= 2
        && bus.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn extract_pci_bdfs(resolved: &Path) -> Vec<String> {
    let segments: Vec<&str> = resolved
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => s.to_str(),
            _ => None,
        })
        .collect();

    if let Some(root_idx) = segments.iter().position(|s| is_pci_root_bus(s)) {
        return segments
            .get(root_idx + 1..)
            .unwrap_or_default()
            .iter()
            .map(|s| parse_full_bdf_segment(s))
            .take_while(Option::is_some)
            .flatten()
            .collect();
    }

    segments
        .iter()
        .filter_map(|s| parse_full_bdf_segment(s))
        .collect()
}

/// Given `[root_port, ..., endpoint]`, returns the top-level `PCIe` switch
/// upstream bridge `BDF` (`bdfs[1]`) when intermediate bridges exist between
/// the root port and the endpoint.
///
/// Multi-tier switches (such as Broadcom `PEX890xx` on `HGX` `H100`/`B200`)
/// expose internal virtual bridges beneath one shared upstream port
/// (`[root_port, switch_upstream, ..., sub_bridge, ..., endpoint]`). Returning
/// `bdfs[1]` groups every `GPU` and `NIC` sharing that `PXB` switch fabric.
pub(crate) fn pcie_switch_from_bdfs(bdfs: &[String]) -> Option<String> {
    if bdfs.len() < 3 {
        return None;
    }
    bdfs.get(1).cloned()
}

pub(crate) fn resolve_sysfs_path(root: &Path, path: &Path) -> Option<PathBuf> {
    if std::fs::symlink_metadata(path).is_err() {
        return None;
    }
    let rel = path.strip_prefix(root).ok()?;
    let mut queue = VecDeque::new();
    push_front(&mut queue, rel);

    let mut cur = root.to_path_buf();
    let mut hops = 0_usize;

    while let Some(step) = queue.pop_front() {
        match step {
            Step::Parent => {
                if cur != root {
                    cur.pop();
                }
            }
            Step::Normal(name) => {
                cur.push(&name);
                if let Ok(target) = std::fs::read_link(&cur) {
                    hops += 1;
                    if hops > MAX_SYMLINK_HOPS {
                        return None;
                    }
                    if target.is_absolute() {
                        cur = root.to_path_buf();
                        let inside = target.strip_prefix(root).unwrap_or(&target);
                        push_front(&mut queue, inside);
                    } else {
                        cur.pop();
                        push_front(&mut queue, &target);
                    }
                }
            }
        }
    }

    Some(cur)
}

fn push_front(queue: &mut VecDeque<Step>, path: &Path) {
    let steps: Vec<Step> = path
        .components()
        .filter_map(|c| match c {
            Component::ParentDir => Some(Step::Parent),
            Component::Normal(s) => Some(Step::Normal(s.to_owned())),
            Component::CurDir | Component::RootDir | Component::Prefix(_) => None,
        })
        .collect();
    for step in steps.into_iter().rev() {
        queue.push_front(step);
    }
}

fn read_numa_node(path: &Path) -> Option<u32> {
    let raw = std::fs::read_to_string(path).ok()?;
    let val: i32 = raw.trim().parse().ok()?;
    u32::try_from(val).ok()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::path::Path;

    use super::{extract_pci_bdfs, normalize_bdf, pcie_switch_from_bdfs, resolve_sysfs_path};
    use crate::source::host::HostReader;
    use crate::source::host::tests::TestRoot;

    #[test]
    fn bdf_normalization_and_switch_math() {
        assert_eq!(
            normalize_bdf("00000000:0F:00.0\0"),
            Some("0000:0f:00.0".into())
        );
        assert_eq!(normalize_bdf("0000:8a:1f.7"), Some("0000:8a:1f.7".into()));
        assert_eq!(normalize_bdf("0f:00.0"), Some("0000:0f:00.0".into()));
        assert_eq!(normalize_bdf("0000:00:20.0"), None);
        assert_eq!(normalize_bdf("0000:00:00.8"), None);
        assert_eq!(normalize_bdf("0000:00:00.z"), None);
        assert_eq!(normalize_bdf("0000:00:00.00"), None);
        assert_eq!(normalize_bdf("000000000:00:00.0"), None);
        assert_eq!(normalize_bdf(":00:00.0"), None);
        assert_eq!(normalize_bdf("zzzz:00:00.0"), None);
        assert_eq!(normalize_bdf("0000::00.0"), None);
        assert_eq!(normalize_bdf("0000:zz:00.0"), None);
        assert_eq!(normalize_bdf("0000:00:.0"), None);
        assert_eq!(normalize_bdf("0000:00:100.0"), None);
        assert_eq!(normalize_bdf("0000:00:zz.0"), None);
        assert_eq!(normalize_bdf("0:1:2:3.0"), None);
        assert_eq!(normalize_bdf("0000:100:00.0"), None);
        assert_eq!(normalize_bdf("no-dot"), None);
        assert_eq!(normalize_bdf("onlyone.0"), None);

        let three = vec![
            "0000:00:01.0".into(),
            "0000:01:00.0".into(),
            "0000:02:00.0".into(),
        ];
        assert_eq!(pcie_switch_from_bdfs(&three), Some("0000:01:00.0".into()));

        let fallback_bdfs = extract_pci_bdfs(Path::new(
            "/devices/pci_nocolon/pci:00/pci0000:/pci0000:100/pcizzzz:00/pci0000:zz/1:2/0000:00:01.0/0000:01:00.0/0000:02:00.0",
        ));
        assert_eq!(fallback_bdfs, three);

        let hgx_gpu0: Vec<String> = [
            "0000:0a:01.0",
            "0000:0b:00.0",
            "0000:0c:00.0",
            "0000:0d:00.0",
            "0000:0e:00.0",
            "0000:0f:00.0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let hgx_nic0: Vec<String> = [
            "0000:0a:01.0",
            "0000:0b:00.0",
            "0000:0c:08.0",
            "0000:13:00.0",
            "0000:14:10.0",
            "0000:15:00.0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(
            pcie_switch_from_bdfs(&hgx_gpu0),
            Some("0000:0b:00.0".into())
        );
        assert_eq!(
            pcie_switch_from_bdfs(&hgx_nic0),
            pcie_switch_from_bdfs(&hgx_gpu0)
        );
    }

    #[test]
    fn normalizes_8_digit_bdfs_and_detects_shared_pcie_switch_and_numa() {
        let dir = TestRoot::new("topo");

        let gpu0_dev = "sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:0f:00.0";
        let nic0_dev = "sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:02.0/0000:10:00.0";
        let gpu1_dev = "sys/devices/pci0000:80/0000:80:01.0/0000:8a:00.0";

        dir.write(&format!("{gpu0_dev}/numa_node"), "0\n");
        dir.write(&format!("{nic0_dev}/numa_node"), "0\n");
        dir.write(&format!("{gpu1_dev}/numa_node"), "-1\n");

        dir.mkdir("sys/bus/pci/devices");
        dir.symlink(
            "../../../devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:0f:00.0",
            "sys/bus/pci/devices/0000:0f:00.0",
        );
        dir.symlink(
            "../../../devices/pci0000:80/0000:80:01.0/0000:8a:00.0",
            "sys/bus/pci/devices/0000:8a:00.0",
        );

        dir.write(
            &format!("{nic0_dev}/infiniband/mlx5_0/ports/1/rate"),
            "400 Gb/sec (4X NDR)\n",
        );
        dir.symlink(
            "../../../0000:10:00.0",
            &format!("{nic0_dev}/infiniband/mlx5_0/device"),
        );
        dir.mkdir("sys/class/infiniband");
        dir.symlink(
            "../../devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:02.0/0000:10:00.0/infiniband/mlx5_0",
            "sys/class/infiniband/mlx5_0",
        );

        let mut reader = HostReader::with_root(dir.path());
        let sample = reader.sample(
            None,
            &[
                "00000000:0F:00.0",
                "0000:8a:00.0",
                "0000:99:00.0",
                "invalid-bdf",
            ],
            &[],
        );

        assert_eq!(sample.topology.gpus.len(), 4);
        assert_eq!(sample.topology.gpus[0].id, "00000000:0F:00.0");
        assert_eq!(sample.topology.gpus[0].numa_node, Some(0));
        assert_eq!(
            sample.topology.gpus[0].switch.as_deref(),
            Some("0000:01:00.0")
        );

        assert_eq!(sample.topology.gpus[1].id, "0000:8a:00.0");
        assert_eq!(sample.topology.gpus[1].numa_node, None);
        assert_eq!(sample.topology.gpus[1].switch, None);

        // Missing sysfs device entry degrades cleanly.
        assert_eq!(sample.topology.gpus[2].id, "0000:99:00.0");
        assert_eq!(sample.topology.gpus[2].numa_node, None);
        assert_eq!(sample.topology.gpus[2].switch, None);

        assert_eq!(sample.topology.gpus[3].id, "invalid-bdf");
        assert_eq!(sample.topology.gpus[3].numa_node, None);
        assert_eq!(sample.topology.gpus[3].switch, None);

        assert_eq!(sample.topology.nics.len(), 1);
        assert_eq!(sample.topology.nics[0].id, "mlx5_0");
        assert_eq!(sample.topology.nics[0].numa_node, Some(0));
        assert_eq!(
            sample.topology.nics[0].switch,
            sample.topology.gpus[0].switch
        );
    }

    #[test]
    fn survives_symlink_loops_and_cascaded_switches() {
        let dir = TestRoot::new("topo-loop");
        dir.mkdir("sys/bus/pci/devices");
        dir.symlink("0000:02:00.0", "sys/bus/pci/devices/0000:01:00.0");
        dir.symlink("0000:01:00.0", "sys/bus/pci/devices/0000:02:00.0");

        let cascaded = "sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:03:00.0/0000:04:01.0/0000:05:00.0";
        dir.write(&format!("{cascaded}/numa_node"), "1\n");
        dir.symlink(&format!("/{cascaded}"), "sys/bus/pci/devices/0000:05:00.0");

        // Escape attempts (`../../../../../../..`) clamp cleanly at `root`.
        dir.symlink(
            &format!("../../../../../../../{cascaded}"),
            "sys/bus/pci/devices/0000:06:00.0",
        );

        // Absolute symlink already prefixed with `root` resolves cleanly too.
        let abs_target = dir.path().join(cascaded);
        dir.symlink(
            abs_target.to_str().unwrap(),
            "sys/bus/pci/devices/0000:07:00.0",
        );
        // Malformed numa_node yields None without panic.
        dir.write(
            "sys/devices/pci0000:00/0000:00:02.0/0000:08:00.0/numa_node",
            "bad\n",
        );
        dir.symlink(
            "../../../devices/pci0000:00/0000:00:02.0/0000:08:00.0",
            "sys/bus/pci/devices/0000:08:00.0",
        );

        // Path outside root returns None.
        assert!(resolve_sysfs_path(&dir.path().join("sub"), dir.path()).is_none());

        let mut reader = HostReader::with_root(dir.path());
        let sample = reader.sample(
            None,
            &[
                "0000:01:00.0",
                "0000:05:00.0",
                "0000:06:00.0",
                "0000:07:00.0",
                "0000:08:00.0",
            ],
            &[],
        );
        assert_eq!(sample.topology.gpus[0].switch, None);
        assert_eq!(sample.topology.gpus[1].numa_node, Some(1));
        assert_eq!(
            sample.topology.gpus[1].switch.as_deref(),
            Some("0000:01:00.0")
        );
        assert_eq!(
            sample.topology.gpus[2].switch.as_deref(),
            Some("0000:01:00.0")
        );
        assert_eq!(
            sample.topology.gpus[3].switch.as_deref(),
            Some("0000:01:00.0")
        );
        assert_eq!(sample.topology.gpus[4].numa_node, None);
    }
}
