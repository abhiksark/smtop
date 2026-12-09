// src/model/capacity.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Hardware capacity inheritance and peak throughput math.

use crate::snapshot::{Capacity, GpuSample, Profiling};

/// Resolved static capacities and derived peak rates for one `GPU`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DerivedCapacity {
    /// Static `Capacity` after same-model fallback.
    pub resolved: Capacity,
    /// Per-link `NVLink` capacity in bytes per second.
    pub nvlink_per_link_bytes_per_s: Option<f64>,
    /// Total unidirectional `NVLink` capacity across active links in bytes per second.
    pub nvlink_capacity_bytes_per_s: Option<f64>,
    /// Unidirectional `PCIe` link capacity in bytes per second.
    pub pcie_capacity_bytes_per_s: Option<f64>,
    /// Peak `HBM` bandwidth in bytes per second.
    pub hbm_peak_bytes_per_s: Option<f64>,
    /// Approximate active `HBM` bandwidth (`dram_active * peak`) in bytes per second.
    pub approx_hbm_bytes_per_s: Option<f64>,
    /// Residual `Tensor` activity above `HMMA + IMMA + DFMA` (for `FP8`/`FP4` pipes).
    pub tensor_fp8_or_other: Option<f32>,
}

/// Fills missing [`Capacity`] fields on each `GPU` from any peer in `gpus`
/// sharing the exact same non-empty product `name`.
#[must_use]
pub fn resolve_capacities(gpus: &[GpuSample]) -> Vec<Capacity> {
    gpus.iter()
        .map(|gpu| {
            if gpu.name.is_empty() {
                return gpu.caps;
            }
            let nvlink_active_links = gpu.caps.nvlink_active_links.or_else(|| {
                gpus.iter()
                    .find(|peer| peer.name == gpu.name && peer.caps.nvlink_active_links.is_some())
                    .and_then(|peer| peer.caps.nvlink_active_links)
            });
            let nvlink_link_speed_mbps = gpu.caps.nvlink_link_speed_mbps.or_else(|| {
                gpus.iter()
                    .find(|peer| {
                        peer.name == gpu.name && peer.caps.nvlink_link_speed_mbps.is_some()
                    })
                    .and_then(|peer| peer.caps.nvlink_link_speed_mbps)
            });
            let mem_bus_width_bits = gpu.caps.mem_bus_width_bits.or_else(|| {
                gpus.iter()
                    .find(|peer| peer.name == gpu.name && peer.caps.mem_bus_width_bits.is_some())
                    .and_then(|peer| peer.caps.mem_bus_width_bits)
            });
            Capacity {
                nvlink_active_links,
                nvlink_link_speed_mbps,
                mem_bus_width_bits,
            }
        })
        .collect()
}

/// Converts per-link `NVLink` speed in MB/s (megabytes per second) to bytes per second.
#[must_use]
pub fn nvlink_per_link_bytes_per_s(link_speed_mb_per_s: u32) -> f64 {
    f64::from(link_speed_mb_per_s) * 1_000_000.0
}

/// Computes total unidirectional `NVLink` capacity in bytes per second across `active_links`.
#[must_use]
pub fn nvlink_capacity_bytes_per_s(active_links: u32, link_speed_mb_per_s: u32) -> f64 {
    f64::from(active_links) * nvlink_per_link_bytes_per_s(link_speed_mb_per_s)
}

/// Returns unidirectional per-lane `PCIe` payload capacity in bytes per second for `pcie_gen`.
#[must_use]
pub fn pcie_per_lane_bytes_per_s(pcie_gen: u32) -> Option<f64> {
    match pcie_gen {
        1 => Some(0.250e9),
        2 => Some(0.500e9),
        3 => Some(0.985e9),
        4 => Some(1.969e9),
        5 => Some(3.938e9),
        6 => Some(7.563e9),
        _ => None,
    }
}

/// Computes unidirectional `PCIe` link capacity in bytes per second for `pcie_gen` and `width`.
#[must_use]
pub fn pcie_capacity_bytes_per_s(pcie_gen: u32, width: u32) -> Option<f64> {
    if width == 0 {
        return None;
    }
    pcie_per_lane_bytes_per_s(pcie_gen).map(|per_lane| per_lane * f64::from(width))
}

/// Computes theoretical peak `HBM` bandwidth in bytes per second from bus width and max memory clock.
#[must_use]
pub fn hbm_peak_bytes_per_s(bus_width_bits: u32, mem_max_mhz: u32) -> f64 {
    (f64::from(bus_width_bits) / 8.0) * (f64::from(mem_max_mhz) * 1_000_000.0) * 2.0
}

/// Estimates active `HBM` throughput in bytes per second from `dram_active` and `peak_bytes_per_s`.
#[must_use]
pub fn approx_hbm_bytes_per_s(dram_active: f32, peak_bytes_per_s: f64) -> f64 {
    f64::from(dram_active) * peak_bytes_per_s
}

/// Returns residual tensor pipe activity (`FP8`, `FP4`, or other) when aggregate `tensor`
/// exceeds `tensor_hmma + tensor_imma + tensor_dfma` by more than `0.01`.
#[must_use]
pub fn tensor_fp8_or_other(prof: &Profiling) -> Option<f32> {
    let tensor = prof.tensor.value()?;
    let known = prof.tensor_hmma.value().unwrap_or(0.0)
        + prof.tensor_imma.value().unwrap_or(0.0)
        + prof.tensor_dfma.value().unwrap_or(0.0);
    let residual = tensor - known;
    (residual > 0.01).then_some(residual)
}

/// Derives all peak rates and residual tensor activity for `gpu` using `resolved` capacities.
#[must_use]
pub fn derive_gpu_capacity(
    gpu: &GpuSample,
    resolved: Capacity,
    reconnecting: bool,
) -> DerivedCapacity {
    let nvlink_per_link = resolved
        .nvlink_link_speed_mbps
        .filter(|&mbps| mbps > 0)
        .map(nvlink_per_link_bytes_per_s);

    let nvlink_total = match (
        resolved.nvlink_active_links,
        resolved.nvlink_link_speed_mbps,
    ) {
        (Some(links), Some(mbps)) if links > 0 && mbps > 0 => {
            Some(nvlink_capacity_bytes_per_s(links, mbps))
        }
        _ => None,
    };

    let pcie_total = match (gpu.health.pcie_gen.value(), gpu.health.pcie_width.value()) {
        (Some(pcie_gen), Some(width)) => pcie_capacity_bytes_per_s(pcie_gen, width),
        _ => None,
    };

    let hbm_peak = match (resolved.mem_bus_width_bits, gpu.clocks.mem_max_mhz.value()) {
        (Some(bits), Some(mhz)) if bits > 0 && mhz > 0 => Some(hbm_peak_bytes_per_s(bits, mhz)),
        _ => None,
    };

    let approx_hbm = if reconnecting {
        None
    } else {
        match (gpu.prof.dram.value(), hbm_peak) {
            (Some(dram), Some(peak)) => Some(approx_hbm_bytes_per_s(dram, peak)),
            _ => None,
        }
    };

    let fp8_or_other = if reconnecting {
        None
    } else {
        tensor_fp8_or_other(&gpu.prof)
    };

    DerivedCapacity {
        resolved,
        nvlink_per_link_bytes_per_s: nvlink_per_link,
        nvlink_capacity_bytes_per_s: nvlink_total,
        pcie_capacity_bytes_per_s: pcie_total,
        hbm_peak_bytes_per_s: hbm_peak,
        approx_hbm_bytes_per_s: approx_hbm,
        tensor_fp8_or_other: fp8_or_other,
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use crate::snapshot::{Clocks, Health, Reading};

    #[test]
    fn nvlink_capacity_uses_megabytes_per_second_without_dividing_by_eight() {
        assert!((nvlink_per_link_bytes_per_s(25_000) - 25.0e9).abs() < 1.0);
        assert!((nvlink_capacity_bytes_per_s(18, 25_000) - 450.0e9).abs() < 1.0);
    }

    #[test]
    fn pcie_capacity_covers_gens_1_through_6_and_rejects_unknown_or_zero_width() {
        assert_eq!(pcie_per_lane_bytes_per_s(0), None);
        assert_eq!(pcie_per_lane_bytes_per_s(7), None);
        assert_eq!(pcie_capacity_bytes_per_s(5, 0), None);
        assert_eq!(pcie_capacity_bytes_per_s(0, 16), None);

        let expected = [
            (1, 0.250e9 * 16.0),
            (2, 0.500e9 * 16.0),
            (3, 0.985e9 * 16.0),
            (4, 1.969e9 * 16.0),
            (5, 3.938e9 * 16.0),
            (6, 7.563e9 * 16.0),
        ];
        for (pcie_gen, total) in expected {
            let got = pcie_capacity_bytes_per_s(pcie_gen, 16).unwrap();
            assert!(
                (got - total).abs() < 1.0,
                "gen {pcie_gen}: got {got}, expected {total}"
            );
        }
    }

    #[test]
    fn hbm_peak_and_approx_bandwidth_match_h100_numbers() {
        let peak = hbm_peak_bytes_per_s(5120, 2619);
        assert!((peak - 3.352_32e12).abs() < 1.0);
        let approx = approx_hbm_bytes_per_s(0.5, peak);
        assert!((approx - 1.676_16e12).abs() < 1.0e6);
    }

    #[test]
    fn same_model_capacity_fallback_inherits_only_matching_non_empty_names() {
        let gpus = vec![
            GpuSample {
                index: 0,
                name: "NVIDIA H100 80GB HBM3".to_owned(),
                nvml_visible: false,
                caps: Capacity::default(),
                ..GpuSample::default()
            },
            GpuSample {
                index: 1,
                name: "NVIDIA H100 80GB HBM3".to_owned(),
                nvml_visible: true,
                caps: Capacity {
                    nvlink_active_links: Some(18),
                    nvlink_link_speed_mbps: Some(25_000),
                    mem_bus_width_bits: Some(5120),
                },
                ..GpuSample::default()
            },
            GpuSample {
                index: 2,
                name: "NVIDIA A100-SXM4-80GB".to_owned(),
                nvml_visible: false,
                caps: Capacity::default(),
                ..GpuSample::default()
            },
            GpuSample {
                index: 3,
                name: String::new(),
                nvml_visible: false,
                caps: Capacity {
                    nvlink_active_links: Some(12),
                    nvlink_link_speed_mbps: None,
                    mem_bus_width_bits: None,
                },
                ..GpuSample::default()
            },
            GpuSample {
                index: 4,
                name: String::new(),
                nvml_visible: false,
                caps: Capacity::default(),
                ..GpuSample::default()
            },
        ];

        let resolved = resolve_capacities(&gpus);
        assert_eq!(resolved[0], gpus[1].caps);
        assert_eq!(resolved[1], gpus[1].caps);
        assert_eq!(resolved[2], Capacity::default());
        assert_eq!(resolved[3].nvlink_active_links, Some(12));
        assert_eq!(resolved[4], Capacity::default());
    }

    #[test]
    fn tensor_fp8_or_other_detects_excess_over_hmma_imma_dfma() {
        let mut prof = Profiling {
            tensor: Reading::Value(0.80),
            tensor_hmma: Reading::Value(0.10),
            tensor_imma: Reading::Value(0.05),
            tensor_dfma: Reading::Unsupported,
            ..Profiling::default()
        };
        let rem = tensor_fp8_or_other(&prof).unwrap();
        assert!((rem - 0.65).abs() < 1e-5);

        prof.tensor_hmma = Reading::Value(0.745);
        assert_eq!(tensor_fp8_or_other(&prof), None);

        prof.tensor = Reading::Blank;
        assert_eq!(tensor_fp8_or_other(&prof), None);
    }

    #[test]
    fn derive_gpu_capacity_populates_all_fields_and_clears_dynamic_on_reconnect() {
        let caps = Capacity {
            nvlink_active_links: Some(18),
            nvlink_link_speed_mbps: Some(25_000),
            mem_bus_width_bits: Some(5120),
        };
        let gpu = GpuSample {
            prof: Profiling {
                dram: Reading::Value(0.50),
                tensor: Reading::Value(0.70),
                tensor_hmma: Reading::Value(0.20),
                ..Profiling::default()
            },
            clocks: Clocks {
                mem_max_mhz: Reading::Value(2619),
                ..Clocks::default()
            },
            health: Health {
                pcie_gen: Reading::Value(5),
                pcie_width: Reading::Value(16),
                ..Health::default()
            },
            caps,
            ..GpuSample::default()
        };

        let live = derive_gpu_capacity(&gpu, caps, false);
        assert_eq!(live.nvlink_per_link_bytes_per_s, Some(25.0e9));
        assert_eq!(live.nvlink_capacity_bytes_per_s, Some(450.0e9));
        assert_eq!(live.pcie_capacity_bytes_per_s, Some(3.938e9 * 16.0));
        assert_eq!(live.hbm_peak_bytes_per_s, Some(3.352_32e12));
        assert!(live.approx_hbm_bytes_per_s.is_some());
        assert!(live.tensor_fp8_or_other.is_some());

        let reconnecting = derive_gpu_capacity(&gpu, caps, true);
        assert_eq!(reconnecting.approx_hbm_bytes_per_s, None);
        assert_eq!(reconnecting.tensor_fp8_or_other, None);

        let missing = derive_gpu_capacity(&GpuSample::default(), Capacity::default(), false);
        assert_eq!(missing.nvlink_per_link_bytes_per_s, None);
        assert_eq!(missing.nvlink_capacity_bytes_per_s, None);
        assert_eq!(missing.pcie_capacity_bytes_per_s, None);
        assert_eq!(missing.hbm_peak_bytes_per_s, None);
        assert_eq!(missing.approx_hbm_bytes_per_s, None);
        assert_eq!(missing.tensor_fp8_or_other, None);
    }
}
