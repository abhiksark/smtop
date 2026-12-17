// src/snapshot.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! The frozen Snapshot contract sent from the sampler to the UI.

use std::time::SystemTime;

/// One metric value, which may be absent for a known reason.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Reading<T> {
    /// A sampled value.
    Value(T),
    /// No value this tick (not yet sampled, or the read failed).
    #[default]
    Blank,
    /// The device or driver does not support this metric.
    Unsupported,
}

impl<T> Reading<T> {
    /// Returns the value, or `None` for `Blank` and `Unsupported`.
    #[must_use]
    pub fn value(self) -> Option<T> {
        match self {
            Self::Value(v) => Some(v),
            Self::Blank | Self::Unsupported => None,
        }
    }
}

/// Clock event reason bits, from `nvml.h`.
pub mod reasons {
    /// Software power cap is limiting clocks.
    pub const SW_POWER_CAP: u64 = 0x4;
    /// Hardware slowdown is active.
    pub const HW_SLOWDOWN: u64 = 0x8;
    /// Software thermal slowdown is active.
    pub const SW_THERMAL: u64 = 0x20;
    /// Hardware thermal slowdown is active.
    pub const HW_THERMAL: u64 = 0x40;
    /// Hardware power brake slowdown is active.
    pub const HW_POWER_BRAKE: u64 = 0x80;
}

/// State of the connection to the `DCGM` host engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DcgmStatus {
    /// Synthetic data, no `DCGM` involved.
    #[default]
    Demo,
    /// Connected and profiling.
    Connected,
    /// Connected, but profiling values are unavailable: another profiler (for
    /// example Nsight Compute) holds the counters, someone ran
    /// `dcgmi profile --pause`, or the GPU lacks support.
    ProfilingPaused,
    /// Connected, profiling counters released by the user with the `p` key.
    ProfilingReleased,
    /// The host engine was lost while running; the source keeps retrying every 2 s.
    Reconnecting,
}

/// One sample of the whole node.
///
/// `Default` is implemented by hand: `taken_at` defaults to `UNIX_EPOCH`
/// (`SystemTime` has no `Default`).
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    /// Wall-clock time of the sample.
    pub taken_at: SystemTime,
    /// Connection state of the source.
    pub dcgm: DcgmStatus,
    /// Host name of the node.
    pub hostname: String,
    /// Per-GPU samples, in `DCGM` GPU id order.
    pub gpus: Vec<GpuSample>,
    /// Processes using GPUs.
    pub processes: ProcessList,
    /// Host CPU, memory, disk, network and topology.
    pub host: HostSample,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            taken_at: SystemTime::UNIX_EPOCH,
            dcgm: DcgmStatus::default(),
            hostname: String::new(),
            gpus: Vec::new(),
            processes: ProcessList::default(),
            host: HostSample::default(),
        }
    }
}

/// `DCGM` profiling ratios. Fractions are 0.0..=1.0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Profiling {
    /// Fraction of time the graphics engine is active.
    pub gr_engine: Reading<f32>,
    /// Fraction of time at least one warp is resident on an SM.
    pub sm_active: Reading<f32>,
    /// Fraction of resident warps against the maximum.
    pub sm_occupancy: Reading<f32>,
    /// Fraction of cycles the tensor pipes are active.
    pub tensor: Reading<f32>,
    /// Fraction of cycles the device memory interface is active.
    pub dram: Reading<f32>,
    /// Fraction of cycles the FP64 pipes are active.
    pub fp64: Reading<f32>,
    /// Fraction of cycles the FP32 pipes are active.
    pub fp32: Reading<f32>,
    /// Fraction of cycles the FP16 pipes are active.
    pub fp16: Reading<f32>,
    /// Fraction of cycles the integer pipes are active.
    pub int: Reading<f32>,
    /// Fraction of cycles the integer tensor (IMMA) pipes are active.
    pub tensor_imma: Reading<f32>,
    /// Fraction of cycles the half-precision tensor (HMMA) pipes are active.
    pub tensor_hmma: Reading<f32>,
    /// Fraction of cycles the double-precision tensor (DFMA) pipes are active.
    pub tensor_dfma: Reading<f32>,
}

/// One GPU.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuSample {
    /// `DCGM` GPU id.
    pub index: u32,
    /// GPU UUID, `GPU-...`.
    pub uuid: String,
    /// Product name.
    pub name: String,
    /// PCI bus id.
    pub pci_bus_id: String,
    /// Whether `NVML` can see this GPU.
    pub nvml_visible: bool,
    /// Whether `MIG` mode is enabled.
    pub mig_enabled: bool,
    /// `MIG` slices, empty when `MIG` is off.
    pub migs: Vec<MigSample>,
    /// Profiling ratios for the whole GPU.
    pub prof: Profiling,
    /// `PCIe` transmit throughput in bytes per second.
    pub pcie_tx_bytes_per_s: Reading<f64>,
    /// `PCIe` receive throughput in bytes per second.
    pub pcie_rx_bytes_per_s: Reading<f64>,
    /// `NVLink` transmit throughput in bytes per second, all links.
    pub nvlink_tx_bytes_per_s: Reading<f64>,
    /// `NVLink` receive throughput in bytes per second, all links.
    pub nvlink_rx_bytes_per_s: Reading<f64>,
    /// Per-link `NVLink` samples.
    pub links: Vec<LinkSample>,
    /// Clock speeds and throttle reasons.
    pub clocks: Clocks,
    /// GPU temperature in degrees Celsius.
    pub gpu_temp_c: Reading<f32>,
    /// Memory temperature in degrees Celsius.
    pub mem_temp_c: Reading<f32>,
    /// Power draw in watts.
    pub power_w: Reading<f32>,
    /// Enforced power limit in watts.
    pub power_limit_w: Reading<f32>,
    /// GPU utilization as a fraction (`DCGM` field 203).
    pub gpu_util: Reading<f32>,
    /// Video encoder (`NVENC`) utilization as a fraction (`DCGM` field 206).
    pub enc_util: Reading<f32>,
    /// Video decoder (`NVDEC`) utilization as a fraction (`DCGM` field 207).
    pub dec_util: Reading<f32>,
    /// Total framebuffer memory in bytes.
    pub fb_total_bytes: Reading<u64>,
    /// Used framebuffer memory in bytes.
    pub fb_used_bytes: Reading<u64>,
    /// Error and link-health counters.
    pub health: Health,
    /// Static capacity from `NVML`.
    pub caps: Capacity,
}

/// Clock speeds and throttle reasons.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Clocks {
    /// Current SM clock in MHz.
    pub sm_mhz: Reading<u32>,
    /// Maximum SM clock in MHz.
    pub sm_max_mhz: Reading<u32>,
    /// Maximum memory clock in MHz.
    pub mem_max_mhz: Reading<u32>,
    /// Active clock event reason bits, see [`reasons`].
    pub event_reasons: Reading<u64>,
}

/// Error and link-health counters.
///
/// Counters are cumulative as `DCGM` reports them; the model computes rates.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Health {
    /// Last Xid error code seen.
    pub xid_last: Reading<u64>,
    /// Total double-bit `ECC` errors.
    pub ecc_dbe_total: Reading<u64>,
    /// Total single-bit `ECC` errors.
    pub ecc_sbe_total: Reading<u64>,
    /// Whether retired pages are waiting for a reset.
    pub retired_pages_pending: Reading<bool>,
    /// Rows remapped because of uncorrectable errors.
    pub remapped_rows_uncorrectable: Reading<u64>,
    /// Whether a row remap has failed.
    pub row_remap_failure: Reading<bool>,
    /// Current `PCIe` generation.
    pub pcie_gen: Reading<u32>,
    /// Current `PCIe` link width in lanes.
    pub pcie_width: Reading<u32>,
    /// Total `PCIe` replay count.
    pub pcie_replays: Reading<u64>,
}

/// Static capacity from `NVML`; `None` when `NVML` can't see the GPU.
///
/// The model fills gaps from a same-model GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capacity {
    /// Number of active `NVLink` links.
    pub nvlink_active_links: Option<u32>,
    /// Per-link `NVLink` speed in MB/s (megabytes per second), as reported by
    /// `NVML_FI_DEV_NVLINK_SPEED_MBPS_COMMON` and `nvidia-smi nvlink -s`.
    pub nvlink_link_speed_mbps: Option<u32>,
    /// Memory bus width in bits.
    pub mem_bus_width_bits: Option<u32>,
}

/// One `NVLink` link.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinkSample {
    /// Link number.
    pub link: u8,
    /// Transmit throughput in bytes per second.
    pub tx_bytes_per_s: Reading<f64>,
    /// Receive throughput in bytes per second.
    pub rx_bytes_per_s: Reading<f64>,
    /// Cumulative flit `CRC` errors.
    pub flit_crc_errors: Reading<u64>,
    /// Cumulative data `CRC` errors.
    pub data_crc_errors: Reading<u64>,
    /// Cumulative replay errors.
    pub replay_errors: Reading<u64>,
    /// Cumulative recovery errors.
    pub recovery_errors: Reading<u64>,
}

/// One `MIG` slice.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MigSample {
    /// GPU instance id.
    pub gpu_instance: u32,
    /// Profile name, for example `1g.10gb`.
    pub profile: String,
    /// Total framebuffer memory in bytes.
    pub fb_total_bytes: Reading<u64>,
    /// Used framebuffer memory in bytes.
    pub fb_used_bytes: Reading<u64>,
    /// Profiling ratios for the slice.
    pub prof: Profiling,
}

/// Processes using GPUs, when the source can list them.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ProcessList {
    /// The source cannot list processes.
    #[default]
    Unavailable,
    /// The processes found this tick.
    Listed(Vec<GpuProcess>),
}

/// One process using a GPU.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuProcess {
    /// Process id.
    pub pid: u32,
    /// UUID of the GPU it runs on.
    pub gpu_uuid: String,
    /// `MIG` GPU instance, when on a slice.
    pub gpu_instance: Option<u32>,
    /// GPU memory used in bytes.
    pub used_bytes: Option<u64>,
    /// The driver's per-process share of the GPU, as a fraction.
    pub share: Option<f32>,
    /// The driver's per-process video encoder (`NVENC`) utilization share, as a fraction.
    pub enc_share: Option<f32>,
    /// The driver's per-process video decoder (`NVDEC`) utilization share, as a fraction.
    pub dec_share: Option<f32>,
}

/// Host CPU, memory, disk, network and topology.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostSample {
    /// Number of logical cores.
    pub cores: u32,
    /// CPU busy time as a fraction of all cores.
    pub cpu_busy: f32,
    /// RAM in use, in bytes.
    pub ram_used_bytes: u64,
    /// Total RAM in bytes.
    pub ram_total_bytes: u64,
    /// Disk read throughput in bytes per second.
    pub disk_read_bytes_per_s: f64,
    /// Disk write throughput in bytes per second.
    pub disk_write_bytes_per_s: f64,
    /// Network interfaces.
    pub nics: Vec<NicSample>,
    /// Every process on the host.
    pub procs: Vec<ProcInfo>,
    /// Which `NUMA` node and switch each device hangs off.
    pub topology: Topology,
}

/// The kind of a network interface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NicKind {
    /// `InfiniBand`.
    #[default]
    Infiniband,
    /// Ethernet.
    Ethernet,
}

/// One network interface.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NicSample {
    /// Interface name.
    pub name: String,
    /// Interface kind.
    pub kind: NicKind,
    /// Transmit throughput in bytes per second.
    pub tx_bytes_per_s: f64,
    /// Receive throughput in bytes per second.
    pub rx_bytes_per_s: f64,
    /// Link rate in bytes per second, when known.
    pub rate_bytes_per_s: Option<f64>,
}

/// One host process.
///
/// Every process on the host is listed (the job heuristic needs ancestors and
/// workers). `None` means unreadable.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProcInfo {
    /// Process id.
    pub pid: u32,
    /// Parent process id.
    pub ppid: u32,
    /// Owner user id.
    pub uid: Option<u32>,
    /// Owner user name.
    pub user: Option<String>,
    /// Command name.
    pub comm: String,
    /// Full command line.
    pub cmdline: Option<String>,
    /// Start time in clock ticks since boot.
    pub start_ticks: u64,
    /// CPU use in cores; 1.0 is one core busy.
    pub cpu_cores: f32,
    /// Resident memory in bytes.
    pub rss_bytes: Option<u64>,
    /// Container id, when containerized.
    pub container: Option<String>,
    /// Local rank, when the launcher sets one.
    pub local_rank: Option<u32>,
}

/// Which `NUMA` node and switch each device hangs off.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Topology {
    /// GPUs, keyed by PCI bus id.
    pub gpus: Vec<TopoEntry>,
    /// `NICs`, keyed by `NIC` name.
    pub nics: Vec<TopoEntry>,
}

/// Placement of one device.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TopoEntry {
    /// PCI bus id for GPUs, name for `NICs`.
    pub id: String,
    /// `NUMA` node, when known.
    pub numa_node: Option<u32>,
    /// `PCIe` switch the device sits behind, when known.
    pub switch: Option<String>,
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn reading_value() {
        assert_eq!(Reading::Value(3).value(), Some(3));
        assert_eq!(Reading::<u32>::Blank.value(), None);
        assert_eq!(Reading::<u32>::Unsupported.value(), None);
        assert_eq!(Reading::<u32>::default(), Reading::Blank);
    }

    #[test]
    fn snapshot_default_is_epoch_and_empty() {
        let s = Snapshot::default();
        assert_eq!(s.taken_at, SystemTime::UNIX_EPOCH);
        assert_eq!(s.dcgm, DcgmStatus::Demo);
        assert!(s.gpus.is_empty());
        assert_eq!(s.processes, ProcessList::Unavailable);
    }
}
