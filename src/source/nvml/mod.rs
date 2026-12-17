// src/source/nvml/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! `NVML` enrichment reader for `DCGM`-discovered `GPU` samples.
//!
//! `DCGM` discovers every physical `GPU` on the host and samples profiling
//! counters, clocks, temperatures, power, and link traffic. [`NvmlReader`]
//! enriches those [`GpuSample`] entries by `UUID` with [`Capacity`]
//! (`NVLink` active link count, per-link speed in MB/s, memory bus width),
//! `MIG` slice framebuffer memory, and running compute processes with the
//! driver's per-process utilization share.

// nvml-wrapper 0.13 does not expose a safe wrapper for nvmlDeviceGetGpuInstanceId on Device.
#![allow(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

use nvml_wrapper::Nvml;
use nvml_wrapper::enums::device::{SampleValue, UsedGpuMemory};
use nvml_wrapper::error::NvmlError;
use nvml_wrapper::struct_wrappers::device::{
    FieldValueSample, MemoryInfo, ProcessInfo, ProcessUtilizationSample,
};
use nvml_wrapper::structs::device::FieldId;
use nvml_wrapper::sys_exports::field_id::{
    NVML_FI_DEV_NVLINK_GET_SPEED, NVML_FI_DEV_NVLINK_SPEED_MBPS_COMMON,
};

use crate::snapshot::{
    Capacity, GpuProcess, GpuSample, MigSample, ProcessList, Profiling, Reading,
};

/// Maximum `NVLink` links per `GPU` (links `0..18`).
const MAX_NVLINK_LINKS: u32 = 18;

/// `NVML` field ID for common per-link `NVLink` speed in MB/s.
const NVLINK_SPEED_FIELD: FieldId = FieldId(NVML_FI_DEV_NVLINK_SPEED_MBPS_COMMON);

/// `NVML` fallback field ID for per-link `NVLink` speed in MB/s on newer drivers
/// (such as H100/driver 580+) where `NVML_FI_DEV_NVLINK_SPEED_MBPS_COMMON` returns
/// `NotSupported`.
const NVLINK_GET_SPEED_FIELD: FieldId = FieldId(NVML_FI_DEV_NVLINK_GET_SPEED);

type BoxedDevice<'a> = Result<Box<dyn DeviceOps + 'a>, NvmlError>;
type FieldSamples = Result<Vec<Result<FieldValueSample, NvmlError>>, NvmlError>;
type UtilSamples = Result<Vec<ProcessUtilizationSample>, NvmlError>;

/// Internal abstraction over the `NVML` library handle for hardware-free unit tests.
trait Backend: Send {
    fn device_count(&self) -> Result<u32, NvmlError>;
    fn device_by_index(&self, index: u32) -> BoxedDevice<'_>;
}

/// Internal abstraction over an `NVML` device or `MIG` device handle.
trait DeviceOps {
    fn uuid(&self) -> Result<String, NvmlError>;
    fn name(&self) -> Result<String, NvmlError>;
    fn memory_bus_width(&self) -> Result<u32, NvmlError>;
    fn memory_info(&self) -> Result<MemoryInfo, NvmlError>;
    fn nvlink_is_active(&self, link: u32) -> Result<bool, NvmlError>;
    fn nvlink_speed_samples(&self) -> FieldSamples;
    fn running_compute_processes(&self) -> Result<Vec<ProcessInfo>, NvmlError>;
    fn process_utilization_stats(&self, last_seen_ts: Option<u64>) -> UtilSamples;
    fn mig_device_count(&self) -> Result<u32, NvmlError>;
    fn mig_device_by_index(&self, index: u32) -> BoxedDevice<'_>;
    fn gpu_instance_id(&self) -> Option<u32> {
        None
    }
}

impl Backend for Nvml {
    fn device_count(&self) -> Result<u32, NvmlError> {
        Self::device_count(self)
    }

    fn device_by_index(&self, index: u32) -> BoxedDevice<'_> {
        Self::device_by_index(self, index).map(|dev| Box::new(dev) as Box<dyn DeviceOps + '_>)
    }
}

impl DeviceOps for nvml_wrapper::Device<'_> {
    fn uuid(&self) -> Result<String, NvmlError> {
        Self::uuid(self)
    }

    fn name(&self) -> Result<String, NvmlError> {
        Self::name(self)
    }

    fn memory_bus_width(&self) -> Result<u32, NvmlError> {
        Self::memory_bus_width(self)
    }

    fn memory_info(&self) -> Result<MemoryInfo, NvmlError> {
        Self::memory_info(self)
    }

    fn nvlink_is_active(&self, link: u32) -> Result<bool, NvmlError> {
        self.link_wrapper_for(link).is_active()
    }

    fn nvlink_speed_samples(&self) -> FieldSamples {
        self.field_values_for(&[NVLINK_SPEED_FIELD, NVLINK_GET_SPEED_FIELD])
    }

    fn running_compute_processes(&self) -> Result<Vec<ProcessInfo>, NvmlError> {
        Self::running_compute_processes(self)
    }

    fn process_utilization_stats(&self, last_seen_ts: Option<u64>) -> UtilSamples {
        Self::process_utilization_stats(self, last_seen_ts)
    }

    fn mig_device_count(&self) -> Result<u32, NvmlError> {
        Self::mig_device_count(self)
    }

    fn mig_device_by_index(&self, index: u32) -> BoxedDevice<'_> {
        Self::mig_device_by_index(self, index).map(|dev| Box::new(dev) as Box<dyn DeviceOps + '_>)
    }

    fn gpu_instance_id(&self) -> Option<u32> {
        let mut id: std::os::raw::c_uint = 0;
        // SAFETY: `self.handle()` is a live `nvmlDevice_t` borrowed from `self.nvml()`,
        // and `&raw mut id` points to a valid initialized `c_uint` for the duration of the call.
        let res = unsafe {
            self.nvml()
                .lib()
                .nvmlDeviceGetGpuInstanceId(self.handle(), &raw mut id)
        };
        (res == 0).then_some(id)
    }
}

/// Stateful `NVML` enrichment reader.
///
/// Caches per-`UUID` [`Capacity`] values and tracks the latest process
/// utilization timestamp per `GPU` across sampling ticks. When `NVML` cannot be
/// loaded or initialized, the reader runs in an unavailable mode so `DCGM` and
/// host metrics continue uninterrupted.
pub struct NvmlReader {
    backend: Option<Box<dyn Backend>>,
    caps_cache: HashMap<String, Capacity>,
    caps_polls_left: u8,
    caps_refreshed: Instant,
    last_util_ts: HashMap<String, u64>,
}

impl fmt::Debug for NvmlReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvmlReader")
            .field("available", &self.backend.is_some())
            .field("cached_gpus", &self.caps_cache.len())
            .field("tracked_util_gpus", &self.last_util_ts.len())
            .finish_non_exhaustive()
    }
}

impl Default for NvmlReader {
    fn default() -> Self {
        Self::unavailable()
    }
}

impl NvmlReader {
    /// Initializes `NVML` from `libnvidia-ml.so.1`.
    ///
    /// If the library is missing, the driver is not loaded, or initialization
    /// fails for any other reason, returns an unavailable [`NvmlReader`] rather
    /// than failing startup.
    #[must_use]
    pub fn init() -> Self {
        Self::from_backend(
            Nvml::init()
                .ok()
                .map(|nvml| Box::new(nvml) as Box<dyn Backend>),
        )
    }

    /// Creates an [`NvmlReader`] in unavailable mode without loading `NVML`.
    #[must_use]
    pub fn unavailable() -> Self {
        Self::from_backend(None)
    }

    /// Returns `true` when `NVML` was initialized at startup.
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.backend.is_some()
    }

    /// Enriches `DCGM`-discovered `gpus` in place and returns the `GPU`
    /// [`ProcessList`] for this tick.
    ///
    /// `GPU` entries are matched strictly by `UUID`, never by device index.
    /// `nvml_visible` means the process query succeeded for the parent or
    /// for every known `MIG` slice this tick. Partial results are retained.
    /// Only devices without an `NVML` handle inherit [`Capacity`] from peers.
    pub fn enrich(&mut self, gpus: &mut [GpuSample]) -> ProcessList {
        let Some(backend) = self.backend.as_deref() else {
            mark_all_unavailable(gpus);
            return ProcessList::Unavailable;
        };
        let Ok(count) = backend.device_count() else {
            mark_all_unavailable(gpus);
            return ProcessList::Unavailable;
        };

        let mut visible_by_uuid: HashMap<String, Box<dyn DeviceOps + '_>> = HashMap::new();
        for index in 0..count {
            let Ok(dev) = backend.device_by_index(index) else {
                continue;
            };
            let Ok(uuid) = dev.uuid() else {
                continue;
            };
            visible_by_uuid.insert(uuid, dev);
        }

        let mut model_caps: HashMap<String, Capacity> = HashMap::new();
        let mut processes: Vec<GpuProcess> = Vec::new();
        let mut any_listed = false;

        // Limit full link scans to once per ten polls, or ten seconds on slow samplers.
        let refresh =
            self.caps_polls_left == 0 || self.caps_refreshed.elapsed() >= Duration::from_secs(10);
        if refresh {
            self.caps_polls_left = 10;
            self.caps_refreshed = Instant::now();
        }
        self.caps_polls_left -= 1;

        for gpu in gpus.iter_mut() {
            let Some(dev) = visible_by_uuid.get(&gpu.uuid) else {
                gpu.nvml_visible = false;
                continue;
            };
            let cached = self.caps_cache.get(&gpu.uuid).copied();
            let caps = if let Some(caps) = cached
                && !refresh
            {
                caps
            } else {
                let queried = query_capacity(dev.as_ref(), cached.unwrap_or_default());
                self.caps_cache.insert(gpu.uuid.clone(), queried);
                queried
            };
            gpu.caps = caps;
            if !gpu.name.is_empty() {
                model_caps.entry(gpu.name.clone()).or_insert(caps);
            }

            let shares = read_utilization_shares(dev.as_ref(), &gpu.uuid, &mut self.last_util_ts);
            let parent = collect_device_processes(dev.as_ref(), &gpu.uuid, &shares);
            gpu.nvml_visible = parent.is_some();
            let mut gpu_procs = parent.unwrap_or_default();
            let slice_listed = enrich_mig(dev.as_ref(), gpu, &shares, &mut gpu_procs);
            any_listed |= gpu.nvml_visible || slice_listed;
            processes.extend(gpu_procs);
        }

        for gpu in gpus.iter_mut() {
            if !visible_by_uuid.contains_key(&gpu.uuid) {
                gpu.caps = model_caps.get(&gpu.name).copied().unwrap_or_default();
            }
        }

        if any_listed {
            ProcessList::Listed(processes)
        } else {
            ProcessList::Unavailable
        }
    }

    fn from_backend(backend: Option<Box<dyn Backend>>) -> Self {
        Self {
            backend,
            caps_cache: HashMap::new(),
            caps_polls_left: 0,
            caps_refreshed: Instant::now(),
            last_util_ts: HashMap::new(),
        }
    }
}

fn mark_all_unavailable(gpus: &mut [GpuSample]) {
    for gpu in gpus {
        gpu.nvml_visible = false;
        gpu.caps = Capacity::default();
    }
}

fn query_capacity(dev: &dyn DeviceOps, cached: Capacity) -> Capacity {
    let nvlink_active_links = query_active_links(dev);
    let nvlink_link_speed_mbps = nvlink_active_links.and_then(|_| {
        cached
            .nvlink_link_speed_mbps
            .or_else(|| query_nvlink_speed_mbps(dev))
    });
    let mem_bus_width_bits = cached
        .mem_bus_width_bits
        .or_else(|| dev.memory_bus_width().ok().filter(|&w| w > 0));
    Capacity {
        nvlink_active_links,
        nvlink_link_speed_mbps,
        mem_bus_width_bits,
    }
}

fn query_active_links(dev: &dyn DeviceOps) -> Option<u32> {
    let mut active = 0_u32;
    for link in 0..MAX_NVLINK_LINKS {
        match dev.nvlink_is_active(link) {
            Ok(true) => active += 1,
            Err(NvmlError::NotSupported | NvmlError::FunctionNotFound | NvmlError::InvalidArg)
                if link == 0 =>
            {
                return None;
            }
            Ok(false) | Err(_) => {}
        }
    }
    (active > 0).then_some(active)
}

fn query_nvlink_speed_mbps(dev: &dyn DeviceOps) -> Option<u32> {
    let samples = dev.nvlink_speed_samples().ok()?;
    samples.into_iter().find_map(|sample| {
        let value = sample.ok()?.value.ok()?;
        sample_value_to_u32(&value)
    })
}

fn sample_value_to_u32(value: &SampleValue) -> Option<u32> {
    let parsed = match *value {
        SampleValue::U32(v) => Some(v),
        SampleValue::U64(v) => u32::try_from(v).ok(),
        SampleValue::I64(v) => u32::try_from(v).ok(),
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        SampleValue::F64(v) => {
            if v.is_finite() && v >= 0.0 && v <= f64::from(u32::MAX) {
                Some(v.round() as u32)
            } else {
                None
            }
        }
    };
    parsed.filter(|&v| v > 0)
}

#[derive(Clone, Copy, Debug, Default)]
struct ProcessUtilShares {
    sm: Option<f32>,
    enc: Option<f32>,
    dec: Option<f32>,
}

fn read_utilization_shares(
    dev: &dyn DeviceOps,
    gpu_uuid: &str,
    last_util_ts: &mut HashMap<String, u64>,
) -> HashMap<u32, ProcessUtilShares> {
    let prev_ts = last_util_ts.get(gpu_uuid).copied();
    let Ok(samples) = dev.process_utilization_stats(prev_ts) else {
        return HashMap::new();
    };

    let mut max_ts = prev_ts;
    let mut latest_by_pid: HashMap<u32, (u64, ProcessUtilShares)> = HashMap::new();

    for sample in samples {
        max_ts = Some(max_ts.map_or(sample.timestamp, |cur| cur.max(sample.timestamp)));
        let shares = ProcessUtilShares {
            sm: util_to_share(sample.sm_util),
            enc: util_to_share(sample.enc_util),
            dec: util_to_share(sample.dec_util),
        };
        if shares.sm.is_none() && shares.enc.is_none() && shares.dec.is_none() {
            continue;
        }
        let replace = latest_by_pid
            .get(&sample.pid)
            .is_none_or(|&(ts, _)| sample.timestamp >= ts);
        if replace {
            latest_by_pid.insert(sample.pid, (sample.timestamp, shares));
        }
    }

    if let Some(ts) = max_ts {
        last_util_ts.insert(gpu_uuid.to_owned(), ts);
    }

    latest_by_pid
        .into_iter()
        .map(|(pid, (_, shares))| (pid, shares))
        .collect()
}

fn util_to_share(util: u32) -> Option<f32> {
    if util == u32::MAX {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let share = (util as f32 / 100.0).clamp(0.0, 1.0);
    Some(share)
}

fn collect_device_processes(
    dev: &dyn DeviceOps,
    gpu_uuid: &str,
    shares: &HashMap<u32, ProcessUtilShares>,
) -> Option<Vec<GpuProcess>> {
    let procs = dev.running_compute_processes().ok()?;
    Some(
        procs
            .into_iter()
            .map(|proc_info| {
                let util = shares.get(&proc_info.pid).copied().unwrap_or_default();
                GpuProcess {
                    pid: proc_info.pid,
                    gpu_uuid: gpu_uuid.to_owned(),
                    gpu_instance: proc_info.gpu_instance_id,
                    used_bytes: match proc_info.used_gpu_memory {
                        UsedGpuMemory::Used(bytes) => Some(bytes),
                        UsedGpuMemory::Unavailable => None,
                    },
                    share: util.sm,
                    enc_share: util.enc,
                    dec_share: util.dec,
                }
            })
            .collect(),
    )
}

/// Returns whether any slice provided a process list, including an empty one.
fn enrich_mig(
    dev: &dyn DeviceOps,
    gpu: &mut GpuSample,
    shares: &HashMap<u32, ProcessUtilShares>,
    gpu_procs: &mut Vec<GpuProcess>,
) -> bool {
    let count = dev.mig_device_count().unwrap_or(0);
    if count == 0 {
        return false;
    }

    let mut slots = Vec::new();
    let mut complete = true;
    let mut listed = false;
    for index in 0..count {
        let mig_dev = match dev.mig_device_by_index(index) {
            Ok(mig_dev) => mig_dev,
            Err(NvmlError::NotSupported | NvmlError::FunctionNotFound) if !gpu.mig_enabled => {
                break;
            }
            Err(NvmlError::NotFound) => continue,
            Err(_) => {
                complete = false;
                continue;
            }
        };

        gpu.mig_enabled = true;
        let rows = collect_device_processes(mig_dev.as_ref(), &gpu.uuid, shares);
        listed |= rows.is_some();
        complete &= rows.is_some();
        let rows = rows.unwrap_or_default();
        let id = mig_dev
            .gpu_instance_id()
            .or_else(|| rows.iter().find_map(|p| p.gpu_instance));
        slots.push((id, index, mig_dev, rows));
    }

    // Resolve real IDs first so an unidentified slot cannot hide another instance.
    slots.sort_by_key(|(id, ..)| id.is_none());
    for (id, index, mig_dev, rows) in &mut slots {
        *id = id.or_else(|| infer_mig_id(*index, &gpu.migs, gpu_procs, rows));
        if let Some(gi_id) = *id {
            update_mig_sample(mig_dev.as_ref(), gpu, gi_id);
        } else {
            complete = false;
        }
    }
    gpu.migs.sort_by_key(|m| m.gpu_instance);
    gpu.nvml_visible |= listed
        && complete
        && gpu
            .migs
            .iter()
            .all(|m| slots.iter().any(|(id, ..)| *id == Some(m.gpu_instance)));

    for (id, _, _, rows) in slots {
        for mut row in rows {
            row.gpu_instance = id.or(row.gpu_instance);
            if let Some(existing) = gpu_procs.iter_mut().find(|p| {
                p.pid == row.pid && (p.gpu_instance.is_none() || p.gpu_instance == row.gpu_instance)
            }) {
                existing.gpu_instance = row.gpu_instance;
                existing.used_bytes = row.used_bytes.or(existing.used_bytes);
            } else if row.gpu_instance.is_some() || !gpu_procs.iter().any(|p| p.pid == row.pid) {
                gpu_procs.push(row);
            }
        }
    }

    listed
}

fn infer_mig_id(
    index: u32,
    migs: &[MigSample],
    parent: &[GpuProcess],
    slice: &[GpuProcess],
) -> Option<u32> {
    let mut matches = parent
        .iter()
        .filter(|p| slice.iter().any(|s| s.pid == p.pid))
        .filter_map(|p| p.gpu_instance);
    if let Some(id) = matches.next() {
        return matches.all(|other| other == id).then_some(id);
    }
    // Use a slot number only if it cannot alias a known instance.
    let reserved = migs.iter().any(|m| m.gpu_instance == index)
        || parent.iter().any(|p| p.gpu_instance == Some(index));
    (!reserved).then_some(index)
}

fn update_mig_sample(mig_dev: &dyn DeviceOps, gpu: &mut GpuSample, gi_id: u32) {
    let profile = mig_dev
        .name()
        .ok()
        .map(|n| extract_mig_profile(&n))
        .unwrap_or_default();
    let mem = mig_dev.memory_info().ok();

    if let Some(existing) = gpu.migs.iter_mut().find(|m| m.gpu_instance == gi_id) {
        if !profile.is_empty() {
            existing.profile = profile;
        }
        if let Some(mem) = &mem {
            existing.fb_total_bytes = Reading::Value(mem.total);
            existing.fb_used_bytes = Reading::Value(mem.used);
        }
    } else {
        gpu.migs.push(MigSample {
            gpu_instance: gi_id,
            profile,
            fb_total_bytes: mem
                .as_ref()
                .map_or(Reading::Blank, |m| Reading::Value(m.total)),
            fb_used_bytes: mem
                .as_ref()
                .map_or(Reading::Blank, |m| Reading::Value(m.used)),
            prof: Profiling::default(),
        });
    }
}

fn extract_mig_profile(name: &str) -> String {
    let trimmed = name.trim();
    if let Some((_, after)) = trimmed.rsplit_once("MIG ") {
        return after.trim().to_owned();
    }
    for token in trimmed.split_whitespace() {
        let candidate = token.trim_matches(['(', ')', ',', ';']);
        if is_mig_profile_token(candidate) {
            return candidate.to_owned();
        }
    }
    trimmed.to_owned()
}

fn is_mig_profile_token(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    let Some((before_g, after_g)) = lower.split_once("g.") else {
        return false;
    };
    before_g.ends_with(|c: char| c.is_ascii_digit())
        && after_g.starts_with(|c: char| c.is_ascii_digit())
        && after_g.contains("gb")
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    const GIB: u64 = 1 << 30;

    #[derive(Clone, Copy)]
    enum LinkBehavior {
        Unsupported,
        InvalidArg,
        FunctionNotFound,
        ActiveCount(u32),
        Sparse(&'static [u32]),
    }

    #[derive(Clone)]
    enum SpeedField {
        Missing,
        OuterErr,
        SampleErr,
        ValueErr,
        Val(SampleValue),
        FallbackVal(SampleValue),
    }

    struct FakeMig {
        gpu_instance: Option<u32>,
        name: Result<String, ()>,
        memory: Option<(u64, u64)>,
        processes: Result<Vec<ProcessInfo>, ()>,
    }

    impl DeviceOps for FakeMig {
        fn uuid(&self) -> Result<String, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn name(&self) -> Result<String, NvmlError> {
            self.name.clone().map_err(|()| NvmlError::Unknown)
        }

        fn memory_bus_width(&self) -> Result<u32, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn memory_info(&self) -> Result<MemoryInfo, NvmlError> {
            self.memory
                .map(|(total, used)| MemoryInfo {
                    free: total.saturating_sub(used),
                    reserved: 0,
                    total,
                    used,
                    version: 2,
                })
                .ok_or(NvmlError::Unknown)
        }

        fn nvlink_is_active(&self, _link: u32) -> Result<bool, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn nvlink_speed_samples(&self) -> FieldSamples {
            Err(NvmlError::NotSupported)
        }

        fn running_compute_processes(&self) -> Result<Vec<ProcessInfo>, NvmlError> {
            self.processes.clone().map_err(|()| NvmlError::Unknown)
        }

        fn process_utilization_stats(
            &self,
            _last_seen_timestamp: Option<u64>,
        ) -> Result<Vec<ProcessUtilizationSample>, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn mig_device_count(&self) -> Result<u32, NvmlError> {
            Ok(0)
        }

        fn mig_device_by_index(&self, _index: u32) -> Result<Box<dyn DeviceOps + '_>, NvmlError> {
            Err(NvmlError::NotFound)
        }

        fn gpu_instance_id(&self) -> Option<u32> {
            self.gpu_instance
        }
    }

    /// Minimal `MIG` fake that relies on `DeviceOps::gpu_instance_id`'s default `None`.
    struct DefaultIndexMig {
        name: String,
        total: u64,
        used: u64,
        processes: Vec<ProcessInfo>,
    }

    impl DeviceOps for DefaultIndexMig {
        fn uuid(&self) -> Result<String, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn name(&self) -> Result<String, NvmlError> {
            Ok(self.name.clone())
        }

        fn memory_bus_width(&self) -> Result<u32, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn memory_info(&self) -> Result<MemoryInfo, NvmlError> {
            Ok(MemoryInfo {
                free: self.total.saturating_sub(self.used),
                reserved: 0,
                total: self.total,
                used: self.used,
                version: 2,
            })
        }

        fn nvlink_is_active(&self, _link: u32) -> Result<bool, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn nvlink_speed_samples(&self) -> FieldSamples {
            Err(NvmlError::NotSupported)
        }

        fn running_compute_processes(&self) -> Result<Vec<ProcessInfo>, NvmlError> {
            Ok(self.processes.clone())
        }

        fn process_utilization_stats(
            &self,
            _last_seen_timestamp: Option<u64>,
        ) -> Result<Vec<ProcessUtilizationSample>, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn mig_device_count(&self) -> Result<u32, NvmlError> {
            Ok(0)
        }

        fn mig_device_by_index(&self, _index: u32) -> Result<Box<dyn DeviceOps + '_>, NvmlError> {
            Err(NvmlError::NotFound)
        }
    }

    enum FakeMigSlot {
        Custom(FakeMig),
        DefaultIdx(DefaultIndexMig),
    }

    #[derive(Clone, Copy)]
    enum MigSlotErr {
        NotFound,
        NotSupported,
    }

    struct FakeGpu {
        uuid: Result<String, ()>,
        name: String,
        bus_width: Option<u32>,
        links: LinkBehavior,
        speed_field: SpeedField,
        processes: Result<Vec<ProcessInfo>, ()>,
        util_batches: Mutex<Vec<Result<Vec<ProcessUtilizationSample>, ()>>>,
        mig_count_err: bool,
        mig_slots: Vec<Result<FakeMigSlot, MigSlotErr>>,
        cap_queries: AtomicU32,
        seen_util_queries: Mutex<Vec<Option<u64>>>,
    }

    impl FakeGpu {
        fn h100(uuid: &str) -> Self {
            Self {
                uuid: Ok(uuid.to_owned()),
                name: "NVIDIA H100 80GB HBM3".to_owned(),
                bus_width: Some(5120),
                links: LinkBehavior::ActiveCount(18),
                speed_field: SpeedField::Val(SampleValue::U32(26_562)),
                processes: Ok(Vec::new()),
                util_batches: Mutex::new(Vec::new()),
                mig_count_err: false,
                mig_slots: Vec::new(),
                cap_queries: AtomicU32::new(0),
                seen_util_queries: Mutex::new(Vec::new()),
            }
        }

        fn pcie(uuid: &str, name: &str, bus_width: Option<u32>, links: LinkBehavior) -> Self {
            Self {
                uuid: Ok(uuid.to_owned()),
                name: name.to_owned(),
                bus_width,
                links,
                speed_field: SpeedField::Val(SampleValue::U32(26_562)),
                processes: Ok(Vec::new()),
                util_batches: Mutex::new(Vec::new()),
                mig_count_err: true,
                mig_slots: Vec::new(),
                cap_queries: AtomicU32::new(0),
                seen_util_queries: Mutex::new(Vec::new()),
            }
        }
    }

    struct BorrowedDevice<'a>(&'a FakeGpu);

    impl DeviceOps for BorrowedDevice<'_> {
        fn uuid(&self) -> Result<String, NvmlError> {
            self.0.uuid.clone().map_err(|()| NvmlError::Unknown)
        }

        fn name(&self) -> Result<String, NvmlError> {
            Ok(self.0.name.clone())
        }

        fn memory_bus_width(&self) -> Result<u32, NvmlError> {
            self.0.cap_queries.fetch_add(1, Ordering::Relaxed);
            self.0.bus_width.ok_or(NvmlError::NotSupported)
        }

        fn memory_info(&self) -> Result<MemoryInfo, NvmlError> {
            Err(NvmlError::NotSupported)
        }

        fn nvlink_is_active(&self, link: u32) -> Result<bool, NvmlError> {
            match self.0.links {
                LinkBehavior::Unsupported => Err(NvmlError::NotSupported),
                LinkBehavior::InvalidArg => Err(NvmlError::InvalidArg),
                LinkBehavior::FunctionNotFound => Err(NvmlError::FunctionNotFound),
                LinkBehavior::ActiveCount(n) => {
                    if link < n {
                        Ok(true)
                    } else if link < 12 {
                        Ok(false)
                    } else {
                        Err(NvmlError::InvalidArg)
                    }
                }
                LinkBehavior::Sparse(active_links) => {
                    if active_links.contains(&link) {
                        Ok(true)
                    } else if link == 9 {
                        Err(NvmlError::Unknown)
                    } else {
                        Ok(false)
                    }
                }
            }
        }

        fn nvlink_speed_samples(&self) -> FieldSamples {
            match &self.0.speed_field {
                SpeedField::Missing => Ok(Vec::new()),
                SpeedField::OuterErr => Err(NvmlError::NotSupported),
                SpeedField::SampleErr => Ok(vec![Err(NvmlError::UnexpectedVariant(999))]),
                SpeedField::ValueErr => Ok(vec![Ok(FieldValueSample {
                    field: NVLINK_SPEED_FIELD,
                    timestamp: 0,
                    latency: 0,
                    value: Err(NvmlError::NotSupported),
                })]),
                SpeedField::Val(v) => Ok(vec![Ok(FieldValueSample {
                    field: NVLINK_SPEED_FIELD,
                    timestamp: 100,
                    latency: 1,
                    value: Ok(v.clone()),
                })]),
                SpeedField::FallbackVal(v) => Ok(vec![
                    Ok(FieldValueSample {
                        field: NVLINK_SPEED_FIELD,
                        timestamp: 0,
                        latency: 0,
                        value: Err(NvmlError::NotSupported),
                    }),
                    Ok(FieldValueSample {
                        field: NVLINK_GET_SPEED_FIELD,
                        timestamp: 100,
                        latency: 1,
                        value: Ok(v.clone()),
                    }),
                ]),
            }
        }

        fn running_compute_processes(&self) -> Result<Vec<ProcessInfo>, NvmlError> {
            self.0
                .processes
                .clone()
                .map_err(|()| NvmlError::NotSupported)
        }

        fn process_utilization_stats(
            &self,
            last_seen_timestamp: Option<u64>,
        ) -> Result<Vec<ProcessUtilizationSample>, NvmlError> {
            self.0
                .seen_util_queries
                .lock()
                .unwrap()
                .push(last_seen_timestamp);
            let mut batches = self.0.util_batches.lock().unwrap();
            if batches.is_empty() {
                return Err(NvmlError::NotFound);
            }
            let next = batches.remove(0);
            let min_ts = last_seen_timestamp.unwrap_or(0);
            next.map(|v| {
                v.into_iter()
                    .filter(|s| last_seen_timestamp.is_none() || s.timestamp > min_ts)
                    .collect()
            })
            .map_err(|()| NvmlError::NotFound)
        }

        fn mig_device_count(&self) -> Result<u32, NvmlError> {
            if self.0.mig_count_err {
                Err(NvmlError::NotSupported)
            } else {
                Ok(u32::try_from(self.0.mig_slots.len()).unwrap())
            }
        }

        fn mig_device_by_index(&self, index: u32) -> Result<Box<dyn DeviceOps + '_>, NvmlError> {
            let slot = self
                .0
                .mig_slots
                .get(usize::try_from(index).unwrap())
                .ok_or(NvmlError::InvalidArg)?;
            match slot {
                Ok(FakeMigSlot::Custom(m)) => Ok(Box::new(BorrowedMig(m))),
                Ok(FakeMigSlot::DefaultIdx(m)) => Ok(Box::new(BorrowedDefaultMig(m))),
                Err(MigSlotErr::NotFound) => Err(NvmlError::NotFound),
                Err(MigSlotErr::NotSupported) => Err(NvmlError::NotSupported),
            }
        }
    }

    struct BorrowedMig<'a>(&'a FakeMig);

    impl DeviceOps for BorrowedMig<'_> {
        fn uuid(&self) -> Result<String, NvmlError> {
            self.0.uuid()
        }
        fn name(&self) -> Result<String, NvmlError> {
            self.0.name()
        }
        fn memory_bus_width(&self) -> Result<u32, NvmlError> {
            self.0.memory_bus_width()
        }
        fn memory_info(&self) -> Result<MemoryInfo, NvmlError> {
            self.0.memory_info()
        }
        fn nvlink_is_active(&self, link: u32) -> Result<bool, NvmlError> {
            self.0.nvlink_is_active(link)
        }
        fn nvlink_speed_samples(&self) -> FieldSamples {
            self.0.nvlink_speed_samples()
        }
        fn running_compute_processes(&self) -> Result<Vec<ProcessInfo>, NvmlError> {
            self.0.running_compute_processes()
        }
        fn process_utilization_stats(
            &self,
            last_seen_timestamp: Option<u64>,
        ) -> Result<Vec<ProcessUtilizationSample>, NvmlError> {
            self.0.process_utilization_stats(last_seen_timestamp)
        }
        fn mig_device_count(&self) -> Result<u32, NvmlError> {
            self.0.mig_device_count()
        }
        fn mig_device_by_index(&self, index: u32) -> Result<Box<dyn DeviceOps + '_>, NvmlError> {
            self.0.mig_device_by_index(index)
        }
        fn gpu_instance_id(&self) -> Option<u32> {
            self.0.gpu_instance_id()
        }
    }

    struct BorrowedDefaultMig<'a>(&'a DefaultIndexMig);

    impl DeviceOps for BorrowedDefaultMig<'_> {
        fn uuid(&self) -> Result<String, NvmlError> {
            self.0.uuid()
        }
        fn name(&self) -> Result<String, NvmlError> {
            self.0.name()
        }
        fn memory_bus_width(&self) -> Result<u32, NvmlError> {
            self.0.memory_bus_width()
        }
        fn memory_info(&self) -> Result<MemoryInfo, NvmlError> {
            self.0.memory_info()
        }
        fn nvlink_is_active(&self, link: u32) -> Result<bool, NvmlError> {
            self.0.nvlink_is_active(link)
        }
        fn nvlink_speed_samples(&self) -> FieldSamples {
            self.0.nvlink_speed_samples()
        }
        fn running_compute_processes(&self) -> Result<Vec<ProcessInfo>, NvmlError> {
            self.0.running_compute_processes()
        }
        fn process_utilization_stats(
            &self,
            last_seen_timestamp: Option<u64>,
        ) -> Result<Vec<ProcessUtilizationSample>, NvmlError> {
            self.0.process_utilization_stats(last_seen_timestamp)
        }
        fn mig_device_count(&self) -> Result<u32, NvmlError> {
            self.0.mig_device_count()
        }
        fn mig_device_by_index(&self, index: u32) -> Result<Box<dyn DeviceOps + '_>, NvmlError> {
            self.0.mig_device_by_index(index)
        }
    }

    struct FakeBackend {
        fail_count: bool,
        devices: Vec<Option<FakeGpu>>,
    }

    impl FakeBackend {
        fn new(devices: Vec<FakeGpu>) -> Self {
            Self {
                fail_count: false,
                devices: devices.into_iter().map(Some).collect(),
            }
        }
    }

    impl Backend for FakeBackend {
        fn device_count(&self) -> Result<u32, NvmlError> {
            if self.fail_count {
                Err(NvmlError::DriverNotLoaded)
            } else {
                Ok(u32::try_from(self.devices.len()).unwrap())
            }
        }

        fn device_by_index(&self, index: u32) -> Result<Box<dyn DeviceOps + '_>, NvmlError> {
            let entry = self
                .devices
                .get(usize::try_from(index).unwrap())
                .ok_or(NvmlError::InvalidArg)?;
            entry
                .as_ref()
                .map(|g| Box::new(BorrowedDevice(g)) as Box<dyn DeviceOps + '_>)
                .ok_or(NvmlError::GpuLost)
        }
    }

    struct SharedGpuBackend(std::sync::Arc<FakeGpu>);

    impl Backend for SharedGpuBackend {
        fn device_count(&self) -> Result<u32, NvmlError> {
            Ok(1)
        }

        fn device_by_index(&self, _index: u32) -> Result<Box<dyn DeviceOps + '_>, NvmlError> {
            Ok(Box::new(BorrowedDevice(&self.0)))
        }
    }

    fn reader_with(backend: FakeBackend) -> NvmlReader {
        NvmlReader::from_backend(Some(Box::new(backend)))
    }

    fn dcgm_gpu(index: u32, uuid: &str, name: &str) -> GpuSample {
        GpuSample {
            index,
            uuid: uuid.to_owned(),
            name: name.to_owned(),
            ..GpuSample::default()
        }
    }

    fn proc_info(pid: u32, used: UsedGpuMemory) -> ProcessInfo {
        ProcessInfo {
            pid,
            used_gpu_memory: used,
            gpu_instance_id: None,
            compute_instance_id: None,
        }
    }

    fn util_sample(pid: u32, timestamp: u64, sm_util: u32) -> ProcessUtilizationSample {
        ProcessUtilizationSample {
            pid,
            timestamp,
            sm_util,
            mem_util: 0,
            enc_util: u32::MAX,
            dec_util: u32::MAX,
        }
    }

    #[test]
    fn nvml_unavailable_clears_visibility_caps_and_returns_unavailable() {
        let mut reader = NvmlReader::default();
        assert!(!reader.is_available());
        assert!(format!("{reader:?}").contains("NvmlReader"));

        let mut gpus = vec![GpuSample {
            index: 0,
            uuid: "GPU-0000".to_owned(),
            name: "NVIDIA H100 80GB HBM3".to_owned(),
            nvml_visible: true,
            caps: Capacity {
                nvlink_active_links: Some(18),
                nvlink_link_speed_mbps: Some(26_562),
                mem_bus_width_bits: Some(5120),
            },
            ..GpuSample::default()
        }];

        let procs = reader.enrich(&mut gpus);
        assert_eq!(procs, ProcessList::Unavailable);
        assert!(!gpus[0].nvml_visible);
        assert_eq!(gpus[0].caps, Capacity::default());
    }

    #[test]
    fn runtime_device_count_failure_degrades_gracefully() {
        let mut reader = reader_with(FakeBackend {
            fail_count: true,
            devices: Vec::new(),
        });
        assert!(reader.is_available());

        let mut gpus = vec![GpuSample {
            nvml_visible: true,
            caps: Capacity {
                nvlink_active_links: Some(12),
                nvlink_link_speed_mbps: Some(25_000),
                mem_bus_width_bits: Some(5120),
            },
            ..dcgm_gpu(0, "GPU-0000", "NVIDIA A100-SXM4-80GB")
        }];

        let procs = reader.enrich(&mut gpus);
        assert_eq!(procs, ProcessList::Unavailable);
        assert!(!gpus[0].nvml_visible);
        assert_eq!(gpus[0].caps, Capacity::default());
    }

    #[test]
    fn matches_gpus_by_uuid_when_dcgm_and_nvml_indices_are_swapped() {
        let mut nvml_0 = FakeGpu::h100("GPU-AAA");
        nvml_0.processes = Ok(vec![proc_info(1001, UsedGpuMemory::Used(8 * GIB))]);

        let mut nvml_1 = FakeGpu {
            uuid: Ok("GPU-BBB".to_owned()),
            name: "NVIDIA A100-SXM4-80GB".to_owned(),
            bus_width: Some(5120),
            links: LinkBehavior::ActiveCount(12),
            speed_field: SpeedField::Val(SampleValue::U32(25_000)),
            processes: Ok(vec![proc_info(2002, UsedGpuMemory::Used(16 * GIB))]),
            ..FakeGpu::h100("GPU-BBB")
        };
        nvml_1.util_batches = Mutex::new(vec![Ok(vec![util_sample(2002, 500, 40)])]);

        let mut broken_uuid = FakeGpu::h100("unused");
        broken_uuid.uuid = Err(());

        let backend = FakeBackend {
            fail_count: false,
            devices: vec![Some(nvml_0), Some(nvml_1), None, Some(broken_uuid)],
        };
        let mut reader = reader_with(backend);

        // DCGM index 0 is GPU-BBB and DCGM index 1 is GPU-AAA (opposite of NVML!).
        let mut gpus = vec![
            dcgm_gpu(0, "GPU-BBB", "NVIDIA A100-SXM4-80GB"),
            dcgm_gpu(1, "GPU-AAA", "NVIDIA H100 80GB HBM3"),
        ];

        let procs = reader.enrich(&mut gpus);
        assert!(gpus[0].nvml_visible);
        assert!(gpus[1].nvml_visible);
        assert_eq!(
            gpus[0].caps,
            Capacity {
                nvlink_active_links: Some(12),
                nvlink_link_speed_mbps: Some(25_000),
                mem_bus_width_bits: Some(5120),
            }
        );
        assert_eq!(
            gpus[1].caps,
            Capacity {
                nvlink_active_links: Some(18),
                nvlink_link_speed_mbps: Some(26_562),
                mem_bus_width_bits: Some(5120),
            }
        );

        assert_eq!(
            procs,
            ProcessList::Listed(vec![
                GpuProcess {
                    pid: 2002,
                    gpu_uuid: "GPU-BBB".to_owned(),
                    gpu_instance: None,
                    used_bytes: Some(16 * GIB),
                    share: Some(0.4),
                    ..GpuProcess::default()
                },
                GpuProcess {
                    pid: 1001,
                    gpu_uuid: "GPU-AAA".to_owned(),
                    gpu_instance: None,
                    used_bytes: Some(8 * GIB),
                    share: None,
                    ..GpuProcess::default()
                },
            ])
        );
    }

    #[test]
    fn cgroup_partial_visibility_inherits_same_model_and_leaves_other_model_empty() {
        let visible_h100 = FakeGpu::h100("GPU-H100-1");
        let mut visible_unnamed = FakeGpu::h100("GPU-UNNAMED-VIS");
        visible_unnamed.name = String::new();

        let mut reader = reader_with(FakeBackend::new(vec![visible_h100, visible_unnamed]));

        let mut gpus = vec![
            // Hidden H100 placed BEFORE the visible H100 in DCGM order.
            dcgm_gpu(0, "GPU-H100-0", "NVIDIA H100 80GB HBM3"),
            dcgm_gpu(1, "GPU-H100-1", "NVIDIA H100 80GB HBM3"),
            dcgm_gpu(2, "GPU-H100-2", "NVIDIA H100 80GB HBM3"),
            dcgm_gpu(3, "GPU-L40S-0", "NVIDIA L40S"),
            dcgm_gpu(4, "GPU-UNNAMED-HID", ""),
            dcgm_gpu(5, "GPU-UNNAMED-VIS", ""),
        ];

        let procs = reader.enrich(&mut gpus);
        assert_eq!(procs, ProcessList::Listed(Vec::new()));

        let h100_caps = Capacity {
            nvlink_active_links: Some(18),
            nvlink_link_speed_mbps: Some(26_562),
            mem_bus_width_bits: Some(5120),
        };

        assert!(!gpus[0].nvml_visible);
        assert_eq!(gpus[0].caps, h100_caps);

        assert!(gpus[1].nvml_visible);
        assert_eq!(gpus[1].caps, h100_caps);

        assert!(!gpus[2].nvml_visible);
        assert_eq!(gpus[2].caps, h100_caps);

        assert!(!gpus[3].nvml_visible);
        assert_eq!(gpus[3].caps, Capacity::default());

        // Empty product names must not cross-pollinate capacity.
        assert!(!gpus[4].nvml_visible);
        assert_eq!(gpus[4].caps, Capacity::default());
        assert!(gpus[5].nvml_visible);
        assert_eq!(gpus[5].caps, h100_caps);
    }

    #[test]
    fn capacity_is_cached_per_uuid_across_ticks() {
        let shared = std::sync::Arc::new(FakeGpu::h100("GPU-CACHE-SHARED"));
        let mut reader = NvmlReader::from_backend(Some(Box::new(SharedGpuBackend(
            std::sync::Arc::clone(&shared),
        ))));
        let mut gpus = vec![dcgm_gpu(0, "GPU-CACHE-SHARED", "NVIDIA H100 80GB HBM3")];

        for _ in 0..3 {
            let _ = reader.enrich(&mut gpus);
        }

        assert!(format!("{reader:?}").contains("cached_gpus: 1"));
        assert_eq!(gpus[0].caps.nvlink_active_links, Some(18));
        assert_eq!(shared.cap_queries.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn nvlink_counting_and_field_90_speed_variants() {
        static SPARSE_LINKS: [u32; 4] = [0, 2, 5, 17];

        let make = |uuid: &str, speed_field: SpeedField, bus_width: Option<u32>| FakeGpu {
            uuid: Ok(uuid.to_owned()),
            name: format!("Model-{uuid}"),
            bus_width,
            links: LinkBehavior::Sparse(&SPARSE_LINKS),
            speed_field,
            ..FakeGpu::h100(uuid)
        };

        let backend = FakeBackend::new(vec![
            make(
                "G-U32",
                SpeedField::Val(SampleValue::U32(26_562)),
                Some(5120),
            ),
            make(
                "G-U64",
                SpeedField::Val(SampleValue::U64(25_000)),
                Some(4096),
            ),
            make("G-I64", SpeedField::Val(SampleValue::I64(50_000)), Some(0)),
            make("G-F64", SpeedField::Val(SampleValue::F64(19_999.6)), None),
            make(
                "G-FALLBACK",
                SpeedField::FallbackVal(SampleValue::U32(26_562)),
                Some(5120),
            ),
            make("G-ZERO", SpeedField::Val(SampleValue::U32(0)), Some(5120)),
            make("G-NEG", SpeedField::Val(SampleValue::I64(-5)), Some(5120)),
            make(
                "G-OVER",
                SpeedField::Val(SampleValue::U64(u64::MAX)),
                Some(5120),
            ),
            make(
                "G-NAN",
                SpeedField::Val(SampleValue::F64(f64::NAN)),
                Some(5120),
            ),
            make(
                "G-FNEG",
                SpeedField::Val(SampleValue::F64(-1.0)),
                Some(5120),
            ),
            make(
                "G-FOVER",
                SpeedField::Val(SampleValue::F64(1.0e12)),
                Some(5120),
            ),
            make("G-EMPTY", SpeedField::Missing, Some(5120)),
            make("G-OUTER-ERR", SpeedField::OuterErr, Some(5120)),
            make("G-SAMPLE-ERR", SpeedField::SampleErr, Some(5120)),
            make("G-VAL-ERR", SpeedField::ValueErr, Some(5120)),
        ]);

        let mut reader = reader_with(backend);
        let mut gpus: Vec<GpuSample> = [
            "G-U32",
            "G-U64",
            "G-I64",
            "G-F64",
            "G-FALLBACK",
            "G-ZERO",
            "G-NEG",
            "G-OVER",
            "G-NAN",
            "G-FNEG",
            "G-FOVER",
            "G-EMPTY",
            "G-OUTER-ERR",
            "G-SAMPLE-ERR",
            "G-VAL-ERR",
        ]
        .iter()
        .enumerate()
        .map(|(i, u)| dcgm_gpu(u32::try_from(i).unwrap(), u, &format!("Model-{u}")))
        .collect();

        let _ = reader.enrich(&mut gpus);

        for g in &gpus {
            assert_eq!(g.caps.nvlink_active_links, Some(4), "{}", g.uuid);
        }
        assert_eq!(gpus[0].caps.nvlink_link_speed_mbps, Some(26_562));
        assert_eq!(gpus[0].caps.mem_bus_width_bits, Some(5120));

        assert_eq!(gpus[1].caps.nvlink_link_speed_mbps, Some(25_000));
        assert_eq!(gpus[1].caps.mem_bus_width_bits, Some(4096));

        assert_eq!(gpus[2].caps.nvlink_link_speed_mbps, Some(50_000));
        assert_eq!(gpus[2].caps.mem_bus_width_bits, None);

        assert_eq!(gpus[3].caps.nvlink_link_speed_mbps, Some(20_000));
        assert_eq!(gpus[3].caps.mem_bus_width_bits, None);

        assert_eq!(gpus[4].caps.nvlink_link_speed_mbps, Some(26_562));
        assert_eq!(gpus[4].caps.mem_bus_width_bits, Some(5120));

        for g in &gpus[5..] {
            assert_eq!(g.caps.nvlink_link_speed_mbps, None, "{}", g.uuid);
        }
    }

    #[test]
    fn pcie_and_inactive_nvlink_cards_report_none_for_nvlink_capacity() {
        let backend = FakeBackend::new(vec![
            FakeGpu::pcie("G-UNSUP", "RTX A6000", Some(384), LinkBehavior::Unsupported),
            FakeGpu::pcie("G-INVAL", "L40S", Some(384), LinkBehavior::InvalidArg),
            FakeGpu::pcie("G-NOFN", "T4", Some(256), LinkBehavior::FunctionNotFound),
            FakeGpu::pcie(
                "G-DOWN",
                "H100 PCIe",
                Some(5120),
                LinkBehavior::ActiveCount(0),
            ),
        ]);

        let mut reader = reader_with(backend);
        let mut gpus = vec![
            dcgm_gpu(0, "G-UNSUP", "RTX A6000"),
            dcgm_gpu(1, "G-INVAL", "L40S"),
            dcgm_gpu(2, "G-NOFN", "T4"),
            dcgm_gpu(3, "G-DOWN", "H100 PCIe"),
        ];

        let _ = reader.enrich(&mut gpus);

        for (gpu, expected_width) in gpus.iter().zip([384_u32, 384, 256, 5120]) {
            assert!(gpu.nvml_visible);
            assert_eq!(
                gpu.caps,
                Capacity {
                    nvlink_active_links: None,
                    nvlink_link_speed_mbps: None,
                    mem_bus_width_bits: Some(expected_width),
                },
                "{}",
                gpu.uuid
            );
        }
    }

    #[test]
    fn compute_processes_memory_and_utilization_timestamp_progression() {
        let mut gpu = FakeGpu::h100("GPU-PROC");
        gpu.processes = Ok(vec![
            proc_info(101, UsedGpuMemory::Used(4 * GIB)),
            proc_info(102, UsedGpuMemory::Unavailable),
            proc_info(103, UsedGpuMemory::Used(GIB)),
            proc_info(104, UsedGpuMemory::Used(2 * GIB)),
        ]);
        gpu.util_batches = Mutex::new(vec![
            // Tick 1: three samples for 101 (latest wins), >100 clamp for 102, NOT_AVAILABLE for 103.
            Ok(vec![
                util_sample(101, 1_000, 20),
                util_sample(101, 1_500, 75),
                util_sample(101, 1_200, 30),
                util_sample(102, 1_200, 125),
                util_sample(103, 1_600, u32::MAX),
            ]),
            // Tick 2: stale sample <= 1_600 ignored by NVML filter, new sample at 2_200 with 0%.
            Ok(vec![
                util_sample(101, 1_500, 75),
                util_sample(101, 2_200, 0),
            ]),
            // Tick 3: NVML reports NotFound when no newer samples exist.
            Err(()),
        ]);

        let shared = std::sync::Arc::new(gpu);
        let mut reader = NvmlReader::from_backend(Some(Box::new(SharedGpuBackend(
            std::sync::Arc::clone(&shared),
        ))));
        let mut gpus = vec![dcgm_gpu(0, "GPU-PROC", "NVIDIA H100 80GB HBM3")];

        // Tick 1
        let p1 = reader.enrich(&mut gpus);
        assert_eq!(
            p1,
            ProcessList::Listed(vec![
                GpuProcess {
                    pid: 101,
                    gpu_uuid: "GPU-PROC".to_owned(),
                    gpu_instance: None,
                    used_bytes: Some(4 * GIB),
                    share: Some(0.75),
                    ..GpuProcess::default()
                },
                GpuProcess {
                    pid: 102,
                    gpu_uuid: "GPU-PROC".to_owned(),
                    gpu_instance: None,
                    used_bytes: None,
                    share: Some(1.0),
                    ..GpuProcess::default()
                },
                GpuProcess {
                    pid: 103,
                    gpu_uuid: "GPU-PROC".to_owned(),
                    gpu_instance: None,
                    used_bytes: Some(GIB),
                    share: None,
                    ..GpuProcess::default()
                },
                GpuProcess {
                    pid: 104,
                    gpu_uuid: "GPU-PROC".to_owned(),
                    gpu_instance: None,
                    used_bytes: Some(2 * GIB),
                    share: None,
                    ..GpuProcess::default()
                },
            ])
        );

        // Tick 2
        let p2 = reader.enrich(&mut gpus);
        let ProcessList::Listed(list2) = p2 else {
            panic!("expected Listed");
        };
        assert_eq!(list2[0].share, Some(0.0));
        assert_eq!(list2[1].share, None);

        // Tick 3 & Tick 4 (verifying timestamp holds steady across NotFound)
        let _ = reader.enrich(&mut gpus);
        let _ = reader.enrich(&mut gpus);

        let queries = shared.seen_util_queries.lock().unwrap().clone();
        assert_eq!(queries, vec![None, Some(1_600), Some(2_200), Some(2_200)]);
    }

    #[test]
    fn mig_slices_update_existing_populate_new_and_collect_slice_processes() {
        // Parent running_compute_processes also reports PID 501 (which runs on GI 0) to verify dedup.
        let mut mig_gpu = FakeGpu::h100("GPU-MIG-0");
        mig_gpu.processes = Ok(vec![proc_info(501, UsedGpuMemory::Used(3 * GIB))]);
        mig_gpu.util_batches = Mutex::new(vec![Ok(vec![
            util_sample(501, 900, 50),
            util_sample(502, 900, 25),
        ])]);
        mig_gpu.mig_slots = vec![
            Ok(FakeMigSlot::Custom(FakeMig {
                gpu_instance: Some(0),
                name: Ok("NVIDIA H100 80GB HBM3 MIG 1g.10gb".to_owned()),
                memory: Some((10 * GIB, 3 * GIB)),
                processes: Ok(vec![proc_info(501, UsedGpuMemory::Used(3 * GIB))]),
            })),
            Err(MigSlotErr::NotFound),
            Ok(FakeMigSlot::Custom(FakeMig {
                gpu_instance: Some(5),
                name: Ok("NVIDIA H100 80GB HBM3 MIG 2g.20gb+me".to_owned()),
                memory: Some((20 * GIB, 12 * GIB)),
                processes: Ok(vec![proc_info(502, UsedGpuMemory::Unavailable)]),
            })),
        ];

        let mut reader = reader_with(FakeBackend::new(vec![mig_gpu]));
        let existing_prof = Profiling {
            sm_active: Reading::Value(0.82),
            ..Profiling::default()
        };
        let mut gpus = vec![GpuSample {
            mig_enabled: true,
            migs: vec![MigSample {
                gpu_instance: 0,
                profile: String::new(),
                fb_total_bytes: Reading::Blank,
                fb_used_bytes: Reading::Blank,
                prof: existing_prof,
            }],
            ..dcgm_gpu(0, "GPU-MIG-0", "NVIDIA H100 80GB HBM3")
        }];

        let procs = reader.enrich(&mut gpus);

        assert!(gpus[0].mig_enabled);
        assert_eq!(
            gpus[0].migs,
            vec![
                MigSample {
                    gpu_instance: 0,
                    profile: "1g.10gb".to_owned(),
                    fb_total_bytes: Reading::Value(10 * GIB),
                    fb_used_bytes: Reading::Value(3 * GIB),
                    prof: existing_prof,
                },
                MigSample {
                    gpu_instance: 5,
                    profile: "2g.20gb+me".to_owned(),
                    fb_total_bytes: Reading::Value(20 * GIB),
                    fb_used_bytes: Reading::Value(12 * GIB),
                    prof: Profiling::default(),
                },
            ]
        );
        assert_eq!(
            procs,
            ProcessList::Listed(vec![
                GpuProcess {
                    pid: 501,
                    gpu_uuid: "GPU-MIG-0".to_owned(),
                    gpu_instance: Some(0),
                    used_bytes: Some(3 * GIB),
                    share: Some(0.5),
                    ..GpuProcess::default()
                },
                GpuProcess {
                    pid: 502,
                    gpu_uuid: "GPU-MIG-0".to_owned(),
                    gpu_instance: Some(5),
                    used_bytes: None,
                    share: Some(0.25),
                    ..GpuProcess::default()
                },
            ])
        );
    }

    #[test]
    fn mig_handles_default_slice_index_errors_and_non_mig_gpus() {
        let mut mig_gpu = FakeGpu::h100("GPU-MIG-1");
        mig_gpu.processes = Err(());
        mig_gpu.mig_slots = vec![
            Ok(FakeMigSlot::DefaultIdx(DefaultIndexMig {
                name: "NVIDIA A100 (3g.40gb)".to_owned(),
                total: 40 * GIB,
                used: 15 * GIB,
                processes: vec![proc_info(601, UsedGpuMemory::Used(15 * GIB))],
            })),
            Ok(FakeMigSlot::Custom(FakeMig {
                gpu_instance: None,
                name: Err(()),
                memory: None,
                processes: Err(()),
            })),
        ];

        let mut non_mig_h100 = FakeGpu::h100("GPU-NON-MIG");
        non_mig_h100.mig_slots = (0..7).map(|_| Err(MigSlotErr::NotSupported)).collect();

        let mut reader = reader_with(FakeBackend::new(vec![mig_gpu, non_mig_h100]));
        let mut gpus = vec![
            GpuSample {
                mig_enabled: false,
                migs: vec![MigSample {
                    gpu_instance: 1,
                    profile: "1g.10gb".to_owned(),
                    fb_total_bytes: Reading::Blank,
                    fb_used_bytes: Reading::Blank,
                    prof: Profiling::default(),
                }],
                ..dcgm_gpu(0, "GPU-MIG-1", "NVIDIA A100-SXM4-80GB")
            },
            dcgm_gpu(1, "GPU-NON-MIG", "NVIDIA H100 80GB HBM3"),
        ];

        let procs = reader.enrich(&mut gpus);

        assert!(gpus[0].mig_enabled);
        assert_eq!(gpus[0].migs.len(), 2);
        assert_eq!(gpus[0].migs[0].gpu_instance, 0);
        assert_eq!(gpus[0].migs[0].profile, "3g.40gb");
        assert_eq!(gpus[0].migs[0].fb_total_bytes, Reading::Value(40 * GIB));
        assert_eq!(gpus[0].migs[0].fb_used_bytes, Reading::Value(15 * GIB));

        assert_eq!(gpus[0].migs[1].gpu_instance, 1);
        assert_eq!(gpus[0].migs[1].profile, "1g.10gb");
        assert_eq!(gpus[0].migs[1].fb_total_bytes, Reading::Blank);
        assert_eq!(gpus[0].migs[1].fb_used_bytes, Reading::Blank);

        assert!(!gpus[1].mig_enabled);
        assert!(gpus[1].migs.is_empty());

        assert_eq!(
            procs,
            ProcessList::Listed(vec![GpuProcess {
                pid: 601,
                gpu_uuid: "GPU-MIG-1".to_owned(),
                gpu_instance: Some(0),
                used_bytes: Some(15 * GIB),
                share: None,
                ..GpuProcess::default()
            }])
        );
    }

    #[test]
    fn extract_mig_profile_handles_formats_and_fallbacks() {
        assert_eq!(
            extract_mig_profile("NVIDIA H100 80GB HBM3 MIG 1g.10gb"),
            "1g.10gb"
        );
        assert_eq!(
            extract_mig_profile("NVIDIA H100 80GB HBM3 MIG 1c.2g.20gb"),
            "1c.2g.20gb"
        );
        assert_eq!(extract_mig_profile("1g.5gb"), "1g.5gb");
        assert_eq!(extract_mig_profile("MIG "), "MIG");
        assert_eq!(extract_mig_profile("Custom Slice"), "Custom Slice");
        assert_eq!(extract_mig_profile("   "), "");
        assert!(!is_mig_profile_token("80GB"));
        assert!(!is_mig_profile_token("g.10gb"));
        assert!(!is_mig_profile_token("1g.xgb"));
    }

    #[test]
    fn init_never_panics() {
        let reader = NvmlReader::init();
        let _ = reader.is_available();
    }

    #[test]
    fn failed_process_queries_are_unavailable_and_preserve_capacity() {
        let mut dev = FakeGpu::h100("GPU-A");
        dev.processes = Err(());
        let mut reader = reader_with(FakeBackend::new(vec![dev]));
        let mut gpus = [dcgm_gpu(0, "GPU-A", "NVIDIA H100")];
        assert_eq!(reader.enrich(&mut gpus), ProcessList::Unavailable);
        assert!(!gpus[0].nvml_visible);
        assert_eq!(gpus[0].caps.nvlink_active_links, Some(18));

        reader.backend = Some(Box::new(FakeBackend::new(vec![FakeGpu::h100("GPU-A")])));
        assert_eq!(reader.enrich(&mut gpus), ProcessList::Listed(Vec::new()));
        assert!(gpus[0].nvml_visible);
    }

    #[test]
    fn partial_process_queries_keep_good_rows_and_device_specific_capacity() {
        let mut good = FakeGpu::h100("GPU-A");
        good.processes = Ok(vec![proc_info(123, UsedGpuMemory::Used(GIB))]);
        let mut failed = FakeGpu::h100("GPU-B");
        failed.processes = Err(());
        failed.links = LinkBehavior::ActiveCount(11);
        let mut reader = reader_with(FakeBackend::new(vec![good, failed]));
        let mut gpus = [
            dcgm_gpu(0, "GPU-A", "NVIDIA H100"),
            dcgm_gpu(1, "GPU-B", "NVIDIA H100"),
        ];
        let ProcessList::Listed(rows) = reader.enrich(&mut gpus) else {
            panic!("successful queries must be retained");
        };
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].pid, 123);
        assert!(gpus[0].nvml_visible);
        assert!(!gpus[1].nvml_visible);
        assert_eq!(gpus[1].caps.nvlink_active_links, Some(11));

        let mut hidden = [dcgm_gpu(2, "GPU-C", "NVIDIA H100")];
        assert_eq!(reader.enrich(&mut hidden), ProcessList::Unavailable);
        assert!(!hidden[0].nvml_visible);
    }

    fn mig_slot(gi: Option<u32>, processes: Result<Vec<ProcessInfo>, ()>) -> FakeMigSlot {
        FakeMigSlot::Custom(FakeMig {
            gpu_instance: gi,
            name: Ok("NVIDIA H100 80GB HBM3 MIG 2g.20gb".to_owned()),
            memory: Some((20 * GIB, 10 * GIB)),
            processes,
        })
    }

    #[test]
    fn mig_process_queries_can_recover_missing_parent_data() {
        for (second, visible) in [(Ok(Vec::new()), true), (Err(()), false)] {
            let mut dev = FakeGpu::h100("GPU-MIG");
            dev.processes = Err(());
            dev.mig_slots = vec![
                Ok(mig_slot(
                    Some(3),
                    Ok(vec![proc_info(123, UsedGpuMemory::Used(GIB))]),
                )),
                Err(MigSlotErr::NotFound),
                Ok(mig_slot(Some(5), second)),
            ];
            let mut reader = reader_with(FakeBackend::new(vec![dev]));
            let mut gpus = [dcgm_gpu(0, "GPU-MIG", "NVIDIA H100")];
            let ProcessList::Listed(rows) = reader.enrich(&mut gpus) else {
                panic!("successful slices must be retained");
            };
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].gpu_instance, Some(3));
            assert_eq!(gpus[0].nvml_visible, visible);
        }
    }

    #[test]
    fn mig_process_identity_survives_missing_handles_and_missing_slice_metadata() {
        for (parent, handle, slice) in [
            (Some(3), Some(3), Some(3)),
            (Some(3), None, Some(3)),
            (Some(3), None, None),
            (None, None, Some(3)),
        ] {
            let mut dev = FakeGpu::h100("GPU-MIG");
            dev.processes = Ok(vec![ProcessInfo {
                gpu_instance_id: parent,
                ..proc_info(777, UsedGpuMemory::Used(10 * GIB))
            }]);
            dev.mig_slots = vec![Ok(mig_slot(
                handle,
                Ok(vec![ProcessInfo {
                    gpu_instance_id: slice,
                    ..proc_info(777, UsedGpuMemory::Unavailable)
                }]),
            ))];
            let mut reader = reader_with(FakeBackend::new(vec![dev]));
            let mut gpus = [dcgm_gpu(0, "GPU-MIG", "NVIDIA H100")];
            assert_eq!(
                reader.enrich(&mut gpus),
                ProcessList::Listed(vec![GpuProcess {
                    pid: 777,
                    gpu_uuid: "GPU-MIG".to_owned(),
                    gpu_instance: Some(3),
                    used_bytes: Some(10 * GIB),
                    share: None,
                    ..GpuProcess::default()
                }])
            );
            assert_eq!(gpus[0].migs.len(), 1);
            assert_eq!(gpus[0].migs[0].gpu_instance, 3);
        }
    }

    #[test]
    fn parent_process_retains_its_instance_without_slice_enumeration() {
        let mut dev = FakeGpu::h100("GPU-MIG");
        dev.processes = Ok(vec![ProcessInfo {
            gpu_instance_id: Some(3),
            ..proc_info(777, UsedGpuMemory::Used(10 * GIB))
        }]);
        let mut reader = reader_with(FakeBackend::new(vec![dev]));
        let mut gpus = [dcgm_gpu(0, "GPU-MIG", "NVIDIA H100")];
        let ProcessList::Listed(rows) = reader.enrich(&mut gpus) else {
            panic!("expected parent process");
        };
        assert_eq!(rows[0].gpu_instance, Some(3));
    }

    #[test]
    fn ambiguous_slice_does_not_duplicate_a_pid_known_on_multiple_instances() {
        let mut dev = FakeGpu::h100("GPU-MIG");
        dev.processes = Ok([3, 5]
            .map(|id| ProcessInfo {
                gpu_instance_id: Some(id),
                ..proc_info(777, UsedGpuMemory::Used(GIB))
            })
            .into());
        dev.mig_slots = vec![Ok(mig_slot(
            None,
            Ok(vec![proc_info(777, UsedGpuMemory::Used(GIB))]),
        ))];
        let mut reader = reader_with(FakeBackend::new(vec![dev]));
        let mut gpus = [dcgm_gpu(0, "GPU-MIG", "NVIDIA H100")];
        let ProcessList::Listed(rows) = reader.enrich(&mut gpus) else {
            panic!("expected parent processes");
        };
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].gpu_instance, Some(3));
        assert_eq!(rows[1].gpu_instance, Some(5));
        assert!(gpus[0].migs.is_empty());
    }

    #[test]
    fn unknown_slot_does_not_claim_another_slices_instance() {
        let mut dev = FakeGpu::h100("GPU-MIG");
        dev.mig_slots = vec![
            Ok(mig_slot(
                None,
                Ok(vec![proc_info(123, UsedGpuMemory::Used(GIB))]),
            )),
            Ok(mig_slot(
                Some(0),
                Ok(vec![proc_info(456, UsedGpuMemory::Used(GIB))]),
            )),
        ];
        let mut reader = reader_with(FakeBackend::new(vec![dev]));
        let mut gpus = [dcgm_gpu(0, "GPU-MIG", "NVIDIA H100")];
        let ProcessList::Listed(rows) = reader.enrich(&mut gpus) else {
            panic!("expected both processes");
        };
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows.iter().find(|p| p.pid == 123).unwrap().gpu_instance,
            None
        );
        assert_eq!(
            rows.iter().find(|p| p.pid == 456).unwrap().gpu_instance,
            Some(0)
        );
        assert_eq!(gpus[0].migs.len(), 1);
    }

    #[test]
    fn different_slots_for_one_pid_remain_distinct_when_no_ids_are_known() {
        let mut dev = FakeGpu::h100("GPU-MIG");
        dev.mig_slots = (0..2)
            .map(|_| {
                Ok(mig_slot(
                    None,
                    Ok(vec![proc_info(123, UsedGpuMemory::Used(GIB))]),
                ))
            })
            .collect();
        let mut reader = reader_with(FakeBackend::new(vec![dev]));
        let mut gpus = [dcgm_gpu(0, "GPU-MIG", "NVIDIA H100")];
        let ProcessList::Listed(rows) = reader.enrich(&mut gpus) else {
            panic!("expected both processes");
        };
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].gpu_instance, Some(0));
        assert_eq!(rows[1].gpu_instance, Some(1));
    }

    #[test]
    fn retries_missing_capacity_and_refreshes_active_links() {
        let mut gpu = FakeGpu::h100("GPU-CACHE");
        gpu.bus_width = None;
        gpu.speed_field = SpeedField::OuterErr;
        let mut reader = reader_with(FakeBackend::new(vec![gpu]));
        let mut gpus = [dcgm_gpu(0, "GPU-CACHE", "NVIDIA H100")];
        let _ = reader.enrich(&mut gpus);
        assert_eq!(gpus[0].caps.mem_bus_width_bits, None);
        assert_eq!(gpus[0].caps.nvlink_link_speed_mbps, None);

        let mut recovered = FakeGpu::h100("GPU-CACHE");
        recovered.links = LinkBehavior::ActiveCount(12);
        let shared = std::sync::Arc::new(recovered);
        reader.backend = Some(Box::new(SharedGpuBackend(shared.clone())));
        for _ in 0..9 {
            let _ = reader.enrich(&mut gpus);
        }
        assert_eq!(gpus[0].caps.nvlink_active_links, Some(18));
        for _ in 9..120 {
            let _ = reader.enrich(&mut gpus);
        }
        assert_eq!(gpus[0].caps.mem_bus_width_bits, Some(5120));
        assert_eq!(gpus[0].caps.nvlink_active_links, Some(12));
        assert_eq!(gpus[0].caps.nvlink_link_speed_mbps, Some(26_562));
        assert_eq!(shared.cap_queries.load(Ordering::Relaxed), 1);

        let mut down = FakeGpu::h100("GPU-CACHE");
        down.links = LinkBehavior::ActiveCount(0);
        reader.backend = Some(Box::new(FakeBackend::new(vec![down])));
        reader.caps_refreshed -= Duration::from_secs(10);
        let _ = reader.enrich(&mut gpus);
        assert_eq!(gpus[0].caps.nvlink_active_links, None);
        assert_eq!(gpus[0].caps.nvlink_link_speed_mbps, None);
    }

    #[test]
    fn maps_per_process_encoder_and_decoder_utilization_shares() {
        let mut gpu = FakeGpu::h100("GPU-MEDIA");
        gpu.processes = Ok(vec![
            proc_info(101, UsedGpuMemory::Used(2 * GIB)),
            proc_info(102, UsedGpuMemory::Used(GIB)),
        ]);
        gpu.util_batches = Mutex::new(vec![Ok(vec![
            ProcessUtilizationSample {
                pid: 101,
                timestamp: 100,
                sm_util: 40,
                mem_util: 10,
                enc_util: 15,
                dec_util: 65,
            },
            ProcessUtilizationSample {
                pid: 101,
                timestamp: 200,
                sm_util: 50,
                mem_util: 10,
                enc_util: u32::MAX,
                dec_util: 72,
            },
            ProcessUtilizationSample {
                pid: 102,
                timestamp: 200,
                sm_util: u32::MAX,
                mem_util: 0,
                enc_util: 25,
                dec_util: 80,
            },
        ])]);

        let mut reader = reader_with(FakeBackend::new(vec![gpu]));
        let mut gpus = [dcgm_gpu(0, "GPU-MEDIA", "NVIDIA L40S")];
        let ProcessList::Listed(rows) = reader.enrich(&mut gpus) else {
            panic!("expected process list");
        };
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].share, Some(0.50));
        assert_eq!(rows[0].enc_share, None);
        assert_eq!(rows[0].dec_share, Some(0.72));
        assert_eq!(rows[1].share, None);
        assert_eq!(rows[1].enc_share, Some(0.25));
        assert_eq!(rows[1].dec_share, Some(0.80));
    }
}
