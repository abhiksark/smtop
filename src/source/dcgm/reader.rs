// src/source/dcgm/reader.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Pure-logic `DCGM` sample mapper, watch splitter, profiling toggle, and 2 s reconnect machine.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::time::{Duration, Instant};

use crate::snapshot::{
    Capacity, Clocks, DcgmStatus, GpuSample, Health, LinkSample, MigSample, Profiling, Reading,
};
use crate::source::SourceError;

use super::fields::{
    ALL_PROFILING_FIELDS, CORE_DEV_FIELDS, FI_DEV_CLOCKS_EVENT_REASONS, FI_DEV_DEC_UTIL,
    FI_DEV_ECC_DBE_VOL_TOTAL, FI_DEV_ECC_SBE_VOL_TOTAL, FI_DEV_ENC_UTIL,
    FI_DEV_ENFORCED_POWER_LIMIT, FI_DEV_FB_TOTAL, FI_DEV_FB_USED, FI_DEV_GPU_TEMP, FI_DEV_GPU_UTIL,
    FI_DEV_MAX_MEM_CLOCK, FI_DEV_MAX_SM_CLOCK, FI_DEV_MEMORY_TEMP, FI_DEV_MIG_MODE, FI_DEV_NAME,
    FI_DEV_PCI_BUSID, FI_DEV_PCIE_LINK_GEN, FI_DEV_PCIE_LINK_WIDTH, FI_DEV_PCIE_REPLAY_COUNTER,
    FI_DEV_POWER_USAGE, FI_DEV_RETIRED_PENDING, FI_DEV_ROW_REMAP_FAILURE, FI_DEV_SM_CLOCK,
    FI_DEV_UNCORRECTABLE_REMAPPED_ROWS, FI_DEV_UUID, FI_DEV_XID_ERRORS, FI_PROF_DRAM_ACTIVE,
    FI_PROF_GR_ENGINE_ACTIVE, FI_PROF_NVLINK_RX_BYTES, FI_PROF_NVLINK_TX_BYTES,
    FI_PROF_PCIE_RX_BYTES, FI_PROF_PCIE_TX_BYTES, FI_PROF_PIPE_FP16_ACTIVE,
    FI_PROF_PIPE_FP32_ACTIVE, FI_PROF_PIPE_FP64_ACTIVE, FI_PROF_PIPE_INT_ACTIVE,
    FI_PROF_PIPE_TENSOR_ACTIVE, FI_PROF_PIPE_TENSOR_DFMA_ACTIVE, FI_PROF_PIPE_TENSOR_HMMA_ACTIVE,
    FI_PROF_PIPE_TENSOR_IMMA_ACTIVE, FI_PROF_SM_ACTIVE, FI_PROF_SM_OCCUPANCY, MIG_MEM_FIELDS,
    MIG_PROFILING_FIELDS, NVLINK_ERROR_FIELDS, NVLINK_LINK_FIELDS, PRIMARY_PROFILING_FIELDS,
    select_supported_fields,
};
use super::sys;
use super::value::{FieldReading, Value};

const MIB_BYTES: u64 = 1_u64 << 20;
const MIN_WATCH_INTERVAL: Duration = Duration::from_millis(100);
const WATCH_KEEP_AGE: Duration = Duration::from_secs(30);
const RECONNECT_INTERVAL: Duration = Duration::from_secs(2);

type ReadingMap<'a> = HashMap<(u32, u32, u16), &'a Value>;

/// Metadata for one `MIG` `GPU` instance discovered via `dcgmGetGpuInstanceHierarchy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MigInstanceInfo {
    /// Parent physical `DCGM` `GPU` ID (`parent.entityId`).
    pub parent_gpu: u32,
    /// `DCGM` `DCGM_FE_GPU_I` entity ID (`entity.entityId`).
    pub entity_id: u32,
    /// `NVML` `GPU` instance ID within the parent `GPU` (`info.nvmlInstanceId`).
    pub nvml_instance_id: u32,
    /// `NVML` `MIG` profile ID (`info.nvmlMigProfileId`).
    pub profile_id: u32,
    /// Slice count in the `MIG` profile (`info.nvmlProfileSlices`).
    pub profile_slices: u32,
}

/// Active `DCGM` field watch handle.
pub(crate) trait WatchHandle: Send {
    /// Reads and decodes the latest cached values for every `(entity, field)` in this watch.
    fn latest(&self) -> Result<Vec<FieldReading>, SourceError>;
}

/// Active `DCGM` entity group handle on which field groups can be watched.
pub(crate) trait GroupHandle: Send + Sync {
    /// Creates a field group for `fields`, starts watching it at `every` with retention `keep`,
    /// and triggers an initial update cycle.
    fn watch(
        &self,
        fields: &[u16],
        every: Duration,
        keep: Duration,
    ) -> Result<Box<dyn WatchHandle>, SourceError>;
}

/// Active connection session to the `DCGM` host engine.
pub(crate) trait SessionBackend: Send {
    /// Lists all `DCGM`-supported physical `GPU` IDs on the host engine.
    fn gpu_ids(&self) -> Result<Vec<u32>, SourceError>;

    /// Discovers the union of `DCGM_FI_PROF_*` field IDs supported across `gpus`.
    fn supported_prof_fields(&self, gpus: &[u32]) -> Result<HashSet<u16>, SourceError>;

    /// Queries the `MIG` `GPU`-instance hierarchy (`DCGM_FE_GPU_I` entries).
    fn mig_gpu_instances(&self) -> Result<Vec<MigInstanceInfo>, SourceError>;

    /// Creates one entity group containing the physical `gpus` (`DCGM_FE_GPU`).
    fn create_gpu_group(&self, gpus: &[u32]) -> Result<Box<dyn GroupHandle>, SourceError>;

    /// Creates an entity group targeting `MIG` `GPU` instances (`DCGM_FE_GPU_I`).
    fn create_mig_group(
        &self,
        instance_entity_ids: &[u32],
    ) -> Result<Box<dyn GroupHandle>, SourceError>;
}

/// Factory for opening sessions against an initialized `libdcgm.so.4` handle.
pub(crate) trait DcgmBackend: Send {
    /// Connects to the local `DCGM` host engine.
    fn connect(&self) -> Result<Box<dyn SessionBackend>, SourceError>;
}

/// Extracts non-zero supported profiling `fieldIds` from a populated `dcgmProfGetMetricGroups_v3`.
pub(crate) fn extract_supported_prof_fields(raw: &sys::dcgmProfGetMetricGroups_v3) -> HashSet<u16> {
    let mut out = HashSet::new();
    let group_count = (raw.numMetricGroups as usize).min(raw.metricGroups.len());
    for group in &raw.metricGroups[..group_count] {
        let field_count = (group.numFieldIds as usize).min(group.fieldIds.len());
        for &field_id in &group.fieldIds[..field_count] {
            if field_id != 0 {
                out.insert(field_id);
            }
        }
    }
    out
}

/// Returns `true` when a `dcgmProfGetSupportedMetricGroups` error code indicates a broken
/// connection or invalid request rather than per-`GPU` profiling unavailability.
pub(crate) const fn is_prof_query_fatal(code: sys::dcgmReturn_t) -> bool {
    matches!(
        code,
        sys::DCGM_ST_CONNECTION_NOT_VALID
            | sys::DCGM_ST_TIMEOUT
            | sys::DCGM_ST_UNINITIALIZED
            | sys::DCGM_ST_VER_MISMATCH
            | sys::DCGM_ST_BADPARAM
    )
}

/// Extracts `DCGM_FE_GPU_I` (`MIG` `GPU` instance) entries from `dcgmMigHierarchy_v2`.
pub(crate) fn extract_mig_instances(raw: &sys::dcgmMigHierarchy_v2) -> Vec<MigInstanceInfo> {
    let count = (raw.count as usize).min(raw.entityList.len());
    let mut out = Vec::new();
    for entry in &raw.entityList[..count] {
        if entry.entity.entityGroupId == sys::DCGM_FE_GPU_I
            && entry.parent.entityGroupId == sys::DCGM_FE_GPU
        {
            out.push(MigInstanceInfo {
                parent_gpu: entry.parent.entityId,
                entity_id: entry.entity.entityId,
                nvml_instance_id: entry.info.nvmlInstanceId,
                profile_id: entry.info.nvmlMigProfileId,
                profile_slices: entry.info.nvmlProfileSlices,
            });
        }
    }
    out
}

/// Returns `true` when a `dcgmGetGpuInstanceHierarchy` error code indicates a broken connection
/// or invalid request rather than `MIG` unavailability.
pub(crate) const fn is_mig_query_fatal(code: sys::dcgmReturn_t) -> bool {
    matches!(
        code,
        sys::DCGM_ST_CONNECTION_NOT_VALID
            | sys::DCGM_ST_TIMEOUT
            | sys::DCGM_ST_UNINITIALIZED
            | sys::DCGM_ST_VER_MISMATCH
            | sys::DCGM_ST_BADPARAM
    )
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CachedGpuIdentity {
    index: u32,
    uuid: String,
    name: String,
    pci_bus_id: String,
    mig_enabled: bool,
}

struct GpuWatches {
    group: Box<dyn GroupHandle>,
    core_watch: Box<dyn WatchHandle>,
    nvlink_err_watch: Box<dyn WatchHandle>,
    prof_watch: Option<Box<dyn WatchHandle>>,
    last_prof_retry: Option<Instant>,
}

struct MigWatches {
    group: Box<dyn GroupHandle>,
    mem_watch: Option<Box<dyn WatchHandle>>,
    prof_watch: Option<Box<dyn WatchHandle>>,
}

struct ActiveSession {
    backend: Box<dyn SessionBackend>,
    gpus: Vec<u32>,
    supported_prof: HashSet<u16>,
    all_prof_fields: Vec<u16>,
    primary_prof_fields: Vec<u16>,
    mig_prof_fields: Vec<u16>,
    gpu_watches: Option<GpuWatches>,
    mig_instances: Vec<MigInstanceInfo>,
    mig_watches: Option<MigWatches>,
    last_mig_refresh: Instant,
}

impl ActiveSession {
    fn refresh_mig(&mut self, profiling_enabled: bool, interval: Duration) {
        // A failed query leaves the last known hierarchy intact. A successful empty one clears it.
        if let Ok(mut instances) = self.backend.mig_gpu_instances() {
            instances.sort_unstable_by_key(|m| m.entity_id);
            if instances != self.mig_instances {
                self.mig_watches = None;
                self.mig_instances = instances;
            }
        }

        if self.mig_instances.is_empty() {
            return;
        }
        if self.mig_watches.is_none() {
            let ids: Vec<_> = self.mig_instances.iter().map(|m| m.entity_id).collect();
            let Ok(group) = self.backend.create_mig_group(&ids) else {
                return;
            };
            self.mig_watches = Some(MigWatches {
                group,
                mem_watch: None,
                prof_watch: None,
            });
        }
        if let Some(mw) = &mut self.mig_watches
            && mw.mem_watch.is_none()
        {
            mw.mem_watch = mw
                .group
                .watch(&MIG_MEM_FIELDS, interval, WATCH_KEEP_AGE)
                .ok();
        }
        if profiling_enabled {
            self.watch_mig_profiling(interval);
        }
    }

    fn watch_mig_profiling(&mut self, interval: Duration) -> bool {
        let Some(mw) = &mut self.mig_watches else {
            return false;
        };
        if mw.prof_watch.is_none() && !self.mig_prof_fields.is_empty() {
            mw.prof_watch = mw
                .group
                .watch(&self.mig_prof_fields, interval, WATCH_KEEP_AGE)
                .ok();
        }
        mw.prof_watch.is_some()
    }
}

struct TickReadings {
    readings: Vec<FieldReading>,
    has_prof_watch: bool,
    has_mig_prof_watch: bool,
}

/// Stateful `DCGM` reader managing field watches, profiling counter release, and host-engine
/// reconnects while retaining one loaded `libdcgm.so.4` instance.
pub struct DcgmReader {
    backend: Box<dyn DcgmBackend>,
    interval: Duration,
    profiling_enabled: bool,
    session: Option<ActiveSession>,
    cached_gpus: Vec<CachedGpuIdentity>,
    last_reconnect_at: Option<Instant>,
}

impl fmt::Debug for DcgmReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DcgmReader")
            .field("interval", &self.interval)
            .field("profiling_enabled", &self.profiling_enabled)
            .field("connected", &self.session.is_some())
            .field("cached_gpus", &self.cached_gpus.len())
            .finish_non_exhaustive()
    }
}

impl DcgmReader {
    /// Loads `libdcgm.so.4`, connects to the local `DCGM` host engine, discovers supported
    /// `GPU`s and profiling metric groups, and starts field watches at `interval`.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError::DcgmMissing`] when `libdcgm.so.4` is unavailable,
    /// [`SourceError::HostEngineUnreachable`] when the host engine does not answer at startup,
    /// or [`SourceError::Other`] on any other startup `DCGM` failure.
    pub fn new(interval: Duration) -> Result<Self, SourceError> {
        let backend = super::api::RealDcgmBackend::load()?;
        Self::from_backend(Box::new(backend), interval, Instant::now())
    }

    /// Creates a `DcgmReader` backed by `backend`, establishing the initial host-engine session
    /// and field watches at `interval`.
    pub(crate) fn from_backend(
        backend: Box<dyn DcgmBackend>,
        interval: Duration,
        now: Instant,
    ) -> Result<Self, SourceError> {
        let clamped_interval = interval.max(MIN_WATCH_INTERVAL);
        let mut reader = Self {
            backend,
            interval: clamped_interval,
            profiling_enabled: true,
            session: None,
            cached_gpus: Vec::new(),
            last_reconnect_at: None,
        };
        let active = reader.open_session(now)?;
        reader.sync_cached_gpu_slots(&active.gpus);
        reader.session = Some(active);
        Ok(reader)
    }

    /// Takes one `DCGM` sample using the current monotonic instant.
    ///
    /// Post-startup host-engine loss transitions the returned [`DcgmStatus`] to
    /// [`DcgmStatus::Reconnecting`] with cached `GPU` identities and blank `DCGM` readings.
    pub fn sample(&mut self) -> (DcgmStatus, Vec<GpuSample>) {
        self.sample_at(Instant::now())
    }

    /// Takes one `DCGM` sample at `now`, retrying connection at most once every 2 s when lost.
    pub(crate) fn sample_at(&mut self, now: Instant) -> (DcgmStatus, Vec<GpuSample>) {
        if self.session.is_none() {
            let due = self
                .last_reconnect_at
                .is_none_or(|prev| now.saturating_duration_since(prev) >= RECONNECT_INTERVAL);
            if !due {
                return (DcgmStatus::Reconnecting, self.blank_cached_samples());
            }
            self.last_reconnect_at = Some(now);
            if let Ok(active) = self.open_session(now) {
                self.sync_cached_gpu_slots(&active.gpus);
                self.session = Some(active);
            } else {
                return (DcgmStatus::Reconnecting, self.blank_cached_samples());
            }
        }

        if let Ok(result) = self.sample_connected(now) {
            result
        } else {
            self.session = None;
            self.last_reconnect_at = Some(now);
            (DcgmStatus::Reconnecting, self.blank_cached_samples())
        }
    }

    /// Releases (`false`) or retakes (`true`) `DCGM` profiling counter watches.
    ///
    /// # Errors
    ///
    /// Returns [`SourceError::HostEngineLost`] when currently disconnected from the host engine,
    /// or the physical `GPU` watch error if neither physical nor `MIG` profiling could resume.
    pub fn set_profiling(&mut self, on: bool) -> Result<(), SourceError> {
        let Some(active) = &mut self.session else {
            return Err(SourceError::HostEngineLost);
        };

        if !on {
            self.profiling_enabled = false;
            if let Some(gw) = &mut active.gpu_watches {
                gw.prof_watch = None;
                gw.last_prof_retry = None;
            }
            if let Some(mw) = &mut active.mig_watches {
                mw.prof_watch = None;
            }
            return Ok(());
        }

        let has_mig_watch = active.watch_mig_profiling(self.interval);
        if let Some(gw) = &mut active.gpu_watches
            && gw.prof_watch.is_none()
            && !active.all_prof_fields.is_empty()
        {
            match start_profiling_watch(
                gw.group.as_ref(),
                &active.all_prof_fields,
                &active.primary_prof_fields,
                self.interval,
            ) {
                Ok(watch) => {
                    gw.prof_watch = Some(watch);
                    gw.last_prof_retry = None;
                }
                Err(error) => {
                    gw.last_prof_retry = Some(Instant::now());
                    if !has_mig_watch {
                        return Err(error);
                    }
                }
            }
        }
        self.profiling_enabled = true;
        Ok(())
    }

    fn open_session(&self, now: Instant) -> Result<ActiveSession, SourceError> {
        let session = self.backend.connect()?;
        let mut gpus = session.gpu_ids()?;
        gpus.sort_unstable();
        gpus.dedup();

        if gpus.is_empty() {
            return Ok(ActiveSession {
                backend: session,
                gpus,
                supported_prof: HashSet::new(),
                all_prof_fields: Vec::new(),
                primary_prof_fields: Vec::new(),
                mig_prof_fields: Vec::new(),
                gpu_watches: None,
                mig_instances: Vec::new(),
                mig_watches: None,
                last_mig_refresh: now,
            });
        }

        let supported_prof = session.supported_prof_fields(&gpus)?;
        let all_prof_fields = select_supported_fields(&ALL_PROFILING_FIELDS, &supported_prof);
        let primary_prof_fields =
            select_supported_fields(&PRIMARY_PROFILING_FIELDS, &supported_prof);
        let mig_prof_fields = select_supported_fields(&MIG_PROFILING_FIELDS, &supported_prof);

        let group = session.create_gpu_group(&gpus)?;
        let core_watch = group.watch(&CORE_DEV_FIELDS, self.interval, WATCH_KEEP_AGE)?;
        let nvlink_err_watch = group.watch(&NVLINK_ERROR_FIELDS, self.interval, WATCH_KEEP_AGE)?;

        let (prof_watch, last_prof_retry) = if self.profiling_enabled && !all_prof_fields.is_empty()
        {
            match start_profiling_watch(
                group.as_ref(),
                &all_prof_fields,
                &primary_prof_fields,
                self.interval,
            ) {
                Ok(w) => (Some(w), None),
                Err(_) => (None, Some(now)),
            }
        } else {
            (None, None)
        };

        let mut active = ActiveSession {
            backend: session,
            gpus,
            supported_prof,
            all_prof_fields,
            primary_prof_fields,
            mig_prof_fields,
            gpu_watches: Some(GpuWatches {
                group,
                core_watch,
                nvlink_err_watch,
                prof_watch,
                last_prof_retry,
            }),
            mig_instances: Vec::new(),
            mig_watches: None,
            last_mig_refresh: now,
        };
        active.refresh_mig(self.profiling_enabled, self.interval);
        Ok(active)
    }

    fn sample_connected(
        &mut self,
        now: Instant,
    ) -> Result<(DcgmStatus, Vec<GpuSample>), SourceError> {
        let interval = self.interval;
        let profiling_enabled = self.profiling_enabled;
        let Some(active) = &mut self.session else {
            return Err(SourceError::HostEngineLost);
        };

        if active.gpu_watches.is_none() {
            let status = if profiling_enabled {
                DcgmStatus::ProfilingPaused
            } else {
                DcgmStatus::ProfilingReleased
            };
            return Ok((status, Vec::new()));
        }

        let tick = collect_active_readings(active, profiling_enabled, interval, now)?;
        let by_key: ReadingMap<'_> = tick
            .readings
            .iter()
            .map(|r| ((r.entity_group, r.gpu, r.field), &r.value))
            .collect();

        let total_gpus = active.gpus.len();
        let gpu_ids = active.gpus.clone();
        let supported_prof = active.supported_prof.clone();
        let mig_instances = active.mig_instances.clone();

        let mut samples = Vec::with_capacity(total_gpus);
        for gpu_id in gpu_ids {
            let cached = self.cached_gpus.iter().find(|c| c.index == gpu_id).cloned();
            let sample = build_gpu_sample(
                gpu_id,
                total_gpus,
                &by_key,
                &supported_prof,
                &mig_instances,
                cached.as_ref(),
                profiling_enabled,
                tick.has_prof_watch,
                tick.has_mig_prof_watch,
            );
            self.update_cached_identity(&sample);
            samples.push(sample);
        }

        let status = if !profiling_enabled {
            DcgmStatus::ProfilingReleased
        } else if samples.iter().any(|gpu| {
            gpu.prof.sm_active.value().is_some()
                || gpu
                    .migs
                    .iter()
                    .any(|mig| mig.prof.sm_active.value().is_some())
        }) {
            DcgmStatus::Connected
        } else {
            DcgmStatus::ProfilingPaused
        };

        Ok((status, samples))
    }

    fn sync_cached_gpu_slots(&mut self, gpu_ids: &[u32]) {
        let mut next = Vec::with_capacity(gpu_ids.len());
        for &index in gpu_ids {
            if let Some(existing) = self.cached_gpus.iter().find(|c| c.index == index) {
                next.push(existing.clone());
            } else {
                next.push(CachedGpuIdentity {
                    index,
                    ..CachedGpuIdentity::default()
                });
            }
        }
        self.cached_gpus = next;
    }

    fn update_cached_identity(&mut self, sample: &GpuSample) {
        if let Some(slot) = self
            .cached_gpus
            .iter_mut()
            .find(|c| c.index == sample.index)
        {
            if !sample.uuid.is_empty() {
                slot.uuid.clone_from(&sample.uuid);
            }
            if !sample.name.is_empty() {
                slot.name.clone_from(&sample.name);
            }
            if !sample.pci_bus_id.is_empty() {
                slot.pci_bus_id.clone_from(&sample.pci_bus_id);
            }
            slot.mig_enabled = sample.mig_enabled;
        }
    }

    fn blank_cached_samples(&self) -> Vec<GpuSample> {
        self.cached_gpus
            .iter()
            .map(|c| GpuSample {
                index: c.index,
                uuid: c.uuid.clone(),
                name: c.name.clone(),
                pci_bus_id: c.pci_bus_id.clone(),
                mig_enabled: c.mig_enabled,
                ..GpuSample::default()
            })
            .collect()
    }
}

fn read_mig_watch(
    watch: &mut Option<Box<dyn WatchHandle>>,
    readings: &mut Vec<FieldReading>,
) -> bool {
    let Some(active) = watch else { return false };
    let Ok(batch) = active.latest() else {
        // The next hierarchy refresh recreates this watch without disturbing its peers.
        *watch = None;
        return false;
    };
    readings.extend(batch);
    true
}

fn collect_active_readings(
    active: &mut ActiveSession,
    profiling_enabled: bool,
    interval: Duration,
    now: Instant,
) -> Result<TickReadings, SourceError> {
    let Some(gw) = &mut active.gpu_watches else {
        return Ok(TickReadings {
            readings: Vec::new(),
            has_prof_watch: false,
            has_mig_prof_watch: false,
        });
    };

    let mut readings = gw.core_watch.latest()?;
    readings.extend(gw.nvlink_err_watch.latest()?);

    if profiling_enabled
        && gw.prof_watch.is_none()
        && !active.all_prof_fields.is_empty()
        && gw
            .last_prof_retry
            .is_none_or(|prev| now.saturating_duration_since(prev) >= RECONNECT_INTERVAL)
    {
        gw.last_prof_retry = Some(now);
        if let Ok(w) = start_profiling_watch(
            gw.group.as_ref(),
            &active.all_prof_fields,
            &active.primary_prof_fields,
            interval,
        ) {
            gw.prof_watch = Some(w);
        }
    }

    if profiling_enabled && let Some(pw) = &gw.prof_watch {
        readings.extend(pw.latest()?);
    }
    let has_prof_watch = gw.prof_watch.is_some();

    if now.saturating_duration_since(active.last_mig_refresh) >= RECONNECT_INTERVAL {
        active.last_mig_refresh = now;
        active.refresh_mig(profiling_enabled, interval);
    }

    let has_mig_prof_watch = active.mig_watches.as_mut().is_some_and(|mw| {
        read_mig_watch(&mut mw.mem_watch, &mut readings);
        profiling_enabled && read_mig_watch(&mut mw.prof_watch, &mut readings)
    });

    Ok(TickReadings {
        readings,
        has_prof_watch,
        has_mig_prof_watch,
    })
}

fn start_profiling_watch(
    group: &dyn GroupHandle,
    all_prof_fields: &[u16],
    primary_prof_fields: &[u16],
    interval: Duration,
) -> Result<Box<dyn WatchHandle>, SourceError> {
    match group.watch(all_prof_fields, interval, WATCH_KEEP_AGE) {
        Ok(w) => Ok(w),
        Err(first_err) => {
            if !primary_prof_fields.is_empty() && primary_prof_fields.len() < all_prof_fields.len()
            {
                group
                    .watch(primary_prof_fields, interval, WATCH_KEEP_AGE)
                    .or(Err(first_err))
            } else {
                Err(first_err)
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal pure builder assembling one GpuSample from decoded maps and watch flags"
)]
fn build_gpu_sample(
    gpu_id: u32,
    total_gpus: usize,
    by_key: &ReadingMap<'_>,
    supported_prof: &HashSet<u16>,
    mig_instances: &[MigInstanceInfo],
    cached: Option<&CachedGpuIdentity>,
    profiling_enabled: bool,
    has_prof_watch: bool,
    has_mig_prof_watch: bool,
) -> GpuSample {
    let get_gpu = |field: u16| by_key.get(&(sys::DCGM_FE_GPU, gpu_id, field)).copied();

    let name = string_or_cached(get_gpu(FI_DEV_NAME), cached.map(|c| c.name.as_str()));
    let uuid = string_or_cached(get_gpu(FI_DEV_UUID), cached.map(|c| c.uuid.as_str()));
    let pci_bus_id = string_or_cached(
        get_gpu(FI_DEV_PCI_BUSID),
        cached.map(|c| c.pci_bus_id.as_str()),
    );

    let has_child_migs = mig_instances.iter().any(|m| m.parent_gpu == gpu_id);
    let mig_enabled = has_child_migs || matches!(get_gpu(FI_DEV_MIG_MODE), Some(Value::Int(1)));

    let migs = build_mig_samples(
        gpu_id,
        by_key,
        supported_prof,
        mig_instances,
        profiling_enabled,
        has_mig_prof_watch,
    );

    let prof = build_profiling(
        sys::DCGM_FE_GPU,
        gpu_id,
        by_key,
        supported_prof,
        profiling_enabled,
        has_prof_watch,
    );

    let (nvlink_out, nvlink_in, links) = build_nvlink_samples(
        gpu_id,
        total_gpus,
        by_key,
        supported_prof,
        profiling_enabled,
        has_prof_watch,
    );

    GpuSample {
        index: gpu_id,
        uuid,
        name,
        pci_bus_id,
        nvml_visible: false,
        mig_enabled,
        migs,
        prof,
        pcie_tx_bytes_per_s: prof_rate_reading(
            get_gpu(FI_PROF_PCIE_TX_BYTES),
            supported_prof.contains(&FI_PROF_PCIE_TX_BYTES),
            profiling_enabled,
            has_prof_watch,
        ),
        pcie_rx_bytes_per_s: prof_rate_reading(
            get_gpu(FI_PROF_PCIE_RX_BYTES),
            supported_prof.contains(&FI_PROF_PCIE_RX_BYTES),
            profiling_enabled,
            has_prof_watch,
        ),
        nvlink_tx_bytes_per_s: nvlink_out,
        nvlink_rx_bytes_per_s: nvlink_in,
        links,
        clocks: Clocks {
            sm_mhz: reading_u32(get_gpu(FI_DEV_SM_CLOCK)),
            sm_max_mhz: reading_u32(get_gpu(FI_DEV_MAX_SM_CLOCK)),
            mem_max_mhz: reading_u32(get_gpu(FI_DEV_MAX_MEM_CLOCK)),
            event_reasons: reading_u64(get_gpu(FI_DEV_CLOCKS_EVENT_REASONS)),
        },
        gpu_temp_c: reading_f32_nonneg(get_gpu(FI_DEV_GPU_TEMP)),
        mem_temp_c: reading_f32_nonneg(get_gpu(FI_DEV_MEMORY_TEMP)),
        power_w: reading_f32_nonneg(get_gpu(FI_DEV_POWER_USAGE)),
        power_limit_w: reading_f32_nonneg(get_gpu(FI_DEV_ENFORCED_POWER_LIMIT)),
        gpu_util: reading_percent_fraction(get_gpu(FI_DEV_GPU_UTIL)),
        enc_util: reading_percent_fraction(get_gpu(FI_DEV_ENC_UTIL)),
        dec_util: reading_percent_fraction(get_gpu(FI_DEV_DEC_UTIL)),
        fb_total_bytes: reading_mib_to_bytes(get_gpu(FI_DEV_FB_TOTAL)),
        fb_used_bytes: reading_mib_to_bytes(get_gpu(FI_DEV_FB_USED)),
        health: Health {
            xid_last: reading_u64(get_gpu(FI_DEV_XID_ERRORS)),
            ecc_dbe_total: reading_u64(get_gpu(FI_DEV_ECC_DBE_VOL_TOTAL)),
            ecc_sbe_total: reading_u64(get_gpu(FI_DEV_ECC_SBE_VOL_TOTAL)),
            retired_pages_pending: reading_bool_gt_zero(get_gpu(FI_DEV_RETIRED_PENDING)),
            remapped_rows_uncorrectable: reading_u64(get_gpu(FI_DEV_UNCORRECTABLE_REMAPPED_ROWS)),
            row_remap_failure: reading_bool_nonzero(get_gpu(FI_DEV_ROW_REMAP_FAILURE)),
            pcie_gen: reading_u32(get_gpu(FI_DEV_PCIE_LINK_GEN)),
            pcie_width: reading_u32(get_gpu(FI_DEV_PCIE_LINK_WIDTH)),
            pcie_replays: reading_u64(get_gpu(FI_DEV_PCIE_REPLAY_COUNTER)),
        },
        caps: Capacity::default(),
    }
}

fn build_mig_samples(
    gpu_id: u32,
    by_key: &ReadingMap<'_>,
    supported_prof: &HashSet<u16>,
    mig_instances: &[MigInstanceInfo],
    profiling_enabled: bool,
    has_mig_prof_watch: bool,
) -> Vec<MigSample> {
    let mut slices: Vec<MigSample> = mig_instances
        .iter()
        .filter(|m| m.parent_gpu == gpu_id)
        .map(|inst| {
            let get_gi = |field: u16| {
                by_key
                    .get(&(sys::DCGM_FE_GPU_I, inst.entity_id, field))
                    .copied()
            };
            let profile = if inst.profile_slices > 0 {
                format!("{}g", inst.profile_slices)
            } else {
                String::new()
            };
            let prof = if profiling_enabled && has_mig_prof_watch {
                build_profiling(
                    sys::DCGM_FE_GPU_I,
                    inst.entity_id,
                    by_key,
                    supported_prof,
                    true,
                    true,
                )
            } else {
                Profiling::default()
            };
            MigSample {
                gpu_instance: inst.nvml_instance_id,
                profile,
                fb_total_bytes: reading_mib_to_bytes(get_gi(FI_DEV_FB_TOTAL)),
                fb_used_bytes: reading_mib_to_bytes(get_gi(FI_DEV_FB_USED)),
                prof,
            }
        })
        .collect();
    slices.sort_by_key(|m| m.gpu_instance);
    slices
}

fn build_profiling(
    entity_group: u32,
    entity_id: u32,
    by_key: &ReadingMap<'_>,
    supported_prof: &HashSet<u16>,
    profiling_enabled: bool,
    has_prof_watch: bool,
) -> Profiling {
    if !profiling_enabled {
        return Profiling::default();
    }
    let ratio = |field: u16| {
        if !supported_prof.contains(&field) {
            return Reading::Unsupported;
        }
        if !has_prof_watch {
            return Reading::Blank;
        }
        match by_key.get(&(entity_group, entity_id, field)).copied() {
            Some(Value::Float(f)) if f.is_finite() => {
                Reading::Value(f64_to_f32(*f).clamp(0.0, 1.0))
            }
            Some(Value::Int(n)) => Reading::Value(i64_to_f32(*n).clamp(0.0, 1.0)),
            Some(Value::Unsupported) => Reading::Unsupported,
            _ => Reading::Blank,
        }
    };

    Profiling {
        gr_engine: ratio(FI_PROF_GR_ENGINE_ACTIVE),
        sm_active: ratio(FI_PROF_SM_ACTIVE),
        sm_occupancy: ratio(FI_PROF_SM_OCCUPANCY),
        tensor: ratio(FI_PROF_PIPE_TENSOR_ACTIVE),
        dram: ratio(FI_PROF_DRAM_ACTIVE),
        fp64: ratio(FI_PROF_PIPE_FP64_ACTIVE),
        fp32: ratio(FI_PROF_PIPE_FP32_ACTIVE),
        fp16: ratio(FI_PROF_PIPE_FP16_ACTIVE),
        int: ratio(FI_PROF_PIPE_INT_ACTIVE),
        tensor_imma: ratio(FI_PROF_PIPE_TENSOR_IMMA_ACTIVE),
        tensor_hmma: ratio(FI_PROF_PIPE_TENSOR_HMMA_ACTIVE),
        tensor_dfma: ratio(FI_PROF_PIPE_TENSOR_DFMA_ACTIVE),
    }
}

fn build_nvlink_samples(
    gpu_id: u32,
    total_gpus: usize,
    by_key: &ReadingMap<'_>,
    supported_prof: &HashSet<u16>,
    profiling_enabled: bool,
    has_prof_watch: bool,
) -> (Reading<f64>, Reading<f64>, Vec<LinkSample>) {
    if total_gpus <= 1 {
        return (Reading::Unsupported, Reading::Unsupported, Vec::new());
    }

    let get_gpu = |field: u16| by_key.get(&(sys::DCGM_FE_GPU, gpu_id, field)).copied();
    let mut links = Vec::with_capacity(NVLINK_LINK_FIELDS.len());

    for lf in &NVLINK_LINK_FIELDS {
        let out_sup = supported_prof.contains(&lf.tx_bytes);
        let in_sup = supported_prof.contains(&lf.rx_bytes);
        let lane_out = prof_rate_reading(
            get_gpu(lf.tx_bytes),
            out_sup,
            profiling_enabled,
            has_prof_watch,
        );
        let lane_in = prof_rate_reading(
            get_gpu(lf.rx_bytes),
            in_sup,
            profiling_enabled,
            has_prof_watch,
        );
        let flit_crc_errors = reading_u64(get_gpu(lf.crc_flit));
        let data_crc_errors = reading_u64(get_gpu(lf.crc_data));
        let replay_errors = reading_u64(get_gpu(lf.replay));
        let recovery_errors = reading_u64(get_gpu(lf.recovery));

        let link_supported = !matches!(lane_out, Reading::Unsupported)
            || !matches!(lane_in, Reading::Unsupported)
            || matches!(flit_crc_errors, Reading::Value(_))
            || matches!(data_crc_errors, Reading::Value(_))
            || matches!(replay_errors, Reading::Value(_))
            || matches!(recovery_errors, Reading::Value(_));
        if link_supported {
            links.push(LinkSample {
                link: lf.link,
                tx_bytes_per_s: lane_out,
                rx_bytes_per_s: lane_in,
                flit_crc_errors,
                data_crc_errors,
                replay_errors,
                recovery_errors,
            });
        }
    }

    let total_out = prof_rate_reading(
        get_gpu(FI_PROF_NVLINK_TX_BYTES),
        supported_prof.contains(&FI_PROF_NVLINK_TX_BYTES),
        profiling_enabled,
        has_prof_watch,
    );
    let total_in = prof_rate_reading(
        get_gpu(FI_PROF_NVLINK_RX_BYTES),
        supported_prof.contains(&FI_PROF_NVLINK_RX_BYTES),
        profiling_enabled,
        has_prof_watch,
    );
    (total_out, total_in, links)
}

fn string_or_cached(val: Option<&Value>, cached: Option<&str>) -> String {
    if let Some(Value::Str(s)) = val {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    cached.unwrap_or_default().to_owned()
}

fn prof_rate_reading(
    val: Option<&Value>,
    field_supported: bool,
    profiling_enabled: bool,
    has_prof_watch: bool,
) -> Reading<f64> {
    if !profiling_enabled {
        return if field_supported {
            Reading::Blank
        } else {
            Reading::Unsupported
        };
    }
    if !field_supported {
        return Reading::Unsupported;
    }
    if !has_prof_watch {
        return Reading::Blank;
    }
    match val {
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => Reading::Value(*f),
        Some(Value::Int(n)) if *n >= 0 => Reading::Value(i64_to_f64(*n)),
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

fn reading_u32(val: Option<&Value>) -> Reading<u32> {
    match val {
        Some(Value::Int(n)) => u32::try_from(*n).map_or(Reading::Blank, Reading::Value),
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

fn reading_u64(val: Option<&Value>) -> Reading<u64> {
    match val {
        Some(Value::Int(n)) => u64::try_from(*n).map_or(Reading::Blank, Reading::Value),
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

fn reading_mib_to_bytes(val: Option<&Value>) -> Reading<u64> {
    match val {
        Some(Value::Int(n)) => u64::try_from(*n)
            .ok()
            .and_then(|mib| mib.checked_mul(MIB_BYTES))
            .map_or(Reading::Blank, Reading::Value),
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

fn reading_f32_nonneg(val: Option<&Value>) -> Reading<f32> {
    match val {
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => Reading::Value(f64_to_f32(*f)),
        Some(Value::Int(n)) if *n >= 0 => Reading::Value(i64_to_f32(*n)),
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

fn reading_percent_fraction(val: Option<&Value>) -> Reading<f32> {
    match val {
        Some(Value::Int(n)) if *n >= 0 => Reading::Value((i64_to_f32(*n) / 100.0).clamp(0.0, 1.0)),
        Some(Value::Float(f)) if f.is_finite() && *f >= 0.0 => {
            Reading::Value((f64_to_f32(*f) / 100.0).clamp(0.0, 1.0))
        }
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

fn reading_bool_gt_zero(val: Option<&Value>) -> Reading<bool> {
    match val {
        Some(Value::Int(n)) => Reading::Value(*n > 0),
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

fn reading_bool_nonzero(val: Option<&Value>) -> Reading<bool> {
    match val {
        Some(Value::Int(n)) => Reading::Value(*n != 0),
        Some(Value::Unsupported) => Reading::Unsupported,
        _ => Reading::Blank,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "f64 hardware metrics fit well within f32 range"
)]
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "integer temperatures and utilization percentages fit within f32 precision"
)]
fn i64_to_f32(v: i64) -> f32 {
    v as f32
}

#[expect(
    clippy::cast_precision_loss,
    reason = "byte-per-second throughput counters are represented as f64 in GpuSample"
)]
fn i64_to_f64(v: i64) -> f64 {
    v as f64
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;

    fn gpu_reading(gpu: u32, field: u16, value: Value) -> FieldReading {
        FieldReading {
            entity_group: sys::DCGM_FE_GPU,
            gpu,
            field,
            value,
        }
    }

    fn gi_reading(entity_id: u32, field: u16, value: Value) -> FieldReading {
        FieldReading {
            entity_group: sys::DCGM_FE_GPU_I,
            gpu: entity_id,
            field,
            value,
        }
    }

    struct FakeWatch {
        batches: Mutex<VecDeque<Result<Vec<FieldReading>, String>>>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for FakeWatch {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    impl WatchHandle for FakeWatch {
        fn latest(&self) -> Result<Vec<FieldReading>, SourceError> {
            let mut q = self.batches.lock().unwrap();
            match q.pop_front() {
                Some(Ok(v)) => {
                    if q.is_empty() {
                        q.push_back(Ok(v.clone()));
                    }
                    Ok(v)
                }
                Some(Err(msg)) => Err(SourceError::Other(msg)),
                None => Ok(Vec::new()),
            }
        }
    }

    type WatchPlan = Result<Vec<Result<Vec<FieldReading>, String>>, String>;

    #[derive(Default)]
    struct GroupLog {
        watched_field_sets: Vec<Vec<u16>>,
        dropped_watches: Vec<Arc<AtomicBool>>,
    }

    struct FakeGroup {
        plans: Mutex<VecDeque<WatchPlan>>,
        log: Arc<Mutex<GroupLog>>,
    }

    impl GroupHandle for FakeGroup {
        fn watch(
            &self,
            fields: &[u16],
            _every: Duration,
            _keep: Duration,
        ) -> Result<Box<dyn WatchHandle>, SourceError> {
            assert!(
                fields.len() <= sys::DCGM_MAX_FIELD_IDS_PER_FIELD_GROUP as usize,
                "field group exceeded 128 fields: {}",
                fields.len()
            );
            let mut log = self.log.lock().unwrap();
            log.watched_field_sets.push(fields.to_vec());
            let plan = self
                .plans
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Ok(vec![Ok(Vec::new())]));
            match plan {
                Ok(batches) => {
                    let dropped = Arc::new(AtomicBool::new(false));
                    log.dropped_watches.push(Arc::clone(&dropped));
                    Ok(Box::new(FakeWatch {
                        batches: Mutex::new(batches.into()),
                        dropped,
                    }))
                }
                Err(msg) => Err(SourceError::Other(msg)),
            }
        }
    }

    struct FakeSession {
        gpus: Result<Vec<u32>, String>,
        supported_prof: Result<HashSet<u16>, String>,
        mig_instances: Result<Vec<MigInstanceInfo>, String>,
        gpu_group_plans: Mutex<Option<VecDeque<WatchPlan>>>,
        mig_group_plans: Mutex<Option<VecDeque<WatchPlan>>>,
        gpu_group_log: Arc<Mutex<GroupLog>>,
        gpu_groups_created: Arc<AtomicUsize>,
        session_dropped: Arc<AtomicBool>,
    }

    impl Drop for FakeSession {
        fn drop(&mut self) {
            self.session_dropped.store(true, Ordering::SeqCst);
        }
    }

    impl SessionBackend for FakeSession {
        fn gpu_ids(&self) -> Result<Vec<u32>, SourceError> {
            self.gpus.clone().map_err(SourceError::Other)
        }

        fn supported_prof_fields(&self, _gpus: &[u32]) -> Result<HashSet<u16>, SourceError> {
            self.supported_prof.clone().map_err(SourceError::Other)
        }

        fn mig_gpu_instances(&self) -> Result<Vec<MigInstanceInfo>, SourceError> {
            self.mig_instances.clone().map_err(SourceError::Other)
        }

        fn create_gpu_group(&self, _gpus: &[u32]) -> Result<Box<dyn GroupHandle>, SourceError> {
            self.gpu_groups_created.fetch_add(1, Ordering::SeqCst);
            let plans = self
                .gpu_group_plans
                .lock()
                .unwrap()
                .take()
                .ok_or_else(|| SourceError::Other("gpu group failed".into()))?;
            Ok(Box::new(FakeGroup {
                plans: Mutex::new(plans),
                log: Arc::clone(&self.gpu_group_log),
            }))
        }

        fn create_mig_group(
            &self,
            _instance_entity_ids: &[u32],
        ) -> Result<Box<dyn GroupHandle>, SourceError> {
            let plans = self
                .mig_group_plans
                .lock()
                .unwrap()
                .take()
                .ok_or_else(|| SourceError::Other("mig group unsupported".into()))?;
            Ok(Box::new(FakeGroup {
                plans: Mutex::new(plans),
                log: Arc::new(Mutex::new(GroupLog::default())),
            }))
        }
    }

    struct FakeBackend {
        sessions: Mutex<VecDeque<Result<FakeSession, SourceError>>>,
        connect_calls: Arc<AtomicUsize>,
    }

    impl DcgmBackend for FakeBackend {
        fn connect(&self) -> Result<Box<dyn SessionBackend>, SourceError> {
            self.connect_calls.fetch_add(1, Ordering::SeqCst);
            match self.sessions.lock().unwrap().pop_front() {
                Some(Ok(s)) => Ok(Box::new(s)),
                Some(Err(e)) => Err(e),
                None => Err(SourceError::HostEngineUnreachable),
            }
        }
    }

    fn a6000_fixture() -> (
        HashSet<u16>,
        Vec<FieldReading>,
        Vec<FieldReading>,
        Vec<FieldReading>,
    ) {
        let supported: HashSet<u16> = [
            FI_PROF_GR_ENGINE_ACTIVE,
            FI_PROF_SM_ACTIVE,
            FI_PROF_SM_OCCUPANCY,
            FI_PROF_PIPE_TENSOR_ACTIVE,
            FI_PROF_DRAM_ACTIVE,
            FI_PROF_PIPE_FP32_ACTIVE,
            FI_PROF_PIPE_FP16_ACTIVE,
            FI_PROF_PCIE_TX_BYTES,
            FI_PROF_PCIE_RX_BYTES,
            FI_PROF_NVLINK_TX_BYTES,
            FI_PROF_NVLINK_RX_BYTES,
        ]
        .into_iter()
        .collect();
        let core = vec![
            gpu_reading(0, FI_DEV_NAME, Value::Str("NVIDIA RTX A6000".into())),
            gpu_reading(0, FI_DEV_UUID, Value::Str("GPU-a6000-0".into())),
            gpu_reading(0, FI_DEV_PCI_BUSID, Value::Str("00000000:01:00.0".into())),
            gpu_reading(0, FI_DEV_MIG_MODE, Value::Int(0)),
            gpu_reading(0, FI_DEV_SM_CLOCK, Value::Int(1800)),
            gpu_reading(0, FI_DEV_MAX_SM_CLOCK, Value::Int(2100)),
            gpu_reading(0, FI_DEV_MAX_MEM_CLOCK, Value::Int(8001)),
            gpu_reading(0, FI_DEV_CLOCKS_EVENT_REASONS, Value::Int(0x4)),
            gpu_reading(0, FI_DEV_GPU_TEMP, Value::Int(68)),
            gpu_reading(0, FI_DEV_MEMORY_TEMP, Value::Float(72.5)),
            gpu_reading(0, FI_DEV_POWER_USAGE, Value::Float(245.5)),
            gpu_reading(0, FI_DEV_ENFORCED_POWER_LIMIT, Value::Float(300.0)),
            gpu_reading(0, FI_DEV_GPU_UTIL, Value::Int(85)),
            gpu_reading(0, FI_DEV_ENC_UTIL, Value::Unsupported),
            gpu_reading(0, FI_DEV_DEC_UTIL, Value::Int(42)),
            gpu_reading(0, FI_DEV_FB_TOTAL, Value::Int(49_140)),
            gpu_reading(0, FI_DEV_FB_USED, Value::Int(12_288)),
            gpu_reading(0, FI_DEV_XID_ERRORS, Value::Blank),
            gpu_reading(0, FI_DEV_ECC_SBE_VOL_TOTAL, Value::Int(3)),
            gpu_reading(0, FI_DEV_ECC_DBE_VOL_TOTAL, Value::Int(0)),
            gpu_reading(0, FI_DEV_RETIRED_PENDING, Value::Int(2)),
            gpu_reading(0, FI_DEV_UNCORRECTABLE_REMAPPED_ROWS, Value::Int(1)),
            gpu_reading(0, FI_DEV_ROW_REMAP_FAILURE, Value::Int(0)),
            gpu_reading(0, FI_DEV_PCIE_LINK_GEN, Value::Int(4)),
            gpu_reading(0, FI_DEV_PCIE_LINK_WIDTH, Value::Int(16)),
            gpu_reading(0, FI_DEV_PCIE_REPLAY_COUNTER, Value::Int(7)),
        ];
        let nvlink_err: Vec<FieldReading> = NVLINK_ERROR_FIELDS
            .iter()
            .map(|&f| gpu_reading(0, f, Value::Unsupported))
            .collect();
        let prof = vec![
            gpu_reading(0, FI_PROF_GR_ENGINE_ACTIVE, Value::Float(0.91)),
            gpu_reading(0, FI_PROF_SM_ACTIVE, Value::Float(0.76)),
            gpu_reading(0, FI_PROF_SM_OCCUPANCY, Value::Float(0.45)),
            gpu_reading(0, FI_PROF_PIPE_TENSOR_ACTIVE, Value::Float(1.2)),
            gpu_reading(0, FI_PROF_DRAM_ACTIVE, Value::Float(0.35)),
            gpu_reading(0, FI_PROF_PIPE_FP32_ACTIVE, Value::Float(0.25)),
            gpu_reading(0, FI_PROF_PIPE_FP16_ACTIVE, Value::Float(0.10)),
            gpu_reading(0, FI_PROF_PCIE_TX_BYTES, Value::Int(61_760_164)),
            gpu_reading(0, FI_PROF_PCIE_RX_BYTES, Value::Float(41_761_635.5)),
            gpu_reading(0, FI_PROF_NVLINK_TX_BYTES, Value::Int(0)),
            gpu_reading(0, FI_PROF_NVLINK_RX_BYTES, Value::Int(0)),
        ];
        (supported, core, nvlink_err, prof)
    }

    fn h100_two_gpu_fixture() -> (Vec<FieldReading>, Vec<FieldReading>, Vec<FieldReading>) {
        let core = vec![
            gpu_reading(2, FI_DEV_NAME, Value::Str("NVIDIA H100".into())),
            gpu_reading(2, FI_DEV_UUID, Value::Str("GPU-h100-2".into())),
            gpu_reading(2, FI_DEV_PCI_BUSID, Value::Str("0000:8a:00.0".into())),
            gpu_reading(2, FI_DEV_MIG_MODE, Value::Int(0)),
            gpu_reading(0, FI_DEV_NAME, Value::Str("NVIDIA H100".into())),
            gpu_reading(0, FI_DEV_UUID, Value::Str("GPU-h100-0".into())),
            gpu_reading(0, FI_DEV_PCI_BUSID, Value::Str("0000:0f:00.0".into())),
            gpu_reading(0, FI_DEV_MIG_MODE, Value::Int(1)),
            gpu_reading(0, FI_DEV_ROW_REMAP_FAILURE, Value::Int(1)),
        ];
        let mut nvlink_err = Vec::new();
        for gpu in [0_u32, 2] {
            for lf in &NVLINK_LINK_FIELDS {
                nvlink_err.push(gpu_reading(gpu, lf.crc_flit, Value::Int(0)));
                nvlink_err.push(gpu_reading(gpu, lf.crc_data, Value::Int(0)));
                nvlink_err.push(gpu_reading(
                    gpu,
                    lf.replay,
                    Value::Int(if lf.link == 11 { 5 } else { 0 }),
                ));
                nvlink_err.push(gpu_reading(gpu, lf.recovery, Value::Int(0)));
            }
        }
        let mut prof = vec![
            gpu_reading(0, FI_PROF_SM_ACTIVE, Value::Blank),
            gpu_reading(2, FI_PROF_SM_ACTIVE, Value::Float(0.82)),
            gpu_reading(0, FI_PROF_NVLINK_TX_BYTES, Value::Float(120_000_000_000.0)),
            gpu_reading(0, FI_PROF_NVLINK_RX_BYTES, Value::Float(115_000_000_000.0)),
            gpu_reading(2, FI_PROF_NVLINK_TX_BYTES, Value::Float(118_000_000_000.0)),
            gpu_reading(2, FI_PROF_NVLINK_RX_BYTES, Value::Float(119_000_000_000.0)),
        ];
        for gpu in [0_u32, 2] {
            for lf in &NVLINK_LINK_FIELDS {
                prof.push(gpu_reading(gpu, lf.tx_bytes, Value::Int(6_000_000_000)));
                prof.push(gpu_reading(gpu, lf.rx_bytes, Value::Int(6_500_000_000)));
            }
        }
        (core, nvlink_err, prof)
    }

    #[test]
    fn pure_struct_extractors_and_error_classifiers_handle_bounds_and_codes() {
        let mut prof = sys::dcgmProfGetMetricGroups_v3 {
            version: sys::dcgmProfGetMetricGroups_version3,
            numMetricGroups: 99,
            ..sys::dcgmProfGetMetricGroups_v3::default()
        };
        prof.metricGroups[0].numFieldIds = 999;
        prof.metricGroups[0].fieldIds[0] = 1002;
        prof.metricGroups[0].fieldIds[1] = 0;
        prof.metricGroups[0].fieldIds[2] = 1005;
        let extracted = extract_supported_prof_fields(&prof);
        assert_eq!(extracted, HashSet::from([1002, 1005]));

        assert!(!is_prof_query_fatal(sys::DCGM_ST_NOT_SUPPORTED));
        assert!(!is_prof_query_fatal(sys::DCGM_ST_PROFILING_NOT_SUPPORTED));
        assert!(!is_prof_query_fatal(sys::DCGM_ST_PAUSED));
        assert!(!is_prof_query_fatal(sys::DCGM_ST_IN_USE));
        assert!(is_prof_query_fatal(sys::DCGM_ST_CONNECTION_NOT_VALID));
        assert!(is_prof_query_fatal(sys::DCGM_ST_TIMEOUT));

        let mut mig = Box::new(sys::dcgmMigHierarchy_v2 {
            version: sys::dcgmMigHierarchy_version2,
            count: 999,
            ..sys::dcgmMigHierarchy_v2::default()
        });
        mig.entityList[0].entity.entityGroupId = sys::DCGM_FE_GPU;
        mig.entityList[0].entity.entityId = 0;
        mig.entityList[1].entity.entityGroupId = sys::DCGM_FE_GPU_I;
        mig.entityList[1].entity.entityId = 14;
        mig.entityList[1].parent.entityGroupId = sys::DCGM_FE_GPU;
        mig.entityList[1].parent.entityId = 0;
        mig.entityList[1].info.nvmlInstanceId = 3;
        mig.entityList[1].info.nvmlMigProfileId = 19;
        mig.entityList[1].info.nvmlProfileSlices = 2;
        mig.entityList[2].entity.entityGroupId = sys::DCGM_FE_GPU_CI;
        mig.entityList[2].entity.entityId = 31;

        let instances = extract_mig_instances(&mig);
        assert_eq!(
            instances,
            vec![MigInstanceInfo {
                parent_gpu: 0,
                entity_id: 14,
                nvml_instance_id: 3,
                profile_id: 19,
                profile_slices: 2,
            }]
        );
        assert!(!is_mig_query_fatal(sys::DCGM_ST_NOT_SUPPORTED));
        assert!(!is_mig_query_fatal(sys::DCGM_ST_NO_DATA));
        assert!(is_mig_query_fatal(sys::DCGM_ST_CONNECTION_NOT_VALID));
    }

    #[test]
    fn single_gpu_conversions_and_unsupported_profiling_fields_map_cleanly() {
        let (supported, core_batch, nvlink_err_batch, prof_batch) = a6000_fixture();
        let group_log = Arc::new(Mutex::new(GroupLog::default()));
        let gpu_groups_created = Arc::new(AtomicUsize::new(0));
        let session = FakeSession {
            gpus: Ok(vec![0]),
            supported_prof: Ok(supported),
            mig_instances: Ok(Vec::new()),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_batch)]),
                Ok(vec![Ok(nvlink_err_batch)]),
                Ok(vec![Ok(prof_batch)]),
            ]))),
            mig_group_plans: Mutex::new(None),
            gpu_group_log: Arc::clone(&group_log),
            gpu_groups_created: Arc::clone(&gpu_groups_created),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };

        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(session)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };
        let mut reader =
            DcgmReader::from_backend(Box::new(backend), Duration::ZERO, Instant::now()).unwrap();
        assert!(format!("{reader:?}").contains("DcgmReader"));
        assert_eq!(gpu_groups_created.load(Ordering::SeqCst), 1);
        {
            let log = group_log.lock().unwrap();
            assert_eq!(log.watched_field_sets[0], CORE_DEV_FIELDS);
            assert_eq!(log.watched_field_sets[1], NVLINK_ERROR_FIELDS);
            assert_eq!(log.watched_field_sets[2].len(), 11);
        }

        let (status, gpus) = reader.sample();
        assert_eq!(status, DcgmStatus::Connected);
        let g = &gpus[0];
        assert_eq!(g.name, "NVIDIA RTX A6000");
        assert_eq!(g.uuid, "GPU-a6000-0");
        assert_eq!(g.pci_bus_id, "00000000:01:00.0");
        assert!(!g.mig_enabled);
        assert_eq!(g.fb_total_bytes, Reading::Value(49_140 * (1_u64 << 20)));
        assert_eq!(g.fb_used_bytes, Reading::Value(12_288 * (1_u64 << 20)));
        assert_eq!(g.gpu_util, Reading::Value(0.85));
        assert_eq!(g.enc_util, Reading::Unsupported);
        assert_eq!(g.dec_util, Reading::Value(0.42));
        assert_eq!(g.clocks.sm_mhz, Reading::Value(1800));
        assert_eq!(g.clocks.sm_max_mhz, Reading::Value(2100));
        assert_eq!(g.clocks.mem_max_mhz, Reading::Value(8001));
        assert_eq!(g.clocks.event_reasons, Reading::Value(0x4));
        assert_eq!(g.gpu_temp_c, Reading::Value(68.0));
        assert_eq!(g.mem_temp_c, Reading::Value(72.5));
        assert_eq!(g.power_w, Reading::Value(245.5));
        assert_eq!(g.power_limit_w, Reading::Value(300.0));
        assert_eq!(g.health.xid_last, Reading::Blank);
        assert_eq!(g.health.ecc_sbe_total, Reading::Value(3));
        assert_eq!(g.health.ecc_dbe_total, Reading::Value(0));
        assert_eq!(g.health.retired_pages_pending, Reading::Value(true));
        assert_eq!(g.health.remapped_rows_uncorrectable, Reading::Value(1));
        assert_eq!(g.health.row_remap_failure, Reading::Value(false));
        assert_eq!(g.health.pcie_gen, Reading::Value(4));
        assert_eq!(g.health.pcie_width, Reading::Value(16));
        assert_eq!(g.health.pcie_replays, Reading::Value(7));

        assert_eq!(g.prof.gr_engine, Reading::Value(0.91));
        assert_eq!(g.prof.sm_active, Reading::Value(0.76));
        assert_eq!(g.prof.sm_occupancy, Reading::Value(0.45));
        assert_eq!(g.prof.tensor, Reading::Value(1.0));
        assert_eq!(g.prof.dram, Reading::Value(0.35));
        assert_eq!(g.prof.fp32, Reading::Value(0.25));
        assert_eq!(g.prof.fp16, Reading::Value(0.10));
        assert_eq!(g.prof.fp64, Reading::Unsupported);
        assert_eq!(g.prof.int, Reading::Unsupported);
        assert_eq!(g.prof.tensor_imma, Reading::Unsupported);
        assert_eq!(g.prof.tensor_hmma, Reading::Unsupported);
        assert_eq!(g.prof.tensor_dfma, Reading::Unsupported);
        assert_eq!(g.pcie_tx_bytes_per_s, Reading::Value(61_760_164.0));
        assert_eq!(g.pcie_rx_bytes_per_s, Reading::Value(41_761_635.5));
        assert!(g.links.is_empty());
        assert_eq!(g.nvlink_tx_bytes_per_s, Reading::Unsupported);
        assert_eq!(g.nvlink_rx_bytes_per_s, Reading::Unsupported);
    }

    #[test]
    fn set_profiling_releases_and_retakes_counters_on_same_gpu_group() {
        let (supported, core_batch, nvlink_err_batch, prof_batch) = a6000_fixture();
        let group_log = Arc::new(Mutex::new(GroupLog::default()));
        let gpu_groups_created = Arc::new(AtomicUsize::new(0));
        let session = FakeSession {
            gpus: Ok(vec![0]),
            supported_prof: Ok(supported),
            mig_instances: Ok(Vec::new()),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_batch)]),
                Ok(vec![Ok(nvlink_err_batch)]),
                Ok(vec![Ok(prof_batch.clone())]),
                Ok(vec![Ok(prof_batch)]),
            ]))),
            mig_group_plans: Mutex::new(None),
            gpu_group_log: Arc::clone(&group_log),
            gpu_groups_created: Arc::clone(&gpu_groups_created),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };
        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(session)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };

        let t0 = Instant::now();
        let mut reader =
            DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), t0).unwrap();
        reader.set_profiling(true).unwrap();

        reader.set_profiling(false).unwrap();
        {
            let log = group_log.lock().unwrap();
            assert!(!log.dropped_watches[0].load(Ordering::SeqCst));
            assert!(!log.dropped_watches[1].load(Ordering::SeqCst));
            assert!(log.dropped_watches[2].load(Ordering::SeqCst));
        }
        let (status, gpus) = reader.sample_at(t0 + Duration::from_secs(1));
        assert_eq!(status, DcgmStatus::ProfilingReleased);
        assert_eq!(gpus[0].prof, Profiling::default());
        assert_eq!(gpus[0].pcie_tx_bytes_per_s, Reading::Blank);
        assert_eq!(
            gpus[0].fb_total_bytes,
            Reading::Value(49_140 * (1_u64 << 20))
        );
        assert_eq!(gpus[0].nvlink_tx_bytes_per_s, Reading::Unsupported);

        reader.set_profiling(true).unwrap();
        assert_eq!(gpu_groups_created.load(Ordering::SeqCst), 1);
        let (status, gpus) = reader.sample_at(t0 + Duration::from_secs(2));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].prof.sm_active, Reading::Value(0.76));
    }

    #[test]
    fn multi_gpu_nvlink_and_mig_slices_populate_and_sort_by_gpu_id() {
        let supported: HashSet<u16> = ALL_PROFILING_FIELDS.into_iter().collect();
        let (core_batch, nvlink_err_batch, prof_batch) = h100_two_gpu_fixture();
        let mig_mem_batch = vec![
            gi_reading(101, FI_DEV_FB_TOTAL, Value::Int(10_240)),
            gi_reading(101, FI_DEV_FB_USED, Value::Int(4_096)),
        ];
        let mig_prof_batch = vec![gi_reading(101, FI_PROF_SM_ACTIVE, Value::Float(0.55))];

        let session = FakeSession {
            gpus: Ok(vec![2, 0]),
            supported_prof: Ok(supported),
            mig_instances: Ok(vec![MigInstanceInfo {
                parent_gpu: 0,
                entity_id: 101,
                nvml_instance_id: 2,
                profile_id: 19,
                profile_slices: 1,
            }]),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_batch)]),
                Ok(vec![Ok(nvlink_err_batch)]),
                Ok(vec![Ok(prof_batch)]),
            ]))),
            mig_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(mig_mem_batch)]),
                Ok(vec![Ok(mig_prof_batch)]),
            ]))),
            gpu_group_log: Arc::new(Mutex::new(GroupLog::default())),
            gpu_groups_created: Arc::new(AtomicUsize::new(0)),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };
        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(session)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };

        let t0 = Instant::now();
        let mut reader =
            DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), t0).unwrap();
        let (status, gpus) = reader.sample_at(t0);
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[1].index, 2);
        assert!(gpus[0].mig_enabled);
        assert_eq!(gpus[0].health.row_remap_failure, Reading::Value(true));
        assert_eq!(gpus[0].links.len(), 18);
        assert_eq!(gpus[0].links[11].replay_errors, Reading::Value(5));
        assert_eq!(
            gpus[0].links[0].tx_bytes_per_s,
            Reading::Value(6_000_000_000.0)
        );
        assert_eq!(
            gpus[0].nvlink_tx_bytes_per_s,
            Reading::Value(120_000_000_000.0)
        );
        assert_eq!(gpus[0].migs.len(), 1);
        assert_eq!(gpus[0].migs[0].gpu_instance, 2);
        assert_eq!(gpus[0].migs[0].profile, "1g");
        assert_eq!(
            gpus[0].migs[0].fb_total_bytes,
            Reading::Value(10_240 * (1_u64 << 20))
        );
        assert_eq!(gpus[0].migs[0].prof.sm_active, Reading::Value(0.55));
    }

    #[test]
    fn host_engine_loss_preserves_identities_and_retries_every_two_seconds() {
        let supported: HashSet<u16> = ALL_PROFILING_FIELDS.into_iter().collect();
        let (core_batch, nvlink_err_batch, prof_batch) = h100_two_gpu_fixture();

        let first_session_dropped = Arc::new(AtomicBool::new(false));
        let first_session = FakeSession {
            gpus: Ok(vec![2, 0]),
            supported_prof: Ok(supported.clone()),
            mig_instances: Ok(Vec::new()),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_batch.clone()), Err("connection lost".into())]),
                Ok(vec![Ok(nvlink_err_batch.clone())]),
                Ok(vec![Ok(prof_batch.clone())]),
            ]))),
            mig_group_plans: Mutex::new(None),
            gpu_group_log: Arc::new(Mutex::new(GroupLog::default())),
            gpu_groups_created: Arc::new(AtomicUsize::new(0)),
            session_dropped: Arc::clone(&first_session_dropped),
        };
        let second_session = FakeSession {
            gpus: Ok(vec![0, 2]),
            supported_prof: Ok(supported),
            mig_instances: Ok(vec![MigInstanceInfo {
                parent_gpu: 0,
                entity_id: 101,
                nvml_instance_id: 2,
                profile_id: 19,
                profile_slices: 0,
            }]),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_batch)]),
                Ok(vec![Ok(nvlink_err_batch)]),
                Ok(vec![Ok(prof_batch)]),
            ]))),
            mig_group_plans: Mutex::new(None),
            gpu_group_log: Arc::new(Mutex::new(GroupLog::default())),
            gpu_groups_created: Arc::new(AtomicUsize::new(0)),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };

        let connect_calls = Arc::new(AtomicUsize::new(0));
        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([
                Ok(first_session),
                Err(SourceError::HostEngineUnreachable),
                Ok(second_session),
            ])),
            connect_calls: Arc::clone(&connect_calls),
        };

        let t0 = Instant::now();
        let mut reader =
            DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), t0).unwrap();
        assert_eq!(reader.sample_at(t0).0, DcgmStatus::Connected);

        let t1 = t0 + Duration::from_secs(1);
        let (status, gpus) = reader.sample_at(t1);
        assert_eq!(status, DcgmStatus::Reconnecting);
        assert!(first_session_dropped.load(Ordering::SeqCst));
        assert_eq!(connect_calls.load(Ordering::SeqCst), 1);
        assert_eq!(gpus[0].uuid, "GPU-h100-0");
        assert_eq!(gpus[0].pci_bus_id, "0000:0f:00.0");
        assert!(gpus[0].mig_enabled);
        assert_eq!(gpus[0].prof.sm_active, Reading::Blank);
        assert_eq!(gpus[1].uuid, "GPU-h100-2");

        assert!(matches!(
            reader.set_profiling(false),
            Err(SourceError::HostEngineLost)
        ));
        assert_eq!(
            reader.sample_at(t1 + Duration::from_secs(1)).0,
            DcgmStatus::Reconnecting
        );
        assert_eq!(connect_calls.load(Ordering::SeqCst), 1);

        let t3 = t1 + Duration::from_secs(2);
        assert_eq!(reader.sample_at(t3).0, DcgmStatus::Reconnecting);
        assert_eq!(connect_calls.load(Ordering::SeqCst), 2);

        let t5 = t3 + Duration::from_secs(2);
        let (status, gpus) = reader.sample_at(t5);
        assert_eq!(connect_calls.load(Ordering::SeqCst), 3);
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[1].prof.sm_active, Reading::Value(0.82));
        assert_eq!(gpus[0].migs.len(), 1);
        assert_eq!(gpus[0].migs[0].profile, "");
        assert_eq!(gpus[0].migs[0].prof, Profiling::default());
    }

    #[test]
    fn startup_errors_and_profiling_paused_degradations_behave_cleanly() {
        let failing = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Err(SourceError::DcgmMissing)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };
        let t0 = Instant::now();
        assert!(matches!(
            DcgmReader::from_backend(Box::new(failing), Duration::from_secs(1), t0),
            Err(SourceError::DcgmMissing)
        ));

        let core_batch = vec![
            gpu_reading(0, FI_DEV_UUID, Value::Str("GPU-0".into())),
            gpu_reading(1, FI_DEV_UUID, Value::Str("GPU-1".into())),
        ];
        let mut nvlink_err_batch = Vec::new();
        for gpu in [0_u32, 1] {
            for &f in &NVLINK_ERROR_FIELDS {
                nvlink_err_batch.push(gpu_reading(gpu, f, Value::Unsupported));
            }
        }
        let prof_recovered = vec![
            gpu_reading(0, FI_PROF_SM_ACTIVE, Value::Float(0.4)),
            gpu_reading(1, FI_PROF_SM_ACTIVE, Value::Float(0.5)),
        ];

        let session = FakeSession {
            gpus: Ok(vec![0, 1]),
            supported_prof: Ok(HashSet::from([FI_PROF_SM_ACTIVE, FI_PROF_PIPE_FP16_ACTIVE])),
            mig_instances: Ok(Vec::new()),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_batch)]),
                Ok(vec![Ok(nvlink_err_batch)]),
                Err("in use (-34)".into()),
                Err("in use (-34)".into()),
                Ok(vec![Ok(prof_recovered)]),
            ]))),
            mig_group_plans: Mutex::new(None),
            gpu_group_log: Arc::new(Mutex::new(GroupLog::default())),
            gpu_groups_created: Arc::new(AtomicUsize::new(0)),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };
        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(session)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };

        let mut reader =
            DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), t0).unwrap();
        let (status, gpus) = reader.sample_at(t0);
        assert_eq!(status, DcgmStatus::ProfilingPaused);
        assert!(gpus[0].links.is_empty());
        assert_eq!(gpus[0].nvlink_tx_bytes_per_s, Reading::Unsupported);

        let (status, gpus) = reader.sample_at(t0 + Duration::from_secs(2));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].prof.sm_active, Reading::Value(0.4));
    }

    #[test]
    fn zero_gpus_multipass_fallback_and_negative_or_unsupported_values_degrade_safely() {
        let t0 = Instant::now();
        let empty_session = FakeSession {
            gpus: Ok(Vec::new()),
            supported_prof: Ok(HashSet::new()),
            mig_instances: Ok(Vec::new()),
            gpu_group_plans: Mutex::new(None),
            mig_group_plans: Mutex::new(None),
            gpu_group_log: Arc::new(Mutex::new(GroupLog::default())),
            gpu_groups_created: Arc::new(AtomicUsize::new(0)),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };
        let empty_backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(empty_session)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };
        let mut empty_reader =
            DcgmReader::from_backend(Box::new(empty_backend), Duration::from_secs(1), t0).unwrap();
        assert_eq!(
            empty_reader.sample_at(t0),
            (DcgmStatus::ProfilingPaused, Vec::new())
        );
        empty_reader.set_profiling(false).unwrap();
        assert_eq!(
            empty_reader.sample_at(t0),
            (DcgmStatus::ProfilingReleased, Vec::new())
        );
        empty_reader.set_profiling(true).unwrap();

        let core_tick1 = vec![
            gpu_reading(0, FI_DEV_NAME, Value::Str("  GPU-X  ".into())),
            gpu_reading(0, FI_DEV_SM_CLOCK, Value::Int(-5)),
            gpu_reading(0, FI_DEV_CLOCKS_EVENT_REASONS, Value::Int(-1)),
            gpu_reading(0, FI_DEV_GPU_TEMP, Value::Unsupported),
            gpu_reading(0, FI_DEV_POWER_USAGE, Value::Float(-1.0)),
            gpu_reading(0, FI_DEV_GPU_UTIL, Value::Float(50.0)),
            gpu_reading(0, FI_DEV_FB_TOTAL, Value::Unsupported),
            gpu_reading(0, FI_DEV_FB_USED, Value::Int(-10)),
            gpu_reading(0, FI_DEV_RETIRED_PENDING, Value::Unsupported),
            gpu_reading(0, FI_DEV_ROW_REMAP_FAILURE, Value::Unsupported),
            gpu_reading(0, FI_DEV_MIG_MODE, Value::Int(1)),
        ];
        let prof_tick1 = vec![
            gpu_reading(0, FI_PROF_SM_ACTIVE, Value::Int(1)),
            gpu_reading(0, FI_PROF_DRAM_ACTIVE, Value::Unsupported),
            gpu_reading(0, FI_PROF_PCIE_TX_BYTES, Value::Float(-5.0)),
            gpu_reading(0, FI_PROF_PCIE_RX_BYTES, Value::Unsupported),
        ];

        let session = FakeSession {
            gpus: Ok(vec![0]),
            supported_prof: Ok(HashSet::from([
                FI_PROF_SM_ACTIVE,
                FI_PROF_DRAM_ACTIVE,
                FI_PROF_PIPE_FP16_ACTIVE,
                FI_PROF_PCIE_TX_BYTES,
                FI_PROF_PCIE_RX_BYTES,
            ])),
            mig_instances: Ok(Vec::new()),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_tick1)]),
                Ok(vec![Ok(Vec::new())]),
                Err("multi-pass (-38)".into()),
                Ok(vec![Ok(prof_tick1)]),
                Err("busy".into()),
                Err("busy".into()),
            ]))),
            mig_group_plans: Mutex::new(None),
            gpu_group_log: Arc::new(Mutex::new(GroupLog::default())),
            gpu_groups_created: Arc::new(AtomicUsize::new(0)),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };
        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(session)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };

        let mut reader =
            DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), t0).unwrap();
        let (status, gpus) = reader.sample_at(t0);
        assert_eq!(status, DcgmStatus::Connected);
        let g = &gpus[0];
        assert_eq!(g.name, "GPU-X");
        assert!(g.mig_enabled);
        assert_eq!(g.clocks.sm_mhz, Reading::Blank);
        assert_eq!(g.clocks.event_reasons, Reading::Blank);
        assert_eq!(g.gpu_temp_c, Reading::Unsupported);
        assert_eq!(g.power_w, Reading::Blank);
        assert_eq!(g.gpu_util, Reading::Value(0.5));
        assert_eq!(g.fb_total_bytes, Reading::Unsupported);
        assert_eq!(g.fb_used_bytes, Reading::Blank);
        assert_eq!(g.health.retired_pages_pending, Reading::Unsupported);
        assert_eq!(g.health.row_remap_failure, Reading::Unsupported);
        assert_eq!(g.prof.sm_active, Reading::Value(1.0));
        assert_eq!(g.prof.dram, Reading::Unsupported);
        assert_eq!(g.pcie_tx_bytes_per_s, Reading::Blank);
        assert_eq!(g.pcie_rx_bytes_per_s, Reading::Unsupported);

        reader.set_profiling(false).unwrap();
        assert!(reader.set_profiling(true).is_err());
    }

    #[test]
    fn mig_watches_and_multi_gpu_nvlink_release_and_retake_profiling_cleanly() {
        let supported: HashSet<u16> = [
            FI_PROF_SM_ACTIVE,
            FI_PROF_NVLINK_TX_BYTES,
            NVLINK_LINK_FIELDS[0].tx_bytes,
        ]
        .into_iter()
        .collect();
        let (core_batch, nvlink_err_batch, prof_batch) = h100_two_gpu_fixture();
        let session = FakeSession {
            gpus: Ok(vec![0, 2]),
            supported_prof: Ok(supported),
            mig_instances: Ok(vec![MigInstanceInfo {
                parent_gpu: 0,
                entity_id: 101,
                nvml_instance_id: 2,
                profile_id: 19,
                profile_slices: 1,
            }]),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(core_batch)]),
                Ok(vec![Ok(nvlink_err_batch)]),
                Ok(vec![Ok(prof_batch.clone())]),
                Ok(vec![Ok(prof_batch)]),
            ]))),
            mig_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(Vec::new())]),
                Ok(vec![Ok(vec![gi_reading(
                    101,
                    FI_PROF_SM_ACTIVE,
                    Value::Float(0.3),
                )])]),
                Ok(vec![Ok(vec![gi_reading(
                    101,
                    FI_PROF_SM_ACTIVE,
                    Value::Float(0.4),
                )])]),
            ]))),
            gpu_group_log: Arc::new(Mutex::new(GroupLog::default())),
            gpu_groups_created: Arc::new(AtomicUsize::new(0)),
            session_dropped: Arc::new(AtomicBool::new(false)),
        };
        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(session)])),
            connect_calls: Arc::new(AtomicUsize::new(0)),
        };

        let t0 = Instant::now();
        let mut reader =
            DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), t0).unwrap();
        reader.set_profiling(false).unwrap();
        let (status, gpus) = reader.sample_at(t0);
        assert_eq!(status, DcgmStatus::ProfilingReleased);
        assert_eq!(gpus[0].links.len(), 18);
        assert_eq!(gpus[0].links[0].tx_bytes_per_s, Reading::Blank);
        assert_eq!(gpus[0].links[0].rx_bytes_per_s, Reading::Unsupported);
        assert_eq!(gpus[0].nvlink_tx_bytes_per_s, Reading::Blank);
        assert_eq!(gpus[0].nvlink_rx_bytes_per_s, Reading::Unsupported);
        assert_eq!(gpus[0].migs[0].prof, Profiling::default());

        reader.set_profiling(true).unwrap();
        let (status, gpus) = reader.sample_at(t0 + Duration::from_secs(1));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].migs[0].prof.sm_active, Reading::Value(0.4));
    }

    #[test]
    fn aggregate_nvlink_rates_are_independent_of_lane_support() {
        let tx = Value::Int(12_000_000_000);
        let rx = Value::Float(0.0);
        let by_key = HashMap::from([
            ((sys::DCGM_FE_GPU, 0, FI_PROF_NVLINK_TX_BYTES), &tx),
            ((sys::DCGM_FE_GPU, 0, FI_PROF_NVLINK_RX_BYTES), &rx),
        ]);
        let mut supported = HashSet::from([FI_PROF_NVLINK_TX_BYTES]);
        let (out, input, links) = build_nvlink_samples(0, 2, &by_key, &supported, true, true);
        assert!(links.is_empty());
        assert_eq!(out, Reading::Value(12_000_000_000.0));
        assert_eq!(input, Reading::Unsupported);
        supported.insert(FI_PROF_NVLINK_RX_BYTES);
        assert_eq!(
            build_nvlink_samples(0, 2, &by_key, &supported, true, true).1,
            Reading::Value(0.0)
        );
        assert_eq!(
            build_nvlink_samples(0, 2, &by_key, &supported, false, false).0,
            Reading::Blank
        );
    }

    fn mig_sm(id: u32, sm: f64) -> FieldReading {
        gi_reading(100 + id, FI_PROF_SM_ACTIVE, Value::Float(sm))
    }

    fn mig_watch_plans(id: u32) -> [WatchPlan; 2] {
        let mem = gi_reading(100 + id, FI_DEV_FB_USED, Value::Int(42));
        [
            Ok(vec![Ok(vec![mem])]),
            Ok(vec![Ok(vec![mig_sm(id, 0.55)])]),
        ]
    }

    fn mig_session(ids: &[u32], plans: impl Into<VecDeque<WatchPlan>>) -> FakeSession {
        let instances = ids
            .iter()
            .map(|&id| MigInstanceInfo {
                parent_gpu: 0,
                entity_id: 100 + id,
                nvml_instance_id: id,
                profile_id: 19,
                profile_slices: 1,
            })
            .collect();
        FakeSession {
            gpus: Ok(vec![0]),
            supported_prof: Ok(HashSet::from([FI_PROF_SM_ACTIVE])),
            mig_instances: Ok(instances),
            gpu_group_plans: Mutex::new(Some(VecDeque::from([
                Ok(vec![Ok(vec![
                    gpu_reading(0, FI_DEV_MIG_MODE, Value::Int(1)),
                    gpu_reading(0, FI_DEV_UUID, Value::Str("GPU-0".into())),
                ])]),
                Ok(vec![]),
                Ok(vec![Ok(vec![gpu_reading(
                    0,
                    FI_PROF_SM_ACTIVE,
                    Value::Blank,
                )])]),
            ]))),
            mig_group_plans: Mutex::new(Some(plans.into())),
            gpu_group_log: Arc::default(),
            gpu_groups_created: Arc::default(),
            session_dropped: Arc::default(),
        }
    }

    fn mig_reader(now: Instant, session: FakeSession) -> DcgmReader {
        let backend = FakeBackend {
            sessions: Mutex::new(VecDeque::from([Ok(session)])),
            connect_calls: Arc::default(),
        };
        DcgmReader::from_backend(Box::new(backend), Duration::from_secs(1), now).unwrap()
    }

    #[test]
    fn live_mig_slices_enable_peer_comparison_with_blank_parent_counters() {
        use crate::model::Model;
        use crate::snapshot::{GpuProcess, HostSample, ProcInfo, ProcessList, Snapshot};

        let now = Instant::now();
        let prof = Ok(vec![Ok(vec![
            mig_sm(1, 0.55),
            mig_sm(2, 0.55),
            mig_sm(3, 0.0),
        ])]);
        let mut reader = mig_reader(now, mig_session(&[1, 2, 3], [Ok(vec![]), prof]));
        let (dcgm, gpus) = reader.sample_at(now);
        assert_eq!(gpus[0].prof.sm_active, Reading::Blank);
        assert_eq!(gpus[0].migs[0].prof.sm_active, Reading::Value(0.55));
        assert_eq!(dcgm, DcgmStatus::Connected);

        let mut procs = vec![ProcInfo {
            pid: 100,
            comm: "torchrun".into(),
            ..ProcInfo::default()
        }];
        let mut processes = Vec::new();
        for id in 1..=3 {
            procs.push(ProcInfo {
                pid: 100 + id,
                ppid: 100,
                comm: "python".into(),
                local_rank: Some(id - 1),
                ..ProcInfo::default()
            });
            processes.push(GpuProcess {
                pid: 100 + id,
                gpu_uuid: "GPU-0".into(),
                gpu_instance: Some(id),
                ..GpuProcess::default()
            });
        }
        let mut model = Model::new();
        model.ingest(Snapshot {
            dcgm,
            gpus,
            processes: ProcessList::Listed(processes),
            host: HostSample {
                procs,
                ..HostSample::default()
            },
            ..Snapshot::default()
        });
        assert_eq!(model.jobs()[0].stragglers.len(), 1);
        assert_eq!(model.jobs()[0].stragglers[0].local_rank, Some(2));
    }

    #[test]
    fn mig_refresh_tracks_creation_replacement_and_removal_across_query_errors() {
        let now = Instant::now();
        let mut reader = mig_reader(now, mig_session(&[], []));
        let (_, first) = reader.sample_at(now);
        assert!(first[0].mig_enabled && first[0].migs.is_empty());

        // Change only the hierarchy backend, retaining all existing watches.
        let session = |id| mig_session(&[id], mig_watch_plans(id));
        reader.session.as_mut().unwrap().backend = Box::new(session(1));
        assert!(
            reader.sample_at(now + Duration::from_secs(1)).1[0]
                .migs
                .is_empty()
        );
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(2));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].migs[0].gpu_instance, 1);

        let mut failed = mig_session(&[], []);
        failed.mig_instances = Err("query failed".into());
        reader.session.as_mut().unwrap().backend = Box::new(failed);
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(4));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].migs[0].gpu_instance, 1);

        reader.session.as_mut().unwrap().backend = Box::new(session(2));
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(6));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].migs.len(), 1);
        assert_eq!(gpus[0].migs[0].gpu_instance, 2);

        reader.session.as_mut().unwrap().backend = Box::new(mig_session(&[], []));
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(8));
        assert_eq!(status, DcgmStatus::ProfilingPaused);
        assert!(gpus[0].migs.is_empty());
    }

    #[test]
    fn mig_retries_only_missing_watches_at_the_retry_interval() {
        let now = Instant::now();
        for fail_mem in [false, true] {
            let [mem, prof] = mig_watch_plans(1);
            let busy = Err("busy".into());
            let plans = if fail_mem {
                [busy, prof, mem]
            } else {
                [mem, busy, prof]
            };
            let mut reader = mig_reader(now, mig_session(&[1], plans));
            let (_, before) = reader.sample_at(now + Duration::from_secs(1));
            let slice = &before[0].migs[0];
            assert_eq!(slice.fb_used_bytes.value().is_none(), fail_mem);
            assert_eq!(slice.prof.sm_active.value().is_some(), fail_mem);

            let (status, after) = reader.sample_at(now + Duration::from_secs(2));
            assert_eq!(status, DcgmStatus::Connected);
            let slice = &after[0].migs[0];
            assert_eq!(slice.fb_used_bytes, Reading::Value(42 * MIB_BYTES));
            assert_eq!(slice.prof.sm_active, Reading::Value(0.55));
            let (_, later) = reader.sample_at(now + Duration::from_secs(300));
            assert_eq!(later[0].migs, after[0].migs);
        }
    }

    #[test]
    fn mig_watch_read_failure_is_retried_without_losing_working_fields() {
        let now = Instant::now();
        let [mem, prof] = mig_watch_plans(1);
        let lost = Ok(vec![Ok(vec![mig_sm(1, 0.75)]), Err("stale watch".into())]);
        let mut reader = mig_reader(now, mig_session(&[1], [mem, lost, prof]));
        assert_eq!(reader.sample_at(now).0, DcgmStatus::Connected);
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(1));
        assert_eq!(status, DcgmStatus::ProfilingPaused);
        assert_eq!(
            gpus[0].migs[0].fb_used_bytes,
            Reading::Value(42 * MIB_BYTES)
        );
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(2));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].migs[0].prof.sm_active, Reading::Value(0.55));
    }

    #[test]
    fn failed_mig_group_recovers_memory_while_profiling_is_released() {
        let now = Instant::now();
        let mut initial = mig_session(&[1], []);
        initial.mig_group_plans = Mutex::new(None);
        let mut reader = mig_reader(now, initial);
        reader.set_profiling(false).unwrap();
        reader.session.as_mut().unwrap().backend = Box::new(mig_session(&[1], mig_watch_plans(1)));
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(2));
        assert_eq!(status, DcgmStatus::ProfilingReleased);
        assert_eq!(
            gpus[0].migs[0].fb_used_bytes,
            Reading::Value(42 * MIB_BYTES)
        );
        assert_eq!(gpus[0].migs[0].prof.sm_active, Reading::Blank);
        let watches = reader
            .session
            .as_ref()
            .unwrap()
            .mig_watches
            .as_ref()
            .unwrap();
        assert!(watches.prof_watch.is_none());

        reader.set_profiling(true).unwrap();
        let (status, gpus) = reader.sample_at(now + Duration::from_secs(3));
        assert_eq!(status, DcgmStatus::Connected);
        assert_eq!(gpus[0].migs[0].prof.sm_active, Reading::Value(0.55));
    }

    #[test]
    fn mig_profiling_can_resume_when_the_parent_watch_fails() {
        let now = Instant::now();
        let [mem, prof] = mig_watch_plans(1);
        let mut session = mig_session(&[1], [mem, prof.clone(), prof]);
        session.gpu_group_plans = Mutex::new(Some(VecDeque::from([
            Ok(vec![]),
            Ok(vec![]),
            Err("parent unavailable".into()),
            Err("parent unavailable".into()),
        ])));
        let mut reader = mig_reader(now, session);
        assert_eq!(reader.sample_at(now).0, DcgmStatus::Connected);
        reader.set_profiling(false).unwrap();
        assert_eq!(reader.sample_at(now).0, DcgmStatus::ProfilingReleased);
        reader.set_profiling(true).unwrap();
        assert_eq!(reader.sample_at(now).0, DcgmStatus::Connected);
    }
}
