// src/source/dcgm/api.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Thin RAII wrappers around `libdcgm.so.4` handles and watches.

use std::collections::HashSet;
use std::ffi::{CStr, CString};
use std::mem::ManuallyDrop;
use std::os::raw::{c_char, c_int, c_uint};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread;
use std::time::{Duration, Instant};

use crate::source::SourceError;

use super::reader::{
    DcgmBackend, GroupHandle, MigInstanceInfo, SessionBackend, WatchHandle, extract_mig_instances,
    extract_supported_prof_fields, is_mig_query_fatal, is_prof_query_fatal,
};
use super::value::{FieldReading, decode};
use super::{CHECK_FIELDS, call_error, check_report, connect_error, sm_active_ready, sys};

const CONNECT_TIMEOUT_MS: c_uint = 5_000;
const CHECK_WATCH_EVERY: Duration = Duration::from_secs(1);
const CHECK_KEEP_AGE: Duration = Duration::from_secs(30);
const CHECK_POLL: Duration = Duration::from_millis(200);
const CHECK_WAIT_LIMIT: Duration = Duration::from_secs(5);

static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);
static LIBRARY: Mutex<Weak<LibraryInner>> = Mutex::new(Weak::new());

fn next_group_name() -> Result<CString, SourceError> {
    let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
    CString::new(format!("smtop-{}-{seq}", std::process::id()))
        .map_err(|e| SourceError::Other(e.to_string()))
}

fn error_text(raw: &sys::DcgmLib, code: sys::dcgmReturn_t) -> String {
    // SAFETY: `errorString` is a pure table lookup in `libdcgm` returning either null
    // or a static NUL-terminated string describing `code`.
    let ptr = unsafe { raw.errorString(code) };
    if ptr.is_null() {
        "unknown error".to_owned()
    } else {
        // SAFETY: `ptr` is non-null and points to a static NUL-terminated C string
        // inside `libdcgm`, valid for as long as `raw` remains loaded.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .map(|&c| c.cast_unsigned())
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

struct LibraryInner {
    raw: sys::DcgmLib,
}

impl Drop for LibraryInner {
    fn drop(&mut self) {
        // SAFETY: `LibraryInner` is constructed only after `dcgmInit` succeeds, and is
        // dropped while holding `LIBRARY` after every `Connection` has disconnected.
        let _ = unsafe { self.raw.dcgmShutdown() };
    }
}

/// Shared handle to `libdcgm.so.4` initialized with `dcgmInit`, shut down on last drop.
pub(crate) struct Library {
    inner: ManuallyDrop<Arc<LibraryInner>>,
}

impl Library {
    /// Loads (or reuses the active process-wide) `libdcgm.so.4` and initializes `DCGM` client state.
    pub(crate) fn load() -> Result<Arc<Self>, SourceError> {
        let mut slot = LIBRARY.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = slot.upgrade() {
            return Ok(Arc::new(Self {
                inner: ManuallyDrop::new(existing),
            }));
        }
        // SAFETY: Loading `libdcgm.so.4` runs its dynamic-linker initializer and resolves
        // every allowlisted DCGM C API symbol into `DcgmLib`.
        let raw =
            unsafe { sys::DcgmLib::new("libdcgm.so.4") }.map_err(|_| SourceError::DcgmMissing)?;
        // SAFETY: `raw` is a loaded `libdcgm.so.4` with all symbols resolved; `dcgmInit`
        // takes no pointers and initializes process-wide DCGM client state under `LIBRARY`.
        let code = unsafe { raw.dcgmInit() };
        if code != sys::DCGM_ST_OK {
            return Err(call_error("dcgmInit", code, &error_text(&raw, code)));
        }
        let inner = Arc::new(LibraryInner { raw });
        *slot = Arc::downgrade(&inner);
        Ok(Arc::new(Self {
            inner: ManuallyDrop::new(inner),
        }))
    }

    fn raw(&self) -> &sys::DcgmLib {
        &self.inner.raw
    }

    /// Returns the raw `key:value;` build string of the loaded `libdcgm.so.4`.
    pub(crate) fn version(&self) -> Result<String, SourceError> {
        let mut info = sys::dcgmVersionInfo_v2 {
            version: sys::dcgmVersionInfo_version2,
            ..sys::dcgmVersionInfo_v2::default()
        };
        // SAFETY: `info` is valid for writes for the duration of the call and carries
        // `info.version = dcgmVersionInfo_version2`.
        let code = unsafe { self.raw().dcgmVersionInfo(&raw mut info) };
        if code != sys::DCGM_ST_OK {
            return Err(self.err("dcgmVersionInfo", code));
        }
        Ok(c_buf_to_string(&info.rawBuildInfoString))
    }

    fn err(&self, call: &str, code: sys::dcgmReturn_t) -> SourceError {
        call_error(call, code, &error_text(self.raw(), code))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        let _guard = LIBRARY.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: `self.inner` is initialized in `Library::load` and dropped once here while
        // holding `LIBRARY`, preventing `dcgmShutdown` from racing a concurrent `Library::load`.
        unsafe { ManuallyDrop::drop(&mut self.inner) };
    }
}

/// An active connection to the local `DCGM` host engine, disconnected on drop.
pub(crate) struct Connection {
    lib: Arc<Library>,
    handle: sys::dcgmHandle_t,
}

impl Connection {
    /// Connects to `127.0.0.1` with `persistAfterDisconnect = 0` and a 5 s timeout.
    pub(crate) fn connect(lib: &Arc<Library>) -> Result<Arc<Self>, SourceError> {
        let mut params = sys::dcgmConnectV2Params_v2 {
            version: sys::dcgmConnectV2Params_version2,
            persistAfterDisconnect: 0,
            timeoutMs: CONNECT_TIMEOUT_MS,
            addressIsUnixSocket: 0,
        };
        let mut handle: sys::dcgmHandle_t = 0;
        // SAFETY: `c"127.0.0.1"` is a valid NUL-terminated C string, `params` is valid for
        // the call with `params.version = dcgmConnectV2Params_version2`, and `handle` is
        // valid for writes.
        let code = unsafe {
            lib.raw()
                .dcgmConnect_v2(c"127.0.0.1".as_ptr(), &raw mut params, &raw mut handle)
        };
        if code != sys::DCGM_ST_OK {
            return Err(connect_error(code, &error_text(lib.raw(), code)));
        }
        Ok(Arc::new(Self {
            lib: Arc::clone(lib),
            handle,
        }))
    }

    /// Returns the raw `key:value;` build string of the connected host engine.
    pub(crate) fn engine_version(&self) -> Result<String, SourceError> {
        let mut info = sys::dcgmVersionInfo_v2 {
            version: sys::dcgmVersionInfo_version2,
            ..sys::dcgmVersionInfo_v2::default()
        };
        // SAFETY: `self.handle` is a live connection handle, and `info` is valid for writes
        // for the duration of the call with `info.version = dcgmVersionInfo_version2`.
        let code = unsafe {
            self.lib
                .raw()
                .dcgmHostengineVersionInfo(self.handle, &raw mut info)
        };
        if code != sys::DCGM_ST_OK {
            return Err(self.lib.err("dcgmHostengineVersionInfo", code));
        }
        Ok(c_buf_to_string(&info.rawBuildInfoString))
    }

    /// Lists all `DCGM`-supported `GPU` IDs on the connected host engine.
    pub(crate) fn gpu_ids(&self) -> Result<Vec<u32>, SourceError> {
        let mut ids = [0_u32; sys::DCGM_MAX_NUM_DEVICES as usize];
        let mut count: c_int = 0;
        // SAFETY: `self.handle` is a live connection handle, `ids` has capacity
        // `DCGM_MAX_NUM_DEVICES` as required by the C prototype, and `count` is valid for writes.
        let code = unsafe {
            self.lib
                .raw()
                .dcgmGetAllSupportedDevices(self.handle, ids.as_mut_ptr(), &raw mut count)
        };
        if code != sys::DCGM_ST_OK {
            return Err(self.lib.err("dcgmGetAllSupportedDevices", code));
        }
        let n = usize::try_from(count).unwrap_or(0).min(ids.len());
        Ok(ids[..n].to_vec())
    }

    /// Queries `dcgmProfGetSupportedMetricGroups` across `gpus` and returns the union of
    /// supported `DCGM_FI_PROF_*` field IDs.
    pub(crate) fn supported_prof_fields(&self, gpus: &[u32]) -> Result<HashSet<u16>, SourceError> {
        let mut supported = HashSet::new();
        for &gpu in gpus {
            let mut groups = sys::dcgmProfGetMetricGroups_v3 {
                version: sys::dcgmProfGetMetricGroups_version3,
                gpuId: gpu,
                ..sys::dcgmProfGetMetricGroups_v3::default()
            };
            // SAFETY: `self.handle` is a live connection handle, and `groups` is valid for
            // reads and writes with `groups.version = dcgmProfGetMetricGroups_version3`.
            let code = unsafe {
                self.lib
                    .raw()
                    .dcgmProfGetSupportedMetricGroups(self.handle, &raw mut groups)
            };
            if code == sys::DCGM_ST_OK {
                supported.extend(extract_supported_prof_fields(&groups));
            } else if is_prof_query_fatal(code) {
                return Err(self.lib.err("dcgmProfGetSupportedMetricGroups", code));
            }
        }
        Ok(supported)
    }

    /// Queries `dcgmGetGpuInstanceHierarchy` and extracts active `DCGM_FE_GPU_I` instances.
    pub(crate) fn mig_gpu_instances(&self) -> Result<Vec<MigInstanceInfo>, SourceError> {
        let mut hierarchy = Box::new(sys::dcgmMigHierarchy_v2 {
            version: sys::dcgmMigHierarchy_version2,
            ..sys::dcgmMigHierarchy_v2::default()
        });
        // SAFETY: `self.handle` is a live connection handle, and `*hierarchy` is heap-allocated
        // and valid for reads and writes with `version = dcgmMigHierarchy_version2`.
        let code = unsafe {
            self.lib
                .raw()
                .dcgmGetGpuInstanceHierarchy(self.handle, &raw mut *hierarchy)
        };
        if code == sys::DCGM_ST_OK {
            Ok(extract_mig_instances(&hierarchy))
        } else if is_mig_query_fatal(code) {
            Err(self.lib.err("dcgmGetGpuInstanceHierarchy", code))
        } else {
            Ok(Vec::new())
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: `self.handle` came from a successful `dcgmConnect_v2`, and every
        // `EntityGroup` holds an `Arc<Connection>` so groups are destroyed before disconnect.
        let _ = unsafe { self.lib.raw().dcgmDisconnect(self.handle) };
    }
}

/// A named `DCGM` entity group, destroyed on drop.
pub(crate) struct EntityGroup {
    conn: Arc<Connection>,
    id: sys::dcgmGpuGrp_t,
    entities: Vec<sys::dcgmGroupEntityPair_t>,
}

impl EntityGroup {
    /// Creates an empty group named `smtop-<pid>-<seq>` and adds physical `gpus`, destroying
    /// the group if adding any `GPU` fails.
    pub(crate) fn new(conn: &Arc<Connection>, gpus: &[u32]) -> Result<Arc<Self>, SourceError> {
        let name = next_group_name()?;
        let mut id: sys::dcgmGpuGrp_t = 0;
        // SAFETY: `conn.handle` is a live connection handle, `name` is a valid NUL-terminated
        // C string, and `id` is valid for writes for the duration of the call.
        let code = unsafe {
            conn.lib.raw().dcgmGroupCreate(
                conn.handle,
                sys::DCGM_GROUP_EMPTY,
                name.as_ptr(),
                &raw mut id,
            )
        };
        if code != sys::DCGM_ST_OK {
            return Err(conn.lib.err("dcgmGroupCreate", code));
        }
        let entities = gpus
            .iter()
            .map(|&gpu| sys::dcgmGroupEntityPair_t {
                entityGroupId: sys::DCGM_FE_GPU,
                entityId: gpu,
            })
            .collect();
        // Construct `Self` immediately so `Drop` destroys `id` if adding any GPU fails.
        let group = Self {
            conn: Arc::clone(conn),
            id,
            entities,
        };
        for &gpu in gpus {
            // SAFETY: `group.conn.handle` and `group.id` are live handles created above.
            let add = unsafe {
                group
                    .conn
                    .lib
                    .raw()
                    .dcgmGroupAddDevice(group.conn.handle, group.id, gpu)
            };
            if add != sys::DCGM_ST_OK {
                return Err(group.conn.lib.err("dcgmGroupAddDevice", add));
            }
        }
        Ok(Arc::new(group))
    }

    /// Creates a group targeting `MIG` `GPU` instances (`DCGM_GROUP_DEFAULT_INSTANCES`) and
    /// reads values for `instance_entity_ids` (`DCGM_FE_GPU_I`).
    pub(crate) fn gpu_instances(
        conn: &Arc<Connection>,
        instance_entity_ids: &[u32],
    ) -> Result<Arc<Self>, SourceError> {
        let name = next_group_name()?;
        let mut id: sys::dcgmGpuGrp_t = 0;
        // SAFETY: `conn.handle` is a live connection handle, `name` is a valid NUL-terminated
        // C string, and `id` is valid for writes for the duration of the call.
        let code = unsafe {
            conn.lib.raw().dcgmGroupCreate(
                conn.handle,
                sys::DCGM_GROUP_DEFAULT_INSTANCES,
                name.as_ptr(),
                &raw mut id,
            )
        };
        if code != sys::DCGM_ST_OK {
            return Err(conn.lib.err("dcgmGroupCreate", code));
        }
        let entities = instance_entity_ids
            .iter()
            .map(|&entity_id| sys::dcgmGroupEntityPair_t {
                entityGroupId: sys::DCGM_FE_GPU_I,
                entityId: entity_id,
            })
            .collect();
        Ok(Arc::new(Self {
            conn: Arc::clone(conn),
            id,
            entities,
        }))
    }
}

impl Drop for EntityGroup {
    fn drop(&mut self) {
        // SAFETY: `self.conn.handle` and `self.id` are live handles, and every `Watch`
        // holds an `Arc<EntityGroup>` so watches unwatch before this group is destroyed.
        let _ = unsafe {
            self.conn
                .lib
                .raw()
                .dcgmGroupDestroy(self.conn.handle, self.id)
        };
    }
}

/// An active `DCGM` field group and watch on an [`EntityGroup`], unwatched and destroyed on drop.
pub(crate) struct Watch {
    group: Arc<EntityGroup>,
    field_group: sys::dcgmFieldGrp_t,
    fields: Vec<u16>,
}

impl Watch {
    /// Creates a field group for `fields`, starts watching it on `group`, and triggers
    /// an initial update cycle, cleaning up partial state if a step fails.
    pub(crate) fn new(
        group: &Arc<EntityGroup>,
        fields: &[u16],
        every: Duration,
        keep: Duration,
    ) -> Result<Self, SourceError> {
        let conn = &group.conn;
        let name = next_group_name()?;
        let num_fields = c_int::try_from(fields.len())
            .map_err(|_| SourceError::Other("too many DCGM fields".to_owned()))?;
        let mut field_group: sys::dcgmFieldGrp_t = 0;
        // SAFETY: `conn.handle` is a live connection handle, `fields` points to `num_fields`
        // `u16` field IDs valid for reads during the call, `name` is a NUL-terminated C string,
        // and `field_group` is valid for writes.
        let code = unsafe {
            conn.lib.raw().dcgmFieldGroupCreate(
                conn.handle,
                num_fields,
                fields.as_ptr(),
                name.as_ptr(),
                &raw mut field_group,
            )
        };
        if code != sys::DCGM_ST_OK {
            return Err(conn.lib.err("dcgmFieldGroupCreate", code));
        }

        let freq_usec = i64::try_from(every.as_micros()).unwrap_or(i64::MAX);
        // SAFETY: `conn.handle`, `group.id` and `field_group` are live handles on `conn`.
        let watch_code = unsafe {
            conn.lib.raw().dcgmWatchFields(
                conn.handle,
                group.id,
                field_group,
                freq_usec,
                keep.as_secs_f64(),
                0,
            )
        };
        if watch_code != sys::DCGM_ST_OK {
            // SAFETY: `field_group` was created above and `dcgmWatchFields` failed, so
            // destroying the field group leaves nothing behind in the host engine.
            let _ = unsafe {
                conn.lib
                    .raw()
                    .dcgmFieldGroupDestroy(conn.handle, field_group)
            };
            return Err(conn.lib.err("dcgmWatchFields", watch_code));
        }

        // Construct `Self` immediately so `Drop` unwatches and destroys `field_group`
        // if `dcgmUpdateAllFields` fails.
        let watch = Self {
            group: Arc::clone(group),
            field_group,
            fields: fields.to_vec(),
        };
        // SAFETY: `conn.handle` is a live connection handle; `1` waits for the update cycle.
        let update_code = unsafe { conn.lib.raw().dcgmUpdateAllFields(conn.handle, 1) };
        if update_code != sys::DCGM_ST_OK {
            return Err(conn.lib.err("dcgmUpdateAllFields", update_code));
        }
        Ok(watch)
    }

    /// Reads and decodes the latest cached values for every `(entity, field)` in this watch.
    pub(crate) fn latest(&self) -> Result<Vec<FieldReading>, SourceError> {
        if self.group.entities.is_empty() || self.fields.is_empty() {
            return Ok(Vec::new());
        }
        let mut entities = self.group.entities.clone();
        let mut fields = self.fields.clone();
        let total = entities.len().saturating_mul(fields.len());
        let blank_record = sys::dcgmFieldValue_v2 {
            version: sys::dcgmFieldValue_version2,
            ..sys::dcgmFieldValue_v2::default()
        };
        let mut values = vec![blank_record; total];
        let entity_count = c_uint::try_from(entities.len())
            .map_err(|_| SourceError::Other("too many DCGM entities".to_owned()))?;
        let field_count = c_uint::try_from(fields.len())
            .map_err(|_| SourceError::Other("too many DCGM fields".to_owned()))?;
        let conn = &self.group.conn;
        // SAFETY: `conn.handle` is a live connection handle, `entities` holds `entity_count`
        // initialized `dcgmGroupEntityPair_t` elements, `fields` holds `field_count` field IDs,
        // and `values` holds `entity_count * field_count` records each initialized with
        // `version = dcgmFieldValue_version2`.
        let code = unsafe {
            conn.lib.raw().dcgmEntitiesGetLatestValues(
                conn.handle,
                entities.as_mut_ptr(),
                entity_count,
                fields.as_mut_ptr(),
                field_count,
                0,
                values.as_mut_ptr(),
            )
        };
        if code != sys::DCGM_ST_OK {
            return Err(conn.lib.err("dcgmEntitiesGetLatestValues", code));
        }
        Ok(values.iter().map(decode).collect())
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let conn = &self.group.conn;
        // SAFETY: `conn.handle`, `self.group.id` and `self.field_group` are live handles
        // on `conn`, and `self.group` keeps both the entity group and connection alive.
        unsafe {
            let _ = conn
                .lib
                .raw()
                .dcgmUnwatchFields(conn.handle, self.group.id, self.field_group);
            let _ = conn
                .lib
                .raw()
                .dcgmFieldGroupDestroy(conn.handle, self.field_group);
        }
    }
}

impl WatchHandle for Watch {
    fn latest(&self) -> Result<Vec<FieldReading>, SourceError> {
        Self::latest(self)
    }
}

impl GroupHandle for Arc<EntityGroup> {
    fn watch(
        &self,
        fields: &[u16],
        every: Duration,
        keep: Duration,
    ) -> Result<Box<dyn WatchHandle>, SourceError> {
        Watch::new(self, fields, every, keep).map(|w| Box::new(w) as Box<dyn WatchHandle>)
    }
}

impl SessionBackend for Arc<Connection> {
    fn gpu_ids(&self) -> Result<Vec<u32>, SourceError> {
        Connection::gpu_ids(self)
    }

    fn supported_prof_fields(&self, gpus: &[u32]) -> Result<HashSet<u16>, SourceError> {
        Connection::supported_prof_fields(self, gpus)
    }

    fn mig_gpu_instances(&self) -> Result<Vec<MigInstanceInfo>, SourceError> {
        Connection::mig_gpu_instances(self)
    }

    fn create_gpu_group(&self, gpus: &[u32]) -> Result<Box<dyn GroupHandle>, SourceError> {
        EntityGroup::new(self, gpus).map(|g| Box::new(g) as Box<dyn GroupHandle>)
    }

    fn create_mig_group(
        &self,
        instance_entity_ids: &[u32],
    ) -> Result<Box<dyn GroupHandle>, SourceError> {
        EntityGroup::gpu_instances(self, instance_entity_ids)
            .map(|g| Box::new(g) as Box<dyn GroupHandle>)
    }
}

/// Production `DCGM` backend retaining one loaded `Arc<Library>` across reconnects.
pub(crate) struct RealDcgmBackend {
    lib: Arc<Library>,
}

impl RealDcgmBackend {
    pub(crate) fn load() -> Result<Self, SourceError> {
        Ok(Self {
            lib: Library::load()?,
        })
    }
}

impl DcgmBackend for RealDcgmBackend {
    fn connect(&self) -> Result<Box<dyn SessionBackend>, SourceError> {
        Connection::connect(&self.lib).map(|c| Box::new(c) as Box<dyn SessionBackend>)
    }
}

/// Runs the end-to-end bindings diagnostic used by `smtop doctor`.
pub(crate) fn check() -> Result<String, String> {
    check_inner().map_err(|e| e.to_string())
}

fn check_inner() -> Result<String, SourceError> {
    let lib = Library::load()?;
    let lib_ver = lib.version()?;
    let conn = Connection::connect(&lib)?;
    let engine_ver = conn.engine_version()?;
    let gpus = conn.gpu_ids()?;
    if gpus.is_empty() {
        return Ok(check_report(&lib_ver, &engine_ver, &[], &[]));
    }
    let group = EntityGroup::new(&conn, &gpus)?;
    let watch = Watch::new(&group, &CHECK_FIELDS, CHECK_WATCH_EVERY, CHECK_KEEP_AGE)?;
    let deadline = Instant::now() + CHECK_WAIT_LIMIT;
    let readings = loop {
        let readings = watch.latest()?;
        if sm_active_ready(&readings) || Instant::now() >= deadline {
            break readings;
        }
        thread::sleep(CHECK_POLL);
    };
    Ok(check_report(&lib_ver, &engine_ver, &gpus, &readings))
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::process::Command;

    use super::*;

    #[test]
    #[ignore = "needs a DCGM host engine"]
    fn live_check_cleans_up() {
        let _serial = crate::source::dcgm::test_support::LIVE_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let lib1 = Library::load().expect("first Library::load should succeed");
        let lib2 = Library::load().expect("second Library::load should share inner library");
        assert!(Arc::ptr_eq(&*lib1.inner, &*lib2.inner));

        let conn = Connection::connect(&lib1).expect("Connection::connect should succeed");
        let gpus = conn.gpu_ids().expect("gpu_ids should succeed");
        assert!(!gpus.is_empty());
        let prof = conn
            .supported_prof_fields(&gpus)
            .expect("supported_prof_fields should succeed");
        assert!(prof.contains(&crate::source::dcgm::fields::FI_PROF_SM_ACTIVE));
        let _migs = conn
            .mig_gpu_instances()
            .expect("mig_gpu_instances should succeed");
        drop(conn);
        drop(lib2);
        drop(lib1);

        let report = check().expect("live DCGM check should succeed");
        assert!(report.contains("GPU 0:"), "{report}");
        assert!(!report.contains("sm_active blank"), "{report}");

        let out = Command::new("dcgmi")
            .args(["group", "-l"])
            .output()
            .expect("dcgmi group -l should run");
        assert!(out.status.success(), "{out:?}");
        let listing = String::from_utf8_lossy(&out.stdout);
        let prefix = format!("smtop-{}", std::process::id());
        assert!(!listing.contains(&prefix), "{listing}");
    }
}
