// src/source/dcgm/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! DCGM FFI bindings and watches.

// DCGM is a C library loaded at runtime and reached through FFI.
#![allow(unsafe_code)]

use std::collections::HashMap;
use std::path::Path;

use crate::source::SourceError;

#[cfg_attr(coverage_nightly, coverage(off))]
mod api;
mod fields;
mod reader;
#[cfg_attr(coverage_nightly, coverage(off))]
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::undocumented_unsafe_blocks,
    clippy::unreadable_literal
)]
mod sys;
mod value;

pub(crate) use api::check;
use fields::{FI_DEV_GPU_UTIL, FI_DEV_NAME, FI_PROF_SM_ACTIVE};
pub use reader::DcgmReader;
use value::{FieldReading, Value};

/// Fields watched by [`check`] to verify device metadata, utilization and profiling.
pub(crate) const CHECK_FIELDS: [u16; 3] = [FI_DEV_NAME, FI_DEV_GPU_UTIL, FI_PROF_SM_ACTIVE];

/// Kernel/device paths indicating an `NVIDIA` driver is present on the host or container.
const NVIDIA_DRIVER_PATHS: [&str; 3] = [
    "/proc/driver/nvidia",
    "/dev/nvidiactl",
    "/sys/module/nvidia",
];

/// Returns whether any candidate `NVIDIA` driver path exists.
pub(crate) fn any_driver_path_exists(paths: &[&Path]) -> bool {
    paths.iter().any(|p| p.exists())
}

/// Maps a `dcgmConnect_v2` return code and its error string to [`SourceError`].
pub(crate) fn connect_error(code: i32, text: &str) -> SourceError {
    let refs = NVIDIA_DRIVER_PATHS.map(Path::new);
    connect_error_for_host(code, text, any_driver_path_exists(&refs))
}

/// Maps a `dcgmConnect_v2` return code to [`SourceError`] given whether the host has an
/// `NVIDIA` driver present.
pub(crate) fn connect_error_for_host(
    code: i32,
    text: &str,
    has_nvidia_driver: bool,
) -> SourceError {
    match code {
        sys::DCGM_ST_CONNECTION_NOT_VALID | sys::DCGM_ST_TIMEOUT => {
            if has_nvidia_driver {
                SourceError::HostEngineUnreachable
            } else {
                SourceError::Other(
                    "No NVIDIA driver or GPUs found on this host. \
                     Run smtop on a GPU node, or pass --demo."
                        .to_owned(),
                )
            }
        }
        sys::DCGM_ST_VER_MISMATCH => SourceError::Other(
            "The DCGM host engine does not accept smtop's DCGM 4.5 API version. \
             Please report this with the output of smtop doctor."
                .to_owned(),
        ),
        _ => SourceError::Other(format!("DCGM connect failed: {text} ({code})")),
    }
}

/// Formats any other failing DCGM C call with its function name, text and code.
pub(crate) fn call_error(call: &str, code: i32, text: &str) -> SourceError {
    SourceError::Other(format!("DCGM {call} failed: {text} ({code})"))
}

/// Extracts the `version` value from DCGM's `key:value;` build string.
pub(crate) fn build_version(raw: &str) -> Option<&str> {
    raw.split(';')
        .find_map(|pair| pair.strip_prefix("version:"))
        .filter(|v| !v.is_empty())
}

/// Returns whether at least one `DCGM_FI_PROF_SM_ACTIVE` reading exists and none is [`Value::Blank`].
pub(crate) fn sm_active_ready(readings: &[FieldReading]) -> bool {
    let mut saw_any = false;
    for r in readings {
        if r.field == FI_PROF_SM_ACTIVE {
            if r.value == Value::Blank {
                return false;
            }
            saw_any = true;
        }
    }
    saw_any
}

/// Formats the `smtop doctor` summary of the loaded library, host engine and per-GPU readings.
pub(crate) fn check_report(
    lib: &str,
    engine: &str,
    gpus: &[u32],
    readings: &[FieldReading],
) -> String {
    let lib_ver = build_version(lib).unwrap_or("unknown");
    let engine_ver = build_version(engine).unwrap_or("unknown");
    let mut ids = gpus.to_vec();
    ids.sort_unstable();

    let by_key: HashMap<(u32, u16), &Value> = readings
        .iter()
        .map(|r| ((r.gpu, r.field), &r.value))
        .collect();

    let mut lines = Vec::with_capacity(ids.len() + 1);
    lines.push(format!(
        "smtop's DCGM 4.5.2 bindings: libdcgm {lib_ver}, host engine {engine_ver}; {} GPUs",
        ids.len()
    ));
    for gpu in ids {
        let show = |field: u16| {
            by_key
                .get(&(gpu, field))
                .map_or_else(|| "missing".to_owned(), ToString::to_string)
        };
        lines.push(format!(
            "GPU {gpu}: {}, gpu_util {}, sm_active {}",
            show(FI_DEV_NAME),
            show(FI_DEV_GPU_UTIL),
            show(FI_PROF_SM_ACTIVE)
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
#[allow(dead_code)]
pub(crate) mod test_support {
    use std::collections::{HashSet, VecDeque};
    use std::sync::Mutex;
    use std::time::Duration;

    use crate::source::SourceError;

    use super::reader::{DcgmBackend, GroupHandle, MigInstanceInfo, SessionBackend, WatchHandle};
    use super::sys;
    use super::value::{FieldReading, Value};

    /// Serializes `#[ignore]` live `DCGM` tests that inspect process-wide `dcgmi group -l` state.
    pub(crate) static LIVE_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn fe_gpu_str(gpu: u32, field: u16, s: &str) -> FieldReading {
        FieldReading {
            entity_group: sys::DCGM_FE_GPU,
            gpu,
            field,
            value: Value::Str(s.to_owned()),
        }
    }

    pub(crate) fn fe_gpu_int(gpu: u32, field: u16, v: i64) -> FieldReading {
        FieldReading {
            entity_group: sys::DCGM_FE_GPU,
            gpu,
            field,
            value: Value::Int(v),
        }
    }

    pub(crate) fn fe_gpu_float(gpu: u32, field: u16, v: f64) -> FieldReading {
        FieldReading {
            entity_group: sys::DCGM_FE_GPU,
            gpu,
            field,
            value: Value::Float(v),
        }
    }

    pub(crate) type BatchQueue = VecDeque<Result<Vec<FieldReading>, String>>;

    pub(crate) struct FakeSessionConfig {
        pub gpus: Vec<u32>,
        pub supported_prof: HashSet<u16>,
        pub core_batches: BatchQueue,
        pub prof_batches: BatchQueue,
    }

    struct SimpleWatch(Mutex<BatchQueue>);

    impl WatchHandle for SimpleWatch {
        fn latest(&self) -> Result<Vec<FieldReading>, SourceError> {
            let mut q = self.0.lock().unwrap();
            match q.pop_front() {
                Some(Ok(v)) => {
                    if q.is_empty() {
                        q.push_back(Ok(v.clone()));
                    }
                    Ok(v)
                }
                Some(Err(e)) => Err(SourceError::Other(e)),
                None => Ok(Vec::new()),
            }
        }
    }

    struct SimpleGroup {
        core_batches: Mutex<Option<BatchQueue>>,
        prof_batches: Mutex<BatchQueue>,
    }

    impl GroupHandle for SimpleGroup {
        fn watch(
            &self,
            fields: &[u16],
            _every: Duration,
            _keep: Duration,
        ) -> Result<Box<dyn WatchHandle>, SourceError> {
            if fields.first().copied().unwrap_or(0) >= 1000 {
                let q = self.prof_batches.lock().unwrap().clone();
                Ok(Box::new(SimpleWatch(Mutex::new(q))))
            } else if let Some(core) = self.core_batches.lock().unwrap().take() {
                Ok(Box::new(SimpleWatch(Mutex::new(core))))
            } else {
                Ok(Box::new(SimpleWatch(Mutex::new(VecDeque::new()))))
            }
        }
    }

    struct SimpleSession(FakeSessionConfig);

    impl SessionBackend for SimpleSession {
        fn gpu_ids(&self) -> Result<Vec<u32>, SourceError> {
            Ok(self.0.gpus.clone())
        }

        fn supported_prof_fields(&self, _gpus: &[u32]) -> Result<HashSet<u16>, SourceError> {
            Ok(self.0.supported_prof.clone())
        }

        fn mig_gpu_instances(&self) -> Result<Vec<MigInstanceInfo>, SourceError> {
            Ok(Vec::new())
        }

        fn create_gpu_group(&self, _gpus: &[u32]) -> Result<Box<dyn GroupHandle>, SourceError> {
            Ok(Box::new(SimpleGroup {
                core_batches: Mutex::new(Some(self.0.core_batches.clone())),
                prof_batches: Mutex::new(self.0.prof_batches.clone()),
            }))
        }

        fn create_mig_group(
            &self,
            _instance_entity_ids: &[u32],
        ) -> Result<Box<dyn GroupHandle>, SourceError> {
            Err(SourceError::Other("no mig".into()))
        }
    }

    pub(crate) struct FakeDcgmBackend(Mutex<VecDeque<Result<FakeSessionConfig, SourceError>>>);

    impl FakeDcgmBackend {
        pub(crate) fn new(sessions: VecDeque<Result<FakeSessionConfig, SourceError>>) -> Self {
            Self(Mutex::new(sessions))
        }
    }

    impl DcgmBackend for FakeDcgmBackend {
        fn connect(&self) -> Result<Box<dyn SessionBackend>, SourceError> {
            match self.0.lock().unwrap().pop_front() {
                Some(Ok(cfg)) => Ok(Box::new(SimpleSession(cfg))),
                Some(Err(e)) => Err(e),
                None => Err(SourceError::HostEngineUnreachable),
            }
        }
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn field_ids_match_the_dcgm_headers() {
        assert_eq!(sys::DCGM_FI_PROF_GR_ENGINE_ACTIVE, 1001);
        assert_eq!(sys::DCGM_FI_PROF_SM_ACTIVE, 1002);
        assert_eq!(sys::DCGM_FI_PROF_PIPE_TENSOR_ACTIVE, 1004);
        assert_eq!(sys::DCGM_FI_PROF_DRAM_ACTIVE, 1005);
        assert_eq!(sys::DCGM_FI_PROF_NVLINK_TX_BYTES, 1011);
        assert_eq!(sys::DCGM_FI_PROF_NVLINK_L0_TX_BYTES, 1040);
        assert_eq!(sys::DCGM_FI_PROF_NVLINK_L17_RX_BYTES, 1075);
        assert_eq!(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L12, 406);
        assert_eq!(sys::DCGM_FI_DEV_GPU_UTIL, 203);
    }

    #[test]
    fn struct_versions_pack_size_and_number() {
        let size = u32::try_from(std::mem::size_of::<sys::dcgmFieldValue_v2>()).unwrap();
        assert_eq!(sys::dcgmFieldValue_version2, size | (2 << 24));
        let size = u32::try_from(std::mem::size_of::<sys::dcgmConnectV2Params_v2>()).unwrap();
        assert_eq!(sys::dcgmConnectV2Params_version2, size | (2 << 24));
    }

    fn reading(gpu: u32, field: u32, val: Value) -> FieldReading {
        FieldReading {
            entity_group: sys::DCGM_FE_GPU,
            gpu,
            field: u16::try_from(field).unwrap(),
            value: val,
        }
    }

    #[test]
    fn connect_error_maps_unreachable_and_gpuless_hosts() {
        assert!(matches!(
            connect_error_for_host(sys::DCGM_ST_CONNECTION_NOT_VALID, "not valid", true),
            SourceError::HostEngineUnreachable
        ));
        assert!(matches!(
            connect_error_for_host(sys::DCGM_ST_TIMEOUT, "timed out", true),
            SourceError::HostEngineUnreachable
        ));

        let gpuless = connect_error_for_host(sys::DCGM_ST_CONNECTION_NOT_VALID, "not valid", false);
        assert!(
            gpuless
                .to_string()
                .contains("No NVIDIA driver or GPUs found on this host"),
            "{gpuless}"
        );
        assert!(gpuless.to_string().contains("--demo"), "{gpuless}");

        let gpuless_timeout = connect_error_for_host(sys::DCGM_ST_TIMEOUT, "timed out", false);
        assert!(
            gpuless_timeout
                .to_string()
                .contains("No NVIDIA driver or GPUs found on this host"),
            "{gpuless_timeout}"
        );

        assert!(!any_driver_path_exists(&[
            Path::new("/nonexistent/smtop-driver-a"),
            Path::new("/nonexistent/smtop-driver-b"),
        ]));
        assert!(any_driver_path_exists(&[
            Path::new("/nonexistent/smtop-driver-a"),
            Path::new("."),
        ]));
    }

    #[test]
    fn connect_error_names_a_version_mismatch() {
        let err = connect_error(sys::DCGM_ST_VER_MISMATCH, "version mismatch");
        assert!(err.to_string().contains("4.5 API version"));
        assert!(err.to_string().contains("smtop doctor"));
    }

    #[test]
    fn connect_error_keeps_other_codes() {
        let err = connect_error(sys::DCGM_ST_GENERIC_ERROR, "generic");
        assert_eq!(err.to_string(), "DCGM connect failed: generic (-3)");
    }

    #[test]
    fn call_error_names_the_call_and_code() {
        let err = call_error("dcgmEntitiesGetLatestValues", -12, "x");
        let msg = err.to_string();
        assert!(msg.contains("dcgmEntitiesGetLatestValues"));
        assert!(msg.contains("(-12)"));
        assert_eq!(msg, "DCGM dcgmEntitiesGetLatestValues failed: x (-12)");
    }

    #[test]
    fn build_version_reads_the_version_key() {
        assert_eq!(
            build_version("version:4.5.2;arch:x86_64;buildid:12;"),
            Some("4.5.2")
        );
        assert_eq!(build_version("arch:x86_64;version:4.8.0"), Some("4.8.0"));
    }

    #[test]
    fn build_version_without_the_key_is_none() {
        assert_eq!(build_version(""), None);
        assert_eq!(build_version("arch:x86_64;other_version:1.0;"), None);
        assert_eq!(build_version("version:;arch:x86_64"), None);
    }

    #[test]
    fn sm_active_ready_waits_for_every_gpu() {
        assert!(!sm_active_ready(&[]));
        assert!(!sm_active_ready(&[reading(
            0,
            sys::DCGM_FI_DEV_NAME,
            Value::Str("A6000".into()),
        )]));
        assert!(!sm_active_ready(&[
            reading(0, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Float(0.4)),
            reading(1, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Blank),
        ]));
        assert!(sm_active_ready(&[
            reading(0, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Float(0.4)),
            reading(1, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Float(0.1)),
        ]));
    }

    #[test]
    fn check_report_lists_gpus_in_order() {
        let readings = [
            reading(2, sys::DCGM_FI_DEV_NAME, Value::Str("H100".into())),
            reading(2, sys::DCGM_FI_DEV_GPU_UTIL, Value::Int(80)),
            reading(2, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Float(0.625)),
            reading(0, sys::DCGM_FI_DEV_NAME, Value::Str("H100".into())),
            reading(0, sys::DCGM_FI_DEV_GPU_UTIL, Value::Int(10)),
            reading(0, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Float(0.05)),
        ];
        let text = check_report(
            "version:4.5.2;arch:x86_64",
            "arch:x86_64;version:4.8.0;",
            &[2, 0],
            &readings,
        );
        assert_eq!(
            text,
            "smtop's DCGM 4.5.2 bindings: libdcgm 4.5.2, host engine 4.8.0; 2 GPUs\n\
             GPU 0: H100, gpu_util 10, sm_active 0.050\n\
             GPU 2: H100, gpu_util 80, sm_active 0.625"
        );
    }

    #[test]
    fn check_report_groups_shuffled_readings_by_gpu() {
        let readings = [
            reading(1, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Float(0.75)),
            reading(0, sys::DCGM_FI_DEV_GPU_UTIL, Value::Int(25)),
            reading(1, sys::DCGM_FI_DEV_NAME, Value::Str("GPU-B".into())),
            reading(0, sys::DCGM_FI_PROF_SM_ACTIVE, Value::Float(0.125)),
            reading(1, sys::DCGM_FI_DEV_GPU_UTIL, Value::Int(90)),
            reading(0, sys::DCGM_FI_DEV_NAME, Value::Str("GPU-A".into())),
        ];
        let text = check_report("version:4.5.2;", "version:4.5.2;", &[1, 0], &readings);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[1], "GPU 0: GPU-A, gpu_util 25, sm_active 0.125");
        assert_eq!(lines[2], "GPU 1: GPU-B, gpu_util 90, sm_active 0.750");
    }

    #[test]
    fn check_report_marks_missing_readings() {
        let readings = [reading(
            0,
            sys::DCGM_FI_DEV_NAME,
            Value::Str("RTX A6000".into()),
        )];
        let text = check_report("", "arch:x86_64", &[0], &readings);
        assert_eq!(
            text,
            "smtop's DCGM 4.5.2 bindings: libdcgm unknown, host engine unknown; 1 GPUs\n\
             GPU 0: RTX A6000, gpu_util missing, sm_active missing"
        );
    }
}
