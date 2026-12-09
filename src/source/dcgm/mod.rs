// src/source/dcgm/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! DCGM FFI bindings and watches.

// DCGM is a C library loaded at runtime and reached through FFI.
#![allow(unsafe_code)]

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
#[cfg_attr(not(test), expect(dead_code, reason = "read by the call layer"))]
mod value;

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::sys;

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
}
