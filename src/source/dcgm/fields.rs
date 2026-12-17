// src/source/dcgm/fields.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Named `DCGM` field catalog split into `< 128`-field watch groups.

use std::collections::HashSet;

use super::sys;

#[expect(
    clippy::cast_possible_truncation,
    reason = "DCGM field IDs fit in u16, which dcgmFieldGroupCreate takes"
)]
const fn fid(raw: u32) -> u16 {
    assert!(raw <= u16::MAX as u32);
    raw as u16
}

pub(crate) const FI_DEV_NAME: u16 = fid(sys::DCGM_FI_DEV_NAME);
pub(crate) const FI_DEV_UUID: u16 = fid(sys::DCGM_FI_DEV_UUID);
pub(crate) const FI_DEV_PCI_BUSID: u16 = fid(sys::DCGM_FI_DEV_PCI_BUSID);
pub(crate) const FI_DEV_MIG_MODE: u16 = fid(sys::DCGM_FI_DEV_MIG_MODE);
pub(crate) const FI_DEV_SM_CLOCK: u16 = fid(sys::DCGM_FI_DEV_SM_CLOCK);
pub(crate) const FI_DEV_CLOCKS_EVENT_REASONS: u16 = fid(sys::DCGM_FI_DEV_CLOCKS_EVENT_REASONS);
pub(crate) const FI_DEV_MAX_SM_CLOCK: u16 = fid(sys::DCGM_FI_DEV_MAX_SM_CLOCK);
pub(crate) const FI_DEV_MAX_MEM_CLOCK: u16 = fid(sys::DCGM_FI_DEV_MAX_MEM_CLOCK);
pub(crate) const FI_DEV_MEMORY_TEMP: u16 = fid(sys::DCGM_FI_DEV_MEMORY_TEMP);
pub(crate) const FI_DEV_GPU_TEMP: u16 = fid(sys::DCGM_FI_DEV_GPU_TEMP);
pub(crate) const FI_DEV_POWER_USAGE: u16 = fid(sys::DCGM_FI_DEV_POWER_USAGE);
pub(crate) const FI_DEV_ENFORCED_POWER_LIMIT: u16 = fid(sys::DCGM_FI_DEV_ENFORCED_POWER_LIMIT);
pub(crate) const FI_DEV_PCIE_REPLAY_COUNTER: u16 = fid(sys::DCGM_FI_DEV_PCIE_REPLAY_COUNTER);
pub(crate) const FI_DEV_GPU_UTIL: u16 = fid(sys::DCGM_FI_DEV_GPU_UTIL);
pub(crate) const FI_DEV_ENC_UTIL: u16 = fid(sys::DCGM_FI_DEV_ENC_UTIL);
pub(crate) const FI_DEV_DEC_UTIL: u16 = fid(sys::DCGM_FI_DEV_DEC_UTIL);
pub(crate) const FI_DEV_XID_ERRORS: u16 = fid(sys::DCGM_FI_DEV_XID_ERRORS);
pub(crate) const FI_DEV_PCIE_LINK_GEN: u16 = fid(sys::DCGM_FI_DEV_PCIE_LINK_GEN);
pub(crate) const FI_DEV_PCIE_LINK_WIDTH: u16 = fid(sys::DCGM_FI_DEV_PCIE_LINK_WIDTH);
pub(crate) const FI_DEV_FB_TOTAL: u16 = fid(sys::DCGM_FI_DEV_FB_TOTAL);
pub(crate) const FI_DEV_FB_USED: u16 = fid(sys::DCGM_FI_DEV_FB_USED);
pub(crate) const FI_DEV_ECC_SBE_VOL_TOTAL: u16 = fid(sys::DCGM_FI_DEV_ECC_SBE_VOL_TOTAL);
pub(crate) const FI_DEV_ECC_DBE_VOL_TOTAL: u16 = fid(sys::DCGM_FI_DEV_ECC_DBE_VOL_TOTAL);
pub(crate) const FI_DEV_RETIRED_PENDING: u16 = fid(sys::DCGM_FI_DEV_RETIRED_PENDING);
pub(crate) const FI_DEV_UNCORRECTABLE_REMAPPED_ROWS: u16 =
    fid(sys::DCGM_FI_DEV_UNCORRECTABLE_REMAPPED_ROWS);
pub(crate) const FI_DEV_ROW_REMAP_FAILURE: u16 = fid(sys::DCGM_FI_DEV_ROW_REMAP_FAILURE);

pub(crate) const FI_PROF_GR_ENGINE_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_GR_ENGINE_ACTIVE);
pub(crate) const FI_PROF_SM_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_SM_ACTIVE);
pub(crate) const FI_PROF_SM_OCCUPANCY: u16 = fid(sys::DCGM_FI_PROF_SM_OCCUPANCY);
pub(crate) const FI_PROF_PIPE_TENSOR_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_PIPE_TENSOR_ACTIVE);
pub(crate) const FI_PROF_DRAM_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_DRAM_ACTIVE);
pub(crate) const FI_PROF_PIPE_FP64_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_PIPE_FP64_ACTIVE);
pub(crate) const FI_PROF_PIPE_FP32_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_PIPE_FP32_ACTIVE);
pub(crate) const FI_PROF_PIPE_FP16_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_PIPE_FP16_ACTIVE);
pub(crate) const FI_PROF_PCIE_TX_BYTES: u16 = fid(sys::DCGM_FI_PROF_PCIE_TX_BYTES);
pub(crate) const FI_PROF_PCIE_RX_BYTES: u16 = fid(sys::DCGM_FI_PROF_PCIE_RX_BYTES);
pub(crate) const FI_PROF_NVLINK_TX_BYTES: u16 = fid(sys::DCGM_FI_PROF_NVLINK_TX_BYTES);
pub(crate) const FI_PROF_NVLINK_RX_BYTES: u16 = fid(sys::DCGM_FI_PROF_NVLINK_RX_BYTES);
pub(crate) const FI_PROF_PIPE_TENSOR_IMMA_ACTIVE: u16 =
    fid(sys::DCGM_FI_PROF_PIPE_TENSOR_IMMA_ACTIVE);
pub(crate) const FI_PROF_PIPE_TENSOR_HMMA_ACTIVE: u16 =
    fid(sys::DCGM_FI_PROF_PIPE_TENSOR_HMMA_ACTIVE);
pub(crate) const FI_PROF_PIPE_TENSOR_DFMA_ACTIVE: u16 =
    fid(sys::DCGM_FI_PROF_PIPE_TENSOR_DFMA_ACTIVE);
pub(crate) const FI_PROF_PIPE_INT_ACTIVE: u16 = fid(sys::DCGM_FI_PROF_PIPE_INT_ACTIVE);

/// Named `DCGM` field IDs for one `NVLink` lane (`0..18`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LinkFieldIds {
    pub link: u8,
    pub tx_bytes: u16,
    pub rx_bytes: u16,
    pub crc_flit: u16,
    pub crc_data: u16,
    pub replay: u16,
    pub recovery: u16,
}

/// Non-profiling device fields watched on every physical `GPU` (26 fields).
pub(crate) const CORE_DEV_FIELDS: [u16; 26] = [
    FI_DEV_NAME,
    FI_DEV_UUID,
    FI_DEV_PCI_BUSID,
    FI_DEV_MIG_MODE,
    FI_DEV_SM_CLOCK,
    FI_DEV_CLOCKS_EVENT_REASONS,
    FI_DEV_MAX_SM_CLOCK,
    FI_DEV_MAX_MEM_CLOCK,
    FI_DEV_MEMORY_TEMP,
    FI_DEV_GPU_TEMP,
    FI_DEV_POWER_USAGE,
    FI_DEV_ENFORCED_POWER_LIMIT,
    FI_DEV_PCIE_REPLAY_COUNTER,
    FI_DEV_GPU_UTIL,
    FI_DEV_ENC_UTIL,
    FI_DEV_DEC_UTIL,
    FI_DEV_XID_ERRORS,
    FI_DEV_PCIE_LINK_GEN,
    FI_DEV_PCIE_LINK_WIDTH,
    FI_DEV_FB_TOTAL,
    FI_DEV_FB_USED,
    FI_DEV_ECC_SBE_VOL_TOTAL,
    FI_DEV_ECC_DBE_VOL_TOTAL,
    FI_DEV_RETIRED_PENDING,
    FI_DEV_UNCORRECTABLE_REMAPPED_ROWS,
    FI_DEV_ROW_REMAP_FAILURE,
];

/// Explicit named `DCGM` field constants for `NVLink` lanes `0..18`.
pub(crate) const NVLINK_LINK_FIELDS: [LinkFieldIds; 18] = [
    LinkFieldIds {
        link: 0,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L0_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L0_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L0),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L0),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L0),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L0),
    },
    LinkFieldIds {
        link: 1,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L1_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L1_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L1),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L1),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L1),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L1),
    },
    LinkFieldIds {
        link: 2,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L2_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L2_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L2),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L2),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L2),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L2),
    },
    LinkFieldIds {
        link: 3,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L3_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L3_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L3),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L3),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L3),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L3),
    },
    LinkFieldIds {
        link: 4,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L4_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L4_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L4),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L4),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L4),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L4),
    },
    LinkFieldIds {
        link: 5,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L5_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L5_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L5),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L5),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L5),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L5),
    },
    LinkFieldIds {
        link: 6,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L6_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L6_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L6),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L6),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L6),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L6),
    },
    LinkFieldIds {
        link: 7,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L7_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L7_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L7),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L7),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L7),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L7),
    },
    LinkFieldIds {
        link: 8,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L8_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L8_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L8),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L8),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L8),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L8),
    },
    LinkFieldIds {
        link: 9,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L9_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L9_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L9),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L9),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L9),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L9),
    },
    LinkFieldIds {
        link: 10,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L10_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L10_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L10),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L10),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L10),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L10),
    },
    LinkFieldIds {
        link: 11,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L11_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L11_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L11),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L11),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L11),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L11),
    },
    LinkFieldIds {
        link: 12,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L12_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L12_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L12),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L12),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L12),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L12),
    },
    LinkFieldIds {
        link: 13,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L13_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L13_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L13),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L13),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L13),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L13),
    },
    LinkFieldIds {
        link: 14,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L14_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L14_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L14),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L14),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L14),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L14),
    },
    LinkFieldIds {
        link: 15,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L15_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L15_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L15),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L15),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L15),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L15),
    },
    LinkFieldIds {
        link: 16,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L16_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L16_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L16),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L16),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L16),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L16),
    },
    LinkFieldIds {
        link: 17,
        tx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L17_TX_BYTES),
        rx_bytes: fid(sys::DCGM_FI_PROF_NVLINK_L17_RX_BYTES),
        crc_flit: fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L17),
        crc_data: fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L17),
        replay: fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L17),
        recovery: fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L17),
    },
];

/// Non-profiling per-link `NVLink` error counters across `L0..L17` (72 fields).
pub(crate) const NVLINK_ERROR_FIELDS: [u16; 72] = [
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L0),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L1),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L2),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L3),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L4),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L5),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L6),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L7),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L8),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L9),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L10),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L11),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L12),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L13),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L14),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L15),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L16),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_L17),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L0),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L1),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L2),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L3),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L4),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L5),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L6),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L7),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L8),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L9),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L10),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L11),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L12),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L13),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L14),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L15),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L16),
    fid(sys::DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_L17),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L0),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L1),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L2),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L3),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L4),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L5),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L6),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L7),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L8),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L9),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L10),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L11),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L12),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L13),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L14),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L15),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L16),
    fid(sys::DCGM_FI_DEV_NVLINK_REPLAY_ERROR_COUNT_L17),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L0),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L1),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L2),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L3),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L4),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L5),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L6),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L7),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L8),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L9),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L10),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L11),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L12),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L13),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L14),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L15),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L16),
    fid(sys::DCGM_FI_DEV_NVLINK_RECOVERY_ERROR_COUNT_L17),
];

/// Complete profiling field catalog (52 fields: 16 engine/pipe/bus counters + 36 per-link `NVLink` byte rates).
pub(crate) const ALL_PROFILING_FIELDS: [u16; 52] = [
    FI_PROF_GR_ENGINE_ACTIVE,
    FI_PROF_SM_ACTIVE,
    FI_PROF_SM_OCCUPANCY,
    FI_PROF_PIPE_TENSOR_ACTIVE,
    FI_PROF_DRAM_ACTIVE,
    FI_PROF_PIPE_FP64_ACTIVE,
    FI_PROF_PIPE_FP32_ACTIVE,
    FI_PROF_PIPE_FP16_ACTIVE,
    FI_PROF_PCIE_TX_BYTES,
    FI_PROF_PCIE_RX_BYTES,
    FI_PROF_NVLINK_TX_BYTES,
    FI_PROF_NVLINK_RX_BYTES,
    FI_PROF_PIPE_TENSOR_IMMA_ACTIVE,
    FI_PROF_PIPE_TENSOR_HMMA_ACTIVE,
    FI_PROF_PIPE_TENSOR_DFMA_ACTIVE,
    FI_PROF_PIPE_INT_ACTIVE,
    fid(sys::DCGM_FI_PROF_NVLINK_L0_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L0_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L1_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L1_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L2_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L2_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L3_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L3_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L4_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L4_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L5_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L5_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L6_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L6_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L7_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L7_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L8_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L8_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L9_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L9_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L10_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L10_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L11_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L11_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L12_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L12_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L13_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L13_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L14_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L14_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L15_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L15_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L16_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L16_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L17_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L17_RX_BYTES),
];

/// Single-pass fallback profiling catalog omitting secondary pipe subgroups when a host engine
/// rejects multi-pass multiplexing (46 fields).
pub(crate) const PRIMARY_PROFILING_FIELDS: [u16; 46] = [
    FI_PROF_GR_ENGINE_ACTIVE,
    FI_PROF_SM_ACTIVE,
    FI_PROF_SM_OCCUPANCY,
    FI_PROF_PIPE_TENSOR_ACTIVE,
    FI_PROF_DRAM_ACTIVE,
    FI_PROF_PIPE_FP32_ACTIVE,
    FI_PROF_PCIE_TX_BYTES,
    FI_PROF_PCIE_RX_BYTES,
    FI_PROF_NVLINK_TX_BYTES,
    FI_PROF_NVLINK_RX_BYTES,
    fid(sys::DCGM_FI_PROF_NVLINK_L0_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L0_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L1_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L1_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L2_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L2_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L3_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L3_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L4_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L4_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L5_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L5_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L6_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L6_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L7_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L7_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L8_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L8_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L9_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L9_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L10_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L10_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L11_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L11_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L12_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L12_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L13_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L13_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L14_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L14_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L15_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L15_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L16_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L16_RX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L17_TX_BYTES),
    fid(sys::DCGM_FI_PROF_NVLINK_L17_RX_BYTES),
];

/// Non-profiling framebuffer memory fields for `MIG` `GPU` instances (`DCGM_FE_GPU_I`).
pub(crate) const MIG_MEM_FIELDS: [u16; 2] = [FI_DEV_FB_TOTAL, FI_DEV_FB_USED];

/// Per-slice profiling ratio fields for `MIG` `GPU` instances (`DCGM_FE_GPU_I`).
pub(crate) const MIG_PROFILING_FIELDS: [u16; 12] = [
    FI_PROF_GR_ENGINE_ACTIVE,
    FI_PROF_SM_ACTIVE,
    FI_PROF_SM_OCCUPANCY,
    FI_PROF_PIPE_TENSOR_ACTIVE,
    FI_PROF_DRAM_ACTIVE,
    FI_PROF_PIPE_FP64_ACTIVE,
    FI_PROF_PIPE_FP32_ACTIVE,
    FI_PROF_PIPE_FP16_ACTIVE,
    FI_PROF_PIPE_TENSOR_IMMA_ACTIVE,
    FI_PROF_PIPE_TENSOR_HMMA_ACTIVE,
    FI_PROF_PIPE_TENSOR_DFMA_ACTIVE,
    FI_PROF_PIPE_INT_ACTIVE,
];

/// Filters `catalog` in order, keeping only field IDs present in `supported`.
pub(crate) fn select_supported_fields(catalog: &[u16], supported: &HashSet<u16>) -> Vec<u16> {
    catalog
        .iter()
        .copied()
        .filter(|field| supported.contains(field))
        .collect()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn field_groups_fit_within_dcgm_per_group_limit_and_are_disjoint() {
        let max_per_group = sys::DCGM_MAX_FIELD_IDS_PER_FIELD_GROUP as usize;
        assert_eq!(max_per_group, 128);
        assert_eq!(CORE_DEV_FIELDS.len(), 26);
        assert_eq!(NVLINK_ERROR_FIELDS.len(), 72);
        assert_eq!(ALL_PROFILING_FIELDS.len(), 52);
        assert_eq!(PRIMARY_PROFILING_FIELDS.len(), 46);
        assert_eq!(MIG_MEM_FIELDS.len(), 2);
        assert_eq!(MIG_PROFILING_FIELDS.len(), 12);

        assert!(CORE_DEV_FIELDS.len() <= max_per_group);
        assert!(NVLINK_ERROR_FIELDS.len() <= max_per_group);
        assert!(ALL_PROFILING_FIELDS.len() <= max_per_group);

        let core_set: HashSet<u16> = CORE_DEV_FIELDS.into_iter().collect();
        let err_set: HashSet<u16> = NVLINK_ERROR_FIELDS.into_iter().collect();
        let prof_set: HashSet<u16> = ALL_PROFILING_FIELDS.into_iter().collect();

        assert_eq!(
            core_set.len(),
            26,
            "CORE_DEV_FIELDS has duplicate or zero IDs"
        );
        assert_eq!(
            err_set.len(),
            72,
            "NVLINK_ERROR_FIELDS has duplicate or zero IDs"
        );
        assert_eq!(
            prof_set.len(),
            52,
            "ALL_PROFILING_FIELDS has duplicate or zero IDs"
        );
        assert!(!core_set.contains(&0));
        assert!(!err_set.contains(&0));
        assert!(!prof_set.contains(&0));

        assert!(core_set.is_disjoint(&err_set));
        assert!(core_set.is_disjoint(&prof_set));
        assert!(err_set.is_disjoint(&prof_set));
    }

    #[test]
    fn core_dev_fields_match_expected_dcgm_constants() {
        assert_eq!(
            CORE_DEV_FIELDS,
            [
                50, 54, 57, 67, 100, 112, 113, 114, 140, 150, 155, 164, 202, 203, 206, 207, 230,
                237, 238, 250, 252, 310, 311, 392, 393, 395
            ]
        );
        assert_eq!(MIG_MEM_FIELDS, [250, 252]);
    }

    #[test]
    fn nvlink_fields_cover_non_contiguous_header_ids_across_all_18_links() {
        for (idx, lf) in NVLINK_LINK_FIELDS.iter().enumerate() {
            assert_eq!(usize::from(lf.link), idx);
            assert!(NVLINK_ERROR_FIELDS.contains(&lf.crc_flit));
            assert!(NVLINK_ERROR_FIELDS.contains(&lf.crc_data));
            assert!(NVLINK_ERROR_FIELDS.contains(&lf.replay));
            assert!(NVLINK_ERROR_FIELDS.contains(&lf.recovery));
            assert!(ALL_PROFILING_FIELDS.contains(&lf.tx_bytes));
            assert!(ALL_PROFILING_FIELDS.contains(&lf.rx_bytes));
        }

        // Non-contiguous DCGM header jumps: L5 -> L6, L11 -> L12, L14 -> L15, and recovery 491.
        assert_eq!(NVLINK_LINK_FIELDS[0].crc_flit, 400);
        assert_eq!(NVLINK_LINK_FIELDS[5].crc_flit, 405);
        assert_eq!(NVLINK_LINK_FIELDS[6].crc_flit, 451);
        assert_eq!(NVLINK_LINK_FIELDS[11].crc_flit, 456);
        assert_eq!(NVLINK_LINK_FIELDS[12].crc_flit, 406);
        assert_eq!(NVLINK_LINK_FIELDS[14].crc_flit, 408);
        assert_eq!(NVLINK_LINK_FIELDS[15].crc_flit, 481);
        assert_eq!(NVLINK_LINK_FIELDS[17].crc_flit, 483);
        assert_eq!(NVLINK_LINK_FIELDS[15].recovery, 491);
        assert_eq!(NVLINK_LINK_FIELDS[17].recovery, 493);
        assert_eq!(NVLINK_LINK_FIELDS[0].tx_bytes, 1040);
        assert_eq!(NVLINK_LINK_FIELDS[17].rx_bytes, 1075);
    }

    #[test]
    fn profiling_catalogs_and_selection_preserve_order() {
        for id in 1001_u16..=1016 {
            assert!(ALL_PROFILING_FIELDS.contains(&id), "missing {id}");
        }
        for id in 1040_u16..=1075 {
            assert!(ALL_PROFILING_FIELDS.contains(&id), "missing {id}");
        }
        for id in MIG_PROFILING_FIELDS {
            assert!(ALL_PROFILING_FIELDS.contains(&id));
        }
        for id in PRIMARY_PROFILING_FIELDS {
            assert!(ALL_PROFILING_FIELDS.contains(&id));
        }

        let supported: HashSet<u16> = [1012, 1002, 9999, 1005].into_iter().collect();
        assert_eq!(
            select_supported_fields(&ALL_PROFILING_FIELDS, &supported),
            vec![1002, 1005, 1012]
        );
        assert!(select_supported_fields(&ALL_PROFILING_FIELDS, &HashSet::new()).is_empty());
        assert_eq!(fid(sys::DCGM_FI_DEV_NAME), 50);
    }
}
