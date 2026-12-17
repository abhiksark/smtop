// src/layout/columns.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Priority-stepped table column fitting, column schemas, and cell modes.

use unicode_width::UnicodeWidthStr;

/// Definition of a responsive table column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnDef<Id> {
    /// Column identifier.
    pub id: Id,
    /// Left-to-right display position (ascending).
    pub order: u8,
    /// Inclusion and growth priority (`0` is kept and grown first).
    pub priority: u8,
    /// Candidate widths in ascending order.
    pub steps: &'static [usize],
    /// Absorbs leftover width after stepped growth when included.
    pub flex: bool,
    /// Included only from leftover width when at least `steps[0]` columns remain.
    pub optional: bool,
}

/// A column chosen by [`fit_columns`] and its assigned width in terminal cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FittedColumn<Id> {
    /// Column identifier.
    pub id: Id,
    /// Assigned column width in terminal cells.
    pub width: usize,
}

/// Overview `GPU` table columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OverviewCol {
    /// `GPU` index (or `MIG` slice) and selection/outlier markers.
    Gpu,
    /// `SM` active ratio.
    Sm,
    /// Tensor pipe active ratio.
    Tensor,
    /// `HBM` bandwidth active ratio.
    Dram,
    /// `NVLink` utilization ratio.
    Nvlink,
    /// Framebuffer memory usage.
    Memory,
    /// Power draw in watts.
    Power,
    /// `GPU` temperature in degrees Celsius.
    Temp,
    /// Video encoder (`NVENC`) utilization ratio.
    Enc,
    /// Video decoder (`NVDEC`) utilization ratio.
    Dec,
    /// Bottleneck hint label.
    Hint,
    /// Optional `SM` active history sparkline.
    Spark,
}

impl OverviewCol {
    /// Candidate header labels from longest to shortest.
    ///
    /// [`OverviewCol::Spark`] returns an empty slice because its header names
    /// the dynamic time window (`"  SM · last N s"`).
    #[must_use]
    pub const fn header_labels(self) -> &'static [&'static str] {
        match self {
            Self::Gpu => &["  GPU"],
            Self::Sm => &["SM active", "SM"],
            Self::Tensor => &["Tensor", "TC"],
            Self::Dram => &["HBM bw", "HBM"],
            Self::Nvlink => &["NVLink", "NVL"],
            Self::Memory => &["Memory", "Mem"],
            Self::Power => &["Pwr"],
            Self::Temp => &["°C"],
            Self::Enc => &["Enc"],
            Self::Dec => &["Dec"],
            Self::Hint => &["Hint"],
            Self::Spark => &[],
        }
    }

    /// Picks the longest header label that fits in `col_width`.
    #[must_use]
    pub fn header(self, col_width: usize) -> &'static str {
        pick_header(self.header_labels(), col_width)
    }
}

/// Interconnect links table columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinksCol {
    /// `GPU` index and selection marker.
    Gpu,
    /// `NVLink` transmit utilization and rate.
    Tx,
    /// `NVLink` receive utilization and rate.
    Rx,
    /// `PCIe` transmit and receive rates.
    Pcie,
    /// Associated `NIC` name and rates.
    Nic,
    /// Per-link error and replay summary.
    Errors,
}

impl LinksCol {
    /// Candidate header labels from longest to shortest.
    #[must_use]
    pub const fn header_labels(self) -> &'static [&'static str] {
        match self {
            Self::Gpu => &["  GPU"],
            Self::Tx => &["NVLink tx", "tx"],
            Self::Rx => &["NVLink rx", "rx"],
            Self::Pcie => &["PCIe GB/s"],
            Self::Nic => &["NIC     GB/s"],
            Self::Errors => &["errors", "err"],
        }
    }

    /// Picks the longest header label that fits in `col_width`.
    #[must_use]
    pub fn header(self, col_width: usize) -> &'static str {
        pick_header(self.header_labels(), col_width)
    }
}

/// Processes table columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProcCol {
    /// Process identifier (`PID`).
    Pid,
    /// Process owner user name.
    User,
    /// Short container identifier.
    Container,
    /// Target `GPU` or `MIG` slice.
    Gpu,
    /// Per-process `GPU` framebuffer memory.
    Mem,
    /// Driver per-process `GPU` utilization share.
    GpuShare,
    /// Driver per-process `NVENC` utilization share.
    Enc,
    /// Driver per-process `NVDEC` utilization share.
    Dec,
    /// Host `CPU` percentage.
    Cpu,
    /// Host resident memory (`RSS`).
    Rss,
    /// Command line or job tree entry.
    Command,
}

impl ProcCol {
    /// Candidate header labels from longest to shortest.
    #[must_use]
    pub const fn header_labels(self) -> &'static [&'static str] {
        match self {
            Self::Pid => &["  PID"],
            Self::User => &["USER"],
            Self::Container => &["CONTAINER"],
            Self::Gpu => &["GPU"],
            Self::Mem => &["GPU MEM"],
            Self::GpuShare => &["GPU%*"],
            Self::Enc => &["ENC%"],
            Self::Dec => &["DEC%"],
            Self::Cpu => &["CPU%"],
            Self::Rss => &["RSS"],
            Self::Command => &["COMMAND"],
        }
    }

    /// Picks the longest header label that fits in `col_width`.
    #[must_use]
    pub fn header(self, col_width: usize) -> &'static str {
        pick_header(self.header_labels(), col_width)
    }
}

/// Rendering layout for an overview memory cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryCellMode {
    /// Meter bar of `bar_width` cells followed by `used/totalG`.
    BarAndText {
        /// Width of the meter bar in cells.
        bar_width: usize,
    },
    /// `used/totalG` text without a meter bar.
    TextOnly,
    /// Compact percentage only.
    PercentOnly,
}

/// Rendering layout for an `NVLink` throughput cell in the links table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinksCellMode {
    /// 10-cell meter bar, percentage, and `GB/s` rate.
    BarPctAndRate,
    /// Meter bar of `bar_width` cells and percentage.
    BarAndPct {
        /// Width of the meter bar in cells.
        bar_width: usize,
    },
    /// Percentage only.
    PctOnly,
}

impl LinksCellMode {
    /// Returns the meter bar width in cells when a bar is shown.
    #[must_use]
    pub const fn bar_width(self) -> Option<usize> {
        match self {
            Self::BarPctAndRate => Some(10),
            Self::BarAndPct { bar_width } => Some(bar_width),
            Self::PctOnly => None,
        }
    }
}

const OVERVIEW_COLS_MULTI: &[ColumnDef<OverviewCol>] = &[
    ColumnDef {
        id: OverviewCol::Gpu,
        order: 0,
        priority: 0,
        steps: &[7],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Sm,
        order: 1,
        priority: 1,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Tensor,
        order: 2,
        priority: 4,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Dram,
        order: 3,
        priority: 5,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Nvlink,
        order: 4,
        priority: 6,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Memory,
        order: 5,
        priority: 2,
        steps: &[6, 8, 13, 15],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Power,
        order: 6,
        priority: 8,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Temp,
        order: 7,
        priority: 7,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Hint,
        order: 8,
        priority: 3,
        steps: &[10, 14],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Spark,
        order: 9,
        priority: 9,
        steps: &[14],
        flex: false,
        optional: true,
    },
];

const OVERVIEW_COLS_SINGLE: &[ColumnDef<OverviewCol>] = &[
    ColumnDef {
        id: OverviewCol::Gpu,
        order: 0,
        priority: 0,
        steps: &[7],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Sm,
        order: 1,
        priority: 1,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Tensor,
        order: 2,
        priority: 4,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Dram,
        order: 3,
        priority: 5,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Memory,
        order: 5,
        priority: 2,
        steps: &[6, 8, 13, 15],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Power,
        order: 6,
        priority: 8,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Temp,
        order: 7,
        priority: 7,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Hint,
        order: 8,
        priority: 3,
        steps: &[10, 14],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Spark,
        order: 9,
        priority: 9,
        steps: &[14],
        flex: false,
        optional: true,
    },
];

const OVERVIEW_COLS_MULTI_MEDIA: &[ColumnDef<OverviewCol>] = &[
    ColumnDef {
        id: OverviewCol::Gpu,
        order: 0,
        priority: 0,
        steps: &[7],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Sm,
        order: 1,
        priority: 1,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Tensor,
        order: 2,
        priority: 4,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Dram,
        order: 3,
        priority: 5,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Nvlink,
        order: 4,
        priority: 6,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Memory,
        order: 5,
        priority: 2,
        steps: &[6, 8, 13, 15],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Power,
        order: 6,
        priority: 8,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Temp,
        order: 7,
        priority: 7,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Enc,
        order: 8,
        priority: 10,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Dec,
        order: 9,
        priority: 9,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Hint,
        order: 10,
        priority: 3,
        steps: &[10, 14],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Spark,
        order: 11,
        priority: 11,
        steps: &[14],
        flex: false,
        optional: true,
    },
];

const OVERVIEW_COLS_SINGLE_MEDIA: &[ColumnDef<OverviewCol>] = &[
    ColumnDef {
        id: OverviewCol::Gpu,
        order: 0,
        priority: 0,
        steps: &[7],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Sm,
        order: 1,
        priority: 1,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Tensor,
        order: 2,
        priority: 4,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Dram,
        order: 3,
        priority: 5,
        steps: &[5, 10, 12, 16],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Memory,
        order: 5,
        priority: 2,
        steps: &[6, 8, 13, 15],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Power,
        order: 6,
        priority: 8,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Temp,
        order: 7,
        priority: 7,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Enc,
        order: 8,
        priority: 10,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Dec,
        order: 9,
        priority: 9,
        steps: &[5],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Hint,
        order: 10,
        priority: 3,
        steps: &[10, 14],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: OverviewCol::Spark,
        order: 11,
        priority: 11,
        steps: &[14],
        flex: false,
        optional: true,
    },
];

const LINKS_COLS: &[ColumnDef<LinksCol>] = &[
    ColumnDef {
        id: LinksCol::Gpu,
        order: 0,
        priority: 0,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Tx,
        order: 1,
        priority: 1,
        steps: &[6, 13, 17, 27],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Rx,
        order: 2,
        priority: 2,
        steps: &[6, 13, 17, 27],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Pcie,
        order: 3,
        priority: 4,
        steps: &[12],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Nic,
        order: 4,
        priority: 5,
        steps: &[20],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Errors,
        order: 5,
        priority: 3,
        steps: &[5, 20],
        flex: false,
        optional: false,
    },
];

const LINKS_COLS_NO_NVLINK: &[ColumnDef<LinksCol>] = &[
    ColumnDef {
        id: LinksCol::Gpu,
        order: 0,
        priority: 0,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Pcie,
        order: 3,
        priority: 4,
        steps: &[12],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Nic,
        order: 4,
        priority: 5,
        steps: &[20],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: LinksCol::Errors,
        order: 5,
        priority: 3,
        steps: &[5, 20],
        flex: false,
        optional: false,
    },
];

const PROC_COLS: &[ColumnDef<ProcCol>] = &[
    ColumnDef {
        id: ProcCol::Pid,
        order: 0,
        priority: 0,
        steps: &[8, 10],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::User,
        order: 1,
        priority: 3,
        steps: &[7, 11],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Container,
        order: 2,
        priority: 6,
        steps: &[12],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Gpu,
        order: 3,
        priority: 1,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Mem,
        order: 4,
        priority: 2,
        steps: &[8],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::GpuShare,
        order: 5,
        priority: 4,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Cpu,
        order: 6,
        priority: 5,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Rss,
        order: 7,
        priority: 7,
        steps: &[7],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Command,
        order: 8,
        priority: 0,
        steps: &[16],
        flex: true,
        optional: false,
    },
];

const PROC_COLS_MEDIA: &[ColumnDef<ProcCol>] = &[
    ColumnDef {
        id: ProcCol::Pid,
        order: 0,
        priority: 0,
        steps: &[8, 10],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::User,
        order: 1,
        priority: 3,
        steps: &[7, 11],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Container,
        order: 2,
        priority: 6,
        steps: &[12],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Gpu,
        order: 3,
        priority: 1,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Mem,
        order: 4,
        priority: 2,
        steps: &[8],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::GpuShare,
        order: 5,
        priority: 4,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Enc,
        order: 6,
        priority: 9,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Dec,
        order: 7,
        priority: 8,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Cpu,
        order: 8,
        priority: 5,
        steps: &[6],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Rss,
        order: 9,
        priority: 7,
        steps: &[7],
        flex: false,
        optional: false,
    },
    ColumnDef {
        id: ProcCol::Command,
        order: 10,
        priority: 0,
        steps: &[16],
        flex: true,
        optional: false,
    },
];

/// Fits `defs` into `avail_width` terminal cells using priority-stepped growth.
///
/// 1. Columns are visited in ascending `priority` order (tie-broken stably).
/// 2. Each non-optional column is included at `steps[0]` if it fits.
/// 3. Included columns grow step by step (`steps[1]`, `steps[2]`, ...) in priority order.
/// 4. The first included `flex` column absorbs all remaining width.
/// 5. Otherwise, the first `optional` column claims the remaining width if it is at least
///    its `steps[0]`.
/// 6. Chosen columns are returned sorted by ascending `order`.
#[must_use]
pub fn fit_columns<Id: Copy + Eq>(
    defs: &[ColumnDef<Id>],
    avail_width: usize,
) -> Vec<FittedColumn<Id>> {
    let mut sorted: Vec<ColumnDef<Id>> = defs.to_vec();
    sorted.sort_by_key(|d| d.priority);

    let mut widths: Vec<Option<usize>> = vec![None; sorted.len()];
    let mut used = 0_usize;

    for (def, slot) in sorted.iter().zip(&mut widths) {
        if def.optional {
            continue;
        }
        if let Some(&min_w) = def.steps.first()
            && min_w <= avail_width - used
        {
            *slot = Some(min_w);
            used += min_w;
        }
    }

    let max_steps = sorted.iter().map(|d| d.steps.len()).max().unwrap_or(0);
    for step_idx in 1..max_steps {
        for (def, slot) in sorted.iter().zip(&mut widths) {
            if let (Some(cur), Some(&target)) = (*slot, def.steps.get(step_idx))
                && target > cur
            {
                let delta = target - cur;
                if delta <= avail_width - used {
                    *slot = Some(target);
                    used += delta;
                }
            }
        }
    }

    let mut absorbed_by_flex = false;
    if let Some((_, Some(cur))) = sorted
        .iter()
        .zip(&mut widths)
        .find(|(d, w)| d.flex && w.is_some())
    {
        *cur += avail_width - used;
        used = avail_width;
        absorbed_by_flex = true;
    }

    if !absorbed_by_flex
        && let Some((def, slot)) = sorted.iter().zip(&mut widths).find(|(d, _)| d.optional)
        && let Some(&min_w) = def.steps.first()
        && avail_width - used >= min_w
    {
        *slot = Some(avail_width - used);
    }

    let mut included: Vec<(u8, FittedColumn<Id>)> = sorted
        .into_iter()
        .zip(widths)
        .filter_map(|(def, width)| {
            width.map(|w| {
                (
                    def.order,
                    FittedColumn {
                        id: def.id,
                        width: w,
                    },
                )
            })
        })
        .collect();
    included.sort_by_key(|(order, _)| *order);
    included.into_iter().map(|(_, col)| col).collect()
}

/// Returns the overview column schema, omitting [`OverviewCol::Nvlink`] when `!multi_gpu`.
#[must_use]
pub const fn overview_columns(multi_gpu: bool) -> &'static [ColumnDef<OverviewCol>] {
    overview_columns_with_media(multi_gpu, false)
}

/// Returns the overview column schema, optionally including [`OverviewCol::Enc`] and
/// [`OverviewCol::Dec`] when `show_media` is enabled.
#[must_use]
pub const fn overview_columns_with_media(
    multi_gpu: bool,
    show_media: bool,
) -> &'static [ColumnDef<OverviewCol>] {
    match (multi_gpu, show_media) {
        (true, false) => OVERVIEW_COLS_MULTI,
        (false, false) => OVERVIEW_COLS_SINGLE,
        (true, true) => OVERVIEW_COLS_MULTI_MEDIA,
        (false, true) => OVERVIEW_COLS_SINGLE_MEDIA,
    }
}

/// Returns the links view column schema, omitting [`LinksCol::Tx`] and [`LinksCol::Rx`]
/// when `!has_nvlink` (single `GPU` or `PCIe`-only cards).
#[must_use]
pub const fn links_columns(has_nvlink: bool) -> &'static [ColumnDef<LinksCol>] {
    if has_nvlink {
        LINKS_COLS
    } else {
        LINKS_COLS_NO_NVLINK
    }
}

/// Returns the processes view column schema.
#[must_use]
pub const fn processes_columns() -> &'static [ColumnDef<ProcCol>] {
    processes_columns_with_media(false)
}

/// Returns the processes view column schema, optionally including [`ProcCol::Enc`] and
/// [`ProcCol::Dec`] when `show_media` is enabled.
#[must_use]
pub const fn processes_columns_with_media(show_media: bool) -> &'static [ColumnDef<ProcCol>] {
    if show_media {
        PROC_COLS_MEDIA
    } else {
        PROC_COLS
    }
}

/// Returns the bar width for an overview ratio cell (`col_width - 6` when `col_width >= 9`).
#[must_use]
pub const fn metric_bar_width(col_width: usize) -> Option<usize> {
    if col_width >= 9 {
        Some(col_width - 6)
    } else {
        None
    }
}

/// Returns the memory cell rendering mode for `col_width`.
#[must_use]
pub const fn memory_cell_mode(col_width: usize) -> MemoryCellMode {
    if col_width >= 12 {
        MemoryCellMode::BarAndText {
            bar_width: col_width - 9,
        }
    } else if col_width >= 8 {
        MemoryCellMode::TextOnly
    } else {
        MemoryCellMode::PercentOnly
    }
}

/// Returns the `NVLink` cell rendering mode for `col_width`.
#[must_use]
pub const fn links_cell_mode(col_width: usize) -> LinksCellMode {
    if col_width >= 27 {
        LinksCellMode::BarPctAndRate
    } else if col_width >= 10 {
        LinksCellMode::BarAndPct {
            bar_width: col_width - 7,
        }
    } else {
        LinksCellMode::PctOnly
    }
}

/// Picks the first header label whose display width fits within `col_width - 1` cells.
#[must_use]
pub fn pick_header<'a>(labels: &[&'a str], col_width: usize) -> &'a str {
    if col_width == 0 {
        return "";
    }
    let max_width = col_width - 1;
    labels
        .iter()
        .copied()
        .find(|label| UnicodeWidthStr::width(*label) <= max_width)
        .unwrap_or("")
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn overview_columns_narrow_to_medium_inner_widths() {
        use OverviewCol::{Dram, Gpu, Hint, Memory, Nvlink, Power, Sm, Temp, Tensor};

        // Inner width 40: gpu, sm, ten, dram, mem, hint (numbers only).
        let c40 = fit_columns(overview_columns(true), 40);
        assert_eq!(
            c40,
            vec![
                FittedColumn { id: Gpu, width: 7 },
                FittedColumn { id: Sm, width: 5 },
                FittedColumn {
                    id: Tensor,
                    width: 5,
                },
                FittedColumn { id: Dram, width: 5 },
                FittedColumn {
                    id: Memory,
                    width: 8,
                },
                FittedColumn {
                    id: Hint,
                    width: 10,
                },
            ]
        );
        assert_eq!(metric_bar_width(5), None);
        assert_eq!(metric_bar_width(8), None);
        assert_eq!(metric_bar_width(9), Some(3));
        assert_eq!(memory_cell_mode(8), MemoryCellMode::TextOnly);
        assert_eq!(memory_cell_mode(11), MemoryCellMode::TextOnly);
        assert_eq!(
            memory_cell_mode(12),
            MemoryCellMode::BarAndText { bar_width: 3 }
        );

        // Inner width 50: adds NVLink and °C.
        let c50 = fit_columns(overview_columns(true), 50);
        assert_eq!(
            c50,
            vec![
                FittedColumn { id: Gpu, width: 7 },
                FittedColumn { id: Sm, width: 5 },
                FittedColumn {
                    id: Tensor,
                    width: 5,
                },
                FittedColumn { id: Dram, width: 5 },
                FittedColumn {
                    id: Nvlink,
                    width: 5,
                },
                FittedColumn {
                    id: Memory,
                    width: 8,
                },
                FittedColumn { id: Temp, width: 5 },
                FittedColumn {
                    id: Hint,
                    width: 10,
                },
            ]
        );

        // Inner widths 59 and 60: every non-optional column; SM bar appears (width 10 -> bar 4).
        for iw in [59, 60] {
            let cols = fit_columns(overview_columns(true), iw);
            assert_eq!(
                cols,
                vec![
                    FittedColumn { id: Gpu, width: 7 },
                    FittedColumn { id: Sm, width: 10 },
                    FittedColumn {
                        id: Tensor,
                        width: 5,
                    },
                    FittedColumn { id: Dram, width: 5 },
                    FittedColumn {
                        id: Nvlink,
                        width: 5,
                    },
                    FittedColumn {
                        id: Memory,
                        width: 6,
                    },
                    FittedColumn {
                        id: Power,
                        width: 6,
                    },
                    FittedColumn { id: Temp, width: 5 },
                    FittedColumn {
                        id: Hint,
                        width: 10,
                    },
                ],
                "iw={iw}"
            );
            assert_eq!(metric_bar_width(10), Some(4));
            assert_eq!(memory_cell_mode(6), MemoryCellMode::PercentOnly);
        }
    }

    #[test]
    fn overview_columns_wide_inner_widths_and_sparkline() {
        use OverviewCol::{Dram, Gpu, Hint, Memory, Nvlink, Power, Sm, Spark, Temp, Tensor};

        // Inner width 80: SM, Tensor, Dram, Nvlink all grown to 10 (bars appear).
        let c80 = fit_columns(overview_columns(true), 80);
        assert_eq!(
            c80,
            vec![
                FittedColumn { id: Gpu, width: 7 },
                FittedColumn { id: Sm, width: 10 },
                FittedColumn {
                    id: Tensor,
                    width: 10,
                },
                FittedColumn {
                    id: Dram,
                    width: 10,
                },
                FittedColumn {
                    id: Nvlink,
                    width: 10,
                },
                FittedColumn {
                    id: Memory,
                    width: 8,
                },
                FittedColumn {
                    id: Power,
                    width: 6,
                },
                FittedColumn { id: Temp, width: 5 },
                FittedColumn {
                    id: Hint,
                    width: 14,
                },
            ]
        );

        // Inner width 90: Memory reaches 13 -> BarAndText { bar_width: 4 }.
        let c90 = fit_columns(overview_columns(true), 90);
        let mem90 = c90.iter().find(|c| c.id == Memory).unwrap();
        assert_eq!(mem90.width, 13);
        assert_eq!(
            memory_cell_mode(mem90.width),
            MemoryCellMode::BarAndText { bar_width: 4 }
        );

        // Inner width 120: all non-optional columns at max step (total 111), Spark not yet fit (9 < 14).
        let c120 = fit_columns(overview_columns(true), 120);
        assert_eq!(
            c120,
            vec![
                FittedColumn { id: Gpu, width: 7 },
                FittedColumn { id: Sm, width: 16 },
                FittedColumn {
                    id: Tensor,
                    width: 16,
                },
                FittedColumn {
                    id: Dram,
                    width: 16,
                },
                FittedColumn {
                    id: Nvlink,
                    width: 16,
                },
                FittedColumn {
                    id: Memory,
                    width: 15,
                },
                FittedColumn {
                    id: Power,
                    width: 6,
                },
                FittedColumn { id: Temp, width: 5 },
                FittedColumn {
                    id: Hint,
                    width: 14,
                },
            ]
        );
        assert_eq!(c120.iter().map(|c| c.width).sum::<usize>(), 111);

        // Inner width 129: Spark appears and absorbs all remaining width (129 - 111 = 18).
        let c129 = fit_columns(overview_columns(true), 129);
        assert_eq!(
            c129.last(),
            Some(&FittedColumn {
                id: Spark,
                width: 18,
            })
        );
        assert_eq!(c129.iter().map(|c| c.width).sum::<usize>(), 129);
    }

    #[test]
    fn overview_single_gpu_omits_nvlink() {
        let cols = fit_columns(overview_columns(false), 140);
        assert!(!cols.iter().any(|c| c.id == OverviewCol::Nvlink));
        // Non-optional max sum without NVLink is 111 - 16 = 95, so Spark gets 140 - 95 = 45.
        assert_eq!(
            cols.last(),
            Some(&FittedColumn {
                id: OverviewCol::Spark,
                width: 45
            })
        );
    }

    #[test]
    fn links_columns_and_cell_modes() {
        use LinksCol::{Errors, Gpu, Nic, Pcie, Rx, Tx};

        let narrow = fit_columns(links_columns(true), 40);
        assert_eq!(
            narrow,
            vec![
                FittedColumn { id: Gpu, width: 6 },
                FittedColumn { id: Tx, width: 6 },
                FittedColumn { id: Rx, width: 6 },
                FittedColumn {
                    id: Pcie,
                    width: 12
                },
                FittedColumn {
                    id: Errors,
                    width: 5
                },
            ]
        );

        let mid = fit_columns(links_columns(true), 62);
        assert_eq!(
            mid,
            vec![
                FittedColumn { id: Gpu, width: 6 },
                FittedColumn { id: Tx, width: 13 },
                FittedColumn { id: Rx, width: 6 },
                FittedColumn {
                    id: Pcie,
                    width: 12
                },
                FittedColumn { id: Nic, width: 20 },
                FittedColumn {
                    id: Errors,
                    width: 5
                },
            ]
        );

        let wide = fit_columns(links_columns(true), 120);
        assert_eq!(
            wide,
            vec![
                FittedColumn { id: Gpu, width: 6 },
                FittedColumn { id: Tx, width: 27 },
                FittedColumn { id: Rx, width: 27 },
                FittedColumn {
                    id: Pcie,
                    width: 12
                },
                FittedColumn { id: Nic, width: 20 },
                FittedColumn {
                    id: Errors,
                    width: 20
                },
            ]
        );

        assert_eq!(links_cell_mode(6), LinksCellMode::PctOnly);
        assert_eq!(links_cell_mode(9), LinksCellMode::PctOnly);
        assert_eq!(LinksCellMode::PctOnly.bar_width(), None);

        assert_eq!(
            links_cell_mode(10),
            LinksCellMode::BarAndPct { bar_width: 3 }
        );
        assert_eq!(
            links_cell_mode(13),
            LinksCellMode::BarAndPct { bar_width: 6 }
        );
        assert_eq!(
            links_cell_mode(17),
            LinksCellMode::BarAndPct { bar_width: 10 }
        );
        assert_eq!(
            LinksCellMode::BarAndPct { bar_width: 6 }.bar_width(),
            Some(6)
        );

        assert_eq!(links_cell_mode(27), LinksCellMode::BarPctAndRate);
        assert_eq!(LinksCellMode::BarPctAndRate.bar_width(), Some(10));

        let no_nvlink = fit_columns(links_columns(false), 120);
        assert!(
            !no_nvlink
                .iter()
                .any(|c| matches!(c.id, LinksCol::Tx | LinksCol::Rx))
        );
    }

    #[test]
    fn generic_fit_columns_handles_edge_cases() {
        const DEFS: &[ColumnDef<u8>] = &[
            ColumnDef {
                id: 1,
                order: 2,
                priority: 1,
                steps: &[],
                flex: false,
                optional: false,
            },
            ColumnDef {
                id: 2,
                order: 1,
                priority: 0,
                steps: &[5, 5, 8],
                flex: true,
                optional: false,
            },
            ColumnDef {
                id: 3,
                order: 0,
                priority: 2,
                steps: &[4],
                flex: false,
                optional: true,
            },
        ];
        const EMPTY_OPT: &[ColumnDef<u8>] = &[ColumnDef {
            id: 9,
            order: 0,
            priority: 0,
            steps: &[],
            flex: false,
            optional: true,
        }];

        // Column 1 has empty steps (ignored); Column 2 ignores duplicate step 5, grows to 8,
        // and flexes to 15; Column 3 is optional and omitted because flex took remaining width.
        assert_eq!(
            fit_columns(DEFS, 15),
            vec![FittedColumn { id: 2, width: 15 }]
        );
        // When flex column does not fit (avail 4 < 5), optional column takes the 4 cells.
        assert_eq!(fit_columns(DEFS, 4), vec![FittedColumn { id: 3, width: 4 }]);
        // Zero width fits nothing; empty defs fits nothing; optional with empty steps is ignored.
        assert!(fit_columns(DEFS, 0).is_empty());
        assert!(fit_columns::<u8>(&[], 50).is_empty());
        assert!(fit_columns(EMPTY_OPT, 20).is_empty());
    }

    #[test]
    fn processes_columns_flex_command_absorbs_remainder() {
        let cols40 = fit_columns(processes_columns(), 40);
        // Priority 0: Pid (8) + Command (16) = 24; Priority 1: Gpu (6) = 30; Priority 2: Mem (8) = 38;
        // Step growth widens Pid from 8 -> 10 (total 40), leaving Command at 16.
        assert_eq!(
            cols40,
            vec![
                FittedColumn {
                    id: ProcCol::Pid,
                    width: 10
                },
                FittedColumn {
                    id: ProcCol::Gpu,
                    width: 6
                },
                FittedColumn {
                    id: ProcCol::Mem,
                    width: 8
                },
                FittedColumn {
                    id: ProcCol::Command,
                    width: 16
                },
            ]
        );
        assert_eq!(cols40.iter().map(|c| c.width).sum::<usize>(), 40);

        let cols42 = fit_columns(processes_columns(), 42);
        // Command is flex, absorbing the 2 leftover cells -> width 18.
        assert_eq!(
            cols42.last(),
            Some(&FittedColumn {
                id: ProcCol::Command,
                width: 18
            })
        );

        let cols120 = fit_columns(processes_columns(), 120);
        assert_eq!(cols120.len(), 9);
        assert_eq!(cols120.iter().map(|c| c.width).sum::<usize>(), 120);
        // Base steps = 8 + 7 + 12 + 6 + 8 + 6 + 6 + 7 + 16 = 76; Pid grows +2 (10), User +4 (11);
        // Command gets 16 + 38 = 54.
        assert_eq!(
            cols120[0],
            FittedColumn {
                id: ProcCol::Pid,
                width: 10
            }
        );
        assert_eq!(
            cols120[1],
            FittedColumn {
                id: ProcCol::User,
                width: 11
            }
        );
        assert_eq!(
            cols120.last(),
            Some(&FittedColumn {
                id: ProcCol::Command,
                width: 54
            })
        );
    }

    #[test]
    fn header_picker_respects_unicode_width_and_one_cell_gap() {
        assert_eq!(pick_header(&["SM active", "SM"], 10), "SM active");
        assert_eq!(pick_header(&["SM active", "SM"], 9), "SM");
        assert_eq!(pick_header(&["SM active", "SM"], 3), "SM");
        assert_eq!(pick_header(&["SM active", "SM"], 2), "");
        assert_eq!(pick_header(&["°C"], 5), "°C");
        assert_eq!(pick_header(&["°C"], 3), "°C");
        assert_eq!(pick_header(&["°C"], 2), "");
        assert_eq!(pick_header(&["°C"], 0), "");

        // Exercise every variant's header_labels across all three column enums.
        for (col, w, expected) in [
            (OverviewCol::Gpu, 7, "  GPU"),
            (OverviewCol::Sm, 10, "SM active"),
            (OverviewCol::Sm, 5, "SM"),
            (OverviewCol::Tensor, 10, "Tensor"),
            (OverviewCol::Tensor, 5, "TC"),
            (OverviewCol::Dram, 10, "HBM bw"),
            (OverviewCol::Dram, 5, "HBM"),
            (OverviewCol::Nvlink, 10, "NVLink"),
            (OverviewCol::Nvlink, 5, "NVL"),
            (OverviewCol::Memory, 8, "Memory"),
            (OverviewCol::Memory, 6, "Mem"),
            (OverviewCol::Power, 6, "Pwr"),
            (OverviewCol::Temp, 5, "°C"),
            (OverviewCol::Enc, 5, "Enc"),
            (OverviewCol::Dec, 5, "Dec"),
            (OverviewCol::Hint, 10, "Hint"),
            (OverviewCol::Spark, 20, ""),
        ] {
            assert_eq!(col.header(w), expected);
        }

        let wide_media = fit_columns(overview_columns_with_media(true, true), 120);
        assert!(wide_media.iter().any(|c| c.id == OverviewCol::Enc));
        assert!(wide_media.iter().any(|c| c.id == OverviewCol::Dec));
        let single_media = fit_columns(overview_columns_with_media(false, true), 120);
        assert!(single_media.iter().any(|c| c.id == OverviewCol::Enc));
        assert!(single_media.iter().any(|c| c.id == OverviewCol::Dec));
        assert!(!single_media.iter().any(|c| c.id == OverviewCol::Nvlink));
        let no_media = fit_columns(overview_columns_with_media(true, false), 120);
        assert!(!no_media.iter().any(|c| c.id == OverviewCol::Enc));
        assert!(!no_media.iter().any(|c| c.id == OverviewCol::Dec));

        let proc_media = fit_columns(processes_columns_with_media(true), 120);
        assert!(proc_media.iter().any(|c| c.id == ProcCol::Enc));
        assert!(proc_media.iter().any(|c| c.id == ProcCol::Dec));
        let proc_no_media = fit_columns(processes_columns_with_media(false), 120);
        assert!(!proc_no_media.iter().any(|c| c.id == ProcCol::Enc));
        assert!(!proc_no_media.iter().any(|c| c.id == ProcCol::Dec));

        for (col, w, expected) in [
            (LinksCol::Gpu, 6, "  GPU"),
            (LinksCol::Tx, 13, "NVLink tx"),
            (LinksCol::Tx, 6, "tx"),
            (LinksCol::Rx, 13, "NVLink rx"),
            (LinksCol::Rx, 6, "rx"),
            (LinksCol::Pcie, 12, "PCIe GB/s"),
            (LinksCol::Nic, 20, "NIC     GB/s"),
            (LinksCol::Errors, 5, "err"),
            (LinksCol::Errors, 20, "errors"),
        ] {
            assert_eq!(col.header(w), expected);
        }

        for (col, w, expected) in [
            (ProcCol::Pid, 8, "  PID"),
            (ProcCol::User, 7, "USER"),
            (ProcCol::Container, 12, "CONTAINER"),
            (ProcCol::Gpu, 6, "GPU"),
            (ProcCol::Mem, 8, "GPU MEM"),
            (ProcCol::GpuShare, 6, "GPU%*"),
            (ProcCol::Cpu, 6, "CPU%"),
            (ProcCol::Rss, 7, "RSS"),
            (ProcCol::Command, 16, "COMMAND"),
        ] {
            assert_eq!(col.header(w), expected);
        }
    }
}
