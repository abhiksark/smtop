// src/layout/heights.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Vertical row allocation for every view.

use super::{border_cost, detail_bordered, overview_bordered, standard_view_bordered};

/// Vertical height allocation for the overview main pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverviewHeights {
    /// Whether box borders are drawn (`2` chrome rows per box vs `1` title row).
    pub bordered: bool,
    /// Total height of the `GPU` table box (including border/title and table header).
    pub gpu_table: usize,
    /// Height of the inline `GPU` detail pane (`1` or `2` `GPU`s with `>= 10` rows left).
    pub inline_detail: usize,
    /// Total height of the elastic job-average history graph box.
    pub history: usize,
    /// Total height of the per-`GPU` timeline heat strip box.
    pub timeline_heat: usize,
    /// Height of the side-by-side host and jobs panels (`6` when shown, `0` otherwise).
    pub host_jobs_panels: usize,
    /// Height of the compact bottom host strip (`1` when shown, `0` otherwise).
    pub host_strip: usize,
}

impl OverviewHeights {
    /// Number of visible `GPU` / `MIG` data rows inside [`Self::gpu_table`].
    #[must_use]
    pub const fn visible_table_rows(&self) -> usize {
        self.gpu_table
            .saturating_sub(border_cost(self.bordered) + 1)
    }

    /// Total rows claimed across all overview sections.
    #[must_use]
    pub const fn total_rows(&self) -> usize {
        self.gpu_table
            + self.inline_detail
            + self.history
            + self.timeline_heat
            + self.host_jobs_panels
            + self.host_strip
    }
}

/// Layout mode for the bottom info section of a `GPU` detail pane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetailInfoMode {
    /// Three bordered boxes side by side (`clocks & limits`, `pipes`, `health`).
    ThreePanels,
    /// Two bordered boxes side by side (`clocks & limits`, `health`).
    TwoPanels,
    /// Three compact single-line text summaries.
    SummaryLines,
    /// Omitted when vertical space is too tight.
    None,
}

/// Vertical height allocation for a `GPU` detail pane (standalone, inline, or split).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetailHeights {
    /// Whether box borders are drawn on the graphs box (`width >= 50 && pane_height >= 14`).
    pub bordered: bool,
    /// Total height of the metric graphs box (including border/title rows).
    pub graphs_box: usize,
    /// Individual inner row heights for each displayed metric graph series.
    pub series_heights: Vec<usize>,
    /// Presentation mode for the clocks, pipes, and health section.
    pub info_mode: DetailInfoMode,
    /// Rows allocated to the info section (`9`, `3`, or `0`).
    pub info_rows: usize,
    /// Rows allocated to the bottom `"on this gpu"` process line (`1` or `0`).
    pub bottom_line: usize,
}

impl DetailHeights {
    /// Total rows claimed across all detail sections.
    #[must_use]
    pub const fn total_rows(&self) -> usize {
        self.graphs_box + self.info_rows + self.bottom_line
    }
}

/// Vertical height allocation inside the timeline view box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimelineHeights {
    /// Whether box borders are drawn (`width >= 60 && body_height >= 16`).
    pub bordered: bool,
    /// Number of `GPU`s shown in the scrolling heat band window.
    pub visible_gpus: usize,
    /// Height in rows of each visible `GPU`'s heat band (`1..=3`).
    pub gpu_row_height: usize,
    /// Height of the synchronized-idle marker row (`1` or `0`).
    pub idle_marker_row: usize,
    /// Total inner rows allocated to the job-average divider and braille graphs.
    pub avg_graphs_rows: usize,
    /// Total inner rows allocated to the host divider and 4 host lanes (`5` or `0`).
    pub host_lanes_rows: usize,
    /// Blank separator row before the pattern note (`1` or `0`).
    pub gap_row: usize,
    /// Number of wrapped pattern note lines displayed (`0..=2`).
    pub note_rows: usize,
}

impl TimelineHeights {
    /// Total outer rows consumed (box border/title + axis row + inner sections),
    /// clamped to `body_height` for tiny heights below the chrome + axis floor.
    #[must_use]
    pub const fn used_rows(&self, body_height: usize) -> usize {
        let bc = border_cost(self.bordered);
        if body_height <= bc {
            body_height
        } else {
            bc + 1
                + self.visible_gpus * self.gpu_row_height
                + self.idle_marker_row
                + self.avg_graphs_rows
                + self.host_lanes_rows
                + self.gap_row
                + self.note_rows
        }
    }
}

/// Vertical height allocation for the interconnect links view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinksHeights {
    /// Whether box borders are drawn (`width >= 60 && body_height >= 16`).
    pub bordered: bool,
    /// Total height of the per-`GPU` links table box.
    pub table_rows: usize,
    /// Total height of the selected `GPU`'s per-link vertical bars box.
    pub per_link_bars_rows: usize,
    /// Total height of the `NUMA` / `PCIe` / `NIC` topology box.
    pub topology_rows: usize,
    /// Total height of the selected `GPU`'s traffic history graphs box.
    pub traffic_history_rows: usize,
}

impl LinksHeights {
    /// Number of visible `GPU` rows inside [`Self::table_rows`].
    #[must_use]
    pub const fn visible_table_rows(&self) -> usize {
        self.table_rows
            .saturating_sub(border_cost(self.bordered) + 1)
    }

    /// Total rows claimed across all links sections.
    #[must_use]
    pub const fn total_rows(&self) -> usize {
        self.table_rows + self.per_link_bars_rows + self.topology_rows + self.traffic_history_rows
    }
}

/// Vertical height allocation inside the processes view box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessesHeights {
    /// Whether box borders are drawn (`width >= 60 && body_height >= 16`).
    pub bordered: bool,
    /// Number of visible process rows in the table window.
    pub visible_rows: usize,
    /// Rows reserved for the blank separator line plus wrapped footnote lines (`0` if omitted).
    pub footnote_rows: usize,
}

impl ProcessesHeights {
    /// Total outer rows consumed (box border/title + header row + process rows + footnote).
    #[must_use]
    pub const fn used_rows(&self, body_height: usize) -> usize {
        let bc = border_cost(self.bordered);
        if body_height <= bc {
            body_height
        } else {
            bc + 1 + self.visible_rows + self.footnote_rows
        }
    }
}

/// Allocates vertical section heights for the overview main pane.
///
/// Sections claim rows in priority order:
/// 1. `GPU` table (`total_table_rows + 1 + border_cost`, capped at `body_height`).
/// 2. Compact host strip (`1` row).
/// 3. Inline `GPU` detail (`1..=2` `GPU`s when at least `10` rows remain).
/// 4. Job-average history (`min(rem, 3 + border_cost)` when at least `2 + border_cost` remain).
/// 5. Bordered host & jobs panels (`6` rows, replacing the host strip when `width >= 90` and
///    at least `5` rows remain).
/// 6. Per-`GPU` timeline heat strip (`gpu_count + 1 + border_cost`).
/// 7. Elastic growth: `history` absorbs any remaining rows.
#[must_use]
pub fn allocate_overview(
    width: usize,
    body_height: usize,
    gpu_count: usize,
    total_table_rows: usize,
) -> OverviewHeights {
    let bordered = overview_bordered(width, body_height);
    let bc = border_cost(bordered);
    let gpu_table = total_table_rows
        .saturating_add(1)
        .saturating_add(bc)
        .min(body_height);

    let mut rem = body_height - gpu_table;
    let mut host_strip = 0;
    let mut inline_detail = 0;
    let mut history = 0;
    let mut host_jobs_panels = 0;
    let mut timeline_heat = 0;

    if rem >= 1 {
        host_strip = 1;
        rem -= 1;
    }
    if (1..=2).contains(&gpu_count) && rem >= 10 {
        inline_detail = rem;
        rem = 0;
    }
    if rem >= 2 + bc {
        history = rem.min(3 + bc);
        rem -= history;
    }
    if bordered && width >= 90 && rem >= 5 {
        host_jobs_panels = 6;
        host_strip = 0;
        rem -= 5;
    }
    if gpu_count > 0 && rem >= gpu_count.saturating_add(1).saturating_add(bc) {
        timeline_heat = gpu_count + 1 + bc;
        rem -= timeline_heat;
    }
    if history > 0 {
        history += rem;
    }

    OverviewHeights {
        bordered,
        gpu_table,
        inline_detail,
        history,
        timeline_heat,
        host_jobs_panels,
        host_strip,
    }
}

/// Allocates vertical section and per-series graph heights for a `GPU` detail pane.
///
/// Reserves `1` bottom process line, then selects [`DetailInfoMode`] (`9` rows for
/// three/two bordered panels when `width >= 96` / `>= 64`, or `3` summary lines, each
/// preserving at least `5 + border_cost` rows for graphs). Remaining inner graph rows
/// are distributed round-robin across up to `series_count` series (`max(10, ceil(avail / ns))`
/// cap), leaving zero dead rows.
#[must_use]
pub fn allocate_detail(width: usize, pane_height: usize, series_count: usize) -> DetailHeights {
    let bordered = detail_bordered(width, pane_height);
    let bc = border_cost(bordered);
    let bottom_line = usize::from(pane_height >= 1);
    let mut rem = pane_height - bottom_line;
    let min_graphs = 5 + bc;

    let (info_mode, info_rows) = if bordered && width >= 64 && rem >= min_graphs + 9 {
        let mode = if width >= 96 {
            DetailInfoMode::ThreePanels
        } else {
            DetailInfoMode::TwoPanels
        };
        (mode, 9)
    } else if rem >= min_graphs + 3 {
        (DetailInfoMode::SummaryLines, 3)
    } else {
        (DetailInfoMode::None, 0)
    };
    rem -= info_rows;

    if series_count == 0 || rem <= bc {
        let graphs_box = if series_count == 0 { 0 } else { rem };
        return DetailHeights {
            bordered,
            graphs_box,
            series_heights: Vec::new(),
            info_mode,
            info_rows,
            bottom_line,
        };
    }

    let avail = rem - bc;
    let ns = avail.min(series_count);
    let base = avail / ns;
    let extra = avail % ns;
    let series_heights: Vec<usize> = (0..ns).map(|i| base + usize::from(i < extra)).collect();
    let graphs_box = avail + bc;

    DetailHeights {
        bordered,
        graphs_box,
        series_heights,
        info_mode,
        info_rows,
        bottom_line,
    }
}

/// Allocates vertical section heights for the timeline view.
///
/// Inside the outer box (after `border_cost` and `1` time-axis row), rows are claimed by:
/// 1. Visible `GPU` rows (`min(rem, gpu_count)`).
/// 2. Synchronized-idle marker row (`1` when `has_idle_markers`).
/// 3. Pattern note (`min(note_line_count, 2, rem)`).
/// 4. Host lanes (`5` rows: divider + 4 lanes).
/// 5. Blank separator row before the note (`1` when `note_rows > 0`).
/// 6. Taller `GPU` heat bands (up to `3` rows per `GPU` when all `GPU`s fit).
/// 7. Job-average graphs (`rem` when `rem >= 3`).
#[must_use]
pub fn allocate_timeline(
    width: usize,
    body_height: usize,
    gpu_count: usize,
    has_idle_markers: bool,
    note_line_count: usize,
) -> TimelineHeights {
    let bordered = standard_view_bordered(width, body_height);
    let bc = border_cost(bordered);
    let mut rem = body_height.saturating_sub(bc + 1);

    let visible_gpus = rem.min(gpu_count);
    rem -= visible_gpus;

    let idle_marker_row = usize::from(has_idle_markers && rem >= 1);
    rem -= idle_marker_row;

    let note_rows = note_line_count.min(2).min(rem);
    rem -= note_rows;

    let host_lanes_rows = if rem >= 5 { 5 } else { 0 };
    rem -= host_lanes_rows;

    let gap_row = usize::from(note_rows > 0 && rem >= 1);
    rem -= gap_row;

    let gpu_row_height = if gpu_count > 0 && visible_gpus == gpu_count {
        (1 + rem / gpu_count).clamp(1, 3)
    } else {
        1
    };
    rem -= (gpu_row_height - 1) * visible_gpus;

    let avg_graphs_rows = if rem >= 3 { rem } else { 0 };

    TimelineHeights {
        bordered,
        visible_gpus,
        gpu_row_height,
        idle_marker_row,
        avg_graphs_rows,
        host_lanes_rows,
        gap_row,
        note_rows,
    }
}

/// Allocates vertical section heights for the links view.
///
/// Sections claim rows in priority order:
/// 1. Per-`GPU` links table (`gpu_count + 1 + border_cost`, capped at `body_height`).
/// 2. Per-link vertical bars (`4 + border_cost` when `has_nvlink && gpu_count > 1`).
/// 3. `NUMA` / `PCIe` / `NIC` topology (`(3 if gpu_count >= 8 else 2) + border_cost`).
/// 4. Extra height for per-link bars (up to `4` rows).
/// 5. Traffic history graphs (`rem` when `rem >= 2 + border_cost`); otherwise per-link bars
///    absorb any remaining rows.
#[must_use]
pub fn allocate_links(
    width: usize,
    body_height: usize,
    gpu_count: usize,
    has_nvlink: bool,
) -> LinksHeights {
    let bordered = standard_view_bordered(width, body_height);
    let bc = border_cost(bordered);
    let table_rows = gpu_count
        .saturating_add(1)
        .saturating_add(bc)
        .min(body_height);
    let mut rem = body_height - table_rows;

    let mut per_link_bars_rows = 0;
    if has_nvlink && gpu_count > 1 && rem >= 4 + bc {
        per_link_bars_rows = 4 + bc;
        rem -= per_link_bars_rows;
    }

    let topo_content = if gpu_count >= 8 { 3 } else { 2 };
    let mut topology_rows = 0;
    if rem >= topo_content + bc {
        topology_rows = topo_content + bc;
        rem -= topology_rows;
    }

    if per_link_bars_rows > 0 {
        let add = rem.min(4);
        per_link_bars_rows += add;
        rem -= add;
    }

    let traffic_history_rows = if rem >= 2 + bc { rem } else { 0 };
    rem -= traffic_history_rows;

    if per_link_bars_rows > 0 {
        per_link_bars_rows += rem;
    }

    LinksHeights {
        bordered,
        table_rows,
        per_link_bars_rows,
        topology_rows,
        traffic_history_rows,
    }
}

/// Allocates vertical section heights for the processes view.
///
/// Fits as many `process_row_count` rows as possible after `border_cost` and `1` table header
/// row, then includes `footnote_line_count + 1` rows (a blank separator line plus the wrapped
/// footnote) when `footnote_line_count > 0` and space remains.
#[must_use]
pub fn allocate_processes(
    width: usize,
    body_height: usize,
    process_row_count: usize,
    footnote_line_count: usize,
) -> ProcessesHeights {
    let bordered = standard_view_bordered(width, body_height);
    let bc = border_cost(bordered);
    let mut rem = body_height.saturating_sub(bc + 1);

    let visible_rows = rem.min(process_row_count);
    rem -= visible_rows;

    let footnote_rows = if footnote_line_count > 0 && rem >= footnote_line_count.saturating_add(1) {
        footnote_line_count + 1
    } else {
        0
    };

    ProcessesHeights {
        bordered,
        visible_rows,
        footnote_rows,
    }
}

/// Splits `inner_rows` across up to `max_series` stacked braille graphs (at most one series per
/// `4` rows, with at least `1` series when `inner_rows > 0 && max_series > 0`).
///
/// Any remainder `inner_rows % count` is added to the first series.
#[must_use]
pub fn split_graph_stack(inner_rows: usize, max_series: usize) -> Vec<usize> {
    if inner_rows == 0 || max_series == 0 {
        return Vec::new();
    }
    let count = (inner_rows / 4).clamp(1, max_series);
    let base = inner_rows / count;
    let rem = inner_rows % count;
    (0..count)
        .map(|i| if i == 0 { base + rem } else { base })
        .collect()
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn overview_inline_detail_for_one_or_two_gpus() {
        // 2 GPUs at 80x24 (body_height = 21, bordered = true, bc = 2):
        // gpu_table = 2 + 1 + 2 = 5, rem = 16 -> strip = 1, rem = 15 >= 10 -> inline_detail = 15!
        let h = allocate_overview(80, 21, 2, 2);
        assert!(h.bordered);
        assert_eq!(h.gpu_table, 5);
        assert_eq!(h.inline_detail, 15);
        assert_eq!(h.host_strip, 1);
        assert_eq!(h.history, 0);
        assert_eq!(h.total_rows(), 21);

        // Degenerate zero-height and zero-GPU inputs stay safe and bounded.
        let z = allocate_overview(80, 0, 0, 0);
        assert_eq!(z.total_rows(), 0);
        let z_gpus = allocate_overview(100, 30, 0, 0);
        assert_eq!(z_gpus.inline_detail, 0);
        assert_eq!(z_gpus.timeline_heat, 0);
        assert!(z_gpus.total_rows() <= 30);
    }

    #[test]
    fn overview_elastic_history_and_panels_for_eight_gpus() {
        // 8 GPUs at 120x36 (body_height = 33, bordered = true, bc = 2):
        // gpu_table = 8 + 1 + 2 = 11, rem = 22
        // strip = 1 (rem = 21)
        // history initial = min(21, 5) = 5 (rem = 16)
        // bordered && w >= 90 && rem >= 5 -> panels = 6, strip = 0 (rem = 11)
        // rem >= 8 + 1 + 2 = 11 -> timeline_heat = 11 (rem = 0)
        // history += 0 -> 5
        let h = allocate_overview(120, 33, 8, 8);
        assert_eq!(
            h,
            OverviewHeights {
                bordered: true,
                gpu_table: 11,
                inline_detail: 0,
                history: 5,
                timeline_heat: 11,
                host_jobs_panels: 6,
                host_strip: 0,
            }
        );
        assert_eq!(h.total_rows(), 33);

        // Taller terminal (120x56 -> body_height = 53): history absorbs all extra 20 rows -> 25.
        let tall = allocate_overview(120, 53, 8, 8);
        assert_eq!(tall.history, 25);
        assert_eq!(tall.total_rows(), 53);
    }

    #[test]
    fn detail_modes_and_round_robin_series_distribution() {
        // 120x36 (pane_height = 33, bordered = true, bc = 2):
        // rem = 32, minG = 7, rem - 7 = 25 >= 9 && w >= 96 -> ThreePanels (9 rows), rem = 23.
        // avail = 23 - 2 = 21 across 5 series -> [5, 4, 4, 4, 4].
        let d3 = allocate_detail(120, 33, 5);
        assert_eq!(d3.info_mode, DetailInfoMode::ThreePanels);
        assert_eq!(d3.info_rows, 9);
        assert_eq!(d3.series_heights, vec![5, 4, 4, 4, 4]);
        assert_eq!(d3.graphs_box, 23);
        assert_eq!(d3.bottom_line, 1);
        assert_eq!(d3.total_rows(), 33);

        // 80x28 (pane_height = 25, w = 80 in 64..96) -> TwoPanels.
        let d2 = allocate_detail(80, 25, 5);
        assert_eq!(d2.info_mode, DetailInfoMode::TwoPanels);
        assert_eq!(d2.info_rows, 9);
        assert_eq!(d2.total_rows(), 25);

        // 55x16 (pane_height = 13 -> unbordered bc = 1, rem = 12, minG = 6, 12 - 6 >= 3) -> SummaryLines.
        let ds = allocate_detail(55, 13, 5);
        assert!(!ds.bordered);
        assert_eq!(ds.info_mode, DetailInfoMode::SummaryLines);
        assert_eq!(ds.info_rows, 3);
        assert_eq!(ds.total_rows(), 13);

        // Very tall pane (120x80 -> pane_height = 77): cap lifts above 10 so zero dead rows remain!
        let dtall = allocate_detail(120, 77, 5);
        assert_eq!(dtall.total_rows(), 77);
        assert!(dtall.series_heights.iter().all(|&h| h >= 13));

        // Verify exact equivalence with step-by-step capped round-robin across 1..=80.
        for avail in 1..=80_usize {
            for series_count in 1..=6_usize {
                let d = allocate_detail(45, avail + 2, series_count); // unbordered (w=45): bc=1, bottom=1
                let g_avail = d.graphs_box - 1;
                let ns = g_avail.min(series_count);
                let mut expected = vec![1_usize; ns];
                let cap = 10.max(g_avail.div_ceil(ns));
                let mut left = g_avail - ns;
                let mut i = 0;
                while left > 0 {
                    if expected[i] < cap {
                        expected[i] += 1;
                        left -= 1;
                    }
                    i = (i + 1) % ns;
                }
                assert_eq!(d.series_heights, expected);
            }
        }

        // Degenerate zero/tiny heights and zero series.
        let dz = allocate_detail(80, 0, 5);
        assert_eq!(dz.total_rows(), 0);
        assert!(dz.series_heights.is_empty());

        let d1 = allocate_detail(45, 2, 5);
        assert_eq!(d1.graphs_box, 1);
        assert_eq!(d1.bottom_line, 1);
        assert!(d1.series_heights.is_empty());

        let d_no_series = allocate_detail(80, 20, 0);
        assert_eq!(d_no_series.graphs_box, 0);
        assert!(d_no_series.series_heights.is_empty());
    }

    #[test]
    fn timeline_priority_allocation() {
        // 120x36 (body_height = 33, bordered = true, bc = 2), 8 GPUs, markers = true, 2 note lines:
        let tl = allocate_timeline(120, 33, 8, true, 3);
        assert_eq!(
            tl,
            TimelineHeights {
                bordered: true,
                visible_gpus: 8,
                gpu_row_height: 2,
                idle_marker_row: 1,
                avg_graphs_rows: 5,
                host_lanes_rows: 5,
                gap_row: 1,
                note_rows: 2,
            }
        );
        assert_eq!(tl.used_rows(33), 33);

        // Degenerate tiny height and 0 GPUs.
        let tiny = allocate_timeline(40, 1, 0, false, 0);
        assert_eq!(tiny.used_rows(1), 1);
        assert_eq!(tiny.visible_gpus, 0);
        assert_eq!(tiny.gpu_row_height, 1);
    }

    #[test]
    fn links_elastic_per_link_bars_and_traffic_history() {
        let lk = allocate_links(120, 33, 8, true);
        assert_eq!(
            lk,
            LinksHeights {
                bordered: true,
                table_rows: 11,
                per_link_bars_rows: 10,
                topology_rows: 5,
                traffic_history_rows: 7,
            }
        );
        assert_eq!(lk.total_rows(), 33);

        // When traffic_history does not fit (R = 3 < 2 + bc = 4), per_link_bars absorbs remainder.
        let lk_absorb = allocate_links(120, 29, 8, true);
        assert_eq!(lk_absorb.traffic_history_rows, 0);
        assert_eq!(lk_absorb.per_link_bars_rows, 13);
        assert_eq!(lk_absorb.total_rows(), 29);

        // Single GPU omits per_link_bars.
        let lk1 = allocate_links(120, 25, 1, false);
        assert_eq!(lk1.per_link_bars_rows, 0);
        assert_eq!(lk1.topology_rows, 4);
        assert_eq!(lk1.total_rows(), 25);

        // Multi-GPU PCIe node (!has_nvlink) omits per_link_bars and expands traffic_history.
        let lk_pcie = allocate_links(120, 33, 8, false);
        assert_eq!(lk_pcie.per_link_bars_rows, 0);
        assert_eq!(lk_pcie.topology_rows, 5);
        assert_eq!(lk_pcie.traffic_history_rows, 17);
        assert_eq!(lk_pcie.total_rows(), 33);
    }

    #[test]
    fn processes_rows_and_footnote_allocation() {
        let p = allocate_processes(80, 21, 10, 2);
        assert!(p.bordered);
        assert_eq!(p.visible_rows, 10);
        assert_eq!(p.footnote_rows, 3);
        assert!(p.used_rows(21) <= 21);

        // When process list fills space, footnote is omitted.
        let p_tight = allocate_processes(80, 21, 17, 2);
        assert_eq!(p_tight.visible_rows, 17);
        assert_eq!(p_tight.footnote_rows, 0);

        // Zero footnote lines allocates 0 footnote rows.
        let p_no_fn = allocate_processes(80, 21, 5, 0);
        assert_eq!(p_no_fn.footnote_rows, 0);

        // Tiny body height <= border_cost.
        let p_tiny = allocate_processes(40, 1, 5, 1);
        assert_eq!(p_tiny.used_rows(1), 1);
        assert_eq!(p_tiny.visible_rows, 0);
    }

    #[test]
    fn split_graph_stack_splits_every_four_rows_with_first_taking_remainder() {
        assert!(split_graph_stack(0, 3).is_empty());
        assert!(split_graph_stack(8, 0).is_empty());
        assert_eq!(split_graph_stack(3, 3), vec![3]);
        assert_eq!(split_graph_stack(4, 3), vec![4]);
        assert_eq!(split_graph_stack(7, 3), vec![7]);
        assert_eq!(split_graph_stack(8, 3), vec![4, 4]);
        assert_eq!(split_graph_stack(11, 3), vec![6, 5]);
        assert_eq!(split_graph_stack(13, 3), vec![5, 4, 4]);
        assert_eq!(split_graph_stack(25, 3), vec![9, 8, 8]);
    }
}
