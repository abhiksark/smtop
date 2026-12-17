// src/layout/mod.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Pure terminal-independent responsive layout geometry: frame sizing,
//! priority-stepped column fitting, height allocation, and scrolling.

pub mod columns;
pub mod heights;
pub mod scroll;

pub use columns::{
    ColumnDef, FittedColumn, LinksCellMode, LinksCol, MemoryCellMode, OverviewCol, ProcCol,
    fit_columns, links_cell_mode, links_columns, memory_cell_mode, metric_bar_width,
    overview_columns, overview_columns_with_media, pick_header, processes_columns,
    processes_columns_with_media,
};
pub use heights::{
    DetailHeights, DetailInfoMode, LinksHeights, OverviewHeights, ProcessesHeights,
    TimelineHeights, allocate_detail, allocate_links, allocate_overview, allocate_processes,
    allocate_timeline, split_graph_stack,
};
pub use scroll::{scrollbar_thumb, window_start};

/// Minimum terminal width in columns before the too-small notice is shown.
pub const MIN_WIDTH: usize = 40;

/// Minimum terminal height in rows before the too-small notice is shown.
pub const MIN_HEIGHT: usize = 10;

/// Number of fixed chrome rows (header bar, alert strip, and key footer).
pub const CHROME_ROWS: usize = 3;

/// Active screen view identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewId {
    /// Primary `GPU` table, job history, timeline strip, and host summary (`1`).
    Overview,
    /// Per-`GPU` metric heat bands, idle markers, and host lanes (`2`).
    Timeline,
    /// `NVLink`, `PCIe`, and `NIC` throughput, per-link bars, and topology (`3`).
    Links,
    /// `GPU` processes and job trees (`4`).
    Processes,
    /// Single-`GPU` deep-dive graphs, clocks, pipes, and health (`Enter`).
    Detail,
    /// Bottleneck rule explanation and counter medians (`?`).
    Why,
    /// Full-sentence active alerts list (`a`).
    Alerts,
}

/// Horizontal split geometry for the wide multi-`GPU` overview screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverviewSplit {
    /// Columns assigned to the left overview pane (`96..=118`).
    pub left_width: usize,
    /// Columns assigned to the right `GPU` detail pane (`width - left_width`).
    pub right_width: usize,
}

/// Returns `true` when the terminal `(width, height)` is below [`MIN_WIDTH`] × [`MIN_HEIGHT`].
#[must_use]
pub const fn is_too_small(width: usize, height: usize) -> bool {
    width < MIN_WIDTH || height < MIN_HEIGHT
}

/// Returns the body height available below the header and alert line and above the footer
/// (`screen_height.saturating_sub(CHROME_ROWS)`).
#[must_use]
pub const fn body_height(screen_height: usize) -> usize {
    screen_height.saturating_sub(CHROME_ROWS)
}

/// Returns `true` when the overview main pane draws box borders (`width >= 60 && body_height >= 20`).
#[must_use]
pub const fn overview_bordered(width: usize, body_height: usize) -> bool {
    width >= 60 && body_height >= 20
}

/// Returns `true` when a `GPU` detail pane draws box borders (`width >= 50 && pane_height >= 14`).
#[must_use]
pub const fn detail_bordered(width: usize, pane_height: usize) -> bool {
    width >= 50 && pane_height >= 14
}

/// Returns `true` when timeline, links, processes, why, or alerts panes draw box borders
/// (`width >= 60 && body_height >= 16`).
#[must_use]
pub const fn standard_view_bordered(width: usize, body_height: usize) -> bool {
    width >= 60 && body_height >= 16
}

/// Returns `true` when `view` draws box borders at pane dimensions `(width, pane_body_height)`.
///
/// Here `pane_body_height` is the height passed into the view's layout (`screen_height - 3` for
/// full-screen views, or the sub-pane height for inline/split [`ViewId::Detail`]).
#[must_use]
pub const fn is_bordered(view: ViewId, width: usize, pane_body_height: usize) -> bool {
    match view {
        ViewId::Overview => overview_bordered(width, pane_body_height),
        ViewId::Detail => detail_bordered(width, pane_body_height),
        ViewId::Timeline | ViewId::Links | ViewId::Processes | ViewId::Why | ViewId::Alerts => {
            standard_view_bordered(width, pane_body_height)
        }
    }
}

/// Returns `true` when a full-screen `view` draws box borders at terminal size
/// `(screen_width, screen_height)`.
///
/// Subtracts [`CHROME_ROWS`] (`3`) from `screen_height` and delegates to [`is_bordered`].
/// In split-screen overview (`screen_width >= 170` with more than `2` `GPU`s), check
/// [`overview_bordered`] and [`detail_bordered`] on the left and right split widths separately.
#[must_use]
pub const fn is_screen_bordered(view: ViewId, screen_width: usize, screen_height: usize) -> bool {
    is_bordered(view, screen_width, body_height(screen_height))
}

/// Vertical row cost of a box frame: `2` when bordered (top + bottom border),
/// or `1` when borderless (title rule line only).
#[must_use]
pub const fn border_cost(bordered: bool) -> usize {
    if bordered { 2 } else { 1 }
}

/// Horizontal content width inside a box of `width` columns (`width - 2` when bordered, else `width`).
#[must_use]
pub const fn inner_width(width: usize, bordered: bool) -> usize {
    if bordered {
        width.saturating_sub(2)
    } else {
        width
    }
}

/// Vertical content height inside a box of `height` rows (`height - border_cost(bordered)`).
#[must_use]
pub const fn inner_height(height: usize, bordered: bool) -> usize {
    height.saturating_sub(border_cost(bordered))
}

/// Computes the overview split-screen geometry when `width >= 170 && gpu_count > 2`.
///
/// The left pane receives `round(width * 0.55)` clamped to `96..=118`, and the right
/// detail pane receives `width - left_width`.
#[must_use]
pub const fn overview_split(width: usize, gpu_count: usize) -> Option<OverviewSplit> {
    if width >= 170 && gpu_count > 2 {
        let raw = (width.saturating_mul(55) + 50) / 100;
        let left_width = if raw < 96 {
            96
        } else if raw > 118 {
            118
        } else {
            raw
        };
        Some(OverviewSplit {
            left_width,
            right_width: width - left_width,
        })
    } else {
        None
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    const SWEEP_WIDTHS: [usize; 32] = [
        40, 41, 47, 53, 59, 60, 61, 67, 73, 79, 80, 85, 89, 90, 95, 96, 97, 103, 110, 119, 120,
        129, 130, 140, 150, 160, 169, 170, 171, 185, 200, 220,
    ];

    const SWEEP_HEIGHTS: [usize; 17] = [
        10, 11, 12, 13, 15, 17, 19, 20, 21, 24, 28, 32, 36, 40, 48, 56, 60,
    ];

    #[test]
    fn frame_minimums_and_border_thresholds() {
        assert!(is_too_small(39, 10));
        assert!(is_too_small(40, 9));
        assert!(!is_too_small(40, 10));

        assert_eq!(body_height(10), 7);
        assert_eq!(body_height(2), 0);
        assert_eq!(border_cost(true), 2);
        assert_eq!(border_cost(false), 1);
        assert_eq!(inner_width(60, true), 58);
        assert_eq!(inner_width(59, false), 59);
        assert_eq!(inner_width(1, true), 0);
        assert_eq!(inner_height(10, true), 8);
        assert_eq!(inner_height(10, false), 9);

        // Overview: pane width >= 60 && body_height >= 20 (screen_height >= 23).
        assert!(!is_bordered(ViewId::Overview, 60, 19));
        assert!(!is_bordered(ViewId::Overview, 59, 20));
        assert!(is_bordered(ViewId::Overview, 60, 20));
        assert!(!is_screen_bordered(ViewId::Overview, 60, 22));
        assert!(is_screen_bordered(ViewId::Overview, 60, 23));

        // Detail: pane width >= 50 && pane_height >= 14 (standalone screen_height >= 17).
        assert!(!is_bordered(ViewId::Detail, 50, 13));
        assert!(!is_bordered(ViewId::Detail, 49, 14));
        assert!(is_bordered(ViewId::Detail, 50, 14));
        assert!(!is_screen_bordered(ViewId::Detail, 50, 16));
        assert!(is_screen_bordered(ViewId::Detail, 50, 17));

        // Standard views: width >= 60 && body_height >= 16 (screen_height >= 19).
        for view in [
            ViewId::Timeline,
            ViewId::Links,
            ViewId::Processes,
            ViewId::Why,
            ViewId::Alerts,
        ] {
            assert!(!is_bordered(view, 60, 15));
            assert!(!is_bordered(view, 59, 16));
            assert!(is_bordered(view, 60, 16));
            assert!(!is_screen_bordered(view, 60, 18));
            assert!(is_screen_bordered(view, 60, 19));
        }
    }

    #[test]
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn overview_split_geometry_and_rounding() {
        assert_eq!(overview_split(169, 8), None);
        assert_eq!(overview_split(200, 1), None);
        assert_eq!(overview_split(200, 2), None);

        // 170 * 0.55 = 93.5 -> clamped to 96, right = 74.
        assert_eq!(
            overview_split(170, 4),
            Some(OverviewSplit {
                left_width: 96,
                right_width: 74,
            })
        );
        // 190 * 0.55 = 104.5 -> rounds half-up to 105, right = 85.
        assert_eq!(
            overview_split(190, 8),
            Some(OverviewSplit {
                left_width: 105,
                right_width: 85,
            })
        );
        // 200 * 0.55 = 110 -> left = 110, right = 90.
        assert_eq!(
            overview_split(200, 8),
            Some(OverviewSplit {
                left_width: 110,
                right_width: 90,
            })
        );
        // 220 * 0.55 = 121 -> clamped to 118, right = 102.
        assert_eq!(
            overview_split(220, 8),
            Some(OverviewSplit {
                left_width: 118,
                right_width: 102,
            })
        );

        // Exact match with f64 0.55 rounding across all wide terminal widths.
        for w in 170..=320_usize {
            let split = overview_split(w, 8).unwrap();
            let float_left = ((w as f64 * 0.55).round() as usize).clamp(96, 118);
            assert_eq!(split.left_width, float_left, "w={w}");
            assert_eq!(split.left_width + split.right_width, w, "w={w}");
        }
    }

    fn assert_overview_grid_cell(w: usize, h: usize, gpu_count: usize, mig: bool) {
        let total_table_rows = if mig { gpu_count + 14 } else { gpu_count };
        let detail_series = if gpu_count > 1 { 5 } else { 4 };
        let selections = [0, gpu_count / 2, gpu_count - 1];
        let bh = body_height(h);

        let (pane_width, right_width) = match overview_split(w, gpu_count) {
            Some(sp) => {
                assert_eq!(sp.left_width + sp.right_width, w);
                assert!((96..=118).contains(&sp.left_width));
                (sp.left_width, Some(sp.right_width))
            }
            None => (w, None),
        };

        let ov = allocate_overview(pane_width, bh, gpu_count, total_table_rows);
        assert!(
            ov.total_rows() <= bh,
            "overview overflow w={w} h={h} gpus={gpu_count} mig={mig}: {ov:?}"
        );
        assert!(
            bh - ov.total_rows() <= 3,
            "overview dead rows > 3 at w={w} h={h} gpus={gpu_count} mig={mig}: {ov:?}"
        );
        let ov_vis = ov.visible_table_rows();
        assert!(ov_vis >= 1);

        let table_inner_width = inner_width(pane_width, ov.bordered);
        let ov_cols = fit_columns(overview_columns(gpu_count > 1), table_inner_width);
        assert!(!ov_cols.is_empty());
        assert!(ov_cols.iter().map(|c| c.width).sum::<usize>() <= table_inner_width);

        for &sel in &selections {
            let sel_row_idx = if mig {
                match sel {
                    0 => 0,
                    1 => 8,
                    g => g + 14,
                }
            } else {
                sel
            };
            let st = window_start(total_table_rows, ov_vis, sel_row_idx);
            let shown = ov_vis.min(total_table_rows);
            assert!((st..st + shown).contains(&sel_row_idx));
        }

        if ov.inline_detail > 0 {
            let idet = allocate_detail(pane_width, ov.inline_detail, detail_series);
            assert_eq!(idet.total_rows(), ov.inline_detail);
            assert!(!idet.series_heights.is_empty());
        }
        if let Some(rw) = right_width {
            let sdet = allocate_detail(rw, bh, detail_series);
            assert_eq!(sdet.total_rows(), bh);
            assert!(!sdet.series_heights.is_empty());
        }
    }

    fn assert_secondary_views_grid_cell(w: usize, h: usize, gpu_count: usize, mig: bool) {
        let detail_series = if gpu_count > 1 { 5 } else { 4 };
        let selections = [0, gpu_count / 2, gpu_count - 1];
        let bh = body_height(h);

        // Detail standalone.
        let det = allocate_detail(w, bh, detail_series);
        assert_eq!(det.total_rows(), bh);
        assert_eq!(
            det.graphs_box,
            det.series_heights.iter().sum::<usize>() + border_cost(det.bordered)
        );

        // Timeline across idle-marker and pattern-note combinations.
        for has_markers in [false, true] {
            for note_lines in [0_usize, 1, 3] {
                let tl = allocate_timeline(w, bh, gpu_count, has_markers, note_lines);
                let used = tl.used_rows(bh);
                assert!(used <= bh);
                assert!(
                    bh - used <= 3,
                    "timeline dead rows > 3 at w={w} h={h} gpus={gpu_count}: {tl:?}"
                );
                assert!(tl.visible_gpus >= 1);
                for &sel in &selections {
                    let st = window_start(gpu_count, tl.visible_gpus, sel);
                    let shown = tl.visible_gpus.min(gpu_count);
                    assert!((st..st + shown).contains(&sel));
                }
            }
        }

        // Links (both NVLink and multi-GPU PCIe / no-NVLink configurations).
        for has_nvlink in [false, gpu_count > 1] {
            let lk = allocate_links(w, bh, gpu_count, has_nvlink);
            assert!(lk.total_rows() <= bh);
            assert!(
                bh - lk.total_rows() <= 3,
                "links dead rows > 3 at w={w} h={h} gpus={gpu_count} nv={has_nvlink}: {lk:?}"
            );
            let lk_vis = lk.visible_table_rows();
            assert!(lk_vis >= 1);
            let lk_iw = inner_width(w, lk.bordered);
            let lk_cols = fit_columns(links_columns(has_nvlink), lk_iw);
            assert!(!lk_cols.is_empty());
            assert!(lk_cols.iter().map(|c| c.width).sum::<usize>() <= lk_iw);
            for &sel in &selections {
                let st = window_start(gpu_count, lk_vis, sel);
                let shown = lk_vis.min(gpu_count);
                assert!((st..st + shown).contains(&sel));
            }
        }

        // Processes.
        let proc_count = if mig { 24 } else { gpu_count + 2 };
        let pr = allocate_processes(w, bh, proc_count, 2);
        assert!(pr.used_rows(bh) <= bh);
        assert!(pr.visible_rows >= 1);
        let pr_iw = inner_width(w, pr.bordered);
        let pr_cols = fit_columns(processes_columns(), pr_iw);
        assert!(!pr_cols.is_empty());
        assert_eq!(pr_cols.iter().map(|c| c.width).sum::<usize>(), pr_iw);
    }

    #[test]
    fn grid_sweep_invariants_across_all_sizes_and_gpu_configurations() {
        let configs = [
            (1_usize, false),
            (2, false),
            (4, false),
            (8, false),
            (8, true),
        ];
        for (gpu_count, mig) in configs {
            for &w in &SWEEP_WIDTHS {
                for &h in &SWEEP_HEIGHTS {
                    assert!(!is_too_small(w, h));
                    assert_overview_grid_cell(w, h, gpu_count, mig);
                    assert_secondary_views_grid_cell(w, h, gpu_count, mig);
                }
            }
        }
    }
}
