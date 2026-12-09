// src/layout/scroll.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Scrolling window calculation and scrollbar thumb placement.

use std::ops::Range;

/// Computes the starting row index of a scrolling window of `visible` rows
/// over `total` items, centered around `selected`.
///
/// Returns `0` when all rows fit (`visible >= total`).
#[must_use]
pub const fn window_start(total: usize, visible: usize, selected: usize) -> usize {
    if visible >= total {
        0
    } else {
        let centered = selected.saturating_sub(visible / 2);
        let max_start = total - visible;
        if centered < max_start {
            centered
        } else {
            max_start
        }
    }
}

/// Computes the scrollbar thumb row range inside `0..track_height`.
///
/// Returns `None` when no scrolling occurs (`total <= visible`) or when
/// `track_height == 0`. Otherwise returns a non-empty range `t0..t1` clamped
/// within `0..track_height`.
#[must_use]
pub fn scrollbar_thumb(
    start: usize,
    visible: usize,
    total: usize,
    track_height: usize,
) -> Option<Range<usize>> {
    if total <= visible || track_height == 0 {
        return None;
    }
    let clamped_start = start.min(total - visible);
    let tot = total as u128;
    let th = track_height as u128;
    let vis = visible as u128;

    let rounded_len = usize::try_from((vis * th * 2 + tot) / (tot * 2)).unwrap_or(track_height);
    let thumb_len = rounded_len.clamp(1, track_height);
    let raw_t0 = usize::try_from((clamped_start as u128 * th) / tot).unwrap_or(track_height);
    let t0 = raw_t0.min(track_height - thumb_len);
    Some(t0..t0 + thumb_len)
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn window_start_returns_zero_when_all_rows_fit() {
        assert_eq!(window_start(0, 0, 0), 0);
        assert_eq!(window_start(5, 5, 0), 0);
        assert_eq!(window_start(5, 5, 4), 0);
        assert_eq!(window_start(5, 10, 3), 0);
    }

    #[test]
    fn window_start_centers_selection_and_clamps_to_bounds() {
        // Near start: clamped at 0.
        assert_eq!(window_start(22, 10, 0), 0);
        assert_eq!(window_start(22, 10, 4), 0);
        // Middle: centered around selected - visible / 2.
        assert_eq!(window_start(22, 10, 8), 3);
        assert_eq!(window_start(22, 9, 8), 4);
        // Near end: clamped at total - visible.
        assert_eq!(window_start(22, 10, 19), 12);
        assert_eq!(window_start(22, 10, 21), 12);
        // Out-of-range selected still clamps safely to total - visible.
        assert_eq!(window_start(22, 10, 99), 12);
    }

    #[test]
    fn window_always_contains_selected_row() {
        for total in 1..=30 {
            for visible in 1..=30 {
                for selected in 0..total {
                    let start = window_start(total, visible, selected);
                    let shown = visible.min(total);
                    assert!(
                        start + shown <= total,
                        "total={total} visible={visible} selected={selected} start={start}"
                    );
                    assert!(
                        (start..start + shown).contains(&selected),
                        "selected {selected} missing from {start}..{}",
                        start + shown
                    );
                }
            }
        }
    }

    #[test]
    fn scrollbar_thumb_none_when_unscrolled_or_zero_track() {
        assert_eq!(scrollbar_thumb(0, 10, 10, 10), None);
        assert_eq!(scrollbar_thumb(0, 12, 10, 10), None);
        assert_eq!(scrollbar_thumb(0, 0, 0, 10), None);
        assert_eq!(scrollbar_thumb(0, 5, 10, 0), None);
    }

    #[test]
    fn scrollbar_thumb_positions_and_clamps_within_track() {
        // Top of list: 10 visible out of 20 on a 10-row track -> 0..5.
        assert_eq!(scrollbar_thumb(0, 10, 20, 10), Some(0..5));
        // Middle of list: start 5 -> 2..7.
        assert_eq!(scrollbar_thumb(5, 10, 20, 10), Some(2..7));
        // Bottom of list: start 10 -> 5..10.
        assert_eq!(scrollbar_thumb(10, 10, 20, 10), Some(5..10));
        // Half-up rounding boundary: 1 visible out of 2 on 1-row track -> 0..1.
        assert_eq!(scrollbar_thumb(0, 1, 2, 1), Some(0..1));
        // Very long list still gets at least a 1-row thumb.
        assert_eq!(scrollbar_thumb(0, 1, 500, 10), Some(0..1));
        assert_eq!(scrollbar_thumb(499, 1, 500, 10), Some(9..10));
        // Out-of-range start or zero visible rows still clamp inside track.
        assert_eq!(scrollbar_thumb(999, 0, 10, 4), Some(3..4));
    }

    #[test]
    fn scrollbar_thumb_invariants_across_ranges() {
        for total in 2..=25 {
            for visible in 1..total {
                for track in 1..=20 {
                    for selected in 0..total {
                        let start = window_start(total, visible, selected);
                        let thumb = scrollbar_thumb(start, visible, total, track).unwrap();
                        assert!(!thumb.is_empty());
                        assert!(thumb.start < thumb.end);
                        assert!(thumb.end <= track);
                    }
                }
            }
        }
    }
}
