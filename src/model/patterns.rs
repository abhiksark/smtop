// src/model/patterns.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! 2-second timeline bucketing, synchronized idle (`▲`) markers, and workload pattern notes.

use std::ops::{AddAssign, Div};
use std::time::{Duration, SystemTime};

use crate::model::alerts::IdleJobHold;
use crate::model::jobs::format_gpu_list;
use crate::model::ring::{Ring, median_f64};

/// Number of 1-Hz samples combined into one 2-second timeline column.
pub const BUCKET_SAMPLES: usize = 2;

/// `SM` active upper bound (`10%`) for synchronized idle (`▲`) columns.
pub const SYNC_IDLE_THRESHOLD: f32 = 0.10;

/// Multiplier over median host disk write rate required to classify synchronized stalls as checkpointing.
pub const CHECKPOINT_DISK_MULTIPLIER: f64 = 3.0;

/// Minimum mean host disk write rate (`100 MB/s`) during synchronized stalls to classify as checkpointing.
pub const CHECKPOINT_MIN_DISK_BYTES_PER_S: f64 = 100_000_000.0;

/// Recognized workload pattern for the `Timeline` view note.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatternKind {
    /// Periodic synchronized `GPU` stalls accompanied by a host disk write spike.
    Checkpointing {
        /// Number of followed `GPU`s stalling together.
        gpu_count: usize,
        /// Approximate period between stall starts in seconds.
        period_secs: u64,
    },
    /// Periodic synchronized `GPU` stalls without a qualifying disk write spike.
    PeriodicIdle {
        /// Number of followed `GPU`s stalling together.
        gpu_count: usize,
        /// Approximate period between stall starts in seconds.
        period_secs: u64,
    },
    /// A job's `GPU`s have remained idle (`< 2%`) for 5 minutes while holding memory.
    IdleHoldingMemory {
        /// Sorted `GPU` indices belonging to the idle job.
        gpus: Vec<u32>,
        /// Shortened job name.
        job_name: String,
    },
}

/// Human-readable pattern note and structured classification for the `Timeline` view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatternNote {
    /// Structured pattern classification.
    pub kind: PatternKind,
    /// Formatted note text.
    pub text: String,
}

/// Synchronized idle column markers and optional pattern note for a `Timeline` render.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TimelineReport {
    /// `GPU` indices followed for this analysis.
    pub followed_gpus: Vec<u32>,
    /// Per-column synchronized idle (`▲`) markers of length `display_columns`.
    pub sync_idle: Vec<bool>,
    /// Recognized workload pattern note, if any.
    pub note: Option<PatternNote>,
}

/// The newest timestamp is the right edge, even for rings that joined late.
#[derive(Clone, Copy)]
pub(crate) struct TimeWindow<'a> {
    timestamps: Option<&'a Ring<SystemTime>>,
    samples: usize,
}

impl<'a> TimeWindow<'a> {
    const ONE_HZ: Self = Self {
        timestamps: None,
        samples: usize::MAX,
    };

    pub(crate) fn new(timestamps: &'a Ring<SystemTime>, samples: usize) -> Self {
        Self {
            timestamps: Some(timestamps),
            samples: samples.min(timestamps.len()),
        }
    }

    fn age(self, offset: usize) -> Duration {
        let Some(ts) = self.timestamps else {
            return Duration::from_secs(offset as u64);
        };
        ts.latest()
            .zip(ts.get(ts.len() - 1 - offset))
            .and_then(|(now, then)| now.duration_since(*then).ok())
            .unwrap_or_default()
    }

    pub(crate) fn means<T>(
        self,
        values: impl DoubleEndedIterator<Item = Option<T>>,
        columns: usize,
        seconds: u64,
    ) -> Vec<Option<T>>
    where
        T: Copy + Default + AddAssign + Div<Output = T> + From<f32>,
    {
        let mut out = vec![None; columns];
        let mut previous = columns;
        let mut sum = T::default();
        let mut count = 0.0_f32;
        for (offset, value) in values.rev().take(self.samples).enumerate() {
            let age = self.age(offset).as_secs() / seconds;
            let Ok(bucket) = usize::try_from(age) else {
                break;
            };
            if bucket >= columns {
                break;
            }
            let Some(v) = value else { continue };
            if bucket != previous {
                sum = T::default();
                count = 0.0;
                previous = bucket;
            }
            sum += v;
            count += 1.0;
            out[columns - 1 - bucket] = Some(sum / T::from(count));
        }
        out
    }

    pub(crate) fn heat(self, ring: &Ring<Option<f32>>, columns: usize) -> Vec<Option<f32>> {
        self.means(ring.iter().copied(), columns, 2)
    }
}

/// Buckets one-Hz history in two-second cells, preserving gaps.
#[must_use]
pub fn bucket_2s_opt_f32(ring: &Ring<Option<f32>>, columns: usize) -> Vec<Option<f32>> {
    TimeWindow::ONE_HZ.heat(ring, columns)
}

/// Buckets one-Hz history in two-second cells.
#[must_use]
pub fn bucket_2s_f32(ring: &Ring<f32>, columns: usize) -> Vec<Option<f32>> {
    TimeWindow::ONE_HZ.means(ring.iter().copied().map(Some), columns, 2)
}

/// Buckets one-Hz history in two-second cells.
#[must_use]
pub fn bucket_2s_f64(ring: &Ring<f64>, columns: usize) -> Vec<Option<f64>> {
    TimeWindow::ONE_HZ.means(ring.iter().copied().map(Some), columns, 2)
}

fn compute_sync_idle(
    window: TimeWindow<'_>,
    rings: &[&Ring<Option<f32>>],
    columns: usize,
) -> Vec<bool> {
    let mut idle = vec![!rings.is_empty(); columns];
    for ring in rings {
        for (flag, sm) in idle.iter_mut().zip(window.heat(ring, columns)) {
            *flag &= sm.is_some_and(|v| v < SYNC_IDLE_THRESHOLD);
        }
    }
    idle
}

fn idle_hold_note(hold: &IdleJobHold) -> PatternNote {
    let range = format_gpu_list(&hold.idle_gpus);
    PatternNote {
        kind: PatternKind::IdleHoldingMemory {
            gpus: hold.idle_gpus.clone(),
            job_name: hold.job_name.clone(),
        },
        text: format!(
            "GPU {range} stay dark: {} holds memory but its GPUs are idle.",
            hold.job_name
        ),
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn detect_periodic_note(
    window: TimeWindow<'_>,
    followed_sm_rings: &[&Ring<Option<f32>>],
    host_disk_write: &Ring<f64>,
) -> Option<PatternNote> {
    let gpu_count = followed_sm_rings.len();
    let samples = followed_sm_rings
        .iter()
        .map(|r| r.len())
        .min()?
        .min(window.samples);
    let mut starts = Vec::new();
    let mut was_idle = false;
    let mut idle_disk_sum = 0.0_f64;
    let mut idle_disk_count = 0.0_f64;
    // Measure transitions on the actual sample clock, independent of display resolution.
    for offset in (0..samples).rev() {
        let idle = followed_sm_rings.iter().try_fold(true, |all_idle, ring| {
            let sm = (*ring.get(ring.len() - 1 - offset)?)?;
            Some(all_idle && sm < SYNC_IDLE_THRESHOLD)
        });
        let Some(idle) = idle else { continue };
        if idle && !was_idle {
            starts.push(window.age(offset));
        }
        was_idle = idle;
        if idle
            && let Some(index) = host_disk_write.len().checked_sub(1 + offset)
            && let Some(&val) = host_disk_write.get(index)
        {
            idle_disk_sum += val;
            idle_disk_count += 1.0;
        }
    }
    if starts.len() < 2 {
        return None;
    }
    let elapsed = starts.first()?.checked_sub(*starts.last()?)?;
    let period_secs = (elapsed.as_secs_f64() / (starts.len() - 1) as f64).round() as u64;
    if period_secs == 0 {
        return None;
    }
    let median_disk = median_f64(host_disk_write.iter_last(samples).copied()).unwrap_or(0.0);
    let mean_idle_disk = if idle_disk_count > 0.0 {
        idle_disk_sum / idle_disk_count
    } else {
        0.0
    };

    let checkpointing = mean_idle_disk > CHECKPOINT_DISK_MULTIPLIER * median_disk
        && mean_idle_disk > CHECKPOINT_MIN_DISK_BYTES_PER_S;

    let subject = if gpu_count == 1 {
        "The GPU idles".to_owned()
    } else {
        format!("All {gpu_count} job GPUs idle together")
    };

    if checkpointing {
        Some(PatternNote {
            kind: PatternKind::Checkpointing {
                gpu_count,
                period_secs,
            },
            text: format!(
                "{subject} every ~{period_secs} s while disk writes spike: likely checkpointing."
            ),
        })
    } else {
        Some(PatternNote {
            kind: PatternKind::PeriodicIdle {
                gpu_count,
                period_secs,
            },
            text: format!("{subject} every ~{period_secs} s."),
        })
    }
}

/// Computes synchronized idle markers and pattern notes for histories sampled at 1 Hz.
#[must_use]
pub fn analyze_timeline(
    selected_job_root: Option<u32>,
    followed_gpus: &[u32],
    followed_sm_rings: &[&Ring<Option<f32>>],
    host_disk_write: &Ring<f64>,
    idle_holds: &[IdleJobHold],
    display_columns: usize,
) -> TimelineReport {
    analyze_window(
        TimeWindow::ONE_HZ,
        selected_job_root,
        followed_gpus,
        followed_sm_rings,
        host_disk_write,
        idle_holds,
        display_columns,
    )
}

pub(super) fn analyze_window(
    window: TimeWindow<'_>,
    selected_job_root: Option<u32>,
    followed_gpus: &[u32],
    followed_sm_rings: &[&Ring<Option<f32>>],
    host_disk_write: &Ring<f64>,
    idle_holds: &[IdleJobHold],
    display_columns: usize,
) -> TimelineReport {
    let sync_idle = compute_sync_idle(window, followed_sm_rings, display_columns);

    let direct_idle_note = selected_job_root
        .and_then(|root| {
            idle_holds
                .iter()
                .find(|h| h.root_pid == root && h.all_job_gpus_idle)
        })
        .map(idle_hold_note);

    let note = direct_idle_note
        .or_else(|| detect_periodic_note(window, followed_sm_rings, host_disk_write))
        .or_else(|| {
            idle_holds
                .iter()
                .find(|h| selected_job_root.is_none() && h.all_job_gpus_idle)
                .map(idle_hold_note)
        });

    TimelineReport {
        followed_gpus: followed_gpus.to_vec(),
        sync_idle,
        note,
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn bucketing_pairs_newest_aligned_and_preserves_blank_gaps() {
        let mut ring = Ring::with_capacity(10);
        ring.push(Some(0.2));
        ring.push(None);
        ring.push(None);
        ring.push(Some(0.6));
        ring.push(Some(0.8));

        let cols = bucket_2s_opt_f32(&ring, 4);
        assert_eq!(cols.len(), 4);
        assert_eq!(cols[0], None);
        assert_eq!(cols[1], Some(0.2));
        assert_eq!(cols[2], None);
        assert!((cols[3].unwrap() - 0.7).abs() < 1e-6);

        // Requesting fewer columns than available takes the newest window.
        let recent = bucket_2s_opt_f32(&ring, 1);
        assert!((recent[0].unwrap() - 0.7).abs() < 1e-6);

        let mut f64_ring = Ring::with_capacity(6);
        f64_ring.push(1.0);
        f64_ring.push(2.0);
        f64_ring.push(4.0);
        assert_eq!(bucket_2s_f64(&f64_ring, 2), vec![Some(1.0), Some(3.0)]);
        assert_eq!(bucket_2s_f64(&f64_ring, 1), vec![Some(3.0)]);

        let mut f32_ring = Ring::with_capacity(6);
        f32_ring.push(0.1);
        f32_ring.push(0.4);
        f32_ring.push(0.8);
        assert_eq!(bucket_2s_f32(&f32_ring, 2), vec![Some(0.1), Some(0.6)]);
        assert_eq!(bucket_2s_f32(&f32_ring, 0), Vec::<Option<f32>>::new());
    }

    #[test]
    fn detects_checkpointing_when_synchronized_stalls_coincide_with_disk_write_spikes() {
        let mut g0 = Ring::new();
        let mut g1 = Ring::new();
        let mut disk_w = Ring::new();

        for t in 0..150usize {
            let stall = (40..44).contains(&t) || (86..90).contains(&t) || (132..136).contains(&t);
            let sm = if stall { 0.03 } else { 0.85 };
            g0.push(Some(sm));
            g1.push(Some(sm));
            disk_w.push(if stall { 9.6e9 } else { 100.0e6 });
        }

        let report = analyze_timeline(Some(4100), &[0, 1], &[&g0, &g1], &disk_w, &[], 75);
        assert!(report.sync_idle.iter().any(|&x| x));
        let note = report.note.unwrap();
        assert_eq!(
            note.kind,
            PatternKind::Checkpointing {
                gpu_count: 2,
                period_secs: 46,
            }
        );
        assert_eq!(
            note.text,
            "All 2 job GPUs idle together every ~46 s while disk writes spike: likely checkpointing."
        );

        let single = analyze_timeline(Some(4100), &[0], &[&g0], &disk_w, &[], 50);
        assert_eq!(
            single.note.unwrap().text,
            "The GPU idles every ~46 s while disk writes spike: likely checkpointing."
        );
    }

    #[test]
    fn detects_periodic_idle_without_disk_spike_and_ignores_single_stall_or_trivial_writes() {
        let mut g0 = Ring::new();
        let mut g1 = Ring::new();
        let mut disk_w = Ring::new();

        for t in 0..80usize {
            let stall = (10..14).contains(&t) || (40..44).contains(&t);
            g0.push(Some(if stall { 0.02 } else { 0.80 }));
            g1.push(Some(if stall { 0.04 } else { 0.82 }));
            disk_w.push(if stall { 5.0e6 } else { 0.0 });
        }

        let report = analyze_timeline(Some(4100), &[0, 1], &[&g0, &g1], &disk_w, &[], 40);
        let note = report.note.unwrap();
        assert_eq!(
            note.kind,
            PatternKind::PeriodicIdle {
                gpu_count: 2,
                period_secs: 30,
            }
        );
        assert_eq!(note.text, "All 2 job GPUs idle together every ~30 s.");

        let single_idle = analyze_timeline(Some(4100), &[0], &[&g0], &disk_w, &[], 40);
        assert_eq!(single_idle.note.unwrap().text, "The GPU idles every ~30 s.");

        let mut busy = Ring::new();
        for _ in 0..80 {
            busy.push(Some(0.85));
        }
        let unsynced = analyze_timeline(Some(4100), &[0, 1], &[&g0, &busy], &disk_w, &[], 40);
        assert!(unsynced.sync_idle.iter().all(|&x| !x));
        assert_eq!(unsynced.note, None);

        let empty = analyze_timeline(None, &[], &[], &Ring::new(), &[], 10);
        assert_eq!(empty.sync_idle, vec![false; 10]);
        assert_eq!(empty.note, None);
    }

    #[test]
    fn emits_idle_holding_memory_note_for_followed_or_background_job() {
        let mut g6 = Ring::new();
        let mut g7 = Ring::new();
        let mut disk_w = Ring::new();
        for _ in 0..300 {
            g6.push(Some(0.0));
            g7.push(Some(0.0));
            disk_w.push(0.0);
        }

        let hold = IdleJobHold {
            root_pid: 9004,
            job_name: "vllm serve".to_owned(),
            idle_gpus: vec![6, 7],
            all_job_gpus_idle: true,
            held_bytes: 74 << 30,
        };

        let direct = analyze_timeline(
            Some(9004),
            &[6, 7],
            &[&g6, &g7],
            &disk_w,
            std::slice::from_ref(&hold),
            50,
        );
        let note = direct.note.unwrap();
        assert_eq!(
            note.kind,
            PatternKind::IdleHoldingMemory {
                gpus: vec![6, 7],
                job_name: "vllm serve".to_owned(),
            }
        );
        assert_eq!(
            note.text,
            "GPU 6-7 stay dark: vllm serve holds memory but its GPUs are idle."
        );

        let mut g0 = Ring::new();
        for _ in 0..60 {
            g0.push(Some(0.75));
        }
        let busy = analyze_timeline(
            Some(9001),
            &[0],
            &[&g0],
            &disk_w,
            std::slice::from_ref(&hold),
            30,
        );
        assert_eq!(busy.note, None);
        let bg = analyze_timeline(None, &[0], &[&g0], &disk_w, &[hold], 30);
        assert_eq!(
            bg.note.unwrap().text,
            "GPU 6-7 stay dark: vllm serve holds memory but its GPUs are idle."
        );
    }
}
