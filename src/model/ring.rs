// src/model/ring.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Fixed-capacity ring buffer and statistical helpers for metric history.

use std::iter::Chain;
use std::slice::Iter;

/// Default history window length: 600 samples (10 minutes at 1 Hz).
pub const HISTORY_LEN: usize = 600;

/// Fixed-capacity ring buffer that overwrites its oldest element once full
/// without reallocating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ring<T> {
    buf: Vec<T>,
    capacity: usize,
    head: usize,
}

impl<T> Default for Ring<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a, T> IntoIterator for &'a Ring<T> {
    type Item = &'a T;
    type IntoIter = Chain<Iter<'a, T>, Iter<'a, T>>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T> Ring<T> {
    /// Creates an empty ring buffer with the default capacity ([`HISTORY_LEN`]).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(HISTORY_LEN)
    }

    /// Creates an empty ring buffer pre-allocated for `capacity` items.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
            capacity,
            head: 0,
        }
    }

    /// Maximum number of elements stored before older items are overwritten.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Current number of elements in the ring.
    #[must_use]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Whether the ring holds zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Appends `value`, overwriting the oldest item if the ring is at capacity.
    pub fn push(&mut self, value: T) {
        if self.capacity == 0 {
            return;
        }
        if self.buf.len() < self.capacity {
            self.buf.push(value);
        } else {
            self.buf[self.head] = value;
            self.head = (self.head + 1) % self.capacity;
        }
    }

    /// Removes all items while retaining the allocated buffer.
    pub fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }

    /// Returns the element at `index` in chronological order (`0` is oldest).
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&T> {
        let len = self.buf.len();
        if index >= len {
            return None;
        }
        let phys = (self.head + index) % len;
        self.buf.get(phys)
    }

    /// Returns the oldest element in the ring.
    #[must_use]
    pub fn oldest(&self) -> Option<&T> {
        self.get(0)
    }

    /// Returns the most recently pushed element in the ring.
    #[must_use]
    pub fn latest(&self) -> Option<&T> {
        self.buf
            .len()
            .checked_sub(1)
            .and_then(|last| self.get(last))
    }

    /// Returns the ring contents as two contiguous slices in chronological order.
    #[must_use]
    pub fn as_slices(&self) -> (&[T], &[T]) {
        if self.buf.is_empty() {
            (&[], &[])
        } else {
            let (right, left) = self.buf.split_at(self.head);
            (left, right)
        }
    }

    /// Returns up to the last `n` elements as two contiguous slices in chronological order.
    #[must_use]
    pub fn last_slices(&self, n: usize) -> (&[T], &[T]) {
        let (a, b) = self.as_slices();
        let take = n.min(self.buf.len());
        if take <= b.len() {
            (&b[b.len() - take..], &[])
        } else {
            let from_a = take - b.len();
            (&a[a.len() - from_a..], b)
        }
    }

    /// Iterates over all elements from oldest to newest.
    pub fn iter(&self) -> Chain<Iter<'_, T>, Iter<'_, T>> {
        let (a, b) = self.as_slices();
        a.iter().chain(b.iter())
    }

    /// Iterates over up to the last `n` elements from oldest to newest.
    pub fn iter_last(&self, n: usize) -> Chain<Iter<'_, T>, Iter<'_, T>> {
        let (a, b) = self.last_slices(n);
        a.iter().chain(b.iter())
    }
}

/// Computes the median of finite `f32` values, or `None` if no finite values exist.
#[must_use]
pub fn median_f32<I>(values: I) -> Option<f32>
where
    I: IntoIterator<Item = f32>,
{
    let mut vals: Vec<f32> = values.into_iter().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f32::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some((vals[mid - 1] + vals[mid]) * 0.5)
    }
}

/// Computes the median of finite `f64` values, or `None` if no finite values exist.
#[must_use]
pub fn median_f64<I>(values: I) -> Option<f64>
where
    I: IntoIterator<Item = f64>,
{
    let mut vals: Vec<f64> = values.into_iter().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some((vals[mid - 1] + vals[mid]) * 0.5)
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;

    #[test]
    fn default_ring_has_history_len_capacity() {
        let ring: Ring<u32> = Ring::default();
        assert_eq!(ring.capacity(), HISTORY_LEN);
        assert_eq!(ring.len(), 0);
        assert!(ring.is_empty());
        assert_eq!(ring.oldest(), None);
        assert_eq!(ring.latest(), None);
        assert_eq!(ring.get(0), None);
        assert_eq!(ring.as_slices(), (&[][..], &[][..]));
        assert_eq!(ring.last_slices(5), (&[][..], &[][..]));
    }

    #[test]
    fn push_wraps_without_reallocation_and_preserves_order() {
        let mut ring = Ring::with_capacity(4);
        let ptr_before = ring.buf.as_ptr();
        let cap_before = ring.buf.capacity();
        assert_eq!(cap_before, 4);

        for i in 1..=3 {
            ring.push(i);
        }
        assert_eq!(ring.len(), 3);
        assert!(!ring.is_empty());
        assert_eq!(ring.oldest(), Some(&1));
        assert_eq!(ring.latest(), Some(&3));
        assert_eq!(ring.iter().copied().collect::<Vec<_>>(), vec![1, 2, 3]);

        for i in 4..=10 {
            ring.push(i);
            assert_eq!(ring.buf.as_ptr(), ptr_before);
            assert_eq!(ring.buf.capacity(), cap_before);
        }

        assert_eq!(ring.len(), 4);
        assert_eq!(ring.oldest(), Some(&7));
        assert_eq!(ring.latest(), Some(&10));
        assert_eq!(ring.get(0), Some(&7));
        assert_eq!(ring.get(1), Some(&8));
        assert_eq!(ring.get(2), Some(&9));
        assert_eq!(ring.get(3), Some(&10));
        assert_eq!(ring.get(4), None);
        assert_eq!(ring.iter().copied().collect::<Vec<_>>(), vec![7, 8, 9, 10]);
        assert_eq!(
            (&ring).into_iter().copied().collect::<Vec<_>>(),
            vec![7, 8, 9, 10]
        );

        assert_eq!(
            ring.iter_last(0).copied().collect::<Vec<_>>(),
            Vec::<i32>::new()
        );
        assert_eq!(ring.iter_last(1).copied().collect::<Vec<_>>(), vec![10]);
        assert_eq!(ring.iter_last(2).copied().collect::<Vec<_>>(), vec![9, 10]);
        assert_eq!(
            ring.iter_last(3).copied().collect::<Vec<_>>(),
            vec![8, 9, 10]
        );
        assert_eq!(
            ring.iter_last(4).copied().collect::<Vec<_>>(),
            vec![7, 8, 9, 10]
        );
        assert_eq!(
            ring.iter_last(99).copied().collect::<Vec<_>>(),
            vec![7, 8, 9, 10]
        );

        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.buf.capacity(), cap_before);
    }

    #[test]
    fn zero_capacity_ring_ignores_pushes() {
        let mut ring = Ring::with_capacity(0);
        ring.push(42);
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.latest(), None);
    }

    #[test]
    fn medians_handle_empty_odd_even_and_non_finite() {
        assert_eq!(median_f32([]), None);
        assert_eq!(median_f32([f32::NAN, f32::INFINITY]), None);
        assert_eq!(median_f32([0.5]), Some(0.5));
        assert_eq!(median_f32([0.9, 0.1, 0.4]), Some(0.4));
        assert_eq!(median_f32([0.8, 0.2, 0.4, 0.6]), Some(0.5));

        assert_eq!(median_f64([]), None);
        assert_eq!(median_f64([f64::NAN]), None);
        assert_eq!(median_f64([10.0, 2.0, 6.0]), Some(6.0));
        assert_eq!(median_f64([1.0, 3.0, 5.0, 9.0]), Some(4.0));
    }
}
