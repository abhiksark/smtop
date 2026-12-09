// src/source/demo/rng.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Deterministic `SplitMix64` pseudo-random number generator.

use crate::cli::Scenario;

/// Pure-Rust `SplitMix64` generator for reproducible synthetic samples.
#[derive(Clone, Debug)]
pub(super) struct Rng {
    state: u64,
}

impl Rng {
    /// Seeds the generator deterministically from `(scenario, gpus, mig)`.
    pub(super) fn from_config(scenario: Scenario, gpus: u8, mig: bool) -> Self {
        let scen_bits: u64 = match scenario {
            Scenario::Train => 0x5452_4149_4E5F_3031,
            Scenario::Infer => 0x494E_4645_525F_3032,
        };
        let mig_bits: u64 = if mig { 0x4D49_475F_4F4E_0001 } else { 0 };
        let seed = 0x9E37_79B9_7F4A_7C15_u64
            ^ scen_bits
            ^ (u64::from(gpus).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ mig_bits;
        Self { state: seed }
    }

    /// Advances the state and returns the next 64-bit value.
    pub(super) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0.0, 1.0)`.
    pub(super) fn unit_f32(&mut self) -> f32 {
        let bytes = self.next_u64().to_le_bytes();
        let raw = u16::from_le_bytes([bytes[6], bytes[7]]);
        f32::from(raw) / 65_536.0
    }

    /// Centered `f32` in `[-0.5, 0.5)`.
    pub(super) fn signed_f32(&mut self) -> f32 {
        self.unit_f32() - 0.5
    }

    /// Centered `f64` in `[-0.5, 0.5)`.
    pub(super) fn signed_f64(&mut self) -> f64 {
        let bytes = self.next_u64().to_le_bytes();
        let raw = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        (f64::from(raw) / 4_294_967_296.0) - 0.5
    }

    /// Returns `true` with probability `prob` (`0.0..=1.0`).
    pub(super) fn chance(&mut self, prob: f32) -> bool {
        self.unit_f32() < prob
    }
}
