// src/ui/palette.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Color schemes for the UI.

/// How the UI maps values to colors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ColorScheme {
    /// Color by load, from cool to hot.
    #[default]
    Heat,
    /// Color by metric, one hue per counter.
    Metric,
    /// Color by state: healthy, warning, critical.
    State,
}
