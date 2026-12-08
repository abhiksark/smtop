// src/source/mod.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! The data-source interface and its implementations.

pub mod dcgm;
pub mod demo;
pub mod host;
pub mod nvml;

use crate::snapshot::Snapshot;

/// A producer of node snapshots: DCGM and NVML, or the demo.
pub trait Source: Send {
    /// One sample; called once per tick on the sampler thread.
    ///
    /// # Errors
    ///
    /// Returns a [`SourceError`] when the sample cannot be taken.
    fn sample(&mut self) -> Result<Snapshot, SourceError>;

    /// `p` key: stop (`false`) or restart (`true`) the profiling watches (spec 13).
    ///
    /// # Errors
    ///
    /// Returns a [`SourceError`] when the watches cannot be changed.
    fn set_profiling(&mut self, on: bool) -> Result<(), SourceError>;
}

/// Why a source could not start or sample.
#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    /// `libdcgm.so.4` could not be loaded.
    #[error("smtop needs DCGM 4 (libdcgm.so.4). Install datacenter-gpu-manager-4, or try --demo.")]
    DcgmMissing,
    /// The host engine did not answer at startup.
    #[error("Cannot reach the DCGM host engine. Start it with: sudo systemctl start nvidia-dcgm")]
    HostEngineUnreachable,
    /// The host engine went away while running.
    #[error("lost the DCGM host engine")]
    HostEngineLost,
    /// Any other failure, with its message.
    #[error("{0}")]
    Other(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_actionable() {
        assert!(SourceError::DcgmMissing.to_string().contains("--demo"));
        assert!(
            SourceError::HostEngineUnreachable
                .to_string()
                .contains("systemctl start nvidia-dcgm")
        );
        assert_eq!(
            SourceError::HostEngineLost.to_string(),
            "lost the DCGM host engine"
        );
        assert_eq!(SourceError::Other("boom".into()).to_string(), "boom");
    }
}
