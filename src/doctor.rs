// src/doctor.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! The `smtop doctor` node report.

use std::io;
use std::path::Path;
use std::time::Duration;

/// Access to the node, so the report can be tested without one.
pub trait Probe {
    /// Ok(stdout) or Err(reason): "not found", "exit <code>: <stderr first line>", or "timed out after <n> s".
    ///
    /// # Errors
    ///
    /// Returns the reason the program did not produce output.
    fn run(&self, program: &str, args: &[&str], timeout: Duration) -> Result<String, String>;

    /// Reads a file to a string.
    ///
    /// # Errors
    ///
    /// Returns the I/O error from reading `path`.
    fn read(&self, path: &Path) -> io::Result<String>;

    /// Entry names, sorted.
    ///
    /// # Errors
    ///
    /// Returns the I/O error from listing `dir`.
    fn list(&self, dir: &Path) -> io::Result<Vec<String>>;

    /// HTTP/1.0 GET; Ok(body).
    ///
    /// # Errors
    ///
    /// Returns the reason the request failed.
    fn http_get(&self, addr: &str, path: &str, timeout: Duration) -> Result<String, String>;
}
