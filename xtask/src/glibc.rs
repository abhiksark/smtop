// xtask/src/glibc.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! The glibc symbol version check for release binaries.

use std::path::Path;
use std::process::Command;

/// The highest glibc version a release binary may require.
pub const MAX_GLIBC: (u32, u32) = (2, 28);

/// Returns the highest `(major, minor)` among the `GLIBC_x.y[.z]` versions in `objdump -T` output.
pub fn max_version(objdump_t_output: &str) -> Option<(u32, u32)> {
    objdump_t_output
        .split("GLIBC_")
        .skip(1)
        .filter_map(|rest| {
            let mut parts = rest.split(|c: char| !(c.is_ascii_digit() || c == '.'));
            let mut nums = parts.next()?.split('.');
            let major = nums.next()?.parse().ok()?;
            let minor = nums.next()?.parse().ok()?;
            Some((major, minor))
        })
        .max()
}

/// Checks that no symbol in `objdump_t_output` needs a glibc newer than `max`.
///
/// # Errors
///
/// Returns a message naming the highest version found when it exceeds `max`.
pub fn check(objdump_t_output: &str, max: (u32, u32)) -> Result<(), String> {
    match max_version(objdump_t_output) {
        Some(found) if found > max => Err(format!(
            "binary needs GLIBC_{}.{}, newer than the allowed GLIBC_{}.{}",
            found.0, found.1, max.0, max.1
        )),
        _ => Ok(()),
    }
}

/// Runs `objdump -T` on `binary` and checks it against [`MAX_GLIBC`].
///
/// # Errors
///
/// Returns an error if objdump fails or the binary needs a newer glibc.
pub fn run(binary: &Path) -> Result<(), String> {
    let out = Command::new("objdump")
        .arg("-T")
        .arg(binary)
        .output()
        .map_err(|e| format!("cannot run objdump: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "objdump -T {} failed: {}",
            binary.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    check(&String::from_utf8_lossy(&out.stdout), MAX_GLIBC)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_WITH_2_17_AND_2_28: &str = "\
/bin/x:     file format elf64-x86-64

DYNAMIC SYMBOL TABLE:
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.17  memcpy
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.28  fcntl64
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.2.5 abort
0000000000000000  w   D  *UND*  0000000000000000  Base        __gmon_start__
";
    const SAMPLE_WITH_2_34: &str = "\
0000000000000000      DF *UND*  0000000000000000  GLIBC_2.17  memcpy
0000000000000000      DF *UND*  0000000000000000 (GLIBC_2.34) pthread_create
";

    #[test]
    fn finds_max() {
        assert_eq!(max_version(SAMPLE_WITH_2_17_AND_2_28), Some((2, 28)));
    }
    #[test]
    fn no_symbols_is_none() {
        assert_eq!(max_version("nothing here GLIBCXX_3.4"), None);
    }
    #[test]
    fn glibc_check_accepts_old_symbols() {
        assert!(check(SAMPLE_WITH_2_17_AND_2_28, (2, 28)).is_ok());
    }
    #[test]
    fn glibc_check_rejects_newer_symbol() {
        let err = check(SAMPLE_WITH_2_34, (2, 28)).unwrap_err();
        assert!(err.contains("2.34"));
    }
    #[test]
    fn glibc_check_accepts_static_binary() {
        assert!(check("", (2, 28)).is_ok());
    }
}
