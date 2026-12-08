// xtask/src/package.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Reproducible release archives.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use flate2::{Compression, GzBuilder};
use sha2::{Digest, Sha256};

const TARGET: &str = "x86_64-unknown-linux-gnu";
const EXTRAS: [&str; 3] = ["LICENSE-MIT", "LICENSE-APACHE", "README.md"];

/// Parses the `SOURCE_DATE_EPOCH` value.
///
/// # Errors
///
/// Returns an error if the variable is unset or not a number.
pub fn parse_epoch(value: Option<&str>) -> Result<u64, String> {
    let v = value.ok_or("SOURCE_DATE_EPOCH is not set")?;
    v.trim()
        .parse()
        .map_err(|_| format!("SOURCE_DATE_EPOCH is not a number: {v:?}"))
}

/// The `version` of the `[package]` table in the text of a `Cargo.toml`.
#[must_use]
pub fn package_version(manifest: &str) -> Option<&str> {
    let mut in_package = false;
    for line in manifest.lines().map(str::trim) {
        if line.starts_with('[') {
            in_package = line == "[package]";
        } else if in_package && let Some(rest) = line.strip_prefix("version") {
            let value = rest.trim_start().strip_prefix('=')?.trim_start();
            return value.strip_prefix('"')?.split('"').next();
        }
    }
    None
}

/// Checks that `tag` is `v` followed by the package `version`.
///
/// # Errors
///
/// Returns a message naming the tag that was expected.
pub fn check_tag(tag: &str, version: &str) -> Result<(), String> {
    if tag.strip_prefix('v') == Some(version) {
        Ok(())
    } else {
        Err(format!(
            "cannot package: tag {tag} does not match the smtop version {version} (expected v{version})"
        ))
    }
}

fn file_name(path: &Path) -> Result<String, String> {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("{} has no file name", path.display()))
}

/// Writes `smtop-<tag>-x86_64-unknown-linux-gnu.tar.gz` and its `.sha256` into `out_dir`.
///
/// The files sit in a directory named like the archive, without `.tar.gz`.
/// Entries are sorted by name with fixed owner and `mtime`, so the same inputs always
/// give the same bytes. `binary` is stored with mode 0755 and `extra` files with 0644.
///
/// # Errors
///
/// Returns an error if an input cannot be read or an output cannot be written.
pub fn build(
    binary: &Path,
    extra: &[&Path],
    tag: &str,
    out_dir: &Path,
    mtime: u64,
) -> Result<PathBuf, String> {
    let mut entries = vec![(file_name(binary)?, binary, 0o755)];
    for path in extra {
        entries.push((file_name(path)?, path, 0o644));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let dir = format!("smtop-{tag}-{TARGET}");
    let archive_name = format!("{dir}.tar.gz");
    let archive = out_dir.join(&archive_name);

    let header = |size: usize, mode: u32, kind: tar::EntryType| {
        let mut header = tar::Header::new_gnu();
        header.set_size(size as u64);
        header.set_mode(mode);
        header.set_mtime(mtime);
        header.set_uid(0);
        header.set_gid(0);
        header.set_entry_type(kind);
        header
    };
    let mut tarball = tar::Builder::new(Vec::new());
    tarball
        .append_data(
            &mut header(0, 0o755, tar::EntryType::Directory),
            format!("{dir}/"),
            std::io::empty(),
        )
        .map_err(|e| format!("{dir}: {e}"))?;
    for (name, path, mode) in entries {
        let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let name = format!("{dir}/{name}");
        tarball
            .append_data(
                &mut header(data.len(), mode, tar::EntryType::Regular),
                &name,
                data.as_slice(),
            )
            .map_err(|e| format!("{name}: {e}"))?;
    }
    let tar_bytes = tarball.into_inner().map_err(|e| e.to_string())?;

    let mut gz = GzBuilder::new().write(Vec::new(), Compression::best());
    gz.write_all(&tar_bytes).map_err(|e| e.to_string())?;
    let bytes = gz.finish().map_err(|e| e.to_string())?;

    File::create(&archive)
        .and_then(|mut f| f.write_all(&bytes))
        .map_err(|e| format!("{}: {e}", archive.display()))?;
    let digest = Sha256::digest(&bytes)
        .iter()
        .fold(String::new(), |mut hex, b| {
            let _ = write!(hex, "{b:02x}");
            hex
        });
    let sum_path = out_dir.join(format!("{archive_name}.sha256"));
    fs::write(&sum_path, format!("{digest}  {archive_name}\n"))
        .map_err(|e| format!("{}: {e}", sum_path.display()))?;
    Ok(archive)
}

/// Packages `binary` with the licence files and README found in `root`.
///
/// `tag` must be `v` followed by the package version in `root/Cargo.toml`.
///
/// # Errors
///
/// Returns an error if `epoch` is unusable, `tag` does not match the version, a
/// bundled file is missing, or [`build`] fails.
pub fn run(
    binary: &Path,
    tag: &str,
    out_dir: &Path,
    epoch: Option<&str>,
    root: &Path,
) -> Result<PathBuf, String> {
    let mtime = parse_epoch(epoch)?;
    let manifest_path = root.join("Cargo.toml");
    let manifest = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let version = package_version(&manifest)
        .ok_or_else(|| format!("{} has no [package] version", manifest_path.display()))?;
    check_tag(tag, version)?;
    let extras: Vec<PathBuf> = EXTRAS.iter().map(|n| root.join(n)).collect();
    if let Some(missing) = extras.iter().find(|p| !p.is_file()) {
        return Err(format!("cannot package: {} is missing", missing.display()));
    }
    let refs: Vec<&Path> = extras.iter().map(PathBuf::as_path).collect();
    let archive = build(binary, &refs, tag, out_dir, mtime)?;
    println!("wrote {}", archive.display());
    Ok(archive)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    fn inputs(dir: &Path) -> (PathBuf, PathBuf) {
        let bin = dir.join("smtop");
        let lic = dir.join("LICENSE-MIT");
        fs::write(&bin, b"\x7fELF fake").unwrap();
        fs::write(&lic, b"license").unwrap();
        (bin, lic)
    }

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("xtask-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn package_is_reproducible() {
        let src = temp("src");
        let (bin, lic) = inputs(&src);
        let (a, b) = (temp("a"), temp("b"));
        let pa = build(&bin, &[&lic], "v0.1.0", &a, 1_700_000_000).unwrap();
        // Different wall-clock time must not change the bytes.
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let pb = build(&bin, &[&lic], "v0.1.0", &b, 1_700_000_000).unwrap();
        assert_eq!(
            pa.file_name().unwrap(),
            "smtop-v0.1.0-x86_64-unknown-linux-gnu.tar.gz"
        );
        assert_eq!(fs::read(&pa).unwrap(), fs::read(&pb).unwrap());
        let sum = fs::read_to_string(pa.with_extension("gz.sha256")).unwrap();
        let (hex, rest) = sum.split_once("  ").unwrap();
        assert_eq!(hex.len(), 64);
        assert_eq!(rest, "smtop-v0.1.0-x86_64-unknown-linux-gnu.tar.gz\n");
    }

    #[test]
    fn archive_layout_modes_and_order() {
        let src = temp("layout");
        let (bin, lic) = inputs(&src);
        let out = temp("layout-out");
        let p = build(&bin, &[&lic], "v1", &out, 42).unwrap();
        let gz = flate2::read::GzDecoder::new(fs::File::open(p).unwrap());
        let mut ar = tar::Archive::new(gz);
        let mut seen = Vec::new();
        for e in ar.entries().unwrap() {
            let e = e.unwrap();
            let h = e.header();
            seen.push((
                e.path().unwrap().to_string_lossy().into_owned(),
                h.mode().unwrap(),
                h.mtime().unwrap(),
                h.uid().unwrap(),
                h.gid().unwrap(),
            ));
        }
        assert_eq!(
            seen,
            vec![
                (
                    "smtop-v1-x86_64-unknown-linux-gnu/".to_owned(),
                    0o755,
                    42,
                    0,
                    0
                ),
                (
                    "smtop-v1-x86_64-unknown-linux-gnu/LICENSE-MIT".to_owned(),
                    0o644,
                    42,
                    0,
                    0
                ),
                (
                    "smtop-v1-x86_64-unknown-linux-gnu/smtop".to_owned(),
                    0o755,
                    42,
                    0,
                    0
                ),
            ]
        );
    }

    #[test]
    fn missing_input_is_an_error() {
        let out = temp("missing");
        let err = build(&out.join("nope"), &[], "v1", &out, 1).unwrap_err();
        assert!(err.contains("nope"));
    }

    #[test]
    fn mtime_parsing() {
        assert_eq!(parse_epoch(Some("1700000000")), Ok(1_700_000_000));
        assert!(parse_epoch(None).unwrap_err().contains("SOURCE_DATE_EPOCH"));
        assert!(parse_epoch(Some("abc")).is_err());
    }

    /// Writes a root `Cargo.toml` whose package has `version`.
    fn manifest(root: &Path, version: &str) {
        let text = format!(
            "[workspace]\nmembers = [\".\"]\n\n[package]\nname = \"smtop\"\nversion = \"{version}\"\n\n[dependencies]\nclap = {{ version = \"4\" }}\n"
        );
        fs::write(root.join("Cargo.toml"), text).unwrap();
    }

    #[test]
    fn package_version_reads_the_package_table() {
        let text = "[workspace]\nversion = \"9\"\n\n[package]\nname = \"smtop\"\nversion = \"0.1.0-alpha.1\" # x\n\n[dependencies]\nversion = \"8\"\n";
        assert_eq!(package_version(text), Some("0.1.0-alpha.1"));
        assert_eq!(package_version("[package]\nname = \"smtop\"\n"), None);
        assert_eq!(
            package_version("[package]\nversion.workspace = true\n"),
            None
        );
    }

    #[test]
    fn tag_must_be_v_and_the_version() {
        assert!(check_tag("v0.1.0-alpha.1", "0.1.0-alpha.1").is_ok());
        let err = check_tag("v0.1.0", "0.1.0-alpha.1").unwrap_err();
        assert!(err.contains("v0.1.0-alpha.1"), "{err}");
        assert!(check_tag("0.1.0-alpha.1", "0.1.0-alpha.1").is_err());
    }

    #[test]
    fn run_rejects_a_tag_that_does_not_match_the_version() {
        let src = temp("run-tag");
        let (bin, _) = inputs(&src);
        manifest(&src, "1.0.0");
        for f in ["LICENSE-MIT", "LICENSE-APACHE", "README.md"] {
            fs::write(src.join(f), f).unwrap();
        }
        let out = temp("run-tag-out");
        let err = run(&bin, "v1.0.1", &out, Some("1"), &src).unwrap_err();
        assert!(err.contains("expected v1.0.0"), "{err}");
        assert!(
            !out.join("smtop-v1.0.1-x86_64-unknown-linux-gnu.tar.gz")
                .exists()
        );
    }

    #[test]
    fn run_requires_a_manifest() {
        let src = temp("run-nomanifest");
        let (bin, _) = inputs(&src);
        let out = temp("run-nomanifest-out");
        let err = run(&bin, "v1.0.0", &out, Some("1"), &src).unwrap_err();
        assert!(err.contains("Cargo.toml"), "{err}");
    }

    #[test]
    fn run_requires_extras() {
        let src = temp("run");
        let (bin, _) = inputs(&src);
        manifest(&src, "1.0.0");
        let out = temp("run-out");
        let err = run(&bin, "v1.0.0", &out, Some("1"), &src).unwrap_err();
        assert!(err.contains("LICENSE-APACHE") || err.contains("README.md"));
    }

    #[test]
    fn run_packages_with_extras() {
        let src = temp("run2");
        let (bin, _) = inputs(&src);
        manifest(&src, "1.0.0");
        for f in ["LICENSE-MIT", "LICENSE-APACHE", "README.md"] {
            fs::write(src.join(f), f).unwrap();
        }
        let out = temp("run2-out");
        let p = run(&bin, "v1.0.0", &out, Some("1"), &src).unwrap();
        assert_eq!(
            p.file_name().unwrap(),
            "smtop-v1.0.0-x86_64-unknown-linux-gnu.tar.gz"
        );
    }
}
