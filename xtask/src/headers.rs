// xtask/src/headers.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! The file header check.

use std::path::Path;

const LICENSE: &str = "MIT OR Apache-2.0";
const COPYRIGHT: &str = "2026 The smtop authors";
const EXTENSIONS: [&str; 5] = ["rs", "toml", "md", "yml", "yaml"];

/// Returns whether `rel_path` (relative to the repository root) must carry the header.
pub fn in_scope(rel_path: &str) -> bool {
    if rel_path.starts_with("vendor/") {
        return false;
    }
    let path = Path::new(rel_path);
    if path.file_name().is_some_and(|n| n == ".gitignore") {
        return true;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONS.contains(&e))
}

/// Wraps `text` in the comment syntax of `rel_path`, or `None` for an unknown file kind.
fn comment(rel_path: &str, text: &str) -> Option<String> {
    let path = Path::new(rel_path);
    if path.file_name().is_some_and(|n| n == ".gitignore") {
        return Some(format!("# {text}"));
    }
    match path.extension()?.to_str()? {
        "rs" => Some(format!("// {text}")),
        "md" => Some(format!("<!-- {text} -->")),
        "toml" | "yml" | "yaml" => Some(format!("# {text}")),
        _ => None,
    }
}

/// Checks that `content` starts with the three header lines for `rel_path`.
///
/// # Errors
///
/// Returns a message naming the file and the first line that is wrong.
pub fn check(rel_path: &str, content: &str) -> Result<(), String> {
    let license = if rel_path == "CODE_OF_CONDUCT.md" {
        "CC-BY-4.0"
    } else {
        LICENSE
    };
    let expected = [
        rel_path.to_owned(),
        format!("SPDX-License-Identifier: {license}"),
        format!("SPDX-FileCopyrightText: {COPYRIGHT}"),
    ];
    let mut lines = content.lines();
    for (n, text) in expected.iter().enumerate() {
        let want = comment(rel_path, text)
            .ok_or_else(|| format!("{rel_path}: no header syntax for this file type"))?;
        let got = lines.next().unwrap_or("");
        if got != want {
            return Err(format!(
                "{rel_path}: header line {} is {got:?}, expected {want:?}",
                n + 1
            ));
        }
    }
    Ok(())
}

/// Checks every in-scope `(path, content)` pair and returns all failures.
pub fn check_all(files: impl IntoIterator<Item = (String, String)>) -> Vec<String> {
    files
        .into_iter()
        .filter(|(path, _)| in_scope(path))
        .filter_map(|(path, content)| check(&path, &content).err())
        .collect()
}

/// Runs the check over `git ls-files` in `root`, printing every failure.
///
/// # Errors
///
/// Returns an error if git fails, a file cannot be read, or any header is wrong.
pub fn run(root: &Path) -> Result<(), String> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["ls-files", "-z"])
        .output()
        .map_err(|e| format!("cannot run git: {e}"))?;
    if !out.status.success() {
        return Err("git ls-files failed".to_owned());
    }
    let listing = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut files = Vec::new();
    for rel in listing.split('\0').filter(|p| in_scope(p)) {
        let content = std::fs::read_to_string(root.join(rel))
            .map_err(|e| format!("{rel}: cannot read: {e}"))?;
        files.push((rel.to_owned(), content));
    }
    let failures = check_all(files);
    for f in &failures {
        eprintln!("{f}");
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!("{} file(s) with a wrong header", failures.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUST: &str = "// src/cli.rs\n// SPDX-License-Identifier: MIT OR Apache-2.0\n// SPDX-FileCopyrightText: 2026 The smtop authors\n\nuse x;";

    #[test]
    fn accepts_rust_header() {
        assert!(check("src/cli.rs", RUST).is_ok());
    }

    #[test]
    fn rejects_wrong_path() {
        let err = check("src/other.rs", RUST).unwrap_err();
        assert!(err.contains("src/other.rs"));
    }

    #[test]
    fn rejects_missing_header_and_short_files() {
        assert!(check("src/cli.rs", "use x;\n").is_err());
        assert!(check("src/cli.rs", "").is_err());
    }

    #[test]
    fn rejects_wrong_license_and_copyright() {
        let c = RUST.replace("MIT OR Apache-2.0", "GPL-3.0");
        assert!(check("src/cli.rs", &c).is_err());
        let c = RUST.replace("2026 The smtop authors", "2025 Someone");
        assert!(check("src/cli.rs", &c).is_err());
    }

    #[test]
    fn markdown_and_toml_syntax() {
        let md = "<!-- README.md -->\n<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->\n<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->\n\n# T";
        assert!(check("README.md", md).is_ok());
        assert!(check("README.md", RUST).is_err());
        let toml = "# Cargo.toml\n# SPDX-License-Identifier: MIT OR Apache-2.0\n# SPDX-FileCopyrightText: 2026 The smtop authors\n";
        assert!(check("Cargo.toml", toml).is_ok());
        assert!(check("Cargo.toml", RUST).is_err());
        let yml = toml.replace("Cargo.toml", ".github/workflows/ci.yml");
        assert!(check(".github/workflows/ci.yml", &yml).is_ok());
        let ignore = toml.replace("Cargo.toml", ".gitignore");
        assert!(check(".gitignore", &ignore).is_ok());
    }

    #[test]
    fn code_of_conduct_uses_cc_by() {
        let mit = "<!-- CODE_OF_CONDUCT.md -->\n<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->\n<!-- SPDX-FileCopyrightText: 2026 The smtop authors -->\n";
        let cc = mit.replace("MIT OR Apache-2.0", "CC-BY-4.0");
        assert!(check("CODE_OF_CONDUCT.md", mit).is_err());
        assert!(check("CODE_OF_CONDUCT.md", &cc).is_ok());
    }

    #[test]
    fn unknown_extension_is_an_error() {
        assert!(check("x.json", RUST).is_err());
    }

    #[test]
    fn scope() {
        assert!(
            in_scope("src/lib.rs")
                && in_scope(".github/workflows/ci.yml")
                && in_scope(".gitignore")
        );
        assert!(in_scope("a/b.yaml") && in_scope("Cargo.toml") && in_scope("README.md"));
        assert!(
            !in_scope("Cargo.lock")
                && !in_scope("LICENSE-MIT")
                && !in_scope("LICENSE-APACHE")
                && !in_scope("vendor/dcgm/dcgm_agent.h")
                && !in_scope("vendor/x.rs")
                && !in_scope("x.json")
                && !in_scope("deep/.gitignore.bak")
        );
    }

    #[test]
    fn run_reports_every_failure() {
        let files = [("src/a.rs", RUST), ("src/cli.rs", RUST), ("Cargo.lock", "")];
        let failures = check_all(files.iter().map(|&(p, c)| (p.to_owned(), c.to_owned())));
        assert_eq!(failures.len(), 1);
        assert!(failures[0].contains("src/a.rs"));
    }
}
