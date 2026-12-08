// xtask/src/coverage.rs
// SPDX-License-Identifier: MIT OR Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Coverage thresholds read from `cargo llvm-cov --json --summary-only`.

use serde_json::Value;

/// Checks `summary_json` (from `cargo llvm-cov --json --summary-only`) against the floors.
///
/// A report with zero branches passes the branch floor. A `min_branches` of 0 skips it.
///
/// # Errors
///
/// Returns a message naming each metric below its floor, or the parse problem.
pub fn check(summary_json: &str, min_lines: f64, min_branches: f64) -> Result<(), String> {
    let doc: Value =
        serde_json::from_str(summary_json).map_err(|e| format!("bad coverage JSON: {e}"))?;
    let totals = &doc["data"][0]["totals"];
    let lines = totals["lines"]["percent"]
        .as_f64()
        .ok_or("coverage JSON has no data[0].totals.lines.percent")?;
    let mut failures = Vec::new();
    if lines < min_lines {
        failures.push(format!("lines {lines:.2}% is below the {min_lines}% floor"));
    }
    if min_branches > 0.0 {
        let branches = &totals["branches"];
        let percent = branches["percent"]
            .as_f64()
            .ok_or("coverage JSON has no data[0].totals.branches.percent")?;
        let count = branches["count"]
            .as_u64()
            .ok_or("coverage JSON has no data[0].totals.branches.count")?;
        if count > 0 && percent < min_branches {
            failures.push(format!(
                "branches {percent:.2}% is below the {min_branches}% floor"
            ));
        }
    }
    if failures.is_empty() {
        println!("coverage: lines {lines:.2}% (floor {min_lines}%)");
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(lines: f64, branches: f64, branch_count: u64) -> String {
        format!(
            r#"{{"data":[{{"totals":{{"lines":{{"percent":{lines}}},"branches":{{"percent":{branches},"count":{branch_count}}}}}}}]}}"#
        )
    }

    #[test]
    fn passes_at_floor() {
        assert!(check(&json(90.0, 80.0, 10), 90.0, 80.0).is_ok());
    }
    #[test]
    fn fails_low_lines() {
        assert!(
            check(&json(89.9, 95.0, 10), 90.0, 80.0)
                .unwrap_err()
                .contains("lines")
        );
    }
    #[test]
    fn fails_low_branches() {
        assert!(
            check(&json(95.0, 79.0, 10), 90.0, 80.0)
                .unwrap_err()
                .contains("branches")
        );
    }
    #[test]
    fn no_branches_passes() {
        assert!(check(&json(95.0, 0.0, 0), 90.0, 80.0).is_ok());
    }
    #[test]
    fn lines_only_ignores_branches() {
        assert!(check(&json(95.0, 0.0, 10), 90.0, 0.0).is_ok());
    }
    #[test]
    fn missing_branch_count_is_an_error() {
        let no_count =
            r#"{"data":[{"totals":{"lines":{"percent":95.0},"branches":{"percent":0.0}}}]}"#;
        assert!(
            check(no_count, 90.0, 80.0)
                .unwrap_err()
                .contains("branches.count")
        );
        assert!(check(no_count, 90.0, 0.0).is_ok());
    }
    #[test]
    fn rejects_bad_json() {
        assert!(check("not json", 90.0, 80.0).unwrap_err().contains("JSON"));
        assert!(check("{}", 90.0, 80.0).is_err());
    }
}
