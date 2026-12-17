// src/cli.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Command-line definitions.

use crate::ui::palette::ColorScheme;
use clap::{Parser, Subcommand, ValueEnum};

/// Terminal monitor for NVIDIA datacenter GPUs, built on DCGM profiling
/// counters.
#[derive(Debug, Parser)]
#[command(version, args_conflicts_with_subcommands = true)]
pub struct Cli {
    /// Subcommand to run instead of the live view.
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Seconds between samples, from 0.1 to 60.
    #[arg(long, default_value_t = 1.0, value_parser = parse_interval)]
    pub interval: f64,

    /// Run on synthetic data instead of a real node.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "train")]
    pub demo: Option<Scenario>,

    /// Number of simulated GPUs, from 1 to 8; needs --demo.
    #[arg(long, requires = "demo", value_parser = clap::value_parser!(u8).range(1..=8))]
    pub gpus: Option<u8>,

    /// Simulate MIG partitions; needs --demo.
    #[arg(long, requires = "demo")]
    pub mig: bool,

    /// How values map to colors.
    #[arg(long, value_enum, default_value_t = ColorScheme::Metric)]
    pub colors: ColorScheme,

    /// Show optional video encoder/decoder (NVENC/NVDEC) utilization.
    #[arg(long)]
    pub media: bool,
}

/// Subcommands.
#[derive(Clone, Copy, Debug, Subcommand)]
pub enum Command {
    /// Print a report about this node for the smtop developers.
    Doctor,
}

/// A synthetic workload for `--demo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Scenario {
    /// A training job.
    Train,
    /// An inference server.
    Infer,
}

/// Parses `--interval`, accepting 0.1 to 60 seconds.
fn parse_interval(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("`{s}` is not a number"))?;
    if (0.1..=60.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{s} is outside 0.1 to 60"))
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    #[expect(clippy::float_cmp)]
    fn defaults() {
        let c = Cli::try_parse_from(["smtop"]).unwrap();
        assert_eq!(c.interval, 1.0);
        assert_eq!(c.demo, None);
        assert_eq!(c.colors, ColorScheme::Metric);
        assert!(!c.media);
        assert!(c.command.is_none());
    }
    #[test]
    fn demo_without_value_is_train() {
        assert_eq!(
            Cli::try_parse_from(["smtop", "--demo"]).unwrap().demo,
            Some(Scenario::Train)
        );
    }
    #[test]
    fn demo_infer_with_gpus_and_mig() {
        let c = Cli::try_parse_from(["smtop", "--demo", "infer", "--gpus", "4", "--mig"]).unwrap();
        assert_eq!(
            (c.demo, c.gpus, c.mig),
            (Some(Scenario::Infer), Some(4), true)
        );
    }
    #[test]
    fn gpus_needs_demo() {
        assert!(Cli::try_parse_from(["smtop", "--gpus", "4"]).is_err());
    }
    #[test]
    fn mig_needs_demo() {
        assert!(Cli::try_parse_from(["smtop", "--mig"]).is_err());
    }
    #[test]
    fn gpus_range() {
        assert!(Cli::try_parse_from(["smtop", "--demo", "--gpus", "0"]).is_err());
        assert!(Cli::try_parse_from(["smtop", "--demo", "--gpus", "9"]).is_err());
    }
    #[test]
    #[expect(clippy::float_cmp)]
    fn interval_range() {
        assert!(Cli::try_parse_from(["smtop", "--interval", "0"]).is_err());
        assert!(Cli::try_parse_from(["smtop", "--interval", "61"]).is_err());
        assert!(Cli::try_parse_from(["smtop", "--interval", "abc"]).is_err());
        assert_eq!(
            Cli::try_parse_from(["smtop", "--interval", "0.5"])
                .unwrap()
                .interval,
            0.5
        );
    }
    #[test]
    fn colors_flag() {
        assert_eq!(
            Cli::try_parse_from(["smtop", "--colors", "heat"])
                .unwrap()
                .colors,
            ColorScheme::Heat
        );
    }
    #[test]
    fn media_flag() {
        assert!(Cli::try_parse_from(["smtop", "--media"]).unwrap().media);
        assert!(
            Cli::try_parse_from(["smtop", "--demo", "--media"])
                .unwrap()
                .media
        );
    }
    #[test]
    fn help_describes_live_options_without_placeholder_text() {
        let help = Cli::command().render_long_help().to_string();
        assert!(!help.contains("not built yet"));
        assert!(help.contains("--demo"));
        assert!(help.contains("--colors"));
        assert!(help.contains("--media"));
        assert!(help.contains("doctor  Print a report about this node"));
    }
    #[test]
    fn doctor_subcommand_and_flag_conflicts() {
        assert!(matches!(
            Cli::try_parse_from(["smtop", "doctor"]).unwrap().command,
            Some(Command::Doctor)
        ));
        assert!(Cli::try_parse_from(["smtop", "--demo", "doctor"]).is_err());
        assert!(Cli::try_parse_from(["smtop", "--interval", "2", "doctor"]).is_err());
    }
}
