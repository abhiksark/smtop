// src/app/clock.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Safe local wall-clock `"HH:MM:SS"` formatting via `TZ` and `TZif` parsing.

use std::path::{Component, Path};
use std::sync::OnceLock;
use std::time::SystemTime;

const SECS_PER_DAY: i64 = 86_400;
const DEFAULT_RULE_TIME_SECS: i32 = 2 * 3600;
const MAX_OFFSET_SECS: i32 = 26 * 3600;

/// Parsed local timezone definition resolved once at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeZone {
    initial_offset: i32,
    transitions: Vec<(i64, i32)>,
    footer: Option<PosixTz>,
}

/// Parsed `POSIX` `TZ` rule (`std offset [dst [offset][,start[/time],end[/time]]]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PosixTz {
    std_offset: i32,
    dst: Option<DstRule>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DstRule {
    dst_offset: i32,
    start: TransitionDay,
    start_secs: i32,
    end: TransitionDay,
    end_secs: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TransitionDay {
    /// `Jn` (`1..=365`, Feb 29 never counted).
    JulianNoLeap(u16),
    /// `n` (`0..=365`, zero-based day of year, Feb 29 counted in leap years).
    ZeroBasedJulian(u16),
    /// `Mm.w.d` (month `1..=12`, week `1..=5`, weekday `0..=6` with Sunday = 0).
    MonthWeekDay { month: u8, week: u8, weekday: u8 },
}

static LOCAL_TZ: OnceLock<TimeZone> = OnceLock::new();

impl TimeZone {
    /// Fixed `UTC` (`+00:00`) timezone.
    #[must_use]
    pub const fn utc() -> Self {
        Self {
            initial_offset: 0,
            transitions: Vec::new(),
            footer: None,
        }
    }

    const fn from_posix(posix: PosixTz) -> Self {
        let footer = if posix.dst.is_some() {
            Some(posix)
        } else {
            None
        };
        Self {
            initial_offset: posix.std_offset,
            transitions: Vec::new(),
            footer,
        }
    }

    /// Returns the `UTC` offset in seconds east of `UTC` at `unix_secs`.
    #[must_use]
    pub fn offset_at(&self, unix_secs: i64) -> i32 {
        if let Some(&(last_ts, last_off)) = self.transitions.last() {
            if unix_secs > last_ts {
                return self
                    .footer
                    .map_or(last_off, |posix| posix.offset_at(unix_secs));
            }
            let idx = self.transitions.partition_point(|&(ts, _)| ts <= unix_secs);
            if idx == 0 {
                self.initial_offset
            } else {
                self.transitions[idx - 1].1
            }
        } else if let Some(posix) = self.footer {
            posix.offset_at(unix_secs)
        } else {
            self.initial_offset
        }
    }

    /// Formats `time` as `"HH:MM:SS"` in this timezone.
    #[must_use]
    pub fn format_time(&self, time: SystemTime) -> String {
        let unix_secs = system_time_to_unix_secs(time);
        let offset = i64::from(self.offset_at(unix_secs));
        let local_secs = unix_secs.saturating_add(offset);
        let sec_of_day = local_secs.rem_euclid(SECS_PER_DAY);
        let hh = sec_of_day / 3600;
        let mm = (sec_of_day % 3600) / 60;
        let ss = sec_of_day % 60;
        format!("{hh:02}:{mm:02}:{ss:02}")
    }
}

fn system_time_to_unix_secs(time: SystemTime) -> i64 {
    match time.duration_since(SystemTime::UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
        Err(e) => {
            let dur = e.duration();
            let whole = i64::try_from(dur.as_secs()).unwrap_or(i64::MAX);
            let extra = i64::from(dur.subsec_nanos() > 0);
            -(whole.saturating_add(extra))
        }
    }
}

struct TzifHeader {
    version: u8,
    isutcnt: usize,
    isstdcnt: usize,
    leapcnt: usize,
    timecnt: usize,
    typecnt: usize,
    charcnt: usize,
}

fn read_u32_be(slice: &[u8]) -> Option<u32> {
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_be_bytes(arr))
}

fn read_i32_be(slice: &[u8]) -> Option<i32> {
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(i32::from_be_bytes(arr))
}

fn read_i64_be(slice: &[u8]) -> Option<i64> {
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(i64::from_be_bytes(arr))
}

fn parse_tzif_header(bytes: &[u8]) -> Option<TzifHeader> {
    if bytes.len() < 44 || &bytes[0..4] != b"TZif" {
        return None;
    }
    let version = bytes[4];
    if version != 0 && !matches!(version, b'2'..=b'9') {
        return None;
    }
    Some(TzifHeader {
        version,
        isutcnt: usize::try_from(read_u32_be(&bytes[20..24])?).ok()?,
        isstdcnt: usize::try_from(read_u32_be(&bytes[24..28])?).ok()?,
        leapcnt: usize::try_from(read_u32_be(&bytes[28..32])?).ok()?,
        timecnt: usize::try_from(read_u32_be(&bytes[32..36])?).ok()?,
        typecnt: usize::try_from(read_u32_be(&bytes[36..40])?).ok()?,
        charcnt: usize::try_from(read_u32_be(&bytes[40..44])?).ok()?,
    })
}

fn tzif_block_len(hdr: &TzifHeader, wide: bool) -> Option<usize> {
    let time_sz: usize = if wide { 8 } else { 4 };
    let leap_sz: usize = if wide { 12 } else { 8 };
    44_usize
        .checked_add(hdr.timecnt.checked_mul(time_sz + 1)?)?
        .checked_add(hdr.typecnt.checked_mul(6)?)?
        .checked_add(hdr.charcnt)?
        .checked_add(hdr.leapcnt.checked_mul(leap_sz)?)?
        .checked_add(hdr.isstdcnt)?
        .checked_add(hdr.isutcnt)
}

fn parse_tzif_data(bytes: &[u8], hdr: &TzifHeader, wide: bool) -> Option<(i32, Vec<(i64, i32)>)> {
    if hdr.typecnt == 0 {
        return None;
    }
    let total = tzif_block_len(hdr, wide)?;
    if bytes.len() < total {
        return None;
    }
    let time_sz: usize = if wide { 8 } else { 4 };
    let times_start = 44;
    let types_start = times_start + hdr.timecnt * time_sz;
    let ttinfo_start = types_start + hdr.timecnt;

    let mut offsets = Vec::with_capacity(hdr.typecnt);
    for i in 0..hdr.typecnt {
        let pos = ttinfo_start + i * 6;
        let utoff = read_i32_be(&bytes[pos..pos + 4])?;
        if utoff.abs() > MAX_OFFSET_SECS {
            return None;
        }
        offsets.push(utoff);
    }

    let mut transitions = Vec::with_capacity(hdr.timecnt);
    for i in 0..hdr.timecnt {
        let t_pos = times_start + i * time_sz;
        let ts = if wide {
            read_i64_be(&bytes[t_pos..t_pos + 8])?
        } else {
            i64::from(read_i32_be(&bytes[t_pos..t_pos + 4])?)
        };
        let type_idx = usize::from(bytes[types_start + i]);
        let &utoff = offsets.get(type_idx)?;
        transitions.push((ts, utoff));
    }

    Some((offsets[0], transitions))
}

/// Parses raw `TZif` (version 1, 2, 3, or 4) zoneinfo bytes.
#[must_use]
pub fn parse_tzif(bytes: &[u8]) -> Option<TimeZone> {
    let hdr1 = parse_tzif_header(bytes)?;
    let v1_len = tzif_block_len(&hdr1, false)?;
    if bytes.len() < v1_len {
        return None;
    }

    if hdr1.version == 0 {
        let (initial_offset, transitions) = parse_tzif_data(bytes, &hdr1, false)?;
        return Some(TimeZone {
            initial_offset,
            transitions,
            footer: None,
        });
    }

    let v2_bytes = &bytes[v1_len..];
    let hdr2 = parse_tzif_header(v2_bytes)?;
    let v2_len = tzif_block_len(&hdr2, true)?;
    let (initial_offset, transitions) = parse_tzif_data(v2_bytes, &hdr2, true)?;

    let tail = &v2_bytes[v2_len..];
    let footer = parse_tzif_footer(tail);
    Some(TimeZone {
        initial_offset,
        transitions,
        footer,
    })
}

fn parse_tzif_footer(tail: &[u8]) -> Option<PosixTz> {
    let text = std::str::from_utf8(tail).ok()?;
    let stripped = text.strip_prefix('\n')?;
    let line = stripped.split('\n').next()?.trim();
    if line.is_empty() {
        return None;
    }
    parse_posix_tz(line)
}

impl PosixTz {
    fn offset_at(self, unix_secs: i64) -> i32 {
        let Some(rule) = self.dst else {
            return self.std_offset;
        };
        let approx_days =
            (unix_secs.saturating_add(i64::from(self.std_offset))).div_euclid(SECS_PER_DAY);
        let year = civil_year_from_days(approx_days);
        let start_utc = rule.start.unix_day_in_year(year) * SECS_PER_DAY
            + i64::from(rule.start_secs)
            - i64::from(self.std_offset);
        let end_utc = rule.end.unix_day_in_year(year) * SECS_PER_DAY + i64::from(rule.end_secs)
            - i64::from(rule.dst_offset);

        let in_dst = if start_utc <= end_utc {
            unix_secs >= start_utc && unix_secs < end_utc
        } else {
            unix_secs >= start_utc || unix_secs < end_utc
        };
        if in_dst {
            rule.dst_offset
        } else {
            self.std_offset
        }
    }
}

impl TransitionDay {
    fn unix_day_in_year(self, year: i32) -> i64 {
        match self {
            Self::ZeroBasedJulian(n) => days_from_civil(year, 1, 1) + i64::from(n),
            Self::JulianNoLeap(n) => {
                let leap_shift = i64::from(is_leap_year(year) && n >= 60);
                days_from_civil(year, 1, 1) + i64::from(n.saturating_sub(1)) + leap_shift
            }
            Self::MonthWeekDay {
                month,
                week,
                weekday,
            } => {
                let first = days_from_civil(year, month, 1);
                let first_wday = (first + 4).rem_euclid(7);
                let delta = (i64::from(weekday) - first_wday).rem_euclid(7);
                let mut day = first + delta + 7 * i64::from(week.saturating_sub(1));
                let next_month = if month == 12 {
                    days_from_civil(year.saturating_add(1), 1, 1)
                } else {
                    days_from_civil(year, month + 1, 1)
                };
                while day >= next_month {
                    day -= 7;
                }
                day
            }
        }
    }
}

const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

const fn days_from_civil(year: i32, month: u8, day: u8) -> i64 {
    let y = year as i64 - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_year_from_days(days: i64) -> i32 {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    i32::try_from(year).unwrap_or(1970)
}

fn consume_tz_name(s: &str) -> Option<&str> {
    if let Some(rest) = s.strip_prefix('<') {
        let end = rest.find('>')?;
        if end < 1 {
            return None;
        }
        let name = &rest[..end];
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-')
        {
            return None;
        }
        Some(&rest[end + 1..])
    } else {
        let end = s.bytes().take_while(u8::is_ascii_alphabetic).count();
        if end < 3 {
            return None;
        }
        Some(&s[end..])
    }
}

fn consume_uint(s: &str) -> Option<(u32, &str)> {
    let digits = s.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    let val: u32 = s[..digits].parse().ok()?;
    Some((val, &s[digits..]))
}

fn consume_hms(s: &str, max_hours: u32) -> Option<(i32, &str)> {
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        (-1_i32, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (1_i32, r)
    } else {
        (1_i32, s)
    };
    let (hh, mut rest) = consume_uint(rest)?;
    if hh > max_hours {
        return None;
    }
    let mut mm = 0_u32;
    let mut ss = 0_u32;
    if let Some(after_colon) = rest.strip_prefix(':') {
        let (m, r2) = consume_uint(after_colon)?;
        if m > 59 {
            return None;
        }
        mm = m;
        rest = r2;
        if let Some(after_second_colon) = rest.strip_prefix(':') {
            let (sec, r3) = consume_uint(after_second_colon)?;
            if sec > 59 {
                return None;
            }
            ss = sec;
            rest = r3;
        }
    }
    let total = i32::try_from(hh * 3600 + mm * 60 + ss).ok()?;
    Some((sign * total, rest))
}

fn parse_rule_part(s: &str) -> Option<(TransitionDay, i32)> {
    let (day_part, time_secs) = if let Some((d, t)) = s.split_once('/') {
        let (secs, rem) = consume_hms(t, 167)?;
        if !rem.is_empty() {
            return None;
        }
        (d, secs)
    } else {
        (s, DEFAULT_RULE_TIME_SECS)
    };

    let day = if let Some(m_spec) = day_part.strip_prefix('M') {
        let mut parts = m_spec.split('.');
        let month: u8 = parts.next()?.parse().ok()?;
        let week: u8 = parts.next()?.parse().ok()?;
        let weekday: u8 = parts.next()?.parse().ok()?;
        if parts.next().is_some()
            || !(1..=12).contains(&month)
            || !(1..=5).contains(&week)
            || weekday > 6
        {
            return None;
        }
        TransitionDay::MonthWeekDay {
            month,
            week,
            weekday,
        }
    } else if let Some(j_spec) = day_part.strip_prefix('J') {
        let n: u16 = j_spec.parse().ok()?;
        if !(1..=365).contains(&n) {
            return None;
        }
        TransitionDay::JulianNoLeap(n)
    } else {
        let n: u16 = day_part.parse().ok()?;
        if n > 365 {
            return None;
        }
        TransitionDay::ZeroBasedJulian(n)
    };

    Some((day, time_secs))
}

fn parse_posix_tz(tz_str: &str) -> Option<PosixTz> {
    let rest = consume_tz_name(tz_str)?;
    // POSIX TZ positive offset is west of UTC, so east-of-UTC utoff negates it.
    let (west_std, rest) = consume_hms(rest, 24)?;
    let std_offset = -west_std;
    if rest.is_empty() {
        return Some(PosixTz {
            std_offset,
            dst: None,
        });
    }

    let rest = consume_tz_name(rest)?;
    let (dst_offset, rest) = if rest.starts_with(',') || rest.is_empty() {
        (std_offset + 3600, rest)
    } else {
        let (west_dst, r) = consume_hms(rest, 24)?;
        (-west_dst, r)
    };

    let rules_str = rest.strip_prefix(',')?;
    let (start_str, end_str) = rules_str.split_once(',')?;
    let (start, start_secs) = parse_rule_part(start_str)?;
    let (end, end_secs) = parse_rule_part(end_str)?;

    Some(PosixTz {
        std_offset,
        dst: Some(DstRule {
            dst_offset,
            start,
            start_secs,
            end,
            end_secs,
        }),
    })
}

fn is_safe_relative_zone(rel: &str) -> bool {
    !rel.is_empty()
        && Path::new(rel)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

fn load_tzif_path(path: &Path) -> Option<TimeZone> {
    let bytes = std::fs::read(path).ok()?;
    parse_tzif(&bytes)
}

fn load_zone_entry(entry: &str, root: &Path) -> Option<TimeZone> {
    if let Some(stripped) = entry.strip_prefix('/') {
        let candidate = if root == Path::new("/") {
            Path::new(entry).to_path_buf()
        } else {
            root.join(stripped)
        };
        return load_tzif_path(&candidate);
    }
    if is_safe_relative_zone(entry) {
        return load_tzif_path(&root.join("usr/share/zoneinfo").join(entry));
    }
    None
}

/// Resolves the active [`TimeZone`] from an optional `TZ` value and filesystem `root`.
#[must_use]
pub fn resolve_timezone(tz_env: Option<&str>, root: &Path) -> TimeZone {
    let Some(raw) = tz_env else {
        return load_tzif_path(&root.join("etc/localtime")).unwrap_or_else(TimeZone::utc);
    };
    if raw.is_empty() {
        return TimeZone::utc();
    }
    if let Some(colon_entry) = raw.strip_prefix(':') {
        if colon_entry.is_empty() {
            return TimeZone::utc();
        }
        return load_zone_entry(colon_entry, root).unwrap_or_else(TimeZone::utc);
    }
    if raw.starts_with('/') {
        return load_zone_entry(raw, root).unwrap_or_else(TimeZone::utc);
    }
    if let Some(tz) = load_zone_entry(raw, root) {
        return tz;
    }
    if let Some(posix) = parse_posix_tz(raw) {
        return TimeZone::from_posix(posix);
    }
    TimeZone::utc()
}

/// Formats `time` as `"HH:MM:SS"` using the process's cached local timezone.
#[must_use]
pub fn format_wall_clock(time: SystemTime) -> String {
    let tz = LOCAL_TZ
        .get_or_init(|| resolve_timezone(std::env::var("TZ").ok().as_deref(), Path::new("/")));
    tz.format_time(time)
}

/// Formats [`SystemTime::now`] as `"HH:MM:SS"` in local time.
#[must_use]
pub fn format_now() -> String {
    format_wall_clock(SystemTime::now())
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::source::host::tests::TestRoot;

    fn at_unix(secs: i64) -> SystemTime {
        if secs >= 0 {
            SystemTime::UNIX_EPOCH + Duration::from_secs(u64::try_from(secs).unwrap())
        } else {
            SystemTime::UNIX_EPOCH - Duration::from_secs(u64::try_from(-secs).unwrap())
        }
    }

    fn build_tzif_block(
        version: u8,
        wide: bool,
        transitions: &[(i64, u8)],
        ttinfos: &[(i32, bool)],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"TZif");
        out.push(version);
        out.extend_from_slice(&[0_u8; 15]);
        let isutcnt = 0_u32;
        let isstdcnt = 0_u32;
        let leapcnt = 0_u32;
        let timecnt = u32::try_from(transitions.len()).unwrap();
        let typecnt = u32::try_from(ttinfos.len()).unwrap();
        let charcnt = 4_u32;
        for c in [isutcnt, isstdcnt, leapcnt, timecnt, typecnt, charcnt] {
            out.extend_from_slice(&c.to_be_bytes());
        }
        for &(ts, _) in transitions {
            if wide {
                out.extend_from_slice(&ts.to_be_bytes());
            } else {
                out.extend_from_slice(&(i32::try_from(ts).unwrap()).to_be_bytes());
            }
        }
        for &(_, ty) in transitions {
            out.push(ty);
        }
        for &(utoff, is_dst) in ttinfos {
            out.extend_from_slice(&utoff.to_be_bytes());
            out.push(u8::from(is_dst));
            out.push(0);
        }
        out.extend_from_slice(b"LMT\0");
        out
    }

    fn build_tzif_v2(
        transitions: &[(i64, u8)],
        ttinfos: &[(i32, bool)],
        footer: Option<&str>,
    ) -> Vec<u8> {
        let mut out = build_tzif_block(b'2', false, &[], &[(ttinfos[0].0, ttinfos[0].1)]);
        out.extend_from_slice(&build_tzif_block(b'2', true, transitions, ttinfos));
        if let Some(f) = footer {
            out.push(b'\n');
            out.extend_from_slice(f.as_bytes());
            out.push(b'\n');
        }
        out
    }

    #[test]
    fn utc_formatting_covers_epoch_wraparound_and_pre_epoch() {
        let utc = TimeZone::utc();
        assert_eq!(utc.format_time(at_unix(0)), "00:00:00");
        assert_eq!(
            utc.format_time(at_unix(13 * 3600 + 45 * 60 + 9)),
            "13:45:09"
        );
        assert_eq!(utc.format_time(at_unix(86_399)), "23:59:59");
        assert_eq!(utc.format_time(at_unix(86_400)), "00:00:00");
        assert_eq!(utc.format_time(at_unix(-1)), "23:59:59");
        assert_eq!(
            utc.format_time(SystemTime::UNIX_EPOCH - Duration::from_millis(1500)),
            "23:59:58"
        );
    }

    #[test]
    fn tzif_v1_and_v2_offsets_transitions_and_posix_footers() {
        // TZif v1 fixed +05:30 (+19800 s) and v1 with explicit transitions.
        let v1_ist = build_tzif_block(0, false, &[], &[(19_800, false)]);
        let tz_ist = parse_tzif(&v1_ist).expect("valid v1 TZif");
        assert_eq!(tz_ist.format_time(at_unix(0)), "05:30:00");
        assert_eq!(tz_ist.format_time(at_unix(20 * 3600)), "01:30:00");

        let v1_trans = build_tzif_block(0, false, &[(3600, 1)], &[(0, false), (3600, true)]);
        let tz_v1_trans = parse_tzif(&v1_trans).expect("valid v1 with transition");
        assert_eq!(tz_v1_trans.format_time(at_unix(1800)), "00:30:00");
        assert_eq!(tz_v1_trans.format_time(at_unix(3600)), "02:00:00");

        // TZif v2 with EST (-18000) -> EDT (-14400) transition at t = 1_000_000,
        // plus trailing POSIX rule EST5EDT,M3.2.0,M11.1.0 for post-2037 timestamps.
        let v2_ny = build_tzif_v2(
            &[(1_000_000, 1), (2_000_000, 0)],
            &[(-18_000, false), (-14_400, true)],
            Some("EST5EDT,M3.2.0,M11.1.0"),
        );
        let tz_ny = parse_tzif(&v2_ny).expect("valid v2 TZif");
        assert_eq!(tz_ny.format_time(at_unix(2 * 3600)), "21:00:00");
        assert_eq!(tz_ny.format_time(at_unix(999_999)), "08:46:39");
        assert_eq!(tz_ny.format_time(at_unix(1_000_000)), "09:46:40");
        // 2040-07-15 12:00:00 UTC -> EDT (-04:00) -> 08:00:00.
        assert_eq!(tz_ny.format_time(at_unix(2_225_966_400)), "08:00:00");
        // 2040-12-15 12:00:00 UTC -> EST (-05:00) -> 07:00:00.
        assert_eq!(tz_ny.format_time(at_unix(2_239_185_600)), "07:00:00");

        // TZif v2 without footer falls back to last transition offset after last transition.
        let v2_no_footer = build_tzif_v2(&[(100, 0)], &[(7200, false)], Some(""));
        let tz_without_footer = parse_tzif(&v2_no_footer).expect("valid v2 empty footer");
        assert_eq!(tz_without_footer.format_time(at_unix(500)), "02:08:20");

        // Angle-bracket POSIX footer (<+0530>-5:30).
        let v2_bracket = build_tzif_v2(&[(100, 0)], &[(19_800, false)], Some("<+0530>-5:30"));
        let tz_bracket = parse_tzif(&v2_bracket).expect("valid bracket TZif");
        assert_eq!(tz_bracket.format_time(at_unix(10_000)), "08:16:40");
    }

    #[test]
    fn malformed_tzif_and_posix_inputs_are_rejected_safely() {
        assert!(parse_tzif(b"").is_none());
        assert!(parse_tzif(b"NOPE0000000000000000000000000000000000000000").is_none());
        let bad_ver = build_tzif_block(b'1', false, &[], &[(0, false)]);
        assert!(parse_tzif(&bad_ver).is_none());
        let zero_types = build_tzif_block(0, false, &[], &[]);
        assert!(parse_tzif(&zero_types).is_none());
        let bad_type_idx = build_tzif_block(0, false, &[(100, 5)], &[(0, false)]);
        assert!(parse_tzif(&bad_type_idx).is_none());
        let huge_offset = build_tzif_block(0, false, &[], &[(200_000, false)]);
        assert!(parse_tzif(&huge_offset).is_none());

        let mut trunc_v1 = build_tzif_block(0, false, &[(100, 0)], &[(0, false)]);
        trunc_v1.truncate(48);
        assert!(parse_tzif(&trunc_v1).is_none());

        let mut trunc_v2 = build_tzif_v2(&[(100, 0)], &[(0, false)], None);
        trunc_v2.truncate(60);
        assert!(parse_tzif(&trunc_v2).is_none());

        // Malformed POSIX TZ strings.
        for bad in [
            "",
            "AB0",
            "<>0",
            "<bad!>0",
            "UTC25",
            "UTC0:60",
            "UTC0:00:60",
            "EST5EDT",
            "EST5EDT,M13.1.0,M11.1.0",
            "EST5EDT,M3.6.0,M11.1.0",
            "EST5EDT,M3.1.7,M11.1.0",
            "EST5EDT,M3.1.0.1,M11.1.0",
            "EST5EDT,J0,J300",
            "EST5EDT,J366,J300",
            "EST5EDT,366,300",
            "EST5EDT,M3.2.0/2x,M11.1.0",
        ] {
            assert!(parse_posix_tz(bad).is_none(), "expected None for {bad:?}");
        }
    }

    #[test]
    fn resolve_timezone_handles_files_posix_strings_and_fallbacks() {
        let dir = TestRoot::new("clock-tz");
        assert_eq!(resolve_timezone(None, dir.path()), TimeZone::utc());

        dir.write("etc/localtime", "corrupt");
        assert_eq!(resolve_timezone(None, dir.path()), TimeZone::utc());

        let jst_bytes = build_tzif_v2(&[], &[(32_400, false)], Some("JST-9"));
        std::fs::write(dir.path().join("etc/localtime"), &jst_bytes).unwrap();
        let jst = resolve_timezone(None, dir.path());
        assert_eq!(jst.format_time(at_unix(0)), "09:00:00");

        assert_eq!(resolve_timezone(Some(""), dir.path()), TimeZone::utc());
        assert_eq!(resolve_timezone(Some(":"), dir.path()), TimeZone::utc());
        assert_eq!(
            resolve_timezone(Some(":/etc/localtime"), dir.path()).format_time(at_unix(0)),
            "09:00:00"
        );
        assert_eq!(
            resolve_timezone(Some("/etc/localtime"), dir.path()).format_time(at_unix(0)),
            "09:00:00"
        );

        dir.mkdir("usr/share/zoneinfo/Asia");
        std::fs::write(dir.path().join("usr/share/zoneinfo/Asia/Tokyo"), &jst_bytes).unwrap();
        assert_eq!(
            resolve_timezone(Some(":Asia/Tokyo"), dir.path()).format_time(at_unix(0)),
            "09:00:00"
        );
        assert_eq!(
            resolve_timezone(Some("Asia/Tokyo"), dir.path()).format_time(at_unix(0)),
            "09:00:00"
        );
        assert_eq!(
            resolve_timezone(Some(":../etc/localtime"), dir.path()),
            TimeZone::utc()
        );

        // POSIX TZ strings: fixed, explicit + sign, half-hour, explicit DST offset, Julian, and southern-hemisphere DST.
        assert_eq!(
            resolve_timezone(Some("UTC+2"), dir.path()).format_time(at_unix(3 * 3600)),
            "01:00:00"
        );
        assert_eq!(
            resolve_timezone(Some("IST-5:30"), dir.path()).format_time(at_unix(0)),
            "05:30:00"
        );
        assert_eq!(
            resolve_timezone(Some("<+0545>-5:45:00"), dir.path()).format_time(at_unix(0)),
            "05:45:00"
        );
        let cet = resolve_timezone(Some("CET-1CEST-2,M3.5.0/2,M12.5.0/3"), dir.path());
        assert_eq!(cet.format_time(at_unix(1_782_864_000)), "02:00:00");
        assert_eq!(cet.format_time(at_unix(1_798_675_200)), "01:00:00");

        // Leap year (2024) JulianNoLeap vs ZeroBasedJulian.
        let julian_leap = resolve_timezone(Some("EST5EDT,J60/2,J300/2"), dir.path());
        // 2024-03-01 12:00:00 UTC = 1_709_294_400 -> EDT (-04:00) -> 08:00:00.
        assert_eq!(julian_leap.format_time(at_unix(1_709_294_400)), "08:00:00");
        let zero_julian = resolve_timezone(Some("EST5EDT,60,300"), dir.path());
        assert_eq!(zero_julian.format_time(at_unix(1_796_083_200)), "19:00:00");

        let syd = resolve_timezone(Some("AEST-10AEDT,M10.1.0/2,M4.1.0/3"), dir.path());
        assert_eq!(syd.format_time(at_unix(1_768_435_200)), "11:00:00");
        assert_eq!(syd.format_time(at_unix(1_782_864_000)), "10:00:00");

        assert_eq!(resolve_timezone(Some("UTC"), dir.path()), TimeZone::utc());
        assert_eq!(resolve_timezone(Some("GMT0"), dir.path()), TimeZone::utc());
        assert_eq!(
            resolve_timezone(Some("???invalid"), dir.path()),
            TimeZone::utc()
        );

        let now_str = format_now();
        assert_eq!(now_str.len(), 8);
        assert_eq!(&now_str[2..3], ":");
        assert_eq!(&now_str[5..6], ":");
    }
}
