// src/source/dcgm/value.rs
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 The smtop authors

//! Pure decoding of DCGM `dcgmFieldValue_v2` records and sentinel values.

use std::fmt;
use std::os::raw::c_char;

use super::sys;

const FT_DOUBLE: u16 = sys::DCGM_FT_DOUBLE as u16;
const FT_INT64: u16 = sys::DCGM_FT_INT64 as u16;
const FT_TIMESTAMP: u16 = sys::DCGM_FT_TIMESTAMP as u16;
const FT_STRING: u16 = sys::DCGM_FT_STRING as u16;

const INT64_BLANK: i64 = sys::DCGM_INT64_BLANK.cast_signed();
const INT64_NOT_SUPPORTED: i64 = sys::DCGM_INT64_NOT_SUPPORTED.cast_signed();

macro_rules! without_nul {
    ($lit:expr) => {
        match $lit.as_slice() {
            [head @ .., 0] => head,
            all => all,
        }
    };
}

const STR_BLANK: &[u8] = without_nul!(sys::DCGM_STR_BLANK);
const STR_NOT_FOUND: &[u8] = without_nul!(sys::DCGM_STR_NOT_FOUND);
const STR_NOT_SUPPORTED: &[u8] = without_nul!(sys::DCGM_STR_NOT_SUPPORTED);
const STR_NOT_PERMISSIONED: &[u8] = without_nul!(sys::DCGM_STR_NOT_PERMISSIONED);

/// A decoded DCGM field value, with sentinels mapped to [`Blank`](Self::Blank)
/// or [`Unsupported`](Self::Unsupported).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Value {
    Int(i64),
    Float(f64),
    Str(String),
    Blank,
    Unsupported,
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(n) => write!(f, "{n}"),
            Self::Float(n) => write!(f, "{n:.3}"),
            Self::Str(s) => f.write_str(s),
            Self::Blank => f.write_str("blank"),
            Self::Unsupported => f.write_str("not supported"),
        }
    }
}

/// One decoded reading for an `(entity_group, gpu, field)` triple.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FieldReading {
    pub entity_group: u32,
    pub gpu: u32,
    pub field: u16,
    pub value: Value,
}

/// Decodes one `dcgmFieldValue_v2` record.
pub(crate) fn decode(v: &sys::dcgmFieldValue_v2) -> FieldReading {
    let value = decode_value(v);
    FieldReading {
        entity_group: v.entityGroupId,
        gpu: v.entityId,
        field: v.fieldId,
        value,
    }
}

fn decode_value(v: &sys::dcgmFieldValue_v2) -> Value {
    if v.status == sys::DCGM_ST_NOT_SUPPORTED {
        return Value::Unsupported;
    }
    if v.status != sys::DCGM_ST_OK {
        return Value::Blank;
    }
    match v.fieldType {
        FT_DOUBLE => {
            // SAFETY: `v.fieldType == DCGM_FT_DOUBLE` selects the `dbl` union variant,
            // and every 8-byte bit pattern is a valid `f64` (NaN and infinities are handled below).
            let n = unsafe { v.value.dbl };
            if !n.is_finite() {
                Value::Blank
            } else if n >= sys::DCGM_FP64_BLANK {
                if n.to_bits() == sys::DCGM_FP64_NOT_SUPPORTED.to_bits() {
                    Value::Unsupported
                } else {
                    Value::Blank
                }
            } else {
                Value::Float(n)
            }
        }
        FT_INT64 | FT_TIMESTAMP => {
            // SAFETY: `v.fieldType` is `DCGM_FT_INT64` or `DCGM_FT_TIMESTAMP`, selecting
            // the `i64_` union variant, and every 8-byte bit pattern is a valid `i64`.
            let n = unsafe { v.value.i64_ };
            if n >= INT64_BLANK {
                if n == INT64_NOT_SUPPORTED {
                    Value::Unsupported
                } else {
                    Value::Blank
                }
            } else {
                Value::Int(n)
            }
        }
        FT_STRING => {
            // SAFETY: `v.fieldType == DCGM_FT_STRING` selects the `str_` union variant,
            // and every byte pattern is valid for `[c_char; 256]`.
            let raw = unsafe { &v.value.str_ };
            decode_string(raw)
        }
        _ => Value::Blank,
    }
}

fn decode_string(raw: &[c_char; 256]) -> Value {
    let bytes = raw.map(c_char::cast_unsigned);
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    match &bytes[..len] {
        STR_NOT_SUPPORTED => Value::Unsupported,
        STR_BLANK | STR_NOT_FOUND | STR_NOT_PERMISSIONED => Value::Blank,
        slice if slice.len() >= 6 && slice.starts_with(b"<<<") && slice.ends_with(b">>>") => {
            Value::Blank
        }
        slice => Value::Str(String::from_utf8_lossy(slice).into_owned()),
    }
}

#[cfg(test)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests {
    use std::os::raw::c_char;

    use super::*;

    fn record(
        status: i32,
        field_type: u8,
        fill: impl FnOnce(&mut sys::dcgmFieldValue_v2),
    ) -> sys::dcgmFieldValue_v2 {
        let mut rec = sys::dcgmFieldValue_v2 {
            version: sys::dcgmFieldValue_version2,
            status,
            fieldType: u16::from(field_type),
            ..sys::dcgmFieldValue_v2::default()
        };
        fill(&mut rec);
        rec
    }

    fn put_bytes(buf: &mut [c_char; 256], bytes: &[u8]) {
        for (dst, &src) in buf.iter_mut().zip(bytes) {
            *dst = src.cast_signed();
        }
    }

    #[test]
    fn double_decodes() {
        let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_DOUBLE, |r| {
            r.value.dbl = 0.42;
        });
        assert_eq!(decode(&rec).value, Value::Float(0.42));
    }

    #[test]
    fn int_decodes() {
        let pos = record(sys::DCGM_ST_OK, sys::DCGM_FT_INT64, |r| {
            r.value.i64_ = 75;
        });
        assert_eq!(decode(&pos).value, Value::Int(75));

        let neg = record(sys::DCGM_ST_OK, sys::DCGM_FT_INT64, |r| {
            r.value.i64_ = -1;
        });
        assert_eq!(decode(&neg).value, Value::Int(-1));

        let ts = record(sys::DCGM_ST_OK, sys::DCGM_FT_TIMESTAMP, |r| {
            r.value.i64_ = 1_700_000_000;
        });
        assert_eq!(decode(&ts).value, Value::Int(1_700_000_000));
    }

    #[test]
    fn string_decodes() {
        let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_STRING, |r| {
            // SAFETY: `r.value` starts zeroed and `fieldType` is `DCGM_FT_STRING`.
            put_bytes(unsafe { &mut r.value.str_ }, b"NVIDIA RTX A6000\0");
        });
        assert_eq!(decode(&rec).value, Value::Str("NVIDIA RTX A6000".into()));
    }

    #[test]
    fn fp64_markers() {
        for sentinel in [
            sys::DCGM_FP64_BLANK,
            sys::DCGM_FP64_NOT_FOUND,
            sys::DCGM_FP64_NOT_PERMISSIONED,
        ] {
            let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_DOUBLE, |r| {
                r.value.dbl = sentinel;
            });
            assert_eq!(decode(&rec).value, Value::Blank);
        }
        let unsup = record(sys::DCGM_ST_OK, sys::DCGM_FT_DOUBLE, |r| {
            r.value.dbl = sys::DCGM_FP64_NOT_SUPPORTED;
        });
        assert_eq!(decode(&unsup).value, Value::Unsupported);
    }

    #[test]
    fn int64_markers() {
        for sentinel in [
            sys::DCGM_INT64_BLANK,
            sys::DCGM_INT64_NOT_FOUND,
            sys::DCGM_INT64_NOT_PERMISSIONED,
        ] {
            let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_INT64, |r| {
                r.value.i64_ = sentinel.cast_signed();
            });
            assert_eq!(decode(&rec).value, Value::Blank);
        }
        let unsup = record(sys::DCGM_ST_OK, sys::DCGM_FT_TIMESTAMP, |r| {
            r.value.i64_ = sys::DCGM_INT64_NOT_SUPPORTED.cast_signed();
        });
        assert_eq!(decode(&unsup).value, Value::Unsupported);
    }

    #[test]
    fn string_markers() {
        for sentinel in [
            &sys::DCGM_STR_BLANK[..],
            &sys::DCGM_STR_NOT_FOUND[..],
            &sys::DCGM_STR_NOT_PERMISSIONED[..],
        ] {
            let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_STRING, |r| {
                // SAFETY: `r.value` starts zeroed and `fieldType` is `DCGM_FT_STRING`.
                put_bytes(unsafe { &mut r.value.str_ }, sentinel);
            });
            assert_eq!(decode(&rec).value, Value::Blank);
        }
        let unsup = record(sys::DCGM_ST_OK, sys::DCGM_FT_STRING, |r| {
            // SAFETY: `r.value` starts zeroed and `fieldType` is `DCGM_FT_STRING`.
            put_bytes(unsafe { &mut r.value.str_ }, sys::DCGM_STR_NOT_SUPPORTED);
        });
        assert_eq!(decode(&unsup).value, Value::Unsupported);

        for extra_sentinel in [
            &b"<<<STALE>>>\0"[..],
            &b"<<<UNKNOWN>>>\0"[..],
            &b"<<<>>>\0"[..],
        ] {
            let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_STRING, |r| {
                // SAFETY: `r.value` starts zeroed and `fieldType` is `DCGM_FT_STRING`.
                put_bytes(unsafe { &mut r.value.str_ }, extra_sentinel);
            });
            assert_eq!(decode(&rec).value, Value::Blank);
        }

        for normal in [
            &b"<<<>>\0"[..],
            &b"<<<unclosed\0"[..],
            &b"unopened>>>\0"[..],
        ] {
            let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_STRING, |r| {
                // SAFETY: `r.value` starts zeroed and `fieldType` is `DCGM_FT_STRING`.
                put_bytes(unsafe { &mut r.value.str_ }, normal);
            });
            assert!(matches!(decode(&rec).value, Value::Str(_)));
        }
    }

    #[test]
    fn status_not_supported_wins_over_the_value() {
        let rec = record(sys::DCGM_ST_NOT_SUPPORTED, sys::DCGM_FT_DOUBLE, |r| {
            r.value.dbl = 0.5;
        });
        assert_eq!(decode(&rec).value, Value::Unsupported);
    }

    #[test]
    fn other_status_is_blank() {
        let rec = record(sys::DCGM_ST_NO_DATA, sys::DCGM_FT_DOUBLE, |r| {
            r.value.dbl = 0.5;
        });
        assert_eq!(decode(&rec).value, Value::Blank);
    }

    #[test]
    fn nan_and_infinity_are_blank() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_DOUBLE, |r| {
                r.value.dbl = bad;
            });
            assert_eq!(decode(&rec).value, Value::Blank);
        }
    }

    #[test]
    fn unterminated_string_uses_the_whole_buffer() {
        let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_STRING, |r| {
            r.value.str_ = [b'a'.cast_signed(); 256];
        });
        assert_eq!(decode(&rec).value, Value::Str("a".repeat(256)));
    }

    #[test]
    fn invalid_utf8_is_replaced() {
        let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_STRING, |r| {
            // SAFETY: `r.value` starts zeroed and `fieldType` is `DCGM_FT_STRING`.
            put_bytes(unsafe { &mut r.value.str_ }, b"gpu-\xff-ok\0");
        });
        assert_eq!(decode(&rec).value, Value::Str("gpu-\u{FFFD}-ok".into()));
    }

    #[test]
    fn unknown_type_is_blank() {
        let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_BINARY, |_| {});
        assert_eq!(decode(&rec).value, Value::Blank);
    }

    #[test]
    fn reading_carries_entity_group_gpu_and_field() {
        let field = u16::try_from(sys::DCGM_FI_PROF_SM_ACTIVE).unwrap();
        let rec = record(sys::DCGM_ST_OK, sys::DCGM_FT_DOUBLE, |r| {
            r.entityGroupId = sys::DCGM_FE_GPU_I;
            r.entityId = 3;
            r.fieldId = field;
            r.value.dbl = 0.25;
        });
        assert_eq!(
            decode(&rec),
            FieldReading {
                entity_group: sys::DCGM_FE_GPU_I,
                gpu: 3,
                field: 1002,
                value: Value::Float(0.25),
            }
        );
    }

    #[test]
    fn display_formats() {
        assert_eq!(Value::Int(42).to_string(), "42");
        assert_eq!(Value::Float(0.5).to_string(), "0.500");
        assert_eq!(Value::Str("RTX A6000".into()).to_string(), "RTX A6000");
        assert_eq!(Value::Blank.to_string(), "blank");
        assert_eq!(Value::Unsupported.to_string(), "not supported");
    }
}
