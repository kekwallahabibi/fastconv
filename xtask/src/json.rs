//! Ordered JSON printing and `FromJson` parsing helpers for xtask reports.
//!
//! `JsonValue`/`ToJson` live in `fastconv-domain`; this module adds the ordered
//! printer (field order must survive, so `serde_json::Value` is never the print
//! source), the temporary `serde_json` parse bridge, and the field accessors the
//! ffprobe/cargo `FromJson` implementations share.

pub use fastconv_domain::{JsonValue, ToJson};

/// Parses a value from the in-tree [`JsonValue`] model.
pub trait FromJson: Sized {
    /// # Errors
    ///
    /// Returns a human-readable error naming the offending field or value.
    fn from_json(value: &JsonValue) -> Result<Self, String>;
}

/// Describes the JSON kind of `value` for error messages.
#[must_use]
pub fn kind(value: &JsonValue) -> &'static str {
    match value {
        JsonValue::Null => "null",
        JsonValue::Bool(_) => "a boolean",
        JsonValue::Int(_) | JsonValue::UInt(_) => "an integer",
        JsonValue::Float(_) => "a float",
        JsonValue::String(_) => "a string",
        JsonValue::Array(_) => "an array",
        JsonValue::Object(_) => "an object",
    }
}

// Entry #5 (serde_json removal) replaces this bridge with an in-tree parser.
/// Converts a parsed `serde_json` value into the in-tree model.
///
/// The numeric checks run `is_f64`/`is_i64`/`is_u64` in that order so a token
/// such as `1.0` stays a float instead of collapsing to the integer `1`.
#[must_use]
pub fn json_from_serde(value: serde_json::Value) -> JsonValue {
    match value {
        serde_json::Value::Null => JsonValue::Null,
        serde_json::Value::Bool(flag) => JsonValue::Bool(flag),
        serde_json::Value::Number(number) => {
            if number.is_f64() {
                number.as_f64().map_or(JsonValue::Null, JsonValue::Float)
            } else if let Some(integer) = number.as_i64() {
                JsonValue::Int(integer)
            } else if let Some(integer) = number.as_u64() {
                JsonValue::UInt(integer)
            } else {
                JsonValue::Null
            }
        }
        serde_json::Value::String(text) => JsonValue::String(text),
        serde_json::Value::Array(items) => {
            JsonValue::Array(items.into_iter().map(json_from_serde).collect())
        }
        serde_json::Value::Object(fields) => JsonValue::Object(
            fields
                .into_iter()
                .map(|(key, item)| (key, json_from_serde(item)))
                .collect(),
        ),
    }
}

/// Parses JSON bytes and converts them into `T`.
///
/// # Errors
///
/// Returns the syntax error for malformed JSON or the `FromJson` error.
pub fn parse<T: FromJson>(bytes: &[u8]) -> Result<T, String> {
    let value: serde_json::Value = serde_json::from_slice(bytes).map_err(|err| err.to_string())?;
    T::from_json(&json_from_serde(value))
}

/// Parses a JSON string and converts it into `T`.
///
/// # Errors
///
/// Returns the syntax error for malformed JSON or the `FromJson` error.
pub fn parse_str<T: FromJson>(text: &str) -> Result<T, String> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|err| err.to_string())?;
    T::from_json(&json_from_serde(value))
}

/// Prints `value` as compact JSON without a trailing newline.
///
/// # Errors
///
/// Returns an error only when a string token cannot be escaped.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "compact output is asserted by tests")
)]
pub fn to_string(value: &JsonValue) -> Result<String, String> {
    let mut out = String::new();
    write_compact(value, &mut out)?;
    Ok(out)
}

/// Prints `value` as 2-space-indented JSON without a trailing newline.
///
/// # Errors
///
/// Returns an error only when a string token cannot be escaped.
pub fn to_string_pretty(value: &JsonValue) -> Result<String, String> {
    let mut out = String::new();
    write_pretty(value, &mut out, 0)?;
    Ok(out)
}

fn write_compact(value: &JsonValue, out: &mut String) -> Result<(), String> {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Int(number) => out.push_str(&number.to_string()),
        JsonValue::UInt(number) => out.push_str(&number.to_string()),
        JsonValue::Float(number) => out.push_str(&float_token(*number)),
        JsonValue::String(text) => out.push_str(&string_token(text)?),
        JsonValue::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_compact(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(fields) => {
            out.push('{');
            for (index, (key, item)) in fields.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&string_token(key)?);
                out.push(':');
                write_compact(item, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn write_pretty(value: &JsonValue, out: &mut String, depth: usize) -> Result<(), String> {
    match value {
        JsonValue::Array(items) if !items.is_empty() => {
            out.push_str("[\n");
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(",\n");
                }
                push_indent(out, depth + 1);
                write_pretty(item, out, depth + 1)?;
            }
            out.push('\n');
            push_indent(out, depth);
            out.push(']');
        }
        JsonValue::Object(fields) if !fields.is_empty() => {
            out.push_str("{\n");
            for (index, (key, item)) in fields.iter().enumerate() {
                if index > 0 {
                    out.push_str(",\n");
                }
                push_indent(out, depth + 1);
                out.push_str(&string_token(key)?);
                out.push_str(": ");
                write_pretty(item, out, depth + 1)?;
            }
            out.push('\n');
            push_indent(out, depth);
            out.push('}');
        }
        other => write_compact(other, out)?,
    }
    Ok(())
}

fn push_indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

/// Formats a float token exactly like `serde_json` (ryu); non-finite values
/// print as `null`, matching serde's JSON behavior.
fn float_token(value: f64) -> String {
    serde_json::Number::from_f64(value)
        .map_or_else(|| "null".to_owned(), |number| number.to_string())
}

/// Escapes a string exactly like `serde_json`.
fn string_token(value: &str) -> Result<String, String> {
    serde_json::to_string(value).map_err(|err| format!("failed to escape a JSON string: {err}"))
}

/// Requires `value` to be a JSON object and returns its fields.
///
/// # Errors
///
/// Returns an error when `value` is not an object.
pub fn as_object(value: &JsonValue) -> Result<&[(String, JsonValue)], String> {
    match value {
        JsonValue::Object(fields) => Ok(fields),
        other => Err(format!("expected a JSON object, got {}", kind(other))),
    }
}

/// Looks up an object field, if present.
#[must_use]
pub fn field<'a>(fields: &'a [(String, JsonValue)], name: &str) -> Option<&'a JsonValue> {
    fields
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value)
}

/// Parses a required object field.
///
/// # Errors
///
/// Returns an error naming `name` when it is missing or invalid.
pub fn required<T: FromJson>(fields: &[(String, JsonValue)], name: &str) -> Result<T, String> {
    match field(fields, name) {
        None => Err(format!("missing required field `{name}`")),
        Some(value) => T::from_json(value).map_err(|err| format!("field `{name}`: {err}")),
    }
}

/// Parses an optional object field; a missing or `null` field is `None`.
///
/// # Errors
///
/// Returns an error naming `name` when it is present but invalid.
pub fn optional<T: FromJson>(
    fields: &[(String, JsonValue)],
    name: &str,
) -> Result<Option<T>, String> {
    match field(fields, name) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(value) => T::from_json(value)
            .map(Some)
            .map_err(|err| format!("field `{name}`: {err}")),
    }
}

impl FromJson for String {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::String(text) => Ok(text.clone()),
            other => Err(format!("expected a string, got {}", kind(other))),
        }
    }
}

impl FromJson for bool {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::Bool(flag) => Ok(*flag),
            other => Err(format!("expected a boolean, got {}", kind(other))),
        }
    }
}

impl FromJson for i64 {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::Int(number) => Ok(*number),
            JsonValue::UInt(number) => i64::try_from(*number)
                .map_err(|_| format!("integer {number} does not fit into i64")),
            other => Err(format!("expected an integer, got {}", kind(other))),
        }
    }
}

impl FromJson for u32 {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        let number = match value {
            JsonValue::Int(number) if *number >= 0 => u64::try_from(*number)
                .map_err(|_| format!("integer {number} does not fit into u32"))?,
            JsonValue::UInt(number) => *number,
            JsonValue::Int(number) => {
                return Err(format!("expected a non-negative integer, got {number}"));
            }
            other => return Err(format!("expected an integer, got {}", kind(other))),
        };
        u32::try_from(number).map_err(|_| format!("integer {number} is out of range for u32"))
    }
}

impl<T: FromJson> FromJson for Vec<T> {
    fn from_json(value: &JsonValue) -> Result<Self, String> {
        match value {
            JsonValue::Array(items) => items.iter().map(T::from_json).collect(),
            other => Err(format!("expected an array, got {}", kind(other))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        JsonValue, ToJson, as_object, field, json_from_serde, parse, parse_str, required,
        to_string, to_string_pretty,
    };
    use fastconv_domain::{
        BenchmarkMetrics, BenchmarkSample, CpuInfo, HostHardware, MediaKind, PeakMemory, SimdLevel,
        WorkloadUnit,
    };
    use std::num::{NonZeroU64, NonZeroUsize};

    #[test]
    fn benchmark_and_hardware_shape_matches_serde_output() -> Result<(), String> {
        let metrics = BenchmarkMetrics::new(
            "clip",
            MediaKind::Video,
            "fastconv",
            BenchmarkSample {
                duration: std::time::Duration::from_secs(2),
                input_bytes: NonZeroU64::new(2_000_000).ok_or("input bytes")?,
                output_bytes: NonZeroU64::new(1_000_000).ok_or("output bytes")?,
                unit: WorkloadUnit::VideoFrames(NonZeroU64::new(60).ok_or("frames")?),
                peak_memory: PeakMemory::MeasuredBytes(NonZeroU64::new(1024).ok_or("peak")?),
            },
        )
        .map_err(|err| err.to_string())?;
        let hardware = HostHardware::new(
            CpuInfo::new(
                "test cpu",
                "x86_64",
                NonZeroUsize::new(8).ok_or("cores")?,
                NonZeroUsize::new(16).ok_or("threads")?,
                SimdLevel::X86Avx2,
                None,
            )
            .map_err(|err| err.to_string())?,
            Vec::new(),
            Vec::new(),
        );
        let report = JsonValue::object(vec![
            ("hardware", hardware.to_json()?),
            ("results", JsonValue::array(vec![metrics.to_json()?])),
        ]);
        assert_eq!(
            to_string(&report)?,
            concat!(
                "{\"hardware\":{\"cpu\":{\"model_name\":\"test cpu\",\"architecture\":\"x86_64\",",
                "\"physical_cores\":8,\"logical_threads\":16,\"simd_level\":\"X86Avx2\",",
                "\"total_memory_bytes\":null},\"gpu_adapters\":[],\"gpu_backends\":[]},",
                "\"results\":[{\"workload_name\":\"clip\",\"media_kind\":\"Video\",",
                "\"tool_label\":\"fastconv\",\"duration_ms\":2000.0,\"input_bytes\":2000000,",
                "\"output_bytes\":1000000,\"throughput\":{\"FramesPerSec\":{\"fps\":30.0,",
                "\"megabytes_per_sec\":1.0}},\"peak_memory\":{\"MeasuredBytes\":1024}}]}"
            )
        );
        Ok(())
    }

    #[test]
    fn pretty_printer_matches_serde_json_layout() -> Result<(), String> {
        let sample = r#"{"array":[1,2],"emptyArray":[],"emptyObject":{},"flag":true,"nested":{"float":1.0,"null":null},"text":"a\"b"}"#;
        let bridged = json_from_serde(
            serde_json::from_str::<serde_json::Value>(sample).map_err(|err| err.to_string())?,
        );
        let expected = serde_json::to_string_pretty(
            &serde_json::from_str::<serde_json::Value>(sample).map_err(|err| err.to_string())?,
        )
        .map_err(|err| err.to_string())?;
        assert_eq!(to_string_pretty(&bridged)?, expected);
        Ok(())
    }

    #[test]
    fn float_tokens_keep_the_fraction_and_null_non_finite() -> Result<(), String> {
        assert_eq!(to_string(&JsonValue::Float(1.0))?, "1.0");
        assert_eq!(to_string(&JsonValue::Float(0.5))?, "0.5");
        assert_eq!(to_string(&JsonValue::Float(f64::NAN))?, "null");
        assert_eq!(to_string(&JsonValue::Float(f64::INFINITY))?, "null");
        assert_eq!(to_string(&JsonValue::Int(-3))?, "-3");
        assert_eq!(to_string(&JsonValue::UInt(3))?, "3");
        Ok(())
    }

    #[test]
    fn bridge_keeps_integral_floats_as_floats() -> Result<(), String> {
        let value = json_from_serde(
            serde_json::from_str::<serde_json::Value>("[1.0, 1, 18446744073709551615]")
                .map_err(|err| err.to_string())?,
        );
        assert_eq!(
            value,
            JsonValue::Array(vec![
                JsonValue::Float(1.0),
                JsonValue::Int(1),
                JsonValue::UInt(u64::MAX),
            ])
        );
        Ok(())
    }

    #[test]
    fn cargo_metadata_is_navigable_through_json_value() -> Result<(), String> {
        let metadata: JsonValue = json_from_serde(
            serde_json::from_str::<serde_json::Value>(
                r#"{"workspace_members":["path+file:///repo#fastconv@0.1.0"],"packages":[{"id":"path+file:///repo#fastconv@0.1.0","name":"fastconv","license":"AGPL-3.0-only"}]}"#,
            )
            .map_err(|err| err.to_string())?,
        );
        let fields = as_object(&metadata)?;
        let members = required::<Vec<String>>(fields, "workspace_members")?;
        assert_eq!(members, vec!["path+file:///repo#fastconv@0.1.0".to_owned()]);
        let packages = field(fields, "packages")
            .and_then(|value| match value {
                JsonValue::Array(items) => Some(items),
                _ => None,
            })
            .ok_or("packages array")?;
        let package = as_object(packages.first().ok_or("first package")?)?;
        assert_eq!(
            required::<String>(package, "id")?,
            "path+file:///repo#fastconv@0.1.0"
        );
        assert_eq!(required::<String>(package, "name")?, "fastconv");
        assert_eq!(required::<String>(package, "license")?, "AGPL-3.0-only");
        Ok(())
    }

    #[test]
    fn parse_reports_missing_fields_and_wrong_types() -> Result<(), String> {
        let missing = parse_str::<ParsedSample>(r#"{"name":"a"}"#);
        assert_eq!(
            missing.err(),
            Some("missing required field `count`".to_owned())
        );

        let wrong_type = parse_str::<ParsedSample>(r#"{"name":7,"count":1}"#);
        assert_eq!(
            wrong_type.err(),
            Some("field `name`: expected a string, got an integer".to_owned())
        );

        let negative = parse_str::<ParsedSample>(r#"{"name":"a","count":-1}"#);
        assert_eq!(
            negative.err(),
            Some("field `count`: expected a non-negative integer, got -1".to_owned())
        );

        let out_of_range = parse_str::<ParsedSample>(r#"{"name":"a","count":4294967296}"#);
        assert_eq!(
            out_of_range.err(),
            Some("field `count`: integer 4294967296 is out of range for u32".to_owned())
        );

        let float = parse_str::<ParsedSample>(r#"{"name":"a","count":1.5}"#);
        assert_eq!(
            float.err(),
            Some("field `count`: expected an integer, got a float".to_owned())
        );

        let ok: ParsedSample = parse(r#"{"name":"a","count":3,"unknown":true}"#.as_bytes())?;
        assert_eq!(ok.name, "a");
        assert_eq!(ok.count, 3);
        Ok(())
    }

    struct ParsedSample {
        name: String,
        count: u32,
    }

    impl super::FromJson for ParsedSample {
        fn from_json(value: &JsonValue) -> Result<Self, String> {
            let fields = as_object(value)?;
            Ok(Self {
                name: required(fields, "name")?,
                count: required(fields, "count")?,
            })
        }
    }
}
