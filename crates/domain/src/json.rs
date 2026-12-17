//! In-tree JSON data model and serialization trait.
//!
//! The module is compiled only with the `serde` feature. The feature name is
//! kept for build-flag compatibility even though no serde crate is involved.

use std::num::{NonZeroU8, NonZeroU16, NonZeroU32, NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Ordered JSON value.
///
/// Objects preserve insertion order so printed documents keep the field order
/// of the Rust type that produced them. `Int`/`UInt`/`Float` stay distinct so
/// an integral float such as `1.0` never degrades to `1`.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Builds an ordered JSON object from `(field name, value)` pairs.
    #[must_use]
    pub fn object(fields: Vec<(&str, JsonValue)>) -> Self {
        Self::Object(
            fields
                .into_iter()
                .map(|(key, value)| (key.to_owned(), value))
                .collect(),
        )
    }

    /// Builds a JSON array.
    #[must_use]
    pub fn array(items: Vec<JsonValue>) -> Self {
        Self::Array(items)
    }

    /// Unit enum variant: the bare Rust variant name as a JSON string.
    #[must_use]
    pub fn variant(name: &str) -> Self {
        Self::String(name.to_owned())
    }

    /// Newtype, tuple or struct enum variant: `{"Variant": payload}`.
    #[must_use]
    pub fn tagged(name: &str, payload: Self) -> Self {
        Self::Object(vec![(name.to_owned(), payload)])
    }
}

/// Encodes a value into the in-tree [`JsonValue`] model.
pub trait ToJson {
    /// # Errors
    ///
    /// Returns an error when a value has no lossless JSON representation, for
    /// example a path whose bytes are not valid UTF-8.
    fn to_json(&self) -> Result<JsonValue, String>;
}

impl ToJson for bool {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Bool(*self))
    }
}

impl ToJson for u8 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(u64::from(*self)))
    }
}

impl ToJson for u16 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(u64::from(*self)))
    }
}

impl ToJson for u32 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(u64::from(*self)))
    }
}

impl ToJson for u64 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(*self))
    }
}

impl ToJson for usize {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(
            u64::try_from(*self).map_err(|_| "usize does not fit into u64".to_owned())?,
        ))
    }
}

impl ToJson for i8 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Int(i64::from(*self)))
    }
}

impl ToJson for i16 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Int(i64::from(*self)))
    }
}

impl ToJson for i32 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Int(i64::from(*self)))
    }
}

impl ToJson for i64 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Int(*self))
    }
}

impl ToJson for isize {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Int(
            i64::try_from(*self).map_err(|_| "isize does not fit into i64".to_owned())?,
        ))
    }
}

impl ToJson for f32 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Float(f64::from(*self)))
    }
}

impl ToJson for f64 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::Float(*self))
    }
}

// No `f32` impl: `Float` stores `f64` and widening changes the shortest
// round-trip token (`0.1_f32` would print as `0.10000000149011612` instead of
// serde's `0.1`). Add a dedicated variant when an `f32` field is serialized.

impl ToJson for NonZeroU8 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(u64::from(self.get())))
    }
}

impl ToJson for NonZeroU16 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(u64::from(self.get())))
    }
}

impl ToJson for NonZeroU32 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(u64::from(self.get())))
    }
}

impl ToJson for NonZeroU64 {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(self.get()))
    }
}

impl ToJson for NonZeroUsize {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::UInt(u64::try_from(self.get()).map_err(
            |_| "NonZeroUsize does not fit into u64".to_owned(),
        )?))
    }
}

impl ToJson for str {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::String(self.to_owned()))
    }
}

impl ToJson for String {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::String(self.clone()))
    }
}

impl<T: ToJson + ?Sized> ToJson for &T {
    fn to_json(&self) -> Result<JsonValue, String> {
        (*self).to_json()
    }
}

impl ToJson for Path {
    fn to_json(&self) -> Result<JsonValue, String> {
        let text = self.to_str().ok_or_else(|| {
            format!(
                "path is not valid UTF-8 and cannot be serialized: {}",
                self.display()
            )
        })?;
        Ok(JsonValue::String(text.to_owned()))
    }
}

impl ToJson for PathBuf {
    fn to_json(&self) -> Result<JsonValue, String> {
        self.as_path().to_json()
    }
}

impl<T: ToJson> ToJson for Option<T> {
    fn to_json(&self) -> Result<JsonValue, String> {
        match self {
            None => Ok(JsonValue::Null),
            Some(value) => value.to_json(),
        }
    }
}

impl<T: ToJson> ToJson for [T] {
    fn to_json(&self) -> Result<JsonValue, String> {
        let mut items = Vec::with_capacity(self.len());
        for item in self {
            items.push(item.to_json()?);
        }
        Ok(JsonValue::Array(items))
    }
}

impl<T: ToJson> ToJson for Vec<T> {
    fn to_json(&self) -> Result<JsonValue, String> {
        self.as_slice().to_json()
    }
}

impl ToJson for Duration {
    fn to_json(&self) -> Result<JsonValue, String> {
        Ok(JsonValue::object(vec![
            ("secs", JsonValue::UInt(self.as_secs())),
            ("nanos", JsonValue::UInt(u64::from(self.subsec_nanos()))),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuInfo, DetectedGpuBackend, GpuBackend, GpuCapability, SimdLevel};
    use std::num::NonZeroU32;

    fn field<'a>(value: &'a JsonValue, name: &str) -> Option<&'a JsonValue> {
        match value {
            JsonValue::Object(fields) => fields
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    #[test]
    fn primitives_keep_their_json_kind() -> Result<(), String> {
        assert_eq!(true.to_json()?, JsonValue::Bool(true));
        assert_eq!(7_u32.to_json()?, JsonValue::UInt(7));
        assert_eq!((-3_i32).to_json()?, JsonValue::Int(-3));
        assert_eq!(1.5_f64.to_json()?, JsonValue::Float(1.5));
        assert_eq!("wav".to_json()?, JsonValue::String("wav".to_owned()));
        assert_eq!(NonZeroU32::new(9).to_json()?, JsonValue::UInt(9));
        Ok(())
    }

    #[test]
    fn option_none_is_null() -> Result<(), String> {
        let none: Option<u32> = None;
        assert_eq!(none.to_json()?, JsonValue::Null);
        assert_eq!(Some(4_u32).to_json()?, JsonValue::UInt(4));
        Ok(())
    }

    #[test]
    fn duration_matches_serde_struct_shape() -> Result<(), String> {
        assert_eq!(
            Duration::from_millis(1_500).to_json()?,
            JsonValue::object(vec![
                ("secs", JsonValue::UInt(1)),
                ("nanos", JsonValue::UInt(500_000_000)),
            ])
        );
        Ok(())
    }

    #[test]
    fn enums_are_externally_tagged() -> Result<(), String> {
        use crate::{HardwareBackend, Throughput, YuvMatrix};

        assert_eq!(
            HardwareBackend::Cpu.to_json()?,
            JsonValue::String("Cpu".to_owned())
        );
        assert_eq!(
            HardwareBackend::Gpu(GpuBackend::Nvenc).to_json()?,
            JsonValue::tagged("Gpu", JsonValue::String("Nvenc".to_owned()))
        );
        assert_eq!(
            YuvMatrix::Unsupported(42).to_json()?,
            JsonValue::tagged("Unsupported", JsonValue::UInt(42))
        );
        assert_eq!(
            Throughput::FramesPerSec {
                fps: 30.0,
                megabytes_per_sec: 2.5,
            }
            .to_json()?,
            JsonValue::tagged(
                "FramesPerSec",
                JsonValue::object(vec![
                    ("fps", JsonValue::Float(30.0)),
                    ("megabytes_per_sec", JsonValue::Float(2.5)),
                ])
            )
        );
        Ok(())
    }

    #[test]
    fn newtypes_are_transparent() -> Result<(), String> {
        use crate::{AudioQuality, VolumeGain};

        assert_eq!(
            AudioQuality::new(80)
                .map_err(|err| err.to_string())?
                .to_json()?,
            JsonValue::UInt(80)
        );
        assert_eq!(
            VolumeGain::new(1.5)
                .map_err(|err| err.to_string())?
                .to_json()?,
            JsonValue::Float(1.5)
        );
        Ok(())
    }

    #[test]
    fn path_serializes_as_utf8_string() -> Result<(), String> {
        let path = PathBuf::from("/tmp/out.wav");
        assert_eq!(
            path.to_json()?,
            JsonValue::String("/tmp/out.wav".to_owned())
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_path_is_an_error() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let path = PathBuf::from(OsStr::from_bytes(b"/tmp/bad\xFF"));
        assert!(path.to_json().is_err());
    }

    #[test]
    fn skipped_fields_are_omitted() -> Result<(), String> {
        let cpu = CpuInfo::new(
            "test cpu",
            "x86_64",
            NonZeroUsize::new(8).ok_or("cores")?,
            NonZeroUsize::new(16).ok_or("threads")?,
            SimdLevel::X86Avx2,
            None,
        )
        .map_err(|err| err.to_string())?;
        let cpu_json = cpu.to_json()?;
        assert!(field(&cpu_json, "performance_cores").is_none());
        assert_eq!(
            field(&cpu_json, "total_memory_bytes"),
            Some(&JsonValue::Null)
        );

        let gpu = DetectedGpuBackend::new(
            GpuBackend::Nvenc,
            GpuCapability::VideoEncodeOnly,
            "RTX 2060",
            "nvenc probe",
        )
        .map_err(|err| err.to_string())?;
        let gpu_json = gpu.to_json()?;
        assert!(field(&gpu_json, "video_encode_codecs").is_none());
        Ok(())
    }

    #[test]
    fn struct_fields_keep_declaration_order() -> Result<(), String> {
        use crate::RgbColor;

        let json = RgbColor { r: 1, g: 2, b: 3 }.to_json()?;
        assert_eq!(
            json,
            JsonValue::object(vec![
                ("r", JsonValue::UInt(1)),
                ("g", JsonValue::UInt(2)),
                ("b", JsonValue::UInt(3)),
            ])
        );
        Ok(())
    }
}
