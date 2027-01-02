//! In-tree NVENC/NVDEC bindings over the NVIDIA Video Codec SDK ABI.
//!
//! The struct and enum layouts below are transcribed from the NVIDIA SDK
//! headers (`nvEncodeAPI.h` v12, `cuviddec.h`, `nvcuvid.h`), which are the
//! ABI specification, and are loaded at runtime through
//! [`super::dynlib`]: there is no link-time dependency on
//! `libnvidia-encode`/`libnvcuvid`, so a `--features nvenc` binary still
//! starts on hosts without the driver libraries and fails loudly when an
//! NVENC/NVDEC operation is actually requested. This module replaces the
//! former `nvidia-video-codec-sdk` crate for the surface fastconv uses.
//!
//! It is compiled only inside the existing `#[cfg(feature = "nvenc")]`
//! boundary of `crates/pipeline`, so default builds keep
//! `forbid(unsafe_code)`. CUDA handles are raw `CUcontext`/`CUstream`
//! pointers: callers obtain them from `cudarc` today (until the `cudarc`
//! replacement entry lands) and the caller must keep the owning CUDA
//! context alive for the encoder/decoder lifetime.
//!
//! Struct-size assertions pin every layout to the v12/headers sizes on
//! 64-bit targets, and the NVENC loader rejects drivers older than SDK
//! 12.1 (`NvEncodeAPIGetMaxSupportedVersion`) before creating an instance.
//!
//! The ABI layouts below are transcribed from NVIDIA's SDK 12.1 headers
//! (`nvEncodeAPI.h`, `cuviddec.h`, `nvcuvid.h`), which carry this notice:
//!
//! Copyright (c) 2010-2023 NVIDIA Corporation
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to
//! permit persons to whom the Software is furnished to do so, subject to
//! the following conditions:
//!
//! The above copyright notice and this permission notice shall be included
//! in all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
//! OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//! MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//! IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//! CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//! TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//! SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use std::ffi::{c_int, c_ulonglong, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::sync::OnceLock;

use crate::gpu::dynlib::Library;

use self::nvenc::{
    GUID, NV_ENC_BUFFER_FORMAT, NV_ENC_CONFIG, NV_ENC_CREATE_BITSTREAM_BUFFER,
    NV_ENC_CREATE_INPUT_BUFFER, NV_ENC_INITIALIZE_PARAMS, NV_ENC_LOCK_BITSTREAM,
    NV_ENC_LOCK_INPUT_BUFFER, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, NV_ENC_PIC_PARAMS,
    NV_ENC_PRESET_CONFIG, NV_ENC_TUNING_INFO, NV_ENCODE_API_FUNCTION_LIST, NVENCSTATUS,
};

/// Raw CUDA context handle (`CUcontext` in the driver ABI), temporarily
/// obtained from `cudarc` by callers.
pub(crate) type CUcontext = *mut c_void;
/// Raw CUDA stream handle (`CUstream` in the driver ABI).
pub(crate) type CUstream = *mut c_void;
/// Raw CUDA device pointer (`CUdeviceptr`, a 64-bit device address).
pub(crate) type CUdeviceptr = c_ulonglong;
/// CUDA driver result code (`CUresult`); `0` is `CUDA_SUCCESS`.
pub(crate) type CUresult = c_int;
/// The CUDA success result code.
pub(crate) const CUDA_SUCCESS: CUresult = 0;

/// Symbolic name for a `CUresult` code (subset of `cuda.h` used on the
/// NVDEC path), so diagnostics keep cudarc's old symbolic form.
#[must_use]
pub(crate) fn cu_result_name(code: CUresult) -> String {
    match code {
        0 => "CUDA_SUCCESS".to_owned(),
        1 => "CUDA_ERROR_INVALID_VALUE".to_owned(),
        2 => "CUDA_ERROR_OUT_OF_MEMORY".to_owned(),
        3 => "CUDA_ERROR_NOT_INITIALIZED".to_owned(),
        4 => "CUDA_ERROR_DEINITIALIZED".to_owned(),
        34 => "CUDA_ERROR_STUB_LIBRARY".to_owned(),
        101 => "CUDA_ERROR_INVALID_DEVICE".to_owned(),
        201 => "CUDA_ERROR_INVALID_CONTEXT".to_owned(),
        202 => "CUDA_ERROR_CONTEXT_ALREADY_CURRENT".to_owned(),
        205 => "CUDA_ERROR_MAP_FAILED".to_owned(),
        206 => "CUDA_ERROR_UNMAP_FAILED".to_owned(),
        214 => "CUDA_ERROR_ECC_UNCORRECTABLE".to_owned(),
        216 => "CUDA_ERROR_CONTEXT_ALREADY_IN_USE".to_owned(),
        300 => "CUDA_ERROR_INVALID_SOURCE".to_owned(),
        400 => "CUDA_ERROR_INVALID_HANDLE".to_owned(),
        500 => "CUDA_ERROR_NOT_FOUND".to_owned(),
        600 => "CUDA_ERROR_NOT_READY".to_owned(),
        800 => "CUDA_ERROR_NOT_PERMITTED".to_owned(),
        900 => "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED".to_owned(),
        901 => "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED".to_owned(),
        902 => "CUDA_ERROR_STREAM_CAPTURE_MERGE".to_owned(),
        903 => "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED".to_owned(),
        904 => "CUDA_ERROR_STREAM_CAPTURE_UNJOINED".to_owned(),
        905 => "CUDA_ERROR_STREAM_CAPTURE_ISOLATION".to_owned(),
        906 => "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT".to_owned(),
        908 => "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD".to_owned(),
        999 => "CUDA_ERROR_UNKNOWN".to_owned(),
        other => format!("CUDA result {other}"),
    }
}

/// CUDA memory types for [`CUDA_MEMCPY2D`] (`CUmemorytype` in `cuda.h`).
#[repr(u32)]
#[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq)]
#[allow(
    dead_code,
    non_camel_case_types,
    reason = "only CU_MEMORYTYPE_DEVICE is constructed; the rest pin the C enum values and names"
)]
pub(crate) enum CUmemorytype {
    /// Host memory.
    CU_MEMORYTYPE_HOST = 1,
    /// Device memory.
    CU_MEMORYTYPE_DEVICE = 2,
    /// CUDA array.
    CU_MEMORYTYPE_ARRAY = 3,
    /// Unified/managed memory.
    CU_MEMORYTYPE_UNIFIED = 4,
}

/// Two-dimensional device-to-device/host copy descriptor (`CUDA_MEMCPY2D`).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[allow(
    dead_code,
    non_snake_case,
    reason = "every field is part of the driver ABI layout with its C name"
)]
pub(crate) struct CUDA_MEMCPY2D {
    /// Source X offset in bytes.
    pub srcXInBytes: usize,
    /// Source Y offset in rows.
    pub srcY: usize,
    /// Source memory type.
    pub srcMemoryType: CUmemorytype,
    /// Source host pointer (null for device copies).
    pub srcHost: *const c_void,
    /// Source device pointer.
    pub srcDevice: CUdeviceptr,
    /// Source CUDA array (null for device-pointer copies).
    pub srcArray: *mut c_void,
    /// Source row pitch in bytes.
    pub srcPitch: usize,
    /// Destination X offset in bytes.
    pub dstXInBytes: usize,
    /// Destination Y offset in rows.
    pub dstY: usize,
    /// Destination memory type.
    pub dstMemoryType: CUmemorytype,
    /// Destination host pointer (null for device copies).
    pub dstHost: *mut c_void,
    /// Destination device pointer.
    pub dstDevice: CUdeviceptr,
    /// Destination CUDA array (null for device-pointer copies).
    pub dstArray: *mut c_void,
    /// Destination row pitch in bytes.
    pub dstPitch: usize,
    /// Rectangle width in bytes.
    pub WidthInBytes: usize,
    /// Rectangle height in rows.
    pub Height: usize,
}

/// Error returned by the NVENC safe wrappers in this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodeError {
    status: NVENCSTATUS,
    message: Option<String>,
}

impl EncodeError {
    fn new(status: NVENCSTATUS, message: Option<String>) -> Self {
        Self { status, message }
    }
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.message {
            Some(message) => write!(f, "{:?}: {message}", self.status),
            None => write!(f, "{:?}", self.status),
        }
    }
}

impl std::error::Error for EncodeError {}

/// Converts an `NVENCSTATUS` into a result, attaching the driver error
/// string for statuses where NVIDIA documents it as meaningful. The four
/// transient/alloc statuses skip the string fetch, mirroring the old
/// crate's behaviour, and a null/empty driver string becomes `None`.
#[allow(
    unsafe_code,
    reason = "calling the resolved NvEncGetLastErrorString entry point with a live encoder handle"
)]
fn encode_check(
    api: &EncodeAPI,
    encoder: *mut c_void,
    status: NVENCSTATUS,
) -> Result<(), EncodeError> {
    if status == NVENCSTATUS::NV_ENC_SUCCESS {
        return Ok(());
    }
    let message = match status {
        NVENCSTATUS::NV_ENC_ERR_LOCK_BUSY
        | NVENCSTATUS::NV_ENC_ERR_ENCODER_BUSY
        | NVENCSTATUS::NV_ENC_ERR_NEED_MORE_INPUT
        | NVENCSTATUS::NV_ENC_ERR_OUT_OF_MEMORY => None,
        _ => {
            if encoder.is_null() {
                None
            } else {
                // SAFETY: `encoder` is a live handle from
                // `NvEncOpenEncodeSessionEx`; the driver returns a
                // NUL-terminated string or null, copied immediately.
                let raw = unsafe { (api.get_last_error_string)(encoder) };
                if raw.is_null() {
                    None
                } else {
                    // SAFETY: see above; the string is valid for the call.
                    let text = unsafe { std::ffi::CStr::from_ptr(raw) }
                        .to_string_lossy()
                        .into_owned();
                    (!text.is_empty()).then_some(text)
                }
            }
        }
    };
    Err(EncodeError::new(status, message))
}

/// Resolved `NV_ENCODE_API_FUNCTION_LIST` entry points used by fastconv.
///
/// The library handle is retained so `libnvidia-encode` stays loaded for
/// the process lifetime, exactly like the previous link-time dependency.
#[allow(
    dead_code,
    reason = "every field is resolved and null-checked at load; unused-by-default-marked entries are kept for the raw video path"
)]
pub(crate) struct EncodeAPI {
    _library: Library,
    pub(crate) open_encode_session_ex: nvenc::OpenEncodeSessionExFn,
    pub(crate) initialize_encoder: nvenc::InitializeEncoderFn,
    pub(crate) destroy_encoder: nvenc::DestroyEncoderFn,
    pub(crate) get_encode_guid_count: nvenc::GetEncodeGuidCountFn,
    pub(crate) get_encode_guids: nvenc::GetEncodeGuidsFn,
    pub(crate) get_input_format_count: nvenc::GetInputFormatCountFn,
    pub(crate) get_input_formats: nvenc::GetInputFormatsFn,
    pub(crate) get_encode_caps: nvenc::GetEncodeCapsFn,
    pub(crate) get_encode_preset_config_ex: nvenc::GetEncodePresetConfigExFn,
    pub(crate) create_input_buffer: nvenc::CreateInputBufferFn,
    pub(crate) destroy_input_buffer: nvenc::DestroyInputBufferFn,
    pub(crate) lock_input_buffer: nvenc::LockInputBufferFn,
    pub(crate) unlock_input_buffer: nvenc::UnlockInputBufferFn,
    pub(crate) create_bitstream_buffer: nvenc::CreateBitstreamBufferFn,
    pub(crate) destroy_bitstream_buffer: nvenc::DestroyBitstreamBufferFn,
    pub(crate) encode_picture: nvenc::EncodePictureFn,
    pub(crate) lock_bitstream: nvenc::LockBitstreamFn,
    pub(crate) unlock_bitstream: nvenc::UnlockBitstreamFn,
    pub(crate) get_last_error_string: nvenc::GetLastErrorStringFn,
    pub(crate) map_input_resource: nvenc::MapInputResourceFn,
    pub(crate) unmap_input_resource: nvenc::UnmapInputResourceFn,
    pub(crate) register_resource: nvenc::RegisterResourceFn,
    pub(crate) unregister_resource: nvenc::UnregisterResourceFn,
    pub(crate) set_io_cuda_streams: nvenc::SetIoCudaStreamsFn,
}

/// Resolves one exported `libnvidia-encode` symbol with its exact signature.
#[allow(
    unsafe_code,
    reason = "dlsym resolution of the NVENC entry points; every T matches the SDK C signature"
)]
fn encode_symbol<T: Copy>(library: &Library, name: &str) -> Result<T, String> {
    // SAFETY: the caller declares `T` as the C signature of `name`.
    unsafe { library.get::<T>(name) }
        .map(|symbol| *symbol)
        .map_err(|err| format!("libnvidia-encode.so.1 is missing {name}: {err}"))
}

/// `NvEncodeAPIGetMaxSupportedVersion` entry point.
type GetMaxSupportedVersionFn = unsafe extern "C" fn(*mut u32) -> NVENCSTATUS;
/// `NvEncodeAPICreateInstance` entry point.
type CreateInstanceFn = unsafe extern "C" fn(*mut NV_ENCODE_API_FUNCTION_LIST) -> NVENCSTATUS;

/// Extracts one required function-list slot or names the missing entry.
fn required_slot<T: Copy>(slot: Option<T>, name: &str) -> Result<T, String> {
    slot.ok_or_else(|| format!("libnvidia-encode function list is missing {name}"))
}

#[allow(
    unsafe_code,
    reason = "calling NvEncodeAPIGetMaxSupportedVersion/NvEncodeAPICreateInstance resolved through dynlib with a fully initialised function-list struct"
)]
#[allow(
    clippy::too_many_lines,
    reason = "the loader resolves, version-gates and extracts every used NVENC entry point in one place"
)]
fn load_encode_api() -> Result<EncodeAPI, String> {
    // Prefer the versioned SONAME (the runtime driver library), then the
    // unversioned name used by CUDA toolkit stub directories.
    let library = Library::new("libnvidia-encode.so.1")
        .or_else(|_| Library::new("libnvidia-encode.so"))
        .map_err(|err| format!("failed to load libnvidia-encode.so.1: {err}"))?;
    let get_max_version =
        encode_symbol::<GetMaxSupportedVersionFn>(&library, "NvEncodeAPIGetMaxSupportedVersion")?;
    let create_instance = encode_symbol::<CreateInstanceFn>(&library, "NvEncodeAPICreateInstance")?;

    // Strict ABI version gate: the layouts in `nvenc` are the SDK 12.1
    // definitions, so an older driver is rejected instead of being driven
    // through mismatched structs.
    let mut version = 0_u32;
    // SAFETY: `version` is a live out-parameter word.
    let status = unsafe { get_max_version(&raw mut version) };
    if status != NVENCSTATUS::NV_ENC_SUCCESS {
        return Err(format!(
            "NvEncodeAPIGetMaxSupportedVersion failed: {status:?}"
        ));
    }
    let (major, minor) = (version >> 4, version & 0xF);
    if (major, minor) < (nvenc::NVENCAPI_MAJOR_VERSION, nvenc::NVENCAPI_MINOR_VERSION) {
        return Err(format!(
            "NVENC API version {major}.{minor} is older than the supported \
             {}.{} layout; refusing to drive it through mismatched structs",
            nvenc::NVENCAPI_MAJOR_VERSION,
            nvenc::NVENCAPI_MINOR_VERSION
        ));
    }

    let mut function_list = NV_ENCODE_API_FUNCTION_LIST {
        version: nvenc::NV_ENCODE_API_FUNCTION_LIST_VER,
        ..Default::default()
    };
    // SAFETY: `function_list` is a fully initialised, versioned struct that
    // outlives the call; the driver only writes the function-pointer slots.
    let status = unsafe { create_instance(&raw mut function_list) };
    if status != NVENCSTATUS::NV_ENC_SUCCESS {
        return Err(format!("NvEncodeAPICreateInstance failed: {status:?}"));
    }

    Ok(EncodeAPI {
        open_encode_session_ex: required_slot(
            function_list.nvEncOpenEncodeSessionEx,
            "NvEncOpenEncodeSessionEx",
        )?,
        initialize_encoder: required_slot(
            function_list.nvEncInitializeEncoder,
            "NvEncInitializeEncoder",
        )?,
        destroy_encoder: required_slot(function_list.nvEncDestroyEncoder, "NvEncDestroyEncoder")?,
        get_encode_guid_count: required_slot(
            function_list.nvEncGetEncodeGUIDCount,
            "NvEncGetEncodeGUIDCount",
        )?,
        get_encode_guids: required_slot(function_list.nvEncGetEncodeGUIDs, "NvEncGetEncodeGUIDs")?,
        get_input_format_count: required_slot(
            function_list.nvEncGetInputFormatCount,
            "NvEncGetInputFormatCount",
        )?,
        get_input_formats: required_slot(
            function_list.nvEncGetInputFormats,
            "NvEncGetInputFormats",
        )?,
        get_encode_caps: required_slot(function_list.nvEncGetEncodeCaps, "NvEncGetEncodeCaps")?,
        get_encode_preset_config_ex: required_slot(
            function_list.nvEncGetEncodePresetConfigEx,
            "NvEncGetEncodePresetConfigEx",
        )?,
        create_input_buffer: required_slot(
            function_list.nvEncCreateInputBuffer,
            "NvEncCreateInputBuffer",
        )?,
        destroy_input_buffer: required_slot(
            function_list.nvEncDestroyInputBuffer,
            "NvEncDestroyInputBuffer",
        )?,
        lock_input_buffer: required_slot(
            function_list.nvEncLockInputBuffer,
            "NvEncLockInputBuffer",
        )?,
        unlock_input_buffer: required_slot(
            function_list.nvEncUnlockInputBuffer,
            "NvEncUnlockInputBuffer",
        )?,
        create_bitstream_buffer: required_slot(
            function_list.nvEncCreateBitstreamBuffer,
            "NvEncCreateBitstreamBuffer",
        )?,
        destroy_bitstream_buffer: required_slot(
            function_list.nvEncDestroyBitstreamBuffer,
            "NvEncDestroyBitstreamBuffer",
        )?,
        encode_picture: required_slot(function_list.nvEncEncodePicture, "NvEncEncodePicture")?,
        lock_bitstream: required_slot(function_list.nvEncLockBitstream, "NvEncLockBitstream")?,
        unlock_bitstream: required_slot(
            function_list.nvEncUnlockBitstream,
            "NvEncUnlockBitstream",
        )?,
        get_last_error_string: required_slot(
            function_list.nvEncGetLastErrorString,
            "NvEncGetLastErrorString",
        )?,
        map_input_resource: required_slot(
            function_list.nvEncMapInputResource,
            "NvEncMapInputResource",
        )?,
        unmap_input_resource: required_slot(
            function_list.nvEncUnmapInputResource,
            "NvEncUnmapInputResource",
        )?,
        register_resource: required_slot(
            function_list.nvEncRegisterResource,
            "NvEncRegisterResource",
        )?,
        unregister_resource: required_slot(
            function_list.nvEncUnregisterResource,
            "NvEncUnregisterResource",
        )?,
        set_io_cuda_streams: required_slot(
            function_list.nvEncSetIOCudaStreams,
            "NvEncSetIOCudaStreams",
        )?,
        // Moved last: the lookups above borrow `library`.
        _library: library,
    })
}

static ENCODE_API: OnceLock<Result<EncodeAPI, String>> = OnceLock::new();

/// The process-wide NVENC entry-point table, loaded on first use.
///
/// # Errors
///
/// Returns the cached load/version error (missing driver library, missing
/// entry points, too-old driver, or a failed `NvEncodeAPICreateInstance`)
/// instead of panicking; callers surface it as a hard GPU failure with no
/// silent CPU fallback.
pub(crate) fn encode_api() -> Result<&'static EncodeAPI, String> {
    match ENCODE_API.get_or_init(load_encode_api) {
        Ok(api) => Ok(api),
        Err(message) => Err(message.clone()),
    }
}

/// NVENC (`nvEncodeAPI.h`) and NVDEC (`cuviddec.h`/`nvcuvid.h`) ABI types.
///
/// Field and variant names keep the C spellings so the layouts can be
/// audited field-by-field against the NVIDIA headers.
#[allow(
    dead_code,
    non_snake_case,
    non_camel_case_types,
    clippy::enum_variant_names,
    clippy::upper_case_acronyms,
    reason = "C ABI names/layouts: reserved fields and enum values exist to match the driver structs exactly, including ones fastconv never reads"
)]
pub(crate) mod nvenc {
    use std::ffi::{c_char, c_int, c_void};

    macro_rules! zeroed_default {
        ($($t:ty),+ $(,)?) => {$(
            impl Default for $t {
                #[allow(
                    unsafe_code,
                    reason = "zero-initialising a C ABI struct before the driver fills it (bindgen-style)"
                )]
                fn default() -> Self {
                    // SAFETY: every field is a plain scalar, array, pointer or
                    // repr(u32) enum whose zero pattern the driver treats as
                    // the header default; no field is read before the driver
                    // or the caller writes it.
                    unsafe { std::mem::zeroed() }
                }
            }
        )+};
    }

    /// SDK major version these layouts describe.
    pub(crate) const NVENCAPI_MAJOR_VERSION: u32 = 12;
    /// SDK minor version these layouts describe.
    pub(crate) const NVENCAPI_MINOR_VERSION: u32 = 1;
    /// `NVENCAPI_VERSION` from the header: major in the low byte, minor at bit 24.
    pub(crate) const NVENCAPI_VERSION: u32 =
        NVENCAPI_MAJOR_VERSION | (NVENCAPI_MINOR_VERSION << 24);

    /// `NVENCAPI_STRUCT_VERSION(ver)` from the header.
    #[must_use]
    pub(crate) const fn NVENCAPI_STRUCT_VERSION(ver: u32) -> u32 {
        NVENCAPI_VERSION | (ver << 16) | (0x7 << 28)
    }

    /// Per-struct version stamps (`*_VER` in the header).
    pub(crate) const NV_ENC_CAPS_PARAM_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_CREATE_INPUT_BUFFER_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_CONFIG_VER: u32 = NVENCAPI_STRUCT_VERSION(8) | (1 << 31);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_INITIALIZE_PARAMS_VER: u32 = NVENCAPI_STRUCT_VERSION(6) | (1 << 31);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_PRESET_CONFIG_VER: u32 = NVENCAPI_STRUCT_VERSION(4) | (1 << 31);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_PIC_PARAMS_VER: u32 = NVENCAPI_STRUCT_VERSION(6) | (1 << 31);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_LOCK_BITSTREAM_VER: u32 = NVENCAPI_STRUCT_VERSION(1) | (1 << 31);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_LOCK_INPUT_BUFFER_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = NVENCAPI_STRUCT_VERSION(4);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_REGISTER_RESOURCE_VER: u32 = NVENCAPI_STRUCT_VERSION(4);
    /// Per-struct version stamp.
    pub(crate) const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 = NVENCAPI_STRUCT_VERSION(1);
    /// Per-struct version stamp.
    pub(crate) const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = NVENCAPI_STRUCT_VERSION(2);

    /// `GUID` from the header (same field order as the Windows `GUID`).
    #[repr(C)]
    #[derive(Debug, Default, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq)]
    pub(crate) struct GUID {
        /// First group of eight hex digits.
        pub Data1: u32,
        /// Second group of four hex digits.
        pub Data2: u16,
        /// Third group of four hex digits.
        pub Data3: u16,
        /// Remaining eight bytes (fourth group plus the final twelve digits).
        pub Data4: [u8; 8],
    }

    /// `{6BC82762-4E63-4CA4-AA85-1E50F321F6BF}` — H.264 encode GUID.
    pub(crate) const NV_ENC_CODEC_H264_GUID: GUID = GUID {
        Data1: 0x6bc8_2762,
        Data2: 0x4e63,
        Data3: 0x4ca4,
        Data4: [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
    };
    /// `{790CDC88-4522-4D7B-9425-BDA9975F7603}` — HEVC encode GUID.
    pub(crate) const NV_ENC_CODEC_HEVC_GUID: GUID = GUID {
        Data1: 0x790c_dc88,
        Data2: 0x4522,
        Data3: 0x4d7b,
        Data4: [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x3],
    };
    /// `{90A7B826-DF06-4862-B9D2-CD6D73A08681}` — P4 preset GUID.
    pub(crate) const NV_ENC_PRESET_P4_GUID: GUID = GUID {
        Data1: 0x90a7_b826,
        Data2: 0xdf06,
        Data3: 0x4862,
        Data4: [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
    };

    /// `NVENCSTATUS` return codes, in header order.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NVENCSTATUS {
        /// Success.
        #[default]
        NV_ENC_SUCCESS = 0,
        /// No encode-capable device.
        NV_ENC_ERR_NO_ENCODE_DEVICE = 1,
        /// Unsupported device.
        NV_ENC_ERR_UNSUPPORTED_DEVICE = 2,
        /// Invalid encoder device.
        NV_ENC_ERR_INVALID_ENCODERDEVICE = 3,
        /// Invalid device.
        NV_ENC_ERR_INVALID_DEVICE = 4,
        /// Device no longer exists.
        NV_ENC_ERR_DEVICE_NOT_EXIST = 5,
        /// Invalid pointer.
        NV_ENC_ERR_INVALID_PTR = 6,
        /// Invalid completion event.
        NV_ENC_ERR_INVALID_EVENT = 7,
        /// Invalid parameter.
        NV_ENC_ERR_INVALID_PARAM = 8,
        /// Invalid call sequence.
        NV_ENC_ERR_INVALID_CALL = 9,
        /// Out of memory.
        NV_ENC_ERR_OUT_OF_MEMORY = 10,
        /// Encoder not initialized.
        NV_ENC_ERR_ENCODER_NOT_INITIALIZED = 11,
        /// Unsupported parameter.
        NV_ENC_ERR_UNSUPPORTED_PARAM = 12,
        /// Lock busy (retry).
        NV_ENC_ERR_LOCK_BUSY = 13,
        /// Not enough buffer.
        NV_ENC_ERR_NOT_ENOUGH_BUFFER = 14,
        /// Invalid struct version.
        NV_ENC_ERR_INVALID_VERSION = 15,
        /// Map failed.
        NV_ENC_ERR_MAP_FAILED = 16,
        /// Need more input before output becomes available.
        NV_ENC_ERR_NEED_MORE_INPUT = 17,
        /// Encoder busy (retry).
        NV_ENC_ERR_ENCODER_BUSY = 18,
        /// Async event not registered.
        NV_ENC_ERR_EVENT_NOT_REGISTERD = 19,
        /// Generic internal error.
        NV_ENC_ERR_GENERIC = 20,
        /// Incompatible client key.
        NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY = 21,
        /// Unimplemented.
        NV_ENC_ERR_UNIMPLEMENTED = 22,
        /// Resource registration failed.
        NV_ENC_ERR_RESOURCE_REGISTER_FAILED = 23,
        /// Resource not registered.
        NV_ENC_ERR_RESOURCE_NOT_REGISTERED = 24,
        /// Resource not mapped.
        NV_ENC_ERR_RESOURCE_NOT_MAPPED = 25,
        /// Need more output buffers.
        NV_ENC_ERR_NEED_MORE_OUTPUT = 26,
    }

    /// `NV_ENC_BUFFER_FORMAT` input buffer formats.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_BUFFER_FORMAT {
        /// Undefined format.
        #[default]
        NV_ENC_BUFFER_FORMAT_UNDEFINED = 0x0000_0000,
        /// Semi-planar YUV (Y plane followed by interleaved UV).
        NV_ENC_BUFFER_FORMAT_NV12 = 0x0000_0001,
        /// Planar YV12.
        NV_ENC_BUFFER_FORMAT_YV12 = 0x0000_0010,
        /// Planar IYUV.
        NV_ENC_BUFFER_FORMAT_IYUV = 0x0000_0100,
        /// Planar YUV444.
        NV_ENC_BUFFER_FORMAT_YUV444 = 0x0000_1000,
        /// 10-bit YUV420.
        NV_ENC_BUFFER_FORMAT_YUV420_10BIT = 0x0001_0000,
        /// 10-bit YUV444.
        NV_ENC_BUFFER_FORMAT_YUV444_10BIT = 0x0010_0000,
        /// Packed A8R8G8B8.
        NV_ENC_BUFFER_FORMAT_ARGB = 0x0100_0000,
        /// Packed A2R10G10B10.
        NV_ENC_BUFFER_FORMAT_ARGB10 = 0x0200_0000,
        /// Packed A8Y8U8V8.
        NV_ENC_BUFFER_FORMAT_AYUV = 0x0400_0000,
        /// Packed A8B8G8R8.
        NV_ENC_BUFFER_FORMAT_ABGR = 0x1000_0000,
        /// Packed A2B10G10R10.
        NV_ENC_BUFFER_FORMAT_ABGR10 = 0x2000_0000,
        /// One-dimensional `u8` buffer (bitstream/ME output).
        NV_ENC_BUFFER_FORMAT_U8 = 0x4000_0000,
    }

    /// `NV_ENC_DEVICE_TYPE` encode device kinds.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_DEVICE_TYPE {
        /// DirectX device.
        #[default]
        NV_ENC_DEVICE_TYPE_DIRECTX = 0x0,
        /// CUDA device.
        NV_ENC_DEVICE_TYPE_CUDA = 0x1,
        /// OpenGL device.
        NV_ENC_DEVICE_TYPE_OPENGL = 0x2,
    }

    /// `NV_ENC_INPUT_RESOURCE_TYPE` registrable resource kinds.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_INPUT_RESOURCE_TYPE {
        /// DirectX resource.
        #[default]
        NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX = 0x0,
        /// CUDA device pointer.
        NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR = 0x1,
        /// CUDA array surface.
        NV_ENC_INPUT_RESOURCE_TYPE_CUDAARRAY = 0x2,
        /// OpenGL texture.
        NV_ENC_INPUT_RESOURCE_TYPE_OPENGL_TEX = 0x3,
    }

    /// `NV_ENC_BUFFER_USAGE` registered-resource usages.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_BUFFER_USAGE {
        /// Input image.
        #[default]
        NV_ENC_INPUT_IMAGE = 0x0,
        /// Motion-vector output (H.264 ME-only).
        NV_ENC_OUTPUT_MOTION_VECTOR = 0x1,
        /// Bitstream output.
        NV_ENC_OUTPUT_BITSTREAM = 0x2,
        /// Reconstructed-frame output.
        NV_ENC_OUTPUT_RECON = 0x4,
    }

    /// `NV_ENC_MEMORY_HEAP` allocation heaps for API-created buffers.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_MEMORY_HEAP {
        /// Driver-selected heap.
        #[default]
        NV_ENC_MEMORY_HEAP_AUTOSELECT = 0,
        /// Video memory.
        NV_ENC_MEMORY_HEAP_VID = 1,
        /// Cached system memory.
        NV_ENC_MEMORY_HEAP_SYSMEM_CACHED = 2,
        /// Uncached system memory.
        NV_ENC_MEMORY_HEAP_SYSMEM_UNCACHED = 3,
    }

    /// `NV_ENC_PIC_STRUCT` input picture structure.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_PIC_STRUCT {
        /// Whole frame (the only mode fastconv submits).
        #[default]
        NV_ENC_PIC_STRUCT_FRAME = 0x01,
        /// Top field first, then bottom.
        NV_ENC_PIC_STRUCT_FIELD_TOP_BOTTOM = 0x02,
        /// Bottom field first, then top.
        NV_ENC_PIC_STRUCT_FIELD_BOTTOM_TOP = 0x03,
    }

    /// `NV_ENC_DISPLAY_PIC_STRUCT` display picture structure (timing SEI).
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_DISPLAY_PIC_STRUCT {
        /// Frame.
        #[default]
        NV_ENC_PIC_STRUCT_DISPLAY_FRAME = 0x00,
        /// Top-bottom fields.
        NV_ENC_PIC_STRUCT_DISPLAY_FIELD_TOP_BOTTOM = 0x01,
        /// Bottom-top fields.
        NV_ENC_PIC_STRUCT_DISPLAY_FIELD_BOTTOM_TOP = 0x02,
        /// Frame doubling.
        NV_ENC_PIC_STRUCT_DISPLAY_FRAME_DOUBLING = 0x03,
        /// Frame tripling.
        NV_ENC_PIC_STRUCT_DISPLAY_FRAME_TRIPLING = 0x04,
    }

    /// `NV_ENC_PIC_TYPE` picture types.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_PIC_TYPE {
        /// P picture.
        #[default]
        NV_ENC_PIC_TYPE_P = 0x0,
        /// B picture.
        NV_ENC_PIC_TYPE_B = 0x01,
        /// I picture.
        NV_ENC_PIC_TYPE_I = 0x02,
        /// IDR picture.
        NV_ENC_PIC_TYPE_IDR = 0x03,
        /// Bi-directional picture.
        NV_ENC_PIC_TYPE_BI = 0x04,
        /// Skipped picture.
        NV_ENC_PIC_TYPE_SKIPPED = 0x05,
        /// Intra-refresh picture.
        NV_ENC_PIC_TYPE_INTRA_REFRESH = 0x06,
        /// Non-reference P picture.
        NV_ENC_PIC_TYPE_NONREF_P = 0x07,
        /// Driver decides (requires picture-type decision enabled).
        NV_ENC_PIC_TYPE_UNKNOWN = 0xFF,
    }

    /// `NV_ENC_PIC_FLAGS` per-picture encode flags.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq)]
    pub(crate) enum NV_ENC_PIC_FLAGS {
        /// Force intra.
        NV_ENC_PIC_FLAG_FORCEINTRA = 0x1,
        /// Force IDR.
        NV_ENC_PIC_FLAG_FORCEIDR = 0x2,
        /// Output SPS/PPS.
        NV_ENC_PIC_FLAG_OUTPUT_SPSPPS = 0x4,
        /// End of stream.
        NV_ENC_PIC_FLAG_EOS = 0x8,
        /// Do not advance encoder state.
        NV_ENC_PIC_FLAG_DISABLE_ENC_STATE_ADVANCE = 0x10,
        /// Output reconstructed frame.
        NV_ENC_PIC_FLAG_OUTPUT_RECON_FRAME = 0x20,
    }

    /// `NV_ENC_TUNING_INFO` tuning modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_TUNING_INFO {
        /// Undefined.
        #[default]
        NV_ENC_TUNING_INFO_UNDEFINED = 0,
        /// High quality.
        NV_ENC_TUNING_INFO_HIGH_QUALITY = 1,
        /// Low latency.
        NV_ENC_TUNING_INFO_LOW_LATENCY = 2,
        /// Ultra-low latency.
        NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY = 3,
        /// Lossless.
        NV_ENC_TUNING_INFO_LOSSLESS = 4,
        /// Count sentinel.
        NV_ENC_TUNING_INFO_COUNT = 5,
    }

    /// `NV_ENC_BFRAME_REF_MODE` B-frame-as-reference modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_BFRAME_REF_MODE {
        /// B-frames are never references.
        #[default]
        NV_ENC_BFRAME_REF_MODE_DISABLED = 0x0,
        /// Every B-frame may be a reference.
        NV_ENC_BFRAME_REF_MODE_EACH = 0x1,
        /// Only the middle B-frame of a GOP may be a reference.
        NV_ENC_BFRAME_REF_MODE_MIDDLE = 0x2,
    }

    /// `NV_ENC_PARAMS_RC_MODE` rate-control modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_PARAMS_RC_MODE {
        /// Constant QP.
        #[default]
        NV_ENC_PARAMS_RC_CONSTQP = 0x0,
        /// Variable bitrate.
        NV_ENC_PARAMS_RC_VBR = 0x1,
        /// Constant bitrate.
        NV_ENC_PARAMS_RC_CBR = 0x2,
    }

    /// `NV_ENC_CAPS` capability identifiers, in header order. Only the
    /// values fastconv queries are named by use; the rest keep the
    /// sequential numbering intact.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_CAPS {
        /// Maximum number of B-frames.
        #[default]
        NV_ENC_CAPS_NUM_MAX_BFRAMES = 0,
        /// Supported rate-control modes bitmask.
        NV_ENC_CAPS_SUPPORTED_RATECONTROL_MODES = 1,
        /// Field-encoding support.
        NV_ENC_CAPS_SUPPORT_FIELD_ENCODING = 2,
        /// Monochrome support.
        NV_ENC_CAPS_SUPPORT_MONOCHROME = 3,
        /// FMO support.
        NV_ENC_CAPS_SUPPORT_FMO = 4,
        /// Quarter-pel motion-estimation support.
        NV_ENC_CAPS_SUPPORT_QPELMV = 5,
        /// B-direct mode support.
        NV_ENC_CAPS_SUPPORT_BDIRECT_MODE = 6,
        /// CABAC support.
        NV_ENC_CAPS_SUPPORT_CABAC = 7,
        /// Adaptive-transform support.
        NV_ENC_CAPS_SUPPORT_ADAPTIVE_TRANSFORM = 8,
        /// Stereo MVC support.
        NV_ENC_CAPS_SUPPORT_STEREO_MVC = 9,
        /// Maximum number of temporal layers.
        NV_ENC_CAPS_NUM_MAX_TEMPORAL_LAYERS = 10,
        /// Hierarchical P-frame support.
        NV_ENC_CAPS_SUPPORT_HIERARCHICAL_PFRAMES = 11,
        /// Hierarchical B-frame support.
        NV_ENC_CAPS_SUPPORT_HIERARCHICAL_BFRAMES = 12,
        /// Maximum encoding level.
        NV_ENC_CAPS_LEVEL_MAX = 13,
        /// Minimum encoding level.
        NV_ENC_CAPS_LEVEL_MIN = 14,
        /// Separate colour-plane support.
        NV_ENC_CAPS_SEPARATE_COLOUR_PLANE = 15,
        /// Maximum encode width.
        NV_ENC_CAPS_WIDTH_MAX = 16,
        /// Maximum encode height.
        NV_ENC_CAPS_HEIGHT_MAX = 17,
        /// Temporal SVC support.
        NV_ENC_CAPS_SUPPORT_TEMPORAL_SVC = 18,
        /// Dynamic resolution-change support.
        NV_ENC_CAPS_SUPPORT_DYN_RES_CHANGE = 19,
        /// Dynamic bitrate-change support.
        NV_ENC_CAPS_SUPPORT_DYN_BITRATE_CHANGE = 20,
        /// Dynamic constant-QP support.
        NV_ENC_CAPS_SUPPORT_DYN_FORCE_CONSTQP = 21,
        /// Dynamic rate-control-mode support.
        NV_ENC_CAPS_SUPPORT_DYN_RCMODE_CHANGE = 22,
        /// Subframe-readback support.
        NV_ENC_CAPS_SUPPORT_SUBFRAME_READBACK = 23,
        /// Constrained-encoding support.
        NV_ENC_CAPS_SUPPORT_CONSTRAINED_ENCODING = 24,
        /// Intra-refresh support.
        NV_ENC_CAPS_SUPPORT_INTRA_REFRESH = 25,
        /// Custom VBV buffer-size support.
        NV_ENC_CAPS_SUPPORT_CUSTOM_VBV_BUF_SIZE = 26,
        /// Dynamic slice-mode support.
        NV_ENC_CAPS_SUPPORT_DYNAMIC_SLICE_MODE = 27,
        /// Reference-picture invalidation support.
        NV_ENC_CAPS_SUPPORT_REF_PIC_INVALIDATION = 28,
        /// Pre-processing support flags.
        NV_ENC_CAPS_PREPROC_SUPPORT = 29,
        /// Async encode support.
        NV_ENC_CAPS_ASYNC_ENCODE_SUPPORT = 30,
        /// Maximum macroblocks per frame.
        NV_ENC_CAPS_MB_NUM_MAX = 31,
        /// Maximum macroblocks per second.
        NV_ENC_CAPS_MB_PER_SEC_MAX = 32,
        /// YUV444 encode support.
        NV_ENC_CAPS_SUPPORT_YUV444_ENCODE = 33,
        /// Lossless encode support.
        NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE = 34,
        /// SAO support.
        NV_ENC_CAPS_SUPPORT_SAO = 35,
        /// Motion-estimation-only support.
        NV_ENC_CAPS_SUPPORT_MEONLY_MODE = 36,
        /// Lookahead support.
        NV_ENC_CAPS_SUPPORT_LOOKAHEAD = 37,
        /// Temporal AQ support.
        NV_ENC_CAPS_SUPPORT_TEMPORAL_AQ = 38,
        /// 10-bit encode support.
        NV_ENC_CAPS_SUPPORT_10BIT_ENCODE = 39,
        /// Maximum long-term-reference frames.
        NV_ENC_CAPS_NUM_MAX_LTR_FRAMES = 40,
        /// Weighted-prediction support.
        NV_ENC_CAPS_SUPPORT_WEIGHTED_PREDICTION = 41,
        /// Dynamic encoder-capacity query.
        NV_ENC_CAPS_DYNAMIC_QUERY_ENCODER_CAPACITY = 42,
        /// B-frame-as-reference support.
        NV_ENC_CAPS_SUPPORT_BFRAME_REF_MODE = 43,
        /// Emphasis level-map support.
        NV_ENC_CAPS_SUPPORT_EMPHASIS_LEVEL_MAP = 44,
        /// Minimum input width.
        NV_ENC_CAPS_WIDTH_MIN = 45,
        /// Minimum input height.
        NV_ENC_CAPS_HEIGHT_MIN = 46,
        /// Multiple reference-frame support.
        NV_ENC_CAPS_SUPPORT_MULTIPLE_REF_FRAMES = 47,
        /// HEVC alpha-layer support.
        NV_ENC_CAPS_SUPPORT_ALPHA_LAYER_ENCODING = 48,
        /// Number of encoder engines.
        NV_ENC_CAPS_NUM_ENCODER_ENGINES = 49,
        /// Single-slice intra-refresh support.
        NV_ENC_CAPS_SINGLE_SLICE_INTRA_REFRESH = 50,
        /// Disable-encoder-state-advance support.
        NV_ENC_CAPS_DISABLE_ENC_STATE_ADVANCE = 51,
        /// Reconstructed-output support.
        NV_ENC_CAPS_OUTPUT_RECON_SURFACE = 52,
        /// Block output-stats support.
        NV_ENC_CAPS_OUTPUT_BLOCK_STATS = 53,
        /// Row output-stats support.
        NV_ENC_CAPS_OUTPUT_ROW_STATS = 54,
        /// Exposed-count sentinel.
        NV_ENC_CAPS_EXPOSED_COUNT = 55,
    }

    /// `NV_ENC_PARAMS_FRAME_FIELD_MODE` frame/field modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_PARAMS_FRAME_FIELD_MODE {
        /// Rust-only zero sentinel (not a header value; the header starts
        /// at `FRAME = 1`): keeps `zeroed_default!` valid for structs
        /// carrying this field. Unused by fastconv.
        #[default]
        NV_ENC_PARAMS_FRAME_FIELD_MODE_UNDEFINED = 0x00,
        /// Frame mode.
        NV_ENC_PARAMS_FRAME_FIELD_MODE_FRAME = 0x01,
        /// Field mode.
        NV_ENC_PARAMS_FRAME_FIELD_MODE_FIELD = 0x02,
        /// MB-adaptive frame/field mode.
        NV_ENC_PARAMS_FRAME_FIELD_MODE_MBAFF = 0x03,
    }

    /// `NV_ENC_MV_PRECISION` motion-vector precisions.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_MV_PRECISION {
        /// Default precision.
        #[default]
        NV_ENC_MV_PRECISION_DEFAULT = 0x0,
        /// Full-pel.
        NV_ENC_MV_PRECISION_FULL_PEL = 0x01,
        /// Half-pel.
        NV_ENC_MV_PRECISION_HALF_PEL = 0x02,
        /// Quarter-pel.
        NV_ENC_MV_PRECISION_QUARTER_PEL = 0x03,
    }

    /// `NV_ENC_QP_MAP_MODE` QP-map interpretations.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_QP_MAP_MODE {
        /// Disabled.
        #[default]
        NV_ENC_QP_MAP_DISABLED = 0x0,
        /// Emphasis map.
        NV_ENC_QP_MAP_EMPHASIS = 0x1,
        /// Delta QP map.
        NV_ENC_QP_MAP_DELTA = 0x2,
        /// Absolute QP map.
        NV_ENC_QP_MAP = 0x3,
    }

    /// `NV_ENC_MULTI_PASS` multi-pass modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_MULTI_PASS {
        /// Disabled.
        #[default]
        NV_ENC_MULTI_PASS_DISABLED = 0x0,
        /// Two-pass quarter-resolution.
        NV_ENC_TWO_PASS_QUARTER_RESOLUTION = 0x1,
        /// Two-pass full-resolution.
        NV_ENC_TWO_PASS_FULL_RESOLUTION = 0x2,
    }

    /// `NV_ENC_NUM_REF_FRAMES` reference-frame counts.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_NUM_REF_FRAMES {
        /// Auto-select.
        #[default]
        NV_ENC_NUM_REF_FRAMES_AUTOSELECT = 0x0,
        /// One reference.
        NV_ENC_NUM_REF_FRAMES_1 = 0x1,
        /// Two references.
        NV_ENC_NUM_REF_FRAMES_2 = 0x2,
        /// Three references.
        NV_ENC_NUM_REF_FRAMES_3 = 0x3,
        /// Four references.
        NV_ENC_NUM_REF_FRAMES_4 = 0x4,
        /// Five references.
        NV_ENC_NUM_REF_FRAMES_5 = 0x5,
        /// Six references.
        NV_ENC_NUM_REF_FRAMES_6 = 0x6,
        /// Seven references.
        NV_ENC_NUM_REF_FRAMES_7 = 0x7,
    }

    /// `NV_ENC_HEVC_CUSIZE` HEVC coding-unit sizes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_HEVC_CUSIZE {
        /// Auto-select.
        #[default]
        NV_ENC_HEVC_CUSIZE_AUTOSELECT = 0,
        /// 8x8.
        NV_ENC_HEVC_CUSIZE_8x8 = 1,
        /// 16x16.
        NV_ENC_HEVC_CUSIZE_16x16 = 2,
        /// 32x32.
        NV_ENC_HEVC_CUSIZE_32x32 = 3,
        /// 64x64.
        NV_ENC_HEVC_CUSIZE_64x64 = 4,
    }

    /// `NV_ENC_AV1_PART_SIZE` AV1 partition sizes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_AV1_PART_SIZE {
        /// Auto-select.
        #[default]
        NV_ENC_AV1_PART_SIZE_AUTOSELECT = 0,
        /// 4x4.
        NV_ENC_AV1_PART_SIZE_4x4 = 1,
        /// 8x8.
        NV_ENC_AV1_PART_SIZE_8x8 = 2,
        /// 16x16.
        NV_ENC_AV1_PART_SIZE_16x16 = 3,
        /// 32x32.
        NV_ENC_AV1_PART_SIZE_32x32 = 4,
        /// 64x64.
        NV_ENC_AV1_PART_SIZE_64x64 = 5,
    }

    /// `NV_ENC_VUI_VIDEO_FORMAT` VUI video formats.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_VUI_VIDEO_FORMAT {
        /// Component.
        #[default]
        NV_ENC_VUI_VIDEO_FORMAT_COMPONENT = 0,
        /// PAL.
        NV_ENC_VUI_VIDEO_FORMAT_PAL = 1,
        /// NTSC.
        NV_ENC_VUI_VIDEO_FORMAT_NTSC = 2,
        /// SECAM.
        NV_ENC_VUI_VIDEO_FORMAT_SECAM = 3,
        /// MAC.
        NV_ENC_VUI_VIDEO_FORMAT_MAC = 4,
        /// Unspecified.
        NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED = 5,
    }

    /// `NV_ENC_VUI_COLOR_PRIMARIES` colour primaries.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_VUI_COLOR_PRIMARIES {
        /// Undefined.
        #[default]
        NV_ENC_VUI_COLOR_PRIMARIES_UNDEFINED = 0,
        /// BT.709.
        NV_ENC_VUI_COLOR_PRIMARIES_BT709 = 1,
        /// Unspecified.
        NV_ENC_VUI_COLOR_PRIMARIES_UNSPECIFIED = 2,
        /// Reserved.
        NV_ENC_VUI_COLOR_PRIMARIES_RESERVED = 3,
        /// BT.470M.
        NV_ENC_VUI_COLOR_PRIMARIES_BT470M = 4,
        /// BT.470BG.
        NV_ENC_VUI_COLOR_PRIMARIES_BT470BG = 5,
        /// SMPTE 170M.
        NV_ENC_VUI_COLOR_PRIMARIES_SMPTE170M = 6,
        /// SMPTE 240M.
        NV_ENC_VUI_COLOR_PRIMARIES_SMPTE240M = 7,
        /// Film.
        NV_ENC_VUI_COLOR_PRIMARIES_FILM = 8,
        /// BT.2020.
        NV_ENC_VUI_COLOR_PRIMARIES_BT2020 = 9,
        /// SMPTE 428.
        NV_ENC_VUI_COLOR_PRIMARIES_SMPTE428 = 10,
        /// SMPTE 431.
        NV_ENC_VUI_COLOR_PRIMARIES_SMPTE431 = 11,
        /// SMPTE 432.
        NV_ENC_VUI_COLOR_PRIMARIES_SMPTE432 = 12,
        /// JEDEC P22.
        NV_ENC_VUI_COLOR_PRIMARIES_JEDEC_P22 = 22,
    }

    /// `NV_ENC_VUI_TRANSFER_CHARACTERISTIC` transfer characteristics.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_VUI_TRANSFER_CHARACTERISTIC {
        /// Undefined.
        #[default]
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_UNDEFINED = 0,
        /// BT.709.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709 = 1,
        /// Unspecified.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_UNSPECIFIED = 2,
        /// Reserved.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_RESERVED = 3,
        /// BT.470M.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT470M = 4,
        /// BT.470BG.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT470BG = 5,
        /// SMPTE 170M.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SMPTE170M = 6,
        /// SMPTE 240M.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SMPTE240M = 7,
        /// Linear.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_LINEAR = 8,
        /// Logarithmic (100:1).
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_LOG = 9,
        /// Logarithmic (100*sqrt(10):1).
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_LOG_SQRT = 10,
        /// IEC 61966-2-4 (xvYCC).
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_IEC61966_2_4 = 11,
        /// BT.1361 extended colour gamut.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT1361_ECG = 12,
        /// sRGB / IEC 61966-2-1.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SRGB = 13,
        /// BT.2020 10-bit.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT2020_10 = 14,
        /// BT.2020 12-bit.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT2020_12 = 15,
        /// SMPTE ST 2084 (PQ).
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SMPTE2084 = 16,
        /// SMPTE ST 428.
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_SMPTE428 = 17,
        /// ARIB STD-B67 (HLG).
        NV_ENC_VUI_TRANSFER_CHARACTERISTIC_ARIB_STD_B67 = 18,
    }

    /// `NV_ENC_VUI_MATRIX_COEFFS` colour matrices.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_VUI_MATRIX_COEFFS {
        /// RGB (GBR).
        #[default]
        NV_ENC_VUI_MATRIX_COEFFS_RGB = 0,
        /// BT.709.
        NV_ENC_VUI_MATRIX_COEFFS_BT709 = 1,
        /// Unspecified.
        NV_ENC_VUI_MATRIX_COEFFS_UNSPECIFIED = 2,
        /// Reserved.
        NV_ENC_VUI_MATRIX_COEFFS_RESERVED = 3,
        /// FCC.
        NV_ENC_VUI_MATRIX_COEFFS_FCC = 4,
        /// BT.470BG.
        NV_ENC_VUI_MATRIX_COEFFS_BT470BG = 5,
        /// SMPTE 170M.
        NV_ENC_VUI_MATRIX_COEFFS_SMPTE170M = 6,
        /// SMPTE 240M.
        NV_ENC_VUI_MATRIX_COEFFS_SMPTE240M = 7,
        /// `YCgCo`.
        NV_ENC_VUI_MATRIX_COEFFS_YCGCO = 8,
        /// BT.2020 non-constant luminance.
        NV_ENC_VUI_MATRIX_COEFFS_BT2020_NCL = 9,
        /// BT.2020 constant luminance.
        NV_ENC_VUI_MATRIX_COEFFS_BT2020_CL = 10,
        /// SMPTE 2085.
        NV_ENC_VUI_MATRIX_COEFFS_SMPTE2085 = 11,
    }

    /// `NV_ENC_H264_ADAPTIVE_TRANSFORM_MODE` H.264 adaptive transforms.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_H264_ADAPTIVE_TRANSFORM_MODE {
        /// Auto-select.
        #[default]
        NV_ENC_H264_ADAPTIVE_TRANSFORM_AUTOSELECT = 0x0,
        /// Disable.
        NV_ENC_H264_ADAPTIVE_TRANSFORM_DISABLE = 0x1,
        /// Enable.
        NV_ENC_H264_ADAPTIVE_TRANSFORM_ENABLE = 0x2,
    }

    /// `NV_ENC_H264_FMO_MODE` H.264 flexible macroblock ordering.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_H264_FMO_MODE {
        /// Auto-select.
        #[default]
        NV_ENC_H264_FMO_AUTOSELECT = 0x0,
        /// Enable FMO.
        NV_ENC_H264_FMO_ENABLE = 0x1,
        /// Disable FMO.
        NV_ENC_H264_FMO_DISABLE = 0x2,
    }

    /// `NV_ENC_H264_BDIRECT_MODE` H.264 B-direct modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_H264_BDIRECT_MODE {
        /// Auto-select.
        #[default]
        NV_ENC_H264_BDIRECT_MODE_AUTOSELECT = 0x0,
        /// Disable.
        NV_ENC_H264_BDIRECT_MODE_DISABLE = 0x1,
        /// Temporal.
        NV_ENC_H264_BDIRECT_MODE_TEMPORAL = 0x2,
        /// Spatial.
        NV_ENC_H264_BDIRECT_MODE_SPATIAL = 0x3,
    }

    /// `NV_ENC_H264_ENTROPY_CODING_MODE` H.264 entropy modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_H264_ENTROPY_CODING_MODE {
        /// Auto-select.
        #[default]
        NV_ENC_H264_ENTROPY_CODING_MODE_AUTOSELECT = 0x0,
        /// CABAC.
        NV_ENC_H264_ENTROPY_CODING_MODE_CABAC = 0x1,
        /// CAVLC.
        NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC = 0x2,
    }

    /// `NV_ENC_STEREO_PACKING_MODE` stereo packing modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_STEREO_PACKING_MODE {
        /// No stereo packing.
        #[default]
        NV_ENC_STEREO_PACKING_MODE_NONE = 0x0,
        /// Checkerboard.
        NV_ENC_STEREO_PACKING_MODE_CHECKERBOARD = 0x1,
        /// Column-interleaved.
        NV_ENC_STEREO_PACKING_MODE_COLINTERLEAVE = 0x2,
        /// Row-interleaved.
        NV_ENC_STEREO_PACKING_MODE_ROWINTERLEAVE = 0x3,
        /// Side-by-side.
        NV_ENC_STEREO_PACKING_MODE_SIDEBYSIDE = 0x4,
        /// Top-bottom.
        NV_ENC_STEREO_PACKING_MODE_TOPBOTTOM = 0x5,
        /// Frame-sequential.
        NV_ENC_STEREO_PACKING_MODE_FRAMESEQ = 0x6,
    }

    /// `NV_ENC_OUTPUT_STATS_LEVEL` output-statistics levels.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum NV_ENC_OUTPUT_STATS_LEVEL {
        /// None.
        #[default]
        NV_ENC_OUTPUT_STATS_NONE = 0,
        /// Block level.
        NV_ENC_OUTPUT_STATS_BLOCK_LEVEL = 1,
        /// Row level.
        NV_ENC_OUTPUT_STATS_ROW_LEVEL = 2,
    }

    /// Writes `val` into the C bitfield at (`offset`, `width`) of `bits`.
    ///
    /// Bitfields are allocated from the least-significant bit on the
    /// little-endian ABIs NVENC targets, matching the header order.
    fn set_bits(bits: &mut u32, offset: u32, width: u32, val: u32) {
        let mask = ((1_u32 << width) - 1) << offset;
        *bits = (*bits & !mask) | ((val << offset) & mask);
    }

    /// `NV_ENC_CAPS_PARAM` capability query input.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CAPS_PARAM {
        /// `NV_ENC_CAPS_PARAM_VER`.
        pub version: u32,
        /// Capability to query.
        pub capsToQuery: NV_ENC_CAPS,
        /// Reserved padding to the header size.
        pub reserved: [u32; 62],
    }

    /// `NV_ENC_QP` per-picture-type QP triple.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_QP {
        /// QP for inter P pictures.
        pub qpInterP: u32,
        /// QP for inter B pictures.
        pub qpInterB: u32,
        /// QP for intra pictures.
        pub qpIntra: u32,
    }

    /// `NV_ENC_RC_PARAMS` rate-control configuration.
    ///
    /// The one-word bitfield group packs, from bit 0: `enableMinQP`,
    /// `enableMaxQP`, `enableInitialRCQP`, `enableAQ`, reserved,
    /// `enableLookahead`, `disableIadapt`, `disableBadapt`,
    /// `enableTemporalAQ`, `zeroReorderDelay`, `enableNonRefP`,
    /// `strictGOPTarget`, `aqStrength` (4 bits at 12), `enableExtLookahead`,
    /// then 15 reserved bits.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_RC_PARAMS {
        /// `NV_ENC_RC_PARAMS_VER` (`NVENCAPI_STRUCT_VERSION(1)`).
        pub version: u32,
        /// Rate-control mode.
        pub rateControlMode: NV_ENC_PARAMS_RC_MODE,
        /// Constant-QP values.
        pub constQP: NV_ENC_QP,
        /// Average bitrate in bits/second (0 = quality-driven VBR).
        pub averageBitRate: u32,
        /// Maximum bitrate in bits/second.
        pub maxBitRate: u32,
        /// VBV buffer size in bits.
        pub vbvBufferSize: u32,
        /// VBV initial delay in bits.
        pub vbvInitialDelay: u32,
        /// Packed one-bit flags plus `aqStrength`; see the type doc.
        pub bits: u32,
        /// Minimum QP bounds (when `enableMinQP`).
        pub minQP: NV_ENC_QP,
        /// Maximum QP bounds (when `enableMaxQP`).
        pub maxQP: NV_ENC_QP,
        /// Initial RC QP hint (when `enableInitialRCQP`).
        pub initialRCQP: NV_ENC_QP,
        /// Temporal-layer QP mask.
        pub temporallayerIdxMask: u32,
        /// Per-temporal-layer QPs.
        pub temporalLayerQP: [u8; 8],
        /// Target quality (0..100 scale, VBR-CQ).
        pub targetQuality: u8,
        /// Fractional target-quality bits.
        pub targetQualityLSB: u8,
        /// Lookahead depth in frames.
        pub lookaheadDepth: u16,
        /// Low-delay keyframe scale.
        pub lowDelayKeyFrameScale: u8,
        /// Luma DC QP offset.
        pub yDcQPIndexOffset: i8,
        /// Chroma-blue DC QP offset.
        pub uDcQPIndexOffset: i8,
        /// Chroma-red DC QP offset.
        pub vDcQPIndexOffset: i8,
        /// QP-map interpretation.
        pub qpMapMode: NV_ENC_QP_MAP_MODE,
        /// Multi-pass mode.
        pub multiPass: NV_ENC_MULTI_PASS,
        /// Alpha-layer bitrate ratio.
        pub alphaLayerBitrateRatio: u32,
        /// Cb QP index offset.
        pub cbQPIndexOffset: i8,
        /// Cr QP index offset.
        pub crQPIndexOffset: i8,
        /// Reserved half-word.
        pub reserved2: u16,
        /// Reserved padding to the header size.
        pub reserved: [u32; 4],
    }

    impl NV_ENC_RC_PARAMS {
        /// Sets `enableMinQP` (bit 0).
        pub(crate) fn set_enableMinQP(&mut self, val: u32) {
            set_bits(&mut self.bits, 0, 1, val);
        }
        /// Sets `enableMaxQP` (bit 1).
        pub(crate) fn set_enableMaxQP(&mut self, val: u32) {
            set_bits(&mut self.bits, 1, 1, val);
        }
        /// Sets `enableInitialRCQP` (bit 2).
        pub(crate) fn set_enableInitialRCQP(&mut self, val: u32) {
            set_bits(&mut self.bits, 2, 1, val);
        }
        /// Sets `enableAQ` (bit 3).
        pub(crate) fn set_enableAQ(&mut self, val: u32) {
            set_bits(&mut self.bits, 3, 1, val);
        }
        /// Sets `enableLookahead` (bit 5).
        pub(crate) fn set_enableLookahead(&mut self, val: u32) {
            set_bits(&mut self.bits, 5, 1, val);
        }
        /// Sets `disableBadapt` (bit 7).
        pub(crate) fn set_disableBadapt(&mut self, val: u32) {
            set_bits(&mut self.bits, 7, 1, val);
        }
        /// Sets `enableTemporalAQ` (bit 8).
        pub(crate) fn set_enableTemporalAQ(&mut self, val: u32) {
            set_bits(&mut self.bits, 8, 1, val);
        }
        /// Sets `aqStrength` (bits 12..16, values 1..15 when AQ is on).
        pub(crate) fn set_aqStrength(&mut self, val: u32) {
            set_bits(&mut self.bits, 12, 4, val);
        }
    }

    /// `NV_ENC_CLOCK_TIMESTAMP_SET` one clock-timestamp set ( Annex D).
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CLOCK_TIMESTAMP_SET {
        /// Packed bitfields: countingType, discontinuityFlag,
        /// cntDroppedFrames, nFrames (8), secondsValue (6),
        /// minutesValue (6), hoursValue (5), reserved (4).
        pub bits: u32,
        /// Time offset.
        pub timeOffset: u32,
    }

    /// `NV_ENC_TIME_CODE` picture-timing / timecode parameters.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_TIME_CODE {
        /// Display picture structure.
        pub displayPicStruct: NV_ENC_DISPLAY_PIC_STRUCT,
        /// Clock timestamp sets.
        pub clockTimestamp: [NV_ENC_CLOCK_TIMESTAMP_SET; 3],
    }

    /// `NV_ENC_CONFIG_H264_VUI_PARAMETERS` H.264 VUI parameters; the HEVC
    /// VUI struct is the same layout in the header.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CONFIG_H264_VUI_PARAMETERS {
        /// Overscan-info-present flag.
        pub overscanInfoPresentFlag: u32,
        /// Overscan info.
        pub overscanInfo: u32,
        /// Video-signal-type-present flag.
        pub videoSignalTypePresentFlag: u32,
        /// Video format.
        pub videoFormat: NV_ENC_VUI_VIDEO_FORMAT,
        /// Full-range flag.
        pub videoFullRangeFlag: u32,
        /// Colour-description-present flag.
        pub colourDescriptionPresentFlag: u32,
        /// Colour primaries.
        pub colourPrimaries: NV_ENC_VUI_COLOR_PRIMARIES,
        /// Transfer characteristics.
        pub transferCharacteristics: NV_ENC_VUI_TRANSFER_CHARACTERISTIC,
        /// Colour matrix.
        pub colourMatrix: NV_ENC_VUI_MATRIX_COEFFS,
        /// Chroma-sample-location flag.
        pub chromaSampleLocationFlag: u32,
        /// Chroma sample location (top).
        pub chromaSampleLocationTop: u32,
        /// Chroma sample location (bottom).
        pub chromaSampleLocationBot: u32,
        /// Bitstream-restriction flag.
        pub bitstreamRestrictionFlag: u32,
        /// Timing-info-present flag.
        pub timingInfoPresentFlag: u32,
        /// `num_units_in_tick`.
        pub numUnitInTicks: u32,
        /// Time scale.
        pub timeScale: u32,
        /// Reserved padding to the header size.
        pub reserved: [u32; 12],
    }

    /// `NV_ENC_CONFIG_HEVC_VUI_PARAMETERS` — identical layout to the H.264
    /// VUI struct in the header.
    pub(crate) type NV_ENC_CONFIG_HEVC_VUI_PARAMETERS = NV_ENC_CONFIG_H264_VUI_PARAMETERS;

    /// `NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE` ME-hint counts.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE {
        /// Packed counts: numCandsPerBlk16x16/16x8/8x16/8x8 (4 bits each),
        /// numCandsPerSb (8), reserved (8).
        pub bits: u32,
        /// Reserved padding.
        pub reserved1: [u32; 3],
    }

    /// `NVENC_EXTERNAL_ME_HINT` one external motion-vector hint (pointer-only
    /// in every struct fastconv builds; kept for the field types).
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NVENC_EXTERNAL_ME_HINT {
        /// Packed mvx (12), mvy (10), refidx (5), dir (1), partType (2),
        /// lastofPart (1), lastOfMB (1) signed bitfields.
        pub bits: u32,
    }

    /// `NVENC_EXTERNAL_ME_SB_HINT` one AV1 superblock hint (pointer-only).
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NVENC_EXTERNAL_ME_SB_HINT {
        /// Packed 16-bit bitfield groups (6 bytes in the header, align 2
        /// from the header's `int16_t` bitfields).
        pub bits: [u16; 3],
    }

    /// `NV_ENC_SEI_PAYLOAD` one user SEI message.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_SEI_PAYLOAD {
        /// Payload size in bytes.
        pub payloadSize: u32,
        /// Payload type.
        pub payloadType: u32,
        /// Payload bytes.
        pub payload: *mut u8,
    }

    /// `NV_ENC_PIC_PARAMS_MVC` MVC per-picture parameters.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_PIC_PARAMS_MVC {
        /// `NV_ENC_PIC_PARAMS_MVC_VER`.
        pub version: u32,
        /// View identifier.
        pub viewID: u32,
        /// Temporal identifier.
        pub temporalID: u32,
        /// Priority identifier.
        pub priorityID: u32,
        /// Reserved padding.
        pub reserved1: [u32; 12],
        /// Reserved pointer padding.
        pub reserved2: [*mut c_void; 8],
    }

    /// `NV_ENC_PIC_PARAMS_H264_EXT` H.264 extension picture parameters.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) union NV_ENC_PIC_PARAMS_H264_EXT {
        /// MVC parameters.
        pub mvcPicParams: NV_ENC_PIC_PARAMS_MVC,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 32],
    }

    impl Default for NV_ENC_PIC_PARAMS_H264_EXT {
        #[allow(
            unsafe_code,
            reason = "zero-initialising a C union whose reserved member is plain words"
        )]
        fn default() -> Self {
            // SAFETY: the all-zero bit pattern is valid for every member
            // (integers, arrays and null pointers).
            unsafe { std::mem::zeroed() }
        }
    }

    /// `NV_ENC_CONFIG_H264` H.264 encoder configuration.
    ///
    /// The leading bitfield word packs, from bit 0: `enableTemporalSVC`,
    /// `enableStereoMVC`, `hierarchicalPFrames`, `hierarchicalBFrames`,
    /// `outputBufferingPeriodSEI`, `outputPictureTimingSEI`, `outputAUD`
    /// (bit 6), `disableSPSPPS`, `outputFramePackingSEI`,
    /// `outputRecoveryPointSEI`, `enableIntraRefresh`,
    /// `enableConstrainedEncoding`, `repeatSPSPPS` (bit 12), `enableVFR`,
    /// `enableLTR`, `qpPrimeYZeroTransformBypassFlag`,
    /// `useConstrainedIntraPred`, `enableFillerDataInsertion`,
    /// `disableSVCPrefixNalu`, `enableScalabilityInfoSEI`,
    /// `singleSliceIntraRefresh`, `enableTimeCode`, then 10 reserved bits.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CONFIG_H264 {
        /// Packed one-bit flags; see the type doc.
        pub bits: u32,
        /// Encoding level.
        pub level: u32,
        /// IDR period in frames.
        pub idrPeriod: u32,
        /// Separate colour-plane flag.
        pub separateColourPlaneFlag: u32,
        /// Deblocking-filter disable mode (0..2).
        pub disableDeblockingFilterIDC: u32,
        /// Number of temporal layers.
        pub numTemporalLayers: u32,
        /// SPS identifier.
        pub spsId: u32,
        /// PPS identifier.
        pub ppsId: u32,
        /// Adaptive-transform mode.
        pub adaptiveTransformMode: NV_ENC_H264_ADAPTIVE_TRANSFORM_MODE,
        /// FMO mode.
        pub fmoMode: NV_ENC_H264_FMO_MODE,
        /// B-direct mode.
        pub bdirectMode: NV_ENC_H264_BDIRECT_MODE,
        /// Entropy-coding mode.
        pub entropyCodingMode: NV_ENC_H264_ENTROPY_CODING_MODE,
        /// Stereo packing mode.
        pub stereoMode: NV_ENC_STEREO_PACKING_MODE,
        /// Intra-refresh period.
        pub intraRefreshPeriod: u32,
        /// Intra-refresh count.
        pub intraRefreshCnt: u32,
        /// Maximum reference frames in the DPB.
        pub maxNumRefFrames: u32,
        /// Slice mode.
        pub sliceMode: u32,
        /// Slice-mode data.
        pub sliceModeData: u32,
        /// VUI parameters.
        pub h264VUIParameters: NV_ENC_CONFIG_H264_VUI_PARAMETERS,
        /// Long-term-reference frame count.
        pub ltrNumFrames: u32,
        /// LTR trust mode.
        pub ltrTrustMode: u32,
        /// Chroma format identifier (1 = 4:2:0).
        pub chromaFormatIDC: u32,
        /// Maximum temporal layers.
        pub maxTemporalLayers: u32,
        /// B-frames-as-reference mode.
        pub useBFramesAsRef: NV_ENC_BFRAME_REF_MODE,
        /// Reference list L0 size.
        pub numRefL0: NV_ENC_NUM_REF_FRAMES,
        /// Reference list L1 size.
        pub numRefL1: NV_ENC_NUM_REF_FRAMES,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 267],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    impl NV_ENC_CONFIG_H264 {
        /// Sets `outputAUD` (bit 6).
        pub(crate) fn set_outputAUD(&mut self, val: u32) {
            set_bits(&mut self.bits, 6, 1, val);
        }
        /// Sets `repeatSPSPPS` (bit 12).
        pub(crate) fn set_repeatSPSPPS(&mut self, val: u32) {
            set_bits(&mut self.bits, 12, 1, val);
        }
    }

    /// `NV_ENC_CONFIG_HEVC` HEVC encoder configuration.
    ///
    /// The bitfield word (after `level`/`tier`/CU sizes) packs, from
    /// bit 0: `useConstrainedIntraPred`,
    /// `disableDeblockAcrossSliceBoundary`, `outputBufferingPeriodSEI`,
    /// `outputPictureTimingSEI`, `outputAUD` (bit 4), `enableLTR`,
    /// `disableSPSPPS`, `repeatSPSPPS` (bit 7), `enableIntraRefresh`,
    /// `chromaFormatIDC` (bits 9..11), `pixelBitDepthMinus8` (bits 11..14),
    /// `enableFillerDataInsertion`, `enableConstrainedEncoding`,
    /// `enableAlphaLayerEncoding`, `singleSliceIntraRefresh`,
    /// `outputRecoveryPointSEI`, `outputTimeCodeSEI`, then 12 reserved bits.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CONFIG_HEVC {
        /// Encoding level.
        pub level: u32,
        /// Tier.
        pub tier: u32,
        /// Minimum CU size.
        pub minCUSize: NV_ENC_HEVC_CUSIZE,
        /// Maximum CU size.
        pub maxCUSize: NV_ENC_HEVC_CUSIZE,
        /// Packed flags; see the type doc.
        pub bits: u32,
        /// IDR period in frames.
        pub idrPeriod: u32,
        /// Intra-refresh period.
        pub intraRefreshPeriod: u32,
        /// Intra-refresh count.
        pub intraRefreshCnt: u32,
        /// Maximum reference frames in the DPB.
        pub maxNumRefFramesInDPB: u32,
        /// Long-term-reference frame count.
        pub ltrNumFrames: u32,
        /// VPS identifier.
        pub vpsId: u32,
        /// SPS identifier.
        pub spsId: u32,
        /// PPS identifier.
        pub ppsId: u32,
        /// Slice mode.
        pub sliceMode: u32,
        /// Slice-mode data.
        pub sliceModeData: u32,
        /// Maximum temporal layers minus one.
        pub maxTemporalLayersMinus1: u32,
        /// VUI parameters.
        pub hevcVUIParameters: NV_ENC_CONFIG_HEVC_VUI_PARAMETERS,
        /// LTR trust mode.
        pub ltrTrustMode: u32,
        /// B-frames-as-reference mode.
        pub useBFramesAsRef: NV_ENC_BFRAME_REF_MODE,
        /// Reference list L0 size.
        pub numRefL0: NV_ENC_NUM_REF_FRAMES,
        /// Reference list L1 size.
        pub numRefL1: NV_ENC_NUM_REF_FRAMES,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 214],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    impl NV_ENC_CONFIG_HEVC {
        /// Sets `outputAUD` (bit 4).
        pub(crate) fn set_outputAUD(&mut self, val: u32) {
            set_bits(&mut self.bits, 4, 1, val);
        }
        /// Sets `repeatSPSPPS` (bit 7).
        pub(crate) fn set_repeatSPSPPS(&mut self, val: u32) {
            set_bits(&mut self.bits, 7, 1, val);
        }
        /// Sets `chromaFormatIDC` (bits 9..11).
        pub(crate) fn set_chromaFormatIDC(&mut self, val: u32) {
            set_bits(&mut self.bits, 9, 2, val);
        }
        /// Sets `pixelBitDepthMinus8` (bits 11..14).
        pub(crate) fn set_pixelBitDepthMinus8(&mut self, val: u32) {
            set_bits(&mut self.bits, 11, 3, val);
        }
    }

    /// `NV_ENC_FILM_GRAIN_PARAMS_AV1` AV1 film-grain parameters.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_FILM_GRAIN_PARAMS_AV1 {
        /// Packed bitfields (applyGrain, chromaScalingFromLuma, overlapFlag,
        /// clipToRestrictedRange, grainScalingMinus8, arCoeffLag, point
        /// counts, shifts, reserved).
        pub bits: u32,
        /// Luma point values.
        pub pointYValue: [u8; 14],
        /// Luma point scalings.
        pub pointYScaling: [u8; 14],
        /// Cb point values.
        pub pointCbValue: [u8; 10],
        /// Cb point scalings.
        pub pointCbScaling: [u8; 10],
        /// Cr point values.
        pub pointCrValue: [u8; 10],
        /// Cr point scalings.
        pub pointCrScaling: [u8; 10],
        /// Luma AR coefficients (+128).
        pub arCoeffsYPlus128: [u8; 24],
        /// Cb AR coefficients (+128).
        pub arCoeffsCbPlus128: [u8; 25],
        /// Cr AR coefficients (+128).
        pub arCoeffsCrPlus128: [u8; 25],
        /// Reserved bytes.
        pub reserved2: [u8; 2],
        /// Cb multiplier.
        pub cbMult: u8,
        /// Cb luma multiplier.
        pub cbLumaMult: u8,
        /// Cb offset.
        pub cbOffset: u16,
        /// Cr multiplier.
        pub crMult: u8,
        /// Cr luma multiplier.
        pub crLumaMult: u8,
        /// Cr offset.
        pub crOffset: u16,
    }

    /// `NV_ENC_CONFIG_AV1` AV1 encoder configuration.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CONFIG_AV1 {
        /// Encoding level.
        pub level: u32,
        /// Tier.
        pub tier: u32,
        /// Minimum part size.
        pub minPartSize: NV_ENC_AV1_PART_SIZE,
        /// Maximum part size.
        pub maxPartSize: NV_ENC_AV1_PART_SIZE,
        /// Packed bitfields (outputAnnexBFormat … pixelBitDepthMinus8,
        /// reserved) — always zero for fastconv, which never encodes AV1.
        pub bits: u32,
        /// IDR period in frames.
        pub idrPeriod: u32,
        /// Intra-refresh period.
        pub intraRefreshPeriod: u32,
        /// Intra-refresh count.
        pub intraRefreshCnt: u32,
        /// Maximum reference frames in the DPB.
        pub maxNumRefFramesInDPB: u32,
        /// Number of tile columns.
        pub numTileColumns: u32,
        /// Number of tile rows.
        pub numTileRows: u32,
        /// Custom tile widths (null unless custom tiling is enabled).
        pub tileWidths: *mut u32,
        /// Custom tile heights (null unless custom tiling is enabled).
        pub tileHeights: *mut u32,
        /// Maximum temporal layers minus one.
        pub maxTemporalLayersMinus1: u32,
        /// Colour primaries.
        pub colorPrimaries: NV_ENC_VUI_COLOR_PRIMARIES,
        /// Transfer characteristics.
        pub transferCharacteristics: NV_ENC_VUI_TRANSFER_CHARACTERISTIC,
        /// Matrix coefficients.
        pub matrixCoefficients: NV_ENC_VUI_MATRIX_COEFFS,
        /// Colour range flag.
        pub colorRange: u32,
        /// Chroma sample position.
        pub chromaSamplePosition: u32,
        /// B-frames-as-reference mode.
        pub useBFramesAsRef: NV_ENC_BFRAME_REF_MODE,
        /// Film-grain parameters (null unless film grain is enabled).
        pub filmGrainParams: *mut NV_ENC_FILM_GRAIN_PARAMS_AV1,
        /// Forward reference count.
        pub numFwdRefs: NV_ENC_NUM_REF_FRAMES,
        /// Backward reference count.
        pub numBwdRefs: NV_ENC_NUM_REF_FRAMES,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 235],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 62],
    }

    /// `NV_ENC_CONFIG_H264_MEONLY` H.264 motion-estimation-only config.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CONFIG_H264_MEONLY {
        /// Packed disable-partition/intra-search bitfields plus reserved.
        pub bits: u32,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 255],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    /// `NV_ENC_CONFIG_HEVC_MEONLY` HEVC motion-estimation-only config.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CONFIG_HEVC_MEONLY {
        /// Reserved padding to the header size.
        pub reserved: [u32; 256],
        /// Reserved pointer padding to the header size.
        pub reserved1: [*mut c_void; 64],
    }

    /// `NV_ENC_CODEC_CONFIG` codec-specific configuration union. Exactly
    /// one member is active, selected by the encode GUID the preset was
    /// queried with; accessing the wrong member is the caller's bug.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) union NV_ENC_CODEC_CONFIG {
        /// H.264 configuration.
        pub h264Config: NV_ENC_CONFIG_H264,
        /// HEVC configuration.
        pub hevcConfig: NV_ENC_CONFIG_HEVC,
        /// AV1 configuration.
        pub av1Config: NV_ENC_CONFIG_AV1,
        /// H.264 ME-only configuration.
        pub h264MeOnlyConfig: NV_ENC_CONFIG_H264_MEONLY,
        /// HEVC ME-only configuration.
        pub hevcMeOnlyConfig: NV_ENC_CONFIG_HEVC_MEONLY,
        /// Reserved padding to the header size.
        pub reserved: [u32; 320],
    }

    impl Default for NV_ENC_CODEC_CONFIG {
        #[allow(
            unsafe_code,
            reason = "zero-initialising a C union whose reserved member is plain words"
        )]
        fn default() -> Self {
            // SAFETY: the all-zero bit pattern is valid for every member.
            unsafe { std::mem::zeroed() }
        }
    }

    /// `NV_ENC_CONFIG` full encoder configuration.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) struct NV_ENC_CONFIG {
        /// `NV_ENC_CONFIG_VER`.
        pub version: u32,
        /// Profile GUID.
        pub profileGUID: GUID,
        /// GOP length (`0xFFFFFFFF` = infinite).
        pub gopLength: u32,
        /// P-frame interval (1 = no B-frames; >1 enables B-frames).
        pub frameIntervalP: i32,
        /// Monochrome-encoding flag.
        pub monoChromeEncoding: u32,
        /// Frame/field mode.
        pub frameFieldMode: NV_ENC_PARAMS_FRAME_FIELD_MODE,
        /// Motion-vector precision.
        pub mvPrecision: NV_ENC_MV_PRECISION,
        /// Rate-control parameters.
        pub rcParams: NV_ENC_RC_PARAMS,
        /// Codec-specific configuration union.
        pub encodeCodecConfig: NV_ENC_CODEC_CONFIG,
        /// Reserved padding to the header size.
        pub reserved: [u32; 278],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    /// `NV_ENC_INITIALIZE_PARAMS` encoder-session initialisation.
    ///
    /// The bitfield word (after `enablePTD`) packs `reportSliceOffsets`,
    /// `enableSubFrameWrite`, `enableExternalMEHints`, `enableMEOnlyMode`,
    /// `enableWeightedPrediction`, `splitEncodeMode` (4 bits),
    /// `enableOutputInVidmem`, `enableReconFrameOutput`,
    /// `enableOutputStats`, then 20 reserved bits — all zero for fastconv.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_INITIALIZE_PARAMS {
        /// `NV_ENC_INITIALIZE_PARAMS_VER`.
        pub version: u32,
        /// Encode codec GUID.
        pub encodeGUID: GUID,
        /// Preset GUID.
        pub presetGUID: GUID,
        /// Encode width in pixels.
        pub encodeWidth: u32,
        /// Encode height in pixels.
        pub encodeHeight: u32,
        /// Display aspect-ratio width.
        pub darWidth: u32,
        /// Display aspect-ratio height.
        pub darHeight: u32,
        /// Frame-rate numerator.
        pub frameRateNum: u32,
        /// Frame-rate denominator.
        pub frameRateDen: u32,
        /// Async-encode flag.
        pub enableEncodeAsync: u32,
        /// Picture-type-decision flag.
        pub enablePTD: u32,
        /// Packed bitfields; see the type doc.
        pub bits: u32,
        /// Private-data size.
        pub privDataSize: u32,
        /// Private data.
        pub privData: *mut c_void,
        /// Codec configuration (null = use the preset GUID defaults).
        pub encodeConfig: *mut NV_ENC_CONFIG,
        /// Maximum encode width for dynamic resolution change (0 = fixed).
        pub maxEncodeWidth: u32,
        /// Maximum encode height for dynamic resolution change (0 = fixed).
        pub maxEncodeHeight: u32,
        /// External ME-hint counts per direction.
        pub maxMEHintCountsPerBlock: [NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE; 2],
        /// Tuning info.
        pub tuningInfo: NV_ENC_TUNING_INFO,
        /// Primary input buffer format.
        pub bufferFormat: NV_ENC_BUFFER_FORMAT,
        /// Number of encoder-state buffers.
        pub numStateBuffers: u32,
        /// Output-stats level.
        pub outputStatsLevel: NV_ENC_OUTPUT_STATS_LEVEL,
        /// Reserved padding to the header size.
        pub reserved: [u32; 285],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    /// `NV_ENC_PRESET_CONFIG` queried preset configuration.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) struct NV_ENC_PRESET_CONFIG {
        /// `NV_ENC_PRESET_CONFIG_VER`.
        pub version: u32,
        /// Preset configuration.
        pub presetCfg: NV_ENC_CONFIG,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 255],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    /// `NV_ENC_PIC_PARAMS_H264` H.264 per-picture parameters.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) struct NV_ENC_PIC_PARAMS_H264 {
        /// Display POC syntax value.
        pub displayPOCSyntax: u32,
        /// Reserved word.
        pub reserved3: u32,
        /// Reference-picture flag.
        pub refPicFlag: u32,
        /// Colour-plane identifier.
        pub colourPlaneId: u32,
        /// Forced intra-refresh frame count.
        pub forceIntraRefreshWithFrameCnt: u32,
        /// Packed bitfields: constrainedFrame, sliceModeDataUpdate,
        /// ltrMarkFrame, ltrUseFrames, reserved (28) — zero for fastconv.
        pub bits: u32,
        /// Per-slice type data.
        pub sliceTypeData: *mut u8,
        /// Slice-type array count.
        pub sliceTypeArrayCnt: u32,
        /// SEI payload count.
        pub seiPayloadArrayCnt: u32,
        /// SEI payload array.
        pub seiPayloadArray: *mut NV_ENC_SEI_PAYLOAD,
        /// Slice mode.
        pub sliceMode: u32,
        /// Slice-mode data.
        pub sliceModeData: u32,
        /// LTR mark frame index.
        pub ltrMarkFrameIdx: u32,
        /// LTR use-frame bitmap.
        pub ltrUseFrameBitmap: u32,
        /// LTR usage mode.
        pub ltrUsageMode: u32,
        /// Forced intra-slice count.
        pub forceIntraSliceCount: u32,
        /// Forced intra-slice indices.
        pub forceIntraSliceIdx: *mut u32,
        /// H.264 extension parameters.
        pub h264ExtPicParams: NV_ENC_PIC_PARAMS_H264_EXT,
        /// Timecode parameters.
        pub timeCode: NV_ENC_TIME_CODE,
        /// Reserved padding to the header size.
        pub reserved: [u32; 203],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 61],
    }

    /// `NV_ENC_PIC_PARAMS_HEVC` HEVC per-picture parameters.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_PIC_PARAMS_HEVC {
        /// Display POC syntax value.
        pub displayPOCSyntax: u32,
        /// Reference-picture flag.
        pub refPicFlag: u32,
        /// Temporal identifier.
        pub temporalId: u32,
        /// Forced intra-refresh frame count.
        pub forceIntraRefreshWithFrameCnt: u32,
        /// Packed bitfields: constrainedFrame, sliceModeDataUpdate,
        /// ltrMarkFrame, ltrUseFrames, reserved (28) — zero for fastconv.
        pub bits: u32,
        /// Per-slice type data.
        pub sliceTypeData: *mut u8,
        /// Slice-type array count.
        pub sliceTypeArrayCnt: u32,
        /// Slice mode.
        pub sliceMode: u32,
        /// Slice-mode data.
        pub sliceModeData: u32,
        /// LTR mark frame index.
        pub ltrMarkFrameIdx: u32,
        /// LTR use-frame bitmap.
        pub ltrUseFrameBitmap: u32,
        /// LTR usage mode.
        pub ltrUsageMode: u32,
        /// SEI payload count.
        pub seiPayloadArrayCnt: u32,
        /// Reserved word.
        pub reserved: u32,
        /// SEI payload array.
        pub seiPayloadArray: *mut NV_ENC_SEI_PAYLOAD,
        /// Timecode parameters.
        pub timeCode: NV_ENC_TIME_CODE,
        /// Reserved padding to the header size.
        pub reserved2: [u32; 237],
        /// Reserved pointer padding to the header size.
        pub reserved3: [*mut c_void; 61],
    }

    /// `NV_ENC_PIC_PARAMS_AV1` AV1 per-picture parameters.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_PIC_PARAMS_AV1 {
        /// Display POC syntax value.
        pub displayPOCSyntax: u32,
        /// Reference-picture flag.
        pub refPicFlag: u32,
        /// Temporal identifier.
        pub temporalId: u32,
        /// Forced intra-refresh frame count.
        pub forceIntraRefreshWithFrameCnt: u32,
        /// Packed bitfields: golden/arf/bwd/overlay/show-existing/error-
        /// resilient/tile-config/custom-tile/film-grain flags, reserved (22).
        pub bits: u32,
        /// Number of tile columns.
        pub numTileColumns: u32,
        /// Number of tile rows.
        pub numTileRows: u32,
        /// Custom tile widths.
        pub tileWidths: *mut u32,
        /// Custom tile heights.
        pub tileHeights: *mut u32,
        /// OBU payload count.
        pub obuPayloadArrayCnt: u32,
        /// Reserved word.
        pub reserved: u32,
        /// OBU payload array.
        pub obuPayloadArray: *mut NV_ENC_SEI_PAYLOAD,
        /// Film-grain parameters.
        pub filmGrainParams: *mut NV_ENC_FILM_GRAIN_PARAMS_AV1,
        /// Reserved padding to the header size.
        pub reserved2: [u32; 247],
        /// Reserved pointer padding to the header size.
        pub reserved3: [*mut c_void; 61],
    }

    /// `NV_ENC_CODEC_PIC_PARAMS` codec-specific picture-parameter union.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) union NV_ENC_CODEC_PIC_PARAMS {
        /// H.264 parameters.
        pub h264PicParams: NV_ENC_PIC_PARAMS_H264,
        /// HEVC parameters.
        pub hevcPicParams: NV_ENC_PIC_PARAMS_HEVC,
        /// AV1 parameters.
        pub av1PicParams: NV_ENC_PIC_PARAMS_AV1,
        /// Reserved padding to the header size.
        pub reserved: [u32; 256],
    }

    impl Default for NV_ENC_CODEC_PIC_PARAMS {
        #[allow(
            unsafe_code,
            reason = "zero-initialising a C union whose reserved member is plain words"
        )]
        fn default() -> Self {
            // SAFETY: the all-zero bit pattern is valid for every member.
            unsafe { std::mem::zeroed() }
        }
    }

    /// `NV_ENC_PIC_PARAMS` per-picture encode parameters.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) struct NV_ENC_PIC_PARAMS {
        /// `NV_ENC_PIC_PARAMS_VER`.
        pub version: u32,
        /// Input width in pixels.
        pub inputWidth: u32,
        /// Input height in pixels.
        pub inputHeight: u32,
        /// Input pitch in bytes.
        pub inputPitch: u32,
        /// Encode flags (`NV_ENC_PIC_FLAGS` bits).
        pub encodePicFlags: u32,
        /// Frame index.
        pub frameIdx: u32,
        /// Opaque input timestamp echoed on the locked output.
        pub inputTimeStamp: u64,
        /// Input duration.
        pub inputDuration: u64,
        /// Input buffer handle.
        pub inputBuffer: *mut c_void,
        /// Output bitstream handle.
        pub outputBitstream: *mut c_void,
        /// Async completion event (null in synchronous mode).
        pub completionEvent: *mut c_void,
        /// Input buffer format.
        pub bufferFmt: NV_ENC_BUFFER_FORMAT,
        /// Input picture structure.
        pub pictureStruct: NV_ENC_PIC_STRUCT,
        /// Picture type.
        pub pictureType: NV_ENC_PIC_TYPE,
        /// Codec-specific parameters.
        pub codecPicParams: NV_ENC_CODEC_PIC_PARAMS,
        /// External ME-hint counts per direction.
        pub meHintCountsPerBlock: [NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE; 2],
        /// External ME hints.
        pub meExternalHints: *mut NVENC_EXTERNAL_ME_HINT,
        /// Reserved padding.
        pub reserved1: [u32; 6],
        /// Reserved pointer padding.
        pub reserved2: [*mut c_void; 2],
        /// QP delta/emphasis map.
        pub qpDeltaMap: *mut i8,
        /// QP-map size in bytes.
        pub qpDeltaMapSize: u32,
        /// Reserved bitfield word.
        pub reservedBitFields: u32,
        /// ME-hint reference-picture distances.
        pub meHintRefPicDist: [u16; 2],
        /// Alpha-layer input buffer.
        pub alphaBuffer: *mut c_void,
        /// External AV1 superblock hints.
        pub meExternalSbHints: *mut NVENC_EXTERNAL_ME_SB_HINT,
        /// Superblock-hint count.
        pub meSbHintsCount: u32,
        /// Encoder-state buffer index.
        pub stateBufferIdx: u32,
        /// Reconstructed-frame output buffer.
        pub outputReconBuffer: *mut c_void,
        /// Reserved padding to the header size.
        pub reserved3: [u32; 284],
        /// Reserved pointer padding to the header size.
        pub reserved4: [*mut c_void; 57],
    }

    /// `NV_ENC_LOCK_BITSTREAM` bitstream lock parameters.
    ///
    /// The bitfield word packs `doNotWait` (bit 0), `ltrFrame`,
    /// `getRCStats`, then 29 reserved bits. Zero (blocking lock) is the
    /// only mode fastconv uses.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_LOCK_BITSTREAM {
        /// `NV_ENC_LOCK_BITSTREAM_VER`.
        pub version: u32,
        /// Packed bitfields; see the type doc.
        pub bits: u32,
        /// Bitstream buffer handle.
        pub outputBitstream: *mut c_void,
        /// Optional slice-offset array output.
        pub sliceOffsets: *mut u32,
        /// Frame index output.
        pub frameIdx: u32,
        /// Hardware encode status output.
        pub hwEncodeStatus: u32,
        /// Slice count output.
        pub numSlices: u32,
        /// Encoded byte count output.
        pub bitstreamSizeInBytes: u32,
        /// Output timestamp (the submitted `inputTimeStamp`).
        pub outputTimeStamp: u64,
        /// Output duration.
        pub outputDuration: u64,
        /// Locked bitstream bytes.
        pub bitstreamBufferPtr: *mut c_void,
        /// Encoded picture type output.
        pub pictureType: NV_ENC_PIC_TYPE,
        /// Encoded picture structure output.
        pub pictureStruct: NV_ENC_PIC_STRUCT,
        /// Average QP output.
        pub frameAvgQP: u32,
        /// Frame SATD output.
        pub frameSatd: u32,
        /// LTR frame index output.
        pub ltrFrameIdx: u32,
        /// LTR frame bitmap output.
        pub ltrFrameBitmap: u32,
        /// Temporal identifier output.
        pub temporalId: u32,
        /// Intra macroblock count output.
        pub intraMBCount: u32,
        /// Inter macroblock count output.
        pub interMBCount: u32,
        /// Average motion-vector X output.
        pub averageMVX: i32,
        /// Average motion-vector Y output.
        pub averageMVY: i32,
        /// Alpha-layer size output.
        pub alphaLayerSizeInBytes: u32,
        /// Output-stats buffer size input.
        pub outputStatsPtrSize: u32,
        /// Output-stats buffer.
        pub outputStatsPtr: *mut c_void,
        /// Display frame index output.
        pub frameIdxDisplay: u32,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 220],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 63],
        /// Driver-internal reserved words.
        pub reservedInternal: [u32; 8],
    }

    /// `NV_ENC_LOCK_INPUT_BUFFER` input-buffer lock parameters.
    ///
    /// The bitfield word is `doNotWait` (bit 0) plus 31 reserved bits;
    /// zero (blocking lock) is the only mode fastconv uses.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_LOCK_INPUT_BUFFER {
        /// `NV_ENC_LOCK_INPUT_BUFFER_VER`.
        pub version: u32,
        /// Packed bitfields; see the type doc.
        pub bits: u32,
        /// Input buffer handle.
        pub inputBuffer: *mut c_void,
        /// Locked buffer bytes.
        pub bufferDataPtr: *mut c_void,
        /// Locked row pitch in bytes.
        pub pitch: u32,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 251],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    /// `NV_ENC_MAP_INPUT_RESOURCE` input-resource mapping.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_MAP_INPUT_RESOURCE {
        /// `NV_ENC_MAP_INPUT_RESOURCE_VER`.
        pub version: u32,
        /// Sub-resource index.
        pub subResourceIndex: u32,
        /// Direct resource handle (when not using `registeredResource`).
        pub inputResource: *mut c_void,
        /// Registered resource handle.
        pub registeredResource: *mut c_void,
        /// Mapped input buffer handle output.
        pub mappedResource: *mut c_void,
        /// Mapped buffer format output.
        pub mappedBufferFmt: NV_ENC_BUFFER_FORMAT,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 251],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 63],
    }

    /// `NV_ENC_FENCE_POINT_D3D12` D3D12 fence synchronisation point.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_FENCE_POINT_D3D12 {
        /// `NV_ENC_FENCE_POINT_D3D12_VER`.
        pub version: u32,
        /// Reserved word.
        pub reserved: u32,
        /// Fence object.
        pub pFence: *mut c_void,
        /// Fence wait value.
        pub waitValue: u64,
        /// Fence signal value.
        pub signalValue: u64,
        /// Packed bitfields: bWait, bSignal, reserved (30).
        pub bits: u32,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 7],
    }

    /// `NV_ENC_REGISTER_RESOURCE` external-resource registration.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_REGISTER_RESOURCE {
        /// `NV_ENC_REGISTER_RESOURCE_VER`.
        pub version: u32,
        /// Resource type.
        pub resourceType: NV_ENC_INPUT_RESOURCE_TYPE,
        /// Resource width in pixels.
        pub width: u32,
        /// Resource height in pixels.
        pub height: u32,
        /// Resource pitch in bytes.
        pub pitch: u32,
        /// Sub-resource index.
        pub subResourceIndex: u32,
        /// Resource to register (device pointer for CUDA resources).
        pub resourceToRegister: *mut c_void,
        /// Registered resource handle output.
        pub registeredResource: *mut c_void,
        /// Buffer format.
        pub bufferFormat: NV_ENC_BUFFER_FORMAT,
        /// Buffer usage.
        pub bufferUsage: NV_ENC_BUFFER_USAGE,
        /// Optional D3D12 input fence point.
        pub pInputFencePoint: *mut NV_ENC_FENCE_POINT_D3D12,
        /// Chroma offsets output (recon buffers).
        pub chromaOffset: [u32; 2],
        /// Reserved padding to the header size.
        pub reserved1: [u32; 245],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 61],
    }

    /// `NV_ENC_CREATE_INPUT_BUFFER` API-allocated input buffer creation.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CREATE_INPUT_BUFFER {
        /// `NV_ENC_CREATE_INPUT_BUFFER_VER`.
        pub version: u32,
        /// Buffer width in pixels.
        pub width: u32,
        /// Buffer height in pixels.
        pub height: u32,
        /// Memory heap.
        pub memoryHeap: NV_ENC_MEMORY_HEAP,
        /// Buffer format.
        pub bufferFmt: NV_ENC_BUFFER_FORMAT,
        /// Reserved word.
        pub reserved: u32,
        /// Input buffer handle output.
        pub inputBuffer: *mut c_void,
        /// Optional system-memory backing.
        pub pSysMemBuffer: *mut c_void,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 57],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 63],
    }

    /// `NV_ENC_CREATE_BITSTREAM_BUFFER` bitstream buffer creation.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_CREATE_BITSTREAM_BUFFER {
        /// `NV_ENC_CREATE_BITSTREAM_BUFFER_VER`.
        pub version: u32,
        /// Requested buffer size (0 = driver default).
        pub size: u32,
        /// Memory heap.
        pub memoryHeap: NV_ENC_MEMORY_HEAP,
        /// Reserved word.
        pub reserved: u32,
        /// Bitstream buffer handle output.
        pub bitstreamBuffer: *mut c_void,
        /// Locked-bytes pointer (system-memory heaps only).
        pub bitstreamBufferPtr: *mut c_void,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 58],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    /// `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS` session creation (CUDA device).
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
        /// `NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER`.
        pub version: u32,
        /// Device type.
        pub deviceType: NV_ENC_DEVICE_TYPE,
        /// Device handle (`CUcontext` for CUDA devices).
        pub device: *mut c_void,
        /// Reserved pointer.
        pub reserved: *mut c_void,
        /// API version (`NVENCAPI_VERSION`).
        pub apiVersion: u32,
        /// Reserved padding to the header size.
        pub reserved1: [u32; 253],
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 64],
    }

    /// `NvEncOpenEncodeSessionEx` entry point.
    pub(crate) type OpenEncodeSessionExFn = unsafe extern "C" fn(
        *mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
        *mut *mut c_void,
    ) -> NVENCSTATUS;
    /// `NvEncInitializeEncoder` entry point.
    pub(crate) type InitializeEncoderFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_INITIALIZE_PARAMS) -> NVENCSTATUS;
    /// `NvEncDestroyEncoder` entry point.
    pub(crate) type DestroyEncoderFn = unsafe extern "C" fn(*mut c_void) -> NVENCSTATUS;
    /// `NvEncGetEncodeGUIDCount` entry point.
    pub(crate) type GetEncodeGuidCountFn =
        unsafe extern "C" fn(*mut c_void, *mut u32) -> NVENCSTATUS;
    /// `NvEncGetEncodeGUIDs` entry point.
    pub(crate) type GetEncodeGuidsFn =
        unsafe extern "C" fn(*mut c_void, *mut GUID, u32, *mut u32) -> NVENCSTATUS;
    /// `NvEncGetInputFormatCount` entry point.
    pub(crate) type GetInputFormatCountFn =
        unsafe extern "C" fn(*mut c_void, GUID, *mut u32) -> NVENCSTATUS;
    /// `NvEncGetInputFormats` entry point.
    pub(crate) type GetInputFormatsFn = unsafe extern "C" fn(
        *mut c_void,
        GUID,
        *mut NV_ENC_BUFFER_FORMAT,
        u32,
        *mut u32,
    ) -> NVENCSTATUS;
    /// `NvEncGetEncodeCaps` entry point.
    pub(crate) type GetEncodeCapsFn =
        unsafe extern "C" fn(*mut c_void, GUID, *mut NV_ENC_CAPS_PARAM, *mut c_int) -> NVENCSTATUS;
    /// `NvEncGetEncodePresetConfigEx` entry point.
    pub(crate) type GetEncodePresetConfigExFn = unsafe extern "C" fn(
        *mut c_void,
        GUID,
        GUID,
        NV_ENC_TUNING_INFO,
        *mut NV_ENC_PRESET_CONFIG,
    ) -> NVENCSTATUS;
    /// `NvEncCreateInputBuffer` entry point.
    pub(crate) type CreateInputBufferFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_CREATE_INPUT_BUFFER) -> NVENCSTATUS;
    /// `NvEncDestroyInputBuffer` entry point.
    pub(crate) type DestroyInputBufferFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
    /// `NvEncCreateBitstreamBuffer` entry point.
    pub(crate) type CreateBitstreamBufferFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_CREATE_BITSTREAM_BUFFER) -> NVENCSTATUS;
    /// `NvEncDestroyBitstreamBuffer` entry point.
    pub(crate) type DestroyBitstreamBufferFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
    /// `NvEncEncodePicture` entry point.
    pub(crate) type EncodePictureFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_PIC_PARAMS) -> NVENCSTATUS;
    /// `NvEncLockBitstream` entry point.
    pub(crate) type LockBitstreamFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_LOCK_BITSTREAM) -> NVENCSTATUS;
    /// `NvEncUnlockBitstream` entry point.
    pub(crate) type UnlockBitstreamFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
    /// `NvEncLockInputBuffer` entry point.
    pub(crate) type LockInputBufferFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_LOCK_INPUT_BUFFER) -> NVENCSTATUS;
    /// `NvEncUnlockInputBuffer` entry point.
    pub(crate) type UnlockInputBufferFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
    /// `NvEncMapInputResource` entry point.
    pub(crate) type MapInputResourceFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_MAP_INPUT_RESOURCE) -> NVENCSTATUS;
    /// `NvEncUnmapInputResource` entry point.
    pub(crate) type UnmapInputResourceFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
    /// `NvEncRegisterResource` entry point.
    pub(crate) type RegisterResourceFn =
        unsafe extern "C" fn(*mut c_void, *mut NV_ENC_REGISTER_RESOURCE) -> NVENCSTATUS;
    /// `NvEncUnregisterResource` entry point.
    pub(crate) type UnregisterResourceFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
    /// `NvEncGetLastErrorString` entry point.
    pub(crate) type GetLastErrorStringFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
    /// `NvEncSetIOCudaStreams` entry point (streams are `CUstream*` handles).
    pub(crate) type SetIoCudaStreamsFn =
        unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> NVENCSTATUS;

    /// `NV_ENCODE_API_FUNCTION_LIST` populated by `NvEncodeAPICreateInstance`.
    ///
    /// Slot order is exactly the v12 header order. Slots fastconv calls use
    /// their exact signatures above; the remaining slots are opaque
    /// pointers, which preserves every offset/size while never being called.
    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub(crate) struct NV_ENCODE_API_FUNCTION_LIST {
        /// `NV_ENCODE_API_FUNCTION_LIST_VER`.
        pub version: u32,
        /// Reserved word.
        pub reserved: u32,
        /// `NvEncOpenEncodeSession` (deprecated, unused).
        pub nvEncOpenEncodeSession: *mut c_void,
        /// `NvEncGetEncodeGUIDCount`.
        pub nvEncGetEncodeGUIDCount: Option<GetEncodeGuidCountFn>,
        /// `NvEncGetEncodeProfileGUIDCount` (unused).
        pub nvEncGetEncodeProfileGUIDCount: *mut c_void,
        /// `NvEncGetEncodeProfileGUIDs` (unused).
        pub nvEncGetEncodeProfileGUIDs: *mut c_void,
        /// `NvEncGetEncodeGUIDs`.
        pub nvEncGetEncodeGUIDs: Option<GetEncodeGuidsFn>,
        /// `NvEncGetInputFormatCount`.
        pub nvEncGetInputFormatCount: Option<GetInputFormatCountFn>,
        /// `NvEncGetInputFormats`.
        pub nvEncGetInputFormats: Option<GetInputFormatsFn>,
        /// `NvEncGetEncodeCaps`.
        pub nvEncGetEncodeCaps: Option<GetEncodeCapsFn>,
        /// `NvEncGetEncodePresetCount` (unused).
        pub nvEncGetEncodePresetCount: *mut c_void,
        /// `NvEncGetEncodePresetGUIDs` (unused).
        pub nvEncGetEncodePresetGUIDs: *mut c_void,
        /// `NvEncGetEncodePresetConfig` (unused; fastconv uses the Ex form).
        pub nvEncGetEncodePresetConfig: *mut c_void,
        /// `NvEncInitializeEncoder`.
        pub nvEncInitializeEncoder: Option<InitializeEncoderFn>,
        /// `NvEncCreateInputBuffer`.
        pub nvEncCreateInputBuffer: Option<CreateInputBufferFn>,
        /// `NvEncDestroyInputBuffer`.
        pub nvEncDestroyInputBuffer: Option<DestroyInputBufferFn>,
        /// `NvEncCreateBitstreamBuffer`.
        pub nvEncCreateBitstreamBuffer: Option<CreateBitstreamBufferFn>,
        /// `NvEncDestroyBitstreamBuffer`.
        pub nvEncDestroyBitstreamBuffer: Option<DestroyBitstreamBufferFn>,
        /// `NvEncEncodePicture`.
        pub nvEncEncodePicture: Option<EncodePictureFn>,
        /// `NvEncLockBitstream`.
        pub nvEncLockBitstream: Option<LockBitstreamFn>,
        /// `NvEncUnlockBitstream`.
        pub nvEncUnlockBitstream: Option<UnlockBitstreamFn>,
        /// `NvEncLockInputBuffer`.
        pub nvEncLockInputBuffer: Option<LockInputBufferFn>,
        /// `NvEncUnlockInputBuffer`.
        pub nvEncUnlockInputBuffer: Option<UnlockInputBufferFn>,
        /// `NvEncGetEncodeStats` (unused).
        pub nvEncGetEncodeStats: *mut c_void,
        /// `NvEncGetSequenceParams` (unused).
        pub nvEncGetSequenceParams: *mut c_void,
        /// `NvEncRegisterAsyncEvent` (unused).
        pub nvEncRegisterAsyncEvent: *mut c_void,
        /// `NvEncUnregisterAsyncEvent` (unused).
        pub nvEncUnregisterAsyncEvent: *mut c_void,
        /// `NvEncMapInputResource`.
        pub nvEncMapInputResource: Option<MapInputResourceFn>,
        /// `NvEncUnmapInputResource`.
        pub nvEncUnmapInputResource: Option<UnmapInputResourceFn>,
        /// `NvEncDestroyEncoder`.
        pub nvEncDestroyEncoder: Option<DestroyEncoderFn>,
        /// `NvEncInvalidateRefFrames` (unused).
        pub nvEncInvalidateRefFrames: *mut c_void,
        /// `NvEncOpenEncodeSessionEx`.
        pub nvEncOpenEncodeSessionEx: Option<OpenEncodeSessionExFn>,
        /// `NvEncRegisterResource`.
        pub nvEncRegisterResource: Option<RegisterResourceFn>,
        /// `NvEncUnregisterResource`.
        pub nvEncUnregisterResource: Option<UnregisterResourceFn>,
        /// `NvEncReconfigureEncoder` (unused).
        pub nvEncReconfigureEncoder: *mut c_void,
        /// Reserved slot.
        pub reserved1: *mut c_void,
        /// `NvEncCreateMVBuffer` (unused).
        pub nvEncCreateMVBuffer: *mut c_void,
        /// `NvEncDestroyMVBuffer` (unused).
        pub nvEncDestroyMVBuffer: *mut c_void,
        /// `NvEncRunMotionEstimationOnly` (unused).
        pub nvEncRunMotionEstimationOnly: *mut c_void,
        /// `NvEncGetLastErrorString`.
        pub nvEncGetLastErrorString: Option<GetLastErrorStringFn>,
        /// `NvEncSetIOCudaStreams`.
        pub nvEncSetIOCudaStreams: Option<SetIoCudaStreamsFn>,
        /// `NvEncGetEncodePresetConfigEx`.
        pub nvEncGetEncodePresetConfigEx: Option<GetEncodePresetConfigExFn>,
        /// `NvEncGetSequenceParamEx` (unused).
        pub nvEncGetSequenceParamEx: *mut c_void,
        /// `NvEncRestoreEncoderState` (unused).
        pub nvEncRestoreEncoderState: *mut c_void,
        /// `NvEncLookaheadPicture` (unused).
        pub nvEncLookaheadPicture: *mut c_void,
        /// Reserved pointer padding to the header size.
        pub reserved2: [*mut c_void; 275],
    }

    zeroed_default!(
        NV_ENC_CAPS_PARAM,
        NV_ENC_QP,
        NV_ENC_RC_PARAMS,
        NV_ENC_CLOCK_TIMESTAMP_SET,
        NV_ENC_TIME_CODE,
        NV_ENC_CONFIG_H264_VUI_PARAMETERS,
        NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE,
        NVENC_EXTERNAL_ME_HINT,
        NVENC_EXTERNAL_ME_SB_HINT,
        NV_ENC_SEI_PAYLOAD,
        NV_ENC_PIC_PARAMS_MVC,
        NV_ENC_CONFIG_H264,
        NV_ENC_CONFIG_HEVC,
        NV_ENC_FILM_GRAIN_PARAMS_AV1,
        NV_ENC_CONFIG_AV1,
        NV_ENC_CONFIG_H264_MEONLY,
        NV_ENC_CONFIG_HEVC_MEONLY,
        NV_ENC_CONFIG,
        NV_ENC_INITIALIZE_PARAMS,
        NV_ENC_PRESET_CONFIG,
        NV_ENC_PIC_PARAMS_H264,
        NV_ENC_PIC_PARAMS_HEVC,
        NV_ENC_PIC_PARAMS_AV1,
        NV_ENC_LOCK_INPUT_BUFFER,
        NV_ENC_MAP_INPUT_RESOURCE,
        NV_ENC_FENCE_POINT_D3D12,
        NV_ENC_REGISTER_RESOURCE,
        NV_ENC_CREATE_INPUT_BUFFER,
        NV_ENC_CREATE_BITSTREAM_BUFFER,
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
        NV_ENCODE_API_FUNCTION_LIST
    );

    // `NV_ENC_PIC_PARAMS` and `NV_ENC_LOCK_BITSTREAM` carry
    // `pictureStruct: NV_ENC_PIC_STRUCT`, whose header discriminants start
    // at 1, so they must not join `zeroed_default!` (a zero bit pattern
    // would be an invalid enum value). Their defaults are built with
    // `MaybeUninit` so no invalid discriminant is ever materialised.
    macro_rules! pic_struct_default {
        ($t:ty) => {
            impl Default for $t {
                #[allow(
                    unsafe_code,
                    reason = "zero-initialising a C ABI struct and writing the valid FRAME pictureStruct before assume_init"
                )]
                fn default() -> Self {
                    let mut uninit = std::mem::MaybeUninit::<Self>::zeroed();
                    // SAFETY: `pictureStruct` is a plain field of the
                    // zero-initialised storage; FRAME is a valid header
                    // discriminant and every other field is zero-valid.
                    unsafe {
                        std::ptr::addr_of_mut!((*uninit.as_mut_ptr()).pictureStruct)
                            .write(NV_ENC_PIC_STRUCT::NV_ENC_PIC_STRUCT_FRAME);
                        uninit.assume_init()
                    }
                }
            }
        };
    }
    pic_struct_default!(NV_ENC_PIC_PARAMS);
    pic_struct_default!(NV_ENC_LOCK_BITSTREAM);

    // Strict ABI size pins (SDK 12.1 header sizes on 64-bit targets).
    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<GUID>() == 16);
        assert!(std::mem::size_of::<NV_ENC_CAPS_PARAM>() == 256);
        assert!(std::mem::size_of::<NV_ENC_QP>() == 12);
        assert!(std::mem::size_of::<NV_ENC_RC_PARAMS>() == 128);
        assert!(std::mem::size_of::<NV_ENC_CLOCK_TIMESTAMP_SET>() == 8);
        assert!(std::mem::size_of::<NV_ENC_TIME_CODE>() == 28);
        assert!(std::mem::size_of::<NV_ENC_CONFIG_H264_VUI_PARAMETERS>() == 112);
        assert!(std::mem::size_of::<NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE>() == 16);
        assert!(std::mem::size_of::<NVENC_EXTERNAL_ME_SB_HINT>() == 6);
        assert!(std::mem::align_of::<NVENC_EXTERNAL_ME_SB_HINT>() == 2);
        assert!(std::mem::size_of::<NV_ENC_SEI_PAYLOAD>() == 16);
        assert!(std::mem::size_of::<NV_ENC_PIC_PARAMS_MVC>() == 128);
        assert!(std::mem::size_of::<NV_ENC_PIC_PARAMS_H264_EXT>() == 128);
        assert!(std::mem::size_of::<NV_ENC_CONFIG_H264>() == 1792);
        assert!(std::mem::size_of::<NV_ENC_CONFIG_HEVC>() == 1560);
        assert!(std::mem::size_of::<NV_ENC_FILM_GRAIN_PARAMS_AV1>() == 156);
        assert!(std::mem::size_of::<NV_ENC_CONFIG_AV1>() == 1552);
        assert!(std::mem::size_of::<NV_ENC_CONFIG_H264_MEONLY>() == 1536);
        assert!(std::mem::size_of::<NV_ENC_CONFIG_HEVC_MEONLY>() == 1536);
        assert!(std::mem::size_of::<NV_ENC_CODEC_CONFIG>() == 1792);
        assert!(std::mem::size_of::<NV_ENC_CONFIG>() == 3584);
        assert!(std::mem::size_of::<NV_ENC_INITIALIZE_PARAMS>() == 1808);
        assert!(std::mem::size_of::<NV_ENC_PRESET_CONFIG>() == 5128);
        assert!(std::mem::size_of::<NV_ENC_PIC_PARAMS_H264>() == 1536);
        assert!(std::mem::size_of::<NV_ENC_PIC_PARAMS_HEVC>() == 1536);
        assert!(std::mem::size_of::<NV_ENC_PIC_PARAMS_AV1>() == 1552);
        assert!(std::mem::size_of::<NV_ENC_CODEC_PIC_PARAMS>() == 1552);
        assert!(std::mem::size_of::<NV_ENC_PIC_PARAMS>() == 3360);
        assert!(std::mem::size_of::<NV_ENC_LOCK_BITSTREAM>() == 1552);
        assert!(std::mem::size_of::<NV_ENC_LOCK_INPUT_BUFFER>() == 1544);
        assert!(std::mem::size_of::<NV_ENC_MAP_INPUT_RESOURCE>() == 1544);
        assert!(std::mem::size_of::<NV_ENC_FENCE_POINT_D3D12>() == 64);
        assert!(std::mem::size_of::<NV_ENC_REGISTER_RESOURCE>() == 1536);
        assert!(std::mem::size_of::<NV_ENC_CREATE_INPUT_BUFFER>() == 776);
        assert!(std::mem::size_of::<NV_ENC_CREATE_BITSTREAM_BUFFER>() == 776);
        assert!(std::mem::size_of::<NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS>() == 1552);
        assert!(std::mem::size_of::<NV_ENCODE_API_FUNCTION_LIST>() == 2552);
        assert!(std::mem::size_of::<NVENCSTATUS>() == 4);
        assert!(std::mem::size_of::<NV_ENC_BUFFER_FORMAT>() == 4);
        assert!(std::mem::size_of::<NV_ENC_BFRAME_REF_MODE>() == 4);
        assert!(std::mem::size_of::<NV_ENC_CAPS>() == 4);
    };
}

/// A live NVENC encoder handle from `NvEncOpenEncodeSessionEx`.
///
/// The CUDA context passed to [`Encoder::initialize_with_cuda_context`] is
/// borrowed, not owned: the caller must keep it alive until the encoder
/// (and every session/buffer borrowing it) is dropped.
pub(crate) struct Encoder {
    ptr: *mut c_void,
    api: &'static EncodeAPI,
}

// SAFETY: the driver handle is only ever used through the owning `Encoder`
// (exclusive `&mut`/move semantics); NVENC sessions are not shared between
// threads concurrently, and ownership transfer is what the overlapped HEIC
// executor relies on.
#[allow(
    unsafe_code,
    reason = "the raw NVENC handle is Send when ownership is exclusive, matching the previous crate's Buffer"
)]
unsafe impl Send for Encoder {}

impl Encoder {
    /// Opens an encoder session on a raw CUDA context handle.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] when `libnvidia-encode` cannot be loaded,
    /// the driver is older than SDK 12.1, or the session open fails.
    #[allow(
        unsafe_code,
        reason = "calling NvEncOpenEncodeSessionEx/NvEncDestroyEncoder with a versioned params struct"
    )]
    pub(crate) fn initialize_with_cuda_context(
        cuda_context: CUcontext,
    ) -> Result<Self, EncodeError> {
        let api = encode_api()
            .map_err(|message| EncodeError::new(NVENCSTATUS::NV_ENC_ERR_GENERIC, Some(message)))?;
        let mut encoder = std::ptr::null_mut();
        let mut session_params = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
            version: nvenc::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
            deviceType: nvenc::NV_ENC_DEVICE_TYPE::NV_ENC_DEVICE_TYPE_CUDA,
            apiVersion: nvenc::NVENCAPI_VERSION,
            device: cuda_context,
            ..Default::default()
        };
        // SAFETY: `session_params` is fully initialised and `encoder` is a
        // live out-parameter; the caller keeps `cuda_context` alive.
        let status =
            unsafe { (api.open_encode_session_ex)(&raw mut session_params, &raw mut encoder) };
        if status != NVENCSTATUS::NV_ENC_SUCCESS {
            if !encoder.is_null() {
                // SAFETY: NVENC requires destroying a failed handle if non-null.
                let _destroy_status = unsafe { (api.destroy_encoder)(encoder) };
            }
            // No string fetch: the handle never became a usable session.
            return encode_check(api, std::ptr::null_mut(), status)
                .map(|()| Self { ptr: encoder, api });
        }
        if encoder.is_null() {
            return Err(EncodeError::new(
                NVENCSTATUS::NV_ENC_ERR_INVALID_PTR,
                Some("NvEncOpenEncodeSessionEx reported success with a null encoder".to_owned()),
            ));
        }
        Ok(Self { ptr: encoder, api })
    }

    /// Queries the supported encode codec GUIDs.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] on a failed query or an implausible count.
    #[allow(
        unsafe_code,
        reason = "calling NvEncGetEncodeGUIDCount/NvEncGetEncodeGUIDs with a live encoder handle"
    )]
    pub(crate) fn get_encode_guids(&self) -> Result<Vec<GUID>, EncodeError> {
        let mut count = 0_u32;
        // SAFETY: `self.ptr` is a live encoder and `count` is a live word.
        let status = unsafe { (self.api.get_encode_guid_count)(self.ptr, &raw mut count) };
        encode_check(self.api, self.ptr, status)?;
        let cap = guid_cap(count)?;
        let mut guids: Vec<GUID> = Vec::new();
        guids
            .try_reserve_exact(cap)
            .map_err(|_| EncodeError::new(NVENCSTATUS::NV_ENC_ERR_OUT_OF_MEMORY, None))?;
        guids.resize(cap, GUID::default());
        let mut actual = 0_u32;
        // SAFETY: `guids` has room for `count` GUIDs for the call duration.
        let status = unsafe {
            (self.api.get_encode_guids)(self.ptr, guids.as_mut_ptr(), count, &raw mut actual)
        };
        encode_check(self.api, self.ptr, status)?;
        guids.truncate(usize::try_from(actual).unwrap_or(0));
        Ok(guids)
    }

    /// Queries the supported input buffer formats for a codec GUID.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] on a failed query or an implausible count.
    #[allow(
        unsafe_code,
        reason = "calling NvEncGetInputFormatCount/NvEncGetInputFormats with a live encoder handle"
    )]
    pub(crate) fn get_supported_input_formats(
        &self,
        encode_guid: GUID,
    ) -> Result<Vec<NV_ENC_BUFFER_FORMAT>, EncodeError> {
        let mut count = 0_u32;
        // SAFETY: `self.ptr` is a live encoder and `count` is a live word.
        let status =
            unsafe { (self.api.get_input_format_count)(self.ptr, encode_guid, &raw mut count) };
        encode_check(self.api, self.ptr, status)?;
        let cap = guid_cap(count)?;
        let mut formats: Vec<NV_ENC_BUFFER_FORMAT> = Vec::new();
        formats
            .try_reserve_exact(cap)
            .map_err(|_| EncodeError::new(NVENCSTATUS::NV_ENC_ERR_OUT_OF_MEMORY, None))?;
        formats.resize(cap, NV_ENC_BUFFER_FORMAT::NV_ENC_BUFFER_FORMAT_UNDEFINED);
        let mut actual = 0_u32;
        // SAFETY: `formats` has room for `count` entries for the call.
        let status = unsafe {
            (self.api.get_input_formats)(
                self.ptr,
                encode_guid,
                formats.as_mut_ptr(),
                count,
                &raw mut actual,
            )
        };
        encode_check(self.api, self.ptr, status)?;
        formats.truncate(usize::try_from(actual).unwrap_or(0));
        Ok(formats)
    }

    /// Queries the preset configuration for a codec/preset/tuning triple.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] when the driver rejects the query.
    #[allow(
        unsafe_code,
        reason = "calling NvEncGetEncodePresetConfigEx with a versioned preset-config struct"
    )]
    pub(crate) fn get_preset_config(
        &self,
        encode_guid: GUID,
        preset_guid: GUID,
        tuning_info: NV_ENC_TUNING_INFO,
    ) -> Result<NV_ENC_PRESET_CONFIG, EncodeError> {
        let mut preset_config = NV_ENC_PRESET_CONFIG {
            version: nvenc::NV_ENC_PRESET_CONFIG_VER,
            presetCfg: NV_ENC_CONFIG {
                version: nvenc::NV_ENC_CONFIG_VER,
                ..Default::default()
            },
            ..Default::default()
        };
        // SAFETY: `preset_config` is fully initialised for the call.
        let status = unsafe {
            (self.api.get_encode_preset_config_ex)(
                self.ptr,
                encode_guid,
                preset_guid,
                tuning_info,
                &raw mut preset_config,
            )
        };
        encode_check(self.api, self.ptr, status)?;
        Ok(preset_config)
    }

    /// Initialises the encoder session described by `init_params`.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] when the driver rejects the parameters.
    #[allow(
        unsafe_code,
        reason = "calling NvEncInitializeEncoder with the caller's versioned init struct"
    )]
    pub(crate) fn start_session(
        self,
        buffer_format: NV_ENC_BUFFER_FORMAT,
        mut init_params: EncoderInitParams<'_>,
    ) -> Result<Session, EncodeError> {
        let width = init_params.param.encodeWidth;
        let height = init_params.param.encodeHeight;
        let encode_guid = init_params.param.encodeGUID;
        // SAFETY: `init_params.param` is fully initialised and outlives the call.
        let status = unsafe { (self.api.initialize_encoder)(self.ptr, &raw mut init_params.param) };
        encode_check(self.api, self.ptr, status)?;
        Ok(Session {
            encoder: self,
            width,
            height,
            buffer_format,
            encode_guid,
        })
    }
}

impl Drop for Encoder {
    #[allow(
        unsafe_code,
        reason = "calling NvEncDestroyEncoder on drop; a failed destroy cannot be propagated and must not panic"
    )]
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: every session/buffer borrowing this encoder drops
            // before it, so no live references remain.
            let _status = unsafe { (self.api.destroy_encoder)(self.ptr) };
        }
    }
}

/// Bounds a driver-reported GUID/format count before allocating for it.
fn guid_cap(count: u32) -> Result<usize, EncodeError> {
    let cap = usize::try_from(count).unwrap_or(usize::MAX);
    // Real drivers report a handful of GUIDs/formats; anything remotely
    // near this bound means a corrupt handle, not a big GPU.
    if cap > 4096 {
        return Err(EncodeError::new(
            NVENCSTATUS::NV_ENC_ERR_INVALID_PARAM,
            Some(format!("NVENC reported an implausible count of {count}")),
        ));
    }
    Ok(cap)
}

/// Builder wrapper for [`NV_ENC_INITIALIZE_PARAMS`].
pub(crate) struct EncoderInitParams<'a> {
    param: NV_ENC_INITIALIZE_PARAMS,
    _marker: PhantomData<&'a mut NV_ENC_CONFIG>,
}

impl<'a> EncoderInitParams<'a> {
    /// Creates init params for a codec GUID and frame size.
    #[must_use]
    pub(crate) fn new(encode_guid: GUID, width: u32, height: u32) -> Self {
        Self {
            param: NV_ENC_INITIALIZE_PARAMS {
                version: nvenc::NV_ENC_INITIALIZE_PARAMS_VER,
                encodeGUID: encode_guid,
                encodeWidth: width,
                encodeHeight: height,
                ..Default::default()
            },
            _marker: PhantomData,
        }
    }

    /// Sets the preset GUID.
    pub(crate) fn preset_guid(&mut self, preset_guid: GUID) -> &mut Self {
        self.param.presetGUID = preset_guid;
        self
    }

    /// Sets the tuning info.
    pub(crate) fn tuning_info(&mut self, tuning_info: NV_ENC_TUNING_INFO) -> &mut Self {
        self.param.tuningInfo = tuning_info;
        self
    }

    /// Sets the display aspect ratio.
    pub(crate) fn display_aspect_ratio(&mut self, width: u32, height: u32) -> &mut Self {
        self.param.darWidth = width;
        self.param.darHeight = height;
        self
    }

    /// Sets the frame rate as a `numerator/denominator` fraction.
    pub(crate) fn framerate(&mut self, numerator: u32, denominator: u32) -> &mut Self {
        self.param.frameRateNum = numerator;
        self.param.frameRateDen = denominator;
        self
    }

    /// Sets the codec configuration the driver should use instead of the
    /// bare preset defaults. The config must outlive `start_session`.
    pub(crate) fn encode_config(&mut self, encode_config: &'a mut NV_ENC_CONFIG) -> &mut Self {
        self.param.encodeConfig = encode_config;
        self
    }
}

/// Optional per-picture parameters for [`Session::encode_picture`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) struct EncodePictureParams {
    /// Opaque timestamp echoed on the locked output.
    pub input_timestamp: u64,
    /// Picture type (driver-decided when picture-type decision is on).
    pub picture_type: nvenc::NV_ENC_PIC_TYPE,
}

impl Default for EncodePictureParams {
    fn default() -> Self {
        Self {
            input_timestamp: 0,
            picture_type: nvenc::NV_ENC_PIC_TYPE::NV_ENC_PIC_TYPE_UNKNOWN,
        }
    }
}

/// An initialised NVENC encoding session. Dropping it submits a
/// best-effort EOS flush; unlike the previous crate it never panics when
/// that flush is refused.
pub(crate) struct Session {
    encoder: Encoder,
    width: u32,
    height: u32,
    buffer_format: NV_ENC_BUFFER_FORMAT,
    #[allow(
        dead_code,
        reason = "retained so the session's codec GUID stays inspectable beside the raw video path"
    )]
    encode_guid: GUID,
}

impl Session {
    /// Allocates an API-owned input buffer for the session format.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] when allocation fails.
    #[allow(
        unsafe_code,
        reason = "calling NvEncCreateInputBuffer with a versioned params struct"
    )]
    pub(crate) fn create_input_buffer(&self) -> Result<Buffer<'_>, EncodeError> {
        let mut params = NV_ENC_CREATE_INPUT_BUFFER {
            version: nvenc::NV_ENC_CREATE_INPUT_BUFFER_VER,
            width: self.width,
            height: self.height,
            bufferFmt: self.buffer_format,
            inputBuffer: std::ptr::null_mut(),
            ..Default::default()
        };
        // SAFETY: `params` is fully initialised for the call.
        let status =
            unsafe { (self.encoder.api.create_input_buffer)(self.encoder.ptr, &raw mut params) };
        encode_check(self.encoder.api, self.encoder.ptr, status)?;
        if params.inputBuffer.is_null() {
            return Err(EncodeError::new(
                NVENCSTATUS::NV_ENC_ERR_INVALID_PTR,
                Some("NvEncCreateInputBuffer reported success with a null buffer".to_owned()),
            ));
        }
        Ok(Buffer {
            ptr: params.inputBuffer,
            locked: std::cell::Cell::new(false),
            // The real pitch is only known after the first lock; see
            // `Buffer::lock`, which refreshes it from the driver.
            pitch: self.width,
            encoder: &self.encoder,
        })
    }

    /// Allocates an API-owned output bitstream buffer.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] when allocation fails.
    #[allow(
        unsafe_code,
        reason = "calling NvEncCreateBitstreamBuffer with a versioned params struct"
    )]
    pub(crate) fn create_output_bitstream(&self) -> Result<Bitstream<'_>, EncodeError> {
        let mut params = NV_ENC_CREATE_BITSTREAM_BUFFER {
            version: nvenc::NV_ENC_CREATE_BITSTREAM_BUFFER_VER,
            bitstreamBuffer: std::ptr::null_mut(),
            ..Default::default()
        };
        // SAFETY: `params` is fully initialised for the call.
        let status = unsafe {
            (self.encoder.api.create_bitstream_buffer)(self.encoder.ptr, &raw mut params)
        };
        encode_check(self.encoder.api, self.encoder.ptr, status)?;
        if params.bitstreamBuffer.is_null() {
            return Err(EncodeError::new(
                NVENCSTATUS::NV_ENC_ERR_INVALID_PTR,
                Some("NvEncCreateBitstreamBuffer reported success with a null buffer".to_owned()),
            ));
        }
        Ok(Bitstream {
            ptr: params.bitstreamBuffer,
            locked: std::cell::Cell::new(false),
            encoder: &self.encoder,
        })
    }

    /// Submits one picture for encoding.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] on a failed submission. `NV_ENC_ERR_NEED_MORE_INPUT`
    /// and `NV_ENC_ERR_ENCODER_BUSY` are reported as errors too; the HEIC
    /// caller uses single-frame sessions where neither is expected.
    #[allow(
        unsafe_code,
        reason = "calling NvEncEncodePicture with a fully initialised pic-params struct"
    )]
    pub(crate) fn encode_picture(
        &self,
        input_buffer: &mut Buffer<'_>,
        output_bitstream: &mut Bitstream<'_>,
        params: EncodePictureParams,
    ) -> Result<(), EncodeError> {
        let mut pic_params = NV_ENC_PIC_PARAMS {
            version: nvenc::NV_ENC_PIC_PARAMS_VER,
            inputWidth: self.width,
            inputHeight: self.height,
            inputPitch: input_buffer.pitch,
            inputBuffer: input_buffer.ptr,
            outputBitstream: output_bitstream.ptr,
            bufferFmt: self.buffer_format,
            pictureStruct: nvenc::NV_ENC_PIC_STRUCT::NV_ENC_PIC_STRUCT_FRAME,
            inputTimeStamp: params.input_timestamp,
            pictureType: params.picture_type,
            ..Default::default()
        };
        // SAFETY: `pic_params` is fully initialised; both buffers outlive the call.
        let status =
            unsafe { (self.encoder.api.encode_picture)(self.encoder.ptr, &raw mut pic_params) };
        encode_check(self.encoder.api, self.encoder.ptr, status)
    }
}

impl Drop for Session {
    #[allow(
        unsafe_code,
        reason = "best-effort EOS submission on drop; a refused flush is ignored instead of panicking"
    )]
    fn drop(&mut self) {
        let mut eos = NV_ENC_PIC_PARAMS {
            version: nvenc::NV_ENC_PIC_PARAMS_VER,
            encodePicFlags: nvenc::NV_ENC_PIC_FLAGS::NV_ENC_PIC_FLAG_EOS as u32,
            ..Default::default()
        };
        // SAFETY: `eos` is a fully initialised EOS pic-params struct on a
        // live encoder. `ENCODER_BUSY` is retried briefly (mirroring the
        // raw path's `flush_eos`); any other status is deliberately
        // ignored because `Drop` has no error channel and must not panic.
        for _ in 0..1000 {
            let status =
                unsafe { (self.encoder.api.encode_picture)(self.encoder.ptr, &raw mut eos) };
            match status {
                NVENCSTATUS::NV_ENC_SUCCESS => break,
                NVENCSTATUS::NV_ENC_ERR_ENCODER_BUSY => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                _other => break,
            }
        }
    }
}

/// An API-allocated NVENC input buffer. Destroyed on drop.
pub(crate) struct Buffer<'a> {
    ptr: *mut c_void,
    pitch: u32,
    /// Set between a successful lock and a successful unlock; a buffer
    /// the driver still considers locked must never be destroyed.
    locked: std::cell::Cell<bool>,
    encoder: &'a Encoder,
}

impl Buffer<'_> {
    /// The most recently locked row pitch in bytes.
    #[must_use]
    pub(crate) fn pitch(&self) -> u32 {
        self.pitch
    }

    /// Blocking-lock the buffer for writing.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] when the lock fails.
    #[allow(
        unsafe_code,
        reason = "calling NvEncLockInputBuffer with a versioned lock struct"
    )]
    pub(crate) fn lock(&mut self) -> Result<BufferLock<'_, '_>, EncodeError> {
        let mut params = NV_ENC_LOCK_INPUT_BUFFER {
            version: nvenc::NV_ENC_LOCK_INPUT_BUFFER_VER,
            inputBuffer: self.ptr,
            ..Default::default()
        };
        // SAFETY: `params` is fully initialised for the call.
        let status =
            unsafe { (self.encoder.api.lock_input_buffer)(self.encoder.ptr, &raw mut params) };
        encode_check(self.encoder.api, self.encoder.ptr, status)?;
        if params.bufferDataPtr.is_null() || params.pitch == 0 {
            // Unlock before failing so the buffer is not left locked.
            let unlock_status =
                unsafe { (self.encoder.api.unlock_input_buffer)(self.encoder.ptr, self.ptr) };
            self.locked
                .set(unlock_status != NVENCSTATUS::NV_ENC_SUCCESS);
            return Err(EncodeError::new(
                NVENCSTATUS::NV_ENC_ERR_INVALID_PTR,
                Some("NVENC locked an input buffer behind a null pointer or zero pitch".to_owned()),
            ));
        }
        self.pitch = params.pitch;
        self.locked.set(true);
        Ok(BufferLock {
            buffer: self,
            data_ptr: params.bufferDataPtr,
        })
    }
}

impl Drop for Buffer<'_> {
    #[allow(
        unsafe_code,
        reason = "calling NvEncDestroyInputBuffer on drop; failures cannot propagate and must not panic"
    )]
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if self.locked.get() {
                // SAFETY: retry the unlock while the encoder is alive. If
                // the driver keeps refusing, leak this buffer rather than
                // destroy one it may still consider locked.
                let status =
                    unsafe { (self.encoder.api.unlock_input_buffer)(self.encoder.ptr, self.ptr) };
                if status != NVENCSTATUS::NV_ENC_SUCCESS {
                    return;
                }
                self.locked.set(false);
            }
            // SAFETY: locks borrow this buffer and drop first, and the
            // buffer is unlocked by now.
            let _status =
                unsafe { (self.encoder.api.destroy_input_buffer)(self.encoder.ptr, self.ptr) };
        }
    }
}

/// RAII lock on a [`Buffer`]; unlocks on drop.
pub(crate) struct BufferLock<'a, 'b> {
    buffer: &'a Buffer<'b>,
    data_ptr: *mut c_void,
}

impl BufferLock<'_, '_> {
    /// Copies `data` into the locked buffer.
    ///
    /// # Safety
    ///
    /// `data` must fit the locked buffer (`pitch * height` bytes for the
    /// session geometry); the caller checks the length.
    #[allow(
        unsafe_code,
        reason = "copying into the driver-locked buffer pointer under the caller's checked-length contract"
    )]
    pub(crate) unsafe fn write(&mut self, data: &[u8]) {
        // SAFETY: the caller guarantees `data.len()` fits the locked buffer.
        unsafe {
            data.as_ptr()
                .copy_to(self.data_ptr.cast::<u8>(), data.len());
        }
    }
}

impl Drop for BufferLock<'_, '_> {
    #[allow(
        unsafe_code,
        reason = "calling NvEncUnlockInputBuffer on drop; failures cannot propagate and must not panic"
    )]
    fn drop(&mut self) {
        // SAFETY: the lock came from a successful `NvEncLockInputBuffer`.
        let status = unsafe {
            (self.buffer.encoder.api.unlock_input_buffer)(self.buffer.encoder.ptr, self.buffer.ptr)
        };
        if status == NVENCSTATUS::NV_ENC_SUCCESS {
            self.buffer.locked.set(false);
        }
    }
}

/// An API-allocated NVENC output bitstream buffer. Destroyed on drop.
pub(crate) struct Bitstream<'a> {
    ptr: *mut c_void,
    /// Set between a successful lock and a successful unlock; a bitstream
    /// the driver still considers locked must never be destroyed.
    locked: std::cell::Cell<bool>,
    encoder: &'a Encoder,
}

impl Bitstream<'_> {
    /// Blocking-lock the bitstream for reading.
    ///
    /// # Errors
    ///
    /// Returns [`EncodeError`] when the lock fails or the driver reports
    /// bytes behind a null pointer.
    #[allow(
        unsafe_code,
        reason = "calling NvEncLockBitstream and borrowing the locked bytes for the guard lifetime"
    )]
    pub(crate) fn lock(&mut self) -> Result<BitstreamLock<'_, '_>, EncodeError> {
        let mut params = NV_ENC_LOCK_BITSTREAM {
            version: nvenc::NV_ENC_LOCK_BITSTREAM_VER,
            outputBitstream: self.ptr,
            ..Default::default()
        };
        // SAFETY: `params` is fully initialised for the call.
        let status =
            unsafe { (self.encoder.api.lock_bitstream)(self.encoder.ptr, &raw mut params) };
        encode_check(self.encoder.api, self.encoder.ptr, status)?;
        self.locked.set(true);
        let size = usize::try_from(params.bitstreamSizeInBytes).unwrap_or(0);
        let data_ptr = params.bitstreamBufferPtr.cast::<u8>();
        if size > 0 && data_ptr.is_null() {
            // Unlock before failing so the buffer is not left locked.
            let unlock_status =
                unsafe { (self.encoder.api.unlock_bitstream)(self.encoder.ptr, self.ptr) };
            self.locked
                .set(unlock_status != NVENCSTATUS::NV_ENC_SUCCESS);
            return Err(EncodeError::new(
                NVENCSTATUS::NV_ENC_ERR_INVALID_PTR,
                Some("NVENC locked a non-empty bitstream behind a null pointer".to_owned()),
            ));
        }
        // SAFETY: a successful lock guarantees `size` readable bytes at
        // `data_ptr` until unlock; the empty case avoids a null slice.
        let data: &[u8] = if size == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(data_ptr, size) }
        };
        Ok(BitstreamLock {
            bitstream: self,
            data,
        })
    }
}

impl Drop for Bitstream<'_> {
    #[allow(
        unsafe_code,
        reason = "calling NvEncDestroyBitstreamBuffer on drop; failures cannot propagate and must not panic"
    )]
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if self.locked.get() {
                // SAFETY: retry the unlock while the encoder is alive. If
                // the driver keeps refusing, leak this bitstream rather
                // than destroy one it may still consider locked.
                let status =
                    unsafe { (self.encoder.api.unlock_bitstream)(self.encoder.ptr, self.ptr) };
                if status != NVENCSTATUS::NV_ENC_SUCCESS {
                    return;
                }
                self.locked.set(false);
            }
            // SAFETY: locks borrow this bitstream and drop first, and the
            // bitstream is unlocked by now.
            let _status =
                unsafe { (self.encoder.api.destroy_bitstream_buffer)(self.encoder.ptr, self.ptr) };
        }
    }
}

/// RAII lock on a [`Bitstream`]; unlocks on drop.
pub(crate) struct BitstreamLock<'a, 'b> {
    bitstream: &'a Bitstream<'b>,
    data: &'a [u8],
}

impl BitstreamLock<'_, '_> {
    /// The encoded bytes of the locked picture.
    #[must_use]
    pub(crate) fn data(&self) -> &[u8] {
        self.data
    }
}

impl Drop for BitstreamLock<'_, '_> {
    #[allow(
        unsafe_code,
        reason = "calling NvEncUnlockBitstream on drop; failures cannot propagate and must not panic"
    )]
    fn drop(&mut self) {
        // SAFETY: the lock came from a successful `NvEncLockBitstream`.
        let status = unsafe {
            (self.bitstream.encoder.api.unlock_bitstream)(
                self.bitstream.encoder.ptr,
                self.bitstream.ptr,
            )
        };
        if status == NVENCSTATUS::NV_ENC_SUCCESS {
            self.bitstream.locked.set(false);
        }
    }
}

/// NVDEC `cuviddec.h` decoder types.
#[allow(
    dead_code,
    non_snake_case,
    non_camel_case_types,
    clippy::enum_variant_names,
    clippy::upper_case_acronyms,
    reason = "C ABI names/layouts: reserved fields and enum values exist to match the driver structs exactly, including ones fastconv never reads"
)]
pub(crate) mod cuviddec {
    macro_rules! zeroed_default {
        ($($t:ty),+ $(,)?) => {$(
            impl Default for $t {
                #[allow(
                    unsafe_code,
                    reason = "zero-initialising a C ABI struct before the driver fills it (bindgen-style)"
                )]
                fn default() -> Self {
                    // SAFETY: every field is a plain scalar, array, pointer or
                    // repr(u32) enum whose zero pattern the driver treats as
                    // the header default; no field is read before the driver
                    // or the caller writes it.
                    unsafe { std::mem::zeroed() }
                }
            }
        )+};
    }

    use std::ffi::{c_int, c_uchar, c_uint, c_ulong, c_ulonglong, c_ushort, c_void};

    use super::CUstream;

    /// `CUvideodecoder` decoder handle.
    pub(crate) type CUvideodecoder = *mut c_void;
    /// `CUvideoctxlock` context-lock handle.
    pub(crate) type CUvideoctxlock = *mut c_void;

    /// `cudaVideoCodec` codec identifiers.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum cudaVideoCodec {
        /// MPEG-1.
        #[default]
        cudaVideoCodec_MPEG1 = 0,
        /// MPEG-2.
        cudaVideoCodec_MPEG2 = 1,
        /// MPEG-4.
        cudaVideoCodec_MPEG4 = 2,
        /// VC-1.
        cudaVideoCodec_VC1 = 3,
        /// H.264.
        cudaVideoCodec_H264 = 4,
        /// JPEG.
        cudaVideoCodec_JPEG = 5,
        /// H.264 SVC.
        cudaVideoCodec_H264_SVC = 6,
        /// H.264 MVC.
        cudaVideoCodec_H264_MVC = 7,
        /// HEVC.
        cudaVideoCodec_HEVC = 8,
        /// VP8.
        cudaVideoCodec_VP8 = 9,
        /// VP9.
        cudaVideoCodec_VP9 = 10,
        /// AV1.
        cudaVideoCodec_AV1 = 11,
        /// Codec count sentinel.
        cudaVideoCodec_NumCodecs = 12,
        /// `'IYUV'` raw format sentinel.
        cudaVideoCodec_YUV420 = 0x4959_5556,
        /// `'YV12'` raw format sentinel.
        cudaVideoCodec_YV12 = 0x5956_3132,
        /// `'NV12'` raw format sentinel.
        cudaVideoCodec_NV12 = 0x4E56_3132,
        /// `'YUYV'` raw format sentinel.
        cudaVideoCodec_YUYV = 0x5955_5956,
        /// `'UYVY'` raw format sentinel.
        cudaVideoCodec_UYVY = 0x5559_5659,
    }

    /// `cudaVideoSurfaceFormat` decoded surface formats.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum cudaVideoSurfaceFormat {
        /// 8-bit semi-planar NV12.
        #[default]
        cudaVideoSurfaceFormat_NV12 = 0,
        /// 16-bit semi-planar P016 (10/12-bit).
        cudaVideoSurfaceFormat_P016 = 1,
        /// Planar YUV444.
        cudaVideoSurfaceFormat_YUV444 = 2,
        /// 16-bit planar YUV444.
        cudaVideoSurfaceFormat_YUV444_16Bit = 3,
    }

    /// `cudaVideoDeinterlaceMode` deinterlace modes.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum cudaVideoDeinterlaceMode {
        /// Weave (fields woven, no filtering).
        #[default]
        cudaVideoDeinterlaceMode_Weave = 0,
        /// Bob (field repetition/interpolation).
        cudaVideoDeinterlaceMode_Bob = 1,
        /// Adaptive deinterlacing.
        cudaVideoDeinterlaceMode_Adaptive = 2,
    }

    /// `cudaVideoChromaFormat` chroma formats.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum cudaVideoChromaFormat {
        /// Monochrome.
        #[default]
        cudaVideoChromaFormat_Monochrome = 0,
        /// 4:2:0.
        cudaVideoChromaFormat_420 = 1,
        /// 4:2:2.
        cudaVideoChromaFormat_422 = 2,
        /// 4:4:4.
        cudaVideoChromaFormat_444 = 3,
    }

    /// `cudaVideoCreateFlags` decoder-creation flags.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq, Default)]
    pub(crate) enum cudaVideoCreateFlags {
        /// Default placement.
        #[default]
        cudaVideoCreate_Default = 0x00,
        /// Prefer CUDA placement.
        cudaVideoCreate_PreferCUDA = 0x01,
        /// Prefer DXVA placement.
        cudaVideoCreate_PreferDXVA = 0x02,
        /// Prefer CUVID placement.
        cudaVideoCreate_PreferCUVID = 0x04,
    }

    /// `CUVIDDECODECAPS` decoder capability query/output.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct CUVIDDECODECAPS {
        /// Codec type to query.
        pub eCodecType: cudaVideoCodec,
        /// Chroma format to query.
        pub eChromaFormat: cudaVideoChromaFormat,
        /// Bit depth minus 8 to query.
        pub nBitDepthMinus8: c_uint,
        /// Reserved words.
        pub reserved1: [c_uint; 3],
        /// Supported flag output.
        pub bIsSupported: c_uchar,
        /// Number of NVDEC engines output.
        pub nNumNVDECs: c_uchar,
        /// Output-format support bitmask output.
        pub nOutputFormatMask: c_ushort,
        /// Maximum width output.
        pub nMaxWidth: c_uint,
        /// Maximum height output.
        pub nMaxHeight: c_uint,
        /// Maximum macroblock count output.
        pub nMaxMBCount: c_uint,
        /// Minimum width output.
        pub nMinWidth: c_ushort,
        /// Minimum height output.
        pub nMinHeight: c_ushort,
        /// Histogram-support flag output.
        pub bIsHistogramSupported: c_uchar,
        /// Histogram counter bit depth output.
        pub nCounterBitDepth: c_uchar,
        /// Maximum histogram bins output.
        pub nMaxHistogramBins: c_ushort,
        /// Reserved padding to the header size.
        pub reserved3: [c_uint; 10],
    }

    /// Rectangle with `short` coordinates (`CUVIDDECODECREATEINFO` areas).
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct RectI16 {
        /// Left coordinate.
        pub left: i16,
        /// Top coordinate.
        pub top: i16,
        /// Right coordinate.
        pub right: i16,
        /// Bottom coordinate.
        pub bottom: i16,
    }

    /// `CUVIDDECODECREATEINFO` decoder creation parameters.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct CUVIDDECODECREATEINFO {
        /// Coded width in pixels.
        pub ulWidth: c_ulong,
        /// Coded height in pixels.
        pub ulHeight: c_ulong,
        /// Number of decode surfaces.
        pub ulNumDecodeSurfaces: c_ulong,
        /// Codec type.
        pub CodecType: cudaVideoCodec,
        /// Chroma format.
        pub ChromaFormat: cudaVideoChromaFormat,
        /// Creation flags (`cudaVideoCreateFlags` bits).
        pub ulCreationFlags: c_ulong,
        /// Bit depth minus 8.
        pub bitDepthMinus8: c_ulong,
        /// Intra-only decode flag.
        pub ulIntraDecodeOnly: c_ulong,
        /// Maximum width hint.
        pub ulMaxWidth: c_ulong,
        /// Maximum height hint.
        pub ulMaxHeight: c_ulong,
        /// Reserved word.
        pub Reserved1: c_ulong,
        /// Display (crop) area.
        pub display_area: RectI16,
        /// Output surface format.
        pub OutputFormat: cudaVideoSurfaceFormat,
        /// Deinterlace mode.
        pub DeinterlaceMode: cudaVideoDeinterlaceMode,
        /// Target width in pixels.
        pub ulTargetWidth: c_ulong,
        /// Target height in pixels.
        pub ulTargetHeight: c_ulong,
        /// Number of mapped output surfaces.
        pub ulNumOutputSurfaces: c_ulong,
        /// CUDA context lock.
        pub vidLock: CUvideoctxlock,
        /// Target rectangle in the output frame.
        pub target_rect: RectI16,
        /// Histogram-enable flag.
        pub enableHistogram: c_ulong,
        /// Reserved padding to the header size.
        pub Reserved2: [c_ulong; 4],
    }

    /// Codec-specific union of `CUVIDPICPARAMS`. Fastconv only forwards
    /// the enclosing struct from the parser callback to `cuvidDecodePicture`
    /// and never inspects codec-specific members, so the union is kept as
    /// its exact-size reserved storage.
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) union CUVIDPICPARAMSCodecSpecific {
        /// Reserved storage (1024 words in the header union).
        pub reserved: [c_uint; 1024],
    }

    impl Default for CUVIDPICPARAMSCodecSpecific {
        #[allow(
            unsafe_code,
            reason = "zero-initialising a C union whose reserved member is plain words"
        )]
        fn default() -> Self {
            // SAFETY: the all-zero bit pattern is plain words.
            unsafe { std::mem::zeroed() }
        }
    }

    /// `CUVIDPICPARAMS` picture parameters (parser-filled, decoder-read).
    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(crate) struct CUVIDPICPARAMS {
        /// Width in macroblocks.
        pub PicWidthInMbs: c_int,
        /// Frame height in macroblocks.
        pub FrameHeightInMbs: c_int,
        /// Current picture index.
        pub CurrPicIdx: c_int,
        /// Field-picture flag.
        pub field_pic_flag: c_int,
        /// Bottom-field flag.
        pub bottom_field_flag: c_int,
        /// Second-field flag.
        pub second_field: c_int,
        /// Bitstream data length in bytes.
        pub nBitstreamDataLen: c_uint,
        /// Bitstream data pointer.
        pub pBitstreamData: *const c_uchar,
        /// Slice count.
        pub nNumSlices: c_uint,
        /// Slice data offsets.
        pub pSliceDataOffsets: *const c_uint,
        /// Reference-picture flag.
        pub ref_pic_flag: c_int,
        /// Intra-picture flag.
        pub intra_pic_flag: c_int,
        /// Reserved words.
        pub Reserved: [c_uint; 30],
        /// Codec-specific parameters.
        pub CodecSpecific: CUVIDPICPARAMSCodecSpecific,
    }

    /// `CUVIDPROCPARAMS` post-processing parameters for frame mapping.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct CUVIDPROCPARAMS {
        /// Progressive-frame flag.
        pub progressive_frame: c_int,
        /// Second-field flag.
        pub second_field: c_int,
        /// Top-field-first flag.
        pub top_field_first: c_int,
        /// Unpaired-field flag.
        pub unpaired_field: c_int,
        /// Reserved flags.
        pub reserved_flags: c_uint,
        /// Reserved zero field.
        pub reserved_zero: c_uint,
        /// Raw input device pointer.
        pub raw_input_dptr: c_ulonglong,
        /// Raw input pitch.
        pub raw_input_pitch: c_uint,
        /// Raw input format.
        pub raw_input_format: c_uint,
        /// Raw output device pointer.
        pub raw_output_dptr: c_ulonglong,
        /// Raw output pitch.
        pub raw_output_pitch: c_uint,
        /// Reserved word.
        pub Reserved1: c_uint,
        /// Output CUDA stream.
        pub output_stream: CUstream,
        /// Reserved padding to the header size.
        pub Reserved: [c_uint; 46],
        /// Histogram device pointer.
        pub histogram_dptr: *mut c_ulonglong,
        /// Reserved pointer padding.
        pub Reserved2: [*mut c_void; 1],
    }

    zeroed_default!(
        CUVIDDECODECAPS,
        RectI16,
        CUVIDDECODECREATEINFO,
        CUVIDPICPARAMS,
        CUVIDPROCPARAMS
    );

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<CUVIDDECODECAPS>() == 88);
        assert!(std::mem::size_of::<CUVIDDECODECREATEINFO>() == 176);
        assert!(std::mem::size_of::<CUVIDPICPARAMS>() == 4280);
        assert!(std::mem::size_of::<CUVIDPROCPARAMS>() == 264);
        assert!(std::mem::size_of::<cudaVideoCodec>() == 4);
    };
}

/// NVDEC `nvcuvid.h` parser types.
#[allow(
    dead_code,
    non_snake_case,
    non_camel_case_types,
    clippy::enum_variant_names,
    clippy::upper_case_acronyms,
    reason = "C ABI names/layouts: reserved fields and enum values exist to match the driver structs exactly, including ones fastconv never reads"
)]
pub(crate) mod nvcuvid {
    macro_rules! zeroed_default {
        ($($t:ty),+ $(,)?) => {$(
            impl Default for $t {
                #[allow(
                    unsafe_code,
                    reason = "zero-initialising a C ABI struct before the driver fills it (bindgen-style)"
                )]
                fn default() -> Self {
                    // SAFETY: every field is a plain scalar, array, pointer or
                    // repr(u32) enum whose zero pattern the driver treats as
                    // the header default; no field is read before the driver
                    // or the caller writes it.
                    unsafe { std::mem::zeroed() }
                }
            }
        )+};
    }

    use std::ffi::{c_int, c_longlong, c_uchar, c_uint, c_ulong, c_void};

    use super::cuviddec::{CUVIDPICPARAMS, cudaVideoChromaFormat, cudaVideoCodec};

    /// `CUvideoparser` parser handle.
    pub(crate) type CUvideoparser = *mut c_void;
    /// `CUvideotimestamp` presentation timestamp (100 ns units in the
    /// header's clock-rate convention; fastconv feeds microseconds with a
    /// 1 MHz parser clock).
    pub(crate) type CUvideotimestamp = c_longlong;

    /// `CUvideopacketflags` source-packet flags.
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialOrd, Ord, PartialEq, Eq)]
    pub(crate) enum CUvideopacketflags {
        /// End of stream.
        CUVID_PKT_ENDOFSTREAM = 0x01,
        /// Packet carries a timestamp.
        CUVID_PKT_TIMESTAMP = 0x02,
        /// Discontinuity.
        CUVID_PKT_DISCONTINUITY = 0x04,
        /// Packet ends a picture.
        CUVID_PKT_ENDOFPICTURE = 0x08,
        /// Notify end-of-stream via a dummy display callback.
        CUVID_PKT_NOTIFY_EOS = 0x10,
    }

    /// Frame-rate pair in `CUVIDEOFORMAT`.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct FrameRate {
        /// Numerator.
        pub numerator: c_uint,
        /// Denominator.
        pub denominator: c_uint,
    }

    /// Rectangle with `int` coordinates (`CUVIDEOFORMAT` display area).
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct RectI32 {
        /// Left coordinate.
        pub left: c_int,
        /// Top coordinate.
        pub top: c_int,
        /// Right coordinate.
        pub right: c_int,
        /// Bottom coordinate.
        pub bottom: c_int,
    }

    /// Aspect-ratio pair in `CUVIDEOFORMAT`.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct AspectRatio {
        /// X component.
        pub x: c_int,
        /// Y component.
        pub y: c_int,
    }

    /// Video-signal description packed byte plus colour fields.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct VideoSignalDescription {
        /// Packed bitfields: `video_format` (3), `video_full_range_flag` (1),
        /// `reserved_zero_bits` (4).
        pub bits: c_uchar,
        /// Colour primaries.
        pub color_primaries: c_uchar,
        /// Transfer characteristics.
        pub transfer_characteristics: c_uchar,
        /// Matrix coefficients.
        pub matrix_coefficients: c_uchar,
    }

    /// `CUVIDEOFORMAT` sequence format reported by the parser.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct CUVIDEOFORMAT {
        /// Codec.
        pub codec: cudaVideoCodec,
        /// Frame rate.
        pub frame_rate: FrameRate,
        /// Progressive-sequence flag.
        pub progressive_sequence: c_uchar,
        /// Luma bit depth minus 8.
        pub bit_depth_luma_minus8: c_uchar,
        /// Chroma bit depth minus 8.
        pub bit_depth_chroma_minus8: c_uchar,
        /// Minimum decode surfaces.
        pub min_num_decode_surfaces: c_uchar,
        /// Coded width in pixels.
        pub coded_width: c_uint,
        /// Coded height in pixels.
        pub coded_height: c_uint,
        /// Display (crop) area.
        pub display_area: RectI32,
        /// Chroma format.
        pub chroma_format: cudaVideoChromaFormat,
        /// Bitrate.
        pub bitrate: c_uint,
        /// Display aspect ratio.
        pub display_aspect_ratio: AspectRatio,
        /// Video-signal description.
        pub video_signal_description: VideoSignalDescription,
        /// Sequence-header data length.
        pub seqhdr_data_length: c_uint,
    }

    /// `CUVIDEOFORMATEX` extended format (format plus codec payload union).
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct CUVIDEOFORMATEX {
        /// Base format.
        pub format: CUVIDEOFORMAT,
        /// Codec payload storage (1024 bytes in the header union).
        pub raw_seqhdr_data: [c_uchar; 1024],
    }

    /// Sequence-callback signature (`PFNVIDSEQUENCECALLBACK`).
    pub(crate) type PFNVIDSEQUENCECALLBACK =
        Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDEOFORMAT) -> c_int>;
    /// Decode-callback signature (`PFNVIDDECODECALLBACK`).
    pub(crate) type PFNVIDDECODECALLBACK =
        Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDPICPARAMS) -> c_int>;
    /// Display-callback signature (`PFNVIDDISPLAYCALLBACK`).
    pub(crate) type PFNVIDDISPLAYCALLBACK =
        Option<unsafe extern "C" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> c_int>;

    /// `CUVIDPARSERDISPINFO` display-pinfo passed to the display callback.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct CUVIDPARSERDISPINFO {
        /// Picture index.
        pub picture_index: c_int,
        /// Progressive-frame flag.
        pub progressive_frame: c_int,
        /// Top-field-first flag.
        pub top_field_first: c_int,
        /// Repeat-first-field count.
        pub repeat_first_field: c_int,
        /// Presentation timestamp.
        pub timestamp: CUvideotimestamp,
    }

    /// `CUVIDPARSERPARAMS` parser creation parameters.
    ///
    /// The bitfield word after `ulMaxDisplayDelay` is `bAnnexb` (bit 0)
    /// plus `uReserved` (31 bits); fastconv always leaves it zero.
    #[repr(C)]
    #[derive(Debug, Copy, Clone)]
    pub(crate) struct CUVIDPARSERPARAMS {
        /// Codec type.
        pub CodecType: cudaVideoCodec,
        /// Maximum decode surfaces.
        pub ulMaxNumDecodeSurfaces: c_uint,
        /// Parser clock rate (Hz).
        pub ulClockRate: c_uint,
        /// Decode error threshold percent.
        pub ulErrorThreshold: c_uint,
        /// Maximum display delay in frames.
        pub ulMaxDisplayDelay: c_uint,
        /// Packed bitfields: bAnnexb plus reserved.
        pub bits: c_uint,
        /// Reserved words.
        pub uReserved1: [c_uint; 4],
        /// User data pointer passed to every callback.
        pub pUserData: *mut c_void,
        /// Sequence callback.
        pub pfnSequenceCallback: PFNVIDSEQUENCECALLBACK,
        /// Decode-picture callback.
        pub pfnDecodePicture: PFNVIDDECODECALLBACK,
        /// Display-picture callback.
        pub pfnDisplayPicture: PFNVIDDISPLAYCALLBACK,
        /// Operating-point callback (AV1 only; unused, opaque signature).
        pub pfnGetOperatingPoint: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
        /// SEI-message callback (unused, opaque signature).
        pub pfnGetSEIMsg: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
        /// Reserved pointer padding.
        pub pvReserved2: [*mut c_void; 5],
        /// Extended format output (null unless requested).
        pub pExtVideoInfo: *mut CUVIDEOFORMATEX,
    }

    /// `CUVIDSOURCEDATAPACKET` one parser input packet.
    #[repr(C)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub(crate) struct CUVIDSOURCEDATAPACKET {
        /// Packet flags (`CUvideopacketflags` bits).
        pub flags: c_ulong,
        /// Payload size in bytes.
        pub payload_size: c_ulong,
        /// Payload bytes.
        pub payload: *const c_uchar,
        /// Presentation timestamp.
        pub timestamp: CUvideotimestamp,
    }

    zeroed_default!(
        FrameRate,
        RectI32,
        AspectRatio,
        VideoSignalDescription,
        CUVIDEOFORMAT,
        CUVIDEOFORMATEX,
        CUVIDPARSERDISPINFO,
        CUVIDPARSERPARAMS,
        CUVIDSOURCEDATAPACKET
    );

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<CUVIDEOFORMAT>() == 64);
        assert!(std::mem::size_of::<CUVIDEOFORMATEX>() == 1088);
        assert!(std::mem::size_of::<CUVIDPARSERDISPINFO>() == 24);
        assert!(std::mem::size_of::<CUVIDPARSERPARAMS>() == 136);
        assert!(std::mem::size_of::<CUVIDSOURCEDATAPACKET>() == 32);
    };
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::CUDA_MEMCPY2D;
    use super::nvenc::{
        NV_ENC_BFRAME_REF_MODE, NV_ENC_CAPS, NV_ENC_CODEC_HEVC_GUID, NV_ENC_CONFIG_H264,
        NV_ENC_CONFIG_HEVC, NV_ENC_PRESET_P4_GUID, NV_ENC_RC_PARAMS, NV_ENC_TUNING_INFO,
        NV_ENCODE_API_FUNCTION_LIST_VER, NVENCAPI_STRUCT_VERSION,
    };

    #[test]
    fn struct_version_encoding_matches_the_header_macro() {
        // (12 | 1<<24) | (2<<16) | (0x7<<28)
        assert_eq!(
            NVENCAPI_STRUCT_VERSION(2),
            0x7102_000C,
            "NVENCAPI_STRUCT_VERSION(2) must match nvEncodeAPI.h"
        );
        assert_eq!(NV_ENCODE_API_FUNCTION_LIST_VER, NVENCAPI_STRUCT_VERSION(2));
    }

    #[test]
    fn guid_constants_match_the_header_values() {
        assert_eq!(
            (
                NV_ENC_CODEC_HEVC_GUID.Data1,
                NV_ENC_CODEC_HEVC_GUID.Data2,
                NV_ENC_CODEC_HEVC_GUID.Data3,
                NV_ENC_CODEC_HEVC_GUID.Data4
            ),
            (
                0x790c_dc88,
                0x4522,
                0x4d7b,
                [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x3]
            )
        );
        assert_eq!(NV_ENC_PRESET_P4_GUID.Data1, 0x90a7_b826);
    }

    #[test]
    fn caps_discriminants_match_header_order() {
        assert_eq!(NV_ENC_CAPS::NV_ENC_CAPS_NUM_MAX_BFRAMES as u32, 0);
        assert_eq!(NV_ENC_CAPS::NV_ENC_CAPS_WIDTH_MAX as u32, 16);
        assert_eq!(NV_ENC_CAPS::NV_ENC_CAPS_HEIGHT_MAX as u32, 17);
        assert_eq!(NV_ENC_CAPS::NV_ENC_CAPS_SUPPORT_LOOKAHEAD as u32, 37);
        assert_eq!(NV_ENC_CAPS::NV_ENC_CAPS_SUPPORT_TEMPORAL_AQ as u32, 38);
        assert_eq!(NV_ENC_CAPS::NV_ENC_CAPS_SUPPORT_BFRAME_REF_MODE as u32, 43);
        assert_eq!(
            NV_ENC_TUNING_INFO::NV_ENC_TUNING_INFO_HIGH_QUALITY as u32,
            1
        );
        assert_eq!(
            NV_ENC_BFRAME_REF_MODE::NV_ENC_BFRAME_REF_MODE_MIDDLE as u32,
            2
        );
    }

    #[test]
    fn rc_params_bitfield_setters_land_on_header_bits() {
        let mut rc = NV_ENC_RC_PARAMS::default();
        rc.set_enableAQ(1);
        rc.set_aqStrength(8);
        rc.set_enableTemporalAQ(1);
        rc.set_enableLookahead(1);
        rc.set_disableBadapt(1);
        // enableAQ bit3 | enableLookahead bit5 | disableBadapt bit7 |
        // enableTemporalAQ bit8 | aqStrength(8) at bits12..16.
        assert_eq!(
            rc.bits,
            (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8) | (8 << 12),
            "RC bitfield packing must match NV_ENC_RC_PARAMS"
        );
        // Clearing one flag must not disturb its neighbours.
        rc.set_enableAQ(0);
        assert_eq!(rc.bits & (1 << 3), 0);
        assert_eq!(rc.bits & (8 << 12), 8 << 12);
    }

    #[test]
    fn codec_config_bitfield_setters_land_on_header_bits() {
        let mut h264 = NV_ENC_CONFIG_H264::default();
        h264.set_repeatSPSPPS(1);
        h264.set_outputAUD(0);
        assert_eq!(h264.bits, 1 << 12, "H.264 repeatSPSPPS is bit 12");

        let mut hevc = NV_ENC_CONFIG_HEVC::default();
        hevc.set_repeatSPSPPS(1);
        hevc.set_chromaFormatIDC(1);
        hevc.set_pixelBitDepthMinus8(0);
        assert_eq!(
            hevc.bits,
            (1 << 7) | (1 << 9),
            "HEVC repeatSPSPPS bit 7 and chromaFormatIDC bits 9..11"
        );
        hevc.set_pixelBitDepthMinus8(2);
        assert_eq!(hevc.bits & (0b111 << 11), 2 << 11);
    }

    #[test]
    fn cuda_memcpy2d_layout_is_the_driver_descriptor() {
        assert_eq!(std::mem::size_of::<CUDA_MEMCPY2D>(), 128);
    }
}
