//! In-tree CUDA driver bindings over `libcuda.so.1` / `libcuda.so`.
//!
//! This replaces the former `cudarc` crate for the surface fastconv uses:
//! driver initialization, primary-context lifecycle, streams, events,
//! synchronous `cuMemAlloc_v2`/`cuMemFree_v2`, write-combined pinned host
//! buffers (`cuMemHostAlloc`/`cuMemFreeHost`), async H2D/2D copies, and device
//! memset. The library is loaded at runtime through [`super::dynlib`], so a
//! `--features nvenc` binary still starts on hosts without NVIDIA drivers and
//! fails loudly when a CUDA operation is requested.
//!
//! Compiled only inside `#[cfg(feature = "nvenc")]` in `crates/pipeline`, so
//! default builds keep `#![forbid(unsafe_code)]` and never compile this file.

use std::ffi::{CStr, c_char, c_int, c_uchar, c_uint, c_void};
use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use crate::gpu::dynlib::Library;
use crate::gpu::nv_sdk::{
    CUDA_MEMCPY2D, CUDA_SUCCESS, CUcontext, CUdeviceptr, CUresult, CUstream, cu_result_name,
};

/// CUDA driver ABI types and constants (subset of `cuda.h` v12 used here).
#[allow(
    non_camel_case_types,
    reason = "C ABI names matching the CUDA driver header cuda.h"
)]
pub(crate) mod sys {
    use std::ffi::{c_int, c_uint, c_void};

    pub(crate) use crate::gpu::nv_sdk::CUdeviceptr;

    /// CUDA device ordinal handle (`CUdevice` in `cuda.h`).
    pub(crate) type CUdevice = c_int;
    /// Opaque CUDA event handle (`CUevent` in `cuda.h`).
    pub(crate) type CUevent = *mut c_void;

    /// `cuMemHostAlloc` flag for write-combined page-locked host memory.
    pub(crate) const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 4;
    /// `cuStreamCreate` flag for a non-blocking stream.
    pub(crate) const CU_STREAM_NON_BLOCKING: c_uint = 1;
    /// `cuStreamWaitEvent` default wait flags.
    pub(crate) const CU_EVENT_WAIT_DEFAULT: c_uint = 0;

    /// Flags accepted by `cuEventCreate` (`CUevent_flags` in `cuda.h`).
    #[repr(u32)]
    #[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
    pub(crate) enum CUevent_flags {
        /// Blocking CPU synchronization when waiting on the event.
        CU_EVENT_BLOCKING_SYNC = 1,
        /// Disable GPU timing metadata for lower recording overhead.
        CU_EVENT_DISABLE_TIMING = 2,
    }
}

/// `CUDA_ERROR_INVALID_CONTEXT` from `cuda.h`.
const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;
/// `CUDA_ERROR_INVALID_HANDLE` from `cuda.h`.
const CUDA_ERROR_INVALID_HANDLE: CUresult = 400;
/// `CUDA_ERROR_INVALID_VALUE` from `cuda.h`.
const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
/// `CUDA_ERROR_OUT_OF_MEMORY` from `cuda.h`.
const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
/// `CUDA_ERROR_NO_DEVICE` from `cuda.h`.
#[cfg(test)]
const CUDA_ERROR_NO_DEVICE: CUresult = 100;

impl DriverError {
    /// True only when CUDA is genuinely absent: no driver library could be
    /// loaded, or the driver reports no device. A missing symbol or any
    /// other driver error on a driver-present host is a real failure that
    /// tests must surface, not skip over.
    #[cfg(test)]
    pub(crate) fn is_cuda_absent(&self) -> bool {
        matches!(
            self,
            Self::LibraryMissing(_) | Self::Cuda(CUDA_ERROR_NO_DEVICE)
        )
    }
}

/// Error returned by CUDA driver loading or driver API calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DriverError {
    /// `libcuda.so.1` / `libcuda.so` could not be loaded at all.
    LibraryMissing(String),
    /// The loaded `libcuda` lacked a required driver symbol. On a host with
    /// a CUDA driver this is a broken-binding bug, never "no GPU".
    SymbolMissing(String),
    /// A CUDA driver call returned a non-zero `CUresult`.
    Cuda(CUresult),
    /// An internal handle invariant (such as a quarantined pinned host buffer)
    /// rejected further use.
    InvalidState(&'static str),
    /// The async H2D copy or its event record failed (the copy may already
    /// be queued), and the fallback stream synchronize also failed; the
    /// pinned buffer stays quarantined until process teardown.
    UploadUnconfirmed { record: Box<Self>, sync: Box<Self> },
}

/// Human-readable detail for a `CUresult` from an already-loaded `libcuda`,
/// or `None` when the driver table is not initialized yet.
#[allow(
    unsafe_code,
    reason = "queries cuGetErrorString on an already-loaded libcuda handle to enrich CUresult diagnostics"
)]
fn cuda_error_detail(code: CUresult) -> Option<String> {
    // Use `get()`, never `get_or_init()`, so formatting never triggers
    // recursive initialization inside the OnceLock.
    let Ok(api) = CUDA_API.get()? else {
        return None;
    };
    let mut raw = ptr::null();
    // SAFETY: `raw` is a live out-pointer; CUDA returns either null or a
    // static NUL-terminated driver string.
    let status = unsafe { (api.get_error_string)(code, &raw mut raw) };
    if status != CUDA_SUCCESS || raw.is_null() {
        return None;
    }
    // SAFETY: non-null `cuGetErrorString` output is a valid NUL-terminated
    // static string.
    let detail = unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned();
    if detail.is_empty() {
        None
    } else {
        Some(detail)
    }
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LibraryMissing(message) | Self::SymbolMissing(message) => f.write_str(message),
            Self::InvalidState(message) => f.write_str(message),
            Self::UploadUnconfirmed { record, sync } => {
                write!(f, "{record}; fallback stream synchronize failed: {sync}")
            }
            Self::Cuda(code) => {
                let name = cu_result_name(*code);
                if let Some(detail) = cuda_error_detail(*code) {
                    return write!(f, "{name}: {detail}");
                }
                f.write_str(&name)
            }
        }
    }
}

impl std::error::Error for DriverError {}

const fn check(status: CUresult) -> Result<(), DriverError> {
    if status == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(DriverError::Cuda(status))
    }
}

type InitFn = unsafe extern "C" fn(c_uint) -> CUresult;
type DeviceGetFn = unsafe extern "C" fn(*mut sys::CUdevice, c_int) -> CUresult;
type DeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, sys::CUdevice) -> CUresult;
type PrimaryCtxRetainFn = unsafe extern "C" fn(*mut CUcontext, sys::CUdevice) -> CUresult;
type PrimaryCtxReleaseFn = unsafe extern "C" fn(sys::CUdevice) -> CUresult;
type CtxSetCurrentFn = unsafe extern "C" fn(CUcontext) -> CUresult;
type CtxGetCurrentFn = unsafe extern "C" fn(*mut CUcontext) -> CUresult;
type CtxSynchronizeFn = unsafe extern "C" fn() -> CUresult;
type StreamCreateFn = unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult;
type StreamDestroyFn = unsafe extern "C" fn(CUstream) -> CUresult;
type StreamSynchronizeFn = unsafe extern "C" fn(CUstream) -> CUresult;
type StreamWaitEventFn = unsafe extern "C" fn(CUstream, sys::CUevent, c_uint) -> CUresult;
type EventCreateFn = unsafe extern "C" fn(*mut sys::CUevent, c_uint) -> CUresult;
type EventRecordFn = unsafe extern "C" fn(sys::CUevent, CUstream) -> CUresult;
type EventSynchronizeFn = unsafe extern "C" fn(sys::CUevent) -> CUresult;
type EventDestroyFn = unsafe extern "C" fn(sys::CUevent) -> CUresult;
type MemAllocFn = unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult;
type MemFreeFn = unsafe extern "C" fn(CUdeviceptr) -> CUresult;
type MemHostAllocFn = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult;
type MemFreeHostFn = unsafe extern "C" fn(*mut c_void) -> CUresult;
type MemsetD8AsyncFn = unsafe extern "C" fn(CUdeviceptr, c_uchar, usize, CUstream) -> CUresult;
type MemcpyHtoDAsyncFn =
    unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
type Memcpy2DAsyncFn = unsafe extern "C" fn(*const CUDA_MEMCPY2D, CUstream) -> CUresult;
type GetErrorStringFn = unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult;

/// Process-wide resolved `libcuda` driver entry-point table.
struct CudaApi {
    _library: Library,
    init: InitFn,
    device_get: DeviceGetFn,
    device_get_name: DeviceGetNameFn,
    primary_ctx_retain: PrimaryCtxRetainFn,
    primary_ctx_release: PrimaryCtxReleaseFn,
    ctx_set_current: CtxSetCurrentFn,
    ctx_get_current: CtxGetCurrentFn,
    ctx_synchronize: CtxSynchronizeFn,
    stream_create: StreamCreateFn,
    stream_destroy: StreamDestroyFn,
    stream_synchronize: StreamSynchronizeFn,
    stream_wait_event: StreamWaitEventFn,
    event_create: EventCreateFn,
    event_record: EventRecordFn,
    event_synchronize: EventSynchronizeFn,
    event_destroy: EventDestroyFn,
    mem_alloc: MemAllocFn,
    mem_free: MemFreeFn,
    mem_host_alloc: MemHostAllocFn,
    mem_free_host: MemFreeHostFn,
    memset_d8_async: MemsetD8AsyncFn,
    memcpy_htod_async: MemcpyHtoDAsyncFn,
    memcpy_2d_async: Memcpy2DAsyncFn,
    get_error_string: GetErrorStringFn,
}

#[allow(
    unsafe_code,
    reason = "resolves exported CUDA driver entry points via dynlib using their exact cuda.h signatures"
)]
fn cuda_symbol<T: Copy>(library: &Library, name: &str) -> Result<T, DriverError> {
    // SAFETY: every caller declares `T` as the exact C signature of `name` in cuda.h.
    unsafe { library.get::<T>(name) }
        .map(|symbol| *symbol)
        .map_err(|err| DriverError::SymbolMissing(format!("libcuda.so.1 is missing {name}: {err}")))
}

fn load_cuda_api() -> Result<CudaApi, DriverError> {
    let library = Library::new("libcuda.so.1")
        .or_else(|_| Library::new("libcuda.so"))
        .map_err(|err| {
            DriverError::LibraryMissing(format!("failed to load libcuda.so.1: {err}"))
        })?;
    Ok(CudaApi {
        init: cuda_symbol(&library, "cuInit")?,
        device_get: cuda_symbol(&library, "cuDeviceGet")?,
        device_get_name: cuda_symbol(&library, "cuDeviceGetName")?,
        primary_ctx_retain: cuda_symbol(&library, "cuDevicePrimaryCtxRetain")?,
        primary_ctx_release: cuda_symbol(&library, "cuDevicePrimaryCtxRelease_v2")?,
        ctx_set_current: cuda_symbol(&library, "cuCtxSetCurrent")?,
        ctx_get_current: cuda_symbol(&library, "cuCtxGetCurrent")?,
        ctx_synchronize: cuda_symbol(&library, "cuCtxSynchronize")?,
        stream_create: cuda_symbol(&library, "cuStreamCreate")?,
        stream_destroy: cuda_symbol(&library, "cuStreamDestroy_v2")?,
        stream_synchronize: cuda_symbol(&library, "cuStreamSynchronize")?,
        stream_wait_event: cuda_symbol(&library, "cuStreamWaitEvent")?,
        event_create: cuda_symbol(&library, "cuEventCreate")?,
        event_record: cuda_symbol(&library, "cuEventRecord")?,
        event_synchronize: cuda_symbol(&library, "cuEventSynchronize")?,
        event_destroy: cuda_symbol(&library, "cuEventDestroy_v2")?,
        mem_alloc: cuda_symbol(&library, "cuMemAlloc_v2")?,
        mem_free: cuda_symbol(&library, "cuMemFree_v2")?,
        mem_host_alloc: cuda_symbol(&library, "cuMemHostAlloc")?,
        mem_free_host: cuda_symbol(&library, "cuMemFreeHost")?,
        memset_d8_async: cuda_symbol(&library, "cuMemsetD8Async")?,
        memcpy_htod_async: cuda_symbol(&library, "cuMemcpyHtoDAsync_v2")?,
        memcpy_2d_async: cuda_symbol(&library, "cuMemcpy2DAsync_v2")?,
        get_error_string: cuda_symbol(&library, "cuGetErrorString")?,
        // Moved last so every symbol lookup above finishes borrowing `library`.
        _library: library,
    })
}

static CUDA_API: OnceLock<Result<CudaApi, DriverError>> = OnceLock::new();

fn cuda_api() -> Result<&'static CudaApi, DriverError> {
    match CUDA_API.get_or_init(load_cuda_api) {
        Ok(api) => Ok(api),
        Err(err) => Err(err.clone()),
    }
}

/// Test-only availability probe: `true` when a CUDA context can be created,
/// `false` only when CUDA is genuinely absent ([`DriverError::is_cuda_absent`]).
/// Any other error — a missing symbol, a driver failure — fails loudly via
/// `assert!` instead of letting GPU tests pass by skipping.
#[cfg(test)]
pub(crate) fn test_cuda_available() -> bool {
    match CudaContext::new(0) {
        Ok(_) => true,
        Err(err) if err.is_cuda_absent() => false,
        Err(err) => {
            assert!(
                err.is_cuda_absent(),
                "CUDA driver present but context creation failed: {err}"
            );
            false
        }
    }
}

/// Thin wrappers over the resolved CUDA driver entry points.
pub(crate) mod result {
    use std::ffi::c_void;

    use super::{
        CUDA_ERROR_INVALID_CONTEXT, CudaContext, CudaStream, DriverError, check, cuda_api,
    };
    use crate::gpu::nv_sdk::{CUDA_MEMCPY2D, CUdeviceptr};

    /// Initializes the CUDA driver API (`cuInit(0)`).
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::LibraryMissing`] if `libcuda.so.1` cannot be
    /// loaded, [`DriverError::SymbolMissing`] if a required symbol is absent,
    /// or [`DriverError::Cuda`] if `cuInit` fails.
    #[allow(
        unsafe_code,
        reason = "calls cuInit(0) on the dynamically resolved CUDA driver library"
    )]
    pub(crate) fn init() -> Result<(), DriverError> {
        let api = cuda_api()?;
        // SAFETY: `cuInit(0)` has no preconditions beyond a resolved symbol.
        check(unsafe { (api.init)(0) })
    }

    /// Allocates `num_bytes` of synchronous device memory (`cuMemAlloc_v2`).
    ///
    /// # Safety
    ///
    /// The returned device memory is uninitialized and must be released exactly
    /// once with [`free_sync`] after all queued GPU work finishes referencing it.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if binding `ctx` or `cuMemAlloc_v2` fails.
    #[allow(
        unsafe_code,
        reason = "calls cuMemAlloc_v2 through the resolved CUDA driver table"
    )]
    pub(crate) unsafe fn malloc_sync(
        ctx: &CudaContext,
        num_bytes: usize,
    ) -> Result<CUdeviceptr, DriverError> {
        if num_bytes == 0 {
            return Err(DriverError::Cuda(super::CUDA_ERROR_INVALID_VALUE));
        }
        ctx.bind_to_thread()?;
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: `ptr` is a valid out-pointer and `ctx` is bound on this thread.
        check(unsafe { (ctx.api.mem_alloc)(&raw mut ptr, num_bytes) })?;
        if ptr == 0 {
            return Err(DriverError::Cuda(super::CUDA_ERROR_OUT_OF_MEMORY));
        }
        Ok(ptr)
    }

    /// Frees a device allocation created by [`malloc_sync`] (`cuMemFree_v2`).
    ///
    /// # Safety
    ///
    /// `ptr` must have been returned by [`malloc_sync`] on `ctx`, must not have
    /// been freed already, and no queued GPU work may still reference it.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if binding `ctx` or `cuMemFree_v2` fails.
    #[allow(
        unsafe_code,
        reason = "calls cuMemFree_v2 through the resolved CUDA driver table"
    )]
    pub(crate) unsafe fn free_sync(ctx: &CudaContext, ptr: CUdeviceptr) -> Result<(), DriverError> {
        // Never free under a foreign context: if binding `ctx` fails, leak
        // the allocation and surface the bind error instead of risking a
        // wrong-context `cuMemFree_v2` at an aliased device pointer.
        ctx.bind_raw()?;
        // SAFETY: caller guarantees `ptr` is a live allocation owned by `ctx`.
        check(unsafe { (ctx.api.mem_free)(ptr) })
    }

    /// Fills `num_bytes` starting at `ptr` on `stream` (`cuMemsetD8Async`).
    ///
    /// # Safety
    ///
    /// `ptr` must remain valid for at least `num_bytes` until `stream` finishes
    /// executing the memset.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if binding the stream context or `cuMemsetD8Async` fails.
    #[allow(
        unsafe_code,
        reason = "calls cuMemsetD8Async through the resolved CUDA driver table"
    )]
    pub(crate) unsafe fn memset_d8_async(
        ptr: CUdeviceptr,
        value: u8,
        num_bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), DriverError> {
        stream.ctx.bind_to_thread()?;
        // SAFETY: caller guarantees `ptr..ptr+num_bytes` is valid for the stream lifetime.
        check(unsafe { (stream.ctx.api.memset_d8_async)(ptr, value, num_bytes, stream.cu_stream) })
    }

    /// Queues an asynchronous 2D copy on `stream` (`cuMemcpy2DAsync_v2`).
    ///
    /// # Safety
    ///
    /// Source and destination rectangles in `copy` must stay within live
    /// allocations on `stream`'s context until the queued copy completes.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if binding the stream context or `cuMemcpy2DAsync_v2` fails.
    #[allow(
        unsafe_code,
        reason = "calls cuMemcpy2DAsync_v2 through the resolved CUDA driver table"
    )]
    pub(crate) unsafe fn memcpy_2d_async(
        copy: &CUDA_MEMCPY2D,
        stream: &CudaStream,
    ) -> Result<(), DriverError> {
        stream.ctx.bind_to_thread()?;
        // SAFETY: caller guarantees all descriptor ranges remain live until completion.
        check(unsafe {
            (stream.ctx.api.memcpy_2d_async)(std::ptr::from_ref(copy), stream.cu_stream)
        })
    }

    /// Queues an async host-to-device copy from a raw host pointer on `stream`.
    ///
    /// # Safety
    ///
    /// `src` must remain readable for `len` bytes until the queued copy on
    /// `stream` completes, and `dst` must remain writable for `len` bytes on
    /// `stream`'s context.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if `ctx` mismatches, binding fails, or
    /// `cuMemcpyHtoDAsync_v2` returns an error.
    #[allow(
        unsafe_code,
        reason = "calls cuMemcpyHtoDAsync_v2 through the resolved CUDA driver table"
    )]
    pub(crate) unsafe fn memcpy_htod_async_raw(
        ctx: &CudaContext,
        dst: CUdeviceptr,
        src: *const c_void,
        len: usize,
        stream: &CudaStream,
    ) -> Result<(), DriverError> {
        if *ctx != *stream.ctx {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_CONTEXT));
        }
        stream.ctx.bind_to_thread()?;
        // SAFETY: caller guarantees both buffers remain valid until completion.
        check(unsafe { (stream.ctx.api.memcpy_htod_async)(dst, src, len, stream.cu_stream) })
    }
}

/// Retained primary CUDA context for one device ordinal.
///
/// Every stream, event, device buffer, and pinned host allocation holds an
/// `Arc<CudaContext>` so the primary context stays retained until all child
/// resources have dropped.
pub(crate) struct CudaContext {
    api: &'static CudaApi,
    cu_device: sys::CUdevice,
    cu_ctx: CUcontext,
    ordinal: usize,
    num_streams: AtomicUsize,
    error_state: AtomicI32,
}

impl fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaContext")
            .field("cu_device", &self.cu_device)
            .field("cu_ctx", &self.cu_ctx)
            .field("ordinal", &self.ordinal)
            .finish_non_exhaustive()
    }
}

// SAFETY: a CUDA primary context handle is thread-safe across CPU threads;
// every driver call binds it to the calling thread via `cuCtxSetCurrent`.
#[allow(
    unsafe_code,
    reason = "CUcontext is a raw pointer not auto-Send; CUDA primary contexts are thread-safe when bound per thread"
)]
unsafe impl Send for CudaContext {}

// SAFETY: see `Send` impl above.
#[allow(
    unsafe_code,
    reason = "CUcontext is a raw pointer not auto-Sync; CUDA primary contexts are thread-safe when bound per thread"
)]
unsafe impl Sync for CudaContext {}

impl PartialEq for CudaContext {
    fn eq(&self, other: &Self) -> bool {
        self.cu_device == other.cu_device
            && self.cu_ctx == other.cu_ctx
            && self.ordinal == other.ordinal
    }
}

impl Eq for CudaContext {}

impl Drop for CudaContext {
    #[allow(
        unsafe_code,
        reason = "releases the retained CUDA primary context reference via cuDevicePrimaryCtxRelease_v2"
    )]
    fn drop(&mut self) {
        let ctx = std::mem::replace(&mut self.cu_ctx, ptr::null_mut());
        if !ctx.is_null() {
            // `cuDevicePrimaryCtxRelease_v2` takes the device ordinal directly
            // and does not require making the context current during teardown.
            let _status = unsafe { (self.api.primary_ctx_release)(self.cu_device) };
        }
    }
}

impl CudaContext {
    /// Initializes the driver, retains the primary context for `ordinal`, and
    /// binds it to the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::LibraryMissing`] if `libcuda.so.1` is
    /// unavailable, [`DriverError::SymbolMissing`] if a required symbol is
    /// absent, or [`DriverError::Cuda`] if device lookup, context retain,
    /// or binding fails.
    #[allow(
        unsafe_code,
        reason = "calls cuDeviceGet, cuDevicePrimaryCtxRetain and cuCtxSetCurrent through the resolved CUDA driver table"
    )]
    pub(crate) fn new(ordinal: usize) -> Result<Arc<Self>, DriverError> {
        let api = cuda_api()?;
        let ordinal_i32 =
            c_int::try_from(ordinal).map_err(|_| DriverError::Cuda(CUDA_ERROR_INVALID_VALUE))?;
        result::init()?;
        let mut cu_device: sys::CUdevice = 0;
        // SAFETY: `cu_device` is a valid out-pointer after `cuInit(0)` succeeded.
        check(unsafe { (api.device_get)(&raw mut cu_device, ordinal_i32) })?;
        let mut cu_ctx: CUcontext = ptr::null_mut();
        // SAFETY: `cu_device` came from `cuDeviceGet` and `cu_ctx` is a valid out-pointer.
        check(unsafe { (api.primary_ctx_retain)(&raw mut cu_ctx, cu_device) })?;
        if cu_ctx.is_null() {
            // SAFETY: `retain` reported success, so release the reference if any.
            let _status = unsafe { (api.primary_ctx_release)(cu_device) };
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_HANDLE));
        }
        let ctx = Arc::new(Self {
            api,
            cu_device,
            cu_ctx,
            ordinal,
            num_streams: AtomicUsize::new(0),
            error_state: AtomicI32::new(CUDA_SUCCESS),
        });
        // Set current unconditionally: after the last primary-context
        // release, `cuCtxGetCurrent` can still report the stale pointer for
        // a freshly re-retained context, so `bind_raw` would wrongly skip
        // the set. `error_state` is fresh (CUDA_SUCCESS), so no deferred
        // check is needed (`bind_to_thread` would be a no-op here anyway).
        // SAFETY: `cu_ctx` was just retained and is owned by `ctx`.
        check(unsafe { (ctx.api.ctx_set_current)(ctx.cu_ctx) })?;
        Ok(ctx)
    }

    /// Returns the raw `CUcontext` handle owned by this wrapper.
    ///
    /// Callers must not destroy the handle and must keep `self` alive for as
    /// long as any external SDK object (NVENC/NVCUVID) references it.
    #[must_use]
    pub(crate) fn cu_ctx(&self) -> CUcontext {
        self.cu_ctx
    }

    /// Queries the CUDA device name (`cuDeviceGetName`).
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if a deferred error is pending, the driver call
    /// fails, or the returned buffer lacks a NUL terminator.
    #[allow(
        unsafe_code,
        reason = "calls cuDeviceGetName into a fixed stack buffer"
    )]
    pub(crate) fn name(&self) -> Result<String, DriverError> {
        const BUF_SIZE: usize = 256;
        self.check_err()?;
        let mut buf = [0_u8; BUF_SIZE];
        let buf_len =
            c_int::try_from(BUF_SIZE).map_err(|_| DriverError::Cuda(CUDA_ERROR_INVALID_VALUE))?;
        // SAFETY: `buf` is writable for `buf_len` bytes.
        check(unsafe {
            (self.api.device_get_name)(buf.as_mut_ptr().cast::<c_char>(), buf_len, self.cu_device)
        })?;
        let name = CStr::from_bytes_until_nul(&buf)
            .map_err(|_| DriverError::InvalidState("cuDeviceGetName omitted NUL terminator"))?;
        Ok(name.to_string_lossy().into_owned())
    }

    /// Binds `self.cu_ctx` to the calling thread without checking `error_state`.
    #[allow(
        unsafe_code,
        reason = "calls cuCtxGetCurrent and cuCtxSetCurrent for the live primary context"
    )]
    fn bind_raw(&self) -> Result<(), DriverError> {
        let mut current: CUcontext = ptr::null_mut();
        // SAFETY: `current` is a valid out-pointer.
        check(unsafe { (self.api.ctx_get_current)(&raw mut current) })?;
        if current != self.cu_ctx {
            // SAFETY: `self.cu_ctx` is retained for the lifetime of `self`.
            check(unsafe { (self.api.ctx_set_current)(self.cu_ctx) })?;
        }
        Ok(())
    }

    /// Checks deferred drop errors and binds this context to the calling thread.
    ///
    /// # Errors
    ///
    /// Returns any deferred error recorded during resource teardown or a
    /// driver error from `cuCtxGetCurrent` / `cuCtxSetCurrent`.
    pub(crate) fn bind_to_thread(&self) -> Result<(), DriverError> {
        self.check_err()?;
        self.bind_raw()
    }

    /// Returns and clears the first deferred driver error recorded by a `Drop`.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError::Cuda`] when a prior teardown recorded a failure.
    pub(crate) fn check_err(&self) -> Result<(), DriverError> {
        let code = self.error_state.swap(CUDA_SUCCESS, Ordering::AcqRel);
        check(code)
    }

    /// Records the first driver error encountered in a `Drop` path.
    pub(crate) fn record_err(&self, result: &Result<(), DriverError>) {
        if let Err(DriverError::Cuda(code)) = result
            && *code != CUDA_SUCCESS
        {
            let _already_set = self.error_state.compare_exchange(
                CUDA_SUCCESS,
                *code,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    /// Returns a wrapper around the context's default (null) stream.
    pub(crate) fn default_stream(self: &Arc<Self>) -> Arc<CudaStream> {
        Arc::new(CudaStream {
            cu_stream: ptr::null_mut(),
            ctx: Arc::clone(self),
        })
    }

    /// Creates a new non-blocking CUDA stream (`CU_STREAM_NON_BLOCKING`).
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if context binding, the first-stream
    /// synchronization, or `cuStreamCreate` fails.
    #[allow(
        unsafe_code,
        reason = "calls cuCtxSynchronize and cuStreamCreate through the resolved CUDA driver table"
    )]
    pub(crate) fn new_stream(self: &Arc<Self>) -> Result<Arc<CudaStream>, DriverError> {
        self.bind_to_thread()?;
        // Mirrors cudarc's transition from single-stream default work to
        // non-blocking streams so prior default-stream work completes first.
        if self.num_streams.load(Ordering::Acquire) == 0 {
            // SAFETY: `self` is bound on the calling thread.
            check(unsafe { (self.api.ctx_synchronize)() })?;
        }
        let mut cu_stream: CUstream = ptr::null_mut();
        // SAFETY: `cu_stream` is a valid out-pointer and `self` is bound.
        check(unsafe {
            (self.api.stream_create)(&raw mut cu_stream, sys::CU_STREAM_NON_BLOCKING)
        })?;
        if cu_stream.is_null() {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_HANDLE));
        }
        self.num_streams.fetch_add(1, Ordering::AcqRel);
        Ok(Arc::new(CudaStream {
            cu_stream,
            ctx: Arc::clone(self),
        }))
    }

    /// Creates a new CUDA event. Defaults to `CU_EVENT_DISABLE_TIMING`.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if context binding or `cuEventCreate` fails.
    #[allow(
        unsafe_code,
        reason = "calls cuEventCreate through the resolved CUDA driver table"
    )]
    pub(crate) fn new_event(
        self: &Arc<Self>,
        flags: Option<sys::CUevent_flags>,
    ) -> Result<CudaEvent, DriverError> {
        let flags = flags.unwrap_or(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        self.bind_to_thread()?;
        let mut cu_event: sys::CUevent = ptr::null_mut();
        // SAFETY: `cu_event` is a valid out-pointer and `self` is bound.
        check(unsafe { (self.api.event_create)(&raw mut cu_event, flags as c_uint) })?;
        if cu_event.is_null() {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_HANDLE));
        }
        Ok(CudaEvent {
            cu_event,
            ctx: Arc::clone(self),
        })
    }

    /// Allocates and zero-initializes a write-combined pinned host byte buffer.
    ///
    /// Zeroing happens through the raw pointer before any `&mut [u8]` slice is
    /// created so padding bytes are always initialized and deterministic.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if `len` is zero or exceeds `isize::MAX`, or if
    /// binding, `cuMemHostAlloc`, or event creation fails.
    #[allow(
        unsafe_code,
        reason = "allocates pinned host memory with cuMemHostAlloc and zero-initializes it through a raw pointer"
    )]
    pub(crate) fn alloc_zeroed_pinned(
        self: &Arc<Self>,
        len: usize,
    ) -> Result<PinnedHostSlice, DriverError> {
        if len == 0 || isize::try_from(len).is_err() {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_VALUE));
        }
        self.bind_to_thread()?;
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer and `len` is non-zero and <= isize::MAX.
        check(unsafe {
            (self.api.mem_host_alloc)(&raw mut raw, len, sys::CU_MEMHOSTALLOC_WRITECOMBINED)
        })?;
        let Some(ptr) = NonNull::new(raw.cast::<u8>()) else {
            return Err(DriverError::Cuda(CUDA_ERROR_OUT_OF_MEMORY));
        };
        let event = match self.new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC)) {
            Ok(event) => event,
            Err(err) => {
                // SAFETY: `raw` was just allocated by `cuMemHostAlloc` and no
                // work references it; `free_host_raw` binds this context first.
                self.record_err(&unsafe { self.free_host_raw(raw) });
                return Err(err);
            }
        };
        // SAFETY: `ptr` points to `len` writable bytes uniquely owned here;
        // initializing through the raw pointer establishes the slice invariant.
        unsafe { ptr::write_bytes(ptr.as_ptr(), 0_u8, len) };
        Ok(PinnedHostSlice {
            ptr,
            len,
            event,
            quarantined: AtomicBool::new(false),
        })
    }

    #[allow(
        unsafe_code,
        reason = "frees a page-locked host allocation created by cuMemHostAlloc"
    )]
    unsafe fn free_host_raw(&self, ptr: *mut c_void) -> Result<(), DriverError> {
        self.bind_raw()?;
        // SAFETY: caller guarantees `ptr` came from `cuMemHostAlloc` and no async copy reads it.
        check(unsafe { (self.api.mem_free_host)(ptr) })
    }
}

/// Owned CUDA stream handle (or the context's non-owned null default stream).
pub(crate) struct CudaStream {
    cu_stream: CUstream,
    ctx: Arc<CudaContext>,
}

impl fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaStream")
            .field("cu_stream", &self.cu_stream)
            .finish_non_exhaustive()
    }
}

// SAFETY: CUDA stream handles are thread-safe to pass between threads when the
// owning context is bound before each driver call.
#[allow(
    unsafe_code,
    reason = "CUstream is a raw pointer not auto-Send; driver calls bind the context per thread"
)]
unsafe impl Send for CudaStream {}

// SAFETY: see `Send` impl above.
#[allow(
    unsafe_code,
    reason = "CUstream is a raw pointer not auto-Sync; driver calls bind the context per thread"
)]
unsafe impl Sync for CudaStream {}

impl Drop for CudaStream {
    #[allow(
        unsafe_code,
        reason = "destroys an owned non-null CUDA stream handle via cuStreamDestroy_v2"
    )]
    fn drop(&mut self) {
        if !self.cu_stream.is_null() {
            self.ctx.num_streams.fetch_sub(1, Ordering::AcqRel);
            // If binding fails, leak the handle and record the error rather
            // than destroying it under a foreign current context.
            let bind = self.ctx.bind_raw();
            self.ctx.record_err(&bind);
            if bind.is_err() {
                return;
            }
            // SAFETY: non-null streams are uniquely owned by this wrapper.
            self.ctx.record_err(&check(unsafe {
                (self.ctx.api.stream_destroy)(self.cu_stream)
            }));
        }
    }
}

impl CudaStream {
    /// Returns the raw `CUstream` handle (null for the default stream).
    #[must_use]
    pub(crate) fn cu_stream(&self) -> CUstream {
        self.cu_stream
    }

    #[allow(
        unsafe_code,
        reason = "synchronizes the CUDA stream without aborting on an unrelated deferred error"
    )]
    fn synchronize_raw(&self) -> Result<(), DriverError> {
        // A null default stream resolves against the current context, so
        // binding must succeed before any synchronize call.
        self.ctx.bind_raw()?;
        // SAFETY: `self.cu_stream` is either null (default stream) or owned here.
        check(unsafe { (self.ctx.api.stream_synchronize)(self.cu_stream) })
    }

    /// Blocks until every operation previously queued on this stream completes.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if context binding or `cuStreamSynchronize` fails.
    pub(crate) fn synchronize(&self) -> Result<(), DriverError> {
        self.ctx.check_err()?;
        self.synchronize_raw()
    }

    /// Makes this stream wait for the work last recorded in `event`.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if contexts differ, binding fails, or
    /// `cuStreamWaitEvent` returns an error.
    #[allow(
        unsafe_code,
        reason = "calls cuStreamWaitEvent through the resolved CUDA driver table"
    )]
    pub(crate) fn wait(&self, event: &CudaEvent) -> Result<(), DriverError> {
        if self.ctx != event.ctx {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_CONTEXT));
        }
        self.ctx.bind_to_thread()?;
        // SAFETY: both handles belong to the same live context and outlive the call.
        check(unsafe {
            (self.ctx.api.stream_wait_event)(
                self.cu_stream,
                event.cu_event,
                sys::CU_EVENT_WAIT_DEFAULT,
            )
        })
    }
}

/// Owned CUDA event handle used to synchronize stream copies and host buffers.
pub(crate) struct CudaEvent {
    cu_event: sys::CUevent,
    ctx: Arc<CudaContext>,
}

impl fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaEvent")
            .field("cu_event", &self.cu_event)
            .finish_non_exhaustive()
    }
}

// SAFETY: CUDA event handles are thread-safe when the owning context is bound
// before each driver call.
#[allow(
    unsafe_code,
    reason = "CUevent is a raw pointer not auto-Send; driver calls bind the context per thread"
)]
unsafe impl Send for CudaEvent {}

// SAFETY: see `Send` impl above.
#[allow(
    unsafe_code,
    reason = "CUevent is a raw pointer not auto-Sync; driver calls bind the context per thread"
)]
unsafe impl Sync for CudaEvent {}

impl Drop for CudaEvent {
    #[allow(
        unsafe_code,
        reason = "destroys an owned CUDA event handle via cuEventDestroy_v2"
    )]
    fn drop(&mut self) {
        if !self.cu_event.is_null() {
            let bind = self.ctx.bind_raw();
            self.ctx.record_err(&bind);
            if bind.is_err() {
                return;
            }
            // SAFETY: `self.cu_event` was created by `cuEventCreate` and is owned here.
            self.ctx.record_err(&check(unsafe {
                (self.ctx.api.event_destroy)(self.cu_event)
            }));
        }
    }
}

impl CudaEvent {
    #[allow(
        unsafe_code,
        reason = "records the event on the already-bound stream without aborting on deferred drop errors"
    )]
    fn record_raw(&self, stream: &CudaStream) -> Result<(), DriverError> {
        if self.ctx != stream.ctx {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_CONTEXT));
        }
        self.ctx.bind_raw()?;
        // SAFETY: both handles belong to the same live context.
        check(unsafe { (self.ctx.api.event_record)(self.cu_event, stream.cu_stream) })
    }

    /// Captures all work currently queued on `stream` in this event.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if contexts differ, binding fails, or
    /// `cuEventRecord` fails.
    pub(crate) fn record(&self, stream: &CudaStream) -> Result<(), DriverError> {
        if self.ctx != stream.ctx {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_CONTEXT));
        }
        self.ctx.check_err()?;
        self.record_raw(stream)
    }

    #[allow(
        unsafe_code,
        reason = "waits on the event without aborting on an unrelated deferred drop error"
    )]
    fn synchronize_raw(&self) -> Result<(), DriverError> {
        self.ctx.bind_raw()?;
        // SAFETY: `self.cu_event` is a live event owned by this wrapper.
        check(unsafe { (self.ctx.api.event_synchronize)(self.cu_event) })
    }

    /// Waits for all work captured by this event to complete.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if context binding or `cuEventSynchronize` fails.
    pub(crate) fn synchronize(&self) -> Result<(), DriverError> {
        self.ctx.check_err()?;
        self.synchronize_raw()
    }
}

/// Zero-initialized write-combined pinned host byte buffer with completion event.
///
/// If an async H2D copy fails to record its completion event *and* the fallback
/// stream synchronize also fails, the buffer is quarantined so `Drop` leaves it
/// allocated instead of freeing memory a queued DMA may still read.
pub(crate) struct PinnedHostSlice {
    ptr: NonNull<u8>,
    len: usize,
    event: CudaEvent,
    quarantined: AtomicBool,
}

impl fmt::Debug for PinnedHostSlice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedHostSlice")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("quarantined", &self.quarantined.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

// SAFETY: `ptr` is uniquely owned host memory synchronized through `event`
// before host access or deallocation.
#[allow(
    unsafe_code,
    reason = "NonNull<u8> is not auto-Send; ownership is unique and synchronized via CudaEvent"
)]
unsafe impl Send for PinnedHostSlice {}

// Deliberately no `Sync` impl: `upload_to_device_async(&self)` mutates the
// single completion `event` (a second `cuEventRecord` overwrites the first
// capture), so sharing `&PinnedHostSlice` between threads could let one
// thread host-mutate or free the buffer while another thread's DMA still
// reads it. Callers move the slice by value (`Send`) instead.

impl Drop for PinnedHostSlice {
    #[allow(
        unsafe_code,
        reason = "waits on the DMA completion event before freeing cuMemHostAlloc memory"
    )]
    fn drop(&mut self) {
        if self.quarantined.load(Ordering::Acquire) {
            return;
        }
        if let Err(sync_err) = self.event.synchronize_raw() {
            // An unconfirmed wait cannot prove an async DMA has stopped reading
            // this buffer; record the failure and keep it leaked rather than
            // risking host UAF.
            self.event.ctx.record_err(&Err(sync_err));
            return;
        }
        // SAFETY: `ptr` came from `cuMemHostAlloc` and the synchronize above
        // confirmed no queued DMA still reads it.
        self.event.ctx.record_err(&unsafe {
            self.event
                .ctx
                .free_host_raw(self.ptr.as_ptr().cast::<c_void>())
        });
    }
}

impl PinnedHostSlice {
    /// Length of the pinned allocation in bytes.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Waits for any queued DMA reading this buffer, then returns a mutable view.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if the buffer is quarantined or event sync fails.
    #[allow(
        unsafe_code,
        reason = "exposes initialized pinned host memory after synchronizing its completion event"
    )]
    pub(crate) fn as_mut_slice(&mut self) -> Result<&mut [u8], DriverError> {
        if self.quarantined.load(Ordering::Acquire) {
            return Err(DriverError::InvalidState(
                "pinned host buffer was quarantined after an unconfirmed DMA",
            ));
        }
        self.event.synchronize()?;
        // SAFETY: `alloc_zeroed_pinned` initialized all `len` bytes, `self` is
        // uniquely borrowed, and `event.synchronize()` proved no DMA reads it.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) })
    }

    /// Queues an async H2D copy from this pinned buffer to `dst` on `stream`
    /// and records `self.event` so the host cannot overwrite or free it early.
    ///
    /// # Safety
    ///
    /// `dst` must be a valid device allocation on `stream`'s context with at
    /// least `dst_len` writable bytes that stays live until `stream` completes.
    ///
    /// # Errors
    ///
    /// Returns [`DriverError`] if the buffer is quarantined, overflows
    /// `dst_len`, belongs to another context, or if the wait/copy/record fails.
    /// If the copy or `cuEventRecord` fails (the copy may already be
    /// queued), `stream` is synchronized; if that sync also fails, this
    /// buffer is quarantined.
    #[allow(
        unsafe_code,
        reason = "queues an async CUDA H2D copy from initialized pinned memory protected by self.event"
    )]
    pub(crate) unsafe fn upload_to_device_async(
        &self,
        stream: &CudaStream,
        dst: CUdeviceptr,
        dst_len: usize,
    ) -> Result<(), DriverError> {
        if self.quarantined.load(Ordering::Acquire) {
            return Err(DriverError::InvalidState(
                "pinned host buffer was quarantined after an unconfirmed DMA",
            ));
        }
        if self.len > dst_len {
            return Err(DriverError::Cuda(CUDA_ERROR_INVALID_VALUE));
        }
        stream.wait(&self.event)?;
        // SAFETY: caller guarantees `dst` holds at least `dst_len >= self.len`
        // bytes on `stream`'s context, and `self.event` below keeps `self.ptr`
        // untouched until the copy completes.
        let copy = unsafe {
            result::memcpy_htod_async_raw(
                &self.event.ctx,
                dst,
                self.ptr.as_ptr().cast::<c_void>(),
                self.len,
                stream,
            )
        };
        // A copy error may belong to an earlier async launch, so it does not
        // prove this DMA was rejected; treat copy and record errors alike.
        if let Err(upload_err) = copy.and_then(|()| self.event.record_raw(stream)) {
            // The DMA may already be queued on `stream` without an event
            // protecting `self.ptr`. Wait for the stream to finish; if that
            // fails too, quarantine the buffer so `Drop` never frees it
            // under the DMA.
            if let Err(sync_err) = stream.synchronize_raw() {
                self.quarantined.store(true, Ordering::Release);
                return Err(DriverError::UploadUnconfirmed {
                    record: Box::new(upload_err),
                    sync: Box::new(sync_err),
                });
            }
            return Err(upload_err);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CUDA_ERROR_INVALID_VALUE, CudaContext, DriverError, result,
        sys::{
            CU_EVENT_WAIT_DEFAULT, CU_MEMHOSTALLOC_WRITECOMBINED, CU_STREAM_NON_BLOCKING,
            CUevent_flags,
        },
    };

    #[test]
    fn cuda_driver_abi_constants_match_header() {
        assert_eq!(CU_MEMHOSTALLOC_WRITECOMBINED, 4);
        assert_eq!(CU_STREAM_NON_BLOCKING, 1);
        assert_eq!(CU_EVENT_WAIT_DEFAULT, 0);
        assert_eq!(CUevent_flags::CU_EVENT_BLOCKING_SYNC as u32, 1);
        assert_eq!(CUevent_flags::CU_EVENT_DISABLE_TIMING as u32, 2);
    }

    #[test]
    fn driver_error_display_covers_all_variants() {
        assert_eq!(
            DriverError::LibraryMissing("missing libcuda".to_owned()).to_string(),
            "missing libcuda"
        );
        assert_eq!(
            DriverError::SymbolMissing("missing cuInit".to_owned()).to_string(),
            "missing cuInit"
        );
        assert_eq!(
            DriverError::InvalidState("quarantined").to_string(),
            "quarantined"
        );
        let text = DriverError::Cuda(CUDA_ERROR_INVALID_VALUE).to_string();
        assert!(
            text.contains("CUDA_ERROR_INVALID_VALUE"),
            "unexpected error display: {text}"
        );
        let unconfirmed = DriverError::UploadUnconfirmed {
            record: Box::new(DriverError::Cuda(CUDA_ERROR_INVALID_VALUE)),
            sync: Box::new(DriverError::Cuda(201)),
        }
        .to_string();
        assert!(unconfirmed.contains("CUDA_ERROR_INVALID_VALUE"));
        assert!(unconfirmed.contains("CUDA_ERROR_INVALID_CONTEXT"));
    }

    #[test]
    fn cuda_absent_classification_skips_only_genuine_absence() {
        use super::{CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_NO_DEVICE};

        assert!(DriverError::LibraryMissing("no libcuda".to_owned()).is_cuda_absent());
        assert!(DriverError::Cuda(CUDA_ERROR_NO_DEVICE).is_cuda_absent());
        // A driver-present host with a broken binding must fail, not skip.
        assert!(!DriverError::SymbolMissing("no cuInit".to_owned()).is_cuda_absent());
        assert!(!DriverError::Cuda(CUDA_ERROR_INVALID_VALUE).is_cuda_absent());
        assert!(!DriverError::Cuda(CUDA_ERROR_INVALID_CONTEXT).is_cuda_absent());
    }

    #[test]
    #[allow(
        unsafe_code,
        reason = "exercises the in-tree CUDA driver allocation, memset, event, and pinned DMA wrappers on a live GPU"
    )]
    fn context_stream_event_and_pinned_upload_roundtrip() -> Result<(), DriverError> {
        let ctx = match CudaContext::new(0) {
            Ok(ctx) => ctx,
            Err(err) if err.is_cuda_absent() => return Ok(()),
            Err(err) => return Err(err),
        };
        assert_ne!(ctx.name()?, "");
        assert!(!ctx.cu_ctx().is_null());
        ctx.bind_to_thread()?;

        assert!(matches!(CudaContext::new(999), Err(DriverError::Cuda(_))));
        assert!(matches!(
            ctx.alloc_zeroed_pinned(0),
            Err(DriverError::Cuda(CUDA_ERROR_INVALID_VALUE))
        ));

        let default_stream = ctx.default_stream();
        assert!(default_stream.cu_stream().is_null());
        let stream = ctx.new_stream()?;
        assert!(!stream.cu_stream().is_null());

        let event = ctx.new_event(Some(CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        event.record(&stream)?;
        stream.wait(&event)?;
        event.synchronize()?;

        let mut pinned = ctx.alloc_zeroed_pinned(64)?;
        let slice = pinned.as_mut_slice()?;
        assert!(slice.iter().all(|&byte| byte == 0));
        slice[0] = 0xAB;
        slice[63] = 0xCD;

        // SAFETY: `dev_ptr` is allocated for 64 bytes on `ctx` and freed only
        // after `stream.synchronize()` confirms both memset and H2D completed.
        let dev_ptr = unsafe { result::malloc_sync(&ctx, 64)? };
        let op_res = (|| -> Result<(), DriverError> {
            unsafe { result::memset_d8_async(dev_ptr, 0, 64, &stream)? };
            // Rejecting an oversized upload must fail before touching the stream
            // or quarantining the pinned slice.
            assert!(matches!(
                unsafe { pinned.upload_to_device_async(&stream, dev_ptr, 32) },
                Err(DriverError::Cuda(CUDA_ERROR_INVALID_VALUE))
            ));
            unsafe { pinned.upload_to_device_async(&stream, dev_ptr, 64)? };
            stream.synchronize()?;
            pinned.as_mut_slice()?;
            Ok(())
        })();
        let sync_res = stream.synchronize();
        let free_res = if sync_res.is_ok() {
            unsafe { result::free_sync(&ctx, dev_ptr) }
        } else {
            Ok(())
        };
        op_res?;
        sync_res?;
        free_res?;
        ctx.check_err()?;
        Ok(())
    }
}
