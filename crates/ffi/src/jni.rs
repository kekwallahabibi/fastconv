//! Explicit JNI and C-ABI scaffolding for the in-tree binding layer.
//!
//! This module replaces the generated `UniFFI` scaffolding: Kotlin calls one
//! JNI entry point (`NativeBridge.nativeDispatch`) with a JSON request and
//! an optional observer object; plain C callers use
//! [`fastconv_ffi_invoke`] with the same JSON. The JVM function tables are
//! walked through the standard `JNINativeInterface_` / `JNIInvokeInterface_`
//! slot order (verified against the Android NDK `jni.h`); only the slots
//! used here are typed.
//!
//! Observer callbacks run on whatever thread the pipeline reports progress
//! from, so each callback attaches to the JVM on that thread
//! (`GetEnv` → `AttachCurrentThread` when detached, detached again after)
//! and invokes the Kotlin adapter through a global reference that lives
//! exactly for the duration of the JNI call. Exceptions thrown by the
//! Kotlin observer are cleared at the boundary: letting one escape into a
//! Rust worker would poison the JVM thread state, and the engine's own
//! observer (atomics + `StateFlow`) does not throw in practice.
#![allow(
    unsafe_code,
    reason = "JNI/C-ABI boundary: JVM function-table slots and caller-owned strings are unsafe by definition; this module is the crate's documented FFI exception, replacing the former UniFFI-generated scaffolding"
)]

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use crate::bridge::{dispatch, error_json};
use crate::json::MAX_REQUEST_BYTES;
use crate::{FfiError, FfiExecutionObserver};

/// `JNIEnv*`: pointer to the per-thread function table.
type JniEnv = *mut *const c_void;
/// `JavaVM*`: pointer to the VM function table.
type JavaVm = *mut *const c_void;
type JObject = *mut c_void;
type JString = *mut c_void;
type JMethodId = *mut c_void;

type GetJavaVmFn = extern "C" fn(JniEnv, *mut JavaVm) -> i32;
type GetEnvFn = extern "C" fn(JavaVm, *mut JniEnv, i32) -> i32;
type AttachCurrentThreadFn = extern "C" fn(JavaVm, *mut JniEnv, *mut c_void) -> i32;
type DetachCurrentThreadFn = extern "C" fn(JavaVm) -> i32;
type NewGlobalRefFn = extern "C" fn(JniEnv, JObject) -> JObject;
type DeleteGlobalRefFn = extern "C" fn(JniEnv, JObject);
type DeleteLocalRefFn = extern "C" fn(JniEnv, JObject);
type GetObjectClassFn = extern "C" fn(JniEnv, JObject) -> JObject;
type GetMethodIdFn = extern "C" fn(JniEnv, JObject, *const c_char, *const c_char) -> JMethodId;
type CallVoidMethodAFn = extern "C" fn(JniEnv, JObject, JMethodId, *const JValue);
type CallBooleanMethodAFn = extern "C" fn(JniEnv, JObject, JMethodId, *const JValue) -> u8;
type ExceptionCheckFn = extern "C" fn(JniEnv) -> u8;
type ExceptionClearFn = extern "C" fn(JniEnv);
type NewStringUtfFn = extern "C" fn(JniEnv, *const c_char) -> JString;
type GetStringUtfLengthFn = extern "C" fn(JniEnv, JString) -> i32;
type GetStringUtfCharsFn = extern "C" fn(JniEnv, JString, *mut u8) -> *const c_char;
type ReleaseStringUtfCharsFn = extern "C" fn(JniEnv, JString, *const c_char);

// JNINativeInterface_ slot indices (jni.h order, GetVersion = 4).
const IDX_EXCEPTION_CLEAR: usize = 17;
const IDX_NEW_GLOBAL_REF: usize = 21;
const IDX_DELETE_GLOBAL_REF: usize = 22;
const IDX_DELETE_LOCAL_REF: usize = 23;
const IDX_GET_OBJECT_CLASS: usize = 31;
const IDX_GET_METHOD_ID: usize = 33;
const IDX_CALL_BOOLEAN_METHOD_A: usize = 39;
const IDX_CALL_VOID_METHOD_A: usize = 63;
const IDX_NEW_STRING_UTF: usize = 167;
const IDX_GET_STRING_UTF_LENGTH: usize = 168;
const IDX_GET_STRING_UTF_CHARS: usize = 169;
const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
const IDX_GET_JAVA_VM: usize = 219;
const IDX_EXCEPTION_CHECK: usize = 228;

// JNIInvokeInterface_ slot indices (DestroyJavaVM = 3).
const VM_ATTACH_CURRENT_THREAD: usize = 4;
const VM_DETACH_CURRENT_THREAD: usize = 5;
const VM_GET_ENV: usize = 6;

const JNI_OK: i32 = 0;
const JNI_EDETACHED: i32 = -2;
const JNI_VERSION_1_6: i32 = 0x0001_0006;

/// JNI `jvalue` union (always pointer-sized).
#[repr(C)]
union JValue {
    z: u8,
    b: i8,
    c: u16,
    s: i16,
    i: i32,
    j: i64,
    f: f32,
    d: f64,
    l: JObject,
}

/// Reads one typed function pointer out of a JVM function table.
///
/// # Safety
///
/// `table` must point at a live JNI/JVM function table and `index` must be
/// the slot of the requested function in the standard table order.
unsafe fn table_fn<T>(table: *const c_void, index: usize) -> T {
    // SAFETY: the caller guarantees the table layout; slots are pointer-sized.
    let slot = unsafe { table.cast::<*const c_void>().add(index).read() };
    let slot_copy = slot;
    // SAFETY: function pointers and data pointers share the target pointer
    // size, and the slot value is only ever invoked through the typed
    // signature this function is instantiated with.
    #[allow(
        clippy::wrong_transmute,
        reason = "slot values are function pointers of pointer size, verified by the table layout"
    )]
    unsafe {
        std::mem::transmute_copy::<*const c_void, T>(&slot_copy)
    }
}

/// Clears a pending JVM exception, if any, so the thread returns to Rust in
/// a usable state.
///
/// # Safety
///
/// `env` must be a live `JNIEnv` for the current thread.
unsafe fn clear_pending_exception(env: JniEnv) -> bool {
    // SAFETY: the caller guarantees `env` is live for this thread.
    let check: ExceptionCheckFn = unsafe { table_fn(*env, IDX_EXCEPTION_CHECK) };
    if check(env) == 0 {
        return false;
    }
    // SAFETY: same guarantee as above.
    let clear: ExceptionClearFn = unsafe { table_fn(*env, IDX_EXCEPTION_CLEAR) };
    clear(env);
    true
}

/// Builds a Java string from ASCII JSON text.
///
/// # Safety
///
/// `env` may be null (returns null); otherwise it must be a live `JNIEnv`
/// for the current thread. `text` must not contain interior NUL bytes —
/// every JSON string this crate produces escapes them.
unsafe fn new_jstring(env: JniEnv, text: &str) -> JString {
    if env.is_null() {
        return ptr::null_mut();
    }
    let Ok(c_text) = CString::new(text) else {
        return ptr::null_mut();
    };
    // SAFETY: `env` is live and `c_text` is a valid NUL-terminated string.
    let new_string: NewStringUtfFn = unsafe { table_fn(*env, IDX_NEW_STRING_UTF) };
    new_string(env, c_text.as_ptr())
}

/// Copies a Java string into a Rust `String`, byte-capped before copying.
///
/// # Safety
///
/// `env` and (when non-null) `js` must be a live `JNIEnv` and string for
/// the current thread.
unsafe fn read_jstring(env: JniEnv, js: JString) -> Result<String, String> {
    if js.is_null() {
        return Err("null request string".to_owned());
    }
    // SAFETY: the caller guarantees both handles are live.
    let length_fn: GetStringUtfLengthFn = unsafe { table_fn(*env, IDX_GET_STRING_UTF_LENGTH) };
    let utf_len = length_fn(env, js);
    if utf_len < 0 || usize::try_from(utf_len).unwrap_or(usize::MAX) > MAX_REQUEST_BYTES {
        return Err(format!(
            "request exceeds the maximum size of {MAX_REQUEST_BYTES} bytes"
        ));
    }
    // SAFETY: same guarantee; passing null for the is-copy out-param is allowed.
    let chars_fn: GetStringUtfCharsFn = unsafe { table_fn(*env, IDX_GET_STRING_UTF_CHARS) };
    let chars = chars_fn(env, js, ptr::null_mut());
    if chars.is_null() {
        // SAFETY: `env` is live; clears the pending OutOfMemoryError if set.
        unsafe { clear_pending_exception(env) };
        return Err("could not read request string".to_owned());
    }
    // SAFETY: JNI guarantees a NUL-terminated modified-UTF-8 buffer; the
    // length was capped above through GetStringUTFLength.
    let copied = unsafe { CStr::from_ptr(chars) }.to_bytes().to_vec();
    // SAFETY: `chars` came from GetStringUTFChars for this string.
    let release_fn: ReleaseStringUtfCharsFn =
        unsafe { table_fn(*env, IDX_RELEASE_STRING_UTF_CHARS) };
    release_fn(env, js, chars);
    decode_modified_utf8(&copied)
}

/// Decodes JNI modified UTF-8 (the `GetStringUTFChars` encoding): like
/// UTF-8, except NUL is `C0 80`, there are no 4-byte sequences, and
/// astral characters arrive as CESU-8 surrogate pairs. The Kotlin encoder
/// emits pure-ASCII JSON, so this matters for direct JNI callers whose
/// raw strings contain astral characters or embedded NUL.
fn decode_modified_utf8(bytes: &[u8]) -> Result<String, String> {
    fn cont(bytes: &[u8], index: usize) -> Result<u32, String> {
        let byte = bytes
            .get(index)
            .copied()
            .ok_or_else(|| "truncated modified UTF-8 sequence".to_owned())?;
        if !(0x80..0xC0).contains(&byte) {
            return Err("invalid modified UTF-8 continuation byte".to_owned());
        }
        Ok(u32::from(byte & 0x3F))
    }
    let invalid = |what: &str| format!("request string is not valid modified UTF-8: {what}");
    let mut out = String::with_capacity(bytes.len());
    let mut index = 0_usize;
    while index < bytes.len() {
        let first = bytes[index];
        match first {
            0x01..=0x7F => {
                out.push(char::from(first));
                index = index.saturating_add(1);
            }
            0xC0..=0xDF => {
                let second_at = index.saturating_add(1);
                let value = (u32::from(first & 0x1F) << 6) | cont(bytes, second_at)?;
                // `C0 80` is the modified-UTF-8 NUL; every other overlong
                // two-byte form is rejected.
                if value < 0x80 && !(first == 0xC0 && bytes.get(second_at) == Some(&0x80)) {
                    return Err(invalid("overlong two-byte sequence"));
                }
                out.push(char::from_u32(value).ok_or_else(|| invalid("invalid code point"))?);
                index = index.saturating_add(2);
            }
            0xE0..=0xEF => {
                let read_unit = |at: usize| -> Result<u32, String> {
                    let b0 = u32::from(
                        *bytes
                            .get(at)
                            .ok_or_else(|| invalid("truncated three-byte sequence"))?,
                    );
                    Ok(((b0 & 0x0F) << 12)
                        | (cont(bytes, at.saturating_add(1))? << 6)
                        | cont(bytes, at.saturating_add(2))?)
                };
                let unit = read_unit(index)?;
                if unit < 0x800 {
                    return Err(invalid("overlong three-byte sequence"));
                }
                if (0xD800..0xDC00).contains(&unit) {
                    // High surrogate: a low-surrogate triple must follow.
                    let low_at = index.saturating_add(3);
                    if !matches!(bytes.get(low_at), Some(0xE0..=0xEF)) {
                        return Err(invalid("unpaired high surrogate"));
                    }
                    let low = read_unit(low_at)?;
                    if !(0xDC00..0xE000).contains(&low) {
                        return Err(invalid("unpaired high surrogate"));
                    }
                    let combined = 0x1_0000 + ((unit - 0xD800) << 10) + (low - 0xDC00);
                    out.push(
                        char::from_u32(combined).ok_or_else(|| invalid("invalid code point"))?,
                    );
                    index = index.saturating_add(6);
                } else if (0xDC00..0xE000).contains(&unit) {
                    return Err(invalid("unpaired low surrogate"));
                } else {
                    out.push(char::from_u32(unit).ok_or_else(|| invalid("invalid code point"))?);
                    index = index.saturating_add(3);
                }
            }
            _ => return Err(invalid("unexpected leading byte")),
        }
    }
    Ok(out)
}

/// A `JniObserver` handle triple that is safe to share between threads:
/// the `JavaVM*` and global references are process-wide thread-safe
/// handles, and method IDs are immutable for the class lifetime.
///
/// # Safety
///
/// The wrapped pointer must come from the corresponding JNI call and stay
/// valid for the observer's lifetime; global references and the VM handle
/// satisfy this for the duration of one JNI entry call.
struct JniPtr(*mut c_void);

// SAFETY: see the type documentation — the handle provenance guarantees
// thread-safe shared use; the per-thread `JNIEnv` is attached on demand.
unsafe impl Send for JniPtr {}
// SAFETY: see above.
unsafe impl Sync for JniPtr {}

/// Observer bridge forwarding pipeline callbacks to the Kotlin adapter.
struct JniObserver {
    vm: JniPtr,
    global: JniPtr,
    on_progress: JniPtr,
    is_cancelled: JniPtr,
}

impl JniObserver {
    /// Creates the bridge for one JNI call, keeping the observer alive via
    /// a global reference that the caller deletes after dispatch.
    ///
    /// # Safety
    ///
    /// `env` must be a live `JNIEnv` for the current thread and `observer`
    /// a live object reference owned by the caller for this call.
    unsafe fn new(env: JniEnv, observer: JObject) -> Result<Self, String> {
        // SAFETY: the caller guarantees `env` is live.
        let get_vm: GetJavaVmFn = unsafe { table_fn(*env, IDX_GET_JAVA_VM) };
        let mut vm: JavaVm = ptr::null_mut();
        if get_vm(env, ptr::from_mut(&mut vm)) != JNI_OK || vm.is_null() {
            return Err("could not obtain the JavaVM handle".to_owned());
        }
        // SAFETY: `env` is live; the returned global ref is deleted by the caller.
        let new_global: NewGlobalRefFn = unsafe { table_fn(*env, IDX_NEW_GLOBAL_REF) };
        let global = new_global(env, observer);
        if global.is_null() {
            // SAFETY: `env` is live.
            unsafe { clear_pending_exception(env) };
            return Err("could not create a global observer reference".to_owned());
        }
        let fail = |env: JniEnv, global: JObject, reason: &str| -> String {
            // SAFETY: `env`/`global` are live per the caller contract above.
            unsafe { clear_pending_exception(env) };
            // SAFETY: same.
            let delete_global: DeleteGlobalRefFn = unsafe { table_fn(*env, IDX_DELETE_GLOBAL_REF) };
            delete_global(env, global);
            reason.to_owned()
        };
        // SAFETY: `env` is live and `global` is a valid global reference.
        let get_class: GetObjectClassFn = unsafe { table_fn(*env, IDX_GET_OBJECT_CLASS) };
        let class = get_class(env, global);
        if class.is_null() {
            return Err(fail(env, global, "could not read the observer class"));
        }
        // SAFETY: `env` is live and `class` is a valid local reference.
        let get_method: GetMethodIdFn = unsafe { table_fn(*env, IDX_GET_METHOD_ID) };
        // A failed lookup leaves a pending exception, and JNI forbids calling
        // most functions (including the next `GetMethodID`) until it is
        // cleared — so bail out between lookups instead of batching them.
        let on_progress = get_method(env, class, c"onProgress".as_ptr(), c"(JJZ)V".as_ptr());
        if on_progress.is_null() {
            // SAFETY: `class` is a local reference owned by this call.
            let delete_local: DeleteLocalRefFn = unsafe { table_fn(*env, IDX_DELETE_LOCAL_REF) };
            delete_local(env, class);
            return Err(fail(
                env,
                global,
                "observer does not expose onProgress(Long,Long,Boolean)",
            ));
        }
        let is_cancelled = get_method(env, class, c"isCancelled".as_ptr(), c"()Z".as_ptr());
        // SAFETY: `class` is a local reference owned by this call.
        let delete_local: DeleteLocalRefFn = unsafe { table_fn(*env, IDX_DELETE_LOCAL_REF) };
        delete_local(env, class);
        if is_cancelled.is_null() {
            return Err(fail(env, global, "observer does not expose isCancelled()"));
        }
        Ok(Self {
            vm: JniPtr(vm.cast::<c_void>()),
            global: JniPtr(global),
            on_progress: JniPtr(on_progress),
            is_cancelled: JniPtr(is_cancelled),
        })
    }

    /// Runs `call` with a `JNIEnv` for the current thread, attaching when
    /// the thread is not yet attached to the VM. A thread attached here
    /// stays attached until it exits (`AttachedVm` detaches from its
    /// thread-local destructor): pipeline workers poll `is_cancelled` in
    /// hot loops, and attach/detach per poll would churn a Java `Thread`
    /// peer on every call.
    fn with_env<R>(&self, call: impl FnOnce(JniEnv) -> R) -> Option<R> {
        // `self.vm` holds the JavaVM handle returned by GetJavaVM.
        let vm_handle = self.vm.0.cast::<*const c_void>().cast_mut();
        // SAFETY: the VM handle came from GetJavaVM and the VM outlives the
        // JNI call that created this observer, so its table is dereferenceable.
        let table: *const c_void = unsafe { *vm_handle }.cast::<c_void>();
        // SAFETY: the slot index is the GetEnv slot of JNIInvokeInterface_.
        let get_env: GetEnvFn = unsafe { table_fn(table, VM_GET_ENV) };
        let mut env: JniEnv = ptr::null_mut();
        let rc = get_env(vm_handle, ptr::from_mut(&mut env), JNI_VERSION_1_6);
        if rc == JNI_OK && !env.is_null() {
            return Some(call(env));
        }
        if rc != JNI_EDETACHED {
            return None;
        }
        // SAFETY: same table guarantee; AttachCurrentThread is the slot 4 fn.
        let attach: AttachCurrentThreadFn = unsafe { table_fn(table, VM_ATTACH_CURRENT_THREAD) };
        if attach(vm_handle, ptr::from_mut(&mut env), ptr::null_mut()) != JNI_OK || env.is_null() {
            return None;
        }
        // Keep the attachment for this thread's lifetime; the guard's
        // destructor detaches when the thread exits.
        ATTACHED_VM.with(|slot| {
            *slot.borrow_mut() = Some(AttachedVm(vm_handle.cast::<c_void>()));
        });
        Some(call(env))
    }
}

/// A `JavaVM*` attachment owned by one thread; detaches on thread exit.
struct AttachedVm(*mut c_void);

thread_local! {
    static ATTACHED_VM: RefCell<Option<AttachedVm>> = const { RefCell::new(None) };
}

impl Drop for AttachedVm {
    fn drop(&mut self) {
        let vm_handle = self.0.cast::<*const c_void>().cast_mut();
        if vm_handle.is_null() {
            return;
        }
        // SAFETY: the handle came from `GetJavaVM` on a thread this guard
        // attached; the table layout is the standard JNIInvokeInterface_,
        // and detach runs on that same thread from the thread-local
        // destructor.
        let table: *const c_void = unsafe { *vm_handle }.cast::<c_void>();
        // SAFETY: DetachCurrentThread is slot 5 of JNIInvokeInterface_.
        let detach: DetachCurrentThreadFn = unsafe { table_fn(table, VM_DETACH_CURRENT_THREAD) };
        detach(vm_handle);
    }
}

impl Drop for JniObserver {
    fn drop(&mut self) {
        let global = std::mem::replace(&mut self.global.0, ptr::null_mut());
        if global.is_null() {
            return;
        }
        // The observer box is dropped on the thread that made the JNI call
        // (still inside `nativeDispatch`), so an env is available via
        // `with_env`; if even that fails there is nothing safe left to do
        // with the handle.
        let _ = self.with_env(|env| {
            // SAFETY: `env` is attached for this thread and `global` is the
            // global reference created in `JniObserver::new`, deleted here
            // exactly once (the field is nulled above).
            let delete_global: DeleteGlobalRefFn = unsafe { table_fn(*env, IDX_DELETE_GLOBAL_REF) };
            delete_global(env, global);
        });
    }
}

impl FfiExecutionObserver for JniObserver {
    #[allow(
        clippy::cast_possible_wrap,
        reason = "the u64 bit pattern is transported through JNI jlong and reinterpreted with toULong() in Kotlin"
    )]
    fn on_progress(&self, completed: u64, total: Option<u64>) {
        let global = self.global.0;
        let method = self.on_progress.0;
        let args = [
            JValue {
                j: completed as i64,
            },
            JValue {
                j: total.unwrap_or(0) as i64,
            },
            JValue {
                z: u8::from(total.is_some()),
            },
        ];
        let _ = self.with_env(|env| {
            // SAFETY: `env` is attached for this thread; `global` is a live
            // global reference and `method` its (Long,Long,Boolean) method.
            let call: CallVoidMethodAFn = unsafe { table_fn(*env, IDX_CALL_VOID_METHOD_A) };
            call(env, global, method, args.as_ptr());
            // SAFETY: `env` is live; clears any observer exception.
            unsafe { clear_pending_exception(env) };
        });
    }

    fn is_cancelled(&self) -> bool {
        let global = self.global.0;
        let method = self.is_cancelled.0;
        self.with_env(|env| {
            // SAFETY: `env` is attached for this thread; `global` is a live
            // global reference and `method` its ()Boolean method.
            let call: CallBooleanMethodAFn = unsafe { table_fn(*env, IDX_CALL_BOOLEAN_METHOD_A) };
            let result = call(env, global, method, ptr::null());
            // SAFETY: `env` is live. A throwing observer leaves the return
            // value unspecified, so it reads as not cancelled only when no
            // exception was actually raised.
            let threw = unsafe { clear_pending_exception(env) };
            !threw && result != 0
        })
        // Fail closed: if the JVM cannot be attached, the caller's cancel
        // request can never be observed, so report cancelled instead of
        // silently running the conversion to completion.
        .unwrap_or(true)
    }
}

fn invalid_argument_response(reason: &str) -> String {
    error_json(&FfiError::InvalidArgument {
        reason: reason.to_owned(),
    })
}

/// JNI entry point behind `NativeBridge.nativeDispatch` in the Kotlin
/// binding layer (`uniffi.fastconv_ffi` package, retained so existing
/// call sites keep their imports). The `_1` is JNI's escape for the
/// underscore in `fastconv_ffi` — the JVM looks up exactly this symbol.
///
/// # Safety
///
/// Called by the JVM with a live `JNIEnv`, the `NativeBridge` singleton,
/// a non-null request string, and either a null observer or an observer
/// adapter object owned by the caller for the duration of the call.
#[unsafe(no_mangle)]
pub extern "system" fn Java_uniffi_fastconv_1ffi_NativeBridge_nativeDispatch(
    env: JniEnv,
    _this: JObject,
    request: JString,
    observer: JObject,
) -> JString {
    if env.is_null() {
        return ptr::null_mut();
    }
    // String read, observer setup and dispatch all run inside the catch:
    // nothing may unwind across `extern "system"` into the JVM. The
    // observer's global reference is released by `JniObserver`'s `Drop`
    // when the boxed observer is dropped inside dispatch, on every path.
    // SAFETY: the JVM caller guarantees live handles (see above).
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let request_text = match unsafe { read_jstring(env, request) } {
            Ok(text) => text,
            Err(err) => return invalid_argument_response(&err),
        };
        if observer.is_null() {
            return dispatch(&request_text, None);
        }
        // SAFETY: `env`/`observer` are live per the caller contract.
        match unsafe { JniObserver::new(env, observer) } {
            Ok(bridge) => dispatch(&request_text, Some(Box::new(bridge))),
            Err(err) => invalid_argument_response(&err),
        }
    }));
    let response = outcome.unwrap_or_else(|_| {
        error_json(&FfiError::Pipeline {
            reason: "native operation panicked".to_owned(),
        })
    });
    // SAFETY: `env` is live and `response` is NUL-free ASCII JSON.
    unsafe { new_jstring(env, &response) }
}

/// Version of the C-ABI defined by this module.
#[unsafe(no_mangle)]
pub extern "C" fn fastconv_ffi_abi_version() -> u32 {
    1
}

fn into_c_response(response: String) -> *mut c_char {
    // The dispatch response is JSON with every control character escaped,
    // so it can never contain an interior NUL byte.
    CString::new(response).map_or(ptr::null_mut(), CString::into_raw)
}

/// C-ABI entry point: dispatches one JSON request without an observer.
///
/// Returns a NUL-terminated JSON response owned by the caller, released
/// with [`fastconv_ffi_free_string`]. A null request yields an
/// `invalid_argument` error response (still caller-owned).
///
/// # Safety
///
/// `request` must be null or point at a live NUL-terminated UTF-8 string
/// for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fastconv_ffi_invoke(request: *const c_char) -> *mut c_char {
    // SAFETY: the callee only reads `request` under the caller's contract;
    // the catch keeps any panic from unwinding across `extern "C"`.
    let outcome = catch_unwind(AssertUnwindSafe(|| unsafe { invoke_inner(request) }));
    match outcome {
        Ok(response) => into_c_response(response),
        Err(_) => into_c_response(error_json(&FfiError::Pipeline {
            reason: "native operation panicked".to_owned(),
        })),
    }
}

/// Bounded-scan body of [`fastconv_ffi_invoke`]; see its safety contract.
///
/// # Safety
///
/// Same contract as [`fastconv_ffi_invoke`].
unsafe fn invoke_inner(request: *const c_char) -> String {
    if request.is_null() {
        return invalid_argument_response("null request");
    }
    // Scan at most cap+1 bytes for the terminator instead of constructing
    // a `CStr` over an unbounded (possibly unterminated) buffer first.
    let mut len = 0_usize;
    loop {
        // SAFETY: the caller guarantees a live NUL-terminated string; we
        // stop at the terminator or one byte past the cap, whichever is
        // first, so reads stay within cap+1 of a live buffer.
        let byte = unsafe { request.add(len).read() };
        if byte == 0 {
            break;
        }
        len = len.saturating_add(1);
        if len > MAX_REQUEST_BYTES {
            return invalid_argument_response(&format!(
                "request exceeds the maximum size of {MAX_REQUEST_BYTES} bytes"
            ));
        }
    }
    // SAFETY: the scan above found the terminator within the cap.
    let text = unsafe { CStr::from_ptr(request) };
    match std::str::from_utf8(text.to_bytes()) {
        Ok(valid) => dispatch(valid, None),
        Err(_) => invalid_argument_response("request is not valid UTF-8"),
    }
}

/// Releases a string returned by [`fastconv_ffi_invoke`].
///
/// # Safety
///
/// `ptr` must be null or a pointer previously returned by
/// `fastconv_ffi_invoke` that has not been freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fastconv_ffi_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: the caller guarantees `ptr` came from `fastconv_ffi_invoke`.
        drop(unsafe { CString::from_raw(ptr) });
    }
}

#[cfg(test)]
mod tests {
    use super::decode_modified_utf8;

    #[test]
    fn decodes_ascii_and_embedded_nul() {
        assert_eq!(
            decode_modified_utf8(b"{\"op\":1}").ok().as_deref(),
            Some("{\"op\":1}")
        );
        assert_eq!(
            decode_modified_utf8(&[b'a', 0xC0, 0x80, b'b'])
                .ok()
                .as_deref(),
            Some("a\0b")
        );
    }

    #[test]
    fn decodes_cesu8_surrogate_pairs() {
        // U+1F600 in CESU-8: ED A0 BD ED B8 80.
        let bytes = [0xED, 0xA0, 0xBD, 0xED, 0xB8, 0x80];
        assert_eq!(decode_modified_utf8(&bytes).ok().as_deref(), Some("😀"));
    }

    #[test]
    fn rejects_lone_surrogates_overlong_and_four_byte_forms() {
        assert!(decode_modified_utf8(&[0xED, 0xA0, 0xBD, b'x']).is_err());
        assert!(decode_modified_utf8(&[0xED, 0xB8, 0x80]).is_err());
        assert!(decode_modified_utf8(&[0xC0, 0x81]).is_err());
        assert!(decode_modified_utf8(&[0xF0, 0x9F, 0x98, 0x80]).is_err());
        assert!(decode_modified_utf8(&[0xE2, 0x82]).is_err());
    }
}
