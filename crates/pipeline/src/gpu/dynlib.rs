//! In-tree dynamic library loading for the optional GPU FFI boundaries.
//!
//! This replaces the `libloading` crate for the only surface fastconv uses:
//! `dlopen`/`dlsym`/`dlclose` on Unix (NVIDIA driver libraries for NVDEC/NVENC
//! and the Android `MediaCodec` NDK libraries). The module is compiled only for
//! builds that enable those backends, so default builds keep
//! `forbid(unsafe_code)`.

use std::fmt;
use std::marker::PhantomData;
use std::ops::Deref;
use std::ptr::NonNull;

#[cfg(unix)]
use std::ffi::{CStr, CString, c_char, c_int, c_void};

/// Why a dynamic library could not be loaded or a symbol resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    not(unix),
    allow(
        dead_code,
        reason = "the non-Unix stub only ever constructs UnsupportedPlatform"
    )
)]
pub(crate) enum Error {
    /// The library or symbol name was empty or contained a NUL byte; carries
    /// the rejected name for context.
    InvalidName(String),
    /// `dlopen` failed; carries the captured `dlerror` message.
    LoadFailed(String),
    /// `dlsym` failed or returned a null address; carries the `dlerror` text.
    SymbolFailed(String),
    /// This platform has no dynamic loader implementation compiled in.
    #[cfg_attr(
        unix,
        allow(
            dead_code,
            reason = "constructed only by the non-Unix stub that mirrors the Unix API"
        )
    )]
    UnsupportedPlatform,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName(message) => {
                write!(f, "invalid library or symbol name: {message}")
            }
            Self::LoadFailed(message) => write!(f, "failed to load library: {message}"),
            Self::SymbolFailed(message) => write!(f, "failed to resolve symbol: {message}"),
            Self::UnsupportedPlatform => {
                f.write_str("dynamic library loading is not supported on this platform")
            }
        }
    }
}

impl std::error::Error for Error {}

/// One resolved symbol borrowing the [`Library`] it was resolved from.
///
/// The `PhantomData<&'lib T>` marker ties the symbol to a borrow of the
/// library, so the library cannot be closed while the symbol is alive.
#[cfg_attr(
    not(unix),
    allow(
        dead_code,
        reason = "the non-unix stub only keeps the API compiling; a Symbol is never constructed there"
    )
)]
pub(crate) struct Symbol<'lib, T> {
    ptr: NonNull<T>,
    _marker: PhantomData<&'lib T>,
}

impl<T> Deref for Symbol<'_, T> {
    type Target = T;

    #[allow(
        unsafe_code,
        reason = "reinterpreting a dlsym-resolved address as the caller-declared symbol type is the unsafe step guarded by Library::get's contract"
    )]
    fn deref(&self) -> &Self::Target {
        // The loader returns the symbol's address; for the function-pointer
        // types used here that address *is* the value of `T`, so the pointer
        // value itself is reinterpreted, never dereferenced.
        // SAFETY: `Library::get` requires `T` to be the symbol's real C
        // signature (a pointer-sized function pointer), so reading `T` from
        // the pointer-sized, 8-aligned `ptr` is in bounds and yields a valid
        // non-null function pointer.
        unsafe { &*std::ptr::from_ref(&self.ptr).cast::<T>() }
    }
}

/// A dynamically loaded library, closed exactly once on drop.
///
/// Deliberately not `Clone`: a single owner holds and closes the handle.
pub(crate) struct Library {
    #[cfg(unix)]
    handle: NonNull<c_void>,
}

// SAFETY: the handle is an opaque token from `dlopen`; the loader serialises
// its own state internally and `dlopen`/`dlsym`/`dlclose` are thread-safe. The
// handle is never dereferenced or mutated through this type. Required because
// the API tables are stored in `OnceLock`s shared across threads.
#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "NonNull<c_void> is not automatically Send; the handle is an opaque thread-safe loader token"
)]
unsafe impl Send for Library {}

// SAFETY: see the `Send` impl above: shared access only performs thread-safe
// loader calls (`dlsym`), and `dlclose` runs from the exclusive owner's drop.
#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "NonNull<c_void> is not automatically Sync; the handle is an opaque thread-safe loader token"
)]
unsafe impl Sync for Library {}

#[cfg(unix)]
impl Drop for Library {
    #[allow(
        unsafe_code,
        reason = "dlclose is the C ABI call that releases the raw loader handle owned by this type"
    )]
    fn drop(&mut self) {
        // `dlclose` only fails for an invalid handle or live references, and a
        // `Drop` cannot propagate a result. Ignoring the status mirrors the
        // previous libloading behavior; the `Symbol` borrow keeps callers from
        // holding symbols past this close.
        let _status = unsafe { dlclose(self.handle.as_ptr()) };
    }
}

// The loader entry points are declared once for every Unix target (Linux,
// Android, Darwin). glibc merged libdl into libc in 2.34 but the -ldl stub
// still links; Android ships a libdl.so stub; Apple platforms have no libdl.
#[cfg(unix)]
#[cfg_attr(all(unix, not(target_vendor = "apple")), link(name = "dl"))]
#[allow(
    unsafe_code,
    reason = "declaring the C loader entry points is inherently unsafe; every call site in this module is audited"
)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

/// Resolve every symbol eagerly so a missing one fails at load time.
///
/// 32-bit Android (bionic LP32) is the exception: it defines `RTLD_NOW` as `0`
/// and `RTLD_GLOBAL` as `2`, so the usual value would request global binding.
#[cfg(all(unix, not(all(target_os = "android", target_pointer_width = "32"))))]
const RTLD_NOW: c_int = 2;
/// bionic's LP32 `RTLD_NOW` (see above).
#[cfg(all(unix, target_os = "android", target_pointer_width = "32"))]
const RTLD_NOW: c_int = 0;
/// Keep this library's symbols out of global resolution.
///
/// Every Darwin target defines `RTLD_LOCAL` as `0x4`; Linux and Android
/// (bionic) use `0`.
#[cfg(all(unix, target_vendor = "apple"))]
const RTLD_LOCAL: c_int = 4;
/// Keep this library's symbols out of global resolution (the Linux/Android
/// default, made explicit so the behavior is identical).
#[cfg(all(unix, not(target_vendor = "apple")))]
const RTLD_LOCAL: c_int = 0;

#[cfg(unix)]
impl Library {
    /// Loads `path` with `dlopen(RTLD_NOW | RTLD_LOCAL)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidName`] when `path` is empty or contains a NUL
    /// byte, and [`Error::LoadFailed`] carrying the captured `dlerror` message
    /// when the library cannot be loaded.
    #[allow(
        unsafe_code,
        reason = "dlopen is a C ABI call; the CString pointer is valid for the call and the returned handle is null-checked"
    )]
    pub(crate) fn new(path: &str) -> Result<Self, Error> {
        let name = CString::new(path).map_err(|_| {
            Error::InvalidName(format!("library path {path:?} contains a NUL byte"))
        })?;
        if name.as_bytes().is_empty() {
            return Err(Error::InvalidName("library path is empty".to_owned()));
        }
        // SAFETY: `name` is NUL-terminated and outlives the call; `dlopen`
        // only reads it. The returned handle is owned by `Self` and closed
        // exactly once in `Drop`.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        NonNull::new(handle)
            .map(|handle| Self { handle })
            .ok_or_else(|| Error::LoadFailed(last_error()))
    }

    /// Resolves `name` in this library.
    ///
    /// # Safety
    ///
    /// `T` must be the real C signature of the symbol, as a pointer-sized
    /// function-pointer type. A mismatched `T` makes the dereferenced call
    /// undefined behavior.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidName`] when `name` is empty or contains a NUL
    /// byte, and [`Error::SymbolFailed`] carrying the captured `dlerror`
    /// message when the symbol is missing or resolves to null.
    #[allow(
        unsafe_code,
        reason = "dlsym is a C ABI call; the caller guarantees T matches the symbol's real C signature"
    )]
    pub(crate) unsafe fn get<T>(&self, name: &str) -> Result<Symbol<'_, T>, Error> {
        // Reject every NUL byte up front: `CString` tolerates one trailing NUL,
        // but the name here is a plain `&str`, so a `\0` is always a mistake.
        if name.is_empty() {
            return Err(Error::InvalidName("symbol name is empty".to_owned()));
        }
        if name.as_bytes().contains(&0) {
            return Err(Error::InvalidName(format!(
                "symbol name {name:?} contains a NUL byte"
            )));
        }
        let name = CString::new(name)
            .map_err(|_| Error::InvalidName(format!("symbol name {name:?} contains a NUL byte")))?;
        // Discard any stale loader error so a null result below is attributed
        // to this lookup, not to an earlier failed call.
        let _stale = unsafe { dlerror() };
        // SAFETY: the handle stays open for `'_` (borrowed `&self`) and
        // `name` is NUL-terminated.
        let ptr = unsafe { dlsym(self.handle.as_ptr(), name.as_ptr()) }.cast::<T>();
        // A null address is treated as missing, matching the previous
        // libloading behavior at these call sites.
        let Some(ptr) = NonNull::new(ptr) else {
            return Err(Error::SymbolFailed(last_error()));
        };
        Ok(Symbol {
            ptr,
            _marker: PhantomData,
        })
    }
}

/// Copies the current thread's loader error message, if any.
#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "dlerror returns a raw loader-owned string that must be copied immediately"
)]
fn last_error() -> String {
    // SAFETY: `dlerror` returns null or a NUL-terminated string owned by the
    // loader; it is copied right away because the next dl call may overwrite it.
    let message = unsafe { dlerror() };
    if message.is_null() {
        return "unknown dynamic loader error".to_owned();
    }
    // SAFETY: a non-null `dlerror` result is a valid NUL-terminated string.
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(not(unix))]
impl Library {
    /// Always fails: no dynamic loader implementation exists for this target.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedPlatform`].
    pub(crate) fn new(_path: &str) -> Result<Self, Error> {
        Err(Error::UnsupportedPlatform)
    }

    /// Always fails: no dynamic loader implementation exists for this target.
    ///
    /// # Safety
    ///
    /// Same contract as the Unix implementation; no symbol is ever returned.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedPlatform`].
    #[allow(
        unsafe_code,
        reason = "the API mirrors the Unix unsafe get; the body performs no unsafe operations"
    )]
    pub(crate) unsafe fn get<T>(&self, _name: &str) -> Result<Symbol<'_, T>, Error> {
        Err(Error::UnsupportedPlatform)
    }
}

#[cfg(all(test, unix))]
mod tests {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    use std::ffi::c_char;

    use super::{Error, Library};

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    type StrlenFn = unsafe extern "C" fn(*const c_char) -> usize;

    /// `strlen` lives in libc; the glibc SONAME is `libc.so.6`.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn libc() -> Result<Library, Error> {
        Library::new("libc.so.6")
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    #[allow(
        unsafe_code,
        reason = "test-only loader calls with the exact C signature declared at each call site"
    )]
    fn loads_library_resolves_and_calls_symbol() -> Result<(), Box<dyn std::error::Error>> {
        let library = libc()?;
        // SAFETY: `strlen` has exactly this C signature: size_t strlen(const char*).
        let symbol = unsafe { library.get::<StrlenFn>("strlen")? };
        let strlen: StrlenFn = *symbol;
        // SAFETY: the argument is a NUL-terminated C string literal.
        let len = unsafe { strlen(c"fastconv".as_ptr()) };
        assert_eq!(len, 8);
        Ok(())
    }

    #[test]
    fn missing_library_reports_dlerror_text() -> Result<(), Box<dyn std::error::Error>> {
        let Err(err) = Library::new("libfastconv-dynlib-missing.so.99") else {
            return Err("a nonexistent library unexpectedly loaded".into());
        };
        assert!(
            matches!(err, Error::LoadFailed(_)),
            "unexpected error: {err}"
        );
        let text = err.to_string();
        assert!(
            text.contains("libfastconv-dynlib-missing.so.99"),
            "dlerror text missing from {text:?}"
        );
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    #[allow(
        unsafe_code,
        reason = "test-only loader calls with the exact C signature declared at each call site"
    )]
    fn missing_symbol_reports_dlerror_text() -> Result<(), Box<dyn std::error::Error>> {
        let library = libc()?;
        // SAFETY: `T` is only a declared signature; the lookup fails before
        // any symbol could be called.
        let result = unsafe { library.get::<StrlenFn>("fastconv_dynlib_missing_symbol") };
        let Err(err) = result else {
            return Err("a nonexistent symbol unexpectedly resolved".into());
        };
        assert!(
            matches!(err, Error::SymbolFailed(_)),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("fastconv_dynlib_missing_symbol"),
            "dlerror text missing from {err}"
        );
        Ok(())
    }

    #[test]
    fn rejects_empty_and_interior_nul_library_names() {
        assert!(matches!(Library::new(""), Err(Error::InvalidName(_))));
        assert!(matches!(
            Library::new("libc.so\0.6"),
            Err(Error::InvalidName(_))
        ));
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    #[allow(
        unsafe_code,
        reason = "test-only loader calls with the exact C signature declared at each call site"
    )]
    fn rejects_empty_and_nul_symbol_names() -> Result<(), Box<dyn std::error::Error>> {
        let library = libc()?;
        // SAFETY: the names are rejected before `dlsym`; T is never called.
        let empty = unsafe { library.get::<StrlenFn>("") };
        assert!(matches!(empty, Err(Error::InvalidName(_))));
        // SAFETY: see above.
        let interior_nul = unsafe { library.get::<StrlenFn>("str\0len") };
        assert!(matches!(interior_nul, Err(Error::InvalidName(_))));
        // A trailing NUL is not stripped for the `&str` API: it is rejected
        // like any other NUL byte, never handed to `CString`/`dlsym`.
        // SAFETY: see above.
        let trailing_nul = unsafe { library.get::<StrlenFn>("strlen\0") };
        assert!(matches!(trailing_nul, Err(Error::InvalidName(_))));
        Ok(())
    }
}
