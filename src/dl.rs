//! Thin Linux `dlopen` / `dlsym` / `dlclose` wrappers on top of `libc`.
//!
//! Replaces `libloading` with two explicit ownership models:
//! - [`PinnedLibrary`]: loaded with `RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE` and never
//!   unloaded, safe for system codec/driver libraries (`libavcodec`, `libdav1d`,
//!   `libopenh264`, `libvpx`, `libcuda`, `libnvcuvid`) that may install TLS destructors,
//!   worker threads, or `atexit` hooks.
//! - [`OwnedLibrary`]: loaded with `RTLD_NOW | RTLD_LOCAL` and closed on [`Drop`], for our
//!   own self-contained `memfd` `gpu-helper.so`.

use std::ffi::{CStr, CString, c_int, c_void};
use std::fmt;
use std::ptr::NonNull;
use std::sync::Mutex;

/// Serializes `dlopen`/`dlsym` with `dlerror` so concurrent loads never clobber each
/// other's error strings even on C libraries where `dlerror` is not thread-local.
static DL_LOCK: Mutex<()> = Mutex::new(());

fn last_dlerror() -> String {
    // SAFETY: caller holds `DL_LOCK`; `dlerror` returns NULL or a valid NUL-terminated C string
    // valid until the next `dl*` call.
    let err = unsafe { libc::dlerror() };
    if err.is_null() {
        "unknown dlerror".to_string()
    } else {
        // SAFETY: `err` is non-null and NUL-terminated per POSIX.
        unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned()
    }
}

fn open_raw(path: &str, flags: c_int) -> Result<NonNull<c_void>, String> {
    if path.is_empty() {
        return Err("empty library path".into());
    }
    let cpath = CString::new(path).map_err(|_| format!("{path:?}: path contains NUL byte"))?;
    let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Clear any stale error before calling dlopen.
    // SAFETY: `dlerror` is always safe to call while serialized by `DL_LOCK`.
    unsafe { libc::dlerror() };
    // SAFETY: `cpath` is a valid NUL-terminated path; `flags` are valid `RTLD_*` bits.
    let handle = unsafe { libc::dlopen(cpath.as_ptr(), flags) };
    NonNull::new(handle).ok_or_else(last_dlerror)
}

/// Non-generic symbol lookup compiled once, avoiding monomorphized `dlsym`/error codegen
/// across dozens of distinct `extern "C" fn` signatures.
fn sym_ptr(handle: NonNull<c_void>, name: &CStr) -> Result<*mut c_void, String> {
    let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Clear any stale error so `dlerror() != NULL` unambiguously signals lookup failure.
    // SAFETY: `dlerror` is safe to call while serialized by `DL_LOCK`.
    unsafe { libc::dlerror() };
    // SAFETY: `handle` is an active `dlopen` handle and `name` is a valid C string.
    let ptr = unsafe { libc::dlsym(handle.as_ptr(), name.as_ptr()) };
    // SAFETY: caller holds `DL_LOCK`.
    let err = unsafe { libc::dlerror() };
    if !err.is_null() {
        // SAFETY: `err` is non-null and NUL-terminated per POSIX.
        let msg = unsafe { CStr::from_ptr(err) }.to_string_lossy();
        return Err(format!("{}: {msg}", name.to_string_lossy()));
    }
    if ptr.is_null() {
        return Err(format!(
            "{}: symbol resolved to null",
            name.to_string_lossy()
        ));
    }
    Ok(ptr)
}

#[inline]
unsafe fn sym_raw<T: Copy>(handle: NonNull<c_void>, name: &CStr) -> Result<T, String> {
    const {
        assert!(
            std::mem::size_of::<T>() == std::mem::size_of::<*mut c_void>(),
            "dl::sym<T> requires T to be pointer-sized"
        );
    }
    let ptr = sym_ptr(handle, name)?;
    // SAFETY: caller guarantees `T` matches the symbol's C ABI (function/data pointer),
    // and the compile-time assert above ensures `size_of::<T>() == size_of::<*mut c_void>()`.
    Ok(unsafe { std::ptr::read_unaligned((&raw const ptr).cast::<T>()) })
}

/// Shared library loaded with `RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE` and never `dlclose`d.
pub struct PinnedLibrary {
    handle: NonNull<c_void>,
}

// SAFETY: POSIX `dlopen` handles are opaque process-wide tokens safe to send and share
// across threads; `dlsym` calls through `sym` are serialized by `DL_LOCK`.
unsafe impl Send for PinnedLibrary {}
unsafe impl Sync for PinnedLibrary {}

impl fmt::Debug for PinnedLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PinnedLibrary")
            .field("handle", &self.handle)
            .finish()
    }
}

impl PinnedLibrary {
    #[allow(dead_code)]
    pub fn open(path: &str) -> Result<Self, String> {
        let handle = open_raw(
            path,
            libc::RTLD_LAZY | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
        )?;
        Ok(Self { handle })
    }

    #[allow(dead_code)]
    pub fn open_any(candidates: &[&str]) -> Result<Self, String> {
        if candidates.is_empty() {
            return Err("no library candidates provided".into());
        }
        let mut tried = Vec::with_capacity(candidates.len());
        for &name in candidates {
            match Self::open(name) {
                Ok(lib) => return Ok(lib),
                Err(e) => tried.push(format!("{name}: {e}")),
            }
        }
        Err(tried.join("; "))
    }

    /// Resolves `name` to a raw symbol address.
    #[allow(dead_code)]
    pub fn sym_ptr(&self, name: &CStr) -> Result<*mut c_void, String> {
        sym_ptr(self.handle, name)
    }

    /// Resolves `name` to a pointer-sized value `T` (typically an `unsafe extern "C" fn`).
    ///
    /// # Safety
    /// The caller must ensure `T` matches the symbol's actual C ABI type.
    #[allow(dead_code)]
    #[inline]
    pub unsafe fn sym<T: Copy>(&self, name: &CStr) -> Result<T, String> {
        // SAFETY: `self.handle` is pinned for the lifetime of the process; caller upholds `T`.
        unsafe { sym_raw(self.handle, name) }
    }

    #[allow(dead_code)]
    pub fn raw(&self) -> *mut c_void {
        self.handle.as_ptr()
    }
}

/// Shared library loaded with `RTLD_NOW | RTLD_LOCAL` and unloaded with `dlclose` on [`Drop`].
#[allow(dead_code)]
pub struct OwnedLibrary {
    handle: NonNull<c_void>,
}

// SAFETY: `dlopen` handles are opaque process-wide tokens; `dlclose` runs once in `Drop`
// when no references remain.
unsafe impl Send for OwnedLibrary {}
unsafe impl Sync for OwnedLibrary {}

impl fmt::Debug for OwnedLibrary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedLibrary")
            .field("handle", &self.handle)
            .finish()
    }
}

impl OwnedLibrary {
    #[allow(dead_code)]
    pub fn open(path: &str) -> Result<Self, String> {
        let handle = open_raw(path, libc::RTLD_NOW | libc::RTLD_LOCAL)?;
        Ok(Self { handle })
    }

    /// Resolves `name` to a raw symbol address valid while `self` is alive.
    #[allow(dead_code)]
    pub fn sym_ptr(&self, name: &CStr) -> Result<*mut c_void, String> {
        sym_ptr(self.handle, name)
    }

    /// Resolves `name` to a pointer-sized value `T` (typically an `unsafe extern "C" fn`).
    ///
    /// # Safety
    /// The caller must ensure `T` matches the symbol's actual C ABI type, and must not call
    /// any returned function pointer after this `OwnedLibrary` is dropped.
    #[allow(dead_code)]
    #[inline]
    pub unsafe fn sym<T: Copy>(&self, name: &CStr) -> Result<T, String> {
        // SAFETY: `self.handle` is live for `&self`; caller upholds `T` and lifetime.
        unsafe { sym_raw(self.handle, name) }
    }
}

impl Drop for OwnedLibrary {
    fn drop(&mut self) {
        // Do not hold `DL_LOCK` across `dlclose` in case a library destructor invokes `dl*`.
        // SAFETY: `self.handle` was opened by `OwnedLibrary::open` and is closed exactly once.
        unsafe { libc::dlclose(self.handle.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_nonexistent_returns_descriptive_error() {
        let err = PinnedLibrary::open("/nonexistent/libnoshare_does_not_exist.so").unwrap_err();
        assert!(!err.is_empty());

        let err = OwnedLibrary::open("/nonexistent/libnoshare_does_not_exist.so").unwrap_err();
        assert!(!err.is_empty());
    }

    #[test]
    fn open_empty_path_is_error_and_open_any_skips_it() {
        let err = PinnedLibrary::open("").unwrap_err();
        assert!(err.contains("empty"), "{err}");

        let err = OwnedLibrary::open("").unwrap_err();
        assert!(err.contains("empty"), "{err}");

        // glibc `dlopen("")` opens the main executable; `open_any` must skip `""` and load libc.
        let lib = PinnedLibrary::open_any(&["", "libc.so.6", "libc.so"])
            .expect("open_any should skip empty path and load libc");
        // SAFETY: `strlen` has signature `extern "C" fn(*const c_char) -> usize`.
        let strlen: unsafe extern "C" fn(*const libc::c_char) -> usize =
            unsafe { lib.sym(c"strlen") }.expect("strlen in libc");
        assert_eq!(unsafe { strlen(c"ok".as_ptr()) }, 2);
    }

    #[test]
    fn open_with_interior_nul_is_error() {
        let err = PinnedLibrary::open("libfoo\0bar.so").unwrap_err();
        assert!(err.contains("NUL"), "{err}");
    }

    #[test]
    fn open_any_handles_empty_and_fallback() {
        assert!(PinnedLibrary::open_any(&[]).is_err());

        let lib = PinnedLibrary::open_any(&["/nonexistent/first.so", "libc.so.6", "libc.so"])
            .expect("libc should be loadable on Linux");
        assert!(!lib.raw().is_null());

        // SAFETY: `strlen` has signature `extern "C" fn(*const c_char) -> usize`.
        let strlen: unsafe extern "C" fn(*const libc::c_char) -> usize =
            unsafe { lib.sym(c"strlen") }.expect("strlen in libc");
        let len = unsafe { strlen(c"noshare-cover".as_ptr()) };
        assert_eq!(len, 13);

        let missing = unsafe { lib.sym::<*const c_void>(c"nsc_definitely_missing_symbol_xyz") };
        assert!(missing.is_err());
    }

    #[test]
    fn owned_library_opens_resolves_and_drops_cleanly() {
        let lib = OwnedLibrary::open("libm.so.6")
            .or_else(|_| OwnedLibrary::open("libm.so"))
            .expect("libm should be loadable on Linux");
        // SAFETY: `fabs` has signature `extern "C" fn(f64) -> f64`.
        let fabs: unsafe extern "C" fn(f64) -> f64 =
            unsafe { lib.sym(c"fabs") }.expect("fabs in libm");
        let v = unsafe { fabs(-3.25) };
        assert_eq!(v, 3.25);
        drop(lib);
    }

    #[test]
    fn libraries_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PinnedLibrary>();
        assert_send_sync::<OwnedLibrary>();
    }
}
