// Runtime dlopen loader for libva.so.2 and libva-drm.so.2.
//
// Replaces direct DT_NEEDED linking so a unified gpu-helper.so can run Vulkan Video
// on systems without libva installed while keeping VA-API available whenever libva is.

struct LibVa {
    vaErrorStr: Option<unsafe extern "C" fn(VAStatus) -> *const ::std::os::raw::c_char>,
    vaSetErrorCallback: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAMessageCallback,
            *mut ::std::os::raw::c_void,
        ) -> VAMessageCallback,
    >,
    vaSetInfoCallback: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAMessageCallback,
            *mut ::std::os::raw::c_void,
        ) -> VAMessageCallback,
    >,
    vaDisplayIsValid: Option<unsafe extern "C" fn(VADisplay) -> ::std::os::raw::c_int>,
    vaSetDriverName:
        Option<unsafe extern "C" fn(VADisplay, *mut ::std::os::raw::c_char) -> VAStatus>,
    vaInitialize: Option<
        unsafe extern "C" fn(
            VADisplay,
            *mut ::std::os::raw::c_int,
            *mut ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaTerminate: Option<unsafe extern "C" fn(VADisplay) -> VAStatus>,
    vaQueryVendorString: Option<unsafe extern "C" fn(VADisplay) -> *const ::std::os::raw::c_char>,
    vaGetLibFunc:
        Option<unsafe extern "C" fn(VADisplay, *const ::std::os::raw::c_char) -> VAPrivFunc>,
    vaMaxNumProfiles: Option<unsafe extern "C" fn(VADisplay) -> ::std::os::raw::c_int>,
    vaMaxNumEntrypoints: Option<unsafe extern "C" fn(VADisplay) -> ::std::os::raw::c_int>,
    vaMaxNumConfigAttributes: Option<unsafe extern "C" fn(VADisplay) -> ::std::os::raw::c_int>,
    vaQueryConfigProfiles: Option<
        unsafe extern "C" fn(
            VADisplay,
            *mut VAProfile::Type,
            *mut ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaQueryConfigEntrypoints: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAProfile::Type,
            *mut VAEntrypoint::Type,
            *mut ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaGetConfigAttributes: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAProfile::Type,
            VAEntrypoint::Type,
            *mut VAConfigAttrib,
            ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaCreateConfig: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAProfile::Type,
            VAEntrypoint::Type,
            *mut VAConfigAttrib,
            ::std::os::raw::c_int,
            *mut VAConfigID,
        ) -> VAStatus,
    >,
    vaDestroyConfig: Option<unsafe extern "C" fn(VADisplay, VAConfigID) -> VAStatus>,
    vaQueryConfigAttributes: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAConfigID,
            *mut VAProfile::Type,
            *mut VAEntrypoint::Type,
            *mut VAConfigAttrib,
            *mut ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaQuerySurfaceAttributes: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAConfigID,
            *mut VASurfaceAttrib,
            *mut ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaCreateSurfaces: Option<
        unsafe extern "C" fn(
            VADisplay,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
            *mut VASurfaceID,
            ::std::os::raw::c_uint,
            *mut VASurfaceAttrib,
            ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaDestroySurfaces: Option<
        unsafe extern "C" fn(VADisplay, *mut VASurfaceID, ::std::os::raw::c_int) -> VAStatus,
    >,
    vaCreateContext: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAConfigID,
            ::std::os::raw::c_int,
            ::std::os::raw::c_int,
            ::std::os::raw::c_int,
            *mut VASurfaceID,
            ::std::os::raw::c_int,
            *mut VAContextID,
        ) -> VAStatus,
    >,
    vaDestroyContext: Option<unsafe extern "C" fn(VADisplay, VAContextID) -> VAStatus>,
    vaCreateMFContext: Option<unsafe extern "C" fn(VADisplay, *mut VAMFContextID) -> VAStatus>,
    vaMFAddContext: Option<unsafe extern "C" fn(VADisplay, VAMFContextID, VAContextID) -> VAStatus>,
    vaMFReleaseContext:
        Option<unsafe extern "C" fn(VADisplay, VAMFContextID, VAContextID) -> VAStatus>,
    vaQueryProcessingRate: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAConfigID,
            *mut VAProcessingRateParameter,
            *mut ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaCreateBuffer: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAContextID,
            VABufferType::Type,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
            *mut ::std::os::raw::c_void,
            *mut VABufferID,
        ) -> VAStatus,
    >,
    vaCreateBuffer2: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAContextID,
            VABufferType::Type,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
            *mut ::std::os::raw::c_uint,
            *mut ::std::os::raw::c_uint,
            *mut VABufferID,
        ) -> VAStatus,
    >,
    vaBufferSetNumElements:
        Option<unsafe extern "C" fn(VADisplay, VABufferID, ::std::os::raw::c_uint) -> VAStatus>,
    vaMapBuffer: Option<
        unsafe extern "C" fn(VADisplay, VABufferID, *mut *mut ::std::os::raw::c_void) -> VAStatus,
    >,
    vaMapBuffer2: Option<
        unsafe extern "C" fn(
            VADisplay,
            VABufferID,
            *mut *mut ::std::os::raw::c_void,
            u32,
        ) -> VAStatus,
    >,
    vaUnmapBuffer: Option<unsafe extern "C" fn(VADisplay, VABufferID) -> VAStatus>,
    vaDestroyBuffer: Option<unsafe extern "C" fn(VADisplay, VABufferID) -> VAStatus>,
    vaAcquireBufferHandle:
        Option<unsafe extern "C" fn(VADisplay, VABufferID, *mut VABufferInfo) -> VAStatus>,
    vaReleaseBufferHandle: Option<unsafe extern "C" fn(VADisplay, VABufferID) -> VAStatus>,
    vaExportSurfaceHandle: Option<
        unsafe extern "C" fn(
            VADisplay,
            VASurfaceID,
            u32,
            u32,
            *mut ::std::os::raw::c_void,
        ) -> VAStatus,
    >,
    vaBeginPicture: Option<unsafe extern "C" fn(VADisplay, VAContextID, VASurfaceID) -> VAStatus>,
    vaRenderPicture: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAContextID,
            *mut VABufferID,
            ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaEndPicture: Option<unsafe extern "C" fn(VADisplay, VAContextID) -> VAStatus>,
    vaMFSubmit: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAMFContextID,
            *mut VAContextID,
            ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaSyncSurface: Option<unsafe extern "C" fn(VADisplay, VASurfaceID) -> VAStatus>,
    vaSyncSurface2: Option<unsafe extern "C" fn(VADisplay, VASurfaceID, u64) -> VAStatus>,
    vaQuerySurfaceStatus: Option<
        unsafe extern "C" fn(VADisplay, VASurfaceID, *mut VASurfaceStatus::Type) -> VAStatus,
    >,
    vaQuerySurfaceError: Option<
        unsafe extern "C" fn(
            VADisplay,
            VASurfaceID,
            VAStatus,
            *mut *mut ::std::os::raw::c_void,
        ) -> VAStatus,
    >,
    vaSyncBuffer: Option<unsafe extern "C" fn(VADisplay, VABufferID, u64) -> VAStatus>,
    vaMaxNumImageFormats: Option<unsafe extern "C" fn(VADisplay) -> ::std::os::raw::c_int>,
    vaQueryImageFormats: Option<
        unsafe extern "C" fn(VADisplay, *mut VAImageFormat, *mut ::std::os::raw::c_int) -> VAStatus,
    >,
    vaCreateImage: Option<
        unsafe extern "C" fn(
            VADisplay,
            *mut VAImageFormat,
            ::std::os::raw::c_int,
            ::std::os::raw::c_int,
            *mut VAImage,
        ) -> VAStatus,
    >,
    vaDestroyImage: Option<unsafe extern "C" fn(VADisplay, VAImageID) -> VAStatus>,
    vaSetImagePalette: Option<
        unsafe extern "C" fn(VADisplay, VAImageID, *mut ::std::os::raw::c_uchar) -> VAStatus,
    >,
    vaGetImage: Option<
        unsafe extern "C" fn(
            VADisplay,
            VASurfaceID,
            ::std::os::raw::c_int,
            ::std::os::raw::c_int,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
            VAImageID,
        ) -> VAStatus,
    >,
    vaPutImage: Option<
        unsafe extern "C" fn(
            VADisplay,
            VASurfaceID,
            VAImageID,
            ::std::os::raw::c_int,
            ::std::os::raw::c_int,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_int,
            ::std::os::raw::c_int,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaDeriveImage: Option<unsafe extern "C" fn(VADisplay, VASurfaceID, *mut VAImage) -> VAStatus>,
    vaMaxNumSubpictureFormats: Option<unsafe extern "C" fn(VADisplay) -> ::std::os::raw::c_int>,
    vaQuerySubpictureFormats: Option<
        unsafe extern "C" fn(
            VADisplay,
            *mut VAImageFormat,
            *mut ::std::os::raw::c_uint,
            *mut ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaCreateSubpicture:
        Option<unsafe extern "C" fn(VADisplay, VAImageID, *mut VASubpictureID) -> VAStatus>,
    vaDestroySubpicture: Option<unsafe extern "C" fn(VADisplay, VASubpictureID) -> VAStatus>,
    vaSetSubpictureImage:
        Option<unsafe extern "C" fn(VADisplay, VASubpictureID, VAImageID) -> VAStatus>,
    vaSetSubpictureChromakey: Option<
        unsafe extern "C" fn(
            VADisplay,
            VASubpictureID,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
            ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaSetSubpictureGlobalAlpha:
        Option<unsafe extern "C" fn(VADisplay, VASubpictureID, f32) -> VAStatus>,
    vaAssociateSubpicture: Option<
        unsafe extern "C" fn(
            VADisplay,
            VASubpictureID,
            *mut VASurfaceID,
            ::std::os::raw::c_int,
            i16,
            i16,
            u16,
            u16,
            i16,
            i16,
            u16,
            u16,
            u32,
        ) -> VAStatus,
    >,
    vaDeassociateSubpicture: Option<
        unsafe extern "C" fn(
            VADisplay,
            VASubpictureID,
            *mut VASurfaceID,
            ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaMaxNumDisplayAttributes: Option<unsafe extern "C" fn(VADisplay) -> ::std::os::raw::c_int>,
    vaQueryDisplayAttributes: Option<
        unsafe extern "C" fn(
            VADisplay,
            *mut VADisplayAttribute,
            *mut ::std::os::raw::c_int,
        ) -> VAStatus,
    >,
    vaGetDisplayAttributes: Option<
        unsafe extern "C" fn(VADisplay, *mut VADisplayAttribute, ::std::os::raw::c_int) -> VAStatus,
    >,
    vaSetDisplayAttributes: Option<
        unsafe extern "C" fn(VADisplay, *mut VADisplayAttribute, ::std::os::raw::c_int) -> VAStatus,
    >,
    vaCopy: Option<
        unsafe extern "C" fn(
            VADisplay,
            *mut VACopyObject,
            *mut VACopyObject,
            VACopyOption,
        ) -> VAStatus,
    >,
    vaQueryVideoProcFilters: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAContextID,
            *mut VAProcFilterType,
            *mut ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaQueryVideoProcFilterCaps: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAContextID,
            VAProcFilterType,
            *mut ::std::os::raw::c_void,
            *mut ::std::os::raw::c_uint,
        ) -> VAStatus,
    >,
    vaQueryVideoProcPipelineCaps: Option<
        unsafe extern "C" fn(
            VADisplay,
            VAContextID,
            *mut VABufferID,
            ::std::os::raw::c_uint,
            *mut VAProcPipelineCaps,
        ) -> VAStatus,
    >,
    vaCreateProtectedSession:
        Option<unsafe extern "C" fn(VADisplay, VAConfigID, *mut VAProtectedSessionID) -> VAStatus>,
    vaDestroyProtectedSession:
        Option<unsafe extern "C" fn(VADisplay, VAProtectedSessionID) -> VAStatus>,
    vaAttachProtectedSession:
        Option<unsafe extern "C" fn(VADisplay, VAGenericID, VAProtectedSessionID) -> VAStatus>,
    vaDetachProtectedSession: Option<unsafe extern "C" fn(VADisplay, VAGenericID) -> VAStatus>,
    vaProtectedSessionExecute:
        Option<unsafe extern "C" fn(VADisplay, VAProtectedSessionID, VABufferID) -> VAStatus>,
    vaGetDisplayDRM: Option<unsafe extern "C" fn(::std::os::raw::c_int) -> VADisplay>,
}

// SAFETY: LibVa holds only resolved C function pointers from RTLD_NODELETE shared libraries.
unsafe impl Send for LibVa {}
unsafe impl Sync for LibVa {}

static LIBVA: std::sync::OnceLock<LibVa> = std::sync::OnceLock::new();

fn dlopen_first(candidates: &[Option<&str>]) -> *mut libc::c_void {
    for path in candidates.iter().flatten() {
        if path.is_empty() {
            continue;
        }
        if let Ok(cpath) = std::ffi::CString::new(*path) {
            // SAFETY: cpath is a valid NUL-terminated string; RTLD_NODELETE keeps
            // libva and its driver state safe across helper dlclose/reload cycles.
            let h = unsafe {
                libc::dlopen(
                    cpath.as_ptr(),
                    libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE,
                )
            };
            if !h.is_null() {
                return h;
            }
        }
    }
    std::ptr::null_mut()
}

unsafe fn resolve<T: Copy>(handle: *mut libc::c_void, name: &[u8]) -> Option<T> {
    if handle.is_null() {
        return None;
    }
    // SAFETY: handle is a valid dlopen handle and name is NUL-terminated.
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast::<libc::c_char>()) };
    if ptr.is_null() {
        None
    } else {
        // SAFETY: T is the matching extern "C" fn pointer type for this libva symbol.
        Some(unsafe { std::mem::transmute_copy::<*mut libc::c_void, T>(&ptr) })
    }
}

fn libva() -> &'static LibVa {
    LIBVA.get_or_init(|| {
        let va = dlopen_first(&[
            option_env!("NSC_LIB_VA"),
            Some("libva.so.2"),
            Some("libva.so"),
        ]);
        let va_drm = if va.is_null() {
            std::ptr::null_mut()
        } else {
            dlopen_first(&[
                option_env!("NSC_LIB_VA_DRM"),
                Some("libva-drm.so.2"),
                Some("libva-drm.so"),
            ])
        };
        // SAFETY: each symbol name matches the official VA-API C signature.
        unsafe {
            LibVa {
                vaErrorStr: resolve(va, b"vaErrorStr\0"),
                vaSetErrorCallback: resolve(va, b"vaSetErrorCallback\0"),
                vaSetInfoCallback: resolve(va, b"vaSetInfoCallback\0"),
                vaDisplayIsValid: resolve(va, b"vaDisplayIsValid\0"),
                vaSetDriverName: resolve(va, b"vaSetDriverName\0"),
                vaInitialize: resolve(va, b"vaInitialize\0"),
                vaTerminate: resolve(va, b"vaTerminate\0"),
                vaQueryVendorString: resolve(va, b"vaQueryVendorString\0"),
                vaGetLibFunc: resolve(va, b"vaGetLibFunc\0"),
                vaMaxNumProfiles: resolve(va, b"vaMaxNumProfiles\0"),
                vaMaxNumEntrypoints: resolve(va, b"vaMaxNumEntrypoints\0"),
                vaMaxNumConfigAttributes: resolve(va, b"vaMaxNumConfigAttributes\0"),
                vaQueryConfigProfiles: resolve(va, b"vaQueryConfigProfiles\0"),
                vaQueryConfigEntrypoints: resolve(va, b"vaQueryConfigEntrypoints\0"),
                vaGetConfigAttributes: resolve(va, b"vaGetConfigAttributes\0"),
                vaCreateConfig: resolve(va, b"vaCreateConfig\0"),
                vaDestroyConfig: resolve(va, b"vaDestroyConfig\0"),
                vaQueryConfigAttributes: resolve(va, b"vaQueryConfigAttributes\0"),
                vaQuerySurfaceAttributes: resolve(va, b"vaQuerySurfaceAttributes\0"),
                vaCreateSurfaces: resolve(va, b"vaCreateSurfaces\0"),
                vaDestroySurfaces: resolve(va, b"vaDestroySurfaces\0"),
                vaCreateContext: resolve(va, b"vaCreateContext\0"),
                vaDestroyContext: resolve(va, b"vaDestroyContext\0"),
                vaCreateMFContext: resolve(va, b"vaCreateMFContext\0"),
                vaMFAddContext: resolve(va, b"vaMFAddContext\0"),
                vaMFReleaseContext: resolve(va, b"vaMFReleaseContext\0"),
                vaQueryProcessingRate: resolve(va, b"vaQueryProcessingRate\0"),
                vaCreateBuffer: resolve(va, b"vaCreateBuffer\0"),
                vaCreateBuffer2: resolve(va, b"vaCreateBuffer2\0"),
                vaBufferSetNumElements: resolve(va, b"vaBufferSetNumElements\0"),
                vaMapBuffer: resolve(va, b"vaMapBuffer\0"),
                vaMapBuffer2: resolve(va, b"vaMapBuffer2\0"),
                vaUnmapBuffer: resolve(va, b"vaUnmapBuffer\0"),
                vaDestroyBuffer: resolve(va, b"vaDestroyBuffer\0"),
                vaAcquireBufferHandle: resolve(va, b"vaAcquireBufferHandle\0"),
                vaReleaseBufferHandle: resolve(va, b"vaReleaseBufferHandle\0"),
                vaExportSurfaceHandle: resolve(va, b"vaExportSurfaceHandle\0"),
                vaBeginPicture: resolve(va, b"vaBeginPicture\0"),
                vaRenderPicture: resolve(va, b"vaRenderPicture\0"),
                vaEndPicture: resolve(va, b"vaEndPicture\0"),
                vaMFSubmit: resolve(va, b"vaMFSubmit\0"),
                vaSyncSurface: resolve(va, b"vaSyncSurface\0"),
                vaSyncSurface2: resolve(va, b"vaSyncSurface2\0"),
                vaQuerySurfaceStatus: resolve(va, b"vaQuerySurfaceStatus\0"),
                vaQuerySurfaceError: resolve(va, b"vaQuerySurfaceError\0"),
                vaSyncBuffer: resolve(va, b"vaSyncBuffer\0"),
                vaMaxNumImageFormats: resolve(va, b"vaMaxNumImageFormats\0"),
                vaQueryImageFormats: resolve(va, b"vaQueryImageFormats\0"),
                vaCreateImage: resolve(va, b"vaCreateImage\0"),
                vaDestroyImage: resolve(va, b"vaDestroyImage\0"),
                vaSetImagePalette: resolve(va, b"vaSetImagePalette\0"),
                vaGetImage: resolve(va, b"vaGetImage\0"),
                vaPutImage: resolve(va, b"vaPutImage\0"),
                vaDeriveImage: resolve(va, b"vaDeriveImage\0"),
                vaMaxNumSubpictureFormats: resolve(va, b"vaMaxNumSubpictureFormats\0"),
                vaQuerySubpictureFormats: resolve(va, b"vaQuerySubpictureFormats\0"),
                vaCreateSubpicture: resolve(va, b"vaCreateSubpicture\0"),
                vaDestroySubpicture: resolve(va, b"vaDestroySubpicture\0"),
                vaSetSubpictureImage: resolve(va, b"vaSetSubpictureImage\0"),
                vaSetSubpictureChromakey: resolve(va, b"vaSetSubpictureChromakey\0"),
                vaSetSubpictureGlobalAlpha: resolve(va, b"vaSetSubpictureGlobalAlpha\0"),
                vaAssociateSubpicture: resolve(va, b"vaAssociateSubpicture\0"),
                vaDeassociateSubpicture: resolve(va, b"vaDeassociateSubpicture\0"),
                vaMaxNumDisplayAttributes: resolve(va, b"vaMaxNumDisplayAttributes\0"),
                vaQueryDisplayAttributes: resolve(va, b"vaQueryDisplayAttributes\0"),
                vaGetDisplayAttributes: resolve(va, b"vaGetDisplayAttributes\0"),
                vaSetDisplayAttributes: resolve(va, b"vaSetDisplayAttributes\0"),
                vaCopy: resolve(va, b"vaCopy\0"),
                vaQueryVideoProcFilters: resolve(va, b"vaQueryVideoProcFilters\0"),
                vaQueryVideoProcFilterCaps: resolve(va, b"vaQueryVideoProcFilterCaps\0"),
                vaQueryVideoProcPipelineCaps: resolve(va, b"vaQueryVideoProcPipelineCaps\0"),
                vaCreateProtectedSession: resolve(va, b"vaCreateProtectedSession\0"),
                vaDestroyProtectedSession: resolve(va, b"vaDestroyProtectedSession\0"),
                vaAttachProtectedSession: resolve(va, b"vaAttachProtectedSession\0"),
                vaDetachProtectedSession: resolve(va, b"vaDetachProtectedSession\0"),
                vaProtectedSessionExecute: resolve(va, b"vaProtectedSessionExecute\0"),
                vaGetDisplayDRM: resolve(va_drm, b"vaGetDisplayDRM\0"),
            }
        }
    })
}

pub unsafe fn vaErrorStr(error_status: VAStatus) -> *const ::std::os::raw::c_char {
    match libva().vaErrorStr {
        Some(f) => unsafe { f(error_status) },
        None => c"libva not loaded".as_ptr(),
    }
}

pub unsafe fn vaSetErrorCallback(
    dpy: VADisplay,
    callback: VAMessageCallback,
    user_context: *mut ::std::os::raw::c_void,
) -> VAMessageCallback {
    match libva().vaSetErrorCallback {
        Some(f) => unsafe { f(dpy, callback, user_context) },
        None => None,
    }
}

pub unsafe fn vaSetInfoCallback(
    dpy: VADisplay,
    callback: VAMessageCallback,
    user_context: *mut ::std::os::raw::c_void,
) -> VAMessageCallback {
    match libva().vaSetInfoCallback {
        Some(f) => unsafe { f(dpy, callback, user_context) },
        None => None,
    }
}

pub unsafe fn vaDisplayIsValid(dpy: VADisplay) -> ::std::os::raw::c_int {
    match libva().vaDisplayIsValid {
        Some(f) => unsafe { f(dpy) },
        None => 0,
    }
}

pub unsafe fn vaSetDriverName(
    dpy: VADisplay,
    driver_name: *mut ::std::os::raw::c_char,
) -> VAStatus {
    match libva().vaSetDriverName {
        Some(f) => unsafe { f(dpy, driver_name) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaInitialize(
    dpy: VADisplay,
    major_version: *mut ::std::os::raw::c_int,
    minor_version: *mut ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaInitialize {
        Some(f) => unsafe { f(dpy, major_version, minor_version) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaTerminate(dpy: VADisplay) -> VAStatus {
    match libva().vaTerminate {
        Some(f) => unsafe { f(dpy) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQueryVendorString(dpy: VADisplay) -> *const ::std::os::raw::c_char {
    match libva().vaQueryVendorString {
        Some(f) => unsafe { f(dpy) },
        None => std::ptr::null(),
    }
}

pub unsafe fn vaGetLibFunc(dpy: VADisplay, func: *const ::std::os::raw::c_char) -> VAPrivFunc {
    match libva().vaGetLibFunc {
        Some(f) => unsafe { f(dpy, func) },
        None => None,
    }
}

pub unsafe fn vaMaxNumProfiles(dpy: VADisplay) -> ::std::os::raw::c_int {
    match libva().vaMaxNumProfiles {
        Some(f) => unsafe { f(dpy) },
        None => 0,
    }
}

pub unsafe fn vaMaxNumEntrypoints(dpy: VADisplay) -> ::std::os::raw::c_int {
    match libva().vaMaxNumEntrypoints {
        Some(f) => unsafe { f(dpy) },
        None => 0,
    }
}

pub unsafe fn vaMaxNumConfigAttributes(dpy: VADisplay) -> ::std::os::raw::c_int {
    match libva().vaMaxNumConfigAttributes {
        Some(f) => unsafe { f(dpy) },
        None => 0,
    }
}

pub unsafe fn vaQueryConfigProfiles(
    dpy: VADisplay,
    profile_list: *mut VAProfile::Type,
    num_profiles: *mut ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaQueryConfigProfiles {
        Some(f) => unsafe { f(dpy, profile_list, num_profiles) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQueryConfigEntrypoints(
    dpy: VADisplay,
    profile: VAProfile::Type,
    entrypoint_list: *mut VAEntrypoint::Type,
    num_entrypoints: *mut ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaQueryConfigEntrypoints {
        Some(f) => unsafe { f(dpy, profile, entrypoint_list, num_entrypoints) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaGetConfigAttributes(
    dpy: VADisplay,
    profile: VAProfile::Type,
    entrypoint: VAEntrypoint::Type,
    attrib_list: *mut VAConfigAttrib,
    num_attribs: ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaGetConfigAttributes {
        Some(f) => unsafe { f(dpy, profile, entrypoint, attrib_list, num_attribs) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateConfig(
    dpy: VADisplay,
    profile: VAProfile::Type,
    entrypoint: VAEntrypoint::Type,
    attrib_list: *mut VAConfigAttrib,
    num_attribs: ::std::os::raw::c_int,
    config_id: *mut VAConfigID,
) -> VAStatus {
    match libva().vaCreateConfig {
        Some(f) => unsafe {
            f(
                dpy,
                profile,
                entrypoint,
                attrib_list,
                num_attribs,
                config_id,
            )
        },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDestroyConfig(dpy: VADisplay, config_id: VAConfigID) -> VAStatus {
    match libva().vaDestroyConfig {
        Some(f) => unsafe { f(dpy, config_id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQueryConfigAttributes(
    dpy: VADisplay,
    config_id: VAConfigID,
    profile: *mut VAProfile::Type,
    entrypoint: *mut VAEntrypoint::Type,
    attrib_list: *mut VAConfigAttrib,
    num_attribs: *mut ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaQueryConfigAttributes {
        Some(f) => unsafe {
            f(
                dpy,
                config_id,
                profile,
                entrypoint,
                attrib_list,
                num_attribs,
            )
        },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQuerySurfaceAttributes(
    dpy: VADisplay,
    config: VAConfigID,
    attrib_list: *mut VASurfaceAttrib,
    num_attribs: *mut ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaQuerySurfaceAttributes {
        Some(f) => unsafe { f(dpy, config, attrib_list, num_attribs) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateSurfaces(
    dpy: VADisplay,
    format: ::std::os::raw::c_uint,
    width: ::std::os::raw::c_uint,
    height: ::std::os::raw::c_uint,
    surfaces: *mut VASurfaceID,
    num_surfaces: ::std::os::raw::c_uint,
    attrib_list: *mut VASurfaceAttrib,
    num_attribs: ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaCreateSurfaces {
        Some(f) => unsafe {
            f(
                dpy,
                format,
                width,
                height,
                surfaces,
                num_surfaces,
                attrib_list,
                num_attribs,
            )
        },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDestroySurfaces(
    dpy: VADisplay,
    surfaces: *mut VASurfaceID,
    num_surfaces: ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaDestroySurfaces {
        Some(f) => unsafe { f(dpy, surfaces, num_surfaces) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateContext(
    dpy: VADisplay,
    config_id: VAConfigID,
    picture_width: ::std::os::raw::c_int,
    picture_height: ::std::os::raw::c_int,
    flag: ::std::os::raw::c_int,
    render_targets: *mut VASurfaceID,
    num_render_targets: ::std::os::raw::c_int,
    context: *mut VAContextID,
) -> VAStatus {
    match libva().vaCreateContext {
        Some(f) => unsafe {
            f(
                dpy,
                config_id,
                picture_width,
                picture_height,
                flag,
                render_targets,
                num_render_targets,
                context,
            )
        },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDestroyContext(dpy: VADisplay, context: VAContextID) -> VAStatus {
    match libva().vaDestroyContext {
        Some(f) => unsafe { f(dpy, context) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateMFContext(dpy: VADisplay, mf_context: *mut VAMFContextID) -> VAStatus {
    match libva().vaCreateMFContext {
        Some(f) => unsafe { f(dpy, mf_context) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMFAddContext(
    dpy: VADisplay,
    mf_context: VAMFContextID,
    context: VAContextID,
) -> VAStatus {
    match libva().vaMFAddContext {
        Some(f) => unsafe { f(dpy, mf_context, context) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMFReleaseContext(
    dpy: VADisplay,
    mf_context: VAMFContextID,
    context: VAContextID,
) -> VAStatus {
    match libva().vaMFReleaseContext {
        Some(f) => unsafe { f(dpy, mf_context, context) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQueryProcessingRate(
    dpy: VADisplay,
    config: VAConfigID,
    proc_buf: *mut VAProcessingRateParameter,
    processing_rate: *mut ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaQueryProcessingRate {
        Some(f) => unsafe { f(dpy, config, proc_buf, processing_rate) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateBuffer(
    dpy: VADisplay,
    context: VAContextID,
    type_: VABufferType::Type,
    size: ::std::os::raw::c_uint,
    num_elements: ::std::os::raw::c_uint,
    data: *mut ::std::os::raw::c_void,
    buf_id: *mut VABufferID,
) -> VAStatus {
    match libva().vaCreateBuffer {
        Some(f) => unsafe { f(dpy, context, type_, size, num_elements, data, buf_id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateBuffer2(
    dpy: VADisplay,
    context: VAContextID,
    type_: VABufferType::Type,
    width: ::std::os::raw::c_uint,
    height: ::std::os::raw::c_uint,
    unit_size: *mut ::std::os::raw::c_uint,
    pitch: *mut ::std::os::raw::c_uint,
    buf_id: *mut VABufferID,
) -> VAStatus {
    match libva().vaCreateBuffer2 {
        Some(f) => unsafe { f(dpy, context, type_, width, height, unit_size, pitch, buf_id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaBufferSetNumElements(
    dpy: VADisplay,
    buf_id: VABufferID,
    num_elements: ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaBufferSetNumElements {
        Some(f) => unsafe { f(dpy, buf_id, num_elements) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMapBuffer(
    dpy: VADisplay,
    buf_id: VABufferID,
    pbuf: *mut *mut ::std::os::raw::c_void,
) -> VAStatus {
    match libva().vaMapBuffer {
        Some(f) => unsafe { f(dpy, buf_id, pbuf) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMapBuffer2(
    dpy: VADisplay,
    buf_id: VABufferID,
    pbuf: *mut *mut ::std::os::raw::c_void,
    flags: u32,
) -> VAStatus {
    match libva().vaMapBuffer2 {
        Some(f) => unsafe { f(dpy, buf_id, pbuf, flags) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaUnmapBuffer(dpy: VADisplay, buf_id: VABufferID) -> VAStatus {
    match libva().vaUnmapBuffer {
        Some(f) => unsafe { f(dpy, buf_id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDestroyBuffer(dpy: VADisplay, buffer_id: VABufferID) -> VAStatus {
    match libva().vaDestroyBuffer {
        Some(f) => unsafe { f(dpy, buffer_id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaAcquireBufferHandle(
    dpy: VADisplay,
    buf_id: VABufferID,
    buf_info: *mut VABufferInfo,
) -> VAStatus {
    match libva().vaAcquireBufferHandle {
        Some(f) => unsafe { f(dpy, buf_id, buf_info) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaReleaseBufferHandle(dpy: VADisplay, buf_id: VABufferID) -> VAStatus {
    match libva().vaReleaseBufferHandle {
        Some(f) => unsafe { f(dpy, buf_id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaExportSurfaceHandle(
    dpy: VADisplay,
    surface_id: VASurfaceID,
    mem_type: u32,
    flags: u32,
    descriptor: *mut ::std::os::raw::c_void,
) -> VAStatus {
    match libva().vaExportSurfaceHandle {
        Some(f) => unsafe { f(dpy, surface_id, mem_type, flags, descriptor) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaBeginPicture(
    dpy: VADisplay,
    context: VAContextID,
    render_target: VASurfaceID,
) -> VAStatus {
    match libva().vaBeginPicture {
        Some(f) => unsafe { f(dpy, context, render_target) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaRenderPicture(
    dpy: VADisplay,
    context: VAContextID,
    buffers: *mut VABufferID,
    num_buffers: ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaRenderPicture {
        Some(f) => unsafe { f(dpy, context, buffers, num_buffers) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaEndPicture(dpy: VADisplay, context: VAContextID) -> VAStatus {
    match libva().vaEndPicture {
        Some(f) => unsafe { f(dpy, context) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMFSubmit(
    dpy: VADisplay,
    mf_context: VAMFContextID,
    contexts: *mut VAContextID,
    num_contexts: ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaMFSubmit {
        Some(f) => unsafe { f(dpy, mf_context, contexts, num_contexts) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSyncSurface(dpy: VADisplay, render_target: VASurfaceID) -> VAStatus {
    match libva().vaSyncSurface {
        Some(f) => unsafe { f(dpy, render_target) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSyncSurface2(dpy: VADisplay, surface: VASurfaceID, timeout_ns: u64) -> VAStatus {
    match libva().vaSyncSurface2 {
        Some(f) => unsafe { f(dpy, surface, timeout_ns) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQuerySurfaceStatus(
    dpy: VADisplay,
    render_target: VASurfaceID,
    status: *mut VASurfaceStatus::Type,
) -> VAStatus {
    match libva().vaQuerySurfaceStatus {
        Some(f) => unsafe { f(dpy, render_target, status) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQuerySurfaceError(
    dpy: VADisplay,
    surface: VASurfaceID,
    error_status: VAStatus,
    error_info: *mut *mut ::std::os::raw::c_void,
) -> VAStatus {
    match libva().vaQuerySurfaceError {
        Some(f) => unsafe { f(dpy, surface, error_status, error_info) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSyncBuffer(dpy: VADisplay, buf_id: VABufferID, timeout_ns: u64) -> VAStatus {
    match libva().vaSyncBuffer {
        Some(f) => unsafe { f(dpy, buf_id, timeout_ns) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMaxNumImageFormats(dpy: VADisplay) -> ::std::os::raw::c_int {
    match libva().vaMaxNumImageFormats {
        Some(f) => unsafe { f(dpy) },
        None => 0,
    }
}

pub unsafe fn vaQueryImageFormats(
    dpy: VADisplay,
    format_list: *mut VAImageFormat,
    num_formats: *mut ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaQueryImageFormats {
        Some(f) => unsafe { f(dpy, format_list, num_formats) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateImage(
    dpy: VADisplay,
    format: *mut VAImageFormat,
    width: ::std::os::raw::c_int,
    height: ::std::os::raw::c_int,
    image: *mut VAImage,
) -> VAStatus {
    match libva().vaCreateImage {
        Some(f) => unsafe { f(dpy, format, width, height, image) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDestroyImage(dpy: VADisplay, image: VAImageID) -> VAStatus {
    match libva().vaDestroyImage {
        Some(f) => unsafe { f(dpy, image) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSetImagePalette(
    dpy: VADisplay,
    image: VAImageID,
    palette: *mut ::std::os::raw::c_uchar,
) -> VAStatus {
    match libva().vaSetImagePalette {
        Some(f) => unsafe { f(dpy, image, palette) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaGetImage(
    dpy: VADisplay,
    surface: VASurfaceID,
    x: ::std::os::raw::c_int,
    y: ::std::os::raw::c_int,
    width: ::std::os::raw::c_uint,
    height: ::std::os::raw::c_uint,
    image: VAImageID,
) -> VAStatus {
    match libva().vaGetImage {
        Some(f) => unsafe { f(dpy, surface, x, y, width, height, image) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaPutImage(
    dpy: VADisplay,
    surface: VASurfaceID,
    image: VAImageID,
    src_x: ::std::os::raw::c_int,
    src_y: ::std::os::raw::c_int,
    src_width: ::std::os::raw::c_uint,
    src_height: ::std::os::raw::c_uint,
    dest_x: ::std::os::raw::c_int,
    dest_y: ::std::os::raw::c_int,
    dest_width: ::std::os::raw::c_uint,
    dest_height: ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaPutImage {
        Some(f) => unsafe {
            f(
                dpy,
                surface,
                image,
                src_x,
                src_y,
                src_width,
                src_height,
                dest_x,
                dest_y,
                dest_width,
                dest_height,
            )
        },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDeriveImage(dpy: VADisplay, surface: VASurfaceID, image: *mut VAImage) -> VAStatus {
    match libva().vaDeriveImage {
        Some(f) => unsafe { f(dpy, surface, image) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMaxNumSubpictureFormats(dpy: VADisplay) -> ::std::os::raw::c_int {
    match libva().vaMaxNumSubpictureFormats {
        Some(f) => unsafe { f(dpy) },
        None => 0,
    }
}

pub unsafe fn vaQuerySubpictureFormats(
    dpy: VADisplay,
    format_list: *mut VAImageFormat,
    flags: *mut ::std::os::raw::c_uint,
    num_formats: *mut ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaQuerySubpictureFormats {
        Some(f) => unsafe { f(dpy, format_list, flags, num_formats) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateSubpicture(
    dpy: VADisplay,
    image: VAImageID,
    subpicture: *mut VASubpictureID,
) -> VAStatus {
    match libva().vaCreateSubpicture {
        Some(f) => unsafe { f(dpy, image, subpicture) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDestroySubpicture(dpy: VADisplay, subpicture: VASubpictureID) -> VAStatus {
    match libva().vaDestroySubpicture {
        Some(f) => unsafe { f(dpy, subpicture) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSetSubpictureImage(
    dpy: VADisplay,
    subpicture: VASubpictureID,
    image: VAImageID,
) -> VAStatus {
    match libva().vaSetSubpictureImage {
        Some(f) => unsafe { f(dpy, subpicture, image) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSetSubpictureChromakey(
    dpy: VADisplay,
    subpicture: VASubpictureID,
    chromakey_min: ::std::os::raw::c_uint,
    chromakey_max: ::std::os::raw::c_uint,
    chromakey_mask: ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaSetSubpictureChromakey {
        Some(f) => unsafe {
            f(
                dpy,
                subpicture,
                chromakey_min,
                chromakey_max,
                chromakey_mask,
            )
        },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSetSubpictureGlobalAlpha(
    dpy: VADisplay,
    subpicture: VASubpictureID,
    global_alpha: f32,
) -> VAStatus {
    match libva().vaSetSubpictureGlobalAlpha {
        Some(f) => unsafe { f(dpy, subpicture, global_alpha) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaAssociateSubpicture(
    dpy: VADisplay,
    subpicture: VASubpictureID,
    target_surfaces: *mut VASurfaceID,
    num_surfaces: ::std::os::raw::c_int,
    src_x: i16,
    src_y: i16,
    src_width: u16,
    src_height: u16,
    dest_x: i16,
    dest_y: i16,
    dest_width: u16,
    dest_height: u16,
    flags: u32,
) -> VAStatus {
    match libva().vaAssociateSubpicture {
        Some(f) => unsafe {
            f(
                dpy,
                subpicture,
                target_surfaces,
                num_surfaces,
                src_x,
                src_y,
                src_width,
                src_height,
                dest_x,
                dest_y,
                dest_width,
                dest_height,
                flags,
            )
        },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDeassociateSubpicture(
    dpy: VADisplay,
    subpicture: VASubpictureID,
    target_surfaces: *mut VASurfaceID,
    num_surfaces: ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaDeassociateSubpicture {
        Some(f) => unsafe { f(dpy, subpicture, target_surfaces, num_surfaces) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaMaxNumDisplayAttributes(dpy: VADisplay) -> ::std::os::raw::c_int {
    match libva().vaMaxNumDisplayAttributes {
        Some(f) => unsafe { f(dpy) },
        None => 0,
    }
}

pub unsafe fn vaQueryDisplayAttributes(
    dpy: VADisplay,
    attr_list: *mut VADisplayAttribute,
    num_attributes: *mut ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaQueryDisplayAttributes {
        Some(f) => unsafe { f(dpy, attr_list, num_attributes) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaGetDisplayAttributes(
    dpy: VADisplay,
    attr_list: *mut VADisplayAttribute,
    num_attributes: ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaGetDisplayAttributes {
        Some(f) => unsafe { f(dpy, attr_list, num_attributes) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaSetDisplayAttributes(
    dpy: VADisplay,
    attr_list: *mut VADisplayAttribute,
    num_attributes: ::std::os::raw::c_int,
) -> VAStatus {
    match libva().vaSetDisplayAttributes {
        Some(f) => unsafe { f(dpy, attr_list, num_attributes) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCopy(
    dpy: VADisplay,
    dst: *mut VACopyObject,
    src: *mut VACopyObject,
    option: VACopyOption,
) -> VAStatus {
    match libva().vaCopy {
        Some(f) => unsafe { f(dpy, dst, src, option) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQueryVideoProcFilters(
    dpy: VADisplay,
    context: VAContextID,
    filters: *mut VAProcFilterType,
    num_filters: *mut ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaQueryVideoProcFilters {
        Some(f) => unsafe { f(dpy, context, filters, num_filters) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQueryVideoProcFilterCaps(
    dpy: VADisplay,
    context: VAContextID,
    type_: VAProcFilterType,
    filter_caps: *mut ::std::os::raw::c_void,
    num_filter_caps: *mut ::std::os::raw::c_uint,
) -> VAStatus {
    match libva().vaQueryVideoProcFilterCaps {
        Some(f) => unsafe { f(dpy, context, type_, filter_caps, num_filter_caps) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaQueryVideoProcPipelineCaps(
    dpy: VADisplay,
    context: VAContextID,
    filters: *mut VABufferID,
    num_filters: ::std::os::raw::c_uint,
    pipeline_caps: *mut VAProcPipelineCaps,
) -> VAStatus {
    match libva().vaQueryVideoProcPipelineCaps {
        Some(f) => unsafe { f(dpy, context, filters, num_filters, pipeline_caps) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaCreateProtectedSession(
    dpy: VADisplay,
    config_id: VAConfigID,
    protected_session: *mut VAProtectedSessionID,
) -> VAStatus {
    match libva().vaCreateProtectedSession {
        Some(f) => unsafe { f(dpy, config_id, protected_session) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDestroyProtectedSession(
    dpy: VADisplay,
    protected_session: VAProtectedSessionID,
) -> VAStatus {
    match libva().vaDestroyProtectedSession {
        Some(f) => unsafe { f(dpy, protected_session) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaAttachProtectedSession(
    dpy: VADisplay,
    id: VAGenericID,
    protected_session: VAProtectedSessionID,
) -> VAStatus {
    match libva().vaAttachProtectedSession {
        Some(f) => unsafe { f(dpy, id, protected_session) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDetachProtectedSession(dpy: VADisplay, id: VAGenericID) -> VAStatus {
    match libva().vaDetachProtectedSession {
        Some(f) => unsafe { f(dpy, id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaProtectedSessionExecute(
    dpy: VADisplay,
    protected_session: VAProtectedSessionID,
    buf_id: VABufferID,
) -> VAStatus {
    match libva().vaProtectedSessionExecute {
        Some(f) => unsafe { f(dpy, protected_session, buf_id) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaGetDisplayDRM(fd: ::std::os::raw::c_int) -> VADisplay {
    match libva().vaGetDisplayDRM {
        Some(f) => unsafe { f(fd) },
        None => std::ptr::null_mut(),
    }
}
