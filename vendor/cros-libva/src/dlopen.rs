// Runtime dlopen loader for libva.so.2 and libva-drm.so.2.
//
// Replaces direct DT_NEEDED linking so a unified gpu-helper.so can run Vulkan Video
// on systems without libva installed while keeping VA-API available whenever libva is.

struct LibVa {
    vaErrorStr: Option<unsafe extern "C" fn(VAStatus) -> *const ::std::os::raw::c_char>,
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
    vaMapBuffer: Option<
        unsafe extern "C" fn(VADisplay, VABufferID, *mut *mut ::std::os::raw::c_void) -> VAStatus,
    >,
    vaUnmapBuffer: Option<unsafe extern "C" fn(VADisplay, VABufferID) -> VAStatus>,
    vaDestroyBuffer: Option<unsafe extern "C" fn(VADisplay, VABufferID) -> VAStatus>,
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
    vaSyncSurface: Option<unsafe extern "C" fn(VADisplay, VASurfaceID) -> VAStatus>,
    vaQuerySurfaceStatus: Option<
        unsafe extern "C" fn(VADisplay, VASurfaceID, *mut VASurfaceStatus::Type) -> VAStatus,
    >,
    vaDestroyImage: Option<unsafe extern "C" fn(VADisplay, VAImageID) -> VAStatus>,
    vaDeriveImage: Option<unsafe extern "C" fn(VADisplay, VASurfaceID, *mut VAImage) -> VAStatus>,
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
                vaSetDriverName: resolve(va, b"vaSetDriverName\0"),
                vaInitialize: resolve(va, b"vaInitialize\0"),
                vaTerminate: resolve(va, b"vaTerminate\0"),
                vaCreateConfig: resolve(va, b"vaCreateConfig\0"),
                vaDestroyConfig: resolve(va, b"vaDestroyConfig\0"),
                vaQuerySurfaceAttributes: resolve(va, b"vaQuerySurfaceAttributes\0"),
                vaCreateSurfaces: resolve(va, b"vaCreateSurfaces\0"),
                vaDestroySurfaces: resolve(va, b"vaDestroySurfaces\0"),
                vaCreateContext: resolve(va, b"vaCreateContext\0"),
                vaDestroyContext: resolve(va, b"vaDestroyContext\0"),
                vaCreateBuffer: resolve(va, b"vaCreateBuffer\0"),
                vaMapBuffer: resolve(va, b"vaMapBuffer\0"),
                vaUnmapBuffer: resolve(va, b"vaUnmapBuffer\0"),
                vaDestroyBuffer: resolve(va, b"vaDestroyBuffer\0"),
                vaExportSurfaceHandle: resolve(va, b"vaExportSurfaceHandle\0"),
                vaBeginPicture: resolve(va, b"vaBeginPicture\0"),
                vaRenderPicture: resolve(va, b"vaRenderPicture\0"),
                vaEndPicture: resolve(va, b"vaEndPicture\0"),
                vaSyncSurface: resolve(va, b"vaSyncSurface\0"),
                vaQuerySurfaceStatus: resolve(va, b"vaQuerySurfaceStatus\0"),
                vaDestroyImage: resolve(va, b"vaDestroyImage\0"),
                vaDeriveImage: resolve(va, b"vaDeriveImage\0"),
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

pub unsafe fn vaSyncSurface(dpy: VADisplay, render_target: VASurfaceID) -> VAStatus {
    match libva().vaSyncSurface {
        Some(f) => unsafe { f(dpy, render_target) },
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

pub unsafe fn vaDestroyImage(dpy: VADisplay, image: VAImageID) -> VAStatus {
    match libva().vaDestroyImage {
        Some(f) => unsafe { f(dpy, image) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaDeriveImage(dpy: VADisplay, surface: VASurfaceID, image: *mut VAImage) -> VAStatus {
    match libva().vaDeriveImage {
        Some(f) => unsafe { f(dpy, surface, image) },
        None => VA_STATUS_ERROR_OPERATION_FAILED as VAStatus,
    }
}

pub unsafe fn vaGetDisplayDRM(fd: ::std::os::raw::c_int) -> VADisplay {
    match libva().vaGetDisplayDRM {
        Some(f) => unsafe { f(fd) },
        None => std::ptr::null_mut(),
    }
}
