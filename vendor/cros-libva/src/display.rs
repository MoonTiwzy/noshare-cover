// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::ffi::CStr;
use std::fmt;
use std::fs::File;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::rc::Rc;

use crate::bindings;
use crate::config::Config;
use crate::context::Context;
use crate::surface::Surface;
use crate::va_check;
use crate::SurfaceMemoryDescriptor;
use crate::UsageHint;
use crate::VaError;

/// A VADisplay opened over DRM.
///
/// A Display is the starting point to using libva. This struct is essentially a safe wrapper over
/// `VADisplay`, from which [`Surface`]s and [`Context`]s can be allocated in order to perform
/// actual work using [`Display::create_surfaces`] and [`Display::create_context`], respectively.
///
/// Although libva offers several ways to create a display, this struct currently only supports
/// opening through DRM. It may be extended to support other display types (X11, Wayland) in the
/// future.
pub struct Display {
    /// Handle to interact with the underlying `VADisplay`.
    handle: bindings::VADisplay,
    /// DRM file that must be kept open while the display is in use.
    #[allow(dead_code)]
    drm_file: File,
}

/// Error type for `Display::open_drm_display`.
#[derive(Debug)]
pub enum OpenDrmDisplayError {
    DeviceOpen(io::Error),
    VaGetDisplayDrm,
    VaSetDriverName(VaError),
    VaInitialize(VaError),
}

impl fmt::Display for OpenDrmDisplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceOpen(e) => write!(f, "cannot open DRM device: {e}"),
            Self::VaGetDisplayDrm => f.write_str("vaGetDisplayDRM returned NULL"),
            Self::VaSetDriverName(e) => write!(f, "call to vaSetDriverName failed: {e}"),
            Self::VaInitialize(e) => write!(f, "call to vaInitialize failed: {e}"),
        }
    }
}

impl std::error::Error for OpenDrmDisplayError {}

impl Display {
    /// Opens and initializes a specific DRM `Display`, optionally overriding the VA driver
    /// (`vaSetDriverName`). noshare-cover: LIBVA_DRIVER_NAME applies to every device, so
    /// with two GPUs libva can load one GPU's driver for the other's render node.
    pub fn open_drm_display_with_driver<P: AsRef<Path>>(
        path: P,
        driver: Option<&CStr>,
    ) -> Result<Rc<Self>, OpenDrmDisplayError> {
        let file = std::fs::File::options()
            .read(true)
            .write(true)
            .open(path.as_ref())
            .map_err(OpenDrmDisplayError::DeviceOpen)?;

        // Safe because fd represents a valid file descriptor and the pointer is checked for
        // NULL afterwards.
        let handle = unsafe { bindings::vaGetDisplayDRM(file.as_raw_fd()) };
        if handle.is_null() {
            return Err(OpenDrmDisplayError::VaGetDisplayDrm);
        }
        // noshare-cover: owned from here on, so a failure below still ends in vaTerminate
        // (Drop), which frees what vaGetDisplayDRM allocated. libva allows it on a display
        // that never initialized: with no driver loaded it only releases the display.
        let display = Self {
            handle,
            drm_file: file,
        };

        if let Some(driver) = driver {
            // Safe because the display is valid and not initialized yet; libva copies the name.
            va_check(unsafe { bindings::vaSetDriverName(handle, driver.as_ptr().cast_mut()) })
                .map_err(OpenDrmDisplayError::VaSetDriverName)?;
        }

        let mut major = 0i32;
        let mut minor = 0i32;
        // Safe because we ensure that the display is valid (i.e not NULL) before calling
        // vaInitialize. The File will close the DRM fd on drop.
        va_check(unsafe { bindings::vaInitialize(handle, &mut major, &mut minor) })
            .map_err(OpenDrmDisplayError::VaInitialize)?;
        Ok(Rc::new(display))
    }

    /// Returns the handle of this display. Public in this copy: noshare-cover's VA-API
    /// helper drives the video processor through the raw bindings.
    pub fn handle(&self) -> bindings::VADisplay {
        self.handle
    }

    /// Creates `Surface`s by wrapping around a `vaCreateSurfaces` call.
    ///
    /// The number of surfaces created will be equal to the length of `descriptors`.
    ///
    /// # Arguments
    ///
    /// * `rt_format` - The desired surface format. See `VA_RT_FORMAT_*`
    /// * `va_fourcc` - The desired pixel format (optional). See `VA_FOURCC_*`
    /// * `width` - Width for the create surfaces
    /// * `height` - Height for the created surfaces
    /// * `usage_hint` - Optional hint of intended usage to optimize allocation (e.g. tiling)
    /// * `num_surfaces` - Number of surfaces to create
    /// * `descriptors` - Memory descriptors used as surface memory backing.
    ///
    /// # Return value
    ///
    /// Returns as many surfaces as the length of `descriptors`.
    ///
    /// Note that the `descriptors`'s ownership is irrevocably given to the surfaces, and that in
    /// case of error the `descriptors` will be destroyed. Make sure to duplicate the descriptors
    /// if you need something outside of libva to access them.
    pub fn create_surfaces<D: SurfaceMemoryDescriptor>(
        self: &Rc<Self>,
        rt_format: u32,
        va_fourcc: Option<u32>,
        width: u32,
        height: u32,
        usage_hint: Option<UsageHint>,
        descriptors: Vec<D>,
    ) -> Result<Vec<Surface<D>>, VaError> {
        Surface::new(
            Rc::clone(self),
            rt_format,
            va_fourcc,
            width,
            height,
            usage_hint,
            descriptors,
        )
    }

    /// Creates a `Context` by wrapping around a `vaCreateContext` call.
    ///
    /// # Arguments
    ///
    /// * `config` - The configuration for the context
    /// * `coded_width` - The coded picture width
    /// * `coded_height` - The coded picture height
    /// * `surfaces` - Optional hint for the amount of surfaces tied to the context
    /// * `progressive` - Whether only progressive frame pictures are present in the sequence
    pub fn create_context<D: SurfaceMemoryDescriptor>(
        self: &Rc<Self>,
        config: &Config,
        coded_width: u32,
        coded_height: u32,
        surfaces: Option<&Vec<Surface<D>>>,
        progressive: bool,
    ) -> Result<Rc<Context>, VaError> {
        // noshare-cover: cros-codecs creates a 16x16 context before it knows the stream, which
        // drivers with a bigger minimum refuse (radeonsi 64x64, nvidia-vaapi-driver 48x64), so
        // no decoder could be opened there. A context is never smaller than the driver's minimum.
        let (min_width, min_height) = config.min_surface_size();
        Context::new(
            Rc::clone(self),
            config,
            coded_width.max(min_width),
            coded_height.max(min_height),
            surfaces,
            progressive,
        )
    }

    /// Creates a `Config` by wrapping around the `vaCreateConfig` call.
    ///
    /// `attrs` describe the attributes to set for this config. A list of the supported attributes
    /// for a given profile/entrypoint pair can be retrieved using
    /// [`Display::get_config_attributes`]. Other attributes will take their default values, and
    /// `attrs` can be empty in order to obtain a default configuration.
    pub fn create_config(
        self: &Rc<Self>,
        attrs: Vec<bindings::VAConfigAttrib>,
        profile: bindings::VAProfile::Type,
        entrypoint: bindings::VAEntrypoint::Type,
    ) -> Result<Config, VaError> {
        Config::new(Rc::clone(self), attrs, profile, entrypoint)
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        // Safe because `self` represents a valid VADisplay.
        unsafe {
            bindings::vaTerminate(self.handle);
            // The File will close the DRM fd on drop.
        }
    }
}
