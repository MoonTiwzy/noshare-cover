// Copyright 2022 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::rc::Rc;

use crate::bindings;
use crate::va_check;
use crate::Display;
use crate::Surface;
use crate::SurfaceMemoryDescriptor;
use crate::VaError;

/// Read-only wrapper around a derived `VAImage` tied to the lifetime of a `Surface`.
pub struct Image<'a> {
    /// The display from which the image was derived, so we can unmap and destroy it on drop.
    display: Rc<Display>,
    /// The `VAImage` returned by libva.
    image: bindings::VAImage,
    /// The mapped surface data.
    data: &'a [u8],
}

impl<'a> Image<'a> {
    /// Create a new derived image from this `surface` using `vaDeriveImage`.
    ///
    /// `visible_rect` is the visible rectangle inside `surface` that we want to access.
    pub fn derive_from<D: SurfaceMemoryDescriptor>(
        surface: &'a Surface<D>,
        visible_rect: (u32, u32),
    ) -> Result<Self, VaError> {
        let mut image: bindings::VAImage = Default::default();
        let dpy = surface.display().handle();

        // Safe because `surface` has a valid display handle and ID.
        va_check(unsafe { bindings::vaDeriveImage(dpy, surface.id(), &mut image) })?;

        let mut addr = std::ptr::null_mut();
        match va_check(unsafe { bindings::vaMapBuffer(dpy, image.buf, &mut addr) }) {
            Ok(()) => {
                if u32::from(image.width) < visible_rect.0
                    || u32::from(image.height) < visible_rect.1
                    || addr.is_null()
                {
                    unsafe {
                        bindings::vaUnmapBuffer(dpy, image.buf);
                        bindings::vaDestroyImage(dpy, image.image_id);
                    }
                    const INVALID_IMAGE: std::num::NonZeroI32 = match std::num::NonZeroI32::new(
                        bindings::VA_STATUS_ERROR_OPERATION_FAILED as i32,
                    ) {
                        Some(n) => n,
                        None => unreachable!(),
                    };
                    return Err(VaError(INVALID_IMAGE));
                }
                // Safe since `addr` is non-null and mapped for `image.data_size` bytes.
                let data = unsafe {
                    std::slice::from_raw_parts(addr.cast::<u8>(), image.data_size as usize)
                };
                Ok(Image {
                    display: Rc::clone(surface.display()),
                    image,
                    data,
                })
            }
            Err(e) => {
                // Safe because `image` is a valid `VAImage`.
                unsafe {
                    bindings::vaDestroyImage(dpy, image.image_id);
                }
                Err(e)
            }
        }
    }

    /// Get a reference to the underlying `VAImage` that describes this image.
    pub fn image(&self) -> &bindings::VAImage {
        &self.image
    }
}

impl<'a> AsRef<[u8]> for Image<'a> {
    fn as_ref(&self) -> &[u8] {
        self.data
    }
}

impl<'a> Drop for Image<'a> {
    fn drop(&mut self) {
        unsafe {
            // Safe since the buffer is mapped in `Image::derive_from`.
            bindings::vaUnmapBuffer(self.display.handle(), self.image.buf);
            // Safe since `self.image` represents a valid `VAImage`.
            bindings::vaDestroyImage(self.display.handle(), self.image.image_id);
        }
    }
}
