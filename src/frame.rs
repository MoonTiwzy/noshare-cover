//! A decoded frame: either pixels in memory or a dmabuf straight from the GPU decoder.
//!
//! CPU frames are either premultiplied BGRA8 (`DRM_FORMAT_ARGB8888`), opaque BGRX8
//! (`DRM_FORMAT_XRGB8888`), or 8-bit 4:2:0 semi-planar NV12 (`DRM_FORMAT_NV12`) stored
//! in a single contiguous `Arc<[u8]>` buffer (Y plane at offset 0, interleaved UV plane
//! at `uv_offset`). A dmabuf goes straight to Hyprland's EGL importer with no CPU copies.

use std::sync::Arc;

/// fourcc `AR24` = `DRM_FORMAT_ARGB8888` (premultiplied BGRA8 in memory on little-endian).
pub const DRM_FORMAT_ARGB8888: u32 = u32::from_le_bytes(*b"AR24");
/// fourcc `XR24` = `DRM_FORMAT_XRGB8888` (opaque BGRX8 in memory on little-endian).
pub const DRM_FORMAT_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
/// fourcc `NV12` = `DRM_FORMAT_NV12` (8-bit Y plane + interleaved 4:2:0 UV plane).
pub const DRM_FORMAT_NV12: u32 = u32::from_le_bytes(*b"NV12");

/// Hard upper bound on a single CPU frame allocation (512 MiB, matching PNG/GIF caps).
pub const MAX_FRAME_BYTES: usize = 512 << 20;

/// YCbCr color matrix for video frames.
///
/// Discriminants `0..=2` match `nsc_frame::color_matrix` in `include/noshare_cover.h`
/// (`0 = BT.601`, `1 = BT.709`, `2 = BT.2020`). [`ColorMatrix::Identity`] carries planar
/// G, B, R (RGB) and is always converted to BGRA8, never emitted as NV12.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorMatrix {
    Bt601 = 0,
    Bt709 = 1,
    Bt2020 = 2,
    /// No matrix: the three planes hold G, B and R as they are (VP9 sRGB, AV1 identity,
    /// H.264/HEVC `gbrp`). Limited range scales all three like luma.
    Identity = 3,
}

impl ColorMatrix {
    /// Heuristic when the stream doesn't say: HD and up is 709, everything else 601.
    pub fn guess(height: u32) -> Self {
        if height >= 720 {
            Self::Bt709
        } else {
            Self::Bt601
        }
    }

    /// FFI wire code for `nsc_frame::color_matrix` (`0 = BT.601`, `1 = BT.709`, `2 = BT.2020`).
    #[inline]
    pub const fn ffi_code(self) -> u8 {
        match self {
            Self::Bt601 => 0,
            Self::Bt709 => 1,
            Self::Bt2020 => 2,
            Self::Identity => 1,
        }
    }

    /// Alias for [`Self::ffi_code`].
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self.ffi_code()
    }

    /// Coefficients `(Kr, Kb)`; `None` for [`ColorMatrix::Identity`].
    #[inline]
    pub(crate) fn kr_kb(self) -> Option<(f64, f64)> {
        match self {
            Self::Bt601 => Some((0.299, 0.114)),
            Self::Bt709 => Some((0.2126, 0.0722)),
            Self::Bt2020 => Some((0.2627, 0.0593)),
            Self::Identity => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Frame {
    /// Increments with every new source frame, from 1. The shim updates the texture
    /// only when this number changes. 0 marks an earlier source's picture kept up
    /// under a new cover id until the new source has its first frame (see `Registry`).
    pub generation: u64,
    pub data: FrameData,
}

#[derive(Debug, Clone)]
pub enum FrameData {
    Cpu(CpuFrame),
    #[cfg(target_os = "linux")]
    DmaBuf(Arc<DmaBufFrame>),
}

impl FrameData {
    pub fn size(&self) -> (u32, u32) {
        match self {
            Self::Cpu(f) => (f.width, f.height),
            #[cfg(target_os = "linux")]
            Self::DmaBuf(f) => (f.width, f.height),
        }
    }
}

/// Pixel layout of a [`CpuFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuFormat {
    /// Packed 32-bit BGRA (`opaque == false` -> `DRM_FORMAT_ARGB8888`,
    /// `opaque == true` -> `DRM_FORMAT_XRGB8888`).
    Bgra8 { opaque: bool },
    /// 8-bit 4:2:0 semi-planar NV12 (`DRM_FORMAT_NV12`) in one contiguous buffer:
    /// Y plane at offset 0 (`stride = CpuFrame::stride`), interleaved UV plane at
    /// `uv_offset` (`stride = uv_stride`, `ceil(width/2)` RG8 pairs per row).
    Nv12 {
        uv_offset: u32,
        uv_stride: u32,
        matrix: ColorMatrix,
        full_range: bool,
    },
}

/// A frame in memory. `Arc` lets us hand the pointer to C++ without a copy and
/// without the decoder overwriting the buffer while a texture is uploaded from it.
#[derive(Debug, Clone)]
pub struct CpuFrame {
    pub width: u32,
    pub height: u32,
    /// Bytes per row of plane 0 (BGRA8 row stride, or NV12 Y-plane stride).
    pub stride: u32,
    pub pixels: Arc<[u8]>,
    pub format: CpuFormat,
}

/// Allocate a single zeroed `Arc<[u8]>` of `len` bytes without an intermediate `Vec` copy.
/// Returns `None` if `len > MAX_FRAME_BYTES`.
#[inline]
pub(crate) fn alloc_arc_zeroed(len: usize) -> Option<Arc<[u8]>> {
    if len > MAX_FRAME_BYTES {
        return None;
    }
    // SAFETY: the closure initializes every byte of `dst` to `0`.
    Some(unsafe {
        alloc_arc_filled(len, |dst| {
            dst.fill(std::mem::MaybeUninit::new(0));
        })
    })
}

/// Allocate an uninitialized `Arc<[u8]>` of `len` bytes and initialize it in-place via `fill`,
/// avoiding redundant `memset(0)` on callers that overwrite every byte.
///
/// # Safety
/// `fill` must initialize every byte of the provided slice `0..len` before returning.
#[inline]
pub(crate) unsafe fn alloc_arc_filled<F>(len: usize, fill: F) -> Arc<[u8]>
where
    F: FnOnce(&mut [std::mem::MaybeUninit<u8>]),
{
    if len == 0 {
        let mut empty = [];
        fill(&mut empty);
        return Arc::from([]);
    }
    let mut buf = Arc::<[u8]>::new_uninit_slice(len);
    if let Some(dst) = Arc::get_mut(&mut buf) {
        fill(dst);
    }
    // SAFETY: `buf` is uniquely owned here and caller guarantees `fill` initialized all `len` bytes.
    unsafe { buf.assume_init() }
}

impl CpuFrame {
    #[cfg(test)]
    fn empty_bgra() -> Self {
        Self {
            width: 0,
            height: 0,
            stride: 0,
            pixels: Arc::from([]),
            format: CpuFormat::Bgra8 { opaque: false },
        }
    }

    /// DRM fourcc matching [`Self::format`].
    #[inline]
    pub fn fourcc(&self) -> u32 {
        match self.format {
            CpuFormat::Bgra8 { opaque: false } => DRM_FORMAT_ARGB8888,
            CpuFormat::Bgra8 { opaque: true } => DRM_FORMAT_XRGB8888,
            CpuFormat::Nv12 { .. } => DRM_FORMAT_NV12,
        }
    }

    /// Whether every pixel is opaque (no alpha blending or black backdrop needed).
    #[inline]
    pub fn is_opaque(&self) -> bool {
        match self.format {
            CpuFormat::Bgra8 { opaque } => opaque,
            CpuFormat::Nv12 { .. } => true,
        }
    }

    /// From RGBA8 (as image decoders return it): premultiply + swizzle to BGRA directly
    /// into a single `Arc<[u8]>` (no intermediate `Vec` copy).
    #[cfg(test)]
    pub fn from_rgba(width: u32, height: u32, rgba: &[u8]) -> Self {
        let Some(len) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .filter(|&n| n <= MAX_FRAME_BYTES)
        else {
            return Self::empty_bgra();
        };
        let Some(stride) = width.checked_mul(4) else {
            return Self::empty_bgra();
        };
        debug_assert_eq!(rgba.len(), len);
        // SAFETY: the closure writes `0..copy_px*4` and zero-fills any remainder `written..len`.
        let pixels = unsafe {
            alloc_arc_filled(len, |dst| {
                let copy_px = rgba.len().min(len) / 4;
                let dst_px = dst.as_chunks_mut::<4>().0;
                for (d, &[r, g, b, a]) in dst_px[..copy_px].iter_mut().zip(rgba.as_chunks::<4>().0)
                {
                    d[0].write(premul(b, a));
                    d[1].write(premul(g, a));
                    d[2].write(premul(r, a));
                    d[3].write(a);
                }
                let written = copy_px * 4;
                if written < len {
                    dst[written..].fill(std::mem::MaybeUninit::new(0));
                }
            })
        };
        Self {
            width,
            height,
            stride,
            pixels,
            format: CpuFormat::Bgra8 { opaque: false },
        }
    }

    /// A ready premultiplied BGRA8 buffer (may contain transparency, e.g. GIF / PNG). No copy.
    pub fn from_bgra(width: u32, height: u32, pixels: Arc<[u8]>) -> Self {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4));
        debug_assert_eq!(Some(pixels.len()), expected);
        Self {
            width,
            height,
            stride: width.saturating_mul(4),
            pixels,
            format: CpuFormat::Bgra8 { opaque: false },
        }
    }

    /// A ready opaque BGRA8/BGRX8 buffer (`A = 255` everywhere, e.g. opaque still / video). No copy.
    pub fn from_bgra_opaque(width: u32, height: u32, pixels: Arc<[u8]>) -> Self {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4));
        debug_assert_eq!(Some(pixels.len()), expected);
        Self {
            width,
            height,
            stride: width.saturating_mul(4),
            pixels,
            format: CpuFormat::Bgra8 { opaque: true },
        }
    }

    /// Checked NV12 constructor returning `None` if dimensions, strides, offsets, or
    /// buffer length overflow, exceed [`MAX_FRAME_BYTES`], or fail plane bounds checks.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_nv12(
        width: u32,
        height: u32,
        y_stride: u32,
        uv_offset: u32,
        uv_stride: u32,
        matrix: ColorMatrix,
        full_range: bool,
        pixels: Arc<[u8]>,
    ) -> Option<Self> {
        if matrix == ColorMatrix::Identity
            || !nv12_layout_ok(width, height, y_stride, uv_offset, uv_stride, pixels.len())
        {
            return None;
        }
        Some(Self {
            width,
            height,
            stride: y_stride,
            pixels,
            format: CpuFormat::Nv12 {
                uv_offset,
                uv_stride,
                matrix,
                full_range,
            },
        })
    }
}

fn nv12_layout_ok(
    width: u32,
    height: u32,
    y_stride: u32,
    uv_offset: u32,
    uv_stride: u32,
    buf_len: usize,
) -> bool {
    if width == 0 || height == 0 || buf_len > MAX_FRAME_BYTES {
        return false;
    }
    let (w, h) = (width as usize, height as usize);
    let (ys, uvs, uvo) = (y_stride as usize, uv_stride as usize, uv_offset as usize);
    let (uv_w, uv_h) = (w.div_ceil(2), h.div_ceil(2));
    let Some(uv_row) = uv_w.checked_mul(2) else {
        return false;
    };
    if ys < w || uvs < uv_row {
        return false;
    }
    let Some(y_end) = ys.checked_mul(h - 1).and_then(|n| n.checked_add(w)) else {
        return false;
    };
    let Some(uv_end) = uvs
        .checked_mul(uv_h - 1)
        .and_then(|n| n.checked_add(uv_row))
        .and_then(|n| uvo.checked_add(n))
    else {
        return false;
    };
    y_end <= buf_len && uv_end <= buf_len
}

/// `c * a / 255` with rounding, as in the original plugin.
#[inline]
pub fn premul(c: u8, a: u8) -> u8 {
    ((u32::from(c) * u32::from(a) + 127) / 255) as u8
}

/// A frame in video memory, exported by the decoder (`vaExportSurfaceHandle` / Vulkan DMA-BUF).
/// The fds are closed on drop; the Hyprland texture keeps its own reference to the memory.
#[cfg(target_os = "linux")]
pub struct DmaBufFrame {
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub modifier: u64,
    pub planes: Vec<DmaBufPlane>,
    /// The same number for the same memory, 0 if unknown. A decoder puts its frames into
    /// a few buffers in turn, so a texture imported for one of them shows every later
    /// frame in it: the shim imports each buffer once.
    pub buffer: u64,
    /// Color matrix tag (`0 = BT.601`, `1 = BT.709`, `2 = BT.2020`) for YUV DMA-BUFs.
    pub color_matrix: u8,
    /// Color range tag (`0 = limited`, `1 = full`) for YUV DMA-BUFs.
    pub color_range: u8,
    /// True when `planes` hold `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` fds
    /// (`planes[i].stride` = allocation size, `modifier` = dedicated flag `0/1`) rather than DMA-BUFs.
    pub is_opaque_fd: bool,
    /// Called when nobody shows the frame any more: from then on the decoder may put
    /// another frame into its memory.
    pub release: Option<Box<dyn FnOnce() + Send + Sync>>,
}

#[cfg(target_os = "linux")]
impl Drop for DmaBufFrame {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release();
        }
    }
}

#[cfg(target_os = "linux")]
impl std::fmt::Debug for DmaBufFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DmaBufFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("fourcc", &self.fourcc)
            .field("modifier", &self.modifier)
            .field("planes", &self.planes)
            .field("buffer", &self.buffer)
            .field("color_matrix", &self.color_matrix)
            .field("color_range", &self.color_range)
            .field("is_opaque_fd", &self.is_opaque_fd)
            .finish_non_exhaustive()
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct DmaBufPlane {
    pub fd: std::os::fd::OwnedFd,
    pub offset: u32,
    pub stride: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premultiply_and_swizzle() {
        // semi-transparent red -> premultiplied BGRA
        let f = CpuFrame::from_rgba(1, 1, &[255, 0, 0, 128]);
        assert_eq!(&*f.pixels, &[0, 0, 128, 128]);
        assert_eq!(f.stride, 4);
        assert_eq!(f.fourcc(), DRM_FORMAT_ARGB8888);
        assert!(!f.is_opaque());
    }

    #[test]
    fn opaque_is_untouched() {
        let f = CpuFrame::from_rgba(1, 1, &[10, 20, 30, 255]);
        assert_eq!(&*f.pixels, &[30, 20, 10, 255]);

        let op = CpuFrame::from_bgra_opaque(1, 1, Arc::from([30u8, 20, 10, 255]));
        assert_eq!(op.fourcc(), DRM_FORMAT_XRGB8888);
        assert!(op.is_opaque());
    }

    #[test]
    fn fourcc_matches_drm() {
        assert_eq!(DRM_FORMAT_ARGB8888, 0x3432_5241);
        assert_eq!(DRM_FORMAT_XRGB8888, 0x3432_5258);
        assert_eq!(DRM_FORMAT_NV12, 0x3231_564E);
    }

    #[test]
    fn nv12_validation_and_fourcc() {
        let buf: Arc<[u8]> = Arc::from(vec![16u8; 3 * 3 + 2 * 2 * 2]);
        let f = CpuFrame::try_from_nv12(3, 3, 3, 9, 4, ColorMatrix::Bt709, false, Arc::clone(&buf))
            .expect("valid odd 3x3 NV12");
        assert_eq!(f.fourcc(), DRM_FORMAT_NV12);
        assert!(f.is_opaque());
        assert_eq!(ColorMatrix::Bt601.ffi_code(), 0);
        assert_eq!(ColorMatrix::Bt709.ffi_code(), 1);
        assert_eq!(ColorMatrix::Bt2020.ffi_code(), 2);

        // Short buffer, identity matrix, and zero dimensions are rejected.
        assert!(CpuFrame::try_from_nv12(4, 4, 4, 16, 4, ColorMatrix::Bt709, false, buf).is_none());
        assert!(
            CpuFrame::try_from_nv12(
                2,
                2,
                2,
                4,
                2,
                ColorMatrix::Identity,
                false,
                Arc::from(vec![0u8; 6])
            )
            .is_none()
        );
        assert!(
            CpuFrame::try_from_nv12(0, 2, 2, 0, 2, ColorMatrix::Bt709, false, Arc::from([]))
                .is_none()
        );
    }

    #[test]
    fn from_rgba_overflow_does_not_panic() {
        let f = CpuFrame::from_rgba(u32::MAX, u32::MAX, &[]);
        assert_eq!((f.width, f.height), (0, 0));
        assert!(f.pixels.is_empty());
    }

    #[test]
    fn alloc_arc_filled_and_zeroed() {
        let a = unsafe {
            alloc_arc_filled(16, |dst| {
                for (i, b) in dst.iter_mut().enumerate() {
                    b.write((i * 3) as u8);
                }
            })
        };
        assert_eq!(a.len(), 16);
        assert_eq!(
            &*a,
            &[0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45]
        );

        let empty = unsafe { alloc_arc_filled(0, |dst| assert!(dst.is_empty())) };
        assert!(empty.is_empty());

        let z = alloc_arc_zeroed(64).expect("zeroed");
        assert!(z.iter().all(|&b| b == 0));
        assert!(alloc_arc_zeroed(MAX_FRAME_BYTES + 1).is_none());
    }
}
