//! YUV conversion, NV12 packing, and bucketed downscaling for CPU video, still, and GIF frames.
//!
//! Shared by all CPU video paths (`libavcodec`, `libdav1d`, `libopenh264`, `libvpx`),
//! plus NVDEC / VA-API / Vulkan CPU-readback fallbacks.
//!
//! A decoder keeps one [`Converter`] for its frames:
//! - when [`Converter::set_output_nv12`] is enabled (GL ES 3.0+ direct NV12 shader path),
//!   all YCbCr inputs (8/10/12/16-bit, 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4 / Mono, planar or
//!   semi-planar) are packed directly into a contiguous 8-bit 4:2:0 NV12 `Arc<[u8]>` buffer
//!   (`1.5 Bpp`, -62.5% RAM/VRAM/PCIe upload, zero CPU YUV->RGB matrix math, zero 10-bit
//!   intermediate scratch on native size);
//! - when NV12 is disabled or the stream carries [`ColorMatrix::Identity`] (planar G, B, R),
//!   frames convert to opaque BGRA8 (`DRM_FORMAT_XRGB8888`) with 14-bit fixed-point math;
//! - frames larger than their display target are downscaled independently per axis to
//!   64x32px buckets with exact power-of-2 snapping (matching Vulkan's `compute_out_size`)
//!   using fast AVX2 2x2 pre-halving followed by an AVX2 `vpshufb` streaming 2-row
//!   separable bilinear pass when needed;
//! - output buffers come from a small shared `Arc<[u8]>` pool (`POOL_KEEP = 3`), and
//!   transient scratch buffers are released as soon as they are no longer needed.

use std::sync::Arc;

pub use crate::frame::ColorMatrix;
use crate::frame::{CpuFrame, MAX_FRAME_BYTES, alloc_arc_filled, alloc_arc_zeroed};

/// Backward-compatible alias for [`ColorMatrix`].
pub type Matrix = ColorMatrix;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chroma {
    /// 4:2:0: one chroma sample per 2x2 pixels.
    Sub420,
    /// 4:2:2: one chroma sample per 2x1 pixels (half width, full height).
    Sub422,
    /// 4:4:0: one chroma sample per 1x2 pixels (full width, half height).
    Sub440,
    /// 4:4:4: full chroma resolution.
    Full,
    /// 4:0:0: luma only.
    Mono,
}

impl Chroma {
    #[inline]
    pub fn shift(self) -> (u32, u32) {
        match self {
            Chroma::Sub420 => (1, 1),
            Chroma::Sub422 => (1, 0),
            Chroma::Sub440 => (0, 1),
            Chroma::Full | Chroma::Mono => (0, 0),
        }
    }
}

/// Plane: bytes + row stride in bytes.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    pub data: &'a [u8],
    pub stride: usize,
}

/// Chroma plane layout.
#[derive(Clone, Copy)]
pub enum ChromaPlanes<'a> {
    /// Separate U and V planes (I420/I422/I440/I444).
    Planar {
        u: Plane<'a>,
        v: Plane<'a>,
    },
    /// Interleaved UV (NV12/NV16/NV24/P010/P016).
    Interleaved(Plane<'a>),
    None,
}

pub struct YuvImage<'a> {
    pub width: u32,
    pub height: u32,
    /// 8, 10, 12, or 16. Above 8, samples are u16 little-endian.
    pub bit_depth: u32,
    pub chroma: Chroma,
    pub matrix: ColorMatrix,
    pub full_range: bool,
    pub y: Plane<'a>,
    pub uv: ChromaPlanes<'a>,
}

const FIX: i32 = 14;

/// Minimum downscaled output dimension when shrinking toward `target` (matches Vulkan).
pub const MIN_OUT_DIM: u32 = 16;
/// Horizontal bucket granularity in pixels for downscaling (matches Vulkan `vk::OUT_BUCKET`).
pub const OUT_BUCKET: u32 = 64;
/// Vertical bucket granularity in pixels (divides 1440, 640, 480, 320 cleanly while staying even).
pub const OUT_BUCKET_H: u32 = 32;

/// Frame size from which the scalar BGRA conversion goes multithreaded (~1 MP).
const PARALLEL_FROM_PIXELS: usize = 1_000_000;
/// With AVX2 one thread converts 4K in ~2 ms: only frames beyond 5K are split.
const PARALLEL_FROM_PIXELS_SIMD: usize = 16_000_000;
/// No more threads than this: the compositor and decoder need CPU too.
const MAX_THREADS: usize = 4;
/// Output buffers a converter keeps for reuse: on screen, waiting, and being written.
const POOL_KEEP: usize = 3;
/// A frame is pre-halved at most this many times.
const MAX_HALVINGS: u32 = 6;

/// Fixed-point coefficients for 8-bit values.
struct Coefs {
    y_off: i32,
    y_mul: i32,
    rv: i32,
    gu: i32,
    gv: i32,
    bu: i32,
    /// [`ColorMatrix::Identity`]: y, u and v are G, B and R, each scaled like luma.
    identity: bool,
}

impl Coefs {
    fn new(matrix: ColorMatrix, full: bool) -> Self {
        let (ys, cs, yo) = if full {
            (1.0, 1.0, 0)
        } else {
            (255.0 / 219.0, 255.0 / 224.0, 16)
        };
        let one = f64::from(1 << FIX);
        let r = |v: f64| (v * one).round() as i32;
        let Some((kr, kb)) = matrix.kr_kb() else {
            return Self {
                y_off: yo,
                y_mul: r(ys),
                rv: 0,
                gu: 0,
                gv: 0,
                bu: 0,
                identity: true,
            };
        };
        let kg = 1.0 - kr - kb;
        Self {
            y_off: yo,
            y_mul: r(ys),
            rv: r(2.0 * (1.0 - kr) * cs),
            gu: r(2.0 * (1.0 - kb) * kb / kg * cs),
            gv: r(2.0 * (1.0 - kr) * kr / kg * cs),
            bu: r(2.0 * (1.0 - kb) * cs),
            identity: false,
        }
    }

    #[inline(always)]
    fn px(&self, y: i32, u: i32, v: i32) -> [u8; 4] {
        let half = 1 << (FIX - 1);
        let clamp = |x: i32| ((x + half) >> FIX).clamp(0, 255) as u8;
        if self.identity {
            let s = |c: i32| clamp((c - self.y_off) * self.y_mul);
            return [s(u), s(y), s(v), 255];
        }
        let y = (y - self.y_off) * self.y_mul;
        let u = u - 128;
        let v = v - 128;
        let r = clamp(y + self.rv * v);
        let g = clamp(y - self.gu * u - self.gv * v);
        let b = clamp(y + self.bu * u);
        [b, g, r, 255]
    }
}

/// Checks that the planes actually fit the image without integer overflow.
fn plane_ok(p: &Plane<'_>, w: usize, h: usize, bytes_per: usize) -> bool {
    if h == 0 {
        return true;
    }
    let Some(row_bytes) = w.checked_mul(bytes_per) else {
        return false;
    };
    if p.stride < row_bytes {
        return false;
    }
    let Some(needed) = p
        .stride
        .checked_mul(h - 1)
        .and_then(|n| n.checked_add(row_bytes))
    else {
        return false;
    };
    p.data.len() >= needed
}

/// Rounded 16-bit -> 8-bit shift (`((v.saturating_add(1 << (shift-1))) >> shift).min(255)`).
#[inline(always)]
fn reduce_sample(v: u16, shift: u32) -> u8 {
    if shift == 0 {
        return v.min(255) as u8;
    }
    if shift >= 16 {
        return 0;
    }
    let half = 1u16 << (shift - 1);
    (v.saturating_add(half) >> shift).min(255) as u8
}

#[inline(always)]
fn avg2(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

#[inline(always)]
fn avg2_u16(a: u16, b: u16) -> u16 {
    ((u32::from(a) + u32::from(b) + 1) >> 1) as u16
}

#[inline(always)]
fn avg4(a: u8, b: u8, c: u8, d: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + u16::from(c) + u16::from(d) + 2) >> 2) as u8
}

#[inline(always)]
fn avg4_u16(a: u16, b: u16, c: u16, d: u16) -> u16 {
    ((u32::from(a) + u32::from(b) + u32::from(c) + u32::from(d) + 2) >> 2) as u16
}

#[inline(always)]
fn lerp7(a: u8, b: u8, w1: u16) -> u8 {
    let w0 = 128 - w1;
    ((u16::from(a) * w0 + u16::from(b) * w1 + 64) >> 7) as u8
}

/// The chroma samples of one row, 8 bit.
#[derive(Clone, Copy)]
enum RowChroma<'a> {
    Planar(&'a [u8], &'a [u8]),
    /// U and V interleaved.
    Interleaved(&'a [u8]),
    None,
}

/// A picture with 8-bit samples, as the BGRA kernels take it. `sub_x` / `sub_y`: one chroma
/// sample stands for two pixels in that direction.
struct Image8<'a> {
    w: usize,
    h: usize,
    y: Plane<'a>,
    uv: ChromaPlanes<'a>,
    sub_x: bool,
    sub_y: bool,
}

impl Image8<'_> {
    fn luma_row(&self, row: usize) -> &[u8] {
        &self.y.data[row * self.y.stride..][..self.w]
    }

    fn chroma_row(&self, row: usize) -> RowChroma<'_> {
        let cw = if self.sub_x {
            self.w.div_ceil(2)
        } else {
            self.w
        };
        let cy = if self.sub_y { row >> 1 } else { row };
        match self.uv {
            ChromaPlanes::Planar { u, v } => RowChroma::Planar(
                &u.data[cy * u.stride..][..cw],
                &v.data[cy * v.stride..][..cw],
            ),
            ChromaPlanes::Interleaved(p) => {
                RowChroma::Interleaved(&p.data[cy * p.stride..][..cw * 2])
            }
            ChromaPlanes::None => RowChroma::None,
        }
    }
}

/// Pixels `from..` of one row: the whole row without AVX2, what is left after its 8-pixel
/// blocks with it (so `from` is a multiple of 8: a chroma sample starts there too).
fn row_scalar(c: &Coefs, y: &[u8], uv: RowChroma<'_>, sub_x: bool, dst: &mut [u8], from: usize) {
    let px = |y: &u8, u: &u8, v: &u8| c.px(i32::from(*y), i32::from(*u), i32::from(*v));
    let dst = &mut dst.as_chunks_mut::<4>().0[from..];
    let y = &y[from..];
    match (uv, sub_x) {
        (RowChroma::Planar(u, v), true) => {
            let uv = u[from / 2..].iter().zip(&v[from / 2..]);
            for ((d, y), (u, v)) in dst.chunks_mut(2).zip(y.chunks(2)).zip(uv) {
                for (d, y) in d.iter_mut().zip(y) {
                    *d = px(y, u, v);
                }
            }
        }
        (RowChroma::Interleaved(p), true) => {
            let uv = p[from..].as_chunks::<2>().0;
            for ((d, y), [u, v]) in dst.chunks_mut(2).zip(y.chunks(2)).zip(uv) {
                for (d, y) in d.iter_mut().zip(y) {
                    *d = px(y, u, v);
                }
            }
        }
        (RowChroma::Planar(u, v), false) => {
            let uv = u[from..].iter().zip(&v[from..]);
            for ((d, y), (u, v)) in dst.iter_mut().zip(y).zip(uv) {
                *d = px(y, u, v);
            }
        }
        (RowChroma::Interleaved(p), false) => {
            let uv = p[from * 2..].as_chunks::<2>().0;
            for ((d, y), [u, v]) in dst.iter_mut().zip(y).zip(uv) {
                *d = px(y, u, v);
            }
        }
        (RowChroma::None, _) => {
            for (d, y) in dst.iter_mut().zip(y) {
                *d = px(y, &128, &128);
            }
        }
    }
}

fn rows_scalar(img: &Image8<'_>, c: &Coefs, first_row: usize, band: &mut [u8]) {
    for (i, dst) in band.chunks_exact_mut(img.w * 4).enumerate() {
        let row = first_row + i;
        row_scalar(c, img.luma_row(row), img.chroma_row(row), img.sub_x, dst, 0);
    }
}

/// AVX2 kernels: bit-exact with the scalar code on every input, width, and stride.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{Coefs, FIX, Image8, RowChroma, row_scalar};

    struct Kernel {
        y_off: __m256i,
        y_mul: __m256i,
        half: __m256i,
        r: __m256i,
        g: __m256i,
        b1: __m256i,
        b2: __m256i,
        bias: __m256i,
        alpha: __m256i,
        order: __m256i,
        twice: __m256i,
    }

    #[target_feature(enable = "avx2")]
    fn pair(lo: i32, hi: i32) -> __m256i {
        _mm256_set1_epi32((lo & 0xffff) | (hi << 16))
    }

    impl Kernel {
        #[target_feature(enable = "avx2")]
        fn new(c: &Coefs) -> Self {
            Self {
                y_off: _mm256_set1_epi32(c.y_off),
                y_mul: pair(c.y_mul, 0),
                half: _mm256_set1_epi32(1 << (FIX - 1)),
                r: pair(0, c.rv),
                g: pair(-c.gu, -c.gv),
                // bu is above 32767 for every matrix, its two halves are not
                b1: pair(c.bu / 2, 0),
                b2: pair(c.bu - c.bu / 2, 0),
                bias: _mm256_set1_epi16(128),
                alpha: _mm256_set1_epi32(255),
                // b0..3 r0..3 g0..3 a0..3 -> b g r a per pixel, in each half
                order: _mm256_setr_epi8(
                    0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15, 0, 8, 4, 12, 1, 9, 5, 13,
                    2, 10, 6, 14, 3, 11, 7, 15,
                ),
                twice: _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3),
            }
        }

        /// 8 pixels. `y`: luma samples, one per 32-bit lane; `uv`: [u, v] per lane.
        #[target_feature(enable = "avx2")]
        fn px8(&self, y: __m256i, uv: __m256i) -> __m256i {
            let y = _mm256_madd_epi16(_mm256_sub_epi32(y, self.y_off), self.y_mul);
            let y = _mm256_add_epi32(y, self.half);
            let uv = _mm256_sub_epi16(uv, self.bias);
            let r = _mm256_add_epi32(y, _mm256_madd_epi16(uv, self.r));
            let g = _mm256_add_epi32(y, _mm256_madd_epi16(uv, self.g));
            let b = _mm256_add_epi32(y, _mm256_madd_epi16(uv, self.b1));
            let b = _mm256_add_epi32(b, _mm256_madd_epi16(uv, self.b2));
            let br = _mm256_packs_epi32(_mm256_srai_epi32(b, FIX), _mm256_srai_epi32(r, FIX));
            let ga = _mm256_packs_epi32(_mm256_srai_epi32(g, FIX), self.alpha);
            _mm256_shuffle_epi8(_mm256_packus_epi16(br, ga), self.order)
        }

        /// 8 Identity (G, B, R) pixels scaled by `(c - y_off) * y_mul`.
        #[target_feature(enable = "avx2")]
        fn identity8(&self, g: __m256i, b: __m256i, r: __m256i) -> __m256i {
            let scale = |ch: __m256i| {
                let s = _mm256_madd_epi16(_mm256_sub_epi32(ch, self.y_off), self.y_mul);
                _mm256_srai_epi32(_mm256_add_epi32(s, self.half), FIX)
            };
            let br = _mm256_packs_epi32(scale(b), scale(r));
            let ga = _mm256_packs_epi32(scale(g), self.alpha);
            _mm256_shuffle_epi8(_mm256_packus_epi16(br, ga), self.order)
        }

        /// Each of 4 [u, v] lanes for two pixels.
        #[target_feature(enable = "avx2")]
        fn twice(&self, uv: __m128i) -> __m256i {
            _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(uv), self.twice)
        }
    }

    #[target_feature(enable = "avx2")]
    fn wide4(s: &[u8; 4]) -> __m128i {
        _mm_cvtepu8_epi32(_mm_cvtsi32_si128(i32::from_le_bytes(*s)))
    }

    #[target_feature(enable = "avx2")]
    fn wide8(s: &[u8; 8]) -> __m256i {
        _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(*s)))
    }

    #[target_feature(enable = "avx2")]
    fn store(dst: &mut [u8; 32], px: __m256i) {
        // SAFETY: an unaligned store of 32 bytes into 32 bytes.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), px) };
    }

    #[target_feature(enable = "avx2")]
    fn uv_pack_shuf() -> __m256i {
        // [U0..7, V0..7] -> [U0, V0, U1, V1, ..., U7, V7] in each 128-bit lane
        _mm256_setr_epi8(
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12,
            5, 13, 6, 14, 7, 15,
        )
    }

    /// Interleave 8-bit planar `u` and `v` -> `out` (`[u0, v0, u1, v1, ...]`), 32 pairs (64 B) at a time.
    /// Returns how many chroma pairs were written.
    #[target_feature(enable = "avx2")]
    pub(super) fn interleave_uv_row(u: &[u8], v: &[u8], out: &mut [u8]) -> usize {
        let blocks = out.as_chunks_mut::<64>().0;
        let done = blocks.len().min(u.len() / 32).min(v.len() / 32) * 32;
        for (o, (ub, vb)) in blocks
            .iter_mut()
            .zip(u.as_chunks::<32>().0.iter().zip(v.as_chunks::<32>().0))
        {
            // SAFETY: unaligned 32-byte loads from 32-byte chunks and 32-byte stores into 64-byte chunk.
            unsafe {
                let vu = _mm256_loadu_si256(ub.as_ptr().cast());
                let vv = _mm256_loadu_si256(vb.as_ptr().cast());
                let lo = _mm256_unpacklo_epi8(vu, vv);
                let hi = _mm256_unpackhi_epi8(vu, vv);
                let out0 = _mm256_permute2x128_si256(lo, hi, 0x20);
                let out1 = _mm256_permute2x128_si256(lo, hi, 0x31);
                _mm256_storeu_si256(o.as_mut_ptr().cast(), out0);
                _mm256_storeu_si256(o.as_mut_ptr().add(32).cast(), out1);
            }
        }
        done
    }

    /// Vertical 2-row average (`(top + bot + 1) >> 1`) of a single row, 32 bytes at a time.
    #[target_feature(enable = "avx2")]
    pub(super) fn avg2_row(top: &[u8], bot: &[u8], out: &mut [u8]) -> usize {
        let blocks = out.as_chunks_mut::<32>().0;
        let done = blocks.len().min(top.len() / 32).min(bot.len() / 32) * 32;
        for (o, (tb, bb)) in blocks
            .iter_mut()
            .zip(top.as_chunks::<32>().0.iter().zip(bot.as_chunks::<32>().0))
        {
            // SAFETY: unaligned 32-byte loads from 32-byte chunks.
            let (vt, vb) = unsafe {
                (
                    _mm256_loadu_si256(tb.as_ptr().cast()),
                    _mm256_loadu_si256(bb.as_ptr().cast()),
                )
            };
            store(o, _mm256_avg_epu8(vt, vb));
        }
        done
    }

    /// Vertical 2-row average on planar U and V fused with UV interleaving (8-bit 4:2:2 -> NV12),
    /// 32 chroma pairs (64 output bytes) at a time. Returns pairs written.
    #[target_feature(enable = "avx2")]
    pub(super) fn avg2_interleave_uv_row(
        u0: &[u8],
        u1: &[u8],
        v0: &[u8],
        v1: &[u8],
        out: &mut [u8],
    ) -> usize {
        let blocks = out.as_chunks_mut::<64>().0;
        let count = blocks
            .len()
            .min(u0.len() / 32)
            .min(u1.len() / 32)
            .min(v0.len() / 32)
            .min(v1.len() / 32);
        let u0s = u0.as_chunks::<32>().0;
        let u1s = u1.as_chunks::<32>().0;
        let v0s = v0.as_chunks::<32>().0;
        let v1s = v1.as_chunks::<32>().0;
        for i in 0..count {
            // SAFETY: i < count guarantees every slice has at least (i + 1) * 32 bytes (64 for out).
            unsafe {
                let vu = _mm256_avg_epu8(
                    _mm256_loadu_si256(u0s[i].as_ptr().cast()),
                    _mm256_loadu_si256(u1s[i].as_ptr().cast()),
                );
                let vv = _mm256_avg_epu8(
                    _mm256_loadu_si256(v0s[i].as_ptr().cast()),
                    _mm256_loadu_si256(v1s[i].as_ptr().cast()),
                );
                let lo = _mm256_unpacklo_epi8(vu, vv);
                let hi = _mm256_unpackhi_epi8(vu, vv);
                _mm256_storeu_si256(
                    blocks[i].as_mut_ptr().cast(),
                    _mm256_permute2x128_si256(lo, hi, 0x20),
                );
                _mm256_storeu_si256(
                    blocks[i].as_mut_ptr().add(32).cast(),
                    _mm256_permute2x128_si256(lo, hi, 0x31),
                );
            }
        }
        count * 32
    }

    /// Rounded 16-bit -> 8-bit reduction (`(u16.saturating_add(half) >> shift).min(255)`),
    /// 32 samples at a time. Requires `1 <= shift < 16`.
    #[target_feature(enable = "avx2")]
    pub(super) fn reduce_row(row: &[u8], out: &mut [u8], shift: u32) -> usize {
        debug_assert!((1..16).contains(&shift));
        let half = _mm256_set1_epi16((1u16 << (shift - 1)) as i16);
        let count = _mm_cvtsi32_si128(shift as i32);
        let src_blocks = row.as_chunks::<64>().0;
        let dst_blocks = out.as_chunks_mut::<32>().0;
        let done = dst_blocks.len().min(src_blocks.len()) * 32;
        for (o, s) in dst_blocks.iter_mut().zip(src_blocks) {
            // SAFETY: unaligned 32-byte loads from each half of 64 bytes.
            let (v0, v1) = unsafe {
                (
                    _mm256_loadu_si256(s.as_ptr().cast()),
                    _mm256_loadu_si256(s.as_ptr().add(32).cast()),
                )
            };
            let s0 = _mm256_srl_epi16(_mm256_adds_epu16(v0, half), count);
            let s1 = _mm256_srl_epi16(_mm256_adds_epu16(v1, half), count);
            let packed = _mm256_packus_epi16(s0, s1);
            store(o, _mm256_permute4x64_epi64(packed, 0b11_01_10_00));
        }
        done
    }

    /// Fused 16-bit -> 8-bit rounded reduction + UV interleaving (10/12/16-bit planar 4:2:0 -> NV12),
    /// 16 chroma pairs (32 output bytes) at a time with zero cross-lane permute and zero scratch.
    #[target_feature(enable = "avx2")]
    pub(super) fn reduce_interleave_uv_row(
        u: &[u8],
        v: &[u8],
        out: &mut [u8],
        shift: u32,
    ) -> usize {
        debug_assert!((1..16).contains(&shift));
        let half = _mm256_set1_epi16((1u16 << (shift - 1)) as i16);
        let count = _mm_cvtsi32_si128(shift as i32);
        let shuf = uv_pack_shuf();
        let blocks = out.as_chunks_mut::<32>().0;
        let done = blocks.len().min(u.len() / 32).min(v.len() / 32) * 16;
        for (o, (ub, vb)) in blocks
            .iter_mut()
            .zip(u.as_chunks::<32>().0.iter().zip(v.as_chunks::<32>().0))
        {
            // SAFETY: unaligned 32-byte loads from 32-byte chunks (16 u16 samples each).
            let (vu, vv) = unsafe {
                (
                    _mm256_loadu_si256(ub.as_ptr().cast()),
                    _mm256_loadu_si256(vb.as_ptr().cast()),
                )
            };
            let su = _mm256_srl_epi16(_mm256_adds_epu16(vu, half), count);
            let sv = _mm256_srl_epi16(_mm256_adds_epu16(vv, half), count);
            let packed = _mm256_packus_epi16(su, sv);
            store(o, _mm256_shuffle_epi8(packed, shuf));
        }
        done
    }

    /// Fused 16-bit vertical 2-row average + rounded reduction + UV interleaving
    /// (10/12/16-bit planar 4:2:2 -> NV12), 16 chroma pairs (32 output bytes) at a time.
    #[target_feature(enable = "avx2")]
    pub(super) fn reduce_avg2_interleave_uv_row(
        u0: &[u8],
        u1: &[u8],
        v0: &[u8],
        v1: &[u8],
        out: &mut [u8],
        shift: u32,
    ) -> usize {
        debug_assert!((1..16).contains(&shift));
        let half = _mm256_set1_epi16((1u16 << (shift - 1)) as i16);
        let count = _mm_cvtsi32_si128(shift as i32);
        let shuf = uv_pack_shuf();
        let blocks = out.as_chunks_mut::<32>().0;
        let n = blocks
            .len()
            .min(u0.len() / 32)
            .min(u1.len() / 32)
            .min(v0.len() / 32)
            .min(v1.len() / 32);
        let u0s = u0.as_chunks::<32>().0;
        let u1s = u1.as_chunks::<32>().0;
        let v0s = v0.as_chunks::<32>().0;
        let v1s = v1.as_chunks::<32>().0;
        for i in 0..n {
            // SAFETY: i < n bounds all four 32-byte loads and the 32-byte store.
            let (au, av) = unsafe {
                (
                    _mm256_avg_epu16(
                        _mm256_loadu_si256(u0s[i].as_ptr().cast()),
                        _mm256_loadu_si256(u1s[i].as_ptr().cast()),
                    ),
                    _mm256_avg_epu16(
                        _mm256_loadu_si256(v0s[i].as_ptr().cast()),
                        _mm256_loadu_si256(v1s[i].as_ptr().cast()),
                    ),
                )
            };
            let su = _mm256_srl_epi16(_mm256_adds_epu16(au, half), count);
            let sv = _mm256_srl_epi16(_mm256_adds_epu16(av, half), count);
            store(
                &mut blocks[i],
                _mm256_shuffle_epi8(_mm256_packus_epi16(su, sv), shuf),
            );
        }
        n * 16
    }

    /// Fused 16-bit vertical 2-row average + rounded reduction on interleaved UV (10/16-bit NV16 -> NV12),
    /// 32 samples (16 UV pairs = 32 output bytes) at a time.
    #[target_feature(enable = "avx2")]
    pub(super) fn reduce_avg2_row(top: &[u8], bot: &[u8], out: &mut [u8], shift: u32) -> usize {
        debug_assert!((1..16).contains(&shift));
        let half = _mm256_set1_epi16((1u16 << (shift - 1)) as i16);
        let count = _mm_cvtsi32_si128(shift as i32);
        let t_blocks = top.as_chunks::<64>().0;
        let b_blocks = bot.as_chunks::<64>().0;
        let d_blocks = out.as_chunks_mut::<32>().0;
        let n = d_blocks.len().min(t_blocks.len()).min(b_blocks.len());
        for i in 0..n {
            // SAFETY: unaligned 32-byte loads from each half of 64-byte chunks.
            let (a0, a1) = unsafe {
                (
                    _mm256_avg_epu16(
                        _mm256_loadu_si256(t_blocks[i].as_ptr().cast()),
                        _mm256_loadu_si256(b_blocks[i].as_ptr().cast()),
                    ),
                    _mm256_avg_epu16(
                        _mm256_loadu_si256(t_blocks[i].as_ptr().add(32).cast()),
                        _mm256_loadu_si256(b_blocks[i].as_ptr().add(32).cast()),
                    ),
                )
            };
            let s0 = _mm256_srl_epi16(_mm256_adds_epu16(a0, half), count);
            let s1 = _mm256_srl_epi16(_mm256_adds_epu16(a1, half), count);
            let packed = _mm256_packus_epi16(s0, s1);
            store(
                &mut d_blocks[i],
                _mm256_permute4x64_epi64(packed, 0b11_01_10_00),
            );
        }
        n * 32
    }

    /// Fused 8-bit 2x2 box average on planar U and V + UV interleaving (4:4:4 -> NV12),
    /// 16 output UV pairs (32 output bytes, 32 input columns) at a time. Returns pairs written.
    #[target_feature(enable = "avx2")]
    pub(super) fn halve_interleave_uv_row(
        u0: &[u8],
        u1: &[u8],
        v0: &[u8],
        v1: &[u8],
        out: &mut [u8],
    ) -> usize {
        let ones = _mm256_set1_epi8(1);
        let two = _mm256_set1_epi16(2);
        let shuf = uv_pack_shuf();
        let avg = |t: __m256i, b: __m256i| {
            let sum =
                _mm256_add_epi16(_mm256_maddubs_epi16(t, ones), _mm256_maddubs_epi16(b, ones));
            _mm256_srli_epi16(_mm256_add_epi16(sum, two), 2)
        };
        let blocks = out.as_chunks_mut::<32>().0;
        let n = blocks
            .len()
            .min(u0.len() / 32)
            .min(u1.len() / 32)
            .min(v0.len() / 32)
            .min(v1.len() / 32);
        let u0s = u0.as_chunks::<32>().0;
        let u1s = u1.as_chunks::<32>().0;
        let v0s = v0.as_chunks::<32>().0;
        let v1s = v1.as_chunks::<32>().0;
        for i in 0..n {
            // SAFETY: i < n bounds all four 32-byte loads.
            let (au, av) = unsafe {
                (
                    avg(
                        _mm256_loadu_si256(u0s[i].as_ptr().cast()),
                        _mm256_loadu_si256(u1s[i].as_ptr().cast()),
                    ),
                    avg(
                        _mm256_loadu_si256(v0s[i].as_ptr().cast()),
                        _mm256_loadu_si256(v1s[i].as_ptr().cast()),
                    ),
                )
            };
            store(
                &mut blocks[i],
                _mm256_shuffle_epi8(_mm256_packus_epi16(au, av), shuf),
            );
        }
        n * 16
    }

    /// Fused 16-bit 2x2 box average + rounded reduction + UV interleaving (10/12/14/16-bit 4:4:4 -> NV12),
    /// 16 output UV pairs (32 output bytes, 32 input u16 columns = 64 input bytes) at a time.
    /// Bit-exact for all `u16` values `0..=65535` and `1 <= shift < 16`.
    #[target_feature(enable = "avx2")]
    pub(super) fn reduce_halve_interleave_uv_row(
        u0: &[u8],
        u1: &[u8],
        v0: &[u8],
        v1: &[u8],
        out: &mut [u8],
        shift: u32,
    ) -> usize {
        debug_assert!((1..16).contains(&shift));
        let mask_lo = _mm256_set1_epi32(0x0000_FFFF);
        let two32 = _mm256_set1_epi32(2);
        let half16 = _mm256_set1_epi16((1u16 << (shift - 1)) as i16);
        let count = _mm_cvtsi32_si128(shift as i32);
        let shuf = uv_pack_shuf();
        let avg_half = |t: __m256i, b: __m256i| {
            let te = _mm256_and_si256(t, mask_lo);
            let to = _mm256_srli_epi32(t, 16);
            let be = _mm256_and_si256(b, mask_lo);
            let bo = _mm256_srli_epi32(b, 16);
            let sum = _mm256_add_epi32(_mm256_add_epi32(te, to), _mm256_add_epi32(be, bo));
            _mm256_srli_epi32(_mm256_add_epi32(sum, two32), 2)
        };
        let avg4_16 = |t0: __m256i, b0: __m256i, t1: __m256i, b1: __m256i| {
            let p = _mm256_packus_epi32(avg_half(t0, b0), avg_half(t1, b1));
            _mm256_permute4x64_epi64(p, 0b11_01_10_00)
        };
        let blocks = out.as_chunks_mut::<32>().0;
        let n = blocks
            .len()
            .min(u0.len() / 64)
            .min(u1.len() / 64)
            .min(v0.len() / 64)
            .min(v1.len() / 64);
        let u0s = u0.as_chunks::<64>().0;
        let u1s = u1.as_chunks::<64>().0;
        let v0s = v0.as_chunks::<64>().0;
        let v1s = v1.as_chunks::<64>().0;
        for i in 0..n {
            // SAFETY: i < n bounds all 64-byte chunks (two 32-byte loads each).
            let (au, av) = unsafe {
                (
                    avg4_16(
                        _mm256_loadu_si256(u0s[i].as_ptr().cast()),
                        _mm256_loadu_si256(u1s[i].as_ptr().cast()),
                        _mm256_loadu_si256(u0s[i].as_ptr().add(32).cast()),
                        _mm256_loadu_si256(u1s[i].as_ptr().add(32).cast()),
                    ),
                    avg4_16(
                        _mm256_loadu_si256(v0s[i].as_ptr().cast()),
                        _mm256_loadu_si256(v1s[i].as_ptr().cast()),
                        _mm256_loadu_si256(v0s[i].as_ptr().add(32).cast()),
                        _mm256_loadu_si256(v1s[i].as_ptr().add(32).cast()),
                    ),
                )
            };
            let su = _mm256_srl_epi16(_mm256_adds_epu16(au, half16), count);
            let sv = _mm256_srl_epi16(_mm256_adds_epu16(av, half16), count);
            store(
                &mut blocks[i],
                _mm256_shuffle_epi8(_mm256_packus_epi16(su, sv), shuf),
            );
        }
        n * 16
    }

    /// Fused 8-bit 2x1 horizontal average on planar U and V + UV interleaving (4:4:0 -> NV12),
    /// 16 output UV pairs (32 output bytes, 32 input columns) at a time. Returns pairs written.
    #[target_feature(enable = "avx2")]
    pub(super) fn halve_x_interleave_uv_row(u: &[u8], v: &[u8], out: &mut [u8]) -> usize {
        let ones = _mm256_set1_epi8(1);
        let one16 = _mm256_set1_epi16(1);
        let shuf = uv_pack_shuf();
        let avg_x = |x: __m256i| {
            _mm256_srli_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x, ones), one16), 1)
        };
        let blocks = out.as_chunks_mut::<32>().0;
        let n = blocks.len().min(u.len() / 32).min(v.len() / 32);
        let us = u.as_chunks::<32>().0;
        let vs = v.as_chunks::<32>().0;
        for i in 0..n {
            // SAFETY: i < n bounds both 32-byte loads.
            let (au, av) = unsafe {
                (
                    avg_x(_mm256_loadu_si256(us[i].as_ptr().cast())),
                    avg_x(_mm256_loadu_si256(vs[i].as_ptr().cast())),
                )
            };
            store(
                &mut blocks[i],
                _mm256_shuffle_epi8(_mm256_packus_epi16(au, av), shuf),
            );
        }
        n * 16
    }

    /// Horizontal 2x1 average (`(a + b + 1) >> 1`) of a single-channel row, 32 output bytes at a time.
    #[target_feature(enable = "avx2")]
    pub(super) fn halve_x_row(src: &[u8], out: &mut [u8]) -> usize {
        let ones = _mm256_set1_epi8(1);
        let one16 = _mm256_set1_epi16(1);
        let avg = |x: __m256i| {
            _mm256_srli_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(x, ones), one16), 1)
        };
        let s_blocks = src.as_chunks::<64>().0;
        let d_blocks = out.as_chunks_mut::<32>().0;
        let n = d_blocks.len().min(s_blocks.len());
        for i in 0..n {
            // SAFETY: unaligned 32-byte loads from each half of 64-byte chunk.
            let (a0, a1) = unsafe {
                (
                    avg(_mm256_loadu_si256(s_blocks[i].as_ptr().cast())),
                    avg(_mm256_loadu_si256(s_blocks[i].as_ptr().add(32).cast())),
                )
            };
            let px = _mm256_packus_epi16(a0, a1);
            store(
                &mut d_blocks[i],
                _mm256_permute4x64_epi64(px, 0b11_01_10_00),
            );
        }
        n * 32
    }

    /// One row of `halve` for a single-channel plane, 32 output bytes at a time.
    #[target_feature(enable = "avx2")]
    pub(super) fn halve_row(top: &[u8], bottom: &[u8], out: &mut [u8]) -> usize {
        let ones = _mm256_set1_epi8(1);
        let two = _mm256_set1_epi16(2);
        let avg = |t: __m256i, b: __m256i| {
            let sum =
                _mm256_add_epi16(_mm256_maddubs_epi16(t, ones), _mm256_maddubs_epi16(b, ones));
            _mm256_srli_epi16(_mm256_add_epi16(sum, two), 2)
        };
        let rows = top
            .as_chunks::<64>()
            .0
            .iter()
            .zip(bottom.as_chunks::<64>().0);
        let blocks = out.as_chunks_mut::<32>().0;
        let done = blocks.len().min(top.len() / 64).min(bottom.len() / 64) * 32;
        for (o, (t, b)) in blocks.iter_mut().zip(rows) {
            // SAFETY: unaligned loads of 32 bytes from each half of 64 bytes.
            let (t0, t1, b0, b1) = unsafe {
                (
                    _mm256_loadu_si256(t.as_ptr().cast()),
                    _mm256_loadu_si256(t.as_ptr().add(32).cast()),
                    _mm256_loadu_si256(b.as_ptr().cast()),
                    _mm256_loadu_si256(b.as_ptr().add(32).cast()),
                )
            };
            let px = _mm256_packus_epi16(avg(t0, b0), avg(t1, b1));
            store(o, _mm256_permute4x64_epi64(px, 0b11_01_10_00));
        }
        done
    }

    #[target_feature(enable = "avx2")]
    fn halve_row_shuffled(top: &[u8], bottom: &[u8], out: &mut [u8], shuf: __m256i) -> usize {
        let ones = _mm256_set1_epi8(1);
        let two = _mm256_set1_epi16(2);
        let avg = |t: __m256i, b: __m256i| {
            let t = _mm256_shuffle_epi8(t, shuf);
            let b = _mm256_shuffle_epi8(b, shuf);
            let sum =
                _mm256_add_epi16(_mm256_maddubs_epi16(t, ones), _mm256_maddubs_epi16(b, ones));
            _mm256_srli_epi16(_mm256_add_epi16(sum, two), 2)
        };
        let rows = top
            .as_chunks::<64>()
            .0
            .iter()
            .zip(bottom.as_chunks::<64>().0);
        let blocks = out.as_chunks_mut::<32>().0;
        let done = blocks.len().min(top.len() / 64).min(bottom.len() / 64) * 32;
        for (o, (t, b)) in blocks.iter_mut().zip(rows) {
            // SAFETY: unaligned loads of 32 bytes from each half of 64 bytes.
            let (t0, t1, b0, b1) = unsafe {
                (
                    _mm256_loadu_si256(t.as_ptr().cast()),
                    _mm256_loadu_si256(t.as_ptr().add(32).cast()),
                    _mm256_loadu_si256(b.as_ptr().cast()),
                    _mm256_loadu_si256(b.as_ptr().add(32).cast()),
                )
            };
            let px = _mm256_packus_epi16(avg(t0, b0), avg(t1, b1));
            store(o, _mm256_permute4x64_epi64(px, 0b11_01_10_00));
        }
        done
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn halve_row_uv(top: &[u8], bottom: &[u8], out: &mut [u8]) -> usize {
        let shuf = _mm256_setr_epi8(
            0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15, 0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9,
            11, 12, 14, 13, 15,
        );
        halve_row_shuffled(top, bottom, out, shuf)
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn halve_row_bgra(top: &[u8], bottom: &[u8], out: &mut [u8]) -> usize {
        let shuf = _mm256_setr_epi8(
            0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15, 0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9,
            13, 10, 14, 11, 15,
        );
        halve_row_shuffled(top, bottom, out, shuf)
    }

    /// Vertical bilinear blend (`((top * (128 - wy) + bot * wy + 64) >> 7)`),
    /// 32 bytes at a time (works identically for 1, 2, or 4 interleaved channels).
    #[target_feature(enable = "avx2")]
    pub(super) fn blend_row(top: &[u8], bot: &[u8], out: &mut [u8], wy: u16) -> usize {
        debug_assert!(wy <= 128);
        let v_w0 = _mm256_set1_epi16((128 - wy) as i16);
        let v_w1 = _mm256_set1_epi16(wy as i16);
        let v_64 = _mm256_set1_epi16(64);
        let blocks = out.as_chunks_mut::<32>().0;
        let n = blocks.len().min(top.len() / 32).min(bot.len() / 32);
        let ts = top.as_chunks::<32>().0;
        let bs = bot.as_chunks::<32>().0;
        for i in 0..n {
            // SAFETY: i < n bounds two 16-byte loads from each 32-byte chunk.
            let (t0, t1, b0, b1) = unsafe {
                (
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(ts[i].as_ptr().cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(ts[i].as_ptr().add(16).cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(bs[i].as_ptr().cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(bs[i].as_ptr().add(16).cast())),
                )
            };
            let r0 = _mm256_srli_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(t0, v_w0), _mm256_mullo_epi16(b0, v_w1)),
                    v_64,
                ),
                7,
            );
            let r1 = _mm256_srli_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(t1, v_w0), _mm256_mullo_epi16(b1, v_w1)),
                    v_64,
                ),
                7,
            );
            let packed = _mm256_packus_epi16(r0, r1);
            store(
                &mut blocks[i],
                _mm256_permute4x64_epi64(packed, 0b11_01_10_00),
            );
        }
        n * 32
    }

    /// Fused vertical bilinear blend (`((top * (128 - wy) + bot * wy + 64) >> 7)`)
    /// on planar U and V + UV interleaving, 16 chroma pairs (32 output bytes) at a time
    /// with zero cross-lane permute and zero intermediate scratch. Returns pairs written.
    #[target_feature(enable = "avx2")]
    pub(super) fn blend_interleave_uv_row(
        u0: &[u8],
        u1: &[u8],
        v0: &[u8],
        v1: &[u8],
        out: &mut [u8],
        wy: u16,
    ) -> usize {
        debug_assert!(wy <= 128);
        let v_w0 = _mm256_set1_epi16((128 - wy) as i16);
        let v_w1 = _mm256_set1_epi16(wy as i16);
        let v_64 = _mm256_set1_epi16(64);
        let shuf = uv_pack_shuf();
        let blocks = out.as_chunks_mut::<32>().0;
        let n = blocks
            .len()
            .min(u0.len() / 16)
            .min(u1.len() / 16)
            .min(v0.len() / 16)
            .min(v1.len() / 16);
        let u0s = u0.as_chunks::<16>().0;
        let u1s = u1.as_chunks::<16>().0;
        let v0s = v0.as_chunks::<16>().0;
        let v1s = v1.as_chunks::<16>().0;
        for i in 0..n {
            // SAFETY: i < n bounds all four 16-byte loads.
            let (ut, ub, vt, vb) = unsafe {
                (
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(u0s[i].as_ptr().cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(u1s[i].as_ptr().cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(v0s[i].as_ptr().cast())),
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(v1s[i].as_ptr().cast())),
                )
            };
            let ru = _mm256_srli_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(ut, v_w0), _mm256_mullo_epi16(ub, v_w1)),
                    v_64,
                ),
                7,
            );
            let rv = _mm256_srli_epi16(
                _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(vt, v_w0), _mm256_mullo_epi16(vb, v_w1)),
                    v_64,
                ),
                7,
            );
            store(
                &mut blocks[i],
                _mm256_shuffle_epi8(_mm256_packus_epi16(ru, rv), shuf),
            );
        }
        n * 16
    }

    /// Precomputed horizontal bilinear resample block for 16 output bytes (16 px for `ch=1`,
    /// 8 px for `ch=2`, 4 px for `ch=4`), using `vpshufb` with `0x80` odd lanes to gather
    /// and zero-extend `u8 -> u16` in a single cycle without `vpgatherdd`.
    #[repr(C, align(32))]
    #[derive(Clone, Copy)]
    pub(super) struct HBlock16 {
        pub(super) shuf_a: [u8; 32],
        pub(super) shuf_b: [u8; 32],
        pub(super) wx: [i16; 16],
        pub(super) base_lo: u32,
        pub(super) base_hi: u32,
    }

    /// Horizontal 7-bit bilinear resample (`((a << 7) + (b - a) * wx + 64) >> 7`),
    /// 16 output bytes per block, bit-exact with scalar `lerp7` for `ch` in `{1, 2, 4}`.
    ///
    /// # Safety
    /// Every block in `blocks` must satisfy `base_lo + 16 <= src.len()` and
    /// `base_hi + 16 <= src.len()`, and `dst.len() >= blocks.len() * 16`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn h_resample_blocks(src: &[u8], dst: &mut [u8], blocks: &[HBlock16]) {
        let v64 = _mm256_set1_epi16(64);
        let zero = _mm256_setzero_si256();
        let dst_chunks = dst.as_chunks_mut::<16>().0;
        for (out, blk) in dst_chunks.iter_mut().zip(blocks) {
            // SAFETY: caller verified `base_lo + 16 <= src.len()` and `base_hi + 16 <= src.len()`.
            unsafe {
                let slo = _mm_loadu_si128(src.as_ptr().add(blk.base_lo as usize).cast());
                let shi = _mm_loadu_si128(src.as_ptr().add(blk.base_hi as usize).cast());
                let vsrc = _mm256_set_m128i(shi, slo);
                let sa = _mm256_loadu_si256(blk.shuf_a.as_ptr().cast());
                let sb = _mm256_loadu_si256(blk.shuf_b.as_ptr().cast());
                let vwx = _mm256_loadu_si256(blk.wx.as_ptr().cast());
                let va = _mm256_shuffle_epi8(vsrc, sa);
                let vb = _mm256_shuffle_epi8(vsrc, sb);
                let diff = _mm256_sub_epi16(vb, va);
                let prod = _mm256_mullo_epi16(diff, vwx);
                let sum = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(va, 7), prod), v64);
                let res = _mm256_srli_epi16(sum, 7);
                let packed = _mm256_packus_epi16(res, zero);
                let lo64 = _mm256_castsi256_si128(packed);
                let hi64 = _mm256_extracti128_si256::<1>(packed);
                let out16 = _mm_unpacklo_epi64(lo64, hi64);
                _mm_storeu_si128(out.as_mut_ptr().cast(), out16);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rows(img: &Image8<'_>, c: &Coefs, first_row: usize, band: &mut [u8]) {
        let k = Kernel::new(c);
        if c.identity {
            let full_direct = c.y_off == 0 && c.y_mul == (1 << FIX);
            let ff = _mm_set1_epi8(-1);
            for (i, dst) in band.chunks_exact_mut(img.w * 4).enumerate() {
                let row = first_row + i;
                let y = img.luma_row(row);
                let uv = img.chroma_row(row);
                if let (RowChroma::Planar(u, v), false) = (uv, img.sub_x) {
                    let blocks = dst
                        .as_chunks_mut::<32>()
                        .0
                        .iter_mut()
                        .zip(y.as_chunks::<8>().0)
                        .zip(u.as_chunks::<8>().0.iter().zip(v.as_chunks::<8>().0));
                    if full_direct {
                        for ((dst, g), (b, r)) in blocks {
                            let vb = _mm_cvtsi64_si128(i64::from_le_bytes(*b));
                            let vg = _mm_cvtsi64_si128(i64::from_le_bytes(*g));
                            let vr = _mm_cvtsi64_si128(i64::from_le_bytes(*r));
                            let bg = _mm_unpacklo_epi8(vb, vg);
                            let ra = _mm_unpacklo_epi8(vr, ff);
                            let lo = _mm_unpacklo_epi16(bg, ra);
                            let hi = _mm_unpackhi_epi16(bg, ra);
                            // SAFETY: two unaligned 16-byte stores into 32-byte chunk.
                            unsafe {
                                _mm_storeu_si128(dst.as_mut_ptr().cast(), lo);
                                _mm_storeu_si128(dst.as_mut_ptr().add(16).cast(), hi);
                            }
                        }
                    } else {
                        for ((dst, g), (b, r)) in blocks {
                            store(dst, k.identity8(wide8(g), wide8(b), wide8(r)));
                        }
                    }
                    row_scalar(c, y, uv, img.sub_x, dst, y.len() / 8 * 8);
                } else {
                    row_scalar(c, y, uv, img.sub_x, dst, 0);
                }
            }
            return;
        }
        for (i, dst) in band.chunks_exact_mut(img.w * 4).enumerate() {
            let row = first_row + i;
            let y = img.luma_row(row);
            let uv = img.chroma_row(row);
            let blocks = dst
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(y.as_chunks::<8>().0);
            match (uv, img.sub_x) {
                (RowChroma::Planar(u, v), true) => {
                    let uv = u.as_chunks::<4>().0.iter().zip(v.as_chunks::<4>().0);
                    for ((dst, y), (u, v)) in blocks.zip(uv) {
                        let uv = _mm_or_si128(wide4(u), _mm_slli_epi32(wide4(v), 16));
                        store(dst, k.px8(wide8(y), k.twice(uv)));
                    }
                }
                (RowChroma::Planar(u, v), false) => {
                    let uv = u.as_chunks::<8>().0.iter().zip(v.as_chunks::<8>().0);
                    for ((dst, y), (u, v)) in blocks.zip(uv) {
                        let uv = _mm256_or_si256(wide8(u), _mm256_slli_epi32(wide8(v), 16));
                        store(dst, k.px8(wide8(y), uv));
                    }
                }
                (RowChroma::Interleaved(p), true) => {
                    for ((dst, y), p) in blocks.zip(p.as_chunks::<8>().0) {
                        let uv = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(*p)));
                        store(dst, k.px8(wide8(y), k.twice(uv)));
                    }
                }
                (RowChroma::Interleaved(p), false) => {
                    for ((dst, y), p) in blocks.zip(p.as_chunks::<16>().0) {
                        // SAFETY: an unaligned load of 16 bytes from 16 bytes.
                        let p = unsafe { _mm_loadu_si128(p.as_ptr().cast()) };
                        store(dst, k.px8(wide8(y), _mm256_cvtepu8_epi16(p)));
                    }
                }
                (RowChroma::None, _) => {
                    for (dst, y) in blocks {
                        store(dst, k.px8(wide8(y), k.bias));
                    }
                }
            }
            row_scalar(c, y, uv, img.sub_x, dst, y.len() / 8 * 8);
        }
    }
}

fn has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn rows(img: &Image8<'_>, c: &Coefs, first_row: usize, band: &mut [u8], simd: bool) {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` is only set after AVX2 was detected (has_simd).
        unsafe { avx2::rows(img, c, first_row, band) };
        return;
    }
    let _ = simd;
    rows_scalar(img, c, first_row, band);
}

/// `out`: `w * h * 4` bytes.
fn convert8(img: &Image8<'_>, c: &Coefs, out: &mut [u8], simd: bool) {
    let from = if simd {
        PARALLEL_FROM_PIXELS_SIMD
    } else {
        PARALLEL_FROM_PIXELS
    };
    let threads = if img.w * img.h >= from {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(MAX_THREADS))
    } else {
        1
    };
    if threads <= 1 {
        rows(img, c, 0, out, simd);
        return;
    }
    let rows_per = img.h.div_ceil(threads);
    std::thread::scope(|scope| {
        for (i, band) in out.chunks_mut(rows_per * img.w * 4).enumerate() {
            scope.spawn(move || rows(img, c, i * rows_per, band, simd));
        }
    });
}

// ------------------------------------------------------------------ row primitives

fn reduce_row_into(row: &[u8], out: &mut [u8], shift: u32, simd: bool) {
    let n = out.len();
    if n == 0 {
        return;
    }
    let use_simd = simd && (1..16).contains(&shift);
    #[cfg(target_arch = "x86_64")]
    let done = if use_simd {
        // SAFETY: `simd` was gated by `has_simd()`, and `1 <= shift < 16`.
        unsafe { avx2::reduce_row(row, out, shift) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = use_simd;
        0
    };
    for (o, s) in out[done..]
        .iter_mut()
        .zip(row[done * 2..].as_chunks::<2>().0)
    {
        *o = reduce_sample(u16::from_le_bytes(*s), shift);
    }
}

/// `rows` rows of `n` 16-bit samples -> 8 bit, rows packed into `dst`.
fn reduce_into_slice(
    src: &Plane<'_>,
    n: usize,
    rows: usize,
    shift: u32,
    dst: &mut [u8],
    simd: bool,
) {
    if n == 0 || rows == 0 {
        return;
    }
    for (r, out) in dst.chunks_exact_mut(n).take(rows).enumerate() {
        let row = &src.data[r * src.stride..][..n * 2];
        reduce_row_into(row, out, shift, simd);
    }
}

/// `rows` rows of `n` 16-bit samples -> 8 bit, rows packed.
fn reduce(src: &Plane<'_>, n: usize, rows: usize, shift: u32, dst: &mut Vec<u8>, simd: bool) {
    dst.resize(n * rows, 0);
    reduce_into_slice(src, n, rows, shift, dst, simd);
}

fn interleave_uv_row_into(u: &[u8], v: &[u8], out: &mut [u8], simd: bool) {
    #[cfg(target_arch = "x86_64")]
    let done = if simd {
        // SAFETY: `simd` was gated by `has_simd()`.
        unsafe { avx2::interleave_uv_row(u, v, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    for (o, (&ub, &vb)) in out[done * 2..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(u[done..].iter().zip(&v[done..]))
    {
        *o = [ub, vb];
    }
}

fn avg2_row_into(top: &[u8], bot: &[u8], out: &mut [u8], simd: bool) {
    #[cfg(target_arch = "x86_64")]
    let done = if simd {
        // SAFETY: `simd` was gated by `has_simd()`.
        unsafe { avx2::avg2_row(top, bot, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    for (o, (&t, &b)) in out[done..]
        .iter_mut()
        .zip(top[done..].iter().zip(&bot[done..]))
    {
        *o = avg2(t, b);
    }
}

fn avg2_interleave_uv_row_into(
    u0: &[u8],
    u1: &[u8],
    v0: &[u8],
    v1: &[u8],
    out: &mut [u8],
    simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    let done = if simd {
        // SAFETY: `simd` was gated by `has_simd()`.
        unsafe { avx2::avg2_interleave_uv_row(u0, u1, v0, v1, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    for (o, ((&a, &b), (&c, &d))) in out[done * 2..].as_chunks_mut::<2>().0.iter_mut().zip(
        u0[done..]
            .iter()
            .zip(&u1[done..])
            .zip(v0[done..].iter().zip(&v1[done..])),
    ) {
        *o = [avg2(a, b), avg2(c, d)];
    }
}

fn reduce_interleave_uv_row_into(u: &[u8], v: &[u8], out: &mut [u8], shift: u32, simd: bool) {
    let use_simd = simd && (1..16).contains(&shift);
    #[cfg(target_arch = "x86_64")]
    let done = if use_simd {
        // SAFETY: `simd` was gated by `has_simd()`, and `1 <= shift < 16`.
        unsafe { avx2::reduce_interleave_uv_row(u, v, out, shift) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = use_simd;
        0
    };
    for (o, (ub, vb)) in out[done * 2..].as_chunks_mut::<2>().0.iter_mut().zip(
        u[done * 2..]
            .as_chunks::<2>()
            .0
            .iter()
            .zip(v[done * 2..].as_chunks::<2>().0),
    ) {
        *o = [
            reduce_sample(u16::from_le_bytes(*ub), shift),
            reduce_sample(u16::from_le_bytes(*vb), shift),
        ];
    }
}

fn reduce_avg2_interleave_uv_row_into(
    u0: &[u8],
    u1: &[u8],
    v0: &[u8],
    v1: &[u8],
    out: &mut [u8],
    shift: u32,
    simd: bool,
) {
    let use_simd = simd && (1..16).contains(&shift);
    #[cfg(target_arch = "x86_64")]
    let done = if use_simd {
        // SAFETY: `simd` was gated by `has_simd()`, and `1 <= shift < 16`.
        unsafe { avx2::reduce_avg2_interleave_uv_row(u0, u1, v0, v1, out, shift) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = use_simd;
        0
    };
    let u0c = u0[done * 2..].as_chunks::<2>().0;
    let u1c = u1[done * 2..].as_chunks::<2>().0;
    let v0c = v0[done * 2..].as_chunks::<2>().0;
    let v1c = v1[done * 2..].as_chunks::<2>().0;
    for (o, ((a, b), (c, d))) in out[done * 2..]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(u0c.iter().zip(u1c).zip(v0c.iter().zip(v1c)))
    {
        let ua = avg2_u16(u16::from_le_bytes(*a), u16::from_le_bytes(*b));
        let va = avg2_u16(u16::from_le_bytes(*c), u16::from_le_bytes(*d));
        *o = [reduce_sample(ua, shift), reduce_sample(va, shift)];
    }
}

fn reduce_avg2_row_into(top: &[u8], bot: &[u8], out: &mut [u8], shift: u32, simd: bool) {
    let use_simd = simd && (1..16).contains(&shift);
    #[cfg(target_arch = "x86_64")]
    let done = if use_simd {
        // SAFETY: `simd` was gated by `has_simd()`, and `1 <= shift < 16`.
        unsafe { avx2::reduce_avg2_row(top, bot, out, shift) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = use_simd;
        0
    };
    let tc = top[done * 2..].as_chunks::<2>().0;
    let bc = bot[done * 2..].as_chunks::<2>().0;
    for (o, (t, b)) in out[done..].iter_mut().zip(tc.iter().zip(bc)) {
        *o = reduce_sample(
            avg2_u16(u16::from_le_bytes(*t), u16::from_le_bytes(*b)),
            shift,
        );
    }
}

/// Fused 8-bit 2x2 average + interleave for planar 4:4:4 -> NV12 (handles odd widths).
fn halve_interleave_uv_row_into(
    u0: &[u8],
    u1: &[u8],
    v0: &[u8],
    v1: &[u8],
    src_w: usize,
    out: &mut [u8],
    simd: bool,
) {
    let even_w = src_w & !1;
    #[cfg(target_arch = "x86_64")]
    let done = if simd {
        // SAFETY: `simd` was gated by `has_simd()`.
        unsafe {
            avx2::halve_interleave_uv_row(
                &u0[..even_w],
                &u1[..even_w],
                &v0[..even_w],
                &v1[..even_w],
                out,
            )
        }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    let out_pairs = out.as_chunks_mut::<2>().0;
    let even_pairs = even_w / 2;
    for (p, dst) in out_pairs[done..even_pairs].iter_mut().enumerate() {
        let x = (done + p) * 2;
        *dst = [
            avg4(u0[x], u0[x + 1], u1[x], u1[x + 1]),
            avg4(v0[x], v0[x + 1], v1[x], v1[x + 1]),
        ];
    }
    if src_w & 1 != 0 {
        let x = src_w - 1;
        out_pairs[even_pairs] = [avg2(u0[x], u1[x]), avg2(v0[x], v1[x])];
    }
}

/// Fused 16-bit 2x2 average + rounded reduction + interleave for planar 4:4:4 -> NV12 (handles odd widths).
#[allow(clippy::too_many_arguments)]
fn reduce_halve_interleave_uv_row_into(
    u0: &[u8],
    u1: &[u8],
    v0: &[u8],
    v1: &[u8],
    src_w: usize,
    out: &mut [u8],
    shift: u32,
    simd: bool,
) {
    let even_w = src_w & !1;
    let even_bytes = even_w * 2;
    let use_simd = simd && (1..16).contains(&shift);
    #[cfg(target_arch = "x86_64")]
    let done = if use_simd {
        // SAFETY: `simd` was gated by `has_simd()`, and `1 <= shift < 16`.
        unsafe {
            avx2::reduce_halve_interleave_uv_row(
                &u0[..even_bytes],
                &u1[..even_bytes],
                &v0[..even_bytes],
                &v1[..even_bytes],
                out,
                shift,
            )
        }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = (use_simd, even_bytes);
        0
    };
    let out_pairs = out.as_chunks_mut::<2>().0;
    let even_pairs = even_w / 2;
    let u0w = u0.as_chunks::<2>().0;
    let u1w = u1.as_chunks::<2>().0;
    let v0w = v0.as_chunks::<2>().0;
    let v1w = v1.as_chunks::<2>().0;
    for (p, dst) in out_pairs[done..even_pairs].iter_mut().enumerate() {
        let x = (done + p) * 2;
        let ua = avg4_u16(
            u16::from_le_bytes(u0w[x]),
            u16::from_le_bytes(u0w[x + 1]),
            u16::from_le_bytes(u1w[x]),
            u16::from_le_bytes(u1w[x + 1]),
        );
        let va = avg4_u16(
            u16::from_le_bytes(v0w[x]),
            u16::from_le_bytes(v0w[x + 1]),
            u16::from_le_bytes(v1w[x]),
            u16::from_le_bytes(v1w[x + 1]),
        );
        *dst = [reduce_sample(ua, shift), reduce_sample(va, shift)];
    }
    if src_w & 1 != 0 {
        let x = src_w - 1;
        let ua = avg2_u16(u16::from_le_bytes(u0w[x]), u16::from_le_bytes(u1w[x]));
        let va = avg2_u16(u16::from_le_bytes(v0w[x]), u16::from_le_bytes(v1w[x]));
        out_pairs[even_pairs] = [reduce_sample(ua, shift), reduce_sample(va, shift)];
    }
}

/// Fused 8-bit 2x1 horizontal average + interleave for planar 4:4:0 -> NV12 (handles odd widths).
fn halve_x_interleave_uv_row_into(u: &[u8], v: &[u8], src_w: usize, out: &mut [u8], simd: bool) {
    let even_w = src_w & !1;
    #[cfg(target_arch = "x86_64")]
    let done = if simd {
        // SAFETY: `simd` was gated by `has_simd()`.
        unsafe { avx2::halve_x_interleave_uv_row(&u[..even_w], &v[..even_w], out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    let out_pairs = out.as_chunks_mut::<2>().0;
    let even_pairs = even_w / 2;
    for (p, dst) in out_pairs[done..even_pairs].iter_mut().enumerate() {
        let x = (done + p) * 2;
        *dst = [avg2(u[x], u[x + 1]), avg2(v[x], v[x + 1])];
    }
    if src_w & 1 != 0 {
        let x = src_w - 1;
        out_pairs[even_pairs] = [u[x], v[x]];
    }
}

fn blend_row_into(top: &[u8], bot: &[u8], out: &mut [u8], wy: u16, simd: bool) {
    if wy == 0 {
        out.copy_from_slice(&top[..out.len()]);
        return;
    }
    if wy >= 128 {
        out.copy_from_slice(&bot[..out.len()]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let done = if simd {
        // SAFETY: `simd` was gated by `has_simd()`, and `0 < wy < 128`.
        unsafe { avx2::blend_row(top, bot, out, wy) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    for (o, (&t, &b)) in out[done..]
        .iter_mut()
        .zip(top[done..].iter().zip(&bot[done..]))
    {
        *o = lerp7(t, b, wy);
    }
}

/// Fused vertical bilinear blend of planar `u0/u1` + `v0/v1` directly into interleaved UV `out`.
fn blend_interleave_uv_row_into(
    u0: &[u8],
    u1: &[u8],
    v0: &[u8],
    v1: &[u8],
    out: &mut [u8],
    wy: u16,
    simd: bool,
) {
    if wy == 0 {
        interleave_uv_row_into(u0, v0, out, simd);
        return;
    }
    if wy >= 128 {
        interleave_uv_row_into(u1, v1, out, simd);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let done = if simd {
        // SAFETY: `simd` was gated by `has_simd()`, and `0 < wy < 128`.
        unsafe { avx2::blend_interleave_uv_row(u0, u1, v0, v1, out, wy) }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    for (o, ((&ut, &ub), (&vt, &vb))) in out[done * 2..].as_chunks_mut::<2>().0.iter_mut().zip(
        u0[done..]
            .iter()
            .zip(&u1[done..])
            .zip(v0[done..].iter().zip(&v1[done..])),
    ) {
        *o = [lerp7(ut, ub, wy), lerp7(vt, vb, wy)];
    }
}

// ------------------------------------------------------------------ 2x2 / 1x2 / 2x1 halving

/// Single-row 2x2 average (`top`/`bottom` have `ow * 2 * ch` bytes, `out` has `ow * ch` bytes).
fn halve_row_single(top: &[u8], bottom: &[u8], ch: usize, out: &mut [u8], simd: bool) {
    match ch {
        1 => {
            #[cfg(target_arch = "x86_64")]
            let done = if simd {
                // SAFETY: `simd` is only set after AVX2 was detected (has_simd).
                unsafe { avx2::halve_row(top, bottom, out) }
            } else {
                0
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done = {
                let _ = simd;
                0
            };
            let pairs = top[done * 2..]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(bottom[done * 2..].as_chunks::<2>().0);
            for (o, (t, b)) in out[done..].iter_mut().zip(pairs) {
                *o = avg4(t[0], t[1], b[0], b[1]);
            }
        }
        2 => {
            #[cfg(target_arch = "x86_64")]
            let done = if simd {
                // SAFETY: `simd` is only set after AVX2 was detected (has_simd).
                unsafe { avx2::halve_row_uv(top, bottom, out) }
            } else {
                0
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done = {
                let _ = simd;
                0
            };
            let quads = top[done * 2..]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(bottom[done * 2..].as_chunks::<4>().0);
            for (o, (t, b)) in out[done..].as_chunks_mut::<2>().0.iter_mut().zip(quads) {
                *o = [avg4(t[0], t[2], b[0], b[2]), avg4(t[1], t[3], b[1], b[3])];
            }
        }
        4 => {
            #[cfg(target_arch = "x86_64")]
            let done = if simd {
                // SAFETY: `simd` is only set after AVX2 was detected (has_simd).
                unsafe { avx2::halve_row_bgra(top, bottom, out) }
            } else {
                0
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done = {
                let _ = simd;
                0
            };
            let pairs = top[done * 2..]
                .as_chunks::<8>()
                .0
                .iter()
                .zip(bottom[done * 2..].as_chunks::<8>().0);
            for (o, (t, b)) in out[done..].as_chunks_mut::<4>().0.iter_mut().zip(pairs) {
                *o = [
                    avg4(t[0], t[4], b[0], b[4]),
                    avg4(t[1], t[5], b[1], b[5]),
                    avg4(t[2], t[6], b[2], b[6]),
                    avg4(t[3], t[7], b[3], b[7]),
                ];
            }
        }
        _ => unreachable!("unsupported channel count {ch}"),
    }
}

/// Half the size into a pre-sized output slice of `(w / 2) * (h / 2) * ch` bytes.
/// `ch`: interleaved channels per pixel (1, 2 for UV, or 4 for BGRA).
fn halve_into(
    src: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    ch: usize,
    dst: &mut [u8],
    simd: bool,
) {
    let (ow, oh) = (w / 2, h / 2);
    if ow == 0 || oh == 0 {
        return;
    }
    debug_assert_eq!(dst.len(), ow * oh * ch);
    for (r, out) in dst.chunks_exact_mut(ow * ch).enumerate() {
        let top = &src[2 * r * stride..][..ow * 2 * ch];
        let bottom = &src[(2 * r + 1) * stride..][..ow * 2 * ch];
        halve_row_single(top, bottom, ch, out, simd);
    }
}

/// Streaming 2-row 16-bit -> 8-bit 2x2 halving directly into `dst`, keeping only 2 rows
/// (`tmp_a`/`tmp_b`) in L1 cache and avoiding a full-frame `deep` intermediate buffer.
#[allow(clippy::too_many_arguments)]
fn halve_deep_into(
    src: &Plane<'_>,
    w: usize,
    h: usize,
    ch: usize,
    shift: u32,
    dst: &mut [u8],
    tmp_a: &mut Vec<u8>,
    tmp_b: &mut Vec<u8>,
    simd: bool,
) {
    let (ow, oh) = (w / 2, h / 2);
    if ow == 0 || oh == 0 {
        return;
    }
    let cols = ow * 2 * ch;
    tmp_a.resize(cols, 0);
    tmp_b.resize(cols, 0);
    let src_bytes = cols * 2;
    for (r, out) in dst.chunks_exact_mut(ow * ch).enumerate() {
        let top16 = &src.data[2 * r * src.stride..][..src_bytes];
        let bot16 = &src.data[(2 * r + 1) * src.stride..][..src_bytes];
        reduce_row_into(top16, &mut tmp_a[..cols], shift, simd);
        reduce_row_into(bot16, &mut tmp_b[..cols], shift, simd);
        halve_row_single(&tmp_a[..cols], &tmp_b[..cols], ch, out, simd);
    }
}

/// Streaming 2-row 16-bit -> 8-bit 1x2 vertical halving into 8-bit `dst`.
#[allow(clippy::too_many_arguments)]
fn halve_y_deep_plane(
    src: &Plane<'_>,
    w: usize,
    h: usize,
    ch: usize,
    shift: u32,
    dst: &mut Vec<u8>,
    tmp_a: &mut Vec<u8>,
    tmp_b: &mut Vec<u8>,
    simd: bool,
) -> usize {
    let oh = h.div_ceil(2);
    let row_bytes = w * ch;
    let src_bytes = row_bytes * 2;
    dst.resize(row_bytes * oh, 0);
    tmp_a.resize(row_bytes, 0);
    tmp_b.resize(row_bytes, 0);
    for (r, out) in dst.chunks_exact_mut(row_bytes).enumerate() {
        let y0 = r * 2;
        let y1 = (y0 + 1).min(h - 1);
        reduce_row_into(
            &src.data[y0 * src.stride..][..src_bytes],
            &mut tmp_a[..row_bytes],
            shift,
            simd,
        );
        if y1 == y0 {
            out.copy_from_slice(&tmp_a[..row_bytes]);
        } else {
            reduce_row_into(
                &src.data[y1 * src.stride..][..src_bytes],
                &mut tmp_b[..row_bytes],
                shift,
                simd,
            );
            avg2_row_into(&tmp_a[..row_bytes], &tmp_b[..row_bytes], out, simd);
        }
    }
    oh
}

/// Streaming 1-row 16-bit -> 8-bit 2x1 horizontal halving into 8-bit `dst`.
#[allow(clippy::too_many_arguments)]
fn halve_x_deep_plane(
    src: &Plane<'_>,
    w: usize,
    h: usize,
    ch: usize,
    shift: u32,
    dst: &mut Vec<u8>,
    tmp_a: &mut Vec<u8>,
    simd: bool,
) -> usize {
    let ow = w.div_ceil(2);
    let even_w = w & !1;
    let row_bytes = w * ch;
    let src_bytes = row_bytes * 2;
    dst.resize(ow * ch * h, 0);
    tmp_a.resize(row_bytes, 0);
    for (r, out) in dst.chunks_exact_mut(ow * ch).enumerate() {
        reduce_row_into(
            &src.data[r * src.stride..][..src_bytes],
            &mut tmp_a[..row_bytes],
            shift,
            simd,
        );
        let row = &tmp_a[..row_bytes];
        match ch {
            1 => {
                #[cfg(target_arch = "x86_64")]
                let done = if simd {
                    // SAFETY: `simd` was gated by `has_simd()`.
                    unsafe { avx2::halve_x_row(&row[..even_w], out) }
                } else {
                    0
                };
                #[cfg(not(target_arch = "x86_64"))]
                let done = {
                    let _ = simd;
                    0
                };
                let even_out = even_w / 2;
                for x in done..even_out {
                    out[x] = avg2(row[x * 2], row[x * 2 + 1]);
                }
                if w & 1 != 0 {
                    out[even_out] = row[w - 1];
                }
            }
            2 => {
                let pairs = out.as_chunks_mut::<2>().0;
                let even_out = even_w / 2;
                for (x, dst_pair) in pairs[..even_out].iter_mut().enumerate() {
                    let i = x * 4;
                    *dst_pair = [avg2(row[i], row[i + 2]), avg2(row[i + 1], row[i + 3])];
                }
                if w & 1 != 0 {
                    let i = (w - 1) * 2;
                    pairs[even_out] = [row[i], row[i + 1]];
                }
            }
            _ => unreachable!("unsupported channel count {ch}"),
        }
    }
    ow
}

fn halve(src: &[u8], stride: usize, w: usize, h: usize, ch: usize, dst: &mut Vec<u8>, simd: bool) {
    let (ow, oh) = (w / 2, h / 2);
    dst.resize(ow * oh * ch, 0);
    halve_into(src, stride, w, h, ch, dst, simd);
}

/// Vertical-only 1x2 halving (`(w, h) -> (w, h.div_ceil(2))`, odd last row duplicated).
fn halve_y_plane(
    src: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    ch: usize,
    dst: &mut Vec<u8>,
    simd: bool,
) -> usize {
    let oh = h.div_ceil(2);
    let row_bytes = w * ch;
    dst.resize(row_bytes * oh, 0);
    for (r, out) in dst.chunks_exact_mut(row_bytes).enumerate() {
        let y0 = r * 2;
        let y1 = (y0 + 1).min(h - 1);
        let top = &src[y0 * stride..][..row_bytes];
        let bot = &src[y1 * stride..][..row_bytes];
        avg2_row_into(top, bot, out, simd);
    }
    oh
}

/// Horizontal-only 2x1 halving (`(w, h) -> (w.div_ceil(2), h)`, odd last pixel duplicated).
fn halve_x_plane(
    src: &[u8],
    stride: usize,
    w: usize,
    h: usize,
    ch: usize,
    dst: &mut Vec<u8>,
    simd: bool,
) -> usize {
    let ow = w.div_ceil(2);
    let even_w = w & !1;
    dst.resize(ow * ch * h, 0);
    for (r, out) in dst.chunks_exact_mut(ow * ch).enumerate() {
        let row = &src[r * stride..][..w * ch];
        match ch {
            1 => {
                #[cfg(target_arch = "x86_64")]
                let done = if simd {
                    // SAFETY: `simd` was gated by `has_simd()`.
                    unsafe { avx2::halve_x_row(&row[..even_w], out) }
                } else {
                    0
                };
                #[cfg(not(target_arch = "x86_64"))]
                let done = {
                    let _ = simd;
                    0
                };
                let even_out = even_w / 2;
                for x in done..even_out {
                    out[x] = avg2(row[x * 2], row[x * 2 + 1]);
                }
                if w & 1 != 0 {
                    out[even_out] = row[w - 1];
                }
            }
            2 => {
                let pairs = out.as_chunks_mut::<2>().0;
                let even_out = even_w / 2;
                for (x, dst) in pairs[..even_out].iter_mut().enumerate() {
                    let i = x * 4;
                    *dst = [avg2(row[i], row[i + 2]), avg2(row[i + 1], row[i + 3])];
                }
                if w & 1 != 0 {
                    let i = (w - 1) * 2;
                    pairs[even_out] = [row[i], row[i + 1]];
                }
            }
            _ => unreachable!("unsupported channel count {ch}"),
        }
    }
    ow
}

/// How many 2x2 halvings keep an image of `(w, h)` covering `target` without upscaling.
/// Returns 0 when either target side is 0 ("at its own size").
pub(crate) fn halvings_for(w: usize, h: usize, target: (u32, u32)) -> u32 {
    if target.0 == 0 || target.1 == 0 {
        return 0;
    }
    let (tw, th) = (target.0 as usize, target.1 as usize);
    let mut n = 0;
    while n < MAX_HALVINGS && (w >> (n + 1)) >= tw && (h >> (n + 1)) >= th {
        n += 1;
    }
    n
}

/// Bucket a single axis from `src` down toward `target` using `bucket` granularity,
/// snapping to an exact even power-of-2 halving `src >> n` whenever it falls in
/// `[min_d, rounded]` so common splits (`1920x1080 -> 960x540`, `2560x1440 -> 1280x720`,
/// `3840x2160 -> 1920x1080`, `1080x1920 -> 540x960`) hit the 1-pass AVX2 2x2 fast path.
fn bucket_axis(src: u32, target: u32, bucket: u32) -> u32 {
    if src <= target {
        return src;
    }
    let min_d = target.max(MIN_OUT_DIM).min(src);
    let rounded = min_d.div_ceil(bucket).saturating_mul(bucket);
    let mut best_pow2 = 0u32;
    for n in 1..=MAX_HALVINGS {
        let h = src >> n;
        if h < min_d {
            break;
        }
        if (src & ((1u32 << n) - 1)) == 0 && (h & 1) == 0 && h <= rounded {
            best_pow2 = h;
        }
    }
    if best_pow2 > 0 {
        return best_pow2;
    }
    if rounded >= src {
        return src;
    }
    rounded.max(MIN_OUT_DIM).min(src)
}

/// Independent-axis output dimensions covering `target`, rounded up to `OUT_BUCKET` (64px)
/// width / `OUT_BUCKET_H` (32px) height buckets with exact power-of-2 snapping so small
/// window resizes avoid buffer/texture churn while mismatched aspect ratios (`2560x1920` on
/// `2560x1440`, portrait `1080x1920` in `1279x614`) and 4K media downscale without upscaling.
///
/// For tiny images smaller than a single bucket, falls back to exact power-of-2
/// [`halvings_for`] so small images still shrink cleanly when shown in tiny boxes.
pub(crate) fn compute_out_size(src: (u32, u32), target: (u32, u32)) -> (u32, u32) {
    let (sw, sh) = (src.0.max(1), src.1.max(1));
    let (tw, th) = target;
    if tw == 0 || th == 0 {
        return (sw, sh);
    }
    if sw <= OUT_BUCKET && sh <= OUT_BUCKET {
        let n = halvings_for(sw as usize, sh as usize, target);
        return if n > 0 { (sw >> n, sh >> n) } else { (sw, sh) };
    }
    (
        bucket_axis(sw, tw, OUT_BUCKET),
        bucket_axis(sh, th, OUT_BUCKET_H),
    )
}

// ------------------------------------------------------------------ streaming 2-row bilinear resampler

#[derive(Clone, Copy)]
struct Tap {
    x0: u32,
    x1: u32,
    wx: u8, // 0..=127
}

/// Precomputed horizontal tap table for a specific `(src_w, dst_w, ch)` tuple,
/// holding both the scalar taps and (on x86_64) L1-resident AVX2 `vpshufb` blocks.
#[derive(Default)]
struct TapTable {
    key: (usize, usize, usize),
    taps: Vec<Tap>,
    #[cfg(target_arch = "x86_64")]
    blocks: Vec<avx2::HBlock16>,
    #[cfg(target_arch = "x86_64")]
    tail_px: usize,
}

impl TapTable {
    fn rebuild(&mut self, src_w: usize, dst_w: usize, ch: usize) {
        self.taps.clear();
        self.taps.reserve(dst_w);
        if src_w > 0 && dst_w > 0 {
            let max_fp = ((src_w - 1) as i64) << 7;
            let denom = (dst_w as i64) * 2;
            for x in 0..dst_w {
                let num = ((2 * x as i64 + 1) * (src_w as i64)) << 7;
                let pos = (num / denom - 64).clamp(0, max_fp);
                let x0 = (pos >> 7) as usize;
                let x1 = (x0 + 1).min(src_w - 1);
                let wx = if x0 == x1 { 0 } else { (pos & 127) as u8 };
                self.taps.push(Tap {
                    x0: x0 as u32,
                    x1: x1 as u32,
                    wx,
                });
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            self.blocks.clear();
            let px_per_lane = 8 / ch;
            let px_per_block = px_per_lane * 2;
            let src_bytes = src_w * ch;
            let mut i = 0usize;
            if px_per_block > 0 && src_bytes >= 16 {
                self.blocks.reserve(dst_w / px_per_block);
                while i + px_per_block <= dst_w {
                    let lo_base_px = self.taps[i].x0 as usize;
                    let lo_max_px = self.taps[i + px_per_lane - 1].x1 as usize;
                    let hi_base_px = self.taps[i + px_per_lane].x0 as usize;
                    let hi_max_px = self.taps[i + px_per_block - 1].x1 as usize;
                    let lo_base = lo_base_px * ch;
                    let hi_base = hi_base_px * ch;
                    if lo_max_px < lo_base_px
                        || hi_max_px < hi_base_px
                        || (lo_max_px - lo_base_px + 1) * ch > 16
                        || (hi_max_px - hi_base_px + 1) * ch > 16
                        || lo_base + 16 > src_bytes
                        || hi_base + 16 > src_bytes
                    {
                        break;
                    }
                    let mut shuf_a = [0x80u8; 32];
                    let mut shuf_b = [0x80u8; 32];
                    let mut wx = [0i16; 16];
                    for lane in 0..2 {
                        let base_px = if lane == 0 { lo_base_px } else { hi_base_px };
                        for k in 0..px_per_lane {
                            let t = self.taps[i + lane * px_per_lane + k];
                            let da = (t.x0 as usize - base_px) * ch;
                            let db = (t.x1 as usize - base_px) * ch;
                            for c in 0..ch {
                                let slot = lane * 8 + k * ch + c;
                                shuf_a[slot * 2] = (da + c) as u8;
                                shuf_b[slot * 2] = (db + c) as u8;
                                wx[slot] = i16::from(t.wx);
                            }
                        }
                    }
                    self.blocks.push(avx2::HBlock16 {
                        shuf_a,
                        shuf_b,
                        wx,
                        base_lo: lo_base as u32,
                        base_hi: hi_base as u32,
                    });
                    i += px_per_block;
                }
            }
            self.tail_px = i;
        }
        self.key = (src_w, dst_w, ch);
    }
}

/// Reusable L1-cache-resident scratch for streaming separable bilinear downscaling
/// and 2-row 16-bit -> 8-bit streaming reduction.
#[derive(Default)]
pub(crate) struct ResampleScratch {
    /// 2-slot tap cache so Y and UV planes never evict each other's tap tables each frame.
    tap_slots: [TapTable; 2],
    next_slot: usize,
    row_a: Vec<u8>,
    row_b: Vec<u8>,
    /// Extra row buffers for planar U+V -> interleaved UV scaling.
    row_c: Vec<u8>,
    row_d: Vec<u8>,
    /// L1-resident single-row buffers for streaming >8-bit -> 8-bit downscaling.
    deep_a: Vec<u8>,
    deep_b: Vec<u8>,
}

impl ResampleScratch {
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    fn select_taps(&mut self, src_w: usize, dst_w: usize, ch: usize) -> usize {
        let key = (src_w, dst_w, ch);
        if self.tap_slots[0].key == key && self.tap_slots[0].taps.len() == dst_w {
            self.next_slot = 1;
            return 0;
        }
        if self.tap_slots[1].key == key && self.tap_slots[1].taps.len() == dst_w {
            self.next_slot = 0;
            return 1;
        }
        let slot = self.next_slot;
        self.tap_slots[slot].rebuild(src_w, dst_w, ch);
        self.next_slot = slot ^ 1;
        slot
    }
}

fn h_resample_row(src: &[u8], dst: &mut [u8], table: &TapTable, ch: usize, simd: bool) {
    #[cfg(target_arch = "x86_64")]
    let tail_px = if simd && !table.blocks.is_empty() {
        // SAFETY: `simd` was gated by `has_simd()`; `TapTable::rebuild` verified every
        // block's `base_lo + 16 <= src_w * ch` and `base_hi + 16 <= src_w * ch`, and
        // `dst.len() == dst_w * ch >= table.blocks.len() * 16`.
        unsafe { avx2::h_resample_blocks(src, dst, &table.blocks) };
        table.tail_px
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let tail_px = {
        let _ = simd;
        0
    };
    let tail_taps = &table.taps[tail_px..];
    match ch {
        1 => {
            for (o, t) in dst[tail_px..].iter_mut().zip(tail_taps) {
                *o = lerp7(src[t.x0 as usize], src[t.x1 as usize], u16::from(t.wx));
            }
        }
        2 => {
            for (o, t) in dst[tail_px * 2..]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(tail_taps)
            {
                let (i0, i1, w) = (t.x0 as usize * 2, t.x1 as usize * 2, u16::from(t.wx));
                *o = [
                    lerp7(src[i0], src[i1], w),
                    lerp7(src[i0 + 1], src[i1 + 1], w),
                ];
            }
        }
        4 => {
            for (o, t) in dst[tail_px * 4..]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(tail_taps)
            {
                let (i0, i1, w) = (t.x0 as usize * 4, t.x1 as usize * 4, u16::from(t.wx));
                *o = [
                    lerp7(src[i0], src[i1], w),
                    lerp7(src[i0 + 1], src[i1 + 1], w),
                    lerp7(src[i0 + 2], src[i1 + 2], w),
                    lerp7(src[i0 + 3], src[i1 + 3], w),
                ];
            }
        }
        _ => unreachable!("unsupported channel count {ch}"),
    }
}

#[inline]
fn v_tap(y: usize, src_h: usize, dst_h: usize) -> (usize, usize, u16) {
    let max_fp = ((src_h - 1) as i64) << 7;
    let num = ((2 * y as i64 + 1) * (src_h as i64)) << 7;
    let pos = (num / ((dst_h as i64) * 2) - 64).clamp(0, max_fp);
    let y0 = (pos >> 7) as usize;
    let y1 = (y0 + 1).min(src_h - 1);
    let wy = if y0 == y1 { 0 } else { (pos & 127) as u16 };
    (y0, y1, wy)
}

/// Streaming 2-row separable bilinear resample of an interleaved `ch`-channel plane
/// (`ch` in `{1, 2, 4}`) from `(src_w, src_h)` to `(dst_w, dst_h)` directly into `dst`.
/// When `deep_shift` is `Some(shift)`, reads 16-bit LE samples and streams reduction
/// through a single L1-resident row buffer (`0 B` full-frame `deep` allocation).
#[allow(clippy::too_many_arguments)]
fn resample_plane_into(
    src: &[u8],
    src_stride: usize,
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    ch: usize,
    deep_shift: Option<u32>,
    dst: &mut [u8],
    dst_stride: usize,
    scratch: &mut ResampleScratch,
    simd: bool,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    let row_bytes = dst_w * ch;
    let src_row_bytes = src_w * ch;
    if src_w == dst_w && src_h == dst_h {
        if let Some(shift) = deep_shift {
            for r in 0..dst_h {
                reduce_row_into(
                    &src[r * src_stride..][..row_bytes * 2],
                    &mut dst[r * dst_stride..][..row_bytes],
                    shift,
                    simd,
                );
            }
        } else {
            for r in 0..dst_h {
                dst[r * dst_stride..][..row_bytes]
                    .copy_from_slice(&src[r * src_stride..][..row_bytes]);
            }
        }
        return;
    }
    if src_w == dst_w {
        if let Some(shift) = deep_shift {
            scratch.deep_a.resize(row_bytes, 0);
            scratch.deep_b.resize(row_bytes, 0);
            let src_16 = row_bytes * 2;
            for y in 0..dst_h {
                let (y0, y1, wy) = v_tap(y, src_h, dst_h);
                let out = &mut dst[y * dst_stride..][..row_bytes];
                if wy == 0 || y1 == y0 {
                    reduce_row_into(&src[y0 * src_stride..][..src_16], out, shift, simd);
                } else if wy >= 128 {
                    reduce_row_into(&src[y1 * src_stride..][..src_16], out, shift, simd);
                } else {
                    reduce_row_into(
                        &src[y0 * src_stride..][..src_16],
                        &mut scratch.deep_a[..row_bytes],
                        shift,
                        simd,
                    );
                    reduce_row_into(
                        &src[y1 * src_stride..][..src_16],
                        &mut scratch.deep_b[..row_bytes],
                        shift,
                        simd,
                    );
                    blend_row_into(
                        &scratch.deep_a[..row_bytes],
                        &scratch.deep_b[..row_bytes],
                        out,
                        wy,
                        simd,
                    );
                }
            }
        } else {
            for y in 0..dst_h {
                let (y0, y1, wy) = v_tap(y, src_h, dst_h);
                let top = &src[y0 * src_stride..][..row_bytes];
                let bot = &src[y1 * src_stride..][..row_bytes];
                let out = &mut dst[y * dst_stride..][..row_bytes];
                blend_row_into(top, bot, out, wy, simd);
            }
        }
        return;
    }

    let tap_slot = scratch.select_taps(src_w, dst_w, ch);
    scratch.row_a.resize(row_bytes, 0);
    scratch.row_b.resize(row_bytes, 0);
    if deep_shift.is_some() {
        scratch.deep_a.resize(src_row_bytes, 0);
    }
    let table = &scratch.tap_slots[tap_slot];
    let mut cached_a: usize = usize::MAX;
    let mut cached_b: usize = usize::MAX;

    let h_into = |row_idx: usize, dst_row: &mut [u8], deep_buf: &mut [u8]| {
        if let Some(shift) = deep_shift {
            reduce_row_into(
                &src[row_idx * src_stride..][..src_row_bytes * 2],
                &mut deep_buf[..src_row_bytes],
                shift,
                simd,
            );
            h_resample_row(&deep_buf[..src_row_bytes], dst_row, table, ch, simd);
        } else {
            h_resample_row(
                &src[row_idx * src_stride..][..src_row_bytes],
                dst_row,
                table,
                ch,
                simd,
            );
        }
    };

    for y in 0..dst_h {
        let (y0, y1, wy) = v_tap(y, src_h, dst_h);
        if cached_a != y0 && cached_b != y0 {
            if cached_a != y1 {
                h_into(y0, &mut scratch.row_a[..row_bytes], &mut scratch.deep_a);
                cached_a = y0;
            } else {
                h_into(y0, &mut scratch.row_b[..row_bytes], &mut scratch.deep_a);
                cached_b = y0;
            }
        }
        if y1 != y0 && cached_a != y1 && cached_b != y1 {
            if cached_a != y0 {
                h_into(y1, &mut scratch.row_a[..row_bytes], &mut scratch.deep_a);
                cached_a = y1;
            } else {
                h_into(y1, &mut scratch.row_b[..row_bytes], &mut scratch.deep_a);
                cached_b = y1;
            }
        }
        let top = if cached_a == y0 {
            &scratch.row_a[..row_bytes]
        } else {
            &scratch.row_b[..row_bytes]
        };
        let bot = if cached_a == y1 {
            &scratch.row_a[..row_bytes]
        } else {
            &scratch.row_b[..row_bytes]
        };
        let out = &mut dst[y * dst_stride..][..row_bytes];
        blend_row_into(top, bot, out, wy, simd);
    }
}

/// Streaming 2-row separable bilinear resample of planar U + V `(src_w, src_h)` directly into
/// interleaved UV `(dst_w, dst_h)` (`dst_stride >= dst_w * 2`). Supports both 8-bit (`None`)
/// and streaming >8-bit (`Some(shift)`) inputs with zero full-frame intermediate buffers.
#[allow(clippy::too_many_arguments)]
fn resample_planar_uv_interleaved_into(
    u: &Plane<'_>,
    v: &Plane<'_>,
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    deep_shift: Option<u32>,
    dst: &mut [u8],
    dst_stride: usize,
    scratch: &mut ResampleScratch,
    simd: bool,
) {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return;
    }
    if src_w == dst_w && src_h == dst_h {
        if let Some(shift) = deep_shift {
            for r in 0..dst_h {
                reduce_interleave_uv_row_into(
                    &u.data[r * u.stride..][..src_w * 2],
                    &v.data[r * v.stride..][..src_w * 2],
                    &mut dst[r * dst_stride..][..dst_w * 2],
                    shift,
                    simd,
                );
            }
        } else {
            for r in 0..dst_h {
                interleave_uv_row_into(
                    &u.data[r * u.stride..][..src_w],
                    &v.data[r * v.stride..][..src_w],
                    &mut dst[r * dst_stride..][..dst_w * 2],
                    simd,
                );
            }
        }
        return;
    }
    if src_w == dst_w {
        if let Some(shift) = deep_shift {
            scratch.deep_a.resize(src_w, 0);
            scratch.deep_b.resize(src_w, 0);
            scratch.row_a.resize(src_w, 0);
            scratch.row_b.resize(src_w, 0);
            let src_16 = src_w * 2;
            for y in 0..dst_h {
                let (y0, y1, wy) = v_tap(y, src_h, dst_h);
                if wy == 0 || y1 == y0 {
                    reduce_interleave_uv_row_into(
                        &u.data[y0 * u.stride..][..src_16],
                        &v.data[y0 * v.stride..][..src_16],
                        &mut dst[y * dst_stride..][..dst_w * 2],
                        shift,
                        simd,
                    );
                } else if wy >= 128 {
                    reduce_interleave_uv_row_into(
                        &u.data[y1 * u.stride..][..src_16],
                        &v.data[y1 * v.stride..][..src_16],
                        &mut dst[y * dst_stride..][..dst_w * 2],
                        shift,
                        simd,
                    );
                } else {
                    reduce_row_into(
                        &u.data[y0 * u.stride..][..src_16],
                        &mut scratch.deep_a[..src_w],
                        shift,
                        simd,
                    );
                    reduce_row_into(
                        &u.data[y1 * u.stride..][..src_16],
                        &mut scratch.deep_b[..src_w],
                        shift,
                        simd,
                    );
                    reduce_row_into(
                        &v.data[y0 * v.stride..][..src_16],
                        &mut scratch.row_a[..src_w],
                        shift,
                        simd,
                    );
                    reduce_row_into(
                        &v.data[y1 * v.stride..][..src_16],
                        &mut scratch.row_b[..src_w],
                        shift,
                        simd,
                    );
                    blend_interleave_uv_row_into(
                        &scratch.deep_a[..src_w],
                        &scratch.deep_b[..src_w],
                        &scratch.row_a[..src_w],
                        &scratch.row_b[..src_w],
                        &mut dst[y * dst_stride..][..dst_w * 2],
                        wy,
                        simd,
                    );
                }
            }
        } else {
            for y in 0..dst_h {
                let (y0, y1, wy) = v_tap(y, src_h, dst_h);
                blend_interleave_uv_row_into(
                    &u.data[y0 * u.stride..][..src_w],
                    &u.data[y1 * u.stride..][..src_w],
                    &v.data[y0 * v.stride..][..src_w],
                    &v.data[y1 * v.stride..][..src_w],
                    &mut dst[y * dst_stride..][..dst_w * 2],
                    wy,
                    simd,
                );
            }
        }
        return;
    }

    let tap_slot = scratch.select_taps(src_w, dst_w, 1);
    scratch.row_a.resize(dst_w, 0);
    scratch.row_b.resize(dst_w, 0);
    scratch.row_c.resize(dst_w, 0);
    scratch.row_d.resize(dst_w, 0);
    if deep_shift.is_some() {
        scratch.deep_a.resize(src_w, 0);
    }
    let table = &scratch.tap_slots[tap_slot];
    let mut cached_a: usize = usize::MAX;
    let mut cached_b: usize = usize::MAX;

    let h_into = |p: &Plane<'_>, row_idx: usize, dst_row: &mut [u8], deep_buf: &mut [u8]| {
        if let Some(shift) = deep_shift {
            reduce_row_into(
                &p.data[row_idx * p.stride..][..src_w * 2],
                &mut deep_buf[..src_w],
                shift,
                simd,
            );
            h_resample_row(&deep_buf[..src_w], dst_row, table, 1, simd);
        } else {
            h_resample_row(
                &p.data[row_idx * p.stride..][..src_w],
                dst_row,
                table,
                1,
                simd,
            );
        }
    };

    for y in 0..dst_h {
        let (y0, y1, wy) = v_tap(y, src_h, dst_h);
        if cached_a != y0 && cached_b != y0 {
            if cached_a != y1 {
                h_into(u, y0, &mut scratch.row_a[..dst_w], &mut scratch.deep_a);
                h_into(v, y0, &mut scratch.row_c[..dst_w], &mut scratch.deep_a);
                cached_a = y0;
            } else {
                h_into(u, y0, &mut scratch.row_b[..dst_w], &mut scratch.deep_a);
                h_into(v, y0, &mut scratch.row_d[..dst_w], &mut scratch.deep_a);
                cached_b = y0;
            }
        }
        if y1 != y0 && cached_a != y1 && cached_b != y1 {
            if cached_a != y0 {
                h_into(u, y1, &mut scratch.row_a[..dst_w], &mut scratch.deep_a);
                h_into(v, y1, &mut scratch.row_c[..dst_w], &mut scratch.deep_a);
                cached_a = y1;
            } else {
                h_into(u, y1, &mut scratch.row_b[..dst_w], &mut scratch.deep_a);
                h_into(v, y1, &mut scratch.row_d[..dst_w], &mut scratch.deep_a);
                cached_b = y1;
            }
        }
        let (ut, vt) = if cached_a == y0 {
            (&scratch.row_a[..dst_w], &scratch.row_c[..dst_w])
        } else {
            (&scratch.row_b[..dst_w], &scratch.row_d[..dst_w])
        };
        let (ub, vb) = if cached_a == y1 {
            (&scratch.row_a[..dst_w], &scratch.row_c[..dst_w])
        } else {
            (&scratch.row_b[..dst_w], &scratch.row_d[..dst_w])
        };
        blend_interleave_uv_row_into(
            ut,
            ub,
            vt,
            vb,
            &mut dst[y * dst_stride..][..dst_w * 2],
            wy,
            simd,
        );
    }
}

// ------------------------------------------------------------------ BGRA scaling helpers (Still & GIF)

fn halve_bgra_into_with(
    src: &[u8],
    w: u32,
    h: u32,
    n: u32,
    scratch: &mut [Vec<u8>; 2],
    dst: &mut [u8],
    simd: bool,
) {
    debug_assert!(n >= 1);
    let (mut cw, mut ch) = (w as usize, h as usize);
    if n == 1 {
        halve_into(src, cw * 4, cw, ch, 4, dst, simd);
        return;
    }
    let [a, b] = scratch;
    halve(src, cw * 4, cw, ch, 4, a, simd);
    let mut cur = 0;
    for _ in 1..n - 1 {
        (cw, ch) = (cw / 2, ch / 2);
        if cur == 0 {
            halve(a, cw * 4, cw, ch, 4, b, simd);
        } else {
            halve(b, cw * 4, cw, ch, 4, a, simd);
        }
        cur ^= 1;
    }
    (cw, ch) = (cw / 2, ch / 2);
    let last = if cur == 0 { a.as_slice() } else { b.as_slice() };
    halve_into(last, cw * 4, cw, ch, 4, dst, simd);
}

/// Halves packed premultiplied BGRA `n >= 1` times directly into `dst`
/// (`(w >> n) * (h >> n) * 4` bytes), reusing `scratch` only when `n >= 2`.
pub(crate) fn halve_bgra_into(
    src: &[u8],
    w: u32,
    h: u32,
    n: u32,
    scratch: &mut [Vec<u8>; 2],
    dst: &mut [u8],
) {
    halve_bgra_into_with(src, w, h, n, scratch, dst, has_simd());
}

/// Halves packed premultiplied BGRA `n` times into a newly allocated `Arc<[u8]>`.
pub(crate) fn halve_bgra_n(src: &[u8], w: u32, h: u32, n: u32) -> (u32, u32, Arc<[u8]>) {
    if n == 0 {
        return (w, h, src.into());
    }
    let (ow, oh) = (w >> n, h >> n);
    let len = ow as usize * oh as usize * 4;
    let mut out = alloc_arc_zeroed(len).unwrap_or_else(|| Arc::from([]));
    let mut scratch: [Vec<u8>; 2] = Default::default();
    if let Some(dst) = Arc::get_mut(&mut out) {
        halve_bgra_into(src, w, h, n, &mut scratch, dst);
    }
    (ow, oh, out)
}

/// Scratch buffers for [`scale_bgra_into`] (reused across GIF frames, cleared when unused).
#[derive(Default)]
pub(crate) struct BgraScaleScratch {
    halves: [Vec<u8>; 2],
    resample: ResampleScratch,
}

impl BgraScaleScratch {
    pub(crate) fn clear(&mut self) {
        self.halves = Default::default();
        self.resample.clear();
    }
}

fn scale_bgra_into_with(
    src: &[u8],
    (sw, sh): (u32, u32),
    (dw, dh): (u32, u32),
    scratch: &mut BgraScaleScratch,
    dst: &mut [u8],
    simd: bool,
) {
    let (sw_u, sh_u, dw_u, dh_u) = (sw as usize, sh as usize, dw as usize, dh as usize);
    if sw == dw && sh == dh {
        dst.copy_from_slice(&src[..dw_u * dh_u * 4]);
        scratch.clear();
        return;
    }
    let n = halvings_for(sw_u, sh_u, (dw, dh));
    let (hw, hh) = (sw_u >> n, sh_u >> n);
    if n > 0 && hw == dw_u && hh == dh_u {
        scratch.resample.clear();
        halve_bgra_into_with(src, sw, sh, n, &mut scratch.halves, dst, simd);
        if n < 2 {
            scratch.halves = Default::default();
        }
        return;
    }
    if n == 0 {
        scratch.halves = Default::default();
        resample_plane_into(
            src,
            sw_u * 4,
            (sw_u, sh_u),
            (dw_u, dh_u),
            4,
            None,
            dst,
            dw_u * 4,
            &mut scratch.resample,
            simd,
        );
    } else {
        let idx = halve_n(
            &Plane {
                data: src,
                stride: sw_u * 4,
            },
            (sw_u, sh_u),
            4,
            n,
            &mut scratch.halves,
            simd,
        );
        if n == 1 && !scratch.halves[1].is_empty() {
            scratch.halves[1] = Vec::new();
        }
        resample_plane_into(
            &scratch.halves[idx],
            hw * 4,
            (hw, hh),
            (dw_u, dh_u),
            4,
            None,
            dst,
            dw_u * 4,
            &mut scratch.resample,
            simd,
        );
    }
}

/// Downscales packed premultiplied BGRA from `(sw, sh)` to `(dw, dh)` directly into `dst`,
/// preserving premultiplied alpha (`B, G, R <= A`) with AVX2 pre-halving + bilinear blend.
pub(crate) fn scale_bgra_into(
    src: &[u8],
    src_size: (u32, u32),
    dst_size: (u32, u32),
    scratch: &mut BgraScaleScratch,
    dst: &mut [u8],
) {
    scale_bgra_into_with(src, src_size, dst_size, scratch, dst, has_simd());
}

/// `src` halved `n >= 1` times, back and forth between the two buffers. Returns the one
/// that holds the result: rows of `w >> n` pixels, packed.
fn halve_n(
    src: &Plane<'_>,
    (mut w, mut h): (usize, usize),
    ch: usize,
    n: u32,
    bufs: &mut [Vec<u8>; 2],
    simd: bool,
) -> usize {
    let [a, b] = bufs;
    halve(src.data, src.stride, w, h, ch, a, simd);
    let mut cur = 0;
    for _ in 1..n {
        (w, h) = (w / 2, h / 2);
        if cur == 0 {
            halve(a, w * ch, w, h, ch, b, simd);
        } else {
            halve(b, w * ch, w, h, ch, a, simd);
        }
        cur ^= 1;
    }
    cur
}

/// Pre-halve an 8-bit plane (`ch` bytes/sample) until each dimension is `< 2 * target`,
/// covering 2x2, vertical-only 1x2 (4:2:2), and horizontal-only 2x1 (4:4:0) reductions.
/// Returns `None` if no halving was needed (caller uses `src` directly), or
/// `Some((idx, w, h, steps))` pointing into `bufs[idx]` with packed stride `w * ch`.
fn prehalve_plane(
    src: &Plane<'_>,
    (mut w, mut h): (usize, usize),
    (tw, th): (usize, usize),
    ch: usize,
    bufs: &mut [Vec<u8>; 2],
    simd: bool,
) -> Option<(usize, usize, usize, u32)> {
    let n2 = halvings_for(w, h, (tw as u32, th as u32));
    let mut cur: Option<usize> = None;
    let mut steps = 0u32;
    if n2 > 0 {
        let idx = halve_n(src, (w, h), ch, n2, bufs, simd);
        w >>= n2;
        h >>= n2;
        cur = Some(idx);
        steps += n2;
    }
    // 4:2:2 vertical excess: halve vertically until height < 2 * th.
    while h >= th.saturating_mul(2) && h > 1 {
        let next = match cur {
            None => {
                h = halve_y_plane(src.data, src.stride, w, h, ch, &mut bufs[0], simd);
                0
            }
            Some(0) => {
                let [a, b] = bufs;
                h = halve_y_plane(a, w * ch, w, h, ch, b, simd);
                1
            }
            Some(_) => {
                let [a, b] = bufs;
                h = halve_y_plane(b, w * ch, w, h, ch, a, simd);
                0
            }
        };
        cur = Some(next);
        steps += 1;
    }
    // 4:4:0 horizontal excess: halve horizontally until width < 2 * tw.
    while w >= tw.saturating_mul(2) && w > 1 {
        let next = match cur {
            None => {
                w = halve_x_plane(src.data, src.stride, w, h, ch, &mut bufs[0], simd);
                0
            }
            Some(0) => {
                let [a, b] = bufs;
                w = halve_x_plane(a, w * ch, w, h, ch, b, simd);
                1
            }
            Some(_) => {
                let [a, b] = bufs;
                w = halve_x_plane(b, w * ch, w, h, ch, a, simd);
                0
            }
        };
        cur = Some(next);
        steps += 1;
    }
    cur.map(|idx| (idx, w, h, steps))
}

/// Pre-halve a 16-bit plane (`ch` u16 channels/pixel) directly into 8-bit `bufs`,
/// performing the first halving pass with 2-row L1 streaming reduction so zero full-frame
/// `deep` buffer is allocated. Returns `None` if no halving step was needed.
#[allow(clippy::too_many_arguments)]
fn prehalve_plane_deep(
    src: &Plane<'_>,
    (mut w, mut h): (usize, usize),
    (tw, th): (usize, usize),
    ch: usize,
    shift: u32,
    bufs: &mut [Vec<u8>; 2],
    tmp_a: &mut Vec<u8>,
    tmp_b: &mut Vec<u8>,
    simd: bool,
) -> Option<(usize, usize, usize, u32)> {
    let n2 = halvings_for(w, h, (tw as u32, th as u32));
    let mut cur: Option<usize> = None;
    let mut steps = 0u32;
    if n2 > 0 {
        let (ow, oh) = (w / 2, h / 2);
        bufs[0].resize(ow * oh * ch, 0);
        halve_deep_into(src, w, h, ch, shift, &mut bufs[0], tmp_a, tmp_b, simd);
        w = ow;
        h = oh;
        let mut idx = 0usize;
        for _ in 1..n2 {
            let [a, b] = bufs;
            if idx == 0 {
                halve(a, w * ch, w, h, ch, b, simd);
            } else {
                halve(b, w * ch, w, h, ch, a, simd);
            }
            w /= 2;
            h /= 2;
            idx ^= 1;
        }
        cur = Some(idx);
        steps += n2;
    }
    while h >= th.saturating_mul(2) && h > 1 {
        let next = match cur {
            None => {
                h = halve_y_deep_plane(src, w, h, ch, shift, &mut bufs[0], tmp_a, tmp_b, simd);
                0
            }
            Some(0) => {
                let [a, b] = bufs;
                h = halve_y_plane(a, w * ch, w, h, ch, b, simd);
                1
            }
            Some(_) => {
                let [a, b] = bufs;
                h = halve_y_plane(b, w * ch, w, h, ch, a, simd);
                0
            }
        };
        cur = Some(next);
        steps += 1;
    }
    while w >= tw.saturating_mul(2) && w > 1 {
        let next = match cur {
            None => {
                w = halve_x_deep_plane(src, w, h, ch, shift, &mut bufs[0], tmp_a, simd);
                0
            }
            Some(0) => {
                let [a, b] = bufs;
                w = halve_x_plane(a, w * ch, w, h, ch, b, simd);
                1
            }
            Some(_) => {
                let [a, b] = bufs;
                w = halve_x_plane(b, w * ch, w, h, ch, a, simd);
                0
            }
        };
        cur = Some(next);
        steps += 1;
    }
    cur.map(|idx| (idx, w, h, steps))
}

/// Release unused ping-pong halving scratch without thrashing when `steps >= 2` actively uses both.
#[inline]
fn trim_half_pair(bufs: &mut [Vec<u8>; 2], steps: u32) {
    if steps == 0 {
        if !bufs[0].is_empty() {
            bufs[0] = Vec::new();
        }
        if !bufs[1].is_empty() {
            bufs[1] = Vec::new();
        }
    } else if steps == 1 && !bufs[1].is_empty() {
        bufs[1] = Vec::new();
    }
}

// ------------------------------------------------------------------ Buffer pool & Converter

/// Output buffers handed out again once nobody else holds them. A frame's pixels are an
/// `Arc`, so "nobody else" is a reference count of one.
#[derive(Default)]
pub(crate) struct Pool {
    bufs: Vec<Arc<[u8]>>,
}

impl Pool {
    pub(crate) fn take_reused(&mut self, len: usize) -> Option<Arc<[u8]>> {
        // another frame size or format: old buffers are of no use any more
        self.bufs.retain(|b| b.len() == len);
        // `Arc::get_mut` requires both `strong_count == 1` and `weak_count == 0`
        // (e.g. `video/mod.rs` holds `Weak<[u8]>` for duplicate-frame comparison).
        self.bufs
            .iter()
            .position(|b| Arc::strong_count(b) == 1 && Arc::weak_count(b) == 0)
            .map(|i| self.bufs.swap_remove(i))
    }

    pub(crate) fn take(&mut self, len: usize) -> Option<Arc<[u8]>> {
        if len > MAX_FRAME_BYTES {
            return None;
        }
        match self.take_reused(len) {
            Some(b) => Some(b),
            None => alloc_arc_zeroed(len),
        }
    }

    pub(crate) fn keep(&mut self, buf: &Arc<[u8]>) {
        if self.bufs.len() < POOL_KEEP {
            self.bufs.push(Arc::clone(buf));
        }
    }

    /// Drop the buffers nobody uses right now.
    pub(crate) fn trim(&mut self) {
        self.bufs.retain(|b| Arc::strong_count(b) > 1);
    }
}

/// Converts or packs the frames of one video. Keeps what the next frame can use again:
/// the output buffer pool and transient scaling/bit-depth scratch planes.
#[derive(Default)]
pub struct Converter {
    pub(crate) pool: Pool,
    /// Display target size in pixels; `None` = native resolution.
    target: Option<(u32, u32)>,
    /// When true, YCbCr frames emit 8-bit 4:2:0 NV12 (`CpuFormat::Nv12`) instead of BGRA8.
    output_nv12: bool,
    /// Planes reduced from >8-bit to 8-bit when scaling or BGRA conversion needs them.
    deep: [Vec<u8>; 3],
    half_y: [Vec<u8>; 2],
    half_u: [Vec<u8>; 2],
    half_v: [Vec<u8>; 2],
    /// Intermediate resampled planes for BGRA downscale path (1 Bpp each, never 4 Bpp).
    scaled_y: Vec<u8>,
    scaled_u: Vec<u8>,
    scaled_v: Vec<u8>,
    resample: ResampleScratch,
}

impl Converter {
    /// Enable or disable direct NV12 (`CpuFormat::Nv12`) output for YCbCr video frames.
    /// [`ColorMatrix::Identity`] (planar G, B, R) always stays on BGRA8.
    pub fn set_output_nv12(&mut self, enable: bool) {
        self.output_nv12 = enable;
    }

    /// Whether direct NV12 output is currently enabled.
    #[inline]
    pub fn output_nv12(&self) -> bool {
        self.output_nv12
    }

    /// The size the frames are drawn at, in pixels (0 = unknown). Frames larger than
    /// that come out downscaled to 64x32px independent-axis buckets covering it.
    pub fn set_target(&mut self, width: u32, height: u32) {
        self.target = (width > 0 && height > 0).then_some((width, height));
    }

    /// Nobody is watching: give transient memory back.
    pub fn idle(&mut self) {
        self.pool.trim();
        self.release_deep();
        self.release_scale_scratch();
    }

    fn release_deep(&mut self) {
        for v in &mut self.deep {
            if !v.is_empty() {
                *v = Vec::new();
            }
        }
    }

    fn release_scale_scratch(&mut self) {
        for pair in [&mut self.half_y, &mut self.half_u, &mut self.half_v] {
            for v in pair {
                if !v.is_empty() {
                    *v = Vec::new();
                }
            }
        }
        if !self.scaled_y.is_empty() {
            self.scaled_y = Vec::new();
        }
        if !self.scaled_u.is_empty() {
            self.scaled_u = Vec::new();
        }
        if !self.scaled_v.is_empty() {
            self.scaled_v = Vec::new();
        }
        self.resample.clear();
    }

    fn out_size(&self, w: u32, h: u32) -> (usize, usize) {
        match self.target {
            Some(t) => {
                let (ow, oh) = compute_out_size((w, h), t);
                (ow as usize, oh as usize)
            }
            None => (w as usize, h as usize),
        }
    }

    /// Copy an opaque BGRA8 frame (e.g. Vulkan CPU readback) into a pooled `Arc<[u8]>`
    /// with a single copy (no intermediate `Vec -> Arc` copy).
    #[cfg_attr(
        not(any(
            all(any(feature = "vaapi", feature = "vulkan"), target_os = "linux"),
            test
        )),
        allow(dead_code)
    )]
    pub(crate) fn copy_bgra(
        &mut self,
        width: u32,
        height: u32,
        src: &[u8],
        stride: usize,
    ) -> Option<CpuFrame> {
        let (w, h) = (width as usize, height as usize);
        if w == 0 || h == 0 {
            return None;
        }
        let row_bytes = w.checked_mul(4)?;
        let total = row_bytes.checked_mul(h)?;
        if total > MAX_FRAME_BYTES || !plane_ok(&Plane { data: src, stride }, w, h, 4) {
            return None;
        }
        let buf = if let Some(mut reused) = self.pool.take_reused(total) {
            let dst = Arc::get_mut(&mut reused)?;
            if stride == row_bytes {
                dst.copy_from_slice(&src[..total]);
            } else {
                for (r, out_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
                    let start = r * stride;
                    out_row.copy_from_slice(&src[start..start + row_bytes]);
                }
            }
            reused
        } else {
            // SAFETY: every row `0..h` (`total == row_bytes * h` bytes) is copied into `dst`.
            unsafe {
                alloc_arc_filled(total, |dst| {
                    if stride == row_bytes {
                        // SAFETY: `[u8]` and `[MaybeUninit<u8>]` have identical layout; writing
                        // `total` initialized bytes into `dst`.
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            dst.as_mut_ptr().cast::<u8>(),
                            total,
                        );
                    } else {
                        for (r, out_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
                            let start = r * stride;
                            // SAFETY: `start + row_bytes <= src.len()` verified by `plane_ok`.
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr().add(start),
                                out_row.as_mut_ptr().cast::<u8>(),
                                row_bytes,
                            );
                        }
                    }
                })
            }
        };
        self.pool.keep(&buf);
        Some(CpuFrame::from_bgra_opaque(width, height, buf))
    }

    /// Convert or pack `img` according to [`Self::set_output_nv12`] and [`Self::set_target`].
    /// Returns `None` on invalid dimensions, overflow, or short planes.
    pub fn convert(&mut self, img: &YuvImage<'_>) -> Option<CpuFrame> {
        self.convert_with(img, has_simd())
    }

    fn convert_with(&mut self, img: &YuvImage<'_>, simd: bool) -> Option<CpuFrame> {
        let (w, h) = (img.width as usize, img.height as usize);
        if w == 0 || h == 0 || !(8..=16).contains(&img.bit_depth) {
            return None;
        }
        let bpp = if img.bit_depth > 8 { 2 } else { 1 };
        let (sx, sy) = img.chroma.shift();
        let (cw, ch) = (w.div_ceil(1 << sx), h.div_ceil(1 << sy));

        if !plane_ok(&img.y, w, h, bpp) {
            return None;
        }
        let uv = match img.uv {
            _ if img.chroma == Chroma::Mono => ChromaPlanes::None,
            ChromaPlanes::Planar { u, v } => {
                if !plane_ok(&u, cw, ch, bpp) || !plane_ok(&v, cw, ch, bpp) {
                    return None;
                }
                img.uv
            }
            ChromaPlanes::Interleaved(p) => {
                let uv_cols = cw.checked_mul(2)?;
                if !plane_ok(&p, uv_cols, ch, bpp) {
                    return None;
                }
                img.uv
            }
            ChromaPlanes::None => return None,
        };

        if self.output_nv12 && img.matrix != ColorMatrix::Identity {
            self.pack_nv12(img, uv, (cw, ch), bpp, simd)
        } else {
            self.convert_bgra(img, uv, (cw, ch), bpp, simd)
        }
    }

    /// Direct NV12 packing (native or downscaled) into one contiguous pooled `Arc<[u8]>`.
    fn pack_nv12(
        &mut self,
        img: &YuvImage<'_>,
        uv: ChromaPlanes<'_>,
        (cw, ch): (usize, usize),
        bpp: usize,
        simd: bool,
    ) -> Option<CpuFrame> {
        let (w, h) = (img.width as usize, img.height as usize);
        let (ow, oh) = self.out_size(img.width, img.height);
        let (uv_w, uv_h) = (ow.div_ceil(2), oh.div_ceil(2));
        let uv_stride = uv_w.checked_mul(2)?;
        let y_len = ow.checked_mul(oh)?;
        let uv_len = uv_stride.checked_mul(uv_h)?;
        let total = y_len.checked_add(uv_len)?;
        if total > MAX_FRAME_BYTES {
            return None;
        }
        let (ow_u32, oh_u32) = (u32::try_from(ow).ok()?, u32::try_from(oh).ok()?);
        let uv_offset_u32 = u32::try_from(y_len).ok()?;
        let uv_stride_u32 = u32::try_from(uv_stride).ok()?;

        let mut buf = self.pool.take(total)?;
        let dst = Arc::get_mut(&mut buf)?;
        let (dst_y, dst_uv) = dst.split_at_mut(y_len);

        // Native-size fast path: pack directly into `buf` with ZERO `deep` / `half_*` scratch!
        if ow == w && oh == h {
            self.release_deep();
            self.release_scale_scratch();
            let shift = img.bit_depth.saturating_sub(8);
            // Y plane
            if bpp == 1 {
                if img.y.stride == w {
                    dst_y.copy_from_slice(&img.y.data[..y_len]);
                } else {
                    for (r, out_row) in dst_y.chunks_exact_mut(w).enumerate() {
                        let start = r * img.y.stride;
                        out_row.copy_from_slice(&img.y.data[start..start + w]);
                    }
                }
            } else {
                reduce_into_slice(&img.y, w, h, shift, dst_y, simd);
            }
            // UV plane
            pack_uv_native(
                img.chroma,
                uv,
                (cw, ch),
                (uv_w, uv_h),
                bpp,
                shift,
                dst_uv,
                simd,
            );
            self.pool.keep(&buf);
            return CpuFrame::try_from_nv12(
                ow_u32,
                oh_u32,
                ow_u32,
                uv_offset_u32,
                uv_stride_u32,
                img.matrix,
                img.full_range,
                buf,
            );
        }

        // Downscaled NV12 path: stream >8-bit reduction in L1 cache (0 B `self.deep`!),
        // direct-to-output exact 2x2 halve when `ow*2 == w && oh*2 == h`, otherwise
        // pre-halve + AVX2 bilinear blend straight into `buf`.
        let down = img.bit_depth.saturating_sub(8);
        let deep_shift = (bpp == 2).then_some(down);
        self.release_deep();
        if !self.scaled_y.is_empty() {
            self.scaled_y = Vec::new();
        }
        if !self.scaled_u.is_empty() {
            self.scaled_u = Vec::new();
        }
        if !self.scaled_v.is_empty() {
            self.scaled_v = Vec::new();
        }
        let Self {
            pool,
            half_y,
            half_u,
            half_v,
            resample,
            ..
        } = self;

        // Y -> dst_y (ow x oh)
        if ow * 2 == w && oh * 2 == h {
            trim_half_pair(half_y, 0);
            if let Some(shift) = deep_shift {
                halve_deep_into(
                    &img.y,
                    w,
                    h,
                    1,
                    shift,
                    dst_y,
                    &mut resample.deep_a,
                    &mut resample.deep_b,
                    simd,
                );
            } else {
                halve_into(img.y.data, img.y.stride, w, h, 1, dst_y, simd);
            }
        } else {
            let ry = if let Some(shift) = deep_shift {
                prehalve_plane_deep(
                    &img.y,
                    (w, h),
                    (ow, oh),
                    1,
                    shift,
                    half_y,
                    &mut resample.deep_a,
                    &mut resample.deep_b,
                    simd,
                )
            } else {
                prehalve_plane(&img.y, (w, h), (ow, oh), 1, half_y, simd)
            };
            if let Some((idx, hw, hh, steps)) = ry {
                trim_half_pair(half_y, steps);
                resample_plane_into(
                    &half_y[idx],
                    hw,
                    (hw, hh),
                    (ow, oh),
                    1,
                    None,
                    dst_y,
                    ow,
                    resample,
                    simd,
                );
            } else {
                trim_half_pair(half_y, 0);
                resample_plane_into(
                    img.y.data,
                    img.y.stride,
                    (w, h),
                    (ow, oh),
                    1,
                    deep_shift,
                    dst_y,
                    ow,
                    resample,
                    simd,
                );
            }
        }

        // UV -> dst_uv (uv_w x uv_h interleaved)
        match uv {
            ChromaPlanes::None => {
                trim_half_pair(half_u, 0);
                trim_half_pair(half_v, 0);
                dst_uv.fill(128);
            }
            ChromaPlanes::Planar { u, v } => {
                if img.chroma == Chroma::Sub420 && cw == uv_w * 2 && ch == uv_h * 2 {
                    // Direct 2x2 halve + interleave straight into `dst_uv` (0 B `half_u`/`half_v`!).
                    trim_half_pair(half_u, 0);
                    trim_half_pair(half_v, 0);
                    if let Some(shift) = deep_shift {
                        resample.row_a.resize(cw, 0);
                        resample.row_b.resize(cw, 0);
                        resample.row_c.resize(cw, 0);
                        resample.row_d.resize(cw, 0);
                        let src_bytes = cw * 2;
                        for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                            let y0 = r * 2;
                            let y1 = y0 + 1;
                            reduce_row_into(
                                &u.data[y0 * u.stride..][..src_bytes],
                                &mut resample.row_a[..cw],
                                shift,
                                simd,
                            );
                            reduce_row_into(
                                &u.data[y1 * u.stride..][..src_bytes],
                                &mut resample.row_b[..cw],
                                shift,
                                simd,
                            );
                            reduce_row_into(
                                &v.data[y0 * v.stride..][..src_bytes],
                                &mut resample.row_c[..cw],
                                shift,
                                simd,
                            );
                            reduce_row_into(
                                &v.data[y1 * v.stride..][..src_bytes],
                                &mut resample.row_d[..cw],
                                shift,
                                simd,
                            );
                            halve_interleave_uv_row_into(
                                &resample.row_a[..cw],
                                &resample.row_b[..cw],
                                &resample.row_c[..cw],
                                &resample.row_d[..cw],
                                cw,
                                out_row,
                                simd,
                            );
                        }
                    } else {
                        for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                            let y0 = r * 2;
                            let y1 = y0 + 1;
                            halve_interleave_uv_row_into(
                                &u.data[y0 * u.stride..][..cw],
                                &u.data[y1 * u.stride..][..cw],
                                &v.data[y0 * v.stride..][..cw],
                                &v.data[y1 * v.stride..][..cw],
                                cw,
                                out_row,
                                simd,
                            );
                        }
                    }
                } else {
                    let (ru, rv) = if let Some(shift) = deep_shift {
                        (
                            prehalve_plane_deep(
                                &u,
                                (cw, ch),
                                (uv_w, uv_h),
                                1,
                                shift,
                                half_u,
                                &mut resample.deep_a,
                                &mut resample.deep_b,
                                simd,
                            ),
                            prehalve_plane_deep(
                                &v,
                                (cw, ch),
                                (uv_w, uv_h),
                                1,
                                shift,
                                half_v,
                                &mut resample.deep_a,
                                &mut resample.deep_b,
                                simd,
                            ),
                        )
                    } else {
                        (
                            prehalve_plane(&u, (cw, ch), (uv_w, uv_h), 1, half_u, simd),
                            prehalve_plane(&v, (cw, ch), (uv_w, uv_h), 1, half_v, simd),
                        )
                    };
                    match (ru, rv) {
                        (Some((iu, hcw, hch, su)), Some((iv, _, _, sv))) => {
                            trim_half_pair(half_u, su);
                            trim_half_pair(half_v, sv);
                            let pu = Plane {
                                data: &half_u[iu],
                                stride: hcw,
                            };
                            let pv = Plane {
                                data: &half_v[iv],
                                stride: hcw,
                            };
                            resample_planar_uv_interleaved_into(
                                &pu,
                                &pv,
                                (hcw, hch),
                                (uv_w, uv_h),
                                None,
                                dst_uv,
                                uv_stride,
                                resample,
                                simd,
                            );
                        }
                        _ => {
                            trim_half_pair(half_u, 0);
                            trim_half_pair(half_v, 0);
                            resample_planar_uv_interleaved_into(
                                &u,
                                &v,
                                (cw, ch),
                                (uv_w, uv_h),
                                deep_shift,
                                dst_uv,
                                uv_stride,
                                resample,
                                simd,
                            );
                        }
                    }
                }
            }
            ChromaPlanes::Interleaved(p) => {
                trim_half_pair(half_v, 0);
                if img.chroma == Chroma::Sub420 && cw == uv_w * 2 && ch == uv_h * 2 {
                    trim_half_pair(half_u, 0);
                    if let Some(shift) = deep_shift {
                        halve_deep_into(
                            &p,
                            cw,
                            ch,
                            2,
                            shift,
                            dst_uv,
                            &mut resample.deep_a,
                            &mut resample.deep_b,
                            simd,
                        );
                    } else {
                        halve_into(p.data, p.stride, cw, ch, 2, dst_uv, simd);
                    }
                } else {
                    let rp = if let Some(shift) = deep_shift {
                        prehalve_plane_deep(
                            &p,
                            (cw, ch),
                            (uv_w, uv_h),
                            2,
                            shift,
                            half_u,
                            &mut resample.deep_a,
                            &mut resample.deep_b,
                            simd,
                        )
                    } else {
                        prehalve_plane(&p, (cw, ch), (uv_w, uv_h), 2, half_u, simd)
                    };
                    if let Some((idx, hcw, hch, steps)) = rp {
                        trim_half_pair(half_u, steps);
                        resample_plane_into(
                            &half_u[idx],
                            hcw * 2,
                            (hcw, hch),
                            (uv_w, uv_h),
                            2,
                            None,
                            dst_uv,
                            uv_stride,
                            resample,
                            simd,
                        );
                    } else {
                        trim_half_pair(half_u, 0);
                        resample_plane_into(
                            p.data,
                            p.stride,
                            (cw, ch),
                            (uv_w, uv_h),
                            2,
                            deep_shift,
                            dst_uv,
                            uv_stride,
                            resample,
                            simd,
                        );
                    }
                }
            }
        }

        pool.keep(&buf);
        CpuFrame::try_from_nv12(
            ow_u32,
            oh_u32,
            ow_u32,
            uv_offset_u32,
            uv_stride_u32,
            img.matrix,
            img.full_range,
            buf,
        )
    }

    /// BGRA8 conversion path (fallback when `!output_nv12` or `ColorMatrix::Identity`).
    fn convert_bgra(
        &mut self,
        img: &YuvImage<'_>,
        uv: ChromaPlanes<'_>,
        (cw, ch): (usize, usize),
        bpp: usize,
        simd: bool,
    ) -> Option<CpuFrame> {
        let (w, h) = (img.width as usize, img.height as usize);
        let (sx, sy) = img.chroma.shift();
        let (ow, oh) = self.out_size(img.width, img.height);
        let out_bytes = ow.checked_mul(oh)?.checked_mul(4)?;
        if out_bytes > MAX_FRAME_BYTES {
            return None;
        }
        let down = img.bit_depth.saturating_sub(8);
        if bpp == 1 {
            self.release_deep();
        }
        let scaling = ow != w || oh != h;
        if !scaling {
            self.release_scale_scratch();
        }

        let Self {
            pool,
            deep,
            half_y,
            half_u,
            half_v,
            scaled_y,
            scaled_u,
            scaled_v,
            resample,
            ..
        } = self;

        let mut y = img.y;
        let mut uv_cur = uv;
        if bpp == 2 {
            let [dy, du, dv] = deep;
            reduce(&y, w, h, down, dy, simd);
            y = Plane {
                data: dy,
                stride: w,
            };
            uv_cur = match uv_cur {
                ChromaPlanes::Planar { u, v } => {
                    reduce(&u, cw, ch, down, du, simd);
                    reduce(&v, cw, ch, down, dv, simd);
                    ChromaPlanes::Planar {
                        u: Plane {
                            data: du,
                            stride: cw,
                        },
                        v: Plane {
                            data: dv,
                            stride: cw,
                        },
                    }
                }
                ChromaPlanes::Interleaved(p) => {
                    reduce(&p, cw * 2, ch, down, du, simd);
                    *dv = Vec::new();
                    ChromaPlanes::Interleaved(Plane {
                        data: du,
                        stride: cw * 2,
                    })
                }
                ChromaPlanes::None => {
                    *du = Vec::new();
                    *dv = Vec::new();
                    ChromaPlanes::None
                }
            };
        }

        let mut sub_x = sx == 1;
        let mut sub_y = sy == 1;

        if scaling {
            // Fast path: exact power-of-2 halving for Sub420 / Full / Mono (preserves exact
            // halving geometry and skips bilinear resampling completely).
            let n = halvings_for(w, h, (ow as u32, oh as u32));
            let exact_pow2 = n > 0 && (w >> n) == ow && (h >> n) == oh;

            if exact_pow2 && matches!(img.chroma, Chroma::Sub420 | Chroma::Full | Chroma::Mono) {
                *scaled_y = Vec::new();
                *scaled_u = Vec::new();
                *scaled_v = Vec::new();
                resample.clear();
                let iy = halve_n(&y, (w, h), 1, n, half_y, simd);
                trim_half_pair(half_y, n);
                y = Plane {
                    data: &half_y[iy],
                    stride: ow,
                };
                sub_x = false;
                sub_y = false;
                let uv_n = if img.chroma == Chroma::Sub420 {
                    n - 1
                } else {
                    n
                };
                if uv_n > 0 {
                    let cs = cw >> uv_n;
                    uv_cur = match uv_cur {
                        ChromaPlanes::Planar { u, v } => {
                            let iu = halve_n(&u, (cw, ch), 1, uv_n, half_u, simd);
                            let iv = halve_n(&v, (cw, ch), 1, uv_n, half_v, simd);
                            trim_half_pair(half_u, uv_n);
                            trim_half_pair(half_v, uv_n);
                            ChromaPlanes::Planar {
                                u: Plane {
                                    data: &half_u[iu],
                                    stride: cs,
                                },
                                v: Plane {
                                    data: &half_v[iv],
                                    stride: cs,
                                },
                            }
                        }
                        ChromaPlanes::Interleaved(p) => {
                            let i = halve_n(&p, (cw, ch), 2, uv_n, half_u, simd);
                            trim_half_pair(half_u, uv_n);
                            trim_half_pair(half_v, 0);
                            ChromaPlanes::Interleaved(Plane {
                                data: &half_u[i],
                                stride: cs * 2,
                            })
                        }
                        ChromaPlanes::None => ChromaPlanes::None,
                    };
                }
            } else {
                // Arbitrary bucketed downscale (handles 4K->1440p, 4:2:2, 4:4:0, 4:4:4, Identity).
                // Resample luma to (ow, oh).
                if let Some((iy, hw, hh, sy_steps)) =
                    prehalve_plane(&y, (w, h), (ow, oh), 1, half_y, simd)
                {
                    trim_half_pair(half_y, sy_steps);
                    if hw == ow && hh == oh {
                        y = Plane {
                            data: &half_y[iy],
                            stride: ow,
                        };
                    } else {
                        scaled_y.resize(ow * oh, 0);
                        resample_plane_into(
                            &half_y[iy],
                            hw,
                            (hw, hh),
                            (ow, oh),
                            1,
                            None,
                            scaled_y,
                            ow,
                            resample,
                            simd,
                        );
                        y = Plane {
                            data: scaled_y,
                            stride: ow,
                        };
                    }
                } else {
                    trim_half_pair(half_y, 0);
                    scaled_y.resize(ow * oh, 0);
                    resample_plane_into(
                        y.data,
                        y.stride,
                        (w, h),
                        (ow, oh),
                        1,
                        None,
                        scaled_y,
                        ow,
                        resample,
                        simd,
                    );
                    y = Plane {
                        data: scaled_y,
                        stride: ow,
                    };
                }

                // Target chroma dimensions: full (ow, oh) for Identity/4:4:4, or 4:2:0/4:2:2/4:4:0
                // matching the input chroma subsampling (never upscaling chroma past input).
                let (tcw, tch, out_sub_x, out_sub_y) =
                    if img.matrix == ColorMatrix::Identity || img.chroma == Chroma::Full {
                        (ow, oh, false, false)
                    } else if img.chroma == Chroma::Mono {
                        (0, 0, false, false)
                    } else {
                        let (ux, uy) = (ow.div_ceil(2), oh.div_ceil(2));
                        if cw >= ow && ch >= oh {
                            (ow, oh, false, false)
                        } else {
                            (ux, uy, true, true)
                        }
                    };
                sub_x = out_sub_x;
                sub_y = out_sub_y;

                uv_cur = match uv_cur {
                    ChromaPlanes::None => ChromaPlanes::None,
                    ChromaPlanes::Planar { u, v } => {
                        let ru = prehalve_plane(&u, (cw, ch), (tcw, tch), 1, half_u, simd);
                        let rv = prehalve_plane(&v, (cw, ch), (tcw, tch), 1, half_v, simd);
                        let (src_u, src_v, hcw, hch) = match (ru, rv) {
                            (Some((iu, hw, hh, su)), Some((iv, _, _, sv))) => {
                                trim_half_pair(half_u, su);
                                trim_half_pair(half_v, sv);
                                (
                                    Plane {
                                        data: &half_u[iu],
                                        stride: hw,
                                    },
                                    Plane {
                                        data: &half_v[iv],
                                        stride: hw,
                                    },
                                    hw,
                                    hh,
                                )
                            }
                            _ => {
                                trim_half_pair(half_u, 0);
                                trim_half_pair(half_v, 0);
                                (u, v, cw, ch)
                            }
                        };
                        if hcw == tcw && hch == tch {
                            ChromaPlanes::Planar { u: src_u, v: src_v }
                        } else {
                            scaled_u.resize(tcw * tch, 0);
                            scaled_v.resize(tcw * tch, 0);
                            resample_plane_into(
                                src_u.data,
                                src_u.stride,
                                (hcw, hch),
                                (tcw, tch),
                                1,
                                None,
                                scaled_u,
                                tcw,
                                resample,
                                simd,
                            );
                            resample_plane_into(
                                src_v.data,
                                src_v.stride,
                                (hcw, hch),
                                (tcw, tch),
                                1,
                                None,
                                scaled_v,
                                tcw,
                                resample,
                                simd,
                            );
                            ChromaPlanes::Planar {
                                u: Plane {
                                    data: scaled_u,
                                    stride: tcw,
                                },
                                v: Plane {
                                    data: scaled_v,
                                    stride: tcw,
                                },
                            }
                        }
                    }
                    ChromaPlanes::Interleaved(p) => {
                        trim_half_pair(half_v, 0);
                        let rp = prehalve_plane(&p, (cw, ch), (tcw, tch), 2, half_u, simd);
                        let (src_p, hcw, hch) = match rp {
                            Some((i, hw, hh, sp)) => {
                                trim_half_pair(half_u, sp);
                                (
                                    Plane {
                                        data: &half_u[i],
                                        stride: hw * 2,
                                    },
                                    hw,
                                    hh,
                                )
                            }
                            None => {
                                trim_half_pair(half_u, 0);
                                (p, cw, ch)
                            }
                        };
                        if hcw == tcw && hch == tch {
                            ChromaPlanes::Interleaved(src_p)
                        } else {
                            scaled_u.resize(tcw * tch * 2, 0);
                            resample_plane_into(
                                src_p.data,
                                src_p.stride,
                                (hcw, hch),
                                (tcw, tch),
                                2,
                                None,
                                scaled_u,
                                tcw * 2,
                                resample,
                                simd,
                            );
                            ChromaPlanes::Interleaved(Plane {
                                data: scaled_u,
                                stride: tcw * 2,
                            })
                        }
                    }
                };
            }
        }

        let img8 = Image8 {
            w: ow,
            h: oh,
            y,
            uv: uv_cur,
            sub_x,
            sub_y,
        };
        let c = Coefs::new(img.matrix, img.full_range);
        let mut buf = pool.take(out_bytes)?;
        convert8(&img8, &c, Arc::get_mut(&mut buf)?, simd);
        pool.keep(&buf);
        Some(CpuFrame::from_bgra_opaque(
            u32::try_from(ow).ok()?,
            u32::try_from(oh).ok()?,
            buf,
        ))
    }
}

/// Packs native-resolution chroma directly into interleaved 4:2:0 `dst_uv`
/// (`uv_w * 2 * uv_h` bytes) with zero intermediate plane allocations.
#[allow(clippy::too_many_arguments)]
fn pack_uv_native(
    chroma: Chroma,
    uv: ChromaPlanes<'_>,
    (cw, ch): (usize, usize),
    (uv_w, uv_h): (usize, usize),
    bpp: usize,
    shift: u32,
    dst_uv: &mut [u8],
    simd: bool,
) {
    let uv_stride = uv_w * 2;
    match (chroma, uv) {
        (Chroma::Mono, _) | (_, ChromaPlanes::None) => {
            dst_uv.fill(128);
        }
        (Chroma::Sub420, ChromaPlanes::Interleaved(p)) => {
            if bpp == 1 {
                if p.stride == uv_stride {
                    dst_uv.copy_from_slice(&p.data[..uv_stride * uv_h]);
                } else {
                    for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                        let start = r * p.stride;
                        out_row.copy_from_slice(&p.data[start..start + uv_stride]);
                    }
                }
            } else {
                reduce_into_slice(&p, uv_stride, uv_h, shift, dst_uv, simd);
            }
        }
        (Chroma::Sub420, ChromaPlanes::Planar { u, v }) => {
            for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                let u_row = &u.data[r * u.stride..][..cw * bpp];
                let v_row = &v.data[r * v.stride..][..cw * bpp];
                if bpp == 1 {
                    interleave_uv_row_into(u_row, v_row, out_row, simd);
                } else {
                    reduce_interleave_uv_row_into(u_row, v_row, out_row, shift, simd);
                }
            }
        }
        (Chroma::Sub422, ChromaPlanes::Planar { u, v }) => {
            for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                let y0 = r * 2;
                let y1 = (y0 + 1).min(ch - 1);
                let u0 = &u.data[y0 * u.stride..][..cw * bpp];
                let u1 = &u.data[y1 * u.stride..][..cw * bpp];
                let v0 = &v.data[y0 * v.stride..][..cw * bpp];
                let v1 = &v.data[y1 * v.stride..][..cw * bpp];
                if bpp == 1 {
                    avg2_interleave_uv_row_into(u0, u1, v0, v1, out_row, simd);
                } else {
                    reduce_avg2_interleave_uv_row_into(u0, u1, v0, v1, out_row, shift, simd);
                }
            }
        }
        (Chroma::Sub422, ChromaPlanes::Interleaved(p)) => {
            for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                let y0 = r * 2;
                let y1 = (y0 + 1).min(ch - 1);
                let top = &p.data[y0 * p.stride..][..uv_stride * bpp];
                let bot = &p.data[y1 * p.stride..][..uv_stride * bpp];
                if bpp == 1 {
                    avg2_row_into(top, bot, out_row, simd);
                } else {
                    reduce_avg2_row_into(top, bot, out_row, shift, simd);
                }
            }
        }
        (Chroma::Sub440, ChromaPlanes::Planar { u, v }) => {
            let even_pairs = cw / 2;
            for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                let u_row = &u.data[r * u.stride..][..cw * bpp];
                let v_row = &v.data[r * v.stride..][..cw * bpp];
                if bpp == 1 {
                    halve_x_interleave_uv_row_into(u_row, v_row, cw, out_row, simd);
                } else {
                    let pairs = out_row.as_chunks_mut::<2>().0;
                    let us = u_row.as_chunks::<2>().0;
                    let vs = v_row.as_chunks::<2>().0;
                    for (p, dst_pair) in pairs[..even_pairs].iter_mut().enumerate() {
                        let x0 = p * 2;
                        let ua =
                            avg2_u16(u16::from_le_bytes(us[x0]), u16::from_le_bytes(us[x0 + 1]));
                        let va =
                            avg2_u16(u16::from_le_bytes(vs[x0]), u16::from_le_bytes(vs[x0 + 1]));
                        *dst_pair = [reduce_sample(ua, shift), reduce_sample(va, shift)];
                    }
                    if cw & 1 != 0 {
                        let x = cw - 1;
                        pairs[even_pairs] = [
                            reduce_sample(u16::from_le_bytes(us[x]), shift),
                            reduce_sample(u16::from_le_bytes(vs[x]), shift),
                        ];
                    }
                }
            }
        }
        (Chroma::Sub440, ChromaPlanes::Interleaved(p)) => {
            let even_pairs = cw / 2;
            for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                let row = &p.data[r * p.stride..][..cw * 2 * bpp];
                let pairs = out_row.as_chunks_mut::<2>().0;
                if bpp == 1 {
                    for (idx, dst_pair) in pairs[..even_pairs].iter_mut().enumerate() {
                        let i = idx * 4;
                        *dst_pair = [avg2(row[i], row[i + 2]), avg2(row[i + 1], row[i + 3])];
                    }
                    if cw & 1 != 0 {
                        let i = (cw - 1) * 2;
                        pairs[even_pairs] = [row[i], row[i + 1]];
                    }
                } else {
                    let words = row.as_chunks::<2>().0;
                    for (idx, dst_pair) in pairs[..even_pairs].iter_mut().enumerate() {
                        let i = idx * 4;
                        let ua = avg2_u16(
                            u16::from_le_bytes(words[i]),
                            u16::from_le_bytes(words[i + 2]),
                        );
                        let va = avg2_u16(
                            u16::from_le_bytes(words[i + 1]),
                            u16::from_le_bytes(words[i + 3]),
                        );
                        *dst_pair = [reduce_sample(ua, shift), reduce_sample(va, shift)];
                    }
                    if cw & 1 != 0 {
                        let i = (cw - 1) * 2;
                        pairs[even_pairs] = [
                            reduce_sample(u16::from_le_bytes(words[i]), shift),
                            reduce_sample(u16::from_le_bytes(words[i + 1]), shift),
                        ];
                    }
                }
            }
        }
        (Chroma::Full, ChromaPlanes::Planar { u, v }) => {
            for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                let y0 = r * 2;
                let y1 = (y0 + 1).min(ch - 1);
                let u0 = &u.data[y0 * u.stride..][..cw * bpp];
                let u1 = &u.data[y1 * u.stride..][..cw * bpp];
                let v0 = &v.data[y0 * v.stride..][..cw * bpp];
                let v1 = &v.data[y1 * v.stride..][..cw * bpp];
                if bpp == 1 {
                    halve_interleave_uv_row_into(u0, u1, v0, v1, cw, out_row, simd);
                } else {
                    reduce_halve_interleave_uv_row_into(u0, u1, v0, v1, cw, out_row, shift, simd);
                }
            }
        }
        (Chroma::Full, ChromaPlanes::Interleaved(p)) => {
            let even_pairs = cw / 2;
            for (r, out_row) in dst_uv.chunks_exact_mut(uv_stride).enumerate() {
                let y0 = r * 2;
                let y1 = (y0 + 1).min(ch - 1);
                let r0 = &p.data[y0 * p.stride..][..cw * 2 * bpp];
                let r1 = &p.data[y1 * p.stride..][..cw * 2 * bpp];
                let pairs = out_row.as_chunks_mut::<2>().0;
                if bpp == 1 {
                    for (idx, dst_pair) in pairs[..even_pairs].iter_mut().enumerate() {
                        let i = idx * 4;
                        *dst_pair = [
                            avg4(r0[i], r0[i + 2], r1[i], r1[i + 2]),
                            avg4(r0[i + 1], r0[i + 3], r1[i + 1], r1[i + 3]),
                        ];
                    }
                    if cw & 1 != 0 {
                        let i = (cw - 1) * 2;
                        pairs[even_pairs] = [avg2(r0[i], r1[i]), avg2(r0[i + 1], r1[i + 1])];
                    }
                } else {
                    let w0 = r0.as_chunks::<2>().0;
                    let w1 = r1.as_chunks::<2>().0;
                    for (idx, dst_pair) in pairs[..even_pairs].iter_mut().enumerate() {
                        let i = idx * 4;
                        let ua = avg4_u16(
                            u16::from_le_bytes(w0[i]),
                            u16::from_le_bytes(w0[i + 2]),
                            u16::from_le_bytes(w1[i]),
                            u16::from_le_bytes(w1[i + 2]),
                        );
                        let va = avg4_u16(
                            u16::from_le_bytes(w0[i + 1]),
                            u16::from_le_bytes(w0[i + 3]),
                            u16::from_le_bytes(w1[i + 1]),
                            u16::from_le_bytes(w1[i + 3]),
                        );
                        *dst_pair = [reduce_sample(ua, shift), reduce_sample(va, shift)];
                    }
                    if cw & 1 != 0 {
                        let i = (cw - 1) * 2;
                        let ua = avg2_u16(u16::from_le_bytes(w0[i]), u16::from_le_bytes(w1[i]));
                        let va =
                            avg2_u16(u16::from_le_bytes(w0[i + 1]), u16::from_le_bytes(w1[i + 1]));
                        pairs[even_pairs] = [reduce_sample(ua, shift), reduce_sample(va, shift)];
                    }
                }
            }
        }
    }
}

/// One frame on its own (BGRA8). A decoder keeps a [`Converter`] instead.
#[cfg(test)]
pub fn to_bgra(img: &YuvImage<'_>) -> Option<CpuFrame> {
    Converter::default().convert(img)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{CpuFormat, DRM_FORMAT_NV12, DRM_FORMAT_XRGB8888};

    fn solid420(y: u8, u: u8, v: u8, w: usize, h: usize, matrix: Matrix, full: bool) -> [u8; 4] {
        let yp = vec![y; w * h];
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let up = vec![u; cw * ch];
        let vp = vec![v; cw * ch];
        let img = YuvImage {
            width: w as u32,
            height: h as u32,
            bit_depth: 8,
            chroma: Chroma::Sub420,
            matrix,
            full_range: full,
            y: Plane {
                data: &yp,
                stride: w,
            },
            uv: ChromaPlanes::Planar {
                u: Plane {
                    data: &up,
                    stride: cw,
                },
                v: Plane {
                    data: &vp,
                    stride: cw,
                },
            },
        };
        let f = to_bgra(&img).unwrap();
        assert_eq!(f.fourcc(), DRM_FORMAT_XRGB8888);
        f.pixels[..4].try_into().unwrap()
    }

    fn close(a: [u8; 4], b: [u8; 4]) -> bool {
        a.iter()
            .zip(b)
            .all(|(x, y)| (i16::from(*x) - i16::from(y)).abs() <= 2)
    }

    #[test]
    fn limited_range_black_white() {
        assert_eq!(
            solid420(16, 128, 128, 4, 4, Matrix::Bt601, false),
            [0, 0, 0, 255]
        );
        assert_eq!(
            solid420(235, 128, 128, 4, 4, Matrix::Bt601, false),
            [255, 255, 255, 255]
        );
        assert_eq!(
            solid420(255, 128, 128, 4, 4, Matrix::Bt601, true),
            [255, 255, 255, 255]
        );
    }

    #[test]
    fn bt601_and_bt709_red() {
        assert!(close(
            solid420(81, 90, 240, 4, 4, Matrix::Bt601, false),
            [0, 0, 255, 255]
        ));
        assert!(close(
            solid420(63, 102, 240, 4, 4, Matrix::Bt709, false),
            [0, 0, 255, 255]
        ));
    }

    #[test]
    fn odd_sizes_and_nv12() {
        let yp = vec![235u8; 4 * 3];
        let uvp = vec![128u8; 4 * 2];
        let img = YuvImage {
            width: 3,
            height: 3,
            bit_depth: 8,
            chroma: Chroma::Sub420,
            matrix: Matrix::Bt709,
            full_range: false,
            y: Plane {
                data: &yp,
                stride: 4,
            },
            uv: ChromaPlanes::Interleaved(Plane {
                data: &uvp,
                stride: 4,
            }),
        };
        let f = to_bgra(&img).unwrap();
        assert_eq!((f.width, f.height, f.pixels.len()), (3, 3, 36));
        assert!(f.pixels.chunks(4).all(|p| p == [255, 255, 255, 255]));
    }

    #[test]
    fn ten_bit_and_mono() {
        let yp: Vec<u8> = std::iter::repeat_n(940u16.to_le_bytes(), 4)
            .flatten()
            .collect();
        let img = YuvImage {
            width: 2,
            height: 2,
            bit_depth: 10,
            chroma: Chroma::Mono,
            matrix: Matrix::Bt709,
            full_range: false,
            y: Plane {
                data: &yp,
                stride: 4,
            },
            uv: ChromaPlanes::None,
        };
        let f = to_bgra(&img).unwrap();
        assert_eq!(&f.pixels[..4], &[255, 255, 255, 255]);
    }

    #[test]
    fn short_planes_and_overflow_are_rejected() {
        let yp = vec![0u8; 3];
        let img = YuvImage {
            width: 4,
            height: 4,
            bit_depth: 8,
            chroma: Chroma::Mono,
            matrix: Matrix::Bt601,
            full_range: false,
            y: Plane {
                data: &yp,
                stride: 4,
            },
            uv: ChromaPlanes::None,
        };
        assert!(to_bgra(&img).is_none());

        let huge = YuvImage {
            width: u32::MAX,
            height: u32::MAX,
            bit_depth: 10,
            chroma: Chroma::Mono,
            matrix: Matrix::Bt709,
            full_range: false,
            y: Plane {
                data: &yp,
                stride: usize::MAX,
            },
            uv: ChromaPlanes::None,
        };
        assert!(to_bgra(&huge).is_none());
        let mut c = Converter::default();
        c.set_output_nv12(true);
        assert!(c.convert(&huge).is_none());
    }

    #[test]
    fn parallel_matches_single_thread() {
        let (w, h) = (1600usize, 900usize);
        let yp: Vec<u8> = (0..w * h).map(|i| (i * 7 % 251) as u8).collect();
        let (cw, ch) = (w / 2, h / 2);
        let up: Vec<u8> = (0..cw * ch).map(|i| (i * 3 % 241) as u8).collect();
        let vp: Vec<u8> = (0..cw * ch).map(|i| (i * 5 % 239) as u8).collect();
        let img = YuvImage {
            width: w as u32,
            height: h as u32,
            bit_depth: 8,
            chroma: Chroma::Sub420,
            matrix: Matrix::Bt709,
            full_range: false,
            y: Plane {
                data: &yp,
                stride: w,
            },
            uv: ChromaPlanes::Planar {
                u: Plane {
                    data: &up,
                    stride: cw,
                },
                v: Plane {
                    data: &vp,
                    stride: cw,
                },
            },
        };
        let f = to_bgra(&img).unwrap();
        let c = Coefs::new(Matrix::Bt709, false);
        for &(x, y) in &[
            (0usize, 0usize),
            (1599, 0),
            (800, 450),
            (0, 899),
            (1599, 899),
            (777, 333),
        ] {
            let want = c.px(
                i32::from(yp[y * w + x]),
                i32::from(up[(y / 2) * cw + x / 2]),
                i32::from(vp[(y / 2) * cw + x / 2]),
            );
            assert_eq!(&f.pixels[(y * w + x) * 4..][..4], &want, "({x},{y})");
        }
    }

    fn noise(len: usize, seed: u32) -> Vec<u8> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect()
    }

    fn reference_bgra(img: &YuvImage<'_>) -> Vec<u8> {
        let c = Coefs::new(img.matrix, img.full_range);
        let (sx, sy) = img.chroma.shift();
        let down = img.bit_depth.saturating_sub(8);
        let at = |p: &Plane<'_>, x: usize, y: usize| -> i32 {
            if img.bit_depth == 8 {
                i32::from(p.data[y * p.stride + x])
            } else {
                let i = y * p.stride + x * 2;
                i32::from(reduce_sample(
                    u16::from_le_bytes([p.data[i], p.data[i + 1]]),
                    down,
                ))
            }
        };
        let mut out = Vec::new();
        for y in 0..img.height as usize {
            for x in 0..img.width as usize {
                let (cx, cy) = (x >> sx, y >> sy);
                let (u, v) = match img.uv {
                    _ if img.chroma == Chroma::Mono => (128, 128),
                    ChromaPlanes::Planar { u, v } => (at(&u, cx, cy), at(&v, cx, cy)),
                    ChromaPlanes::Interleaved(p) => (at(&p, cx * 2, cy), at(&p, cx * 2 + 1, cy)),
                    ChromaPlanes::None => (128, 128),
                };
                out.extend_from_slice(&c.px(at(&img.y, x, y), u, v));
            }
        }
        out
    }

    #[test]
    fn every_layout_matches_the_reference() {
        let sizes = [
            (1, 1),
            (2, 2),
            (7, 3),
            (8, 2),
            (13, 5),
            (16, 16),
            (64, 36),
            (131, 17),
        ];
        let layouts = [
            (Chroma::Sub420, false),
            (Chroma::Sub420, true),
            (Chroma::Sub422, false),
            (Chroma::Sub422, true),
            (Chroma::Sub440, false),
            (Chroma::Sub440, true),
            (Chroma::Full, false),
            (Chroma::Full, true),
            (Chroma::Mono, false),
        ];
        let mut seed = 1;
        for (w, h) in sizes {
            for (chroma, interleaved) in layouts {
                for depth in [8, 10, 16] {
                    for (matrix, full) in [
                        (Matrix::Bt601, false),
                        (Matrix::Bt709, true),
                        (Matrix::Bt2020, false),
                        (Matrix::Identity, true),
                        (Matrix::Identity, false),
                    ] {
                        seed += 1;
                        let bpp = if depth > 8 { 2 } else { 1 };
                        let (sx, sy) = chroma.shift();
                        let (cw, ch) = (usize::div_ceil(w, 1 << sx), usize::div_ceil(h, 1 << sy));
                        let (ys, cs) = (w * bpp + 3, cw * bpp + 5);
                        let mut plane = |stride: usize, rows: usize| {
                            let mut d = noise(stride * rows, seed);
                            seed += 1;
                            if depth == 10 {
                                for hi in d.iter_mut().skip(1).step_by(2) {
                                    *hi &= 3;
                                }
                            }
                            d
                        };
                        let yp = plane(ys, h);
                        let up = plane(cs, ch);
                        let vp = plane(cs, ch);
                        let uvp = plane(cs * 2, ch);
                        let uv = match (chroma, interleaved) {
                            (Chroma::Mono, _) => ChromaPlanes::None,
                            (_, true) => ChromaPlanes::Interleaved(Plane {
                                data: &uvp,
                                stride: cs * 2,
                            }),
                            (_, false) => ChromaPlanes::Planar {
                                u: Plane {
                                    data: &up,
                                    stride: cs,
                                },
                                v: Plane {
                                    data: &vp,
                                    stride: cs,
                                },
                            },
                        };
                        let img = YuvImage {
                            width: w as u32,
                            height: h as u32,
                            bit_depth: depth,
                            chroma,
                            matrix,
                            full_range: full,
                            y: Plane {
                                data: &yp,
                                stride: ys,
                            },
                            uv,
                        };
                        let what = format!(
                            "{w}x{h} {chroma:?} interleaved={interleaved} {depth} bit {matrix:?} full={full}"
                        );
                        let want = reference_bgra(&img);
                        let scalar = Converter::default().convert_with(&img, false).unwrap();
                        assert_eq!(&*scalar.pixels, &want[..], "scalar, {what}");
                        if has_simd() {
                            let simd = Converter::default().convert_with(&img, true).unwrap();
                            assert_eq!(&*simd.pixels, &want[..], "AVX2, {what}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn nv12_packing_is_bit_exact_with_simd_across_all_layouts_depths_and_odd_sizes() {
        let sizes = [
            (1, 1),
            (2, 2),
            (3, 3),
            (7, 5),
            (13, 7),
            (33, 19),
            (64, 36),
            (131, 37),
        ];
        let layouts = [
            (Chroma::Sub420, false),
            (Chroma::Sub420, true),
            (Chroma::Sub422, false),
            (Chroma::Sub422, true),
            (Chroma::Sub440, false),
            (Chroma::Sub440, true),
            (Chroma::Full, false),
            (Chroma::Full, true),
            (Chroma::Mono, false),
        ];
        let mut seed = 100u32;
        for (w, h) in sizes {
            for (chroma, interleaved) in layouts {
                for depth in [8, 10, 12, 16] {
                    seed += 1;
                    let bpp = if depth > 8 { 2 } else { 1 };
                    let (sx, sy) = chroma.shift();
                    let (cw, ch) = (usize::div_ceil(w, 1 << sx), usize::div_ceil(h, 1 << sy));
                    let (ys, cs) = (w * bpp + 3, cw * bpp + 5);
                    let mut plane = |stride: usize, rows: usize| {
                        let mut d = noise(stride * rows, seed);
                        seed += 1;
                        if depth == 10 {
                            for hi in d.iter_mut().skip(1).step_by(2) {
                                *hi &= 3;
                            }
                        } else if depth == 12 {
                            for hi in d.iter_mut().skip(1).step_by(2) {
                                *hi &= 0x0f;
                            }
                        }
                        d
                    };
                    let yp = plane(ys, h);
                    let up = plane(cs, ch);
                    let vp = plane(cs, ch);
                    let uvp = plane(cs * 2, ch);
                    let uv = match (chroma, interleaved) {
                        (Chroma::Mono, _) => ChromaPlanes::None,
                        (_, true) => ChromaPlanes::Interleaved(Plane {
                            data: &uvp,
                            stride: cs * 2,
                        }),
                        (_, false) => ChromaPlanes::Planar {
                            u: Plane {
                                data: &up,
                                stride: cs,
                            },
                            v: Plane {
                                data: &vp,
                                stride: cs,
                            },
                        },
                    };
                    let img = YuvImage {
                        width: w as u32,
                        height: h as u32,
                        bit_depth: depth,
                        chroma,
                        matrix: ColorMatrix::Bt709,
                        full_range: depth == 10,
                        y: Plane {
                            data: &yp,
                            stride: ys,
                        },
                        uv,
                    };
                    let mut c_scalar = Converter::default();
                    c_scalar.set_output_nv12(true);
                    let f_scalar = c_scalar.convert_with(&img, false).unwrap();
                    let uv_w = w.div_ceil(2);
                    let uv_h = h.div_ceil(2);
                    let want_len = w * h + uv_w * 2 * uv_h;
                    assert_eq!(f_scalar.fourcc(), DRM_FORMAT_NV12);
                    assert_eq!(f_scalar.pixels.len(), want_len);
                    assert_eq!(
                        f_scalar.format,
                        CpuFormat::Nv12 {
                            uv_offset: (w * h) as u32,
                            uv_stride: (uv_w * 2) as u32,
                            matrix: ColorMatrix::Bt709,
                            full_range: depth == 10,
                        }
                    );
                    // Native NV12 packing must not allocate any `deep` or `half_*` scratch.
                    assert!(c_scalar.deep.iter().all(Vec::is_empty));
                    assert!(c_scalar.half_y.iter().all(Vec::is_empty));
                    if has_simd() {
                        let mut c_simd = Converter::default();
                        c_simd.set_output_nv12(true);
                        let f_simd = c_simd.convert_with(&img, true).unwrap();
                        assert_eq!(
                            &*f_scalar.pixels, &*f_simd.pixels,
                            "NV12 {w}x{h} {chroma:?} interleaved={interleaved} {depth}-bit"
                        );
                        assert!(c_simd.deep.iter().all(Vec::is_empty));
                    }
                }
            }
        }
    }

    #[test]
    fn nv12_solid_colors_and_identity_fallback() {
        let (w, h) = (36usize, 20usize);
        for chroma in [
            Chroma::Sub420,
            Chroma::Sub422,
            Chroma::Sub440,
            Chroma::Full,
            Chroma::Mono,
        ] {
            let (sx, sy) = chroma.shift();
            let (cw, ch) = (w.div_ceil(1 << sx), h.div_ceil(1 << sy));
            // 10-bit solid Y=640 (160), U=400 (100), V=720 (180)
            let words = |v: u16, n: usize| -> Vec<u8> { v.to_le_bytes().repeat(n) };
            let yp = words(640, w * h);
            let up = words(400, cw * ch);
            let vp = words(720, cw * ch);
            let img = YuvImage {
                width: w as u32,
                height: h as u32,
                bit_depth: 10,
                chroma,
                matrix: ColorMatrix::Bt2020,
                full_range: false,
                y: Plane {
                    data: &yp,
                    stride: w * 2,
                },
                uv: if chroma == Chroma::Mono {
                    ChromaPlanes::None
                } else {
                    ChromaPlanes::Planar {
                        u: Plane {
                            data: &up,
                            stride: cw * 2,
                        },
                        v: Plane {
                            data: &vp,
                            stride: cw * 2,
                        },
                    }
                },
            };
            let mut conv = Converter::default();
            conv.set_output_nv12(true);
            let f = conv.convert(&img).unwrap();
            assert_eq!(f.fourcc(), DRM_FORMAT_NV12);
            let (y_out, uv_out) = f.pixels.split_at(w * h);
            assert!(y_out.iter().all(|&b| b == 160), "{chroma:?}");
            let want_uv = if chroma == Chroma::Mono {
                [128, 128]
            } else {
                [100, 180]
            };
            assert!(
                uv_out.as_chunks::<2>().0.iter().all(|&p| p == want_uv),
                "{chroma:?}"
            );
        }

        // Identity (GBRP) stays on opaque BGRA8 even when output_nv12 is true.
        let (gp, bp, rp) = (vec![128u8; w * h], vec![192u8; w * h], vec![48u8; w * h]);
        let gbr = YuvImage {
            width: w as u32,
            height: h as u32,
            bit_depth: 8,
            chroma: Chroma::Full,
            matrix: ColorMatrix::Identity,
            full_range: true,
            y: Plane {
                data: &gp,
                stride: w,
            },
            uv: ChromaPlanes::Planar {
                u: Plane {
                    data: &bp,
                    stride: w,
                },
                v: Plane {
                    data: &rp,
                    stride: w,
                },
            },
        };
        let mut conv = Converter::default();
        conv.set_output_nv12(true);
        let f = conv.convert(&gbr).unwrap();
        assert_eq!(f.fourcc(), DRM_FORMAT_XRGB8888);
        assert!(
            f.pixels
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&p| p == [192, 128, 48, 255])
        );
    }

    #[test]
    fn identity_planes_are_green_blue_red() {
        let solid444 = |g: u8, b: u8, r: u8, full: bool, simd: bool| -> [u8; 4] {
            let (w, h) = (19, 3);
            let (gp, bp, rp) = (vec![g; w * h], vec![b; w * h], vec![r; w * h]);
            let img = YuvImage {
                width: w as u32,
                height: h as u32,
                bit_depth: 8,
                chroma: Chroma::Full,
                matrix: Matrix::Identity,
                full_range: full,
                y: Plane {
                    data: &gp,
                    stride: w,
                },
                uv: ChromaPlanes::Planar {
                    u: Plane {
                        data: &bp,
                        stride: w,
                    },
                    v: Plane {
                        data: &rp,
                        stride: w,
                    },
                },
            };
            let f = Converter::default().convert_with(&img, simd).unwrap();
            assert!(f.pixels.chunks(4).all(|p| p == &f.pixels[..4]), "solid");
            f.pixels[..4].try_into().unwrap()
        };
        for simd in [false, has_simd()] {
            assert_eq!(solid444(128, 192, 48, true, simd), [192, 128, 48, 255]);
            assert_eq!(solid444(16, 235, 126, false, simd), [255, 0, 128, 255]);
        }
    }

    #[test]
    fn coefficients_fit_the_simd_kernel() {
        for matrix in [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020] {
            for full in [false, true] {
                let c = Coefs::new(matrix, full);
                for v in [c.y_mul, c.rv, c.gu, c.gv, c.bu - c.bu / 2] {
                    assert!((0..32768).contains(&v), "{matrix:?} full={full}: {v}");
                }
            }
        }
    }

    fn picture(w: usize, h: usize, nv12: bool, luma: impl Fn(usize, usize) -> u8) -> Vec<Vec<u8>> {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let y = (0..w * h).map(|i| luma(i % w, i / w)).collect();
        if nv12 {
            vec![y, [90, 200].repeat(cw * ch)]
        } else {
            vec![y, vec![90; cw * ch], vec![200; cw * ch]]
        }
    }

    fn view(planes: &[Vec<u8>], w: usize, h: usize) -> YuvImage<'_> {
        let cw = w.div_ceil(2);
        YuvImage {
            width: w as u32,
            height: h as u32,
            bit_depth: 8,
            chroma: Chroma::Sub420,
            matrix: Matrix::Bt709,
            full_range: false,
            y: Plane {
                data: &planes[0],
                stride: w,
            },
            uv: if planes.len() == 2 {
                ChromaPlanes::Interleaved(Plane {
                    data: &planes[1],
                    stride: cw * 2,
                })
            } else {
                ChromaPlanes::Planar {
                    u: Plane {
                        data: &planes[1],
                        stride: cw,
                    },
                    v: Plane {
                        data: &planes[2],
                        stride: cw,
                    },
                }
            },
        }
    }

    #[test]
    fn a_frame_shown_smaller_is_halved() {
        let c = Coefs::new(Matrix::Bt709, false);
        for nv12 in [false, true] {
            let luma = |x: usize, y: usize| (40 + 40 * (y % 4) + 8 * (x % 2)) as u8;
            let planes = picture(64, 48, nv12, luma);
            let img = view(&planes, 64, 48);
            let mut conv = Converter::default();

            conv.set_target(64, 48);
            let f = conv.convert(&img).unwrap();
            assert_eq!((f.width, f.height), (64, 48), "shown at its size: as it is");

            conv.set_target(20, 20);
            let f = conv.convert(&img).unwrap();
            assert_eq!((f.width, f.height, f.stride), (32, 24, 128));
            assert_eq!(f.pixels.len(), 32 * 24 * 4);
            assert_eq!(&f.pixels[..4], &c.px(64, 90, 200), "nv12={nv12}");
            assert_eq!(&f.pixels[32 * 4..][..4], &c.px(144, 90, 200), "nv12={nv12}");

            conv.set_target(10, 10);
            let f = conv.convert(&img).unwrap();
            assert_eq!((f.width, f.height), (16, 12));
            assert!(
                f.pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| *p == c.px(104, 90, 200)),
                "nv12={nv12}"
            );

            conv.set_target(0, 0);
            let f = conv.convert(&img).unwrap();
            assert_eq!((f.width, f.height), (64, 48), "size unknown: as it is");
            conv.set_target(500, 500);
            let f = conv.convert(&img).unwrap();
            assert_eq!((f.width, f.height), (64, 48), "never enlarged");
        }
    }

    #[test]
    fn compute_out_size_buckets_4k_to_1440p_and_matches_vulkan() {
        assert_eq!(compute_out_size((3840, 2160), (0, 0)), (3840, 2160));
        assert_eq!(compute_out_size((3840, 2160), (2560, 1440)), (2560, 1440));
        assert_eq!(compute_out_size((3840, 2160), (2500, 1400)), (2560, 1408));
        // Exact power-of-2 snapping preserves 1-pass AVX2 2x2 halving on common splits.
        assert_eq!(compute_out_size((3840, 2160), (1920, 1080)), (1920, 1080));
        assert_eq!(compute_out_size((2560, 1440), (1280, 720)), (1280, 720));
        assert_eq!(compute_out_size((1920, 1080), (960, 540)), (960, 540));
        assert_eq!(compute_out_size((1920, 1080), (950, 530)), (960, 540));
        assert_eq!(compute_out_size((1080, 1920), (530, 940)), (540, 960));
        // Independent-axis bucketing trims mismatched aspect ratios without upscaling.
        assert_eq!(compute_out_size((2560, 1920), (2560, 1440)), (2560, 1440));
        assert_eq!(compute_out_size((1080, 1920), (1279, 614)), (1080, 640));
        assert_eq!(compute_out_size((3840, 2160), (800, 450)), (832, 480));
        assert_eq!(compute_out_size((1920, 1080), (1920, 1080)), (1920, 1080));
        assert_eq!(compute_out_size((640, 360), (1920, 1080)), (640, 360));
        // Small images below one bucket still halve cleanly.
        assert_eq!(compute_out_size((64, 48), (20, 20)), (32, 24));
        assert_eq!(compute_out_size((64, 48), (10, 10)), (16, 12));
    }

    #[test]
    fn bucketed_downscale_4k_to_1440p_and_422_440_bit_exact() {
        // 3840x2160 -> 2560x1440 (fixes the old power-of-2 dead zone!)
        let (w, h) = (3840usize, 2160usize);
        let yp = vec![180u8; w * h];
        let up = vec![90u8; (w / 2) * (h / 2)];
        let vp = vec![200u8; (w / 2) * (h / 2)];
        let img = YuvImage {
            width: w as u32,
            height: h as u32,
            bit_depth: 8,
            chroma: Chroma::Sub420,
            matrix: ColorMatrix::Bt709,
            full_range: false,
            y: Plane {
                data: &yp,
                stride: w,
            },
            uv: ChromaPlanes::Planar {
                u: Plane {
                    data: &up,
                    stride: w / 2,
                },
                v: Plane {
                    data: &vp,
                    stride: w / 2,
                },
            },
        };
        let mut conv = Converter::default();
        conv.set_target(2560, 1440);
        conv.set_output_nv12(true);
        let f_nv12 = conv.convert(&img).unwrap();
        assert_eq!((f_nv12.width, f_nv12.height), (2560, 1440));
        assert_eq!(f_nv12.fourcc(), DRM_FORMAT_NV12);
        assert_eq!(f_nv12.pixels.len(), 2560 * 1440 * 3 / 2);
        let (y_out, uv_out) = f_nv12.pixels.split_at(2560 * 1440);
        assert!(y_out.iter().all(|&b| b == 180));
        assert!(uv_out.as_chunks::<2>().0.iter().all(|&p| p == [90, 200]));

        // Non-power-of-2 downscale across Sub420 / Sub422 / Sub440 / Full / Mono, NV12 + BGRA, AVX2 == scalar.
        let (sw, sh) = (384usize, 216usize);
        for chroma in [
            Chroma::Sub420,
            Chroma::Sub422,
            Chroma::Sub440,
            Chroma::Full,
            Chroma::Mono,
        ] {
            let (sx, sy) = chroma.shift();
            let (cw, ch) = (sw.div_ceil(1 << sx), sh.div_ceil(1 << sy));
            let yp = noise(sw * sh, 701 + sx * 13 + sy * 7);
            let up = noise(cw * ch, 703 + sx * 17);
            let vp = noise(cw * ch, 709 + sy * 19);
            let img = YuvImage {
                width: sw as u32,
                height: sh as u32,
                bit_depth: 8,
                chroma,
                matrix: ColorMatrix::Bt709,
                full_range: false,
                y: Plane {
                    data: &yp,
                    stride: sw,
                },
                uv: if chroma == Chroma::Mono {
                    ChromaPlanes::None
                } else {
                    ChromaPlanes::Planar {
                        u: Plane {
                            data: &up,
                            stride: cw,
                        },
                        v: Plane {
                            data: &vp,
                            stride: cw,
                        },
                    }
                },
            };
            for output_nv12 in [false, true] {
                let (mut a, mut b) = (Converter::default(), Converter::default());
                a.set_output_nv12(output_nv12);
                b.set_output_nv12(output_nv12);
                // 384x216 -> 256x160 (independent 64x32 non-power-of-2 bucket!)
                a.set_target(250, 140);
                b.set_target(250, 140);
                let fa = a.convert_with(&img, false).unwrap();
                let fb = b.convert_with(&img, has_simd()).unwrap();
                assert_eq!((fa.width, fa.height), (256, 160), "{chroma:?}");
                assert_eq!((fb.width, fb.height), (256, 160), "{chroma:?}");
                assert_eq!(
                    &*fa.pixels, &*fb.pixels,
                    "downscale {chroma:?} nv12={output_nv12}"
                );
            }
        }
    }

    #[test]
    fn h_resample_avx2_matches_scalar_for_all_channels_and_widths() {
        let cases = [
            (3840usize, 2560usize),
            (1920, 1280),
            (333, 217),
            (131, 97),
            (65, 41),
            (19, 13),
            (5, 3),
            // >2x shrink (without prehalving) must still match scalar safely via tail fallback.
            (120, 37),
        ];
        let mut table = TapTable::default();
        for ch in [1usize, 2, 4] {
            for (src_w, dst_w) in cases {
                table.rebuild(src_w, dst_w, ch);
                let src = noise(src_w * ch, (src_w * 37 + dst_w * 11 + ch) as u32);
                let mut out_scalar = vec![0u8; dst_w * ch];
                let mut out_simd = vec![0u8; dst_w * ch];
                h_resample_row(&src, &mut out_scalar, &table, ch, false);
                h_resample_row(&src, &mut out_simd, &table, ch, has_simd());
                assert_eq!(out_scalar, out_simd, "ch={ch} {src_w}->{dst_w}");
            }
        }
    }

    #[test]
    fn ten_bit_444_and_streaming_downscale_bit_exact_and_zero_deep() {
        // 1. Native 10/12/16-bit 4:4:4 -> NV12 (AVX2 == scalar, including odd sizes & u16 extremes)
        let extremes: [u16; 10] = [0, 1, 255, 511, 1023, 4095, 16383, 32767, 32768, 65535];
        for (w, h) in [(64usize, 32usize), (131, 37), (35, 19)] {
            for depth in [10u32, 12, 16] {
                let mut y = noise(w * h * 2, (w * 13 + depth as usize) as u32);
                let mut u = noise(w * h * 2, (w * 17 + depth as usize) as u32);
                let mut v = noise(w * h * 2, (w * 23 + depth as usize) as u32);
                for (i, &val) in extremes.iter().enumerate().take(w) {
                    let b = val.to_le_bytes();
                    y[i * 2..i * 2 + 2].copy_from_slice(&b);
                    u[i * 2..i * 2 + 2].copy_from_slice(&b);
                    v[i * 2..i * 2 + 2].copy_from_slice(&b);
                }
                let img = YuvImage {
                    width: w as u32,
                    height: h as u32,
                    bit_depth: depth,
                    chroma: Chroma::Full,
                    matrix: ColorMatrix::Bt709,
                    full_range: false,
                    y: Plane {
                        data: &y,
                        stride: w * 2,
                    },
                    uv: ChromaPlanes::Planar {
                        u: Plane {
                            data: &u,
                            stride: w * 2,
                        },
                        v: Plane {
                            data: &v,
                            stride: w * 2,
                        },
                    },
                };
                let (mut a, mut b) = (Converter::default(), Converter::default());
                a.set_output_nv12(true);
                b.set_output_nv12(true);
                let fa = a.convert_with(&img, false).unwrap();
                let fb = b.convert_with(&img, has_simd()).unwrap();
                assert_eq!(&*fa.pixels, &*fb.pixels, "10b+ 444 {w}x{h} d={depth}");
                assert!(b.deep.iter().all(Vec::is_empty));
            }
        }

        // 2. Streaming 10-bit downscale across all chroma layouts: bit-exact AVX2 == scalar, 0 B `deep`,
        //    direct `n==1` uses 0 B `half_*`, and `n>=2` keeps both ping-pong buffers without thrashing.
        for (sw, sh, target, expect_size, expect_zero_half, expect_both_half_y) in [
            (
                384usize,
                216usize,
                (250u32, 140u32),
                (256u32, 160u32),
                true,
                false,
            ),
            (256, 144, (128, 72), (128, 72), true, false),
            (512, 288, (128, 64), (128, 64), false, true),
            (512, 288, (128, 70), (128, 72), false, true),
        ] {
            for chroma in [
                Chroma::Sub420,
                Chroma::Sub422,
                Chroma::Sub440,
                Chroma::Full,
                Chroma::Mono,
            ] {
                let (sx, sy) = chroma.shift();
                let (cw, ch) = (sw.div_ceil(1 << sx), sh.div_ceil(1 << sy));
                let yp = noise(sw * sh * 2, sw as u32 * 7 + sx * 13 + sy * 5);
                let up = noise(cw * ch * 2, sw as u32 * 11 + sx * 19);
                let vp = noise(cw * ch * 2, sw as u32 * 13 + sy * 23);
                let img = YuvImage {
                    width: sw as u32,
                    height: sh as u32,
                    bit_depth: 10,
                    chroma,
                    matrix: ColorMatrix::Bt709,
                    full_range: false,
                    y: Plane {
                        data: &yp,
                        stride: sw * 2,
                    },
                    uv: if chroma == Chroma::Mono {
                        ChromaPlanes::None
                    } else {
                        ChromaPlanes::Planar {
                            u: Plane {
                                data: &up,
                                stride: cw * 2,
                            },
                            v: Plane {
                                data: &vp,
                                stride: cw * 2,
                            },
                        }
                    },
                };
                let (mut a, mut b) = (Converter::default(), Converter::default());
                a.set_output_nv12(true);
                b.set_output_nv12(true);
                a.set_target(target.0, target.1);
                b.set_target(target.0, target.1);
                let fa = a.convert_with(&img, false).unwrap();
                let fb = b.convert_with(&img, has_simd()).unwrap();
                assert_eq!((fa.width, fa.height), expect_size, "{chroma:?} {sw}x{sh}");
                assert_eq!((fb.width, fb.height), expect_size, "{chroma:?} {sw}x{sh}");
                assert_eq!(
                    &*fa.pixels, &*fb.pixels,
                    "10b streaming downscale {chroma:?} {sw}x{sh} -> {expect_size:?}"
                );
                assert!(
                    b.deep.iter().all(Vec::is_empty),
                    "NV12 streaming downscale must never allocate `deep`"
                );
                if chroma == Chroma::Sub420 && expect_zero_half {
                    assert!(
                        b.half_y.iter().all(Vec::is_empty)
                            && b.half_u.iter().all(Vec::is_empty)
                            && b.half_v.iter().all(Vec::is_empty),
                        "direct n<=1 Sub420 must keep 0 B `half_*` scratch"
                    );
                }
                if expect_both_half_y {
                    assert!(
                        !b.half_y[0].is_empty() && !b.half_y[1].is_empty(),
                        "n>=2 must retain both ping-pong buffers across frames"
                    );
                }
            }
        }
    }

    #[test]
    fn scratch_buffers_release_when_no_longer_needed() {
        let (w, h) = (384usize, 216usize);
        let y10 = vec![0u8; w * h * 2];
        let u10 = vec![0u8; (w / 2) * (h / 2) * 2];
        let v10 = vec![0u8; (w / 2) * (h / 2) * 2];
        let img10 = YuvImage {
            width: w as u32,
            height: h as u32,
            bit_depth: 10,
            chroma: Chroma::Sub420,
            matrix: ColorMatrix::Bt709,
            full_range: false,
            y: Plane {
                data: &y10,
                stride: w * 2,
            },
            uv: ChromaPlanes::Planar {
                u: Plane {
                    data: &u10,
                    stride: w,
                },
                v: Plane {
                    data: &v10,
                    stride: w,
                },
            },
        };
        let mut conv = Converter::default();
        // Streaming 10-bit NV12 downscale uses 0 B `deep`.
        conv.set_output_nv12(true);
        conv.set_target(200, 100);
        let _ = conv.convert(&img10).unwrap();
        assert!(conv.deep.iter().all(Vec::is_empty));

        // BGRA 10-bit downscale allocates `deep` + scaling scratch, which release on native/NV12.
        conv.set_output_nv12(false);
        let _ = conv.convert(&img10).unwrap();
        assert!(!conv.deep[0].is_empty());

        // Switching back to native NV12 frees both `deep` and scaling scratch immediately.
        conv.set_output_nv12(true);
        conv.set_target(0, 0);
        let _ = conv.convert(&img10).unwrap();
        assert!(conv.deep.iter().all(Vec::is_empty));
        assert!(conv.half_y.iter().all(Vec::is_empty));
        assert!(conv.scaled_y.is_empty());
    }

    #[test]
    fn copy_bgra_uses_pool_and_handles_padded_stride() {
        let padded = vec![
            10, 20, 30, 255, 40, 50, 60, 255, 0xaa, 0xbb, 0xcc, 0xdd, // row 0 + 4B pad
            70, 80, 90, 255, 100, 110, 120, 255, // row 1
        ];
        let mut conv = Converter::default();
        let f0 = conv.copy_bgra(2, 2, &padded, 12).unwrap();
        assert_eq!(f0.fourcc(), DRM_FORMAT_XRGB8888);
        assert_eq!(
            &*f0.pixels,
            &[
                10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 100, 110, 120, 255
            ]
        );
        let p0 = f0.pixels.as_ptr();
        drop(f0);
        let f1 = conv.copy_bgra(2, 2, &padded, 12).unwrap();
        assert_eq!(f1.pixels.as_ptr(), p0, "reuses pooled Arc<[u8]>");
    }

    #[test]
    fn halving_is_the_same_with_and_without_simd() {
        if !has_simd() {
            return;
        }
        for (w, h) in [(200, 90), (333, 71), (64, 2)] {
            for nv12 in [false, true] {
                let mut planes = picture(w, h, nv12, |_, _| 0);
                for (i, p) in planes.iter_mut().enumerate() {
                    *p = noise(p.len(), (w * 31 + i) as u32);
                }
                for target in [(w as u32 / 3, 1), (w as u32 / 5, 1)] {
                    let img = view(&planes, w, h);
                    let (mut a, mut b) = (Converter::default(), Converter::default());
                    a.set_target(target.0, target.1);
                    b.set_target(target.0, target.1);
                    let (a, b) = (a.convert_with(&img, false), b.convert_with(&img, true));
                    let (a, b) = (a.unwrap(), b.unwrap());
                    assert!(a.width < w as u32, "{w}x{h}: it is downscaled");
                    assert_eq!((a.width, a.height), (b.width, b.height));
                    assert_eq!(&*a.pixels, &*b.pixels, "{w}x{h} nv12={nv12} to {target:?}");
                }
            }
        }
    }

    #[test]
    fn deep_samples_are_cut_to_8_bit_before_halving() {
        let (w, h) = (64usize, 48usize);
        let words = |v: u16, n: usize| -> Vec<u8> { v.to_le_bytes().repeat(n) };
        let y = words(180 << 8, w * h);
        let uv: Vec<u8> = [90u16 << 8, 200u16 << 8]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .repeat(w / 2 * h / 2);
        let img = YuvImage {
            width: w as u32,
            height: h as u32,
            bit_depth: 16,
            chroma: Chroma::Sub420,
            matrix: Matrix::Bt709,
            full_range: false,
            y: Plane {
                data: &y,
                stride: w * 2,
            },
            uv: ChromaPlanes::Interleaved(Plane {
                data: &uv,
                stride: w * 2,
            }),
        };
        let want = Coefs::new(Matrix::Bt709, false).px(180, 90, 200);
        let mut conv = Converter::default();
        for (target, size) in [((0, 0), (64, 48)), ((30, 20), (32, 24)), ((9, 9), (16, 12))] {
            conv.set_target(target.0, target.1);
            let f = conv.convert(&img).unwrap();
            assert_eq!((f.width, f.height), size);
            assert!(
                f.pixels.as_chunks::<4>().0.iter().all(|p| *p == want),
                "shown at {target:?}"
            );
        }
    }

    #[test]
    fn odd_sizes_are_halved_without_reading_past_the_planes() {
        for (w, h) in [(13, 7), (33, 9), (9, 33)] {
            for nv12 in [false, true] {
                let planes = picture(w, h, nv12, |_, _| 235);
                let mut conv = Converter::default();
                conv.set_target(1, 1);
                let f = conv.convert(&view(&planes, w, h)).unwrap();
                assert!(f.width >= 1 && f.height >= 1);
                assert_eq!(f.pixels.len(), (f.width * f.height * 4) as usize);
            }
        }
    }

    #[test]
    fn output_buffers_are_reused() {
        let planes = picture(64, 48, false, |_, _| 100);
        let img = view(&planes, 64, 48);
        let mut conv = Converter::default();
        let a = conv.convert(&img).unwrap();
        let b = conv.convert(&img).unwrap();
        let (pa, pb) = (a.pixels.as_ptr(), b.pixels.as_ptr());
        assert_ne!(pa, pb, "a frame in use keeps its buffer");
        drop(a);
        let c = conv.convert(&img).unwrap();
        assert_eq!(
            c.pixels.as_ptr(),
            pa,
            "a dropped frame's buffer is used again"
        );
        assert_eq!(&*c.pixels, &*b.pixels);
        drop((b, c));
        conv.idle();
        assert!(conv.pool.bufs.is_empty(), "idle gives the buffers back");
    }

    #[test]
    fn pool_skips_weak_referenced_buffer_without_dropping_frame() {
        let planes = picture(64, 48, false, |_, _| 120);
        let img = view(&planes, 64, 48);
        for output_nv12 in [false, true] {
            let mut conv = Converter::default();
            conv.set_output_nv12(output_nv12);
            let f0 = conv.convert(&img).expect("frame 0");
            let p0 = f0.pixels.as_ptr();
            let weak = Arc::downgrade(&f0.pixels);
            drop(f0);
            // Pool slot now has `strong_count == 1, weak_count == 1`: must NOT return None!
            let f1 = conv
                .convert(&img)
                .expect("frame 1 must not be dropped while Weak exists");
            assert_ne!(f1.pixels.as_ptr(), p0);
            drop(weak);
            // Once Weak drops, p0 becomes reusable again.
            let f2 = conv.convert(&img).expect("frame 2 reuses p0");
            assert_eq!(f2.pixels.as_ptr(), p0);
            drop((f1, f2));
        }

        // Same guarantee for `copy_bgra`.
        let bgra = vec![42u8; 8 * 8 * 4];
        let mut conv = Converter::default();
        let f0 = conv.copy_bgra(8, 8, &bgra, 8 * 4).expect("copy 0");
        let p0 = f0.pixels.as_ptr();
        let weak = Arc::downgrade(&f0.pixels);
        drop(f0);
        let f1 = conv
            .copy_bgra(8, 8, &bgra, 8 * 4)
            .expect("copy 1 must not drop while Weak exists");
        assert_ne!(f1.pixels.as_ptr(), p0);
        drop(weak);
        let f2 = conv.copy_bgra(8, 8, &bgra, 8 * 4).expect("copy 2");
        assert_eq!(f2.pixels.as_ptr(), p0);
    }

    #[test]
    fn halve_uv_and_bgra_are_bit_exact_with_simd() {
        if !has_simd() {
            return;
        }
        for (w, h) in [
            (2, 2),
            (3, 3),
            (15, 5),
            (16, 4),
            (17, 5),
            (31, 4),
            (32, 4),
            (33, 7),
            (64, 4),
            (65, 5),
            (131, 11),
        ] {
            for ch in [1usize, 2, 4] {
                let stride = w * ch + 7;
                let src = noise(stride * h, (w * 97 + h * 13 + ch) as u32);
                let (mut scalar, mut simd) = (Vec::new(), Vec::new());
                halve(&src, stride, w, h, ch, &mut scalar, false);
                halve(&src, stride, w, h, ch, &mut simd, true);
                assert_eq!(scalar, simd, "ch={ch} {w}x{h} stride={stride}");
            }
        }
        let mut src = vec![0u8; 64 * 2 * 4];
        for i in (0..64 * 4).step_by(8) {
            src[i] = 1;
        }
        let (mut scalar, mut simd) = (Vec::new(), Vec::new());
        halve(&src, 64 * 4, 64, 2, 4, &mut scalar, false);
        halve(&src, 64 * 4, 64, 2, 4, &mut simd, true);
        assert!(scalar.iter().all(|&b| b == 0));
        assert_eq!(scalar, simd);
    }

    #[test]
    fn halve_bgra_multi_step_and_scale_bgra_preserve_premul_and_match_scalar() {
        for (w, h) in [(64u32, 48u32), (131, 71), (300, 200)] {
            let mut src = noise(w as usize * h as usize * 4, w * 31 + h);
            for px in src.as_chunks_mut::<4>().0 {
                let a = px[3];
                px[0] = px[0].min(a);
                px[1] = px[1].min(a);
                px[2] = px[2].min(a);
            }
            for n in 1..=3 {
                let (ow, oh) = (w >> n, h >> n);
                let len = ow as usize * oh as usize * 4;
                let (mut out_scalar, mut out_simd) = (vec![0u8; len], vec![0u8; len]);
                let (mut s0, mut s1) = ([Vec::new(), Vec::new()], [Vec::new(), Vec::new()]);
                halve_bgra_into_with(&src, w, h, n, &mut s0, &mut out_scalar, false);
                halve_bgra_into_with(&src, w, h, n, &mut s1, &mut out_simd, has_simd());
                assert_eq!(out_scalar, out_simd, "{w}x{h} n={n}");
                for px in out_simd.as_chunks::<4>().0 {
                    assert!(
                        px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3],
                        "premul invariant broken: {px:?}"
                    );
                }
                let (nw, nh, arc) = halve_bgra_n(&src, w, h, n);
                assert_eq!((nw, nh), (ow, oh));
                assert_eq!(&*arc, &out_simd[..]);
            }
            // Non-power-of-2 bucketed downscale preserves premul and matches scalar.
            let (dw, dh) = (w * 2 / 3, h * 2 / 3);
            let len = dw as usize * dh as usize * 4;
            let (mut a, mut b) = (vec![0u8; len], vec![0u8; len]);
            let (mut sa, mut sb) = (BgraScaleScratch::default(), BgraScaleScratch::default());
            scale_bgra_into_with(&src, (w, h), (dw, dh), &mut sa, &mut a, false);
            scale_bgra_into(&src, (w, h), (dw, dh), &mut sb, &mut b);
            assert_eq!(a, b, "scale_bgra {w}x{h} -> {dw}x{dh}");
            for px in b.as_chunks::<4>().0 {
                assert!(
                    px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3],
                    "premul invariant broken after scale: {px:?}"
                );
            }
        }
    }

    #[test]
    fn reduce_is_bit_exact_with_simd_across_shifts_and_extremes() {
        if !has_simd() {
            return;
        }
        let extremes: [u16; 12] = [
            0, 1, 254, 255, 256, 511, 1023, 1024, 32767, 32768, 65534, 65535,
        ];
        for shift in 0..=8 {
            for n in [0usize, 1, 31, 32, 33, 63, 64, 65, 131] {
                let rows = 3;
                let stride = n * 2 + 5;
                let mut data = noise(stride * rows, (n * 19 + shift as usize) as u32);
                for (i, &val) in extremes.iter().enumerate().take(n) {
                    let bytes = val.to_le_bytes();
                    data[i * 2] = bytes[0];
                    data[i * 2 + 1] = bytes[1];
                }
                let plane = Plane {
                    data: &data,
                    stride,
                };
                let (mut scalar, mut simd) = (Vec::new(), Vec::new());
                reduce(&plane, n, rows, shift, &mut scalar, false);
                reduce(&plane, n, rows, shift, &mut simd, true);
                assert_eq!(scalar, simd, "shift={shift} n={n}");
            }
        }
    }

    #[test]
    fn full_444_and_mono_frames_are_halved_bit_exactly() {
        for (w, h) in [(64usize, 48usize), (131, 71)] {
            for (chroma, interleaved, matrix) in [
                (Chroma::Full, false, Matrix::Bt709),
                (Chroma::Full, true, Matrix::Bt709),
                (Chroma::Full, false, Matrix::Identity),
                (Chroma::Mono, false, Matrix::Bt709),
            ] {
                let yp = noise(w * h, (w * 7) as u32);
                let up = noise(w * h, (w * 11) as u32);
                let vp = noise(w * h, (w * 13) as u32);
                let uvp = noise(w * h * 2, (w * 17) as u32);
                let uv = match (chroma, interleaved) {
                    (Chroma::Mono, _) => ChromaPlanes::None,
                    (_, true) => ChromaPlanes::Interleaved(Plane {
                        data: &uvp,
                        stride: w * 2,
                    }),
                    (_, false) => ChromaPlanes::Planar {
                        u: Plane {
                            data: &up,
                            stride: w,
                        },
                        v: Plane {
                            data: &vp,
                            stride: w,
                        },
                    },
                };
                let img = YuvImage {
                    width: w as u32,
                    height: h as u32,
                    bit_depth: 8,
                    chroma,
                    matrix,
                    full_range: false,
                    y: Plane {
                        data: &yp,
                        stride: w,
                    },
                    uv,
                };
                for target in [(w as u32 / 3, h as u32 / 3), (w as u32 / 5, h as u32 / 5)] {
                    let (mut a, mut b) = (Converter::default(), Converter::default());
                    a.set_target(target.0, target.1);
                    b.set_target(target.0, target.1);
                    let fa = a.convert_with(&img, false).unwrap();
                    let fb = b.convert_with(&img, has_simd()).unwrap();
                    assert!(fa.width < w as u32 && fa.height < h as u32);
                    assert_eq!((fa.width, fa.height), (fb.width, fb.height));
                    assert_eq!(
                        &*fa.pixels, &*fb.pixels,
                        "{w}x{h} {chroma:?} interleaved={interleaved} {matrix:?} target={target:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn blend_interleave_uv_row_is_bit_exact_with_scalar() {
        let extremes: [(u8, u8); 8] = [
            (0, 0),
            (0, 255),
            (255, 0),
            (255, 255),
            (1, 254),
            (127, 128),
            (128, 127),
            (63, 192),
        ];
        for n in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131, 1280] {
            let mut u0 = noise(n, (n * 11 + 1) as u32);
            let mut u1 = noise(n, (n * 13 + 3) as u32);
            let mut v0 = noise(n, (n * 17 + 5) as u32);
            let mut v1 = noise(n, (n * 19 + 7) as u32);
            for (i, &(a, b)) in extremes.iter().enumerate().take(n) {
                u0[i] = a;
                u1[i] = b;
                v0[i] = b;
                v1[i] = a;
            }
            let mut scalar = vec![0xAAu8; n * 2];
            let mut simd = vec![0x55u8; n * 2];
            let mut ref_u = vec![0u8; n];
            let mut ref_v = vec![0u8; n];
            let mut ref_uv = vec![0u8; n * 2];
            for wy in [0u16, 1, 2, 31, 63, 64, 65, 96, 126, 127, 128] {
                blend_interleave_uv_row_into(&u0, &u1, &v0, &v1, &mut scalar, wy, false);
                blend_interleave_uv_row_into(&u0, &u1, &v0, &v1, &mut simd, wy, has_simd());
                assert_eq!(scalar, simd, "n={n} wy={wy}");

                // Must match the previous 3-pass blend(u) + blend(v) + interleave byte-for-byte.
                blend_row_into(&u0, &u1, &mut ref_u, wy, false);
                blend_row_into(&v0, &v1, &mut ref_v, wy, false);
                interleave_uv_row_into(&ref_u, &ref_v, &mut ref_uv, false);
                assert_eq!(simd, ref_uv, "3-pass ref mismatch n={n} wy={wy}");
            }
        }
    }

    #[test]
    fn resample_planar_uv_interleaved_fused_matches_scalar_8bit_and_10bit() {
        // Covers both src_w == dst_w vertical-only shrink (like 2560x1920 -> 2560x1440)
        // and general 2D shrink (including odd widths) for 8-bit and 10-bit planar 4:2:0.
        for ((w, h), target) in [
            ((256usize, 192usize), (256u32, 144u32)),
            ((300, 200), (192, 128)),
            ((131, 71), (64, 32)),
        ] {
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            for bit_depth in [8u32, 10] {
                let bpp = if bit_depth > 8 { 2 } else { 1 };
                let yp = noise(w * h * bpp, (w * 29 + bit_depth as usize) as u32);
                let up = noise(cw * ch * bpp, (w * 31 + bit_depth as usize) as u32);
                let vp = noise(cw * ch * bpp, (w * 37 + bit_depth as usize) as u32);
                let img = YuvImage {
                    width: w as u32,
                    height: h as u32,
                    bit_depth,
                    chroma: Chroma::Sub420,
                    matrix: Matrix::Bt709,
                    full_range: false,
                    y: Plane {
                        data: &yp,
                        stride: w * bpp,
                    },
                    uv: ChromaPlanes::Planar {
                        u: Plane {
                            data: &up,
                            stride: cw * bpp,
                        },
                        v: Plane {
                            data: &vp,
                            stride: cw * bpp,
                        },
                    },
                };
                let (mut a, mut b) = (Converter::default(), Converter::default());
                a.set_output_nv12(true);
                b.set_output_nv12(true);
                a.set_target(target.0, target.1);
                b.set_target(target.0, target.1);
                let fa = a.convert_with(&img, false).unwrap();
                let fb = b.convert_with(&img, has_simd()).unwrap();
                assert_eq!((fa.width, fa.height), (fb.width, fb.height));
                assert_eq!(fa.fourcc(), DRM_FORMAT_NV12);
                assert_eq!(
                    &*fa.pixels, &*fb.pixels,
                    "nv12 fused UV mismatch {w}x{h} {bit_depth}b -> {target:?}"
                );
            }
        }
    }
}
