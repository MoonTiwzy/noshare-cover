//! Pure-Rust PNG decoder on top of `fdeflate` (zero `unsafe`, zero `png`/`flate2`/`miniz_oxide`).
//!
//! Supports the full PNG image core: all 5 color types (Grayscale, RGB, Indexed,
//! Grayscale+Alpha, RGBA), all valid bit depths (1/2/4/8/16), `PLTE` + `tRNS`, all 5
//! scanline filters (None/Sub/Up/Average/Paeth), Adam7 interlacing, multi-chunk `IDAT`,
//! and APNG first-frame extraction.

#![forbid(unsafe_code)]

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Extra tail bytes kept in the zlib output buffer so `fdeflate` always has room to finish
/// the final block and Adler-32 trailer without triggering spurious output-full stops.
const ZLIB_SLACK: usize = 64;

/// Adam7 pass geometry: `(x_start, x_step, y_start, y_step)`.
const ADAM7: [(u32, u32, u32, u32); 7] = [
    (0, 8, 0, 8),
    (4, 8, 0, 8),
    (0, 4, 4, 8),
    (2, 4, 0, 4),
    (0, 2, 2, 4),
    (1, 2, 0, 2),
    (0, 1, 1, 2),
];

/// Standard IEEE 802.3 CRC-32 lookup table (polynomial `0xEDB8_8320`), generated at compile time.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(kind: &[u8; 4], payload: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in kind.iter().chain(payload.iter()) {
        c = CRC32_TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ColorType {
    Gray,
    Rgb,
    Indexed,
    GrayAlpha,
    Rgba,
}

impl ColorType {
    fn parse(color_type: u8, bit_depth: u8) -> Result<Self, String> {
        let ct = match color_type {
            0 => Self::Gray,
            2 => Self::Rgb,
            3 => Self::Indexed,
            4 => Self::GrayAlpha,
            6 => Self::Rgba,
            other => return Err(format!("PNG: unsupported color type {other}")),
        };
        let valid_depth = match ct {
            Self::Gray => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
            Self::Indexed => matches!(bit_depth, 1 | 2 | 4 | 8),
            Self::Rgb | Self::GrayAlpha | Self::Rgba => matches!(bit_depth, 8 | 16),
        };
        if !valid_depth {
            return Err(format!(
                "PNG: invalid bit depth {bit_depth} for color type {color_type}"
            ));
        }
        Ok(ct)
    }

    fn channels(self) -> u8 {
        match self {
            Self::Gray | Self::Indexed => 1,
            Self::GrayAlpha => 2,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }
}

struct Header {
    width: u32,
    height: u32,
    bit_depth: u8,
    color: ColorType,
    interlaced: bool,
}

impl Header {
    fn bits_per_pixel(&self) -> u8 {
        self.color.channels() * self.bit_depth
    }

    fn filter_bpp(&self) -> usize {
        usize::from(self.bits_per_pixel()).div_ceil(8)
    }

    fn row_bytes(&self, pass_width: u32) -> Result<usize, String> {
        let bits = u64::from(pass_width)
            .checked_mul(u64::from(self.bits_per_pixel()))
            .ok_or("PNG: row size overflow")?;
        let bytes = bits
            .checked_add(7)
            .map(|b| b / 8)
            .ok_or("PNG: row size overflow")?;
        usize::try_from(bytes).map_err(|_| "PNG: row size exceeds address space".into())
    }

    fn expected_raw_bytes(&self) -> Result<usize, String> {
        let mut total = 0usize;
        for (_, _, _, _, pw, ph) in self.passes() {
            if pw == 0 || ph == 0 {
                continue;
            }
            let stride = self
                .row_bytes(pw)?
                .checked_add(1)
                .ok_or("PNG: scanline size overflow")?;
            let pass_bytes = stride
                .checked_mul(ph as usize)
                .ok_or("PNG: image buffer size overflow")?;
            total = total
                .checked_add(pass_bytes)
                .ok_or("PNG: image buffer size overflow")?;
        }
        Ok(total)
    }

    /// Returns pass tuples `(x0, dx, y0, dy, pass_width, pass_height)`.
    fn passes(&self) -> Vec<(u32, u32, u32, u32, u32, u32)> {
        if !self.interlaced {
            return vec![(0, 1, 0, 1, self.width, self.height)];
        }
        ADAM7
            .iter()
            .map(|&(x0, dx, y0, dy)| {
                let pw = if self.width > x0 {
                    (self.width - x0).div_ceil(dx)
                } else {
                    0
                };
                let ph = if self.height > y0 {
                    (self.height - y0).div_ceil(dy)
                } else {
                    0
                };
                (x0, dx, y0, dy, pw, ph)
            })
            .collect()
    }
}

enum Trns {
    None,
    Gray(u16),
    Rgb([u16; 3]),
}

/// Decodes a PNG byte slice into un-premultiplied RGBA8 pixels.
///
/// Returns `(width, height, has_alpha, rgba8_pixels)` where `has_alpha` is `true` iff at
/// least one decoded pixel has `alpha < 255`.
///
/// Enforces `u64::from(width) * u64::from(height) * 4 <= max_rgba_bytes` immediately after
/// reading `IHDR`, before decompressing `IDAT` or allocating pixel buffers.
pub fn decode_png(data: &[u8], max_rgba_bytes: u64) -> Result<(u32, u32, bool, Vec<u8>), String> {
    if !data.starts_with(&PNG_SIGNATURE) {
        return Err("PNG: invalid signature".into());
    }

    let mut pos = PNG_SIGNATURE.len();
    let mut header: Option<Header> = None;
    let mut palette: Option<([[u8; 4]; 256], usize)> = None;
    let mut trns = Trns::None;
    let mut seen_trns = false;
    let mut seen_idat = false;
    let mut idat_closed = false;
    let mut seen_iend = false;

    let mut expected_raw = 0usize;
    let mut raw_cap = 0usize;
    let mut raw = Vec::<u8>::new();
    let mut raw_pos = 0usize;
    let mut decompressor = fdeflate::Decompressor::new();

    while pos < data.len() {
        let len_bytes: [u8; 4] = data
            .get(pos..pos + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or("PNG: truncated chunk header")?;
        let chunk_len = u32::from_be_bytes(len_bytes);
        if chunk_len > 0x7FFF_FFFF {
            return Err("PNG: chunk length exceeds 2^31-1".into());
        }
        let kind: [u8; 4] = data
            .get(pos + 4..pos + 8)
            .and_then(|s| s.try_into().ok())
            .ok_or("PNG: truncated chunk type")?;
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(chunk_len as usize)
            .ok_or("PNG: chunk length overflow")?;
        let crc_end = payload_end
            .checked_add(4)
            .ok_or("PNG: chunk length overflow")?;
        let payload = data
            .get(payload_start..payload_end)
            .ok_or("PNG: truncated chunk payload")?;
        let crc_bytes: [u8; 4] = data
            .get(payload_end..crc_end)
            .and_then(|s| s.try_into().ok())
            .ok_or("PNG: truncated chunk CRC")?;
        pos = crc_end;

        let is_parsed = matches!(&kind, b"IHDR" | b"PLTE" | b"tRNS" | b"IDAT" | b"IEND");
        if is_parsed {
            let expected_crc = u32::from_be_bytes(crc_bytes);
            if crc32(&kind, payload) != expected_crc {
                return Err(format!(
                    "PNG: CRC mismatch in {} chunk",
                    String::from_utf8_lossy(&kind)
                ));
            }
        }

        if header.is_none() && &kind != b"IHDR" {
            return Err("PNG: first chunk is not IHDR".into());
        }

        if seen_idat && &kind != b"IDAT" {
            idat_closed = true;
        }

        match &kind {
            b"IHDR" => {
                if header.is_some() {
                    return Err("PNG: duplicate IHDR chunk".into());
                }
                let hdr = parse_ihdr(payload, max_rgba_bytes)?;
                expected_raw = hdr.expected_raw_bytes()?;
                raw_cap = expected_raw
                    .checked_add(ZLIB_SLACK)
                    .ok_or("PNG: decompressed size overflow")?;
                header = Some(hdr);
            }
            b"PLTE" => {
                let Some(hdr) = header.as_ref() else {
                    return Err("PNG: PLTE before IHDR".into());
                };
                if seen_idat {
                    return Err("PNG: PLTE after IDAT".into());
                }
                if palette.is_some() {
                    return Err("PNG: duplicate PLTE chunk".into());
                }
                if matches!(hdr.color, ColorType::Gray | ColorType::GrayAlpha) {
                    return Err("PNG: PLTE forbidden for grayscale PNG".into());
                }
                if payload.is_empty() || payload.len() % 3 != 0 || payload.len() > 256 * 3 {
                    return Err("PNG: invalid PLTE chunk length".into());
                }
                let mut pal = [[0, 0, 0, 255u8]; 256];
                let count = payload.len() / 3;
                for (dst, &[r, g, b]) in pal[..count].iter_mut().zip(payload.as_chunks::<3>().0) {
                    *dst = [r, g, b, 255];
                }
                palette = Some((pal, count));
            }
            b"tRNS" => {
                let Some(hdr) = header.as_ref() else {
                    return Err("PNG: tRNS before IHDR".into());
                };
                if seen_idat {
                    return Err("PNG: tRNS after IDAT".into());
                }
                if seen_trns {
                    return Err("PNG: duplicate tRNS chunk".into());
                }
                seen_trns = true;
                match hdr.color {
                    ColorType::Indexed => {
                        let Some((ref mut pal, count)) = palette else {
                            return Err("PNG: tRNS before PLTE".into());
                        };
                        if payload.len() > count {
                            return Err("PNG: tRNS has more entries than PLTE".into());
                        }
                        for (entry, &alpha) in pal[..payload.len()].iter_mut().zip(payload) {
                            entry[3] = alpha;
                        }
                    }
                    ColorType::Gray => {
                        if payload.len() != 2 {
                            return Err("PNG: invalid grayscale tRNS length".into());
                        }
                        trns = Trns::Gray(u16::from_be_bytes([payload[0], payload[1]]));
                    }
                    ColorType::Rgb => {
                        if payload.len() != 6 {
                            return Err("PNG: invalid RGB tRNS length".into());
                        }
                        trns = Trns::Rgb([
                            u16::from_be_bytes([payload[0], payload[1]]),
                            u16::from_be_bytes([payload[2], payload[3]]),
                            u16::from_be_bytes([payload[4], payload[5]]),
                        ]);
                    }
                    ColorType::GrayAlpha | ColorType::Rgba => {
                        return Err("PNG: tRNS forbidden for color types with alpha".into());
                    }
                }
            }
            b"IDAT" => {
                if idat_closed {
                    return Err("PNG: non-consecutive IDAT chunks".into());
                }
                let Some(hdr) = header.as_ref() else {
                    return Err("PNG: IDAT before IHDR".into());
                };
                if hdr.color == ColorType::Indexed && palette.is_none() {
                    return Err("PNG: indexed PNG missing PLTE before IDAT".into());
                }
                if !seen_idat {
                    seen_idat = true;
                    let init = raw_cap.min(64 * 1024);
                    raw.try_reserve_exact(init)
                        .map_err(|_| "PNG: out of memory".to_string())?;
                    raw.resize(init, 0);
                }
                feed_zlib(
                    &mut decompressor,
                    payload,
                    &mut raw,
                    &mut raw_pos,
                    expected_raw,
                    raw_cap,
                    false,
                )?;
            }
            b"IEND" => {
                if !payload.is_empty() {
                    return Err("PNG: non-empty IEND chunk".into());
                }
                seen_iend = true;
                break;
            }
            _ => {
                // Critical unknown chunks (bit 5 of first byte clear) must be rejected per spec.
                if kind[0] & 0x20 == 0 {
                    return Err(format!(
                        "PNG: unknown critical chunk {}",
                        String::from_utf8_lossy(&kind)
                    ));
                }
            }
        }
    }

    let hdr = header.ok_or("PNG: missing IHDR chunk")?;
    if !seen_idat {
        return Err("PNG: missing IDAT chunk".into());
    }
    if !seen_iend {
        return Err("PNG: missing IEND chunk".into());
    }

    // Flush the zlib stream with end_of_input = true.
    feed_zlib(
        &mut decompressor,
        &[],
        &mut raw,
        &mut raw_pos,
        expected_raw,
        raw_cap,
        true,
    )?;
    if !decompressor.is_done() {
        return Err("PNG: incomplete zlib stream".into());
    }
    if raw_pos != expected_raw {
        return Err(format!(
            "PNG: image data size mismatch (got {raw_pos}, expected {expected_raw})"
        ));
    }
    raw.truncate(expected_raw);

    let rgba_len = (hdr.width as usize)
        .checked_mul(hdr.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or("PNG: output buffer overflow")?;
    let mut rgba = Vec::<u8>::new();
    rgba.try_reserve_exact(rgba_len)
        .map_err(|_| "PNG: out of memory".to_string())?;
    rgba.resize(rgba_len, 0);

    let pal_ref = palette.as_ref().map(|(p, _)| p);
    let has_alpha = reconstruct_rgba(&hdr, &mut raw, pal_ref, &trns, &mut rgba)?;

    Ok((hdr.width, hdr.height, has_alpha, rgba))
}

fn parse_ihdr(payload: &[u8], max_rgba_bytes: u64) -> Result<Header, String> {
    if payload.len() != 13 {
        return Err("PNG: invalid IHDR length".into());
    }
    let width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
    if width == 0 || height == 0 || width > 0x7FFF_FFFF || height > 0x7FFF_FFFF {
        return Err(format!("PNG: invalid dimensions {width}x{height}"));
    }
    let rgba_bytes = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or("PNG: dimensions overflow")?;
    if rgba_bytes > max_rgba_bytes || usize::try_from(rgba_bytes).is_err() {
        return Err(format!("PNG: {width}x{height} exceeds memory limit"));
    }
    let bit_depth = payload[8];
    let color = ColorType::parse(payload[9], bit_depth)?;
    if payload[10] != 0 {
        return Err(format!(
            "PNG: unsupported compression method {}",
            payload[10]
        ));
    }
    if payload[11] != 0 {
        return Err(format!("PNG: unsupported filter method {}", payload[11]));
    }
    let interlaced = match payload[12] {
        0 => false,
        1 => true,
        other => return Err(format!("PNG: unsupported interlace method {other}")),
    };
    Ok(Header {
        width,
        height,
        bit_depth,
        color,
        interlaced,
    })
}

fn feed_zlib(
    dec: &mut fdeflate::Decompressor,
    input: &[u8],
    raw: &mut Vec<u8>,
    out_pos: &mut usize,
    expected: usize,
    cap: usize,
    end_of_input: bool,
) -> Result<(), String> {
    let mut in_pos = 0usize;
    loop {
        if dec.is_done() {
            return Ok(());
        }
        if raw.len().saturating_sub(*out_pos) < ZLIB_SLACK && raw.len() < cap {
            let next_len = raw
                .len()
                .saturating_mul(2)
                .max(*out_pos + 32 * 1024)
                .min(cap);
            let add = next_len - raw.len();
            raw.try_reserve_exact(add)
                .map_err(|_| "PNG: out of memory".to_string())?;
            raw.resize(next_len, 0);
        }
        let (consumed, produced) = dec
            .read(&input[in_pos..], raw, *out_pos, end_of_input)
            .map_err(|e| format!("PNG: zlib decode error: {e:?}"))?;
        in_pos += consumed;
        *out_pos += produced;
        if *out_pos > expected {
            return Err("PNG: decompressed data exceeds image dimensions".into());
        }
        if dec.is_done() {
            return Ok(());
        }
        if consumed == 0 && produced == 0 {
            if !end_of_input && in_pos == input.len() {
                return Ok(());
            }
            return Err("PNG: truncated or invalid zlib stream".into());
        }
    }
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn unfilter_scanline(
    filter: u8,
    row: &mut [u8],
    prev: Option<&[u8]>,
    bpp: usize,
) -> Result<(), String> {
    match filter {
        0 => Ok(()),
        1 => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
            Ok(())
        }
        2 => {
            if let Some(prev) = prev {
                for (r, &p) in row.iter_mut().zip(prev) {
                    *r = r.wrapping_add(p);
                }
            }
            Ok(())
        }
        3 => {
            if let Some(prev) = prev {
                for i in 0..bpp.min(row.len()) {
                    row[i] = row[i].wrapping_add(prev[i] >> 1);
                }
                for i in bpp..row.len() {
                    let avg = ((u16::from(row[i - bpp]) + u16::from(prev[i])) >> 1) as u8;
                    row[i] = row[i].wrapping_add(avg);
                }
            } else {
                for i in bpp..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bpp] >> 1);
                }
            }
            Ok(())
        }
        4 => {
            if let Some(prev) = prev {
                for i in 0..bpp.min(row.len()) {
                    row[i] = row[i].wrapping_add(prev[i]);
                }
                for i in bpp..row.len() {
                    let pred = paeth(row[i - bpp], prev[i], prev[i - bpp]);
                    row[i] = row[i].wrapping_add(pred);
                }
            } else {
                for i in bpp..row.len() {
                    row[i] = row[i].wrapping_add(row[i - bpp]);
                }
            }
            Ok(())
        }
        other => Err(format!("PNG: invalid scanline filter {other}")),
    }
}

fn reconstruct_rgba(
    hdr: &Header,
    raw: &mut [u8],
    palette: Option<&[[u8; 4]; 256]>,
    trns: &Trns,
    rgba: &mut [u8],
) -> Result<bool, String> {
    let bpp = hdr.filter_bpp();
    let img_w = hdr.width as usize;
    let mut offset = 0usize;
    let mut alpha_and = 255u8;

    for (x0, dx, y0, dy, pw, ph) in hdr.passes() {
        if pw == 0 || ph == 0 {
            continue;
        }
        let row_len = hdr.row_bytes(pw)?;
        let stride = row_len + 1;
        let pass_end = offset
            .checked_add(stride * ph as usize)
            .ok_or("PNG: pass slice overflow")?;
        let pass_buf = raw
            .get_mut(offset..pass_end)
            .ok_or("PNG: truncated pass data")?;
        offset = pass_end;

        for py in 0..ph as usize {
            let row_start = py * stride;
            let filter = pass_buf[row_start];
            if py == 0 {
                let cur = &mut pass_buf[row_start + 1..row_start + stride];
                unfilter_scanline(filter, cur, None, bpp)?;
            } else {
                let (before, rest) = pass_buf.split_at_mut(row_start);
                let prev = &before[(py - 1) * stride + 1..py * stride];
                let cur = &mut rest[1..stride];
                unfilter_scanline(filter, cur, Some(prev), bpp)?;
            }

            let scan = &pass_buf[row_start + 1..row_start + stride];
            let y = y0 as usize + py * dy as usize;
            let dst_row = &mut rgba[y * img_w * 4..(y + 1) * img_w * 4];
            alpha_and &= expand_row(
                hdr,
                scan,
                pw as usize,
                x0 as usize,
                dx as usize,
                palette,
                trns,
                dst_row,
            )?;
        }
    }

    Ok(alpha_and != 255)
}

#[inline]
fn unpack_subbyte(scan: &[u8], x: usize, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => (scan[x >> 3] >> (7 - (x & 7))) & 1,
        2 => (scan[x >> 2] >> (6 - 2 * (x & 3))) & 3,
        4 => (scan[x >> 1] >> (4 - 4 * (x & 1))) & 0x0F,
        _ => scan[x],
    }
}

#[inline]
fn scale_gray_subbyte(v: u8, bit_depth: u8) -> u8 {
    match bit_depth {
        1 => v * 255,
        2 => v * 85,
        4 => (v << 4) | v,
        _ => v,
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_row(
    hdr: &Header,
    scan: &[u8],
    pw: usize,
    x0: usize,
    dx: usize,
    palette: Option<&[[u8; 4]; 256]>,
    trns: &Trns,
    dst_row: &mut [u8],
) -> Result<u8, String> {
    let mut alpha_and = 255u8;

    // Fast path for non-interlaced 8-bit RGBA and RGB (the vast majority of real covers).
    if dx == 1 && x0 == 0 && hdr.bit_depth == 8 {
        match (hdr.color, trns) {
            (ColorType::Rgba, _) => {
                dst_row[..pw * 4].copy_from_slice(&scan[..pw * 4]);
                for &[_, _, _, a] in scan[..pw * 4].as_chunks::<4>().0 {
                    alpha_and &= a;
                }
                return Ok(alpha_and);
            }
            (ColorType::Rgb, Trns::None) => {
                for (dst, &[r, g, b]) in dst_row[..pw * 4]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(scan[..pw * 3].as_chunks::<3>().0)
                {
                    *dst = [r, g, b, 255];
                }
                return Ok(255);
            }
            _ => {}
        }
    }

    match hdr.color {
        ColorType::Gray => {
            let trns_key = match *trns {
                Trns::Gray(k) => Some(k),
                _ => None,
            };
            if hdr.bit_depth == 16 {
                for px in 0..pw {
                    let hi = scan[px * 2];
                    let lo = scan[px * 2 + 1];
                    let raw16 = u16::from_be_bytes([hi, lo]);
                    let a = if trns_key == Some(raw16) { 0 } else { 255 };
                    alpha_and &= a;
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(&[hi, hi, hi, a]);
                }
            } else {
                for px in 0..pw {
                    let raw_v = unpack_subbyte(scan, px, hdr.bit_depth);
                    let g = scale_gray_subbyte(raw_v, hdr.bit_depth);
                    let a = if trns_key == Some(u16::from(raw_v)) {
                        0
                    } else {
                        255
                    };
                    alpha_and &= a;
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
        }
        ColorType::Rgb => {
            let trns_key = match *trns {
                Trns::Rgb(k) => Some(k),
                _ => None,
            };
            if hdr.bit_depth == 16 {
                for px in 0..pw {
                    let s = &scan[px * 6..px * 6 + 6];
                    let r16 = u16::from_be_bytes([s[0], s[1]]);
                    let g16 = u16::from_be_bytes([s[2], s[3]]);
                    let b16 = u16::from_be_bytes([s[4], s[5]]);
                    let a = if trns_key == Some([r16, g16, b16]) {
                        0
                    } else {
                        255
                    };
                    alpha_and &= a;
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(&[s[0], s[2], s[4], a]);
                }
            } else {
                for px in 0..pw {
                    let s = &scan[px * 3..px * 3 + 3];
                    let a = if trns_key == Some([u16::from(s[0]), u16::from(s[1]), u16::from(s[2])])
                    {
                        0
                    } else {
                        255
                    };
                    alpha_and &= a;
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(&[s[0], s[1], s[2], a]);
                }
            }
        }
        ColorType::Indexed => {
            let pal = palette.ok_or("PNG: missing PLTE")?;
            for px in 0..pw {
                let idx = usize::from(unpack_subbyte(scan, px, hdr.bit_depth));
                let c = pal[idx];
                alpha_and &= c[3];
                let di = (x0 + px * dx) * 4;
                dst_row[di..di + 4].copy_from_slice(&c);
            }
        }
        ColorType::GrayAlpha => {
            if hdr.bit_depth == 16 {
                for px in 0..pw {
                    let s = &scan[px * 4..px * 4 + 4];
                    let g = s[0];
                    let a = s[2];
                    alpha_and &= a;
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(&[g, g, g, a]);
                }
            } else {
                for px in 0..pw {
                    let g = scan[px * 2];
                    let a = scan[px * 2 + 1];
                    alpha_and &= a;
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(&[g, g, g, a]);
                }
            }
        }
        ColorType::Rgba => {
            if hdr.bit_depth == 16 {
                for px in 0..pw {
                    let s = &scan[px * 8..px * 8 + 8];
                    let a = s[6];
                    alpha_and &= a;
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(&[s[0], s[2], s[4], a]);
                }
            } else {
                for px in 0..pw {
                    let s = &scan[px * 4..px * 4 + 4];
                    alpha_and &= s[3];
                    let di = (x0 + px * dx) * 4;
                    dst_row[di..di + 4].copy_from_slice(s);
                }
            }
        }
    }

    Ok(alpha_and)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc32(kind, payload).to_be_bytes());
        out
    }

    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (no dict, check bits valid)
        out.extend_from_slice(&[0x78, 0x01]);
        let mut offset = 0;
        if raw.is_empty() {
            out.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
        } else {
            while offset < raw.len() {
                let n = (raw.len() - offset).min(65535);
                let last = u8::from(offset + n == raw.len());
                out.push(last);
                let len16 = n as u16;
                out.extend_from_slice(&len16.to_le_bytes());
                out.extend_from_slice(&(!len16).to_le_bytes());
                out.extend_from_slice(&raw[offset..offset + n]);
                offset += n;
            }
        }
        // Adler-32
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in raw {
            s1 = (s1 + u32::from(b)) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        out.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn build_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        interlace: u8,
        extra_chunks: &[(&[u8; 4], &[u8])],
        raw_scanlines: &[u8],
        idat_split: usize,
    ) -> Vec<u8> {
        let mut out = PNG_SIGNATURE.to_vec();
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = bit_depth;
        ihdr[9] = color_type;
        ihdr[10] = 0;
        ihdr[11] = 0;
        ihdr[12] = interlace;
        out.extend_from_slice(&chunk(b"IHDR", &ihdr));
        for &(kind, payload) in extra_chunks {
            out.extend_from_slice(&chunk(kind, payload));
        }
        let compressed = zlib_stored(raw_scanlines);
        if idat_split == 0 {
            out.extend_from_slice(&chunk(b"IDAT", &compressed));
        } else {
            for part in compressed.chunks(idat_split) {
                out.extend_from_slice(&chunk(b"IDAT", part));
            }
        }
        out.extend_from_slice(&chunk(b"IEND", &[]));
        out
    }

    fn encode_filter(filter: u8, row: &[u8], prev: Option<&[u8]>, bpp: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + row.len());
        out.push(filter);
        for i in 0..row.len() {
            let x = row[i];
            let a = if i >= bpp { row[i - bpp] } else { 0 };
            let b = prev.map_or(0, |p| p[i]);
            let c = if i >= bpp {
                prev.map_or(0, |p| p[i - bpp])
            } else {
                0
            };
            let pred = match filter {
                0 => 0,
                1 => a,
                2 => b,
                3 => ((u16::from(a) + u16::from(b)) >> 1) as u8,
                4 => paeth(a, b, c),
                _ => unreachable!(),
            };
            out.push(x.wrapping_sub(pred));
        }
        out
    }

    #[test]
    fn all_five_filters_roundtrip_across_bpps() {
        let (w, h) = (9u32, 7u32);
        // Deterministic pseudo-random RGBA8 image
        let mut img = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 37 + y * 91 + 13) & 0xFF) as u8;
                let g = ((x * 53 + y * 29 + 77) & 0xFF) as u8;
                let b = ((x * 19 + y * 61 + 203) & 0xFF) as u8;
                let a = if x == 4 && y == 3 { 128 } else { 255 };
                img.extend_from_slice(&[r, g, b, a]);
            }
        }

        // Test every filter type individually and mixed per-row
        for filter_mode in 0..=5u8 {
            let mut raw = Vec::new();
            let row_bytes = (w * 4) as usize;
            for y in 0..h as usize {
                let cur = &img[y * row_bytes..(y + 1) * row_bytes];
                let prev = (y > 0).then(|| &img[(y - 1) * row_bytes..y * row_bytes]);
                let f = if filter_mode == 5 {
                    (y % 5) as u8
                } else {
                    filter_mode
                };
                raw.extend_from_slice(&encode_filter(f, cur, prev, 4));
            }
            let png = build_png(w, h, 8, 6, 0, &[], &raw, 0);
            let (dw, dh, has_alpha, got) = decode_png(&png, 1 << 20).unwrap();
            assert_eq!((dw, dh, has_alpha), (w, h, true), "filter {filter_mode}");
            assert_eq!(got, img, "filter {filter_mode}");
        }
    }

    #[test]
    fn color_types_and_bit_depths() {
        // 1. Grayscale 1-bit (width=5: 1, 0, 1, 1, 0 -> 0b10110_000 = 0xB0)
        let png = build_png(5, 1, 1, 0, 0, &[], &[0, 0xB0], 0);
        let (w, h, alpha, px) = decode_png(&png, 1024).unwrap();
        assert_eq!((w, h, alpha), (5, 1, false));
        assert_eq!(
            px,
            [
                255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 0, 0,
                255
            ]
        );

        // 2. Grayscale 2-bit (0, 1, 2, 3 -> 0b00_01_10_11 = 0x1B)
        let png = build_png(4, 1, 2, 0, 0, &[], &[0, 0x1B], 0);
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(!alpha);
        assert_eq!(
            px,
            [
                0, 0, 0, 255, 85, 85, 85, 255, 170, 170, 170, 255, 255, 255, 255, 255
            ]
        );

        // 3. Grayscale 4-bit (0x0F, 0x70 -> 0, 15, 7) with tRNS=7
        let png = build_png(3, 1, 4, 0, 0, &[(b"tRNS", &[0, 7])], &[0, 0x0F, 0x70], 0);
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(alpha);
        assert_eq!(px, [0, 0, 0, 255, 255, 255, 255, 255, 0x77, 0x77, 0x77, 0]);

        // 4. Grayscale 16-bit with tRNS=0x1234: pixel 0x1234 is transparent, 0x1235 is opaque
        let png = build_png(
            2,
            1,
            16,
            0,
            0,
            &[(b"tRNS", &[0x12, 0x34])],
            &[0, 0x12, 0x34, 0x12, 0x35],
            0,
        );
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(alpha);
        assert_eq!(px, [0x12, 0x12, 0x12, 0, 0x12, 0x12, 0x12, 255]);

        // 5. RGB 8-bit opaque + RGB 8-bit with tRNS
        let png = build_png(2, 1, 8, 2, 0, &[], &[0, 10, 20, 30, 40, 50, 60], 0);
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(!alpha);
        assert_eq!(px, [10, 20, 30, 255, 40, 50, 60, 255]);

        let png = build_png(
            2,
            1,
            8,
            2,
            0,
            &[(b"tRNS", &[0, 10, 0, 20, 0, 30])],
            &[0, 10, 20, 30, 40, 50, 60],
            0,
        );
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(alpha);
        assert_eq!(px, [10, 20, 30, 0, 40, 50, 60, 255]);

        // 6. RGB 16-bit with tRNS matching exact 16-bit triplet only
        let png = build_png(
            2,
            1,
            16,
            2,
            0,
            &[(b"tRNS", &[0xAA, 0x01, 0xBB, 0x02, 0xCC, 0x03])],
            &[
                0, 0xAA, 0x01, 0xBB, 0x02, 0xCC, 0x03, // matches
                0xAA, 0x99, 0xBB, 0x02, 0xCC, 0x03, // same hi byte, different lo byte
            ],
            0,
        );
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(alpha);
        assert_eq!(px, [0xAA, 0xBB, 0xCC, 0, 0xAA, 0xBB, 0xCC, 255]);

        // 7. Indexed 1/2/4/8-bit with PLTE + partial tRNS
        let plte = [255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30];
        let trns = [0, 128]; // idx 0 -> a=0, idx 1 -> a=128, idx 2,3 -> a=255
        let png = build_png(
            4,
            1,
            2,
            3,
            0,
            &[(b"PLTE", &plte), (b"tRNS", &trns)],
            &[0, 0b00_01_10_11],
            0,
        );
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(alpha);
        assert_eq!(
            px,
            [
                255, 0, 0, 0, 0, 255, 0, 128, 0, 0, 255, 255, 10, 20, 30, 255
            ]
        );

        // 8. GrayAlpha 8-bit and 16-bit
        let png = build_png(1, 1, 8, 4, 0, &[], &[0, 77, 128], 0);
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(alpha);
        assert_eq!(px, [77, 77, 77, 128]);

        let png = build_png(1, 1, 16, 4, 0, &[], &[0, 0x42, 0x99, 0xFF, 0x00], 0);
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(!alpha);
        assert_eq!(px, [0x42, 0x42, 0x42, 0xFF]);

        // 9. RGBA 16-bit keeps high byte (matches still.rs test)
        let png = build_png(
            1,
            1,
            16,
            6,
            0,
            &[],
            &[0, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xFF, 0xFF],
            0,
        );
        let (_, _, alpha, px) = decode_png(&png, 1024).unwrap();
        assert!(!alpha);
        assert_eq!(px, [0x12, 0x56, 0x9A, 0xFF]);
    }

    #[test]
    fn adam7_interlacing_across_odd_and_tiny_dimensions() {
        for (w, h) in [(1u32, 1u32), (2, 3), (5, 7), (13, 11), (16, 16)] {
            // RGBA8 reference
            let mut want = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    want.extend_from_slice(&[
                        ((x * 17 + y * 3) & 0xFF) as u8,
                        ((x * 5 + y * 23) & 0xFF) as u8,
                        ((x * 31 + y * 11) & 0xFF) as u8,
                        255,
                    ]);
                }
            }
            let mut raw = Vec::new();
            for &(x0, dx, y0, dy) in &ADAM7 {
                let pw = if w > x0 { (w - x0).div_ceil(dx) } else { 0 };
                let ph = if h > y0 { (h - y0).div_ceil(dy) } else { 0 };
                if pw == 0 || ph == 0 {
                    continue;
                }
                let mut prev: Option<Vec<u8>> = None;
                for py in 0..ph {
                    let y = y0 + py * dy;
                    let mut row = Vec::with_capacity((pw * 4) as usize);
                    for px in 0..pw {
                        let x = x0 + px * dx;
                        let i = ((y * w + x) * 4) as usize;
                        row.extend_from_slice(&want[i..i + 4]);
                    }
                    let filter = ((py + x0) % 5) as u8;
                    raw.extend_from_slice(&encode_filter(filter, &row, prev.as_deref(), 4));
                    prev = Some(row);
                }
            }
            let png = build_png(w, h, 8, 6, 1, &[], &raw, 7);
            let (dw, dh, alpha, got) = decode_png(&png, 1 << 20).unwrap();
            assert_eq!((dw, dh, alpha), (w, h, false), "{w}x{h}");
            assert_eq!(got, want, "Adam7 {w}x{h}");
        }
    }

    #[test]
    fn adam7_subbyte_1bit_gray() {
        let (w, h) = (9u32, 5u32);
        let bit_at = |x: u32, y: u32| -> u8 { ((x + y * 2) % 2) as u8 };
        let mut raw = Vec::new();
        for &(x0, dx, y0, dy) in &ADAM7 {
            let pw = if w > x0 { (w - x0).div_ceil(dx) } else { 0 };
            let ph = if h > y0 { (h - y0).div_ceil(dy) } else { 0 };
            if pw == 0 || ph == 0 {
                continue;
            }
            for py in 0..ph {
                let y = y0 + py * dy;
                let mut row = vec![0u8; (pw as usize).div_ceil(8)];
                for px in 0..pw as usize {
                    let x = x0 + (px as u32) * dx;
                    if bit_at(x, y) != 0 {
                        row[px >> 3] |= 1 << (7 - (px & 7));
                    }
                }
                raw.push(0);
                raw.extend_from_slice(&row);
            }
        }
        let png = build_png(w, h, 1, 0, 1, &[], &raw, 3);
        let (dw, dh, alpha, got) = decode_png(&png, 1 << 20).unwrap();
        assert_eq!((dw, dh, alpha), (w, h, false));
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let v = bit_at(x, y) * 255;
                assert_eq!(&got[i..i + 4], &[v, v, v, 255], "({x},{y})");
            }
        }
    }

    #[test]
    fn multi_idat_one_byte_chunks_and_apng_ancillary_ignored() {
        let raw = [0u8, 10, 20, 30, 255, 40, 50, 60, 200];
        let mut png = build_png(
            2,
            1,
            8,
            6,
            0,
            &[(b"acTL", &[0, 0, 0, 2, 0, 0, 0, 0]), (b"tEXt", b"k\0v")],
            &raw,
            1, // split IDAT into 1-byte chunks!
        );
        // Put an empty IDAT before the real IDATs, and an APNG fdAT after IDAT before IEND.
        let first_idat = png.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
        png.splice(first_idat..first_idat, chunk(b"IDAT", &[]));
        let iend_pos = png.len() - 12;
        let fdat = chunk(b"fdAT", &[0, 0, 0, 1, 0xDE, 0xAD]);
        png.splice(iend_pos..iend_pos, fdat);
        let (w, h, alpha, got) = decode_png(&png, 1024).unwrap();
        assert_eq!((w, h, alpha), (2, 1, true));
        assert_eq!(got, &raw[1..]);
    }

    #[test]
    fn rejects_oom_before_allocating_and_corrupt_inputs() {
        // Huge 65535x65535 PNG header with bogus IDAT must fail at IHDR limit check
        let mut huge = PNG_SIGNATURE.to_vec();
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&65535u32.to_be_bytes());
        ihdr[4..8].copy_from_slice(&65535u32.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 6;
        huge.extend_from_slice(&chunk(b"IHDR", &ihdr));
        huge.extend_from_slice(&chunk(b"IDAT", b"not even zlib"));
        huge.extend_from_slice(&chunk(b"IEND", &[]));
        let err = decode_png(&huge, 512 << 20).unwrap_err();
        assert!(err.contains("limit"), "{err}");

        // Bad signature
        assert!(decode_png(b"not a png", 1024).is_err());

        // Bad CRC in IDAT
        let mut bad_crc = build_png(1, 1, 8, 6, 0, &[], &[0, 1, 2, 3, 4], 0);
        let last_idat_crc = bad_crc.len() - 13;
        bad_crc[last_idat_crc] ^= 0xFF;
        assert!(decode_png(&bad_crc, 1024).unwrap_err().contains("CRC"));

        // Unknown filter byte (filter = 5)
        let bad_filter = build_png(1, 1, 8, 6, 0, &[], &[5, 1, 2, 3, 4], 0);
        assert!(
            decode_png(&bad_filter, 1024)
                .unwrap_err()
                .contains("filter")
        );

        // Decompression bomb / oversized payload relative to IHDR (1x1 RGBA expects 5 bytes, give 500)
        let bomb = build_png(1, 1, 8, 6, 0, &[], &[0u8; 500], 0);
        assert!(decode_png(&bomb, 1024).unwrap_err().contains("exceeds"));

        // Truncated raw data (1x1 RGBA expects 5 bytes, give 2)
        let short = build_png(1, 1, 8, 6, 0, &[], &[0, 1], 0);
        assert!(decode_png(&short, 1024).unwrap_err().contains("mismatch"));

        // Forbidden tRNS on RGBA
        let bad_trns = build_png(1, 1, 8, 6, 0, &[(b"tRNS", &[0, 0])], &[0, 1, 2, 3, 4], 0);
        assert!(decode_png(&bad_trns, 1024).unwrap_err().contains("tRNS"));

        // Indexed without PLTE
        let no_plte = build_png(1, 1, 8, 3, 0, &[], &[0, 0], 0);
        assert!(decode_png(&no_plte, 1024).unwrap_err().contains("PLTE"));

        // Unknown critical chunk
        let crit = build_png(1, 1, 8, 6, 0, &[(b"FOOB", &[1])], &[0, 1, 2, 3, 4], 0);
        assert!(decode_png(&crit, 1024).unwrap_err().contains("critical"));

        // Truncated prefixes of a valid PNG must all return Err without panicking
        let valid = build_png(3, 2, 8, 6, 0, &[], &[0; 26], 0);
        for cut in 0..valid.len() {
            assert!(decode_png(&valid[..cut], 1024).is_err(), "cut={cut}");
        }
    }
}
