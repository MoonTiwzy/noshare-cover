//! Converts H.264/HEVC from container format to Annex-B.
//!
//! MP4 and Matroska store H.264/HEVC as "length + NAL" (AVCC/HVCC format), with
//! parameter sets (SPS/PPS/VPS) kept separately in avcC/hvcC. Decoders (`libavcodec`,
//! Vulkan Video, VA-API) expect Annex-B: `00 00 00 01` + NAL, with parameter sets
//! in-stream before each keyframe. The avcC/hvcC layouts are the same in both
//! containers, so we parse them here ourselves from raw bytes.

const START_CODE: [u8; 4] = [0, 0, 0, 1];

/// Parsed codec config: length field size and parameter sets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NalConfig {
    /// Size of the NAL length prefix in a sample, in bytes (1, 2 or 4).
    pub length_size: usize,
    /// VPS/SPS/PPS in the order they must be fed to the decoder.
    pub parameter_sets: Vec<Vec<u8>>,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn u8(&mut self) -> Option<u8> {
        let v = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_be_bytes([self.u8()?, self.u8()?]))
    }
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.buf.get(self.pos..self.pos.checked_add(n)?)?;
        self.pos += n;
        Some(s)
    }
    fn skip(&mut self, n: usize) -> Option<()> {
        self.bytes(n).map(|_| ())
    }
}

/// `AVCDecoderConfigurationRecord` (ISO/IEC 14496-15, 5.3.3.1).
pub fn parse_avcc(raw: &[u8]) -> Option<NalConfig> {
    let mut r = Reader::new(raw);
    if r.u8()? != 1 {
        return None; // configurationVersion
    }
    r.skip(3)?; // profile, compat, level
    let length_size = usize::from(r.u8()? & 0b11) + 1;
    let mut sets = Vec::new();
    let sps = r.u8()? & 0b1_1111;
    for _ in 0..sps {
        let n = usize::from(r.u16()?);
        sets.push(r.bytes(n)?.to_vec());
    }
    let pps = r.u8()?;
    for _ in 0..pps {
        let n = usize::from(r.u16()?);
        sets.push(r.bytes(n)?.to_vec());
    }
    (length_size != 3).then_some(NalConfig {
        length_size,
        parameter_sets: sets,
    })
}

/// `HEVCDecoderConfigurationRecord` (ISO/IEC 14496-15, 8.3.3.1).
///
/// Filters parameter-set arrays and orders them `VPS(32) -> SPS(33) -> PPS(34)`,
/// dropping trailing/non-parameter-set arrays such as `SUFFIX_SEI(40)`.
pub fn parse_hvcc(raw: &[u8]) -> Option<NalConfig> {
    let mut r = Reader::new(raw);
    if r.u8()? != 1 {
        return None;
    }
    // profile/tier/level etc. up to lengthSizeMinusOne: 20 bytes
    r.skip(20)?;
    let length_size = usize::from(r.u8()? & 0b11) + 1;
    let arrays = r.u8()?;
    let mut vps = Vec::new();
    let mut sps = Vec::new();
    let mut pps = Vec::new();
    for _ in 0..arrays {
        let nal_type = r.u8()? & 0x3f;
        let count = r.u16()?;
        for _ in 0..count {
            let n = usize::from(r.u16()?);
            let nal = r.bytes(n)?;
            if nal.is_empty() {
                continue;
            }
            match nal_type {
                32 => vps.push(nal.to_vec()),
                33 => sps.push(nal.to_vec()),
                34 => pps.push(nal.to_vec()),
                _ => {}
            }
        }
    }
    let mut sets = Vec::with_capacity(vps.len() + sps.len() + pps.len());
    sets.extend(vps);
    sets.extend(sps);
    sets.extend(pps);
    (length_size != 3).then_some(NalConfig {
        length_size,
        parameter_sets: sets,
    })
}

/// "length + NAL" sample → Annex-B. Keyframes get the parameter sets prepended.
/// `None`: the sample is broken (a length runs past the end); drop that frame.
pub fn to_annexb(sample: &[u8], cfg: &NalConfig, keyframe: bool) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    to_annexb_into(sample, cfg, keyframe, &mut out)?;
    Some(out)
}

/// Same as [`to_annexb`], reusing `out`'s allocation.
pub fn to_annexb_into(
    sample: &[u8],
    cfg: &NalConfig,
    keyframe: bool,
    out: &mut Vec<u8>,
) -> Option<()> {
    out.clear();
    out.reserve(sample.len() + 64);
    if keyframe {
        for ps in &cfg.parameter_sets {
            out.extend_from_slice(&START_CODE);
            out.extend_from_slice(ps);
        }
    }
    let mut r = Reader::new(sample);
    while r.pos < sample.len() {
        let len_bytes = r.bytes(cfg.length_size)?;
        let n = len_bytes
            .iter()
            .fold(0usize, |acc, b| (acc << 8) | usize::from(*b));
        if n == 0 {
            continue;
        }
        out.extend_from_slice(&START_CODE);
        out.extend_from_slice(r.bytes(n)?);
    }
    Some(())
}

/// Converts a length-prefixed sample in `buf` to Annex-B without extra allocation.
///
/// For the common 4-byte length prefix on delta frames (when no zero-length NALs appear),
/// overwrites each length field with `00 00 00 01` in place. Otherwise writes into
/// `scratch` (reusing its capacity) and swaps it into `buf`.
pub fn to_annexb_in_place(
    buf: &mut Vec<u8>,
    cfg: &NalConfig,
    keyframe: bool,
    scratch: &mut Vec<u8>,
) -> Option<()> {
    if (!keyframe || cfg.parameter_sets.is_empty()) && cfg.length_size == 4 {
        // Validate every NAL length before mutating `buf` in place.
        let mut pos = 0;
        let mut has_zero = false;
        while pos < buf.len() {
            let hdr = buf.get(pos..pos.checked_add(4)?)?;
            let n = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
            pos += 4;
            if n == 0 {
                has_zero = true;
                continue;
            }
            pos = pos.checked_add(n)?;
            if pos > buf.len() {
                return None;
            }
        }
        if !has_zero {
            let mut pos = 0;
            while pos < buf.len() {
                let n = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                    as usize;
                buf[pos..pos + 4].copy_from_slice(&START_CODE);
                pos += 4 + n;
            }
            return Some(());
        }
    }
    to_annexb_into(buf, cfg, keyframe, scratch)?;
    std::mem::swap(buf, scratch);
    Some(())
}

/// Parses the next AV1 OBU at `pos`, returning `(obu_type, payload, next_pos)`.
fn av1_next_obu(buf: &[u8], pos: usize) -> Option<(u8, &[u8], usize)> {
    let hdr = *buf.get(pos)?;
    if hdr & 0x80 != 0 {
        return None; // obu_forbidden_bit must be 0
    }
    let obu_type = (hdr >> 3) & 0x0f;
    let has_ext = (hdr & 0x04) != 0;
    let has_size = (hdr & 0x02) != 0;
    let mut cur = pos + 1 + usize::from(has_ext);
    if cur > buf.len() {
        return None;
    }
    if has_size {
        let mut size = 0u64;
        let mut ended = false;
        for i in 0..8 {
            let b = *buf.get(cur)?;
            cur += 1;
            size |= u64::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                ended = true;
                break;
            }
        }
        if !ended || size > u64::from(u32::MAX) {
            return None;
        }
        let end = cur.checked_add(size as usize)?;
        if end > buf.len() {
            return None;
        }
        Some((obu_type, &buf[cur..end], end))
    } else {
        Some((obu_type, &buf[cur..], buf.len()))
    }
}

/// Extracts `configOBUs` from an `AV1CodecConfigurationRecord` (`av1C` in MP4 or
/// `CodecPrivate` for `V_AV1` in Matroska) when it contains an `OBU_SEQUENCE_HEADER`.
pub fn parse_av1c_config_obus(raw: &[u8]) -> Option<Vec<u8>> {
    if raw.len() <= 4 || raw[0] != 0x81 {
        return None;
    }
    let config_obus = &raw[4..];
    av1_has_sequence_header(config_obus).then(|| config_obus.to_vec())
}

/// Whether an AV1 temporal unit contains an `OBU_SEQUENCE_HEADER` (OBU type 1).
pub fn av1_has_sequence_header(tu: &[u8]) -> bool {
    let mut pos = 0;
    while pos < tu.len() {
        let Some((obu_type, _, next)) = av1_next_obu(tu, pos) else {
            return false;
        };
        if obu_type == 1 {
            return true;
        }
        if next <= pos {
            return false;
        }
        pos = next;
    }
    false
}

/// Prepends `config_obus` to an AV1 keyframe packet when it does not already carry an
/// `OBU_SEQUENCE_HEADER`, keeping any leading `OBU_TEMPORAL_DELIMITER` first.
pub fn av1_prepend_config_obus(buf: &mut Vec<u8>, config_obus: &[u8], scratch: &mut Vec<u8>) {
    if config_obus.is_empty() || av1_has_sequence_header(buf) {
        return;
    }
    let insert_at = match av1_next_obu(buf, 0) {
        Some((2, _, next)) => next, // OBU_TEMPORAL_DELIMITER stays first
        _ => 0,
    };
    scratch.clear();
    scratch.reserve(buf.len() + config_obus.len());
    scratch.extend_from_slice(&buf[..insert_at]);
    scratch.extend_from_slice(config_obus);
    scratch.extend_from_slice(&buf[insert_at..]);
    std::mem::swap(buf, scratch);
}

/// Sniffs whether an AV1 temporal unit begins a keyframe (`KEY_FRAME` with
/// `show_existing_frame == 0`, or a `reduced_still_picture_header` frame).
pub fn av1_is_keyframe(tu: &[u8]) -> bool {
    let mut pos = 0;
    let mut reduced_still = false;
    while pos < tu.len() {
        let Some((obu_type, payload, next)) = av1_next_obu(tu, pos) else {
            return false;
        };
        match obu_type {
            1 => {
                // OBU_SEQUENCE_HEADER: seq_profile(3), still_picture(1), reduced_still_picture_header(1)
                if let Some(&b0) = payload.first()
                    && (b0 & 0x08) != 0
                {
                    reduced_still = true;
                }
            }
            3 | 6 => {
                // OBU_FRAME_HEADER / OBU_FRAME
                if reduced_still {
                    return true;
                }
                if let Some(&b0) = payload.first() {
                    let show_existing = (b0 & 0x80) != 0;
                    let frame_type = (b0 >> 5) & 0b11;
                    if !show_existing && frame_type == 0 {
                        return true;
                    }
                }
            }
            _ => {}
        }
        if next <= pos {
            return false;
        }
        pos = next;
    }
    false
}

/// Sniffs whether a length-prefixed AVCC sample contains an H.264 IDR slice (NAL type 5).
pub fn avcc_is_keyframe(sample: &[u8], length_size: usize) -> bool {
    let mut r = Reader::new(sample);
    while r.pos < sample.len() {
        let Some(len_bytes) = r.bytes(length_size) else {
            return false;
        };
        let n = len_bytes
            .iter()
            .fold(0usize, |acc, b| (acc << 8) | usize::from(*b));
        let Some(nal) = r.bytes(n) else {
            return false;
        };
        if let Some(&b0) = nal.first()
            && (b0 & 0x1f) == 5
        {
            return true;
        }
    }
    false
}

/// Sniffs whether a length-prefixed HVCC sample contains an HEVC IRAP picture
/// (`BLA_W_LP(16)..=CRA_NUT(21)`).
pub fn hvcc_is_keyframe(sample: &[u8], length_size: usize) -> bool {
    let mut r = Reader::new(sample);
    while r.pos < sample.len() {
        let Some(len_bytes) = r.bytes(length_size) else {
            return false;
        };
        let n = len_bytes
            .iter()
            .fold(0usize, |acc, b| (acc << 8) | usize::from(*b));
        let Some(nal) = r.bytes(n) else {
            return false;
        };
        if let Some(&b0) = nal.first()
            && (16..=21).contains(&((b0 >> 1) & 0x3f))
        {
            return true;
        }
    }
    false
}

/// Sniffs whether a raw VP9 frame (or superframe) begins with a keyframe.
pub fn vp9_is_keyframe(sample: &[u8]) -> bool {
    let Some(&b0) = sample.first() else {
        return false;
    };
    if (b0 >> 6) != 0b10 {
        return false; // frame_marker must be 2
    }
    let profile = (((b0 >> 4) & 1) << 1) | ((b0 >> 5) & 1);
    let (show_existing, frame_type) = if profile == 3 {
        ((b0 & 0x04) != 0, (b0 >> 1) & 1)
    } else {
        ((b0 & 0x08) != 0, (b0 >> 2) & 1)
    };
    !show_existing && frame_type == 0
}

/// Sniffs whether a raw VP8 frame is a keyframe (RFC 6386, bit 0 == 0).
pub fn vp8_is_keyframe(sample: &[u8]) -> bool {
    sample.first().is_some_and(|b0| (b0 & 1) == 0)
}

/// Compact summary extracted from an H.264 SPS NAL unit (ISO/IEC 14496-10, 7.3.2.1.1)
/// for fast `< 1 ms` optimization pre-checks without spawning `ffprobe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264SpsSummary {
    pub profile_idc: u8,
    pub chroma_format_idc: u8,
    pub bit_depth: u8,
    pub max_num_ref_frames: u8,
    pub max_num_reorder_frames: Option<u8>,
    pub max_dec_frame_buffering: Option<u8>,
}

struct BitReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }

    fn bit(&mut self) -> Option<bool> {
        let byte = *self.buf.get(self.bit_pos >> 3)?;
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Some(((byte >> shift) & 1) != 0)
    }

    fn bits(&mut self, n: usize) -> Option<u32> {
        if n > 32 {
            return None;
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.bit()?);
        }
        Some(v)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        let next = self.bit_pos.checked_add(n)?;
        if next > self.buf.len().saturating_mul(8) {
            return None;
        }
        self.bit_pos = next;
        Some(())
    }

    fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0usize;
        while !self.bit()? {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        if zeros == 0 {
            return Some(0);
        }
        let suffix = self.bits(zeros)?;
        (1u32.checked_shl(zeros as u32)? - 1).checked_add(suffix)
    }

    fn se(&mut self) -> Option<i32> {
        let code = u64::from(self.ue()?);
        let mag = code.div_ceil(2) as i64;
        let val = if code & 1 == 1 { mag } else { -mag };
        i32::try_from(val).ok()
    }
}

fn unescape_rbsp(nal: &[u8]) -> Vec<u8> {
    let cap = nal.len().min(4096);
    let mut out = Vec::with_capacity(cap);
    let mut zeros = 0u8;
    for &b in &nal[..cap] {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        out.push(b);
        zeros = if b == 0 { zeros.saturating_add(1) } else { 0 };
    }
    out
}

fn skip_scaling_list(r: &mut BitReader<'_>, size: usize) -> Option<()> {
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    for _ in 0..size {
        if next_scale != 0 {
            let delta = r.se()?;
            if !(-128..=127).contains(&delta) {
                return None;
            }
            next_scale = (i64::from(last_scale) + i64::from(delta) + 256).rem_euclid(256) as i32;
        }
        if next_scale != 0 {
            last_scale = next_scale;
        }
    }
    Some(())
}

fn skip_hrd_parameters(r: &mut BitReader<'_>) -> Option<()> {
    let cpb_cnt_minus1 = r.ue()?;
    if cpb_cnt_minus1 > 31 {
        return None;
    }
    r.skip(8)?; // bit_rate_scale(4) + cpb_size_scale(4)
    for _ in 0..=cpb_cnt_minus1 {
        r.ue()?; // bit_rate_value_minus1
        r.ue()?; // cpb_size_value_minus1
        r.bit()?; // cbr_flag
    }
    r.skip(20) // initial_cpb(5) + cpb_removal(5) + dpb_output(5) + time_offset(5)
}

/// Parses key fields from a single raw H.264 SPS NAL unit (without Annex-B start code).
pub fn parse_h264_sps_summary(sps_nal: &[u8]) -> Option<H264SpsSummary> {
    if sps_nal.len() < 4 || (sps_nal[0] & 0x1f) != 7 {
        return None;
    }
    let rbsp = unescape_rbsp(&sps_nal[1..]);
    let mut r = BitReader::new(&rbsp);
    let profile_idc = r.bits(8)? as u8;
    let _constraint_flags = r.bits(8)?;
    let _level_idc = r.bits(8)?;
    let _sps_id = r.ue()?;

    let mut chroma_format_idc = 1u8;
    let mut bit_depth_luma = 8u8;
    let mut bit_depth_chroma = 8u8;
    if matches!(
        profile_idc,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        let cf = r.ue()?;
        if cf > 3 {
            return None;
        }
        chroma_format_idc = cf as u8;
        if chroma_format_idc == 3 {
            let _separate_colour_plane = r.bit()?;
        }
        let bdl = r.ue()?;
        let bdc = r.ue()?;
        if bdl > 8 || bdc > 8 {
            return None;
        }
        bit_depth_luma = 8 + bdl as u8;
        bit_depth_chroma = 8 + bdc as u8;
        let _qpprime = r.bit()?;
        if r.bit()? {
            let lists = if chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..lists {
                if r.bit()? {
                    skip_scaling_list(&mut r, if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }

    let _log2_max_frame_num = r.ue()?;
    let poc_type = r.ue()?;
    match poc_type {
        0 => {
            r.ue()?;
        }
        1 => {
            r.bit()?;
            r.se()?;
            r.se()?;
            let n = r.ue()?;
            if n > 255 {
                return None;
            }
            for _ in 0..n {
                r.se()?;
            }
        }
        2 => {}
        _ => return None,
    }

    let max_num_ref_frames = r.ue()?.min(255) as u8;
    let mut max_num_reorder_frames = (profile_idc == 66 || poc_type == 2).then_some(0);
    let mut max_dec_frame_buffering = None;

    // Parse remaining SPS + VUI best-effort so truncated VUI still returns core profile/refs.
    let vui_result = (|| -> Option<(Option<u8>, Option<u8>)> {
        r.bit()?; // gaps_in_frame_num_value_allowed_flag
        r.ue()?; // pic_width_in_mbs_minus1
        r.ue()?; // pic_height_in_map_units_minus1
        if !r.bit()? {
            r.bit()?; // mb_adaptive_frame_field_flag
        }
        r.bit()?; // direct_8x8_inference_flag
        if r.bit()? {
            r.ue()?;
            r.ue()?;
            r.ue()?;
            r.ue()?;
        }
        if !r.bit()? {
            return Some((max_num_reorder_frames, None));
        }
        // vui_parameters()
        if r.bit()? && r.bits(8)? == 255 {
            r.skip(32)?; // sar_width(16) + sar_height(16)
        }
        if r.bit()? {
            r.bit()?; // overscan_appropriate_flag
        }
        if r.bit()? {
            r.skip(4)?; // video_format(3) + video_full_range_flag(1)
            if r.bit()? {
                r.skip(24)?; // primaries(8) + transfer(8) + matrix(8)
            }
        }
        if r.bit()? {
            r.ue()?;
            r.ue()?;
        }
        if r.bit()? {
            r.skip(65)?; // num_units_in_tick(32) + time_scale(32) + fixed_frame_rate(1)
        }
        let nal_hrd = r.bit()?;
        if nal_hrd {
            skip_hrd_parameters(&mut r)?;
        }
        let vcl_hrd = r.bit()?;
        if vcl_hrd {
            skip_hrd_parameters(&mut r)?;
        }
        if nal_hrd || vcl_hrd {
            r.bit()?; // low_delay_hrd_flag
        }
        r.bit()?; // pic_struct_present_flag
        if r.bit()? {
            // bitstream_restriction_flag
            r.bit()?; // motion_vectors_over_pic_boundaries_flag
            r.ue()?; // max_bytes_per_pic_denom
            r.ue()?; // max_bits_per_mb_denom
            r.ue()?; // log2_max_mv_length_horizontal
            r.ue()?; // log2_max_mv_length_vertical
            let reorder = r.ue()?.min(255) as u8;
            let dpb = r.ue()?.min(255) as u8;
            return Some((Some(reorder), Some(dpb)));
        }
        Some((max_num_reorder_frames, None))
    })();
    if let Some((reorder, dpb)) = vui_result {
        max_num_reorder_frames = reorder;
        max_dec_frame_buffering = dpb;
    }

    Some(H264SpsSummary {
        profile_idc,
        chroma_format_idc,
        bit_depth: bit_depth_luma.max(bit_depth_chroma),
        max_num_ref_frames,
        max_num_reorder_frames,
        max_dec_frame_buffering,
    })
}

/// Extracts `(bit_depth, chroma_420)` from an `HEVCDecoderConfigurationRecord` (`hvcC`).
pub fn hvcc_bit_depth_and_chroma(raw: &[u8]) -> Option<(u8, bool)> {
    if raw.len() < 19 || raw[0] != 1 {
        return None;
    }
    let chroma_format_idc = raw[16] & 0x03;
    let luma_depth = 8 + (raw[17] & 0x07);
    let chroma_depth = 8 + (raw[18] & 0x07);
    Some((luma_depth.max(chroma_depth), chroma_format_idc == 1))
}

/// Extracts `(bit_depth, chroma_420)` from an `AV1CodecConfigurationRecord` (`av1C`).
pub fn av1c_bit_depth_and_chroma(raw: &[u8]) -> Option<(u8, bool)> {
    if raw.len() < 4 || raw[0] != 0x81 {
        return None;
    }
    let seq_profile = raw[1] >> 5;
    let high_bitdepth = (raw[2] & 0x40) != 0;
    let twelve_bit = (raw[2] & 0x20) != 0;
    let monochrome = (raw[2] & 0x10) != 0;
    let sub_x = (raw[2] & 0x08) != 0;
    let sub_y = (raw[2] & 0x04) != 0;
    let bit_depth = if twelve_bit {
        12
    } else if high_bitdepth {
        10
    } else {
        8
    };
    let chroma_420 = !monochrome && sub_x && sub_y && seq_profile == 0;
    Some((bit_depth, chroma_420))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn avcc(sps: &[u8], pps: &[u8], len_minus_one: u8) -> Vec<u8> {
        let mut v = vec![1, 0x64, 0, 0x1f, 0xfc | len_minus_one, 0xe1];
        v.extend((sps.len() as u16).to_be_bytes());
        v.extend(sps);
        v.push(1);
        v.extend((pps.len() as u16).to_be_bytes());
        v.extend(pps);
        v
    }

    #[test]
    fn avcc_roundtrip_to_annexb() {
        let cfg = parse_avcc(&avcc(&[0x67, 1, 2], &[0x68, 3], 3)).unwrap();
        assert_eq!(cfg.length_size, 4);
        assert_eq!(cfg.parameter_sets, vec![vec![0x67, 1, 2], vec![0x68, 3]]);

        // two NALs in one sample
        let sample = [0, 0, 0, 2, 0x65, 9, 0, 0, 0, 1, 0x06];
        let key = to_annexb(&sample, &cfg, true).unwrap();
        assert_eq!(
            key,
            [
                0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 9, 0, 0, 0, 1, 0x06
            ]
        );
        let delta = to_annexb(&sample, &cfg, false).unwrap();
        assert_eq!(delta, [0, 0, 0, 1, 0x65, 9, 0, 0, 0, 1, 0x06]);
    }

    #[test]
    fn short_length_fields() {
        let cfg = parse_avcc(&avcc(&[0x67], &[0x68], 1)).unwrap();
        assert_eq!(cfg.length_size, 2);
        assert_eq!(
            to_annexb(&[0, 1, 0x41], &cfg, false).unwrap(),
            [0, 0, 0, 1, 0x41]
        );
    }

    #[test]
    fn truncated_is_none_not_panic() {
        let cfg = NalConfig {
            length_size: 4,
            parameter_sets: vec![],
        };
        assert!(to_annexb(&[0, 0, 0, 9, 1, 2], &cfg, false).is_none());
        assert!(parse_avcc(&[1, 2]).is_none());
        assert!(
            parse_avcc(&[2, 0, 0, 0, 0xff, 0]).is_none(),
            "wrong version"
        );
        assert!(parse_hvcc(&[1; 10]).is_none());
    }

    #[test]
    fn hvcc_arrays() {
        let mut v = vec![1u8];
        v.extend([0u8; 20]);
        v.push(0xf3); // lengthSizeMinusOne = 3
        v.push(2); // two arrays
        for (ty, nal) in [(32u8, vec![0x40, 1]), (33, vec![0x42, 2, 3])] {
            v.push(0x80 | ty);
            v.extend(1u16.to_be_bytes());
            v.extend((nal.len() as u16).to_be_bytes());
            v.extend(&nal);
        }
        let cfg = parse_hvcc(&v).unwrap();
        assert_eq!(cfg.length_size, 4);
        assert_eq!(cfg.parameter_sets, vec![vec![0x40, 1], vec![0x42, 2, 3]]);
    }

    #[test]
    fn in_place_matches_to_annexb() {
        let cfg4 = parse_avcc(&avcc(&[0x67, 1, 2], &[0x68, 3], 3)).unwrap();
        let cfg2 = parse_avcc(&avcc(&[0x67], &[0x68], 1)).unwrap();
        let mut scratch = Vec::new();

        // 4-byte delta frame: converted in place without reallocating `buf`
        let sample = [0, 0, 0, 2, 0x41, 9, 0, 0, 0, 1, 0x06];
        let mut buf = sample.to_vec();
        let ptr = buf.as_ptr();
        to_annexb_in_place(&mut buf, &cfg4, false, &mut scratch).unwrap();
        assert_eq!(buf.as_ptr(), ptr, "delta 4-byte NAL must stay in place");
        assert_eq!(buf, to_annexb(&sample, &cfg4, false).unwrap());

        // keyframe prepends SPS/PPS via scratch
        let mut buf = sample.to_vec();
        to_annexb_in_place(&mut buf, &cfg4, true, &mut scratch).unwrap();
        assert_eq!(buf, to_annexb(&sample, &cfg4, true).unwrap());

        // empty NAL (length 0) falls back cleanly and strips it
        let with_zero = [0, 0, 0, 0, 0, 0, 0, 2, 0x41, 9];
        let mut buf = with_zero.to_vec();
        to_annexb_in_place(&mut buf, &cfg4, false, &mut scratch).unwrap();
        assert_eq!(buf, to_annexb(&with_zero, &cfg4, false).unwrap());

        // 2-byte length prefix
        let short = [0, 2, 0x41, 7];
        let mut buf = short.to_vec();
        to_annexb_in_place(&mut buf, &cfg2, false, &mut scratch).unwrap();
        assert_eq!(buf, to_annexb(&short, &cfg2, false).unwrap());

        // truncated fails without panicking
        let mut bad = vec![0, 0, 0, 9, 1, 2];
        assert!(to_annexb_in_place(&mut bad, &cfg4, false, &mut scratch).is_none());
    }

    #[test]
    fn hvcc_sorts_parameter_sets_and_drops_suffix_sei() {
        let mut v = vec![1u8];
        v.extend([0u8; 20]);
        v.push(0xf3); // lengthSizeMinusOne = 3
        v.push(5); // SUFFIX_SEI, PPS, SPS, PREFIX_SEI, VPS (deliberately scrambled)
        for (ty, nal) in [
            (40u8, vec![0x50, 0x01, 0xaa]), // SUFFIX_SEI -> dropped
            (34, vec![0x44, 0x01, 0x03]),   // PPS
            (33, vec![0x42, 0x01, 0x02]),   // SPS
            (39, vec![0x4e, 0x01, 0xbb]),   // PREFIX_SEI -> dropped
            (32, vec![0x40, 0x01, 0x01]),   // VPS
        ] {
            v.push(0x80 | ty);
            v.extend(1u16.to_be_bytes());
            v.extend((nal.len() as u16).to_be_bytes());
            v.extend(&nal);
        }
        let cfg = parse_hvcc(&v).unwrap();
        assert_eq!(cfg.length_size, 4);
        assert_eq!(
            cfg.parameter_sets,
            vec![
                vec![0x40, 0x01, 0x01], // VPS(32)
                vec![0x42, 0x01, 0x02], // SPS(33)
                vec![0x44, 0x01, 0x03], // PPS(34)
            ]
        );
    }

    #[test]
    fn av1c_config_obus_and_prepend() {
        // OBU_SEQUENCE_HEADER (type 1, has_size=1): 0x0a, len=3, payload
        let seq = [0x0a, 0x03, 0x00, 0x00, 0x00];
        let mut av1c = vec![0x81, 0x04, 0x0c, 0x00];
        av1c.extend_from_slice(&seq);
        let config_obus = parse_av1c_config_obus(&av1c).unwrap();
        assert_eq!(config_obus, seq);
        assert!(parse_av1c_config_obus(&[0x81, 0x04, 0x0c, 0x00]).is_none());
        assert!(parse_av1c_config_obus(&[0x01, 0x04, 0x0c, 0x00, 0x0a, 0x01, 0x00]).is_none());

        // OBU_FRAME (type 6, has_size=1): 0x32, len=2, payload (KEY_FRAME: b0=0x00)
        let frame = [0x32, 0x02, 0x00, 0x55];
        let mut scratch = Vec::new();

        // Missing SEQ -> prepended
        let mut pkt = frame.to_vec();
        av1_prepend_config_obus(&mut pkt, &config_obus, &mut scratch);
        assert_eq!(pkt, [seq.as_slice(), frame.as_slice()].concat());

        // Already has SEQ -> untouched
        let expected = pkt.clone();
        av1_prepend_config_obus(&mut pkt, &config_obus, &mut scratch);
        assert_eq!(pkt, expected);

        // Leading OBU_TEMPORAL_DELIMITER (type 2, has_size=1, size=0: 0x12 0x00) stays first
        let td = [0x12, 0x00];
        let mut td_pkt = [td.as_slice(), frame.as_slice()].concat();
        av1_prepend_config_obus(&mut td_pkt, &config_obus, &mut scratch);
        assert_eq!(
            td_pkt,
            [td.as_slice(), seq.as_slice(), frame.as_slice()].concat()
        );
    }

    #[test]
    fn keyframe_sniffers() {
        // H.264 AVCC: AUD(9) + IDR(5) vs non-IDR(1)
        assert!(avcc_is_keyframe(
            &[0, 0, 0, 1, 0x09, 0, 0, 0, 2, 0x65, 1],
            4
        ));
        assert!(!avcc_is_keyframe(&[0, 0, 0, 2, 0x41, 1], 4));

        // HEVC HVCC: IDR_W_RADL(19: 0x26), CRA_NUT(21: 0x2a) vs TRAIL_R(1: 0x02)
        assert!(hvcc_is_keyframe(&[0, 0, 0, 2, 0x26, 0x01], 4));
        assert!(hvcc_is_keyframe(&[0, 0, 0, 2, 0x2a, 0x01], 4));
        assert!(!hvcc_is_keyframe(&[0, 0, 0, 2, 0x02, 0x01], 4));

        // AV1: KEY_FRAME (0x00), INTER_FRAME (0x20), show_existing_frame (0x80)
        assert!(av1_is_keyframe(&[0x32, 0x02, 0x00, 0x11]));
        assert!(!av1_is_keyframe(&[0x32, 0x02, 0x20, 0x11]));
        assert!(!av1_is_keyframe(&[0x1a, 0x01, 0x80]));
        // AV1 reduced_still_picture_header (bit 3 of SEQ payload byte 0)
        assert!(av1_is_keyframe(&[0x0a, 0x02, 0x18, 0x00, 0x32, 0x01, 0xff]));

        // VP9: P0 keyframe (0x82: marker=2, p=0, show_ex=0, type=0) vs inter (0x86) vs show_ex (0x8a)
        assert!(vp9_is_keyframe(&[0x82]));
        assert!(!vp9_is_keyframe(&[0x86]));
        assert!(!vp9_is_keyframe(&[0x8a]));
        // VP9 Profile 3: marker=2(10), low=1, high=1, res=0, show_ex=0, type=0 -> 0xb0
        assert!(vp9_is_keyframe(&[0xb0]));
        assert!(!vp9_is_keyframe(&[0xb2])); // type=1 inter

        // VP8: bit 0 == 0 is keyframe
        assert!(vp8_is_keyframe(&[0x10]));
        assert!(!vp8_is_keyframe(&[0x11]));
    }

    #[test]
    fn h264_sps_summary_parses_high_refs_and_high10_and_444() {
        // Real x264 High 8-bit 4:2:0 refs=1, bf=0, dpb=1 SPS (640x360) encoded with
        // minimal VUI restriction. Build synthetic bitstreams directly so tests are
        // hermetic and verify every branch (profile, chroma, bit_depth, refs, VUI).
        struct BitWriter {
            bytes: Vec<u8>,
            cur: u8,
            bits: u8,
        }
        impl BitWriter {
            fn new() -> Self {
                Self {
                    bytes: Vec::new(),
                    cur: 0,
                    bits: 0,
                }
            }
            fn bit(&mut self, v: bool) {
                self.cur = (self.cur << 1) | u8::from(v);
                self.bits += 1;
                if self.bits == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
            fn u(&mut self, n: usize, val: u32) {
                for i in (0..n).rev() {
                    self.bit(((val >> i) & 1) != 0);
                }
            }
            fn ue(&mut self, val: u32) {
                let code = val + 1;
                let leading = 31 - code.leading_zeros();
                for _ in 0..leading {
                    self.bit(false);
                }
                self.u((leading + 1) as usize, code);
            }
            fn finish(mut self) -> Vec<u8> {
                self.bit(true); // rbsp_stop_one_bit
                while self.bits != 0 {
                    self.bit(false);
                }
                let mut nal = vec![0x67u8];
                // Insert emulation-prevention 0x03 where needed to exercise unescape_rbsp.
                let mut zeros = 0u8;
                for b in self.bytes {
                    if zeros >= 2 && b <= 3 {
                        nal.push(3);
                        zeros = 0;
                    }
                    nal.push(b);
                    zeros = if b == 0 { zeros.saturating_add(1) } else { 0 };
                }
                nal
            }
        }

        let make_sps =
            |profile: u8, chroma: u8, bd_minus8: u32, refs: u32, reord: u32, dpb: u32| {
                let mut w = BitWriter::new();
                w.u(8, u32::from(profile));
                w.u(8, 0);
                w.u(8, 40);
                w.ue(0); // sps_id
                if matches!(profile, 100 | 110 | 122 | 244) {
                    w.ue(u32::from(chroma));
                    if chroma == 3 {
                        w.bit(false);
                    }
                    w.ue(bd_minus8);
                    w.ue(bd_minus8);
                    w.bit(false); // qpprime
                    w.bit(false); // scaling_matrix
                }
                w.ue(0); // log2_max_frame_num_minus4
                w.ue(0); // poc_type = 0
                w.ue(2); // log2_max_pic_order_cnt_lsb_minus4
                w.ue(refs);
                w.bit(false); // gaps
                w.ue(119); // 1920
                w.ue(67); // 1088
                w.bit(true); // frame_mbs_only
                w.bit(true); // direct_8x8
                w.bit(false); // cropping
                w.bit(true); // vui_parameters_present
                w.bit(false); // aspect_ratio
                w.bit(false); // overscan
                w.bit(false); // video_signal
                w.bit(false); // chroma_loc
                w.bit(false); // timing
                w.bit(false); // nal_hrd
                w.bit(false); // vcl_hrd
                w.bit(false); // pic_struct
                w.bit(true); // bitstream_restriction
                w.bit(true); // motion_vectors
                w.ue(0);
                w.ue(0);
                w.ue(11);
                w.ue(11);
                w.ue(reord);
                w.ue(dpb);
                w.finish()
            };

        let opt = parse_h264_sps_summary(&make_sps(100, 1, 0, 1, 0, 1)).unwrap();
        assert_eq!(
            opt,
            H264SpsSummary {
                profile_idc: 100,
                chroma_format_idc: 1,
                bit_depth: 8,
                max_num_ref_frames: 1,
                max_num_reorder_frames: Some(0),
                max_dec_frame_buffering: Some(1),
            }
        );

        let high10 = parse_h264_sps_summary(&make_sps(110, 1, 2, 4, 2, 4)).unwrap();
        assert_eq!(high10.profile_idc, 110);
        assert_eq!(high10.bit_depth, 10);
        assert_eq!(high10.chroma_format_idc, 1);
        assert_eq!(high10.max_num_ref_frames, 4);
        assert_eq!(high10.max_num_reorder_frames, Some(2));
        assert_eq!(high10.max_dec_frame_buffering, Some(4));

        let yuv444 = parse_h264_sps_summary(&make_sps(244, 3, 0, 5, 2, 5)).unwrap();
        assert_eq!(yuv444.profile_idc, 244);
        assert_eq!(yuv444.chroma_format_idc, 3);
        assert_eq!(yuv444.bit_depth, 8);
        assert_eq!(yuv444.max_num_ref_frames, 5);

        // Non-SPS or truncated returns None cleanly without panicking.
        assert_eq!(parse_h264_sps_summary(&[0x68, 0, 0, 0]), None);
        assert_eq!(parse_h264_sps_summary(&[0x67, 100]), None);
    }

    #[test]
    fn hvcc_and_av1c_bit_depth_and_chroma_parse_correctly() {
        let mut hvcc10 = vec![0u8; 23];
        hvcc10[0] = 1;
        hvcc10[16] = 0xfc | 1; // 4:2:0
        hvcc10[17] = 0xf8 | 2; // 10-bit luma
        hvcc10[18] = 0xf8 | 2; // 10-bit chroma
        assert_eq!(hvcc_bit_depth_and_chroma(&hvcc10), Some((10, true)));

        let mut hvcc444 = hvcc10;
        hvcc444[16] = 0xfc | 3; // 4:4:4
        hvcc444[17] = 0xf8; // 8-bit
        hvcc444[18] = 0xf8;
        assert_eq!(hvcc_bit_depth_and_chroma(&hvcc444), Some((8, false)));

        // av1C: Main 8-bit 4:2:0 vs Main 10-bit 4:2:0 vs High 8-bit 4:4:4
        assert_eq!(
            av1c_bit_depth_and_chroma(&[0x81, 0x04, 0x0c, 0x00]),
            Some((8, true))
        );
        assert_eq!(
            av1c_bit_depth_and_chroma(&[0x81, 0x04, 0x4c, 0x00]),
            Some((10, true))
        );
        assert_eq!(
            av1c_bit_depth_and_chroma(&[0x81, 0x24, 0x00, 0x00]),
            Some((8, false))
        );
    }
}
