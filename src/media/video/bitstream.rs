//! Converts H.264/HEVC from container format to Annex-B.
//!
//! MP4 and Matroska store H.264/HEVC as "length + NAL" (AVCC/HVCC format), with
//! parameter sets (SPS/PPS/VPS) kept separately in avcC/hvcC. Decoders (openh264, VA-API
//! parsers) expect Annex-B: `00 00 00 01` + NAL, with parameter sets in-stream before
//! each keyframe. The avcC/hvcC layouts are the same in both containers, so
//! we parse them here ourselves from raw bytes.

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
}
