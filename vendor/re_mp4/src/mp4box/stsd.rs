use crate::byteorder::{BigEndian, ReadBytesExt};
use std::io::{Read, Seek};

use crate::mp4box::{
    box_start, read_box_header_ext, skip_bytes_to, Av01Box, Avc1Box, BoxHeader, BoxType, Error,
    FourCC, HevcBox, ReadBox, Result, TrackKind, Vp08Box, Vp09Box,
};

/// Codec dependent contents of the stsd box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StsdBoxContent {
    /// AV1 video codec
    Av01(Av01Box),
    /// AVC video codec (h.264), out-of-band parameter sets
    Avc1(Avc1Box),
    /// AVC video codec (h.264), in-band and/or out-of-band parameter sets
    Avc3(Avc1Box),
    /// HVC1 video codec (h.265)
    Hvc1(HevcBox),
    /// HEV1 video codec (h.265)
    Hev1(HevcBox),
    /// VP8 video codec
    Vp08(Vp08Box),
    /// VP9 video codec
    Vp09(Vp09Box),
    /// Unrecognized codecs
    Unknown(FourCC),
}

impl Default for StsdBoxContent {
    fn default() -> Self {
        Self::Unknown(FourCC::default())
    }
}

#[cfg(test)]
impl StsdBoxContent {
    pub fn codec_string(&self) -> Option<String> {
        Some(match self {
            Self::Av01(Av01Box { av1c, .. }) => {
                let profile = av1c.profile;
                let level = av1c.level;
                let tier = if av1c.tier == 0 { "M" } else { "H" };
                let bit_depth = av1c.bit_depth;
                format!("av01.{profile}.{level:02}{tier}.{bit_depth:02}")
            }
            Self::Avc1(Avc1Box { avcc, .. }) => {
                format!(
                    "avc1.{:02X}{:02X}{:02X}",
                    avcc.avc_profile_indication,
                    avcc.profile_compatibility,
                    avcc.avc_level_indication
                )
            }
            Self::Avc3(Avc1Box { avcc, .. }) => {
                format!(
                    "avc3.{:02X}{:02X}{:02X}",
                    avcc.avc_profile_indication,
                    avcc.profile_compatibility,
                    avcc.avc_level_indication
                )
            }
            Self::Hvc1(HevcBox { hvcc, .. }) => format!("hvc1{}", hevc_codec_details(hvcc)),
            Self::Hev1(HevcBox { hvcc, .. }) => format!("hev1{}", hevc_codec_details(hvcc)),
            Self::Vp08(Vp08Box { vpcc, .. }) => {
                format!("vp08.{:02}.{:02}.{:02}", vpcc.profile, vpcc.level, vpcc.bit_depth)
            }
            Self::Vp09(Vp09Box { vpcc, .. }) => {
                format!("vp09.{:02}.{:02}.{:02}", vpcc.profile, vpcc.level, vpcc.bit_depth)
            }
            Self::Unknown(_) => return None,
        })
    }
}

#[cfg(test)]
fn hevc_codec_details(hvcc: &crate::hevc::HevcDecoderConfigurationRecord) -> String {
    use std::fmt::Write as _;

    let mut codec = String::new();
    match hvcc.general_profile_space {
        1 => codec.push_str(".A"),
        2 => codec.push_str(".B"),
        3 => codec.push_str(".C"),
        _ => {}
    }
    write!(&mut codec, ".{}", hvcc.general_profile_idc).ok();

    let mut val = hvcc.general_profile_compatibility_flags;
    let mut reversed = 0;
    for i in 0..32 {
        reversed |= val & 1;
        if i == 31 {
            break;
        }
        reversed <<= 1;
        val >>= 1;
    }
    write!(&mut codec, ".{reversed:X}").ok();

    if hvcc.general_tier_flag {
        codec.push_str(".H");
    } else {
        codec.push_str(".L");
    }
    write!(&mut codec, "{}", hvcc.general_level_idc).ok();

    let mut constraint = [0u8; 6];
    constraint.copy_from_slice(&hvcc.general_constraint_indicator_flag.to_be_bytes()[2..]);
    let mut has_byte = false;
    let mut i = 5isize;
    while 0 <= i {
        let v = constraint[i as usize];
        if v > 0 || has_byte {
            write!(&mut codec, ".{v:00X}").ok();
            has_byte = true;
        }
        i -= 1;
    }

    codec
}

/// Information about the video codec.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StsdBox {
    pub version: u8,
    pub flags: u32,
    pub contents: StsdBoxContent,
}

impl StsdBox {
    pub fn kind(&self) -> Option<TrackKind> {
        match &self.contents {
            StsdBoxContent::Av01(_)
            | StsdBoxContent::Avc1(_)
            | StsdBoxContent::Avc3(_)
            | StsdBoxContent::Hev1(_)
            | StsdBoxContent::Hvc1(_)
            | StsdBoxContent::Vp08(_)
            | StsdBoxContent::Vp09(_) => Some(TrackKind::Video),
            StsdBoxContent::Unknown(_) => None,
        }
    }
}

impl<R: Read + Seek> ReadBox<&mut R> for StsdBox {
    fn read_box(reader: &mut R, size: u64) -> Result<Self> {
        let start = box_start(reader)?;

        let (version, flags) = read_box_header_ext(reader)?;

        reader.read_u32::<BigEndian>()?; // entry_count

        let header = BoxHeader::read(reader)?;
        let BoxHeader { name, size: s } = header;
        if s > size {
            return Err(Error::InvalidData(
                "stsd box contains a box with a larger size than it",
            ));
        }

        let contents = match name {
            BoxType::Av01Box => StsdBoxContent::Av01(Av01Box::read_box(reader, s)?),
            BoxType::Avc1Box => StsdBoxContent::Avc1(Avc1Box::read_box(reader, s)?),
            BoxType::Avc3Box => StsdBoxContent::Avc3(Avc1Box::read_box(reader, s)?),
            BoxType::Hvc1Box => StsdBoxContent::Hvc1(HevcBox::read_box(reader, s)?),
            BoxType::Hev1Box => StsdBoxContent::Hev1(HevcBox::read_box(reader, s)?),
            BoxType::Vp08Box => StsdBoxContent::Vp08(Vp08Box::read_box(reader, s)?),
            BoxType::Vp09Box => StsdBoxContent::Vp09(Vp09Box::read_box(reader, s)?),
            _ => StsdBoxContent::Unknown(name.into()),
        };

        skip_bytes_to(reader, start + size)?;

        Ok(Self {
            version,
            flags,
            contents,
        })
    }
}
