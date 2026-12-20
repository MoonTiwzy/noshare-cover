use std::io::{Read, Seek};

use crate::mp4box::{
    box_start, skip_box, skip_bytes_to, BoxHeader, BoxType, Error, ReadBox, Result,
};
use crate::mp4box::{mvex::MvexBox, mvhd::MvhdBox, trak::TrakBox};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MoovBox {
    pub mvhd: MvhdBox,
    pub mvex: Option<MvexBox>,
    pub traks: Vec<TrakBox>,
}

impl<R: Read + Seek> ReadBox<&mut R> for MoovBox {
    fn read_box(reader: &mut R, size: u64) -> Result<Self> {
        let start = box_start(reader)?;

        let mut mvhd = None;
        let mut mvex = None;
        let mut traks = Vec::new();

        let mut current = reader.stream_position()?;
        let end = start + size;
        while current < end {
            let header = BoxHeader::read(reader)?;
            let BoxHeader { name, size: s } = header;
            if s > size {
                return Err(Error::InvalidData(
                    "moov box contains a box with a larger size than it",
                ));
            }

            match name {
                BoxType::MvhdBox => {
                    mvhd = Some(MvhdBox::read_box(reader, s)?);
                }
                BoxType::MvexBox => {
                    mvex = Some(MvexBox::read_box(reader, s)?);
                }
                BoxType::TrakBox => {
                    let trak = TrakBox::read_box(reader, s)?;
                    traks.push(trak);
                }
                _ => {
                    skip_box(reader, s)?;
                }
            }

            current = reader.stream_position()?;
        }

        let Some(mvhd) = mvhd else {
            return Err(Error::BoxNotFound(BoxType::MvhdBox));
        };

        skip_bytes_to(reader, start + size)?;

        Ok(Self { mvhd, mvex, traks })
    }
}
