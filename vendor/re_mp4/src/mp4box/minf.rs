use std::io::{Read, Seek};

use crate::mp4box::{
    box_start, skip_box, skip_bytes_to, BoxHeader, BoxType, Error, ReadBox, Result,
};
use crate::mp4box::stbl::StblBox;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MinfBox {
    pub stbl: StblBox,
}

impl<R: Read + Seek> ReadBox<&mut R> for MinfBox {
    fn read_box(reader: &mut R, size: u64) -> Result<Self> {
        let start = box_start(reader)?;

        let mut stbl = None;

        let mut current = reader.stream_position()?;
        let end = start + size;
        while current < end {
            let header = BoxHeader::read(reader)?;
            let BoxHeader { name, size: s } = header;
            if s > size {
                return Err(Error::InvalidData(
                    "minf box contains a box with a larger size than it",
                ));
            }

            match name {
                BoxType::StblBox => {
                    stbl = Some(StblBox::read_box(reader, s)?);
                }
                _ => {
                    skip_box(reader, s)?;
                }
            }

            current = reader.stream_position()?;
        }

        let Some(stbl) = stbl else {
            return Err(Error::BoxNotFound(BoxType::StblBox));
        };

        skip_bytes_to(reader, start + size)?;

        Ok(Self { stbl })
    }
}
