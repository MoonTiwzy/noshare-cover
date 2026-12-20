use std::io::{Read, Seek};

use crate::mp4box::{
    box_start, skip_box, skip_bytes_to, BoxHeader, BoxType, Error, ReadBox, Result,
};
use crate::mp4box::trex::TrexBox;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MvexBox {
    pub trexs: Vec<TrexBox>,
}

impl<R: Read + Seek> ReadBox<&mut R> for MvexBox {
    fn read_box(reader: &mut R, size: u64) -> Result<Self> {
        let start = box_start(reader)?;

        let mut trexs = Vec::new();

        let mut current = reader.stream_position()?;
        let end = start + size;
        while current < end {
            let header = BoxHeader::read(reader)?;
            let BoxHeader { name, size: s } = header;
            if s > size {
                return Err(Error::InvalidData(
                    "mvex box contains a box with a larger size than it",
                ));
            }

            match name {
                BoxType::TrexBox => {
                    trexs.push(TrexBox::read_box(reader, s)?);
                }
                _ => {
                    skip_box(reader, s)?;
                }
            }

            current = reader.stream_position()?;
        }

        if trexs.is_empty() {
            return Err(Error::BoxNotFound(BoxType::TrexBox));
        }

        skip_bytes_to(reader, start + size)?;

        Ok(Self { trexs })
    }
}
