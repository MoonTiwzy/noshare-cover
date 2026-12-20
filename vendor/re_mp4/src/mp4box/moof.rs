use std::io::{Read, Seek};

use crate::mp4box::{
    box_start, skip_box, skip_bytes_to, BoxHeader, BoxType, Error, ReadBox, Result,
};
use crate::mp4box::traf::TrafBox;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MoofBox {
    /// The start position of the box in the stream.
    pub start: u64,
    pub trafs: Vec<TrafBox>,
}

impl<R: Read + Seek> ReadBox<&mut R> for MoofBox {
    fn read_box(reader: &mut R, size: u64) -> Result<Self> {
        let start = box_start(reader)?;

        let mut trafs = Vec::new();

        let mut current = reader.stream_position()?;
        let end = start + size;
        while current < end {
            let header = BoxHeader::read(reader)?;
            let BoxHeader { name, size: s } = header;
            if s > size {
                return Err(Error::InvalidData(
                    "moof box contains a box with a larger size than it",
                ));
            }

            match name {
                BoxType::TrafBox => {
                    let traf = TrafBox::read_box(reader, s)?;
                    trafs.push(traf);
                }
                _ => {
                    skip_box(reader, s)?;
                }
            }
            current = reader.stream_position()?;
        }

        skip_bytes_to(reader, start + size)?;

        Ok(Self { start, trafs })
    }
}
