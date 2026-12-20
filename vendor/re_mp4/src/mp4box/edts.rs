use std::io::{Read, Seek};

use crate::mp4box::elst::ElstBox;
use crate::mp4box::{
    box_start, skip_bytes_to, BoxHeader, BoxType, Error, ReadBox, Result,};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EdtsBox {
    pub elst: Option<ElstBox>,
}

impl EdtsBox {
    pub(crate) fn new() -> Self {
        Default::default()
    }

}

impl<R: Read + Seek> ReadBox<&mut R> for EdtsBox {
    fn read_box(reader: &mut R, size: u64) -> Result<Self> {
        let start = box_start(reader)?;

        let mut edts = Self::new();

        let header = BoxHeader::read(reader)?;
        let BoxHeader { name, size: s } = header;
        if s > size {
            return Err(Error::InvalidData(
                "edts box contains a box with a larger size than it",
            ));
        }

        if name == BoxType::ElstBox {
            let elst = ElstBox::read_box(reader, s)?;
            edts.elst = Some(elst);
        }

        skip_bytes_to(reader, start + size)?;

        Ok(edts)
    }
}
