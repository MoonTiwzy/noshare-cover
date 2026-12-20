// Copyright 2025 The ChromiumOS Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::rc::Rc;

use libva::{
    Display, ExternalBufferDescriptor, MemoryType, Surface, UsageHint, VADRMPRIMESurfaceDescriptor,
    VADRMPRIMESurfaceDescriptorLayer, VADRMPRIMESurfaceDescriptorObject,
};

use crate::video_frame::{ReadMapping, VideoFrame};
use cros_codecs::{DecodedFormat, Fourcc, FrameLayout, Resolution};

#[derive(Debug)]
pub struct GenericDmaVideoFrame {
    dma_handles: Vec<File>,
    layout: FrameLayout,
}

impl GenericDmaVideoFrame {
    pub fn new(
        dma_handles: Vec<File>,
        layout: FrameLayout,
    ) -> Result<GenericDmaVideoFrame, String> {
        if dma_handles.is_empty() || dma_handles.len() > 4 {
            return Err(format!("invalid DMA-BUF handle count {}", dma_handles.len()));
        }
        let ret = GenericDmaVideoFrame { dma_handles, layout };
        ret.validate_frame()?;
        Ok(ret)
    }

    fn try_clone(&self) -> Result<Self, String> {
        let mut handles = Vec::with_capacity(self.dma_handles.len());
        for f in &self.dma_handles {
            handles.push(f.try_clone().map_err(|e| format!("dup dma-buf fd: {e}"))?);
        }
        Ok(Self { dma_handles: handles, layout: self.layout.clone() })
    }

    fn get_single_plane_size(&self, index: usize) -> usize {
        if index >= self.layout.planes.len() {
            return 0;
        }
        if self.dma_handles.len() == 1 {
            if index + 1 >= self.layout.planes.len() {
                let total_size = self.dma_handles[0]
                    .metadata()
                    .map(|m| m.len() as usize)
                    .unwrap_or(0);
                total_size.saturating_sub(self.layout.planes[index].offset)
            } else {
                self.layout.planes[index + 1]
                    .offset
                    .saturating_sub(self.layout.planes[index].offset)
            }
        } else {
            self.dma_handles
                .get(index)
                .and_then(|f| f.metadata().ok())
                .map(|m| m.len() as usize)
                .unwrap_or(0)
        }
    }

    fn get_plane_offset(&self) -> Vec<usize> {
        self.layout.planes.iter().map(|x| x.offset).collect()
    }
}

impl ExternalBufferDescriptor for GenericDmaVideoFrame {
    const MEMORY_TYPE: MemoryType = MemoryType::DrmPrime2;
    type DescriptorAttribute = VADRMPRIMESurfaceDescriptor;

    fn va_surface_attribute(&mut self) -> Self::DescriptorAttribute {
        let mut objects = [VADRMPRIMESurfaceDescriptorObject::default(); 4];
        for (dst, fd) in objects.iter_mut().zip(self.dma_handles.iter()) {
            *dst = VADRMPRIMESurfaceDescriptorObject {
                fd: fd.as_raw_fd(),
                size: fd.metadata().map(|m| m.len() as u32).unwrap_or(0),
                drm_format_modifier: self.layout.format.1,
            };
        }

        let mut object_index = [0u32; 4];
        for (i, dst) in object_index.iter_mut().enumerate().take(self.dma_handles.len()) {
            *dst = i as u32;
        }

        let mut offset = [0u32; 4];
        for (dst, &off) in offset.iter_mut().zip(self.get_plane_offset().iter()) {
            *dst = off as u32;
        }

        let mut pitch = [0u32; 4];
        for (dst, &stride) in pitch.iter_mut().zip(self.get_plane_pitch().iter()) {
            *dst = stride as u32;
        }

        let layers = [
            VADRMPRIMESurfaceDescriptorLayer {
                drm_format: u32::from(self.layout.format.0),
                num_planes: self.num_planes() as u32,
                object_index,
                offset,
                pitch,
            },
            Default::default(),
            Default::default(),
            Default::default(),
        ];

        VADRMPRIMESurfaceDescriptor {
            fourcc: u32::from(self.layout.format.0),
            width: self.layout.size.width,
            height: self.layout.size.height,
            num_objects: self.dma_handles.len() as u32,
            objects,
            num_layers: 1,
            layers,
        }
    }
}

impl VideoFrame for GenericDmaVideoFrame {
    type MemDescriptor = GenericDmaVideoFrame;
    type NativeHandle = Surface<GenericDmaVideoFrame>;

    fn fourcc(&self) -> Fourcc {
        self.layout.format.0
    }

    fn resolution(&self) -> Resolution {
        self.layout.size
    }

    fn get_plane_size(&self) -> Vec<usize> {
        (0..self.num_planes())
            .map(|idx| self.get_single_plane_size(idx))
            .collect()
    }

    fn get_plane_pitch(&self) -> Vec<usize> {
        self.layout.planes.iter().map(|x| x.stride).collect()
    }

    fn map<'a>(&'a self) -> Result<Box<dyn ReadMapping<'a> + 'a>, String> {
        Err("GenericDmaVideoFrame CPU mapping is implemented by the wrapper frame".to_owned())
    }

    fn to_native_handle(&self, display: &Rc<Display>) -> Result<Self::NativeHandle, String> {
        if self.is_compressed() {
            return Err("Compressed buffer export to VA-API is not supported".to_string());
        }
        if !self.is_contiguous() {
            return Err("Exporting non-contiguous DMA-BUF to VA-API is not supported".to_string());
        }

        let rt_format = match self.decoded_format()? {
            DecodedFormat::I420 | DecodedFormat::NV12 => libva::VA_RT_FORMAT_YUV420,
            _ => return Err("Format unsupported for VA-API export".to_string()),
        };

        let cloned = self.try_clone()?;
        let mut ret = display
            .create_surfaces(
                rt_format,
                Some(u32::from(self.layout.format.0)),
                self.resolution().width,
                self.resolution().height,
                Some(UsageHint::USAGE_HINT_DECODER),
                vec![cloned],
            )
            .map_err(|e| format!("Error importing GenericDmaVideoFrame to VA-API: {e}"))?;

        ret.pop()
            .ok_or_else(|| "VA-API create_surfaces returned empty list".to_string())
    }
}
