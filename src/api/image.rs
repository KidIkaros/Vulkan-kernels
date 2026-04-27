//! Image processing operations API

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::{
    api::ComputeContext,
    runtime::{Buffer, DispatchSize, WorkgroupSize},
    Result, VulkanKernelError,
};

/// Image format
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    R8,
    Rg8,
    Rgb8,
    Rgba8,
    R32f,
    Rg32f,
    Rgb32f,
    Rgba32f,
}

impl ImageFormat {
    /// Get bytes per pixel
    pub fn bytes_per_pixel(&self) -> usize {
        match self {
            ImageFormat::R8 => 1,
            ImageFormat::Rg8 => 2,
            ImageFormat::Rgb8 => 3,
            ImageFormat::Rgba8 => 4,
            ImageFormat::R32f => 4,
            ImageFormat::Rg32f => 8,
            ImageFormat::Rgb32f => 12,
            ImageFormat::Rgba32f => 16,
        }
    }

    /// Get number of channels
    pub fn channels(&self) -> usize {
        match self {
            ImageFormat::R8 | ImageFormat::R32f => 1,
            ImageFormat::Rg8 | ImageFormat::Rg32f => 2,
            ImageFormat::Rgb8 | ImageFormat::Rgb32f => 3,
            ImageFormat::Rgba8 | ImageFormat::Rgba32f => 4,
        }
    }
}

/// Image descriptor
#[derive(Debug, Clone)]
pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub format: ImageFormat,
}

impl ImageDesc {
    /// Calculate total size in bytes
    pub fn size_bytes(&self) -> u64 {
        self.width as u64 * self.height as u64 * self.format.bytes_per_pixel() as u64
    }

    /// Calculate size per row in bytes
    pub fn row_bytes(&self) -> u64 {
        self.width as u64 * self.format.bytes_per_pixel() as u64
    }
}

/// Convolution kernel descriptor
#[derive(Debug, Clone)]
pub struct KernelDesc {
    pub data: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
}

impl KernelDesc {
    /// Create Gaussian blur kernel
    pub fn gaussian(sigma: f32, size: u32) -> Self {
        let mut data = Vec::with_capacity((size * size) as usize);
        let center = size / 2;
        let two_sigma_sq = 2.0 * sigma * sigma;
        let mut sum = 0.0;

        for y in 0..size {
            for x in 0..size {
                let dx = x as f32 - center as f32;
                let dy = y as f32 - center as f32;
                let val = (-(dx * dx + dy * dy) / two_sigma_sq).exp();
                data.push(val);
                sum += val;
            }
        }

        // Normalize
        for val in &mut data {
            *val /= sum;
        }

        Self {
            data,
            width: size,
            height: size,
            channels: 1,
        }
    }

    /// Create Sobel X edge detection kernel
    pub fn sobel_x() -> Self {
        Self {
            data: vec![
                -1.0, 0.0, 1.0,
                -2.0, 0.0, 2.0,
                -1.0, 0.0, 1.0,
            ],
            width: 3,
            height: 3,
            channels: 1,
        }
    }

    /// Create Sobel Y edge detection kernel
    pub fn sobel_y() -> Self {
        Self {
            data: vec![
                -1.0, -2.0, -1.0,
                 0.0,  0.0,  0.0,
                 1.0,  2.0,  1.0,
            ],
            width: 3,
            height: 3,
            channels: 1,
        }
    }
}

/// Image processing push constants for separable kernels
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ImagePushConstants {
    pub input_width: u32,
    pub input_height: u32,
    pub kernel_size: u32,
    pub stride: u32,
    pub padding: u32,
    pub channels: u32,
    pub channel: u32,
    pub output_width: u32,
    pub output_height: u32,
}

/// Conv2D push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv2dPushConstants {
    pub batch_size: u32,
    pub in_channels: u32,
    pub out_channels: u32,
    pub in_height: u32,
    pub in_width: u32,
    pub out_height: u32,
    pub out_width: u32,
    pub groups: u32,
    pub alpha: f32,
    pub beta: f32,
}

/// Image operations trait
pub trait ImageOp {
    /// 2D convolution
    fn conv2d(
        &self,
        input: &ImageDesc,
        kernel: &KernelDesc,
        output: &mut ImageDesc,
        padding: (u32, u32),
        stride: (u32, u32),
    ) -> Result<()>;

    /// Gaussian blur
    fn gaussian_blur(&self, input: &ImageDesc, sigma: f32, output: &mut ImageDesc) -> Result<()>;

    /// Edge detection (Sobel)
    fn sobel_edge(&self, input: &ImageDesc, output: &mut ImageDesc) -> Result<()>;

    /// Resize (bilinear interpolation)
    fn resize(&self, input: &ImageDesc, output: &mut ImageDesc) -> Result<()>;
}

impl ComputeContext {
    /// 2D convolution
    pub fn conv2d(
        &self,
        input: &Arc<dyn Buffer>,
        kernel: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        input_desc: &ImageDesc,
        kernel_desc: &KernelDesc,
        output_desc: &ImageDesc,
        padding: (u32, u32),
        stride: (u32, u32),
    ) -> Result<()> {
        let push_constants = Conv2dPushConstants {
            batch_size: 1,
            in_channels: kernel_desc.channels,
            out_channels: kernel_desc.channels,
            in_height: input_desc.height,
            in_width: input_desc.width,
            out_height: output_desc.height,
            out_width: output_desc.width,
            groups: 1,
            alpha: 1.0,
            beta: 0.0,
        };

        let workgroup_size = WorkgroupSize::new_2d(16, 16);
        let dispatch = DispatchSize::new_2d(
            (output_desc.width + 15) / 16,
            (output_desc.height + 15) / 16,
        );

        let _stats = self.execute_kernel(
            "conv2d",
            &[input.clone(), kernel.clone(), output.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Gaussian blur (separable for efficiency)
    pub fn gaussian_blur(
        &self,
        input: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        desc: &ImageDesc,
        sigma: f32,
    ) -> Result<()> {
        // Create 1D Gaussian kernel
        let kernel_size = (sigma * 6.0).ceil() as u32 | 1; // Odd size
        let kernel = KernelDesc::gaussian(sigma, kernel_size);

        // Create kernel buffer
        let kernel_buffer = self.create_buffer(
            (kernel.data.len() * 4) as u64,
            crate::runtime::BufferUsage::uniform(),
        )?;
        kernel_buffer.copy_from_host(bytemuck::cast_slice(&kernel.data), 0)?;

        // Two-pass separable Gaussian blur for O(n) instead of O(n²) complexity
        let temp = self.create_buffer(desc.size_bytes(), crate::runtime::BufferUsage::storage())?;

        // Horizontal pass: blur along X axis
        let h_push = ImagePushConstants {
            input_width: desc.width,
            input_height: desc.height,
            kernel_size,
            stride: 1,
            padding: kernel_size / 2,
            channels: desc.format.channels() as u32,
            channel: 0, // Process all channels
            output_width: desc.width,
            output_height: desc.height,
        };

        self.execute_kernel(
            "gaussian_horizontal",
            &[input.clone(), temp.clone()],
            bytemuck::bytes_of(&h_push),
            WorkgroupSize::new_2d(16, 16),
            DispatchSize::new_2d(
                (desc.width + 15) / 16,
                (desc.height + 15) / 16,
            ),
        )?;

        // Vertical pass: blur along Y axis
        let v_push = ImagePushConstants {
            input_width: desc.width,
            input_height: desc.height,
            kernel_size,
            stride: 1,
            padding: kernel_size / 2,
            channels: desc.format.channels() as u32,
            channel: 0,
            output_width: desc.width,
            output_height: desc.height,
        };

        self.execute_kernel(
            "gaussian_vertical",
            &[temp, output.clone()],
            bytemuck::bytes_of(&v_push),
            WorkgroupSize::new_2d(16, 16),
            DispatchSize::new_2d(
                (desc.width + 15) / 16,
                (desc.height + 15) / 16,
            ),
        )
    }

    /// Extract a single channel from multi-channel image
    ///
    /// For example, extract red channel from RGB image
    pub fn channel_extract(
        &self,
        input: &Arc<dyn Buffer>,
        output: &Arc<dyn Buffer>,
        desc: &ImageDesc,
        channel: u32,
    ) -> Result<()> {
        if channel >= desc.format.channels() as u32 {
            return Err(VulkanKernelError::Buffer(format!(
                "Channel {} exceeds image channels {}",
                channel, desc.format.channels()
            )));
        }

        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct ChannelExtractPushConstants {
            width: u32,
            height: u32,
            channels: u32,
            target_channel: u32,
        }

        let push_constants = ChannelExtractPushConstants {
            width: desc.width,
            height: desc.height,
            channels: desc.format.channels() as u32,
            target_channel: channel,
        };

        let workgroup_size = WorkgroupSize::new_2d(16, 16);
        let dispatch = DispatchSize::new_2d(
            (desc.width + workgroup_size.x - 1) / workgroup_size.x,
            (desc.height + workgroup_size.y - 1) / workgroup_size.y,
        );

        let _stats = self.execute_kernel(
            "channel_extract",
            &[input.clone(), output.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Combine multiple single-channel images into multi-channel image
    ///
    /// For example, combine R, G, B channels into RGB image
    pub fn channel_combine(
        &self,
        channels: &[Arc<dyn Buffer>],
        output: &Arc<dyn Buffer>,
        desc: &ImageDesc,
    ) -> Result<()> {
        if channels.len() != desc.format.channels() {
            return Err(VulkanKernelError::Buffer(format!(
                "Channel count {} doesn't match format channels {}",
                channels.len(),
                desc.format.channels()
            )));
        }

        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct ChannelCombinePushConstants {
            width: u32,
            height: u32,
            num_channels: u32,
        }

        let push_constants = ChannelCombinePushConstants {
            width: desc.width,
            height: desc.height,
            num_channels: channels.len() as u32,
        };

        let workgroup_size = WorkgroupSize::new_2d(16, 16);
        let dispatch = DispatchSize::new_2d(
            (desc.width + workgroup_size.x - 1) / workgroup_size.x,
            (desc.height + workgroup_size.y - 1) / workgroup_size.y,
        );

        // Collect all channel buffers for kernel call
        let mut kernel_buffers: Vec<Arc<dyn Buffer>> = channels.to_vec();
        kernel_buffers.push(output.clone());

        let _stats = self.execute_kernel(
            "channel_combine",
            &kernel_buffers,
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }
}
