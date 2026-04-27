//! Matrix operations API

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use crate::{
    api::ComputeContext,
    runtime::{Buffer, DispatchSize, WorkgroupSize},
    Result, VulkanKernelError,
};

/// Matrix layout
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    RowMajor,
    ColumnMajor,
}

impl Layout {
    /// Get leading dimension
    pub fn leading_dim(&self, rows: usize, cols: usize) -> usize {
        match self {
            Layout::RowMajor => cols,
            Layout::ColumnMajor => rows,
        }
    }
}

/// Matrix view (non-owning)
#[derive(Debug, Clone)]
pub struct MatrixView<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub cols: usize,
    pub layout: Layout,
}

impl<'a> MatrixView<'a> {
    /// Create new matrix view
    pub fn new(data: &'a [f32], rows: usize, cols: usize, layout: Layout) -> Result<Self> {
        if data.len() < rows * cols {
            return Err(VulkanKernelError::Buffer("Insufficient data".into()));
        }
        Ok(Self { data, rows, cols, layout })
    }

    /// Get element
    pub fn get(&self, row: usize, col: usize) -> f32 {
        match self.layout {
            Layout::RowMajor => self.data[row * self.cols + col],
            Layout::ColumnMajor => self.data[col * self.rows + row],
        }
    }

    /// Get leading dimension
    pub fn lda(&self) -> usize {
        self.layout.leading_dim(self.rows, self.cols)
    }

    /// Total elements
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Returns true if the matrix contains no elements
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Matrix operations trait
pub trait MatrixOp {
    /// Matrix multiplication: C = alpha * A * B + beta * C
    fn gemm(
        &self,
        a: &MatrixView,
        b: &MatrixView,
        c: &mut MatrixView,
        alpha: f32,
        beta: f32,
    ) -> Result<()>;

    /// Vector addition: y = alpha * x + y
    fn axpy(&self, x: &[f32], y: &mut [f32], alpha: f32) -> Result<()>;

    /// Dot product: result = x^T * y
    fn dot(&self, x: &[f32], y: &[f32]) -> Result<f32>;

    /// Element-wise vector operations
    fn vec_scale(&self, x: &mut [f32], alpha: f32) -> Result<()>;
    fn vec_add(&self, x: &[f32], y: &mut [f32]) -> Result<()>;
    fn vec_mul(&self, x: &[f32], y: &mut [f32]) -> Result<()>;
}

/// GEMM push constants
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GemmPushConstants {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lda: u32,
    pub ldb: u32,
    pub ldc: u32,
    pub alpha: f32,
    pub beta: f32,
}

impl ComputeContext {
    /// Matrix multiplication
    pub fn matmul(
        &self,
        a: &Arc<dyn Buffer>,
        b: &Arc<dyn Buffer>,
        c: &Arc<dyn Buffer>,
        m: u32,
        n: u32,
        k: u32,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let lda = k;
        let ldb = n;
        let ldc = n;

        let push_constants = GemmPushConstants {
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            alpha,
            beta,
        };

        let workgroup_size = WorkgroupSize::new_2d(16, 16);
        let dispatch = DispatchSize::new_2d(
            (m + workgroup_size.x - 1) / workgroup_size.x,
            (n + workgroup_size.y - 1) / workgroup_size.y,
        );

        let _stats = self.execute_kernel(
            "gemm",
            &[a.clone(), b.clone(), c.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Batch matrix multiplication
    ///
    /// Performs C[i] = alpha * A[i] * B[i] + beta * C[i] for i in 0..batch_size
    /// Uses 3D dispatch for parallel execution across all batch elements
    pub fn batch_matmul(
        &self,
        a: &Arc<dyn Buffer>,
        b: &Arc<dyn Buffer>,
        c: &Arc<dyn Buffer>,
        batch_size: u32,
        m: u32,
        n: u32,
        k: u32,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let lda = k;
        let ldb = n;
        let ldc = n;

        // Batch-optimized push constants with batch dimensions
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct BatchGemmPushConstants {
            m: u32,
            n: u32,
            k: u32,
            lda: u32,
            ldb: u32,
            ldc: u32,
            alpha: f32,
            beta: f32,
            batch_size: u32,
            batch_stride_a: u32,
            batch_stride_b: u32,
            batch_stride_c: u32,
        }

        let push_constants = BatchGemmPushConstants {
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            alpha,
            beta,
            batch_size,
            batch_stride_a: m * k,
            batch_stride_b: k * n,
            batch_stride_c: m * n,
        };

        // 3D workgroup: (tile_x, tile_y, batch_element)
        let workgroup_size = WorkgroupSize::new(16, 16, 1);
        let dispatch = DispatchSize::new(
            (m + workgroup_size.x - 1) / workgroup_size.x,
            (n + workgroup_size.y - 1) / workgroup_size.y,
            batch_size,
        );

        let _stats = self.execute_kernel(
            "batch_gemm",
            &[a.clone(), b.clone(), c.clone()],
            bytemuck::bytes_of(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }

    /// Vector addition
    pub fn vec_add(
        &self,
        a: &Arc<dyn Buffer>,
        b: &Arc<dyn Buffer>,
        out: &Arc<dyn Buffer>,
        count: u64,
    ) -> Result<()> {
        let workgroup_size = WorkgroupSize::new_1d(256);
        let dispatch = DispatchSize::new_1d((count as u32 + 255) / 256);

        // Element-wise operation with add = 1
        let push_constants: [u32; 3] = [count as u32, 0, 0];
        let _stats = self.execute_kernel(
            "elementwise_add",
            &[a.clone(), b.clone(), out.clone()],
            bytemuck::cast_slice(&push_constants),
            workgroup_size,
            dispatch,
        )?;

        Ok(())
    }
}
