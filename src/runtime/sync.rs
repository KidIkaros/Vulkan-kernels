//! Synchronization primitives: fences, semaphores, timeline semaphores

use std::any::Any;

use ash::vk;

use crate::{Result, VulkanKernelError};

/// Fence for CPU-GPU synchronization
pub trait Fence: Send + Sync {
    /// Wait for fence with timeout in nanoseconds
    fn wait(&self, timeout_ns: u64) -> Result<()>;
    /// Reset fence to unsignaled state
    fn reset(&self) -> Result<()>;
    /// Check if fence is signaled (non-blocking)
    fn is_signaled(&self) -> Result<bool>;
    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn Any;
    /// Get raw handle (for internal use)
    fn raw(&self) -> vk::Fence;
}

/// Binary semaphore for GPU-GPU synchronization
pub trait Semaphore: Send + Sync {
    /// Get as Any for downcasting
    fn as_any(&self) -> &dyn Any;
    /// Get raw handle
    fn raw(&self) -> vk::Semaphore;
}

/// Timeline semaphore for advanced synchronization
pub trait TimelineSemaphore: Semaphore {
    /// Get current counter value
    fn get_counter_value(&self) -> Result<u64>;
    /// Wait for counter value with timeout
    fn wait(&self, value: u64, timeout_ns: u64) -> Result<()>;
    /// Signal counter value from CPU
    fn signal(&self, value: u64) -> Result<()>;
}

/// Ash fence implementation (also used as semaphore placeholder)
pub struct AshFence {
    device: ash::Device,
    fence: vk::Fence,
}

impl AshFence {
    /// Create new fence
    pub fn new(fence: vk::Fence, device: ash::Device) -> Self {
        Self { device, fence }
    }

    /// Get raw fence handle
    pub fn raw(&self) -> vk::Fence {
        self.fence
    }
}

impl Fence for AshFence {
    fn wait(&self, timeout_ns: u64) -> Result<()> {
        unsafe {
            self.device.wait_for_fences(&[self.fence], true, timeout_ns)
                .map_err(|e| VulkanKernelError::Execution(format!("Fence wait: {e}")).into())
        }
    }

    fn reset(&self) -> Result<()> {
        unsafe {
            self.device.reset_fences(&[self.fence])
                .map_err(|e| VulkanKernelError::Execution(format!("Fence reset: {e}")).into())
        }
    }

    fn is_signaled(&self) -> Result<bool> {
        let result = unsafe {
            self.device.get_fence_status(self.fence)
        };

        match result {
            Ok(_) => Ok(true),
            Err(vk::Result::NOT_READY) => Ok(false),
            Err(e) => Err(VulkanKernelError::Execution(format!("Fence status: {e}")).into()),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn raw(&self) -> vk::Fence {
        self.fence
    }
}

impl Semaphore for AshFence {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn raw(&self) -> vk::Semaphore {
        // This is a placeholder - real implementation would have separate semaphore type
        vk::Semaphore::null()
    }
}

impl Drop for AshFence {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_fence(self.fence, None);
        }
    }
}

/// Ash binary semaphore
pub struct AshSemaphore {
    device: ash::Device,
    semaphore: vk::Semaphore,
}

impl AshSemaphore {
    /// Create new semaphore
    pub fn new(semaphore: vk::Semaphore, device: ash::Device) -> Self {
        Self { device, semaphore }
    }

    /// Get raw handle
    pub fn raw(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl Semaphore for AshSemaphore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn raw(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl Drop for AshSemaphore {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_semaphore(self.semaphore, None);
        }
    }
}

/// Ash timeline semaphore
pub struct AshTimelineSemaphore {
    device: ash::Device,
    semaphore: vk::Semaphore,
}

impl AshTimelineSemaphore {
    /// Create new timeline semaphore
    pub fn new(semaphore: vk::Semaphore, device: ash::Device) -> Self {
        Self { device, semaphore }
    }

    /// Get raw handle
    pub fn raw(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl Semaphore for AshTimelineSemaphore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn raw(&self) -> vk::Semaphore {
        self.semaphore
    }
}

impl TimelineSemaphore for AshTimelineSemaphore {
    fn get_counter_value(&self) -> Result<u64> {
        let value = unsafe {
            self.device.get_semaphore_counter_value(self.semaphore)
                .map_err(|e| VulkanKernelError::Execution(format!("Get counter: {e}")))?
        };
        Ok(value)
    }

    fn wait(&self, value: u64, timeout_ns: u64) -> Result<()> {
        let semaphore_values = [value];
        let semaphores = [self.semaphore];

        let wait_info = vk::SemaphoreWaitInfo {
            semaphore_count: 1,
            p_semaphores: semaphores.as_ptr(),
            p_values: semaphore_values.as_ptr(),
            ..Default::default()
        };

        unsafe {
            self.device.wait_semaphores(&wait_info, timeout_ns)
                .map_err(|e| VulkanKernelError::Execution(format!("Timeline wait: {e}")).into())
        }
    }

    fn signal(&self, value: u64) -> Result<()> {
        let signal_info = vk::SemaphoreSignalInfo {
            semaphore: self.semaphore,
            value,
            ..Default::default()
        };

        unsafe {
            self.device.signal_semaphore(&signal_info)
                .map_err(|e| VulkanKernelError::Execution(format!("Timeline signal: {e}")).into())
        }
    }
}

impl Drop for AshTimelineSemaphore {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_semaphore(self.semaphore, None);
        }
    }
}

/// Synchronization helper for common patterns
pub struct SyncManager;

impl SyncManager {
    /// Create wait/signal pair for command buffer submission
    pub fn create_submit_sync(runtime: &dyn crate::runtime::Runtime) -> Result<SubmitSync> {
        let fence = runtime.create_fence(false)?;
        Ok(SubmitSync {
            fence,
            wait_semaphores: vec![],
            signal_semaphores: vec![],
        })
    }

    /// Create timeline-based sync (if supported)
    pub fn create_timeline_sync(
        runtime: &dyn crate::runtime::Runtime,
    ) -> Result<Option<TimelineSync>> {
        if let Some(timeline) = runtime.create_timeline_semaphore(0)? {
            Ok(Some(TimelineSync {
                timeline,
                next_value: 1,
            }))
        } else {
            Ok(None)
        }
    }
}

/// Synchronization objects for command submission
pub struct SubmitSync {
    pub fence: Box<dyn Fence>,
    pub wait_semaphores: Vec<Box<dyn Semaphore>>,
    pub signal_semaphores: Vec<Box<dyn Semaphore>>,
}

impl SubmitSync {
    /// Wait for completion
    pub fn wait(&self, timeout_ns: u64) -> Result<()> {
        self.fence.wait(timeout_ns)
    }

    /// Reset for reuse
    pub fn reset(&self) -> Result<()> {
        self.fence.reset()
    }
}

/// Timeline-based synchronization
pub struct TimelineSync {
    pub timeline: Box<dyn TimelineSemaphore>,
    next_value: u64,
}

impl TimelineSync {
    /// Get next signal value
    pub fn next_signal_value(&mut self) -> u64 {
        let value = self.next_value;
        self.next_value += 1;
        value
    }

    /// Wait for all submitted work
    pub fn wait_for_completion(&self, timeout_ns: u64) -> Result<()> {
        let target = self.next_value - 1;
        self.timeline.wait(target, timeout_ns)
    }
}
