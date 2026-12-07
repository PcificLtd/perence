//! 2 MiB transparent huge-page backing (`MADV_HUGEPAGE`) for GB10 unified memory TLB efficiency.

use std::alloc::{Layout, alloc, dealloc};
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::slice;

use crate::WeightsError;

/// 2 MiB transparent huge-page alignment granularity on Linux arm64/x86_64.
pub const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024;

/// Telemetry returned by `advise_hugepages` and stored on `AlignedHugeBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HugePageReport {
    pub requested_bytes: usize,
    pub aligned_bytes: usize,
    pub huge_pages_covered: usize,
    pub advised: bool,
    pub platform_supported: bool,
}

/// Advises the OS kernel to back `[ptr, ptr + len)` with 2 MiB transparent huge pages
/// (`madvise(MADV_HUGEPAGE)` on Linux; clean no-op report on macOS).
pub fn advise_hugepages(ptr: *mut u8, len: usize) -> Result<HugePageReport, WeightsError> {
    if len == 0 {
        return Ok(HugePageReport {
            requested_bytes: 0,
            aligned_bytes: 0,
            huge_pages_covered: 0,
            advised: false,
            platform_supported: cfg!(target_os = "linux"),
        });
    }
    if ptr.is_null() {
        return Err(WeightsError::InvalidHugePageAllocation(
            "null pointer passed to advise_hugepages for non-zero length".to_string(),
        ));
    }

    let huge_pages_covered = len.div_ceil(HUGE_PAGE_SIZE);
    let aligned_bytes = huge_pages_covered
        .checked_mul(HUGE_PAGE_SIZE)
        .ok_or_else(|| {
            WeightsError::InvalidHugePageAllocation(format!(
                "huge-page aligned size overflows usize for {len} bytes"
            ))
        })?;

    #[cfg(target_os = "linux")]
    {
        let os_page = host_os_page_size();
        let addr = ptr as usize;
        let aligned_addr = addr & !(os_page - 1);
        let delta = addr - aligned_addr;
        let madv_len = len.checked_add(delta).ok_or_else(|| {
            WeightsError::InvalidHugePageAllocation("madvise length overflow".to_string())
        })?;

        // SAFETY: Caller supplies a valid mapped region `[ptr, ptr + len)`; `MADV_HUGEPAGE`
        // only sets the kernel VMA hint and does not mutate user memory contents.
        let rc = unsafe {
            libc::madvise(
                aligned_addr as *mut libc::c_void,
                madv_len,
                libc::MADV_HUGEPAGE,
            )
        };
        if rc != 0 {
            let errno = std::io::Error::last_os_error()
                .raw_os_error()
                .unwrap_or(rc);
            return Err(WeightsError::SyscallFailed {
                op: "madvise(MADV_HUGEPAGE)",
                errno,
            });
        }

        Ok(HugePageReport {
            requested_bytes: len,
            aligned_bytes,
            huge_pages_covered,
            advised: true,
            platform_supported: true,
        })
    }

    #[cfg(not(target_os = "linux"))]
    {
        Ok(HugePageReport {
            requested_bytes: len,
            aligned_bytes,
            huge_pages_covered,
            advised: false,
            platform_supported: false,
        })
    }
}

/// Heap buffer aligned to 2 MiB (`HUGE_PAGE_SIZE`) and advised with `MADV_HUGEPAGE` on Linux.
#[derive(Debug)]
pub struct AlignedHugeBuffer {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
    report: HugePageReport,
}

// SAFETY: `AlignedHugeBuffer` uniquely owns its heap allocation with no interior mutability.
unsafe impl Send for AlignedHugeBuffer {}
// SAFETY: Shared references only expose immutable byte slices.
unsafe impl Sync for AlignedHugeBuffer {}

impl AlignedHugeBuffer {
    /// Allocates a zero-initialized buffer of `len` logical bytes aligned to 2 MiB.
    pub fn new_zeroed(len: usize) -> Result<Self, WeightsError> {
        if len == 0 {
            let aligned_dangling = NonNull::without_provenance(
                NonZeroUsize::new(HUGE_PAGE_SIZE).expect("HUGE_PAGE_SIZE is non-zero"),
            );
            let report = advise_hugepages(aligned_dangling.as_ptr(), 0)?;
            return Ok(Self {
                ptr: aligned_dangling,
                len: 0,
                capacity: 0,
                report,
            });
        }

        let capacity = len
            .div_ceil(HUGE_PAGE_SIZE)
            .checked_mul(HUGE_PAGE_SIZE)
            .ok_or_else(|| {
                WeightsError::InvalidHugePageAllocation(format!(
                    "2 MiB aligned capacity overflows usize for {len} bytes"
                ))
            })?;
        let layout = Layout::from_size_align(capacity, HUGE_PAGE_SIZE).map_err(|e| {
            WeightsError::InvalidHugePageAllocation(format!("invalid 2 MiB layout: {e}"))
        })?;

        // Allocate uninitialized pages first, issue MADV_HUGEPAGE before any write faults so the
        // Linux kernel backs the zero-fill faults with 2 MiB transparent hugepages rather than
        // 4 KiB base pages.
        // SAFETY: `capacity > 0` and `HUGE_PAGE_SIZE` is a valid power-of-two alignment.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(WeightsError::InvalidHugePageAllocation(format!(
                "failed to allocate {capacity} bytes aligned to 2 MiB"
            )));
        };

        let report = match advise_hugepages(ptr.as_ptr(), capacity) {
            Ok(report) => report,
            Err(err) => {
                // SAFETY: `ptr` was allocated above with `layout`.
                unsafe { dealloc(ptr.as_ptr(), layout) };
                return Err(err);
            }
        };

        // SAFETY: `ptr` is valid for `capacity` bytes and `MADV_HUGEPAGE` has already been applied.
        unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, capacity) };

        Ok(Self {
            ptr,
            len,
            capacity,
            report,
        })
    }

    /// Allocates a 2 MiB-aligned buffer initialized with a copy of `data`.
    pub fn from_slice(data: &[u8]) -> Result<Self, WeightsError> {
        let mut buf = Self::new_zeroed(data.len())?;
        buf.as_mut_slice().copy_from_slice(data);
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    pub fn alignment(&self) -> usize {
        HUGE_PAGE_SIZE
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` points to `self.capacity >= self.len` initialized bytes owned by `self`.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `self.ptr` points to `self.capacity >= self.len` initialized bytes uniquely owned by `self`.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn hugepage_report(&self) -> HugePageReport {
        self.report
    }
}

impl Drop for AlignedHugeBuffer {
    fn drop(&mut self) {
        if self.capacity > 0 {
            let layout = Layout::from_size_align(self.capacity, HUGE_PAGE_SIZE)
                .expect("validated layout in AlignedHugeBuffer::new_zeroed");
            // SAFETY: `self.ptr` was allocated with `layout` in `new_zeroed`.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

impl Deref for AlignedHugeBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedHugeBuffer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl Clone for AlignedHugeBuffer {
    fn clone(&self) -> Self {
        Self::from_slice(self.as_slice()).expect("clone AlignedHugeBuffer")
    }
}

impl PartialEq for AlignedHugeBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for AlignedHugeBuffer {}

#[cfg(target_os = "linux")]
fn host_os_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no memory safety preconditions.
    let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if sz > 0 { sz as usize } else { 4096 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_huge_buffer_clone_and_equality() {
        let a = AlignedHugeBuffer::from_slice(&[1, 2, 3, 4]).unwrap();
        let b = a.clone();
        assert_eq!(a, b);
        assert_eq!((a.as_ptr() as usize) % HUGE_PAGE_SIZE, 0);
        assert_eq!((b.as_ptr() as usize) % HUGE_PAGE_SIZE, 0);
        assert_ne!(a.as_ptr(), b.as_ptr());
    }
}
