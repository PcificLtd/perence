//! 2 MiB transparent huge-page backing (`MADV_HUGEPAGE`) for GB10 unified memory TLB efficiency.

#[cfg(not(target_os = "linux"))]
use std::alloc::{Layout, alloc_zeroed, dealloc};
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

/// Heap buffer aligned to 2 MiB (`HUGE_PAGE_SIZE`) and advised with `MADV_HUGEPAGE` on Linux
/// BEFORE any page is faulted, so the kernel backs it with genuine 2 MiB transparent huge pages
/// rather than pre-faulting 4 KiB pages.
#[derive(Debug)]
pub struct AlignedHugeBuffer {
    ptr: NonNull<u8>,
    len: usize,
    capacity: usize,
    #[cfg(target_os = "linux")]
    mmap_base: NonNull<u8>,
    #[cfg(target_os = "linux")]
    mmap_len: usize,
    report: HugePageReport,
}

// SAFETY: `AlignedHugeBuffer` uniquely owns its heap allocation with no interior mutability.
unsafe impl Send for AlignedHugeBuffer {}
// SAFETY: Shared references only expose immutable byte slices.
unsafe impl Sync for AlignedHugeBuffer {}

impl AlignedHugeBuffer {
    /// Allocates a zero-initialized buffer of `len` logical bytes aligned to 2 MiB.
    ///
    /// On Linux, reserves anonymous virtual memory with `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` and
    /// calls `madvise(MADV_HUGEPAGE)` BEFORE any page is touched so first access faults 2 MiB
    /// transparent huge pages (which Linux guarantees zero-initialized on demand).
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
                #[cfg(target_os = "linux")]
                mmap_base: aligned_dangling,
                #[cfg(target_os = "linux")]
                mmap_len: 0,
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

        #[cfg(target_os = "linux")]
        {
            let mmap_len = capacity.checked_add(HUGE_PAGE_SIZE).ok_or_else(|| {
                WeightsError::InvalidHugePageAllocation(format!(
                    "2 MiB mmap alignment slack overflows usize for {capacity} bytes"
                ))
            })?;
            // SAFETY: Anonymous private mapping with valid non-zero `mmap_len`; no file descriptor.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    mmap_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw == libc::MAP_FAILED || raw.is_null() {
                let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                return Err(WeightsError::SyscallFailed {
                    op: "mmap(MAP_ANONYMOUS)",
                    errno,
                });
            }
            let mmap_base = NonNull::new(raw.cast::<u8>()).expect("non-null mmap result");
            let base_addr = raw as usize;
            let aligned_addr = (base_addr + (HUGE_PAGE_SIZE - 1)) & !(HUGE_PAGE_SIZE - 1);
            let ptr = NonNull::new(aligned_addr as *mut u8).expect("non-null aligned mmap addr");

            // Advise `MADV_HUGEPAGE` BEFORE touching any page so first touch faults 2 MiB THP!
            let report = match advise_hugepages(ptr.as_ptr(), capacity) {
                Ok(report) => report,
                Err(err) => {
                    // SAFETY: `mmap_base` / `mmap_len` were returned by `mmap` above.
                    unsafe {
                        let _ = libc::munmap(mmap_base.as_ptr().cast(), mmap_len);
                    }
                    return Err(err);
                }
            };
            // Fault one zero byte per 2 MiB huge page so Linux commits genuine `AnonHugePages`
            // immediately after `MADV_HUGEPAGE` while preserving OS zero-initialization.
            // SAFETY: `ptr` is valid for `capacity` bytes (a multiple of `HUGE_PAGE_SIZE`).
            unsafe {
                for off in (0..capacity).step_by(HUGE_PAGE_SIZE) {
                    std::ptr::write_volatile(ptr.as_ptr().add(off), 0);
                }
            }

            Ok(Self {
                ptr,
                len,
                capacity,
                mmap_base,
                mmap_len,
                report,
            })
        }

        #[cfg(not(target_os = "linux"))]
        {
            let layout = Layout::from_size_align(capacity, HUGE_PAGE_SIZE).map_err(|e| {
                WeightsError::InvalidHugePageAllocation(format!("invalid 2 MiB layout: {e}"))
            })?;

            // SAFETY: `capacity > 0` and `HUGE_PAGE_SIZE` is a valid power-of-two alignment.
            let raw = unsafe { alloc_zeroed(layout) };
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

            Ok(Self {
                ptr,
                len,
                capacity,
                report,
            })
        }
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
            #[cfg(target_os = "linux")]
            {
                // SAFETY: `self.mmap_base` and `self.mmap_len` came from `libc::mmap` in `new_zeroed`.
                unsafe {
                    let _ = libc::munmap(self.mmap_base.as_ptr().cast(), self.mmap_len);
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let layout = Layout::from_size_align(self.capacity, HUGE_PAGE_SIZE)
                    .expect("validated layout in AlignedHugeBuffer::new_zeroed");
                // SAFETY: `self.ptr` was allocated with `layout` in `new_zeroed`.
                unsafe { dealloc(self.ptr.as_ptr(), layout) };
            }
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
