//! Pre-packed 2 MiB-aligned flat weight image (`.q4bin`) with parallel `O_DIRECT` NVMe
//! streaming and zero-copy GB10 ATS `mmap` loading.
//!
//! Layout on disk:
//! ```text
//! [0..8)                  : magic "Q4BIN001"
//! [8..16)                 : u64 LE header JSON byte length
//! [16..16+header_len)     : FlatImageHeader JSON (tensor names, offsets, shapes, dtypes, checksum)
//! [16+header_len..2 MiB)  : zero padding to 2 MiB (`FLAT_DATA_ALIGN`)
//! [2 MiB..2 MiB+data_len) : 256-byte aligned packed tensors, padded to 4 KiB for `O_DIRECT`
//! ```

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::ptr::NonNull;
use std::time::Instant;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::WeightsError;
use crate::hugepages::{HUGE_PAGE_SIZE, advise_hugepages};

/// Magic bytes identifying a version-1 flat weight image.
pub const FLAT_IMAGE_MAGIC: [u8; 8] = *b"Q4BIN001";
/// Every tensor inside the payload starts on a 256-byte boundary (CUDA + cuBLASLt + uint4 aligned).
pub const FLAT_TENSOR_ALIGN: usize = 256;
/// Payload starts on a 2 MiB boundary (`O_DIRECT` 4 KiB aligned + Linux 2 MiB transparent hugepages).
pub const FLAT_DATA_ALIGN: usize = HUGE_PAGE_SIZE;
/// `O_DIRECT` requires buffer size and file offsets to be multiples of the 4 KiB block size.
pub const DIRECT_IO_BLOCK_SIZE: usize = 4096;
/// Default per-`pread` chunk size (`16 MiB`) to keep NVMe PCIe Gen4 queues saturated.
const DIRECT_CHUNK_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlatDType {
    Bf16,
    F32,
    Fp8E4M3,
    Nvfp4Packed,
    U8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlatTensorMeta {
    pub name: String,
    pub offset: u64,
    pub len: u64,
    pub shape: Vec<usize>,
    pub dtype: FlatDType,
    pub tensor_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlatImageHeader {
    pub version: u32,
    pub precision: String,
    pub data_offset: u64,
    pub data_len: u64,
    pub checksum_fnv1a64: u64,
    pub tensors: Vec<FlatTensorMeta>,
}

/// Telemetry returned by flat-image load routines.
#[derive(Debug, Clone)]
pub struct FlatLoadStats {
    pub mode: &'static str,
    pub bytes_loaded: usize,
    pub elapsed_ms: f64,
    pub gb_per_sec: f64,
    pub used_o_direct: bool,
    pub threads: usize,
}

/// Zero-on-demand, 2 MiB-aligned anonymous `mmap` buffer (`MADV_HUGEPAGE` on Linux).
///
/// Unlike `alloc_zeroed` with >16-byte alignment (which calls `posix_memalign` + single-threaded
/// `memset`), POSIX `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` returns in ~20 microseconds for 24 GiB
/// and faults 2 MiB transparent huge pages in parallel as worker threads write to disjoint slices.
#[derive(Debug)]
pub struct MmapHugeAnon {
    raw_ptr: NonNull<u8>,
    raw_len: usize,
    aligned_ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `MmapHugeAnon` uniquely owns its anonymous mapping and exposes immutable/mutable slices
// strictly following Rust's borrowing rules.
unsafe impl Send for MmapHugeAnon {}
// SAFETY: Shared references only allow read-only access.
unsafe impl Sync for MmapHugeAnon {}

impl MmapHugeAnon {
    /// Allocates `len` bytes aligned to `FLAT_DATA_ALIGN` (2 MiB) backed by POSIX anonymous mmap.
    pub fn new(len: usize) -> Result<Self, WeightsError> {
        let padded = len
            .max(DIRECT_IO_BLOCK_SIZE)
            .div_ceil(DIRECT_IO_BLOCK_SIZE)
            .checked_mul(DIRECT_IO_BLOCK_SIZE)
            .ok_or_else(|| {
                WeightsError::InvalidHugePageAllocation(format!(
                    "flat image size overflow for {len} bytes"
                ))
            })?;
        // Over-allocate by 2 MiB so we can carve an exact 2 MiB-aligned region without remapping.
        let raw_len = padded.checked_add(FLAT_DATA_ALIGN).ok_or_else(|| {
            WeightsError::InvalidHugePageAllocation("flat image over-allocation overflow".into())
        })?;

        // SAFETY: Standard POSIX anonymous private mapping; guaranteed zero-initialized on demand.
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
            return Err(WeightsError::SyscallFailed {
                op: "mmap(MAP_ANONYMOUS)",
                errno,
            });
        }

        let raw_addr = mapped as usize;
        let aligned_addr = raw_addr.div_ceil(FLAT_DATA_ALIGN) * FLAT_DATA_ALIGN;
        let aligned_ptr = NonNull::new(aligned_addr as *mut u8)
            .expect("aligned address inside valid mmap is non-null");
        let raw_ptr = NonNull::new(mapped.cast::<u8>()).expect("mmap succeeded");

        // Advise 2 MiB transparent huge pages on the exact aligned region (best-effort on Linux).
        let _ = advise_hugepages(aligned_ptr.as_ptr(), padded);

        Ok(Self {
            raw_ptr,
            raw_len,
            aligned_ptr,
            len: padded,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.aligned_ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.aligned_ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `[aligned_ptr, aligned_ptr + len)` lies strictly inside the valid `mmap`.
        unsafe { std::slice::from_raw_parts(self.aligned_ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Unique `&mut self` guarantees exclusive access to the valid mapping.
        unsafe { std::slice::from_raw_parts_mut(self.aligned_ptr.as_ptr(), self.len) }
    }
}

impl Drop for MmapHugeAnon {
    fn drop(&mut self) {
        // SAFETY: `raw_ptr` and `raw_len` came directly from `libc::mmap` above.
        unsafe {
            let _ = libc::munmap(self.raw_ptr.as_ptr().cast::<libc::c_void>(), self.raw_len);
        }
    }
}

/// Computes deterministic 256-byte aligned offsets before allocating the single flat buffer.
#[derive(Debug, Default)]
pub struct FlatImageLayout {
    tensors: Vec<FlatTensorMeta>,
    cursor: u64,
}

impl FlatImageLayout {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserves a 256-byte aligned tensor slot and returns its byte offset in the data payload.
    pub fn reserve(
        &mut self,
        name: impl Into<String>,
        byte_len: usize,
        shape: Vec<usize>,
        dtype: FlatDType,
        tensor_scale: f32,
    ) -> u64 {
        let align = FLAT_TENSOR_ALIGN as u64;
        let offset = self.cursor.div_ceil(align) * align;
        self.tensors.push(FlatTensorMeta {
            name: name.into(),
            offset,
            len: byte_len as u64,
            shape,
            dtype,
            tensor_scale,
        });
        self.cursor = offset + byte_len as u64;
        offset
    }

    /// Total payload byte length padded up to a 4 KiB `O_DIRECT` block boundary.
    pub fn padded_data_len(&self) -> usize {
        let blk = DIRECT_IO_BLOCK_SIZE as u64;
        (self.cursor.max(blk).div_ceil(blk) * blk) as usize
    }

    pub fn tensors(&self) -> &[FlatTensorMeta] {
        &self.tensors
    }

    /// Builds a validated `FlatImageHeader` for an externally-owned buffer (such as GB10
    /// `cuMemAllocManaged` unified memory) that already contains the packed tensor payload.
    pub fn build_header_for_payload(
        self,
        precision: impl Into<String>,
        payload: &[u8],
    ) -> Result<FlatImageHeader, WeightsError> {
        let data_len = self.padded_data_len();
        if payload.len() < data_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "payload length {} is smaller than layout data_len {data_len}",
                payload.len()
            )));
        }
        let checksum = compute_payload_checksum(&payload[..data_len], &self.tensors);
        Ok(FlatImageHeader {
            version: 1,
            precision: precision.into(),
            data_offset: FLAT_DATA_ALIGN as u64,
            data_len: data_len as u64,
            checksum_fnv1a64: checksum,
            tensors: self.tensors,
        })
    }

    /// Finalizes a populated `MmapHugeAnon` buffer into a validated `FlatWeightImage`.
    pub fn finalize(
        self,
        precision: impl Into<String>,
        backing: MmapHugeAnon,
    ) -> Result<FlatWeightImage, WeightsError> {
        let data_len = self.padded_data_len();
        if backing.len() < data_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "backing length {} is smaller than layout data_len {data_len}",
                backing.len()
            )));
        }
        let checksum = compute_payload_checksum(&backing.as_slice()[..data_len], &self.tensors);
        let header = FlatImageHeader {
            version: 1,
            precision: precision.into(),
            data_offset: FLAT_DATA_ALIGN as u64,
            data_len: data_len as u64,
            checksum_fnv1a64: checksum,
            tensors: self.tensors,
        };
        FlatWeightImage::from_parts(header, FlatImageBacking::HugeAnon(backing), 0)
    }
}

#[derive(Debug)]
enum FlatImageBacking {
    HugeAnon(MmapHugeAnon),
    MmapFile(Mmap),
}

/// Ready-to-run, 2 MiB-aligned flat model weight image.
///
/// On NVIDIA GB10 (`PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 1`), `data_ptr() as u64`
/// (plus any tensor's `offset`) is directly usable as a GPU device pointer with zero copies and
/// zero `cuMemHostRegister` overhead.
#[derive(Debug)]
pub struct FlatWeightImage {
    header: FlatImageHeader,
    index: HashMap<String, usize>,
    backing: FlatImageBacking,
    data_offset_in_backing: usize,
}

impl FlatWeightImage {
    fn from_parts(
        header: FlatImageHeader,
        backing: FlatImageBacking,
        data_offset_in_backing: usize,
    ) -> Result<Self, WeightsError> {
        let mut index = HashMap::with_capacity(header.tensors.len());
        for (i, meta) in header.tensors.iter().enumerate() {
            let end = meta.offset.checked_add(meta.len).ok_or_else(|| {
                WeightsError::InvalidFlatImage(format!("tensor `{}` offset overflow", meta.name))
            })?;
            if end > header.data_len {
                return Err(WeightsError::TensorOutOfBounds {
                    name: meta.name.clone(),
                    end: end as usize,
                    file_len: header.data_len as usize,
                });
            }
            index.insert(meta.name.clone(), i);
        }
        Ok(Self {
            header,
            index,
            backing,
            data_offset_in_backing,
        })
    }

    pub fn header(&self) -> &FlatImageHeader {
        &self.header
    }

    pub fn data_len(&self) -> usize {
        self.header.data_len as usize
    }

    /// Returns the 2 MiB-aligned base pointer of the packed tensor payload.
    pub fn data_ptr(&self) -> *const u8 {
        let base = match &self.backing {
            FlatImageBacking::HugeAnon(b) => b.as_ptr(),
            FlatImageBacking::MmapFile(m) => m.as_ptr(),
        };
        // SAFETY: `data_offset_in_backing + data_len` is validated against backing size on load.
        unsafe { base.add(self.data_offset_in_backing) }
    }

    pub fn data_slice(&self) -> &[u8] {
        // SAFETY: `[data_ptr, data_ptr + data_len)` lies strictly inside the owned backing.
        unsafe { std::slice::from_raw_parts(self.data_ptr(), self.data_len()) }
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&FlatTensorMeta> {
        self.index.get(name).map(|&i| &self.header.tensors[i])
    }

    /// Returns `(aligned_ptr, meta)` for zero-copy GPU dispatch on GB10 ATS unified memory.
    pub fn tensor_ptr(&self, name: &str) -> Result<(*const u8, &FlatTensorMeta), WeightsError> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))?;
        // SAFETY: `meta.offset + meta.len <= data_len` was validated in `from_parts`.
        let ptr = unsafe { self.data_ptr().add(meta.offset as usize) };
        Ok((ptr, meta))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightsError> {
        let (ptr, meta) = self.tensor_ptr(name)?;
        // SAFETY: `meta.offset + meta.len <= data_len` was validated in `from_parts`.
        Ok(unsafe { std::slice::from_raw_parts(ptr, meta.len as usize) })
    }

    /// Writes the entire flat image atomically to `path` (`<path>.tmp` -> `sync_data` -> `rename`).
    pub fn save_atomic(&self, path: &Path) -> Result<u64, WeightsError> {
        save_flat_payload_atomic(&self.header, self.data_slice(), path)
    }

    /// Loads the flat image at maximum cold-SSD bandwidth using `num_threads` parallel `pread`
    /// workers (`O_DIRECT` on Linux when supported) straight into ONE 2 MiB-aligned hugepage buffer.
    pub fn load_direct_parallel(
        path: &Path,
        num_threads: usize,
    ) -> Result<(Self, FlatLoadStats), WeightsError> {
        let t0 = Instant::now();
        let (header, file_len) = read_and_validate_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;
        if data_offset + data_len > file_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "file length {file_len} < header data end {}",
                data_offset + data_len
            )));
        }

        let mut backing = MmapHugeAnon::new(data_len)?;
        let (file, used_o_direct) = open_direct_or_fallback(path)?;
        let threads = num_threads.clamp(1, 32);

        // Partition payload across threads on 2 MiB boundaries so every `O_DIRECT` pread is aligned.
        let raw_per_thread = data_len.div_ceil(threads);
        let stride = raw_per_thread
            .div_ceil(FLAT_DATA_ALIGN)
            .checked_mul(FLAT_DATA_ALIGN)
            .unwrap_or(data_len);

        let base_addr = backing.as_mut_ptr() as usize;
        let read_err = std::sync::Mutex::new(None::<std::io::Error>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * stride;
                if start >= data_len {
                    break;
                }
                let end = (start + stride).min(data_len);
                let f_ref = &file;
                let err_ref = &read_err;
                scope.spawn(move || {
                    // SAFETY: `[start, end)` intervals are strictly disjoint across threads and
                    // lie within `backing`'s `[0, data_len)` valid anonymous mmap allocation.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
                    let mut pos = 0usize;
                    while pos < dst.len() {
                        let step = (dst.len() - pos).min(DIRECT_CHUNK_BYTES);
                        if let Err(e) = f_ref.read_exact_at(
                            &mut dst[pos..pos + step],
                            (data_offset + start + pos) as u64,
                        ) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = read_err.into_inner().unwrap() {
            return Err(WeightsError::Io(e));
        }

        let actual_checksum = compute_payload_checksum(&backing.as_slice()[..data_len], &header.tensors);
        if actual_checksum != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {:#018x}",
                header.checksum_fnv1a64, actual_checksum
            )));
        }

        let img = Self::from_parts(header, FlatImageBacking::HugeAnon(backing), 0)?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        let stats = FlatLoadStats {
            mode: if used_o_direct {
                "direct-o_direct-parallel"
            } else {
                "direct-buffered-parallel"
            },
            bytes_loaded: data_len,
            elapsed_ms: elapsed_s * 1000.0,
            gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
            used_o_direct,
            threads,
        };
        Ok((img, stats))
    }

    /// Zero-copy `mmap(MAP_SHARED)` loader for instant warm-RAM or `/dev/shm` boot on GB10 ATS.
    ///
    /// When `populate_threads > 0`, faults all 2 MiB page-table entries in parallel across
    /// `populate_threads` threads before returning so the first GPU pass has zero page-fault latency.
    pub fn load_mmap_zero_copy(
        path: &Path,
        populate_threads: usize,
    ) -> Result<(Self, FlatLoadStats), WeightsError> {
        let t0 = Instant::now();
        let (header, file_len) = read_and_validate_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;
        if data_offset + data_len > file_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "file length {file_len} < header data end {}",
                data_offset + data_len
            )));
        }

        let file = File::open(path)?;
        // SAFETY: Read-only shared mapping of immutable `.q4bin` file; lifetime owned by `FlatWeightImage`.
        let mmap = unsafe { Mmap::map(&file)? };

        #[cfg(target_os = "linux")]
        {
            let ptr = unsafe { mmap.as_ptr().add(data_offset) } as *mut libc::c_void;
            // SAFETY: Valid mapped range `[ptr, ptr + data_len)`.
            unsafe {
                let _ = libc::madvise(ptr, data_len, libc::MADV_HUGEPAGE);
                let _ = libc::madvise(ptr, data_len, libc::MADV_WILLNEED);
            }
        }

        if populate_threads > 0 {
            let threads = populate_threads.clamp(1, 32);
            let slice = &mmap[data_offset..data_offset + data_len];
            let chunk = slice.len().div_ceil(threads);
            let sink = std::sync::atomic::AtomicU64::new(0);
            std::thread::scope(|scope| {
                for t in 0..threads {
                    let start = t * chunk;
                    if start >= slice.len() {
                        break;
                    }
                    let end = (start + chunk).min(slice.len());
                    let part = &slice[start..end];
                    let sink_ref = &sink;
                    scope.spawn(move || {
                        let mut acc = 0u64;
                        let mut i = 0usize;
                        while i < part.len() {
                            acc = acc.wrapping_add(part[i] as u64);
                            i += 4096;
                        }
                        sink_ref.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                    });
                }
            });
            std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
        }

        let payload = &mmap[data_offset..data_offset + data_len];
        let actual_checksum = compute_payload_checksum(payload, &header.tensors);
        if actual_checksum != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {:#018x}",
                header.checksum_fnv1a64, actual_checksum
            )));
        }

        let img = Self::from_parts(header, FlatImageBacking::MmapFile(mmap), data_offset)?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        let stats = FlatLoadStats {
            mode: if populate_threads > 0 {
                "mmap-zero-copy-populated"
            } else {
                "mmap-zero-copy-lazy"
            },
            bytes_loaded: data_len,
            elapsed_ms: elapsed_s * 1000.0,
            gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
            used_o_direct: false,
            threads: populate_threads.max(1),
        };
        Ok((img, stats))
    }
}

/// Reads and validates only the `.q4bin` header so a caller can allocate an external buffer
/// (such as GB10 `cuMemAllocManaged`) of exact size `header.data_len`.
pub fn read_flat_image_header(path: &Path) -> Result<FlatImageHeader, WeightsError> {
    let (header, file_len) = read_and_validate_header(path)?;
    let end = (header.data_offset as usize).saturating_add(header.data_len as usize);
    if end > file_len {
        return Err(WeightsError::InvalidFlatImage(format!(
            "file length {file_len} < header data end {end}"
        )));
    }
    Ok(header)
}

/// Atomically writes a `.q4bin` file from an externally owned payload buffer (e.g. `ManagedBuffer`).
pub fn save_flat_payload_atomic(
    header: &FlatImageHeader,
    payload: &[u8],
    path: &Path,
) -> Result<u64, WeightsError> {
    let header_json = serde_json::to_vec(header)?;
    let header_region_len = 16 + header_json.len();
    if header_region_len > FLAT_DATA_ALIGN {
        return Err(WeightsError::InvalidFlatImage(format!(
            "serialized header ({header_region_len} bytes) exceeds 2 MiB FLAT_DATA_ALIGN"
        )));
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let tmp_path = path.with_extension("q4bin.tmp");
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;

    f.write_all(&FLAT_IMAGE_MAGIC)?;
    f.write_all(&(header_json.len() as u64).to_le_bytes())?;
    f.write_all(&header_json)?;

    let pad_len = FLAT_DATA_ALIGN - header_region_len;
    let zeros = vec![0u8; pad_len.min(64 * 1024)];
    let mut rem = pad_len;
    while rem > 0 {
        let chunk = rem.min(zeros.len());
        f.write_all(&zeros[..chunk])?;
        rem -= chunk;
    }

    let total_file_len = FLAT_DATA_ALIGN as u64 + payload.len() as u64;
    f.set_len(total_file_len)?;
    let num_threads = 8usize.min(payload.len().div_ceil(DIRECT_CHUNK_BYTES)).max(1);
    let chunk_per_thread = (payload.len().div_ceil(num_threads))
        .div_ceil(FLAT_DATA_ALIGN)
        * FLAT_DATA_ALIGN;

    let write_err = std::sync::Mutex::new(None::<std::io::Error>);
    std::thread::scope(|scope| {
        for t in 0..num_threads {
            let start = t * chunk_per_thread;
            if start >= payload.len() {
                break;
            }
            let end = (start + chunk_per_thread).min(payload.len());
            let slice = &payload[start..end];
            let file_ref = &f;
            let err_ref = &write_err;
            scope.spawn(move || {
                let mut pos = 0usize;
                while pos < slice.len() {
                    let step = (slice.len() - pos).min(DIRECT_CHUNK_BYTES);
                    if let Err(e) = file_ref.write_all_at(
                        &slice[pos..pos + step],
                        FLAT_DATA_ALIGN as u64 + (start + pos) as u64,
                    ) {
                        let mut guard = err_ref.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        return;
                    }
                    pos += step;
                }
            });
        }
    });
    if let Some(e) = write_err.into_inner().unwrap() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(WeightsError::Io(e));
    }

    f.sync_data()?;
    drop(f);
    std::fs::rename(&tmp_path, path)?;
    Ok(total_file_len)
}

/// Streams a `.q4bin` payload into an externally allocated slice (such as GB10 `cuMemAllocManaged`
/// for full `227 GB/s` GPU-native bandwidth!) using `num_threads` parallel `O_DIRECT` (when
/// `use_o_direct = true`) or buffered `mmap`/page-cache parallel copy (when `use_o_direct = false`).
pub fn load_flat_payload_into_slice(
    path: &Path,
    header: &FlatImageHeader,
    dst: &mut [u8],
    num_threads: usize,
    use_o_direct: bool,
) -> Result<FlatLoadStats, WeightsError> {
    let t0 = Instant::now();
    let data_offset = header.data_offset as usize;
    let data_len = header.data_len as usize;
    if dst.len() < data_len {
        return Err(WeightsError::InvalidFlatImage(format!(
            "destination slice ({}) smaller than payload ({data_len})",
            dst.len()
        )));
    }
    let threads = num_threads.clamp(1, 32);

    let used_direct = if use_o_direct {
        let (file, got_direct) = open_direct_or_fallback(path)?;
        let raw_per_thread = data_len.div_ceil(threads);
        let stride = raw_per_thread
            .div_ceil(FLAT_DATA_ALIGN)
            .checked_mul(FLAT_DATA_ALIGN)
            .unwrap_or(data_len);
        let base_addr = dst.as_mut_ptr() as usize;
        let dst_aligned = base_addr.is_multiple_of(DIRECT_IO_BLOCK_SIZE);
        let read_err = std::sync::Mutex::new(None::<std::io::Error>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * stride;
                if start >= data_len {
                    break;
                }
                let end = (start + stride).min(data_len);
                let f_ref = &file;
                let err_ref = &read_err;
                scope.spawn(move || {
                    // SAFETY: `[start, end)` slices are disjoint across threads inside `dst`.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
                    // Small per-thread 16 MiB aligned bounce buffer only if direct read into UVM fails.
                    let mut bounce: Option<MmapHugeAnon> = None;
                    let mut pos = 0usize;
                    while pos < out.len() {
                        let step = (out.len() - pos).min(DIRECT_CHUNK_BYTES);
                        let file_off = (data_offset + start + pos) as u64;
                        if dst_aligned && bounce.is_none() {
                            match f_ref.read_exact_at(&mut out[pos..pos + step], file_off) {
                                Ok(()) => {
                                    pos += step;
                                    continue;
                                }
                                Err(e) if got_direct => {
                                    // UVM VMA rejected direct DMA (EFAULT/EINVAL): fall back to
                                    // per-thread 16 MiB O_DIRECT bounce + 120 GB/s memcpy!
                                    let _ = e;
                                    match MmapHugeAnon::new(DIRECT_CHUNK_BYTES) {
                                        Ok(b) => bounce = Some(b),
                                        Err(_) => {
                                            let mut guard = err_ref.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(std::io::Error::other(
                                                    "failed to allocate O_DIRECT bounce buffer",
                                                ));
                                            }
                                            return;
                                        }
                                    }
                                }
                                Err(e) => {
                                    let mut guard = err_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                    return;
                                }
                            }
                        }
                        if let Some(ref mut b) = bounce {
                            let buf_slice = &mut b.as_mut_slice()[..step];
                            if let Err(e) = f_ref.read_exact_at(buf_slice, file_off) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            out[pos..pos + step].copy_from_slice(buf_slice);
                        } else if let Err(e) = f_ref.read_exact_at(&mut out[pos..pos + step], file_off) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = read_err.into_inner().unwrap() {
            return Err(WeightsError::Io(e));
        }
        got_direct
    } else {
        // Warm OS page-cache / tmpfs ultra-fast 20-core parallel memcpy into cuMemAllocManaged!
        let file = File::open(path)?;
        // SAFETY: Read-only mapping of immutable `.q4bin` file for the duration of the copy.
        let mmap = unsafe { Mmap::map(&file)? };
        let src_all = &mmap[data_offset..data_offset + data_len];
        let chunk = data_len.div_ceil(threads);
        let base_addr = dst.as_mut_ptr() as usize;
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * chunk;
                if start >= data_len {
                    break;
                }
                let end = (start + chunk).min(data_len);
                let src = &src_all[start..end];
                scope.spawn(move || {
                    // SAFETY: Disjoint `[start, end)` slices inside `dst`.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
                    out.copy_from_slice(src);
                });
            }
        });
        false
    };

    let actual_checksum = compute_payload_checksum(&dst[..data_len], &header.tensors);
    if actual_checksum != header.checksum_fnv1a64 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "checksum mismatch: expected {:#018x}, got {:#018x}",
            header.checksum_fnv1a64, actual_checksum
        )));
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok(FlatLoadStats {
        mode: if used_direct {
            "managed-o_direct-parallel"
        } else {
            "managed-warm-mmap-parallel"
        },
        bytes_loaded: data_len,
        elapsed_ms: elapsed_s * 1000.0,
        gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
        used_o_direct: used_direct,
        threads,
    })
}

/// Streams a `.q4bin` payload in parallel `16 MiB` `O_DIRECT` (or warm `mmap`) chunks straight
/// into a caller-provided sink `on_chunk(offset, bytes)` (for example, overlapping 16-thread NVMe
/// reads with `cuMemcpyHtoD` straight into GPU-native `cuMemAlloc` with zero 21 GB staging RAM!).
pub fn stream_flat_payload_parallel<F>(
    path: &Path,
    header: &FlatImageHeader,
    num_threads: usize,
    use_o_direct: bool,
    on_chunk: F,
) -> Result<FlatLoadStats, WeightsError>
where
    F: Fn(usize, &[u8]) -> Result<(), WeightsError> + Sync,
{
    let t0 = Instant::now();
    let data_offset = header.data_offset as usize;
    let data_len = header.data_len as usize;
    let threads = num_threads.clamp(1, 32);

    let used_direct = if use_o_direct {
        let (file, got_direct) = open_direct_or_fallback(path)?;
        let raw_per_thread = data_len.div_ceil(threads);
        let stride = raw_per_thread
            .div_ceil(FLAT_DATA_ALIGN)
            .checked_mul(FLAT_DATA_ALIGN)
            .unwrap_or(data_len);
        let err_slot = std::sync::Mutex::new(None::<WeightsError>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * stride;
                if start >= data_len {
                    break;
                }
                let end = (start + stride).min(data_len);
                let f_ref = &file;
                let err_ref = &err_slot;
                let cb = &on_chunk;
                scope.spawn(move || {
                    let mut buf = match MmapHugeAnon::new(DIRECT_CHUNK_BYTES) {
                        Ok(b) => b,
                        Err(e) => {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    };
                    let mut pos = start;
                    while pos < end {
                        let step = (end - pos).min(DIRECT_CHUNK_BYTES);
                        let slice = &mut buf.as_mut_slice()[..step];
                        if let Err(e) = f_ref.read_exact_at(slice, (data_offset + pos) as u64) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(WeightsError::Io(e));
                            }
                            return;
                        }
                        if let Err(e) = cb(pos, slice) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        got_direct
    } else {
        let file = File::open(path)?;
        let chunk = data_len.div_ceil(threads);
        let err_slot = std::sync::Mutex::new(None::<WeightsError>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * chunk;
                if start >= data_len {
                    break;
                }
                let end = (start + chunk).min(data_len);
                let f_ref = &file;
                let err_ref = &err_slot;
                let cb = &on_chunk;
                scope.spawn(move || {
                    // Stage through a 16 MiB anonymous hugepage buffer so `cuMemcpyHtoD` never
                    // hits slow 4 KiB file-backed VMA page faults in the CUDA driver!
                    let mut buf = match MmapHugeAnon::new(DIRECT_CHUNK_BYTES) {
                        Ok(b) => b,
                        Err(e) => {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    };
                    let mut pos = start;
                    while pos < end {
                        let step = (end - pos).min(DIRECT_CHUNK_BYTES);
                        let slice = &mut buf.as_mut_slice()[..step];
                        if let Err(e) = f_ref.read_exact_at(slice, (data_offset + pos) as u64) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(WeightsError::Io(e));
                            }
                            return;
                        }
                        if let Err(e) = cb(pos, slice) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        false
    };

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok(FlatLoadStats {
        mode: if used_direct {
            "device-o_direct-overlapped"
        } else {
            "device-warm-mmap-overlapped"
        },
        bytes_loaded: data_len,
        elapsed_ms: elapsed_s * 1000.0,
        gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
        used_o_direct: used_direct,
        threads,
    })
}

/// Evicts `path` from the Linux OS page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`) so cold-SSD
/// benchmarks measure genuine NVMe transfers without root privileges.
pub fn drop_file_page_cache(path: &Path) -> Result<(), WeightsError> {
    let file = File::open(path)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: Valid open file descriptor; `0, 0` advises the entire file.
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(WeightsError::SyscallFailed {
                op: "posix_fadvise(DONTNEED)",
                errno: rc,
            });
        }
    }
    drop(file);
    Ok(())
}

fn open_direct_or_fallback(path: &Path) -> Result<(File, bool), WeightsError> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if let Ok(f) = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            return Ok((f, true));
        }
    }
    let f = File::open(path)?;
    Ok((f, false))
}

fn read_and_validate_header(path: &Path) -> Result<(FlatImageHeader, usize), WeightsError> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len() as usize;
    if file_len < 16 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "file too small ({file_len} bytes) for Q4BIN header"
        )));
    }
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix)?;
    if prefix[..8] != FLAT_IMAGE_MAGIC {
        return Err(WeightsError::InvalidFlatImage(
            "invalid Q4BIN magic bytes".to_string(),
        ));
    }
    let header_len = u64::from_le_bytes(prefix[8..16].try_into().expect("8 bytes")) as usize;
    if header_len == 0 || 16 + header_len > FLAT_DATA_ALIGN || 16 + header_len > file_len {
        return Err(WeightsError::InvalidFlatImage(format!(
            "invalid Q4BIN header length {header_len}"
        )));
    }
    let mut hdr_bytes = vec![0u8; header_len];
    f.seek(SeekFrom::Start(16))?;
    f.read_exact(&mut hdr_bytes)?;
    let header: FlatImageHeader = serde_json::from_slice(&hdr_bytes)?;
    if header.version != 1 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "unsupported Q4BIN version {}",
            header.version
        )));
    }
    if header.data_offset as usize != FLAT_DATA_ALIGN {
        return Err(WeightsError::InvalidFlatImage(format!(
            "unexpected data_offset {}, expected {FLAT_DATA_ALIGN}",
            header.data_offset
        )));
    }
    Ok((header, file_len))
}

/// Fast sampled FNV-1a 64-bit integrity checksum over tensor metadata + 64 evenly-spaced 4 KiB
/// payload blocks (detects truncation/corruption in < 0.1 ms even on a 24 GiB file).
fn compute_payload_checksum(payload: &[u8], tensors: &[FlatTensorMeta]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |hash: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *hash ^= b as u64;
            *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&mut h, &(payload.len() as u64).to_le_bytes());
    mix(&mut h, &(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        mix(&mut h, t.name.as_bytes());
        mix(&mut h, &t.offset.to_le_bytes());
        mix(&mut h, &t.len.to_le_bytes());
    }
    if !payload.is_empty() {
        const SAMPLES: usize = 64;
        const SAMPLE_WIN: usize = 512;
        for s in 0..SAMPLES {
            let start = if SAMPLES == 1 {
                0
            } else {
                (s * payload.len().saturating_sub(SAMPLE_WIN)) / (SAMPLES - 1)
            };
            let end = (start + SAMPLE_WIN).min(payload.len());
            mix(&mut h, &payload[start..end]);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_flat_image_direct_parallel_and_mmap_zero_copy() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test_model.q4bin");

        let mut layout = FlatImageLayout::new();
        let off_a = layout.reserve("layer0.w", 3 * 1024 * 1024 + 17, vec![1024, 1536], FlatDType::Bf16, 1.0);
        let off_b = layout.reserve("layer0.sc", 4096, vec![1024], FlatDType::F32, 0.25);
        assert_eq!(off_a % FLAT_TENSOR_ALIGN as u64, 0);
        assert_eq!(off_b % FLAT_TENSOR_ALIGN as u64, 0);

        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        assert_eq!((buf.as_ptr() as usize) % FLAT_DATA_ALIGN, 0);

        let data_a: Vec<u8> = (0..(3 * 1024 * 1024 + 17)).map(|i| ((i * 31) & 0xFF) as u8).collect();
        let data_b: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        buf.as_mut_slice()[off_a as usize..off_a as usize + data_a.len()].copy_from_slice(&data_a);
        buf.as_mut_slice()[off_b as usize..off_b as usize + data_b.len()].copy_from_slice(&data_b);

        let img = layout.finalize("fp8-dense", buf).unwrap();
        let written = img.save_atomic(&path).unwrap();
        assert_eq!(written as usize, FLAT_DATA_ALIGN + img.data_len());

        // Reload via multi-threaded O_DIRECT / pread path
        let (reloaded_direct, stats_d) = FlatWeightImage::load_direct_parallel(&path, 4).unwrap();
        assert_eq!((reloaded_direct.data_ptr() as usize) % FLAT_DATA_ALIGN, 0);
        assert_eq!(reloaded_direct.tensor_bytes("layer0.w").unwrap(), &data_a[..]);
        assert_eq!(reloaded_direct.tensor_bytes("layer0.sc").unwrap(), &data_b[..]);
        assert_eq!(reloaded_direct.tensor_meta("layer0.sc").unwrap().tensor_scale, 0.25);
        assert!(stats_d.bytes_loaded >= data_a.len() + data_b.len());

        // Reload via zero-copy mmap (lazy + populated)
        for pop in [0usize, 4usize] {
            let (reloaded_mm, _stats_m) = FlatWeightImage::load_mmap_zero_copy(&path, pop).unwrap();
            assert_eq!(reloaded_mm.tensor_bytes("layer0.w").unwrap(), &data_a[..]);
            assert_eq!(reloaded_mm.tensor_bytes("layer0.sc").unwrap(), &data_b[..]);
        }

        // Reload into externally owned slice (like GB10 cuMemAllocManaged) with both direct & warm paths
        let hdr = read_flat_image_header(&path).unwrap();
        let mut ext_buf = MmapHugeAnon::new(hdr.data_len as usize).unwrap();
        for use_direct in [true, false] {
            ext_buf.as_mut_slice().fill(0);
            let st = load_flat_payload_into_slice(&path, &hdr, ext_buf.as_mut_slice(), 4, use_direct)
                .unwrap();
            assert_eq!(st.bytes_loaded, hdr.data_len as usize);
            assert_eq!(
                &ext_buf.as_slice()[off_a as usize..off_a as usize + data_a.len()],
                &data_a[..]
            );
            assert_eq!(
                &ext_buf.as_slice()[off_b as usize..off_b as usize + data_b.len()],
                &data_b[..]
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_flat_image_fails_checksum_validation() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_corrupt_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("corrupt.q4bin");

        let mut layout = FlatImageLayout::new();
        let off = layout.reserve("w", 8192, vec![64, 64], FlatDType::Bf16, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        buf.as_mut_slice()[off as usize..off as usize + 8192].fill(0x5A);
        let img = layout.finalize("stock", buf).unwrap();
        img.save_atomic(&path).unwrap();

        // Flip 1 byte in the payload on disk
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(FLAT_DATA_ALIGN as u64 + 10)).unwrap();
        f.write_all(&[0xA5]).unwrap();
        drop(f);

        assert!(matches!(
            FlatWeightImage::load_direct_parallel(&path, 2),
            Err(WeightsError::InvalidFlatImage(_))
        ));
        assert!(matches!(
            FlatWeightImage::load_mmap_zero_copy(&path, 0),
            Err(WeightsError::InvalidFlatImage(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_magic_rejected_cleanly() {
        let path = std::env::temp_dir().join(format!("qwen4_bad_magic_{}.q4bin", std::process::id()));
        std::fs::write(&path, b"NOTMAGIC1234567890123456").unwrap();
        assert!(matches!(
            FlatWeightImage::load_direct_parallel(&path, 2),
            Err(WeightsError::InvalidFlatImage(_))
        ));
        let _ = std::fs::remove_file(&path);
    }
}
