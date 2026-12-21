use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use half::bf16;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use tracing::info;

use nemochonk_core::{FfnType, LmHeadQuant, MixerType, NemoChonkConfig};

use crate::WeightsError;
use crate::quant::{
    self, Nvfp4Matrix, convert_mxfp4_to_nvfp4, quantize_bf16_bytes_to_fp8_block32,
    quantize_bf16_bytes_to_nvfp4, swizzle_nvfp4_scales_128x4, transpose_w2_nvfp4_col_major,
};
use crate::safetensors::SafetensorsCheckpoint;

pub const MAGIC: [u8; 8] = *b"NCBIN001";
pub const DATA_ALIGN: usize = 2 * 1024 * 1024;
pub const TENSOR_ALIGN: usize = 256;
pub const DIRECT_BLOCK_SIZE: usize = 4096;
pub const DEFAULT_READERS: usize = 16;
pub const MAX_READERS: usize = 32;
pub const DEFAULT_STREAM_CHUNK_BYTES: usize = 1024 * 1024;
pub const MAX_STREAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

#[inline]
pub fn can_use_direct_io(dst_addr: usize, file_offset: u64, len: usize) -> bool {
    dst_addr.is_multiple_of(DIRECT_BLOCK_SIZE)
        && file_offset.is_multiple_of(DIRECT_BLOCK_SIZE as u64)
        && len.is_multiple_of(DIRECT_BLOCK_SIZE)
}

#[derive(Debug, Clone)]
pub struct StreamLoadOptions {
    pub num_readers: usize,
    pub chunk_bytes: usize,
    pub direct_io: bool,
    pub pin_cpus: Vec<usize>,
    pub use_fadvise_dontneed_before: bool,
    pub use_fadvise_sequential: bool,
}

impl Default for StreamLoadOptions {
    fn default() -> Self {
        Self {
            num_readers: DEFAULT_READERS,
            chunk_bytes: DEFAULT_STREAM_CHUNK_BYTES,
            direct_io: true,
            pin_cpus: Vec::new(),
            use_fadvise_dontneed_before: false,
            use_fadvise_sequential: true,
        }
    }
}

pub struct AlignedHostBuffer {
    ptr: *mut u8,
    len: usize,
    mapped_len: usize,
}

unsafe impl Send for AlignedHostBuffer {}
unsafe impl Sync for AlignedHostBuffer {}

impl AlignedHostBuffer {
    pub fn new(len: usize) -> Result<Self, WeightsError> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::dangling().as_ptr(),
                len: 0,
                mapped_len: 0,
            });
        }
        let aligned_len = align_up(len, DATA_ALIGN);
        #[cfg(unix)]
        {
            let alloc_len = aligned_len
                .checked_add(DATA_ALIGN)
                .ok_or_else(|| WeightsError::CorruptImage("buffer size overflow".into()))?;
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    alloc_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(WeightsError::Io(std::io::Error::last_os_error()));
            }
            let raw_addr = raw as usize;
            let aligned_addr = align_up(raw_addr, DATA_ALIGN);
            let lead = aligned_addr - raw_addr;
            if lead > 0 {
                unsafe {
                    let _ = libc::munmap(raw, lead);
                }
            }
            let trail = (raw_addr + alloc_len) - (aligned_addr + aligned_len);
            if trail > 0 {
                unsafe {
                    let _ = libc::munmap((aligned_addr + aligned_len) as *mut libc::c_void, trail);
                }
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = libc::madvise(
                    aligned_addr as *mut libc::c_void,
                    aligned_len,
                    libc::MADV_HUGEPAGE,
                );
            }
            Ok(Self {
                ptr: aligned_addr as *mut u8,
                len,
                mapped_len: aligned_len,
            })
        }
        #[cfg(not(unix))]
        {
            let layout = std::alloc::Layout::from_size_align(aligned_len, DATA_ALIGN)
                .map_err(|e| WeightsError::CorruptImage(e.to_string()))?;
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return Err(WeightsError::CorruptImage(
                    "aligned host buffer allocation failed".into(),
                ));
            }
            Ok(Self {
                ptr,
                len,
                mapped_len: aligned_len,
            })
        }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_hugepage_aligned(&self) -> bool {
        (self.ptr as usize).is_multiple_of(DATA_ALIGN)
    }
}

impl Drop for AlignedHostBuffer {
    fn drop(&mut self) {
        if self.mapped_len == 0 {
            return;
        }
        #[cfg(unix)]
        unsafe {
            let _ = libc::munmap(self.ptr.cast(), self.mapped_len);
        }
        #[cfg(not(unix))]
        if let Ok(layout) = std::alloc::Layout::from_size_align(self.mapped_len, DATA_ALIGN) {
            unsafe {
                std::alloc::dealloc(self.ptr, layout);
            }
        }
    }
}

struct ContiguousWatermark {
    next_contig: usize,
    chunk_bytes: usize,
    total_len: usize,
    done: Vec<bool>,
}

impl ContiguousWatermark {
    fn with_total_len(total_chunks: usize, chunk_bytes: usize, total_len: usize) -> Self {
        Self {
            next_contig: 0,
            chunk_bytes,
            total_len,
            done: vec![false; total_chunks],
        }
    }

    fn mark_done(&mut self, cid: usize) -> Option<usize> {
        if cid >= self.done.len() {
            return None;
        }
        self.done[cid] = true;
        if cid != self.next_contig {
            return None;
        }
        while self.next_contig < self.done.len() && self.done[self.next_contig] {
            self.next_contig += 1;
        }
        Some((self.next_contig * self.chunk_bytes).min(self.total_len))
    }
}

#[cfg(target_os = "linux")]
fn pin_current_thread(cpu: usize) {
    if cpu >= libc::CPU_SETSIZE as usize {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(target_os = "linux")]
fn fadvise_range(file: &File, offset: u64, len: usize, advice: libc::c_int) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        let _ = libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            advice,
        );
    }
}

pub struct ReadJob {
    pub dst_ptr: *mut u8,
    pub file_offset: u64,
    pub len: usize,
    pub tag: usize,
}

unsafe impl Send for ReadJob {}

pub struct ReadCompletion {
    pub tag: usize,
    pub file_offset: u64,
    pub len: usize,
    pub result: Result<(), WeightsError>,
}

struct PoolQueue {
    jobs: std::collections::VecDeque<ReadJob>,
    shutdown: bool,
}

pub struct DirectReadPool {
    queue: Arc<(std::sync::Mutex<PoolQueue>, std::sync::Condvar)>,
    rx: std::sync::mpsc::Receiver<ReadCompletion>,
    workers: Vec<std::thread::JoinHandle<()>>,
    readers: usize,
    opened_at: std::time::Instant,
    bytes_read: Arc<std::sync::atomic::AtomicU64>,
    fallbacks: Arc<std::sync::atomic::AtomicUsize>,
}

impl DirectReadPool {
    pub fn open(
        path: impl AsRef<Path>,
        num_readers: usize,
        direct_io: bool,
        pin_cpus: &[usize],
    ) -> Result<Self, WeightsError> {
        let path_buf = path.as_ref().to_path_buf();
        let readers = num_readers.clamp(1, MAX_READERS);
        let mut files = Vec::with_capacity(readers);
        for _ in 0..readers {
            #[cfg(target_os = "linux")]
            let pair = if direct_io {
                use std::os::unix::fs::OpenOptionsExt;
                match OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&path_buf)
                {
                    Ok(f) => (f, true),
                    Err(_) => (File::open(&path_buf)?, false),
                }
            } else {
                (File::open(&path_buf)?, false)
            };
            #[cfg(not(target_os = "linux"))]
            let pair = {
                let _ = direct_io;
                (File::open(&path_buf)?, false)
            };
            files.push(pair);
        }

        let queue = Arc::new((
            std::sync::Mutex::new(PoolQueue {
                jobs: std::collections::VecDeque::with_capacity(readers * 2),
                shutdown: false,
            }),
            std::sync::Condvar::new(),
        ));
        let (tx, rx) = std::sync::mpsc::channel();
        let bytes_read = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let fallbacks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let opened_at = std::time::Instant::now();
        let mut workers = Vec::with_capacity(readers);
        for (tid, (file, active_direct)) in files.into_iter().enumerate() {
            let queue = Arc::clone(&queue);
            let tx = tx.clone();
            let bytes_read = Arc::clone(&bytes_read);
            let fallbacks = Arc::clone(&fallbacks);
            let pin_cpu = if pin_cpus.is_empty() {
                None
            } else {
                Some(pin_cpus[tid % pin_cpus.len()])
            };
            let worker_path = path_buf.clone();
            let handle = std::thread::Builder::new()
                .name(format!("ncbin-io-{tid}"))
                .spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(cpu) = pin_cpu {
                        pin_current_thread(cpu);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = pin_cpu;
                    let mut file = file;
                    let mut active_direct = active_direct;
                    let _ = (&worker_path, &fallbacks);
                    loop {
                        let job = {
                            let (lock, cvar) = &*queue;
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while guard.jobs.is_empty() && !guard.shutdown {
                                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            if let Some(j) = guard.jobs.pop_front() {
                                j
                            } else {
                                break;
                            }
                        };
                        #[cfg(unix)]
                        let read_res = {
                            let slice =
                                unsafe { std::slice::from_raw_parts_mut(job.dst_ptr, job.len) };
                            let use_d = active_direct
                                && can_use_direct_io(
                                    job.dst_ptr as usize,
                                    job.file_offset,
                                    job.len,
                                );
                            if !use_d && active_direct {
                                active_direct = false;
                                if let Ok(f) = File::open(&worker_path) {
                                    file = f;
                                }
                            }
                            let r = file.read_exact_at(slice, job.file_offset);
                            #[cfg(target_os = "linux")]
                            let r = match r {
                                Err(ref e)
                                    if active_direct
                                        && matches!(
                                            e.raw_os_error(),
                                            Some(libc::EINVAL) | Some(libc::EFAULT)
                                        ) =>
                                {
                                    active_direct = false;
                                    fallbacks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    match File::open(&worker_path) {
                                        Ok(f) => {
                                            file = f;
                                            file.read_exact_at(slice, job.file_offset)
                                        }
                                        Err(oe) => Err(oe),
                                    }
                                }
                                other => other,
                            };
                            let _ = active_direct;
                            if r.is_ok() {
                                bytes_read.fetch_add(
                                    job.len as u64,
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                            }
                            r.map_err(WeightsError::from)
                        };
                        #[cfg(not(unix))]
                        let read_res: Result<(), WeightsError> = {
                            let _ = (&bytes_read, &fallbacks);
                            Err(WeightsError::CorruptImage(
                                "DirectReadPool requires unix FileExt::read_exact_at".into(),
                            ))
                        };
                        let _ = tx.send(ReadCompletion {
                            tag: job.tag,
                            file_offset: job.file_offset,
                            len: job.len,
                            result: read_res,
                        });
                    }
                })
                .map_err(|e| WeightsError::Io(std::io::Error::other(e)))?;
            workers.push(handle);
        }
        Ok(Self {
            queue,
            rx,
            workers,
            readers,
            opened_at,
            bytes_read,
            fallbacks,
        })
    }

    /// # Safety
    /// `job.dst_ptr` must remain valid for writes of `job.len` bytes until its `ReadCompletion` is received or this pool is dropped.
    pub unsafe fn submit(&self, job: ReadJob) -> Result<(), WeightsError> {
        let (lock, cvar) = &*self.queue;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.shutdown {
            return Err(WeightsError::CorruptImage(
                "DirectReadPool is shutting down".into(),
            ));
        }
        guard.jobs.push_back(job);
        drop(guard);
        cvar.notify_one();
        Ok(())
    }

    pub fn recv(&self) -> Result<ReadCompletion, WeightsError> {
        self.rx
            .recv()
            .map_err(|_| WeightsError::CorruptImage("DirectReadPool worker channel closed".into()))
    }
}

impl Drop for DirectReadPool {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.queue;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            cvar.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        let total = self.bytes_read.load(std::sync::atomic::Ordering::Relaxed);
        if total >= 1024 * 1024 * 1024 {
            let elapsed_s = self.opened_at.elapsed().as_secs_f64();
            info!(
                readers = self.readers,
                gib = format!("{:.2}", total as f64 / (1024.0 * 1024.0 * 1024.0)),
                elapsed_s = format!("{elapsed_s:.3}"),
                gb_s = format!("{:.2}", (total as f64 / 1e9) / elapsed_s.max(1e-6)),
                fallbacks = self.fallbacks.load(std::sync::atomic::Ordering::Relaxed),
                "DirectReadPool completed"
            );
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NcBinDType {
    Bf16,
    F32,
    U8,
    Fp8E4M3,
    Nvfp4Data,
    Nvfp4ScalesLinear,
    Nvfp4ScalesSwizzled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NcBinEntry {
    pub name: String,
    pub dtype: NcBinDType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    pub tensor_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NcBinManifest {
    pub version: u32,
    pub lm_head_quant: LmHeadQuant,
    pub include_mtp: bool,
    #[serde(default)]
    pub w2_col_major: bool,
    #[serde(default)]
    pub tp_replicated_groups: Vec<String>,
    #[serde(default)]
    pub tp_lm_head_stripe_rows: usize,
    pub data_offset: u64,
    pub data_len: u64,
    pub config: NemoChonkConfig,
    pub entries: Vec<NcBinEntry>,
}

#[derive(Debug, Clone, Copy)]
pub struct PackNcBinOptions {
    pub lm_head_quant: LmHeadQuant,
    pub include_mtp: bool,
    pub pretranspose_w2: bool,
}

pub struct NcBinBuilder {
    file: File,
    cursor: u64,
    entries: Vec<NcBinEntry>,
    tp_replicated_groups: Vec<String>,
    tp_lm_head_stripe_rows: usize,
}

impl NcBinBuilder {
    pub fn create(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)?;
        file.seek(SeekFrom::Start(DATA_ALIGN as u64))?;
        Ok(Self {
            file,
            cursor: 0,
            entries: Vec::new(),
            tp_replicated_groups: Vec::new(),
            tp_lm_head_stripe_rows: 0,
        })
    }

    pub fn set_tp_replicated_groups(&mut self, groups: Vec<String>) {
        self.tp_replicated_groups = groups;
    }

    pub fn set_tp_lm_head_stripe_rows(&mut self, stripe_rows: usize) {
        self.tp_lm_head_stripe_rows = stripe_rows;
    }

    pub fn push_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: NcBinDType,
        shape: Vec<usize>,
        bytes: &[u8],
        tensor_scale: f32,
    ) -> Result<(), WeightsError> {
        let aligned = align_up(self.cursor as usize, TENSOR_ALIGN) as u64;
        if aligned > self.cursor {
            let pad = vec![0u8; (aligned - self.cursor) as usize];
            self.file.write_all(&pad)?;
            self.cursor = aligned;
        }
        let offset = self.cursor;
        self.file.write_all(bytes)?;
        self.cursor += bytes.len() as u64;
        self.entries.push(NcBinEntry {
            name: name.into(),
            dtype,
            shape,
            offset,
            nbytes: bytes.len() as u64,
            tensor_scale,
        });
        Ok(())
    }

    pub fn push_tensor_streaming<F>(
        &mut self,
        name: impl Into<String>,
        dtype: NcBinDType,
        shape: Vec<usize>,
        nbytes: u64,
        tensor_scale: f32,
        write_body: F,
    ) -> Result<(), WeightsError>
    where
        F: FnOnce(&mut File) -> Result<(), WeightsError>,
    {
        let name = name.into();
        let aligned = align_up(self.cursor as usize, TENSOR_ALIGN) as u64;
        if aligned > self.cursor {
            let pad = vec![0u8; (aligned - self.cursor) as usize];
            self.file.write_all(&pad)?;
            self.cursor = aligned;
        }
        let offset = self.cursor;
        let before = DATA_ALIGN as u64 + offset;
        let pos = self.file.stream_position()?;
        if pos != before {
            return Err(WeightsError::CorruptImage(format!(
                "streaming writer cursor mismatch for '{name}': at {pos}, expected {before}"
            )));
        }
        write_body(&mut self.file)?;
        let after = self.file.stream_position()?;
        if after != before + nbytes {
            return Err(WeightsError::CorruptImage(format!(
                "streaming tensor '{name}' wrote {} bytes, expected {nbytes}",
                after.saturating_sub(before)
            )));
        }
        self.cursor += nbytes;
        self.entries.push(NcBinEntry {
            name,
            dtype,
            shape,
            offset,
            nbytes,
            tensor_scale,
        });
        Ok(())
    }

    pub fn push_nvfp4_dense(
        &mut self,
        prefix: &str,
        mat: &Nvfp4Matrix,
    ) -> Result<(), WeightsError> {
        let k_blocks = mat.cols / quant::NVFP4_GROUP_SIZE;
        self.push_tensor(
            format!("{prefix}.u8"),
            NcBinDType::Nvfp4Data,
            vec![mat.rows, mat.cols / 2],
            &mat.data,
            mat.tensor_scale,
        )?;
        self.push_tensor(
            format!("{prefix}.sc"),
            NcBinDType::Nvfp4ScalesLinear,
            vec![mat.rows, k_blocks],
            &mat.scales,
            mat.tensor_scale,
        )?;
        let swz = swizzle_nvfp4_scales_128x4(&mat.scales, mat.rows, k_blocks);
        self.push_tensor(
            format!("{prefix}.sc_swz"),
            NcBinDType::Nvfp4ScalesSwizzled,
            vec![swz.len()],
            &swz,
            mat.tensor_scale,
        )?;
        Ok(())
    }

    pub fn finish(
        self,
        config: NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        include_mtp: bool,
    ) -> Result<NcBinManifest, WeightsError> {
        self.finish_with_layout(config, lm_head_quant, include_mtp, false)
    }

    pub fn finish_with_layout(
        mut self,
        config: NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        include_mtp: bool,
        w2_col_major: bool,
    ) -> Result<NcBinManifest, WeightsError> {
        let padded_len = align_up(self.cursor as usize, DIRECT_BLOCK_SIZE) as u64;
        if padded_len > self.cursor {
            let pad = vec![0u8; (padded_len - self.cursor) as usize];
            self.file.write_all(&pad)?;
            self.cursor = padded_len;
        }
        let manifest = NcBinManifest {
            version: 1,
            lm_head_quant,
            include_mtp,
            w2_col_major,
            tp_replicated_groups: self.tp_replicated_groups,
            tp_lm_head_stripe_rows: self.tp_lm_head_stripe_rows,
            data_offset: DATA_ALIGN as u64,
            data_len: self.cursor,
            config,
            entries: self.entries,
        };
        let header_json = serde_json::to_vec(&manifest)?;
        if 16 + header_json.len() > DATA_ALIGN {
            return Err(WeightsError::CorruptImage(format!(
                "manifest JSON {} B exceeds 2 MiB header region",
                header_json.len()
            )));
        }
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&MAGIC)?;
        self.file
            .write_all(&(header_json.len() as u64).to_le_bytes())?;
        self.file.write_all(&header_json)?;
        let rem = DATA_ALIGN - 16 - header_json.len();
        if rem > 0 {
            let zeros = vec![0u8; rem.min(65536)];
            let mut left = rem;
            while left > 0 {
                let n = left.min(zeros.len());
                self.file.write_all(&zeros[..n])?;
                left -= n;
            }
        }
        self.file.flush()?;
        Ok(manifest)
    }
}

fn concat_bf16_rows(
    ckpt: &SafetensorsCheckpoint,
    names: &[String],
) -> Result<(usize, usize, Vec<u8>), WeightsError> {
    let mut total_rows = 0usize;
    let mut cols = 0usize;
    let mut buf = Vec::new();
    for name in names {
        let (sh, bytes) = ckpt.read_bf16_bytes(name)?;
        if sh.len() != 2 {
            return Err(WeightsError::InvalidTensor {
                name: name.clone(),
                reason: format!("expected 2D matrix, got {sh:?}"),
            });
        }
        if cols == 0 {
            cols = sh[1];
        } else if cols != sh[1] {
            return Err(WeightsError::InvalidTensor {
                name: name.clone(),
                reason: format!("col mismatch {} != {cols}", sh[1]),
            });
        }
        total_rows += sh[0];
        buf.extend_from_slice(&bytes);
    }
    Ok((total_rows, cols, buf))
}

fn read_f32_le_bytes(
    ckpt: &SafetensorsCheckpoint,
    name: &str,
) -> Result<(Vec<usize>, Vec<u8>), WeightsError> {
    let (sh, vals) = ckpt.read_f32(name)?;
    let bytes: Vec<u8> = bytemuck::cast_slice(&vals).to_vec();
    Ok((sh, bytes))
}

pub fn pack_checkpoint_to_ncbin(
    model_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    lm_head_quant: LmHeadQuant,
    include_mtp: bool,
) -> Result<NcBinManifest, WeightsError> {
    pack_checkpoint_to_ncbin_with_opts(
        model_dir,
        out_path,
        PackNcBinOptions {
            lm_head_quant,
            include_mtp,
            pretranspose_w2: false,
        },
    )
}

pub fn pack_checkpoint_to_ncbin_with_opts(
    model_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    opts: PackNcBinOptions,
) -> Result<NcBinManifest, WeightsError> {
    let lm_head_quant = opts.lm_head_quant;
    let include_mtp = opts.include_mtp;
    let pretranspose_w2 = opts.pretranspose_w2;
    let model_dir = model_dir.as_ref();
    let params_raw = std::fs::read_to_string(model_dir.join("params.json"))?;
    let cfg = NemoChonkConfig::from_params_json(&params_raw)
        .map_err(|e| WeightsError::CorruptImage(e.to_string()))?;
    let ckpt = SafetensorsCheckpoint::open(model_dir)?;
    let mut builder = NcBinBuilder::create(out_path)?;

    info!(
        blocks = cfg.blocks.len(),
        gdp = cfg.num_gdp_blocks(),
        dsa = cfg.num_dsa_blocks(),
        moe = cfg.num_moe_blocks(),
        "packing NemoChonk checkpoint to NVFP4 .ncbin"
    );

    let (emb_sh, emb_bytes) = ckpt.read_bf16_bytes("tok_embeddings.weight")?;
    builder.push_tensor("tok_embeddings", NcBinDType::Bf16, emb_sh, &emb_bytes, 1.0)?;
    drop(emb_bytes);

    let (ro_sh, ro_bytes) = read_f32_le_bytes(&ckpt, "wide_residual_readout.read_logit")?;
    builder.push_tensor(
        "wide_residual_readout",
        NcBinDType::F32,
        ro_sh,
        &ro_bytes,
        1.0,
    )?;
    let (n_sh, n_bytes) = read_f32_le_bytes(&ckpt, "norm.weight")?;
    builder.push_tensor("final_norm", NcBinDType::F32, n_sh, &n_bytes, 1.0)?;

    let (lm_sh, lm_bytes) = ckpt.read_bf16_bytes("output.weight")?;
    let (lm_rows, lm_cols) = (lm_sh[0], lm_sh[1]);
    match lm_head_quant {
        LmHeadQuant::Bf16 => {
            builder.push_tensor("lm_head.bf16", NcBinDType::Bf16, lm_sh, &lm_bytes, 1.0)?;
        }
        LmHeadQuant::Fp8TargetNvfp4Draft => {
            let (fp8_u8, fp8_sc) = quantize_bf16_bytes_to_fp8_block32(&lm_bytes, lm_rows, lm_cols)?;
            builder.push_tensor(
                "lm_head.fp8_u8",
                NcBinDType::Fp8E4M3,
                vec![lm_rows, lm_cols],
                &fp8_u8,
                1.0,
            )?;
            builder.push_tensor(
                "lm_head.fp8_sc",
                NcBinDType::F32,
                vec![lm_rows, lm_cols / quant::FP8_BLOCK_SIZE],
                bytemuck::cast_slice(&fp8_sc),
                1.0,
            )?;
            let nv = quantize_bf16_bytes_to_nvfp4(&lm_bytes, lm_rows, lm_cols)?;
            builder.push_nvfp4_dense("lm_head_draft.nvfp4", &nv)?;
        }
        LmHeadQuant::Nvfp4 => {
            let nv = quantize_bf16_bytes_to_nvfp4(&lm_bytes, lm_rows, lm_cols)?;
            builder.push_nvfp4_dense("lm_head.nvfp4", &nv)?;
        }
    }
    drop(lm_bytes);

    for blk in &cfg.blocks {
        let b = blk.block_idx;
        let ms = blk.mixer_sublayer;
        let bp = format!("b{b}");

        let (sh, bytes) = read_f32_le_bytes(
            &ckpt,
            &format!("layers.{ms}.attention_connection.reader.read_logit"),
        )?;
        builder.push_tensor(
            format!("{bp}.attn_read_logit"),
            NcBinDType::F32,
            sh,
            &bytes,
            1.0,
        )?;
        let (sh, bytes) = read_f32_le_bytes(
            &ckpt,
            &format!("layers.{ms}.attention_connection.writer.write_logit"),
        )?;
        builder.push_tensor(
            format!("{bp}.attn_write_logit"),
            NcBinDType::F32,
            sh,
            &bytes,
            1.0,
        )?;
        let (sh, bytes) = read_f32_le_bytes(
            &ckpt,
            &format!("layers.{ms}.attention_connection.writer.discount.retention_logit"),
        )?;
        builder.push_tensor(
            format!("{bp}.attn_ret_logit"),
            NcBinDType::F32,
            sh,
            &bytes,
            1.0,
        )?;
        let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention_norm.weight"))?;
        builder.push_tensor(format!("{bp}.attn_norm"), NcBinDType::F32, sh, &bytes, 1.0)?;

        match blk.mixer {
            MixerType::GdpLinear => {
                let names = vec![
                    format!("layers.{ms}.attention.wq.weight"),
                    format!("layers.{ms}.attention.wk.weight"),
                    format!("layers.{ms}.attention.wv.weight"),
                    format!("layers.{ms}.attention.wo_gate.weight"),
                ];
                let (rows, cols, bf16_all) = concat_bf16_rows(&ckpt, &names)?;
                let nv = quantize_bf16_bytes_to_nvfp4(&bf16_all, rows, cols)?;
                builder.push_nvfp4_dense(&format!("{bp}.gdp.wqkv_gate"), &nv)?;

                let (wo_sh, wo_bf16) =
                    ckpt.read_bf16_bytes(&format!("layers.{ms}.attention.wo.weight"))?;
                let wo_nv = quantize_bf16_bytes_to_nvfp4(&wo_bf16, wo_sh[0], wo_sh[1])?;
                builder.push_nvfp4_dense(&format!("{bp}.gdp.wo"), &wo_nv)?;

                let db_names = vec![
                    format!("layers.{ms}.attention.w_decay.weight"),
                    format!("layers.{ms}.attention.w_beta.weight"),
                ];
                let (db_r, db_c, db_bf16) = concat_bf16_rows(&ckpt, &db_names)?;
                builder.push_tensor(
                    format!("{bp}.gdp.w_decay_beta"),
                    NcBinDType::Bf16,
                    vec![db_r, db_c],
                    &db_bf16,
                    1.0,
                )?;

                let conv_names = vec![
                    format!("layers.{ms}.attention.q_conv1d.weight"),
                    format!("layers.{ms}.attention.k_conv1d.weight"),
                    format!("layers.{ms}.attention.v_conv1d.weight"),
                ];
                let (c_rows, c_k, c_bf16) = concat_bf16_rows(&ckpt, &conv_names)?;
                let mut tap_major = vec![0.0f32; c_k * c_rows];
                for ch in 0..c_rows {
                    for tap in 0..c_k {
                        let off = (ch * c_k + tap) * 2;
                        let v = bf16::from_bits(u16::from_le_bytes([c_bf16[off], c_bf16[off + 1]]))
                            .to_f32();
                        tap_major[tap * c_rows + ch] = v;
                    }
                }
                builder.push_tensor(
                    format!("{bp}.gdp.conv1d"),
                    NcBinDType::F32,
                    vec![c_k, c_rows],
                    bytemuck::cast_slice(&tap_major),
                    1.0,
                )?;

                let (sh, bytes) =
                    read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention.decay.A_log"))?;
                builder.push_tensor(format!("{bp}.gdp.a_log"), NcBinDType::F32, sh, &bytes, 1.0)?;
                let (sh, bytes) =
                    read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention.decay.dt_bias"))?;
                builder.push_tensor(
                    format!("{bp}.gdp.dt_bias"),
                    NcBinDType::F32,
                    sh,
                    &bytes,
                    1.0,
                )?;
                let (sh, bytes) =
                    read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention.o_norm.weight"))?;
                builder.push_tensor(
                    format!("{bp}.gdp.o_norm"),
                    NcBinDType::F32,
                    sh,
                    &bytes,
                    1.0,
                )?;
            }
            MixerType::DsaSparseMqa => {
                pack_dsa_attention(
                    &ckpt,
                    &mut builder,
                    &format!("layers.{ms}.attention"),
                    &format!("{bp}.dsa"),
                    blk.has_indexer,
                )?;
            }
        }

        if let Some(fs) = blk.ffn_sublayer {
            let fsrc = if blk.ffn == FfnType::LatentMoe {
                ms
            } else {
                fs
            };
            let (sh, bytes) = read_f32_le_bytes(
                &ckpt,
                &format!("layers.{fsrc}.ffn_connection.reader.read_logit"),
            )?;
            builder.push_tensor(
                format!("{bp}.ffn_read_logit"),
                NcBinDType::F32,
                sh,
                &bytes,
                1.0,
            )?;
            let (sh, bytes) = read_f32_le_bytes(
                &ckpt,
                &format!("layers.{fsrc}.ffn_connection.writer.write_logit"),
            )?;
            builder.push_tensor(
                format!("{bp}.ffn_write_logit"),
                NcBinDType::F32,
                sh,
                &bytes,
                1.0,
            )?;
            let (sh, bytes) = read_f32_le_bytes(
                &ckpt,
                &format!("layers.{fsrc}.ffn_connection.writer.discount.retention_logit"),
            )?;
            builder.push_tensor(
                format!("{bp}.ffn_ret_logit"),
                NcBinDType::F32,
                sh,
                &bytes,
                1.0,
            )?;
            let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{fsrc}.ffn_norm.weight"))?;
            builder.push_tensor(format!("{bp}.ffn_norm"), NcBinDType::F32, sh, &bytes, 1.0)?;

            match blk.ffn {
                FfnType::Dense => {
                    let (sh1, b1) =
                        ckpt.read_bf16_bytes(&format!("layers.{fsrc}.ffn.ffn.w1.weight"))?;
                    let nv1 = quantize_bf16_bytes_to_nvfp4(&b1, sh1[0], sh1[1])?;
                    builder.push_nvfp4_dense(&format!("{bp}.dense.w1"), &nv1)?;

                    let (sh2, b2) =
                        ckpt.read_bf16_bytes(&format!("layers.{fsrc}.ffn.ffn.w2.weight"))?;
                    let nv2 = quantize_bf16_bytes_to_nvfp4(&b2, sh2[0], sh2[1])?;
                    builder.push_nvfp4_dense(&format!("{bp}.dense.w2"), &nv2)?;
                }
                FfnType::LatentMoe => {
                    let (sh, bytes) = read_f32_le_bytes(
                        &ckpt,
                        &format!("layers.{fsrc}.shortcut_moe_reader.read_logit"),
                    )?;
                    builder.push_tensor(
                        format!("{bp}.moe.shortcut_read_logit"),
                        NcBinDType::F32,
                        sh,
                        &bytes,
                        1.0,
                    )?;
                    pack_latent_moe(
                        &ckpt,
                        &mut builder,
                        &format!("layers.{fsrc}"),
                        &format!("{bp}.moe"),
                        MoePackSpec {
                            num_experts: cfg.moe_num_experts,
                            inter_dim: cfg.moe_expert_hidden_dim,
                            latent_dim: cfg.moe_expert_latent_dim,
                            pretranspose_w2,
                        },
                    )?;
                }
                FfnType::None => {}
            }
        }
        if b % 8 == 7 || b == cfg.blocks.len() - 1 {
            info!(
                block = b + 1,
                total = cfg.blocks.len(),
                "packed block group"
            );
        }
    }

    if include_mtp && cfg.mtp_num_layers > 0 {
        info!("packing native sequential MTP (depth=3) layer");
        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_norm_e.weight")?;
        builder.push_tensor("mtp.norm_e", NcBinDType::F32, sh, &b, 1.0)?;
        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_norm_h.weight")?;
        builder.push_tensor("mtp.norm_h", NcBinDType::F32, sh, &b, 1.0)?;
        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_norm.weight")?;
        builder.push_tensor("mtp.norm", NcBinDType::F32, sh, &b, 1.0)?;

        let (lin_sh, lin_bf16) = ckpt.read_bf16_bytes("mtp_linear.weight")?;
        let lin_nv = quantize_bf16_bytes_to_nvfp4(&lin_bf16, lin_sh[0], lin_sh[1])?;
        builder.push_nvfp4_dense("mtp.linear", &lin_nv)?;

        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_layers.0.attention_norm.weight")?;
        builder.push_tensor("mtp.l0.attn_norm", NcBinDType::F32, sh, &b, 1.0)?;
        pack_dsa_attention(
            &ckpt,
            &mut builder,
            "mtp_layers.0.attention",
            "mtp.l0.dsa",
            true,
        )?;

        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_layers.0.ffn_norm.weight")?;
        builder.push_tensor("mtp.l0.ffn_norm", NcBinDType::F32, sh, &b, 1.0)?;
        pack_latent_moe(
            &ckpt,
            &mut builder,
            "mtp_layers.0",
            "mtp.l0.moe",
            MoePackSpec {
                num_experts: cfg.moe_num_experts,
                inter_dim: cfg.moe_expert_hidden_dim,
                latent_dim: cfg.moe_expert_latent_dim,
                pretranspose_w2,
            },
        )?;
    }

    builder.finish_with_layout(cfg, lm_head_quant, include_mtp, pretranspose_w2)
}

fn pack_dsa_attention(
    ckpt: &SafetensorsCheckpoint,
    builder: &mut NcBinBuilder,
    src_prefix: &str,
    dst_prefix: &str,
    has_indexer: bool,
) -> Result<(), WeightsError> {
    let qkv_names = vec![
        format!("{src_prefix}.wq.weight"),
        format!("{src_prefix}.wk.weight"),
        format!("{src_prefix}.wv.weight"),
    ];
    let (r, c, qkv_bf16) = concat_bf16_rows(ckpt, &qkv_names)?;
    let qkv_nv = quantize_bf16_bytes_to_nvfp4(&qkv_bf16, r, c)?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.wqkv"), &qkv_nv)?;

    let (wo_sh, wo_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.wo.weight"))?;
    let wo_nv = quantize_bf16_bytes_to_nvfp4(&wo_bf16, wo_sh[0], wo_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.wo"), &wo_nv)?;

    if has_indexer {
        let (sh, b) =
            read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.q_input_norm.weight"))?;
        builder.push_tensor(
            format!("{dst_prefix}.idx_q_norm_w"),
            NcBinDType::F32,
            sh,
            &b,
            1.0,
        )?;
        let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.q_input_norm.bias"))?;
        builder.push_tensor(
            format!("{dst_prefix}.idx_q_norm_b"),
            NcBinDType::F32,
            sh,
            &b,
            1.0,
        )?;
        let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.k_norm.weight"))?;
        builder.push_tensor(
            format!("{dst_prefix}.idx_k_norm_w"),
            NcBinDType::F32,
            sh,
            &b,
            1.0,
        )?;
        let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.k_norm.bias"))?;
        builder.push_tensor(
            format!("{dst_prefix}.idx_k_norm_b"),
            NcBinDType::F32,
            sh,
            &b,
            1.0,
        )?;

        let (qb_sh, qb_bf16) =
            ckpt.read_bf16_bytes(&format!("{src_prefix}.indexer.wq_b.weight"))?;
        let qb_nv = quantize_bf16_bytes_to_nvfp4(&qb_bf16, qb_sh[0], qb_sh[1])?;
        builder.push_nvfp4_dense(&format!("{dst_prefix}.idx_wq_b"), &qb_nv)?;

        let kw_names = vec![
            format!("{src_prefix}.indexer.wk.weight"),
            format!("{src_prefix}.indexer.weights_proj.weight"),
        ];
        let (kw_r, kw_c, kw_bf16) = concat_bf16_rows(ckpt, &kw_names)?;
        builder.push_tensor(
            format!("{dst_prefix}.idx_wk_wproj"),
            NcBinDType::Bf16,
            vec![kw_r, kw_c],
            &kw_bf16,
            1.0,
        )?;
    }
    Ok(())
}

struct MoePackSpec {
    num_experts: usize,
    inter_dim: usize,
    latent_dim: usize,
    pretranspose_w2: bool,
}

fn pack_latent_moe(
    ckpt: &SafetensorsCheckpoint,
    builder: &mut NcBinBuilder,
    src_prefix: &str,
    dst_prefix: &str,
    spec: MoePackSpec,
) -> Result<(), WeightsError> {
    let MoePackSpec {
        num_experts,
        inter_dim,
        latent_dim,
        pretranspose_w2,
    } = spec;
    let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.shortcut_moe_pre_norm.weight"))?;
    builder.push_tensor(
        format!("{dst_prefix}.shortcut_norm"),
        NcBinDType::F32,
        sh,
        &b,
        1.0,
    )?;

    let (g_sh, g_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.gate.weight"))?;
    builder.push_tensor(
        format!("{dst_prefix}.gate"),
        NcBinDType::Bf16,
        g_sh,
        &g_bf16,
        1.0,
    )?;
    let (rb_sh, rb_f32) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.router_biases"))?;
    builder.push_tensor(
        format!("{dst_prefix}.router_biases"),
        NcBinDType::F32,
        rb_sh,
        &rb_f32,
        1.0,
    )?;

    let (dn_sh, dn_bf16) =
        ckpt.read_bf16_bytes(&format!("{src_prefix}.routed_expert_down_proj.weight"))?;
    let dn_nv = quantize_bf16_bytes_to_nvfp4(&dn_bf16, dn_sh[0], dn_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.latent_down"), &dn_nv)?;

    let (rn_sh, rn_f32) =
        read_f32_le_bytes(ckpt, &format!("{src_prefix}.routed_expert_norm.weight"))?;
    builder.push_tensor(
        format!("{dst_prefix}.latent_norm"),
        NcBinDType::F32,
        rn_sh,
        &rn_f32,
        1.0,
    )?;

    let (up_sh, up_bf16) =
        ckpt.read_bf16_bytes(&format!("{src_prefix}.routed_expert_up_proj.weight"))?;
    let up_nv = quantize_bf16_bytes_to_nvfp4(&up_bf16, up_sh[0], up_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.latent_up"), &up_nv)?;

    let (sw1_sh, sw1_bf16) =
        ckpt.read_bf16_bytes(&format!("{src_prefix}.shared_experts.w1.weight"))?;
    let sw1_nv = quantize_bf16_bytes_to_nvfp4(&sw1_bf16, sw1_sh[0], sw1_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.shared_w1"), &sw1_nv)?;

    let (sw2_sh, sw2_bf16) =
        ckpt.read_bf16_bytes(&format!("{src_prefix}.shared_experts.w2.weight"))?;
    let sw2_nv = quantize_bf16_bytes_to_nvfp4(&sw2_bf16, sw2_sh[0], sw2_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.shared_w2"), &sw2_nv)?;

    let w1_data_each = inter_dim * (latent_dim / 2);
    let w1_sc_each = inter_dim * (latent_dim / quant::NVFP4_GROUP_SIZE);
    let w2_data_each = if pretranspose_w2 {
        inter_dim * (latent_dim / 2)
    } else {
        latent_dim * (inter_dim / 2)
    };
    let w2_sc_each = if pretranspose_w2 {
        inter_dim * (latent_dim / quant::NVFP4_GROUP_SIZE)
    } else {
        latent_dim * (inter_dim / quant::NVFP4_GROUP_SIZE)
    };

    let mut w1_u8 = vec![0u8; num_experts * w1_data_each];
    let mut w1_sc = vec![0u8; num_experts * w1_sc_each];
    let mut w1_ts = vec![0.0f32; num_experts];
    let mut w2_u8 = vec![0u8; num_experts * w2_data_each];
    let mut w2_sc = vec![0u8; num_experts * w2_sc_each];
    let mut w2_ts = vec![0.0f32; num_experts];

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(num_experts.max(1));
    let per_t = num_experts.div_ceil(nthreads);

    std::thread::scope(|s| -> Result<(), WeightsError> {
        let mut hs = Vec::with_capacity(nthreads);
        for (t, (((((c1d, c1s), c1t), c2d), c2s), c2t)) in w1_u8
            .chunks_mut(per_t * w1_data_each)
            .zip(w1_sc.chunks_mut(per_t * w1_sc_each))
            .zip(w1_ts.chunks_mut(per_t))
            .zip(w2_u8.chunks_mut(per_t * w2_data_each))
            .zip(w2_sc.chunks_mut(per_t * w2_sc_each))
            .zip(w2_ts.chunks_mut(per_t))
            .enumerate()
        {
            let e0 = t * per_t;
            let count = c1t.len();
            hs.push(s.spawn(move || -> Result<(), WeightsError> {
                for local in 0..count {
                    let e = e0 + local;
                    let w1_raw = ckpt.tensor(&format!("{src_prefix}.experts.{e}.w1.weight"))?;
                    let w1_scl =
                        ckpt.tensor(&format!("{src_prefix}.experts.{e}.w1.weight_scale"))?;
                    let nv1 =
                        convert_mxfp4_to_nvfp4(w1_raw.bytes, w1_scl.bytes, inter_dim, latent_dim)?;
                    c1d[local * w1_data_each..(local + 1) * w1_data_each]
                        .copy_from_slice(&nv1.data);
                    c1s[local * w1_sc_each..(local + 1) * w1_sc_each].copy_from_slice(&nv1.scales);
                    c1t[local] = nv1.tensor_scale;

                    let w2_raw = ckpt.tensor(&format!("{src_prefix}.experts.{e}.w2.weight"))?;
                    let w2_scl =
                        ckpt.tensor(&format!("{src_prefix}.experts.{e}.w2.weight_scale"))?;
                    let nv2 =
                        convert_mxfp4_to_nvfp4(w2_raw.bytes, w2_scl.bytes, latent_dim, inter_dim)?;
                    if pretranspose_w2 {
                        let (tr_u8, tr_sc) = transpose_w2_nvfp4_col_major(
                            &nv2.data,
                            &nv2.scales,
                            latent_dim,
                            inter_dim,
                        )?;
                        c2d[local * w2_data_each..(local + 1) * w2_data_each]
                            .copy_from_slice(&tr_u8);
                        c2s[local * w2_sc_each..(local + 1) * w2_sc_each].copy_from_slice(&tr_sc);
                    } else {
                        c2d[local * w2_data_each..(local + 1) * w2_data_each]
                            .copy_from_slice(&nv2.data);
                        c2s[local * w2_sc_each..(local + 1) * w2_sc_each]
                            .copy_from_slice(&nv2.scales);
                    }
                    c2t[local] = nv2.tensor_scale;
                }
                Ok(())
            }));
        }
        for h in hs {
            h.join().map_err(|_| {
                WeightsError::CorruptImage("expert packer thread panicked".into())
            })??;
        }
        Ok(())
    })?;

    builder.push_tensor(
        format!("{dst_prefix}.w1_u8"),
        NcBinDType::Nvfp4Data,
        vec![num_experts, inter_dim, latent_dim / 2],
        &w1_u8,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w1_sc"),
        NcBinDType::Nvfp4ScalesLinear,
        vec![num_experts, inter_dim, latent_dim / quant::NVFP4_GROUP_SIZE],
        &w1_sc,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w1_ts"),
        NcBinDType::F32,
        vec![num_experts],
        bytemuck::cast_slice(&w1_ts),
        1.0,
    )?;
    let (w2_u8_shape, w2_sc_shape) = if pretranspose_w2 {
        (
            vec![num_experts, inter_dim, latent_dim / 2],
            vec![num_experts, inter_dim, latent_dim / quant::NVFP4_GROUP_SIZE],
        )
    } else {
        (
            vec![num_experts, latent_dim, inter_dim / 2],
            vec![num_experts, latent_dim, inter_dim / quant::NVFP4_GROUP_SIZE],
        )
    };
    builder.push_tensor(
        format!("{dst_prefix}.w2_u8"),
        NcBinDType::Nvfp4Data,
        w2_u8_shape,
        &w2_u8,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w2_sc"),
        NcBinDType::Nvfp4ScalesLinear,
        w2_sc_shape,
        &w2_sc,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w2_ts"),
        NcBinDType::F32,
        vec![num_experts],
        bytemuck::cast_slice(&w2_ts),
        1.0,
    )?;
    Ok(())
}

pub struct NcBinReader {
    path: std::path::PathBuf,
    manifest: NcBinManifest,
    index: HashMap<String, usize>,
}

impl NcBinReader {
    pub fn open_manifest(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let path = path.as_ref().to_path_buf();
        #[cfg(unix)]
        let file = File::open(&path)?;
        #[cfg(not(unix))]
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        let mut hdr = [0u8; 16];
        #[cfg(unix)]
        file.read_exact_at(&mut hdr, 0)?;
        #[cfg(not(unix))]
        {
            use std::io::Read;
            file.read_exact(&mut hdr)?;
        }
        if hdr[0..8] != MAGIC {
            return Err(WeightsError::CorruptImage("bad NCBIN001 magic".into()));
        }
        let hlen_u64 = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if 16u64.saturating_add(hlen_u64) > file_len {
            return Err(WeightsError::CorruptImage(format!(
                "manifest length {hlen_u64} exceeds file size {file_len}"
            )));
        }
        let hlen = hlen_u64 as usize;
        let mut json_buf = vec![0u8; hlen];
        #[cfg(unix)]
        file.read_exact_at(&mut json_buf, 16)?;
        #[cfg(not(unix))]
        {
            use std::io::Read;
            file.read_exact(&mut json_buf)?;
        }
        let manifest: NcBinManifest = serde_json::from_slice(&json_buf)?;
        let index = manifest
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.name.clone(), i))
            .collect();
        Ok(Self {
            path,
            manifest,
            index,
        })
    }

    pub fn manifest(&self) -> &NcBinManifest {
        &self.manifest
    }

    pub fn entry(&self, name: &str) -> Result<&NcBinEntry, WeightsError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
        Ok(&self.manifest.entries[idx])
    }

    pub fn mmap(&self) -> Result<Mmap, WeightsError> {
        let file = File::open(&self.path)?;
        Ok(unsafe { Mmap::map(&file)? })
    }

    pub fn open_payload_file(&self) -> Result<File, WeightsError> {
        Ok(File::open(&self.path)?)
    }

    pub fn read_entry_range(
        &self,
        file: &File,
        entry: &NcBinEntry,
        rel_off: u64,
        dst: &mut [u8],
    ) -> Result<(), WeightsError> {
        let end = rel_off.checked_add(dst.len() as u64).ok_or_else(|| {
            WeightsError::CorruptImage(format!(
                "entry '{}' read range overflow at offset {rel_off}",
                entry.name
            ))
        })?;
        if end > entry.nbytes {
            return Err(WeightsError::CorruptImage(format!(
                "entry '{}' read [{}..{end}) exceeds nbytes {}",
                entry.name, rel_off, entry.nbytes
            )));
        }
        let abs = self
            .manifest
            .data_offset
            .checked_add(entry.offset)
            .and_then(|v| v.checked_add(rel_off))
            .ok_or_else(|| {
                WeightsError::CorruptImage(format!(
                    "entry '{}' absolute offset overflow",
                    entry.name
                ))
            })?;
        #[cfg(unix)]
        {
            file.read_exact_at(dst, abs)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek};
            let mut cloned = file.try_clone()?;
            cloned.seek(SeekFrom::Start(abs))?;
            cloned.read_exact(dst)?;
        }
        Ok(())
    }

    pub fn layer_byte_range(&self, prefix: &str) -> Option<(u64, u64)> {
        let mut min_off = u64::MAX;
        let mut max_end = 0u64;
        for entry in &self.manifest.entries {
            if entry.name.starts_with(prefix) {
                min_off = min_off.min(entry.offset);
                max_end = max_end.max(entry.offset.saturating_add(entry.nbytes));
            }
        }
        if min_off == u64::MAX {
            None
        } else {
            Some((min_off, max_end))
        }
    }

    #[cfg(unix)]
    /// # Safety
    /// `dst` must be valid for writes of `self.manifest.data_len` bytes for the duration of the call.
    pub unsafe fn stream_payload_into_ptr(
        &self,
        dst: *mut u8,
        num_readers: usize,
    ) -> Result<(), WeightsError> {
        let opts = StreamLoadOptions {
            num_readers,
            ..StreamLoadOptions::default()
        };
        unsafe { self.stream_payload_with_opts(dst, &opts, |_| {}) }
    }

    #[cfg(unix)]
    /// # Safety
    /// `dst` must be valid for writes of `self.manifest.data_len` bytes for the duration of the call.
    pub unsafe fn stream_payload_with_opts(
        &self,
        dst: *mut u8,
        opts: &StreamLoadOptions,
        on_watermark: impl FnMut(usize) + Send,
    ) -> Result<(), WeightsError> {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let total = self.manifest.data_len as usize;
        if total == 0 {
            return Ok(());
        }
        let data_off = self.manifest.data_offset;
        let chunk_bytes = align_up(opts.chunk_bytes.max(DIRECT_BLOCK_SIZE), DIRECT_BLOCK_SIZE)
            .min(MAX_STREAM_CHUNK_BYTES);
        let total_chunks = total.div_ceil(chunk_bytes);
        let readers = opts.num_readers.clamp(1, MAX_READERS).min(total_chunks);
        let use_direct = opts.direct_io && can_use_direct_io(dst as usize, data_off, total);
        if opts.direct_io && !use_direct {
            tracing::warn!(
                dst_align = (dst as usize) % DIRECT_BLOCK_SIZE,
                data_off,
                total,
                "falling back from O_DIRECT due to non-4KiB alignment"
            );
        }

        #[cfg(target_os = "linux")]
        if opts.use_fadvise_dontneed_before
            && let Ok(f) = File::open(&self.path)
        {
            fadvise_range(&f, data_off, total, libc::POSIX_FADV_DONTNEED);
        }

        let next_chunk = Arc::new(AtomicUsize::new(0));
        let abort = Arc::new(AtomicBool::new(false));
        let fallback_count = Arc::new(AtomicUsize::new(0));
        let path = Arc::new(self.path.clone());
        let pin_cpus = Arc::new(opts.pin_cpus.clone());
        let wm_state = Arc::new(Mutex::new((
            ContiguousWatermark::with_total_len(total_chunks, chunk_bytes, total),
            on_watermark,
        )));
        let dst_addr = dst as usize;
        let use_fadvise_seq = opts.use_fadvise_sequential;

        let t0 = std::time::Instant::now();
        std::thread::scope(|s| -> Result<(), WeightsError> {
            let mut handles = Vec::with_capacity(readers);
            for tid in 0..readers {
                let next_chunk = Arc::clone(&next_chunk);
                let abort = Arc::clone(&abort);
                let fallback_count = Arc::clone(&fallback_count);
                let path = Arc::clone(&path);
                let pin_cpus = Arc::clone(&pin_cpus);
                let wm_state = Arc::clone(&wm_state);
                handles.push(s.spawn(move || -> Result<(), WeightsError> {
                    #[cfg(target_os = "linux")]
                    if !pin_cpus.is_empty() {
                        pin_current_thread(pin_cpus[tid % pin_cpus.len()]);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let _ = (tid, &pin_cpus);

                    #[cfg(target_os = "linux")]
                    let (mut file, mut active_direct) = if use_direct {
                        use std::os::unix::fs::OpenOptionsExt;
                        match OpenOptions::new()
                            .read(true)
                            .custom_flags(libc::O_DIRECT)
                            .open(&*path)
                        {
                            Ok(f) => (f, true),
                            Err(_) => (File::open(&*path)?, false),
                        }
                    } else {
                        (File::open(&*path)?, false)
                    };
                    #[cfg(not(target_os = "linux"))]
                    let (file, active_direct) = (File::open(&*path)?, false);
                    #[cfg(not(target_os = "linux"))]
                    let _ = (use_direct, use_fadvise_seq, &fallback_count);

                    #[cfg(target_os = "linux")]
                    if !active_direct && use_fadvise_seq && tid == 0 {
                        fadvise_range(&file, data_off, total, libc::POSIX_FADV_SEQUENTIAL);
                    }

                    loop {
                        if abort.load(Ordering::Relaxed) {
                            break;
                        }
                        let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if cid >= total_chunks {
                            break;
                        }
                        let start = cid * chunk_bytes;
                        let len = (total - start).min(chunk_bytes);
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut((dst_addr + start) as *mut u8, len)
                        };
                        let read_res = file.read_exact_at(slice, data_off + start as u64);
                        #[cfg(target_os = "linux")]
                        let read_res = match read_res {
                            Err(ref e)
                                if active_direct
                                    && matches!(
                                        e.raw_os_error(),
                                        Some(libc::EINVAL) | Some(libc::EFAULT)
                                    ) =>
                            {
                                fallback_count.fetch_add(1, Ordering::Relaxed);
                                active_direct = false;
                                file = File::open(&*path)?;
                                if use_fadvise_seq {
                                    fadvise_range(
                                        &file,
                                        data_off + start as u64,
                                        total - start,
                                        libc::POSIX_FADV_SEQUENTIAL,
                                    );
                                }
                                file.read_exact_at(slice, data_off + start as u64)
                            }
                            other => other,
                        };
                        if let Err(err) = read_res {
                            abort.store(true, Ordering::Relaxed);
                            return Err(err.into());
                        }
                        let mut guard = wm_state.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(watermark) = guard.0.mark_done(cid) {
                            (guard.1)(watermark);
                        }
                    }
                    let _ = active_direct;
                    Ok(())
                }));
            }
            let mut first_err: Option<WeightsError> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err =
                                Some(WeightsError::CorruptImage("reader thread panicked".into()));
                        }
                    }
                }
            }
            if let Some(e) = first_err {
                return Err(e);
            }
            Ok(())
        })?;

        let elapsed_s = t0.elapsed().as_secs_f64();
        let fallbacks = fallback_count.load(Ordering::Relaxed);
        if fallbacks > 0 {
            tracing::warn!(
                fallbacks,
                "O_DIRECT fell back to buffered reads (e.g. driver VMA rejected O_DIRECT)"
            );
        }
        info!(
            readers,
            chunk_mib = chunk_bytes / (1024 * 1024),
            direct_io = use_direct && fallbacks == 0,
            elapsed_s = format!("{elapsed_s:.3}"),
            gb_s = format!("{:.2}", (total as f64 / 1e9) / elapsed_s.max(1e-6)),
            "streamed .ncbin payload"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize_f32_to_nvfp4;

    #[test]
    fn ncbin_builder_and_reader_round_trip() {
        let tmp = std::env::temp_dir().join("nemochonk_test_roundtrip.ncbin");
        let mut builder = NcBinBuilder::create(&tmp).unwrap();
        let mat = quantize_f32_to_nvfp4(&vec![0.5f32; 16 * 32], 16, 32).unwrap();
        builder.push_nvfp4_dense("b0.test", &mat).unwrap();
        let cfg = NemoChonkConfig::nano_95b_a7b();
        let manifest = builder
            .finish(cfg, LmHeadQuant::Fp8TargetNvfp4Draft, true)
            .unwrap();
        assert_eq!(manifest.entries.len(), 3);
        assert_eq!(manifest.data_offset, DATA_ALIGN as u64);
        assert_eq!(manifest.data_len % DIRECT_BLOCK_SIZE as u64, 0);

        let reader = NcBinReader::open_manifest(&tmp).unwrap();
        let e = reader.entry("b0.test.u8").unwrap();
        assert_eq!(e.shape, vec![16, 16]);
        assert_eq!(e.offset % TENSOR_ALIGN as u64, 0);

        let mut buf = vec![0u8; manifest.data_len as usize];
        #[cfg(unix)]
        unsafe {
            reader.stream_payload_into_ptr(buf.as_mut_ptr(), 2).unwrap();
        }
        let got = &buf[e.offset as usize..(e.offset + e.nbytes) as usize];
        assert_eq!(got, mat.data.as_slice());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn open_manifest_rejects_oversized_header_len() {
        let tmp = std::env::temp_dir().join("nemochonk_test_bad_hlen.ncbin");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&tmp, &bytes).unwrap();
        let err = NcBinReader::open_manifest(&tmp)
            .err()
            .expect("oversized header len must fail cleanly");
        assert!(matches!(err, WeightsError::CorruptImage(_)));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn manifest_deserializes_legacy_json_without_w2_col_major() {
        let manifest = NcBinManifest {
            version: 1,
            lm_head_quant: LmHeadQuant::Fp8TargetNvfp4Draft,
            include_mtp: true,
            w2_col_major: false,
            tp_replicated_groups: Vec::new(),
            tp_lm_head_stripe_rows: 0,
            data_offset: DATA_ALIGN as u64,
            data_len: DIRECT_BLOCK_SIZE as u64,
            config: NemoChonkConfig::nano_95b_a7b(),
            entries: Vec::new(),
        };
        let mut val = serde_json::to_value(&manifest).unwrap();
        val.as_object_mut().unwrap().remove("w2_col_major");
        val.as_object_mut().unwrap().remove("tp_replicated_groups");
        val.as_object_mut().unwrap().remove("tp_lm_head_stripe_rows");
        let parsed: NcBinManifest = serde_json::from_value(val).unwrap();
        assert!(!parsed.w2_col_major);
        assert!(parsed.tp_replicated_groups.is_empty());
        assert_eq!(parsed.tp_lm_head_stripe_rows, 0);
    }

    #[test]
    fn manifest_roundtrips_tp_replicated_groups_and_defaults_when_legacy() {
        let tmp = std::env::temp_dir().join(format!(
            "nemochonk_test_tp_groups_{}.ncbin",
            std::process::id()
        ));
        let mut builder = NcBinBuilder::create(&tmp).unwrap();
        builder.set_tp_replicated_groups(vec!["shared".to_string(), "dense".to_string()]);
        builder
            .push_tensor("final_norm", NcBinDType::F32, vec![4], &[0u8; 16], 1.0)
            .unwrap();
        let manifest = builder
            .finish(NemoChonkConfig::nano_95b_a7b(), LmHeadQuant::Bf16, false)
            .unwrap();
        assert_eq!(manifest.tp_replicated_groups, vec!["shared", "dense"]);
        let reader = NcBinReader::open_manifest(&tmp).unwrap();
        assert_eq!(
            reader.manifest().tp_replicated_groups,
            vec!["shared".to_string(), "dense".to_string()]
        );
        let mut legacy = serde_json::to_value(reader.manifest()).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("tp_replicated_groups");
        let parsed: NcBinManifest = serde_json::from_value(legacy).unwrap();
        assert!(parsed.tp_replicated_groups.is_empty());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn aligned_host_buffer_is_2mib_aligned_and_roundtrips() {
        let mut buf = AlignedHostBuffer::new(8 * 1024 * 1024).unwrap();
        assert_eq!(buf.len(), 8 * 1024 * 1024);
        assert!(!buf.is_empty());
        assert!(buf.is_hugepage_aligned());
        assert_eq!((buf.as_ptr() as usize) % DATA_ALIGN, 0);
        let slice = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr(), buf.len()) };
        slice[0] = 0xAB;
        slice[buf.len() - 1] = 0xCD;
        assert_eq!(slice[0], 0xAB);
        assert_eq!(slice[buf.len() - 1], 0xCD);
    }

    #[test]
    fn direct_io_alignment_check_rejects_unaligned_args() {
        assert!(can_use_direct_io(4096, DATA_ALIGN as u64, 4 * 1024 * 1024));
        assert!(!can_use_direct_io(4097, DATA_ALIGN as u64, 4 * 1024 * 1024));
        assert!(!can_use_direct_io(4096, 128, 4 * 1024 * 1024));
        assert!(!can_use_direct_io(4096, DATA_ALIGN as u64, 1000));
    }

    #[test]
    fn stream_payload_with_opts_reports_monotonic_watermark_and_layer_range() {
        let tmp = std::env::temp_dir().join("nemochonk_test_stream_opts.ncbin");
        let mut builder = NcBinBuilder::create(&tmp).unwrap();
        let p0 = vec![0x11u8; 3 * 1024 * 1024];
        let p1 = vec![0x22u8; 5 * 1024 * 1024];
        let p2 = vec![0x33u8; 2 * 1024 * 1024];
        builder
            .push_tensor(
                "b0.moe.w2_u8",
                NcBinDType::Nvfp4Data,
                vec![p0.len()],
                &p0,
                1.0,
            )
            .unwrap();
        builder
            .push_tensor(
                "b0.moe.w2_sc",
                NcBinDType::Nvfp4ScalesLinear,
                vec![p1.len()],
                &p1,
                1.0,
            )
            .unwrap();
        builder
            .push_tensor(
                "b1.moe.w2_u8",
                NcBinDType::Nvfp4Data,
                vec![p2.len()],
                &p2,
                1.0,
            )
            .unwrap();
        let manifest = builder
            .finish(
                NemoChonkConfig::nano_95b_a7b(),
                LmHeadQuant::Fp8TargetNvfp4Draft,
                false,
            )
            .unwrap();

        let reader = NcBinReader::open_manifest(&tmp).unwrap();
        let b0_range = reader.layer_byte_range("b0.").unwrap();
        assert_eq!(b0_range.0, 0);
        assert_eq!(b0_range.1 as usize, p0.len() + p1.len());

        let mut buf = AlignedHostBuffer::new(manifest.data_len as usize).unwrap();
        let mut marks = Vec::new();
        let opts = StreamLoadOptions {
            num_readers: 4,
            chunk_bytes: 1024 * 1024,
            direct_io: false,
            pin_cpus: Vec::new(),
            use_fadvise_dontneed_before: false,
            use_fadvise_sequential: true,
        };
        unsafe {
            reader
                .stream_payload_with_opts(buf.as_mut_ptr(), &opts, |w| marks.push(w))
                .unwrap();
        }
        assert!(!marks.is_empty());
        assert_eq!(*marks.last().unwrap(), manifest.data_len as usize);
        for w in marks.windows(2) {
            assert!(w[1] > w[0], "watermarks must strictly increase: {marks:?}");
        }
        let e2 = reader.entry("b1.moe.w2_u8").unwrap();
        let got = unsafe {
            std::slice::from_raw_parts(buf.as_ptr().add(e2.offset as usize), e2.nbytes as usize)
        };
        assert_eq!(got, p2.as_slice());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn contiguous_watermark_emits_only_in_order_prefixes() {
        let mut wm = ContiguousWatermark::with_total_len(4, 100, 350);
        assert_eq!(wm.mark_done(2), None);
        assert_eq!(wm.mark_done(1), None);
        assert_eq!(wm.mark_done(0), Some(300));
        assert_eq!(wm.mark_done(3), Some(350));
    }

    #[test]
    fn direct_read_pool_reads_all_chunks_and_defaults_to_gb10_nvme_sweet_spot() {
        assert_eq!(DEFAULT_READERS, 16);
        assert_eq!(DEFAULT_STREAM_CHUNK_BYTES, 1024 * 1024);

        let tmp = std::env::temp_dir().join("nemochonk_test_read_pool.bin");
        let chunk = 1024 * 1024usize;
        let total_chunks = 6usize;
        let mut expected = vec![0u8; chunk * total_chunks];
        for c in 0..total_chunks {
            expected[c * chunk..(c + 1) * chunk].fill((c as u8).wrapping_mul(37).wrapping_add(5));
        }
        std::fs::write(&tmp, &expected).unwrap();

        let mut dst = AlignedHostBuffer::new(expected.len()).unwrap();
        let pool = DirectReadPool::open(&tmp, 4, false, &[]).unwrap();
        for c in 0..total_chunks {
            let job = ReadJob {
                dst_ptr: unsafe { dst.as_mut_ptr().add(c * chunk) },
                file_offset: (c * chunk) as u64,
                len: chunk,
                tag: c,
            };
            unsafe { pool.submit(job).unwrap() };
        }
        let mut seen = vec![false; total_chunks];
        for _ in 0..total_chunks {
            let done = pool.recv().unwrap();
            done.result.unwrap();
            assert_eq!(done.len, chunk);
            assert_eq!(done.file_offset, (done.tag * chunk) as u64);
            seen[done.tag] = true;
        }
        assert!(seen.into_iter().all(|v| v));
        let got = unsafe { std::slice::from_raw_parts(dst.as_ptr(), expected.len()) };
        assert_eq!(got, expected.as_slice());
        drop(pool);
        let _ = std::fs::remove_file(&tmp);
    }
}
