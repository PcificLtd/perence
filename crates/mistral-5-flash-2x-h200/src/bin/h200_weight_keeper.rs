#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::path::Path;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::ncbin;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::runtime_glue::{BootImage, BootImages};

#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::host_runtime::{
    advise_hugepage, get_gpu_numa_node, set_numa_mempolicy,
};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::loader::{BOOT_ALIGNMENT, readers_from_env, recommended_readers};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::ncbin::NcbinManifest;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::preflight::{CudaDeviceQuery, preflight_ranks};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::runtime_glue::CudaVmmAllocation;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use mistral_5_flash_2x_h200::weight_keeper::{
    UnixKeeperDaemon, WeightKeeper, WeightKeeperManifest,
};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::alloc::{Layout, alloc, dealloc};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::fs::{File, OpenOptions};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::io::Write;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::os::fd::AsRawFd;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::sync::Arc;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::sync::mpsc;
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::time::{Duration, Instant};

struct Cli {
    sock: PathBuf,
    model_dir: PathBuf,
}

fn print_help() {
    println!("h200_weight_keeper --sock PATH --model-dir DIR");
}

fn parse_args<I>(args: I) -> Result<Cli>
where
    I: IntoIterator<Item = String>,
{
    let mut sock = None;
    let mut model_dir = None;
    let mut args = args.into_iter();
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--sock" => {
                sock = Some(PathBuf::from(args.next().context("--sock needs a value")?));
            }
            "--model-dir" => {
                model_dir = Some(PathBuf::from(
                    args.next().context("--model-dir needs a value")?,
                ));
            }
            _ => bail!("unknown argument {argument}"),
        }
    }
    let sock = sock.context("--sock is required")?;
    let model_dir = model_dir.context("--model-dir is required")?;
    ensure!(!sock.as_os_str().is_empty(), "--sock cannot be empty");
    ensure!(
        !model_dir.as_os_str().is_empty(),
        "--model-dir cannot be empty"
    );
    Ok(Cli { sock, model_dir })
}

#[cfg(not(target_os = "linux"))]
fn ensure_supported() -> Result<()> {
    bail!("h200_weight_keeper requires Linux with CUDA support")
}

#[cfg(all(target_os = "linux", not(feature = "cuda")))]
fn ensure_supported() -> Result<()> {
    bail!("h200_weight_keeper requires CUDA support; rebuild with --features cuda")
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn ensure_supported() -> Result<()> {
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn fallbackable_errno(code: Option<i32>) -> bool {
    matches!(
        code,
        Some(value) if value == libc::EINVAL || value == libc::EOPNOTSUPP || value == libc::ENOTSUP
    )
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn align_chunk_range(
    file_start: u64,
    chunk_len: u64,
    align: u64,
) -> Result<(u64, usize, usize, usize)> {
    ensure!(align.is_power_of_two(), "alignment must be a power of two");
    let file_end = file_start
        .checked_add(chunk_len)
        .context("payload end overflow")?;
    let aligned_start = file_start & !(align - 1);
    let aligned_end = file_end
        .checked_add(align - 1)
        .context("aligned end overflow")?
        & !(align - 1);
    let read_len = usize::try_from(aligned_end - aligned_start)?;
    let slice_start = usize::try_from(file_start - aligned_start)?;
    let slice_len = usize::try_from(chunk_len)?;
    Ok((aligned_start, read_len, slice_start, slice_len))
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct CopyStats {
    direct_bytes: u64,
    buffered_bytes: u64,
    fallback_count: u64,
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn prepare_images<T: Send>(
    model_dir: &Path,
    preflight: impl FnOnce([u64; 2]) -> Result<()>,
    verify: impl Fn(&BootImage) -> Result<()> + Sync,
    load: impl Fn(&BootImage) -> Result<T> + Sync,
) -> Result<Vec<(T, std::time::Duration)>> {
    let images = BootImages::discover(model_dir)
        .with_context(|| format!("invalid weight manifests in {}", model_dir.display()))?;
    let mut required = [0u64; 2];
    for image in images.iter() {
        let rank = image.manifest.rank as usize;
        required[rank] = required[rank]
            .checked_add(image.manifest.payload_byte_len)
            .context("keeper allocation size overflow")?;
    }
    preflight(required)?;
    std::thread::scope(|scope| {
        let handles: Vec<_> = images
            .iter()
            .map(|image| {
                let verifier = scope.spawn(|| {
                    let started = std::time::Instant::now();
                    verify(image).with_context(|| {
                        format!("refusing invalid weight image {}", image.path.display())
                    })?;
                    Ok::<_, anyhow::Error>(started.elapsed())
                });
                (verifier, scope.spawn(|| load(image)))
            })
            .collect();
        let completed: Vec<_> = handles
            .into_iter()
            .map(|(verifier, loader)| {
                let checked = verifier.join();
                let loaded = loader.join();
                let duration =
                    checked.map_err(|_| anyhow::anyhow!("weight verification panicked"))??;
                let image = loaded.map_err(|_| anyhow::anyhow!("weight upload panicked"))??;
                Ok((image, duration))
            })
            .collect();
        completed.into_iter().collect()
    })
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
struct AlignedBuf {
    ptr: *mut u8,
    layout: Layout,
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
unsafe impl Send for AlignedBuf {}

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl AlignedBuf {
    fn new(size: usize, align: usize) -> Result<Self> {
        let rounded = size
            .max(align)
            .checked_add(align - 1)
            .context("aligned buffer size overflow")?
            & !(align - 1);
        let layout = Layout::from_size_align(rounded, align)?;
        let ptr = unsafe { alloc(layout) };
        ensure!(!ptr.is_null(), "aligned buffer allocation failed");
        let _ = advise_hugepage(ptr, rounded);
        const MADV_POPULATE_WRITE: libc::c_int = 23;
        if unsafe { libc::madvise(ptr.cast(), rounded, MADV_POPULATE_WRITE) } != 0 {
            for offset in (0..rounded).step_by(4096) {
                unsafe { ptr.add(offset).write(0) };
            }
        }
        Ok(Self { ptr, layout })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
struct ChunkReadCounters<'a> {
    direct_bytes: &'a AtomicU64,
    buffered_bytes: &'a AtomicU64,
    fallback_count: &'a AtomicU64,
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn read_chunk_at(
    direct_file: Option<&File>,
    buffered_file: &File,
    aligned_offset: u64,
    buffer: &mut [u8],
    required_end: usize,
    counters: &ChunkReadCounters<'_>,
) -> Result<()> {
    if let Some(file) = direct_file {
        let mut filled = 0usize;
        let mut fallback = false;
        while filled < required_end {
            match file.read_at(&mut buffer[filled..], aligned_offset + filled as u64) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(error) if fallbackable_errno(error.raw_os_error()) => {
                    counters.fallback_count.fetch_add(1, Ordering::Relaxed);
                    fallback = true;
                    break;
                }
                Err(error) => return Err(error.into()),
            }
        }
        if !fallback {
            ensure!(filled >= required_end, "unexpected EOF during direct read");
            counters
                .direct_bytes
                .fetch_add(required_end as u64, Ordering::Relaxed);
            return Ok(());
        }
    }
    buffered_file.read_exact_at(&mut buffer[..required_end], aligned_offset)?;
    counters
        .buffered_bytes
        .fetch_add(required_end as u64, Ordering::Relaxed);
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn copy_payload(
    path: &Path,
    manifest: &NcbinManifest,
    allocation: &CudaVmmAllocation,
    numa_node: Option<u32>,
) -> Result<CopyStats> {
    const ALIGN: u64 = 4096;
    const CHUNK_BYTES: u64 = 16 * 1024 * 1024;
    let total = manifest.payload_byte_len;
    if total == 0 {
        return Ok(CopyStats::default());
    }
    let chunk_count = usize::try_from((total - 1) / CHUNK_BYTES + 1)?;
    let readers = readers_from_env()
        .unwrap_or_else(|| recommended_readers().min(16))
        .clamp(1, 32)
        .min(chunk_count);
    let pool_size = chunk_count.min(readers + 4);
    let buf_cap = usize::try_from(CHUNK_BYTES)?
        .checked_add(BOOT_ALIGNMENT)
        .context("buffer capacity overflow")?;
    let next_chunk = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let direct_bytes = AtomicU64::new(0);
    let buffered_bytes = AtomicU64::new(0);
    let fallback_count = AtomicU64::new(0);
    let counters = ChunkReadCounters {
        direct_bytes: &direct_bytes,
        buffered_bytes: &buffered_bytes,
        fallback_count: &fallback_count,
    };
    let (data_tx, data_rx) = mpsc::sync_channel::<(u64, AlignedBuf, usize, usize)>(pool_size);
    let (free_tx, free_rx) = mpsc::sync_channel::<AlignedBuf>(pool_size);
    for _ in 0..pool_size {
        free_tx
            .send(AlignedBuf::new(buf_cap, BOOT_ALIGNMENT)?)
            .map_err(|_| anyhow::anyhow!("failed to seed keeper buffer pool"))?;
    }
    let free_rx = std::sync::Mutex::new(free_rx);
    let mut upload_err: Option<anyhow::Error> = None;
    let mut reader_err: Option<anyhow::Error> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(readers);
        for _ in 0..readers {
            let data_tx = data_tx.clone();
            let free_rx = &free_rx;
            let next_chunk = &next_chunk;
            let failed = &failed;
            let counters = &counters;
            handles.push(scope.spawn(move || -> Result<()> {
                if let Some(node) = numa_node {
                    let _ = set_numa_mempolicy(node);
                }
                let direct_file = match OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(path)
                {
                    Ok(file) => Some(file),
                    Err(error) if fallbackable_errno(error.raw_os_error()) => {
                        counters.fallback_count.fetch_add(1, Ordering::Relaxed);
                        None
                    }
                    Err(error) => {
                        failed.store(true, Ordering::Relaxed);
                        return Err(error)
                            .with_context(|| format!("open {} with O_DIRECT", path.display()));
                    }
                };
                let buffered_file = match File::open(path) {
                    Ok(file) => file,
                    Err(error) => {
                        failed.store(true, Ordering::Relaxed);
                        return Err(error).with_context(|| format!("open {}", path.display()));
                    }
                };
                if direct_file.is_none() {
                    let _ = unsafe {
                        libc::posix_fadvise(
                            buffered_file.as_raw_fd(),
                            0,
                            0,
                            libc::POSIX_FADV_SEQUENTIAL,
                        )
                    };
                }
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                    let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if idx >= chunk_count {
                        return Ok(());
                    }
                    let Ok(mut buf) = free_rx
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .recv()
                    else {
                        return Ok(());
                    };
                    let rel_offset = (idx as u64) * CHUNK_BYTES;
                    let chunk_len = (total - rel_offset).min(CHUNK_BYTES);
                    let file_start = manifest
                        .payload_offset
                        .checked_add(rel_offset)
                        .context("payload offset overflow")?;
                    let (aligned_start, read_len, slice_start, slice_len) =
                        match align_chunk_range(file_start, chunk_len, ALIGN) {
                            Ok(range) => range,
                            Err(error) => {
                                failed.store(true, Ordering::Relaxed);
                                return Err(error);
                            }
                        };
                    if let Err(error) = read_chunk_at(
                        direct_file.as_ref(),
                        &buffered_file,
                        aligned_start,
                        &mut buf.as_mut_slice()[..read_len],
                        slice_start + slice_len,
                        counters,
                    ) {
                        failed.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                    if data_tx
                        .send((rel_offset, buf, slice_start, slice_len))
                        .is_err()
                    {
                        return Ok(());
                    }
                }
            }));
        }
        drop(data_tx);
        for (offset, buf, slice_start, slice_len) in &data_rx {
            if let Err(error) = allocation.write(
                offset,
                &buf.as_slice()[slice_start..slice_start + slice_len],
            ) {
                failed.store(true, Ordering::Relaxed);
                upload_err = Some(error);
                break;
            }
            let _ = free_tx.send(buf);
        }
        drop(data_rx);
        drop(free_tx);
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    if reader_err.is_none() {
                        reader_err = Some(error);
                    }
                }
                Err(_) => {
                    if reader_err.is_none() {
                        reader_err = Some(anyhow::anyhow!("keeper reader thread panicked"));
                    }
                }
            }
        }
    });
    if let Some(error) = upload_err {
        return Err(error);
    }
    if let Some(error) = reader_err {
        return Err(error);
    }
    Ok(CopyStats {
        direct_bytes: direct_bytes.load(Ordering::Relaxed),
        buffered_bytes: buffered_bytes.load(Ordering::Relaxed),
        fallback_count: fallback_count.load(Ordering::Relaxed),
    })
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
struct LoadedImage {
    manifest: WeightKeeperManifest,
    generation: u64,
    publish_ms: f64,
    alloc_ms: f64,
    copy_ms: f64,
    stats: CopyStats,
    path: PathBuf,
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
struct KeeperLoadReport {
    image_count: usize,
    verify_ms: f64,
    load_ms: f64,
    publish_ms: f64,
    total_ms: f64,
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn load_keeper(model_dir: &Path) -> Result<(Arc<WeightKeeper>, KeeperLoadReport)> {
    let total_started = Instant::now();
    let keeper = Arc::new(WeightKeeper::new());
    let loaded = prepare_images(
        model_dir,
        |required| preflight_ranks(&CudaDeviceQuery, required).map(|_| ()),
        |image| ncbin::verify_file(&image.path),
        |image| {
            let device =
                i32::try_from(image.manifest.rank).context("invalid CUDA device ordinal")?;
            let numa_node = u32::try_from(device)
                .ok()
                .and_then(|ordinal| get_gpu_numa_node(ordinal).ok());
            if let Some(node) = numa_node {
                let _ = set_numa_mempolicy(node);
            }
            let alloc_started = Instant::now();
            let allocation = Arc::new(
                CudaVmmAllocation::new(image.manifest.clone(), device)
                    .with_context(|| format!("failed to allocate {}", image.path.display()))?,
            );
            let alloc_ms = alloc_started.elapsed().as_secs_f64() * 1_000.0;
            let copy_started = Instant::now();
            let stats = copy_payload(&image.path, &image.manifest, &allocation, numa_node)?;
            let copy_ms = copy_started.elapsed().as_secs_f64() * 1_000.0;
            let manifest = WeightKeeperManifest::from(&image.manifest);
            let publish_started = Instant::now();
            let generation = keeper
                .publish(manifest.clone(), allocation)
                .context("failed to publish keeper image")?;
            Ok(LoadedImage {
                manifest,
                generation,
                publish_ms: publish_started.elapsed().as_secs_f64() * 1_000.0,
                alloc_ms,
                copy_ms,
                stats,
                path: image.path.clone(),
            })
        },
    )?;
    let count = loaded.len();
    let mut verify_ms = 0.0_f64;
    let mut load_ms = 0.0_f64;
    let mut publish_ms = 0.0_f64;
    for (item, checked) in loaded {
        verify_ms = verify_ms.max(checked.as_secs_f64() * 1_000.0);
        load_ms = load_ms.max(item.alloc_ms + item.copy_ms);
        publish_ms = publish_ms.max(item.publish_ms);
        if item.stats.buffered_bytes > 0 || item.stats.fallback_count > 0 {
            eprintln!(
                "h200_weight_keeper warning: buffered fallback on rank={} path={} direct_bytes={} buffered_bytes={} fallbacks={}",
                item.manifest.rank,
                item.path.display(),
                item.stats.direct_bytes,
                item.stats.buffered_bytes,
                item.stats.fallback_count
            );
        }
        let copy_s = (item.copy_ms / 1_000.0).max(1e-9);
        let gbps = (item.manifest.total_payload_bytes as f64 / 1e9) / copy_s;
        println!(
            "h200_weight_keeper loaded rank={} section={:?} bytes={} gen={} alloc_ms={:.2} copy_ms={:.2} gbps={:.2} direct_bytes={} buffered_bytes={} fallbacks={}",
            item.manifest.rank,
            item.manifest.section,
            item.manifest.total_payload_bytes,
            item.generation,
            item.alloc_ms,
            item.copy_ms,
            gbps,
            item.stats.direct_bytes,
            item.stats.buffered_bytes,
            item.stats.fallback_count
        );
    }
    let total_ms = total_started.elapsed().as_secs_f64() * 1_000.0;
    Ok((
        keeper,
        KeeperLoadReport {
            image_count: count,
            verify_ms,
            load_ms,
            publish_ms,
            total_ms,
        },
    ))
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
struct SocketCleanup(PathBuf);

#[cfg(all(target_os = "linux", feature = "cuda"))]
impl Drop for SocketCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
async fn serve(cli: Cli) -> Result<()> {
    let (keeper, report) = load_keeper(&cli.model_dir)?;
    let daemon = UnixKeeperDaemon::bind(keeper, cli.sock.clone())?;
    let _cleanup = SocketCleanup(cli.sock.clone());
    let shutdown = daemon.shutdown_handle();
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let (sender, mut receiver) = tokio::sync::oneshot::channel();
    let worker = std::thread::spawn(move || {
        let result = daemon.run();
        let _ = sender.send(result);
    });
    println!(
        "h200_weight_keeper ready sock={} images={} parallel=1 verify_ms={:.2} load_ms={:.2} publish_ms={:.2} total_ms={:.2}",
        cli.sock.display(),
        report.image_count,
        report.verify_ms,
        report.load_ms,
        report.publish_ms,
        report.total_ms
    );
    let _ = std::io::stdout().flush();
    let signaled = tokio::select! {
        result = &mut receiver => {
            result.context("weight keeper daemon task stopped")??;
            false
        }
        _ = interrupt.recv() => true,
        _ = terminate.recv() => true,
    };
    if signaled {
        shutdown.shutdown();
        tokio::time::timeout(Duration::from_secs(5), receiver)
            .await
            .context("timed out stopping weight keeper daemon")?
            .context("weight keeper daemon task stopped")??;
    }
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("weight keeper daemon thread panicked"))?;
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn run(cli: Cli) -> Result<()> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(serve(cli))
}

#[cfg(not(all(target_os = "linux", feature = "cuda")))]
fn run(cli: Cli) -> Result<()> {
    ensure_supported().with_context(|| {
        format!(
            "cannot serve {} from {}",
            cli.sock.display(),
            cli.model_dir.display()
        )
    })
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        print_help();
        return Ok(());
    }
    ensure_supported()?;
    let cli = parse_args(args)?;
    run(cli)
}
