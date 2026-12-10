use crate::protocol::ShmEngineMetrics;
use anyhow::{Result, bail};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering, fence};

pub const SHM_SIZE: usize = 4096;
pub const SHM_MAGIC: u64 = 0x5045_5245_4E43_4531; // "PERENCE1"
pub const SHM_VERSION_V1: u32 = 1;
pub const SHM_VERSION: u32 = 2;
const SHM_V1_HEADER_SIZE: usize = 552;
const MAX_LAYERS: usize = 40;
const MAX_HIST: usize = 16;

#[repr(C)]
struct ShmRawHeader {
    magic: u64,
    version: u32,
    active_batch: u32,
    seqlock: AtomicU64,
    timestamp_ns: u64,
    l2_pinned_bytes: u64,
    kv_used_pages: u32,
    kv_total_pages: u32,
    prefix_hit_pct: f64,
    gdn_slab_mib: f64,
    spec_slab_mib: f64,
    num_layers: u32,
    num_hist: u32,
    layer_timings_ms: [f32; MAX_LAYERS],
    dflash_accept_hist: [u32; MAX_HIST],
    engine: [u8; 32],
    model: [u8; 64],
    l2_owner: [u8; 64],
    decode_sms: u32,
    prefill_sms: u32,
    host_kv_swap_mib: f64,
    decode_step_ms: f32,
    prefill_step_ms: f32,
    prefill_tok_per_s: f32,
    decode_tok_per_s: f32,
    prefill_tokens_in_flight: u32,
    active_kernel: [u8; 48],
    _pad_tail: [u8; 4],
    cuda_graph_hits: u64,
    cuda_graph_breaks: u64,
    cuda_graph_recaptures: u64,
    cuda_graph_break_reason: [u8; 48],
}

const _: () = assert!(std::mem::size_of::<ShmRawHeader>() == 624);
const _: () = assert!(std::mem::size_of::<ShmRawHeader>() <= SHM_SIZE);

pub struct ShmTelemetryWriter {
    path: PathBuf,
    seq: AtomicU64,
}

impl ShmTelemetryWriter {
    pub fn create(path: &Path) -> Result<Self> {
        let mut f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        f.set_len(SHM_SIZE as u64)?;
        let zeros = [0u8; SHM_SIZE];
        f.write_all(&zeros)?;
        f.flush()?;
        Ok(Self {
            path: path.to_path_buf(),
            seq: AtomicU64::new(0),
        })
    }

    pub fn write(&self, metrics: &ShmEngineMetrics) -> Result<()> {
        let mut buf = [0u8; SHM_SIZE];
        let next_even = self.seq.fetch_add(2, Ordering::SeqCst) + 2;

        let mut f = OpenOptions::new().read(true).write(true).open(&self.path)?;
        f.seek(SeekFrom::Start(16))?;
        f.write_all(&(next_even - 1).to_le_bytes())?;
        fence(Ordering::Release);

        let mut hdr = ShmRawHeader {
            magic: SHM_MAGIC,
            version: SHM_VERSION,
            active_batch: metrics.active_batch,
            seqlock: AtomicU64::new(next_even),
            timestamp_ns: metrics.timestamp_ns,
            l2_pinned_bytes: metrics.l2_pinned_bytes,
            kv_used_pages: metrics.kv_used_pages,
            kv_total_pages: metrics.kv_total_pages,
            prefix_hit_pct: metrics.prefix_hit_pct,
            gdn_slab_mib: metrics.gdn_slab_mib,
            spec_slab_mib: metrics.spec_slab_mib,
            num_layers: metrics.layer_timings_ms.len().min(MAX_LAYERS) as u32,
            num_hist: metrics.dflash_accept_hist.len().min(MAX_HIST) as u32,
            layer_timings_ms: [0.0; MAX_LAYERS],
            dflash_accept_hist: [0; MAX_HIST],
            engine: [0; 32],
            model: [0; 64],
            l2_owner: [0; 64],
            decode_sms: metrics.decode_sms,
            prefill_sms: metrics.prefill_sms,
            host_kv_swap_mib: metrics.host_kv_swap_mib,
            decode_step_ms: metrics.decode_step_ms,
            prefill_step_ms: metrics.prefill_step_ms,
            prefill_tok_per_s: metrics.prefill_tok_per_s,
            decode_tok_per_s: metrics.decode_tok_per_s,
            prefill_tokens_in_flight: metrics.prefill_tokens_in_flight,
            active_kernel: [0; 48],
            _pad_tail: [0; 4],
            cuda_graph_hits: metrics.cuda_graph_hits,
            cuda_graph_breaks: metrics.cuda_graph_breaks,
            cuda_graph_recaptures: metrics.cuda_graph_recaptures,
            cuda_graph_break_reason: [0; 48],
        };
        for (i, &v) in metrics.layer_timings_ms.iter().take(MAX_LAYERS).enumerate() {
            hdr.layer_timings_ms[i] = v;
        }
        for (i, &v) in metrics.dflash_accept_hist.iter().take(MAX_HIST).enumerate() {
            hdr.dflash_accept_hist[i] = v;
        }
        copy_cstr(&mut hdr.engine, &metrics.engine);
        copy_cstr(&mut hdr.model, &metrics.model);
        copy_cstr(&mut hdr.l2_owner, &metrics.l2_owner);
        copy_cstr(&mut hdr.active_kernel, &metrics.active_kernel);
        copy_cstr(&mut hdr.cuda_graph_break_reason, &metrics.cuda_graph_break_reason);

        // SAFETY: ShmRawHeader is #[repr(C)], plain bytes, <= SHM_SIZE.
        let raw_bytes = unsafe {
            std::slice::from_raw_parts(
                (&hdr as *const ShmRawHeader).cast::<u8>(),
                std::mem::size_of::<ShmRawHeader>(),
            )
        };
        buf[..raw_bytes.len()].copy_from_slice(raw_bytes);

        f.seek(SeekFrom::Start(0))?;
        f.write_all(&buf)?;
        f.flush()?;
        Ok(())
    }
}

/// Lock-free, zero-blocking reader for the 4 KiB SHM drop box.
pub fn read_shm_telemetry(path: &Path) -> Result<Option<ShmEngineMetrics>> {
    if !path.exists() {
        return Ok(None);
    }
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return Ok(None),
    };
    let meta = f.metadata()?;
    if (meta.len() as usize) < SHM_V1_HEADER_SIZE {
        return Ok(None);
    }

    let mut buf = [0u8; SHM_SIZE];
    for _ in 0..4 {
        f.seek(SeekFrom::Start(0))?;
        let n = f.read(&mut buf)?;
        if n < SHM_V1_HEADER_SIZE {
            return Ok(None);
        }
        let seq1 = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        if (seq1 & 1) == 1 || seq1 == 0 {
            continue;
        }
        fence(Ordering::Acquire);
        let mut seq2_bytes = [0u8; 8];
        f.seek(SeekFrom::Start(16))?;
        f.read_exact(&mut seq2_bytes)?;
        let seq2 = u64::from_le_bytes(seq2_bytes);
        if seq1 != seq2 {
            continue;
        }

        // SAFETY: Reading aligned copy of ShmRawHeader from zero-initialized 4 KiB buffer.
        let hdr: ShmRawHeader =
            unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<ShmRawHeader>()) };
        if hdr.magic != SHM_MAGIC
            || (hdr.version != SHM_VERSION && hdr.version != SHM_VERSION_V1)
        {
            bail!("invalid SHM magic or version");
        }

        let n_layers = (hdr.num_layers as usize).min(MAX_LAYERS);
        let n_hist = (hdr.num_hist as usize).min(MAX_HIST);
        let is_v2 = hdr.version >= SHM_VERSION && n >= std::mem::size_of::<ShmRawHeader>();

        return Ok(Some(ShmEngineMetrics {
            engine: read_cstr(&hdr.engine),
            model: read_cstr(&hdr.model),
            timestamp_ns: hdr.timestamp_ns,
            l2_pinned_bytes: hdr.l2_pinned_bytes,
            l2_owner: read_cstr(&hdr.l2_owner),
            kv_used_pages: hdr.kv_used_pages,
            kv_total_pages: hdr.kv_total_pages,
            prefix_hit_pct: hdr.prefix_hit_pct,
            gdn_slab_mib: hdr.gdn_slab_mib,
            spec_slab_mib: hdr.spec_slab_mib,
            active_batch: hdr.active_batch,
            layer_timings_ms: hdr.layer_timings_ms[..n_layers].to_vec(),
            dflash_accept_hist: hdr.dflash_accept_hist[..n_hist].to_vec(),
            decode_sms: hdr.decode_sms,
            prefill_sms: hdr.prefill_sms,
            host_kv_swap_mib: hdr.host_kv_swap_mib,
            decode_step_ms: hdr.decode_step_ms,
            prefill_step_ms: hdr.prefill_step_ms,
            prefill_tok_per_s: hdr.prefill_tok_per_s,
            decode_tok_per_s: hdr.decode_tok_per_s,
            prefill_tokens_in_flight: hdr.prefill_tokens_in_flight,
            active_kernel: read_cstr(&hdr.active_kernel),
            cuda_graph_hits: if is_v2 { hdr.cuda_graph_hits } else { 0 },
            cuda_graph_breaks: if is_v2 { hdr.cuda_graph_breaks } else { 0 },
            cuda_graph_recaptures: if is_v2 { hdr.cuda_graph_recaptures } else { 0 },
            cuda_graph_break_reason: if is_v2 {
                read_cstr(&hdr.cuda_graph_break_reason)
            } else {
                String::new()
            },
        }));
    }

    Ok(None)
}

fn copy_cstr(dst: &mut [u8], src: &str) {
    let bytes = src.as_bytes();
    let len = bytes.len().min(dst.len().saturating_sub(1));
    dst[..len].copy_from_slice(&bytes[..len]);
    dst[len] = 0;
}

fn read_cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_raw_header_has_zero_implicit_padding() {
        // Every byte from offset 0 through size_of::<ShmRawHeader>() must belong to an
        // explicitly initialized field so casting to &[u8] cannot read uninitialized padding.
        let sum_of_fields = std::mem::size_of::<u64>() // magic
            + std::mem::size_of::<u32>() // version
            + std::mem::size_of::<u32>() // active_batch
            + std::mem::size_of::<AtomicU64>() // seqlock
            + std::mem::size_of::<u64>() // timestamp_ns
            + std::mem::size_of::<u64>() // l2_pinned_bytes
            + std::mem::size_of::<u32>() // kv_used_pages
            + std::mem::size_of::<u32>() // kv_total_pages
            + std::mem::size_of::<f64>() // prefix_hit_pct
            + std::mem::size_of::<f64>() // gdn_slab_mib
            + std::mem::size_of::<f64>() // spec_slab_mib
            + std::mem::size_of::<u32>() // num_layers
            + std::mem::size_of::<u32>() // num_hist
            + std::mem::size_of::<[f32; MAX_LAYERS]>()
            + std::mem::size_of::<[u32; MAX_HIST]>()
            + 32 // engine
            + 64 // model
            + 64 // l2_owner
            + std::mem::size_of::<u32>() // decode_sms
            + std::mem::size_of::<u32>() // prefill_sms
            + std::mem::size_of::<f64>() // host_kv_swap_mib
            + std::mem::size_of::<f32>() * 4 // decode/prefill step_ms & tok_per_s
            + std::mem::size_of::<u32>() // prefill_tokens_in_flight
            + 48 // active_kernel
            + std::mem::size_of::<[u8; 4]>() // explicit _pad_tail
            + std::mem::size_of::<u64>() * 3 // cuda_graph_{hits,breaks,recaptures}
            + 48; // cuda_graph_break_reason
        assert_eq!(std::mem::size_of::<ShmRawHeader>(), sum_of_fields);
        assert_eq!(
            std::mem::offset_of!(ShmRawHeader, _pad_tail) + 4,
            SHM_V1_HEADER_SIZE
        );
        assert_eq!(
            std::mem::offset_of!(ShmRawHeader, cuda_graph_break_reason) + 48,
            std::mem::size_of::<ShmRawHeader>()
        );
    }

    #[test]
    fn shm_v2_reader_supports_v1_header_backward_compatibility() {
        let dir = std::env::temp_dir().join(format!(
            "perence_shm_v1_compat_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("v1.shm");
        let writer = ShmTelemetryWriter::create(&path).unwrap();
        let m = ShmEngineMetrics {
            engine: "perence-pro6000".into(),
            model: "Qwen4-35B-A3B-NVFP4".into(),
            timestamp_ns: 42,
            l2_pinned_bytes: 80 * 1024 * 1024,
            l2_owner: "SSM".into(),
            kv_used_pages: 10,
            kv_total_pages: 100,
            prefix_hit_pct: 50.0,
            gdn_slab_mib: 60.0,
            spec_slab_mib: 128.0,
            active_batch: 4,
            layer_timings_ms: vec![0.25; 4],
            dflash_accept_hist: vec![1, 2, 3],
            decode_sms: 64,
            prefill_sms: 124,
            host_kv_swap_mib: 0.0,
            decode_step_ms: 4.5,
            prefill_step_ms: 12.0,
            prefill_tok_per_s: 20_000.0,
            decode_tok_per_s: 1200.0,
            prefill_tokens_in_flight: 2048,
            active_kernel: "v34_moe".into(),
            cuda_graph_hits: 999,
            cuda_graph_breaks: 2,
            cuda_graph_recaptures: 5,
            cuda_graph_break_reason: "masked_verify".into(),
        };
        writer.write(&m).unwrap();
        let loaded_v2 = read_shm_telemetry(&path).unwrap().unwrap();
        assert_eq!(loaded_v2.cuda_graph_hits, 999);
        assert_eq!(loaded_v2.cuda_graph_breaks, 2);
        assert_eq!(loaded_v2.cuda_graph_recaptures, 5);
        assert_eq!(loaded_v2.cuda_graph_break_reason, "masked_verify");

        // Downgrade version field at bytes 8..12 to v1 and confirm reader zeros v2 fields safely.
        let mut raw = std::fs::read(&path).unwrap();
        raw[8..12].copy_from_slice(&SHM_VERSION_V1.to_le_bytes());
        std::fs::write(&path, &raw).unwrap();
        let loaded_v1 = read_shm_telemetry(&path).unwrap().unwrap();
        assert_eq!(loaded_v1.engine, "perence-pro6000");
        assert_eq!(loaded_v1.cuda_graph_hits, 0);
        assert_eq!(loaded_v1.cuda_graph_breaks, 0);
        assert_eq!(loaded_v1.cuda_graph_recaptures, 0);
        assert!(loaded_v1.cuda_graph_break_reason.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
