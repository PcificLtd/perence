use std::fs::OpenOptions;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Result, ensure};
use memmap2::MmapMut;
use serde::{Deserialize, Serialize};

use crate::contracts::{BootTimingReport, ProgressiveReadyState};
use crate::engine::HealthSnapshot;

pub const SHM_SIZE: usize = 8_192;
pub const SHM_MAGIC: u64 = 0x5045_5245_4E43_4531;
pub const SHM_VERSION: u32 = 3;
pub const SHM_JSON_OFFSET: usize = 1_024;
pub const DEFAULT_SHM_PATH: &str = "/dev/shm/perence_telemetry.shm";
pub const PUBLISH_INTERVAL: Duration = Duration::from_millis(200);

pub const MAX_LAYERS: usize = 96;
const MAX_HIST: usize = 16;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub index: u32,
    pub uuid: String,
    pub power_watts: Option<f64>,
    pub utilization_pct: Option<f32>,
    pub memory_used_bytes: u64,
    pub memory_total_bytes: u64,
    pub temperature_c: Option<u32>,
    pub sm_clock_mhz: Option<u32>,
    pub memory_clock_mhz: Option<u32>,
    pub clock_event_reasons: Option<u64>,
    pub energy_mj: Option<u64>,
    pub pcie_tx_kib_s: Option<u32>,
    pub pcie_rx_kib_s: Option<u32>,
    pub nvlink_tx_kib_s: Option<u64>,
    pub nvlink_rx_kib_s: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub engine: String,
    pub model: String,
    pub timestamp_ns: u64,
    pub ready_state: ProgressiveReadyState,
    pub boot: BootTimingReport,
    pub l2_pinned_bytes: u64,
    pub l2_owner: String,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub prefix_hit_pct: f64,
    pub gdn_slab_mib: f64,
    pub spec_slab_mib: f64,
    pub active_batch: u32,
    pub active_slots: u32,
    pub virtual_slots: u32,
    pub hot_slots: u32,
    pub warm_slots: u32,
    pub cold_slots: u32,
    pub layer_timings_ms: Vec<f32>,
    pub dflash_accept_hist: Vec<u32>,
    pub mtp_accept_hist: Vec<u32>,
    pub mtp_depth_hist: Vec<u32>,
    pub mtp_pos_drafted: Vec<u32>,
    pub mtp_pos_accepted: Vec<u32>,
    pub decode_sms: u32,
    pub prefill_sms: u32,
    pub host_kv_swap_mib: f64,
    pub decode_step_ms: f32,
    pub prefill_step_ms: f32,
    pub prefill_tok_per_s: f32,
    pub decode_tok_per_s: f32,
    pub prefill_tokens_in_flight: u32,
    pub active_kernel: String,
    pub cuda_graph_hits: u64,
    pub cuda_graph_breaks: u64,
    pub cuda_graph_recaptures: u64,
    pub cuda_graph_break_reason: String,
    pub tokens_per_second: f64,
    pub power_watts: Option<f64>,
    pub tokens_per_watt: Option<f64>,
    pub gpus: Vec<GpuTelemetry>,
    pub nvlink_tx_kib_s: u64,
    pub nvlink_rx_kib_s: u64,
    pub parallel_balance_ratio: f32,
    pub queue_wait_ms: f32,
    pub queue_depth: u32,
    pub wasted_prefill_tokens: u64,
    pub vm_hwm_mib: Option<f64>,
}

impl TelemetrySnapshot {
    pub fn from_health(health: &HealthSnapshot) -> Self {
        let prefix_hit_pct = if health.cache.lookups == 0 {
            0.0
        } else {
            health.cache.hits as f64 * 100.0 / health.cache.lookups as f64
        };
        let mtp_hist = health.mtp_accept_hist.to_vec();
        Self {
            ready_state: health.ready_state,
            boot: health.boot,
            kv_used_pages: health.kv_used_pages,
            kv_total_pages: health.kv_total_pages,
            prefix_hit_pct,
            gdn_slab_mib: health.cache.hidden_state_bytes as f64 / (1024.0 * 1024.0),
            spec_slab_mib: health.cache.rollback_bytes as f64 / (1024.0 * 1024.0),
            host_kv_swap_mib: health.cache.pager_host_bytes as f64 / (1024.0 * 1024.0),
            active_batch: health.cache.active_slots,
            active_slots: health.cache.active_slots,
            virtual_slots: health.cache.virtual_slots,
            hot_slots: health.cache.hot_slots,
            warm_slots: health.cache.warm_slots,
            cold_slots: health.cache.cold_slots,
            dflash_accept_hist: mtp_hist.clone(),
            mtp_accept_hist: mtp_hist,
            mtp_depth_hist: health.mtp_depth_hist.to_vec(),
            mtp_pos_drafted: health.mtp_pos_drafted.to_vec(),
            mtp_pos_accepted: health.mtp_pos_accepted.to_vec(),
            decode_sms: health.decode_sms,
            prefill_sms: health.prefill_sms,
            decode_step_ms: health.decode_step_ms,
            prefill_step_ms: health.prefill_step_ms,
            prefill_tok_per_s: health.prefill_tok_per_s,
            decode_tok_per_s: health.tokens_per_second as f32,
            prefill_tokens_in_flight: health.prefill_tokens_in_flight,
            tokens_per_second: health.tokens_per_second,
            tokens_per_watt: health.tokens_per_watt,
            queue_wait_ms: health.queue_wait_ms,
            queue_depth: health.queue_depth,
            wasted_prefill_tokens: health.wasted_prefill_tokens,
            parallel_balance_ratio: health.parallel_balance_ratio,
            vm_hwm_mib: read_vm_hwm_mib(),
            ..Self::default()
        }
    }
}

pub struct ShmTelemetryWriter {
    mmap: Mutex<MmapMut>,
    sequence: AtomicU64,
    dropped_frames: AtomicU64,
}

impl std::fmt::Debug for ShmTelemetryWriter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ShmTelemetryWriter")
            .field("sequence", &self.sequence.load(Ordering::Relaxed))
            .field(
                "dropped_frames",
                &self.dropped_frames.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl ShmTelemetryWriter {
    pub fn create(path: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        file.set_len(SHM_SIZE as u64)?;
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        mmap.fill(0);
        put_u64(&mut mmap, 0, SHM_MAGIC);
        put_u32(&mut mmap, 8, SHM_VERSION);
        Ok(Self {
            mmap: Mutex::new(mmap),
            sequence: AtomicU64::new(0),
            dropped_frames: AtomicU64::new(0),
        })
    }

    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }

    pub fn write(&self, snapshot: &TelemetrySnapshot) -> Result<()> {
        let Ok(mut mmap) = self.mmap.try_lock() else {
            self.dropped_frames.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        };
        let json = serde_json::to_vec(snapshot)?;
        ensure!(
            json.len() + 4 <= SHM_SIZE - SHM_JSON_OFFSET,
            "telemetry JSON tail exceeds shared-memory frame"
        );
        let next_even = self.sequence.fetch_add(2, Ordering::SeqCst) + 2;
        let next_odd = next_even - 1;
        store_seqlock(&mut mmap, next_odd);
        fence(Ordering::Release);

        mmap[0..16].fill(0);
        mmap[24..SHM_JSON_OFFSET].fill(0);
        put_u64(&mut mmap, 0, SHM_MAGIC);
        put_u32(&mut mmap, 8, SHM_VERSION);
        put_u32(&mut mmap, 12, snapshot.active_batch);
        put_u64(
            &mut mmap,
            24,
            if snapshot.timestamp_ns == 0 {
                now_ns()
            } else {
                snapshot.timestamp_ns
            },
        );
        put_u64(&mut mmap, 32, snapshot.l2_pinned_bytes);
        put_u32(&mut mmap, 40, snapshot.kv_used_pages);
        put_u32(&mut mmap, 44, snapshot.kv_total_pages);
        put_f64(&mut mmap, 48, snapshot.prefix_hit_pct);
        put_f64(&mut mmap, 56, snapshot.gdn_slab_mib);
        put_f64(&mut mmap, 64, snapshot.spec_slab_mib);
        put_u32(
            &mut mmap,
            72,
            snapshot.layer_timings_ms.len().min(MAX_LAYERS) as u32,
        );
        let hist = if !snapshot.mtp_accept_hist.is_empty() {
            &snapshot.mtp_accept_hist
        } else {
            &snapshot.dflash_accept_hist
        };
        put_u32(&mut mmap, 76, hist.len().min(MAX_HIST) as u32);
        for (index, value) in snapshot
            .layer_timings_ms
            .iter()
            .take(MAX_LAYERS)
            .enumerate()
        {
            put_f32(&mut mmap, 80 + index * 4, *value);
        }
        for (index, value) in hist.iter().take(MAX_HIST).enumerate() {
            put_u32(&mut mmap, 464 + index * 4, *value);
        }
        put_cstr::<32>(&mut mmap, 528, &snapshot.engine);
        put_cstr::<64>(&mut mmap, 560, &snapshot.model);
        put_cstr::<64>(&mut mmap, 624, &snapshot.l2_owner);
        put_u32(&mut mmap, 688, snapshot.decode_sms);
        put_u32(&mut mmap, 692, snapshot.prefill_sms);
        put_f64(&mut mmap, 696, snapshot.host_kv_swap_mib);
        put_f32(&mut mmap, 704, snapshot.decode_step_ms);
        put_f32(&mut mmap, 708, snapshot.prefill_step_ms);
        put_f32(&mut mmap, 712, snapshot.prefill_tok_per_s);
        put_f32(&mut mmap, 716, snapshot.decode_tok_per_s);
        put_u32(&mut mmap, 720, snapshot.prefill_tokens_in_flight);
        put_cstr::<48>(&mut mmap, 724, &snapshot.active_kernel);
        put_u32(&mut mmap, 772, 0);
        put_u64(&mut mmap, 776, snapshot.cuda_graph_hits);
        put_u64(&mut mmap, 784, snapshot.cuda_graph_breaks);
        put_u64(&mut mmap, 792, snapshot.cuda_graph_recaptures);
        put_cstr::<48>(&mut mmap, 800, &snapshot.cuda_graph_break_reason);
        put_u32(&mut mmap, SHM_JSON_OFFSET, json.len() as u32);
        let tail_end = SHM_JSON_OFFSET + 4 + json.len();
        mmap[SHM_JSON_OFFSET + 4..tail_end].copy_from_slice(&json);
        if tail_end < SHM_SIZE {
            mmap[tail_end..SHM_SIZE].fill(0);
        }

        fence(Ordering::Release);
        store_seqlock(&mut mmap, next_even);
        Ok(())
    }
}

fn store_seqlock(mmap: &mut [u8], value: u64) {
    let ptr = mmap[16..24].as_mut_ptr() as *mut AtomicU64;
    unsafe {
        (*ptr).store(value, Ordering::Release);
    }
}

pub async fn run_publisher(
    writer: Arc<ShmTelemetryWriter>,
    snapshot: Arc<tokio::sync::RwLock<TelemetrySnapshot>>,
) -> Result<()> {
    let mut interval = tokio::time::interval(PUBLISH_INTERVAL);
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        interval.tick().await;
        let current = snapshot.read().await.clone();
        if let Err(error) = writer.write(&current) {
            tracing::warn!(%error, "telemetry write skipped");
        }
    }
}

pub fn tokens_per_joule(
    tokens: u64,
    elapsed_seconds: f64,
    power_watts: Option<f64>,
) -> Option<f64> {
    let power = power_watts?;
    if tokens == 0
        || !elapsed_seconds.is_finite()
        || elapsed_seconds <= 0.0
        || !power.is_finite()
        || power <= 0.0
    {
        return None;
    }
    Some(tokens as f64 / (power * elapsed_seconds))
}

pub fn tokens_per_watt(tokens_per_second: f64, power_watts: Option<f64>) -> Option<f64> {
    let power = power_watts?;
    if !tokens_per_second.is_finite()
        || tokens_per_second < 0.0
        || !power.is_finite()
        || power <= 0.0
    {
        return None;
    }
    Some(tokens_per_second / power)
}

pub fn sample_gpu_telemetry() -> Vec<GpuTelemetry> {
    let env = std::env::var("PERENCE_GPU_IDS")
        .ok()
        .or_else(|| std::env::var("CUDA_VISIBLE_DEVICES").ok());
    let selectors: Vec<String> = env
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let refs: Vec<&str> = selectors.iter().take(2).map(String::as_str).collect();
    nvml_sample_devices(&refs)
}

pub fn pair_power_watts(readings: &[GpuTelemetry]) -> Option<f64> {
    let [a, b] = readings else {
        return None;
    };
    if a.index == b.index || (!a.uuid.is_empty() && a.uuid == b.uuid) {
        return None;
    }
    let positive = |watts: &f64| watts.is_finite() && *watts > 0.0;
    let total = a.power_watts.filter(positive)? + b.power_watts.filter(positive)?;
    total.is_finite().then_some(total)
}

impl TelemetrySnapshot {
    pub fn set_gpus(&mut self, gpus: Vec<GpuTelemetry>) {
        self.power_watts = pair_power_watts(&gpus);
        self.tokens_per_watt = tokens_per_watt(self.tokens_per_second, self.power_watts);
        self.nvlink_tx_kib_s = gpus
            .iter()
            .filter_map(|g| g.nvlink_tx_kib_s)
            .fold(0u64, u64::saturating_add);
        self.nvlink_rx_kib_s = gpus
            .iter()
            .filter_map(|g| g.nvlink_rx_kib_s)
            .fold(0u64, u64::saturating_add);
        self.gpus = gpus;
    }
}

pub fn read_vm_hwm_mib() -> Option<f64> {
    let bytes = crate::host_runtime::read_vm_hwm_bytes(std::process::id()).ok()?;
    (bytes > 0).then_some(bytes as f64 / (1024.0 * 1024.0))
}

#[cfg(target_os = "linux")]
mod nvml {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::sync::{Mutex, OnceLock};

    use super::GpuTelemetry;

    const NVML_SUCCESS: c_int = 0;
    const NVML_TEMPERATURE_GPU: c_int = 0;
    const NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX: u32 = 138;
    const NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX: u32 = 139;
    const NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: u32 = 3;
    const NVML_SCOPE_ALL_LINKS: u32 = u32::MAX;

    #[repr(C)]
    struct NvmlUtilization {
        gpu: u32,
        memory: u32,
    }

    #[repr(C)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NvmlFieldValue {
        field_id: u32,
        scope_id: u32,
        timestamp: i64,
        latency_usec: i64,
        value_type: u32,
        nvml_return: c_int,
        value: u64,
    }

    type InitFn = unsafe extern "C" fn() -> c_int;
    type CountFn = unsafe extern "C" fn(*mut u32) -> c_int;
    type HandleFn = unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int;
    type UuidFn = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> c_int;
    type PowerFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> c_int;
    type UtilFn = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int;
    type MemFn = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
    type DomainFn = unsafe extern "C" fn(*mut c_void, c_int, *mut u32) -> c_int;
    type CounterFn = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
    type FieldsFn = unsafe extern "C" fn(*mut c_void, c_int, *mut NvmlFieldValue) -> c_int;

    struct NvmlApi {
        _lib: *mut c_void,
        count: CountFn,
        handle_by_index: HandleFn,
        uuid: UuidFn,
        power: PowerFn,
        util: UtilFn,
        memory: MemFn,
        temp: DomainFn,
        clock: Option<DomainFn>,
        pci: Option<DomainFn>,
        energy: Option<CounterFn>,
        reasons: Option<CounterFn>,
        fields: Option<FieldsFn>,
        prev_nvlink: std::collections::HashMap<u32, (u64, u64, std::time::Instant)>,
    }

    unsafe impl Send for NvmlApi {}

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &[u8]) -> Option<T> {
        let ptr = unsafe { libc::dlsym(lib, name.as_ptr() as *const c_char) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&ptr) })
        }
    }

    fn load() -> Option<NvmlApi> {
        let lib = unsafe { libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_LAZY) };
        if lib.is_null() {
            return None;
        }
        unsafe {
            let init: InitFn = sym(lib, b"nvmlInit_v2\0").or_else(|| sym(lib, b"nvmlInit\0"))?;
            if init() != NVML_SUCCESS {
                libc::dlclose(lib);
                return None;
            }
            let count: CountFn = sym(lib, b"nvmlDeviceGetCount_v2\0")?;
            let handle_by_index: HandleFn = sym(lib, b"nvmlDeviceGetHandleByIndex_v2\0")?;
            let uuid: UuidFn = sym(lib, b"nvmlDeviceGetUUID\0")?;
            let power: PowerFn = sym(lib, b"nvmlDeviceGetPowerUsage\0")?;
            let util: UtilFn = sym(lib, b"nvmlDeviceGetUtilizationRates\0")?;
            let memory: MemFn = sym(lib, b"nvmlDeviceGetMemoryInfo\0")?;
            let temp: DomainFn = sym(lib, b"nvmlDeviceGetTemperature\0")?;
            let fields: Option<FieldsFn> = sym(lib, b"nvmlDeviceGetFieldValues\0");
            Some(NvmlApi {
                _lib: lib,
                count,
                handle_by_index,
                uuid,
                power,
                util,
                memory,
                temp,
                clock: sym(lib, b"nvmlDeviceGetClockInfo\0"),
                pci: sym(lib, b"nvmlDeviceGetPcieThroughput\0"),
                energy: sym(lib, b"nvmlDeviceGetTotalEnergyConsumption\0"),
                reasons: sym(lib, b"nvmlDeviceGetCurrentClocksEventReasons\0"),
                fields,
                prev_nvlink: std::collections::HashMap::new(),
            })
        }
    }

    pub fn sample(selectors: &[&str]) -> Vec<GpuTelemetry> {
        static API: OnceLock<Option<Mutex<NvmlApi>>> = OnceLock::new();
        let Some(mutex) = API.get_or_init(|| load().map(Mutex::new)).as_ref() else {
            return Vec::new();
        };
        let Ok(mut api) = mutex.lock() else {
            return Vec::new();
        };
        let mut device_count = 0u32;
        if unsafe { (api.count)(&mut device_count) } != NVML_SUCCESS {
            return Vec::new();
        }
        let mut out = Vec::new();
        for index in 0..device_count {
            let mut handle: *mut c_void = std::ptr::null_mut();
            if unsafe { (api.handle_by_index)(index, &mut handle) } != NVML_SUCCESS {
                continue;
            }
            let mut uuid_buf = [0 as std::ffi::c_char; 96];
            let uuid = if unsafe { (api.uuid)(handle, uuid_buf.as_mut_ptr(), 96) } == NVML_SUCCESS {
                unsafe { CStr::from_ptr(uuid_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                String::new()
            };
            let index_str = index.to_string();
            if !selectors.is_empty()
                && !selectors
                    .iter()
                    .any(|sel| *sel == index_str || (!uuid.is_empty() && *sel == uuid))
            {
                continue;
            }
            let mut power_mw = 0u32;
            let power_watts = (unsafe { (api.power)(handle, &mut power_mw) } == NVML_SUCCESS
                && power_mw > 0)
                .then_some(f64::from(power_mw) / 1_000.0);
            let mut util = NvmlUtilization { gpu: 0, memory: 0 };
            let utilization_pct = (unsafe { (api.util)(handle, &mut util) } == NVML_SUCCESS)
                .then_some(util.gpu as f32);
            let mut mem = NvmlMemory {
                total: 0,
                free: 0,
                used: 0,
            };
            let (memory_used_bytes, memory_total_bytes) =
                if unsafe { (api.memory)(handle, &mut mem) } == NVML_SUCCESS {
                    (mem.used, mem.total)
                } else {
                    (0, 0)
                };
            let domain = |query: Option<DomainFn>, kind| {
                let mut value = 0;
                (unsafe { query?(handle, kind, &mut value) } == NVML_SUCCESS).then_some(value)
            };
            let counter = |query: Option<CounterFn>| {
                let mut value = 0;
                (unsafe { query?(handle, &mut value) } == NVML_SUCCESS).then_some(value)
            };
            let mut temperature = 0u32;
            let temperature_c =
                (unsafe { (api.temp)(handle, NVML_TEMPERATURE_GPU, &mut temperature) }
                    == NVML_SUCCESS)
                    .then_some(temperature);
            let (nvlink_tx_kib_s, nvlink_rx_kib_s) = if let Some(fields_fn) = api.fields {
                let mut fields = [
                    NvmlFieldValue {
                        field_id: NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX,
                        scope_id: NVML_SCOPE_ALL_LINKS,
                        timestamp: 0,
                        latency_usec: 0,
                        value_type: 0,
                        nvml_return: 1,
                        value: 0,
                    },
                    NvmlFieldValue {
                        field_id: NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX,
                        scope_id: NVML_SCOPE_ALL_LINKS,
                        timestamp: 0,
                        latency_usec: 0,
                        value_type: 0,
                        nvml_return: 1,
                        value: 0,
                    },
                ];
                if unsafe { fields_fn(handle, 2, fields.as_mut_ptr()) } == NVML_SUCCESS {
                    let tx_total = (fields[0].nvml_return == NVML_SUCCESS
                        && fields[0].value_type == NVML_VALUE_TYPE_UNSIGNED_LONG_LONG)
                        .then_some(fields[0].value);
                    let rx_total = (fields[1].nvml_return == NVML_SUCCESS
                        && fields[1].value_type == NVML_VALUE_TYPE_UNSIGNED_LONG_LONG)
                        .then_some(fields[1].value);
                    if let (Some(tx_now), Some(rx_now)) = (tx_total, rx_total) {
                        let now = std::time::Instant::now();
                        let rates = if let Some((prev_tx, prev_rx, prev_at)) =
                            api.prev_nvlink.get(&index).copied()
                        {
                            let dt = now.duration_since(prev_at).as_secs_f64();
                            if dt > 0.0 && tx_now >= prev_tx && rx_now >= prev_rx {
                                (
                                    Some(((tx_now - prev_tx) as f64 / dt) as u64),
                                    Some(((rx_now - prev_rx) as f64 / dt) as u64),
                                )
                            } else {
                                (None, None)
                            }
                        } else {
                            (None, None)
                        };
                        api.prev_nvlink.insert(index, (tx_now, rx_now, now));
                        rates
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            out.push(GpuTelemetry {
                index,
                uuid,
                power_watts,
                utilization_pct,
                memory_used_bytes,
                memory_total_bytes,
                temperature_c,
                sm_clock_mhz: domain(api.clock, 1),
                memory_clock_mhz: domain(api.clock, 2),
                clock_event_reasons: counter(api.reasons),
                energy_mj: counter(api.energy),
                pcie_tx_kib_s: domain(api.pci, 0),
                pcie_rx_kib_s: domain(api.pci, 1),
                nvlink_tx_kib_s,
                nvlink_rx_kib_s,
            });
            if out.len() == 2 {
                break;
            }
        }
        out
    }
}

#[cfg(target_os = "linux")]
fn nvml_sample_devices(selectors: &[&str]) -> Vec<GpuTelemetry> {
    nvml::sample(selectors)
}

#[cfg(not(target_os = "linux"))]
fn nvml_sample_devices(_selectors: &[&str]) -> Vec<GpuTelemetry> {
    Vec::new()
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0)
}

fn put_u32(frame: &mut [u8], offset: usize, value: u32) {
    frame[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(frame: &mut [u8], offset: usize, value: u64) {
    frame[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_f32(frame: &mut [u8], offset: usize, value: f32) {
    put_u32(frame, offset, value.to_bits());
}

fn put_f64(frame: &mut [u8], offset: usize, value: f64) {
    put_u64(frame, offset, value.to_bits());
}

fn put_cstr<const N: usize>(frame: &mut [u8], offset: usize, value: &str) {
    let length = value.len().min(N - 1);
    frame[offset..offset + length].copy_from_slice(&value.as_bytes()[..length]);
    frame[offset + length] = 0;
}
