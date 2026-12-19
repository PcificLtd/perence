use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCoreInfo {
    pub cpu: usize,
    pub max_khz: u64,
    pub l3_bytes: u64,
    pub numa_node: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    pub effective_cpus: usize,
    pub best_dispatch_cpu: usize,
    pub numa_nodes: usize,
    pub has_asymmetric_cores: bool,
    pub p_cores: Vec<usize>,
    pub e_cores: Vec<usize>,
    pub service_cpus: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostBudget {
    pub effective_cpus: usize,
    pub effective_ram_bytes: usize,
    pub boot_reader_threads: usize,
    pub boot_ring_slots: usize,
    pub boot_chunk_bytes: usize,
    pub max_host_snaps: usize,
    pub tokenize_workers_cap: usize,
    pub vision_workers_cap: usize,
    pub blind_cache_max_bytes: usize,
}

pub fn parse_sysfs_cache_size_bytes(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (digits, mult) = match s.as_bytes().last().copied() {
        Some(b'K' | b'k') => (&s[..s.len() - 1], 1024u64),
        Some(b'M' | b'm') => (&s[..s.len() - 1], 1024u64 * 1024),
        Some(b'G' | b'g') => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        _ => (s, 1u64),
    };
    digits.trim().parse::<u64>().ok()?.checked_mul(mult)
}

pub fn parse_cgroup_v2_cpu_max(raw: &str) -> Option<usize> {
    let mut it = raw.split_whitespace();
    let quota_s = it.next()?;
    let period_s = it.next()?;
    if quota_s == "max" {
        return None;
    }
    let quota: u64 = quota_s.parse().ok()?;
    let period: u64 = period_s.parse().ok()?;
    if period == 0 || quota == 0 {
        return None;
    }
    Some(quota.div_ceil(period).max(1) as usize)
}

pub fn parse_cgroup_memory_max(raw: &str) -> Option<usize> {
    let t = raw.trim();
    if t.is_empty() || t == "max" {
        return None;
    }
    let v: u64 = t.parse().ok()?;
    if v == 0 || v >= (1u64 << 50) {
        return None;
    }
    Some(v as usize)
}

fn read_cgroup_cpus() -> Option<usize> {
    if let Ok(s) = fs::read_to_string("/sys/fs/cgroup/cpu.max")
        && let Some(c) = parse_cgroup_v2_cpu_max(&s)
    {
        return Some(c);
    }
    if let (Ok(qs), Ok(ps)) = (
        fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
        fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    ) {
        let q: i64 = qs.trim().parse().ok()?;
        let p: i64 = ps.trim().parse().ok()?;
        if q > 0 && p > 0 {
            return Some(((q as u64).div_ceil(p as u64)).max(1) as usize);
        }
    }
    None
}

fn read_sys_mem_bytes() -> usize {
    #[cfg(unix)]
    unsafe {
        let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
        let page_size = libc::sysconf(libc::_SC_PAGE_SIZE);
        if pages > 0 && page_size > 0 {
            return (pages as usize).saturating_mul(page_size as usize);
        }
    }
    8 * 1024 * 1024 * 1024
}

fn read_cgroup_mem_bytes() -> Option<usize> {
    for p in [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ] {
        if Path::new(p).exists()
            && let Ok(s) = fs::read_to_string(p)
            && let Some(b) = parse_cgroup_memory_max(&s)
        {
            return Some(b);
        }
    }
    None
}

fn read_allowed_cpu_ids() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut raw: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of_val(&raw), &mut raw) == 0 {
            let mut ids = Vec::new();
            for cpu in 0..1024usize {
                if libc::CPU_ISSET(cpu, &raw) {
                    ids.push(cpu);
                }
            }
            if !ids.is_empty() {
                return ids;
            }
        }
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    (0..avail).collect()
}

fn read_cpu_info(cpu: usize) -> CpuCoreInfo {
    let max_khz = fs::read_to_string(format!(
        "/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq"
    ))
    .ok()
    .and_then(|s| s.trim().parse::<u64>().ok())
    .unwrap_or(0);
    let mut l3_bytes = 0u64;
    for idx in 0..6 {
        let lvl = fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/cache/index{idx}/level"
        ));
        if lvl.ok().is_some_and(|s| s.trim() == "3")
            && let Ok(sz) = fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/cache/index{idx}/size"
            ))
            && let Some(b) = parse_sysfs_cache_size_bytes(&sz)
        {
            l3_bytes = l3_bytes.max(b);
        }
    }
    let mut numa_node = 0i32;
    if let Ok(rd) = fs::read_dir(format!("/sys/devices/system/cpu/cpu{cpu}")) {
        for ent in rd.flatten() {
            if let Some(name) = ent.file_name().to_str()
                && let Some(num) = name.strip_prefix("node")
                && let Ok(n) = num.parse::<i32>()
            {
                numa_node = n;
                break;
            }
        }
    }
    CpuCoreInfo {
        cpu,
        max_khz,
        l3_bytes,
        numa_node,
    }
}

pub fn classify_cpu_topology(infos: &[CpuCoreInfo], effective_cpus: usize) -> CpuTopology {
    if infos.is_empty() {
        return CpuTopology {
            effective_cpus: effective_cpus.max(1),
            best_dispatch_cpu: 0,
            numa_nodes: 1,
            has_asymmetric_cores: false,
            p_cores: vec![0],
            e_cores: Vec::new(),
            service_cpus: Vec::new(),
        };
    }
    let mut ranked = infos.to_vec();
    ranked.sort_by(|a, b| {
        b.l3_bytes
            .cmp(&a.l3_bytes)
            .then_with(|| b.max_khz.cmp(&a.max_khz))
            .then_with(|| a.cpu.cmp(&b.cpu))
    });
    let max_khz = ranked.iter().map(|c| c.max_khz).max().unwrap_or(0);
    let min_khz = ranked.iter().map(|c| c.max_khz).filter(|&k| k > 0).min().unwrap_or(max_khz);
    let has_asymmetric = max_khz > 0 && min_khz > 0 && (max_khz * 100) / min_khz >= 115;
    let p_thr = if has_asymmetric { (max_khz + min_khz) / 2 } else { 0 };
    let mut p_cores = Vec::new();
    let mut e_cores = Vec::new();
    let mut nodes = Vec::new();
    for c in &ranked {
        if !nodes.contains(&c.numa_node) {
            nodes.push(c.numa_node);
        }
        if has_asymmetric && c.max_khz > 0 && c.max_khz < p_thr {
            e_cores.push(c.cpu);
        } else {
            p_cores.push(c.cpu);
        }
    }
    let best_dispatch_cpu = ranked[0].cpu;
    let service_cpus: Vec<usize> = if ranked.len() >= 2 {
        ranked
            .iter()
            .map(|c| c.cpu)
            .filter(|&id| id != best_dispatch_cpu)
            .collect()
    } else {
        vec![best_dispatch_cpu]
    };
    CpuTopology {
        effective_cpus: effective_cpus.max(1).min(ranked.len()),
        best_dispatch_cpu,
        numa_nodes: nodes.len().max(1),
        has_asymmetric_cores: has_asymmetric,
        p_cores,
        e_cores,
        service_cpus,
    }
}

pub fn host_topology() -> &'static CpuTopology {
    static TOPO: OnceLock<CpuTopology> = OnceLock::new();
    TOPO.get_or_init(|| {
        let ids = read_allowed_cpu_ids();
        let infos: Vec<CpuCoreInfo> = ids.into_iter().map(read_cpu_info).collect();
        let eff = match read_cgroup_cpus() {
            Some(cg) => infos.len().min(cg).max(1),
            None => infos.len().max(1),
        };
        classify_cpu_topology(&infos, eff)
    })
}

pub fn apply_cpu_list_to_current_thread(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    #[cfg(target_os = "linux")]
    unsafe {
        let mut raw: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            if c < 1024 {
                libc::CPU_SET(c, &mut raw);
            }
        }
        return libc::sched_setaffinity(0, std::mem::size_of_val(&raw), &raw) == 0;
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpus;
        false
    }
}

pub fn pin_current_thread_to_best_dispatch_core() -> usize {
    let topo = host_topology();
    let _ = apply_cpu_list_to_current_thread(&[topo.best_dispatch_cpu]);
    topo.best_dispatch_cpu
}

pub fn restore_service_cpus() {
    let topo = host_topology();
    let _ = apply_cpu_list_to_current_thread(&topo.service_cpus);
}

type PoolJob = Box<dyn FnOnce() + Send + 'static>;

struct PoolInner {
    queue: Mutex<VecDeque<PoolJob>>,
    cv: Condvar,
    stop: AtomicBool,
}

pub struct BoundedWorkerPool {
    inner: Arc<PoolInner>,
}

impl BoundedWorkerPool {
    pub fn spawn(workers: usize, cpus: Vec<usize>) -> Self {
        let inner = Arc::new(PoolInner {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let n = workers.max(1);
        for _ in 0..n {
            let ic = Arc::clone(&inner);
            let cc = cpus.clone();
            let _ = std::thread::Builder::new()
                .name("mg5090-pool".to_string())
                .spawn(move || {
                    let _ = apply_cpu_list_to_current_thread(&cc);
                    loop {
                        let job = {
                            let mut q = ic.queue.lock().unwrap();
                            while q.is_empty() && !ic.stop.load(Ordering::Relaxed) {
                                q = ic.cv.wait(q).unwrap();
                            }
                            if ic.stop.load(Ordering::Relaxed) && q.is_empty() {
                                return;
                            }
                            q.pop_front()
                        };
                        if let Some(j) = job {
                            j();
                        }
                    }
                });
        }
        Self { inner }
    }

    pub fn submit<F: FnOnce() + Send + 'static>(&self, f: F) {
        let mut q = self.inner.queue.lock().unwrap();
        q.push_back(Box::new(f));
        self.inner.cv.notify_one();
    }
}

impl Drop for BoundedWorkerPool {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Relaxed);
        self.inner.cv.notify_all();
    }
}

pub fn service_worker_pool() -> &'static BoundedWorkerPool {
    static POOL: OnceLock<BoundedWorkerPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let topo = host_topology();
        let workers = (topo.effective_cpus / 2).clamp(1, 16);
        let cpus = if topo.service_cpus.is_empty() {
            topo.p_cores.clone()
        } else {
            topo.service_cpus.clone()
        };
        BoundedWorkerPool::spawn(workers, cpus)
    })
}

pub fn detect_effective_cpus() -> usize {
    host_topology().effective_cpus
}

pub fn detect_effective_ram_bytes() -> usize {
    let phys = read_sys_mem_bytes();
    match read_cgroup_mem_bytes() {
        Some(cg) => phys.min(cg),
        None => phys,
    }
}

pub fn compute_host_budget(
    effective_cpus: usize,
    effective_ram_bytes: usize,
    swa_slot_bytes: usize,
    is_memfs: bool,
) -> HostBudget {
    let cpus = effective_cpus.max(1);
    let boot_reader_threads = if cpus <= 2 {
        1
    } else if is_memfs {
        cpus.min(24)
    } else {
        (cpus / 2).clamp(2, 16)
    };
    let ring_budget = (effective_ram_bytes / 16).clamp(64 * 1024 * 1024, 512 * 1024 * 1024);
    let boot_chunk_bytes = if ring_budget >= 256 * 1024 * 1024 {
        64 * 1024 * 1024
    } else {
        32 * 1024 * 1024
    };
    let boot_ring_slots = (ring_budget / boot_chunk_bytes).clamp(2, 8);
    let snap_ram_budget = effective_ram_bytes / 4;
    let max_host_snaps = snap_ram_budget
        .checked_div(swa_slot_bytes)
        .map_or(16, |n| n.clamp(4, 256));
    let tokenize_workers_cap = if cpus < 4 {
        1
    } else {
        (cpus / 2).clamp(1, 24)
    };
    let vision_workers_cap = if cpus < 4 { 1 } else { (cpus / 4).clamp(1, 8) };
    let blind_cache_max_bytes = (effective_ram_bytes / 8).clamp(64 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
    HostBudget {
        effective_cpus: cpus,
        effective_ram_bytes,
        boot_reader_threads,
        boot_ring_slots,
        boot_chunk_bytes,
        max_host_snaps,
        tokenize_workers_cap,
        vision_workers_cap,
        blind_cache_max_bytes,
    }
}

pub fn detect_host_budget(swa_slot_bytes: usize, is_memfs: bool) -> HostBudget {
    compute_host_budget(
        detect_effective_cpus(),
        detect_effective_ram_bytes(),
        swa_slot_bytes,
        is_memfs,
    )
}
