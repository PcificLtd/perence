use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub const MAX_CPUS: usize = 1024;

pub const MAX_VISION_ECORE_WORKERS: usize = 10;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSet {
    words: [u64; MAX_CPUS / 64],
}

impl CpuSet {
    pub fn empty() -> Self {
        Self {
            words: [0u64; MAX_CPUS / 64],
        }
    }

    pub fn from_cpus<I: IntoIterator<Item = usize>>(cpus: I) -> Self {
        let mut set = Self::empty();
        for cpu in cpus {
            set.insert(cpu);
        }
        set
    }

    pub fn single(cpu: usize) -> Option<Self> {
        (cpu < MAX_CPUS).then(|| {
            let mut set = Self::empty();
            set.insert(cpu);
            set
        })
    }

    pub fn insert(&mut self, cpu: usize) {
        if cpu < MAX_CPUS {
            self.words[cpu / 64] |= 1 << (cpu % 64);
        }
    }

    pub fn remove(&mut self, cpu: usize) {
        if cpu < MAX_CPUS {
            self.words[cpu / 64] &= !(1 << (cpu % 64));
        }
    }

    pub fn without(&self, cpu: usize) -> Self {
        let mut copy = self.clone();
        copy.remove(cpu);
        copy
    }

    pub fn intersection(&self, other: &Self) -> Self {
        let mut words = [0u64; MAX_CPUS / 64];
        for (dst, (&a, &b)) in words.iter_mut().zip(self.words.iter().zip(other.words.iter())) {
            *dst = a & b;
        }
        Self { words }
    }

    pub fn contains(&self, cpu: usize) -> bool {
        cpu < MAX_CPUS && self.words[cpu / 64] & (1 << (cpu % 64)) != 0
    }

    pub fn len(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    pub fn cpus(&self) -> impl Iterator<Item = usize> + '_ {
        (0..MAX_CPUS).filter(|&cpu| self.contains(cpu))
    }

    pub fn of_current_thread() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            let mut raw: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&raw), &mut raw) };
            (rc == 0).then(|| {
                let mut words = [0u64; MAX_CPUS / 64];
                for cpu in 0..MAX_CPUS {
                    if unsafe { libc::CPU_ISSET(cpu, &raw) } {
                        words[cpu / 64] |= 1 << (cpu % 64);
                    }
                }
                Self { words }
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    pub fn apply_to_current_thread(&self) -> bool {
        if self.is_empty() {
            return false;
        }
        #[cfg(target_os = "linux")]
        {
            let mut raw: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            for cpu in self.cpus() {
                unsafe { libc::CPU_SET(cpu, &mut raw) };
            }
            unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&raw), &raw) == 0 }
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCoreInfo {
    pub cpu: usize,
    pub max_khz: u64,
    pub l3_bytes: u64,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    pub gpu_worker_cpu: Option<usize>,
    pub p_core_pool: Vec<usize>,
    pub e_core_pool: Vec<usize>,
    pub service_cpus: CpuSet,
    pub is_hybrid: bool,
}

impl CpuTopology {
    pub fn from_core_info(cores: &[CpuCoreInfo], allowed: Option<&CpuSet>) -> Self {
        let filtered: Vec<CpuCoreInfo> = cores
            .iter()
            .copied()
            .filter(|c| allowed.is_none_or(|a| a.contains(c.cpu)))
            .collect();

        if filtered.is_empty() {
            let service_cpus = allowed.cloned().unwrap_or_else(CpuSet::empty);
            let fallback: Vec<usize> = service_cpus.cpus().collect();
            return Self {
                gpu_worker_cpu: None,
                p_core_pool: fallback.clone(),
                e_core_pool: fallback,
                service_cpus,
                is_hybrid: false,
            };
        }

        let max_khz = filtered.iter().map(|c| c.max_khz).max().unwrap_or(0);
        let min_khz = filtered.iter().map(|c| c.max_khz).min().unwrap_or(0);
        let is_hybrid = max_khz > 0 && max_khz.saturating_sub(min_khz) * 10 >= max_khz;

        let all_allowed = allowed
            .cloned()
            .unwrap_or_else(|| CpuSet::from_cpus(filtered.iter().map(|c| c.cpu)));

        if !is_hybrid {
            let mut cpus: Vec<CpuCoreInfo> = filtered;
            cpus.sort_by(|a, b| {
                b.l3_bytes
                    .cmp(&a.l3_bytes)
                    .then_with(|| b.max_khz.cmp(&a.max_khz))
                    .then_with(|| a.cpu.cmp(&b.cpu))
            });
            let ordered: Vec<usize> = cpus.into_iter().map(|c| c.cpu).collect();
            return Self {
                gpu_worker_cpu: None,
                p_core_pool: ordered.clone(),
                e_core_pool: ordered,
                service_cpus: all_allowed,
                is_hybrid: false,
            };
        }

        let p_threshold = max_khz.saturating_mul(95) / 100;
        let mut p_cores: Vec<CpuCoreInfo> = filtered
            .iter()
            .copied()
            .filter(|c| c.max_khz >= p_threshold)
            .collect();
        let mut e_cores: Vec<CpuCoreInfo> = filtered
            .iter()
            .copied()
            .filter(|c| c.max_khz < p_threshold)
            .collect();

        let rank = |a: &CpuCoreInfo, b: &CpuCoreInfo| {
            b.l3_bytes
                .cmp(&a.l3_bytes)
                .then_with(|| b.max_khz.cmp(&a.max_khz))
                .then_with(|| a.cpu.cmp(&b.cpu))
        };
        p_cores.sort_by(rank);
        e_cores.sort_by(rank);

        let gpu_worker_cpu = p_cores.first().map(|c| c.cpu);
        let p_core_pool: Vec<usize> = p_cores
            .iter()
            .skip(1)
            .map(|c| c.cpu)
            .collect();
        let e_core_pool: Vec<usize> = e_cores.iter().map(|c| c.cpu).collect();

        let service_cpus = match gpu_worker_cpu {
            Some(gpu_cpu) if all_allowed.len() >= 2 => all_allowed.without(gpu_cpu),
            _ => all_allowed,
        };

        Self {
            gpu_worker_cpu,
            p_core_pool: if p_core_pool.is_empty() {
                service_cpus.cpus().collect()
            } else {
                p_core_pool
            },
            e_core_pool: if e_core_pool.is_empty() {
                service_cpus.cpus().collect()
            } else {
                e_core_pool
            },
            service_cpus,
            is_hybrid: true,
        }
    }

    pub fn collect_core_info_with_reader<F>(
        allowed: Option<&CpuSet>,
        mut read_file: F,
    ) -> Vec<CpuCoreInfo>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cores = Vec::new();
        for cpu in 0..MAX_CPUS {
            if allowed.is_some_and(|a| !a.contains(cpu)) {
                continue;
            }
            let freq_path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
            let Some(raw_freq) = read_file(&freq_path) else {
                continue;
            };
            let Ok(max_khz) = raw_freq.trim().parse::<u64>() else {
                continue;
            };
            let l3_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/size");
            let l3_bytes = read_file(&l3_path)
                .and_then(|s| parse_sysfs_cache_size_bytes(&s))
                .unwrap_or(0);
            cores.push(CpuCoreInfo {
                cpu,
                max_khz,
                l3_bytes,
            });
        }
        cores
    }

    pub fn detect() -> Self {
        #[cfg(target_os = "linux")]
        {
            let allowed = CpuSet::of_current_thread();
            let cores = Self::collect_core_info_with_reader(allowed.as_ref(), |path| {
                std::fs::read_to_string(path).ok()
            });
            Self::from_core_info(&cores, allowed.as_ref())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let n = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4);
            let cpus: Vec<usize> = (0..n).collect();
            Self {
                gpu_worker_cpu: None,
                p_core_pool: cpus.clone(),
                e_core_pool: cpus.clone(),
                service_cpus: CpuSet::from_cpus(cpus),
                is_hybrid: false,
            }
        }
    }
}

static SERVICE_CPUS: OnceLock<CpuSet> = OnceLock::new();
static HOST_TOPOLOGY: OnceLock<CpuTopology> = OnceLock::new();

pub fn host_topology() -> &'static CpuTopology {
    HOST_TOPOLOGY.get_or_init(CpuTopology::detect)
}

pub fn pin_current_thread_to_cpu(cpu: usize) -> bool {
    let _ = host_topology();
    let (Some(allowed), Some(target)) = (CpuSet::of_current_thread(), CpuSet::single(cpu)) else {
        return false;
    };
    if !target.apply_to_current_thread() {
        return false;
    }
    let service = if allowed.len() >= 2 {
        allowed.without(cpu)
    } else {
        allowed
    };
    SERVICE_CPUS.get_or_init(|| service);
    true
}

pub fn restore_service_cpus() {
    if let Some(cpus) = SERVICE_CPUS.get() {
        cpus.apply_to_current_thread();
    }
}

pub fn pin_current_thread_to_pool(target_cpus: &[usize]) {
    if target_cpus.is_empty() {
        restore_service_cpus();
        return;
    }
    let desired = CpuSet::from_cpus(target_cpus.iter().copied());
    let effective = match SERVICE_CPUS.get() {
        Some(service) => {
            let inter = desired.intersection(service);
            if inter.is_empty() {
                service.clone()
            } else {
                inter
            }
        }
        None => desired,
    };
    effective.apply_to_current_thread();
}

type BoxedTask = Box<dyn FnOnce() + Send + 'static>;

struct PoolQueue {
    tasks: VecDeque<BoxedTask>,
    shutdown: bool,
}

pub struct BoundedWorkerPool {
    name: &'static str,
    worker_count: usize,
    queue: Arc<(Mutex<PoolQueue>, Condvar)>,
    _threads: Vec<std::thread::JoinHandle<()>>,
}

thread_local! {
    static IN_BOUNDED_POOL: AtomicBool = const { AtomicBool::new(false) };
}

impl BoundedWorkerPool {
    pub fn new(name: &'static str, worker_count: usize, pinned_cpus: Vec<usize>) -> Self {
        let worker_count = worker_count.max(1);
        let queue = Arc::new((
            Mutex::new(PoolQueue {
                tasks: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut threads = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let q = Arc::clone(&queue);
            let cpus = pinned_cpus.clone();
            let handle = std::thread::Builder::new()
                .name(format!("{name}-{idx}"))
                .spawn(move || {
                    pin_current_thread_to_pool(&cpus);
                    IN_BOUNDED_POOL.with(|flag| flag.store(true, Ordering::Relaxed));
                    loop {
                        let task = {
                            let (lock, cv) = &*q;
                            let mut guard = lock
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            loop {
                                if let Some(task) = guard.tasks.pop_front() {
                                    break Some(task);
                                }
                                if guard.shutdown {
                                    break None;
                                }
                                guard = cv
                                    .wait(guard)
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                        };
                        let Some(task) = task else {
                            break;
                        };
                        task();
                    }
                })
                .expect("spawn bounded worker pool thread");
            threads.push(handle);
        }
        Self {
            name,
            worker_count,
            queue,
            _threads: threads,
        }
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn worker_count(&self) -> usize {
        self.worker_count
    }

    pub fn parallel_for<F>(&self, len: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if len == 0 {
            return;
        }
        let in_pool = IN_BOUNDED_POOL.with(|flag| flag.load(Ordering::Relaxed));
        if len == 1 || self.worker_count <= 1 || in_pool {
            for idx in 0..len {
                f(idx);
            }
            return;
        }

        let chunks = len.min(self.worker_count);
        let next_idx = Arc::new(AtomicUsize::new(0));
        let remaining = Arc::new((Mutex::new(chunks), Condvar::new()));
        let panic_flag = Arc::new(AtomicBool::new(false));
        let f_ptr = (&f as *const F) as usize;

        {
            let (lock, cv) = &*self.queue;
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for _ in 0..chunks {
                let next = Arc::clone(&next_idx);
                let rem = Arc::clone(&remaining);
                let panicked = Arc::clone(&panic_flag);
                guard.tasks.push_back(Box::new(move || {
                    let f_ref: &F = unsafe { &*(f_ptr as *const F) };
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= len {
                                break;
                            }
                            f_ref(idx);
                        }
                    }));
                    if res.is_err() {
                        panicked.store(true, Ordering::Release);
                    }
                    let (rem_lock, rem_cv) = &*rem;
                    let mut rem_guard = rem_lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    *rem_guard -= 1;
                    if *rem_guard == 0 {
                        rem_cv.notify_all();
                    }
                }));
            }
            cv.notify_all();
        }

        let (rem_lock, rem_cv) = &*remaining;
        let mut rem_guard = rem_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *rem_guard > 0 {
            rem_guard = rem_cv
                .wait(rem_guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        assert!(
            !panic_flag.load(Ordering::Acquire),
            "bounded worker pool `{}` task panicked",
            self.name
        );
    }

    pub fn parallel_try_map<T, E, F>(&self, len: usize, f: F) -> Result<Vec<T>, E>
    where
        T: Send,
        E: Send,
        F: Fn(usize) -> Result<T, E> + Sync,
    {
        if len == 0 {
            return Ok(Vec::new());
        }
        let slots: Vec<Mutex<Option<Result<T, E>>>> = (0..len).map(|_| Mutex::new(None)).collect();
        self.parallel_for(len, |idx| {
            let res = f(idx);
            let mut slot = slots[idx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *slot = Some(res);
        });
        let mut out = Vec::with_capacity(len);
        for slot in slots {
            let item = slot
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("every parallel_try_map slot must be populated");
            out.push(item?);
        }
        Ok(out)
    }
}

impl Drop for BoundedWorkerPool {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.queue;
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.shutdown = true;
            cv.notify_all();
        }
        for handle in self._threads.drain(..) {
            let _ = handle.join();
        }
    }
}

static PCORE_POOL: OnceLock<BoundedWorkerPool> = OnceLock::new();
static VISION_ECORE_POOL: OnceLock<BoundedWorkerPool> = OnceLock::new();

pub fn p_core_pool() -> &'static BoundedWorkerPool {
    PCORE_POOL.get_or_init(|| {
        let topo = host_topology();
        let workers = topo.p_core_pool.len().clamp(1, 16);
        BoundedWorkerPool::new("perence-pcore", workers, topo.p_core_pool.clone())
    })
}

pub fn vision_ecore_pool() -> &'static BoundedWorkerPool {
    VISION_ECORE_POOL.get_or_init(|| {
        let topo = host_topology();
        let workers = topo
            .e_core_pool
            .len()
            .clamp(1, MAX_VISION_ECORE_WORKERS);
        BoundedWorkerPool::new("perence-vision-ecore", workers, topo.e_core_pool.clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gb10_spark_cores() -> Vec<CpuCoreInfo> {
        let mut cores = Vec::with_capacity(20);
        for cpu in 0..5 {
            cores.push(CpuCoreInfo {
                cpu,
                max_khz: 2_808_000,
                l3_bytes: 8 * 1024 * 1024,
            });
        }
        for cpu in 5..10 {
            cores.push(CpuCoreInfo {
                cpu,
                max_khz: 3_900_000,
                l3_bytes: 8 * 1024 * 1024,
            });
        }
        for cpu in 10..15 {
            cores.push(CpuCoreInfo {
                cpu,
                max_khz: 2_808_000,
                l3_bytes: 16 * 1024 * 1024,
            });
        }
        for cpu in 15..20 {
            cores.push(CpuCoreInfo {
                cpu,
                max_khz: 3_900_000,
                l3_bytes: 16 * 1024 * 1024,
            });
        }
        cores
    }

    #[test]
    fn single_set_and_set_operations_work() {
        let set = CpuSet::single(70).unwrap();
        assert_eq!(set.cpus().collect::<Vec<_>>(), vec![70]);
        assert!(set.contains(70) && !set.contains(5) && !set.contains(MAX_CPUS));
        assert_eq!(CpuSet::single(MAX_CPUS), None);

        let all = CpuSet::from_cpus([5, 15, 16]);
        assert_eq!(all.len(), 3);
        let without_15 = all.without(15);
        assert_eq!(without_15.cpus().collect::<Vec<_>>(), vec![5, 16]);
        assert_eq!(
            all.intersection(&CpuSet::from_cpus([15, 16, 17]))
                .cpus()
                .collect::<Vec<_>>(),
            vec![15, 16]
        );
    }

    #[test]
    fn sysfs_cache_size_parser_handles_units() {
        assert_eq!(parse_sysfs_cache_size_bytes("8192K\n"), Some(8 * 1024 * 1024));
        assert_eq!(
            parse_sysfs_cache_size_bytes("16384K"),
            Some(16 * 1024 * 1024)
        );
        assert_eq!(parse_sysfs_cache_size_bytes("16M"), Some(16 * 1024 * 1024));
        assert_eq!(
            parse_sysfs_cache_size_bytes("1G"),
            Some(1024 * 1024 * 1024)
        );
        assert_eq!(parse_sysfs_cache_size_bytes("4096"), Some(4096));
        assert_eq!(parse_sysfs_cache_size_bytes(""), None);
    }

    #[test]
    fn gb10_topology_picks_cluster1_cpu15_excludes_it_from_service_and_splits_p_and_e_pools() {
        let topo = CpuTopology::from_core_info(&gb10_spark_cores(), None);
        assert!(topo.is_hybrid);
        assert_eq!(topo.gpu_worker_cpu, Some(15));
        assert!(!topo.service_cpus.contains(15));
        assert_eq!(topo.service_cpus.len(), 19);
        assert_eq!(topo.p_core_pool, vec![16, 17, 18, 19, 5, 6, 7, 8, 9]);
        assert_eq!(topo.e_core_pool, vec![10, 11, 12, 13, 14, 0, 1, 2, 3, 4]);
    }

    #[test]
    fn topology_respects_container_cpuset_restriction() {
        let allowed = CpuSet::from_cpus([0, 1, 5, 6]);
        let topo = CpuTopology::from_core_info(&gb10_spark_cores(), Some(&allowed));
        assert!(topo.is_hybrid);
        assert_eq!(topo.gpu_worker_cpu, Some(5));
        assert!(!topo.service_cpus.contains(5));
        assert_eq!(topo.service_cpus.cpus().collect::<Vec<_>>(), vec![0, 1, 6]);
        assert_eq!(topo.p_core_pool, vec![6]);
        assert_eq!(topo.e_core_pool, vec![0, 1]);
    }

    #[test]
    fn bounded_worker_pool_caps_concurrency_and_preserves_order() {
        let pool = Arc::new(BoundedWorkerPool::new("test-ecore", 4, vec![0, 1, 2, 3]));
        let peak = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|s| {
            for caller in 0..16usize {
                let pool = Arc::clone(&pool);
                let peak = Arc::clone(&peak);
                let in_flight = Arc::clone(&in_flight);
                s.spawn(move || {
                    let out: Vec<usize> = pool
                        .parallel_try_map::<usize, &'static str, _>(8, |i| {
                            let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                            peak.fetch_max(cur, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            in_flight.fetch_sub(1, Ordering::SeqCst);
                            Ok(caller * 100 + i)
                        })
                        .unwrap();
                    let expected: Vec<usize> = (0..8).map(|i| caller * 100 + i).collect();
                    assert_eq!(out, expected);
                });
            }
        });
        assert!(
            peak.load(Ordering::SeqCst) <= 4,
            "bounded pool exceeded worker cap: peak={}",
            peak.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn cpu_topology_probe_scans_above_256_up_to_max_cpus() {
        let cores = CpuTopology::collect_core_info_with_reader(None, |path| {
            if path == "/sys/devices/system/cpu/cpu300/cpufreq/cpuinfo_max_freq" {
                Some("3200000\n".to_string())
            } else if path == "/sys/devices/system/cpu/cpu300/cache/index3/size" {
                Some("16384K\n".to_string())
            } else {
                None
            }
        });
        assert_eq!(cores.len(), 1);
        assert_eq!(cores[0].cpu, 300);
        assert_eq!(cores[0].max_khz, 3_200_000);
        assert_eq!(cores[0].l3_bytes, 16 * 1024 * 1024);
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn hosts_without_thread_affinity_never_pin_or_record() {
        assert_eq!(CpuSet::of_current_thread(), None);
        assert!(!pin_current_thread_to_cpu(0));
        assert_eq!(SERVICE_CPUS.get(), None);
        restore_service_cpus();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinning_records_service_cpus_excluding_pinned_core_and_helpers_get_it_back() {
        std::thread::spawn(|| {
            let before = CpuSet::of_current_thread().expect("Linux reports thread affinity");
            assert!(
                before.cpus().nth(1).is_some(),
                "needs a service allowed at least two CPUs"
            );
            let cpu = before.cpus().last().unwrap();
            let expected_service = before.without(cpu);
            assert!(pin_current_thread_to_cpu(cpu));
            assert_eq!(CpuSet::of_current_thread(), CpuSet::single(cpu));
            assert!(pin_current_thread_to_cpu(cpu));
            assert_eq!(SERVICE_CPUS.get(), Some(&expected_service));
            let inherited = std::thread::spawn(CpuSet::of_current_thread)
                .join()
                .unwrap();
            assert_eq!(inherited, CpuSet::single(cpu), "Linux copies the creator's set");
            let helper = std::thread::spawn(|| {
                restore_service_cpus();
                CpuSet::of_current_thread()
            });
            assert_eq!(helper.join().unwrap(), Some(expected_service));
        })
        .join()
        .unwrap();
    }
}
