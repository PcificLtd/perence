//! Allowed-CPU sets of threads, and the service's own set kept across a pin.
//!
//! Linux gives every new thread a copy of its creator's allowed-CPU set. The GPU worker pins
//! itself to one performance core, so a checkpoint save thread or AES-GCM chunk worker it starts
//! afterwards would share that single core. [`pin_current_thread_to_cpu`] records the set the
//! service was allowed before narrowing it (including any container or cgroup restriction), and
//! [`restore_service_cpus`] gives that set back to a helper thread.

use std::sync::OnceLock;

/// CPUs a set can name: glibc's fixed 1024-bit `cpu_set_t`.
pub const MAX_CPUS: usize = 1024;

/// A set of CPU ids below [`MAX_CPUS`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSet {
    words: [u64; MAX_CPUS / 64],
}

impl CpuSet {
    /// The set holding only `cpu`; `None` when `cpu` is not below [`MAX_CPUS`].
    pub fn single(cpu: usize) -> Option<Self> {
        (cpu < MAX_CPUS).then(|| {
            let mut words = [0u64; MAX_CPUS / 64];
            words[cpu / 64] = 1 << (cpu % 64);
            Self { words }
        })
    }

    pub fn contains(&self, cpu: usize) -> bool {
        cpu < MAX_CPUS && self.words[cpu / 64] & (1 << (cpu % 64)) != 0
    }

    /// Member CPU ids in ascending order.
    pub fn cpus(&self) -> impl Iterator<Item = usize> + '_ {
        (0..MAX_CPUS).filter(|&cpu| self.contains(cpu))
    }

    /// The calling thread's allowed CPUs; `None` where the OS has no thread affinity API.
    pub fn of_current_thread() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `cpu_set_t` is a plain bit array, valid when zeroed.
            let mut raw: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            // SAFETY: `raw` is a writable `cpu_set_t` of the size passed; pid 0 is this thread.
            let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&raw), &mut raw) };
            (rc == 0).then(|| {
                let mut words = [0u64; MAX_CPUS / 64];
                for cpu in 0..MAX_CPUS {
                    // SAFETY: `cpu < MAX_CPUS`, the bit capacity of `cpu_set_t`.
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

    /// Confines the calling thread to this set; `false` when the OS refuses it or has no thread
    /// affinity API.
    pub fn apply_to_current_thread(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `cpu_set_t` is a plain bit array, valid when zeroed.
            let mut raw: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            for cpu in self.cpus() {
                // SAFETY: members are below `MAX_CPUS`, the bit capacity of `cpu_set_t`.
                unsafe { libc::CPU_SET(cpu, &mut raw) };
            }
            // SAFETY: `raw` is a valid `cpu_set_t` of the size passed; pid 0 is this thread.
            unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&raw), &raw) == 0 }
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }
}

/// CPUs the service was allowed before its first pin.
static SERVICE_CPUS: OnceLock<CpuSet> = OnceLock::new();

/// Confines the calling thread to `cpu`; `false` when that is impossible here. The set the thread
/// was allowed beforehand becomes the service's set for [`restore_service_cpus`]; only the first
/// successful pin in the process records it, so pinning an already pinned thread cannot shrink it.
pub fn pin_current_thread_to_cpu(cpu: usize) -> bool {
    let (Some(allowed), Some(target)) = (CpuSet::of_current_thread(), CpuSet::single(cpu)) else {
        return false;
    };
    if !target.apply_to_current_thread() {
        return false;
    }
    SERVICE_CPUS.get_or_init(|| allowed);
    true
}

/// Gives the calling thread the service's recorded CPUs, so a helper started by a pinned thread
/// runs across the service's cores rather than its creator's one. Before any pin, or if the OS
/// refuses the set, the thread keeps the CPUs it inherited.
pub fn restore_service_cpus() {
    if let Some(cpus) = SERVICE_CPUS.get() {
        cpus.apply_to_current_thread();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_set_names_exactly_one_cpu() {
        let set = CpuSet::single(70).unwrap();
        assert_eq!(set.cpus().collect::<Vec<_>>(), vec![70]);
        assert!(set.contains(70) && !set.contains(5) && !set.contains(MAX_CPUS));
        assert_eq!(CpuSet::single(MAX_CPUS), None);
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
    fn pinning_records_the_set_allowed_before_it_and_helpers_get_it_back() {
        std::thread::spawn(|| {
            let service = CpuSet::of_current_thread().expect("Linux reports thread affinity");
            assert!(service.cpus().nth(1).is_some(), "needs a service allowed at least two CPUs");
            let cpu = service.cpus().last().unwrap();
            assert!(pin_current_thread_to_cpu(cpu));
            assert_eq!(CpuSet::of_current_thread(), CpuSet::single(cpu));
            // A second pin of the pinned thread keeps the recorded service set.
            assert!(pin_current_thread_to_cpu(cpu));
            assert_eq!(SERVICE_CPUS.get(), Some(&service));
            let inherited = std::thread::spawn(CpuSet::of_current_thread).join().unwrap();
            assert_eq!(inherited, CpuSet::single(cpu), "Linux copies the creator's set");
            let helper = std::thread::spawn(|| {
                restore_service_cpus();
                CpuSet::of_current_thread()
            });
            assert_eq!(helper.join().unwrap(), Some(service));
        })
        .join()
        .unwrap();
    }
}
