/// Lower process scheduling priority and pin to the last efficiency CPU core on Linux
/// so the telemetry probe never interferes with inference worker P-cores.
pub fn apply_low_overhead_affinity() {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::nice(15);
        let ncpus = libc::sysconf(libc::_SC_NPROCESSORS_ONLN);
        let target_cpu = if ncpus > 0 { (ncpus as usize).saturating_sub(1) } else { 0 };
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(target_cpu, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}
