use qwen4_core::thread_affinity::{CpuSet, MAX_CPUS};

fn cpus(list: &str) -> Option<CpuSet> {
    let mut set = CpuSet::empty();
    for item in list.trim().split(',') {
        let (a, b) = item.split_once('-').unwrap_or((item, item));
        let lo = a.parse::<usize>().ok()?;
        let hi = b.parse::<usize>().ok()?;
        if lo > hi || hi >= MAX_CPUS {
            return None;
        }
        for cpu in lo..=hi {
            set.insert(cpu);
        }
    }
    Some(set)
}

pub fn preferred(allowed: &CpuSet, online: &str, local: &str) -> Option<CpuSet> {
    let near = cpus(local)?;
    (cpus(online)? == *allowed && near != *allowed && near.intersection(allowed) == near)
        .then_some(near)
}

#[cfg(feature = "ampere")]
pub fn bind() -> usize {
    if std::env::var_os("PERENCE_A100_NO_AFFINITY").is_some() {
        return 0;
    }
    nearby()
        .filter(CpuSet::apply_to_current_thread)
        .map_or(0, |set| set.len())
}

#[cfg(feature = "ampere")]
fn nearby() -> Option<CpuSet> {
    use std::ffi::{CStr, c_char, c_int};
    use std::fs::read_to_string;

    unsafe extern "C" {
        fn cudaDeviceGetPCIBusId(bus: *mut c_char, len: c_int, device: c_int) -> c_int;
        fn cudaGetLastError() -> c_int;
    }
    let allowed = CpuSet::of_current_thread()?;
    let online = read_to_string("/sys/devices/system/cpu/online").ok()?;
    let mut bus = [0u8; 32];
    if unsafe { cudaDeviceGetPCIBusId(bus.as_mut_ptr().cast(), bus.len() as c_int, 0) } != 0 {
        unsafe { cudaGetLastError() };
        return None;
    }
    let id = CStr::from_bytes_until_nul(&bus)
        .ok()?
        .to_str()
        .ok()?
        .to_ascii_lowercase();
    let local = read_to_string(format!("/sys/bus/pci/devices/{id}/local_cpulist")).ok()?;
    preferred(&allowed, &online, &local)
}
