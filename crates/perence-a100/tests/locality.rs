use perence_a100::locality::preferred;
use qwen4_core::thread_affinity::{CpuSet, MAX_CPUS};

#[test]
fn interleaved_sockets_choose_the_visible_gpu_node() {
    let allowed = CpuSet::from_cpus(0..128);
    let near = (0..128)
        .step_by(2)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    assert_eq!(
        preferred(&allowed, "0-127\n", &near),
        Some(CpuSet::from_cpus((0..128).step_by(2)))
    );
}

#[test]
fn mixed_ranges_tolerate_holes_in_online_cpu_ids() {
    let allowed = CpuSet::from_cpus([0, 1, 2, 3, 5, 10, 11, 12, 17, 1023]);
    assert_eq!(
        preferred(&allowed, "0-3,5,10-12,17,1023", "2-3,5,10-11,1023\n"),
        Some(CpuSet::from_cpus([2, 3, 5, 10, 11, 1023]))
    );
}

#[test]
fn leaves_explicit_affinity_and_single_socket_hosts_alone() {
    for cpus in ["0-7", "0,2,4,6"] {
        assert_eq!(
            preferred(&CpuSet::from_cpus([0, 1, 3, 4]), "0-7", cpus),
            None
        );
        assert_eq!(
            preferred(&CpuSet::from_cpus([1, 3, 5, 7]), "0-7", cpus),
            None
        );
    }
    assert_eq!(preferred(&CpuSet::from_cpus(0..8), "0-7", "0-7"), None);
}

#[test]
fn rejects_partial_or_unusable_topology() {
    let allowed = CpuSet::from_cpus(0..16);
    for invalid in [
        "",
        "-",
        "1-",
        "3-0",
        "0-2,3-4,not-a-cpu",
        "0-6,,10",
        "2-18446744073709551615",
        "0-3,16",
        "0-3,6-8-9",
        &format!("0-{MAX_CPUS}"),
    ] {
        assert_eq!(preferred(&allowed, "0-15", invalid), None, "{invalid}");
        assert_eq!(preferred(&allowed, invalid, "0-7"), None, "{invalid}");
    }
}
