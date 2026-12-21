pub use qwen4_core::thread_affinity::{
    BoundedWorkerPool, CpuCoreInfo, CpuSet, CpuTopology, MAX_CPUS, MAX_VISION_ECORE_WORKERS,
    host_topology, p_core_pool, parse_sysfs_cache_size_bytes, pin_current_thread_to_cpu,
    pin_current_thread_to_pool, restore_service_cpus, vision_ecore_pool,
};
