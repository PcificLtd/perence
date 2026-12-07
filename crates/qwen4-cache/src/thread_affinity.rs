//! Allowed-CPU sets, asymmetric L3-aware CPU topology, and bounded P-core / E-core worker pools.
//!
//! Re-exported from [`qwen4_core::thread_affinity`] so `qwen4-weights`, `qwen4-cache`, and
//! `qwen4-server` share one process-wide `SERVICE_CPUS`, topology, and bounded worker pool.

pub use qwen4_core::thread_affinity::{
    BoundedWorkerPool, CpuCoreInfo, CpuSet, CpuTopology, MAX_CPUS, MAX_VISION_ECORE_WORKERS,
    host_topology, p_core_pool, parse_sysfs_cache_size_bytes, pin_current_thread_to_cpu,
    pin_current_thread_to_pool, restore_service_cpus, vision_ecore_pool,
};
