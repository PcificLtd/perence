use anyhow::Result;
use mistral_5_flash_2x_h200::contracts::DeviceInfo;
use mistral_5_flash_2x_h200::host_runtime::{CpuCore, HostTopology, WorkerPlan};
use mistral_5_flash_2x_h200::mxfp4::Sharding;
use mistral_5_flash_2x_h200::packer::CensusProfile;
use mistral_5_flash_2x_h200::preflight::{
    HostCapacity, PciLinkInfo, PeerTransport, PreflightDevice, TensorShard, plan_replicas,
    preflight_ranks,
};
use std::collections::{BTreeMap, BTreeSet};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

fn topology(physical: u32) -> HostTopology {
    let cores = (0..physical * 2)
        .map(|id| CpuCore {
            id,
            socket: id % physical / (physical / 2).max(1),
            numa_node: id % physical / (physical / 2).max(1),
            physical: id < physical,
        })
        .collect();
    let siblings = (0..physical * 2)
        .map(|id| (id, vec![(id + physical) % (2 * physical)]))
        .collect::<BTreeMap<_, _>>();
    HostTopology::with_siblings(cores, siblings).unwrap()
}

#[test]
fn sparse_affinity_never_assigns_a_forbidden_cpu_or_loses_the_only_permitted_sibling() {
    let allowed = [3, 7, 8, 9, 10, 11, 12, 13];
    let topo = topology(8).restricted_to(&allowed).unwrap();
    let ids: Vec<_> = topo.cores().iter().map(|cpu| cpu.id).collect();
    assert_eq!(ids, allowed);
    assert_eq!(topo.cores().iter().filter(|cpu| cpu.physical).count(), 7);
    assert!(topo.siblings_of(8).is_empty());
    assert_eq!(topo.siblings_of(11), [3]);
    assert!(topo.restricted_to(&[99]).is_err());
}

#[test]
fn rank_workers_dispatch_and_http_avoid_sibling_interference_under_cpu_quotas() {
    let topo = topology(64);
    let plan = WorkerPlan::new(&topo, [Some(1), Some(0)], 27);
    let [Some(first), Some(second)] = plan.submit_cores else {
        panic!()
    };
    let dispatch = plan.dispatch_core.unwrap();
    assert!((32..64).contains(&first));
    assert!(second < 32);
    assert_eq!(BTreeSet::from([first, second, dispatch]).len(), 3);
    for id in [first, second, dispatch] {
        assert!(!plan.service_cpus.contains(&id));
        assert!(!plan.service_cpus.contains(&(id + 64)));
    }
    assert!(plan.worker_threads + 3 <= 27);
    assert!(plan.max_blocking_threads <= 27);
    assert_eq!(WorkerPlan::new(&topo, [None; 2], 1).submit_cores, [None; 2]);
    for available in 1..=4 {
        let tiny = topology(available);
        let plan = WorkerPlan::new(&tiny, [None; 2], available as usize);
        assert!(!plan.service_cpus.is_empty());
        assert!(plan.worker_threads >= 1);
        assert!(plan.worker_threads <= plan.service_cpus.len());
        assert!(plan.max_blocking_threads >= 1);
    }
}

fn ample_host() -> HostCapacity {
    HostCapacity {
        available_bytes: 1_500 * GIB,
        cgroup_available_bytes: Some(503_000_000_000 - 20 * GIB),
        cpus: 27,
        pcie_links: [Some(PciLinkInfo {
            speed_gt_s: 32.0,
            width: 16,
        }); 2],
        transport: PeerTransport::NvLink,
    }
}

#[test]
fn cgroup_working_set_and_available_ram_limit_real_cache_and_pin_allocations() {
    let mut host = ample_host();
    assert_eq!(host.usable_bytes(), 503_000_000_000 - 20 * GIB);
    let roomy = host.plan(None, 3, true).unwrap();
    assert_eq!(roomy.chunk_bytes, 16 * MIB as usize);
    assert_eq!(roomy.slot_count, 32);
    assert!(roomy.readers_per_rank > 1);
    assert_eq!(roomy.shared_prefix_bytes, 2 * GIB);
    host.available_bytes = 12 * GIB;
    host.cgroup_available_bytes = Some(9 * GIB);
    host.cpus = 2;
    assert_eq!(host.usable_bytes(), 9 * GIB);
    let small = host.plan(Some(u64::MAX), 3, true).unwrap();
    assert!(small.warm_bytes < roomy.warm_bytes);
    assert!(small.swap_bytes_per_rank < roomy.swap_bytes_per_rank);
    assert!(small.shared_prefix_bytes < roomy.shared_prefix_bytes);
    assert!(small.slot_count * small.chunk_bytes < roomy.slot_count * roomy.chunk_bytes);
    assert_eq!(small.readers_per_rank, 1);
    assert!(small.allocated_bytes() < 9 * GIB);
    assert!(
        small.allocated_bytes()
            >= small.warm_bytes
                + 2 * small.swap_bytes_per_rank
                + (3 * small.slot_count * small.chunk_bytes) as u64
                + small.shared_prefix_bytes
    );
    assert!(host.plan(Some(512 * MIB), 2, false).unwrap().warm_bytes <= 512 * MIB);
    assert_eq!(host.plan(None, 2, false).unwrap().shared_prefix_bytes, 0);
    host.cgroup_available_bytes = Some(0);
    assert_eq!(host.usable_bytes(), 0);
    assert!(host.plan(None, 3, false).is_err());
}

#[test]
fn slower_links_throttle_loading_and_swap_even_with_plentiful_ram() {
    let mut host = ample_host();
    let fast = host.plan(None, 2, false).unwrap();
    host.pcie_links[1] = Some(PciLinkInfo {
        speed_gt_s: 16.0,
        width: 8,
    });
    let slow = host.plan(None, 2, false).unwrap();
    assert!(slow.readers_per_rank < fast.readers_per_rank);
    assert!(slow.slot_count * slow.chunk_bytes < fast.slot_count * fast.chunk_bytes);
    assert!(slow.swap_bytes_per_rank < fast.swap_bytes_per_rank);
    host.pcie_links = [None, None];
    host.transport = PeerTransport::Pcie;
    let missing = host.plan(None, 2, false).unwrap();
    assert!(missing.readers_per_rank <= slow.readers_per_rank);
    assert!(missing.swap_bytes_per_rank <= slow.swap_bytes_per_rank);
}

struct Devices {
    count: i32,
    nvlink: Vec<(i32, i32)>,
    pcie: Vec<(i32, i32)>,
}

impl PreflightDevice for Devices {
    fn device_info(&self, device: i32) -> Result<DeviceInfo> {
        assert!((0..self.count).contains(&device));
        Ok(DeviceInfo {
            name: "NVIDIA H200".into(),
            compute_capability: (9, 0),
            free_memory_bytes: 140 * GIB,
            physical_l2_bytes: 50 * MIB,
            persisting_l2_max: 40 * MIB,
            access_policy_max_window_bytes: 4 * MIB,
            ..DeviceInfo::default()
        })
    }

    fn nvlink_peer_access(&self, device: i32, peer: i32) -> Result<bool> {
        Ok(self.nvlink.contains(&(device.min(peer), device.max(peer))))
    }

    fn pcie_peer_access(&self, device: i32, peer: i32) -> Result<bool> {
        Ok(self.pcie.contains(&(device, peer)))
    }
}

#[test]
fn missing_nvlink_requires_verified_bidirectional_peer_access() {
    let mut devices = Devices {
        count: 2,
        nvlink: vec![],
        pcie: vec![(0, 1)],
    };
    assert!(preflight_ranks(&devices, [1; 2]).is_err());
    devices.pcie.push((1, 0));
    assert_eq!(
        preflight_ranks(&devices, [1; 2]).unwrap().transport,
        PeerTransport::Pcie
    );
    devices.nvlink.push((0, 1));
    assert_eq!(
        preflight_ranks(&devices, [1; 2]).unwrap().transport,
        PeerTransport::NvLink
    );
}

#[test]
fn replica_placement_uses_disjoint_pairs_and_avoids_a_greedy_dead_end() {
    for count in [2, 4, 8] {
        let mut devices = Devices {
            count,
            nvlink: vec![(0, 1)],
            pcie: vec![],
        };
        if count > 2 {
            devices.nvlink.extend([(0, 2), (1, 3)]);
        }
        if count == 8 {
            devices.nvlink.extend([(4, 5), (6, 7)]);
        }
        let replicas = plan_replicas(&devices, count as usize, [100 * GIB; 2]).unwrap();
        assert_eq!(replicas.len(), count as usize / 2);
        let used: BTreeSet<_> = replicas.iter().flat_map(|pair| pair.devices).collect();
        assert_eq!(used, (0..count).collect());
        assert!(
            replicas
                .iter()
                .all(|pair| pair.transport == PeerTransport::NvLink)
        );
        assert!(plan_replicas(&devices, count as usize, [141 * GIB; 2]).is_err());
    }
    let mut devices = Devices {
        count: 4,
        nvlink: vec![(0, 1), (0, 2), (1, 3)],
        pcie: vec![(2, 3), (3, 2)],
    };
    let plan = plan_replicas(&devices, 4, [1; 2]).unwrap();
    assert!(
        plan.iter()
            .all(|pair| pair.transport == PeerTransport::NvLink)
    );
    devices.nvlink.clear();
    assert!(plan_replicas(&devices, 4, [1; 2]).is_err());
    assert!(plan_replicas(&devices, 3, [1; 2]).is_err());
}

#[test]
fn native_tensor_partitions_cover_every_official_value_and_scale_exactly() {
    let profile = CensusProfile::official().unwrap();
    for world_size in [2, 4, 8] {
        for tensor in &profile.tensors {
            let sharding = tensor.spec().sharding;
            let mut cursor = 0;
            for rank in 0..world_size {
                let part = TensorShard::new(tensor.shape(), sharding, rank, world_size)
                    .unwrap_or_else(|error| panic!("{}: {error}", tensor.name()));
                if sharding == Sharding::Replicated {
                    assert_eq!(part.shape, tensor.shape());
                    assert_eq!(part.offset, 0);
                    continue;
                }
                let axis = usize::from(sharding == Sharding::Cols);
                assert_eq!(part.offset, cursor);
                cursor += part.shape[axis];
                for (i, len) in part.shape.iter().enumerate() {
                    if i != axis {
                        assert_eq!(*len, tensor.shape()[i]);
                    }
                }
            }
            if sharding != Sharding::Replicated {
                assert_eq!(
                    cursor,
                    tensor.shape()[usize::from(sharding == Sharding::Cols)]
                );
            }
        }
    }
    assert!(TensorShard::new(&[2], Sharding::Cols, 0, 2).is_err());
    assert!(TensorShard::new(&[4, 7], Sharding::Cols, 0, 4).is_err());
    assert!(TensorShard::new(&[4, 8], Sharding::Replicated, 4, 4).is_err());
    assert!(TensorShard::new(&[4, 8], Sharding::Rows, 0, 3).is_err());
    assert!(TensorShard::new(&[4, 8], Sharding::Rows, 0, 0).is_err());
}

#[test]
fn nested_cgroups_honor_the_tightest_parent_and_reclaim_only_clean_file_cache() {
    use mistral_5_flash_2x_h200::host_runtime::read_cgroup_budget;
    use std::fs::{create_dir_all, write};
    let root = tempfile::tempdir().unwrap();
    let parent = root.path().join("team");
    let child = parent.join("job");
    create_dir_all(&child).unwrap();
    write(root.path().join("memory.max"), "max").unwrap();
    write(root.path().join("cpu.max"), "max 100000").unwrap();
    write(parent.join("memory.max"), (64 * GIB).to_string()).unwrap();
    write(parent.join("memory.current"), (60 * GIB).to_string()).unwrap();
    write(
        parent.join("memory.stat"),
        format!(
            "anon {}\ninactive_file {}\nfile_dirty {}\nfile_writeback {}\n",
            42 * GIB,
            16 * GIB,
            4 * GIB,
            GIB
        ),
    )
    .unwrap();
    write(parent.join("cpu.max"), "250000 100000").unwrap();
    write(child.join("memory.max"), (48 * GIB).to_string()).unwrap();
    write(child.join("memory.current"), (4 * GIB).to_string()).unwrap();
    write(child.join("cpu.max"), "1600000 100000").unwrap();
    let budget = read_cgroup_budget(root.path(), "0::/team/job\n").unwrap();
    assert_eq!(budget.memory_max_bytes, Some(48 * GIB));
    assert_eq!(budget.cpu_quota_cores, Some(2.5));
    assert_eq!(budget.available_bytes, Some(15 * GIB));
    assert!(read_cgroup_budget(root.path(), "0::/../../outside").is_err());
    write(parent.join("memory.high"), (51 * GIB).to_string()).unwrap();
    assert_eq!(
        read_cgroup_budget(root.path(), "0::/team/job")
            .unwrap()
            .available_bytes,
        Some(2 * GIB)
    );
    write(child.join("memory.max"), "not_a_number").unwrap();
    assert!(read_cgroup_budget(root.path(), "0::/team/job").is_err());
}

#[test]
fn extreme_memory_and_cpu_inputs_still_leave_headroom_and_reject_invalid_configurations() {
    for cpus in [1, 2, 3, 4, 8, 64, 256, usize::MAX] {
        for gib in [2, 4, 8, 24, 48, 64, 128, 512, 4096] {
            let host = HostCapacity {
                available_bytes: gib * GIB,
                cgroup_available_bytes: None,
                cpus,
                ..ample_host()
            };
            for images in [2, 3] {
                let plan = host.plan(None, images, true).unwrap();
                assert!(plan.allocated_bytes() <= host.usable_bytes() * 3 / 4);
                assert!(plan.readers_per_rank > 0);
                assert!(plan.readers_per_rank <= plan.slot_count);
                assert!(plan.slot_count >= 2);
                assert!(plan.chunk_bytes.is_multiple_of(2 * MIB as usize));
            }
        }
    }
    assert!(ample_host().plan(Some(0), 2, true).is_err());
    assert!(ample_host().plan(None, 0, true).is_err());
}

#[test]
fn progressive_loaders_repin_to_local_service_cores_instead_of_inheriting_dispatch_affinity() {
    let plan = WorkerPlan::new(&topology(64), [Some(1), Some(0)], 27);
    for (rank, cpus) in plan.loader_cpus.iter().enumerate() {
        assert!(!cpus.is_empty());
        for id in cpus {
            assert!(plan.service_cpus.contains(id));
            assert_eq!(*id / 32, 1 - rank as u32);
        }
    }
    let shared = WorkerPlan::new(&topology(4), [Some(1), Some(0)], 4);
    assert!(shared.loader_cpus.iter().all(|cpus| !cpus.is_empty()));
    let unpinned = WorkerPlan::discover([None; 2], false);
    assert!(unpinned.loader_cpus.iter().all(Vec::is_empty));
}

#[test]
fn private_turns_fit_real_two_rank_checkpoints_even_on_limited_hosts() -> Result<()> {
    use mistral_5_flash_2x_h200::cache::{L2DeviceLimits, UnifiedCacheConfig};
    use mistral_5_flash_2x_h200::model_config::{
        HIDDEN, ParallelMode, PrecisionProfile, VOCAB, VramBudget,
    };
    use mistral_5_flash_2x_h200::mxfp4::KvDtype;
    for (capacity, tokens) in [(2 * GIB, 512), (450 * GIB, 10_400)] {
        let mut host = ample_host();
        host.cgroup_available_bytes = Some(capacity);
        let plan = host.plan(None, 3, true)?;
        let mut cache = UnifiedCacheConfig::new(
            "synthetic-cache".into(),
            L2DeviceLimits {
                physical_l2_bytes: 50_000_000,
                persisting_l2_max_bytes: 40_000_000,
                access_policy_max_window_bytes: 4_194_304,
            },
        );
        plan.configure_cache(&mut cache);
        for dtype in [KvDtype::Fp8E4M3, KvDtype::Bf16] {
            let geometry =
                VramBudget::new(PrecisionProfile::TierB, ParallelMode::Tp2).with_kv_dtype(dtype);
            let rank = geometry.gdp_slot_bytes(5)?
                + (VOCAB as u64 + HIDDEN as u64) * 4
                + geometry.total_bytes_per_token() * tokens;
            let envelope = MIB;
            let two_tenants = 2 * (2 * rank + envelope);
            assert!(cache.blind_ram.max_bytes as u64 >= two_tenants);
        }
        assert!(plan.allocated_bytes() <= capacity / 2);
        assert!(plan.hot_bytes + plan.warm_bytes > 0);
    }
    Ok(())
}

#[test]
fn shared_memory_loader_splits_the_cpu_allowance_but_respects_storage_limits() {
    let mut host = ample_host();
    let mut storage = mistral_5_flash_2x_h200::preflight::MachineInventory::default();
    let readers = |host: HostCapacity, storage: &_, kind: &str, requested| {
        let mut plan = host.plan(None, 3, true).unwrap();
        let allocated = plan.allocated_bytes();
        plan.configure_readers(storage, kind, host.cpus, requested);
        assert_eq!(plan.allocated_bytes(), allocated);
        assert!((1..=plan.slot_count).contains(&plan.readers_per_rank));
        plan.readers_per_rank
    };
    host.cpus = 20;
    assert_eq!(readers(host, &storage, "tmpfs", None), 10);
    for kind in ["xfs", "ext4", "nfs", "fuse", "unknown"] {
        assert_eq!(readers(host, &storage, kind, None), 20);
    }
    assert_eq!(readers(host, &storage, "tmpfs", Some(16)), 16);
    assert_eq!(readers(host, &storage, "tmpfs", Some(usize::MAX)), 32);
    for cpus in [1, 2, 3, 4, 8, 16, 32, 64, 256, usize::MAX] {
        host.cpus = cpus;
        let count = readers(host, &storage, "tmpfs", None);
        assert!(count <= cpus && count <= 24);
        if cpus <= 2 {
            assert_eq!(count, 1);
        }
    }
    storage.queue_depth = Some(6);
    assert_eq!(readers(host, &storage, "xfs", Some(32)), 3);
    storage.rotational = true;
    assert_eq!(readers(host, &storage, "xfs", Some(32)), 1);
}

#[test]
fn replicas_share_host_quota_without_multiplying_memory_or_disk_pressure() {
    use mistral_5_flash_2x_h200::preflight::MachineInventory;
    let host = ample_host();
    let disk = MachineInventory {
        queue_depth: Some(32),
        ..MachineInventory::default()
    };
    for pairs in [1, 2, 4] {
        let mut cpus = 0;
        let mut available = 0;
        let mut allocated = 0;
        let mut readers = 0;
        for ordinal in 0..pairs {
            let share = host.replica_share(ordinal, pairs).unwrap();
            cpus += share.cpus;
            available += share.usable_bytes();
            let mut plan = share.plan(None, 3, true).unwrap();
            plan.configure_replica_readers(&disk, "ext4", share.cpus, None, pairs);
            allocated += plan.allocated_bytes();
            readers += plan.readers_per_rank * 2;
        }
        assert_eq!(cpus, host.cpus);
        assert_eq!(available, host.usable_bytes());
        assert!(allocated <= available / 2);
        assert!(readers <= 32);
    }
    assert!(host.replica_share(1, 1).is_err());
    assert!(host.replica_share(0, 0).is_err());
    assert!(host.replica_share(0, 3).is_err());
    let mut tiny = host;
    tiny.cpus = 1;
    tiny.cgroup_available_bytes = Some(6 * GIB);
    let smallest = tiny.replica_share(3, 4).unwrap();
    assert_eq!(smallest.cpus, 1);
    assert!(smallest.plan(None, 2, false).is_err());
    let mut constrained = tiny
        .replica_share(1, 2)
        .unwrap()
        .plan(None, 3, true)
        .unwrap();
    constrained.configure_replica_readers(&disk, "tmpfs", 1, None, 2);
    assert_eq!(constrained.readers_per_rank, 1);
}
