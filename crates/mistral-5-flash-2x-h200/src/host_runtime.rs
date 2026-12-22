use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(target_os = "linux")]
use std::collections::{HashMap, hash_map::Entry};
use std::fs;
use std::path::Path;
use std::thread;

use anyhow::{Context, Result, bail, ensure};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuCore {
    pub id: u32,
    pub socket: u32,
    pub numa_node: u32,
    pub physical: bool,
}

#[derive(Debug, Clone)]
pub struct HostTopology {
    cores: Vec<CpuCore>,
    siblings: BTreeMap<u32, Vec<u32>>,
}

impl HostTopology {
    pub fn new(cores: Vec<CpuCore>) -> Result<Self> {
        Self::with_siblings(cores, BTreeMap::new())
    }

    pub fn with_siblings(
        mut cores: Vec<CpuCore>,
        siblings: BTreeMap<u32, Vec<u32>>,
    ) -> Result<Self> {
        ensure!(!cores.is_empty(), "host topology has no CPU cores");
        cores.sort_unstable_by_key(|core| core.id);
        for pair in cores.windows(2) {
            ensure!(
                pair[0].id != pair[1].id,
                "duplicate CPU core {}",
                pair[0].id
            );
        }
        Ok(Self { cores, siblings })
    }

    pub fn discover() -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            discover_linux_topology()
        }
        #[cfg(not(target_os = "linux"))]
        {
            discover_fallback_topology()
        }
    }

    pub fn restricted_to(&self, allowed: &[u32]) -> Result<Self> {
        let allowed: BTreeSet<_> = allowed.iter().copied().collect();
        let mut cores = Vec::new();
        let mut siblings = BTreeMap::new();
        for mut core in self
            .cores
            .iter()
            .copied()
            .filter(|cpu| allowed.contains(&cpu.id))
        {
            if let Some(group) = self.siblings.get(&core.id) {
                let others: Vec<_> = group
                    .iter()
                    .copied()
                    .filter(|id| allowed.contains(id))
                    .collect();
                core.physical = others.iter().all(|&id| core.id < id);
                if !others.is_empty() {
                    siblings.insert(core.id, others);
                }
            }
            cores.push(core);
        }
        Self::with_siblings(cores, siblings)
    }

    pub fn cores(&self) -> &[CpuCore] {
        &self.cores
    }

    pub fn siblings_of(&self, core_id: u32) -> Vec<u32> {
        self.siblings.get(&core_id).cloned().unwrap_or_default()
    }
}

#[cfg(target_os = "linux")]
fn discover_linux_topology() -> Result<HostTopology> {
    let cpu_root = Path::new("/sys/devices/system/cpu");
    let mut ids = Vec::new();
    for entry in fs::read_dir(cpu_root).context("read Linux CPU sysfs directory")? {
        let entry = entry.context("read Linux CPU sysfs entry")?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(suffix) = name.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        if let Ok(id) = suffix.parse::<u32>() {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ensure!(!ids.is_empty(), "Linux sysfs reported no CPU cores");

    let numa_nodes = discover_linux_numa_nodes()?;
    let mut cores = Vec::with_capacity(ids.len());
    let mut siblings_map = BTreeMap::new();
    for id in ids {
        let cpu_path = cpu_root.join(format!("cpu{id}"));
        let socket =
            read_optional_sysfs_u32(&cpu_path.join("topology/physical_package_id"))?.unwrap_or(0);
        let physical = match fs::read_to_string(cpu_path.join("topology/thread_siblings_list")) {
            Ok(raw_siblings) => {
                let parsed = parse_cpu_list(&raw_siblings)?;
                let is_primary = parsed.first() == Some(&id);
                let others: Vec<u32> = parsed.into_iter().filter(|sib| *sib != id).collect();
                if !others.is_empty() {
                    siblings_map.insert(id, others);
                }
                is_primary
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => {
                return Err(error).with_context(|| format!("read siblings for CPU {id}"));
            }
        };
        cores.push(CpuCore {
            id,
            socket,
            numa_node: numa_nodes.get(&id).copied().unwrap_or(0),
            physical,
        });
    }
    let topology = HostTopology::with_siblings(cores, siblings_map)?;
    let status = fs::read_to_string("/proc/thread-self/status")
        .or_else(|_| fs::read_to_string("/proc/self/status"))
        .context("read Linux CPU affinity")?;
    let mask = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .context("missing Cpus_allowed_list")?;
    topology.restricted_to(&parse_cpu_list(mask)?)
}

#[cfg(target_os = "linux")]
fn discover_linux_numa_nodes() -> Result<HashMap<u32, u32>> {
    let root = Path::new("/sys/devices/system/node");
    let mut result = HashMap::new();
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(result),
        Err(error) => return Err(error).context("read Linux NUMA sysfs directory"),
    };
    for entry in entries {
        let entry = entry.context("read Linux NUMA sysfs entry")?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(suffix) = name.strip_prefix("node") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        let Ok(node) = suffix.parse::<u32>() else {
            continue;
        };
        let cpulist_path = entry.path().join("cpulist");
        let cpulist = match fs::read_to_string(&cpulist_path) {
            Ok(cpulist) => cpulist,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(error).with_context(|| format!("read {}", cpulist_path.display()));
            }
        };
        if cpulist.trim().is_empty() {
            continue;
        }
        for cpu in parse_cpu_list(&cpulist)? {
            match result.entry(cpu) {
                Entry::Occupied(entry) => {
                    bail!("CPU {cpu} appears in NUMA nodes {} and {node}", entry.get());
                }
                Entry::Vacant(entry) => {
                    entry.insert(node);
                }
            }
        }
    }
    Ok(result)
}

#[cfg(target_os = "linux")]
fn read_optional_sysfs_u32(path: &Path) -> Result<Option<u32>> {
    match fs::read_to_string(path) {
        Ok(value) => Ok(Some(
            value
                .trim()
                .parse::<u32>()
                .with_context(|| format!("parse {}", path.display()))?,
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
    }
}

#[cfg(not(target_os = "linux"))]
fn discover_fallback_topology() -> Result<HostTopology> {
    let count = thread::available_parallelism().context("detect available CPU parallelism")?;
    let mut cores = Vec::with_capacity(count.get());
    for id in 0..count.get() {
        cores.push(CpuCore {
            id: u32::try_from(id).context("CPU identifier exceeds u32")?,
            socket: 0,
            numa_node: 0,
            physical: false,
        });
    }
    HostTopology::new(cores)
}

pub fn parse_pci_bus_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    let (domain_part, rest) = trimmed
        .split_once(':')
        .context("PCI bus ID missing domain separator")?;
    ensure!(
        !domain_part.is_empty() && domain_part.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid PCI domain {domain_part}"
    );
    let domain = u32::from_str_radix(domain_part, 16).context("parse PCI domain")?;
    Ok(format!("{domain:04x}:{rest}"))
}

pub fn parse_numa_node(raw: &str) -> Result<u32> {
    let value = raw
        .trim()
        .parse::<i32>()
        .context("parse PCI NUMA node value")?;
    if value < 0 { Ok(0) } else { Ok(value as u32) }
}

#[cfg(target_os = "linux")]
pub fn resolve_cuda_visible_selector(device_ordinal: u32) -> Result<String> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    match visible.as_deref() {
        Some(list) if !list.trim().is_empty() => {
            let entries: Vec<&str> = list.split(',').map(str::trim).collect();
            let selected = *entries.get(device_ordinal as usize).with_context(|| {
                format!("device ordinal {device_ordinal} outside CUDA_VISIBLE_DEVICES")
            })?;
            ensure!(!selected.is_empty(), "empty CUDA_VISIBLE_DEVICES entry");
            Ok(selected.to_owned())
        }
        _ => Ok(device_ordinal.to_string()),
    }
}

#[cfg(target_os = "linux")]
pub fn get_gpu_pci_bus_id(device_ordinal: u32) -> Result<String> {
    let selector = resolve_cuda_visible_selector(device_ordinal)?;
    if let Ok(output) = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &selector,
            "--query-gpu=pci.bus_id",
            "--format=csv,noheader",
        ])
        .output()
        && output.status.success()
        && let Ok(text) = std::str::from_utf8(&output.stdout)
        && let Some(line) = text.lines().next()
        && let Ok(bdf) = parse_pci_bus_id(line)
    {
        return Ok(bdf);
    }
    let resolved_ordinal = selector
        .parse::<usize>()
        .with_context(|| format!("failed to resolve PCI bus ID for CUDA selector {selector}"))?;
    let root = Path::new("/sys/bus/pci/devices");
    let mut bdfs = Vec::new();
    for entry in fs::read_dir(root).context("read PCI sysfs directory")? {
        let entry = entry.context("read PCI sysfs entry")?;
        let path = entry.path();
        let vendor = fs::read_to_string(path.join("vendor")).unwrap_or_default();
        let class = fs::read_to_string(path.join("class")).unwrap_or_default();
        let class_trimmed = class.trim().to_ascii_lowercase();
        if vendor.trim().eq_ignore_ascii_case("0x10de")
            && (class_trimmed.starts_with("0x0302") || class_trimmed.starts_with("0x0300"))
        {
            bdfs.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    bdfs.sort();
    bdfs.get(resolved_ordinal)
        .cloned()
        .with_context(|| format!("no NVIDIA GPU PCI device found for ordinal {resolved_ordinal}"))
}

#[cfg(not(target_os = "linux"))]
pub fn get_gpu_pci_bus_id(_device_ordinal: u32) -> Result<String> {
    bail!("GPU PCI bus ID discovery requires Linux sysfs")
}

#[cfg(target_os = "linux")]
pub fn get_gpu_numa_node(device_ordinal: u32) -> Result<u32> {
    let bdf = get_gpu_pci_bus_id(device_ordinal)?;
    let path = Path::new("/sys/bus/pci/devices")
        .join(&bdf)
        .join("numa_node");
    let raw = fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    parse_numa_node(&raw)
}

#[cfg(not(target_os = "linux"))]
pub fn get_gpu_numa_node(_device_ordinal: u32) -> Result<u32> {
    bail!("GPU NUMA discovery requires Linux sysfs")
}

pub fn parse_cpu_list(input: &str) -> Result<Vec<u32>> {
    let mut cpus = BTreeSet::new();
    for item in input.split(',') {
        let item = item.trim();
        ensure!(!item.is_empty(), "empty CPU list item");
        if let Some((start, end)) = item.split_once('-') {
            let start = start
                .trim()
                .parse::<u32>()
                .with_context(|| format!("invalid CPU range {item}"))?;
            let end = end
                .trim()
                .parse::<u32>()
                .with_context(|| format!("invalid CPU range {item}"))?;
            ensure!(start <= end, "descending CPU range {item}");
            for cpu in start..=end {
                cpus.insert(cpu);
            }
        } else {
            let cpu = item
                .parse::<u32>()
                .with_context(|| format!("invalid CPU identifier {item}"))?;
            cpus.insert(cpu);
        }
    }
    ensure!(!cpus.is_empty(), "empty CPU list");
    Ok(cpus.into_iter().collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CoreRole {
    GpuSubmit(u32),
    GpuCompletion(u32),
    Tokenizer,
    Grammar,
    VisionFetch,
    VisionResize,
    HttpIo,
    CacheEviction,
    Housekeeping,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreAssignment {
    pub role: CoreRole,
    pub cores: Vec<u32>,
    pub numa_node: u32,
    pub dedicated: bool,
}

#[derive(Debug, Clone)]
pub struct CorePlan {
    pub assignments: Vec<CoreAssignment>,
    pub excluded_gpu_siblings: Vec<u32>,
}

impl CorePlan {
    pub fn service_cpus(&self) -> Vec<u32> {
        let mut excluded = BTreeSet::new();
        for assignment in &self.assignments {
            if matches!(
                assignment.role,
                CoreRole::GpuSubmit(_) | CoreRole::GpuCompletion(_)
            ) {
                excluded.extend(assignment.cores.iter().copied());
            }
        }
        excluded.extend(self.excluded_gpu_siblings.iter().copied());
        let mut service = BTreeSet::new();
        for assignment in &self.assignments {
            if !matches!(
                assignment.role,
                CoreRole::GpuSubmit(_) | CoreRole::GpuCompletion(_)
            ) {
                for core in &assignment.cores {
                    if !excluded.contains(core) {
                        service.insert(*core);
                    }
                }
            }
        }
        service.into_iter().collect()
    }

    pub fn gpu_core(&self, role: CoreRole) -> Option<(u32, u32)> {
        self.assignments
            .iter()
            .find(|assignment| assignment.role == role)
            .and_then(|assignment| {
                assignment
                    .cores
                    .first()
                    .copied()
                    .map(|core| (core, assignment.numa_node))
            })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerPlan {
    pub cpus: usize,
    pub submit_cores: [Option<u32>; 2],
    pub dispatch_core: Option<u32>,
    pub service_cpus: Vec<u32>,
    pub loader_cpus: [Vec<u32>; 2],
    pub worker_threads: usize,
    pub max_blocking_threads: usize,
}

impl WorkerPlan {
    pub fn discover(gpu_nodes: [Option<u32>; 2], pinning: bool) -> Self {
        let parallelism = thread::available_parallelism().map_or(1, usize::from);
        let cpus = read_cgroup_v2_limits()
            .ok()
            .and_then(|limits| limits.cpu_quota_cores)
            .map_or(parallelism, |quota| parallelism.min(quota as usize).max(1));
        if pinning && let Ok(topology) = HostTopology::discover() {
            return Self::new(&topology, gpu_nodes, cpus);
        }
        Self::unbound(cpus)
    }

    fn unbound(cpus: usize) -> Self {
        Self {
            cpus,
            submit_cores: [None; 2],
            dispatch_core: None,
            service_cpus: Vec::new(),
            loader_cpus: [Vec::new(), Vec::new()],
            worker_threads: cpus.clamp(1, 32),
            max_blocking_threads: cpus.clamp(2, 32),
        }
    }

    pub fn new(topology: &HostTopology, gpu_nodes: [Option<u32>; 2], quota: usize) -> Self {
        let mut physical: Vec<_> = topology
            .cores()
            .iter()
            .filter(|cpu| cpu.physical)
            .map(|cpu| cpu.id)
            .collect();
        if physical.is_empty() {
            return Self::unbound(quota.min(topology.cores().len()).max(1));
        }
        let cpus = physical.len().min(quota.max(1));
        let mut plan = Self::unbound(cpus);
        if cpus >= 3 {
            let assignments = CorePlanner::plan_for_gpu_nodes(topology, gpu_nodes);
            plan.submit_cores = [0, 1].map(|rank| {
                assignments
                    .gpu_core(CoreRole::GpuSubmit(rank))
                    .map(|(core, _)| core)
            });
            if cpus >= 4 {
                plan.dispatch_core = assignments
                    .gpu_core(CoreRole::GpuCompletion(0))
                    .map(|(core, _)| core);
            }
        }
        let mut reserved = BTreeSet::new();
        for core in plan
            .submit_cores
            .into_iter()
            .chain([plan.dispatch_core])
            .flatten()
        {
            reserved.insert(core);
            reserved.extend(topology.siblings_of(core));
        }
        physical.retain(|id| !reserved.contains(id));
        let threads = cpus
            .saturating_sub(
                plan.submit_cores.iter().flatten().count()
                    + usize::from(plan.dispatch_core.is_some()),
            )
            .min(physical.len())
            .max(1);
        plan.worker_threads = threads.min(32);
        plan.max_blocking_threads = threads.clamp(2, 32);
        plan.loader_cpus = gpu_nodes.map(|node| {
            let local: Vec<_> = topology
                .cores()
                .iter()
                .filter(|cpu| {
                    Some(cpu.numa_node) == node && physical.binary_search(&cpu.id).is_ok()
                })
                .map(|cpu| cpu.id)
                .collect();
            if local.is_empty() {
                physical.clone()
            } else {
                local
            }
        });
        plan.service_cpus = physical;
        plan
    }
}

#[derive(Debug)]
pub struct CorePlanner;

impl CorePlanner {
    const SERVICE_ROLES: [CoreRole; 6] = [
        CoreRole::Tokenizer,
        CoreRole::Grammar,
        CoreRole::VisionFetch,
        CoreRole::VisionResize,
        CoreRole::HttpIo,
        CoreRole::CacheEviction,
    ];

    pub fn plan(topology: &HostTopology) -> CorePlan {
        Self::plan_for_gpu_nodes(topology, [None, None])
    }

    pub fn plan_for_gpu_nodes(
        topology: &HostTopology,
        preferred_gpu_nodes: [Option<u32>; 2],
    ) -> CorePlan {
        let physical: Vec<CpuCore> = topology
            .cores
            .iter()
            .copied()
            .filter(|core| core.physical)
            .collect();
        let physical = if physical.is_empty() {
            topology.cores.clone()
        } else {
            physical
        };
        let nodes: BTreeSet<u32> = physical.iter().map(|core| core.numa_node).collect();
        let mut used = BTreeSet::new();
        let mut excluded_siblings = BTreeSet::new();
        let mut gpu_nodes = BTreeSet::new();
        let mut assignments = Vec::new();

        let mut submit_nodes = [None; 2];
        for (gpu, node) in submit_nodes.iter_mut().enumerate() {
            let preferred_node = preferred_gpu_nodes[gpu]
                .filter(|node| available_on_node(&physical, &used, *node) != 0)
                .or_else(|| {
                    nodes.iter().copied().find(|candidate| {
                        !gpu_nodes.contains(candidate)
                            && available_on_node(&physical, &used, *candidate) != 0
                    })
                });
            let core = take_core(&physical, &mut used, preferred_node);
            if let Some(taken) = core {
                *node = Some(taken.numa_node);
                gpu_nodes.insert(taken.numa_node);
                for sibling in topology.siblings_of(taken.id) {
                    excluded_siblings.insert(sibling);
                    used.insert(sibling);
                }
            }
            assignments.push(single_core_assignment(
                CoreRole::GpuSubmit(gpu as u32),
                core,
                preferred_node,
            ));
        }
        for (gpu, node) in submit_nodes.into_iter().enumerate() {
            let core = take_core(&physical, &mut used, node)
                .or_else(|| take_core(&physical, &mut used, None));
            if let Some(taken) = core {
                for sibling in topology.siblings_of(taken.id) {
                    excluded_siblings.insert(sibling);
                    used.insert(sibling);
                }
            }
            assignments.push(single_core_assignment(
                CoreRole::GpuCompletion(gpu as u32),
                core,
                node,
            ));
        }

        let mut remaining: Vec<CpuCore> = physical
            .into_iter()
            .filter(|core| !used.contains(&core.id) && !excluded_siblings.contains(&core.id))
            .collect();
        let housekeeping_nodes: BTreeSet<u32> =
            remaining.iter().map(|core| core.numa_node).collect();
        let mut housekeeping = Vec::new();
        if remaining.len() >= Self::SERVICE_ROLES.len() + housekeeping_nodes.len() {
            for node in housekeeping_nodes {
                if let Some(index) = remaining.iter().position(|core| core.numa_node == node) {
                    housekeeping.push(remaining.remove(index));
                }
            }
        }

        for (index, role) in Self::SERVICE_ROLES.into_iter().enumerate() {
            let roles_left = Self::SERVICE_ROLES.len() - index;
            let desired = remaining.len().div_ceil(roles_left);
            let mut assigned = 0;
            let mut role_had_assignment = false;
            while assigned < desired {
                let Some(node) = most_populated_node(&remaining) else {
                    break;
                };
                let count = available_in_vec_on_node(&remaining, node).min(desired - assigned);
                let cores = take_vec_cores_on_node(&mut remaining, node, count);
                assigned += cores.len();
                role_had_assignment = true;
                assignments.push(CoreAssignment {
                    role,
                    numa_node: node,
                    cores: cores.into_iter().map(|core| core.id).collect(),
                    dedicated: false,
                });
            }
            if !role_had_assignment {
                assignments.push(CoreAssignment {
                    role,
                    cores: Vec::new(),
                    numa_node: 0,
                    dedicated: false,
                });
            }
        }

        for core in housekeeping {
            assignments.push(CoreAssignment {
                role: CoreRole::Housekeeping,
                cores: vec![core.id],
                numa_node: core.numa_node,
                dedicated: false,
            });
        }
        CorePlan {
            assignments,
            excluded_gpu_siblings: excluded_siblings.into_iter().collect(),
        }
    }
}

fn available_on_node(cores: &[CpuCore], used: &BTreeSet<u32>, node: u32) -> usize {
    cores
        .iter()
        .filter(|core| core.numa_node == node && !used.contains(&core.id))
        .count()
}

fn take_core(cores: &[CpuCore], used: &mut BTreeSet<u32>, node: Option<u32>) -> Option<CpuCore> {
    let core = cores
        .iter()
        .copied()
        .find(|core| !used.contains(&core.id) && node.is_none_or(|node| core.numa_node == node))?;
    used.insert(core.id);
    Some(core)
}

fn single_core_assignment(
    role: CoreRole,
    core: Option<CpuCore>,
    fallback_node: Option<u32>,
) -> CoreAssignment {
    match core {
        Some(core) => CoreAssignment {
            role,
            cores: vec![core.id],
            numa_node: core.numa_node,
            dedicated: core.physical,
        },
        None => CoreAssignment {
            role,
            cores: Vec::new(),
            numa_node: fallback_node.unwrap_or(0),
            dedicated: false,
        },
    }
}

fn most_populated_node(cores: &[CpuCore]) -> Option<u32> {
    let mut counts = BTreeMap::<u32, usize>::new();
    for core in cores {
        *counts.entry(core.numa_node).or_default() += 1;
    }
    counts
        .into_iter()
        .max_by_key(|(node, count)| (*count, Reverse(*node)))
        .map(|(node, _)| node)
}

fn available_in_vec_on_node(cores: &[CpuCore], node: u32) -> usize {
    cores.iter().filter(|core| core.numa_node == node).count()
}

fn take_vec_cores_on_node(cores: &mut Vec<CpuCore>, node: u32, count: usize) -> Vec<CpuCore> {
    let mut taken = Vec::with_capacity(count);
    let mut index = 0;
    while index < cores.len() && taken.len() < count {
        if cores[index].numa_node == node {
            taken.push(cores.remove(index));
        } else {
            index += 1;
        }
    }
    taken
}

const HASH_SEED: u64 = 0x4d59_5df4_d0f3_3173;
const HASH_INDEX_MULTIPLIER: u32 = 0x9e37_79b9;
const HASH_MIX_MULTIPLIER: u32 = 0x85eb_ca6b;
const HASH_TOKEN_MULTIPLIER: u32 = 0xc2b2_ae35;

pub fn hash_tokens(tokens: &[u32]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { hash_tokens_avx512(tokens) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { hash_tokens_avx2(tokens) };
        }
    }
    hash_tokens_portable(tokens)
}

fn token_mix(token: u32, index: usize) -> u32 {
    let index = index as u32;
    let mut value = token ^ index.wrapping_mul(HASH_INDEX_MULTIPLIER);
    value = value.wrapping_mul(HASH_MIX_MULTIPLIER);
    value ^= token.wrapping_mul(HASH_TOKEN_MULTIPLIER);
    value.wrapping_mul(HASH_MIX_MULTIPLIER)
}

fn finish_hash(mut hash: u64) -> u64 {
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

fn hash_tokens_portable(tokens: &[u32]) -> u64 {
    let mut hash = HASH_SEED;
    for (index, token) in tokens.iter().enumerate() {
        hash = hash.wrapping_add(u64::from(token_mix(*token, index)));
    }
    finish_hash(hash)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash_tokens_avx2(tokens: &[u32]) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_mullo_epi32, _mm256_set1_epi32, _mm256_storeu_si256,
        _mm256_xor_si256,
    };

    let mut hash = HASH_SEED;
    let (chunks, remainder) = tokens.as_chunks::<8>();
    unsafe {
        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let index = (chunk_index * 8) as u32;
            let values = _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>());
            let indices: [i32; 8] =
                std::array::from_fn(|lane| index.wrapping_add(lane as u32) as i32);
            let indices = _mm256_loadu_si256(indices.as_ptr().cast::<__m256i>());
            let mut mixed = _mm256_xor_si256(
                values,
                _mm256_mullo_epi32(indices, _mm256_set1_epi32(HASH_INDEX_MULTIPLIER as i32)),
            );
            mixed = _mm256_mullo_epi32(mixed, _mm256_set1_epi32(HASH_MIX_MULTIPLIER as i32));
            mixed = _mm256_xor_si256(
                mixed,
                _mm256_mullo_epi32(values, _mm256_set1_epi32(HASH_TOKEN_MULTIPLIER as i32)),
            );
            mixed = _mm256_mullo_epi32(mixed, _mm256_set1_epi32(HASH_MIX_MULTIPLIER as i32));
            let mut lanes = [0_u32; 8];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), mixed);
            for lane in lanes {
                hash = hash.wrapping_add(u64::from(lane));
            }
        }
    }
    let completed = (tokens.len() / 8) * 8;
    for (offset, token) in remainder.iter().enumerate() {
        hash = hash.wrapping_add(u64::from(token_mix(*token, completed + offset)));
    }
    finish_hash(hash)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn hash_tokens_avx512(tokens: &[u32]) -> u64 {
    use std::arch::x86_64::{
        __m512i, _mm512_loadu_si512, _mm512_mullo_epi32, _mm512_set1_epi32, _mm512_storeu_si512,
        _mm512_xor_si512,
    };

    let mut hash = HASH_SEED;
    let (chunks, remainder) = tokens.as_chunks::<16>();
    unsafe {
        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let index = (chunk_index * 16) as u32;
            let values = _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>());
            let indices: [i32; 16] =
                std::array::from_fn(|lane| index.wrapping_add(lane as u32) as i32);
            let indices = _mm512_loadu_si512(indices.as_ptr().cast::<__m512i>());
            let mut mixed = _mm512_xor_si512(
                values,
                _mm512_mullo_epi32(indices, _mm512_set1_epi32(HASH_INDEX_MULTIPLIER as i32)),
            );
            mixed = _mm512_mullo_epi32(mixed, _mm512_set1_epi32(HASH_MIX_MULTIPLIER as i32));
            mixed = _mm512_xor_si512(
                mixed,
                _mm512_mullo_epi32(values, _mm512_set1_epi32(HASH_TOKEN_MULTIPLIER as i32)),
            );
            mixed = _mm512_mullo_epi32(mixed, _mm512_set1_epi32(HASH_MIX_MULTIPLIER as i32));
            let mut lanes = [0_u32; 16];
            _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), mixed);
            for lane in lanes {
                hash = hash.wrapping_add(u64::from(lane));
            }
        }
    }
    let completed = (tokens.len() / 16) * 16;
    for (offset, token) in remainder.iter().enumerate() {
        hash = hash.wrapping_add(u64::from(token_mix(*token, completed + offset)));
    }
    finish_hash(hash)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsiPressure {
    pub avg10: f64,
    pub avg60: f64,
    pub avg300: f64,
    pub total_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PsiSnapshot {
    pub some: PsiPressure,
    pub full: Option<PsiPressure>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmstatSnapshot {
    pub pgmajfault: u64,
    pub compact_stall: u64,
    pub thp_fault_alloc: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcStatus {
    pub rss_bytes: u64,
    pub hwm_bytes: u64,
    pub locked_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CgroupV2Limits {
    pub memory_max_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub cpu_quota_cores: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostMemoryStatus {
    pub psi: PsiSnapshot,
    pub vmstat: VmstatSnapshot,
    pub process: ProcStatus,
}

pub fn parse_psi_memory(input: &str) -> Result<PsiSnapshot> {
    let mut some = None;
    let mut full = None;
    for line in input.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let (kind, pressure) = parse_psi_line(line)?;
        match kind {
            "some" => set_once(&mut some, pressure, "some PSI line")?,
            "full" => set_once(&mut full, pressure, "full PSI line")?,
            _ => bail!("unknown PSI line kind {kind}"),
        }
    }
    Ok(PsiSnapshot {
        some: some.context("missing some PSI line")?,
        full,
    })
}

fn parse_psi_line(line: &str) -> Result<(&str, PsiPressure)> {
    let mut fields = line.split_whitespace();
    let kind = fields.next().context("empty PSI line")?;
    ensure!(
        kind == "some" || kind == "full",
        "unknown PSI line kind {kind}"
    );
    let mut avg10 = None;
    let mut avg60 = None;
    let mut avg300 = None;
    let mut total_us = None;
    for field in fields {
        let (key, value) = field
            .split_once('=')
            .with_context(|| format!("malformed PSI field {field}"))?;
        match key {
            "avg10" => set_once(&mut avg10, parse_psi_average(value, key)?, key)?,
            "avg60" => set_once(&mut avg60, parse_psi_average(value, key)?, key)?,
            "avg300" => set_once(&mut avg300, parse_psi_average(value, key)?, key)?,
            "total" => {
                let value = value
                    .parse::<u64>()
                    .with_context(|| format!("invalid PSI {key} value {value}"))?;
                set_once(&mut total_us, value, key)?;
            }
            _ => bail!("unknown PSI field {key}"),
        }
    }
    Ok((
        kind,
        PsiPressure {
            avg10: avg10.context("missing PSI avg10")?,
            avg60: avg60.context("missing PSI avg60")?,
            avg300: avg300.context("missing PSI avg300")?,
            total_us: total_us.context("missing PSI total")?,
        },
    ))
}

fn parse_psi_average(value: &str, key: &str) -> Result<f64> {
    let value = value
        .parse::<f64>()
        .with_context(|| format!("invalid PSI {key} value {value}"))?;
    ensure!(
        value.is_finite() && value >= 0.0,
        "PSI {key} must be finite and nonnegative"
    );
    Ok(value)
}

pub fn parse_vmstat(input: &str) -> Result<VmstatSnapshot> {
    let mut pgmajfault = None;
    let mut compact_stall = None;
    let mut thp_fault_alloc = None;
    for line in input.lines() {
        let mut fields = line.split_whitespace();
        let Some(key) = fields.next() else {
            continue;
        };
        let slot = match key {
            "pgmajfault" => &mut pgmajfault,
            "compact_stall" => &mut compact_stall,
            "thp_fault_alloc" => &mut thp_fault_alloc,
            _ => continue,
        };
        let value = fields
            .next()
            .with_context(|| format!("missing vmstat value for {key}"))?
            .parse::<u64>()
            .with_context(|| format!("invalid vmstat value for {key}"))?;
        ensure!(fields.next().is_none(), "extra vmstat fields for {key}");
        set_once(slot, value, key)?;
    }
    Ok(VmstatSnapshot {
        pgmajfault: pgmajfault.context("missing vmstat pgmajfault")?,
        compact_stall: compact_stall.context("missing vmstat compact_stall")?,
        thp_fault_alloc: thp_fault_alloc.context("missing vmstat thp_fault_alloc")?,
    })
}

pub fn parse_proc_status(input: &str) -> Result<ProcStatus> {
    let mut rss_bytes = None;
    let mut hwm_bytes = None;
    let mut locked_bytes = None;
    for line in input.lines() {
        if let Some(value) = line.strip_prefix("VmRSS:") {
            set_once(
                &mut rss_bytes,
                parse_proc_status_bytes(value, "VmRSS")?,
                "VmRSS",
            )?;
        } else if let Some(value) = line.strip_prefix("VmHWM:") {
            set_once(
                &mut hwm_bytes,
                parse_proc_status_bytes(value, "VmHWM")?,
                "VmHWM",
            )?;
        } else if let Some(value) = line.strip_prefix("VmLck:") {
            set_once(
                &mut locked_bytes,
                parse_proc_status_bytes(value, "VmLck")?,
                "VmLck",
            )?;
        }
    }
    let rss_bytes = rss_bytes.context("missing VmRSS")?;
    Ok(ProcStatus {
        rss_bytes,
        hwm_bytes: hwm_bytes.unwrap_or(rss_bytes),
        locked_bytes: locked_bytes.context("missing VmLck")?,
    })
}

pub fn parse_cgroup_memory_max(input: &str) -> Result<Option<u64>> {
    let trimmed = input.trim();
    if trimmed == "max" {
        return Ok(None);
    }
    let value = trimmed
        .parse::<u64>()
        .context("parse cgroup v2 memory.max")?;
    Ok(Some(value))
}

pub fn parse_cgroup_cpu_max(input: &str) -> Result<Option<f64>> {
    let mut fields = input.split_whitespace();
    let quota = fields.next().context("missing cgroup v2 cpu.max quota")?;
    if quota == "max" {
        return Ok(None);
    }
    let period = fields.next().context("missing cgroup v2 cpu.max period")?;
    let quota_us = quota.parse::<f64>().context("parse cgroup v2 cpu quota")?;
    let period_us = period
        .parse::<f64>()
        .context("parse cgroup v2 cpu period")?;
    ensure!(
        quota_us.is_finite() && period_us.is_finite() && quota_us >= 0.0 && period_us > 0.0,
        "invalid cgroup v2 cpu.max values"
    );
    Ok(Some(quota_us / period_us))
}

pub fn read_cgroup_budget(root: &Path, membership: &str) -> Result<CgroupV2Limits> {
    fn optional(path: &Path) -> Result<Option<String>> {
        match fs::read_to_string(path) {
            Ok(raw) => Ok(Some(raw)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
        }
    }

    let relative = membership
        .lines()
        .find_map(|line| line.strip_prefix("0::/"))
        .unwrap_or("");
    ensure!(
        Path::new(relative)
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_))),
        "invalid cgroup path"
    );
    let mut limits = CgroupV2Limits::default();
    let leaf = root.join(relative);
    for dir in leaf.ancestors().take_while(|dir| dir.starts_with(root)) {
        if let Some(cpu_max) = optional(&dir.join("cpu.max"))?
            && let Some(quota) = parse_cgroup_cpu_max(&cpu_max)?
        {
            limits.cpu_quota_cores = Some(quota.min(limits.cpu_quota_cores.unwrap_or(quota)));
        }
        let mut cap = None;
        for knob in ["memory.max", "memory.high"] {
            if let Some(value) = optional(&dir.join(knob))?
                && let Some(limit) = parse_cgroup_memory_max(&value)?
            {
                cap = Some(limit.min(cap.unwrap_or(limit)));
            }
        }
        let Some(cap) = cap else { continue };
        limits.memory_max_bytes = Some(cap.min(limits.memory_max_bytes.unwrap_or(cap)));
        let charged = fs::read_to_string(dir.join("memory.current"))?
            .trim()
            .parse::<u64>()
            .context("parse cgroup v2 memory.current")?;
        let stats = optional(&dir.join("memory.stat"))?.unwrap_or_default();
        let stat = |name: &str| -> u64 {
            stats
                .lines()
                .find_map(|line| {
                    let (key, value) = line.split_once(' ')?;
                    if key != name {
                        return None;
                    }
                    value.trim().parse().ok()
                })
                .unwrap_or(0)
        };
        let clean_file = stat("inactive_file")
            .saturating_sub(stat("file_dirty"))
            .saturating_sub(stat("file_writeback"));
        let available = cap.saturating_sub(charged.saturating_sub(clean_file));
        limits.available_bytes = Some(available.min(limits.available_bytes.unwrap_or(available)));
    }
    Ok(limits)
}

#[cfg(target_os = "linux")]
pub fn read_cgroup_v2_limits() -> Result<CgroupV2Limits> {
    let membership = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let root = Path::new("/sys/fs/cgroup");
    if membership.lines().any(|line| line.starts_with("0::/../")) {
        return read_cgroup_budget(root, "0::/");
    }
    read_cgroup_budget(root, &membership)
}

#[cfg(not(target_os = "linux"))]
pub fn read_cgroup_v2_limits() -> Result<CgroupV2Limits> {
    Ok(CgroupV2Limits::default())
}

#[cfg(target_os = "linux")]
pub fn read_host_memory_status(pid: u32) -> Result<HostMemoryStatus> {
    let psi = fs::read_to_string("/proc/pressure/memory").context("read memory PSI")?;
    let vmstat = fs::read_to_string("/proc/vmstat").context("read vmstat")?;
    let process = fs::read_to_string(format!("/proc/{pid}/status"))
        .with_context(|| format!("read process {pid} status"))?;
    Ok(HostMemoryStatus {
        psi: parse_psi_memory(&psi)?,
        vmstat: parse_vmstat(&vmstat)?,
        process: parse_proc_status(&process)?,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn read_host_memory_status(_pid: u32) -> Result<HostMemoryStatus> {
    bail!("live memory pressure readers are unsupported on this platform")
}

#[cfg(target_os = "linux")]
pub fn read_vm_hwm_bytes(pid: u32) -> Result<u64> {
    let process = fs::read_to_string(format!("/proc/{pid}/status"))
        .with_context(|| format!("read process {pid} status"))?;
    Ok(parse_proc_status(&process)?.hwm_bytes)
}

#[cfg(not(target_os = "linux"))]
pub fn read_vm_hwm_bytes(_pid: u32) -> Result<u64> {
    bail!("VmHWM requires Linux procfs")
}

fn parse_proc_status_bytes(input: &str, field: &str) -> Result<u64> {
    let mut fields = input.split_whitespace();
    let value = fields
        .next()
        .with_context(|| format!("missing {field} value"))?
        .parse::<u64>()
        .with_context(|| format!("invalid {field} value"))?;
    let unit = fields
        .next()
        .with_context(|| format!("missing {field} unit"))?;
    ensure!(unit == "kB", "{field} must use kB units");
    ensure!(fields.next().is_none(), "extra {field} fields");
    value
        .checked_mul(1024)
        .with_context(|| format!("{field} byte count overflow"))
}

fn set_once<T>(slot: &mut Option<T>, value: T, name: &str) -> Result<()> {
    ensure!(slot.is_none(), "duplicate {name}");
    *slot = Some(value);
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaSchedMode {
    Spin,
    Yield,
    BlockingSync,
}

impl CudaSchedMode {
    pub const fn cu_ctx_flag(self) -> u32 {
        match self {
            Self::Spin => 0x01,
            Self::Yield => 0x02,
            Self::BlockingSync => 0x04,
        }
    }
}

#[cfg(target_os = "linux")]
pub fn advise_hugepage(ptr: *mut u8, len: usize) -> bool {
    if ptr.is_null() || len == 0 {
        return false;
    }
    unsafe { libc::madvise(ptr.cast(), len, libc::MADV_HUGEPAGE) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub fn advise_hugepage(_ptr: *mut u8, _len: usize) -> bool {
    false
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread(core_id: u32) -> bool {
    const LINUX_CPU_SETSIZE: usize = 1024;

    let Ok(core_id) = usize::try_from(core_id) else {
        return false;
    };
    if core_id >= LINUX_CPU_SETSIZE {
        return false;
    }
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    unsafe { libc::CPU_SET(core_id, &mut set) };
    unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_core_id: u32) -> bool {
    false
}

#[cfg(target_os = "linux")]
pub fn pin_current_thread_mask(cores: &[u32]) -> bool {
    const LINUX_CPU_SETSIZE: usize = 1024;

    if cores.is_empty() {
        return false;
    }
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mut added = false;
    for &core in cores {
        let Ok(core_id) = usize::try_from(core) else {
            continue;
        };
        if core_id < LINUX_CPU_SETSIZE {
            unsafe { libc::CPU_SET(core_id, &mut set) };
            added = true;
        }
    }
    if !added {
        return false;
    }
    unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread_mask(_cores: &[u32]) -> bool {
    false
}

#[cfg(target_os = "linux")]
pub fn set_numa_mempolicy(numa_node: u32) -> bool {
    const MPOL_BIND: libc::c_int = 2;

    let node = numa_node as usize;
    let Some(maxnode) = node.checked_add(2) else {
        return false;
    };
    let word_bits = std::mem::size_of::<libc::c_ulong>() * 8;
    let word_index = node / word_bits;
    let bit_index = node % word_bits;
    let mut mask: Vec<libc::c_ulong> = vec![0; word_index + 1];
    mask[word_index] |= 1 << bit_index;
    let ok =
        unsafe { libc::syscall(libc::SYS_set_mempolicy, MPOL_BIND, mask.as_ptr(), maxnode) == 0 };
    if !ok {
        let error = std::io::Error::last_os_error();
        tracing::warn!(numa_node, %error, "set_mempolicy MPOL_BIND failed");
    }
    ok
}

#[cfg(not(target_os = "linux"))]
pub fn set_numa_mempolicy(_numa_node: u32) -> bool {
    false
}
