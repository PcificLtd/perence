use std::{collections::BTreeSet, fs, path::Path};

use serde::Serialize;

#[derive(Debug, Clone, Default, Serialize)]
pub struct MachineInventory {
    pub cpu: Option<String>,
    pub board: Option<String>,
    pub visible_gpus: Option<usize>,
    pub nvme: Vec<NvmeDrive>,
    pub backing_devices: Vec<String>,
    pub queue_depth: Option<usize>,
    pub rotational: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct NvmeDrive {
    pub name: String,
    pub model: Option<String>,
    pub bytes: Option<u64>,
    pub numa_node: Option<u32>,
}

fn text(path: impl AsRef<Path>) -> Option<String> {
    let value = fs::read_to_string(path).ok()?;
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn backing_devices(sys: &Path, device: (u32, u32)) -> Vec<String> {
    let link = sys.join(format!("dev/block/{}:{}", device.0, device.1));
    let mut stack: Vec<_> = fs::canonicalize(link).into_iter().collect();
    let mut seen = BTreeSet::new();
    let mut leaves = BTreeSet::new();
    while let Some(path) = stack.pop() {
        let Ok(mut path) = fs::canonicalize(path) else {
            continue;
        };
        if path.join("partition").exists() {
            path.pop();
        }
        if !seen.insert(path.clone()) {
            continue;
        }
        let mut has_children = false;
        for child in fs::read_dir(path.join("slaves"))
            .into_iter()
            .flatten()
            .flatten()
        {
            stack.push(sys.join("class/block").join(child.file_name()));
            has_children = true;
        }
        if !has_children && let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            leaves.insert(name.to_owned());
        }
    }
    leaves.into_iter().collect()
}

impl MachineInventory {
    pub fn read(root: &Path, visible_gpus: Option<usize>, device: Option<(u32, u32)>) -> Self {
        let sys = root.join("sys");
        let cpu = text(root.join("proc/cpuinfo")).and_then(|raw| {
            raw.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                matches!(key.trim(), "model name" | "Hardware").then(|| value.trim().to_owned())
            })
        });
        let board = ["board_vendor", "board_name"]
            .into_iter()
            .filter_map(|field| text(sys.join("class/dmi/id").join(field)))
            .collect::<Vec<_>>()
            .join(" ");
        let blocks = sys.join("class/block");
        let mut nvme = Vec::new();
        for entry in fs::read_dir(&blocks).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = entry.path();
            if !name.starts_with("nvme") || path.join("partition").exists() {
                continue;
            }
            nvme.push(NvmeDrive {
                name,
                model: text(path.join("device/model")),
                bytes: text(path.join("size"))
                    .and_then(|s| s.parse::<u64>().ok())
                    .and_then(|n| n.checked_mul(512)),
                numa_node: text(path.join("device/numa_node"))
                    .or_else(|| text(path.join("device/device/numa_node")))
                    .and_then(|s| s.parse().ok()),
            });
        }
        nvme.sort_by(|a, b| a.name.cmp(&b.name));
        let backing_devices = device
            .map(|dev| backing_devices(&sys, dev))
            .unwrap_or_default();
        let queues = backing_devices
            .iter()
            .map(|name| blocks.join(name).join("queue"));
        let queue_depth = queues
            .clone()
            .filter_map(|q| text(q.join("nr_requests"))?.parse::<usize>().ok())
            .filter(|n| *n > 0)
            .reduce(usize::saturating_add);
        let rotational = queues
            .into_iter()
            .any(|q| text(q.join("rotational")).as_deref() == Some("1"));
        Self {
            cpu,
            board: (!board.is_empty()).then_some(board),
            visible_gpus,
            nvme,
            backing_devices,
            queue_depth,
            rotational,
        }
    }

    pub fn readers_per_rank(&self, proposed: usize) -> usize {
        let limit = if self.rotational {
            1
        } else {
            self.queue_depth.map_or(usize::MAX, |n| n / 2)
        };
        proposed.min(limit).max(1)
    }

    #[cfg(target_os = "linux")]
    pub(super) fn detect(model: Option<&Path>) -> Self {
        use std::os::unix::fs::MetadataExt;
        let device = model
            .and_then(|path| fs::metadata(path).ok())
            .map(|metadata| {
                let dev = metadata.dev();
                (libc::major(dev), libc::minor(dev))
            });
        #[cfg(feature = "cuda")]
        let visible = {
            unsafe extern "C" {
                fn cudaGetDeviceCount(count: *mut i32) -> i32;
            }
            let mut count = 0;
            (unsafe { cudaGetDeviceCount(&mut count) } == 0).then_some(count as usize)
        };
        #[cfg(not(feature = "cuda"))]
        let visible = None;
        Self::read(Path::new("/"), visible, device)
    }
}
