use anyhow::{Result, ensure};
use serde::Serialize;

use super::{PreflightDevice, check_device, peer_transport};
use crate::mxfp4::Sharding;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum PeerTransport {
    NvLink,
    Pcie,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Replica {
    pub devices: [i32; 2],
    pub transport: PeerTransport,
}

pub fn plan_replicas(
    devices: &dyn PreflightDevice,
    count: usize,
    required_bytes: [u64; 2],
) -> Result<Vec<Replica>> {
    ensure!(
        matches!(count, 2 | 4 | 8),
        "expected two, four or eight visible H200 devices, found {count}"
    );
    let infos = (0..count)
        .map(|ordinal| {
            let info = devices.device_info(ordinal as i32)?;
            check_device(
                ordinal,
                &info,
                *required_bytes.iter().min().expect("two ranks"),
            )?;
            Ok(info)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut edges = Vec::new();
    for a in 0..count {
        for b in a + 1..count {
            let Some(ids) = [[a, b], [b, a]].into_iter().find(|pair| {
                pair.iter()
                    .zip(required_bytes)
                    .all(|(&device, need)| infos[device].free_memory_bytes >= need)
            }) else {
                continue;
            };
            let devices_pair = ids.map(|id| id as i32);
            if let Some(transport) = peer_transport(devices, devices_pair)? {
                edges.push(Replica {
                    devices: devices_pair,
                    transport,
                });
            }
        }
    }
    best_pairs(&edges, (1u16 << count) - 1).ok_or_else(|| {
        anyhow::anyhow!(
            "no disjoint two-rank H200 placement satisfies memory and bidirectional peer access"
        )
    })
}

fn best_pairs(edges: &[Replica], remaining: u16) -> Option<Vec<Replica>> {
    if remaining == 0 {
        return Some(Vec::new());
    }
    let first = remaining.trailing_zeros() as i32;
    edges
        .iter()
        .filter(|edge| edge.devices.contains(&first))
        .filter_map(|&edge| {
            let pair = (1u16 << edge.devices[0]) | (1u16 << edge.devices[1]);
            if remaining & pair != pair {
                return None;
            }
            let mut plan = best_pairs(edges, remaining ^ pair)?;
            plan.insert(0, edge);
            Some(plan)
        })
        .min_by_key(|plan| {
            plan.iter()
                .filter(|edge| edge.transport == PeerTransport::Pcie)
                .count()
        })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorShard {
    pub shape: Vec<u64>,
    pub offset: u64,
}

impl TensorShard {
    pub fn new(shape: &[u64], sharding: Sharding, rank: u32, world_size: u32) -> Result<Self> {
        ensure!(
            matches!(world_size, 1 | 2 | 4 | 8),
            "unsupported tensor world size {world_size}"
        );
        ensure!(
            rank < world_size,
            "rank {rank} is outside world size {world_size}"
        );
        ensure!(
            !shape.is_empty() && !shape.contains(&0),
            "empty tensor shape"
        );
        let mut shape = shape.to_vec();
        if world_size == 1 || sharding == Sharding::Replicated {
            return Ok(Self { shape, offset: 0 });
        }
        let axis = usize::from(sharding == Sharding::Cols);
        ensure!(shape.len() > axis, "tensor rank is too small for sharding");
        let width = u64::from(world_size);
        ensure!(
            shape[axis].is_multiple_of(width),
            "tensor dimension {} is not divisible by TP={world_size}",
            shape[axis]
        );
        shape[axis] /= width;
        let offset = shape[axis] * u64::from(rank);
        Ok(Self { shape, offset })
    }
}
