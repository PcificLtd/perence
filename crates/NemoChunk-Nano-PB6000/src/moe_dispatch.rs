use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub const CUDA_GRAPH_BUCKETS: [usize; 10] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u16)]
pub enum MoEGroupPath {
    DirectW4A16 = 0,
    TransposedW4A4Tile8 = 1,
    GroupedW4A4Tile16 = 2,
}

impl MoEGroupPath {
    pub const fn padded_rows(self, live_rows: usize) -> usize {
        match self {
            Self::DirectW4A16 => live_rows,
            Self::TransposedW4A4Tile8 => live_rows.div_ceil(8) * 8,
            Self::GroupedW4A4Tile16 => live_rows.div_ceil(16) * 16,
        }
    }
}

#[inline]
pub const fn classify_expert_group(live_rows: usize) -> MoEGroupPath {
    if live_rows <= 2 {
        MoEGroupPath::DirectW4A16
    } else if live_rows <= 8 {
        MoEGroupPath::TransposedW4A4Tile8
    } else {
        MoEGroupPath::GroupedW4A4Tile16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
pub struct DeviceWorkDescriptor {
    pub expert_id: u16,
    pub path_code: u16,
    pub token_offset: u32,
    pub live_rows: u32,
    pub padded_rows: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoEDispatchPlan {
    pub total_token_assignments: usize,
    pub sorted_token_indices: Vec<u16>,
    pub descriptors: Vec<DeviceWorkDescriptor>,
    pub direct_groups: usize,
    pub tile8_groups: usize,
    pub tile16_groups: usize,
}

pub fn build_device_work_descriptors(assignments: &[(u16, u16)]) -> MoEDispatchPlan {
    let mut by_expert: BTreeMap<u16, Vec<u16>> = BTreeMap::new();
    for &(token_idx, expert_id) in assignments {
        by_expert.entry(expert_id).or_default().push(token_idx);
    }

    let mut sorted_token_indices = Vec::with_capacity(assignments.len());
    let mut descriptors = Vec::with_capacity(by_expert.len());
    let mut direct_groups = 0usize;
    let mut tile8_groups = 0usize;
    let mut tile16_groups = 0usize;

    for (expert_id, tokens) in by_expert {
        let token_offset = sorted_token_indices.len() as u32;
        let live_rows = tokens.len();
        let path = classify_expert_group(live_rows);
        let padded_rows = path.padded_rows(live_rows) as u32;

        match path {
            MoEGroupPath::DirectW4A16 => direct_groups += 1,
            MoEGroupPath::TransposedW4A4Tile8 => tile8_groups += 1,
            MoEGroupPath::GroupedW4A4Tile16 => tile16_groups += 1,
        }

        sorted_token_indices.extend_from_slice(&tokens);
        descriptors.push(DeviceWorkDescriptor {
            expert_id,
            path_code: path as u16,
            token_offset,
            live_rows: live_rows as u32,
            padded_rows,
        });
    }

    MoEDispatchPlan {
        total_token_assignments: assignments.len(),
        sorted_token_indices,
        descriptors,
        direct_groups,
        tile8_groups,
        tile16_groups,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TilePaddingSavings {
    pub naive_tile16_rows: usize,
    pub adaptive_rows: usize,
    pub saved_rows: usize,
    pub saved_fraction: f64,
}

pub fn measure_tile_padding_savings(plan: &MoEDispatchPlan) -> TilePaddingSavings {
    let mut naive_tile16_rows = 0usize;
    let mut adaptive_rows = 0usize;
    for desc in &plan.descriptors {
        let live = desc.live_rows as usize;
        naive_tile16_rows += live.div_ceil(16) * 16;
        adaptive_rows += desc.padded_rows as usize;
    }
    let saved_rows = naive_tile16_rows.saturating_sub(adaptive_rows);
    let saved_fraction = if naive_tile16_rows == 0 {
        0.0
    } else {
        (saved_rows as f64) / (naive_tile16_rows as f64)
    };
    TilePaddingSavings {
        naive_tile16_rows,
        adaptive_rows,
        saved_rows,
        saved_fraction,
    }
}

pub fn select_graph_bucket(live_rows: usize) -> usize {
    for &bucket in &CUDA_GRAPH_BUCKETS {
        if live_rows <= bucket {
            return bucket;
        }
    }
    *CUDA_GRAPH_BUCKETS.last().unwrap_or(&64)
}
