use anyhow::{Context, Result, ensure};

use super::{HostPreflightReport, PCIE_GEN5_GT_S, PciLinkInfo, PeerTransport};
use crate::cache::UnifiedCacheConfig;
use crate::loader::BootOptions;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

#[derive(Debug, Clone, Copy)]
pub struct HostCapacity {
    pub available_bytes: u64,
    pub cgroup_available_bytes: Option<u64>,
    pub cpus: usize,
    pub pcie_links: [Option<PciLinkInfo>; 2],
    pub transport: PeerTransport,
}

impl HostCapacity {
    pub fn from_report(
        report: &HostPreflightReport,
        cpus: usize,
        transport: PeerTransport,
    ) -> Result<Self> {
        Ok(Self {
            available_bytes: report
                .host_available_bytes
                .context("unknown host RAM availability")?,
            cgroup_available_bytes: report.cgroup_available_bytes,
            cpus,
            pcie_links: report.pcie_links,
            transport,
        })
    }

    pub fn usable_bytes(&self) -> u64 {
        self.available_bytes
            .min(self.cgroup_available_bytes.unwrap_or(u64::MAX))
    }

    pub fn replica_share(&self, ordinal: usize, pairs: usize) -> Result<Self> {
        ensure!(
            matches!(pairs, 1 | 2 | 4) && ordinal < pairs,
            "invalid replica index or count"
        );
        let bytes = |n: u64| n / pairs as u64 + u64::from((ordinal as u64) < n % pairs as u64);
        Ok(Self {
            available_bytes: bytes(self.available_bytes),
            cgroup_available_bytes: self.cgroup_available_bytes.map(bytes),
            cpus: (self.cpus / pairs + usize::from(ordinal < self.cpus % pairs)).max(1),
            ..*self
        })
    }

    fn link_divisor(&self) -> u64 {
        if self.transport == PeerTransport::Pcie {
            return 4;
        }
        self.pcie_links
            .iter()
            .map(|link| {
                let Some(link) = link else { return 4 };
                let throughput = link.speed_gt_s * f64::from(link.width);
                if throughput >= PCIE_GEN5_GT_S * 16.0 {
                    1
                } else if throughput >= PCIE_GEN5_GT_S * 8.0 {
                    2
                } else {
                    4
                }
            })
            .max()
            .unwrap_or(4)
    }

    pub fn plan(
        &self,
        warm_limit: Option<u64>,
        image_count: usize,
        shared_prefixes: bool,
    ) -> Result<HostResourcePlan> {
        ensure!(
            (2..=3).contains(&image_count),
            "expected two rank images and optional vision image"
        );
        ensure!(warm_limit != Some(0), "host cache limit must be positive");
        let available = self.usable_bytes();
        ensure!(
            available >= 2 * GIB,
            "insufficient host RAM for loader and cache, {available} bytes available"
        );
        let divisor = self.link_divisor();
        let ring_budget = (available / 16 / image_count as u64).min(512 * MIB / divisor);
        let chunk = if ring_budget >= 128 * MIB {
            16 * MIB
        } else if ring_budget >= 64 * MIB {
            8 * MIB
        } else {
            4 * MIB
        };
        let slots = (ring_budget / chunk).clamp(2, 32);
        let active = if slots >= 8 { slots - slots / 4 } else { slots };
        let readers = if self.cpus <= 2 { 1 } else { self.cpus.min(24) };
        let pinned_boot_bytes = chunk * slots * image_count as u64;
        let pool = available / 2 - pinned_boot_bytes;
        let swap_bytes_per_rank = (pool / 8).min(16 * GIB / divisor);
        let shared_prefix_bytes = if shared_prefixes {
            (pool / 16).min(2 * GIB)
        } else {
            0
        };
        let gdp_bytes = (pool / 8).min(16 * GIB);
        let blind_bytes = (pool / 64).clamp(192 * MIB, GIB).min(pool / 4);
        let vision_bytes = (pool / 64).min(256 * MIB);
        let radix_bytes = (pool / 64).min(128 * MIB);
        let pager = pool
            - 2 * swap_bytes_per_rank
            - shared_prefix_bytes
            - gdp_bytes
            - blind_bytes
            - vision_bytes
            - radix_bytes;
        let hot_bytes = (pager / 3).min(48 * GIB);
        let warm_bytes = (pager - hot_bytes).min(warm_limit.unwrap_or(128 * GIB));
        Ok(HostResourcePlan {
            readers_per_rank: readers.min(active as usize),
            slot_count: slots as usize,
            chunk_bytes: chunk as usize,
            pinned_boot_bytes,
            swap_bytes_per_rank,
            shared_prefix_bytes,
            gdp_bytes,
            blind_bytes,
            vision_bytes,
            radix_bytes,
            hot_bytes,
            warm_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HostResourcePlan {
    pub readers_per_rank: usize,
    pub slot_count: usize,
    pub chunk_bytes: usize,
    pub pinned_boot_bytes: u64,
    pub swap_bytes_per_rank: u64,
    pub shared_prefix_bytes: u64,
    pub hot_bytes: u64,
    pub warm_bytes: u64,
    gdp_bytes: u64,
    blind_bytes: u64,
    vision_bytes: u64,
    radix_bytes: u64,
}

impl HostResourcePlan {
    pub fn configure_readers(
        &mut self,
        inventory: &super::MachineInventory,
        filesystem: &str,
        cpus: usize,
        requested: Option<usize>,
    ) {
        self.configure_replica_readers(inventory, filesystem, cpus, requested, 1);
    }

    pub fn configure_replica_readers(
        &mut self,
        inventory: &super::MachineInventory,
        filesystem: &str,
        cpus: usize,
        requested: Option<usize>,
        pairs: usize,
    ) {
        let default = if filesystem == "tmpfs" {
            self.readers_per_rank.min(cpus.div_ceil(2))
        } else {
            self.readers_per_rank
        };
        let limit = inventory.readers_per_rank(usize::MAX) / pairs.max(1);
        self.readers_per_rank = requested
            .unwrap_or(default)
            .clamp(1, limit.max(1).min(self.slot_count));
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.pinned_boot_bytes
            + 2 * self.swap_bytes_per_rank
            + self.shared_prefix_bytes
            + self.hot_bytes
            + self.warm_bytes
            + self.gdp_bytes
            + self.blind_bytes
            + self.vision_bytes
            + self.radix_bytes
    }

    pub fn boot_options(&self, verify_payload_sha256: bool) -> BootOptions {
        BootOptions {
            slot_count: self.slot_count,
            chunk_bytes: self.chunk_bytes,
            verify_payload_sha256,
            ..BootOptions::default()
        }
    }

    pub fn configure_cache(&self, config: &mut UnifiedCacheConfig) {
        config.pager.max_hot_bytes = self.hot_bytes;
        config.pager.max_warm_bytes = self.warm_bytes;
        config.pager.max_cold_bytes = self
            .warm_bytes
            .saturating_mul(4)
            .min(config.ssd.max_bytes as u64);
        config.gdp_max_checkpoint_bytes = self.gdp_bytes as usize;
        config.blind_ram.max_bytes = self.blind_bytes as usize;
        config.vision.max_bytes = self.vision_bytes as usize;
        config.radix_max_checkpoint_bytes = self.radix_bytes as usize;
    }
}
