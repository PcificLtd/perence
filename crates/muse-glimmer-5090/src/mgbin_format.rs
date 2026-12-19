use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::model_config::MuseGlimmerConfig;

pub const MGBIN_MAGIC: [u8; 8] = *b"MGBIN001";
pub const DATA_ALIGN: usize = 2 * 1024 * 1024;
pub const TENSOR_ALIGN: usize = 256;
pub const L2_SLICE_ALIGN: usize = 512;
pub const DIRECT_BLOCK_SIZE: usize = 4096;
pub const NVFP4_GROUP_SIZE: usize = 16;
pub const FP8_BLOCK_SIZE: usize = 32;
pub const FP4_E2M1_MAX: f32 = 6.0;
pub const FP8_E4M3_MAX: f32 = 448.0;

pub const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

const FP8_E4M3_POS_TABLE: [f32; 127] = build_fp8_e4m3_pos_table();

const fn build_fp8_e4m3_pos_table() -> [f32; 127] {
    let mut table = [0.0f32; 127];
    let mut code = 0usize;
    while code < 127 {
        let exp = (code >> 3) & 0x0F;
        let mant = code & 0x07;
        table[code] = if exp == 0 {
            (mant as f32) / 512.0
        } else {
            let f32_exp = ((exp as i32 - 7 + 127) as u32) << 23;
            f32::from_bits(f32_exp) * (1.0 + (mant as f32) / 8.0)
        };
        code += 1;
    }
    table
}

#[inline]
pub fn e2m1_nibble_to_f32(nibble: u8) -> f32 {
    let mag = E2M1_MAGNITUDES[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

#[inline]
pub fn f32_to_e2m1_nibble(value: f32) -> u8 {
    if value.is_nan() || value == 0.0 {
        return 0;
    }
    let sign = if value.is_sign_negative() { 0x08u8 } else { 0u8 };
    let abs = value.abs();
    let code = if abs <= 0.25 {
        0u8
    } else if abs < 0.75 {
        1u8
    } else if abs <= 1.25 {
        2u8
    } else if abs < 1.75 {
        3u8
    } else if abs <= 2.5 {
        4u8
    } else if abs < 3.5 {
        5u8
    } else if abs <= 5.0 {
        6u8
    } else {
        7u8
    };
    if code == 0 { 0 } else { sign | code }
}

#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let payload = bits & 0x7F;
    if payload == 0x7F {
        return f32::NAN;
    }
    let mag = FP8_E4M3_POS_TABLE[payload as usize];
    if (bits & 0x80) != 0 { -mag } else { mag }
}

#[inline]
pub fn f32_to_fp8_e4m3(value: f32) -> u8 {
    if value.is_nan() {
        return 0x7F;
    }
    let sign = if value.is_sign_negative() { 0x80u8 } else { 0u8 };
    let abs = value.abs();
    if abs == 0.0 {
        return sign;
    }
    if abs >= FP8_E4M3_MAX {
        return sign | 0x7E;
    }
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if FP8_E4M3_POS_TABLE[mid] < abs {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        return sign;
    }
    let lower = lo - 1;
    let d_lo = abs - FP8_E4M3_POS_TABLE[lower];
    let d_hi = FP8_E4M3_POS_TABLE[lo] - abs;
    let best = if d_lo < d_hi {
        lower
    } else if d_hi < d_lo {
        lo
    } else if (lower & 1) == 0 {
        lower
    } else {
        lo
    };
    sign | (best as u8)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MgBinDType {
    Bf16,
    F32,
    U8,
    Fp8E4M3,
    Nvfp4Data,
    Nvfp4ScalesLinear,
    Nvfp4ScalesSwizzled,
    Mxfp8Data,
    Mxfp8ScalesE8m0,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MgBinEntry {
    pub name: String,
    pub dtype: MgBinDType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    pub tensor_scale: f32,
    #[serde(default)]
    pub input_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MgBinManifest {
    pub version: u32,
    pub include_dflash2: bool,
    pub include_vision: bool,
    pub data_offset: u64,
    pub data_len: u64,
    pub config: MuseGlimmerConfig,
    pub entries: Vec<MgBinEntry>,
}

pub struct MgBinReader {
    manifest: MgBinManifest,
    index: HashMap<String, usize>,
}

impl MgBinReader {
    pub fn open_manifest(path: impl AsRef<Path>) -> Result<Self> {
        let mut f = File::open(path.as_ref())
            .with_context(|| format!("open {}", path.as_ref().display()))?;
        let mut prefix = [0u8; 16];
        f.read_exact(&mut prefix)
            .context("read MGBIN001 header prefix")?;
        if prefix[0..8] != MGBIN_MAGIC {
            bail!("invalid .mgbin magic (expected MGBIN001)");
        }
        let header_len = u64::from_le_bytes(prefix[8..16].try_into().expect("8 bytes")) as usize;
        if header_len == 0 || header_len > DATA_ALIGN {
            bail!("invalid .mgbin header length {header_len}");
        }
        let mut json_buf = vec![0u8; header_len];
        f.read_exact(&mut json_buf)
            .context("read MGBIN001 JSON manifest")?;
        let manifest: MgBinManifest =
            serde_json::from_slice(&json_buf).context("parse MGBIN001 JSON manifest")?;
        let mut index = HashMap::with_capacity(manifest.entries.len());
        for (i, e) in manifest.entries.iter().enumerate() {
            index.insert(e.name.clone(), i);
        }
        Ok(Self { manifest, index })
    }

    pub fn manifest(&self) -> &MgBinManifest {
        &self.manifest
    }

    pub fn entry(&self, name: &str) -> Result<&MgBinEntry> {
        self.index
            .get(name)
            .map(|&i| &self.manifest.entries[i])
            .with_context(|| format!("missing tensor '{name}' in MGBIN001 manifest"))
    }
}
