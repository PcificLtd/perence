use std::collections::HashMap;
use std::fs::{File, OpenOptions};
#[cfg(not(unix))]
use std::io::{Seek, Write};
use std::path::Path;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use inkling2_core::QuantMode;

use crate::WeightsError;
use crate::checkpoint::{InklingCheckpoint, TensorSlot};
use crate::quant;

pub const MAGIC: [u8; 8] = *b"I2BIN001";
pub const DATA_ALIGN: usize = 2 * 1024 * 1024;
pub const TENSOR_ALIGN: usize = 256;
pub const DIRECT_BLOCK_SIZE: usize = 4096;
pub const DEFAULT_READERS: usize = 8;

const DIRECT_CHUNK_BYTES: usize = 4 * 1024 * 1024;

fn align_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

pub fn fnv1a64_update(mut state: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        state ^= u64::from(b);
        state = state.wrapping_mul(PRIME);
    }
    state
}

pub fn payload_checksum(data: &[u8]) -> u64 {
    fnv1a64_update(0xcbf2_9ce4_8422_2325, data)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum I2BinDType {
    Bf16,
    F32,
    Fp8E4M3,
    U8,
    Nvfp4Packed,
    Nvfp4ScalesSwizzled,
    Mxfp8Packed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SectionKind {
    Llm,
    Vision,
    DFlash2,
    DSpark,
}

impl SectionKind {
    pub const ALL: [Self; 4] = [Self::Llm, Self::Vision, Self::DFlash2, Self::DSpark];

    pub fn name(self) -> &'static str {
        match self {
            Self::Llm => "llm",
            Self::Vision => "vision",
            Self::DFlash2 => "dflash2",
            Self::DSpark => "dspark",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct I2BinTensorMeta {
    pub name: String,
    pub offset: u64,
    pub len: u64,
    pub shape: Vec<usize>,
    pub dtype: I2BinDType,
    pub tensor_scale: f32,
    pub section: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct I2BinSectionMeta {
    pub name: String,
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct I2BinHeader {
    pub version: u32,
    pub quant_mode: String,
    pub data_offset: u64,
    pub data_len: u64,
    pub checksum_fnv1a64: u64,
    pub sections: Vec<I2BinSectionMeta>,
    pub tensors: Vec<I2BinTensorMeta>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: I2BinDType,
    pub bytes: Vec<u8>,
    pub tensor_scale: f32,
    pub section: SectionKind,
}

impl PackEntry {
    pub fn new(
        name: impl Into<String>,
        shape: Vec<usize>,
        dtype: I2BinDType,
        bytes: Vec<u8>,
        tensor_scale: f32,
        section: SectionKind,
    ) -> Self {
        Self {
            name: name.into(),
            shape,
            dtype,
            bytes,
            tensor_scale,
            section,
        }
    }

    pub fn bf16(
        name: impl Into<String>,
        shape: Vec<usize>,
        bytes: Vec<u8>,
        section: SectionKind,
    ) -> Self {
        Self::new(name, shape, I2BinDType::Bf16, bytes, 1.0, section)
    }

    pub fn f32(
        name: impl Into<String>,
        shape: Vec<usize>,
        bytes: Vec<u8>,
        section: SectionKind,
    ) -> Self {
        Self::new(name, shape, I2BinDType::F32, bytes, 1.0, section)
    }

    pub fn swizzled_scales(
        name: impl Into<String>,
        raw_scales: &[u8],
        rows: usize,
        scale_cols: usize,
        section: SectionKind,
    ) -> Result<Self, WeightsError> {
        let bytes = quant::swizzle_nvfp4_scales_128x4(raw_scales, rows, scale_cols)?;
        Ok(Self::new(
            name,
            vec![rows, scale_cols],
            I2BinDType::Nvfp4ScalesSwizzled,
            bytes,
            1.0,
            section,
        ))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FusedNvfp4 {
    pub packed: Vec<u8>,
    pub scales_swizzled: Vec<u8>,
    pub globals: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

pub fn fuse_nvfp4_components(
    components: &[(&[u8], &[u8], usize, f32)],
    cols: usize,
) -> Result<FusedNvfp4, WeightsError> {
    if cols == 0 || !cols.is_multiple_of(quant::NVFP4_GROUP_SIZE) {
        return Err(WeightsError::InvalidQuantLayout(format!(
            "fused NVFP4 cols ({cols}) must be a positive multiple of {}",
            quant::NVFP4_GROUP_SIZE
        )));
    }
    let mut packed = Vec::new();
    let mut raw_scales = Vec::new();
    let mut globals = Vec::with_capacity(components.len());
    let mut rows = 0usize;
    for &(part_packed, part_scales, part_rows, global) in components {
        if part_packed.len() != part_rows * cols / 2
            || part_scales.len() != part_rows * cols / quant::NVFP4_GROUP_SIZE
        {
            return Err(WeightsError::ShapeMismatch(format!(
                "NVFP4 component with {part_rows} rows does not match cols ({cols})"
            )));
        }
        packed.extend_from_slice(part_packed);
        raw_scales.extend_from_slice(part_scales);
        globals.push(global);
        rows += part_rows;
    }
    let scales_swizzled =
        quant::swizzle_nvfp4_scales_128x4(&raw_scales, rows, cols / quant::NVFP4_GROUP_SIZE)?;
    Ok(FusedNvfp4 {
        packed,
        scales_swizzled,
        globals,
        rows,
        cols,
    })
}

pub fn fuse_bf16_components(
    name: impl Into<String>,
    components: &[&[u8]],
    cols: usize,
    section: SectionKind,
) -> Result<PackEntry, WeightsError> {
    let bytes_per_row = cols.checked_mul(2).ok_or_else(|| {
        WeightsError::ShapeMismatch("BF16 fused row size overflow".to_string())
    })?;
    if bytes_per_row == 0 {
        return Err(WeightsError::ShapeMismatch(
            "BF16 fused cols must be positive".to_string(),
        ));
    }
    let mut bytes = Vec::new();
    let mut rows = 0usize;
    for part in components {
        if part.is_empty() || part.len() % bytes_per_row != 0 {
            return Err(WeightsError::ShapeMismatch(format!(
                "BF16 component length {} is not a whole number of {cols}-column rows",
                part.len()
            )));
        }
        rows += part.len() / bytes_per_row;
        bytes.extend_from_slice(part);
    }
    Ok(PackEntry::bf16(name, vec![rows, cols], bytes, section))
}

pub fn pack_to_i2bin(
    path: &Path,
    quant_mode: QuantMode,
    entries: Vec<PackEntry>,
) -> Result<u64, WeightsError> {
    let mut ordered: Vec<PackEntry> = Vec::with_capacity(entries.len());
    for kind in SectionKind::ALL {
        for entry in entries.iter().filter(|e| e.section == kind) {
            ordered.push(entry.clone());
        }
    }

    let mut metas: Vec<I2BinTensorMeta> = Vec::with_capacity(ordered.len());
    let mut cursor = 0usize;
    for entry in &ordered {
        let offset = align_up(cursor, TENSOR_ALIGN);
        metas.push(I2BinTensorMeta {
            name: entry.name.clone(),
            offset: offset as u64,
            len: entry.bytes.len() as u64,
            shape: entry.shape.clone(),
            dtype: entry.dtype,
            tensor_scale: entry.tensor_scale,
            section: entry.section.name().to_string(),
        });
        cursor = offset + entry.bytes.len();
    }
    let data_len = align_up(cursor, DIRECT_BLOCK_SIZE);

    let mut sections: Vec<I2BinSectionMeta> = Vec::new();
    for kind in SectionKind::ALL {
        let in_section: Vec<&I2BinTensorMeta> =
            metas.iter().filter(|m| m.section == kind.name()).collect();
        if in_section.is_empty() {
            continue;
        }
        let start = in_section.first().map(|m| m.offset).unwrap_or(0);
        let end = in_section.last().map(|m| m.offset + m.len).unwrap_or(start);
        sections.push(I2BinSectionMeta {
            name: kind.name().to_string(),
            offset: start,
            len: end - start,
        });
    }

    let mut checksum = 0xcbf2_9ce4_8422_2325u64;
    let mut pos = 0usize;
    for (meta, entry) in metas.iter().zip(&ordered) {
        let gap = meta.offset as usize - pos;
        if gap > 0 {
            checksum = fnv1a64_update(checksum, &vec![0u8; gap]);
        }
        checksum = fnv1a64_update(checksum, &entry.bytes);
        pos = meta.offset as usize + entry.bytes.len();
    }
    if data_len > pos {
        checksum = fnv1a64_update(checksum, &vec![0u8; data_len - pos]);
    }

    let header = I2BinHeader {
        version: 1,
        quant_mode: quant_mode.label().to_string(),
        data_offset: DATA_ALIGN as u64,
        data_len: data_len as u64,
        checksum_fnv1a64: checksum,
        sections,
        tensors: metas,
    };
    let header_json = serde_json::to_vec(&header)?;
    let header_region = 16 + header_json.len();
    if header_region > DATA_ALIGN {
        return Err(WeightsError::InvalidFlatImage(format!(
            "serialized header ({header_region} bytes) exceeds the 2 MiB payload boundary"
        )));
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut tmp_name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("weights.i2bin"));
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => std::path::PathBuf::from(tmp_name),
    };

    let total_len = (DATA_ALIGN + data_len) as u64;
    let write_result = (|| -> Result<(), WeightsError> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        file.set_len(total_len)?;
        write_at(&file, &MAGIC, 0)?;
        write_at(&file, &(header_json.len() as u64).to_le_bytes(), 8)?;
        write_at(&file, &header_json, 16)?;
        for (meta, entry) in header.tensors.iter().zip(&ordered) {
            write_at(&file, &entry.bytes, DATA_ALIGN as u64 + meta.offset)?;
        }
        file.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(total_len)
}

#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8], offset: u64) -> Result<(), WeightsError> {
    Ok(file.write_all_at(bytes, offset)?)
}

#[cfg(not(unix))]
fn write_at(file: &mut File, bytes: &[u8], offset: u64) -> Result<(), WeightsError> {
    use std::io::SeekFrom;
    file.seek(SeekFrom::Start(offset))?;
    Ok(file.write_all(bytes)?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackOptions {
    pub include_vision: bool,
    pub include_dflash2: bool,
    pub include_dspark: bool,
    pub fuse_qkv_rel_gate: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            include_vision: true,
            include_dflash2: true,
            include_dspark: true,
            fuse_qkv_rel_gate: true,
        }
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn pack_from_checkpoint(
    checkpoint: &InklingCheckpoint,
    path: &Path,
    options: PackOptions,
) -> Result<u64, WeightsError> {
    let mode = checkpoint.quant_mode();
    let mut entries: Vec<PackEntry> = Vec::new();

    let push_single = |entries: &mut Vec<PackEntry>,
                       slot: TensorSlot,
                       section: SectionKind|
     -> Result<(), WeightsError> {
        let dtype = match slot.physical_dtype(mode) {
            "F32" => I2BinDType::F32,
            _ => I2BinDType::Bf16,
        };
        let stored_shape = slot.source_shapes(mode)[0].2.clone();
        entries.push(PackEntry::new(
            slot.primary_name(mode),
            stored_shape,
            dtype,
            checkpoint.slot_bytes(slot)?.to_vec(),
            1.0,
            section,
        ));
        Ok(())
    };

    let dense_slots = |layer: usize| {
        [
            TensorSlot::QProj { layer },
            TensorSlot::KProj { layer },
            TensorSlot::VProj { layer },
            TensorSlot::RelProj { layer },
            TensorSlot::GateAttn { layer },
        ]
    };

    for slot in TensorSlot::llm_slots(mode) {
        match slot {
            TensorSlot::QProj { layer } if options.fuse_qkv_rel_gate => {
                let stem =
                    format!("model.llm.layers.{layer}.attn.qkv_rel_gate_fused");
                let parts = dense_slots(layer);
                if mode.is_spark_full_nvfp4() {
                    let mut components: Vec<(Vec<u8>, Vec<u8>, usize, f32)> = Vec::new();
                    for part in parts {
                        let logical = part.logical_shape(mode);
                        let globals = checkpoint.slot_global_scales(part)?;
                        components.push((
                            checkpoint.slot_bytes(part)?.to_vec(),
                            checkpoint.slot_source_bytes(part, 1)?.to_vec(),
                            logical[0],
                            globals.first().copied().unwrap_or(1.0),
                        ));
                    }
                    let refs: Vec<(&[u8], &[u8], usize, f32)> = components
                        .iter()
                        .map(|(p, s, r, g)| (p.as_slice(), s.as_slice(), *r, *g))
                        .collect();
                    let fused = fuse_nvfp4_components(&refs, 2304)?;
                    entries.push(PackEntry::new(
                        format!("{stem}.weight"),
                        vec![fused.rows, fused.cols],
                        I2BinDType::Nvfp4Packed,
                        fused.packed,
                        0.0,
                        SectionKind::Llm,
                    ));
                    entries.push(PackEntry::new(
                        format!("{stem}.weight_scale"),
                        vec![fused.rows, fused.cols / 16],
                        I2BinDType::Nvfp4ScalesSwizzled,
                        fused.scales_swizzled,
                        1.0,
                        SectionKind::Llm,
                    ));
                    entries.push(PackEntry::f32(
                        format!("{stem}.weight_globals"),
                        vec![fused.globals.len()],
                        f32_bytes(&fused.globals),
                        SectionKind::Llm,
                    ));
                } else {
                    let refs: Vec<Vec<u8>> = parts
                        .iter()
                        .map(|&part| checkpoint.slot_bytes(part).map(|b| b.to_vec()))
                        .collect::<Result<Vec<_>, _>>()?;
                    let ref_slices: Vec<&[u8]> =
                        refs.iter().map(|v| v.as_slice()).collect();
                    entries.push(fuse_bf16_components(
                        format!("{stem}.weight"),
                        &ref_slices,
                        2304,
                        SectionKind::Llm,
                    )?);
                }
            }
            TensorSlot::KProj { .. }
            | TensorSlot::VProj { .. }
            | TensorSlot::RelProj { .. }
            | TensorSlot::GateAttn { .. }
                if options.fuse_qkv_rel_gate => {}
            TensorSlot::ExpertsW13 { .. } | TensorSlot::ExpertsW2 { .. } => {
                let logical = slot.logical_shape(mode);
                let scales_name = slot.source_names(mode)[1].clone();
                if slot.quant_dtype(mode) == inkling2_core::WeightQuantDtype::MXFP8 {
                    entries.push(PackEntry::new(
                        slot.primary_name(mode),
                        logical.clone(),
                        I2BinDType::Mxfp8Packed,
                        checkpoint.slot_bytes(slot)?.to_vec(),
                        1.0,
                        SectionKind::Llm,
                    ));
                    entries.push(PackEntry::new(
                        scales_name,
                        slot.source_shapes(mode)[1].2.clone(),
                        I2BinDType::U8,
                        checkpoint.slot_source_bytes(slot, 1)?.to_vec(),
                        1.0,
                        SectionKind::Llm,
                    ));
                } else {
                    let globals = checkpoint.slot_global_scales(slot)?;
                    let raw_scales = checkpoint.slot_source_bytes(slot, 1)?;
                    let flat_rows = logical[0] * logical[1];
                    entries.push(PackEntry::new(
                        slot.primary_name(mode),
                        logical.clone(),
                        I2BinDType::Nvfp4Packed,
                        checkpoint.slot_bytes(slot)?.to_vec(),
                        0.0,
                        SectionKind::Llm,
                    ));
                    entries.push(PackEntry::swizzled_scales(
                        scales_name,
                        raw_scales,
                        flat_rows,
                        logical[2] / 16,
                        SectionKind::Llm,
                    )?);
                    entries.push(PackEntry::f32(
                        format!("{}.globals", slot.primary_name(mode)),
                        vec![globals.len()],
                        f32_bytes(&globals),
                        SectionKind::Llm,
                    ));
                }
            }
            TensorSlot::LmHeadNvfp4 => {
                let logical = slot.logical_shape(mode);
                let globals = checkpoint.slot_global_scales(slot)?;
                entries.push(PackEntry::new(
                    slot.primary_name(mode),
                    logical.clone(),
                    I2BinDType::Nvfp4Packed,
                    checkpoint.slot_bytes(slot)?.to_vec(),
                    globals.first().copied().unwrap_or(1.0),
                    SectionKind::Llm,
                ));
                entries.push(PackEntry::swizzled_scales(
                    slot.source_names(mode)[1].clone(),
                    checkpoint.slot_source_bytes(slot, 1)?,
                    logical[0],
                    logical[1] / 16,
                    SectionKind::Llm,
                )?);
            }
            TensorSlot::QProj { .. }
            | TensorSlot::KProj { .. }
            | TensorSlot::VProj { .. }
            | TensorSlot::RelProj { .. }
            | TensorSlot::GateAttn { .. }
            | TensorSlot::OProj { .. } => {
                if mode.is_spark_full_nvfp4() {
                    let logical = slot.logical_shape(mode);
                    let globals = checkpoint.slot_global_scales(slot)?;
                    entries.push(PackEntry::new(
                        slot.primary_name(mode),
                        logical.clone(),
                        I2BinDType::Nvfp4Packed,
                        checkpoint.slot_bytes(slot)?.to_vec(),
                        globals.first().copied().unwrap_or(1.0),
                        SectionKind::Llm,
                    ));
                    entries.push(PackEntry::swizzled_scales(
                        slot.source_names(mode)[1].clone(),
                        checkpoint.slot_source_bytes(slot, 1)?,
                        logical[0],
                        logical[1] / 16,
                        SectionKind::Llm,
                    )?);
                } else {
                    push_single(&mut entries, slot, SectionKind::Llm)?;
                }
            }
            TensorSlot::UnembedBf16 => {
                let keep = inkling2_core::UNPADDED_VOCAB_SIZE * inkling2_core::HIDDEN_SIZE * 2;
                let bytes = checkpoint.slot_bytes(slot)?;
                entries.push(PackEntry::bf16(
                    slot.primary_name(mode),
                    slot.logical_shape(mode),
                    bytes[..keep.min(bytes.len())].to_vec(),
                    SectionKind::Llm,
                ));
            }
            _ => push_single(&mut entries, slot, SectionKind::Llm)?,
        }
    }

    if options.include_vision && checkpoint.has_vision() {
        for slot in TensorSlot::vision_slots() {
            push_single(&mut entries, slot, SectionKind::Vision)?;
        }
    }
    if options.include_dspark && checkpoint.has_dspark() {
        for slot in TensorSlot::dspark_slots() {
            push_single(&mut entries, slot, SectionKind::DSpark)?;
        }
    }
    if options.include_dflash2 && checkpoint.has_dflash2() {
        for slot in TensorSlot::dflash2_slots() {
            push_single(&mut entries, slot, SectionKind::DFlash2)?;
        }
    }

    pack_to_i2bin(path, mode, entries)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct I2BinOpenOptions {
    pub readers: usize,
    pub use_o_direct: bool,
    pub verify_checksum: bool,
}

impl Default for I2BinOpenOptions {
    fn default() -> Self {
        Self {
            readers: DEFAULT_READERS,
            use_o_direct: true,
            verify_checksum: true,
        }
    }
}

#[derive(Debug)]
enum Backing {
    Owned(qwen4_weights::AlignedHugeBuffer),
    Mmap(Mmap),
}

#[derive(Debug)]
pub struct I2BinReader {
    header: I2BinHeader,
    index: HashMap<String, usize>,
    backing: Backing,
    data_offset_in_backing: usize,
}

impl I2BinReader {
    pub fn open(path: &Path) -> Result<Self, WeightsError> {
        Self::open_with_options(path, I2BinOpenOptions::default())
    }

    pub fn open_with_options(
        path: &Path,
        options: I2BinOpenOptions,
    ) -> Result<Self, WeightsError> {
        let (header, file_len) = read_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;
        if data_offset + data_len > file_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "file length {file_len} is smaller than header data end {}",
                data_offset + data_len
            )));
        }

        let mut backing = qwen4_weights::AlignedHugeBuffer::new_zeroed(data_len)
            .map_err(WeightsError::from)?;
        let file = open_readable(path, options.use_o_direct)?;
        let readers = options.readers.clamp(1, 32);
        if data_len > 0 {
            let stride = align_up(data_len.div_ceil(readers), DATA_ALIGN)
                .min(data_len)
                .max(1);
            let base_addr = backing.as_mut_ptr() as usize;
            let read_err = std::sync::Mutex::new(None::<WeightsError>);
            std::thread::scope(|scope| {
                for t in 0..readers {
                    let start = t * stride;
                    if start >= data_len {
                        break;
                    }
                    let end = (start + stride).min(data_len);
                    let file_ref = &file;
                    let err_ref = &read_err;
                    scope.spawn(move || {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (base_addr + start) as *mut u8,
                                end - start,
                            )
                        };
                        let mut pos = 0usize;
                        while pos < dst.len() {
                            let step = (dst.len() - pos).min(DIRECT_CHUNK_BYTES);
                            if let Err(e) = read_exact_at(
                                file_ref,
                                &mut dst[pos..pos + step],
                                (data_offset + start + pos) as u64,
                            ) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            pos += step;
                        }
                    });
                }
            });
            if let Some(e) = read_err.into_inner().unwrap() {
                return Err(e);
            }
        }

        if options.verify_checksum {
            let actual = payload_checksum(&backing.as_slice()[..data_len]);
            if actual != header.checksum_fnv1a64 {
                return Err(WeightsError::InvalidFlatImage(format!(
                    "checksum mismatch: expected {:#018x}, got {actual:#018x}",
                    header.checksum_fnv1a64
                )));
            }
        }
        Self::from_parts(header, Backing::Owned(backing), 0)
    }

    pub fn open_mmap(path: &Path) -> Result<Self, WeightsError> {
        Self::open_mmap_populated(path, 0)
    }

    pub fn open_mmap_populated(path: &Path, threads: usize) -> Result<Self, WeightsError> {
        let (header, file_len) = read_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;
        if data_offset + data_len > file_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "file length {file_len} is smaller than header data end {}",
                data_offset + data_len
            )));
        }
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        #[cfg(target_os = "linux")]
        {
            let ptr = unsafe { mmap.as_ptr().add(data_offset) } as *mut libc::c_void;
            unsafe {
                let _ = libc::madvise(ptr, data_len, libc::MADV_HUGEPAGE);
            }
        }

        let actual = payload_checksum(&mmap[data_offset..data_offset + data_len]);
        if actual != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {actual:#018x}",
                header.checksum_fnv1a64
            )));
        }

        if threads > 0 && data_len > 0 {
            let workers = threads.clamp(1, 32);
            let slice = &mmap[data_offset..data_offset + data_len];
            let chunk = slice.len().div_ceil(workers);
            let sink = std::sync::atomic::AtomicU64::new(0);
            std::thread::scope(|scope| {
                for t in 0..workers {
                    let start = t * chunk;
                    if start >= slice.len() {
                        break;
                    }
                    let end = (start + chunk).min(slice.len());
                    let part = &slice[start..end];
                    let sink_ref = &sink;
                    scope.spawn(move || {
                        let mut acc = 0u64;
                        let mut i = 0usize;
                        while i < part.len() {
                            acc = acc.wrapping_add(u64::from(part[i]));
                            i += 4096;
                        }
                        sink_ref.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                    });
                }
            });
            std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
        }

        Self::from_parts(header, Backing::Mmap(mmap), data_offset)
    }

    fn from_parts(
        header: I2BinHeader,
        backing: Backing,
        data_offset_in_backing: usize,
    ) -> Result<Self, WeightsError> {
        let mut index = HashMap::with_capacity(header.tensors.len());
        for (i, meta) in header.tensors.iter().enumerate() {
            let end = meta.offset.checked_add(meta.len).ok_or_else(|| {
                WeightsError::InvalidFlatImage(format!(
                    "tensor `{}` offset overflow",
                    meta.name
                ))
            })?;
            if end > header.data_len {
                return Err(WeightsError::InvalidFlatImage(format!(
                    "tensor `{}` ends past the payload ({} > {})",
                    meta.name, end, header.data_len
                )));
            }
            if index.insert(meta.name.clone(), i).is_some() {
                return Err(WeightsError::InvalidFlatImage(format!(
                    "duplicate tensor `{}` in manifest",
                    meta.name
                )));
            }
        }
        Ok(Self {
            header,
            index,
            backing,
            data_offset_in_backing,
        })
    }

    pub fn header(&self) -> &I2BinHeader {
        &self.header
    }

    pub fn quant_mode(&self) -> Result<QuantMode, WeightsError> {
        match self.header.quant_mode.as_str() {
            "strict" => Ok(QuantMode::Strict),
            "spark_full_nvfp4" => Ok(QuantMode::SparkFullNvfp4),
            other => Err(WeightsError::InvalidFlatImage(format!(
                "unknown quant_mode `{other}`"
            ))),
        }
    }

    pub fn tensor_count(&self) -> usize {
        self.header.tensors.len()
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&I2BinTensorMeta> {
        self.index.get(name).map(|&i| &self.header.tensors[i])
    }

    pub fn section_meta(&self, section: SectionKind) -> Option<&I2BinSectionMeta> {
        self.header
            .sections
            .iter()
            .find(|s| s.name == section.name())
    }

    pub fn data_ptr(&self) -> *const u8 {
        let base = match &self.backing {
            Backing::Owned(b) => b.as_ptr(),
            Backing::Mmap(m) => m.as_ptr(),
        };
        unsafe { base.add(self.data_offset_in_backing) }
    }

    pub fn data_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.data_ptr(), self.header.data_len as usize) }
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightsError> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))?;
        let ptr = unsafe { self.data_ptr().add(meta.offset as usize) };
        Ok(unsafe { std::slice::from_raw_parts(ptr, meta.len as usize) })
    }

    pub fn verify_checksum(&self) -> Result<(), WeightsError> {
        let actual = payload_checksum(self.data_slice());
        if actual != self.header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {actual:#018x}",
                self.header.checksum_fnv1a64
            )));
        }
        Ok(())
    }
}

fn read_header(path: &Path) -> Result<(I2BinHeader, usize), WeightsError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len() as usize;
    if file_len < 16 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "image {file_len} bytes is smaller than the 16-byte prefix"
        )));
    }
    let mut prefix = [0u8; 16];
    read_exact_at(&file, &mut prefix, 0)?;
    if prefix[..8] != MAGIC {
        return Err(WeightsError::InvalidFlatImage(format!(
            "bad magic {:?}, expected I2BIN001",
            String::from_utf8_lossy(&prefix[..8])
        )));
    }
    let header_len = u64::from_le_bytes(prefix[8..16].try_into().unwrap()) as usize;
    if 16 + header_len > DATA_ALIGN || 16 + header_len > file_len {
        return Err(WeightsError::InvalidFlatImage(format!(
            "header length {header_len} out of bounds"
        )));
    }
    let mut json = vec![0u8; header_len];
    read_exact_at(&file, &mut json, 16)?;
    let header: I2BinHeader = serde_json::from_slice(&json)?;
    if header.data_offset != DATA_ALIGN as u64 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "data_offset {} is not the 2 MiB payload boundary",
            header.data_offset
        )));
    }
    for section in &header.sections {
        if SectionKind::from_name(&section.name).is_none() {
            return Err(WeightsError::InvalidFlatImage(format!(
                "unknown section `{}`",
                section.name
            )));
        }
    }
    Ok((header, file_len))
}

fn open_readable(path: &Path, use_o_direct: bool) -> Result<File, WeightsError> {
    #[cfg(target_os = "linux")]
    if use_o_direct {
        use std::os::unix::fs::OpenOptionsExt;
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => return Ok(file),
            Err(_) => return Ok(File::open(path)?),
        }
    }
    let _ = use_o_direct;
    Ok(File::open(path)?)
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> Result<(), WeightsError> {
    Ok(file.read_exact_at(buf, offset)?)
}

#[cfg(not(unix))]
fn read_exact_at(file: &mut File, buf: &mut [u8], offset: u64) -> Result<(), WeightsError> {
    use std::io::SeekFrom;
    file.seek(SeekFrom::Start(offset))?;
    Ok(std::io::Read::read_exact(file, buf)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_path(tag: &str) -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "i2w_flat_{tag}_{}_{}.i2bin",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn sample_entries() -> Vec<PackEntry> {
        let bf16_bytes: Vec<u8> = (0..64u32).map(|i| (i * 7 % 253) as u8).collect();
        let mut entries = vec![
            PackEntry::bf16(
                "model.llm.embed.weight",
                vec![4, 16],
                bf16_bytes.clone(),
                SectionKind::Llm,
            ),
            PackEntry::f32(
                "globals",
                vec![2],
                f32_bytes(&[0.25, 0.5]),
                SectionKind::Llm,
            ),
            PackEntry::bf16(
                "model.visual.proj_out.weight",
                vec![2, 8],
                vec![9u8; 32],
                SectionKind::Vision,
            ),
        ];
        entries.push(PackEntry::new(
            "q.weight",
            vec![2, 32],
            I2BinDType::Nvfp4Packed,
            vec![0x21u8; 32],
            0.5,
            SectionKind::Llm,
        ));
        entries.push(
            PackEntry::swizzled_scales("q.weight_scale", &[0x38, 0x40, 0x38, 0x40], 2, 2, SectionKind::Llm)
                .unwrap(),
        );
        entries
    }

    #[test]
    fn pack_open_roundtrip_is_bit_exact() {
        let path = unique_temp_path("roundtrip");
        let entries = sample_entries();
        let total = pack_to_i2bin(&path, QuantMode::Strict, entries.clone()).unwrap();

        let reader = I2BinReader::open(&path).unwrap();
        assert_eq!(total, DATA_ALIGN as u64 + reader.header().data_len);
        assert_eq!(reader.quant_mode().unwrap(), QuantMode::Strict);
        assert_eq!(reader.tensor_count(), 5);
        for entry in &entries {
            assert_eq!(
                reader.tensor_bytes(&entry.name).unwrap(),
                entry.bytes.as_slice(),
                "{}",
                entry.name
            );
            let meta = reader.tensor_meta(&entry.name).unwrap();
            assert_eq!(meta.offset % TENSOR_ALIGN as u64, 0, "{}", entry.name);
            assert_eq!(meta.shape, entry.shape);
        }
        assert_eq!(reader.tensor_meta("q.weight").unwrap().dtype, I2BinDType::Nvfp4Packed);
        assert_eq!(reader.tensor_meta("q.weight").unwrap().tensor_scale, 0.5);
        assert_eq!(
            reader.tensor_meta("q.weight_scale").unwrap().dtype,
            I2BinDType::Nvfp4ScalesSwizzled
        );
        let raw = quant::unswizzle_nvfp4_scales_128x4(
            reader.tensor_bytes("q.weight_scale").unwrap(),
            2,
            2,
        )
        .unwrap();
        assert_eq!(raw, vec![0x38, 0x40, 0x38, 0x40]);
        assert!(reader.section_meta(SectionKind::Llm).is_some());
        assert!(reader.section_meta(SectionKind::Vision).is_some());
        assert!(reader.verify_checksum().is_ok());
        assert_eq!((reader.data_ptr() as usize) % 4096, 0);

        let mmap_reader = I2BinReader::open_mmap_populated(&path, 2).unwrap();
        for entry in &entries {
            assert_eq!(mmap_reader.tensor_bytes(&entry.name).unwrap(), entry.bytes.as_slice());
        }

        let mut bytes = std::fs::read(&path).unwrap();
        bytes[DATA_ALIGN + 4] ^= 0xFF;
        let bad_path = unique_temp_path("tampered");
        std::fs::write(&bad_path, &bytes).unwrap();
        assert!(I2BinReader::open(&bad_path).is_err());
        assert!(I2BinReader::open_mmap(&bad_path).is_err());
        let lax = I2BinReader::open_with_options(
            &bad_path,
            I2BinOpenOptions {
                readers: 2,
                use_o_direct: false,
                verify_checksum: false,
            },
        )
        .unwrap();
        assert!(lax.verify_checksum().is_err());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn fuse_helpers_stack_rows_and_preserve_globals() {
        let a = vec![1u8, 2, 3, 4];
        let b = vec![5u8, 6, 7, 8];
        let fused = fuse_bf16_components("fused.weight", &[&a, &b], 2, SectionKind::Llm).unwrap();
        assert_eq!(fused.shape, vec![2, 2]);
        assert_eq!(fused.bytes, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(fuse_bf16_components("x", &[&[1u8, 2, 3]], 2, SectionKind::Llm).is_err());

        let p1 = vec![0x11u8; 8];
        let p2 = vec![0x22u8; 8];
        let s1 = vec![0x38u8; 1];
        let s2 = vec![0x40u8; 1];
        let fused4 = fuse_nvfp4_components(&[(&p1, &s1, 1, 0.5), (&p2, &s2, 1, 2.0)], 16).unwrap();
        assert_eq!(fused4.rows, 2);
        assert_eq!(fused4.cols, 16);
        assert_eq!(fused4.globals, vec![0.5, 2.0]);
        assert_eq!(fused4.packed.len(), 16);
        assert_eq!(fused4.scales_swizzled.len(), 512);
        let raw = quant::unswizzle_nvfp4_scales_128x4(&fused4.scales_swizzled, 2, 1).unwrap();
        assert_eq!(raw, vec![0x38, 0x40]);
        assert!(fuse_nvfp4_components(&[(&p1, &s1, 2, 0.5)], 16).is_err());
    }

    #[test]
    fn empty_pack_and_bad_magic_are_handled() {
        let path = unique_temp_path("empty");
        pack_to_i2bin(&path, QuantMode::SparkFullNvfp4, Vec::new()).unwrap();
        let reader = I2BinReader::open(&path).unwrap();
        assert_eq!(reader.tensor_count(), 0);
        assert_eq!(reader.quant_mode().unwrap(), QuantMode::SparkFullNvfp4);
        assert!(reader.tensor_bytes("nope").is_err());

        let junk = unique_temp_path("junk");
        std::fs::write(&junk, b"NOTI2BIN........").unwrap();
        assert!(I2BinReader::open(&junk).is_err());
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&junk);
    }
}
