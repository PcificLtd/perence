use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

use half::bf16;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use tracing::info;

use nemochonk_core::{FfnType, LmHeadQuant, MixerType, NemoChonkConfig};

use crate::WeightsError;
use crate::quant::{
    self, Nvfp4Matrix, convert_mxfp4_to_nvfp4, quantize_bf16_bytes_to_fp8_block32,
    quantize_bf16_bytes_to_nvfp4, swizzle_nvfp4_scales_128x4, transpose_w2_nvfp4_col_major,
};
use crate::safetensors::SafetensorsCheckpoint;

pub const MAGIC: [u8; 8] = *b"NCBIN001";
pub const DATA_ALIGN: usize = 2 * 1024 * 1024;
pub const TENSOR_ALIGN: usize = 256;
pub const DIRECT_BLOCK_SIZE: usize = 4096;
pub const DEFAULT_READERS: usize = 8;

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NcBinDType {
    Bf16,
    F32,
    U8,
    Fp8E4M3,
    Nvfp4Data,
    Nvfp4ScalesLinear,
    Nvfp4ScalesSwizzled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NcBinEntry {
    pub name: String,
    pub dtype: NcBinDType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    pub tensor_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NcBinManifest {
    pub version: u32,
    pub lm_head_quant: LmHeadQuant,
    pub include_mtp: bool,
    #[serde(default)]
    pub w2_col_major: bool,
    pub data_offset: u64,
    pub data_len: u64,
    pub config: NemoChonkConfig,
    pub entries: Vec<NcBinEntry>,
}

#[derive(Debug, Clone, Copy)]
pub struct PackNcBinOptions {
    pub lm_head_quant: LmHeadQuant,
    pub include_mtp: bool,
    pub pretranspose_w2: bool,
}

pub struct NcBinBuilder {
    file: File,
    cursor: u64,
    entries: Vec<NcBinEntry>,
}

impl NcBinBuilder {
    pub fn create(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)?;
        file.seek(SeekFrom::Start(DATA_ALIGN as u64))?;
        Ok(Self {
            file,
            cursor: 0,
            entries: Vec::new(),
        })
    }

    pub fn push_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: NcBinDType,
        shape: Vec<usize>,
        bytes: &[u8],
        tensor_scale: f32,
    ) -> Result<(), WeightsError> {
        let aligned = align_up(self.cursor as usize, TENSOR_ALIGN) as u64;
        if aligned > self.cursor {
            let pad = vec![0u8; (aligned - self.cursor) as usize];
            self.file.write_all(&pad)?;
            self.cursor = aligned;
        }
        let offset = self.cursor;
        self.file.write_all(bytes)?;
        self.cursor += bytes.len() as u64;
        self.entries.push(NcBinEntry {
            name: name.into(),
            dtype,
            shape,
            offset,
            nbytes: bytes.len() as u64,
            tensor_scale,
        });
        Ok(())
    }

    pub fn push_nvfp4_dense(&mut self, prefix: &str, mat: &Nvfp4Matrix) -> Result<(), WeightsError> {
        let k_blocks = mat.cols / quant::NVFP4_GROUP_SIZE;
        self.push_tensor(
            format!("{prefix}.u8"),
            NcBinDType::Nvfp4Data,
            vec![mat.rows, mat.cols / 2],
            &mat.data,
            mat.tensor_scale,
        )?;
        self.push_tensor(
            format!("{prefix}.sc"),
            NcBinDType::Nvfp4ScalesLinear,
            vec![mat.rows, k_blocks],
            &mat.scales,
            mat.tensor_scale,
        )?;
        let swz = swizzle_nvfp4_scales_128x4(&mat.scales, mat.rows, k_blocks);
        self.push_tensor(
            format!("{prefix}.sc_swz"),
            NcBinDType::Nvfp4ScalesSwizzled,
            vec![swz.len()],
            &swz,
            mat.tensor_scale,
        )?;
        Ok(())
    }

    pub fn finish(
        self,
        config: NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        include_mtp: bool,
    ) -> Result<NcBinManifest, WeightsError> {
        self.finish_with_layout(config, lm_head_quant, include_mtp, false)
    }

    pub fn finish_with_layout(
        mut self,
        config: NemoChonkConfig,
        lm_head_quant: LmHeadQuant,
        include_mtp: bool,
        w2_col_major: bool,
    ) -> Result<NcBinManifest, WeightsError> {
        let padded_len = align_up(self.cursor as usize, DIRECT_BLOCK_SIZE) as u64;
        if padded_len > self.cursor {
            let pad = vec![0u8; (padded_len - self.cursor) as usize];
            self.file.write_all(&pad)?;
            self.cursor = padded_len;
        }
        let manifest = NcBinManifest {
            version: 1,
            lm_head_quant,
            include_mtp,
            w2_col_major,
            data_offset: DATA_ALIGN as u64,
            data_len: self.cursor,
            config,
            entries: self.entries,
        };
        let header_json = serde_json::to_vec(&manifest)?;
        if 16 + header_json.len() > DATA_ALIGN {
            return Err(WeightsError::CorruptImage(format!(
                "manifest JSON {} B exceeds 2 MiB header region",
                header_json.len()
            )));
        }
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&MAGIC)?;
        self.file
            .write_all(&(header_json.len() as u64).to_le_bytes())?;
        self.file.write_all(&header_json)?;
        let rem = DATA_ALIGN - 16 - header_json.len();
        if rem > 0 {
            let zeros = vec![0u8; rem.min(65536)];
            let mut left = rem;
            while left > 0 {
                let n = left.min(zeros.len());
                self.file.write_all(&zeros[..n])?;
                left -= n;
            }
        }
        self.file.flush()?;
        Ok(manifest)
    }
}

fn concat_bf16_rows(
    ckpt: &SafetensorsCheckpoint,
    names: &[String],
) -> Result<(usize, usize, Vec<u8>), WeightsError> {
    let mut total_rows = 0usize;
    let mut cols = 0usize;
    let mut buf = Vec::new();
    for name in names {
        let (sh, bytes) = ckpt.read_bf16_bytes(name)?;
        if sh.len() != 2 {
            return Err(WeightsError::InvalidTensor {
                name: name.clone(),
                reason: format!("expected 2D matrix, got {sh:?}"),
            });
        }
        if cols == 0 {
            cols = sh[1];
        } else if cols != sh[1] {
            return Err(WeightsError::InvalidTensor {
                name: name.clone(),
                reason: format!("col mismatch {} != {cols}", sh[1]),
            });
        }
        total_rows += sh[0];
        buf.extend_from_slice(&bytes);
    }
    Ok((total_rows, cols, buf))
}

fn read_f32_le_bytes(ckpt: &SafetensorsCheckpoint, name: &str) -> Result<(Vec<usize>, Vec<u8>), WeightsError> {
    let (sh, vals) = ckpt.read_f32(name)?;
    let bytes: Vec<u8> = bytemuck::cast_slice(&vals).to_vec();
    Ok((sh, bytes))
}

pub fn pack_checkpoint_to_ncbin(
    model_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    lm_head_quant: LmHeadQuant,
    include_mtp: bool,
) -> Result<NcBinManifest, WeightsError> {
    pack_checkpoint_to_ncbin_with_opts(
        model_dir,
        out_path,
        PackNcBinOptions {
            lm_head_quant,
            include_mtp,
            pretranspose_w2: false,
        },
    )
}

pub fn pack_checkpoint_to_ncbin_with_opts(
    model_dir: impl AsRef<Path>,
    out_path: impl AsRef<Path>,
    opts: PackNcBinOptions,
) -> Result<NcBinManifest, WeightsError> {
    let lm_head_quant = opts.lm_head_quant;
    let include_mtp = opts.include_mtp;
    let pretranspose_w2 = opts.pretranspose_w2;
    let model_dir = model_dir.as_ref();
    let params_raw = std::fs::read_to_string(model_dir.join("params.json"))?;
    let cfg = NemoChonkConfig::from_params_json(&params_raw)
        .map_err(|e| WeightsError::CorruptImage(e.to_string()))?;
    let ckpt = SafetensorsCheckpoint::open(model_dir)?;
    let mut builder = NcBinBuilder::create(out_path)?;

    info!(
        blocks = cfg.blocks.len(),
        gdp = cfg.num_gdp_blocks(),
        dsa = cfg.num_dsa_blocks(),
        moe = cfg.num_moe_blocks(),
        "packing NemoChonk checkpoint to NVFP4 .ncbin"
    );

    let (emb_sh, emb_bytes) = ckpt.read_bf16_bytes("tok_embeddings.weight")?;
    builder.push_tensor("tok_embeddings", NcBinDType::Bf16, emb_sh, &emb_bytes, 1.0)?;
    drop(emb_bytes);

    let (ro_sh, ro_bytes) = read_f32_le_bytes(&ckpt, "wide_residual_readout.read_logit")?;
    builder.push_tensor("wide_residual_readout", NcBinDType::F32, ro_sh, &ro_bytes, 1.0)?;
    let (n_sh, n_bytes) = read_f32_le_bytes(&ckpt, "norm.weight")?;
    builder.push_tensor("final_norm", NcBinDType::F32, n_sh, &n_bytes, 1.0)?;

    let (lm_sh, lm_bytes) = ckpt.read_bf16_bytes("output.weight")?;
    let (lm_rows, lm_cols) = (lm_sh[0], lm_sh[1]);
    match lm_head_quant {
        LmHeadQuant::Bf16 => {
            builder.push_tensor("lm_head.bf16", NcBinDType::Bf16, lm_sh, &lm_bytes, 1.0)?;
        }
        LmHeadQuant::Fp8TargetNvfp4Draft => {
            let (fp8_u8, fp8_sc) = quantize_bf16_bytes_to_fp8_block32(&lm_bytes, lm_rows, lm_cols)?;
            builder.push_tensor(
                "lm_head.fp8_u8",
                NcBinDType::Fp8E4M3,
                vec![lm_rows, lm_cols],
                &fp8_u8,
                1.0,
            )?;
            builder.push_tensor(
                "lm_head.fp8_sc",
                NcBinDType::F32,
                vec![lm_rows, lm_cols / quant::FP8_BLOCK_SIZE],
                bytemuck::cast_slice(&fp8_sc),
                1.0,
            )?;
            let nv = quantize_bf16_bytes_to_nvfp4(&lm_bytes, lm_rows, lm_cols)?;
            builder.push_nvfp4_dense("lm_head_draft.nvfp4", &nv)?;
        }
        LmHeadQuant::Nvfp4 => {
            let nv = quantize_bf16_bytes_to_nvfp4(&lm_bytes, lm_rows, lm_cols)?;
            builder.push_nvfp4_dense("lm_head.nvfp4", &nv)?;
        }
    }
    drop(lm_bytes);

    for blk in &cfg.blocks {
        let b = blk.block_idx;
        let ms = blk.mixer_sublayer;
        let bp = format!("b{b}");

        let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention_connection.reader.read_logit"))?;
        builder.push_tensor(format!("{bp}.attn_read_logit"), NcBinDType::F32, sh, &bytes, 1.0)?;
        let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention_connection.writer.write_logit"))?;
        builder.push_tensor(format!("{bp}.attn_write_logit"), NcBinDType::F32, sh, &bytes, 1.0)?;
        let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention_connection.writer.discount.retention_logit"))?;
        builder.push_tensor(format!("{bp}.attn_ret_logit"), NcBinDType::F32, sh, &bytes, 1.0)?;
        let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention_norm.weight"))?;
        builder.push_tensor(format!("{bp}.attn_norm"), NcBinDType::F32, sh, &bytes, 1.0)?;

        match blk.mixer {
            MixerType::GdpLinear => {
                let names = vec![
                    format!("layers.{ms}.attention.wq.weight"),
                    format!("layers.{ms}.attention.wk.weight"),
                    format!("layers.{ms}.attention.wv.weight"),
                    format!("layers.{ms}.attention.wo_gate.weight"),
                ];
                let (rows, cols, bf16_all) = concat_bf16_rows(&ckpt, &names)?;
                let nv = quantize_bf16_bytes_to_nvfp4(&bf16_all, rows, cols)?;
                builder.push_nvfp4_dense(&format!("{bp}.gdp.wqkv_gate"), &nv)?;

                let (wo_sh, wo_bf16) = ckpt.read_bf16_bytes(&format!("layers.{ms}.attention.wo.weight"))?;
                let wo_nv = quantize_bf16_bytes_to_nvfp4(&wo_bf16, wo_sh[0], wo_sh[1])?;
                builder.push_nvfp4_dense(&format!("{bp}.gdp.wo"), &wo_nv)?;

                let db_names = vec![
                    format!("layers.{ms}.attention.w_decay.weight"),
                    format!("layers.{ms}.attention.w_beta.weight"),
                ];
                let (db_r, db_c, db_bf16) = concat_bf16_rows(&ckpt, &db_names)?;
                builder.push_tensor(
                    format!("{bp}.gdp.w_decay_beta"),
                    NcBinDType::Bf16,
                    vec![db_r, db_c],
                    &db_bf16,
                    1.0,
                )?;

                let conv_names = vec![
                    format!("layers.{ms}.attention.q_conv1d.weight"),
                    format!("layers.{ms}.attention.k_conv1d.weight"),
                    format!("layers.{ms}.attention.v_conv1d.weight"),
                ];
                let (c_rows, c_k, c_bf16) = concat_bf16_rows(&ckpt, &conv_names)?;
                let mut tap_major = vec![0.0f32; c_k * c_rows];
                for ch in 0..c_rows {
                    for tap in 0..c_k {
                        let off = (ch * c_k + tap) * 2;
                        let v = bf16::from_bits(u16::from_le_bytes([c_bf16[off], c_bf16[off + 1]])).to_f32();
                        tap_major[tap * c_rows + ch] = v;
                    }
                }
                builder.push_tensor(
                    format!("{bp}.gdp.conv1d"),
                    NcBinDType::F32,
                    vec![c_k, c_rows],
                    bytemuck::cast_slice(&tap_major),
                    1.0,
                )?;

                let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention.decay.A_log"))?;
                builder.push_tensor(format!("{bp}.gdp.a_log"), NcBinDType::F32, sh, &bytes, 1.0)?;
                let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention.decay.dt_bias"))?;
                builder.push_tensor(format!("{bp}.gdp.dt_bias"), NcBinDType::F32, sh, &bytes, 1.0)?;
                let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{ms}.attention.o_norm.weight"))?;
                builder.push_tensor(format!("{bp}.gdp.o_norm"), NcBinDType::F32, sh, &bytes, 1.0)?;
            }
            MixerType::DsaSparseMqa => {
                pack_dsa_attention(&ckpt, &mut builder, &format!("layers.{ms}.attention"), &format!("{bp}.dsa"), blk.has_indexer)?;
            }
        }

        if let Some(fs) = blk.ffn_sublayer {
            let fsrc = if blk.ffn == FfnType::LatentMoe { ms } else { fs };
            let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{fsrc}.ffn_connection.reader.read_logit"))?;
            builder.push_tensor(format!("{bp}.ffn_read_logit"), NcBinDType::F32, sh, &bytes, 1.0)?;
            let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{fsrc}.ffn_connection.writer.write_logit"))?;
            builder.push_tensor(format!("{bp}.ffn_write_logit"), NcBinDType::F32, sh, &bytes, 1.0)?;
            let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{fsrc}.ffn_connection.writer.discount.retention_logit"))?;
            builder.push_tensor(format!("{bp}.ffn_ret_logit"), NcBinDType::F32, sh, &bytes, 1.0)?;
            let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{fsrc}.ffn_norm.weight"))?;
            builder.push_tensor(format!("{bp}.ffn_norm"), NcBinDType::F32, sh, &bytes, 1.0)?;

            match blk.ffn {
                FfnType::Dense => {
                    let (sh1, b1) = ckpt.read_bf16_bytes(&format!("layers.{fsrc}.ffn.ffn.w1.weight"))?;
                    let nv1 = quantize_bf16_bytes_to_nvfp4(&b1, sh1[0], sh1[1])?;
                    builder.push_nvfp4_dense(&format!("{bp}.dense.w1"), &nv1)?;

                    let (sh2, b2) = ckpt.read_bf16_bytes(&format!("layers.{fsrc}.ffn.ffn.w2.weight"))?;
                    let nv2 = quantize_bf16_bytes_to_nvfp4(&b2, sh2[0], sh2[1])?;
                    builder.push_nvfp4_dense(&format!("{bp}.dense.w2"), &nv2)?;
                }
                FfnType::LatentMoe => {
                    let (sh, bytes) = read_f32_le_bytes(&ckpt, &format!("layers.{fsrc}.shortcut_moe_reader.read_logit"))?;
                    builder.push_tensor(format!("{bp}.moe.shortcut_read_logit"), NcBinDType::F32, sh, &bytes, 1.0)?;
                    pack_latent_moe(
                        &ckpt,
                        &mut builder,
                        &format!("layers.{fsrc}"),
                        &format!("{bp}.moe"),
                        MoePackSpec {
                            num_experts: cfg.moe_num_experts,
                            inter_dim: cfg.moe_expert_hidden_dim,
                            latent_dim: cfg.moe_expert_latent_dim,
                            pretranspose_w2,
                        },
                    )?;
                }
                FfnType::None => {}
            }
        }
        if b % 8 == 7 || b == cfg.blocks.len() - 1 {
            info!(block = b + 1, total = cfg.blocks.len(), "packed block group");
        }
    }

    if include_mtp && cfg.mtp_num_layers > 0 {
        info!("packing native sequential MTP (depth=3) layer");
        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_norm_e.weight")?;
        builder.push_tensor("mtp.norm_e", NcBinDType::F32, sh, &b, 1.0)?;
        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_norm_h.weight")?;
        builder.push_tensor("mtp.norm_h", NcBinDType::F32, sh, &b, 1.0)?;
        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_norm.weight")?;
        builder.push_tensor("mtp.norm", NcBinDType::F32, sh, &b, 1.0)?;

        let (lin_sh, lin_bf16) = ckpt.read_bf16_bytes("mtp_linear.weight")?;
        let lin_nv = quantize_bf16_bytes_to_nvfp4(&lin_bf16, lin_sh[0], lin_sh[1])?;
        builder.push_nvfp4_dense("mtp.linear", &lin_nv)?;

        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_layers.0.attention_norm.weight")?;
        builder.push_tensor("mtp.l0.attn_norm", NcBinDType::F32, sh, &b, 1.0)?;
        pack_dsa_attention(&ckpt, &mut builder, "mtp_layers.0.attention", "mtp.l0.dsa", true)?;

        let (sh, b) = read_f32_le_bytes(&ckpt, "mtp_layers.0.ffn_norm.weight")?;
        builder.push_tensor("mtp.l0.ffn_norm", NcBinDType::F32, sh, &b, 1.0)?;
        pack_latent_moe(
            &ckpt,
            &mut builder,
            "mtp_layers.0",
            "mtp.l0.moe",
            MoePackSpec {
                num_experts: cfg.moe_num_experts,
                inter_dim: cfg.moe_expert_hidden_dim,
                latent_dim: cfg.moe_expert_latent_dim,
                pretranspose_w2,
            },
        )?;
    }

    builder.finish_with_layout(cfg, lm_head_quant, include_mtp, pretranspose_w2)
}

fn pack_dsa_attention(
    ckpt: &SafetensorsCheckpoint,
    builder: &mut NcBinBuilder,
    src_prefix: &str,
    dst_prefix: &str,
    has_indexer: bool,
) -> Result<(), WeightsError> {
    let qkv_names = vec![
        format!("{src_prefix}.wq.weight"),
        format!("{src_prefix}.wk.weight"),
        format!("{src_prefix}.wv.weight"),
    ];
    let (r, c, qkv_bf16) = concat_bf16_rows(ckpt, &qkv_names)?;
    let qkv_nv = quantize_bf16_bytes_to_nvfp4(&qkv_bf16, r, c)?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.wqkv"), &qkv_nv)?;

    let (wo_sh, wo_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.wo.weight"))?;
    let wo_nv = quantize_bf16_bytes_to_nvfp4(&wo_bf16, wo_sh[0], wo_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.wo"), &wo_nv)?;

    if has_indexer {
        let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.q_input_norm.weight"))?;
        builder.push_tensor(format!("{dst_prefix}.idx_q_norm_w"), NcBinDType::F32, sh, &b, 1.0)?;
        let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.q_input_norm.bias"))?;
        builder.push_tensor(format!("{dst_prefix}.idx_q_norm_b"), NcBinDType::F32, sh, &b, 1.0)?;
        let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.k_norm.weight"))?;
        builder.push_tensor(format!("{dst_prefix}.idx_k_norm_w"), NcBinDType::F32, sh, &b, 1.0)?;
        let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.indexer.k_norm.bias"))?;
        builder.push_tensor(format!("{dst_prefix}.idx_k_norm_b"), NcBinDType::F32, sh, &b, 1.0)?;

        let (qb_sh, qb_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.indexer.wq_b.weight"))?;
        let qb_nv = quantize_bf16_bytes_to_nvfp4(&qb_bf16, qb_sh[0], qb_sh[1])?;
        builder.push_nvfp4_dense(&format!("{dst_prefix}.idx_wq_b"), &qb_nv)?;

        let kw_names = vec![
            format!("{src_prefix}.indexer.wk.weight"),
            format!("{src_prefix}.indexer.weights_proj.weight"),
        ];
        let (kw_r, kw_c, kw_bf16) = concat_bf16_rows(ckpt, &kw_names)?;
        builder.push_tensor(
            format!("{dst_prefix}.idx_wk_wproj"),
            NcBinDType::Bf16,
            vec![kw_r, kw_c],
            &kw_bf16,
            1.0,
        )?;
    }
    Ok(())
}

struct MoePackSpec {
    num_experts: usize,
    inter_dim: usize,
    latent_dim: usize,
    pretranspose_w2: bool,
}

fn pack_latent_moe(
    ckpt: &SafetensorsCheckpoint,
    builder: &mut NcBinBuilder,
    src_prefix: &str,
    dst_prefix: &str,
    spec: MoePackSpec,
) -> Result<(), WeightsError> {
    let MoePackSpec {
        num_experts,
        inter_dim,
        latent_dim,
        pretranspose_w2,
    } = spec;
    let (sh, b) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.shortcut_moe_pre_norm.weight"))?;
    builder.push_tensor(format!("{dst_prefix}.shortcut_norm"), NcBinDType::F32, sh, &b, 1.0)?;

    let (g_sh, g_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.gate.weight"))?;
    builder.push_tensor(format!("{dst_prefix}.gate"), NcBinDType::Bf16, g_sh, &g_bf16, 1.0)?;
    let (rb_sh, rb_f32) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.router_biases"))?;
    builder.push_tensor(format!("{dst_prefix}.router_biases"), NcBinDType::F32, rb_sh, &rb_f32, 1.0)?;

    let (dn_sh, dn_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.routed_expert_down_proj.weight"))?;
    let dn_nv = quantize_bf16_bytes_to_nvfp4(&dn_bf16, dn_sh[0], dn_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.latent_down"), &dn_nv)?;

    let (rn_sh, rn_f32) = read_f32_le_bytes(ckpt, &format!("{src_prefix}.routed_expert_norm.weight"))?;
    builder.push_tensor(format!("{dst_prefix}.latent_norm"), NcBinDType::F32, rn_sh, &rn_f32, 1.0)?;

    let (up_sh, up_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.routed_expert_up_proj.weight"))?;
    let up_nv = quantize_bf16_bytes_to_nvfp4(&up_bf16, up_sh[0], up_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.latent_up"), &up_nv)?;

    let (sw1_sh, sw1_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.shared_experts.w1.weight"))?;
    let sw1_nv = quantize_bf16_bytes_to_nvfp4(&sw1_bf16, sw1_sh[0], sw1_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.shared_w1"), &sw1_nv)?;

    let (sw2_sh, sw2_bf16) = ckpt.read_bf16_bytes(&format!("{src_prefix}.shared_experts.w2.weight"))?;
    let sw2_nv = quantize_bf16_bytes_to_nvfp4(&sw2_bf16, sw2_sh[0], sw2_sh[1])?;
    builder.push_nvfp4_dense(&format!("{dst_prefix}.shared_w2"), &sw2_nv)?;

    let w1_data_each = inter_dim * (latent_dim / 2);
    let w1_sc_each = inter_dim * (latent_dim / quant::NVFP4_GROUP_SIZE);
    let w2_data_each = if pretranspose_w2 {
        inter_dim * (latent_dim / 2)
    } else {
        latent_dim * (inter_dim / 2)
    };
    let w2_sc_each = if pretranspose_w2 {
        inter_dim * (latent_dim / quant::NVFP4_GROUP_SIZE)
    } else {
        latent_dim * (inter_dim / quant::NVFP4_GROUP_SIZE)
    };

    let mut w1_u8 = vec![0u8; num_experts * w1_data_each];
    let mut w1_sc = vec![0u8; num_experts * w1_sc_each];
    let mut w1_ts = vec![0.0f32; num_experts];
    let mut w2_u8 = vec![0u8; num_experts * w2_data_each];
    let mut w2_sc = vec![0u8; num_experts * w2_sc_each];
    let mut w2_ts = vec![0.0f32; num_experts];

    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(num_experts.max(1));
    let per_t = num_experts.div_ceil(nthreads);

    std::thread::scope(|s| -> Result<(), WeightsError> {
        let mut hs = Vec::with_capacity(nthreads);
        for (t, (((((c1d, c1s), c1t), c2d), c2s), c2t)) in w1_u8
            .chunks_mut(per_t * w1_data_each)
            .zip(w1_sc.chunks_mut(per_t * w1_sc_each))
            .zip(w1_ts.chunks_mut(per_t))
            .zip(w2_u8.chunks_mut(per_t * w2_data_each))
            .zip(w2_sc.chunks_mut(per_t * w2_sc_each))
            .zip(w2_ts.chunks_mut(per_t))
            .enumerate()
        {
            let e0 = t * per_t;
            let count = c1t.len();
            hs.push(s.spawn(move || -> Result<(), WeightsError> {
                for local in 0..count {
                    let e = e0 + local;
                    let w1_raw = ckpt.tensor(&format!("{src_prefix}.experts.{e}.w1.weight"))?;
                    let w1_scl = ckpt.tensor(&format!("{src_prefix}.experts.{e}.w1.weight_scale"))?;
                    let nv1 = convert_mxfp4_to_nvfp4(w1_raw.bytes, w1_scl.bytes, inter_dim, latent_dim)?;
                    c1d[local * w1_data_each..(local + 1) * w1_data_each].copy_from_slice(&nv1.data);
                    c1s[local * w1_sc_each..(local + 1) * w1_sc_each].copy_from_slice(&nv1.scales);
                    c1t[local] = nv1.tensor_scale;

                    let w2_raw = ckpt.tensor(&format!("{src_prefix}.experts.{e}.w2.weight"))?;
                    let w2_scl = ckpt.tensor(&format!("{src_prefix}.experts.{e}.w2.weight_scale"))?;
                    let nv2 = convert_mxfp4_to_nvfp4(w2_raw.bytes, w2_scl.bytes, latent_dim, inter_dim)?;
                    if pretranspose_w2 {
                        let (tr_u8, tr_sc) =
                            transpose_w2_nvfp4_col_major(&nv2.data, &nv2.scales, latent_dim, inter_dim)?;
                        c2d[local * w2_data_each..(local + 1) * w2_data_each].copy_from_slice(&tr_u8);
                        c2s[local * w2_sc_each..(local + 1) * w2_sc_each].copy_from_slice(&tr_sc);
                    } else {
                        c2d[local * w2_data_each..(local + 1) * w2_data_each].copy_from_slice(&nv2.data);
                        c2s[local * w2_sc_each..(local + 1) * w2_sc_each].copy_from_slice(&nv2.scales);
                    }
                    c2t[local] = nv2.tensor_scale;
                }
                Ok(())
            }));
        }
        for h in hs {
            h.join()
                .map_err(|_| WeightsError::CorruptImage("expert packer thread panicked".into()))??;
        }
        Ok(())
    })?;

    builder.push_tensor(
        format!("{dst_prefix}.w1_u8"),
        NcBinDType::Nvfp4Data,
        vec![num_experts, inter_dim, latent_dim / 2],
        &w1_u8,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w1_sc"),
        NcBinDType::Nvfp4ScalesLinear,
        vec![num_experts, inter_dim, latent_dim / quant::NVFP4_GROUP_SIZE],
        &w1_sc,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w1_ts"),
        NcBinDType::F32,
        vec![num_experts],
        bytemuck::cast_slice(&w1_ts),
        1.0,
    )?;
    let (w2_u8_shape, w2_sc_shape) = if pretranspose_w2 {
        (
            vec![num_experts, inter_dim, latent_dim / 2],
            vec![num_experts, inter_dim, latent_dim / quant::NVFP4_GROUP_SIZE],
        )
    } else {
        (
            vec![num_experts, latent_dim, inter_dim / 2],
            vec![num_experts, latent_dim, inter_dim / quant::NVFP4_GROUP_SIZE],
        )
    };
    builder.push_tensor(
        format!("{dst_prefix}.w2_u8"),
        NcBinDType::Nvfp4Data,
        w2_u8_shape,
        &w2_u8,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w2_sc"),
        NcBinDType::Nvfp4ScalesLinear,
        w2_sc_shape,
        &w2_sc,
        1.0,
    )?;
    builder.push_tensor(
        format!("{dst_prefix}.w2_ts"),
        NcBinDType::F32,
        vec![num_experts],
        bytemuck::cast_slice(&w2_ts),
        1.0,
    )?;
    Ok(())
}

pub struct NcBinReader {
    path: std::path::PathBuf,
    manifest: NcBinManifest,
    index: HashMap<String, usize>,
}

impl NcBinReader {
    pub fn open_manifest(path: impl AsRef<Path>) -> Result<Self, WeightsError> {
        let path = path.as_ref().to_path_buf();
        #[cfg(unix)]
        let file = File::open(&path)?;
        #[cfg(not(unix))]
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        let mut hdr = [0u8; 16];
        #[cfg(unix)]
        file.read_exact_at(&mut hdr, 0)?;
        #[cfg(not(unix))]
        {
            use std::io::Read;
            file.read_exact(&mut hdr)?;
        }
        if hdr[0..8] != MAGIC {
            return Err(WeightsError::CorruptImage("bad NCBIN001 magic".into()));
        }
        let hlen_u64 = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        if 16u64.saturating_add(hlen_u64) > file_len {
            return Err(WeightsError::CorruptImage(format!(
                "manifest length {hlen_u64} exceeds file size {file_len}"
            )));
        }
        let hlen = hlen_u64 as usize;
        let mut json_buf = vec![0u8; hlen];
        #[cfg(unix)]
        file.read_exact_at(&mut json_buf, 16)?;
        #[cfg(not(unix))]
        {
            use std::io::Read;
            file.read_exact(&mut json_buf)?;
        }
        let manifest: NcBinManifest = serde_json::from_slice(&json_buf)?;
        let index = manifest
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.name.clone(), i))
            .collect();
        Ok(Self {
            path,
            manifest,
            index,
        })
    }

    pub fn manifest(&self) -> &NcBinManifest {
        &self.manifest
    }

    pub fn entry(&self, name: &str) -> Result<&NcBinEntry, WeightsError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| WeightsError::MissingTensor(name.to_string()))?;
        Ok(&self.manifest.entries[idx])
    }

    pub fn mmap(&self) -> Result<Mmap, WeightsError> {
        let file = File::open(&self.path)?;
        Ok(unsafe { Mmap::map(&file)? })
    }

    #[cfg(unix)]
    /// # Safety
    /// `dst` must be valid for writes of `self.manifest.data_len` bytes for the duration of the call.
    pub unsafe fn stream_payload_into_ptr(
        &self,
        dst: *mut u8,
        num_readers: usize,
    ) -> Result<(), WeightsError> {
        let total = self.manifest.data_len as usize;
        let data_off = self.manifest.data_offset;
        let readers = num_readers.clamp(1, 16);
        let chunk_align = 4 * 1024 * 1024;
        let total_chunks = total.div_ceil(chunk_align);
        let next_chunk = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let path = Arc::new(self.path.clone());
        let dst_addr = dst as usize;

        std::thread::scope(|s| -> Result<(), WeightsError> {
            let mut handles = Vec::with_capacity(readers);
            for _ in 0..readers {
                let next_chunk = Arc::clone(&next_chunk);
                let path = Arc::clone(&path);
                handles.push(s.spawn(move || -> Result<(), WeightsError> {
                    #[cfg(target_os = "linux")]
                    let file = {
                        use std::os::unix::fs::OpenOptionsExt;
                        OpenOptions::new()
                            .read(true)
                            .custom_flags(libc::O_DIRECT)
                            .open(&*path)
                            .or_else(|_| File::open(&*path))?
                    };
                    #[cfg(not(target_os = "linux"))]
                    let file = File::open(&*path)?;

                    loop {
                        let cid = next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if cid >= total_chunks {
                            break;
                        }
                        let start = cid * chunk_align;
                        let len = (total - start).min(chunk_align);
                        let slice = unsafe {
                            std::slice::from_raw_parts_mut((dst_addr + start) as *mut u8, len)
                        };
                        file.read_exact_at(slice, data_off + start as u64)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| WeightsError::CorruptImage("reader thread panicked".into()))??;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::quantize_f32_to_nvfp4;

    #[test]
    fn ncbin_builder_and_reader_round_trip() {
        let tmp = std::env::temp_dir().join("nemochonk_test_roundtrip.ncbin");
        let mut builder = NcBinBuilder::create(&tmp).unwrap();
        let mat = quantize_f32_to_nvfp4(&vec![0.5f32; 16 * 32], 16, 32).unwrap();
        builder.push_nvfp4_dense("b0.test", &mat).unwrap();
        let cfg = NemoChonkConfig::nano_95b_a7b();
        let manifest = builder
            .finish(cfg, LmHeadQuant::Fp8TargetNvfp4Draft, true)
            .unwrap();
        assert_eq!(manifest.entries.len(), 3);
        assert_eq!(manifest.data_offset, DATA_ALIGN as u64);
        assert_eq!(manifest.data_len % DIRECT_BLOCK_SIZE as u64, 0);

        let reader = NcBinReader::open_manifest(&tmp).unwrap();
        let e = reader.entry("b0.test.u8").unwrap();
        assert_eq!(e.shape, vec![16, 16]);
        assert_eq!(e.offset % TENSOR_ALIGN as u64, 0);

        let mut buf = vec![0u8; manifest.data_len as usize];
        #[cfg(unix)]
        unsafe {
            reader.stream_payload_into_ptr(buf.as_mut_ptr(), 2).unwrap();
        }
        let got = &buf[e.offset as usize..(e.offset + e.nbytes) as usize];
        assert_eq!(got, mat.data.as_slice());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn open_manifest_rejects_oversized_header_len() {
        let tmp = std::env::temp_dir().join("nemochonk_test_bad_hlen.ncbin");
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&tmp, &bytes).unwrap();
        let err = NcBinReader::open_manifest(&tmp)
            .err()
            .expect("oversized header len must fail cleanly");
        assert!(matches!(err, WeightsError::CorruptImage(_)));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn manifest_deserializes_legacy_json_without_w2_col_major() {
        let manifest = NcBinManifest {
            version: 1,
            lm_head_quant: LmHeadQuant::Fp8TargetNvfp4Draft,
            include_mtp: true,
            w2_col_major: false,
            data_offset: DATA_ALIGN as u64,
            data_len: DIRECT_BLOCK_SIZE as u64,
            config: NemoChonkConfig::nano_95b_a7b(),
            entries: Vec::new(),
        };
        let mut val = serde_json::to_value(&manifest).unwrap();
        val.as_object_mut().unwrap().remove("w2_col_major");
        let parsed: NcBinManifest = serde_json::from_value(val).unwrap();
        assert!(!parsed.w2_col_major);
    }
}
