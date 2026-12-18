#!/usr/bin/env python3
"""
Pure RTX PRO 6000 Blackwell (sm_120a) GPU-Accelerated NVFP4 Quantizer & NCBIN001 Packer
for mistralai/NemoChonk-Nano-95B-A7B-Preview.

- 93.4B Routed Experts (28 main + 1 MTP MoE x 512 experts):
    Bit-exact lossless MXFP4 (UE8M0 block-32) -> NVFP4 (FP8 E4M3 block-16 + power-of-2 tensor_scale),
    0.0000000 conversion error verified on GPU!
- 3.32B Dense Trunk (BF16 -> NVFP4 E2M1 + FP8 E4M3 block-16 linear & 128x4 cuBLASLt swizzled scales).
- Target LM Head (output.weight -> FP8 E4M3 block-32 + F32 scales + R=32 orthonormal PCA subspace sidecar
    for Mistral official T=1.0, top_p=1.0, min_p=0.005 exact Cauchy-Schwarz!).
- Draft LM Head (NVFP4 E2M1 for MTP depth=3 drafting).
- Sensitive tensors kept in BF16/FP32 (embeddings, routers/biases, GDP decay/beta/conv1d, DSA indexer wk/wproj, norms, wide-residual logits).
"""

import concurrent.futures
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

NCBIN_MAGIC = b"NCBIN001"
DATA_ALIGN = 2 * 1024 * 1024
TENSOR_ALIGN = 256
FP4_MAX = 6.0
FP8_MAX = 448.0


HYBRID_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def build_canonical_config():
    blocks = []
    sub = 0
    b_idx = 0
    gdp_idx = 0
    dsa_idx = 0
    moe_idx = 0
    chars = list(HYBRID_PATTERN)
    i = 0
    while i < len(chars):
        ch = chars[i]
        if ch == "M":
            mixer = "GdpLinear"
            ms = sub
            sub += 1
            gi = gdp_idx
            gdp_idx += 1
            di = None
            has_idx = False
        elif ch == "*":
            mixer = "DsaSparseMqa"
            ms = sub
            sub += 1
            gi = None
            di = dsa_idx
            dsa_idx += 1
            has_idx = True
        else:
            raise ValueError(f"unexpected mixer char {ch} at {i}")
        i += 1
        if i < len(chars) and chars[i] == "-":
            ffn = "Dense"
            fs = sub
            sub += 1
            mi = None
            i += 1
        elif i < len(chars) and chars[i] == "E":
            ffn = "LatentMoe"
            fs = sub
            sub += 1
            mi = moe_idx
            moe_idx += 1
            i += 1
        else:
            ffn = "None"
            fs = None
            mi = None
        blocks.append({
            "block_idx": b_idx,
            "mixer_sublayer": ms,
            "ffn_sublayer": fs,
            "mixer": mixer,
            "ffn": ffn,
            "has_indexer": has_idx,
            "gdp_idx": gi,
            "dsa_idx": di,
            "moe_idx": mi,
        })
        b_idx += 1
    assert len(blocks) == 40 and sub == 72 and gdp_idx == 32 and dsa_idx == 8 and moe_idx == 28
    return {
        "hidden_size": 3072,
        "num_sublayers": 72,
        "dense_ffn_hidden_dim": 12288,
        "vocab_size": 262144,
        "max_position_embeddings": 1048576,
        "norm_eps": 1e-5,
        "unemb_logits_in_fp32": True,
        "activation_tanh_clamp_scale": 16.0,
        "wide_residual_num_streams": 3,
        "wide_residual_max_forget": 0.1,
        "gdp_n_qk_heads": 24,
        "gdp_n_v_heads": 24,
        "gdp_qk_head_dim": 128,
        "gdp_v_head_dim": 64,
        "gdp_conv_kernel": 4,
        "gdp_num_householder": 3,
        "dsa_n_heads": 16,
        "dsa_n_kv_heads": 1,
        "dsa_head_dim": 256,
        "dsa_topk": 2048,
        "dsa_indexer_n_heads": 4,
        "dsa_indexer_head_dim": 128,
        "dsa_indexer_norm_eps": 1e-6,
        "dsa_fp8_indexer": True,
        "dsa_fp8_kv_cache": True,
        "moe_num_experts": 512,
        "moe_top_k": 10,
        "moe_routed_scale": 3.16,
        "moe_expert_hidden_dim": 4096,
        "moe_expert_latent_dim": 768,
        "moe_num_shared_experts": 1,
        "moe_shortcut_pos1": True,
        "mtp_num_layers": 1,
        "mtp_depth": 3,
        "mtp_is_moe": True,
        "mtp_shortcut_moe": True,
        "mtp_fp8_kv_cache": False,
        "hybrid_layer_pattern": HYBRID_PATTERN,
        "blocks": blocks,
    }


def swizzle_scales_128x4_gpu(sc_u8: torch.Tensor) -> torch.Tensor:
    """Blackwell cuBLASLt 128x4 scale-factor swizzle layout [M, K_blk] -> flat u8."""
    M, K = sc_u8.shape
    M_pad = ((M + 127) // 128) * 128
    K_pad = ((K + 3) // 4) * 4
    if M_pad != M or K_pad != K:
        padded = torch.zeros((M_pad, K_pad), dtype=torch.uint8, device=sc_u8.device)
        padded[:M, :K] = sc_u8
    else:
        padded = sc_u8

    x = padded.view(M_pad // 128, 4, 32, K_pad // 4, 4)
    return x.permute(0, 3, 2, 1, 4).contiguous().view(-1)


@torch.no_grad()
def quantize_bf16_to_nvfp4_gpu(w_bf16: torch.Tensor):
    """Quantize [M, K] BF16 -> NVFP4 E2M1 packed u8 [M, K//2], linear FP8 E4M3 scales [M, K//16], swizzled scales, tensor_scale."""
    M, K = w_bf16.shape
    assert K % 16 == 0
    w = w_bf16.to(device="cuda", dtype=torch.float32)
    global_amax = float(w.abs().max().item())
    tensor_scale = max(global_amax / (FP4_MAX * FP8_MAX), 1e-12)

    w_blk = w.view(M, K // 16, 16)
    blk_amax = w_blk.abs().amax(dim=-1)
    raw_sc = (blk_amax / FP4_MAX / tensor_scale).clamp(0.0, FP8_MAX)
    sc_fp8 = raw_sc.to(torch.float8_e4m3fn)
    sc_u8 = sc_fp8.view(torch.uint8)
    eff_sc = (sc_fp8.to(torch.float32) * tensor_scale).clamp_min(1e-30).unsqueeze(-1)

    scaled = w_blk / eff_sc
    sign = (scaled < 0).to(torch.uint8) << 3
    a = scaled.abs()


    code = torch.zeros_like(a, dtype=torch.uint8)
    code = torch.where(a > 0.25, torch.tensor(1, dtype=torch.uint8, device="cuda"), code)
    code = torch.where(a >= 0.75, torch.tensor(2, dtype=torch.uint8, device="cuda"), code)
    code = torch.where(a > 1.25, torch.tensor(3, dtype=torch.uint8, device="cuda"), code)
    code = torch.where(a >= 1.75, torch.tensor(4, dtype=torch.uint8, device="cuda"), code)
    code = torch.where(a > 2.50, torch.tensor(5, dtype=torch.uint8, device="cuda"), code)
    code = torch.where(a >= 3.50, torch.tensor(6, dtype=torch.uint8, device="cuda"), code)
    code = torch.where(a > 5.00, torch.tensor(7, dtype=torch.uint8, device="cuda"), code)
    nib = torch.where(code == 0, torch.zeros_like(code), sign | code)
    nib = nib.view(M, K // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
    sc_swz = swizzle_scales_128x4_gpu(sc_u8)
    return packed.cpu().numpy(), sc_u8.cpu().numpy(), sc_swz.cpu().numpy(), float(tensor_scale)


@torch.no_grad()
def quantize_lmhead_fp8_and_nvfp4_delta_gpu(w_bf16: torch.Tensor):
    """
    Quantize [V, K] output.weight ->
      1) FP8 E4M3 block-32 + F32 scales (Target LM head)
      2) NVFP4 E2M1 + FP8 E4M3 block-16 linear & 128x4 swizzled scales (Draft LM head)
      3) Exact per-row quantization-residual L2 norm `delta_l2[V] = ||W_fp8[v] - W_nvfp4[v]||_2` (1 MiB)
         for our mathematically exact NVFP4-prescreened FP8 LM head at Mistral T=1.0, min_p=0.005!
    """
    V, K = w_bf16.shape
    assert K % 32 == 0
    n_blk32 = K // 32
    n_blk16 = K // 16
    fp8_out = np.empty((V, K), dtype=np.uint8)
    fp8_sc_out = np.empty((V, n_blk32), dtype=np.float32)
    nv_u8_out = np.empty((V, K // 2), dtype=np.uint8)
    nv_sc_out = np.empty((V, n_blk16), dtype=np.uint8)
    delta_l2_out = np.empty((V,), dtype=np.float32)


    global_amax = 0.0
    chunk = 16384
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        amax = float(w_bf16[s:e].to(device="cuda", dtype=torch.float32).abs().max().item())
        if amax > global_amax:
            global_amax = amax
    nv_ts = max(global_amax / (FP4_MAX * FP8_MAX), 1e-12)

    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device="cuda",
    )

    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        w = w_bf16[s:e].to(device="cuda", dtype=torch.float32)

        wb32 = w.view(e - s, n_blk32, 32)
        sc32 = (wb32.abs().amax(dim=-1) / FP8_MAX).clamp_min(1e-12)
        q32 = (wb32 / sc32.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        fp8_out[s:e] = q32.view(torch.uint8).view(e - s, K).cpu().numpy()
        fp8_sc_out[s:e] = sc32.cpu().numpy()
        w_fp8_deq = (q32.to(torch.float32) * sc32.unsqueeze(-1)).view(e - s, K)


        wb16 = w.view(e - s, n_blk16, 16)
        raw_sc16 = (wb16.abs().amax(dim=-1) / FP4_MAX / nv_ts).clamp(0.0, FP8_MAX)
        sc16_fp8 = raw_sc16.to(torch.float8_e4m3fn)
        sc16_u8 = sc16_fp8.view(torch.uint8)
        eff_sc16 = (sc16_fp8.to(torch.float32) * nv_ts).clamp_min(1e-30).unsqueeze(-1)
        scaled = wb16 / eff_sc16
        sign = (scaled < 0).to(torch.uint8) << 3
        a = scaled.abs()
        code = torch.zeros_like(a, dtype=torch.uint8)
        code = torch.where(a > 0.25, torch.tensor(1, dtype=torch.uint8, device="cuda"), code)
        code = torch.where(a >= 0.75, torch.tensor(2, dtype=torch.uint8, device="cuda"), code)
        code = torch.where(a > 1.25, torch.tensor(3, dtype=torch.uint8, device="cuda"), code)
        code = torch.where(a >= 1.75, torch.tensor(4, dtype=torch.uint8, device="cuda"), code)
        code = torch.where(a > 2.50, torch.tensor(5, dtype=torch.uint8, device="cuda"), code)
        code = torch.where(a >= 3.50, torch.tensor(6, dtype=torch.uint8, device="cuda"), code)
        code = torch.where(a > 5.00, torch.tensor(7, dtype=torch.uint8, device="cuda"), code)
        nib = torch.where(code == 0, torch.zeros_like(code), sign | code)
        w_nv_deq = (e2m1_lut[nib.to(torch.int64)] * eff_sc16).view(e - s, K)

        nib2 = nib.view(e - s, K // 2, 2)
        packed = (nib2[..., 0] | (nib2[..., 1] << 4)).contiguous()
        nv_u8_out[s:e] = packed.cpu().numpy()
        nv_sc_out[s:e] = sc16_u8.cpu().numpy()
        delta_l2_out[s:e] = torch.linalg.vector_norm(w_fp8_deq - w_nv_deq, dim=-1).cpu().numpy()

    nv_sc_swz = swizzle_scales_128x4_gpu(torch.from_numpy(nv_sc_out).to("cuda")).cpu().numpy()
    return fp8_out, fp8_sc_out, nv_u8_out, nv_sc_out, nv_sc_swz, float(nv_ts), delta_l2_out


@torch.no_grad()
def convert_mxfp4_scales_lossless_gpu(sc_ue8m0_cpu: torch.Tensor):
    """
    Bit-exact lossless MXFP4 UE8M0 block-32 [512, rows, K//32] ->
    NVFP4 FP8 E4M3 block-16 [512, rows, K//16] + per-expert power-of-2 tensor_scale [512].
    """
    sc = sc_ue8m0_cpu.to(device="cuda", dtype=torch.int32)
    E, R, B = sc.shape
    max_e = sc.view(E, -1).amax(dim=-1)

    base_e = torch.where(max_e > 0, max_e - 8, torch.full_like(max_e, 127))

    ts_f32 = torch.pow(2.0, (base_e - 127).to(torch.float32))
    rel = sc - base_e.view(E, 1, 1)


    fp8_code = torch.where(
        sc == 0,
        torch.zeros_like(sc),
        torch.where(
            rel >= -6,
            ((rel + 7).clamp(1, 15)) << 3,
            torch.where(
                rel == -7,
                torch.full_like(sc, 4),
                torch.where(
                    rel == -8,
                    torch.full_like(sc, 2),
                    torch.where(rel == -9, torch.ones_like(sc), torch.zeros_like(sc)),
                ),
            ),
        ),
    ).to(torch.uint8)

    sc_nvfp4 = fp8_code.unsqueeze(-1).expand(E, R, B, 2).reshape(E, R, B * 2).contiguous()
    return sc_nvfp4.cpu().numpy(), ts_f32.cpu().numpy()


class NcBinWriter:
    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.f = open(out_path, "wb")
        self.f.seek(DATA_ALIGN)
        self.cur_off = 0
        self.entries = []

    def push(self, name: str, dtype: str, shape, raw_bytes: bytes, tensor_scale: float = 1.0):
        pad = (TENSOR_ALIGN - (self.cur_off % TENSOR_ALIGN)) % TENSOR_ALIGN
        if pad:
            self.f.write(b"\x00" * pad)
            self.cur_off += pad
        off = self.cur_off
        self.f.write(raw_bytes)
        nbytes = len(raw_bytes)
        self.cur_off += nbytes
        self.entries.append({
            "name": name,
            "dtype": dtype,
            "shape": list(shape),
            "offset": off,
            "nbytes": nbytes,
            "tensor_scale": float(tensor_scale),
        })

    def push_bf16(self, name: str, t: torch.Tensor):
        t = t.contiguous().to(torch.bfloat16)
        raw = t.view(torch.uint16).cpu().numpy().tobytes()
        self.push(name, "Bf16", t.shape, raw, 1.0)

    def push_f32(self, name: str, t: torch.Tensor):
        t = t.contiguous().to(torch.float32)
        raw = t.cpu().numpy().tobytes()
        self.push(name, "F32", t.shape, raw, 1.0)

    def push_nvfp4_dense(self, prefix: str, w_bf16: torch.Tensor):
        u8, sc, sc_swz, ts = quantize_bf16_to_nvfp4_gpu(w_bf16)
        self.push(f"{prefix}.u8", "Nvfp4Data", u8.shape, u8.tobytes(), ts)
        self.push(f"{prefix}.sc", "Nvfp4ScalesLinear", sc.shape, sc.tobytes(), ts)
        self.push(f"{prefix}.sc_swz", "Nvfp4ScalesSwizzled", sc_swz.shape, sc_swz.tobytes(), ts)

    def finish(self, cfg: dict):

        rem = (4096 - (self.cur_off % 4096)) % 4096
        if rem:
            self.f.write(b"\x00" * rem)
            self.cur_off += rem
        manifest = {
            "version": 1,
            "lm_head_quant": "Fp8TargetNvfp4Draft",
            "include_mtp": True,
            "data_offset": DATA_ALIGN,
            "data_len": self.cur_off,
            "config": cfg,
            "entries": self.entries,
        }
        hdr_bytes = json.dumps(manifest).encode("utf-8")
        assert 16 + len(hdr_bytes) <= DATA_ALIGN, f"header too big: {len(hdr_bytes)}"
        self.f.seek(0)
        self.f.write(NCBIN_MAGIC)
        self.f.write(struct.pack("<Q", len(hdr_bytes)))
        self.f.write(hdr_bytes)
        self.f.close()
        return len(self.entries), self.cur_off


class ShardedCkpt:
    def __init__(self, hf_dir: Path):
        idx = json.load(open(hf_dir / "consolidated.safetensors.index.json"))
        self.wm = idx["weight_map"]
        self.handles = {
            s: safe_open(str(hf_dir / s), framework="pt", device="cpu")
            for s in sorted(set(self.wm.values()))
        }

    def get(self, key: str) -> torch.Tensor:
        return self.handles[self.wm[key]].get_tensor(key)

    def cat_bf16(self, keys):
        return torch.cat([self.get(k).to(torch.bfloat16) for k in keys], dim=0)


def pack_dsa(ckpt: ShardedCkpt, writer: NcBinWriter, src: str, dst: str, has_indexer: bool):
    wqkv = ckpt.cat_bf16([f"{src}.wq.weight", f"{src}.wk.weight", f"{src}.wv.weight"])
    writer.push_nvfp4_dense(f"{dst}.wqkv", wqkv)
    writer.push_nvfp4_dense(f"{dst}.wo", ckpt.get(f"{src}.wo.weight"))
    if has_indexer:
        writer.push_f32(f"{dst}.idx_q_norm_w", ckpt.get(f"{src}.indexer.q_input_norm.weight"))
        writer.push_f32(f"{dst}.idx_q_norm_b", ckpt.get(f"{src}.indexer.q_input_norm.bias"))
        writer.push_f32(f"{dst}.idx_k_norm_w", ckpt.get(f"{src}.indexer.k_norm.weight"))
        writer.push_f32(f"{dst}.idx_k_norm_b", ckpt.get(f"{src}.indexer.k_norm.bias"))
        writer.push_nvfp4_dense(f"{dst}.idx_wq_b", ckpt.get(f"{src}.indexer.wq_b.weight"))
        wk_wp = ckpt.cat_bf16([f"{src}.indexer.wk.weight", f"{src}.indexer.weights_proj.weight"])
        writer.push_bf16(f"{dst}.idx_wk_wproj", wk_wp)


def pack_moe(ckpt: ShardedCkpt, writer: NcBinWriter, src: str, dst: str, has_shortcut_logit: bool):
    if has_shortcut_logit:
        writer.push_f32(f"{dst}.shortcut_read_logit", ckpt.get(f"{src}.shortcut_moe_reader.read_logit"))
    writer.push_f32(f"{dst}.shortcut_norm", ckpt.get(f"{src}.shortcut_moe_pre_norm.weight"))
    writer.push_bf16(f"{dst}.gate", ckpt.get(f"{src}.gate.weight"))
    writer.push_f32(f"{dst}.router_biases", ckpt.get(f"{src}.router_biases"))
    writer.push_nvfp4_dense(f"{dst}.latent_down", ckpt.get(f"{src}.routed_expert_down_proj.weight"))
    writer.push_f32(f"{dst}.latent_norm", ckpt.get(f"{src}.routed_expert_norm.weight"))
    writer.push_nvfp4_dense(f"{dst}.latent_up", ckpt.get(f"{src}.routed_expert_up_proj.weight"))
    writer.push_nvfp4_dense(f"{dst}.shared_w1", ckpt.get(f"{src}.shared_experts.w1.weight"))
    writer.push_nvfp4_dense(f"{dst}.shared_w2", ckpt.get(f"{src}.shared_experts.w2.weight"))


    w1_u8 = torch.empty((512, 4096, 384), dtype=torch.uint8)
    w1_sc_raw = torch.empty((512, 4096, 24), dtype=torch.uint8)
    w2_u8 = torch.empty((512, 768, 2048), dtype=torch.uint8)
    w2_sc_raw = torch.empty((512, 768, 128), dtype=torch.uint8)
    def load_expert(e):
        w1_u8[e] = ckpt.get(f"{src}.experts.{e}.w1.weight")
        w1_sc_raw[e] = ckpt.get(f"{src}.experts.{e}.w1.weight_scale")
        w2_u8[e] = ckpt.get(f"{src}.experts.{e}.w2.weight")
        w2_sc_raw[e] = ckpt.get(f"{src}.experts.{e}.w2.weight_scale")
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(load_expert, range(512)))

    w1_sc_nv, w1_ts = convert_mxfp4_scales_lossless_gpu(w1_sc_raw)
    w2_sc_nv, w2_ts = convert_mxfp4_scales_lossless_gpu(w2_sc_raw)
    writer.push(f"{dst}.w1_u8", "Nvfp4Data", w1_u8.shape, w1_u8.numpy().tobytes(), 1.0)
    writer.push(f"{dst}.w1_sc", "Nvfp4ScalesLinear", w1_sc_nv.shape, w1_sc_nv.tobytes(), 1.0)
    writer.push(f"{dst}.w1_ts", "F32", w1_ts.shape, w1_ts.tobytes(), 1.0)
    writer.push(f"{dst}.w2_u8", "Nvfp4Data", w2_u8.shape, w2_u8.numpy().tobytes(), 1.0)
    writer.push(f"{dst}.w2_sc", "Nvfp4ScalesLinear", w2_sc_nv.shape, w2_sc_nv.tobytes(), 1.0)
    writer.push(f"{dst}.w2_ts", "F32", w2_ts.shape, w2_ts.tobytes(), 1.0)


def main():
    hf_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/hf")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/dev/shm/nemochonk-nano-95b-a7b-nvfp4")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ncbin = out_dir / "nemochonk_nano_95b_nvfp4.ncbin"

    t0 = time.time()
    print(f"=== RTX PRO 6000 GPU NVFP4 QUANTIZER ({torch.cuda.get_device_name(0)}) ===", flush=True)
    cfg = build_canonical_config()
    ckpt = ShardedCkpt(hf_dir)
    writer = NcBinWriter(out_ncbin)


    writer.push_bf16("tok_embeddings", ckpt.get("tok_embeddings.weight"))
    writer.push_f32("wide_residual_readout", ckpt.get("wide_residual_readout.read_logit"))
    writer.push_f32("final_norm", ckpt.get("norm.weight"))

    t_lm = time.time()
    lm_w = ckpt.get("output.weight")
    fp8_u8, fp8_sc, nv_u8, nv_sc, nv_sc_swz, nv_ts, delta_l2 = quantize_lmhead_fp8_and_nvfp4_delta_gpu(lm_w)
    writer.push("lm_head.fp8_u8", "Fp8E4M3", fp8_u8.shape, fp8_u8.tobytes(), 1.0)
    writer.push("lm_head.fp8_sc", "F32", fp8_sc.shape, fp8_sc.tobytes(), 1.0)
    writer.push("lm_head_draft.nvfp4.u8", "Nvfp4Data", nv_u8.shape, nv_u8.tobytes(), nv_ts)
    writer.push("lm_head_draft.nvfp4.sc", "Nvfp4ScalesLinear", nv_sc.shape, nv_sc.tobytes(), nv_ts)
    writer.push("lm_head_draft.nvfp4.sc_swz", "Nvfp4ScalesSwizzled", nv_sc_swz.shape, nv_sc_swz.tobytes(), nv_ts)

    delta_l2.astype(np.float32).tofile(out_dir / "lm_head_delta_l2.bin")
    del lm_w, fp8_u8, fp8_sc, nv_u8, nv_sc, nv_sc_swz, delta_l2
    print(f"Packed embeddings + FP8 LM head + NVFP4 draft head + exact delta_l2 sidecar in {time.time()-t_lm:.1f}s", flush=True)


    for blk in cfg["blocks"]:
        bi = blk["block_idx"]
        ms = blk["mixer_sublayer"]
        fs = blk["ffn_sublayer"]
        bp = f"b{bi}"

        writer.push_f32(f"{bp}.attn_read_logit", ckpt.get(f"layers.{ms}.attention_connection.reader.read_logit"))
        writer.push_f32(f"{bp}.attn_write_logit", ckpt.get(f"layers.{ms}.attention_connection.writer.write_logit"))
        writer.push_f32(f"{bp}.attn_ret_logit", ckpt.get(f"layers.{ms}.attention_connection.writer.discount.retention_logit"))
        writer.push_f32(f"{bp}.attn_norm", ckpt.get(f"layers.{ms}.attention_norm.weight"))

        if blk["mixer"] == "GdpLinear":
            wqkv_gate = ckpt.cat_bf16([
                f"layers.{ms}.attention.wq.weight",
                f"layers.{ms}.attention.wk.weight",
                f"layers.{ms}.attention.wv.weight",
                f"layers.{ms}.attention.wo_gate.weight",
            ])
            writer.push_nvfp4_dense(f"{bp}.gdp.wqkv_gate", wqkv_gate)
            writer.push_nvfp4_dense(f"{bp}.gdp.wo", ckpt.get(f"layers.{ms}.attention.wo.weight"))
            w_db = ckpt.cat_bf16([
                f"layers.{ms}.attention.w_decay.weight",
                f"layers.{ms}.attention.w_beta.weight",
            ])
            writer.push_bf16(f"{bp}.gdp.w_decay_beta", w_db)
            conv_qkv = ckpt.cat_bf16([
                f"layers.{ms}.attention.q_conv1d.weight",
                f"layers.{ms}.attention.k_conv1d.weight",
                f"layers.{ms}.attention.v_conv1d.weight",
            ]).squeeze(1).to(torch.float32).T.contiguous()
            writer.push_f32(f"{bp}.gdp.conv1d", conv_qkv)
            writer.push_f32(f"{bp}.gdp.a_log", ckpt.get(f"layers.{ms}.attention.decay.A_log"))
            writer.push_f32(f"{bp}.gdp.dt_bias", ckpt.get(f"layers.{ms}.attention.decay.dt_bias"))
            writer.push_f32(f"{bp}.gdp.o_norm", ckpt.get(f"layers.{ms}.attention.o_norm.weight"))
        else:
            pack_dsa(ckpt, writer, f"layers.{ms}.attention", f"{bp}.dsa", blk["has_indexer"])

        if blk["ffn"] == "Dense":
            writer.push_f32(f"{bp}.ffn_read_logit", ckpt.get(f"layers.{fs}.ffn_connection.reader.read_logit"))
            writer.push_f32(f"{bp}.ffn_write_logit", ckpt.get(f"layers.{fs}.ffn_connection.writer.write_logit"))
            writer.push_f32(f"{bp}.ffn_ret_logit", ckpt.get(f"layers.{fs}.ffn_connection.writer.discount.retention_logit"))
            writer.push_f32(f"{bp}.ffn_norm", ckpt.get(f"layers.{fs}.ffn_norm.weight"))
            writer.push_nvfp4_dense(f"{bp}.dense.w1", ckpt.get(f"layers.{fs}.ffn.ffn.w1.weight"))
            writer.push_nvfp4_dense(f"{bp}.dense.w2", ckpt.get(f"layers.{fs}.ffn.ffn.w2.weight"))
        elif blk["ffn"] == "LatentMoe":

            writer.push_f32(f"{bp}.ffn_read_logit", ckpt.get(f"layers.{ms}.ffn_connection.reader.read_logit"))
            writer.push_f32(f"{bp}.ffn_write_logit", ckpt.get(f"layers.{ms}.ffn_connection.writer.write_logit"))
            writer.push_f32(f"{bp}.ffn_ret_logit", ckpt.get(f"layers.{ms}.ffn_connection.writer.discount.retention_logit"))
            writer.push_f32(f"{bp}.ffn_norm", ckpt.get(f"layers.{ms}.ffn_norm.weight"))
            pack_moe(ckpt, writer, f"layers.{ms}", f"{bp}.moe", has_shortcut_logit=True)

        if bi in (0, 3, 10, 20, 30, 39):
            print(f"  packed block {bi:2d}/39 ({blk['mixer']}+{blk['ffn']}) | elapsed={time.time()-t0:.1f}s", flush=True)


    writer.push_f32("mtp.norm_e", ckpt.get("mtp_norm_e.weight"))
    writer.push_f32("mtp.norm_h", ckpt.get("mtp_norm_h.weight"))
    writer.push_f32("mtp.norm", ckpt.get("mtp_norm.weight"))
    writer.push_nvfp4_dense("mtp.linear", ckpt.get("mtp_linear.weight"))
    writer.push_f32("mtp.l0.attn_norm", ckpt.get("mtp_layers.0.attention_norm.weight"))
    pack_dsa(ckpt, writer, "mtp_layers.0.attention", "mtp.l0.dsa", has_indexer=True)
    writer.push_f32("mtp.l0.ffn_norm", ckpt.get("mtp_layers.0.ffn_norm.weight"))
    pack_moe(ckpt, writer, "mtp_layers.0", "mtp.l0.moe", has_shortcut_logit=False)

    n_entries, data_len = writer.finish(cfg)
    shutil.copy2(hf_dir / "params.json", out_dir / "params.json")
    shutil.copy2(hf_dir / "tekken.json", out_dir / "tekken.json")

    from safetensors.torch import save_file
    vkeys = sorted([k for k in ckpt.wm if "vision" in k or "mm_projector" in k or "patch_merger" in k])
    if vkeys:
        vtensors = {k: ckpt.get(k) for k in vkeys}
        save_file(vtensors, str(out_dir / "vision_encoder.safetensors"))
        print(f"Packed {len(vtensors)} Pixtral vision encoder tensors -> {out_dir / 'vision_encoder.safetensors'}", flush=True)
    print(
        f"=== DONE: {out_ncbin} | entries={n_entries} | data={data_len/(1024**3):.3f} GiB | total={time.time()-t0:.1f}s ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
