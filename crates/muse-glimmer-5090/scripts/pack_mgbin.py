import argparse
import json
import pathlib
import struct
import time

import torch
from safetensors import safe_open

MGBIN_MAGIC = b"MGBIN001"
DATA_ALIGN = 2 * 1024 * 1024
TENSOR_ALIGN = 256
DIRECT_BLOCK_SIZE = 4096


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def swizzle_scales_128x4_gpu(scales_u8: torch.Tensor) -> torch.Tensor:
    n, kg = scales_u8.shape
    np_ = align_up(n, 128)
    kp = align_up(kg, 4)
    padded = torch.zeros((np_, kp), dtype=torch.uint8, device=scales_u8.device)
    padded[:n, :kg] = scales_u8
    reshaped = padded.view(np_ // 128, 4, 32, kp // 4, 4)
    swz = reshaped.permute(0, 3, 2, 1, 4).contiguous()
    return swz.view(-1)


class MgBinWriter:
    def __init__(self, out_path: pathlib.Path):
        self.out_path = out_path
        self.entries = []
        self.cursor = 0
        self.tmp_path = out_path.with_suffix(f"{out_path.suffix}.tmp")
        self.f = open(self.tmp_path, "wb")
        self.f.seek(DATA_ALIGN)

    def add_bytes(
        self,
        name: str,
        dtype_tag: str,
        shape: list[int],
        raw: bytes,
        tensor_scale: float = 1.0,
        input_scale: float = 0.0,
        align: int = TENSOR_ALIGN,
    ):
        pad = align_up(self.cursor, align) - self.cursor
        if pad:
            self.f.write(b"\x00" * pad)
            self.cursor += pad
        offset = self.cursor
        self.f.write(raw)
        self.cursor += len(raw)
        self.entries.append(
            {
                "name": name,
                "dtype": dtype_tag,
                "shape": shape,
                "offset": offset,
                "nbytes": len(raw),
                "tensor_scale": float(tensor_scale),
                "input_scale": float(input_scale),
            }
        )

    def add_tensor(
        self,
        name: str,
        dtype_tag: str,
        t: torch.Tensor,
        tensor_scale: float = 1.0,
        input_scale: float = 0.0,
        align: int = TENSOR_ALIGN,
    ):
        tc = t.detach().contiguous().cpu()
        raw = tc.view(torch.uint8).numpy().tobytes()
        self.add_bytes(name, dtype_tag, list(t.shape), raw, tensor_scale, input_scale, align)

    def finish(self, config_dict: dict, include_dflash2: bool, include_vision: bool):
        tail_pad = align_up(self.cursor, DIRECT_BLOCK_SIZE) - self.cursor
        if tail_pad:
            self.f.write(b"\x00" * tail_pad)
            self.cursor += tail_pad

        manifest = {
            "version": 1,
            "include_dflash2": include_dflash2,
            "include_vision": include_vision,
            "data_offset": DATA_ALIGN,
            "data_len": self.cursor,
            "config": config_dict,
            "entries": self.entries,
        }
        hdr_json = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        assert 16 + len(hdr_json) <= DATA_ALIGN, f"header too large: {len(hdr_json)}"

        self.f.seek(0)
        self.f.write(MGBIN_MAGIC)
        self.f.write(struct.pack("<Q", len(hdr_json)))
        self.f.write(hdr_json)
        self.f.write(b"\x00" * (DATA_ALIGN - 16 - len(hdr_json)))
        self.f.close()
        self.tmp_path.replace(self.out_path)


class ShardLoader:
    def __init__(self, model_dir: pathlib.Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            self.weight_map = json.loads(idx_path.read_text())["weight_map"]
        else:
            self.weight_map = {}
        self.handles = {}

    def _open(self, fname: str):
        if fname not in self.handles:
            self.handles[fname] = safe_open(
                self.model_dir / fname, framework="pt", device="cpu"
            )
        return self.handles[fname]

    def get(self, key: str) -> torch.Tensor:
        fname = self.weight_map.get(key, "model.safetensors")
        return self._open(fname).get_tensor(key)

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def close(self):
        self.handles.clear()


def pack_fused_nvfp4(
    w: MgBinWriter,
    loader: ShardLoader,
    out_prefix: str,
    keys: list[str],
    write_linear: bool = True,
    write_swizzled: bool = False,
    device: str = "cuda",
):
    w_parts = [loader.get(f"{k}.weight") for k in keys]
    s_parts = [loader.get(f"{k}.weight_scale").view(torch.uint8) for k in keys]
    s2_vals = [float(loader.get(f"{k}.weight_scale_2").reshape(-1)[0].item()) for k in keys]
    assert len(set(s2_vals)) == 1, f"{out_prefix} mismatched scale2: {s2_vals}"
    s2 = s2_vals[0]
    in_s = 0.0
    if loader.has(f"{keys[0]}.input_scale"):
        in_vals = [float(loader.get(f"{k}.input_scale").reshape(-1)[0].item()) for k in keys]
        assert len(set(in_vals)) == 1, f"{out_prefix} mismatched input_scale: {in_vals}"
        in_s = in_vals[0]

    w_cat = torch.cat(w_parts, dim=0) if len(w_parts) > 1 else w_parts[0]
    s_cat = torch.cat(s_parts, dim=0) if len(s_parts) > 1 else s_parts[0]

    w.add_tensor(f"{out_prefix}.w", "Nvfp4Data", w_cat, tensor_scale=s2, input_scale=in_s)
    if write_linear:
        w.add_tensor(f"{out_prefix}.s", "Nvfp4ScalesLinear", s_cat, tensor_scale=s2, input_scale=in_s)
    if write_swizzled:
        swz = swizzle_scales_128x4_gpu(s_cat.to(device))
        w.add_tensor(f"{out_prefix}.s_swz", "Nvfp4ScalesSwizzled", swz, tensor_scale=s2, input_scale=in_s)


def pack_mxfp8_cat(
    w: MgBinWriter,
    loader: ShardLoader,
    out_prefix: str,
    keys: list[str],
    device: str = "cuda",
):
    w_parts = [loader.get(f"{k}.weight").view(torch.uint8) for k in keys]
    s_parts = [loader.get(f"{k}.weight_scale_inv").view(torch.uint8) for k in keys]
    w_cat = torch.cat(w_parts, dim=0) if len(w_parts) > 1 else w_parts[0]
    s_cat = torch.cat(s_parts, dim=0) if len(s_parts) > 1 else s_parts[0]
    w.add_tensor(f"{out_prefix}.w", "Mxfp8Data", w_cat)
    swz = swizzle_scales_128x4_gpu(s_cat.to(device))
    w.add_tensor(f"{out_prefix}.s_swz", "Mxfp8ScalesSwizzled", swz)
    if loader.has(f"{keys[0]}.bias"):
        b_parts = [loader.get(f"{k}.bias") for k in keys]
        b_cat = torch.cat(b_parts, dim=0) if len(b_parts) > 1 else b_parts[0]
        w.add_tensor(f"{out_prefix}.b", "Bf16", b_cat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--assistant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-vision", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tdir = pathlib.Path(args.target)
    adir = pathlib.Path(args.assistant)
    out_path = pathlib.Path(args.out)

    tload = ShardLoader(tdir)
    aload = ShardLoader(adir)
    w = MgBinWriter(out_path)

    pack_fused_nvfp4(w, tload, "embed", ["model.language_model.embed_tokens"], write_swizzled=False)
    pack_fused_nvfp4(w, tload, "lm_head", ["lm_head"], write_swizzled=False)
    w.add_tensor("final_norm", "Bf16", tload.get("model.language_model.norm.weight"))

    for l in range(52):
        p = f"model.language_model.layers.{l}"
        pack_fused_nvfp4(
            w,
            tload,
            f"l{l}.qkvg",
            [
                f"{p}.self_attn.q_proj",
                f"{p}.self_attn.k_proj",
                f"{p}.self_attn.v_proj",
                f"{p}.self_attn.gate_proj",
            ],
            write_swizzled=False,
        )
        pack_fused_nvfp4(w, tload, f"l{l}.o", [f"{p}.self_attn.o_proj"], write_swizzled=False)
        pack_fused_nvfp4(
            w,
            tload,
            f"l{l}.ffn_gu",
            [f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"],
            write_linear=True,
            write_swizzled=False,
        )
        pack_fused_nvfp4(
            w,
            tload,
            f"l{l}.ffn_down",
            [f"{p}.mlp.down_proj"],
            write_linear=True,
            write_swizzled=False,
        )
        for nm, short in [
            ("input_layernorm", "norm_in"),
            ("post_attention_layernorm", "norm_post_attn"),
            ("pre_feedforward_layernorm", "norm_pre_ffn"),
            ("post_feedforward_layernorm", "norm_post_ffn"),
        ]:
            w.add_tensor(f"l{l}.{short}", "Bf16", tload.get(f"{p}.{nm}.weight"))

    pack_fused_nvfp4(w, aload, "df.fc", ["fc"], write_swizzled=False)
    w.add_tensor("df.hidden_norm", "Bf16", aload.get("hidden_norm.weight"))
    w.add_tensor("df.norm", "Bf16", aload.get("norm.weight"))
    w.add_tensor("df.sel_h_proj", "Bf16", aload.get("candidate_selector.hidden_projection.weight"))
    w.add_tensor("df.sel_pred", "Bf16", aload.get("candidate_selector.predecessor_codebook"))
    w.add_tensor("df.sel_succ", "Bf16", aload.get("candidate_selector.successor_codebook"))

    for l in range(5):
        p = f"layers.{l}"
        pack_fused_nvfp4(
            w,
            aload,
            f"df{l}.qkv",
            [f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj"],
            write_swizzled=False,
        )
        pack_fused_nvfp4(w, aload, f"df{l}.o", [f"{p}.self_attn.o_proj"], write_swizzled=False)
        pack_fused_nvfp4(
            w,
            aload,
            f"df{l}.ffn_gu",
            [f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"],
            write_swizzled=False,
        )
        pack_fused_nvfp4(w, aload, f"df{l}.ffn_down", [f"{p}.mlp.down_proj"], write_swizzled=False)
        w.add_tensor(f"df{l}.norm_in", "Bf16", aload.get(f"{p}.input_layernorm.weight"))
        w.add_tensor(f"df{l}.norm_post_attn", "Bf16", aload.get(f"{p}.post_attention_layernorm.weight"))
        w.add_tensor(f"df{l}.q_norm", "Bf16", aload.get(f"{p}.self_attn.q_norm.weight"))
        w.add_tensor(f"df{l}.k_norm", "Bf16", aload.get(f"{p}.self_attn.k_norm.weight"))
        w.add_tensor(f"df{l}.attn_conv_base", "Bf16", aload.get(f"{p}.attention_conv.base_kernel"))
        w.add_tensor(f"df{l}.attn_conv_proj", "Bf16", aload.get(f"{p}.attention_conv.kernel_projection.weight"))
        w.add_tensor(f"df{l}.mlp_conv_base", "Bf16", aload.get(f"{p}.mlp_conv.base_kernel"))
        w.add_tensor(f"df{l}.mlp_conv_proj", "Bf16", aload.get(f"{p}.mlp_conv.kernel_projection.weight"))

    if args.include_vision:
        w.add_tensor("vis.patch_embed.w", "Bf16", tload.get("model.vision_tower.patch_embedder.patch_embedding.weight"))
        w.add_tensor("vis.pos_embed.w", "Bf16", tload.get("model.vision_tower.patch_embedder.position_embedding_table.weight"))
        w.add_tensor("vis.ln_pre.w", "Bf16", tload.get("model.vision_tower.ln_pre.weight"))
        w.add_tensor("vis.ln_pre.b", "Bf16", tload.get("model.vision_tower.ln_pre.bias"))
        w.add_tensor("vis.ln_post.w", "Bf16", tload.get("model.vision_tower.ln_post.weight"))
        w.add_tensor("vis.ln_post.b", "Bf16", tload.get("model.vision_tower.ln_post.bias"))
        w.add_tensor("vis.adapter.fc1.w", "Bf16", tload.get("model.vision_adapter.fc1.weight"))
        w.add_tensor("vis.adapter.fc2.w", "Bf16", tload.get("model.vision_adapter.fc2.weight"))
        w.add_tensor("vis.proj.w", "Bf16", tload.get("model.vision_projection.weight"))
        for vl in range(50):
            vp = f"model.vision_tower.layers.{vl}"
            w.add_tensor(f"vis{vl}.norm1.w", "Bf16", tload.get(f"{vp}.norm1.weight"))
            w.add_tensor(f"vis{vl}.norm1.b", "Bf16", tload.get(f"{vp}.norm1.bias"))
            w.add_tensor(f"vis{vl}.norm2.w", "Bf16", tload.get(f"{vp}.norm2.weight"))
            w.add_tensor(f"vis{vl}.norm2.b", "Bf16", tload.get(f"{vp}.norm2.bias"))
            pack_mxfp8_cat(
                w,
                tload,
                f"vis{vl}.qkv",
                [f"{vp}.attn.q_proj", f"{vp}.attn.k_proj", f"{vp}.attn.v_proj"],
            )
            pack_mxfp8_cat(w, tload, f"vis{vl}.o", [f"{vp}.attn.proj"])
            pack_fused_nvfp4(
                w,
                tload,
                f"vis{vl}.fc1",
                [f"{vp}.mlp.fc1"],
                write_linear=False,
                write_swizzled=True,
            )
            w.add_tensor(f"vis{vl}.fc1.b", "Bf16", tload.get(f"{vp}.mlp.fc1.bias"))
            pack_mxfp8_cat(w, tload, f"vis{vl}.fc2", [f"{vp}.mlp.fc2"])

    cfg = {
        "num_hidden_layers": 52,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "sliding_window": 2048,
        "vocab_size": 202048,
        "max_position_embeddings": 1048576,
        "rope_theta": 500000.0,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "tie_word_embeddings": False,
        "layer_is_global": [(l % 4 == 3) for l in range(52)],
    }

    w.finish(cfg, include_dflash2=True, include_vision=bool(args.include_vision))
    tload.close()
    aload.close()
    sz = out_path.stat().st_size
    print(f"PACKED {out_path}: {sz/1024**3:.2f} GiB ({sz/1e9:.2f} GB) in {time.perf_counter()-t0:.2f}s ({len(w.entries)} entries)")


if __name__ == "__main__":
    main()
