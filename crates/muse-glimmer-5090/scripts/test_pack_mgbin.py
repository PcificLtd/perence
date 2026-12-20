import json
import pathlib
import struct
import sys
import tempfile
import unittest

import torch

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import pack_mgbin


class FakeLoader:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.tensors = tensors

    def get(self, key: str) -> torch.Tensor:
        return self.tensors[key]

    def has(self, key: str) -> bool:
        return key in self.tensors


class PackMgBinTests(unittest.TestCase):
    def test_writer_single_pass_no_payload_tmp(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "model.mgbin"
            w = pack_mgbin.MgBinWriter(out)
            self.assertFalse(
                out.with_suffix(".payload.tmp").exists(),
                "MgBinWriter must not create .payload.tmp double-write file",
            )
            t = torch.arange(16, dtype=torch.uint8).view(4, 4)
            w.add_tensor("sample.w", "U8", t)
            w.finish({"version": 1}, include_dflash2=False, include_vision=False)
            self.assertTrue(out.exists())
            raw = out.read_bytes()
            self.assertEqual(raw[:8], pack_mgbin.MGBIN_MAGIC)
            hdr_len = struct.unpack("<Q", raw[8:16])[0]
            manifest = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
            self.assertEqual(manifest["data_offset"], pack_mgbin.DATA_ALIGN)
            self.assertEqual(manifest["entries"][0]["name"], "sample.w")
            off = pack_mgbin.DATA_ALIGN + manifest["entries"][0]["offset"]
            self.assertEqual(raw[off : off + 16], bytes(range(16)))

    def test_pack_mxfp8_emits_schema_aligned_swizzled_dtype(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "vis.mgbin"
            w = pack_mgbin.MgBinWriter(out)
            loader = FakeLoader(
                {
                    "k.weight": torch.zeros((128, 128), dtype=torch.uint8),
                    "k.weight_scale_inv": torch.ones((128, 4), dtype=torch.uint8),
                }
            )
            pack_mgbin.pack_mxfp8_cat(w, loader, "vis0.qkv", ["k"], device="cpu")
            w.finish({}, include_dflash2=False, include_vision=True)
            dtypes = {e["name"]: e["dtype"] for e in w.entries}
            self.assertEqual(dtypes["vis0.qkv.s_swz"], "Mxfp8ScalesSwizzled")

    def test_pack_fused_nvfp4_can_omit_unused_linear_scales(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "fc1.mgbin"
            w = pack_mgbin.MgBinWriter(out)
            loader = FakeLoader(
                {
                    "fc1.weight": torch.zeros((128, 64), dtype=torch.uint8),
                    "fc1.weight_scale": torch.ones((128, 8), dtype=torch.uint8),
                    "fc1.weight_scale_2": torch.tensor([1.0], dtype=torch.float32),
                }
            )
            pack_mgbin.pack_fused_nvfp4(
                w,
                loader,
                "vis0.fc1",
                ["fc1"],
                write_linear=False,
                write_swizzled=True,
                device="cpu",
            )
            w.finish({}, include_dflash2=False, include_vision=True)
            names = [e["name"] for e in w.entries]
            self.assertEqual(names, ["vis0.fc1.w", "vis0.fc1.s_swz"])


if __name__ == "__main__":
    unittest.main()
