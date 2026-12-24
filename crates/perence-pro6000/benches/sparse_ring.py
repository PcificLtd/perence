import json
import sys

import torch

import expert_tiles


def verify(reference, candidate, slots, rows):
    device = "cuda"
    bf = torch.bfloat16
    capacity = 4 * slots + 512
    guard = 256
    q_norm, k_norm = torch.randn(2, 128, device=device, dtype=bf)
    raw = torch.full((capacity, 128), 5, device=device, dtype=bf)
    ring = torch.full((slots + 2 * guard, 128), 5, device=device, dtype=bf)
    pool = torch.zeros((2, capacity // 4, 128), device=device, dtype=torch.uint8)
    scales = torch.zeros((2, capacity // 4), device=device)
    pos = 0
    checked = 0
    for count, accept in rows:
        assert 1 <= accept <= count <= slots - 3 and pos + count <= capacity
        vals = torch.randn(count, 640, device=device)
        positions = torch.arange(pos, pos + count, device=device, dtype=torch.int32)
        idx = torch.empty(2, count, 512, dtype=bf, device=device)
        for i, (module, name, buf, extra) in enumerate((
            (reference, "qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120", raw, []),
            (candidate, "qsa_indexer_prep_pool_mrope3d_fp8_ring_sm120", ring[guard:-guard], [slots - 1]),
        )):
            module.call(name, count, 128, vals, q_norm, k_norm, positions, positions, positions,
                        None, idx[i], buf, pool[i], scales[i], capacity, 1e-6, count, *extra)()
        for name, pair in (("queries", idx), ("pooled keys", pool), ("scales", scales)):
            if not torch.equal(pair[0], pair[1]):
                raise ValueError(f"{name} changed at position {pos}, chunk {count}")
        if not torch.equal(raw[positions.long()], ring[guard + (positions.long() & (slots - 1))]):
            raise ValueError(f"raw keys changed at position {pos}, chunk {count}")
        if not (ring[:guard].eq(5).all() and ring[-guard:].eq(5).all()):
            raise ValueError("raw buffer guard overwritten")
        pos += accept
        checked += count
    print(json.dumps(dict(slots=slots, steps=len(rows), checked=checked, accepted=pos, bit_exact=True)))


if __name__ == "__main__":
    expert_tiles.torch = torch
    torch.manual_seed(51303)
    torch.empty(1, device="cuda")
    ref, pro = (expert_tiles.Module(path) for path in sys.argv[1:3])
    verify(ref, pro, 16, [(n, k) for n in range(1, 9) for k in range(1, n + 1)] * 2)
    verify(ref, pro, 16384, [(10240, 10240), (6141, 6141), (8, 1), (7, 2), (10240, 10240),
                             (6143, 6143), (14, 14), (16381, 16381), (8, 1), (1, 1)])
