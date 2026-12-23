import io
import json
import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import oracle

from oracle import (
    Batch,
    Reference,
    attend,
    causal,
    main,
    compare,
    expert_rows,
    ngram_ids,
    normalize,
    parse_prompts,
    recurrent,
    rotate,
    unpack,
)


class OracleTests(unittest.TestCase):
    device = os.environ.get("A100_ORACLE_DEVICE", "cpu")

    def test_projection_replay_checks_each_capture_bit(self):
        from oracle_projections import check_layer

        class Fixture:
            device = "cpu"

            def linear(self, x, name):
                if name.endswith("out_proj"):
                    return x[:, :2048]
                return x.repeat(1, 4 if name.endswith("in_proj_qkv") else 2)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            x = torch.arange(4096.).view(2, 2048)
            y = torch.arange(8192.).view(2, 4096)
            stages = {"attn": x, "gate": y, "qkv": x.repeat(1, 6), "proj": y[:, :2048]}
            for name, data in stages.items():
                (root / f"{name}-00.f32").write_bytes(oracle.encode(data))
            result = check_layer(Fixture(), root, 0)
            self.assertEqual(result["rows"], 2)
            self.assertEqual(sum(v["different"] for v in result["projections"].values()), 0)
            y.view(torch.int32)[1, 1] += 1
            (root / "gate-00.f32").write_bytes(oracle.encode(y))
            result = check_layer(Fixture(), root, 0)
            self.assertEqual(result["projections"]["out_proj"]["different"], 1)
            (root / "proj-00.f32").write_bytes(b"")
            with self.assertRaises(ValueError):
                check_layer(Fixture(), root, 0)

    def test_ranked_reduction_preserves_router_order_when_experts_are_grouped(self):
        x = torch.zeros(1, 1)
        ids = torch.tensor([[0, 2, 1]])
        scores = torch.ones(1, 3)

        def values(experts, rows):
            return torch.tensor([1.e9, -1.e9, 1.]).reshape_as(rows)

        self.assertEqual(float(expert_rows(x, scores, ids, values)), 1.)
        self.assertEqual(float(expert_rows(x, scores, ids, values, ranked=True)), 0.)

    def test_pr18_breaks_router_ties_by_lower_expert_id(self):
        logits = torch.zeros(1, 256)
        logits[:, 55:57] = 1.
        scores, ids = oracle.Pr18.route(logits)
        self.assertEqual(ids.tolist(), [[55, 56, 0, 1, 2, 3, 4, 5]])
        torch.testing.assert_close(scores, torch.tensor([[1., 1.] + [0.] * 6]).softmax(-1))

    def test_int8_scales_match_fp32_for_all_bf16_mantissas(self):
        values = torch.arange(128, 256, dtype=torch.float32)
        peaks = values[:, None]
        rows = torch.cat([peaks, values.expand(128, -1) / 2., -values.expand(128, -1) / 4.], -1)
        scales = torch.tensor([float(i) / 127. for i in values])[:, None]
        for weights in (True, False):
            expected = (rows / scales if weights else rows * scales.reciprocal()).round().to(torch.int8)
            quant, actual = oracle.int8_rows(rows.to(self.device), weights)
            torch.testing.assert_close(actual.cpu(), scales, atol=0., rtol=0.)
            torch.testing.assert_close(quant.cpu(), expected)

    def test_dense_activation_scale_clamps_to_smallest_normal_float(self):
        tiny = torch.finfo(torch.float32).tiny
        q, s = oracle.int8_rows(torch.tensor([[tiny, 0.]], device=self.device), False)
        self.assertEqual(float(s), tiny)
        self.assertEqual(q.tolist(), [[1, 0]])

    def test_int8_trace_records_selected_full_rows_in_original_order(self):
        prompts = [[1, 2], [3], [5, 6, 7]]
        with TemporaryDirectory() as directory:
            model = oracle.Int8(lambda _: torch.eye(4, dtype=torch.bfloat16), "cpu")
            model.trace = oracle.Trace(Path(directory), prompts, [0, 3], [0, 2], "cpu")
            x = torch.arange(24.).reshape(6, 4) - 9
            name = "linear_attn.in_proj_qkv"
            y = model.linear(x, oracle.PREFIX + "layers.0." + name)
            model.linear(x, oracle.PREFIX + "layers.1." + name)
            trace = model.trace.manifest
            self.assertEqual(trace["prompt_indices"], [0, 2])
            self.assertEqual(trace["lengths"], [2, 3])
            self.assertEqual(len(trace["files"]), 4)
            for suffix, expected in [("", y), (".input", x), (".q", oracle.int8_rows(x, False)[0]),
                                     (".scale", oracle.int8_rows(x, False)[1])]:
                filename = "trace-00-" + name + suffix + ".f32"
                meta = trace["files"][filename]
                self.assertEqual(meta["shape"], [5, expected.size(1)])
                raw = (Path(directory) / filename).read_bytes()
                self.assertEqual(raw, oracle.encode(expected[[0, 1, 3, 4, 5]]))
                self.assertEqual(oracle.digest(raw), meta["sha256"])
            with self.assertRaises(ValueError):
                oracle.Trace(Path(directory), prompts, [1], [3], "cpu")

    def test_int8_division_and_reciprocal_can_differ_at_midpoints(self):
        x = torch.tensor([[144., 72.], [150., 75.]], device=self.device)
        w, _ = oracle.int8_rows(x, True)
        a, _ = oracle.int8_rows(x, False)
        self.assertEqual(w.tolist(), [[127, 63], [127, 64]])
        self.assertEqual(a.tolist(), [[127, 64], [127, 63]])

    def test_int8_signed_row_quantization_and_round_even(self):
        x = torch.tensor([0., .5, -1.5, 2.5, -3.5, 126.5, -127.])
        source = torch.stack((x, -x / 4., torch.zeros_like(x)))
        for weights in (False, True):
            q, scales = oracle.int8_rows(source, weights)
            self.assertEqual(q.dtype, torch.int8)
            expected = torch.tensor([0, 0, -2, 2, -4, 126, -127], dtype=torch.int8)
            torch.testing.assert_close(q, torch.stack((expected, -expected, torch.zeros_like(expected))))
            torch.testing.assert_close(scales, torch.tensor([[1.], [.25], [1.]]))

    def test_int8_integer_dot_survives_fp32_precision_limit(self):
        q = torch.full((2, 3, 4096), 127, dtype=torch.int8)
        q[:, :, -1] = 2
        w = torch.stack((q[:, 0], -q[:, 1]), dim=1)
        dot = oracle.int8_dot(q.to(self.device), w.to(self.device))
        expected = 4095 * 127 ** 2 + 4
        self.assertEqual(dot.dtype, torch.int32)
        self.assertEqual(dot.tolist(), [[[expected, -expected]] * 3] * 2)

    def test_int8_checks_sensitive_and_quantized_projections_separately(self):
        w = torch.tensor([[1., 0., 0.]], dtype=torch.bfloat16)
        model = oracle.Int8(lambda _: w, "cpu")
        x = torch.tensor([[1.001, 127., 2.], [1.001, 31.75, 3.]])
        for name in ("lm_head", "a.self_attn.q_proj", "a.mlp.shared_expert.down_proj", "a.linear_attn.in_proj_z"):
            torch.testing.assert_close(model.linear(x, name), torch.ones(2, 1))
        for name in ("a.mlp.gate", "a.linear_attn.in_proj_a", "a.hc.input_mix_weight_up"):
            torch.testing.assert_close(model.linear(x, name), x[:, :1].bfloat16().float())
        torch.testing.assert_close(model.linear(x, "a.mlp.shared_expert_gate"), x[:, :1])
        scores, ids = model.route(torch.tensor([[1., 1., 1., 0., 0., 0., 0., 0., 0., 0.]]))
        self.assertEqual(ids.tolist(), [list(range(8))])
        self.assertAlmostEqual(float(scores.sum()), 1., places=6)

    def test_int8_experts_use_individual_scales(self):
        unit = torch.stack([torch.full((16, 16), k / 16) for k in (1, 2)]).bfloat16()
        weights = {"gate_up_proj": torch.cat((unit, unit), 1), "down_proj": unit}
        y = oracle.Int8(weights.__getitem__, "cpu").experts("", [1, 0], torch.ones(2, 1, 16))
        expected = torch.tensor([8. / (1. + math.exp(-2)), 1. / (1. + math.exp(-1))])
        torch.testing.assert_close(y[:, 0, 0], expected)

    def test_pr18_cpu_packer_rounds_bf16_maximum_once_in_fp32(self):
        for i in range(128, 256):
            x = torch.tensor(i / 128., dtype=torch.bfloat16, device=self.device)
            expected = torch.tensor(i / (128. * 384.))
            torch.testing.assert_close(oracle.matrix_scale(x).cpu(), expected, atol=0., rtol=0.)

    def test_pr18_packing_matches_independent_nearest_codebooks(self):
        def nearest(values, codebook):
            ordered = torch.tensor(codebook[::2] + codebook[1::2])
            return ordered[(values.abs().unsqueeze(-1) - ordered).abs().argmin(-1)].copysign(values)

        e4m3 = [i / 512. if i < 8 else (1. + i % 8 / 8.) * 2. ** (i // 8 - 7) for i in range(127)]
        e2m1 = [0., .5, 1., 1.5, 2., 3., 4., 6.]
        w = torch.randn(32, 128, generator=torch.Generator().manual_seed(771)).bfloat16()
        blocks = w.float().reshape(-1, 16)
        g = torch.tensor(float(blocks.abs().max()) / 384.)
        s = nearest(blocks.abs().amax(1, keepdim=True) / (6. * g), e4m3)
        expected = nearest(blocks * (s * g).reciprocal(), e2m1) * s
        w = w.to(self.device)
        actual = oracle.scaled_blocks(w, oracle.matrix_scale(w), matrix=True)
        torch.testing.assert_close(actual.cpu(), expected.reshape_as(w), atol=0., rtol=0.)

    def test_diagnostic_w4a16_bypasses_activation_rounding_only(self):
        w = torch.eye(1, 16, dtype=torch.bfloat16)
        w[0, 1] = .62
        model = oracle.Pr18(lambda _: w, "cpu", [[1] * 12], w4a16=True)
        x = torch.zeros(12, 16)
        x[:, 0], x[:, 1], x[:, 15] = .629, 1., 6.
        name = oracle.PREFIX + "layers.4.self_attn.q_proj"
        expected = (torch.tensor(.629).half().float() + 4. / 6.).expand(12, 1)
        torch.testing.assert_close(model.linear(x, name), expected)
        self.assertIn("diagnostic", " ".join(model.assumptions).lower())

    def test_pr18_chunk_rounding_and_short_prompt_recurrence(self):
        model = oracle.Pr18(None, "cpu", [[1] * 8, [2] * 7])
        q = torch.ones(2, 8, 1, 1)
        v = torch.zeros(2, 8, 2, 1)
        v[:, 0, :, 0] = torch.tensor([2.125, 2.001])
        v[:, 1, :, 0] = torch.tensor([2.125, 4.002])
        decay = torch.full((2, 8, 2), math.log(.25))
        rate = torch.full_like(decay, .5)
        y = model.delta(q, q, v, decay, rate)
        torch.testing.assert_close(y[0, :2, :, 0], torch.tensor([[1.0625, 1.], [1.1953125, 2.125]]))
        torch.testing.assert_close(y[1, :7], recurrent(q, q, v, decay, rate)[1, :7])

    def test_pr18_chunk_solve_matches_delta_rule_for_distinct_heads(self):
        gen = torch.Generator().manual_seed(312)
        model = oracle.Pr18(None, "cpu", [[1] * 33, [2] * 33])
        q, k = torch.randn(2, 2, 33, 2, 8, generator=gen)
        v = torch.randn(2, 33, 4, 8, generator=gen)
        decay = -torch.rand(2, 33, 4, generator=gen)
        rate = torch.rand(2, 33, 4, generator=gen)
        y = model.delta(q, k, v, decay, rate)
        gold = recurrent(q, k, v, decay, rate)
        self.assertLess(float((y - gold).norm() / gold.norm()), .008)
        v[:, 20:] += 100.
        torch.testing.assert_close(y[:, :20], model.delta(q, k, v, decay, rate)[:, :20])

    def test_pr18_rejects_unpacked_checkpoints_before_creating_output(self):
        name = oracle.PREFIX + "layers.0.mlp.experts.gate_up_proj"
        index = json.dumps({"weight_map": {name: "test"}}).encode()
        with patch("sys.stdin", io.StringIO('{"input_ids":[7]}')), patch("pathlib.Path.read_bytes", return_value=index):
            with self.assertRaisesRegex(ValueError, "requires the NVFP4"):
                main([".", "-", ".", "--math", "pr18"])

    def test_pr18_routed_down_uses_fp8_block_scales_without_checkpoint_input_scale(self):
        data = {}
        for kind in ("gate_proj", "up_proj", "down_proj"):
            stem = "0." + kind + "."
            data[stem + "weight"] = torch.full((16, 8), 0x22, dtype=torch.uint8)
            data[stem + "weight_scale"] = torch.ones(16, 1, dtype=torch.float8_e4m3fn)
            data[stem + "weight_scale_2"] = torch.tensor(1. / 16)
        model = oracle.Pr18(data.__getitem__, "cpu", [[1] * 9])
        x = torch.ones(1, 2, 16)
        y = model.experts("", [0], x, torch.tensor([[[9], [7]]]))
        small = torch.tensor(1. / (1. + math.exp(-1))).half().float().item()
        torch.testing.assert_close(y[0, :, 0], torch.tensor([.75, small]))

    def test_pr18_nibbles_round_even_at_every_midpoint(self):
        cases = [0., .25, .251, .749, .75, 1.25, 1.251, 1.749, 1.75, 2.5, 2.51, 3.49, 3.5, 5., 5.01, 19.]
        expected = [0., 0., .5, .5, 1., 1., 1.5, 1.5, 2., 2., 3., 3., 4., 4., 6., 6.]
        for sign in (-1., 1.):
            y = oracle.fp4(torch.tensor(cases) * sign)
            torch.testing.assert_close(y, torch.tensor(expected) * sign)
            self.assertEqual(y.signbit().tolist(), [sign < 0] * len(cases))

    def test_pr18_packer_uses_one_scale_across_rows_and_rounded_block_scales(self):
        w = torch.tensor([[384., 0.], [6.375, 7.125], [6 / 1024, 18 / 1024]]).repeat_interleave(16, 1)
        g = oracle.matrix_scale(w)
        self.assertEqual(float(g), 1.)
        self.assertEqual(float(oracle.matrix_scale(torch.zeros_like(w))), 1.)
        rounded = oracle.scaled_blocks(w, g, matrix=True)
        expected = torch.tensor([[384., 0.], [6., 7.5], [0., 16 / 1024]]).repeat_interleave(16, 1)
        torch.testing.assert_close(rounded, expected)
        self.assertEqual(float(oracle.matrix_scale(w * 2)), 2.)

    def test_pr18_activation_scales_cover_saturation_and_all_zero_rows(self):
        x = torch.tensor([[3000.], [0.]]).expand(-1, 16)
        for scale, peak in ((.0625, 168.), (1., 2688.), (x.abs().amax(-1, keepdim=True) / 2688, 3000.)):
            y, g = oracle.activation(x, torch.ones(2, 1, dtype=torch.bool), scale)
            torch.testing.assert_close(y * g, torch.tensor([[peak], [0.]]).expand_as(x))

    def test_pr18_uses_individual_prompt_lengths_and_exempts_sensitive_layers(self):
        prompts = [[1] * n for n in [7, 8, 9, 31, 32]]
        w = torch.eye(1, 16, dtype=torch.bfloat16)
        model = oracle.Pr18(lambda _: w, "cpu", prompts)
        x = torch.full((87, 16), 6.)
        x[:, 0] = .629
        rows = [0, 7, 15, 24, 55]
        fp16 = x[0, 0].half().item()
        bf16 = x[0, 0].bfloat16().item()
        for p in ("mlp.gate", "linear_attn.in_proj_a", "linear_attn.in_proj_b"):
            out = model.linear(x, oracle.PREFIX + "layers.3." + p)
            torch.testing.assert_close(out[rows, 0], torch.tensor([.629, bf16, bf16, bf16, bf16]))
        for p in ("self_attn.q_proj", "linear_attn.in_proj_z", "mlp.shared_expert.up_proj",
                  "mlp_hyper_connection.input_mix_weight_down"):
            out = model.linear(x, oracle.PREFIX + "layers.3." + p)
            torch.testing.assert_close(out[rows, 0], torch.tensor([fp16, fp16, .5, .5, .5]))
        for i, last in ((0, fp16), (1, .5)):
            up = model.linear(x, oracle.PREFIX + f"layers.{i}.attn_hyper_connection.input_mix_weight_up")
            torch.testing.assert_close(up[rows, 0], torch.tensor([fp16] * 4 + [last]))
        torch.testing.assert_close(model.linear(x[rows], "lm_head"), torch.full((5, 1), fp16))
        with self.assertRaises(ValueError):
            oracle.Pr18(lambda _: w, "cpu", [[1] * 64])

    def test_pr18_grouped_experts_keep_row_precision_across_permutations(self):
        x = torch.ones(4, 16)
        weights = torch.full((4, 2), .5)
        active = torch.tensor([[2, 0], [0, 1], [0, 2], [1, 0]])
        lengths = torch.tensor([[1], [19], [7], [32]])

        def project(ids, rows, lens):
            return rows * lens

        torch.testing.assert_close(expert_rows(x, weights, active, project, lengths), x * lengths)

    def test_pr18_attention_uses_per_head_scales_without_prompt_leakage(self):
        v = torch.tensor([[[448., -239.], [2., 1.]], [[224., 119.5], [0., 0.]]])
        expected = torch.tensor([[[448., -240.], [2., 1.]], [[224., 120.], [0., 0.]]])
        torch.testing.assert_close(oracle.fp8_cache(v), expected)
        prompts = [[1] * 33, [2]]
        b = Batch(prompts, "cpu")
        model = oracle.Pr18(None, "cpu", prompts)
        qkv = torch.zeros(34, 1, 2)
        v = b.ids.float().view(-1, 1, 1).expand_as(qkv).clone()
        v[32] = 34
        y = model.attention(qkv, qkv, v, b)
        torch.testing.assert_close(y[:, 0, 0], torch.tensor([1.] * 32 + [2., 2.]))

    def test_eval_input_is_never_silently_truncated(self):
        data = 'ready_s=3 device_bytes=1\n{"input_ids":[248044,27],"prompt_tokens":2,"ids":[16]}\n'
        self.assertEqual(parse_prompts(io.StringIO(data)), [[248044, 27]])
        for row in ('{"input_ids":[9],"prompt_tokens":10}', '{"input_ids":[]}', '{"input_ids":[248320]}',
                    '{"input_ids":[-1]}', '{"input_ids":[true]}', '{"ids":[1,2]}', '{}', 'nonsense'):
            with self.assertRaises(ValueError, msg=row):
                parse_prompts(io.StringIO(row))

    def test_unpack_byte_order_signed_zero_and_independent_scales(self):
        b = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2], dtype=torch.uint8)
        packed = torch.stack([b, b])
        scales = torch.tensor([[[1, 4]], [[2, 8]]], dtype=torch.float8_e4m3fn)
        out = unpack(packed, scales, torch.tensor([0.5, 0.125]))
        row = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
        torch.testing.assert_close(out[0, 0], torch.cat([.5 * row, 2 * row]))
        torch.testing.assert_close(out[1, 0], torch.cat([.25 * row, row]))
        self.assertTrue(out[1, 0, 8].signbit())

    def test_prompt_boundaries_and_wrapping_ngrams(self):
        eos = 248044
        prompts = [[10, 30, eos, 12, 43], [31, 41]]
        mult = [2 ** 62 + 123, 7890123, 2 ** 61 + 559]
        sizes = [113, 127, 131, 137]
        offsets = [0, 113, 240, 371]
        actual = ngram_ids(prompts, torch.tensor(mult), torch.tensor(sizes), torch.tensor(offsets))
        expected = []
        for row in prompts:
            history = [eos, eos]
            for token in row:
                prefix = token * mult[0] ^ history[-1] * mult[1]
                tri = prefix ^ history[-2] * mult[2]
                signed = [((v + 2 ** 63) % 2 ** 64) - 2 ** 63 for v in (prefix, prefix, tri, tri)]
                expected.append([v % n + off for v, n, off in zip(signed, sizes, offsets)])
                history = [eos, eos] if token == eos else history + [token]
        self.assertEqual(actual.tolist(), expected)

    def test_cross_shard_lexical_gather_and_fp8_global_scale(self):
        data = {"layer_multipliers": torch.tensor([1, 0, 0]),
                "ngram_heads_vocab_sizes": torch.tensor([3, 3]),
                "ngram_heads_offsets": torch.tensor([0, 3])}
        original = torch.arange(12.).view(6, 2)
        for nv in (False, True):
            for i, part in enumerate(original.chunk(3)):
                values = (part * 2).to(torch.float8_e4m3fn) if nv else part.bfloat16()
                data[f"ngram_embedding.shard_{i}.weight"] = values
            if nv:
                data["ngram_embedding.weight_scale"] = torch.tensor([.5])
            model = Reference(data.__getitem__, "cpu", torch.float32, nv)
            output = model.lexicon([[4, 8], [3]], "")
            torch.testing.assert_close(output, original[torch.tensor([[1, 4], [2, 5], [0, 3]])].flatten(1))

    def test_group_norm_is_invariant_to_the_other_stream(self):
        x = torch.tensor([[3., 4., 0., 0., 2., -2., 2., -2.]])
        w = torch.tensor([0., 1., 0., 0., -1., 0., 0., 0.])
        expected = torch.tensor([[1.2, 3.2, 0., 0., 0., -1., 1., -1.]])
        torch.testing.assert_close(normalize(x, w, 4), expected)

    def test_dilated_filter_is_causal_and_segmented(self):
        b = Batch([[9, 3, 2, 1, 4], [7, 8], [2]], 'cpu')
        x = b.ids.float().unsqueeze(-1)
        w = torch.tensor([[[2., 3., 4.]]])
        y = causal(x, w, b, 2)
        expected = torch.tensor([36., 12., 35., 13., 40., 28., 32., 8.])
        torch.testing.assert_close(y.squeeze(1), torch.nn.functional.silu(expected))
        self.assertEqual(x[b.last].flatten().tolist(), [4., 8., 2.])

    def test_scalar_delta_rule_and_grouped_value_heads(self):
        q = k = torch.full((1, 2, 1, 1), 2.)
        v = torch.tensor([[[[2.], [4.]], [[6.], [8.]]]])
        log_decay = torch.full((1, 2, 2), math.log(.25))
        rate = torch.full_like(log_decay, .5)
        out = recurrent(q, k, v, log_decay, rate)
        torch.testing.assert_close(out.flatten(), torch.tensor([1., 2., 3.125, 4.25]), atol=2e-6, rtol=2e-6)

    def test_rotary_pairs_and_causal_attention(self):
        q = torch.zeros(3, 4, 96)
        q[..., 0], q[..., 32], q[..., 67] = 1., 2., 3.
        rot = rotate(q, torch.tensor([0, 1, 2]))
        self.assertEqual(rot[0, 0].tolist(), q[0, 0].tolist())
        self.assertAlmostEqual(rot[1, 2, 0].item(), math.cos(1.) - 2 * math.sin(1.), places=6)
        self.assertAlmostEqual(rot[1, 2, 32].item(), math.sin(1.) + 2 * math.cos(1.), places=6)
        self.assertEqual(rot[2, 3, 67].item(), 3.)
        b = Batch([[2, 6], [13]], 'cpu')
        v = torch.tensor([[[2., 3.]], [[6., 5.]], [[13., 15.]]])
        y = attend(torch.zeros(3, 2, 2), torch.zeros_like(v), v, b)
        torch.testing.assert_close(y, torch.tensor([[2., 3.], [4., 4.], [13., 15.]])[:, None].repeat(1, 2, 1))

    def test_expert_assignment_keeps_route_weights_and_order(self):
        x = torch.tensor([[3., -2.], [1., 2.], [0., 1.]])
        active = torch.tensor([[1, 2], [0, 2], [2, 1]])
        weights = torch.tensor([[.2, .8], [.5, .5], [.9, .1]])
        def experts(ids, rows):
            return rows * (torch.tensor(ids)[:, None, None] + 1)
        y = expert_rows(x, weights, active, experts)
        torch.testing.assert_close(y, x * torch.tensor([[2.8], [2.0], [2.9]]))

    def test_hyper_connection_uses_four_streams_and_separate_injection(self):
        w = {"hc_norm.weight": torch.zeros(8), "input_mix_weight_down.weight": torch.zeros(1, 8),
             "input_mix_weight_up.weight": torch.zeros(8, 1), "block_inject_weight.weight": torch.zeros(4, 8)}
        model = Reference(w.__getitem__, "cpu", torch.float32, False)
        x = torch.tensor([[3., 4., -4., 3., 4., 3., 3., -4.]])
        mixed, inject = model.mix(x, "", True)
        torch.testing.assert_close(mixed, torch.tensor([[6. / math.sqrt(800), 6. / math.sqrt(800)]]))
        torch.testing.assert_close(inject, torch.ones(1, 4))

    def test_routed_weights_match_between_original_and_scaled_format(self):
        x = torch.ones(2, 3, 16)
        w = {}
        for kind in ("gate_proj", "up_proj", "down_proj"):
            for e in (0, 1):
                stem = f"{e}.{kind}."
                w[stem + "weight"] = torch.full((16, 8), 0x22, dtype=torch.uint8)
                w[stem + "weight_scale"] = torch.ones((16, 1), dtype=torch.float8_e4m3fn)
                w[stem + "weight_scale_2"] = torch.tensor((e+1) / 16)
        unit = torch.stack([torch.full((16, 16), k / 16) for k in (1, 2)])
        w["gate_up_proj"] = torch.cat((unit, unit), 1)
        w["down_proj"] = unit
        results = [Reference(w.__getitem__, "cpu", torch.float32, kind).experts("", [1, 0], x)
                   for kind in (False, True)]
        torch.testing.assert_close(*results)
        self.assertAlmostEqual(results[0][0, 0, 0].item(), 8 / (1 + math.exp(-2)), places=5)

    def test_malformed_inputs_fail_before_invoking_cuda(self):
        with self.assertRaises(ValueError):
            main([".", "-", ".", "--threads", "0"])

    def test_top_ten_boundary_ties_resolve_to_the_lower_token_id(self):
        ref = torch.zeros(1, 4096)
        ref[:, -9:] = 1.
        measured = ref.clone()
        measured[0, 0] = .5
        self.assertEqual(compare(ref, measured)["top10_overlap"], 1.)
        measured[0, 0], measured[0, 9] = 0., .5
        self.assertEqual(compare(ref, measured)["top10_overlap"], .9)

    def test_directional_distribution_comparison_uses_full_vocabulary(self):
        ref = torch.tensor([[3., 1., -1.], [.1, 3., -2.]])
        measured = ref + 2
        d = compare(ref, measured)
        self.assertAlmostEqual(d['mean_kl_nats'], 0., places=10)
        self.assertEqual(d['top1_agreement'], 1.)
        self.assertEqual(d['rows'], 2)
        self.assertAlmostEqual(d['rmse'], 2., places=6)
        with self.assertRaises(ValueError):
            compare(ref, torch.full_like(ref, float('nan')))
        with self.assertRaises(ValueError):
            compare(ref, measured[0])


if __name__ == '__main__':
    unittest.main()
