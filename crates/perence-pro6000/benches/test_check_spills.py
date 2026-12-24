import unittest

from check_spills import audit


def ptxas(name, stores=0, loads=0):
    return [
        f"ptxas info    : Compiling entry function '{name}' for 'sm_120a'",
        f"ptxas info    : Function properties for {name}",
        f"    0 bytes stack frame, {stores} bytes spill stores, {loads} bytes spill loads",
        "ptxas info    : Used 128 registers, used 0 barriers",
    ]


def sass(name, operation="LDG.E.128 R0, [R4.64]"):
    return [f"        Function : {name}", f"        /*1840*/   {operation} ; /* 0x0123456789ab */"]


class SpillAudit(unittest.TestCase):
    def test_instructions_and_local_symbols_are_distinct(self):
        result = audit(ptxas("a") + ptxas("STL"), sass("STL", "LDS.64 R2, [R1]") + sass("a", "BRA LDL"), 2)
        self.assertEqual(result["kernels"], 2)
        self.assertFalse(result["errors"])

    def test_direct_dependency_wait_precedes_every_global_read(self):
        direct = ("moe_router_top8_256_fast_hist_v13_sm120", "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120",
                  "moe_nvfp4_down_shared_gated_reduce_v14_sm120")
        log = [line for kernel in direct for line in ptxas(kernel)]
        good = [line for kernel in direct for line in sass(kernel, "ACQBULK") + sass(kernel)[1:]]
        self.assertFalse(audit(log, good, 3, direct_pdl=True)["errors"])
        for i, kernel in enumerate(direct):
            for op in ("LDG.E.128.CONSTANT R32, desc[UR10][R22.64]", "@!P1 LDGSTS.E.128 [R2], [R4.64]"):
                code = good.copy()
                code.insert(3 * i + 1, sass(kernel, op)[1])
                self.assertFalse(audit(log, code, 3)["errors"])
                result = audit(log, code, 3, direct_pdl=True)
                self.assertIn(kernel, result["errors"][0])
                self.assertIn("ACQBULK", result["errors"][0])
            for replace in ("NOP", "@P0 ACQBULK"):
                code = good.copy()
                code[3 * i + 1] = sass(kernel, replace)[1]
                self.assertTrue(audit(log, code, 3, direct_pdl=True)["errors"])
        self.assertTrue(audit(log[4:], good[3:], 2, direct_pdl=True)["errors"])

    def test_projected_gate_pair_requires_both_symbols_and_an_early_wait(self):
        projected = ("moe_router_top8_projected_pro6000_sm120a", "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120",
                     "moe_nvfp4_down_projected_pro6000_sm120a")
        logs = [line for name in projected for line in ptxas(name)]
        code = [line for name in projected for line in sass(name, "ACQBULK") + sass(name)[1:]]
        self.assertFalse(audit(logs, code, direct_pdl=True)["errors"])
        for i in (0, 1, 2):
            early = code.copy()
            early[3 * i + 1], early[3 * i + 2] = early[3 * i + 2], early[3 * i + 1]
            self.assertTrue(audit(logs, early, direct_pdl=True)["errors"])
            some = logs[:4 * i] + logs[4 * (i + 1):]
            body = code[:3 * i] + code[3 * (i + 1):]
            self.assertTrue(audit(some, body, direct_pdl=True)["errors"])

    def test_grouped_and_prefill_images_cannot_read_router_metadata_before_the_wait(self):
        direct = ("moe_router_top8_projected_pro6000_sm120a", "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120",
                  "moe_nvfp4_down_projected_pro6000_sm120a")
        logs = [line for name in direct for line in ptxas(name)]
        prologue = [line for name in direct for line in sass(name, "ACQBULK") + sass(name)[1:]]
        for name in (
            "moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a",
            "moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a",
            "moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120",
            "moe_w4a4_tma_down_reduce_m16_v34_sm120",
            "moe_nvfp4_down_atomic_pair_pro6000_sm120a",
            "moe_nvfp4_gate_up_swiglu_v33_sm120",
            "moe_plan_two_widths_pro6000_sm120a",
            "shared_down_bf16_tc_gated_v34_sm120",
        ):
            first = "/*00b0*/ LDG.E.CONSTANT R4, desc[UR10][R4.64+0x3fc] ;"
            wait = "/*00c0*/ ACQBULK ;"
            log = logs + ptxas(name)
            entry = prologue + [f"Function : {name}"]
            self.assertFalse(audit(log, entry + [wait, first], direct_pdl=True)["errors"])
            for invalid in ([first, wait], [first], ["@P0 ACQBULK ;", first]):
                errors = audit(log, entry + invalid, direct_pdl=True)["errors"]
                self.assertTrue(any(name in message and "ACQBULK" in message for message in errors))

    def test_actual_spill_counts_are_fatal_even_without_warnings(self):
        for stores, loads in [(4, 0), (0, 4), (8, 8)]:
            result = audit(ptxas("gate", stores, loads), sass("gate"))
            self.assertTrue(result["errors"])
            self.assertEqual((result["spill_stores"], result["spill_loads"]), (stores, loads))

    def test_predicated_and_wide_local_operations_are_fatal(self):
        for op in ["STL [R1], R6", "LDL.64 R2, [R1]", "@P0 LDL.LU.128 R2, [R1]", "@!P0 STL.U8 [R1+0x4], R2"]:
            result = audit(ptxas("a") + ptxas("b"), sass("a") + sass("b", op))
            self.assertTrue(result["errors"])
            self.assertEqual(result["local_ops"], 1)
            self.assertIn("b", result["errors"][0])

    def test_missing_entry_cannot_be_hidden_by_spill_counts_or_duplicate_names(self):
        for log, code in [
            (ptxas("a") + ptxas("b")[1:], sass("a") + sass("b")),
            (ptxas("a") + ptxas("b"), sass("a") + sass("a")),
            (ptxas("a") + ptxas("a"), sass("a") + sass("b")),
            (ptxas("a") + ptxas("b"), sass("a")),
        ]:
            self.assertTrue(audit(log, code)["errors"])

    def test_encoding_lines_are_skipped_without_dropping_predicates_or_bundles(self):
        code = sass("a") + [
            " " * 120 + "/* 0x000e100000000000 */",
            "   /* 10C0 */ { @!P2 STL.U16 [R3], R2 ;",
            " " * 120 + "/* 0x000e100000000000 */",
            "   @P2 LDL.128 R2, [R3] ;",
        ]
        result = audit(ptxas("a"), code)
        self.assertEqual(result["instructions"], 3)
        self.assertEqual(result["local_ops"], 2)

    def test_warning_preceding_entry_is_fatal_without_double_counting_bytes(self):
        warning = "ptxas warning : Registers are spilled to local memory in function 'a', 8 bytes spill stores, 8 bytes spill loads"
        result = audit([warning] + ptxas("a", 8, 8), sass("a"))
        self.assertTrue(result["errors"])
        self.assertEqual((result["spill_stores"], result["spill_loads"]), (8, 8))
        self.assertTrue(audit([warning] + ptxas("a"), sass("a"))["errors"])

    def test_empty_mismatched_or_incomplete_input_never_passes(self):
        for log, code, expected in [
            ([], [], None),
            (ptxas("a"), sass("a"), 2),
            (ptxas("a")[:-2], sass("a"), None),
            (ptxas("a"), sass("b"), None),
            (ptxas("a"), sass("a")[:1], None),
            (ptxas("a") + ptxas("a"), sass("a"), None),
            (ptxas("a"), sass("a") + sass("extra"), None),
            (ptxas("a"), sass("a") + sass("a"), None),
            (ptxas("a") + ["ptxas fatal : malformed assembly"], sass("a"), None),
        ]:
            self.assertTrue(audit(log, code, expected)["errors"])


if __name__ == "__main__":
    unittest.main()
