use muse_glimmer_5090::cpu_ref::{
    apply_output_multiplier_and_softcap, dflash2_dynamic_conv2, rms_norm, rope_apply_inplace,
    sigmoid, silu,
};
use muse_glimmer_5090::green_ctx_scheduler::{
    GreenCtxSchedulerBank, MixedDispatchMode, OverlapDecisionInputs, SmPartitionProfile,
};
use muse_glimmer_5090::l2_arena::{
    ColdWeightCachePolicy, L2ArenaConfig, L2ResidencyDirective, plan_muse_l2_residency,
};
use muse_glimmer_5090::mgbin_format::{
    MGBIN_MAGIC, e2m1_nibble_to_f32, f32_to_e2m1_nibble, f32_to_fp8_e4m3, fp8_e4m3_to_f32,
};
use muse_glimmer_5090::model_config::{
    DFLASH2_BLOCK_SIZE, DFLASH2_KV_HEADS, DFLASH2_NUM_LAYERS, DFLASH2_TARGET_LAYER_IDS,
    KvCacheDType, MuseGlimmerConfig, ReasoningEffort, SWA_WINDOW, parse_atem_tool_calls,
    render_chat_prompt, split_muse_stream_output,
};
use muse_glimmer_5090::vram_planner::{
    ContextPreset, Muse5090VramRequest, plan_muse5090_vram,
};
use muse_glimmer_5090::ws_wire::{
    WsOpcode, decode_client_frame, encode_server_frame, encode_server_text_frame,
};
use muse_glimmer_5090::{
    RTX5090_HW_MAX_PERSISTING_L2_BYTES, RTX5090_L2_BYTES, RTX5090_SM_COUNT,
    RTX5090_TOTAL_VRAM_BYTES,
};

#[test]
fn tdd_muse_config_matches_real_hf_json() {
    let cfg = MuseGlimmerConfig::muse_glimmer_1_5_30b();
    assert_eq!(cfg.num_hidden_layers, 52);
    assert_eq!(cfg.hidden_size, 6656);
    assert_eq!(cfg.intermediate_size, 19968);
    assert_eq!(cfg.num_attention_heads, 32);
    assert_eq!(cfg.num_key_value_heads, 2);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.sliding_window, SWA_WINDOW);
    assert_eq!(cfg.vocab_size, 202_048);
    assert_eq!(cfg.max_position_embeddings, 1_048_576);
    assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-12);
    assert!((cfg.post_norm_eps - 1e-8).abs() < 1e-12);
    assert!((cfg.qk_scale_factor - 3.87).abs() < 1e-6);
    assert!((cfg.output_multiplier - 0.196_116_135_138_184_04).abs() < 1e-9);
    assert!((cfg.final_logit_softcapping - 20.0).abs() < 1e-6);
    assert!(!cfg.tie_word_embeddings);
    assert_eq!(cfg.num_global_nope_layers(), 13);
    assert_eq!(cfg.num_swa_layers(), 39);
    for l in 0..52 {
        let is_global = l % 4 == 3;
        assert_eq!(cfg.is_global_layer(l), is_global);
        assert_eq!(cfg.layer_rope_theta(l), if is_global { 0.0 } else { 500_000.0 });
    }
    assert_eq!(DFLASH2_NUM_LAYERS, 5);
    assert_eq!(DFLASH2_KV_HEADS, 8);
    assert_eq!(DFLASH2_BLOCK_SIZE, 16);
    assert_eq!(DFLASH2_TARGET_LAYER_IDS, [1, 13, 25, 37, 49]);
    assert_eq!(ReasoningEffort::Low.token_budget(), 8);
    assert_eq!(ReasoningEffort::Medium.token_budget(), 32);
    assert_eq!(ReasoningEffort::High.token_budget(), 256);
    assert_eq!(ReasoningEffort::XHigh.token_budget(), 512);
}

#[test]
fn tdd_vram_planner_fits_1m_context_in_fp8_never_4bit_kv() {
    let plan_1m = plan_muse5090_vram(Muse5090VramRequest {
        total_vram_bytes: RTX5090_TOTAL_VRAM_BYTES,
        model_weights_bytes: 19_271_653_736,
        max_seq_len: ContextPreset::Ctx1M.tokens(),
        max_concurrent_slots: 64,
        kv_dtype: KvCacheDType::Fp8E4M3,
        swa_dtype: KvCacheDType::Fp8E4M3,
        enable_dflash2: true,
        enable_vision_scratch: true,
    })
    .expect("1M x 64 FP8 KV must fit on 32 GiB RTX 5090");

    assert!(plan_1m.unified_elastic_vmm);
    assert_eq!(plan_1m.kv_dtype, KvCacheDType::Fp8E4M3);
    assert_eq!(
        plan_1m.swa_ring_bytes_per_slot,
        59 * 1024 * 1024 + 39 * 2 * 2048 * 2 * 4 + 5 * 2 * 2048 * 8 * 4
    );
    assert!(plan_1m.total_committed_bytes <= RTX5090_TOTAL_VRAM_BYTES);

    let plan_256k = plan_muse5090_vram(Muse5090VramRequest {
        total_vram_bytes: RTX5090_TOTAL_VRAM_BYTES,
        model_weights_bytes: 19_271_653_736,
        max_seq_len: ContextPreset::Ctx256K.tokens(),
        max_concurrent_slots: 32,
        kv_dtype: KvCacheDType::Fp8E4M3,
        swa_dtype: KvCacheDType::Bf16,
        enable_dflash2: true,
        enable_vision_scratch: true,
    })
    .expect("256K x 32 BF16 SWA + FP8 global must fit on 32 GiB RTX 5090");
    assert_eq!(plan_256k.swa_ring_bytes_per_slot, 118 * 1024 * 1024);
    assert!(plan_256k.free_vram_bytes >= 5 * 1024 * 1024 * 1024);
}

#[test]
fn tdd_batch_dflash_plan_and_low_stall_prefill_caps() {
    use muse_glimmer_5090::live_gpu_ffi::{
        adaptive_prefill_chunk_cap_at_pos, batched_dflash_k_for_slots, snap_tc_bdf_k,
    };
    assert_eq!(snap_tc_bdf_k(15), 15);
    assert_eq!(snap_tc_bdf_k(14), 11);
    assert_eq!(snap_tc_bdf_k(10), 7);
    assert_eq!(snap_tc_bdf_k(9), 7);
    assert_eq!(snap_tc_bdf_k(5), 3);
    assert_eq!(snap_tc_bdf_k(4), 3);
    assert_eq!(snap_tc_bdf_k(2), 1);
    assert_eq!(snap_tc_bdf_k(0), 0);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 0), 4_032);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(2, 0), 128);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(4, 0), 128);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(16, 0), 128);
    assert_eq!(batched_dflash_k_for_slots(1, 16), 0);
    assert_eq!(batched_dflash_k_for_slots(2, 16), 15);
    assert_eq!(batched_dflash_k_for_slots(3, 16), 15);
    assert_eq!(batched_dflash_k_for_slots(4, 16), 15);
    assert_eq!(batched_dflash_k_for_slots(5, 16), 11);
    assert_eq!(batched_dflash_k_for_slots(6, 16), 7);
    assert_eq!(batched_dflash_k_for_slots(7, 16), 7);
    assert_eq!(batched_dflash_k_for_slots(8, 16), 7);
    assert_eq!(batched_dflash_k_for_slots(9, 16), 3);
    assert_eq!(batched_dflash_k_for_slots(13, 16), 3);
    assert_eq!(batched_dflash_k_for_slots(16, 16), 3);
    assert_eq!(batched_dflash_k_for_slots(17, 16), 0);
    for c in 2..=16 {
        let k = batched_dflash_k_for_slots(c, 16);
        assert!(k >= 3, "c={c} k={k}");
        assert!(c * (k + 1) <= 64, "c={c} k={k}");
        assert_eq!((k + 1) % 4, 0, "c={c} k={k}");
    }
}

#[test]
fn tdd_l2_arena_pins_both_swa_rings_at_c1() {
    let cfg = L2ArenaConfig::default();
    assert_eq!(cfg.total_l2_bytes, RTX5090_L2_BYTES);
    assert_eq!(
        cfg.effective_persisting_cap_bytes(),
        RTX5090_HW_MAX_PERSISTING_L2_BYTES
    );

    let c1 = plan_muse_l2_residency(&cfg, 1, 39 * 1024 * 1024, 20 * 1024 * 1024, 0);
    assert_eq!(
        c1,
        L2ResidencyDirective::PinTargetAndDraftSwa {
            target_swa_bytes: 39 * 1024 * 1024,
            draft_swa_bytes: 20 * 1024 * 1024,
            cold_weights: ColdWeightCachePolicy::EvictFirst,
        }
    );

    let c4 = plan_muse_l2_residency(&cfg, 4, 39 * 1024 * 1024, 20 * 1024 * 1024, 64 * 1024 * 1024);
    assert_eq!(
        c4,
        L2ResidencyDirective::PinSharedPrefixGlobalKv {
            bytes: 60 * 1024 * 1024,
            cold_weights: ColdWeightCachePolicy::EvictFirst,
        }
    );
}

#[test]
fn tdd_green_ctx_170_sm_splits_are_8sm_aligned() {
    let mut bank = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX5090_SM_COUNT);
    let light = bank.slot_for(SmPartitionProfile::LightMixed);
    let heavy = bank.slot_for(SmPartitionProfile::HeavyMixed);
    let mega = bank.slot_for(SmPartitionProfile::MegaPrefillMixed);
    assert_eq!((light.compute_sms, light.decode_sms), (40, 130));
    assert_eq!((heavy.compute_sms, heavy.decode_sms), (64, 106));
    assert_eq!((mega.compute_sms, mega.decode_sms), (80, 90));
    for s in [light, heavy, mega] {
        assert_eq!(s.compute_sms % 8, 0);
        assert_eq!(s.compute_sms + s.decode_sms, 170);
    }

    assert_eq!(
        bank.decide(OverlapDecisionInputs {
            active_decode_slots: 0,
            prefill_tokens: 4096,
            has_vision_vit: false,
        }),
        MixedDispatchMode::FullGpuSolo
    );
    assert_eq!(
        bank.decide(OverlapDecisionInputs {
            active_decode_slots: 1,
            prefill_tokens: 256,
            has_vision_vit: false,
        }),
        MixedDispatchMode::RaggedInline
    );
    assert_eq!(
        bank.decide(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 8192,
            has_vision_vit: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::LightMixed)
    );
}

#[test]
fn tdd_mgbin_quant_primitives_roundtrip() {
    assert_eq!(&MGBIN_MAGIC, b"MGBIN001");
    for code in 0u8..16 {
        let v = e2m1_nibble_to_f32(code);
        let back = f32_to_e2m1_nibble(v);
        if v == 0.0 {
            assert_eq!(back, 0);
        } else {
            assert_eq!(back, code);
        }
    }
    for v in [-448.0f32, -16.0, -1.5, 0.0, 0.25, 1.0, 12.0, 448.0] {
        let b = f32_to_fp8_e4m3(v);
        let r = fp8_e4m3_to_f32(b);
        assert!((r - v).abs() <= v.abs() * 0.125 + 1e-4);
    }
}

#[test]
fn tdd_cpu_ref_math_and_softcap() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let w = [1.0f32; 4];
    let y = rms_norm(&x, &w, 1e-5);
    let mean_sq = y.iter().map(|v| v * v).sum::<f32>() / 4.0;
    assert!((mean_sq - 1.0).abs() < 1e-4);
    let y_unit = rms_norm(&x, &[], 1e-5);
    assert!((y_unit[0] - y[0]).abs() < 1e-6);

    assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
    assert!((silu(0.0) - 0.0).abs() < 1e-6);

    let big = apply_output_multiplier_and_softcap(1000.0, 0.196_116_13, 20.0);
    assert!((big - 20.0).abs() < 1e-3);
    let zero = apply_output_multiplier_and_softcap(0.0, 0.196_116_13, 20.0);
    assert!(zero.abs() < 1e-6);

    let mut q = [1.0f32, 0.0, 0.0, 1.0];
    rope_apply_inplace(&mut q, 0, 500_000.0);
    assert!((q[0] - 1.0).abs() < 1e-6 && q[1].abs() < 1e-6);
    rope_apply_inplace(&mut q, 1, 500_000.0);
    assert!((q[0] - 1.0f32.cos()).abs() < 1e-5);

    let x_prev = vec![1.0f32; 16];
    let x_curr = vec![2.0f32; 16];
    let k0 = [0.25f32];
    let k1 = [0.75f32];
    let conv_out = dflash2_dynamic_conv2(&x_prev, &x_curr, &k0, &k1, 16);
    assert!((conv_out[0] - 1.75).abs() < 1e-6);
}

#[test]
fn tdd_chat_template_atem_tools_and_reasoning_split() {
    let prompt = render_chat_prompt(
        &[
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": "Hi"}),
        ],
        None,
        ReasoningEffort::Medium,
        true,
    );
    assert!(prompt.contains("You are an open source large language model trained by Meta Superintelligence Labs"));
    assert!(prompt.contains("Knowledge cutoff: 2026-02-28."));
    assert!(prompt.contains("Reasoning strength: 32."));
    assert!(prompt.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
    assert!(prompt.ends_with("<|start|>assistant"));

    let raw = "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"cmd\">ls -la</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    let (reasoning, visible, tools) = split_muse_stream_output(raw);
    assert_eq!(reasoning, "plan");
    assert_eq!(visible, "");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "bash");
    assert_eq!(tools[0].arguments["cmd"], "ls -la");

    let parsed = parse_atem_tool_calls(
        "<atem:function_calls><atem:invoke name=\"read\"><atem:parameter name=\"path\">a.rs</atem:parameter></atem:invoke></atem:function_calls>",
    );
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].name, "read");

    use muse_glimmer_5090::model_config::{MuseStreamSplitter, StreamDelta};
    let mut splitter = MuseStreamSplitter::new();
    let mut r_out = String::new();
    let mut v_out = String::new();
    for ch in [
        "to=se",
        "lf<|mess",
        "age|>plan ",
        "step<|eom|><|st",
        "art|>assistant to=us",
        "er<|message|>ORBIT-",
        "9173<|eot|>",
    ] {
        for d in splitter.push(ch) {
            match d {
                StreamDelta::Reasoning(s) => r_out.push_str(&s),
                StreamDelta::Visible(s) => v_out.push_str(&s),
                StreamDelta::ToolCall(_) => panic!("unexpected tool call"),
            }
        }
    }
    for d in splitter.finish() {
        match d {
            StreamDelta::Reasoning(s) => r_out.push_str(&s),
            StreamDelta::Visible(s) => v_out.push_str(&s),
            StreamDelta::ToolCall(_) => panic!("unexpected tool call"),
        }
    }
    assert_eq!(r_out, "plan step");
    assert_eq!(v_out, "ORBIT-9173");

    let mut sp2 = MuseStreamSplitter::new();
    let mut r2 = String::new();
    let mut v2 = String::new();
    let mut t2 = Vec::new();
    for ch in [
        "to=lookup_inventory<|message|><atem:function_calls><atem:invoke name=\"lookup_inventory\"><atem:parameter name=\"sku\">SKU-AX-101</atem:parameter></atem:invoke></atem:function_calls><|eom|>",
        "<|start|>assistant to=estimate_freight<|message|><atem:function_calls><atem:invoke name=\"estimate_freight\"><atem:parameter name=\"quantity\">42</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
    ] {
        for d in sp2.push(ch) {
            match d {
                StreamDelta::Reasoning(s) => r2.push_str(&s),
                StreamDelta::Visible(s) => v2.push_str(&s),
                StreamDelta::ToolCall(tc) => t2.push(tc),
            }
        }
    }
    for d in sp2.finish() {
        match d {
            StreamDelta::Reasoning(s) => r2.push_str(&s),
            StreamDelta::Visible(s) => v2.push_str(&s),
            StreamDelta::ToolCall(tc) => t2.push(tc),
        }
    }
    assert_eq!(r2, "");
    assert_eq!(v2, "");
    assert_eq!(t2.len(), 2);
    assert_eq!(t2[0].name, "lookup_inventory");
    assert_eq!(t2[0].arguments["sku"], "SKU-AX-101");
    assert_eq!(t2[1].name, "estimate_freight");
    assert_eq!(t2[1].arguments["quantity"], 42);

    use muse_glimmer_5090::model_config::append_response_format_instruction;
    let mut rf_msgs = vec![serde_json::json!({"role": "user", "content": "Extract."})];
    let rf = serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "order",
            "strict": true,
            "schema": {"type": "object", "required": ["order_code"]}
        }
    });
    append_response_format_instruction(&mut rf_msgs, Some(&rf));
    let txt = rf_msgs[0]["content"].as_str().unwrap();
    assert!(txt.contains("Extract."));
    assert!(txt.contains("order_code"));
}

#[test]
fn tdd_ws_codec_roundtrip() {
    let wire = encode_server_text_frame("{\"type\":\"pong\"}");
    let (frame, used) = decode_client_frame(&wire).expect("decode server frame");
    assert_eq!(used, wire.len());
    assert!(frame.fin);
    assert_eq!(frame.opcode, WsOpcode::Text);
    assert_eq!(String::from_utf8(frame.payload).unwrap(), "{\"type\":\"pong\"}");

    let bin = encode_server_frame(WsOpcode::Ping, b"hi");
    let (pframe, _) = decode_client_frame(&bin).unwrap();
    assert_eq!(pframe.opcode, WsOpcode::Ping);
}

#[test]
fn tdd_host_adaptive_budget_and_meta_sampling_defaults() {
    use muse_glimmer_5090::host_caps::{
        compute_host_budget, parse_cgroup_memory_max, parse_cgroup_v2_cpu_max,
    };
    use muse_glimmer_5090::model_config::ReasoningEffort;
    use muse_glimmer_5090::server::{parse_reasoning_effort, parse_sampling};
    use muse_glimmer_5090::tokenizer::MuseTokenizer;

    assert_eq!(parse_cgroup_v2_cpu_max("2720000 100000"), Some(28));
    assert_eq!(parse_cgroup_v2_cpu_max("max 100000"), None);
    assert_eq!(parse_cgroup_memory_max("61999996928\n"), Some(61_999_996_928));
    assert_eq!(parse_cgroup_memory_max("max\n"), None);

    let weak = compute_host_budget(2, 4 * 1024 * 1024 * 1024, 59 * 1024 * 1024, true);
    assert_eq!(weak.boot_reader_threads, 1);
    assert!(weak.boot_ring_slots * weak.boot_chunk_bytes <= 256 * 1024 * 1024);
    assert_eq!(weak.tokenize_workers_cap, 1);
    assert!(weak.max_host_snaps <= 20);

    let mid = compute_host_budget(27, 62 * 1024 * 1024 * 1024, 59 * 1024 * 1024, true);
    assert_eq!(mid.boot_reader_threads, 24);
    assert_eq!(mid.boot_chunk_bytes, 64 * 1024 * 1024);
    assert_eq!(mid.boot_ring_slots, 8);

    let def = parse_sampling(&serde_json::json!({}));
    assert!((def.temperature - 1.0).abs() < 1e-6);
    assert!((def.top_p - 0.95).abs() < 1e-6);
    assert_eq!(def.top_k, 64);
    assert!(def.do_sample);
    assert_eq!(parse_reasoning_effort(&serde_json::json!({})), ReasoningEffort::XHigh);
    assert_eq!(
        parse_reasoning_effort(&serde_json::json!({"chat_template_kwargs": {"reasoning_effort": "medium"}})),
        ReasoningEffort::Medium
    );

    let greedy = parse_sampling(&serde_json::json!({"do_sample": false, "top_k": -1, "min_p": 0.05, "repetition_penalty": 1.1}));
    assert_eq!(greedy.effective_temperature(), 0.0);
    assert_eq!(greedy.top_k, 0);
    assert!((greedy.min_p - 0.05).abs() < 1e-6);
    assert!(greedy.has_penalties());

    let tok = MuseTokenizer::byte_fallback_for_test();
    assert_eq!(tok.pretokenize_pieces("It's 20261218!"), vec!["It's", " ", "202", "612", "18", "!"]);
    assert_eq!(tok.pretokenize_pieces("don't stop   now"), vec!["don't", " stop", "  ", " now"]);

    let mut custom_cfg = muse_glimmer_5090::server::ServerConfig::rtx5090_default();
    custom_cfg.default_temperature = 0.7;
    custom_cfg.default_top_p = 0.9;
    custom_cfg.default_top_k = 40;
    custom_cfg.default_reasoning_effort = ReasoningEffort::Medium;
    let s_def = muse_glimmer_5090::server::parse_sampling_with_defaults(&serde_json::json!({}), &custom_cfg);
    assert!((s_def.temperature - 0.7).abs() < 1e-6);
    assert!((s_def.top_p - 0.9).abs() < 1e-6);
    assert_eq!(s_def.top_k, 40);
    let s_ovr = muse_glimmer_5090::server::parse_sampling_with_defaults(
        &serde_json::json!({"temperature": 0.2, "top_k": 12}),
        &custom_cfg,
    );
    assert!((s_ovr.temperature - 0.2).abs() < 1e-6);
    assert_eq!(s_ovr.top_k, 12);
    assert!(muse_glimmer_5090::server::parse_reasoning_effort_with_default(
        &serde_json::json!({"reasoning_effort": "invalid"}),
        custom_cfg.default_reasoning_effort,
    ).is_err());
    assert!(ReasoningEffort::parse("none").is_none());
    assert!(ReasoningEffort::parse("max").is_none());
    assert_eq!(ReasoningEffort::parse("xhigh"), Some(ReasoningEffort::XHigh));
}

#[test]
fn tdd_loop_guard_and_responses_array_and_prefix_boundary() {
    use muse_glimmer_5090::live_gpu_ffi::should_snapshot_prefix_boundary;
    use muse_glimmer_5090::long_context_watchdog::{LiveLoopGuard, LoopGuardAction};
    use muse_glimmer_5090::server::{parse_responses_input_to_messages, stable_bpe_word_prefix};

    assert!(should_snapshot_prefix_boundary(512));
    assert!(should_snapshot_prefix_boundary(4096));
    assert!(!should_snapshot_prefix_boundary(6000));
    assert!(should_snapshot_prefix_boundary(6144));
    assert_eq!(stable_bpe_word_prefix("hello world  par"), "hello world");
    assert_eq!(stable_bpe_word_prefix("single"), "");

    let msgs = parse_responses_input_to_messages(
        &serde_json::json!({
            "instructions": "Be concise.",
            "input": [
                {"role": "developer", "content": "Follow rules."},
                {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}]},
                {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{\"path\":\"a\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"}
            ]
        }),
        Vec::new(),
    );
    assert_eq!(msgs[0]["role"], "system");
    assert_eq!(msgs[1]["role"], "system");
    assert_eq!(msgs[2]["role"], "user");
    assert_eq!(msgs[3]["role"], "assistant");
    assert_eq!(msgs[3]["reasoning_content"], "think");
    assert_eq!(msgs[3]["tool_calls"][0]["function"]["name"], "read");
    assert_eq!(msgs[4]["role"], "tool");
    assert_eq!(msgs[4]["content"], "ok");

    let mut lg = LiveLoopGuard::new();
    let mut saw_soft = false;
    let mut saw_hard = false;
    for _ in 0..50 {
        match lg.push(42) {
            LoopGuardAction::SoftBreak => {
                saw_soft = true;
                assert!(lg.rep_penalty_boost() > 0.0);
                assert!(lg.presence_penalty_boost() > 0.0);
            }
            LoopGuardAction::HardStop => {
                saw_hard = true;
                break;
            }
            LoopGuardAction::Continue => {}
        }
    }
    assert!(saw_soft && saw_hard);

    let mut lg2 = LiveLoopGuard::new();
    let mut saw_phrase_soft = false;
    let mut saw_phrase_hard = false;
    for _ in 0..10 {
        for &tok in &[1u32, 2, 3, 4, 5] {
            match lg2.push(tok) {
                LoopGuardAction::SoftBreak => saw_phrase_soft = true,
                LoopGuardAction::HardStop => {
                    saw_phrase_hard = true;
                    break;
                }
                LoopGuardAction::Continue => {}
            }
        }
        if saw_phrase_hard {
            break;
        }
    }
    assert!(saw_phrase_soft && saw_phrase_hard);
}

#[test]
fn tdd_blind_cache_fence_cpu_topo_and_vision_prep() {
    use muse_glimmer_5090::blind_cache::{
        BlindRunCache, RunDeletionFence, RunKey, smart_resize_muse_vision,
    };
    use muse_glimmer_5090::host_caps::{CpuCoreInfo, classify_cpu_topology};
    use muse_glimmer_5090::tokenizer::{MuseTokenizer, TokenChunkCache};
    use muse_glimmer_5090::vision::{
        VisionEmbedCache, build_vision_prep_plan, patchify_rgb_frame_pair,
    };

    let mut bc = BlindRunCache::new(1024 * 1024);
    let rk = RunKey::new("alice", "r1");
    assert!(bc.seal(rk, 1, b"client-secret-1", b"hello-kv-state", 60));
    assert_eq!(
        bc.open(rk, 1, b"client-secret-1").as_deref(),
        Some(b"hello-kv-state".as_slice())
    );
    assert!(bc.open(rk, 1, b"wrong-key").is_none());
    assert!(bc.open(RunKey::new("bob", "r1"), 1, b"client-secret-1").is_none());
    assert_eq!(bc.erase_run(rk), 1);
    assert!(bc.open(rk, 1, b"client-secret-1").is_none());

    let fence = RunDeletionFence::new();
    let g0 = fence.admit(rk).unwrap();
    assert!(fence.can_commit(rk, g0));
    fence.delete_run(rk, 60);
    assert!(!fence.can_commit(rk, g0));
    assert!(fence.admit(rk).is_none());

    let infos = vec![
        CpuCoreInfo { cpu: 0, max_khz: 2_500_000, l3_bytes: 8 * 1024 * 1024, numa_node: 0 },
        CpuCoreInfo { cpu: 1, max_khz: 3_900_000, l3_bytes: 16 * 1024 * 1024, numa_node: 0 },
        CpuCoreInfo { cpu: 2, max_khz: 3_900_000, l3_bytes: 8 * 1024 * 1024, numa_node: 1 },
    ];
    let topo = classify_cpu_topology(&infos, 3);
    assert!(topo.has_asymmetric_cores);
    assert_eq!(topo.best_dispatch_cpu, 1);
    assert_eq!(topo.numa_nodes, 2);
    assert!(!topo.service_cpus.contains(&1));
    assert_eq!(topo.e_cores, vec![0]);

    let (rh, rw) = smart_resize_muse_vision(224, 224, 14, 2, 4096);
    assert_eq!((rh, rw), (224, 224));
    let (bh, bw) = smart_resize_muse_vision(4096, 4096, 14, 2, 256);
    assert!((bh / 28) * (bw / 28) <= 256);

    let plan = build_vision_prep_plan(&[[1, 16, 16]]);
    assert_eq!(plan.window_index.len(), 256);
    assert_eq!(plan.reverse_index.len(), 256);
    assert_eq!(plan.pixel_shuffle_index.len(), 256);
    assert_eq!(plan.cu_seqlens, vec![0, 256]);
    assert_eq!(plan.cu_window_seqlens, vec![0, 256]);
    assert_eq!(plan.pos_hw.len(), 512);
    assert_eq!(plan.interp_indices.len(), 1024);

    let frame = vec![255u8; 28 * 28 * 3];
    let patches = patchify_rgb_frame_pair(&frame, &frame, 28, 28, 14);
    assert_eq!(patches.len(), 4 * 1176);
    assert!((patches[0] - 1.0).abs() < 1e-5);
    assert!((patches[3 * 196] - 1.0).abs() < 1e-5);

    let mut vc = VisionEmbedCache::new(1024);
    vc.insert(7, 4, vec![1u16; 16]);
    assert_eq!(vc.get(7).unwrap().0, 4);

    let tok = MuseTokenizer::byte_fallback_for_test();
    let ids1 = TokenChunkCache::encode_cached(&tok, "hello world");
    let ids2 = TokenChunkCache::encode_cached(&tok, "hello world");
    assert_eq!(ids1, ids2);
}

#[test]
fn tdd_adaptive_dflash_controller_latency_governor_and_eom_reset() {
    use muse_glimmer_5090::live_gpu_ffi::AdaptiveDFlashController;
    use muse_glimmer_5090::model_config::EOM_TOKEN_ID;

    let mut ctrl = AdaptiveDFlashController::new(12);
    assert_eq!(ctrl.current_k(), 12);

    ctrl.observe_round(12, 6, 18.0, &[10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(ctrl.current_k(), 15);
    ctrl.observe_round(15, 2, 24.0, &[20, 21, 22]);
    ctrl.observe_round(15, 2, 24.0, &[20, 21, 22]);
    assert_eq!(ctrl.current_k(), 12);

    let mut low_ratio_fast = AdaptiveDFlashController::new(12);
    low_ratio_fast.observe_round(12, 3, 10.0, &[1, 2, 3, 4]);
    low_ratio_fast.observe_round(12, 3, 10.0, &[1, 2, 3, 4]);
    let after_probe_k = low_ratio_fast.current_k();
    assert!(after_probe_k == 12 || after_probe_k == 15);

    let mut down_probe = AdaptiveDFlashController::new(12);
    down_probe.observe_round(12, 1, 10.0, &[1, 2]);
    down_probe.observe_round(12, 1, 10.0, &[1, 2]);
    assert_eq!(down_probe.current_k(), 8);
    down_probe.observe_round(8, 0, 9.0, &[1]);
    down_probe.observe_round(8, 0, 9.0, &[1]);
    assert_eq!(down_probe.current_k(), 12);

    let mut pause_ctrl = AdaptiveDFlashController::new(12);
    pause_ctrl.observe_round(12, 8, 18.0, &[1; 9]);
    pause_ctrl.observe_round(12, 8, 18.0, &[1; 9]);
    assert_eq!(pause_ctrl.current_k(), 15);
    for _ in 0..4 {
        pause_ctrl.observe_round(15, 2, 24.0, &[2; 3]);
    }
    assert_eq!(pause_ctrl.current_k(), 12);

    pause_ctrl.observe_round(12, 5, 18.0, &[1, 2, EOM_TOKEN_ID, 3, 4, 5]);
    assert_eq!(pause_ctrl.current_k(), 15);

    assert_eq!(AdaptiveDFlashController::new(1).current_k(), 4);
    assert_eq!(AdaptiveDFlashController::new(6).current_k(), 8);
    assert_eq!(AdaptiveDFlashController::new(99).current_k(), 15);
}

#[test]
fn tdd_kv_reserve_and_decode_snapshot_and_sync_filter() {
    use muse_glimmer_5090::live_gpu_ffi::{
        can_admit_with_kv_reserve, should_snapshot_decode_boundary,
    };

    assert!(can_admit_with_kv_reserve(10, 50, 0, false));
    assert!(can_admit_with_kv_reserve(36, 20, 4, true));
    assert!(!can_admit_with_kv_reserve(35, 20, 4, true));
    assert!(!should_snapshot_decode_boundary(1024, 1024));
    assert!(should_snapshot_decode_boundary(1024, 512));
    assert!(!should_snapshot_decode_boundary(1088, 512));
    assert!(should_snapshot_decode_boundary(2048, 512));
}

#[test]
fn tdd_v4_vision_digest_hash_and_6rung_ladder_and_bdf_ctrl() {
    use muse_glimmer_5090::green_ctx_scheduler::{
        GreenCtxSchedulerBank, MixedDispatchMode, OverlapDecisionInputs, SmPartitionProfile,
    };
    use muse_glimmer_5090::live_gpu_ffi::{
        AdaptiveBdfController, rolling_tenant_prefix_hashes_64,
        rolling_tenant_prefix_hashes_64_vision,
    };

    let toks = vec![200092u32; 128];
    let h_txt = rolling_tenant_prefix_hashes_64("t1", &toks, None);
    let h_v0 = rolling_tenant_prefix_hashes_64_vision("t1", &toks, 0);
    let h_va = rolling_tenant_prefix_hashes_64_vision("t1", &toks, 0xAAAA_BBBB_CCCC_DDDD);
    let h_vb = rolling_tenant_prefix_hashes_64_vision("t1", &toks, 0x1111_2222_3333_4444);
    assert_eq!(h_txt, h_v0);
    assert_ne!(h_va, h_txt);
    assert_ne!(h_va, h_vb);

    let mut bank = GreenCtxSchedulerBank::preallocate_for_sm_count(170);
    assert_eq!(bank.rung_count(), 6);
    let d_hi_c = bank.decide(OverlapDecisionInputs {
        active_decode_slots: 12,
        prefill_tokens: 1024,
        has_vision_vit: false,
    });
    let d_lo_c = bank.decide(OverlapDecisionInputs {
        active_decode_slots: 1,
        prefill_tokens: 80_000,
        has_vision_vit: false,
    });
    assert!(matches!(d_hi_c, MixedDispatchMode::GreenContextOverlap(_)));
    assert!(matches!(d_lo_c, MixedDispatchMode::GreenContextOverlap(_)));
    if let (
        MixedDispatchMode::GreenContextOverlap(p_hi),
        MixedDispatchMode::GreenContextOverlap(p_lo),
    ) = (d_hi_c, d_lo_c)
    {
        assert!(bank.slot_for(p_hi).compute_sms < bank.slot_for(p_lo).compute_sms);
        assert_eq!(bank.slot_for(p_hi).compute_sms, 24);
        assert_eq!(bank.slot_for(p_lo).compute_sms, 96);
    }
    let _ = SmPartitionProfile::HeavyMixed;

    let mut bdf = AdaptiveBdfController::new(4);
    assert_eq!(bdf.k_for_slots(2, 16), 15);
    assert_eq!(bdf.k_for_slots(3, 16), 7);
    assert_eq!(bdf.k_for_slots(4, 16), 7);
    assert_eq!(bdf.k_for_slots(5, 16), 7);
    assert_eq!(bdf.k_for_slots(6, 16), 7);
    assert_eq!(bdf.k_for_slots(7, 16), 7);
    assert_eq!(bdf.k_for_slots(8, 16), 7);
    assert_eq!(bdf.k_for_slots(9, 16), 3);
    assert_eq!(bdf.k_for_slots(16, 16), 3);

    bdf.observe_batch_round(5, 7, 16, 36.0);
    bdf.observe_batch_round(5, 7, 16, 36.0);
    assert_eq!(bdf.k_for_slots(5, 16), 3);
    bdf.observe_batch_round(5, 3, 10, 26.0);
    bdf.observe_batch_round(5, 3, 10, 26.0);
    assert_eq!(bdf.k_for_slots(5, 16), 11);
    bdf.observe_batch_round(5, 11, 10, 45.0);
    bdf.observe_batch_round(5, 11, 10, 45.0);
    assert_eq!(bdf.k_for_slots(5, 16), 7);
    for _ in 0..4 {
        bdf.observe_batch_round(5, 11, 10, 45.0);
    }
    assert_eq!(bdf.k_for_slots(5, 16), 7);
    assert_eq!(bdf.k_for_slots(4, 16), 7);
    assert_eq!(bdf.k_for_slots(2, 16), 15);
}

#[test]
fn tdd_tokenizer_encode_is_prefix_invariant_past_256kb() {
    use muse_glimmer_5090::tokenizer::{MuseTokenizer, split_prefix_stable_ranges};
    let tok = MuseTokenizer::byte_fallback_for_test();
    let base = "<|start|>system<|message|>".to_string()
        + &"alpha beta gamma delta epsilon zeta eta theta\n".repeat(3500)
        + "<|eot|><|start|>user<|message|>"
        + &"foo_bar_baz_qux_0123456789\n".repeat(3500)
        + "<|eot|><|start|>assistant";
    let base_ranges = split_prefix_stable_ranges(&base);
    let base_ids = tok.encode(&base);
    for extra_reps in [2000usize, 5000, 9000] {
        let extended = format!(
            "{base}{}<|eot|><|start|>assistant",
            "x_token_word_extra\n".repeat(extra_reps)
        );
        let ext_ranges = split_prefix_stable_ranges(&extended);
        assert!(
            ext_ranges.len() >= base_ranges.len()
                && ext_ranges[..base_ranges.len().saturating_sub(1)]
                    == base_ranges[..base_ranges.len().saturating_sub(1)],
            "chunk ranges shifted at extra_reps={extra_reps}"
        );
        let ext_ids = tok.encode(&extended);
        assert!(
            ext_ids.starts_with(&base_ids[..base_ids.len() - 1]),
            "prefix diverged at extra_reps={extra_reps}"
        );
    }
}

#[test]
fn tdd_responses_emitter_matches_pro6000_and_meta_tools() {
    use muse_glimmer_5090::model_config::{ParsedToolCall, StreamDelta};
    use muse_glimmer_5090::server::{
        ResponsesStreamEmitter, normalize_tool_name, parse_responses_input_to_messages,
    };

    let flat_tools = vec![
        serde_json::json!({"type": "function", "name": "read", "parameters": {"type": "object"}}),
        serde_json::json!({"type": "namespace", "name": "git", "tools": [
            {"type": "function", "name": "status", "parameters": {"type": "object"}}
        ]}),
    ];
    assert_eq!(normalize_tool_name("read.read", Some(&flat_tools)), "read");
    assert_eq!(normalize_tool_name("read", Some(&flat_tools)), "read");
    assert_eq!(normalize_tool_name("git.status", Some(&flat_tools)), "git.status");
    assert_eq!(normalize_tool_name("tools.read", Some(&flat_tools)), "read");

    let msgs = parse_responses_input_to_messages(
        &serde_json::json!({
            "input": [
                {"role": "user", "content": "inspect"},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
                {"role": "assistant", "content": [{"type": "output_text", "text": "checking"}]},
                {"type": "function_call", "call_id": "call_53", "name": "read", "arguments": "{\"path\":\"src\"}"},
                {"type": "function_call_output", "call_id": "call_53", "output": "ok"}
            ]
        }),
        Vec::new(),
    );
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[1]["role"], "assistant");
    assert_eq!(msgs[1]["reasoning_content"], "plan");
    assert_eq!(msgs[1]["content"], "checking");
    assert_eq!(msgs[1]["tool_calls"][0]["function"]["name"], "read");
    assert!(msgs[2].get("name").is_none());
    let rendered = render_chat_prompt(&msgs, Some(&flat_tools), ReasoningEffort::XHigh, true);
    assert!(rendered.contains("<|start|>tool read<|message|><tool_output name=\"read\">"));
    assert!(!rendered.contains("tool call_53"));

    let mut emitter = ResponsesStreamEmitter::new("resp_1", "Muse-Glimmer-1.5-30B-NVFP4");
    let mut evs = Vec::new();
    evs.push(emitter.created_event());
    evs.extend(emitter.push_delta(StreamDelta::Reasoning("thinking".to_string()), Some(&flat_tools)));
    evs.extend(emitter.push_delta(StreamDelta::Visible("Checking now.".to_string()), Some(&flat_tools)));
    evs.extend(emitter.push_delta(
        StreamDelta::ToolCall(ParsedToolCall {
            name: "read.read".to_string(),
            arguments: serde_json::json!({"path": "Cargo.toml"}),
        }),
        Some(&flat_tools),
    ));
    let fin = emitter.finish();
    let (tail, output, tc_json, reasoning, visible) =
        (fin.events, fin.output, fin.tool_calls_json, fin.reasoning, fin.visible);
    evs.extend(tail);

    let names: Vec<&str> = evs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "response.created",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
        ]
    );
    for (i, (_, body)) in evs.iter().enumerate() {
        assert_eq!(body["sequence_number"], i as u64);
    }
    assert_eq!(reasoning, "thinking");
    assert_eq!(visible, "Checking now.");
    assert_eq!(output.len(), 3);
    assert_eq!(output[0]["type"], "reasoning");
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[2]["type"], "function_call");
    assert_eq!(output[2]["name"], "read");
    assert_eq!(output[2]["call_id"], tc_json[0]["id"]);
    assert_eq!(output[2]["id"], evs[13].1["item"]["id"]);
    assert_eq!(evs[3].1["item_id"], output[0]["id"]);
    assert_eq!(evs[9].1["item_id"], output[1]["id"]);
    assert_eq!(evs[14].1["item_id"], output[2]["id"]);
}

#[test]
fn tdd_swa_ring_staging_prevents_window_clobber() {
    let win = 2048usize;
    let pos0 = 3462usize;
    let draft_k = 12usize;
    let n_acc = 2usize;

    let mut unstaged = vec![0usize; win];
    for p in (pos0 - win + 1)..pos0 {
        unstaged[p & (win - 1)] = p;
    }
    for t in 0..=draft_k {
        let p = pos0 + t;
        unstaged[p & (win - 1)] = p;
    }
    let clobbered = ((pos0 - win + 1)..pos0)
        .filter(|&p| unstaged[p & (win - 1)] != p)
        .count();
    assert_eq!(clobbered, draft_k);

    let mut ring = vec![0usize; win];
    for p in (pos0 - win + 1)..pos0 {
        ring[p & (win - 1)] = p;
    }
    let stage: Vec<usize> = (0..=draft_k).map(|t| pos0 + t).collect();
    for p in (pos0 - win + 1)..=pos0 {
        let got = if p < pos0 {
            ring[p & (win - 1)]
        } else {
            stage[p - pos0]
        };
        assert_eq!(got, p);
    }
    for (t, &val) in stage.iter().enumerate().take(n_acc + 1) {
        let p = pos0 + t;
        ring[p & (win - 1)] = val;
    }
    let next_pos0 = pos0 + n_acc + 1;
    for p in (next_pos0 - win + 1)..next_pos0 {
        assert_eq!(ring[p & (win - 1)], p);
    }

    let cu = include_str!("../kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    assert!(cu.contains("mg5090_commit_swa_stage_single_kernel"));
    assert!(cu.contains("mg5090_commit_swa_stage_batch_kernel"));
    assert!(cu.contains("d_swa_stage_kv"));
    assert!(cu.contains("d_swa_stage_sc"));
}

#[test]
fn tdd_scheduler_prefill_plan_and_overrides() {
    use muse_glimmer_5090::live_gpu_ffi::{
        PrefillAttnTile, adaptive_prefill_chunk_cap_at_pos, parse_prefill_tile_override,
        plan_prefill,
    };

    let p_overlap_1 = plan_prefill(1, 120_000, 14_000, 8usize << 30, 4_096);
    assert_eq!(p_overlap_1.chunk_cap, 128);
    assert_eq!(p_overlap_1.attn_tile, PrefillAttnTile::Tile8Fp8);

    let p_overlap_4 = plan_prefill(4, 50_000, 4_000, 8usize << 30, 4_096);
    assert_eq!(p_overlap_4.chunk_cap, 128);
    assert_eq!(p_overlap_4.attn_tile, PrefillAttnTile::Tile8Fp8);

    let p_overlap_12 = plan_prefill(12, 10_000, 4_000, 8usize << 30, 4_096);
    assert_eq!(p_overlap_12.chunk_cap, 128);
    assert_eq!(p_overlap_12.attn_tile, PrefillAttnTile::Tile8Fp8);

    let p_small = plan_prefill(0, 0, 512, 8usize << 30, 4_096);
    assert_eq!(p_small.chunk_cap, 4_032);
    assert_eq!(p_small.attn_tile, PrefillAttnTile::Tile16Fp8);

    let p_tiny_deep = plan_prefill(0, 120_000, 96, 8usize << 30, 4_096);
    assert_eq!(p_tiny_deep.chunk_cap, 4_032);
    assert_eq!(p_tiny_deep.attn_tile, PrefillAttnTile::Tile4);

    let p_med_deep = plan_prefill(0, 120_000, 512, 8usize << 30, 4_096);
    assert_eq!(p_med_deep.attn_tile, PrefillAttnTile::Tile16Fp8);

    let p_deep = plan_prefill(0, 120_000, 14_000, 8usize << 30, 4_096);
    assert_eq!(p_deep.chunk_cap, 4_032);
    assert_eq!(p_deep.attn_tile, PrefillAttnTile::Tile16Fp8);

    let p_hw_cap = plan_prefill(0, 120_000, 14_000, 8usize << 30, 2_048);
    assert_eq!(p_hw_cap.chunk_cap, 2_048);
    assert_eq!(p_hw_cap.attn_tile, PrefillAttnTile::Tile16Fp8);

    let p_low_vram_1 = plan_prefill(0, 120_000, 14_000, 2usize << 30, 4_096);
    assert_eq!(p_low_vram_1.chunk_cap, 2_048);
    assert_eq!(p_low_vram_1.attn_tile, PrefillAttnTile::Tile16Fp8);

    let p_low_vram_2 = plan_prefill(0, 120_000, 14_000, 1536usize << 20, 4_096);
    assert_eq!(p_low_vram_2.chunk_cap, 1_024);
    assert_eq!(p_low_vram_2.attn_tile, PrefillAttnTile::Tile16Fp8);

    let p_low_vram_3 = plan_prefill(0, 120_000, 14_000, 512usize << 20, 4_096);
    assert_eq!(p_low_vram_3.chunk_cap, 512);
    assert_eq!(p_low_vram_3.attn_tile, PrefillAttnTile::Tile16Fp8);

    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 120_000), 4_032);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 250_000), 4_032);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 500_000), 1_024);
    assert_eq!(adaptive_prefill_chunk_cap_at_pos(0, 900_000), 512);

    assert_eq!(parse_prefill_tile_override("auto"), Some(PrefillAttnTile::Auto));
    assert_eq!(parse_prefill_tile_override("4"), Some(PrefillAttnTile::Tile4));
    assert_eq!(parse_prefill_tile_override("tile8"), Some(PrefillAttnTile::Tile8));
    assert_eq!(parse_prefill_tile_override("16"), Some(PrefillAttnTile::Tile16));
    assert_eq!(parse_prefill_tile_override("fp8"), Some(PrefillAttnTile::Tile8Fp8));
    assert_eq!(parse_prefill_tile_override("fp8_16"), Some(PrefillAttnTile::Tile16Fp8));
    assert_eq!(parse_prefill_tile_override("bogus"), None);

    let cu = include_str!("../kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    assert!(cu.contains("mg5090_attn_prefill_gqa16_tc_wide_kernel"));
    assert!(cu.contains("mg5090_engine_set_prefill_mode"));
    assert!(cu.contains("mg5090_engine_max_prefill_tok"));
    assert!(cu.contains("mg5090_engine_free_vram_bytes"));
    assert!(cu.contains("static constexpr int kMaxPrefillTok = 4096;"));
}

#[test]
fn tdd_mgbin_schema_matches_pack_mgbin_and_no_dup_scales() {
    use muse_glimmer_5090::mgbin_format::MgBinDType;

    let parsed: MgBinDType = serde_json::from_str("\"Mxfp8ScalesSwizzled\"")
        .expect("MgBinDType must accept Mxfp8ScalesSwizzled emitted by pack_mgbin.py");
    assert_eq!(serde_json::to_string(&parsed).unwrap(), "\"Mxfp8ScalesSwizzled\"");

    let py = include_str!("../scripts/pack_mgbin.py");
    assert!(
        !py.contains(".payload.tmp"),
        "pack_mgbin.py must not double-write payload via .payload.tmp"
    );
    assert!(
        !py.contains("write_swizzled=True,\n        )"),
        "pack_mgbin.py must not write duplicate .s + .s_swz for target FFN tensors"
    );
    assert!(
        py.contains("write_linear=False"),
        "pack_mgbin.py must skip unused linear .s scales for vision fc1"
    );

    let cu = include_str!("../kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    assert!(
        cu.contains("swz_one(eng->layers[l].ffn_gu,")
            && cu.contains("swz_one(eng->layers[l].ffn_down,"),
        "runtime must swizzle target ffn_gu/ffn_down scales at boot when .s_swz is omitted"
    );
}

#[test]
fn tdd_reasoning_effort_moved_out_of_system_block_for_prefix_stability() {
    let msgs = vec![
        serde_json::json!({"role": "system", "content": "Be brief."}),
        serde_json::json!({"role": "user", "content": "Refactor foo()."}),
    ];
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        }
    })];
    let low = render_chat_prompt(&msgs, Some(&tools), ReasoningEffort::Low, true);
    let xhigh = render_chat_prompt(&msgs, Some(&tools), ReasoningEffort::XHigh, true);

    let sys_end_low = low.find("<|eot|>").expect("system block end");
    let sys_end_xhigh = xhigh.find("<|eot|>").expect("system block end");
    assert_eq!(
        &low[..sys_end_low],
        &xhigh[..sys_end_xhigh],
        "system prompt must stay byte-identical across reasoning effort toggles"
    );
    assert!(!low[..sys_end_low].contains("Reasoning strength:"));
    assert!(low.contains("Reasoning strength: 8."));
    assert!(xhigh.contains("Reasoning strength: 512."));
    assert!(low.ends_with("<|start|>assistant"));
    assert!(xhigh.ends_with("<|start|>assistant"));
}

#[test]
fn tdd_vram_planner_usable_vram_and_swa_fp8_scales() {
    use muse_glimmer_5090::RTX5090_USABLE_VRAM_BYTES;
    use muse_glimmer_5090::vram_planner::{draft_swa_ring_bytes, target_swa_ring_bytes};

    const TARGET_SWA_FP8_PAYLOAD: usize = 39 * 1024 * 1024;
    const TARGET_SWA_FP8_SCALES: usize = 39 * 2 * 2048 * 2 * 4;
    const DRAFT_SWA_FP8_PAYLOAD: usize = 20 * 1024 * 1024;
    const DRAFT_SWA_FP8_SCALES: usize = 5 * 2 * 2048 * 8 * 4;

    assert_eq!(
        target_swa_ring_bytes(KvCacheDType::Fp8E4M3),
        TARGET_SWA_FP8_PAYLOAD + TARGET_SWA_FP8_SCALES
    );
    assert_eq!(
        draft_swa_ring_bytes(KvCacheDType::Fp8E4M3),
        DRAFT_SWA_FP8_PAYLOAD + DRAFT_SWA_FP8_SCALES
    );
    assert_eq!(target_swa_ring_bytes(KvCacheDType::Bf16), 78 * 1024 * 1024);
    assert_eq!(draft_swa_ring_bytes(KvCacheDType::Bf16), 40 * 1024 * 1024);

    let plan_1m = plan_muse5090_vram(Muse5090VramRequest {
        total_vram_bytes: RTX5090_USABLE_VRAM_BYTES,
        model_weights_bytes: 19_271_653_736,
        max_seq_len: ContextPreset::Ctx1M.tokens(),
        max_concurrent_slots: 64,
        kv_dtype: KvCacheDType::Fp8E4M3,
        swa_dtype: KvCacheDType::Fp8E4M3,
        enable_dflash2: true,
        enable_vision_scratch: true,
    })
    .expect("1M x 64 FP8 KV with SWA scales must fit in usable VRAM (32,110 MiB)");
    assert_eq!(
        plan_1m.swa_ring_bytes_per_slot,
        TARGET_SWA_FP8_PAYLOAD + TARGET_SWA_FP8_SCALES + DRAFT_SWA_FP8_PAYLOAD + DRAFT_SWA_FP8_SCALES
    );
    assert!(plan_1m.total_committed_bytes <= RTX5090_USABLE_VRAM_BYTES);

    let main_rs = include_str!("../src/main.rs");
    assert!(
        main_rs.contains("total_vram_bytes: RTX5090_USABLE_VRAM_BYTES"),
        "main.rs must plan against RTX5090_USABLE_VRAM_BYTES, not RTX5090_TOTAL_VRAM_BYTES"
    );
}

#[test]
fn tdd_static_cuda_safety_and_server_hygiene_invariants() {
    let cargo = include_str!("../Cargo.toml");
    assert!(cargo.contains("[profile.release]"));
    assert!(cargo.contains("lto = \"thin\""));
    assert!(cargo.contains("codegen-units = 1"));
    assert!(cargo.contains("panic = \"abort\""));
    assert!(cargo.contains("strip = \"symbols\""));

    let cu = include_str!("../kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    assert!(
        cu.contains("StreamSyncOnExit") || cu.contains("fail_vis("),
        "run_vision_encoder must sync stream before dropping pageable h_p on error returns"
    );
    assert!(
        cu.contains("bool project_and_cache_df_context_batch("),
        "project_and_cache_df_context_batch must return bool so df_ctx_len never advances on failure"
    );
    assert!(
        cu.contains("if (!enable_dflash2 || !df_loaded || n_tot <= 0) return false;"),
        "project_and_cache_df_context_batch must check parameter n_tot, not undeclared n_tok"
    );
    assert!(
        cu.contains("cudaError_t swz_ae = cudaMalloc(&eng->d_extra_swz, extra_swz_bytes);")
            && cu.contains("if (swz_ae != cudaSuccess || !eng->d_extra_swz)"),
        "d_extra_swz allocation must check cudaMalloc result before launching swizzle kernels"
    );
    assert!(
        cu.contains("d_mm_splice_cap") && cu.contains("d_mm_pos_map_cap"),
        "prefill_chunk_mm must reuse d_mm_splice/d_mm_pos_map buffers instead of per-chunk cudaMalloc/cudaFree"
    );

    let server_rs = include_str!("../src/server.rs");
    assert!(
        !server_rs.contains("MuseTokenizer::byte_fallback_for_test()"),
        "production server must not silently fall back to byte_fallback_for_test()"
    );
    assert!(
        server_rs.contains(".open("),
        "server.rs must wire BlindRunCache::open so blind cache does not have 0% hit rate"
    );
    assert!(
        !server_rs.contains("_msgs_mm")
            && server_rs.contains(
                "let (msgs_mm, vis_opt) = extract_and_encode_vision_for_messages(&rt_c, &msgs_c)?;\n        let prompt = render_chat_prompt(&msgs_mm,"
            ),
        "handle_responses must pass msgs_mm, not discarded msgs_c"
    );
    assert!(
        server_rs.contains("active_cancel: Option<CancelGuard>"),
        "WS handlers must guard active_cancel with CancelGuard so write errors cancel generation"
    );
}

#[test]
fn tdd_live_ffi_seen_tail_cap_and_single_prefix_hash_parity() {
    use muse_glimmer_5090::live_gpu_ffi::{
        MAX_BATCH_SEEN_TOKENS, last_tenant_prefix_hash_64_vision,
        rolling_tenant_prefix_hashes_64_vision, seen_tail_capped,
    };

    assert_eq!(MAX_BATCH_SEEN_TOKENS, 4096);
    let cu = include_str!("../kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    assert!(cu.contains("static constexpr int kMaxBatchSeen = 4096;"));

    let prompt: Vec<u32> = (0..5000).collect();
    let generated: Vec<u32> = (10000..10200).collect();
    let tail = seen_tail_capped(&prompt, &generated, MAX_BATCH_SEEN_TOKENS);
    assert_eq!(tail.len(), 4096);
    assert_eq!(&tail[..3896], &prompt[1104..5000]);
    assert_eq!(&tail[3896..], &generated[..]);

    let full_toks: Vec<u32> = (0..320).collect();
    let expected = rolling_tenant_prefix_hashes_64_vision("tenant-a", &full_toks, 0x1234).last().copied();
    let got = last_tenant_prefix_hash_64_vision("tenant-a", &full_toks, 0x1234);
    assert_eq!(got, expected);
}

#[test]
fn tdd_mxf4_blackwell_and_hotpath_kernel_invariants() {
    let mxf4 = include_str!("../kernels/sm120a/mxf4_m16_sm120a.cuh");
    assert!(mxf4.contains("s_wsc"), "mxf4 kernel must stage vectorized weight scales in shared memory");
    assert!(mxf4.contains("mg5090_ld_ef_u4"), "mxf4 scale tile must use vectorized 16B evict-first loads");
    assert!(
        !mxf4.contains("if constexpr (HT <= 7)"),
        "mxf4 kernel must keep double-buffered pipeline enabled at HT == 8"
    );

    let cu = include_str!("../kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    let df = include_str!("../kernels/sm120a/dflash2_sm120a.cuh");
    assert!(
        !cu.contains("s_v_t[db + 0][j] ="),
        "prefill attention must not use scalar bank-conflicting s_v_t stores"
    );
    assert!(
        cu.contains("svt_swz_col"),
        "prefill attention must use bank-conflict-free swizzled s_v_t indexing"
    );
    assert!(
        cu.contains("s_ht[8192]"),
        "apply_penalties must use O(n_seen) shared-memory packed hash table"
    );
    assert!(
        cu.contains("mg5090_warp_incl_sum_f32") && df.contains("__shfl_up_sync"),
        "sample_parallel_logits must use warp-parallel prefix scan instead of thread-0 202k expf loop"
    );
    assert!(
        cu.contains("compute_global_decode_splits"),
        "global decode must dynamically scale split-KV splits for 170 SMs at C=1..4"
    );
    assert!(
        cu.contains("active_l2_profile"),
        "set_l2_mode must track green-context profile across gctx_dec_stream/gctx_pf_stream"
    );
    assert!(
        cu.contains("gctx_dec_stream[p]"),
        "set_l2_mode must apply persisting window to active gctx_dec_stream"
    );
    assert!(
        cu.contains("has_df_ctx") && cu.contains("project_and_cache_df_context_batch(stream, draft_k + 1"),
        "ensure_df_round_graph must capture project_and_cache_df_context inside df_graphs"
    );
    assert!(
        cu.contains("if (ej > 0.0f) osum = fmaf(partial_o["),
        "merge_gate_bf16 must skip reading partial_o on empty splits to avoid NaN propagation"
    );

    assert!(
        !df.contains("if (threadIdx.x != 0) { pdl_launch_dependents(); return; }"),
        "dflash2 verify kernels must parallelize across warp/block threads"
    );
    assert!(
        df.contains("s_ht[256]"),
        "dflash2 batch verify penalty scan must use shared-memory candidate hash table"
    );

    let vis = include_str!("../kernels/sm120a/vision_sm120a.cuh");
    assert!(
        !vis.contains("powf(kVisRopeTheta"),
        "vision RoPE must use precomputed inverse-frequency table instead of per-thread powf"
    );
    assert!(vis.contains("kVisRopeInvFreq"));
    assert!(vis.contains("__CUDA_ARCH__ != 1210"));
    assert!(
        vis.contains("cp.async.cg.shared.global.L2::256B"),
        "vision attention must use tiled async shared-memory loads guarded for sm_120a"
    );

    let build_rs = include_str!("../build.rs");
    assert!(build_rs.contains("\"-std=c++17\""));
}

#[test]
fn tdd_blind_cache_kv_swa_pages_fp8_bf16_only() {
    use muse_glimmer_5090::blind_cache::{
        BlindKvPage, BlindKvPageKind, BlindRunCache, RunKey,
    };
    use muse_glimmer_5090::model_config::KvCacheDType;

    let mut bc = BlindRunCache::new(4 * 1024 * 1024);
    let rk = RunKey::new("alice", "run-kv");
    let page_fp8 = BlindKvPage {
        kind: BlindKvPageKind::GlobalKvPage,
        kv_dtype: KvCacheDType::Fp8E4M3,
        layer_count: 13,
        page_tokens: 64,
        payload: vec![0x3Cu8; 13 * 2 * 2 * 64 * 128],
        scales_f32_le: vec![0u8; 13 * 2 * 2 * 64 * 4],
    };
    assert!(bc.seal_kv_page(rk, 7, b"secret-k", &page_fp8, 60));
    let opened = bc.open_kv_page(rk, 7, b"secret-k").expect("open sealed FP8 page");
    assert_eq!(opened, page_fp8);
    assert!(bc.open_kv_page(rk, 7, b"bad-key").is_none());
    assert!(bc.open_kv_page(rk, 8, b"secret-k").is_none());
    assert!(bc.open_kv_page(RunKey::new("bob", "run-kv"), 7, b"secret-k").is_none());

    let page_bf16 = BlindKvPage {
        kind: BlindKvPageKind::TargetSwa,
        kv_dtype: KvCacheDType::Bf16,
        layer_count: 39,
        page_tokens: 64,
        payload: vec![0xABu8; 64 * 2],
        scales_f32_le: Vec::new(),
    };
    assert!(bc.seal_kv_page(rk, 9, b"secret-k", &page_bf16, 60));
    assert_eq!(bc.open_kv_page(rk, 9, b"secret-k"), Some(page_bf16));

    let bad_fp8 = BlindKvPage {
        kind: BlindKvPageKind::DraftSwa,
        kv_dtype: KvCacheDType::Fp8E4M3,
        layer_count: 5,
        page_tokens: 64,
        payload: vec![1u8; 32],
        scales_f32_le: vec![1u8; 3],
    };
    assert!(!bc.seal_kv_page(rk, 10, b"secret-k", &bad_fp8, 60));

    let bad_bf16 = BlindKvPage {
        kind: BlindKvPageKind::TargetSwa,
        kv_dtype: KvCacheDType::Bf16,
        layer_count: 1,
        page_tokens: 64,
        payload: vec![1u8; 32],
        scales_f32_le: vec![1u8; 4],
    };
    assert!(!bc.seal_kv_page(rk, 11, b"secret-k", &bad_bf16, 60));
    assert_eq!(bc.erase_run(rk), 2);
}

#[test]
fn tdd_incremental_rolling_prefix_hasher_parity() {
    use muse_glimmer_5090::live_gpu_ffi::{
        PREFIX_PAGE_TOKENS, RollingPrefixHasher, last_tenant_prefix_hash_64_vision,
        rolling_tenant_prefix_hashes_64_vision,
    };

    let toks: Vec<u32> = (0..1537).map(|i| (i * 37 + 11) as u32).collect();
    let vis_d = 0xDEAD_BEEF_CAFE_BABEu64;
    let expected_all = rolling_tenant_prefix_hashes_64_vision("tenant-z", &toks, vis_d);
    let mut rh = RollingPrefixHasher::new("tenant-z", vis_d);
    assert_eq!(rh.last_aligned_hash(), None);

    rh.advance(&toks[..19]);
    assert_eq!(rh.last_aligned_hash(), None);
    rh.advance(&toks[19..130]);
    assert_eq!(rh.hashed_tokens(), 130);
    assert_eq!(rh.last_aligned_hash(), Some(expected_all[1]));
    for chunk in toks[130..].chunks(73) {
        rh.advance(chunk);
    }
    assert_eq!(rh.hashed_tokens(), toks.len());
    assert_eq!(rh.last_aligned_hash(), expected_all.last().copied());
    assert_eq!(
        rh.last_aligned_hash(),
        last_tenant_prefix_hash_64_vision("tenant-z", &toks, vis_d)
    );

    let seeded_pages = 5;
    let mut rh_seed = RollingPrefixHasher::from_aligned_checkpoint(
        expected_all[seeded_pages - 1],
        seeded_pages * PREFIX_PAGE_TOKENS,
    );
    rh_seed.advance(&toks[seeded_pages * PREFIX_PAGE_TOKENS..]);
    assert_eq!(rh_seed.last_aligned_hash(), expected_all.last().copied());
}

#[test]
fn tdd_tokenizer_code_and_prose_split_boundary_prefix_reuse() {
    use muse_glimmer_5090::tokenizer::{MuseTokenizer, split_prefix_stable_ranges};

    let tok = MuseTokenizer::byte_fallback_for_test();
    let code_block = "    let value = compute_step(alpha, beta, gamma);\n"
        .repeat(400);
    let commented_punct = "};\n// trailing comment must not break split\n";
    let base = format!(
        "<|start|>system<|message|>You are a coding assistant.\n<|eot|><|start|>user<|message|>{code_block}{commented_punct}{code_block}\n\n    fn tail() {{}}\n"
    );
    let ranges = split_prefix_stable_ranges(&base);
    assert!(
        ranges.len() >= 3,
        "indented code must split into ~16 KiB stable ranges, got {}",
        ranges.len()
    );
    for &(a, b) in &ranges[..ranges.len() - 1] {
        if b < base.len() && !base[b..].starts_with("<|start|>") {
            let next_b = base.as_bytes()[b];
            assert_eq!(base.as_bytes()[b - 1], b'\n');
            assert!(!matches!(next_b, b'\n' | b'\r' | b'/'));
        }
        assert!(a < b);
    }
    let base_ids = tok.encode(&base);
    let ext = format!("{base}    let extra = 123;\n}};\n// next\n{code_block}");
    let ext_ranges = split_prefix_stable_ranges(&ext);
    assert!(ext_ranges.len() >= ranges.len());
    assert_eq!(
        &ext_ranges[..ranges.len() - 1],
        &ranges[..ranges.len() - 1]
    );
    let ext_ids = tok.encode(&ext);
    assert!(ext_ids.starts_with(&base_ids[..base_ids.len() - 1]));
}

#[test]
fn tdd_live_engine_removes_unused_kdfblock() {
    let cu = include_str!("../kernels/sm120a/muse_glimmer_5090_live_engine.cu");
    assert!(
        !cu.contains("kDfBlock"),
        "unused static constexpr kDfBlock must be removed from muse_glimmer_5090_live_engine.cu"
    );
}
