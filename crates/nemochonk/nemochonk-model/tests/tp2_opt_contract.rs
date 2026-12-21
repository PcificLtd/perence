//! Additive round-5 optimization contract checks (R2 chunk knob, R3 group
//! parsing, R4 prefix checkpoint capacity). TP1/TP2 core geometry stays intact.

use nemochonk_core::{LocalTpGeo, NemoChonkConfig};

#[test]
fn core_tp_geometry_remains_locked_for_optimization_round() {
    let tp1 = LocalTpGeo::for_tp(1).expect("tp1 geo");
    let tp2 = LocalTpGeo::for_tp(2).expect("tp2 geo");
    assert_eq!(tp1.gdp_conv_dim, 16_896);
    assert_eq!(tp2.gdp_conv_dim, 8448);
    assert_eq!(tp2.dense_ffn_hidden_dim, 6144);
    assert_eq!(tp2.moe_expert_hidden_dim, 2048);
    assert_eq!(tp2.dsa_n_heads, 8);
    let tp2_cfg = NemoChonkConfig::nano_95b_a7b().with_tp_size(2);
    tp2.validate_config(&tp2_cfg).unwrap();
}

#[cfg(feature = "cuda")]
mod cuda_contract {
    use nemochonk_model::gpu_engine::{
        MAX_PREFIX_CHECKPOINTS, MtpDepthTracker, TP_AR_CHUNK_KIB_DEFAULT, TP_AR_CHUNK_KIB_MAX,
        TP_AR_CHUNK_KIB_MIN, TpReplicatedGroups, choose_mtp_depth_for_profile,
        parse_tp_ar_chunk_kib, parse_tp_replicated_env_flags, parse_tp_replicated_group_flags,
        parse_tp_replicated_group_list, parse_tp_replicated_groups, pick_optimal_mtp_depth,
        replicated_shapes_match_full, replicated_wo_shapes_match_full, tp_allgather_max_rows,
    };

    #[test]
    fn tp_ar_chunk_kib_defaults_and_clamps_512_to_8192() {
        assert_eq!(TP_AR_CHUNK_KIB_DEFAULT, 768);
        assert_eq!(TP_AR_CHUNK_KIB_MIN, 512);
        assert_eq!(TP_AR_CHUNK_KIB_MAX, 8192);
        assert_eq!(parse_tp_ar_chunk_kib(None), 768);
        assert_eq!(parse_tp_ar_chunk_kib(Some("")), 768);
        assert_eq!(parse_tp_ar_chunk_kib(Some("garbage")), 768);
        assert_eq!(parse_tp_ar_chunk_kib(Some("512")), 512);
        assert_eq!(parse_tp_ar_chunk_kib(Some("2048")), 2048);
        assert_eq!(parse_tp_ar_chunk_kib(Some("8192")), 8192);
        assert_eq!(parse_tp_ar_chunk_kib(Some("1024")), 1024);
        assert_eq!(parse_tp_ar_chunk_kib(Some("1")), 512);
        assert_eq!(parse_tp_ar_chunk_kib(Some("999999")), 8192);
    }

    #[test]
    fn replicated_group_parser_is_order_and_whitespace_tolerant() {
        assert_eq!(parse_tp_replicated_groups(""), (false, false));
        assert_eq!(parse_tp_replicated_groups("shared"), (true, false));
        assert_eq!(parse_tp_replicated_groups("dense"), (false, true));
        assert_eq!(parse_tp_replicated_groups(" dense , shared "), (true, true));
        assert_eq!(parse_tp_replicated_groups("SHARED,dense,unknown"), (true, true));
        assert_eq!(parse_tp_replicated_groups("nope"), (false, false));
    }

    #[test]
    fn manifest_replicated_group_list_defaults_empty_and_fails_closed_on_unknown() {
        assert_eq!(parse_tp_replicated_group_list(&[]).unwrap(), (false, false));
        assert_eq!(
            parse_tp_replicated_group_list(&["shared".into(), "dense".into()]).unwrap(),
            (true, true)
        );
        assert_eq!(
            parse_tp_replicated_group_list(&[" DENSE ".into(), "".into()]).unwrap(),
            (false, true)
        );
        assert!(parse_tp_replicated_group_list(&["shared".into(), "bogus".into()]).is_err());
    }

    #[test]
    fn replicated_group_parser_supports_gdp_dsa_wo_and_env_union() {
        let flags = parse_tp_replicated_group_flags(&[
            "shared".into(),
            "dense".into(),
            "gdp_wo".into(),
            " DSA_WO ".into(),
        ])
        .unwrap();
        assert_eq!(
            flags,
            TpReplicatedGroups {
                shared: true,
                dense: true,
                gdp_wo: true,
                dsa_wo: true,
            }
        );
        assert!(parse_tp_replicated_group_flags(&[]).unwrap() == TpReplicatedGroups::default());
        assert!(parse_tp_replicated_group_flags(&["gdp_wo".into(), "nope".into()]).is_err());
        // Legacy tuple view still exposes shared,dense and accepts new names.
        assert_eq!(
            parse_tp_replicated_group_list(&["gdp_wo".into(), "dsa_wo".into()]).unwrap(),
            (false, false)
        );
        let env = parse_tp_replicated_env_flags("gdp_wo, DSA_WO, shared, unknown");
        assert!(env.gdp_wo && env.dsa_wo && env.shared && !env.dense);
        let union = env.union(parse_tp_replicated_group_flags(&["dense".into(), "dsa_wo".into()]).unwrap());
        assert!(union.shared && union.dense && union.gdp_wo && union.dsa_wo && union.any());
        assert!(!parse_tp_replicated_env_flags("").any());
        assert_eq!(parse_tp_replicated_groups("Gdp_wo,dsa_wo"), (false, false));
    }

    #[test]
    fn allgather_row_chunking_covers_prefill_2048_for_both_wo_widths() {
        assert_eq!(tp_allgather_max_rows(786_432, 768), 512);
        assert_eq!(tp_allgather_max_rows(786_432, 2048), 192);
        assert_eq!(tp_allgather_max_rows(8_388_608, 768), 5461);
        assert_eq!(tp_allgather_max_rows(8_388_608, 2048), 2048);
        assert_eq!(tp_allgather_max_rows(512, 0), 1);
        assert_eq!(tp_allgather_max_rows(128, 2048), 1);
    }

    #[test]
    fn replicated_wo_shape_gate_requires_full_rows_and_cols() {
        assert!(replicated_wo_shapes_match_full(
            &[(3072, 1536), (3072, 1536)],
            3072,
            1536
        ));
        assert!(replicated_wo_shapes_match_full(
            &[(3072, 4096); 9],
            3072,
            4096
        ));
        assert!(!replicated_wo_shapes_match_full(&[(3072, 768)], 3072, 1536));
        assert!(!replicated_wo_shapes_match_full(&[(3072, 2048)], 3072, 4096));
        assert!(!replicated_wo_shapes_match_full(
            &[(3072, 4096), (3072, 2048)],
            3072,
            4096
        ));
        assert!(!replicated_wo_shapes_match_full(&[], 3072, 4096));
        assert!(!replicated_wo_shapes_match_full(&[(2048, 4096)], 3072, 4096));
    }

    #[test]
    fn replicated_shape_gate_requires_all_full_shapes() {
        assert!(replicated_shapes_match_full(&[(12_288, 3072, 3072, 12_288)], 12_288));
        assert!(replicated_shapes_match_full(
            &[(4096, 3072, 3072, 4096), (4096, 3072, 3072, 4096)],
            4096
        ));
        assert!(!replicated_shapes_match_full(&[(6144, 3072, 3072, 6144)], 12_288));
        assert!(!replicated_shapes_match_full(
            &[(4096, 3072, 3072, 4096), (2048, 3072, 3072, 2048)],
            4096
        ));
        assert!(!replicated_shapes_match_full(&[], 4096));
        assert!(!replicated_shapes_match_full(&[(12_288, 4096, 3072, 12_288)], 12_288));
    }

    #[test]
    fn adaptive_mtp_depth_uses_synchronized_profile_for_mirrored_ranks() {
        let mut tracker = MtpDepthTracker::default();
        for step in 0..60usize {
            let accepted = match step % 4 {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 3,
            };
            tracker.observe(3, accepted, 0.0);
        }
        let fast = [2.0f32, 3.0, 4.0, 5.0, 6.0];
        let slow = [80.0f32, 120.0, 150.0, 180.0, 220.0];
        let a = choose_mtp_depth_for_profile(3, true, &tracker, fast, false);
        let b = choose_mtp_depth_for_profile(3, true, &tracker, slow, false);
        assert_eq!(a, b, "mirrored TP ranks must ignore local timing differences");
        assert_eq!(choose_mtp_depth_for_profile(3, false, &tracker, fast, false), 3);
        assert_eq!(choose_mtp_depth_for_profile(2, false, &tracker, slow, false), 2);
        assert_eq!(choose_mtp_depth_for_profile(0, false, &tracker, fast, false), 1);
        assert_eq!(choose_mtp_depth_for_profile(9, false, &tracker, fast, false), 5);
        // TP1 keeps its measured-timing input path, but it remains a pure
        // function of the tracker plus whatever local profile is passed.
        let tp1 = choose_mtp_depth_for_profile(3, true, &tracker, fast, true);
        assert!((1..=3).contains(&tp1));
    }

    #[test]
    fn adaptive_mtp_seed_depth_respects_cap_1_to_3() {
        let tracker = MtpDepthTracker::default();
        let step_ms = [20.2f32, 23.8, 25.2, 26.8, 28.4];
        // Default priors prefer depth 3 when allowed, and clamp to the configured cap.
        assert_eq!(pick_optimal_mtp_depth(3, &tracker, step_ms), 3);
        assert_eq!(pick_optimal_mtp_depth(2, &tracker, step_ms), 2);
        assert_eq!(pick_optimal_mtp_depth(1, &tracker, step_ms), 1);
    }

    #[test]
    fn prefix_checkpoint_capacity_raised_for_caching_round() {
        const {
            assert!(
                MAX_PREFIX_CHECKPOINTS >= 32,
                "MAX_PREFIX_CKPTS should be raised to at least 32"
            );
        }
    }
}
