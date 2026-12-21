//! Additive TP2 runtime contract checks (core geometry + engine options).
//! TP1 behavior must stay identical; TP2 local geometry matches the frozen
//! board contract.

use nemochonk_core::{
    LocalTpGeo, NemoChonkConfig, TpConfig,
};

#[test]
fn tp1_and_tp2_geometry_contract_and_manifest_validation() {
    let tp1_geo = LocalTpGeo::for_tp(1).expect("tp1 geo");
    let tp2_geo = LocalTpGeo::for_tp(2).expect("tp2 geo");

    assert_eq!(tp1_geo.tp_size, 1);
    assert_eq!(tp1_geo.hidden_size, 3072);
    assert_eq!(tp1_geo.gdp_qdim, 3072);
    assert_eq!(tp1_geo.gdp_kdim, 9216);
    assert_eq!(tp1_geo.gdp_vdim, 4608);
    assert_eq!(tp1_geo.gdp_conv_dim, 16_896);
    assert_eq!(tp1_geo.gdp_out_dim, 1536);
    assert_eq!(tp1_geo.gdp_qkv_gate_dim, 18_432);
    assert_eq!(tp1_geo.gdp_db_dim, 96);
    assert_eq!(tp1_geo.dsa_qdim, 4096);
    assert_eq!(tp1_geo.dsa_qkv_rows, 4608);
    assert_eq!(tp1_geo.dsa_wo_cols, 4096);
    assert_eq!(tp1_geo.dense_ffn_hidden_dim, 12_288);
    assert_eq!(tp1_geo.moe_expert_hidden_dim, 4096);
    assert_eq!(tp1_geo.moe_expert_latent_dim, 768);

    assert_eq!(tp2_geo.gdp_n_qk_heads, 12);
    assert_eq!(tp2_geo.gdp_n_v_heads, 12);
    assert_eq!(tp2_geo.gdp_qdim, 1536);
    assert_eq!(tp2_geo.gdp_kdim, 4608);
    assert_eq!(tp2_geo.gdp_vdim, 2304);
    assert_eq!(tp2_geo.gdp_conv_dim, 8448);
    assert_eq!(tp2_geo.gdp_out_dim, 768);
    assert_eq!(tp2_geo.gdp_qkv_gate_dim, 9216);
    assert_eq!(tp2_geo.gdp_db_dim, 48);
    assert_eq!(tp2_geo.dsa_n_heads, 8);
    assert_eq!(tp2_geo.dsa_n_kv_heads, 1);
    assert_eq!(tp2_geo.dsa_qdim, 2048);
    assert_eq!(tp2_geo.dsa_qkv_rows, 2560);
    assert_eq!(tp2_geo.dsa_wo_cols, 2048);
    assert_eq!(tp2_geo.dense_ffn_hidden_dim, 6144);
    assert_eq!(tp2_geo.moe_expert_hidden_dim, 2048);
    assert_eq!(tp2_geo.moe_expert_latent_dim, 768);

    let base = NemoChonkConfig::nano_95b_a7b();
    tp1_geo.validate_config(&base).expect("tp1 manifest config matches");
    let tp2_cfg = base.clone().with_tp_size(2);
    tp2_geo.validate_config(&tp2_cfg).expect("tp2 local config matches");
    assert!(tp2_geo.validate_config(&base).is_err(), "full manifest must be rejected for TP2");
    assert!(tp1_geo.validate_config(&tp2_cfg).is_err(), "sharded manifest must be rejected for TP1");

    // KV/indexer/MTP geometry stays replicated and untouched by with_tp_size(2).
    assert_eq!(tp2_cfg.dsa_n_kv_heads, 1);
    assert_eq!(tp2_cfg.dsa_indexer_n_heads, 4);
    assert_eq!(tp2_cfg.dsa_indexer_head_dim, 128);
    assert_eq!(tp2_cfg.moe_num_experts, 512);
    assert_eq!(tp2_cfg.moe_expert_latent_dim, 768);
    assert_eq!(tp2_cfg.vocab_size, 262_144);
    assert_eq!(tp2_cfg.blocks.len(), 40);
    assert_eq!(tp2_cfg.num_gdp_blocks(), 32);
    assert_eq!(tp2_cfg.num_dsa_blocks(), 8);
    assert_eq!(tp2_cfg.num_dense_ffn_blocks(), 4);
    assert_eq!(tp2_cfg.num_moe_blocks(), 28);
    assert_eq!(tp2_cfg.gdp_conv_dim(), 8448);
    assert_eq!(tp2_cfg.gdp_output_dim(), 768);
    assert_eq!(
        tp2_cfg.kv_and_indexer_bytes_per_token(nemochonk_core::KvCacheDType::Fp8E4M3, true),
        base.kv_and_indexer_bytes_per_token(nemochonk_core::KvCacheDType::Fp8E4M3, true),
        "KV cache rows per token are unchanged for TP2"
    );

    assert!(LocalTpGeo::for_tp(0).is_err());
    assert!(LocalTpGeo::for_tp(3).is_err());
    assert!(TpConfig::new(2, 2).is_err());
    assert_eq!(TpConfig::default(), TpConfig::tp1());
    assert_eq!(TpConfig::new(2, 1).unwrap().tp_rank, 1);
}

#[cfg(feature = "cuda")]
#[test]
fn engine_options_tp_defaults_preserve_tp1() {
    use nemochonk_model::gpu_engine::{EngineOptions, TpOptions, TpTransportKind};

    let opts = EngineOptions::default();
    assert_eq!(opts.tp_size, 1);
    assert_eq!(opts.tp_rank, 0);
    assert_eq!(opts.tp_port, 18_765);
    assert!(!opts.tp_follower);
    assert_eq!(opts.tp_transport, TpTransportKind::Auto);
    assert!(opts.tp_ip.is_none());
    assert!(opts.tp_peer.is_none());
    assert!(opts.tp_rdma_dev.is_none());
    assert!(opts.tp_gid_index.is_none());
    assert!(opts.tp_cubin.is_none());

    let tp = TpOptions::default();
    assert_eq!(tp.tp_size, 1);
    assert_eq!(tp.port, 18_765);
    assert_eq!(TpTransportKind::parse("auto").unwrap(), TpTransportKind::Auto);
    assert_eq!(TpTransportKind::parse("RDMA").unwrap(), TpTransportKind::Rdma);
    assert_eq!(TpTransportKind::parse("tcp").unwrap(), TpTransportKind::Tcp);
    assert!(TpTransportKind::parse("nvlink").is_err());
}

#[cfg(all(feature = "cuda", not(feature = "tp2")))]
#[test]
fn load_with_tp_bails_cleanly_when_tp2_feature_is_absent() {
    use nemochonk_model::gpu_engine::{EngineOptions, NemoChonkGpuEngine, TpOptions};

    let opts = EngineOptions {
        tp_size: 2,
        tp_rank: 0,
        ..EngineOptions::default()
    };
    let err = NemoChonkGpuEngine::load_with_tp(
        "/nonexistent/ncbin",
        "/nonexistent/cubin",
        opts,
        Some(TpOptions {
            tp_size: 2,
            tp_rank: 0,
            ..TpOptions::default()
        }),
    )
    .err()
    .expect("tp_size=2 must bail without tp2 feature");
    assert!(
        err.to_string().contains("tp2"),
        "error should mention missing tp2 feature, got: {err}"
    );
}
