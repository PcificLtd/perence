use qwen4_server::live_server::protocol::{format_perence_cache_headers, parse_kv_dtype};

#[test]
fn shared_serving_contract_supports_ampere() {
    assert_eq!(
        parse_kv_dtype("bf16").unwrap(),
        qwen4_core::KvCacheDType::BF16
    );
    assert!(parse_kv_dtype("int4").is_err());
    assert!(
        format_perence_cache_headers(3072, 0)
            .to_lowercase()
            .contains("x-perence-cached-tokens: 3072")
    );
}
