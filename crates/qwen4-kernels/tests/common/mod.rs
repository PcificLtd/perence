use std::path::Path;

pub const SM120_DOMAIN_HEADERS: [&str; 12] = [
    "sm120/common.cuh",
    "sm120/scrub.cuh",
    "sm120/gemv_gemm.cuh",
    "sm120/hc_and_norms.cuh",
    "sm120/gdn.cuh",
    "sm120/attention.cuh",
    "sm120/qsa.cuh",
    "sm120/moe.cuh",
    "sm120/lmhead.cuh",
    "sm120/dflash2.cuh",
    "sm120/dflash2_ingest.cuh",
    "sm120/vision_and_ple.cuh",
];

pub fn load_all_sm120_sources() -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    SM120_DOMAIN_HEADERS
        .iter()
        .map(|rel| {
            std::fs::read_to_string(dir.join(rel))
                .unwrap_or_else(|e| panic!("read kernels/{rel}: {e}"))
        })
        .collect::<Vec<_>>()
        .join("\n")
}
