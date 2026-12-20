use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args.get(1).expect("model_dir arg");
    let cubin = args.get(2).expect("cubin arg");
    let out_path = args.get(3).expect("out.bin arg");

    let mut rgba = vec![0u8; 64 * 64 * 4];
    for px in rgba.chunks_exact_mut(4) {
        px[0] = 255;
        px[3] = 255;
    }
    let image = perence_spark::vision_preprocess::preprocess_rgba(
        64,
        64,
        &rgba,
        &perence_spark::vision_preprocess::VisionConfig::default(),
    )
    .expect("preprocess");
    eprintln!(
        "patches={} grid={}x{} tiles={}x{} placeholders={}",
        image.patches.len(),
        image.patches_h,
        image.patches_w,
        image.tiles_h,
        image.tiles_w,
        image.placeholder_token_ids.len()
    );
    let patch_dim = image.patches[0].len();
    let flat: Vec<f32> = image.patches.iter().flatten().copied().collect();

    let config = inkling2_core::Inkling2Config::inkling2_mini();
    let cubin_bytes = std::fs::read(cubin).expect("read cubin");
    let mut engine_config = inkling2_model::EngineConfig::new(config);
    engine_config.cubin_path = Some(Path::new(cubin).to_path_buf());
    engine_config.checkpoint_dir = Some(Path::new(model_dir).to_path_buf());
    let mut engine =
        inkling2_model::InklingGpuEngine::with_cuda(engine_config, &cubin_bytes).expect("engine");
    engine
        .load_weights_checkpoint(Path::new(model_dir))
        .expect("load weights");

    let feats = engine
        .encode_vision(&flat, patch_dim, image.patches_h, image.patches_w)
        .expect("encode_vision");
    let dim = 2304;
    eprintln!("features={} rows={}", feats.len(), feats.len() / dim);
    for row in feats.chunks(dim).enumerate() {
        let (i, r) = row;
        let mean: f32 = r.iter().sum::<f32>() / r.len() as f32;
        let absmax = r.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "row {i} mean={mean:.6} absmax={absmax:.4} first8={:?}",
            &r[..8.min(r.len())]
        );
    }
    let mut bytes = Vec::with_capacity(feats.len() * 4);
    for v in &feats {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(out_path, bytes).expect("write out");
}
