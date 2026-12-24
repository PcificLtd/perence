use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
use perence_a100::weights::{Image, Kind, PLE_TABLE};
use qwen4_core::DType;
use qwen4_weights::write_safetensors_file;

const PLE: &str = "model.language_model.layers.1.ple.ple_embedding";
const GU: &str = "model.language_model.layers.0.mlp.experts.gate_up_proj";
const GROUPS: &[&[&str]] = &[
    &[
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
    ],
    &[
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
    ],
    &[
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
    ],
];

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qwen-a100-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let source = dir.join("model");
        let draft = dir.join("draft");
        fs::create_dir(&source).unwrap();
        fs::create_dir(&draft).unwrap();
        let bf = |values: &[f32]| {
            values
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>()
        };
        let gu = bf(&[
            -127., -2.5, -1.5, 0.5, 1.5, 2.5, 3.5, 127., 0., 0., 0., -0., 0., 0., 0., 0., -254.,
            -5., -3., 1., 3., 5., 7., 254., -0.5, -0.1, -0.03, 0., 0.03, 0.08, 0.13, 0.5,
        ]);
        let matrix = vec![bf16::from_f32(-0.75); 256];
        let raw = bytemuck::cast_slice::<bf16, u8>(&matrix);
        let shards: Vec<_> = (0..128)
            .map(|i| {
                (
                    format!("{PLE}.ngram_embedding.shard_{i}.weight"),
                    vec![bf16::from_f32(i as f32); 128],
                )
            })
            .collect();
        let names: Vec<_> = GROUPS
            .iter()
            .flat_map(|g| {
                g.iter()
                    .map(|suffix| format!("model.language_model.layers.0.{suffix}"))
            })
            .collect();
        let multipliers = format!("{PLE}.layer_multipliers");
        let offsets = format!("{PLE}.ngram_heads_offsets");
        let vocabs = format!("{PLE}.ngram_heads_vocab_sizes");
        let mut tensors: Vec<(&str, DType, &[usize], &[u8])> = vec![
            (GU, DType::BF16, &[2, 2, 8], bytemuck::cast_slice(&gu)),
            ("lm_head.weight", DType::BF16, &[64, 4], raw),
            (
                "model.visual.blocks.0.mlp.linear_fc1.weight",
                DType::BF16,
                &[64, 4],
                raw,
            ),
            (
                "model.language_model.layers.0.mlp.gate.weight",
                DType::BF16,
                &[64, 4],
                raw,
            ),
            ("mtp.fc_embedding.weight", DType::BF16, &[64, 4], raw),
            (
                &multipliers,
                DType::I64,
                &[3],
                bytemuck::cast_slice(&[3i64, 5, 7]),
            ),
            (
                &offsets,
                DType::I64,
                &[16],
                bytemuck::cast_slice(&[0i64; 16]),
            ),
            (
                &vocabs,
                DType::I64,
                &[16],
                bytemuck::cast_slice(&[8i64; 16]),
            ),
        ];
        for name in &names {
            tensors.push((name, DType::BF16, &[64, 4], raw));
        }
        for (name, values) in shards.iter().rev() {
            tensors.push((name, DType::BF16, &[1, 128], bytemuck::cast_slice(values)));
        }
        write_safetensors_file(&source.join("weights.safetensors"), &tensors).unwrap();
        write_safetensors_file(
            &draft.join("draft.safetensors"),
            &[(
                "layers.0.self_attn.q_proj.weight",
                DType::BF16,
                &[64, 4],
                raw,
            )],
        )
        .unwrap();
        Self(dir)
    }
    fn file(&self) -> PathBuf {
        self.0.join("image.a8")
    }
    fn try_pack(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_a100-pack"))
            .arg(self.0.join("model"))
            .arg(self.0.join("draft"))
            .arg(self.file())
            .output()
            .unwrap()
    }
    fn pack(&self) -> Image {
        let out = self.try_pack();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        Image::open(&self.file()).unwrap()
    }
}

fn data<'a>(image: &'a Image, name: &str) -> &'a [u8] {
    let t = image.tensor(name).unwrap();
    &image.data()[t.offset..t.offset + t.bytes]
}

#[test]
fn expert_rows_round_ties_to_even_and_preserve_sensitive_weights() {
    let f = Fixture::new();
    let img = f.pack();
    img.verify().unwrap();
    assert_eq!(img.tensor(GU).unwrap().shape, [2, 2, 8]);
    assert_eq!(img.tensor(GU).unwrap().kind, Kind::I8);
    let vals = bytemuck::cast_slice::<u8, i8>(data(&img, GU));
    assert_eq!(
        vals,
        [
            -127, -2, -2, 0, 2, 2, 4, 127, 0, 0, 0, 0, 0, 0, 0, 0, -127, -2, -2, 0, 2, 2, 4, 127,
            -127, -25, -8, 0, 8, 20, 33, 127
        ]
    );
    let scale = format!("{GU}.scale");
    assert_eq!(img.tensor(&scale).unwrap().shape, [4]);
    assert_eq!(
        bytemuck::cast_slice::<u8, f32>(data(&img, &scale)),
        [1., 1., 2., 0.5 / 127.]
    );
    assert_eq!(img.tensor("lm_head.weight").unwrap().kind, Kind::I8);
    assert!(img.tensor("mtp.fc_embedding.weight").is_err());
    for name in [
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "draft.layers.0.self_attn.q_proj.weight",
    ] {
        assert_eq!(img.tensor(name).unwrap().kind, Kind::BF16);
        assert_eq!(
            bytemuck::cast_slice::<u8, bf16>(data(&img, name)),
            [bf16::from_f32(-0.75); 256]
        );
    }
}

#[test]
fn projection_groups_and_sorted_ngram_shards_are_contiguous() {
    let f = Fixture::new();
    let image = f.pack();
    assert!(image.tensors().values().all(|t| t.offset % 256 == 0));
    assert_eq!(image.data().as_ptr() as usize % 4096, 0);
    for group in GROUPS {
        for suffix in ["", ".scale"] {
            let tensors: Vec<_> = group
                .iter()
                .map(|s| {
                    image
                        .tensor(&format!("model.language_model.layers.0.{s}{suffix}"))
                        .unwrap()
                })
                .collect();
            for pair in tensors.windows(2) {
                assert_eq!(pair[0].offset + pair[0].bytes, pair[1].offset);
            }
        }
    }
    let ple = image.tensor(PLE_TABLE).unwrap();
    assert_eq!(ple.offset % 4096, 0);
    assert_eq!(ple.shape, [128, 128]);
    assert_eq!(ple.offset + ple.bytes, image.data().len());
    for (i, row) in bytemuck::cast_slice::<u8, bf16>(data(&image, PLE_TABLE))
        .as_chunks::<128>()
        .0
        .iter()
        .enumerate()
    {
        assert_eq!(*row, [bf16::from_f32(i as f32); 128]);
    }
    assert_eq!(
        bytemuck::cast_slice::<u8, i64>(data(&image, &format!("{PLE}.layer_multipliers"))),
        [3, 5, 7]
    );
    for key in ["ngram_heads_offsets", "ngram_heads_vocab_sizes"] {
        assert_eq!(
            image.tensor(&format!("{PLE}.{key}")).unwrap().kind,
            Kind::I64
        );
    }
}

#[test]
fn corruption_and_truncation_are_detected() {
    let f = Fixture::new();
    let img = f.pack();
    let mut bytes = fs::read(f.file()).unwrap();
    let bad = f.0.join("bad.a8");
    fs::write(&bad, &bytes[..bytes.len() - 1]).unwrap();
    assert!(Image::open(&bad).is_err());
    bytes[0] ^= 1;
    fs::write(&bad, &bytes).unwrap();
    assert!(Image::open(&bad).is_err());
    bytes[0] ^= 1;
    bytes[60] ^= 1;
    fs::write(&bad, &bytes).unwrap();
    assert!(Image::open(&bad).is_err());
    bytes[60] ^= 1;
    let payload = bytes.len() - img.data().len();
    bytes[payload + img.tensor(GU).unwrap().offset] ^= 1;
    fs::write(&bad, &bytes).unwrap();
    assert!(Image::open(&bad).unwrap().verify().is_err());
}

#[test]
fn invalid_input_never_replaces_a_good_image() {
    let f = Fixture::new();
    let _img = f.pack();
    let before = fs::read(f.file()).unwrap();
    let path = f.0.join("model").join("bad.safetensors");
    for (dtype, bytes) in [(DType::BF16, vec![0x80u8, 0x7f]), (DType::U8, vec![7u8])] {
        write_safetensors_file(
            &path,
            &[(
                "model.language_model.layers.0.linear_attn.out_proj.weight",
                dtype,
                &[1, 1],
                &bytes,
            )],
        )
        .unwrap();
        assert!(!f.try_pack().status.success());
        assert_eq!(before, fs::read(f.file()).unwrap());
    }
    fs::remove_file(path).unwrap();
    fs::write(
        f.0.join("model/model.safetensors.index.json"),
        r#"{"weight_map":{"missing":"absent.safetensors"}}"#,
    )
    .unwrap();
    assert!(!f.try_pack().status.success());
    assert_eq!(before, fs::read(f.file()).unwrap());
}

#[test]
fn audit_checks_every_value_against_both_original_checkpoints() {
    let f = Fixture::new();
    let image = f.pack();
    let audit = || {
        Command::new(env!("CARGO_BIN_EXE_a100-pack"))
            .arg("--audit")
            .arg(f.0.join("model"))
            .arg(f.0.join("draft"))
            .arg(f.file())
            .output()
            .unwrap()
    };
    let checked = audit();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&checked.stdout).unwrap();
    assert_eq!(report["total"]["values"], 2080);
    assert_eq!(report["layers"]["0"]["values"], 1824);
    assert_eq!(report["layers"]["lm_head"]["values"], 256);
    assert!(report["total"]["cosine"].as_f64().unwrap() > 0.999);
    assert_eq!(report["total"]["max_abs"], 1.);
    assert_eq!(
        report["total"]["raw_bytes"],
        128 * 128 * 2 + 3 * 512 + 35 * 8
    );
    let mut bytes = fs::read(f.file()).unwrap();
    let pos = bytes.len() - image.data().len() + image.tensor(GU).unwrap().offset;
    drop(image);
    bytes[pos] ^= 1;
    fs::write(f.file(), &bytes).unwrap();
    let bad = audit();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains(GU));
    bytes[pos] ^= 1;
    fs::write(f.file(), &bytes).unwrap();
    write_safetensors_file(
        &f.0.join("draft/draft.safetensors"),
        &[(
            "layers.0.self_attn.q_proj.weight",
            DType::BF16,
            &[64, 4],
            &[0; 512],
        )],
    )
    .unwrap();
    let bad = audit();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("draft.layers.0"));
}

#[test]
fn output_path_cannot_replace_an_input_checkpoint() {
    let f = Fixture::new();
    let input = f.0.join("model/weights.safetensors");
    let expected = fs::read(&input).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_a100-pack"))
        .arg(f.0.join("model"))
        .arg(f.0.join("draft"))
        .arg(f.0.join("model/../model/weights.safetensors"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(fs::read(&input).unwrap(), expected);
}

#[test]
fn upload_reads_the_validated_file_after_path_replacement() {
    use std::os::unix::fs::FileExt;
    let f = Fixture::new();
    let image = f.pack();
    fs::rename(f.file(), f.file().with_extension("original")).unwrap();
    fs::write(f.file(), [0u8; 128]).unwrap();
    let (file, offset) = image.source();
    let mut bytes = vec![0; image.data().len()];
    file.read_exact_at(&mut bytes, offset as u64).unwrap();
    assert_eq!(bytes, image.data());
}

#[test]
fn hopper_rows_use_native_e4m3_from_original_bf16_and_reject_integer_images() {
    use perence_a100::weights::Format;
    let f = Fixture::new();
    let path = f.0.join("hopper.h8");
    Format::Fp8
        .pack(&f.0.join("model"), &f.0.join("draft"), &path)
        .unwrap();
    assert!(Image::open(&path).is_err());
    let image = Format::Fp8.open(&path).unwrap();
    image.verify().unwrap();
    assert_eq!(image.tensor(GU).unwrap().kind, Kind::E4M3);
    assert_eq!(image.tensor("lm_head.weight").unwrap().kind, Kind::E4M3);
    assert_eq!(
        image
            .tensor("model.language_model.layers.0.mlp.gate.weight")
            .unwrap()
            .kind,
        Kind::BF16
    );
    assert_eq!(
        image
            .tensor("draft.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .kind,
        Kind::BF16
    );
    assert_eq!(image.tensor(PLE_TABLE).unwrap().kind, Kind::BF16);
    let s: &[f32] = bytemuck::cast_slice(data(&image, &format!("{GU}.scale")));
    assert_eq!(s, [127. / 448., 1., 254. / 448., 0.5 / 448.]);
    let q = data(&image, GU);
    assert_eq!(&q[..8], &[0xfe, 0xd1, 0xcb, 0x3e, 0x4b, 0x51, 0x54, 0x7e]);
    assert_eq!(&q[8..16], &[0, 0, 0, 128, 0, 0, 0, 0]);
    assert_eq!(&q[..8], &q[16..24]);
    let audit = image.audit(&f.0.join("model"), &f.0.join("draft")).unwrap();
    assert!(audit["total"]["normalized_rmse"].as_f64().unwrap() < 0.04);
    f.pack();
    assert!(Format::Fp8.open(&f.file()).is_err());
}

#[test]
fn cache_precision_is_explicit_and_four_bit_is_never_valid() {
    use perence_a100::weights::Format;
    use qwen4_core::KvCacheDType::{BF16, FP8E4M3};
    assert_eq!(Format::Fp8.cache(None).unwrap(), FP8E4M3);
    assert_eq!(Format::Fp8.cache(Some("fp8")).unwrap(), FP8E4M3);
    assert_eq!(Format::Fp8.cache(Some("bf16")).unwrap(), BF16);
    assert_eq!(Format::Int8.cache(None).unwrap(), BF16);
    assert!(Format::Int8.cache(Some("fp8")).is_err());
    for invalid in ["nvfp4", "fp4", "int8", "e5m2", ""] {
        assert!(Format::Fp8.cache(Some(invalid)).is_err());
    }
}
