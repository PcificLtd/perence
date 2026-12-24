const SCORERS: [(&str, usize); 2] = [
    ("qsa_indexer_score_topk_tc_fp8_split_v35_sm120", 16),
    (
        "qsa_indexer_score_topk_tc_fp8_bm32_1pass_split_v36_sm120",
        32,
    ),
];

const KEEP: usize = 512;
const SELECTORS: [(&str, u32); 2] = [
    ("qsa_select_ordered_128_pro6000_sm120a", 128),
    ("qsa_select_ordered_512_pro6000_sm120a", 512),
];

fn ordered_ids(keys: &[u16]) -> [i32; KEEP] {
    let mut ids: Vec<_> = (0..keys.len()).collect();
    if ids.len() > KEEP {
        ids.select_nth_unstable_by_key(KEEP, |&i| (std::cmp::Reverse(keys[i]), i));
        ids.truncate(KEEP);
        ids.sort_unstable();
    }
    let mut selected = [-1; KEEP];
    for (out, i) in selected.iter_mut().zip(ids) {
        *out = i as i32;
    }
    selected
}

#[test]
fn pro_decode_orders_ties_independently_of_block_completion_order() {
    let mut scores = vec![3u16; 250_014];
    scores[200_000..200_016].fill(0x7f80);
    scores[201_000] = 4;
    let expected = ordered_ids(&scores);
    assert_eq!(expected[494], 494);
    assert_eq!(expected[495], 200_000);
    assert_eq!(expected[511], 201_000);
    let source = include_str!("../kernels/sm120/qsa.cuh");
    let (_, decode) = source
        .split_once("void qsa_decode_topk_select_sort_v36_sm120(")
        .unwrap();
    let (body, _) = decode.split_once("\n}").unwrap();
    assert!(body.contains("qsa_buffered_tie_limit("));
    assert!(body.contains("qsa_ordered_prefix<256>"));
    assert!(body.contains("#ifdef QWEN4_PRO6000_SM120A"));
}

#[test]
fn pro_image_exports_both_split_scorers_without_replacing_other_cards() {
    let source = include_str!("../kernels/sm120/qsa.cuh");
    for (symbol, _) in SELECTORS {
        let (prefix, _) = source.split_once(symbol).expect("dedicated selector");
        assert!(
            prefix
                .rsplit_once("#ifdef QWEN4_PRO6000_SM120A")
                .is_some_and(|(_, body)| !body.contains("#endif"))
        );
    }
    for (symbol, tile) in SCORERS {
        let (declaration, _) = source.split_once(symbol).expect("new split entry");
        assert!(
            declaration
                .rsplit_once("#ifdef QWEN4_PRO6000_SM120A")
                .is_some_and(|(_, body)| !body.contains("#endif"))
        );
        assert!(source.contains(&format!("void {}(", symbol.replace("_split_", "_"))));
        let selector = format!("qsa_select_ordered<{}>(", tile * 8);
        assert_eq!(
            source.matches(&selector).count(),
            2,
            "ordered serial and split paths"
        );
    }
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use qwen4_kernels::{ComputeBackend as _, CudaBackend, DeviceBuffer};
    use std::{path::Path, process::Command, sync::OnceLock};

    static IMAGE: OnceLock<Vec<u8>> = OnceLock::new();

    fn image() -> Vec<u8> {
        if let Some(path) = std::env::var_os("QWEN4_TEST_CUBIN") {
            return std::fs::read(path).unwrap();
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/sm120");
        let out = std::env::temp_dir().join(format!("qsa_ordered_{}.cubin", std::process::id()));
        let status = Command::new(
            std::env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into()),
        )
        .args(qwen4_kernels::nvcc_cubin_args(12, 0))
        .args(["-DQWEN4_PRO6000_SM120A", "-x", "cu", "--pre-include"])
        .arg(root.join("common.cuh"))
        .arg(root.join("qsa.cuh"))
        .arg("-o")
        .arg(&out)
        .status()
        .unwrap();
        assert!(status.success());
        let bytes = std::fs::read(&out).unwrap();
        std::fs::remove_file(out).unwrap();
        bytes
    }

    fn upload<T: bytemuck::Pod>(backend: &CudaBackend, values: &[T]) -> DeviceBuffer {
        let mut b = backend.alloc_device_bytes_raw(size_of_val(values)).unwrap();
        b.copy_from_host(bytemuck::cast_slice(values)).unwrap();
        b
    }

    #[test]
    fn decode_sorts_buffered_and_unbuffered_ties_and_resets_histograms() {
        let backend = CudaBackend::new(0).unwrap();
        if backend.device_properties().sm_count != qwen4_core::RTX_PRO_6000_SM_COUNT {
            return;
        }
        let module = backend.load_cubin_module(IMAGE.get_or_init(image)).unwrap();
        let kernel = module
            .get_function("qsa_decode_topk_select_sort_v36_sm120")
            .unwrap();
        let shapes = [
            (507, 0, 0, 0),
            (513, 2, 1, 1),
            (8192, 256, 127, 1),
            (8191, 257, 124, 1),
            (65536, 3500, 415, 0x4500),
            (250013, 4096, 496, 1),
            (250014, 249998, 496, 1),
            (250012, 218, 18, 0x4500),
        ];
        let rows = shapes.len();
        for stride in [250_015usize, 250_016] {
            let positions = shapes.map(|(n, ..)| (n * 4 - 1) as i32);
            let mut keys = vec![0xffffu16; rows * stride];
            let mut hist = vec![0u32; rows * 256];
            let mut expected = vec![-7; (rows + 1) * KEEP];
            let mut counts = vec![-7; rows + 1];
            for (r, &(n, ties, keep, low)) in shapes.iter().enumerate() {
                let row = &mut keys[r * stride..r * stride + n];
                row.fill(low);
                if n > KEEP {
                    let wins = KEEP - keep - 16;
                    for i in 0..wins + ties {
                        row[i * (n - 16) / (wins + ties)] = if i < wins {
                            if i % 2 == 0 { 0x4502 } else { 0x4600 }
                        } else {
                            0x4501
                        };
                    }
                    row[n - 16..].fill(0x7f80);
                    for &k in row.iter() {
                        hist[r * 256 + (k >> 8) as usize] += 1;
                    }
                }
                expected[r * KEEP..(r + 1) * KEEP].copy_from_slice(&ordered_ids(row));
                counts[r] = n.min(KEEP) as i32;
            }
            let pos = upload(&backend, &positions);
            let scores = upload(&backend, &keys);
            let lo = upload(&backend, &vec![0u32; rows * 256]);
            let meta = upload(&backend, &vec![0u32; rows * 4]);
            let eq = upload(&backend, &vec![0u32; rows * 4096]);
            for parts in [1, 24, 64, 24] {
                let hi = upload(&backend, &hist);
                let mut ids = vec![-7i32; expected.len()];
                let mut num = vec![-7i32; counts.len()];
                let sel = upload(&backend, &ids);
                let count = upload(&backend, &num);
                let mut ptrs = [&pos, &scores, &hi, &lo, &meta, &eq, &sel, &count]
                    .map(DeviceBuffer::device_ptr);
                let mut dims = [stride as i32, rows as i32];
                let mut args = [std::ptr::null_mut(); 10];
                for (arg, n) in args[..8].iter_mut().zip(&mut ptrs) {
                    *arg = std::ptr::from_mut(n).cast();
                }
                for (arg, n) in args[8..].iter_mut().zip(&mut dims) {
                    *arg = std::ptr::from_mut(n).cast();
                }
                unsafe {
                    kernel
                        .launch(
                            (rows as u32, parts, 1),
                            (256, 1, 1),
                            0,
                            backend.raw_stream(),
                            &mut args,
                        )
                        .unwrap();
                }
                backend.synchronize().unwrap();
                sel.copy_to_host(bytemuck::cast_slice_mut(&mut ids))
                    .unwrap();
                count
                    .copy_to_host(bytemuck::cast_slice_mut(&mut num))
                    .unwrap();
                assert_eq!(num, counts);
                for (r, (actual, wanted)) in ids.chunks(KEEP).zip(expected.chunks(KEEP)).enumerate()
                {
                    assert!(actual == wanted, "row {r}, stride {stride}, parts {parts}");
                }
                for (buf, width) in [(&hi, 256), (&lo, 256), (&meta, 4)] {
                    let mut data = vec![1u32; rows * width];
                    buf.copy_to_host(bytemuck::cast_slice_mut(&mut data))
                        .unwrap();
                    assert!(data.iter().all(|&n| n == 0));
                }
            }
        }
    }

    #[test]
    fn split_scores_match_serial_and_choose_lower_indices_at_ties() {
        let backend = CudaBackend::new(0).unwrap();
        if backend.device_properties().sm_count != qwen4_core::RTX_PRO_6000_SM_COUNT {
            return;
        }
        let module = backend.load_cubin_module(IMAGE.get_or_init(image)).unwrap();
        for (symbol, tile) in SCORERS {
            let kernel = module.get_function(symbol).unwrap();
            let rows = if tile == 16 { 17usize } else { 257usize };
            let stride = (262_144 + rows).div_ceil(128) * 32;
            let mut positions: Vec<_> = (262_144..262_144 + rows as i32).collect();
            positions[0] = 2043;
            let pos = upload(&backend, &positions);
            let mut q = vec![0x3f80u16; rows * 512];
            q[512..1024].fill(0);
            let queries = upload(&backend, &q);
            let keys = upload(&backend, &vec![0x38u8; stride * 128]);
            let scales: Vec<_> = (0..stride)
                .map(|i| {
                    if i % 193 == 0 {
                        1.0f32
                    } else if i % 7 == 0 {
                        0.5
                    } else {
                        0.125
                    }
                })
                .collect();
            let scales = upload(&backend, &scales);
            let run = |parts: u32, grid: usize, selector: Option<(&str, u32)>| {
                let mut scores = vec![0xccccu16; (rows + 1) * stride];
                let mut ids = vec![-7i32; (rows + 1) * KEEP];
                let mut counts = vec![-7i32; rows + 1];
                let score = upload(&backend, &scores);
                let sel = upload(&backend, &ids);
                let count = upload(&backend, &counts);
                let launch = |ptr: u64, x: usize, y: u32| {
                    let mut data = [
                        ptr,
                        keys.device_ptr(),
                        scales.device_ptr(),
                        pos.device_ptr(),
                        0,
                        score.device_ptr(),
                        sel.device_ptr(),
                        count.device_ptr(),
                    ];
                    let mut dims = [stride as i32, stride as i32, rows as i32];
                    let mut args = [std::ptr::null_mut(); 11];
                    for (arg, n) in args[..8].iter_mut().zip(&mut data) {
                        *arg = std::ptr::from_mut(n).cast();
                    }
                    for (arg, n) in args[8..].iter_mut().zip(&mut dims) {
                        *arg = std::ptr::from_mut(n).cast();
                    }
                    unsafe {
                        kernel
                            .launch(
                                (x as u32, y, 1),
                                ((tile * 8) as u32, 1, 1),
                                0,
                                backend.raw_stream(),
                                &mut args,
                            )
                            .unwrap();
                    }
                };
                launch(queries.device_ptr(), grid, parts);
                if let Some((name, threads)) = selector {
                    let kernel = module.get_function(name).unwrap();
                    let mut data = [&pos, &score, &sel, &count].map(DeviceBuffer::device_ptr);
                    let mut dims = [stride as i32; 2];
                    let mut args = [std::ptr::null_mut(); 6];
                    for (arg, n) in args[..4].iter_mut().zip(&mut data) {
                        *arg = std::ptr::from_mut(n).cast();
                    }
                    for (arg, n) in args[4..].iter_mut().zip(&mut dims) {
                        *arg = std::ptr::from_mut(n).cast();
                    }
                    unsafe {
                        kernel
                            .launch(
                                (rows as u32, 1, 1),
                                (threads, 1, 1),
                                0,
                                backend.raw_stream(),
                                &mut args,
                            )
                            .unwrap();
                    }
                } else if parts > 1 {
                    launch(0, rows, 1);
                }
                backend.synchronize().unwrap();
                score
                    .copy_to_host(bytemuck::cast_slice_mut(&mut scores))
                    .unwrap();
                sel.copy_to_host(bytemuck::cast_slice_mut(&mut ids))
                    .unwrap();
                count
                    .copy_to_host(bytemuck::cast_slice_mut(&mut counts))
                    .unwrap();
                (scores, ids, counts)
            };
            let grid = rows.div_ceil(tile);
            let (scores, _, counts) = run(1, grid, None);
            let mut expected = vec![-7; (rows + 1) * KEEP];
            for (r, &position) in positions.iter().enumerate() {
                let n = (position as usize + 4) / 4;
                let row = &scores[r * stride..(r + 1) * stride];
                assert_eq!(counts[r], n.min(KEEP) as i32);
                if n > KEEP {
                    assert_eq!(row[n - 1], 0x7f80);
                }
                let dst = &mut expected[r * KEEP..(r + 1) * KEEP];
                dst.copy_from_slice(&ordered_ids(&row[..n]));
            }
            assert_eq!(counts[rows], -7);
            let (_, serial, num) = run(1, 1, None);
            assert!(serial == expected);
            assert_eq!(num, counts);
            for (parts, selector) in [
                (1, None),
                (2, None),
                (3, None),
                (188, None),
                (188, Some(SELECTORS[0])),
                (188, Some(SELECTORS[1])),
            ] {
                let (actual, selected, num) = run(parts, grid, selector);
                assert!(actual == scores, "score mismatch at {tile} x {parts}");
                assert!(
                    selected == expected,
                    "selection mismatch at {tile} x {parts}"
                );
                assert_eq!(num, counts);
            }
        }
    }
}
