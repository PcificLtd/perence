use std::path::Path;

const SYMBOL: &str = "dflash2_gather_ingest_sm120";

#[test]
fn blackwell_image_exports_dflash2_gather_ingest() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let source = std::fs::read_to_string(root.join("sm120/dflash2_ingest.cuh"))
        .expect("DFlash2 gather kernel");
    assert!(source.contains(&format!("void {SYMBOL}(")));
    let image = std::fs::read_to_string(root.join("qwen4_sm120.cu")).unwrap();
    assert!(image.contains("#include \"sm120/dflash2_ingest.cuh\""));
}

#[cfg(feature = "cuda")]
#[path = "common/standalone.rs"]
mod standalone;

#[cfg(feature = "cuda")]
mod gpu {
    use super::standalone::{cubin, dtod, measure};
    use super::*;
    use qwen4_kernels::CudaBackend;

    #[repr(C)]
    struct TapGather {
        src: u64,
        dst: u64,
        positions: u64,
        slots: u64,
        rows: [[i32; 3]; 256],
    }

    #[test]
    fn gather_exact_dflash2_taps_and_ring_coordinates_across_tile_boundaries() {
        const BYTES: usize = 20480;
        const INPUT: usize = 514;
        const OUTPUT: usize = 258;
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(&cubin(&backend, "dflash2_ingest"))
            .unwrap();
        let kernel = module.get_function(SYMBOL).unwrap();
        let stream = backend.raw_stream();
        let host: Vec<_> = (0..INPUT * BYTES)
            .map(|i| (i ^ (i >> 7) ^ (i >> 15) ^ (i >> 21)) as u8)
            .collect();
        let upload = |bytes: &[u8]| {
            let mut buf = backend.alloc_device_bytes_raw(bytes.len()).unwrap();
            buf.copy_from_host(bytes).unwrap();
            buf
        };
        let src = upload(&host);
        let dst = upload(&vec![0xa5; OUTPUT * BYTES]);
        let positions = upload(&[0xa5; OUTPUT * 4]);
        let slots = upload(&[0xa5; OUTPUT * 4]);
        let launch = |rows: &[[i32; 3]]| {
            let mut plan = TapGather {
                src: src.device_ptr(),
                dst: dst.device_ptr(),
                positions: positions.device_ptr(),
                slots: slots.device_ptr(),
                rows: [[0; 3]; 256],
            };
            for tile in rows.chunks(256) {
                plan.rows[..tile.len()].copy_from_slice(tile);
                let mut args = [std::ptr::from_mut(&mut plan).cast()];
                unsafe {
                    kernel
                        .launch((5, tile.len() as u32, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
                plan.dst += (tile.len() * BYTES) as u64;
                plan.positions += (tile.len() * 4) as u64;
                plan.slots += (tile.len() * 4) as u64;
            }
        };
        let rows: Vec<_> = (0..257)
            .rev()
            .map(|i| [2 * i + 1, 1_045_000 + i, i % 64])
            .collect();
        launch(&rows);
        backend.synchronize().unwrap();
        let mut actual_src = vec![0; INPUT * BYTES];
        let mut actual_dst = vec![0; OUTPUT * BYTES];
        let mut actual_pos = [0; OUTPUT * 4];
        let mut actual_slots = [0; OUTPUT * 4];
        src.copy_to_host(&mut actual_src).unwrap();
        dst.copy_to_host(&mut actual_dst).unwrap();
        positions.copy_to_host(&mut actual_pos).unwrap();
        slots.copy_to_host(&mut actual_slots).unwrap();
        assert!(actual_src == host);
        for (i, &[tap, pos, slot]) in rows.iter().enumerate() {
            let start = tap as usize * BYTES;
            assert!(
                actual_dst[i * BYTES..(i + 1) * BYTES] == host[start..start + BYTES],
                "row {i}"
            );
            assert_eq!(actual_pos[4 * i..4 * i + 4], pos.to_le_bytes());
            assert_eq!(actual_slots[4 * i..4 * i + 4], slot.to_le_bytes());
        }
        assert!(actual_dst[rows.len() * BYTES..].iter().all(|&b| b == 0xa5));
        assert_eq!(actual_pos[rows.len() * 4..], [0xa5; 4]);
        assert_eq!(actual_slots[rows.len() * 4..], [0xa5; 4]);
        let (lib, copy) = dtod();
        for n in [1, 8, 32, 64] {
            let rows: Vec<_> = (0..n)
                .flat_map(|i| [[4 * i, 10, i], [4 * i + 1, 11, i]])
                .collect();
            let baseline = measure(&backend, &|| {
                for i in 0..n as u64 {
                    let into = dst.device_ptr() + i * 2 * BYTES as u64;
                    let from = src.device_ptr() + i * 4 * BYTES as u64;
                    assert_eq!(unsafe { copy(into, from, 2 * BYTES, stream) }, 0);
                }
            });
            let fused = measure(&backend, &|| launch(&rows));
            eprintln!(
                "DFlash2 slots={n} copy_only_us={baseline:.3} fused_with_metadata_us={fused:.3}"
            );
        }
        unsafe { libc::dlclose(lib) };
    }
}
