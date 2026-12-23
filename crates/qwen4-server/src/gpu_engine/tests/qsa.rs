use super::*;

#[test]
fn ordered_selector_balances_independent_rows_against_history_length() {
    for rows in [9, 17, 29, 33, 128, 256, 512] {
        assert_eq!(qsa_selector_block(rows, 8_448), (1, 512));
        assert_eq!(qsa_selector_block(rows, 131_104), (1, 512));
    }
    for rows in [768, 1024] {
        assert_eq!(qsa_selector_block(rows, 8_448), (0, 128));
        assert_eq!(qsa_selector_block(rows, 15_616), (0, 128));
        assert_eq!(qsa_selector_block(rows, 24_832), (1, 512));
    }
    for rows in [2048, 4096, 8192, 10_240] {
        assert_eq!(qsa_selector_block(rows, 2_560), (0, 128));
        assert_eq!(qsa_selector_block(rows, 10_752), (0, 128));
        assert_eq!(qsa_selector_block(rows, 68_096), (1, 512));
        assert_eq!(qsa_selector_block(rows, 248_320), (1, 512));
    }
}

#[test]
fn mixed_prefill_maps_the_new_score_tiles_before_publishing_the_extended_history() {
    let start = 65_536;
    let rows = 1024;
    let limit = 1_048_576;
    let end = start + rows;
    let plan = |valid, max| qsa_forward_plan_at(valid, start, rows, max, 4096);
    assert_eq!(plan(start - 1, limit), None);
    assert_eq!(plan(start, end - 1), None);
    assert_eq!(plan(start, limit), Some(true));
    let (grid, stride) = qsa_bm32_grid_and_stride(188, rows, end - 1, limit / 4, 4096);
    assert!(grid * 32 * stride * 2 > 32 * 1024 * 1024);
    assert!(end.div_ceil(QSA_BLOCK_TOKENS) * QSA_HEAD_DIM > 2 * 1024 * 1024);
    let body = include_str!("../prefill.rs")
        .split_once("fn step_mixed_prefill_decode_cuda(")
        .unwrap()
        .1
        .split_once("if plan.is_some() {")
        .unwrap()
        .1;
    let mapping = body
        .find("q.ensure_mapped(end, true, p_rows)?;")
        .expect("map before writing");
    let upload = body.find("q.positions.device_ptr()").unwrap();
    let publish = body.find("q.valid_len =").unwrap();
    assert!(mapping < upload && upload < publish);
}

#[test]
fn split_scoring_requires_a_compatible_image_and_a_sparse_prefill() {
    let batches = |enabled, sm, rows, tile, grid, stride| {
        qsa_score_batches(enabled, sm, rows, tile, grid, stride).collect::<Vec<_>>()
    };
    assert_eq!(batches(true, 188, 29, 16, 2, 131_104), [(0..29, 2, 188)]);
    assert_eq!(batches(true, 188, 33, 32, 2, 65_568), [(0..33, 2, 188)]);
    assert_eq!(batches(true, 188, 32, 32, 1, 65_568), [(0..32, 1, 376)]);
    assert_eq!(batches(true, 188, 16, 16, 1, 4096), [(0..16, 1, 64)]);
    assert_eq!(batches(true, 188, 8192, 32, 256, 2048), [(0..8192, 256, 2)]);
    assert_eq!(batches(true, 188, 2048, 32, 64, 512), [(0..2048, 64, 1)]);
    assert_eq!(batches(true, 188, 8, 16, 1, 4096), [(0..8, 1, 1)]);
    assert_eq!(
        batches(false, 188, 10240, 32, 188, 262144),
        [(0..10240, 188, 1)]
    );
    for sm in [48, 120, 170, 184, 192, 256] {
        assert_eq!(batches(true, sm, 29, 16, 2, 131_104), [(0..29, 2, 1)]);
    }
}

#[test]
fn split_scoring_preserves_every_row_when_the_next_segment_reuses_the_score_matrix() {
    let plan = qsa_score_batches(true, 188, 10_240, 32, 188, 248_320).collect::<Vec<_>>();
    assert_eq!(plan, [(0..6016, 188, 2), (6016..10_240, 132, 2)]);
    for rows in (9usize..=128).chain([129, 256, 511, 2048, 4096, 8192, 10_239, 10_240]) {
        let tile = if rows < 32 { 16 } else { 32 };
        let plan = if tile == 16 {
            qsa_tc_score_grid_and_stride
        } else {
            qsa_bm32_grid_and_stride
        };
        for end in [16_384, 16_385, 262_144, 524_368, 1_048_576] {
            let blocks = 262_144;
            let (grid, stride) = plan(188, rows, end - 1, blocks, 4096);
            let mut next = 0;
            for (region, x, splits) in qsa_score_batches(true, 188, rows, tile, grid, stride) {
                assert_eq!(region.start, next);
                assert_eq!(region.start % tile, 0);
                assert_eq!(x, region.len().div_ceil(tile));
                assert!(x <= grid);
                assert!((2..=376).contains(&splits));
                assert!(splits <= stride.div_ceil(1024 / tile));
                assert!(x * tile * stride <= 4096 * blocks * 2);
                next = region.end;
            }
            assert_eq!(next, rows);
        }
    }
}
