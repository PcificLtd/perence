use perence_a100::cache::{Ngrams, PAGE, Pool, Row, WORDS};

#[test]
fn shared_prefix_keeps_owned_pages_and_private_tail() {
    let mut pool = Pool::new(3, 4 * PAGE).unwrap();
    assert_eq!(pool.extend(0, PAGE + 3).unwrap().pages, [0, 1]);
    let fork = pool.fork(0, 1).unwrap();
    assert_eq!(fork.pages, [0, 2]);
    assert_eq!(fork.tail, Some((1, 2)));
    assert_eq!(pool.release(0).unwrap(), [1]);
    assert_eq!(pool.len(1), PAGE + 3);
    assert_eq!(pool.available(), 2 * PAGE);
    let mut released = pool.release(1).unwrap();
    released.sort_unstable();
    assert_eq!(released, [0, 2]);
    assert_eq!(pool.available(), 4 * PAGE);
}

#[test]
fn page_exhaustion_is_atomic_and_unaligned_rewind_releases_surplus() {
    let mut pool = Pool::new(2, 2 * PAGE).unwrap();
    pool.extend(0, PAGE + 1).unwrap();
    assert!(pool.extend(0, 3 * PAGE).is_err());
    assert!(pool.fork(0, 1).is_err());
    assert_eq!(pool.len(0), PAGE + 1);
    assert_eq!(pool.len(1), 0);
    assert_eq!(pool.rewind(0, PAGE).unwrap(), [1]);
    assert_eq!(pool.fork(0, 1).unwrap().tail, None);
    assert_eq!(pool.release(0).unwrap(), Vec::<i32>::new());
    assert_eq!(pool.extend(1, 2 * PAGE).unwrap().pages, [1]);
    assert_eq!(pool.available(), 0);
    assert!(pool.extend(1, 0).is_err());
    assert!(pool.extend(1, 1_048_577).is_err());
    assert!(pool.extend(3, 2).is_err());
}

#[test]
fn lexical_history_stops_at_document_boundaries_and_uses_wrapping_i64() {
    let r = Row::from_history(4, &[9, 248044, 810], 2).unwrap();
    assert_eq!((r.prev, r.prev2), (248044, 248044));
    let s = Row::from_history(2, &[248044, 10, 20, 30], 3).unwrap();
    assert_eq!(
        (s.slot, s.pos, s.token, s.prev, s.prev2),
        (2, 3, 30, 20, 10)
    );
    let mut n = Ngrams {
        factors: [1, 3, 7],
        sizes: [127; 16],
        offsets: std::array::from_fn(|i| (127 * i) as i64),
    };
    let mut ids = [0usize; 16];
    n.indices(&s, &mut ids);
    assert_eq!(ids[0], 30 ^ 60);
    assert_eq!(ids[8], (30 ^ 60 ^ 70) + 8 * 127);
    n.factors[0] = i64::MAX;
    n.indices(&s, &mut ids);
    assert_eq!(ids[0], ((-30i64) ^ 60).rem_euclid(127) as usize);
    let source: Vec<u16> = (0..16 * 127 * 128).map(|x| x as u16).collect();
    let mut dst = [0u16; WORDS];
    assert!(n.gather_rows(&[s], &source, &mut dst, || false));
    assert_eq!(dst[1024], source[ids[8] * 128]);
    assert!(Row::from_history(0, &[248320], 0).is_err());
    assert!(Row::from_history(1, &[], 0).is_err());
}

fn reference(n: &Ngrams, row: &Row) -> [usize; 16] {
    let a = n.factors[0].wrapping_mul(i64::from(row.token))
        ^ n.factors[1].wrapping_mul(i64::from(row.prev));
    let b = a ^ n.factors[2].wrapping_mul(i64::from(row.prev2));
    std::array::from_fn(|j| {
        (n.offsets[j] + (if j < 8 { a } else { b }).rem_euclid(n.sizes[j])) as usize
    })
}

#[test]
fn lexical_blocks_match_each_row_across_slots_and_irregular_tails() {
    let sizes = std::array::from_fn(|i| (i * 17 + 1) as i64);
    let mut len = 0;
    let groups = Ngrams {
        factors: [i64::MAX - 2, i64::MIN + 47, i64::MAX / 7],
        sizes,
        offsets: std::array::from_fn(|i| {
            let at = len;
            len += sizes[i];
            at
        }),
    };
    let source = (0..len * 128)
        .map(|i| ((i * 31) ^ (i >> 8)) as u16)
        .collect::<Vec<_>>();
    let ids = (0..259)
        .map(|i| {
            if i % 31 == 0 {
                248044
            } else {
                (i * 7813 + 99) % 248044
            }
        })
        .collect::<Vec<_>>();
    let rows = (0..ids.len())
        .map(|i| Row::from_history((i * 7) % 64, &ids, i).unwrap())
        .collect::<Vec<_>>();
    let mut expected = vec![0; rows.len() * WORDS];
    for (row, out) in rows.iter().zip(expected.as_chunks_mut::<WORDS>().0) {
        for (chunk, id) in out.as_chunks_mut::<128>().0.iter_mut().zip(reference(&groups, row)) {
            chunk.copy_from_slice(&source[id * 128..id * 128 + 128]);
        }
    }
    for len in [
        0, 1, 2, 3, 4, 7, 8, 11, 16, 29, 31, 32, 47, 63, 64, 65, 127, 256, 259,
    ] {
        let mut dst = vec![0xfdea; len * WORDS + 2];
        let mut calls = 0;
        assert!(
            groups.gather_rows(&rows[..len], &source, &mut dst[1..1 + len * WORDS], || {
                calls += 1;
                false
            })
        );
        assert_eq!(calls, len.div_ceil(64));
        assert_eq!(dst[0], 0xfdea);
        assert_eq!(dst[1 + len * WORDS], 0xfdea);
        assert!(
            expected[..len * WORDS] == dst[1..1 + len * WORDS],
            "{len} rows"
        );
    }
}

#[test]
fn lexical_workers_preserve_row_order_and_cancel_from_the_caller() {
    let groups = Ngrams {
        factors: [i64::MIN + 1, 11, 43],
        sizes: [383; 16],
        offsets: std::array::from_fn(|h| h as i64 * 383),
    };
    let source = (0..16 * 383 * 128)
        .map(|i| (i ^ i >> 11) as u16)
        .collect::<Vec<_>>();
    let ids = (0..4103).map(|i| (i * 8527) % 248044).collect::<Vec<_>>();
    let rows = (0..ids.len())
        .map(|p| Row::from_history(p % 64, &ids, p).unwrap())
        .collect::<Vec<_>>();
    let mut dst = vec![0u16; WORDS * rows.len()];
    let caller = std::thread::current().id();
    for len in [193, 513, 1027, 2047, 4103] {
        let rows = &rows[..len];
        let dst = &mut dst[..len * WORDS];
        dst.fill(0xffff);
        assert!(!groups.gather_rows(rows, &source, dst, || true));
        assert!(dst.iter().all(|&v| v == 0xffff));
        for panic in [false, true] {
            let mut calls = 0;
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                groups.gather_rows(rows, &source, dst, || {
                    assert_eq!(caller, std::thread::current().id());
                    calls += 1;
                    if panic && calls == 2 {
                        panic!("caller disconnected");
                    }
                    calls == 2
                })
            }));
            assert_eq!(calls, 2);
            assert_eq!(outcome.ok(), (!panic).then_some(false));
            assert!(dst[64 * WORDS..].iter().all(|&v| v == 0xffff));
        }
        assert!(groups.gather_rows(rows, &source, dst, || false));
        for (r, out) in rows.iter().zip(dst.as_chunks::<WORDS>().0) {
            for (h, id) in reference(&groups, r).into_iter().enumerate() {
                assert_eq!(
                    &out[h * 128..h * 128 + 128],
                    &source[id * 128..id * 128 + 128]
                );
            }
        }
    }
}

#[test]
fn released_long_prompts_reuse_the_lowest_resident_page_first() {
    let mut pool = perence_a100::cache::Pool::new(3, 256 * 1024).unwrap();
    assert_eq!(pool.extend(0, 256 * 900).unwrap().pages[0], 0);
    pool.fork(0, 1).unwrap();
    assert!(pool.release(0).unwrap().is_empty());
    pool.rewind(1, 256 * 20).unwrap();
    assert_eq!(pool.extend(2, 1).unwrap().pages, [20]);
    pool.release(1).unwrap();
    assert_eq!(pool.extend(2, 257).unwrap().pages, [0]);
}

#[test]
fn hopper_keeps_full_context_distinct_from_shared_tail_storage() {
    use perence_a100::cache::LIMIT;
    let mut pool = Pool::hopper(76, LIMIT).unwrap();
    let tokens = pool.available();
    assert_eq!(tokens, LIMIT + 64 * PAGE);
    let half = LIMIT / 2;
    for i in 0..2 {
        pool.extend(i, half + 29).unwrap();
        let (a, b) = pool.fork(i, i + 2).unwrap().tail.unwrap();
        assert_ne!(a, b);
    }
    assert!(pool.extend(0, LIMIT + 1).is_err());
    assert_eq!(pool.available(), tokens - LIMIT - 4 * PAGE);
    for i in 0..4 {
        pool.release(i).unwrap();
    }
    assert_eq!(pool.available(), tokens);
    assert_eq!(pool.extend(0, LIMIT).unwrap().pages.len(), 4096);
    assert!(
        pool.extend(1, 64 * PAGE)
            .unwrap()
            .pages
            .iter()
            .all(|&p| p >= 4096)
    );
    assert!(pool.extend(1, 65 * PAGE).is_err());
    assert_eq!(Pool::hopper(2, 4 * PAGE).unwrap().available(), 4 * PAGE);
    assert!(Pool::hopper(2, LIMIT + PAGE).is_err());
}
