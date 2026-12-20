const TEXT: usize = 0xa80;
const COUNT: usize = 0x7a8;
const START: usize = 0x920;
const END: usize = 0xdb0;

fn field(word: u128, bit: u32, mask: u128, value: u128) -> u128 {
    assert_eq!(value & !mask, 0);
    (word & !(mask << bit)) | value << bit
}

fn stall(word: u128, cycles: u128) -> u128 {
    field(word, 105, if cycles == 15 { 31 } else { 15 }, cycles)
}

fn rename(r: u128) -> u128 {
    match r {
        44 => 92,
        40 => 96,
        74 | 75 => 100 + r - 74,
        68 | 69 => 102 + r - 68,
        62 | 63 => 104 + r - 62,
        54 | 55 => 106 + r - 54,
        65 => 108,
        53 => 109,
        90 => 110,
        82 => 111,
        72 => 112,
        64 => 113,
        _ => unreachable!("unexpected register in pinned loop"),
    }
}

fn loop_branch(word: u128, pc: usize, target: usize) -> u128 {
    let offset = (target as i32 - pc as i32 - 16) / 4;
    let low = field(word, 16, 255, (offset & 255) as u128);
    field(low, 34, 0x3fffffff, ((offset >> 8) & 0x3fffffff) as u128)
}

fn pipeline(get: &impl Fn(usize) -> u128, first: &[u128], second: &[u128], gap: u128) -> Vec<u128> {
    let clear = field(field(get(0xbe0), 24, 255, 255), 116, 63, 32);
    let mut code = vec![clear];
    code.extend(first.iter().map(|&w| stall(w, gap)));
    let tail: Vec<_> = (0..8)
        .map(|i| {
            let mma = second_mma(get, i);
            stall(field(mma, 116, 63, if i == 0 { 3 } else { 0 }), 15)
        })
        .collect();
    code.extend(tail.iter().map(|&w| field(w, 12, 15, 1)));
    for (i, &load) in second.iter().enumerate() {
        if i == 8 {
            code.push(field(get(0xa30), 116, 63, 32));
        }
        code.push(stall(
            field(field(load, 110, 7, (i / 8) as u128), 113, 7, 5),
            gap,
        ));
    }
    for pc in MMA {
        code.push(first_mma(get(pc)));
    }
    code.extend([get(0xbd0), get(0xbe0)]);
    for i in 0..12 {
        code.push(field(
            get(0xbf0 + i * 16),
            116,
            63,
            if i == 0 { 32 } else { 0 },
        ));
    }
    code.push(loop_branch(get(END), START + code.len() * 16, START + 16));
    code.extend(tail);
    code.push(get(0xda0));
    code
}

const MMA: [usize; 8] = [0xa20, 0xa40, 0xa80, 0xaa0, 0xae0, 0xb00, 0xb40, 0xb70];
fn first_mma(word: u128) -> u128 {
    stall(field(word, 122, 15, 0) & !(1 << 51), 15)
}
fn second_mma(get: &impl Fn(usize) -> u128, i: usize) -> u128 {
    let mut mma = get(0xcb0 + 32 * i);
    for bit in [24, 32, 40, 52] {
        mma = field(mma, bit, 255, rename((mma >> bit) & 255));
    }
    mma
}

fn buffered(get: &impl Fn(usize) -> u128, first: &[u128], mode: &str, gap: u128) -> Vec<u128> {
    let mut code = Vec::new();
    let second: Vec<_> = first
        .iter()
        .map(|&load| {
            let dest = (load >> 16) & 255;
            let offset = match dest {
                44 | 40 => 512,
                65 | 53 => 64,
                90 | 82 | 72 | 64 => 32,
                _ => 256,
            };
            let barrier = match (load >> 110) & 7 {
                2 => 0,
                3 => 1,
                4 => 5,
                _ => unreachable!(),
            };
            let word = field(load, 16, 255, rename(dest)) + (offset << 40);
            field(word, 110, 7, barrier)
        })
        .collect();
    if mode == "pipeline" {
        return pipeline(get, first, &second, gap);
    }
    if mode == "paired" {
        for (&a, b) in first.iter().zip(second) {
            code.extend([a, b]);
        }
    } else {
        code.extend_from_slice(first);
        code.extend(second);
    }
    let nop = get(0xa30);
    for pc in MMA {
        code.extend([first_mma(get(pc)), nop]);
    }
    for i in 0..8 {
        let mut mma = second_mma(get, i);
        mma = field(mma, 116, 63, if i == 0 { 0x23 } else { 0 });
        if i < 2 {
            code.extend([stall(mma, 14), stall(get(0xbd0 + 16 * i), 1), nop]);
        } else if i < 7 {
            let updates = [0, 3, 6, 8, 10, 12];
            let range = updates[i - 2]..updates[i - 1];
            code.push(stall(mma, 16 - 2 * range.len() as u128));
            for j in range {
                code.push(field(get(0xbf0 + 16 * j), 116, 63, 0));
            }
        } else {
            code.extend([mma, get(0xda0)]);
        }
    }
    for w in &mut code[..32] {
        *w = stall(*w, gap);
    }
    code
}

fn weight_hint(load: u128, delta: u128) -> u128 {
    load ^ ((delta & 0xf0) << 80) ^ ((delta & 0x0f) << 68)
}

pub fn variants(image: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    let hash = image.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    if image.len() != 20616 || hash != 0x3ddaf1cf5ae8b687 {
        return Err(format!(
            "unsupported document_up cubin ({hash:016x}), expected the CUDA 13.0.88 sm_121a build"
        ));
    }
    let get = |pc: usize| u128::from_le_bytes(image[TEXT + pc..TEXT + pc + 16].try_into().unwrap());
    let mut out = Vec::new();
    for order in ["original", "critical", "weights"] {
        let mut first: Vec<_> = (START..0xa20).step_by(16).map(get).collect();
        if order == "critical" {
            first.sort_by_key(|w| (w >> 110) & 7);
        }
        if order == "weights" {
            first.sort_by_key(|w| !matches!((w >> 16) & 255, 44 | 40 | 65 | 53));
        }
        for gap in [4, 1] {
            for mode in ["pipeline", "single", "double", "paired"] {
                if mode == "single" && order == "original" && gap == 4 {
                    continue;
                }
                let mut bytes = image.to_vec();
                let code = if mode == "single" {
                    first
                        .iter()
                        .enumerate()
                        .map(|(i, &w)| stall(w, if i == 15 { 1 } else { gap }))
                        .collect()
                } else {
                    bytes[COUNT] = 120;
                    let words = buffered(&get, &first, mode, gap);
                    assert_eq!(
                        words.len() * 16,
                        END - START + 16 * usize::from(mode == "pipeline")
                    );
                    words
                };
                for (slot, word) in bytes[TEXT + START..TEXT + END + 16]
                    .chunks_exact_mut(16)
                    .zip(code)
                {
                    slot.copy_from_slice(&word.to_le_bytes());
                }
                out.push((format!("{mode}-{order}-{gap}"), bytes));
            }
        }
    }
    for (name, delta) in [
        ("evict-first", 0x10),
        ("no-allocate", 0x40),
        ("l2-128", 2),
        ("l2-256", 3),
    ] {
        let mut bytes = image.to_vec();
        for pc in [0x9b0, 0x9c0, 0xb60, 0xba0] {
            bytes[TEXT + pc..TEXT + pc + 16]
                .copy_from_slice(&weight_hint(get(pc), delta).to_le_bytes());
        }
        out.push((name.to_owned(), bytes));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_tensor_stall_clears_no_yield() {
        let mma = 0x000fe20000043e1c_75a0354a281c747f;
        assert_eq!(stall(mma, 15), 0x000fde0000043e1c_75a0354a281c747f);
    }

    #[test]
    fn branch_to_loads_skips_initial_predicate_setup() {
        let old = 0x000fde000383ffff_fffffff800d81947;
        assert_eq!(loop_branch(old, 0xdb0, 0x920), old);
        assert_eq!(
            loop_branch(old, 0xd20, 0x930),
            0x000fde000383ffff_fffffffc00001947
        );
    }

    #[test]
    fn pipeline_drains_only_the_last_bank_and_preserves_accumulators() {
        let get = |pc| match pc {
            0xbe0 => 0x000fe20003f25070_000000ff3300720c,
            END => 0x000fde000383ffff_fffffff800d81947,
            0xcb0..=0xd90 => 0x004fde0000043e20_75a0414a2c20747f,
            _ => 0,
        };
        let code = pipeline(&get, &[0; 16], &[0; 16], 4);
        let at = |pc: usize| code[(pc - START) / 16];
        assert_eq!(code.len(), 74);
        assert_eq!(at(0xd20), 0x000fde000383ffff_fffffffc00001947);
        assert_eq!(at(0xa30), 0x003fde0000043e20_76e06c645c20147f);
        assert_eq!(at(0xd30), 0x003fde0000043e20_76e06c645c20747f);
    }

    #[test]
    fn weight_cache_hints_match_ptxas() {
        let load = 0x000ea8000c1e1d00_00000006582c7981;
        assert_eq!(weight_hint(load, 0x40), 0x000ea8000c5e1d00_00000006582c7981);
        assert_eq!(weight_hint(load, 0x10), 0x000ea8000c0e1d00_00000006582c7981);
        assert_eq!(weight_hint(load, 0x03), 0x000ea8000c1e1d30_00000006582c7981);
    }
}
