use super::*;
use std::path::PathBuf;

fn compare(label: &str, left: &[f32], right: &[f32]) {
    assert_eq!(left.len(), right.len());
    let mut changed = 0;
    let mut error = 0.;
    let mut norm = 0.;
    for (&a, &b) in left.iter().zip(right) {
        assert!(a.is_finite() && b.is_finite());
        changed += usize::from(a.to_bits() != b.to_bits());
        error += f64::from(a - b).powi(2);
        norm += f64::from(a).powi(2);
    }
    let relative = (error / norm).sqrt();
    eprintln!(
        "{label} changed={changed}/{} relative={relative:.10}",
        left.len()
    );
    assert_eq!(changed, 0);
}

#[test]
fn packed_prompts_preserve_state_and_isolation() -> Result<()> {
    let root = PathBuf::from(std::env::var("A100_CHECKPOINT")?);
    let mut dev = Device::open(&root.join("qwen.a8"), 8, 8192, 2048, true, true)?;
    let mapped = dev.bytes;
    let empty = Row::from_history(7, &[109], 0)?;
    assert!(dev.propose(&[empty], 7, false, None).is_err());
    dev.set_shortlist(&(0..32).collect::<Vec<i32>>())?;
    assert_eq!(dev.bytes, mapped + 32 * (2048 + 8));
    for len in [1, 2, 3, 4, 5, 8] {
        let mut rows = Vec::new();
        for slot in 0..8 {
            let ids: Vec<_> = (0..len)
                .map(|i| ((i * 313 + slot * 127 + 27) % 5009) as i32)
                .collect();
            for i in 0..len {
                rows.push(Row::from_history(slot, &ids, i)?);
            }
        }
        dev.step(&rows, len, Output::Logits, true)?;
        let expected: Vec<_> = dev
            .logits
            .chunks_exact(VOCAB_SIZE)
            .map(|scores| {
                scores
                    .iter()
                    .enumerate()
                    .reduce(|a, b| if b.1 > a.1 { b } else { a })
                    .unwrap()
                    .0 as i32
            })
            .collect();
        for slot in 0..8 {
            dev.clear(slot)?;
        }
        for _ in 0..4 {
            dev.step(&rows, len, Output::Greedy, true)?;
            assert_eq!(dev.picks, expected);
            for slot in 0..8 {
                dev.clear(slot)?;
            }
        }
    }
    compact(&mut dev)?;
    uniform(&mut dev)?;
    let (expected, after) = ragged(&mut dev, None)?;
    for i in 0..8 {
        let (outputs, next) = ragged(&mut dev, Some(i))?;
        let range = i * VOCAB_SIZE..(i + 1) * VOCAB_SIZE;
        compare(
            "isolation",
            &outputs[range.clone()],
            &expected[range.clone()],
        );
        compare("state", &next[range.clone()], &after[range]);
    }
    Ok(())
}

fn ragged(dev: &mut Device, keep: Option<usize>) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut rows = Vec::new();
    let mut ends = Vec::new();
    for (slot, (start, len)) in [
        (0, 1),
        (1, 8),
        (11, 15),
        (13, 16),
        (0, 17),
        (30, 31),
        (31, 64),
        (19, 275),
    ]
    .into_iter()
    .enumerate()
    {
        let n = start + len;
        let salt = if keep.is_none_or(|k| k == slot) {
            413
        } else {
            75093
        };
        let input: Vec<_> = (0..=n)
            .map(|i| ((i * 1789 + slot * 3571 + salt) % 87001) as i32)
            .collect();
        let block: Vec<_> = (0..=n)
            .map(|i| Row::from_history(slot, &input, i))
            .collect::<Result<_>>()?;
        if start != 0 {
            dev.prefill(&block[..start], Output::None, true, false, &|_| false)?;
        }
        rows.extend_from_slice(&block[start..n]);
        ends.push((block[n - 1], block[n]));
    }
    dev.pack(
        &rows,
        Output::Logits,
        Prompt {
            rows: rows.len(),
            count: ends.len(),
            save: true,
            emit: true,
            feed: true,
        },
    )?;
    let outputs = dev.logits.clone();
    let mut next = Vec::new();
    for (j, (last, row)) in ends.into_iter().enumerate() {
        dev.replay(last, Output::Logits)?;
        compare(
            "replay",
            &dev.logits,
            &outputs[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE],
        );
        dev.step(&[row], 1, Output::Logits, true)?;
        next.extend_from_slice(&dev.logits);
        dev.clear(j)?;
    }
    Ok((outputs, next))
}

#[test]
fn accepted_history_follows_the_slot_across_graph_replays() -> Result<()> {
    let root = PathBuf::from(std::env::var("A100_CHECKPOINT")?);
    let mut dev = Device::open(&root.join("qwen.a8"), 10, 8192, 1024, true, true)?;
    let mut expected = Vec::new();
    let inputs: Vec<Vec<_>> = (0..8)
        .map(|slot| {
            (0..512)
                .map(|i| (slot * 71 + i * 167 + 7) % 81013)
                .collect()
        })
        .collect();
    for copy in [true, false] {
        let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
        for round in 0..36 {
            order.rotate_left(3);
            if round % 3 == 1 {
                order.reverse();
            }
            let len = [4, 8, 8, 4, 4][round % 5];
            let mut rows = Vec::new();
            let mut accepted = Vec::new();
            for &slot in &order {
                let start = dev.position(slot);
                for i in start..start + len {
                    rows.push(Row::from_history(slot, &inputs[slot], i)?);
                }
                accepted.push(1 + ((round + slot) % len) as i32);
            }
            dev.verify(&rows, len, Output::Greedy)?;
            dev.commit(&accepted)?;
            if copy {
                for slot in 0..8 {
                    dev.fork(slot, 8)?;
                    dev.clear(8)?;
                }
            }
        }
        let rows = inputs
            .iter()
            .enumerate()
            .map(|(slot, ids)| Row::from_history(slot, ids, dev.position(slot)))
            .collect::<Result<Vec<_>>>()?;
        dev.step(&rows, 1, Output::Logits, true)?;
        if copy {
            expected.clone_from(&dev.logits);
        } else {
            compare("accepted history", &dev.logits, &expected);
        }
        for slot in 0..8 {
            dev.clear(slot)?;
        }
    }
    Ok(())
}

#[test]
fn cancelled_prompt_has_no_publishable_state() -> Result<()> {
    let root = PathBuf::from(std::env::var("A100_CHECKPOINT")?);
    let mut dev = Device::open(&root.join("qwen.a8"), 2, 8192, 2048, true, true)?;
    let ids: Vec<_> = (0..1024).map(|i| (i * 71 + 9327) % 85001).collect();
    let rows = (0..ids.len())
        .map(|i| Row::from_history(0, &ids, i))
        .collect::<Result<Vec<_>>>()?;
    let free = dev.available();
    dev.step(&rows, rows.len(), Output::Logits, false)?;
    let expected = dev.logits.clone();
    dev.clear(0)?;
    let probes = std::cell::Cell::new(0);
    dev.rules.unmasked(1.0, 1);
    let stop = dev.prefill(&rows, Output::Ranked, true, true, &|layer| {
        probes.set(probes.get() + 1);
        layer == 0 && probes.get() == 2
    })?;
    assert_eq!(stop, Some(0));
    assert_eq!(probes.get(), 2);
    assert_eq!(dev.position(0), 0);
    assert_eq!(dev.available(), free);
    assert!(dev.rules.filters().is_empty());
    for at in [0, 9, 21, 30] {
        dev.rules.unmasked(1.0, 1);
        let stop = dev.prefill(&rows, Output::Ranked, true, true, &|layer| layer >= at)?;
        assert!((at..=at + 7).contains(&stop.unwrap()));
        assert!(dev.rules.filters().is_empty());
        assert_eq!(dev.position(0), 0);
        assert_eq!(dev.available(), free);
        assert!(dev.replay(rows[1023], Output::Logits).is_err());
        assert_eq!(
            dev.prefill(&rows, Output::Logits, true, true, &|_| false)?,
            None
        );
        compare("recycled", &dev.logits, &expected);
        dev.replay(rows[1023], Output::Logits)?;
        compare("saved", &dev.logits, &expected);
        dev.clear(0)?;
    }
    Ok(())
}

fn compact(dev: &mut Device) -> Result<()> {
    let mut rows = Vec::new();
    let mut expected = Vec::new();
    let mut ends = Vec::new();
    let mut after = Vec::new();
    for (slot, (start, len)) in [
        (0, 1),
        (1, 8),
        (11, 5),
        (13, 2),
        (0, 4),
        (30, 3),
        (31, 4),
        (19, 5),
    ]
    .into_iter()
    .enumerate()
    {
        let n = start + len;
        let input: Vec<_> = (0..=n)
            .map(|i| ((i * 1789 + slot * 3571 + 413) % 87001) as i32)
            .collect();
        let block: Vec<_> = (0..=n)
            .map(|i| Row::from_history(slot, &input, i))
            .collect::<Result<_>>()?;
        if start != 0 {
            dev.prefill(&block[..start], Output::None, true, false, &|_| false)?;
        }
        dev.prefill(&block[start..n], Output::Logits, true, true, &|_| false)?;
        expected.extend_from_slice(&dev.logits);
        dev.step(&block[n..], 1, Output::Logits, true)?;
        after.extend_from_slice(&dev.logits);
        dev.clear(slot)?;
        if start != 0 {
            dev.prefill(&block[..start], Output::None, true, false, &|_| false)?;
        }
        rows.extend_from_slice(&block[start..n]);
        ends.push((block[n - 1], block[n]));
    }
    dev.pack(
        &rows,
        Output::Logits,
        Prompt {
            rows: rows.len(),
            count: ends.len(),
            save: true,
            emit: true,
            feed: true,
        },
    )?;
    compare("packed", &dev.logits, &expected);
    for (j, (last, next)) in ends.iter().enumerate() {
        dev.replay(*last, Output::Logits)?;
        compare(
            "replay",
            &dev.logits,
            &expected[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE],
        );
        dev.step(&[*next], 1, Output::Logits, true)?;
        compare(
            "next",
            &dev.logits,
            &after[j * VOCAB_SIZE..(j + 1) * VOCAB_SIZE],
        );
        dev.clear(j)?;
    }
    Ok(())
}

fn uniform(dev: &mut Device) -> Result<()> {
    for len in [1, 8, 17, 31, 64, 128, 256] {
        let mut rows = Vec::new();
        let mut last = Vec::new();
        for slot in 0..8 {
            let input: Vec<_> = (0..=len)
                .map(|i| ((i * 1789 + slot * 3571 + 413) % 87001) as i32)
                .collect();
            for i in 0..len {
                rows.push(Row::from_history(slot, &input, i)?);
            }
            last.push(Row::from_history(slot, &input, len)?);
        }
        dev.step(&rows, len, Output::None, false)?;
        dev.step(&last, 1, Output::Logits, true)?;
        let expected = dev.logits.clone();
        for slot in 0..8 {
            dev.clear(slot)?;
        }
        dev.pack(
            &rows,
            Output::None,
            Prompt {
                rows: rows.len(),
                count: 8,
                save: false,
                emit: false,
                feed: true,
            },
        )?;
        dev.step(&last, 1, Output::Logits, true)?;
        compare(&format!("uniform {len}"), &dev.logits, &expected);
        for slot in 0..8 {
            dev.clear(slot)?;
        }
    }
    Ok(())
}

#[test]
fn neighbors_and_order_cannot_change_a_large_batch_result() -> Result<()> {
    let root = PathBuf::from(std::env::var("A100_CHECKPOINT")?);
    let mut dev = Device::open(&root.join("qwen.a8"), 64, 65536, 8192, true, true)?;
    for count in [16, 32, 64] {
        let owner = count / 3;
        let mut expected = Vec::new();
        for trial in 0..3 {
            let mut order: Vec<_> = (0..count).collect();
            if trial == 2 {
                order.reverse();
            }
            let index = order.iter().position(|&s| s == owner).unwrap();
            let mut prefix = Vec::new();
            let mut next = Vec::new();
            for &slot in &order {
                let n = 35 + slot % 16;
                let salt = if slot == owner { 0 } else { trial * 29047 };
                let input = (0..n + 4)
                    .map(|i| ((i * 1789 + slot * 3571 + salt + 413) % 87001) as i32)
                    .collect::<Vec<_>>();
                for i in 0..n {
                    prefix.push(Row::from_history(slot, &input, i)?);
                }
                for i in n..n + 4 {
                    next.push(Row::from_history(slot, &input, i)?);
                }
            }
            dev.pack(
                &prefix,
                Output::Logits,
                Prompt {
                    rows: prefix.len(),
                    count,
                    save: true,
                    emit: true,
                    feed: true,
                },
            )?;
            let range = index * VOCAB_SIZE..(index + 1) * VOCAB_SIZE;
            let mut scores = dev.logits[range.clone()].to_vec();
            dev.verify(&next, 4, Output::Logits)?;
            scores.extend_from_slice(&dev.logits[range.start * 4..range.end * 4]);
            dev.commit(&vec![4; count])?;
            if trial == 0 {
                expected = scores;
            } else {
                compare(
                    &format!("neighbors {count} trial {trial}"),
                    &scores,
                    &expected,
                );
            }
            for slot in 0..count {
                dev.clear(slot)?;
            }
        }
    }
    Ok(())
}

#[test]
fn short_prompt_scores_survive_batch_size_changes() -> Result<()> {
    use qwen4_server::qwen4_tokenizer::Qwen4Tokenizer;
    let root = PathBuf::from(std::env::var("A100_CHECKPOINT")?);
    let tok = Qwen4Tokenizer::from_dir(root.join("qwen"))?;
    let mut dev = Device::open(&root.join("qwen.a8"), 32, 65536, 8192, true, true)?;
    let texts: Vec<String> = serde_json::from_str(include_str!("../../tests/quality.json"))?;
    let mut inputs = Vec::new();
    for (slot, text) in texts.iter().enumerate() {
        let ids = tok.tokenize_segment(text, true);
        ensure!(ids.len() > 4);
        inputs.push(
            (0..ids.len())
                .map(|i| Row::from_history(slot, &ids, i))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    let mut baseline = Vec::<f32>::new();
    ensure!(inputs.len() == 32);
    for count in [1, 2, 4, 8, 16, 32] {
        let mut all = Vec::new();
        for group in inputs.chunks_exact(count) {
            let mut prefix = Vec::new();
            let mut suffix = Vec::new();
            for seq in group {
                let (prompt, continuation) = seq.split_at(seq.len() - 4);
                prefix.extend_from_slice(prompt);
                suffix.extend_from_slice(continuation);
            }
            if count == 1 {
                dev.prefill(&prefix, Output::Logits, true, true, &|_| false)?;
            } else {
                dev.pack(
                    &prefix,
                    Output::Logits,
                    Prompt {
                        rows: prefix.len(),
                        count,
                        save: true,
                        emit: true,
                        feed: true,
                    },
                )?;
            }
            let starts = dev.logits.clone();
            dev.verify(&suffix, 4, Output::Logits)?;
            for i in 0..count {
                all.extend_from_slice(&starts[i * VOCAB_SIZE..(i + 1) * VOCAB_SIZE]);
                all.extend_from_slice(&dev.logits[i * 4 * VOCAB_SIZE..(i + 1) * 4 * VOCAB_SIZE]);
            }
            dev.commit(&vec![4; count])?;
            for seq in group {
                dev.clear(seq[0].slot as usize)?;
            }
        }
        if count == 1 {
            baseline = all;
            continue;
        }
        compare(&format!("short prompts batch {count}"), &baseline, &all);
    }
    Ok(())
}
