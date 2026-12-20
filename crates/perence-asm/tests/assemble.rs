use std::{fs, process::Command};

const SOURCE: &str = include_str!("../examples/affine.sass");

fn invoke(source: &str, valid: bool) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!(
        "perence-asm-{}-{}",
        std::process::id(),
        std::thread::current().name().unwrap()
    ));
    fs::create_dir_all(&dir).unwrap();
    let input = dir.join("input.sass");
    let output = dir.join("output.cubin");
    fs::write(&input, source).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_perence-asm"))
        .arg(&input)
        .arg(&output)
        .output()
        .unwrap();
    let bytes = fs::read(&output);
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(
        run.status.success(),
        valid,
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    if !valid {
        assert!(bytes.is_err());
        assert!(String::from_utf8_lossy(&run.stderr).contains("line "));
        return vec![];
    }
    bytes.unwrap()
}

#[test]
fn assembles_gb10_instructions_and_kernel_metadata() {
    let elf = invoke(SOURCE, true);
    let word = |i| u32::from_le_bytes(elf[i..i + 4].try_into().unwrap());
    assert_eq!(&elf[..4], b"\x7fELF");
    assert_eq!(word(48), 0x06007902);
    let sections = word(40) as usize;
    let names = word(sections + 64 + 24) as usize;
    let header = |name: &str| {
        (0..elf[60] as usize)
            .map(|i| sections + i * 64)
            .find(|&h| {
                let start = names + word(h) as usize;
                elf[start..].starts_with(format!("{name}\0").as_bytes())
            })
            .unwrap()
    };
    let section = |name: &str| {
        let header = header(name);
        let pos = word(header + 24) as usize;
        &elf[pos..pos + word(header + 32) as usize]
    };
    assert!(section(".nv.compat").starts_with(&[2, 9, 1, 0]));
    assert_eq!(word(header(".note.nv.tkinfo") + 8), 0x02000000);
    assert_eq!(word(header(".note.nv.cuinfo") + 8), 0x01000040);
    let code = section(".text.affine");
    let expected: [u128; 12] = [
        0x000fe20000000800_0000df00ff017b82,
        0x000e2e0000002100_0000000000057919,
        0x000e220000000a00_0000e000ff027b82,
        0x000e620008000a00_00006b00ff0477ac,
        0x001fcc00078e0002_0000000405027825,
        0x000e220000000a00_0000e200ff047b82,
        0x002e24000c1e1900_0000000402007981,
        0x001fca0000000005_0000000400057223,
        0x000fe2000c101904_0000000502007986,
        0x000fea0003800000_000000000000794d,
        0x000fc0000383ffff_fffffffc00fc7947,
        0x000fc00000000000_0000000000007918,
    ];
    assert_eq!(code.len(), 384);
    for (i, ins) in expected.into_iter().enumerate() {
        assert_eq!(
            code[16 * i..16 * i + 16],
            ins.to_le_bytes(),
            "instruction {i}"
        );
    }
    assert!(
        section(".nv.info.affine")
            .windows(8)
            .any(|w| w == [4, 28, 4, 0, 144, 0, 0, 0])
    );
    assert_eq!(section(".nv.constant0.affine").len(), 0x390);
}

#[test]
fn rejects_invalid_instructions_before_writing() {
    for (from, to) in [
        ("FFMA", "BAD"),
        ("R5, R0", "R256, R0"),
        ("UR4", "UR5"),
        ("0x7f1", "0x20000"),
        ("0x380", "0x381"),
        ("0x7f5 EXIT", ""),
        ("R2.64", "R3.64"),
        ("EXIT", "EXIT extra"),
    ] {
        invoke(&SOURCE.replace(from, to), false);
    }
}

#[test]
fn encodes_separate_multiply_and_add() {
    let elf = invoke(include_str!("../examples/split.sass"), true);
    for bits in [
        0x004fc80008400000_0000000600007c20u128,
        0x000fca0008000000_0000000700057e21,
    ] {
        assert!(elf.windows(16).any(|w| w == bits.to_le_bytes()));
    }
}
