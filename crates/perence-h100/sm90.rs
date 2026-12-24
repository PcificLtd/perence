#[path = "../perence-a100/instructions.rs"]
mod instructions;

pub fn verify(code: &str, assembler: &str) -> Result<(), String> {
    instructions::verify_instructions(
        code,
        assembler,
        "sm_90a",
        [
            "QGMMA.64x8x32.F32.E4M3.E4M3",
            "QGMMA.64x64x32.F32.E4M3.E4M3",
            "QGMMA.64x128x32.F32.E4M3.E4M3",
            "F2FP.SATFINITE.E4M3.F32",
            "UTMALDG.2D",
            "HGMMA.64x64x16.F32.BF16",
            "HMMA.16816.F32.BF16",
            "LDGSTS",
        ],
    )?;
    let panel = ["UTMALDG.2D"].as_slice();
    let quarters = ["UTMALDG.3D", "UTMALDG.4D"].as_slice();
    for (symbol, product, loads) in [
        ("hopper7experts7groupedILb1ELi8E", "PREEXIT", &[][..]),
        ("hopper7experts7groupedILb1ELi16E", "PREEXIT", &[][..]),
        ("hopper7experts7groupedILb0ELi8E", "ACQBULK", &[][..]),
        ("hopper7experts7groupedILb0ELi16E", "ACQBULK", &[][..]),
        ("hopper9quant_vecILi2E", "PREEXIT", &[][..]),
        ("hopper9quant_vecILi4E", "PREEXIT", &[][..]),
        ("hopper10gate_quantE", "PREEXIT", &[][..]),
        ("hc8010side_quantILb0ELi1E", "PREEXIT", &[][..]),
        ("hc8010side_quantILb1ELi1E", "PREEXIT", &[][..]),
        ("hc8010side_quantILb1ELi2E", "PREEXIT", &[][..]),
        ("hc804normILb0ELb0ELi0E", "PREEXIT", &[][..]),
        ("hc804normILb1ELb0ELi0E", "PREEXIT", &[][..]),
        ("hc804normILb1ELb0ELi1E", "PREEXIT", &[][..]),
        ("hc804downILb1E", "PREEXIT", &[][..]),
        ("hc802upILb0ELb0ELb1E", "ACQBULK", &[][..]),
        ("hc802upILb1ELb0ELb1E", "ACQBULK", &[][..]),
        (
            "hc808mix_rowsILi256ELb0E",
            "STG.E.EF.128",
            ["STG.E.64"].as_slice(),
        ),
        ("hopper7experts", "QGMMA.64x", panel),
        (
            "hopper15quarter_productILi32E",
            "QGMMA.64x128x32.F32.E4M3.E4M3",
            quarters,
        ),
        (
            "hopper13slice_productILi48E",
            "QGMMA.64x96x32.F32.E4M3.E4M3",
            &[][..],
        ),
        (
            "hopper13slice_productILi64E",
            "QGMMA.64x128x32.F32.E4M3.E4M3",
            &[][..],
        ),
        ("hopper8contract", "HGMMA.64x136x16.F32.BF16", panel),
        (
            "hopper15quarter_productILi8E",
            "QGMMA.64x32x32.F32.E4M3.E4M3",
            quarters,
        ),
        (
            "hopper15quarter_productILi16E",
            "QGMMA.64x64x32.F32.E4M3.E4M3",
            quarters,
        ),
    ] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|name| name.contains(symbol))
                && loads.iter().all(|op| f.contains(op))
                && f.contains(product)
        }) {
            return Err(format!("missing {loads:?} and {product} in {symbol}"));
        }
    }
    for symbol in ["hc804downILb0E", "hc804joinE", "hopper9quant_vecILi1ELb1E"] {
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(symbol))
                && f.split_once("ACQBULK").is_some_and(|(head, tail)| {
                    !head.contains("PREEXIT") && tail.contains("PREEXIT")
                })
        }) {
            return Err(format!(
                "expected wait before issuing next projection in {symbol}"
            ));
        }
    }
    for w in [8, 16, 32, 48, 64] {
        let symbol = format!("hopper13slice_productILi{w}E");
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(&symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    before.contains("LDGSTS") && after.contains("LDGSTS")
                })
        }) {
            return Err(format!(
                "expected separate weight and input loads in {symbol}"
            ));
        }
        if w > 32 {
            continue;
        }
        let symbol = format!("hopper15quarter_productILi{w}E");
        if !code.split("Function :").skip(1).any(|f| {
            f.lines().next().is_some_and(|n| n.contains(&symbol))
                && f.split_once("ACQBULK").is_some_and(|(before, after)| {
                    before.contains("UTMALDG.4D")
                        && !before.contains("UTMALDG.3D")
                        && after.contains("UTMALDG.3D")
                })
        }) {
            return Err(format!("missing activation dependency in {symbol}"));
        }
    }
    Ok(())
}
