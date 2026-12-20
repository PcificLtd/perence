pub const TRAP_LOOP: u128 = 0x000fc0000383ffff_fffffffc00fc7947;
pub const PAD: u128 = 0x000fc00000000000_0000000000007918;

fn number(s: &str) -> Result<u32, &'static str> {
    match s.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16),
        None => s.parse(),
    }
    .map_err(|_| "expected unsigned decimal or hexadecimal integer")
}

fn reg(text: &str, prefix: &str, pair: bool) -> Result<u128, &'static str> {
    let digits = text.strip_prefix(prefix).ok_or("wrong register class")?;
    let index = digits.parse::<u32>().map_err(|_| "invalid register")?;
    let limit = if prefix == "UR" { 63 } else { 255 };
    if index >= limit - u32::from(pair) || (pair && index % 2 != 0) {
        return Err("register out of range or misaligned pair");
    }
    Ok(index.into())
}

fn descriptor(s: &str, used: &mut u32) -> Result<(u128, u128), &'static str> {
    let (u, r) = s
        .strip_prefix("desc[")
        .and_then(|v| v.strip_suffix(".64]"))
        .and_then(|v| v.split_once("]["))
        .ok_or("expected desc[URn][Rn.64]")?;
    let address = reg(r, "R", true)?;
    *used = (*used).max(address as u32 + 2);
    Ok((reg(u, "UR", true)?, address))
}

pub fn encode(line: &str, used: &mut u32) -> Result<(u128, bool), &'static str> {
    let (control, rest) = line
        .split_once(char::is_whitespace)
        .ok_or("expected control and opcode")?;
    let control = number(control)?;
    if control >= 1 << 17 {
        return Err("control exceeds 17 bits");
    }
    let rest = rest.trim().trim_end_matches(';').trim();
    let (op, args) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
    let operands: Vec<_> = if args.is_empty() {
        vec![]
    } else {
        args.split(',').map(str::trim).collect()
    };
    let mut r = |s: &str, pair: bool| {
        let n = reg(s, "R", pair)?;
        *used = (*used).max(n as u32 + 1 + u32::from(pair));
        Ok::<_, &'static str>(n)
    };
    let word = match (op, operands.as_slice()) {
        ("LDC" | "LDC.64" | "LDCU.64", [d, c]) => {
            let offset = number(
                c.strip_prefix("c[0x0][")
                    .and_then(|s| s.strip_suffix(']'))
                    .ok_or("expected c[0x0][offset]")?,
            )?;
            let width = if op == "LDC" { 4 } else { 8 };
            if offset > 0x390 - width || offset % width != 0 {
                return Err("misaligned or out-of-bounds constant");
            }
            if op == "LDCU.64" {
                0x08000a00_00000000ff0077ac | reg(d, "UR", true)? << 16 | (offset as u128) << 37
            } else {
                let mode = if width == 4 { 0x800u128 } else { 0xa00 };
                (mode << 64) | 0xff007b82 | r(d, width == 8)? << 16 | (offset as u128) << 38
            }
        }
        ("S2R", [d, "SR_TID.X"]) => 0x2100_0000000000007919 | r(d, false)? << 16,
        ("IMAD.WIDE.U32", [d, a, k, b]) => {
            0x078e0000_0000000000007825
                | r(d, true)? << 16
                | r(a, false)? << 24
                | (number(k)? as u128) << 32
                | r(b, true)? << 64
        }
        ("LDG.E", [d, mem]) => {
            let dst = r(d, false)?;
            let (desc, addr) = descriptor(mem, used)?;
            0x0c1e1900_0000000000007981 | dst << 16 | addr << 24 | desc << 32
        }
        ("STG.E", [mem, s]) => {
            let src = r(s, false)?;
            let (desc, addr) = descriptor(mem, used)?;
            0x0c101900_0000000000007986 | addr << 24 | src << 32 | desc << 64
        }
        ("FFMA", [d, a, b, c]) => {
            0x7223
                | r(d, false)? << 16
                | r(a, false)? << 24
                | r(b, false)? << 32
                | r(c, false)? << 64
        }
        ("FMUL" | "FADD", [d, a, b]) => {
            let base = if op == "FMUL" {
                0x08400000_0000000000007c20
            } else {
                0x08000000_0000000000007e21
            };
            base | r(d, false)? << 16 | r(a, false)? << 24 | reg(b, "UR", false)? << 32
        }
        ("NOP", []) => 0x7918,
        ("EXIT", []) => 0x03800000_000000000000794d,
        _ => return Err("unsupported opcode or operands"),
    };
    Ok((word | (control as u128) << 105, op == "EXIT"))
}
