const SYMTAB: u32 = 3;
const TEXT: u32 = 6;
const CONSTANT: u32 = 7;
const FUNCTION_SYMBOL: u32 = 3;
const CONSTANT_SYMBOL: u32 = 2;

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|n| n.to_le_bytes()).collect()
}

fn string(table: &mut Vec<u8>, s: &str) -> u32 {
    let offset = table.len() as u32;
    table.extend(s.bytes());
    table.push(0);
    offset
}

pub fn emit(name: &str, code: Vec<u8>, registers: u32, exit: u32) -> Vec<u8> {
    let mut strings = vec![0];
    let text_name = string(&mut strings, &format!(".text.{name}"));
    let constant_name = string(&mut strings, &format!(".nv.constant0.{name}"));
    let symbol = string(&mut strings, name);
    let mut symbols = vec![0; 24];
    for (label, flags, size) in [
        (text_name, (TEXT << 16) | 3, 0),
        (constant_name, (CONSTANT << 16) | 3, 0),
        (symbol, (TEXT << 16) | 0x1012, code.len() as u32),
    ] {
        symbols.extend(words(&[label, flags, 0, 0, size, 0]));
    }
    let info = words(&[
        0x082f04,
        FUNCTION_SYMBOL,
        registers,
        0x081104,
        FUNCTION_SYMBOL,
        0,
        0x081204,
        FUNCTION_SYMBOL,
        0,
    ]);
    let params = words(&[
        0x043704,
        130,
        0x0c1704,
        0,
        0x000c0002,
        0x11f000,
        0x0c1704,
        0,
        0x00080001,
        0x11f000,
        0x0c1704,
        0,
        0,
        0x21f500,
        0xff1b03,
        0x041c04,
        exit,
        0x101903,
        0x080a04,
        CONSTANT_SYMBOL,
        0x00100380,
    ]);
    let kernel_info = string(&mut strings, &format!(".nv.info.{name}"));
    let names = string(&mut strings, ".shstrtab");
    let strtab = string(&mut strings, ".strtab");
    let symtab = string(&mut strings, ".symtab");
    let global_info = string(&mut strings, ".nv.info");
    let tkinfo = string(&mut strings, ".note.nv.tkinfo");
    let mut producer = vec![0];
    let tool = string(&mut producer, "perence-asm");
    let version = string(&mut producer, env!("CARGO_PKG_VERSION"));
    producer.resize(producer.len().next_multiple_of(4), 0);
    let mut toolkit = words(&[12, 24 + producer.len() as u32, 2000]);
    toolkit.extend(b"NVIDIA Corp\0");
    toolkit.extend(words(&[2, 0, tool, version, 0, 0]));
    toolkit.extend(producer);
    let cuinfo = string(&mut strings, ".note.nv.cuinfo");
    let mut note = words(&[12, 8, 1000]);
    note.extend(b"NVIDIA Corp\0");
    note.extend(words(&[0x00790002, 130]));
    let compat = string(&mut strings, ".nv.compat");
    let mut elf = vec![0; 64];
    let mut headers = vec![0; 64];
    let mut loads = Vec::new();
    for (label, kind, flags, link, extra, align, entry, bytes) in [
        (names, 3, 0, 0, 0, 1usize, 0, strings.clone()),
        (strtab, 3, 0, 0, 0, 1, 0, strings),
        (symtab, 2, 0, 2, FUNCTION_SYMBOL, 8, 24, symbols),
        (global_info, 0x70000000, 0, SYMTAB, 0, 4, 0, info),
        (kernel_info, 0x70000000, 0x40, SYMTAB, TEXT, 4, 0, params),
        (text_name, 1, 6, SYMTAB, FUNCTION_SYMBOL, 128, 0, code),
        (constant_name, 1, 0x42, 0, TEXT, 4, 0, vec![0; 0x390]),
        (tkinfo, 7, 0x02000000, 0, 0, 4, 0, toolkit),
        (cuinfo, 7, 0x01000040, 8, FUNCTION_SYMBOL, 4, 0, note),
        (
            compat,
            0x70000086,
            0,
            0,
            0,
            4,
            0,
            words(&[0x010902, 0x010202]),
        ),
    ] {
        elf.resize(elf.len().next_multiple_of(align), 0);
        let offset = elf.len() as u32;
        let size = bytes.len() as u32;
        headers.extend(words(&[
            label,
            kind,
            flags,
            0,
            0,
            0,
            offset,
            0,
            size,
            0,
            link,
            extra,
            align as u32,
            0,
            entry,
            0,
        ]));
        if flags & 2 != 0 {
            let permissions = if flags & 4 != 0 { 5 } else { 4 };
            loads.extend(segment(1, permissions, offset, size));
        }
        elf.extend(bytes);
    }
    elf.resize(elf.len().next_multiple_of(8), 0);
    let shoff = elf.len() as u32;
    let shnum = headers.len() as u16 / 64;
    elf.extend(headers);
    let phoff = elf.len() as u32;
    let phsize = 112 + loads.len() as u32;
    elf.extend(segment(6, 4, phoff, phsize));
    elf.extend(segment(1, 4, phoff, phsize));
    elf.extend(loads);
    elf[..9].copy_from_slice(b"\x7fELF\x02\x01\x01\x41\x08");
    elf[16..52].copy_from_slice(&words(&[
        0x00be0002, 1, 0, 0, phoff, 0, shoff, 0, 0x06007902,
    ]));
    for (dst, value) in
        elf[52..64]
            .chunks_exact_mut(2)
            .zip([64, 56, (phsize / 56) as u16, 64, shnum, 1])
    {
        dst.copy_from_slice(&value.to_le_bytes());
    }
    elf
}

fn segment(kind: u32, flags: u32, offset: u32, size: u32) -> Vec<u8> {
    words(&[kind, flags, offset, 0, 0, 0, 0, 0, size, 0, size, 0, 8, 0])
}
