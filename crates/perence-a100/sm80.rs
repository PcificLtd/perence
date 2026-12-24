#[path = "instructions.rs"]
mod instructions;

pub fn verify(code: &str, assembler: &str) -> Result<(), String> {
    instructions::verify_instructions(
        code,
        assembler,
        "sm_80",
        [
            "IMMA.16832.S8.S8",
            "IDP.4A.S8.S8",
            "HMMA.16816.F32.BF16",
            "LDGSTS",
        ],
    )
}
